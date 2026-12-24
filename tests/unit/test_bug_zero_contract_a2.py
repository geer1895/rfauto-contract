"""Operation Bug-Zero Wave A2 regression tests (5 new P0s + critical P1s)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import beta as beta_dist

from rfauto_contract.bounds.doherty_backoff import DohertyBackoffEfficiencyRule
from rfauto_contract.bounds.foster_reactance import FosterReactanceRule
from rfauto_contract.bounds.multisection_transformer import compute_multisection_max_fbw
from rfauto_contract.bounds.pa_thermal import PaThermalJunctionRule
from rfauto_contract.bounds.phase_noise_jitter import integrate_phase_noise_to_jitter_s
from rfauto_contract.bounds.sympy_audit import run_b1_b40_sympy_audit
from rfauto_contract.checks.arbitration import compute_fsv_metrics
from rfauto_contract.checks.corners import estimate_yield_subset_simulation
from rfauto_contract.checks.uncertainty import evaluate_joint_corner_mc_yield
from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import ContractSpec, DeviceCapabilities, NetworkData
from rfauto_contract.services.datasets import DatasetCatalogService
from rfauto_contract.services.feasibility import compute_feasibility_polytope
from rfauto_contract.web.routes.common import load_net_from_payload
from rfauto_contract.web.routes.inspect_routes import _compute_residual_trace


def test_p0_binomial_multisection_transformer_pozar_556() -> None:
    """Pozar Eq. (5.56): N=2, Z0=50, ZL=100, Gamma_m=0.1 -> FBW ~= 0.722 (NOT 0.496)."""
    fbw = compute_multisection_max_fbw(50.0, 100.0, 2, 0.1, prototype="binomial")
    assert fbw == pytest.approx(0.72207, abs=2e-3)
    # Verify exact small-reflection polynomial Gamma(theta) = 0.5*ln(2)*cos^2(theta)
    theta_m = (math.pi / 4.0) * (2.0 - fbw)
    gamma_edge = 0.5 * math.log(2.0) * (math.cos(theta_m) ** 2)
    assert gamma_edge == pytest.approx(0.1, abs=1e-6)


def test_p0_subset_simulation_detailed_balance_no_double_count() -> None:
    """OU/Crank-Nicolson proposal must NOT double-count prior (stationary var == 1.0)."""
    # Tail probability P(u0 > 3.0) ~= 0.0013499
    res = estimate_yield_subset_simulation(
        lambda x: 3.0 - x[:, 0],
        nominal_mean=np.array([0.0, 0.0]),
        nominal_std=np.array([1.0, 1.0]),
        n_per_level=2000,
        p0=0.1,
        max_levels=5,
        seed=123,
    )
    # With double-counted prior, var shrank to 0.5 and pf collapsed to ~1e-5!
    assert 0.0004 < res["pf_estimate"] < 0.004


def test_p0_joint_corner_clopper_pearson_no_pooling_inflation() -> None:
    """With u_c == 0 and 9/10 passing corners, CP LCB95 must use N=10 (~0.606), NOT N=20000."""
    corners = [1.0] * 9 + [10.0]
    out = evaluate_joint_corner_mc_yield(
        corners,
        limit=5.0,
        op="<=",
        uncertainty=None,
        n_samples=2000,
        min_yield=0.80,
    )
    expected_lcb = float(beta_dist.ppf(0.05, 9, 2))
    assert out["clopper_pearson_lower"] == pytest.approx(expected_lcb, abs=1e-5)
    assert out["status"] == "FAIL" and out["exit_code"] == 1


def test_p0_feasibility_polytope_uses_real_bound_keys() -> None:
    """Changing center f_ghz / bw_frac must propagate live f_low/f_high/target_s11_db keys."""
    p1 = compute_feasibility_polytope(f_ghz=2.4, bw_frac=0.05, er=3.5, loss_budget_db=2.0)
    p2 = compute_feasibility_polytope(f_ghz=10.0, bw_frac=0.12, er=3.5, loss_budget_db=2.0)
    assert p1["bounds_verification"]["bounds_total"] == 4
    assert p2["bounds_verification"]["bounds_total"] == 4
    # Both must verify cleanly without crashing or ignoring center keys
    assert p1["bounds_verification"]["bounds_evaluated"] == 4
    assert p2["bounds_verification"]["bounds_evaluated"] == 4


def test_p0_sympy_audit_live_impl_checks() -> None:
    audit = run_b1_b40_sympy_audit()
    assert audit["total"] == 40
    assert audit["verified"] == 40
    assert audit["symbolic_checked_count"] == 40
    assert audit["live_impl_checked_count"] >= 2
    b29 = next(e for e in audit["entries"] if e["b_code"] == "B29")
    assert b29["live_impl_checked"] is True


def test_p1_loglog_phase_noise_jitter_and_efficiency_guards(tmp_path: Path) -> None:
    # Exact analytical integral of L(f) = L0 * (f0/f)^2 from f1 to f2:
    # int L0*f0^2/f^2 df = L0*f0^2*(1/f1 - 1/f2)
    f0 = 10e9
    f1, f2 = 1e4, 1e6
    l1_dbc = -80.0
    l2_dbc = -120.0  # -20 dBc/dec across 2 decades
    exact_int = (10.0 ** (l1_dbc / 10.0)) * (f1**2) * (1.0 / f1 - 1.0 / f2)
    exact_jit = math.sqrt(2.0 * exact_int) / (2.0 * math.pi * f0)
    got_jit = integrate_phase_noise_to_jitter_s(f0, [f1, f2], [l1_dbc, l2_dbc])
    assert got_jit == pytest.approx(exact_jit, rel=1e-9)

    # Ambiguous efficiency 1.05 must be rejected (HARD_VIOLATION), NOT treated as 1.05%
    spec = ContractSpec(
        name="eff_guard", device=DeviceCapabilities(passive=False, reciprocal=False, num_ports=2)
    )
    r_doh = DohertyBackoffEfficiencyRule().evaluate(
        spec, {"obo_db": 6.0, "target_drain_efficiency": 1.05}, tmp_path
    )
    assert r_doh.tier == VerdictTier.HARD_VIOLATION and r_doh.status == CheckStatus.FAIL
    r_pa = PaThermalJunctionRule().evaluate(
        spec,
        {
            "p_out_w": 10.0,
            "pae": 1.05,
            "r_th_c_per_w": 1.5,
            "t_ambient_c": 25.0,
            "t_j_max_c": 150.0,
        },
        tmp_path,
    )
    assert r_pa.tier == VerdictTier.HARD_VIOLATION and r_pa.status == CheckStatus.FAIL

    # Valid percentage 55.0 still works
    r_pa_pct = PaThermalJunctionRule().evaluate(
        spec,
        {
            "p_out_w": 10.0,
            "pae": 55.0,
            "r_th_c_per_w": 1.5,
            "t_ambient_c": 25.0,
            "t_j_max_c": 150.0,
        },
        tmp_path,
    )
    assert r_pa_pct.status == CheckStatus.PASS

    # Foster lossless precondition rejects lossy network (|S11| = 0.5)
    lossy = tmp_path / "lossy.s1p"
    lossy.write_text("# GHz S RI R 50\n1.0 0.5 0\n2.0 0.4 0.1\n3.0 0.3 0.2\n", encoding="utf-8")
    r_fost = FosterReactanceRule().evaluate(
        ContractSpec(
            name="foster", device=DeviceCapabilities(passive=True, reciprocal=True, num_ports=1)
        ),
        {"lossless": True, "passive_lti": True, "load_sparam": str(lossy)},
        tmp_path,
    )
    assert r_fost.status == CheckStatus.OUT_OF_SCOPE


def test_p1_arbitration_nonuniform_fsv_residual_interp_and_upload_guard(tmp_path: Path) -> None:
    # Non-uniform FSV gradient with freq_hz runs cleanly and gives FDM==0 on identical traces
    freqs = np.array([1e9, 1.1e9, 1.5e9, 3.0e9, 8.0e9, 9.0e9, 10.0e9])
    m = -20.0 + 10.0 * np.sin(freqs / 2e9)
    fsv = compute_fsv_metrics(freqs, m, m)
    assert fsv["fdm"] == pytest.approx(0.0, abs=1e-12)

    # Residual trace linearly interpolates instead of rounding up with searchsorted
    fb = np.array([1e9, 3e9, 5e9])
    sb = np.zeros((3, 2, 2), dtype=np.complex128)
    sb[:, 1, 0] = [1.0, 0.5, 0.25]
    fc = np.array([1e9, 5e9])
    sc = np.zeros((2, 2, 2), dtype=np.complex128)
    sc[:, 1, 0] = [1.0, 0.25]
    tr = _compute_residual_trace(
        NetworkData(freq_hz=fb, s=sb, z0=np.array([50.0, 50.0])),
        NetworkData(freq_hz=fc, s=sc, z0=np.array([50.0, 50.0])),
    )
    assert tr is not None
    # Midpoint at 3 GHz: base=0.5 (-6.02 dB), cand linearly interpolated in Re/Im = 0.625 (-4.08 dB)
    mid_i = len(tr["freq_ghz"]) // 2
    assert tr["delta_db"][mid_i] > 1.0

    # Reject ".." and "." upload filenames cleanly
    ds = DatasetCatalogService(tmp_path)
    for bad in ("..", "."):
        with pytest.raises(ValueError, match="Invalid upload filename"):
            load_net_from_payload({"content": "# GHz S RI R 50\n1.0 0 0\n", "filename": bad}, ds)
