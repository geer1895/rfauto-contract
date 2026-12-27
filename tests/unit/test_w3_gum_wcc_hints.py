"""Wave W3 tests: GUM uncertainty, adjoint WCC + IS/SuS/CP, and adaptive solver hints."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import norm as norm_dist
from scipy.stats import t as t_dist

from rfauto_contract import __version__
from rfauto_contract.checks.arbitration import arbitrate_solvers
from rfauto_contract.checks.corners import (
    compute_split_conformal_margin_bound,
    estimate_yield_importance_sampling,
    estimate_yield_subset_simulation,
    evaluate_corners,
    screen_adjoint_wcc,
)
from rfauto_contract.checks.uncertainty import (
    UncertaintyBudget,
    UncertaintyComponent,
    evaluate_guard_band,
    propagate_gum_uncertainty,
)
from rfauto_contract.checks.undersampling import check_undersampling
from rfauto_contract.core.enums import CheckStatus
from rfauto_contract.core.models import ContractSpec, NetworkData
from rfauto_contract.engine.runner import ContractRunner
from rfauto_contract.io.rfpack import export_adaptive_solver_hints


def test_version_160() -> None:
    assert __version__ == "1.6.0"


def test_gum_uncertainty_welch_satterthwaite_and_guard_bands() -> None:
    # Type A (dof=5, u=0.2, c=1) + Type B (inf dof, u=0.15, c=2.0)
    budget = UncertaintyBudget(
        components=[
            UncertaintyComponent(name="repeatability", std_uncertainty=0.2, dof=5.0, kind="type_a"),
            UncertaintyComponent(name="vna_cal", std_uncertainty=0.15, sensitivity=2.0),
        ],
        confidence_level=0.95,
    )
    gum = propagate_gum_uncertainty(budget)
    expected_uc = math.sqrt(0.2**2 + (2.0 * 0.15) ** 2)
    expected_nu = (expected_uc**4) / ((0.2**4) / 5.0)
    expected_k = float(t_dist.ppf(0.975, df=expected_nu))
    assert gum["u_c"] == pytest.approx(expected_uc, rel=1e-7)
    assert gum["nu_eff"] == pytest.approx(expected_nu, rel=1e-6)
    assert gum["k_factor"] == pytest.approx(expected_k, rel=1e-6)
    assert gum["u_expanded"] == pytest.approx(expected_k * expected_uc, rel=1e-6)
    assert gum["dominant_component"] == "vna_cal"
    u95 = float(gum["u_expanded"])

    # Correlated budget test
    corr_b = UncertaintyBudget(
        components=[
            UncertaintyComponent(name="a", std_uncertainty=0.2),
            UncertaintyComponent(name="b", std_uncertainty=0.2),
        ],
        correlations=[[1.0, 1.0], [1.0, 1.0]],
    )
    assert propagate_gum_uncertainty(corr_b)["u_c"] == pytest.approx(0.4, abs=1e-9)

    # ILAC-G8 guard-band decisions
    r_pass = evaluate_guard_band(-15.0, -10.0, op="<=", uncertainty=budget, units="dB")
    assert r_pass.status == CheckStatus.PASS
    assert r_pass.details["diagnostic_code"] == "PASS_GUARD_BANDED"

    r_warn = evaluate_guard_band(-10.0 - 0.4 * u95, -10.0, op="<=", uncertainty=budget, units="dB")
    assert r_warn.status == CheckStatus.WARN
    assert r_warn.details["diagnostic_code"] == "GUARD_BAND_WARN"

    # Symmetric ILAC-G8 indeterminate zone [-U, +U]: -9.5 is within U of -10.0 -> WARN.
    r_uncert = evaluate_guard_band(-9.5, -10.0, op="<=", uncertainty=budget, units="dB")
    assert r_uncert.status == CheckStatus.WARN
    assert r_uncert.details["diagnostic_code"] == "GUARD_BAND_WARN"

    r_fail = evaluate_guard_band(-10.0 + 1.5 * u95, -10.0, op="<=", uncertainty=budget, units="dB")
    assert r_fail.status == CheckStatus.FAIL
    assert r_fail.details["diagnostic_code"] == "FAIL_OUT_OF_SPEC"

    r_oos = evaluate_guard_band(-12.0, -10.0, op="<=", uncertainty=None, units="dB")
    assert r_oos.status == CheckStatus.OUT_OF_SCOPE

    # Runner integration with declarative uncertainty budget
    freqs = np.linspace(2e9, 4e9, 21)
    s = np.zeros((21, 2, 2), dtype=np.complex128)
    s[:, 0, 0] = 10.0 ** (-10.2 / 20.0)
    s[:, 1, 1] = s[:, 0, 0]
    s[:, 1, 0] = s[:, 0, 1] = 0.7
    net = NetworkData(freq_hz=freqs, s=s, z0=np.full(2, 50.0 + 0j))
    spec = ContractSpec.model_validate(
        {
            "schema_version": "0.1",
            "name": "GuardBand Contract",
            "device": {"passive": True, "reciprocal": True, "num_ports": 2},
            "specs": [
                {
                    "id": "rl",
                    "metric": "s_db",
                    "port_out": 1,
                    "port_in": 1,
                    "band": ["2 GHz", "4 GHz"],
                    "op": "<=",
                    "limit": "-10 dB",
                }
            ],
            "uncertainty": budget.model_dump(),
        }
    )
    rep = ContractRunner().run_in_memory(spec, nominal=net)
    gb_res = [r for r in rep.results if r.category == "uncertainty"]
    assert len(gb_res) == 1
    assert gb_res[0].status == CheckStatus.WARN
    assert gb_res[0].details["diagnostic_code"] == "GUARD_BAND_WARN"


def test_adjoint_wcc_hits_true_worst_corner_and_flags_coverage_gap() -> None:
    nom = {"w": 1.0, "h": 0.5, "er": 3.5, "gap": 0.2, "l": 10.0}
    tols = {"w": 0.05, "h": 0.02, "er": 0.1, "gap": 0.01, "l": 0.2}
    grads = {"w": 8.0, "h": -12.0, "er": 15.0, "gap": -6.0, "l": 5.0}
    m0 = 4.0

    # Provided corners completely miss the true worst quadrant (-, +, -, +, -)
    poor_corners = [
        {"w": 1.05, "h": 0.48, "er": 3.6, "gap": 0.19, "l": 10.2},  # actually BEST corner!
        {"w": 1.0, "h": 0.5, "er": 3.5, "gap": 0.2, "l": 10.0},
    ]
    wcc = screen_adjoint_wcc(
        nominal_params=nom,
        param_tolerances=tols,
        margin_gradients=grads,
        nominal_margin=m0,
        provided_corners=poor_corners,
        max_corners=10,
    )
    assert wcc["coverage_gap"] is True
    assert wcc["diagnostic_code"] == "CORNER_COVERAGE_GAP"
    assert len(wcc["recommended_corners"]) <= 10
    # True worst corner hits at rank 1 (<= 10 solves)
    true_wcc = {
        "w": nom["w"] - tols["w"],
        "h": nom["h"] + tols["h"],
        "er": nom["er"] - tols["er"],
        "gap": nom["gap"] + tols["gap"],
        "l": nom["l"] - tols["l"],
    }
    assert wcc["recommended_corners"][0]["params"] == pytest.approx(true_wcc, abs=1e-9)
    assert wcc["predicted_worst_margin"] == pytest.approx(m0 - (0.4 + 0.24 + 1.5 + 0.06 + 1.0))

    # Passing covering corner clears CORNER_COVERAGE_GAP
    wcc_ok = screen_adjoint_wcc(
        nominal_params=nom,
        param_tolerances=tols,
        margin_gradients=grads,
        nominal_margin=m0,
        provided_corners=[true_wcc],
    )
    assert wcc_ok["coverage_gap"] is False
    assert wcc_ok["diagnostic_code"] == "CORNER_COVERAGE_OK"

    # Integration with evaluate_corners
    freqs = np.linspace(2e9, 4e9, 11)
    s = np.zeros((11, 2, 2), dtype=np.complex128)
    s[:, 1, 0] = s[:, 0, 1] = 0.85
    c_net = NetworkData(freq_hz=freqs, s=s, z0=np.full(2, 50.0 + 0j), name="c0")
    spec = ContractSpec.model_validate(
        {
            "schema_version": "0.1",
            "name": "WCC Corner Check",
            "device": {"passive": True, "reciprocal": True, "num_ports": 2},
            "corners": {"min_yield": 0.9},
        }
    )
    cr = evaluate_corners(
        spec,
        [c_net],
        gradients=grads,
        nominal_params=nom,
        param_tolerances=tols,
        provided_corner_params=poor_corners,
        nominal_margin=m0,
    )
    assert cr.details["diagnostic_code"] == "CORNER_COVERAGE_GAP"


def test_importance_sampling_subset_simulation_and_split_conformal() -> None:
    # Linear limit-state g(x) = 2.5 - x0 -> exact Pf = Phi(-2.5) = 0.0062097
    true_pf = float(norm_dist.cdf(-2.5))

    def _g(x: np.ndarray) -> np.ndarray:
        return np.asarray(2.5 - x[:, 0], dtype=np.float64)

    is_res = estimate_yield_importance_sampling(
        _g,
        nominal_mean=np.zeros(2),
        nominal_std=np.ones(2),
        proposal_mean=np.array([2.5, 0.0]),
        proposal_std=np.ones(2),
        n_samples=2000,
        seed=42,
    )
    assert is_res["pf_estimate"] == pytest.approx(true_pf, rel=0.2)
    assert is_res["ess_ratio"] > 0.01

    # Wildly mismatched high-D proposal triggers Kish ESS collapse warning (Blacklist #10)
    is_bad = estimate_yield_importance_sampling(
        _g,
        nominal_mean=np.zeros(12),
        nominal_std=np.ones(12),
        proposal_mean=np.full(12, 3.0),
        proposal_std=np.ones(12),
        n_samples=300,
        seed=7,
    )
    assert is_bad["ess_collapsed"] is True

    # Subset simulation on rare event Pf = Phi(-2.5)
    sus_res = estimate_yield_subset_simulation(
        _g,
        nominal_mean=np.zeros(2),
        nominal_std=np.ones(2),
        n_per_level=400,
        p0=0.1,
        seed=11,
    )
    assert 0.001 <= sus_res["pf_estimate"] <= 0.02
    assert sus_res["yield_estimate"] == pytest.approx(1.0 - sus_res["pf_estimate"], abs=1e-9)

    # Split Conformal Prediction lower bound
    rng = np.random.default_rng(19)
    y_pred = np.linspace(1.0, 5.0, 100)
    y_true = y_pred + rng.normal(0.0, 0.25, size=100)
    cp = compute_split_conformal_margin_bound(y_true, y_pred, pred_margin=2.0, alpha=0.05)
    assert cp["q_alpha"] > 0.3
    assert cp["lower_margin_bound"] == pytest.approx(2.0 - cp["q_alpha"], abs=1e-7)
    assert cp["coverage_target"] == 0.95


def test_adaptive_feedback_export_from_undersampling_and_arbitration(tmp_path: Path) -> None:
    freqs = np.linspace(1e9, 10e9, 41)
    s1 = np.zeros((41, 2, 2), dtype=np.complex128)
    s1[:, 0, 0] = 0.05
    s1[:, 1, 1] = 0.05
    s1[:, 1, 0] = s1[:, 0, 1] = 0.9
    # Sharp 1-point notch at 5.5 GHz (index 20)
    s1[20, 1, 0] = s1[20, 0, 1] = 0.05
    net1 = NetworkData(freq_hz=freqs, s=s1, z0=np.full(2, 50.0 + 0j))

    s2 = s1.copy()
    s2[10, 1, 0] = s2[10, 0, 1] = 0.4  # disagreement at 3.25 GHz
    net2 = NetworkData(freq_hz=freqs, s=s2, z0=np.full(2, 50.0 + 0j))

    r_us = check_undersampling(net1)
    r_arb = arbitrate_solvers(net1, net2)
    paths = export_adaptive_solver_hints(
        tmp_path / "feedback",
        undersampling_result=r_us,
        arbitration_result=r_arb,
    )
    mask_doc = json.loads(paths["contract_mask"].read_text(encoding="utf-8"))
    hints_doc = json.loads(paths["solver_hints"].read_text(encoding="utf-8"))
    assert mask_doc["schema_version"] == "1.0"
    assert len(mask_doc["refine_windows_hz"]) >= 1
    assert hints_doc["schema_version"] == "1.0"
    assert hints_doc["source"] == "rfauto-contract"
    assert len(hints_doc["priority_anchor_freqs_hz"]) >= 1
    assert hints_doc["suggested_tol_rel"] < 1e-3
    # Ensure zero absolute filesystem paths leak into neutral hints JSON
    raw_txt = paths["solver_hints"].read_text(encoding="utf-8")
    assert "D:\\" not in raw_txt and "C:\\" not in raw_txt
