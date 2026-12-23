"""Wave W14 tests: B58-B62 cryo quantum bounds, quantum_epr & 3D Q3D/PDN rfpack signoff."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import pytest
import sympy as sp

from rfauto_contract import __version__
from rfauto_contract.bounds.cryo_quantum import (
    compute_caves_noise_temp_min_k,
    compute_critical_photon_ncrit,
    compute_cryo_stage_power_w,
    compute_purcell_t1_us,
    compute_transmon_dispersive_chi_mhz,
)
from rfauto_contract.checks.pdn_signoff import check_pdn_signoff_payload
from rfauto_contract.checks.quantum_signoff import check_quantum_epr_payload
from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import ContractSpec, DeviceCapabilities
from rfauto_contract.engine.runner import ContractRunner
from rfauto_contract.io.rfpack import export_rfpack
from rfauto_contract.services.catalog import RuleCatalogService

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SIMPLE_S2P = (
    "! Synthetic passive thru\n"
    "# GHz S RI R 50\n"
    "1.0 0.0 0.0 0.99 0.0 0.99 0.0 0.0 0.0\n"
    "2.0 0.0 0.0 0.99 0.0 0.99 0.0 0.0 0.0\n"
)


def test_b58_to_b62_sympy_symbolic_parity() -> None:
    d_s, g_s, k_s, fp_s, a_s, f_s, gl_s, h_s, kb_s = sp.symbols(
        "d g k fp a f gl h kb", real=True, positive=True
    )
    subs = {
        d_s: 1500.0,
        g_s: 50.0,
        k_s: 2.0,
        fp_s: 10.0,
        a_s: -250.0,
        f_s: 6.5e9,
        gl_s: 100.0,
        h_s: 6.626_070_15e-34,
        kb_s: 1.380_649e-23,
    }

    # B58 Purcell T1
    t1_sym = float(((d_s**2) / (2 * sp.pi * g_s**2 * k_s) * fp_s).subs(subs).evalf())
    t1_num = compute_purcell_t1_us(1500.0, 50.0, 2.0, filter_factor=10.0)
    assert math.isclose(t1_num, t1_sym, rel_tol=1e-12)

    # B59 Koch dispersive shift: chi = g^2/Delta - g^2/(Delta+alpha) = +g^2*alpha/(Delta*(Delta+a))
    chi_sym = float(((g_s**2) * a_s / (d_s * (d_s + a_s))).subs(subs).evalf())
    chi_num = compute_transmon_dispersive_chi_mhz(50.0, 1500.0, -250.0)
    assert math.isclose(chi_num, chi_sym, rel_tol=1e-12)
    # Typical transmon (f_q < f_r => Delta < 0) gives negative chi; alpha -> -inf -> g^2/Delta.
    assert math.isclose(
        compute_transmon_dispersive_chi_mhz(50.0, -1500.0, -250.0),
        -0.23809523809523808,
        rel_tol=1e-12,
    )
    assert math.isclose(
        compute_transmon_dispersive_chi_mhz(50.0, -1500.0, -1.0e12),
        (50.0**2) / (-1500.0),
        rel_tol=1e-8,
    )
    # Straddling regime (0 < Delta < |alpha|) flips sign to positive chi.
    assert compute_transmon_dispersive_chi_mhz(50.0, 100.0, -250.0) > 0.0

    # B60 Critical photon number
    nc_sym = float(((d_s**2) / (4 * g_s**2)).subs(subs).evalf())
    nc_num = compute_critical_photon_ncrit(1500.0, 50.0)
    assert math.isclose(nc_num, nc_sym, rel_tol=1e-12)

    # B61 Caves quantum noise limit
    tn_sym = float(((h_s * f_s / (2 * kb_s)) * (1 - 1 / gl_s)).subs(subs).evalf())
    tn_num = compute_caves_noise_temp_min_k(6.5e9, 100.0)
    assert math.isclose(tn_num, tn_sym, rel_tol=1e-12)

    # B62 Cryogenic stage power budget
    p_tot, p_rf = compute_cryo_stage_power_w(
        8, 1.0e-6, 20.0, p_passive_w=1.0e-6, p_active_w=2.0e-6
    )
    assert math.isclose(p_rf, 8.0 * 1.0e-6 * 0.99, rel_tol=1e-12)
    assert math.isclose(p_tot, p_rf + 3.0e-6, rel_tol=1e-12)


def test_b58_to_b62_oos_and_caves_hard_violation() -> None:
    runner = ContractRunner()

    # Missing preconditions -> honest OUT_OF_SCOPE
    for key in (
        "quantum_purcell_t1_limit",
        "quantum_dispersive_chi_bound",
        "quantum_critical_photon_ncrit",
        "quantum_caves_noise_limit",
        "cryo_readout_power_budget",
    ):
        spec = ContractSpec(
            name=f"oos_{key}",
            device=DeviceCapabilities(passive=True, reciprocal=True, num_ports=1),
            bounds={key: {}},
        )
        rep = runner.run_in_memory(spec, bounds_only=True)
        assert rep.results[0].status == CheckStatus.OUT_OF_SCOPE
        assert rep.exit_code == 0

    # B61 Caves violation (phase-insensitive) -> HARD_VIOLATION (exit_code == 2)
    hv_caves = ContractSpec(
        name="hv_caves",
        device=DeviceCapabilities(passive=False, reciprocal=False, num_ports=2),
        bounds={
            "quantum_caves_noise_limit": {
                "freq": "6.5 GHz",
                "gain_db": 20.0,
                "claimed_noise_temp_k": 0.05,  # < ~0.1544 K quantum floor
            }
        },
    )
    rep_hv = runner.run_in_memory(hv_caves, bounds_only=True)
    assert rep_hv.exit_code == 2
    assert rep_hv.has_hard_violation is True

    # B61 explicit phase-sensitive exception -> OUT_OF_SCOPE (exit_code == 0)
    ps_caves = ContractSpec(
        name="ps_caves",
        device=DeviceCapabilities(passive=False, reciprocal=False, num_ports=2),
        bounds={
            "quantum_caves_noise_limit": {
                "freq": "6.5 GHz",
                "gain_db": 20.0,
                "claimed_noise_temp_k": 0.05,
                "phase_sensitive": True,
            }
        },
    )
    rep_ps = runner.run_in_memory(ps_caves, bounds_only=True)
    assert rep_ps.results[0].status == CheckStatus.OUT_OF_SCOPE
    assert rep_ps.exit_code == 0

    # Direct ValueError on invalid Caves gain < 1
    with pytest.raises(ValueError):
        compute_caves_noise_temp_min_k(6.5e9, 0.5)

    # B58 Purcell breach -> FAIL (exit_code == 1)
    fail_purcell = ContractSpec(
        name="fail_purcell",
        device=DeviceCapabilities(passive=True, reciprocal=True, num_ports=1),
        bounds={
            "quantum_purcell_t1_limit": {
                "f_q_ghz": 5.0,
                "f_r_ghz": 6.5,
                "g_mhz": 50.0,
                "kappa_mhz": 2.0,
                "claimed_t1_us": 500.0,
            }
        },
    )
    assert runner.run_in_memory(fail_purcell, bounds_only=True).exit_code == 1

    # B59 outside dispersive regime -> WARN (exit_code == 0)
    warn_chi = ContractSpec(
        name="warn_chi",
        device=DeviceCapabilities(passive=True, reciprocal=True, num_ports=1),
        bounds={
            "quantum_dispersive_chi_bound": {
                "delta_mhz": 100.0,
                "g_mhz": 30.0,
                "alpha_mhz": -250.0,
                "claimed_chi_mhz": 15.0,
            }
        },
    )
    assert runner.run_in_memory(warn_chi, bounds_only=True).results[0].status == CheckStatus.WARN

    # B62 cryo power over budget -> FAIL (exit_code == 1)
    fail_cryo = ContractSpec(
        name="fail_cryo",
        device=DeviceCapabilities(passive=True, reciprocal=True, num_ports=1),
        bounds={
            "cryo_readout_power_budget": {
                "n_lines": 16,
                "p_in_dbm": 0.0,
                "atten_db": 20.0,
                "cooling_power_w": 1.0e-3,
            }
        },
    )
    assert runner.run_in_memory(fail_cryo, bounds_only=True).exit_code == 1


def test_quantum_epr_and_3d_pdn_rfpack_exit_codes(tmp_path: Path) -> None:
    runner = ContractRunner()
    ts_path = tmp_path / "thru.s2p"
    ts_path.write_text(_SIMPLE_S2P, encoding="ascii")

    # 1. Valid W7/W14 payloads -> PASS (exit_code == 0)
    ok_pack = tmp_path / "ok_w14.rfpack.zip"
    export_rfpack(
        ok_pack,
        ts_path,
        quantum_epr={
            "schema_version": "1.0",
            "modes_ghz": [5.0, 6.5],
            "epr_matrix": [[0.92], [0.05]],
            "chi_mhz": [[-240.0, -0.5], [-0.5, -0.01]],
            "purcell_t1_us": 85.0,
            "tls_epr_interfaces": {"ms": 1.2e-3, "ma": 0.4e-3, "sa": 0.6e-3},
            "derived": True,
        },
        pdn_signoff={
            "schema_version": "1.0",
            "z_target_ohm": 0.05,
            "worst_z_ohm": 0.032,
            "margin_ohm": 0.018,
            "ir_drop_max_mv": 12.5,
            "ir_drop_limit_mv": 30.0,
            "ir_drop_margin_mv": 17.5,
            "r_dc_mohm": 2.5,
            "status": "PASS",
        },
    )
    assert runner.run_rfpack(ok_pack).exit_code == 0

    # 2. IR-Drop exceeded -> FAIL (exit_code == 1)
    fail_pack = tmp_path / "fail_pdn.rfpack.zip"
    export_rfpack(
        fail_pack,
        ts_path,
        pdn_signoff={
            "schema_version": "1.0",
            "z_target_ohm": 0.05,
            "worst_z_ohm": 0.032,
            "margin_ohm": 0.018,
            "ir_drop_max_mv": 45.0,
            "ir_drop_limit_mv": 30.0,
            "status": "PASS",
        },
    )
    assert runner.run_rfpack(fail_pack).exit_code == 1

    # 3. Foster EPR sum > 1 -> HARD_VIOLATION (exit_code == 2)
    hv_pack = tmp_path / "hv_quantum.rfpack.zip"
    export_rfpack(
        hv_pack,
        ts_path,
        quantum_epr={
            "schema_version": "1.0",
            "modes_ghz": [5.0, 6.5],
            "epr_matrix": [[0.8], [0.5]],
            "purcell_t1_us": 50.0,
        },
    )
    rep_hv = runner.run_rfpack(hv_pack)
    assert rep_hv.exit_code == 2
    assert rep_hv.has_hard_violation is True

    # 4. Direct hard violations on negative EPR / negative IR-drop / NaN
    r1 = check_quantum_epr_payload({"epr_matrix": [[-0.1]], "purcell_t1_us": 10.0})
    assert r1.tier == VerdictTier.HARD_VIOLATION and r1.status == CheckStatus.FAIL
    r2 = check_pdn_signoff_payload({"ir_drop_max_mv": -2.0})
    assert r2.tier == VerdictTier.HARD_VIOLATION and r2.status == CheckStatus.FAIL
    r3 = check_pdn_signoff_payload({"z_target_ohm": float("nan")})
    assert r3.tier == VerdictTier.HARD_VIOLATION and r3.status == CheckStatus.FAIL

    # 5. Version, catalog counts & byte-identical SKILL.md mirrors
    assert __version__ == "3.0.0rc1"
    cat = RuleCatalogService().summary()
    assert cat["bounds_count"] == 62
    assert cat["core_rf_count"] == 52
    assert cat["rf_system_count"] == 10
    assert cat["metrics_count"] == 26
    s1 = (_REPO_ROOT / "skills" / "rfauto-contract" / "SKILL.md").read_bytes()
    s2 = (_REPO_ROOT / ".agents" / "skills" / "rfauto-contract" / "SKILL.md").read_bytes()
    assert s1 == s2 and hashlib.sha256(s1).hexdigest()
