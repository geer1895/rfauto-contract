"""Wave W13 tests: thermo-elastic Ruze/multipactor rfpack signoff, B53-B57 EMC/ESD & v2.1.0."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import pytest
import sympy as sp

from rfauto_contract import __version__
from rfauto_contract.bounds.emc_esd import (
    compute_aperture_slot_se_db,
    compute_emc_radiated_e_dbuv_m,
    compute_lisn_conducted_dbuv,
    compute_max_common_mode_current_a,
    compute_schelkunoff_se_db,
)
from rfauto_contract.checks.multiphysics_signoff import (
    check_multipactor_margin_payload,
    check_multiphysics_stress_payload,
)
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


def test_multiphysics_stress_and_multipactor_rfpack_exit_codes(tmp_path: Path) -> None:
    runner = ContractRunner()
    ts_path = tmp_path / "thru.s2p"
    ts_path.write_text(_SIMPLE_S2P, encoding="ascii")

    # 1. Legacy W7 valid payloads (must PASS with exit_code == 0)
    ok_pack = tmp_path / "ok_w7.rfpack.zip"
    export_rfpack(
        ok_pack,
        ts_path,
        multiphysics_stress={
            "schema_version": "1.0",
            "t_max_c": 58.0,
            "von_mises_max_mpa": 10.2,
            "max_displacement_um": 1.2,
            "delta_f0_hz": -1.5e6,
            "converged": True,
        },
        multipactor_margin={
            "schema_version": "1.0",
            "material_sey_model": "silver",
            "p_threshold_w": 560.0,
            "margin_db": 7.5,
            "gap_mm": 1.5,
            "status": "PASS",
        },
    )
    rep_ok = runner.run_rfpack(ok_pack)
    assert rep_ok.exit_code == 0
    assert rep_ok.overall_status in (CheckStatus.PASS, CheckStatus.WARN)

    # 2. 3D thermo-elastic + Ruze calculation (10 GHz, 25 um RMS -> ~0.000476 dB)
    res_ruze = check_multiphysics_stress_payload(
        {
            "schema_version": "1.0",
            "t_max_c": 75.0,
            "von_mises_max_mpa": 65.0,
            "max_displacement_um": 40.0,
            "surface_rms_um": 25.0,
            "freq_hz": 10.0e9,
            "yield_strength_mpa": 250.0,
            "max_ruze_loss_db": 0.5,
            "converged": True,
        }
    )
    assert res_ruze.status == CheckStatus.PASS
    lam = 299_792_458.0 / 10.0e9
    expected_ruze = 10.0 * math.log10(math.e) * (4.0 * math.pi * 25.0e-6 / lam) ** 2
    assert math.isclose(float(res_ruze.details["ruze_loss_db"]), expected_ruze, rel_tol=1e-4)

    # 3. FAIL cases (exit_code == 1): exceeds Ruze/yield or margin < 6 dB
    fail_pack = tmp_path / "fail_w13.rfpack.zip"
    export_rfpack(
        fail_pack,
        ts_path,
        multiphysics_stress={
            "schema_version": "1.0",
            "t_max_c": 140.0,
            "t_limit_c": 120.0,
            "von_mises_max_mpa": 280.0,
            "yield_strength_mpa": 250.0,
            "surface_rms_um": 1200.0,
            "freq_hz": 10.0e9,
            "max_ruze_loss_db": 0.5,
            "converged": True,
        },
        multipactor_margin={
            "schema_version": "1.0",
            "material_sey_model": "copper",
            "p_threshold_w": 200.0,
            "margin_db": 3.5,
            "gap_mm": 1.0,
            "status": "WARN",
        },
    )
    rep_fail = runner.run_rfpack(fail_pack)
    assert rep_fail.exit_code == 1
    assert rep_fail.overall_status == CheckStatus.FAIL

    # 4. HARD_VIOLATION (exit_code == 2): actual multipactor breakdown (margin_db < 0)
    hv_pack = tmp_path / "breakdown.rfpack.zip"
    export_rfpack(
        hv_pack,
        ts_path,
        multipactor_margin={
            "schema_version": "1.0",
            "material_sey_model": "aluminum",
            "p_threshold_w": 80.0,
            "margin_db": -1.8,
            "gap_mm": 0.5,
            "status": "HARD_VIOLATION",
        },
    )
    rep_hv = runner.run_rfpack(hv_pack)
    assert rep_hv.exit_code == 2
    assert rep_hv.has_hard_violation is True

    # 5. Non-finite / sub-absolute-zero stress -> HARD_VIOLATION
    for bad in (
        {"t_max_c": -300.0, "converged": True},
        {"von_mises_max_mpa": -5.0, "converged": True},
        {"surface_rms_um": -1.0, "converged": True},
        {"t_max_c": float("nan"), "converged": True},
        {"converged": False, "hard_violation": True},
    ):
        r = check_multiphysics_stress_payload(bad)
        assert r.tier == VerdictTier.HARD_VIOLATION
        assert r.status == CheckStatus.FAIL

    r_corona = check_multipactor_margin_payload({"margin_db": 10.0, "corona_margin_db": -0.4})
    assert r_corona.tier == VerdictTier.HARD_VIOLATION
    assert r_corona.status == CheckStatus.FAIL


def test_b53_to_b57_sympy_symbolic_parity() -> None:
    c0_s, mu0_s, f_s, r_s, i_s, a_s, l_s, t_s, sig_s, mur_s = sp.symbols(
        "c0 mu0 f r I A L t sigma mur", positive=True
    )
    eps0_s = 1 / (mu0_s * c0_s**2)
    eta0_s = sp.sqrt(mu0_s / eps0_s)
    k_s = 2 * sp.pi * f_s / c0_s

    c0_v = 299_792_458.0
    mu0_v = 4.0e-7 * math.pi
    subs = {
        c0_s: c0_v,
        mu0_s: mu0_v,
        f_s: 100.0e6,
        r_s: 3.0,
        i_s: 1.0e-3,
        a_s: 1.0e-4,
        l_s: 0.5,
        t_s: 1.0e-3,
        sig_s: 3.5e7,
        mur_s: 1.0,
    }

    # B53 loop & dipole
    e_loop_sym = float((eta0_s * k_s**2 * a_s * i_s / (4 * sp.pi * r_s)).subs(subs).evalf())
    db_loop_sym = 20.0 * math.log10(e_loop_sym * 1.0e6)
    db_loop_num = compute_emc_radiated_e_dbuv_m(
        "loop", 100.0e6, 1.0e-3, 3.0, loop_area_m2=1.0e-4, ground_plane_factor=1.0
    )
    assert math.isclose(db_loop_num, db_loop_sym, abs_tol=1e-11)

    e_dip_sym = float((eta0_s * k_s * l_s * i_s / (4 * sp.pi * r_s)).subs(subs).evalf())
    db_dip_sym = 20.0 * math.log10(e_dip_sym * 1.0e6)
    db_dip_num = compute_emc_radiated_e_dbuv_m(
        "dipole", 100.0e6, 1.0e-3, 3.0, dipole_len_m=0.5, ground_plane_factor=1.0
    )
    assert math.isclose(db_dip_num, db_dip_sym, abs_tol=1e-11)

    # B54 LISN conducted voltage
    v_lisn_num = compute_lisn_conducted_dbuv(1.0e-4, z_lisn_ohm=50.0, filter_il_db=20.0)
    v_lisn_sym = 20.0 * math.log10(1.0e-4 * 50.0 * 0.1 * 1.0e6)
    assert math.isclose(v_lisn_num, v_lisn_sym, abs_tol=1e-12)

    # B55 CM cable current (ground plane factor=2 -> coeff = mu0)
    e_lim_v = 10.0 ** ((40.0 - 120.0) / 20.0)
    i_max_sym = float((e_lim_v * r_s / (mu0_s * f_s * l_s)).subs(subs).evalf())
    i_max_num = compute_max_common_mode_current_a(40.0, 100.0e6, 0.5, 3.0, ground_plane_factor=2.0)
    assert math.isclose(i_max_num, i_max_sym, rel_tol=1e-12)

    # B56 aperture slot SE (oversized >= lambda/2 -> 0 dB; sub-cutoff -> exact formula)
    assert compute_aperture_slot_se_db(1.0e9, 0.2) == 0.0
    lam_v = c0_v / 1.0e9
    se_slot_sym = 20.0 * math.log10(lam_v / (2.0 * 0.015)) + (
        20.0 * math.pi / math.log(10.0)
    ) * (0.002 / 0.015)
    se_slot_num = compute_aperture_slot_se_db(1.0e9, 0.015, thickness_m=0.002)
    assert math.isclose(se_slot_num, se_slot_sym, abs_tol=1e-12)

    # B57 Schelkunoff metallic enclosure SE
    delta_s = 1 / sp.sqrt(sp.pi * f_s * mu0_s * mur_s * sig_s)
    a_db_sym = float(((20 / sp.log(10)) * (t_s / delta_s)).subs(subs).evalf())
    se_tot, r_db, a_db, b_db = compute_schelkunoff_se_db(100.0e6, 1.0e-3, 3.5e7, mu_r=1.0)
    assert math.isclose(a_db, a_db_sym, rel_tol=1e-12)
    assert math.isclose(se_tot, r_db + a_db + b_db, rel_tol=1e-12)
    assert np.isfinite(se_tot) and se_tot > 200.0


def test_b53_to_b57_oos_and_hard_violations_and_version_sync() -> None:
    runner = ContractRunner()
    # Missing preconditions -> honest OUT_OF_SCOPE
    for key in (
        "emc_radiated_emission_dipole",
        "emc_conducted_lisn_emission",
        "emc_common_mode_cable_current",
        "emc_aperture_slot_shielding",
        "esd_metallic_enclosure_se",
    ):
        spec = ContractSpec(
            name=f"oos_{key}",
            device=DeviceCapabilities(passive=True, reciprocal=True, num_ports=1),
            bounds={key: {}},
        )
        rep = runner.run_in_memory(spec, bounds_only=True)
        assert rep.results[0].status == CheckStatus.OUT_OF_SCOPE
        assert rep.exit_code == 0

    # Non-physical conductivity <= 0 -> HARD_VIOLATION (exit_code == 2)
    hv_spec = ContractSpec(
        name="hv_schelkunoff",
        device=DeviceCapabilities(passive=True, reciprocal=True, num_ports=1),
        bounds={
            "esd_metallic_enclosure_se": {
                "freq": "100 MHz",
                "thickness": "1 mm",
                "sigma_s_per_m": -100.0,
                "claimed_se_db": 40.0,
            }
        },
    )
    rep_hv = runner.run_in_memory(hv_spec, bounds_only=True)
    assert rep_hv.exit_code == 2
    assert rep_hv.has_hard_violation is True

    # Negative passive filter insertion loss -> HARD_VIOLATION (exit_code == 2)
    hv_lisn = ContractSpec(
        name="hv_lisn",
        device=DeviceCapabilities(passive=True, reciprocal=True, num_ports=1),
        bounds={
            "emc_conducted_lisn_emission": {
                "noise_current_a": 1.0e-3,
                "filter_il_db": -5.0,
                "limit_dbuv": 60.0,
            }
        },
    )
    assert runner.run_in_memory(hv_lisn, bounds_only=True).exit_code == 2

    # Negative/zero distance raises ValueError directly in pure helper
    with pytest.raises(ValueError):
        compute_emc_radiated_e_dbuv_m("loop", 1e8, 1e-3, 0.0, loop_area_m2=1e-4)

    # Version, rule counts, and byte-identical SKILL.md mirrors
    assert __version__ == "3.0.0rc1"
    cat = RuleCatalogService().summary()
    assert cat["bounds_count"] == 62
    assert cat["core_rf_count"] == 52
    assert cat["rf_system_count"] == 10
    assert cat["metrics_count"] == 26

    s1 = (_REPO_ROOT / "skills" / "rfauto-contract" / "SKILL.md").read_bytes()
    s2 = (_REPO_ROOT / ".agents" / "skills" / "rfauto-contract" / "SKILL.md").read_bytes()
    assert s1 == s2
    assert hashlib.sha256(s1).hexdigest()
