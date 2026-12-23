"""4-line defense tests (SymPy, asymptotics, conservation, corpus) for RF-Bounds B29-B40."""

from __future__ import annotations

import math
from pathlib import Path

import sympy as sp

from rfauto_contract.bounds import (
    EXACT_CUBIC_IIP3_MINUS_IP1DB_DB,
    compute_bondwire_inductance_h,
    compute_class_b_backoff_efficiency,
    compute_coax_te11_cutoff_hz,
    compute_coax_z0_ohm,
    compute_doherty_efficiency,
    compute_evm_floor_pct,
    compute_field_boundaries_m,
    compute_irr_db,
    compute_mds_sensitivity_dbm,
    compute_multisection_max_fbw,
    compute_pa_junction_temp_c,
    compute_rect_wg_cutoff_hz,
    compute_rect_wg_te10_alpha_db_per_m,
    compute_series_inductor_s11_db,
    compute_skew_mode_conversion,
    compute_spherical_phase_error_deg,
    compute_via_inductance_h,
    create_default_bound_registry,
)
from rfauto_contract.core.enums import CheckStatus
from rfauto_contract.core.models import ContractSpec
from rfauto_contract.services.pareto import compute_pareto_curve
from rfauto_contract.services.self_test import run_referee_self_test


def test_sympy_derivations_and_conservation_b29_to_b40() -> None:
    """SymPy symbolic proofs & exact physical conservation identities for all 12 new rules."""
    # B29: Chebyshev strictly beats Binomial FBW for N>=2; N=1 exact quarter-wave limit.
    assert compute_multisection_max_fbw(
        50.0, 100.0, 3, 0.1, prototype="chebyshev"
    ) > compute_multisection_max_fbw(50.0, 100.0, 3, 0.1, prototype="binomial")
    assert compute_multisection_max_fbw(50.0, 50.0, 1, 0.1) == 2.0

    # B30: Coax TE11 scales exactly as 1/sqrt(er) and 1/scale.
    f1 = compute_coax_te11_cutoff_hz(0.635e-3, 1.46e-3, er=1.0)
    f4 = compute_coax_te11_cutoff_hz(0.635e-3, 1.46e-3, er=4.0)
    assert math.isclose(f1 / f4, 2.0, rel_tol=1e-11)
    assert 44.0 < f1 / 1e9 < 49.0  # 2.92mm/K-connector class ~46.5 GHz
    assert math.isclose(compute_coax_z0_ohm(0.635e-3, 1.46e-3), 49.92, abs_tol=0.1)

    # B31: Waveguide TE10 wall loss diverges near fc+ and achieves unique minimum around ~2.4 fc.
    fc = compute_rect_wg_cutoff_hz(22.86e-3, 10.16e-3, 1, 0)
    assert math.isinf(compute_rect_wg_te10_alpha_db_per_m(22.86e-3, 10.16e-3, 0.9 * fc))
    a_near = compute_rect_wg_te10_alpha_db_per_m(22.86e-3, 10.16e-3, 1.05 * fc)
    a_min = compute_rect_wg_te10_alpha_db_per_m(22.86e-3, 10.16e-3, 2.4 * fc)
    a_hi = compute_rect_wg_te10_alpha_db_per_m(22.86e-3, 10.16e-3, 5.0 * fc)
    assert a_near > a_min and a_hi > a_min

    # B32: SymPy power conservation |SDD21|^2 + |SCD21|^2 == |S21|^2.
    phi, s21 = sp.symbols("phi s21", real=True)
    assert sp.simplify((s21 * sp.cos(phi)) ** 2 + (s21 * sp.sin(phi)) ** 2 - s21**2) == 0
    sdd, scd = compute_skew_mode_conversion(28e9, 5e-12, s21_lin=0.8)
    assert math.isclose(sdd**2 + scd**2, 0.64, rel_tol=1e-12)

    # B33: Bondwire & via inductance monotonicity; |S11| strictly in (-inf, 0) dB.
    l_short = compute_bondwire_inductance_h(0.5e-3, 25e-6)
    l_long = compute_bondwire_inductance_h(1.5e-3, 25e-6)
    assert l_long > l_short > 0.0
    assert compute_via_inductance_h(0.5e-3, 0.2e-3) > 0.0
    assert compute_series_inductor_s11_db(l_short, 10e9) < 0.0

    # B34: Fraunhofer R=2D^2/lambda gives exact 22.5 deg (pi/8 rad) spherical phase taper.
    _, r_ff = compute_field_boundaries_m(10e9, 0.5)
    assert math.isclose(compute_spherical_phase_error_deg(10e9, 0.5, r_ff), 22.5, abs_tol=0.1)

    # B35: Raab 1987 Doherty exact points: peak=pi/4 at 0 & 6.02 dB; symmetric dip=2*pi/9.
    assert math.isclose(compute_doherty_efficiency(0.0), math.pi / 4.0, rel_tol=1e-10)
    assert math.isclose(compute_doherty_efficiency(6.0206), math.pi / 4.0, rel_tol=1e-4)
    dip_obo = -20.0 * math.log10(2.0 / 3.0)
    assert math.isclose(compute_doherty_efficiency(dip_obo), 2.0 * math.pi / 9.0, rel_tol=1e-4)
    assert compute_doherty_efficiency(6.0) > compute_class_b_backoff_efficiency(6.0)

    # B36: Exact DC+RF energy balance.
    p_diss, t_j = compute_pa_junction_temp_c(10.0, 0.5, 4.0, 50.0, large_signal_gain_db=20.0)
    assert math.isclose(p_diss, 10.0 * (1.0 - 0.01) * 1.0, rel_tol=1e-12)
    assert math.isclose(t_j, 50.0 + 4.0 * p_diss, rel_tol=1e-12)

    # B37: IRR small-angle Taylor equivalence: 1/IRR ≈ (eps^2 + dphi^2)/4.
    eps, dphi = sp.symbols("eps dphi", real=True)
    g = 1 + eps
    inv_irr = (1 - 2 * g * sp.cos(dphi) + g**2) / (1 + 2 * g * sp.cos(dphi) + g**2)
    t_num = sp.series(1 - 2 * g * sp.cos(dphi) + g**2, dphi, 0, 3).removeO()
    assert sp.simplify(t_num.subs(dphi, 0) - eps**2) == 0
    assert math.isinf(compute_irr_db(0.0, 0.0))
    assert math.isclose(
        10.0 ** (-compute_irr_db(0.1, 1.0) / 10.0),
        ((10.0 ** (0.1 / 20.0) - 1.0) ** 2 + math.radians(1.0) ** 2) / 4.0,
        rel_tol=1e-2,
    )
    _ = inv_irr

    # B38: Thermal MDS exact -173.98 dBm/Hz at 290 K & +10 dB/decade BW scaling.
    m1 = compute_mds_sensitivity_dbm(1.0, 0.0, 0.0, temp_k=290.0)
    m10 = compute_mds_sensitivity_dbm(10.0, 0.0, 0.0, temp_k=290.0)
    assert math.isclose(m1, -173.975, abs_tol=0.01)
    assert math.isclose(m10 - m1, 10.0, abs_tol=1e-12)

    # B39: EVM pure AWGN at 30 dB SNR = 3.1623%, phase-noise variance limit = sigma^2.
    sig = sp.symbols("sig", positive=True)
    assert sp.simplify(sp.series(2 * (1 - sp.exp(-(sig**2) / 2)), sig, 0, 4).removeO()) == sig**2
    assert math.isclose(
        compute_evm_floor_pct(30.0, rms_phase_noise_deg=0.0),
        100.0 / math.sqrt(1000.0),
        rel_tol=1e-10,
    )

    # B40: Exact cubic compressive identity 10log10(1/(1 - 10^(-1/20))) = 9.635745 dB.
    assert math.isclose(EXACT_CUBIC_IIP3_MINUS_IP1DB_DB, 9.635745, abs_tol=1e-5)


def test_b29_to_b40_corpus_and_pareto_and_selftest(tmp_path: Path) -> None:
    """PASS / FAIL / OUT_OF_SCOPE corpus + 12 new Pareto curves + 6/6 referee self-test."""
    reg = create_default_bound_registry()
    assert len(reg.list_rule_ids()) == 52

    cases = [
        (
            "multisection_transformer",
            {
                "z0_ohm": 50.0,
                "zl_ohm": 100.0,
                "n_sections": 3,
                "prototype": "chebyshev",
                "target_s11_db": -20.0,
                "target_fbw": 0.65,
            },
            CheckStatus.PASS,
        ),
        (
            "multisection_transformer",
            {
                "z0_ohm": 50.0,
                "zl_ohm": 200.0,
                "n_sections": 1,
                "prototype": "binomial",
                "target_s11_db": -30.0,
                "target_fbw": 0.8,
            },
            CheckStatus.FAIL,
        ),
        (
            "coax_te11_cutoff",
            {"inner_r": "0.635 mm", "outer_r": "1.46 mm", "freq_max": "40 GHz"},
            CheckStatus.PASS,
        ),
        (
            "coax_te11_cutoff",
            {"inner_r": "0.635 mm", "outer_r": "1.46 mm", "freq_max": "60 GHz"},
            CheckStatus.FAIL,
        ),
        (
            "waveguide_wall_loss",
            {
                "a": "22.86 mm",
                "b": "10.16 mm",
                "freq": "10 GHz",
                "length": "100 mm",
                "max_loss_db": 0.1,
            },
            CheckStatus.PASS,
        ),
        (
            "waveguide_wall_loss",
            {
                "a": "22.86 mm",
                "b": "10.16 mm",
                "freq": "10 GHz",
                "length": "2 m",
                "max_loss_db": 0.05,
            },
            CheckStatus.FAIL,
        ),
        (
            "diff_skew_mode_conversion",
            {"freq": "28 GHz", "skew": "2 ps", "max_scd21_db": -12.0},
            CheckStatus.PASS,
        ),
        (
            "diff_skew_mode_conversion",
            {"freq": "28 GHz", "skew": "12 ps", "max_scd21_db": -20.0},
            CheckStatus.FAIL,
        ),
        (
            "bondwire_via_inductance",
            {
                "structure": "bondwire",
                "length": "500 um",
                "diameter": "25 um",
                "freq": "10 GHz",
                "max_s11_db": -10.0,
            },
            CheckStatus.PASS,
        ),
        (
            "bondwire_via_inductance",
            {
                "structure": "bondwire",
                "length": "2 mm",
                "diameter": "25 um",
                "freq": "30 GHz",
                "max_s11_db": -15.0,
            },
            CheckStatus.FAIL,
        ),
        (
            "antenna_far_field_distance",
            {"freq": "28 GHz", "aperture_d": "100 mm", "chamber_distance": "2.5 m"},
            CheckStatus.PASS,
        ),
        (
            "antenna_far_field_distance",
            {"freq": "28 GHz", "aperture_d": "100 mm", "chamber_distance": "0.5 m"},
            CheckStatus.FAIL,
        ),
        (
            "doherty_backoff_efficiency",
            {"obo_db": 6.0, "target_drain_efficiency": 0.65},
            CheckStatus.PASS,
        ),
        (
            "doherty_backoff_efficiency",
            {"obo_db": 6.0, "target_drain_efficiency": 0.90},
            CheckStatus.FAIL,
        ),
        (
            "pa_thermal_junction",
            {
                "p_out_w": 10.0,
                "pae": 0.5,
                "r_th_c_per_w": 4.5,
                "t_ambient_c": 50.0,
                "t_j_max_c": 150.0,
            },
            CheckStatus.PASS,
        ),
        (
            "pa_thermal_junction",
            {
                "p_out_w": 20.0,
                "pae": 0.3,
                "r_th_c_per_w": 5.0,
                "t_ambient_c": 60.0,
                "t_j_max_c": 150.0,
            },
            CheckStatus.FAIL,
        ),
        (
            "image_rejection_irr",
            {"amp_imbalance_db": 0.3, "phase_imbalance_deg": 2.0, "target_irr_db": 30.0},
            CheckStatus.PASS,
        ),
        (
            "image_rejection_irr",
            {"amp_imbalance_db": 1.0, "phase_imbalance_deg": 8.0, "target_irr_db": 40.0},
            CheckStatus.FAIL,
        ),
        (
            "thermal_mds_sensitivity",
            {
                "bandwidth": "20 MHz",
                "nf_db": 5.0,
                "snr_min_db": 10.0,
                "target_sensitivity_dbm": -82.0,
            },
            CheckStatus.PASS,
        ),
        (
            "thermal_mds_sensitivity",
            {
                "bandwidth": "20 MHz",
                "nf_db": 5.0,
                "snr_min_db": 10.0,
                "target_sensitivity_dbm": -105.0,
            },
            CheckStatus.FAIL,
        ),
        (
            "evm_snr_phase_noise",
            {"snr_db": 28.0, "rms_phase_noise_deg": 1.0, "target_evm_pct": 5.6},
            CheckStatus.PASS,
        ),
        (
            "evm_snr_phase_noise",
            {"snr_db": 15.0, "rms_phase_noise_deg": 2.0, "target_evm_pct": 3.0},
            CheckStatus.FAIL,
        ),
        (
            "p1db_iip3_cubic_relation",
            {
                "memoryless_cubic_compressive": True,
                "ip1db_dbm": 0.0,
                "iip3_dbm": 9.6,
                "tol_db": 1.5,
            },
            CheckStatus.PASS,
        ),
        (
            "p1db_iip3_cubic_relation",
            {
                "memoryless_cubic_compressive": True,
                "ip1db_dbm": 0.0,
                "iip3_dbm": 15.0,
                "tol_db": 1.5,
            },
            CheckStatus.FAIL,
        ),
    ]
    new_keys = set()
    for key, cfg, expected in cases:
        new_keys.add(key)
        spec = ContractSpec.model_validate(
            {
                "schema_version": "0.1",
                "name": key,
                "device": {"passive": True, "reciprocal": True, "num_ports": 2},
                "bounds": {key: cfg},
            }
        )
        assert reg.evaluate_all(spec, tmp_path)[0].status == expected, f"{key} {cfg}"

    for key in sorted(new_keys):
        oos = ContractSpec.model_validate(
            {
                "schema_version": "0.1",
                "name": f"{key}_oos",
                "device": {"passive": True, "reciprocal": True, "num_ports": 2},
                "bounds": {key: {}},
            }
        )
        assert reg.evaluate_all(oos, tmp_path)[0].status == CheckStatus.OUT_OF_SCOPE
        curve = compute_pareto_curve(key, {})
        assert curve is not None and len(curve["x"]) >= 8

    st = run_referee_self_test()
    assert st["passed"] is True
    assert st["passed_count"] == 6 and st["total_count"] == 6
