"""SymPy symbolic checks + HOLDS/VIOLATED/OUT_OF_SCOPE corpus for RF-Bounds B19-B28."""

from __future__ import annotations

import math
from pathlib import Path

import sympy as sp

from rfauto_contract.bounds import create_default_bound_registry
from rfauto_contract.bounds.adc_enob import compute_adc_enob_ceiling
from rfauto_contract.bounds.balun_cmrr import compute_balun_cmrr_db
from rfauto_contract.bounds.cavity_q import compute_cyl_tm010_qu, compute_rect_te101_qu
from rfauto_contract.bounds.iip3_sfdr import compute_cascaded_iip3_dbm, compute_sfdr_db
from rfauto_contract.bounds.microstrip_mode import (
    compute_microstrip_eps_eff,
    compute_microstrip_higher_mode_cutoffs_hz,
)
from rfauto_contract.bounds.mimo_capacity import (
    compute_mimo_jensen_upper_bound_bps,
    compute_mimo_svd_capacity_bps,
)
from rfauto_contract.bounds.phase_noise_jitter import (
    compute_leeson_phase_noise_dbc_hz,
    integrate_phase_noise_to_jitter_s,
)
from rfauto_contract.bounds.power_breakdown import (
    compute_coax_max_power_w,
    compute_rect_wg_te10_max_power_w,
)
from rfauto_contract.bounds.radar_range import compute_radar_rx_power_dbm
from rfauto_contract.bounds.waveguide_cutoff import (
    compute_circ_wg_cutoff_hz,
    compute_rect_wg_cutoff_hz,
)
from rfauto_contract.core.enums import CheckStatus
from rfauto_contract.core.models import ContractSpec


def test_sympy_coax_optimal_ratio_and_radar_scaling() -> None:
    """SymPy: d/da [a^2 ln(b/a)] = 0 => b/a = exp(1/2) (~30 Ohm peak power coax)."""
    a, b = sp.symbols("a b", positive=True)
    p_expr = a**2 * sp.log(b / a)
    sol = sp.solve(sp.diff(p_expr, a), a)
    assert len(sol) == 1
    ratio = float((b / sol[0]).evalf())
    assert math.isclose(ratio, math.exp(0.5), rel_tol=1e-12)
    z0_opt = 60.0 * math.log(ratio)
    assert math.isclose(z0_opt, 30.0, abs_tol=1e-9)

    # Coax numeric peak power check: optimal inner radius maximizes P_max.
    outer = 5e-3
    p_opt = compute_coax_max_power_w(outer / math.exp(0.5), outer, 3e6)
    p_lo = compute_coax_max_power_w(outer / 2.5, outer, 3e6)
    p_hi = compute_coax_max_power_w(outer / 1.2, outer, 3e6)
    assert p_opt > p_lo and p_opt > p_hi

    # Radar R^-4 scaling: doubling range drops received power by exactly 12.041 dB.
    pr1 = compute_radar_rx_power_dbm(10e9, 1000.0, 30.0, 20.0, 20.0, 1.0)
    pr2 = compute_radar_rx_power_dbm(10e9, 2000.0, 30.0, 20.0, 20.0, 1.0)
    assert math.isclose(pr1 - pr2, 40.0 * math.log10(2.0), abs_tol=1e-9)


def test_b19_to_b28_numeric_identities_and_corpus(tmp_path: Path) -> None:
    reg = create_default_bound_registry()
    assert len(reg.list_rule_ids()) == 57

    # B19: zero imbalance => inf CMRR; imbalance lowers CMRR cleanly.
    assert math.isinf(compute_balun_cmrr_db(0.0, 0.0))
    assert 20.0 < compute_balun_cmrr_db(0.5, 5.0) < 30.0

    # B20: WR-90 (22.86 x 10.16 mm) TE10 cutoff ~ 6.557 GHz, TE20 ~ 13.11 GHz.
    fc_wr90 = compute_rect_wg_cutoff_hz(22.86e-3, 10.16e-3, 1, 0)
    assert math.isclose(fc_wr90 / 1e9, 6.557, abs_tol=0.01)
    assert compute_circ_wg_cutoff_hz(10e-3, 1, 1, mode_type="TE") < compute_circ_wg_cutoff_hz(
        10e-3, 0, 1, mode_type="TM"
    )

    # B21: Hammerstad eps_eff bounded strictly in (1, er).
    eps = compute_microstrip_eps_eff(1.8, 3.5)
    assert 1.0 < eps < 3.5
    f_t, f_te1 = compute_microstrip_higher_mode_cutoffs_hz(1e-3, 0.5e-3, 3.5)
    assert f_t > 10e9 and f_te1 > 10e9

    # B22: Leeson floor rises as offset approaches carrier; jitter positive.
    assert compute_leeson_phase_noise_dbc_hz(
        10e9, 1e3, 100.0, 0.0
    ) > compute_leeson_phase_noise_dbc_hz(10e9, 1e6, 100.0, 0.0)
    assert integrate_phase_noise_to_jitter_s(1e9, [1e3, 1e4, 1e6], [-110, -120, -140]) > 0.0

    # B23: Cascaded IIP3 & SFDR.
    iip3 = compute_cascaded_iip3_dbm(
        [{"gain_db": 15.0, "iip3_dbm": 0.0}, {"gain_db": 0.0, "iip3_dbm": 5.0}]
    )
    assert iip3 < -5.0
    assert math.isclose(compute_sfdr_db(10.0, -110.0), 80.0, abs_tol=1e-9)

    # B25: Jensen upper bound >= SVD capacity for equal Frobenius norm.
    sv = [2.0, 0.5]
    c_svd = compute_mimo_svd_capacity_bps(20e6, 15.0, sv, 2)
    c_jen = compute_mimo_jensen_upper_bound_bps(20e6, 15.0, 2, 2, sum(x * x for x in sv))
    assert c_jen >= c_svd - 1e-6

    # B26: Cavity Qu rises with higher conductivity.
    assert compute_rect_te101_qu(0.02, 0.01, 0.02, sigma_s_per_m=6e7) > compute_rect_te101_qu(
        0.02, 0.01, 0.02, sigma_s_per_m=1e7
    )
    assert compute_cyl_tm010_qu(0.01, 0.01) > 1000.0

    # B27: Waveguide power handling below cutoff is 0.
    assert compute_rect_wg_te10_max_power_w(22.86e-3, 10.16e-3, 5e9, 3e6) == 0.0
    assert compute_rect_wg_te10_max_power_w(22.86e-3, 10.16e-3, 10e9, 3e6) > 100_000.0

    # B28: ENOB strictly bounded by nominal bits.
    _, _, enob = compute_adc_enob_ceiling(14.0, 100e6, 1e-12)
    assert enob < 14.0

    # Evaluate all 10 rules through registry (PASS / FAIL / OUT_OF_SCOPE).
    cases = [
        (
            "balun_cmrr",
            {"amp_imbalance_db": 0.5, "phase_imbalance_deg": 5.0, "target_cmrr_db": 40},
            CheckStatus.FAIL,
        ),
        (
            "balun_cmrr",
            {"amp_imbalance_db": 0.1, "phase_imbalance_deg": 1.0, "target_cmrr_db": 25},
            CheckStatus.PASS,
        ),
        (
            "waveguide_cutoff",
            {"geometry": "rectangular", "a": "22.86 mm", "b": "10.16 mm", "freq": "10 GHz"},
            CheckStatus.PASS,
        ),
        (
            "waveguide_cutoff",
            {"geometry": "rectangular", "a": "22.86 mm", "b": "10.16 mm", "freq": "5 GHz"},
            CheckStatus.FAIL,
        ),
        (
            "microstrip_mode",
            {"freq_max": "5 GHz", "trace_width": "1 mm", "substrate_height": "0.5 mm", "er": 3.5},
            CheckStatus.PASS,
        ),
        (
            "microstrip_mode",
            {"freq_max": "120 GHz", "trace_width": "2 mm", "substrate_height": "1 mm", "er": 4.4},
            CheckStatus.FAIL,
        ),
        (
            "phase_noise",
            {
                "f0": "10 GHz",
                "offset_freq": "100 kHz",
                "q_loaded": 50,
                "p_sig_dbm": 0,
                "target_pn_dbc_hz": -160,
            },
            CheckStatus.FAIL,
        ),
        (
            "phase_noise",
            {
                "f0": "1 GHz",
                "offsets_hz": [1e3, 1e5],
                "dbc_per_hz": [-110, -140],
                "max_jitter": "500 fs",
            },
            CheckStatus.PASS,
        ),
        (
            "iip3_sfdr",
            {"stages": [{"gain_db": 15, "iip3_dbm": 0}], "target_iip3_dbm": 10},
            CheckStatus.FAIL,
        ),
        (
            "iip3_sfdr",
            {"stages": [{"gain_db": 10, "iip3_dbm": 10}], "target_sfdr_db": 70},
            CheckStatus.PASS,
        ),
        (
            "radar_range",
            {
                "freq": "10 GHz",
                "range": "50 km",
                "tx_power_dbm": 30,
                "rcs_m2": 1.0,
                "bandwidth": "10 MHz",
                "target_snr_db": 20,
            },
            CheckStatus.FAIL,
        ),
        (
            "mimo_capacity",
            {
                "bandwidth": "20 MHz",
                "snr_db": 10,
                "n_tx": 2,
                "n_rx": 2,
                "target_rate_bps": 1e9,
            },
            CheckStatus.FAIL,
        ),
        (
            "cavity_q",
            {"geometry": "cylindrical", "radius": "10 mm", "height": "10 mm", "target_qu": 1e6},
            CheckStatus.FAIL,
        ),
        (
            "power_breakdown",
            {
                "geometry": "coax",
                "inner_r": "1 mm",
                "outer_r": "2.3 mm",
                "e_max_v_per_m": 3e6,
                "target_power_w": 1e6,
            },
            CheckStatus.FAIL,
        ),
        (
            "adc_enob",
            {"n_bits": 14, "f_in": "500 MHz", "jitter": "2 ps", "target_enob": 12},
            CheckStatus.FAIL,
        ),
        (
            "adc_enob",
            {"n_bits": 14, "f_in": "50 MHz", "jitter": "100 fs", "target_enob": 10},
            CheckStatus.PASS,
        ),
    ]
    for key, cfg, expected in cases:
        spec = ContractSpec.model_validate(
            {
                "schema_version": "0.1",
                "name": key,
                "device": {"passive": True, "reciprocal": True, "num_ports": 2},
                "bounds": {key: cfg},
            }
        )
        assert reg.evaluate_all(spec, tmp_path)[0].status == expected, f"{key} failed"

        # Empty config must abstain cleanly with OUT_OF_SCOPE.
        oos = ContractSpec.model_validate(
            {
                "schema_version": "0.1",
                "name": f"{key}_oos",
                "device": {"passive": True, "reciprocal": True, "num_ports": 2},
                "bounds": {key: {}},
            }
        )
        assert reg.evaluate_all(oos, tmp_path)[0].status == CheckStatus.OUT_OF_SCOPE
