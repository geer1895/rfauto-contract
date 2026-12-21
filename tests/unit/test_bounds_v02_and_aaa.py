"""Iter 2 tests: 12 RF-Bounds rules, AAA hidden-notch detector, and mixed-mode S4P."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from rfauto_contract.bounds import (
    compute_3port_reflection_sum_bound,
    compute_chu_q,
    compute_exact_rlc_fbw,
    compute_max_aperture_gain_dbi,
    compute_max_fbw,
    compute_max_grating_free_spacing_m,
    compute_pa_drain_efficiency_ceiling,
    compute_passive_loss_noise_factor,
    compute_rozanov_min_thickness_m,
    compute_two_port_invariants,
    create_default_bound_registry,
)
from rfauto_contract.checks import check_undersampling, evaluate_spec_rule
from rfauto_contract.core.enums import CheckStatus, ComparisonOp
from rfauto_contract.core.models import ContractSpec, NetworkData, SpecRuleConfig
from rfauto_contract.io import write_touchstone


def test_singularity_free_mason_u_at_s12_zero() -> None:
    """Ideal unilateralized transistor (S12 == 0) must yield finite positive U with zero NaN."""
    s = np.array(
        [[[0.4 + 0.1j, 0.0 + 0.0j], [3.5 - 0.5j, 0.3 - 0.2j]]], dtype=np.complex128
    )
    inv = compute_two_port_invariants(s)
    u = float(inv["mason_u_lin"][0])
    den = (
        1.0
        - abs(s[0, 0, 0]) ** 2
        - abs(s[0, 1, 1]) ** 2
        + abs(s[0, 0, 0] * s[0, 1, 1]) ** 2
    )
    expected = abs(s[0, 1, 0]) ** 2 / den
    assert math.isfinite(u) and u > 0.0
    assert math.isclose(u, expected, rel_tol=1e-12)


def test_takagi_3port_asymmetric_and_absorptive_guards(tmp_path: Path) -> None:
    reg = create_default_bound_registry()
    assert math.isclose(compute_3port_reflection_sum_bound(1.0), 1.0)
    assert math.isclose(compute_3port_reflection_sum_bound(0.5), 0.0)

    # Asymmetric lossless 3-port: S11=-15 dB, S22=-15 dB, S33=-15 dB => sum=0.533 < 1.0 FAIL
    c_fail = ContractSpec.model_validate(
        {
            "schema_version": "0.1",
            "name": "3port asym fail",
            "device": {"passive": True, "reciprocal": True, "num_ports": 3},
            "bounds": {
                "lossless_reciprocal_3port": {
                    "lossless_ideal": True,
                    "target_s11_db": -15.0,
                    "target_s22_db": -15.0,
                    "target_s33_db": -15.0,
                }
            },
        }
    )
    assert reg.evaluate_all(c_fail, tmp_path)[0].status == CheckStatus.FAIL

    # Wilkinson with internal_absorptive_elements=True -> OUT_OF_SCOPE (zero false positive)
    c_wilk = ContractSpec.model_validate(
        {
            "schema_version": "0.1",
            "name": "Wilkinson",
            "device": {"passive": True, "reciprocal": True, "num_ports": 3},
            "bounds": {
                "lossless_reciprocal_3port": {
                    "lossless_ideal": True,
                    "internal_absorptive_elements": True,
                    "all_ports_matched": True,
                }
            },
        }
    )
    assert reg.evaluate_all(c_wilk, tmp_path)[0].status == CheckStatus.OUT_OF_SCOPE


def test_chu_external_matching_4x_and_low_q_exact_rlc() -> None:
    q = compute_chu_q(0.5, dual_mode=False)
    gamma = 1.0 / 3.0  # VSWR = 2.0
    fbw_unmatched = compute_max_fbw(q, efficiency=1.0, max_gamma=gamma, matching_stages="none")
    fbw_bf = compute_max_fbw(q, efficiency=1.0, max_gamma=gamma, matching_stages="multi_stage")
    assert fbw_bf > 3.5 * fbw_unmatched

    # Low Q=0.5 exact RLC arithmetic FBW must be strictly lower than Yaghjian-Best approx.
    yb_approx = (2.0 * gamma) / (0.5 * math.sqrt(1.0 - gamma**2))
    exact_rlc = compute_exact_rlc_fbw(0.5, max_gamma=gamma)
    assert exact_rlc < yb_approx


def test_cryogenic_friis_15k(tmp_path: Path) -> None:
    f_15k = compute_passive_loss_noise_factor(1.0, physical_temp_k=15.0)
    f_290k = compute_passive_loss_noise_factor(1.0, physical_temp_k=290.0)
    assert 1.0 < f_15k < f_290k

    reg = create_default_bound_registry()
    spec = ContractSpec.model_validate(
        {
            "schema_version": "0.1",
            "name": "Cryo LNA 15K",
            "device": {"passive": False, "reciprocal": False, "num_ports": 2},
            "bounds": {
                "friis_noise": {
                    "physical_temp_k": 15.0,
                    "pre_loss_db": 1.0,
                    "stage1_nf_min_db": 0.2,
                    "target_system_nf_db": 0.5,
                }
            },
        }
    )
    res = reg.evaluate_all(spec, tmp_path)[0]
    assert res.status == CheckStatus.PASS


def test_bounds_b8_to_b12_corpus(tmp_path: Path) -> None:
    reg = create_default_bound_registry()

    # B8: Foster reactance theorem on lossless capacitor (decreasing phase => PASS)
    f = np.linspace(1e9, 5e9, 51)
    s_cap = (1.0 / (1j * 2 * np.pi * f * 1e-12) - 50.0) / (
        1.0 / (1j * 2 * np.pi * f * 1e-12) + 50.0
    )
    p_cap = write_touchstone(
        NetworkData(freq_hz=f, s=s_cap[:, None, None], z0=np.array([50.0], dtype=np.complex128)),
        tmp_path / "cap.s1p",
    )
    p_bad_foster = write_touchstone(
        NetworkData(
            freq_hz=f,
            s=np.exp(+1j * 2 * np.pi * f * 0.2e-9)[:, None, None],
            z0=np.array([50.0], dtype=np.complex128),
        ),
        tmp_path / "bad_foster.s1p",
    )
    assert reg.evaluate_all(
        ContractSpec.model_validate(
            {
                "schema_version": "0.1",
                "name": "Foster ok",
                "device": {"passive": True, "reciprocal": True, "num_ports": 1},
                "bounds": {"foster_reactance": {"lossless": True, "load_sparam": p_cap.name}},
            }
        ),
        tmp_path,
    )[0].status == CheckStatus.PASS
    assert reg.evaluate_all(
        ContractSpec.model_validate(
            {
                "schema_version": "0.1",
                "name": "Foster fail",
                "device": {"passive": True, "reciprocal": True, "num_ports": 1},
                "bounds": {
                    "foster_reactance": {"lossless": True, "load_sparam": p_bad_foster.name}
                },
            }
        ),
        tmp_path,
    )[0].status == CheckStatus.FAIL

    # B9: Rozanov absorber thickness-bandwidth bound (10 dB over 2-18 GHz => ~7.8 mm min)
    d_min = compute_rozanov_min_thickness_m(2e9, 18e9, -10.0, mu_static=1.0)
    assert 0.007 < d_min < 0.009
    assert reg.evaluate_all(
        ContractSpec.model_validate(
            {
                "schema_version": "0.1",
                "name": "Rozanov fail",
                "device": {"passive": True, "reciprocal": True, "num_ports": 1},
                "bounds": {
                    "rozanov_absorber": {
                        "metal_backed": True,
                        "normal_incidence": True,
                        "mu_static": 1.0,
                        "f_low": "2 GHz",
                        "f_high": "18 GHz",
                        "thickness": "1 mm",
                        "target_reflection_db": "-10 dB",
                    }
                },
            }
        ),
        tmp_path,
    )[0].status == CheckStatus.FAIL

    # B10: Aperture gain & highest-frequency grating lobe spacing
    assert compute_max_aperture_gain_dbi(0.01, 10e9) > 20.0
    d_max = compute_max_grating_free_spacing_m(30e9, 60.0)
    assert math.isclose(d_max, (299792458.0 / 30e9) / (1.0 + math.sin(math.radians(60.0))))
    assert reg.evaluate_all(
        ContractSpec.model_validate(
            {
                "schema_version": "0.1",
                "name": "Grating fail",
                "device": {"passive": True, "reciprocal": True, "num_ports": 1},
                "bounds": {
                    "aperture_array": {
                        "element_spacing": "8 mm",
                        "f_max": "30 GHz",
                        "max_scan_deg": 60.0,
                    }
                },
            }
        ),
        tmp_path,
    )[0].status == CheckStatus.FAIL

    # B11: MIMO ECC guard warns on lossy antenna (eta = 0.50 < 0.90)
    ecc_res = reg.evaluate_all(
        ContractSpec.model_validate(
            {
                "schema_version": "0.1",
                "name": "MIMO ECC lossy",
                "device": {"passive": True, "reciprocal": True, "num_ports": 2},
                "bounds": {
                    "mimo_tarc_ecc": {
                        "check_s_param_ecc": True,
                        "radiation_efficiency": 0.50,
                    }
                },
            }
        ),
        tmp_path,
    )[0]
    assert ecc_res.status == CheckStatus.WARN
    assert ecc_res.details["reason_code"] == "LOSSY_ECC_SPARAM_INVALID"

    # B12: PA efficiency ceiling (Class A = 50%, Class B = 78.54%, Class F 3rd = 75%)
    assert math.isclose(compute_pa_drain_efficiency_ceiling("class_a"), 0.50)
    assert math.isclose(compute_pa_drain_efficiency_ceiling("class_b"), math.pi / 4.0)
    assert math.isclose(compute_pa_drain_efficiency_ceiling("class_f_3rd"), 0.75)
    assert reg.evaluate_all(
        ContractSpec.model_validate(
            {
                "schema_version": "0.1",
                "name": "PA Class B fail",
                "device": {"passive": False, "reciprocal": False, "num_ports": 2},
                "bounds": {
                    "pa_efficiency": {
                        "pa_mode": "class_b",
                        "target_drain_efficiency": "85%",
                    }
                },
            }
        ),
        tmp_path,
    )[0].status == CheckStatus.FAIL


def test_aaa_detrended_long_line_and_hidden_q300_notch() -> None:
    """3.2 ns line + -60 dB noise passes; Q=300 notch centered between samples is caught."""
    rng = np.random.default_rng(99)
    freqs = np.arange(2.0e9, 8.05e9, 0.1e9)  # 100 MHz step -> 5.15 GHz is exact midpoint!
    tau = 3.2e-9  # -115.2 deg/step uniform phase advance
    sigma = 10.0 ** (-60.0 / 20.0)
    noise = (rng.normal(scale=sigma / math.sqrt(2.0), size=freqs.size)
             + 1j * rng.normal(scale=sigma / math.sqrt(2.0), size=freqs.size))

    s_clean = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s_clean[:, 1, 0] = 0.9 * np.exp(-1j * 2.0 * np.pi * freqs * tau) + noise
    s_clean[:, 0, 1] = s_clean[:, 1, 0]
    net_clean = NetworkData(
        freq_hz=freqs, s=s_clean, z0=np.array([50.0, 50.0], dtype=np.complex128)
    )
    res_clean = check_undersampling(net_clean, noise_floor=sigma)
    assert res_clean.status == CheckStatus.PASS

    # Inject hidden Q=300 notch at f0 = 5.15 GHz (exact midpoint between 5.10 and 5.20 GHz)
    f0 = 5.15e9
    q_notch = 300.0
    notch = 1.0 - 0.95 / (1.0 + 1j * q_notch * (freqs / f0 - f0 / freqs))
    s_notch = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s_notch[:, 1, 0] = 0.9 * np.exp(-1j * 2.0 * np.pi * freqs * tau) * notch + noise
    s_notch[:, 0, 1] = s_notch[:, 1, 0]
    net_notch = NetworkData(
        freq_hz=freqs, s=s_notch, z0=np.array([50.0, 50.0], dtype=np.complex128)
    )
    res_notch = check_undersampling(net_notch, noise_floor=sigma)
    assert res_notch.status == CheckStatus.WARN
    assert res_notch.details["aaa_intergrid_gap"] > 0.05


def test_mixed_mode_s4p_assertions() -> None:
    """Differential pair thru must yield Sdd21 ~ 0 dB and Scd21 << -40 dB."""
    freqs = np.linspace(1e9, 5e9, 21)
    s = np.zeros((21, 4, 4), dtype=np.complex128)
    # Pair 1: (1, 3), Pair 2: (2, 4) -> ideal symmetric differential thru
    s[:, 1, 0] = 0.9
    s[:, 0, 1] = 0.9
    s[:, 3, 2] = 0.9
    s[:, 2, 3] = 0.9
    net = NetworkData(freq_hz=freqs, s=s, z0=np.full(4, 50.0, dtype=np.complex128))
    pairs = [(1, 3), (2, 4)]

    r_sdd = evaluate_spec_rule(
        net,
        SpecRuleConfig(
            id="sdd21", metric="sdd_db", port_out=2, port_in=1,
            band=("1 GHz", "5 GHz"), op=ComparisonOp.GE, limit="-1.5 dB",
        ),
        differential_pairs=pairs,
    )
    assert r_sdd.status == CheckStatus.PASS
    assert r_sdd.measured is not None and abs(r_sdd.measured - 20 * math.log10(0.9)) < 1e-6

    r_scd = evaluate_spec_rule(
        net,
        SpecRuleConfig(
            id="scd21", metric="scd_db", port_out=2, port_in=1,
            band=("1 GHz", "5 GHz"), op=ComparisonOp.LE, limit="-40 dB",
        ),
        differential_pairs=pairs,
    )
    assert r_scd.status == CheckStatus.PASS
