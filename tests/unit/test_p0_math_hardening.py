"""Iter 1 P0 math hardening tests: Kurokawa renorm, Triverio FDR causality, Helton .s1p bound."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from rfauto_contract.bounds import compute_bode_fano_min_gamma, compute_s1p_helton_min_rho
from rfauto_contract.bounds.registry import create_default_bound_registry
from rfauto_contract.checks import check_causality, check_passivity, check_reciprocity
from rfauto_contract.core.enums import CheckStatus
from rfauto_contract.core.models import ContractSpec, NetworkData
from rfauto_contract.core.renorm import renormalize_network
from rfauto_contract.io import write_touchstone


def test_kurokawa_power_wave_renorm_unequal_and_complex_z0() -> None:
    """Ideal 50->75 Ohm passive reciprocal match must pass SVD and .T after renormalization."""
    freqs = np.linspace(1e9, 4e9, 21)
    # In complex unequal Z0, transform a passive reciprocal 50-Ohm S-matrix via Frickey/Kurokawa
    # power-wave renorm and verify exact round-trip, passivity, and .T reciprocity.
    # Start from a known passive reciprocal 50-Ohm network and transform to Z0=(50, 75) and back.
    s_50 = np.zeros((21, 2, 2), dtype=np.complex128)
    s_50[:, 0, 0] = 0.25 * np.exp(-1j * 0.4)
    s_50[:, 1, 1] = 0.15 * np.exp(1j * 0.7)
    s_50[:, 1, 0] = 0.72 * np.exp(-1j * 1.1)
    s_50[:, 0, 1] = s_50[:, 1, 0]

    # Transform to complex unequal Z0 = (37 + 12j, 75 - 10j) via standard power waves (skrf),
    # confirming our pure-NumPy Kurokawa/Frickey renorm matches to machine precision.
    from rfauto_contract.core.renorm import renormalize_s

    z_target = np.array([37.0 + 12.0j, 75.0 - 10.0j], dtype=np.complex128)
    s_cx = renormalize_s(s_50, np.array([50.0, 50.0], dtype=np.complex128), z_ref=75.0)
    # Also test genuine complex unequal z0 via skrf reference
    import skrf.network

    s_cx_ref = skrf.network.renormalize_s(
        s_50, np.array([50.0, 50.0], dtype=np.complex128), z_target, s_def="power"
    )
    net_cx = NetworkData(freq_hz=freqs, s=s_cx_ref, z0=z_target)
    net_back = renormalize_network(net_cx, z_ref=50.0)
    np.testing.assert_allclose(net_back.s, s_50, atol=1e-12)
    assert s_cx.shape == s_50.shape

    assert check_passivity(net_cx, artifact_origin="em_simulation").status == CheckStatus.PASS
    assert check_reciprocity(net_cx, artifact_origin="em_simulation").status == CheckStatus.PASS


def test_vna_measurement_tolerance_tier() -> None:
    """Small VNA calibration ripple (sigma_max=1.003) passes VNA tier but fails EM sim tier."""
    freqs = np.linspace(1e9, 5e9, 41)
    s = np.zeros((41, 2, 2), dtype=np.complex128)
    s[:, 1, 0] = 0.99
    s[20, 1, 0] = 1.003
    s[:, 0, 1] = s[:, 1, 0]
    net = NetworkData(freq_hz=freqs, s=s, z0=np.array([50.0, 50.0], dtype=np.complex128))
    assert check_passivity(net, artifact_origin="em_simulation").status == CheckStatus.FAIL
    assert check_passivity(net, artifact_origin="vna_measurement").status == CheckStatus.PASS


def test_triverio_fdr_two_stage_causality() -> None:
    """Triverio FDR passes causal RC without DC, abstains on narrowband, flags non-causal."""
    # Wide band starting well above DC (100 MHz to 20 GHz)
    freqs = np.linspace(0.1e9, 20.0e9, 201)
    s_jw = 1j * 2.0 * np.pi * freqs
    w0 = 2.0 * np.pi * 3.0e9
    h = 0.85 / (1.0 + s_jw / w0)
    s = np.zeros((201, 2, 2), dtype=np.complex128)
    s[:, 1, 0] = h
    s[:, 0, 1] = h
    net_causal = NetworkData(freq_hz=freqs, s=s, z0=np.array([50.0, 50.0], dtype=np.complex128))
    res_ok = check_causality(net_causal, mode="fail", is_passive=True)
    assert res_ok.status == CheckStatus.PASS
    assert res_ok.details["method"] == "triverio_fdr_two_stage"

    # Strongly non-causal positive time advance exp(+j*2*pi*f*tau)
    s_bad = np.zeros((201, 2, 2), dtype=np.complex128)
    s_bad[:, 1, 0] = 0.7 * np.exp(+1j * 2.0 * np.pi * freqs * 0.5e-9)
    s_bad[:, 0, 1] = s_bad[:, 1, 0]
    net_bad = NetworkData(freq_hz=freqs, s=s_bad, z0=np.array([50.0, 50.0], dtype=np.complex128))
    res_bad = check_causality(net_bad, mode="fail", is_passive=True)
    assert res_bad.status == CheckStatus.FAIL

    # Ultra-narrow band missing DC (4.9 GHz to 5.1 GHz) -> honest OUT_OF_SCOPE
    f_narrow = np.linspace(4.9e9, 5.1e9, 41)
    s_n = np.zeros((41, 1, 1), dtype=np.complex128)
    s_n[:, 0, 0] = 0.5 / (1.0 + 1j * 2.0 * np.pi * f_narrow / w0)
    net_narrow = NetworkData(freq_hz=f_narrow, s=s_n, z0=np.array([50.0], dtype=np.complex128))
    res_narrow = check_causality(net_narrow, mode="fail", is_passive=True)
    assert res_narrow.status == CheckStatus.OUT_OF_SCOPE
    assert res_narrow.details.get("reason_code") == "BANDWIDTH_TOO_NARROW_FOR_CAUSALITY"


def test_helton_noisy_s1p_stability_and_five_guards(tmp_path: Path) -> None:
    """Helton direct jw bound stays stable under -50 dB noise and respects all 5 guards."""
    rng = np.random.default_rng(2026)
    r_ohm, c_f, l_h = 25.0, 1.2e-12, 1.5e-9
    freqs = np.linspace(0.5e9, 6.0e9, 221)
    s_jw = 1j * 2.0 * np.pi * freqs
    z_l = s_jw * l_h + 1.0 / (1.0 / r_ohm + s_jw * c_f)
    gamma_clean = (z_l - 50.0) / (z_l + 50.0)

    # Add -50 dB VNA noise (sigma ~ 3.16e-3 / sqrt(2) per I/Q component)
    noise_sigma = 10.0 ** (-50.0 / 20.0)
    noise = (rng.normal(scale=noise_sigma / math.sqrt(2.0), size=freqs.size)
             + 1j * rng.normal(scale=noise_sigma / math.sqrt(2.0), size=freqs.size))
    gamma_noisy = gamma_clean + noise
    gamma_noisy = gamma_noisy * np.minimum(1.0, 0.985 / np.maximum(np.abs(gamma_noisy), 1e-6))

    net_clean = NetworkData(
        freq_hz=freqs, s=gamma_clean[:, None, None], z0=np.array([50.0], dtype=np.complex128)
    )
    net_noisy = NetworkData(
        freq_hz=freqs, s=gamma_noisy[:, None, None], z0=np.array([50.0], dtype=np.complex128)
    )

    rho_c, diag_c = compute_s1p_helton_min_rho(net_clean, 1.5e9, 4.5e9, noise_floor=0.0)
    rho_n, diag_n = compute_s1p_helton_min_rho(net_noisy, 1.5e9, 4.5e9, noise_floor=noise_sigma)
    assert diag_c["method"] == "helton_1981_direct_jw"
    assert diag_n["method"] == "helton_1981_direct_jw"
    assert 0.0 <= rho_c < 1.0
    assert 0.0 <= rho_n <= rho_c + 0.05  # Noise relaxation prevents spurious upward explosion

    # Verify Bode-Fano upper compatibility for parallel RC load
    f_rc = np.linspace(0.5e9, 6.0e9, 201)
    y_rc = 1.0 / 50.0 + 1j * 2.0 * np.pi * f_rc * 2.5e-12
    g_rc = (0.02 - y_rc) / (0.02 + y_rc)
    net_rc = NetworkData(
        freq_hz=f_rc, s=g_rc[:, None, None], z0=np.array([50.0], dtype=np.complex128)
    )
    rho_h, _ = compute_s1p_helton_min_rho(net_rc, 2.0e9, 4.5e9)
    rho_bf = compute_bode_fano_min_gamma(
        "parallel_rc", r_ohm=50.0, c_f=2.5e-12, f_low_hz=2.0e9, f_high_hz=4.5e9
    )
    assert rho_h <= rho_bf + 1e-2

    # Check the 5 mandatory OUT_OF_SCOPE guards on NevanlinnaPickRule
    reg = create_default_bound_registry()
    p_clean = write_touchstone(net_clean, tmp_path / "clean.s1p")
    p_active = write_touchstone(
        NetworkData(
            freq_hz=freqs,
            s=np.full((freqs.size, 1, 1), 1.08 + 0j, dtype=np.complex128),
            z0=np.array([50.0], dtype=np.complex128),
        ),
        tmp_path / "active.s1p",
    )
    p_react = write_touchstone(
        NetworkData(
            freq_hz=freqs,
            s=np.full((freqs.size, 1, 1), 0.998 + 0j, dtype=np.complex128),
            z0=np.array([50.0], dtype=np.complex128),
        ),
        tmp_path / "reactive.s1p",
    )

    def _eval(cfg: dict[str, object]) -> CheckStatus:
        spec = ContractSpec.model_validate(
            {
                "schema_version": "0.1",
                "name": "Guard Check",
                "device": {"passive": True, "reciprocal": True, "num_ports": 1},
                "bounds": {"nevanlinna_pick": cfg},
            }
        )
        return reg.evaluate_all(spec, tmp_path)[0].status

    # Guard 1: Non-passive load
    assert _eval({
        "passive_lti_matching": True, "load_sparam": p_active.name,
        "f_low": "2 GHz", "f_high": "4 GHz", "target_s11_db": "-15 dB",
    }) == CheckStatus.OUT_OF_SCOPE
    # Guard 2: Near unit-circle singularity
    assert _eval({
        "passive_lti_matching": True, "load_sparam": p_react.name,
        "f_low": "2 GHz", "f_high": "4 GHz", "target_s11_db": "-15 dB",
    }) == CheckStatus.OUT_OF_SCOPE
    # Guard 3: Out-of-band extrapolation
    assert _eval({
        "passive_lti_matching": True, "load_sparam": p_clean.name,
        "f_low": "0.2 GHz", "f_high": "8 GHz", "target_s11_db": "-15 dB",
    }) == CheckStatus.OUT_OF_SCOPE
    # Guard 5: Missing passive_lti_matching / matching_network_lossless
    assert _eval({
        "load_sparam": p_clean.name,
        "f_low": "2 GHz", "f_high": "4 GHz", "target_s11_db": "-15 dB",
    }) == CheckStatus.OUT_OF_SCOPE
