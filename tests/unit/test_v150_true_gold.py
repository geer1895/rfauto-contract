"""Regression tests for Operation True Gold (rfauto-contract v1.8.0)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from rfauto_contract import __version__
from rfauto_contract.checks.cam_signoff import (
    CamSignoffManifest,
    StackupDfmSpec,
    compute_hammerstad_jensen_microstrip_z0,
    evaluate_cam_signoff,
)
from rfauto_contract.checks.filter_forensics import audit_filter_network
from rfauto_contract.checks.forensics import check_intergrid_passivity
from rfauto_contract.checks.large_signal_forensics import (
    audit_large_signal_file,
    parse_xnp_file,
)
from rfauto_contract.checks.time_domain import check_tdr_profile, compute_tdr_profile
from rfauto_contract.checks.uncertainty import (
    UncertaintyBudget,
    UncertaintyComponent,
    build_euramet_cg12_vna_budget,
    compute_vna_12term_sensitivities,
    evaluate_joint_corner_mc_yield,
)
from rfauto_contract.core.enums import CheckStatus
from rfauto_contract.core.models import NetworkData
from rfauto_contract.core.network_math import redheffer_star_2port
from rfauto_contract.services.self_test import run_referee_self_test


def test_v150_version_and_strict_self_test() -> None:
    assert __version__ == "1.10.1"
    st = run_referee_self_test()
    assert st["passed"] is True
    assert st["passed_count"] == 6
    rc_ctrl = next(c for c in st["controls"] if c["id"] == "clean_causal_rc")
    assert rc_ctrl["actual"] == "PASS"
    assert rc_ctrl["ok"] is True


def test_hammerstad_jensen_microstrip_z0_branches() -> None:
    # Wide branch (W/h > 1): standard 50 Ohm microstrip geometries
    z_fr4, ee_fr4 = compute_hammerstad_jensen_microstrip_z0(1.91, eps_r=4.4)
    assert z_fr4 == pytest.approx(50.26, abs=0.5)
    assert ee_fr4 == pytest.approx(3.33, abs=0.05)

    z_ro4350, ee_ro = compute_hammerstad_jensen_microstrip_z0(2.24, eps_r=3.48)
    assert z_ro4350 == pytest.approx(50.66, abs=0.5)
    assert ee_ro == pytest.approx(2.73, abs=0.05)

    # Narrow branch (W/h <= 1): alumina 50 Ohm and narrow high-Z line
    z_al2o3, ee_al = compute_hammerstad_jensen_microstrip_z0(0.96, eps_r=9.8)
    assert z_al2o3 == pytest.approx(50.19, abs=0.5)
    assert ee_al == pytest.approx(6.60, abs=0.1)

    z_narrow, _ = compute_hammerstad_jensen_microstrip_z0(0.5, eps_r=4.4)
    assert z_narrow == pytest.approx(95.41, abs=0.6)

    # Direct eps_eff input works on both branches
    z_dir, _ = compute_hammerstad_jensen_microstrip_z0(2.0, eps_eff=3.3)
    assert 48.0 < z_dir < 52.0

    # cam_signoff etch corner uses exact HJ and remains physically monotonic
    manifest = CamSignoffManifest(
        stackup_dfm=StackupDfmSpec(
            f_max_hz=10e9,
            eps_eff=3.33,
            z0_nominal_ohm=50.0,
            substrate_height_um=200.0,
            trace_width_um=382.0,
            copper_thickness_um=35.0,
            etch_sidewall_deg=60.0,
            max_z0_corner_delta_ohm=5.0,
        )
    )
    res = evaluate_cam_signoff(manifest)
    etch = next(r for r in res["results"] if r["rule_id"] == "checks.cam.dfm.etch_roughness")
    assert etch["measured"] > 0.5
    assert etch["status"] in ("PASS", "FAIL")


def test_intergrid_passivity_delayed_passive_and_non_passive() -> None:
    freqs = np.linspace(1e9, 6e9, 81)
    tau = 0.8e-9
    z0 = np.array([50.0, 50.0], dtype=np.complex128)

    # Delayed passive reciprocal line MUST PASS with aligned delay peeling
    s_pass = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s21_p = 0.94 * np.exp(-1j * 2.0 * math.pi * freqs * tau)
    s_pass[:, 1, 0] = s21_p
    s_pass[:, 0, 1] = s21_p
    net_p = NetworkData(freq_hz=freqs, s=s_pass, z0=z0)
    r_p = check_intergrid_passivity(net_p, tol=1e-3, artifact_origin="em_simulation")
    assert r_p.status == CheckStatus.PASS

    # Delayed non-passive line with sharp inter-grid Lorentzian gain spike MUST FAIL
    # Place pole midpoint strictly between grid samples (df = 62.5 MHz)
    f0 = 3.53125e9
    gamma = 0.045e9
    bump = 0.12 * (gamma / (gamma + 1j * (freqs - f0)))
    s_bad = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s21_b = (0.93 + bump) * np.exp(-1j * 2.0 * math.pi * freqs * tau)
    s_bad[:, 1, 0] = s21_b
    s_bad[:, 0, 1] = s21_b
    net_b = NetworkData(freq_hz=freqs, s=s_bad, z0=z0)
    r_b = check_intergrid_passivity(net_b, tol=1e-3, artifact_origin="em_simulation")
    assert r_b.status == CheckStatus.FAIL
    assert r_b.details["mimo_delay_peeled_ps"][0] > 200.0


def test_tdr_high_resolution_8192_cap_and_honest_naming() -> None:
    # 2048 points must NOT be downsampled to 1024
    freqs_2k = np.linspace(0.1e9, 20e9, 2048)
    s_2k = np.zeros((freqs_2k.size, 2, 2), dtype=np.complex128)
    s_2k[:, 1, 0] = s_2k[:, 0, 1] = 0.95 * np.exp(-1j * 2.0 * math.pi * freqs_2k * 200e-12)
    net_2k = NetworkData(freq_hz=freqs_2k, s=s_2k, z0=np.array([50.0, 50.0]))
    prof_2k = compute_tdr_profile(net_2k, port=1, method="causal_windowed_tdr")
    assert prof_2k.method_used == "causal_windowed_tdr"
    assert prof_2k.clamped_from_freqs is None
    assert prof_2k.warning is None
    assert prof_2k.time_s.size >= 4094

    # 9000 points MUST clamp at 8192 with honest warning & metadata
    freqs_9k = np.linspace(0.1e9, 20e9, 9000)
    s_9k = np.zeros((freqs_9k.size, 2, 2), dtype=np.complex128)
    s_9k[:, 1, 0] = s_9k[:, 0, 1] = 0.95 * np.exp(-1j * 2.0 * math.pi * freqs_9k * 200e-12)
    net_9k = NetworkData(freq_hz=freqs_9k, s=s_9k, z0=np.array([50.0, 50.0]))
    res_9k = check_tdr_profile(net_9k, port=1, method="causal_windowed_tdr")
    assert res_9k.details["method_used"] == "causal_windowed_tdr"
    assert res_9k.details["clamped_from_freqs"] == 9000
    assert res_9k.details["is_inverse_deconvolution"] is False
    assert "8192" in str(res_9k.details["warning"])


def test_keysight_mdif_xnp_parser_and_audit(tmp_path: Path) -> None:
    mdif_text = """! Synthetic Keysight MDIF X-parameter fixture
# GHz S RI R 50
VAR freq = 3.5
VAR pin_dbm = 10.0
BEGIN XPARAMS
% harm XS[1,1](complex) XS[1,2](complex) XS[2,1](complex) XS[2,2](complex) XT[2,1](complex)
1 0.1 -0.05 0.02 0.01 3.2 -1.1 0.12 -0.04 0.05 0.02
2 0.02 0.01 0.0 0.0 0.1 0.0 0.02 0.0 0.0 0.0
END
VAR freq = 3.6
VAR pin_dbm = 12.0
BEGIN XPARAMS
% harm XS[1,1](complex) XS[1,2](complex) XS[2,1](complex) XS[2,2](complex)
1 0.09 -0.04 0.02 0.0 2.9 -1.0 0.11 -0.03
END
"""
    xnp = tmp_path / "pa_sample.xnp"
    xnp.write_text(mdif_text, encoding="utf-8")
    parsed = parse_xnp_file(xnp)
    assert parsed["format"] == "xnp_mdif"
    assert len(parsed["points"]) == 2
    assert parsed["points"][0]["freq_hz"] == pytest.approx(3.5e9)
    assert parsed["points"][0]["pin_dbm"] == pytest.approx(10.0)
    assert parsed["points"][0]["x_t"] is not None
    assert parsed["points"][1]["freq_hz"] == pytest.approx(3.6e9)
    assert parsed["points"][1]["pin_dbm"] == pytest.approx(12.0)

    audit = audit_large_signal_file(xnp)
    assert audit["source_format"] == "xnp_mdif"
    assert audit["n_states"] == 2


def test_filter_audit_oob_port_phase_deembed() -> None:
    # Build exact passive unitary 2-pole Chebyshev-like filter from real (N+2)x(N+2) matrix M
    f0 = 3.0e9
    bw = 200e6
    freqs = np.linspace(2.0e9, 4.0e9, 201)
    omega = (f0 / bw) * (freqs / f0 - f0 / freqs)
    # 2-resonator symmetric coupled-resonator coupling matrix (M_S1 = M_2L = 1.1, M_12 = 1.15)
    m_mat = np.array(
        [
            [0.0, 1.1, 0.0, 0.0],
            [1.1, 0.0, 1.15, 0.0],
            [0.0, 1.15, 0.0, 1.1],
            [0.0, 0.0, 1.1, 0.0],
        ],
        dtype=np.float64,
    )
    r_mat = np.diag([1.0, 0.0, 0.0, 1.0])
    u_mat = np.diag([0.0, 1.0, 1.0, 0.0])
    s_core = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    for k, om in enumerate(omega):
        a_mat = r_mat + 1j * (om * u_mat + m_mat)
        a_inv = np.linalg.inv(a_mat)
        s_core[k, 0, 0] = 1.0 - 2.0 * a_inv[0, 0]
        s_core[k, 1, 1] = 1.0 - 2.0 * a_inv[3, 3]
        s_core[k, 1, 0] = -2.0 * a_inv[3, 0]
        s_core[k, 0, 1] = -2.0 * a_inv[0, 3]

    # Add realistic out-of-band port phase loading (constant + electrical line delay)
    theta1 = math.radians(37.0) + 2.0 * math.pi * freqs * 110e-12
    theta2 = math.radians(-28.0) + 2.0 * math.pi * freqs * 85e-12
    d1 = np.exp(-1j * theta1)
    d2 = np.exp(-1j * theta2)
    d_mat = np.stack([d1, d2], axis=1)
    s_loaded = s_core * d_mat[:, :, None] * d_mat[:, None, :]

    net_loaded = NetworkData(freq_hz=freqs, s=s_loaded, z0=np.array([50.0, 50.0]))
    res = audit_filter_network(net_loaded, f0_hz=f0, bw_hz=bw, n_order=2)
    assert res.details["port_phase_deembed"]["applied"] is True
    assert res.details["cameron_extracted"] is True
    assert res.status == CheckStatus.PASS

    # Narrow band without OOB points MUST fall back honestly
    narrow_mask = np.abs(omega) <= 1.2
    net_narrow = NetworkData(
        freq_hz=freqs[narrow_mask],
        s=s_loaded[narrow_mask],
        z0=np.array([50.0, 50.0]),
    )
    res_n = audit_filter_network(net_narrow, f0_hz=f0, bw_hz=bw, n_order=2)
    assert res_n.details["port_phase_deembed"]["applied"] is False
    assert res_n.details["port_phase_deembed"]["reason"] == "insufficient_oob_points"


def test_euramet_cg12_sensitivities_and_small_n_corners() -> None:
    s_refl = compute_vna_12term_sensitivities(mode="reflection", s11=0.2, s21=0.9)
    assert s_refl["directivity"] == pytest.approx(1.0)
    assert s_refl["source_match"] == pytest.approx(0.04)  # |S11|^2
    assert s_refl["load_match"] == pytest.approx(0.81)  # |S12*S21|
    assert s_refl["refl_tracking"] == pytest.approx(0.2)
    assert s_refl["trans_tracking"] == pytest.approx(0.0)

    s_tx = compute_vna_12term_sensitivities(mode="transmission", s11=0.2, s21=0.9, s22=0.3)
    assert s_tx["directivity"] == pytest.approx(0.0)
    assert s_tx["source_match"] == pytest.approx(0.18)  # |S11*S21|
    assert s_tx["load_match"] == pytest.approx(0.27)  # |S22*S21|
    assert s_tx["trans_tracking"] == pytest.approx(0.9)

    b_low = build_euramet_cg12_vna_budget(
        directivity_u=0.01,
        source_match_u=0.05,
        load_match_u=0.02,
        refl_tracking_u=0.01,
        trans_tracking_u=0.01,
        mode="reflection",
        s11=0.1,
        s21=0.0,
    )
    b_high = build_euramet_cg12_vna_budget(
        directivity_u=0.01,
        source_match_u=0.05,
        load_match_u=0.02,
        refl_tracking_u=0.01,
        trans_tracking_u=0.01,
        mode="reflection",
        s11=0.9,
        s21=0.0,
    )
    # Higher |S11| MUST yield strictly larger combined uncertainty via Jacobian scaling
    assert b_high["gum"]["u_c"] > b_low["gum"]["u_c"]
    assert "sensitivities" in b_high

    # Small-N corner count MUST NOT cliff-drop from k=3 -> k=2 via math.floor(2.99)
    unc = UncertaintyBudget(components=[UncertaintyComponent(name="vna", std_uncertainty=0.1)])
    # One corner at -15.23 vs limit -15.0 (~2.3 sigma) gives per-corner yield ~= 0.99
    out = evaluate_joint_corner_mc_yield(
        [-18.0, -17.5, -15.23],
        -15.0,
        op="<=",
        uncertainty=unc,
        n_samples=3000,
        seed=42,
        min_yield=0.35,
    )
    assert out["clopper_pearson_method"] == "continuous_beta_corners"
    assert out["k_effective_corners"] > 2.95
    # With old floor() bug, LCB collapsed to ~0.135; without collapse it stays > 0.35
    assert out["clopper_pearson_lower"] > 0.35


def test_shared_redheffer_star_2port_unitarity() -> None:
    freqs = np.linspace(1e9, 5e9, 11)
    s_thru = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s_thru[:, 1, 0] = s_thru[:, 0, 1] = np.exp(-1j * 2.0 * math.pi * freqs * 100e-12)
    s_cas = redheffer_star_2port(s_thru, s_thru)
    assert np.allclose(s_cas[:, 1, 0], np.exp(-1j * 2.0 * math.pi * freqs * 200e-12))
