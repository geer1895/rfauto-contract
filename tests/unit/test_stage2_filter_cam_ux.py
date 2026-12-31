"""Stage 2 synthetic counterexamples: wideband filter-audit, cam-signoff UX, and --version."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from typer.testing import CliRunner

from rfauto_contract.checks.cam_signoff import (
    CamSignoffManifest,
    evaluate_cam_signoff,
)
from rfauto_contract.checks.filter_forensics import audit_filter_network
from rfauto_contract.core.enums import CheckStatus
from rfauto_contract.core.models import NetworkData
from rfauto_contract.integrations.cli import app
from rfauto_contract.io.touchstone import write_touchstone_file

_RUNNER = CliRunner()


def _make_synthetic_2pole_bpf(
    freqs: np.ndarray,
    *,
    f0_hz: float = 2.0e9,
    bw_hz: float = 0.25e9,
    qu: float = 220.0,
    harmonic_bump: bool = True,
    mismatched: bool = False,
) -> NetworkData:
    """Generic symmetric 2nd-order Butterworth bandpass filter + optional 2.5*f0 parasitic mode."""
    fbw = bw_hz / f0_hz
    delta = 1.0 / (fbw * qu)
    g1 = 1.41421356237
    # Transversal coupling matrix for a 2-pole Butterworth prototype.
    k12 = 1.0 / g1
    m_mat = np.array(
        [
            [0.0, math.sqrt(k12), 0.0, 0.0],
            [math.sqrt(k12), 0.0, k12, 0.0],
            [0.0, k12, 0.0, math.sqrt(k12)],
            [0.0, 0.0, math.sqrt(k12), 0.0],
        ],
        dtype=np.float64,
    )
    if mismatched:
        m_mat[1, 1] = 1.2
        m_mat[2, 2] = -1.2
        m_mat[0, 1] *= 0.45
        m_mat[1, 0] *= 0.45
        m_mat[2, 3] *= 0.45
        m_mat[3, 2] *= 0.45

    safe_f = np.maximum(freqs, 1.0)
    omega = (f0_hz / bw_hz) * (safe_f / f0_hz - f0_hz / safe_f)
    eye2 = np.eye(2, dtype=np.complex128)
    m_pp = m_mat[np.ix_([0, 3], [0, 3])]
    m_pr = m_mat[np.ix_([0, 3], [1, 2])]
    m_rp = m_mat[np.ix_([1, 2], [0, 3])]
    m_rr = m_mat[np.ix_([1, 2], [1, 2])]
    eye_r = np.eye(2, dtype=np.complex128)

    s = np.empty((freqs.size, 2, 2), dtype=np.complex128)
    for k, w in enumerate(omega):
        a_rr = (delta * eye_r) + 1j * (float(w) * eye_r + m_rr)
        m_eq = 1j * m_pp + m_pr @ np.linalg.solve(a_rr, m_rp)
        s_k = np.linalg.solve(eye2 + m_eq, eye2 - m_eq)
        if harmonic_bump:
            # Add a passive distributed higher-order parasitic passband localized at 2.5*f0.
            fh = 2.5 * f0_hz
            bwh = 0.08 * f0_hz
            w_h = (freqs[k] - fh) / bwh
            h_amp = 0.55 / (1.0 + 1j * w_h)
            if abs(h_amp) > 0.05:
                bump = np.array([[0.0, h_amp], [h_amp, 0.0]], dtype=np.complex128)
                s_mix = s_k + bump * (1.0 - min(abs(s_k[1, 0]), 0.99))
                sv = np.linalg.svd(s_mix, compute_uv=False)
                if float(np.max(sv)) > 0.999:
                    s_mix = s_mix * (0.999 / float(np.max(sv)))
                s_k = s_mix
        s[k] = s_k
    return NetworkData(freq_hz=freqs, s=s, z0=np.array([50.0, 50.0], dtype=np.complex128))


def test_filter_audit_wideband_vs_fine_passband_consistency() -> None:
    f0 = 2.0e9
    bw = 0.25e9
    f_wide = np.linspace(0.3 * f0, 3.0 * f0, 251)
    f_fine = np.linspace(0.7 * f0, 1.3 * f0, 201)

    net_wide = _make_synthetic_2pole_bpf(f_wide, f0_hz=f0, bw_hz=bw, qu=220.0, harmonic_bump=True)
    net_fine = _make_synthetic_2pole_bpf(f_fine, f0_hz=f0, bw_hz=bw, qu=220.0, harmonic_bump=False)

    r_wide = audit_filter_network(net_wide)
    r_fine = audit_filter_network(net_fine)
    assert r_wide.status == CheckStatus.PASS, r_wide.message
    assert r_fine.status == CheckStatus.PASS, r_fine.message
    assert r_wide.details["cameron"]["fit_rel_rmse"] <= 0.05
    assert r_fine.details["cameron"]["fit_rel_rmse"] <= 0.05
    assert "fit_window_hz" in r_wide.details
    assert "fit_omega_max" in r_wide.details
    assert "bw_3db_hz" in r_wide.details
    assert "bw_matched_hz" in r_wide.details
    assert abs(r_wide.details["f0_hz"] - r_fine.details["f0_hz"]) / f0 < 0.03
    qu_w = r_wide.details["qu_estimate"]
    qu_f = r_fine.details["qu_estimate"]
    assert qu_w is not None and qu_f is not None
    assert abs(qu_w - qu_f) / max(qu_f, 1.0) < 0.20

    # Intentionally mismatched filter MUST still abstain (strict T-10 gate unrelaxed).
    net_bad = _make_synthetic_2pole_bpf(f_fine, f0_hz=f0, bw_hz=bw, mismatched=True)
    r_bad = audit_filter_network(net_bad, f0_hz=f0, bw_hz=bw)
    assert r_bad.status == CheckStatus.OUT_OF_SCOPE
    assert r_bad.details["reason_code"] == "FILTER_MISMATCHED_RL_LT_8DB"


def test_filter_audit_near_passband_window_rescues_wideband_spur() -> None:
    # Wider FBW (25%) puts a 2.1*f0 parasitic mode inside |Omega| <= 6.0 (Omega ~ 6.5),
    # exercising the tighter near-passband window retry while keeping RMSE <= 0.05 strict.
    f0 = 2.0e9
    bw = 0.50e9
    f_wide = np.linspace(0.3 * f0, 3.0 * f0, 301)
    net_spur = _make_synthetic_2pole_bpf(f_wide, f0_hz=f0, bw_hz=bw, qu=220.0, harmonic_bump=True)
    res = audit_filter_network(net_spur)
    assert res.status == CheckStatus.PASS, res.message
    assert res.details["cameron"]["fit_rel_rmse"] <= 0.05
    assert res.details["fit_omega_max"] <= 6.0
    assert res.details["fit_window_hz"][0] < f0 < res.details["fit_window_hz"][1]


def test_filter_audit_round2_narrow_fbw_spur_does_not_inflate_order_or_qu() -> None:
    # Exact #471 counterexample: 8% FBW 2-pole BPF with passive 1.45*f0 OOB spur on 251-pt sweep.
    f0 = 2.0e9
    bw = 0.16e9
    qu = 240.0
    f_wide = np.linspace(0.2 * f0, 3.0 * f0, 251)
    f_fine = np.linspace(0.7 * f0, 1.3 * f0, 251)
    # Build wideband sweep with localized 1.45*f0 parasitic spur (strong enough to break
    # the |Omega| <= 6.0 window so the retry window |Omega| <= 2.5 MUST engage).
    base_w = _make_synthetic_2pole_bpf(f_wide, f0_hz=f0, bw_hz=bw, qu=qu, harmonic_bump=False)
    s_w = base_w.s.copy()
    fh = 1.45 * f0
    bwh = 0.08 * f0
    for k, fk in enumerate(f_wide):
        h_amp = 0.85 / (1.0 + 1j * ((fk - fh) / bwh))
        if abs(h_amp) > 0.05:
            bump = np.array([[0.0, h_amp], [h_amp, 0.0]], dtype=np.complex128)
            s_mix = s_w[k] + bump * (1.0 - min(abs(s_w[k, 1, 0]), 0.99))
            sv = np.linalg.svd(s_mix, compute_uv=False)
            if float(np.max(sv)) > 0.999:
                s_mix = s_mix * (0.999 / float(np.max(sv)))
            s_w[k] = s_mix
    net_wide = NetworkData(freq_hz=f_wide, s=s_w, z0=np.array([50.0, 50.0]))
    net_fine = _make_synthetic_2pole_bpf(f_fine, f0_hz=f0, bw_hz=bw, qu=qu, harmonic_bump=False)

    r_wide = audit_filter_network(net_wide)
    r_fine = audit_filter_network(net_fine)
    assert r_wide.status == CheckStatus.PASS, r_wide.message
    assert r_fine.status == CheckStatus.PASS, r_fine.message
    assert r_wide.details["estimated_order"] == 2
    assert r_wide.details["cameron"]["order"] == 2
    assert r_wide.details["fit_omega_max"] == 2.5
    assert r_wide.details["qu_estimate"] is not None
    assert r_fine.details["qu_estimate"] is not None
    assert 150.0 < r_wide.details["qu_estimate"] < 350.0


def test_cam_signoff_nested_geometric_equiv_hint(tmp_path: Path) -> None:
    nested = tmp_path / "nested_manifest.json"
    nested.write_text(
        json.dumps(
            {
                "design_name": "test_nested",
                "geometric_equiv": {
                    "ref_copper_layers": 2,
                    "cand_copper_layers": 2,
                    "max_hausdorff_um": 0.1,
                    "xor_area_ratio": 0.0,
                    "passed": True,
                },
            }
        ),
        encoding="utf-8",
    )
    proc = _RUNNER.invoke(app, ["cam-signoff", str(nested), "--json"])
    assert proc.exit_code == 3
    err_doc = json.loads(proc.stdout)
    assert err_doc["error_code"] == "CAM_EQUIV_PASSED_AS_MANIFEST"
    assert "--cam-equiv-json" in err_doc["message"]


def test_filter_audit_unmodelable_distortion_abstains_with_aux_diagnostics() -> None:
    f0 = 2.0e9
    bw = 0.25e9
    freqs = np.linspace(0.6 * f0, 1.4 * f0, 201)
    net = _make_synthetic_2pole_bpf(freqs, f0_hz=f0, bw_hz=bw, qu=220.0, harmonic_bump=False)
    # Apply a unitary (lossless, reciprocal) phase ripple D(f) S D(f) so passivity holds
    # while lumped Cameron N+2 RMSE > 0.05 on every near-passband window.
    d_ph = np.exp(1j * 0.45 * np.sin(2.0 * math.pi * freqs / 0.12e9))
    s_dist = net.s * d_ph[:, None, None] * d_ph[:, None, None]
    net_dist = NetworkData(freq_hz=freqs, s=s_dist, z0=net.z0.copy())

    res = audit_filter_network(net_dist)
    assert res.status == CheckStatus.OUT_OF_SCOPE, res.message
    pd = res.details["prototype_diagnostics"]
    assert "reflection_zero_freqs_hz" in pd
    assert "qe_from_gd" in pd
    assert "coupling_k_from_zeros" in pd


def test_cam_signoff_positional_cam_equiv_hint_phase_hint_and_version(tmp_path: Path) -> None:
    # 1) Positional cam-equiv receipt produces clear hint pointing to --cam-equiv-json.
    receipt = tmp_path / "cam_equiv_receipt.json"
    receipt.write_text(
        json.dumps(
            {
                "ok": True,
                "status": "PASS",
                "ref_copper_layers": 2,
                "cand_copper_layers": 2,
                "max_hausdorff_um": 0.1,
                "xor_area_ratio": 0.0,
            }
        ),
        encoding="utf-8",
    )
    proc = _RUNNER.invoke(app, ["cam-signoff", str(receipt), "--json"])
    assert proc.exit_code == 3
    err_doc = json.loads(proc.stdout)
    assert err_doc["error_code"] == "CAM_EQUIV_PASSED_AS_MANIFEST"
    assert "--cam-equiv-json" in err_doc["message"]

    # 2) Pure phase/reference-plane mismatch emits clear remediation hint.
    freqs = np.linspace(1e9, 5e9, 41)
    s_cad = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s_cad[:, 0, 0] = s_cad[:, 1, 1] = 0.05
    s_cad[:, 1, 0] = s_cad[:, 0, 1] = 0.9 * np.exp(-1j * 2.0 * math.pi * freqs * 30e-12)
    s_cam = s_cad * np.exp(-1j * 2.0 * math.pi * freqs[:, None, None] * 18e-12)
    p_cad = write_touchstone_file(
        NetworkData(freq_hz=freqs, s=s_cad, z0=np.array([50.0, 50.0])), tmp_path / "cad.s2p"
    )
    p_cam = write_touchstone_file(
        NetworkData(freq_hz=freqs, s=s_cam, z0=np.array([50.0, 50.0])), tmp_path / "cam.s2p"
    )
    rep = evaluate_cam_signoff(
        CamSignoffManifest.model_validate({"design_name": "phase_ref_test"}),
        cad_snp_path=p_cad,
        cam_snp_path=p_cam,
    )
    arb_res = next(r for r in rep["results"] if r["rule_id"] == "checks.cam.snp_arbitration")
    assert arb_res["status"] == "FAIL"
    assert "share the same port reference plane" in arb_res["remediation_hint"]

    # 3) --version exits 0.
    v_proc = _RUNNER.invoke(app, ["--version"])
    assert v_proc.exit_code == 0
    assert "rf-contract" in v_proc.stdout
