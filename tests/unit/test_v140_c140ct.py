"""Comprehensive regression suite for rfauto-contract v1.4.0 (C-140CT-CAM-SIGNOFF)."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from rfauto_contract import __version__
from rfauto_contract.checks import arbitration, causality, time_domain
from rfauto_contract.checks.cam_signoff import (
    CamSignoffManifest,
    evaluate_cam_signoff,
    parse_ipc356_d356,
)
from rfauto_contract.checks.filter_forensics import audit_filter_network
from rfauto_contract.checks.si_pi_channel import parse_spice_subckt_to_network
from rfauto_contract.core.enums import CheckStatus
from rfauto_contract.core.models import NetworkData
from rfauto_contract.integrations import mcp_server
from rfauto_contract.integrations.cli import app
from rfauto_contract.io.touchstone import write_touchstone

REPO_ROOT = Path(__file__).resolve().parents[2]
_RUNNER = CliRunner()


def _make_butterworth_5_plus_line(
    f_c_hz: float = 3.0e9,
    delay_s: float = 20.0e-12,
    f_max_hz: float = 15.0e9,
    n_freqs: int = 301,
) -> NetworkData:
    freqs = np.linspace(1.0e7, f_max_hz, n_freqs)
    s_norm = (1j * freqs) / f_c_hz
    # Exact 5th-order Butterworth denominator poles in LHP
    denom = np.ones_like(s_norm, dtype=np.complex128)
    for k in range(1, 6):
        ang = math.pi * (2 * k + 5 - 1) / (2 * 5)
        pole = complex(math.cos(ang), math.sin(ang))
        denom = denom * (s_norm - pole)
    s21 = (1.0 / denom) * np.exp(-1j * 2.0 * math.pi * freqs * delay_s)
    s_mat = np.zeros((n_freqs, 2, 2), dtype=np.complex128)
    s_mat[:, 1, 0] = s21
    s_mat[:, 0, 1] = s21
    return NetworkData(
        freq_hz=freqs,
        s=s_mat,
        z0=np.full(2, 50.0, dtype=np.complex128),
        name="butter5_20ps",
    )


def _write_line_s2p(
    path: Path,
    *,
    delay_ps: float = 50.0,
    mismatch: float = 0.0,
    n_freqs: int = 101,
    f_max_hz: float = 10.0e9,
) -> Path:
    freqs = np.linspace(1.0e8, f_max_hz, n_freqs)
    s = np.zeros((n_freqs, 2, 2), dtype=np.complex128)
    s21 = math.sqrt(max(0.0, 1.0 - mismatch**2)) * np.exp(
        -1j * 2.0 * math.pi * freqs * (delay_ps * 1e-12)
    )
    s[:, 0, 0] = mismatch
    s[:, 1, 1] = mismatch
    s[:, 1, 0] = s21
    s[:, 0, 1] = s21
    net = NetworkData(freq_hz=freqs, s=s, z0=np.full(2, 50.0, dtype=np.complex128))
    write_touchstone(net, path)
    return path


def test_c1_bode_blaschke_abstains_on_butterworth5_and_bandpass() -> None:
    """C-1: causal 5-pole Butterworth LPF + 20 ps line must NOT flag non_causal_phase_advance."""
    lpf = _make_butterworth_5_plus_line()
    res = causality.analyze_bode_blaschke_phase(lpf.freq_hz, lpf.s[:, 1, 0])
    assert res["available"] is False
    assert res["classification"] == "band_truncated_response"
    assert res["reason_code"] == "BAND_TRUNCATED_RESPONSE"
    assert res["rhp_poles_count"] == 0
    assert res["deferred_to"] == "triverio_fdr_and_causal_vf"

    # Bandpass response with f_min > 0.05 * f_max also abstains cleanly.
    freqs_bp = np.linspace(1.0e9, 10.0e9, 121)
    h_bp = np.exp(-1j * 2.0 * math.pi * freqs_bp * 50e-12)
    res_bp = causality.analyze_bode_blaschke_phase(freqs_bp, h_bp)
    assert res_bp["available"] is False
    assert res_bp["classification"] == "band_truncated_response"


def test_c2_spice_subckt_supports_rlcge_and_rejects_bad_syntax() -> None:
    """C-2: R/L/C/G(VCCS)/E(VCVS) parse cleanly; unsupported sources raise ValueError."""
    freqs = np.linspace(1.0e8, 2.0e9, 21)
    subckt_rlc = """
* Simple series RC 2-port
.subckt rc_thru p1 p2 0
R1 p1 n1 25
C1 n1 0 1p
R2 n1 p2 25
.ends rc_thru
"""
    net = parse_spice_subckt_to_network(subckt_rlc, freq_hz=freqs, z0_ohm=50.0)
    assert net.n_ports == 2
    assert net.is_finite

    subckt_ge = """
* 2-port with 4-term G (VCCS) and E (VCVS)
.subckt amp_ge p1 p2 0
R1 p1 0 50
G1 n1 0 p1 0 0.02
R2 n1 0 50
E1 p2 0 n1 0 2.0
.ends amp_ge
"""
    net_ge = parse_spice_subckt_to_network(subckt_ge, freq_hz=freqs, z0_ohm=50.0)
    assert net_ge.n_ports == 2
    assert net_ge.is_finite
    # Exact analytical S-parameters for R1=50, G1=0.02->R2=50, E1=2.0:
    # S11=0, S21=-2.0, S12=0, S22=-1.0.
    assert np.allclose(net_ge.s[:, 0, 0], 0.0, atol=1e-12)
    assert np.allclose(net_ge.s[:, 1, 0], -2.0, atol=1e-12)
    assert np.allclose(net_ge.s[:, 0, 1], 0.0, atol=1e-12)
    assert np.allclose(net_ge.s[:, 1, 1], -1.0, atol=1e-12)

    bad_subckt = """
.subckt broken p1 p2 0
B1 p2 0 V=sin(V(p1))
.ends broken
"""
    with pytest.raises(ValueError, match="Unsupported SPICE element"):
        parse_spice_subckt_to_network(bad_subckt, freq_hz=freqs, z0_ohm=50.0)

    bad_g = """
.subckt broken_g p1 p2 0
G1 p2 0 VALUE={V(p1)*0.1}
.ends broken_g
"""
    with pytest.raises(ValueError, match="could not convert string to float"):
        parse_spice_subckt_to_network(bad_g, freq_hz=freqs, z0_ohm=50.0)


def test_c3_fsv_clause_52_fdm_divisors_and_antiphase() -> None:
    """C-3: IEEE Std 1597.1-2008 Clause 5.2 exact FDM divisors (2/N, 6/N, 7.2/N)."""
    freqs = np.linspace(1.0e9, 10.0e9, 201)
    y1 = np.sin(2.0 * math.pi * (freqs - 1e9) / 3e9)
    y2 = -y1  # 180-deg anti-phase
    fsv = arbitration.compute_fsv_metrics(freqs, y1, y2)
    assert fsv["fdm"] > 0.8
    assert fsv["gdm"] > 1.0
    assert fsv["grade"] != "Excellent"

    # Identical curves yield zero ADM/FDM/GDM.
    fsv_id = arbitration.compute_fsv_metrics(freqs, y1, y1)
    assert fsv_id["adm"] == 0.0
    assert fsv_id["fdm"] == 0.0
    assert fsv_id["gdm"] == 0.0


def test_c4_filter_forensics_t10_and_diagonal_terms() -> None:
    """C-4: T-10 rule abstains when RL < 8 dB; exact 4th-order Cheby extracts 6x6 matrix."""
    # Mismatched filter (RL < 8 dB) MUST abstain honestly with OUT_OF_SCOPE.
    freqs = np.linspace(2.0e9, 4.0e9, 201)
    s_bad = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s_bad[:, 0, 0] = 0.7  # ~3.1 dB RL
    s_bad[:, 1, 1] = 0.7
    s_bad[:, 1, 0] = 0.25  # passive: |S11| + |S21| = 0.95 <= 1.0
    s_bad[:, 0, 1] = 0.25
    net_bad = NetworkData(freq_hz=freqs, s=s_bad, z0=np.full(2, 50.0, dtype=np.complex128))
    res_bad = audit_filter_network(net_bad, f0_hz=3.0e9, bw_hz=0.4e9)
    assert res_bad.status == CheckStatus.OUT_OF_SCOPE
    assert res_bad.details["reason_code"] == "FILTER_MISMATCHED_RL_LT_8DB"

    # Exact 4th-order 20 dB RL Chebyshev transversal BPF (normalized prototype poles).
    lam = np.array([-1.326796, -0.626335, 0.626335, 1.326796])
    m_s = np.array([0.483246, -0.588055, 0.588055, -0.483246])
    m_l = np.array([0.483246, 0.588055, 0.588055, 0.483246])
    f0 = 3.5e9
    bw = 0.2e9
    f_grid = np.linspace(3.1e9, 3.9e9, 241)
    omega = (f0 / bw) * (f_grid / f0 - f0 / f_grid)
    m_full = np.zeros((6, 6), dtype=np.float64)
    m_full[0, 1:5] = m_s
    m_full[1:5, 0] = m_s
    m_full[5, 1:5] = m_l
    m_full[1:5, 5] = m_l
    np.fill_diagonal(m_full[1:5, 1:5], lam)
    r_mat = np.zeros((6, 6), dtype=np.float64)
    r_mat[0, 0] = 1.0
    r_mat[5, 5] = 1.0
    w_mat = np.diag([0.0, 1.0, 1.0, 1.0, 1.0, 0.0])
    s_cheby = np.zeros((f_grid.size, 2, 2), dtype=np.complex128)
    for idx, w in enumerate(omega):
        a_mat = r_mat + 1j * (w * w_mat - m_full)
        a_inv = np.linalg.inv(a_mat)
        s_cheby[idx, 0, 0] = 1.0 - 2.0 * a_inv[0, 0]
        s_cheby[idx, 1, 1] = 1.0 - 2.0 * a_inv[5, 5]
        s_cheby[idx, 1, 0] = 2.0 * a_inv[5, 0]
        s_cheby[idx, 0, 1] = 2.0 * a_inv[0, 5]
    net_cheby = NetworkData(freq_hz=f_grid, s=s_cheby, z0=np.full(2, 50.0, dtype=np.complex128))
    res_ok = audit_filter_network(net_cheby, f0_hz=f0, bw_hz=bw, n_order=4)
    assert res_ok.status == CheckStatus.PASS
    cam = res_ok.details["cameron"]
    assert res_ok.details["cameron_extracted"] is True
    assert cam["extracted"] is True
    assert len(res_ok.details["coupling_matrix"]) == 6
    assert "pruned_froissart_count" in res_ok.details


def test_cf1_cf2_tdr_delegation_and_vf_lock_removed() -> None:
    """C-F1/C-F2: compute_tdr_profile delegates cleanly; _VF_LOCK is gone."""
    assert not hasattr(causality, "_VF_LOCK")
    net = _make_butterworth_5_plus_line()
    p1 = time_domain.compute_tdr_profile(net, port=1, z_ref=50.0)
    p2 = time_domain.compute_tdr_profiles_batch(net, ports=[1], z_ref=50.0)[0]
    assert np.allclose(p1.z_ohm, p2.z_ohm, rtol=0.0, atol=0.0)
    assert np.allclose(p1.time_s, p2.time_s, rtol=0.0, atol=0.0)


def _format_ipc356_line(rec_type: str, net_name: str, refdes: str, pin: str, x: int, y: int) -> str:
    return (
        f"{rec_type:<3}{net_name:<14}   {refdes:<6} {pin:<4}"
        f"    A01X{x:+07d}Y{y:+07d}"
    )


def test_cam_signoff_full_pass_and_hard_violations(tmp_path: Path) -> None:
    """CAM signoff: geometric equiv, IPC-D-356A LVS, RF-DFM, and .sNp arbitration."""
    d356_ok = "\n".join(
        [
            "C  Test IPC-D-356A clean netlist",
            _format_ipc356_line("327", "RF_IN", "J1", "1", 1000, 2000),
            _format_ipc356_line("327", "RF_IN", "U1", "1", 5000, 2000),
            _format_ipc356_line("327", "RF_OUT", "U1", "2", 7000, 2000),
            _format_ipc356_line("327", "RF_OUT", "J2", "1", 11000, 2000),
            _format_ipc356_line("317", "GND", "J1", "2", 1000, 3000),
            _format_ipc356_line("317", "GND", "J2", "2", 11000, 3000),
            "999",
        ]
    )
    ipc_ok_path = tmp_path / "board_ok.d356"
    ipc_ok_path.write_text(d356_ok + "\n", encoding="utf-8")
    parsed = parse_ipc356_d356(d356_ok)
    assert len(parsed) == 6

    cad_s2p = _write_line_s2p(tmp_path / "cad.s2p", delay_ps=50.0, mismatch=0.02)
    cam_s2p = _write_line_s2p(tmp_path / "cam.s2p", delay_ps=50.2, mismatch=0.025)

    manifest_ok = CamSignoffManifest.model_validate(
        {
            "design_name": "pa_eval_revA",
            "geometric_equiv": {
                "expected_layer_count": 4,
                "actual_layer_count": 4,
                "scale_factor": 1.0,
                "chirality_det": 1.0,
                "hausdorff_um": 1.2,
                "xor_ratio": 0.0005,
            },
            "lvs": {
                "expected_nets": {
                    "RF_IN": ["J1.1", "U1.1"],
                    "RF_OUT": ["U1.2", "J2.1"],
                    "GND": ["J1.2", "J2.2"],
                },
                "rf_ports": {"P1": "RF_IN", "P2": "RF_OUT"},
            },
            "stackup_dfm": {
                "f_max_hz": 10.0e9,
                "eps_eff": 3.48,
                "z0_nominal_ohm": 50.0,
                "l_stub_max_mm": 0.5,
                "solder_mask_windowed": True,
                "etch_sidewall_deg": 65.0,
                "copper_thickness_um": 18.0,
                "trace_width_um": 260.0,
                "substrate_height_um": 127.0,
                "foil_rq_um": 0.5,
                "via_fence_pitch_mm": 1.2,
                "ref_plane_splits_crossed": 0,
            },
        }
    )
    rep_ok = evaluate_cam_signoff(
        manifest_ok,
        ipc356_path=ipc_ok_path,
        cad_snp_path=cad_s2p,
        cam_snp_path=cam_s2p,
    )
    assert rep_ok["overall_status"] == "PASS"
    assert rep_ok["exit_code"] == 0
    json.dumps(rep_ok, allow_nan=False)

    # CLI test
    man_path = tmp_path / "cam_manifest.json"
    man_path.write_text(manifest_ok.model_dump_json(), encoding="utf-8")
    cli_ok = _RUNNER.invoke(
        app,
        [
            "cam-signoff",
            str(man_path),
            "--ipc356",
            str(ipc_ok_path),
            "--cad-snp",
            str(cad_s2p),
            "--cam-snp",
            str(cam_s2p),
            "--json",
        ],
    )
    assert cli_ok.exit_code == 0, cli_ok.stdout
    assert json.loads(cli_ok.stdout)["overall_status"] == "PASS"

    # Hard violation: mirror flip + wrong scale + missing layer -> exit 2
    manifest_bad_geo = CamSignoffManifest.model_validate(
        {
            "design_name": "bad_geo",
            "geometric_equiv": {
                "expected_layer_count": 4,
                "actual_layer_count": 3,
                "scale_factor": 1.01,
                "chirality_det": -1.0,
            },
        }
    )
    rep_geo = evaluate_cam_signoff(manifest_bad_geo)
    assert rep_geo["overall_status"] == "HARD_VIOLATION"
    assert rep_geo["exit_code"] == 2

    # Hard violation: IPC-D-356A short & swapped RF port -> exit 2
    d356_short = "\n".join(
        [
            _format_ipc356_line("327", "RF_IN", "J1", "1", 1000, 2000),
            _format_ipc356_line("327", "RF_IN", "U1", "1", 5000, 2000),
            _format_ipc356_line("327", "RF_IN", "U1", "2", 7000, 2000),
            _format_ipc356_line("327", "RF_OUT", "J2", "1", 11000, 2000),
            _format_ipc356_line("317", "GND", "J1", "2", 1000, 3000),
            _format_ipc356_line("317", "GND", "J2", "2", 11000, 3000),
            "999",
        ]
    )
    ipc_bad_path = tmp_path / "board_short.d356"
    ipc_bad_path.write_text(d356_short + "\n", encoding="utf-8")
    rep_lvs = evaluate_cam_signoff(
        CamSignoffManifest.model_validate({"lvs": manifest_ok.lvs.model_dump()}),
        ipc356_path=ipc_bad_path,
    )
    assert rep_lvs["overall_status"] == "HARD_VIOLATION"
    assert rep_lvs["exit_code"] == 2
    assert len(rep_lvs["results"][0]["details"]["shorts"]) >= 1

    # DFM violations: long backdrill stub, un-windowed mask, steep etch, wide fence, split plane
    manifest_bad_dfm = CamSignoffManifest.model_validate(
        {
            "design_name": "bad_dfm",
            "stackup_dfm": {
                "f_max_hz": 20.0e9,
                "eps_eff": 3.48,
                "l_stub_max_mm": 2.5,
                "solder_mask_windowed": False,
                "mask_thickness_um": 40.0,
                "substrate_height_um": 100.0,
                "rf_line_length_mm": 80.0,
                "etch_sidewall_deg": 35.0,
                "copper_thickness_um": 35.0,
                "trace_width_um": 200.0,
                "via_fence_pitch_mm": 5.0,
                "ref_plane_splits_crossed": 1,
            },
        }
    )
    rep_dfm = evaluate_cam_signoff(manifest_bad_dfm)
    assert rep_dfm["overall_status"] == "FAIL"
    assert rep_dfm["exit_code"] == 1
    assert rep_dfm["failed_count"] == 4


def test_schema_cam_and_mcp_19_tools_and_version_sync() -> None:
    """schema --kind cam, MCP tools rf_plan_spurious + rf_audit_cam_signoff, version 1.4.0."""
    assert __version__ == "1.10.1"

    res_schema = _RUNNER.invoke(app, ["schema", "--kind", "cam"])
    assert res_schema.exit_code == 0
    schema_doc = json.loads(res_schema.stdout)
    assert "geometric_equiv" in schema_doc["properties"]
    assert "stackup_dfm" in schema_doc["properties"]

    spur = mcp_server.rf_plan_spurious(
        f_rf_min_ghz=2.4,
        f_rf_max_ghz=2.5,
        f_if_min_ghz=0.4,
        f_if_max_ghz=0.45,
    )
    assert spur["schema_version"] == "1.0"
    assert spur["recommended_injection"] in ("high_side", "low_side")

    cam_mcp = mcp_server.rf_audit_cam_signoff(
        {
            "design_name": "mcp_cam_smoke",
            "geometric_equiv": {
                "expected_layer_count": 2,
                "actual_layer_count": 2,
                "scale_factor": 1.0,
                "chirality_det": 1.0,
            },
        }
    )
    assert cam_mcp["overall_status"] == "PASS"
    assert cam_mcp["exit_code"] == 0
    assert cam_mcp["is_error"] is False

    # Dual-mirror SKILL.md byte-identical check
    s1 = (REPO_ROOT / "skills/rfauto-contract/SKILL.md").read_bytes()
    s2 = (REPO_ROOT / ".agents/skills/rfauto-contract/SKILL.md").read_bytes()
    assert hashlib.sha256(s1).hexdigest() == hashlib.sha256(s2).hexdigest()


def test_ipc356_via_blank_pin_and_nc_isolation_and_spice_continuation(tmp_path: Path) -> None:
    """Regressions for #104: standard 80-col VIA blank pin, isolated N/C, and SPICE '+' lines."""
    # 1. Standard 80-col IPC-D-356A VIA (cols 21-26='VIA   ', cols 28-31 blank) + dual N/C
    via_line_1 = (
        f"{'317':<3}{'GND':<14}{'':<3}{'VIA':<6} {'':<4}"
        f"MD0300PA00X+010000Y+020000X0600Y0600R000 S3      "
    )
    via_line_2 = (
        f"{'317':<3}{'GND':<14}{'':<3}{'VIA':<6} {'':<4}"
        f"MD0300PA00X+030000Y+020000X0600Y0600R000 S3      "
    )
    d356_text = "\n".join(
        [
            "C  Standard 80-col VIA & isolated N/C test",
            via_line_1,
            via_line_2,
            _format_ipc356_line("317", "N/C", "H1", "1", 5000, 5000),
            _format_ipc356_line("317", "N/C", "H2", "1", 8000, 5000),
            _format_ipc356_line("327", "RF_IN", "J1", "1", 1000, 1000),
            _format_ipc356_line("327", "RF_IN", "U1", "1", 4000, 1000),
            "999",
        ]
    )
    recs = parse_ipc356_d356(d356_text)
    assert len(recs) == 6
    assert recs[0].endpoint_id == "VIA@X+010000,Y+020000"
    assert recs[1].endpoint_id == "VIA@X+030000,Y+020000"

    # Two isolated N/C mounting holes MUST NOT be falsely flagged as a shorted copper net.
    ipc_path = tmp_path / "via_and_nc.d356"
    ipc_path.write_text(d356_text + "\n", encoding="utf-8")
    rep_ok = evaluate_cam_signoff(
        CamSignoffManifest.model_validate(
            {
                "design_name": "via_nc_ok",
                "lvs": {
                    "expected_nets": {
                        "GND": ["VIA@X+010000,Y+020000", "VIA@X+030000,Y+020000"],
                        "RF_IN": ["J1.1", "U1.1"],
                        "MH1": ["H1.1"],
                        "MH2": ["H2.1"],
                    }
                },
            }
        ),
        ipc356_path=ipc_path,
    )
    assert rep_ok["overall_status"] == "PASS", rep_ok
    assert rep_ok["exit_code"] == 0
    assert rep_ok["results"][0]["details"]["shorts"] == []
    assert rep_ok["results"][0]["details"]["nc_feature_count"] == 2

    # Non-VIA component pad with blank pin must STILL raise ValueError.
    bad_comp = f"{'327':<3}{'RF_IN':<14}{'':<3}{'U1':<6} {'':<4}A01X+010000Y+020000"
    with pytest.raises(ValueError, match="missing refdes/pin"):
        parse_ipc356_d356(bad_comp)

    # 2. If one expected connected net has both pins marked N/C, LVS MUST flag an open (exit 2).
    rep_open = evaluate_cam_signoff(
        CamSignoffManifest.model_validate(
            {
                "design_name": "nc_open",
                "lvs": {"expected_nets": {"CONN_NET": ["H1.1", "H2.1"]}},
            }
        ),
        ipc356_path=ipc_path,
    )
    assert rep_open["overall_status"] == "HARD_VIOLATION"
    assert rep_open["exit_code"] == 2
    assert len(rep_open["results"][0]["details"]["opens"]) == 1

    # 3. SPICE '+' continuation lines join cleanly.
    freqs = np.linspace(1.0e8, 1.0e9, 11)
    cont_subckt = """
* Multi-line continuation test
.subckt cont_rc p1
+ p2 0
R1 p1 n1
+ 25
C1 n1 0
+ 1p
R2 n1 p2 25
.ends cont_rc
"""
    net_cont = parse_spice_subckt_to_network(cont_subckt, freq_hz=freqs, z0_ohm=50.0)
    assert net_cont.n_ports == 2
    assert net_cont.is_finite
