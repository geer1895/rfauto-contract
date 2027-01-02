"""Synthetic unit tests for rfauto-contract v1.8.0 feedback & bridge upgrades."""

from __future__ import annotations

import hashlib
import json
import math
import zipfile
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from rfauto_contract import __version__
from rfauto_contract.checks.cam_signoff import (
    CamSignoffManifest,
    GeometricEquivSpec,
    convert_helm_cam_equiv,
    evaluate_cam_signoff,
)
from rfauto_contract.checks.filter_forensics import (
    _detect_passband,
    _extract_cameron_transversal,
    audit_filter_network,
)
from rfauto_contract.checks.fixture_forensics import check_vna_12term_error_box
from rfauto_contract.checks.large_signal_forensics import audit_large_signal_file
from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import NetworkData
from rfauto_contract.integrations.cli import app
from rfauto_contract.integrations.mcp_server import rf_audit_cam_signoff, rf_audit_filter
from rfauto_contract.io.contract_loader import resolve_glob_paths
from rfauto_contract.io.rfpack import load_rfpack
from rfauto_contract.io.touchstone import TouchstoneLoadError, load_touchstone, write_touchstone
from rfauto_contract.services.budget import (
    DEMO_5P8GHZ_RX_BUDGET,
    LinkBudgetSpec,
    emit_stage_contracts,
    evaluate_link_budget,
)

runner = CliRunner()


def _make_butterworth_bpf(
    f0_hz: float = 5.0e9,
    bw_hz: float = 0.5e9,
    n_order: int = 3,
    freqs_hz: np.ndarray | None = None,
    q_loss: float = 0.0,
) -> NetworkData:
    """Synthesize a clean lossless/lossy Chebyshev-like/Butterworth 2-port BPF."""
    if freqs_hz is None:
        freqs_hz = np.linspace(f0_hz - 2.0 * bw_hz, f0_hz + 2.0 * bw_hz, 241)
    omega = (f0_hz / bw_hz) * (freqs_hz / f0_hz - f0_hz / freqs_hz)
    # 2-pole or 3-pole exact Butterworth polynomial
    if n_order == 2:
        p = 1.0 + 1j * math.sqrt(2.0) * (omega + (-1j * q_loss)) + (1j * (omega - 1j * q_loss)) ** 2
        s21 = 1.0 / p
        s11 = -((omega) ** 2) / (1.0 + 1j * math.sqrt(2.0) * omega - omega**2)
    else:
        s_var = 1j * (omega - 1j * q_loss)
        denom = s_var**3 + 2.0 * s_var**2 + 2.0 * s_var + 1.0
        s21 = 1.0 / denom
        jw = 1j * omega
        s11 = jw**3 / (jw**3 + 2.0 * jw**2 + 2.0 * jw + 1.0)
    if q_loss > 0.0:
        # Ensure strict 2-port passivity (singular values of symmetric [[a,b],[b,a]] are |a +/- b|)
        sv_max = np.maximum(np.abs(s11 + s21), np.abs(s11 - s21))
        scale = np.where(sv_max > 0.98, 0.98 / sv_max, 1.0)
        s11 = s11 * scale
        s21 = s21 * scale
    s = np.zeros((freqs_hz.size, 2, 2), dtype=np.complex128)
    s[:, 0, 0] = s11
    s[:, 1, 1] = s11
    s[:, 1, 0] = s21
    s[:, 0, 1] = s21
    return NetworkData(
        freq_hz=freqs_hz,
        s=s,
        z0=np.array([50.0 + 0j, 50.0 + 0j]),
        name="syn_bpf",
    )


def test_version_144_and_root_flag() -> None:
    assert __version__ == "1.10.0"
    res_long = runner.invoke(app, ["--version"])
    assert res_long.exit_code == 0
    assert "rf-contract 1.10.0" in res_long.stdout
    res_short = runner.invoke(app, ["-V"])
    assert res_short.exit_code == 0
    assert "rf-contract 1.10.0" in res_short.stdout
    res_sub = runner.invoke(app, ["version"])
    assert res_sub.exit_code == 0
    assert "rf-contract 1.10.0" in res_sub.stdout


def test_detect_passband_validation_and_modes() -> None:
    freqs = np.linspace(1e9, 10e9, 361)
    # Main lobe around 4 GHz + harmonic lobe around 8 GHz
    s21_mag = np.exp(-(((freqs - 4.0e9) / 0.45e9) ** 2)) + 0.92 * np.exp(
        -(((freqs - 8.0e9) / 0.25e9) ** 2)
    )
    s21 = np.clip(s21_mag, 1e-4, 0.98).astype(np.complex128)
    # Good match inside [3.85, 4.15] GHz only
    s11_mag = np.where((freqs >= 3.85e9) & (freqs <= 4.15e9), 0.1, 0.6)
    s11 = s11_mag.astype(np.complex128)

    with pytest.raises(ValueError, match="both f0_hz and bw_hz"):
        _detect_passband(freqs, s21, s11, f0_hz=4.0e9)
    with pytest.raises(ValueError, match="both f0_hz and bw_hz"):
        _detect_passband(freqs, s21, s11, bw_hz=0.5e9)
    with pytest.raises(ValueError, match="bw_hz"):
        _detect_passband(freqs, s21, s11, f0_hz=4.0e9, bw_hz=0.0)

    # Auto mode must NOT bridge the harmonic lobe at 8 GHz
    f0, bw, f_lo, f_hi, _mask, mode, bw_3db = _detect_passband(freqs, s21, s11)
    assert mode == "auto_rl_window"
    assert f_lo >= 3.8e9 and f_hi <= 4.2e9
    assert bw < bw_3db
    assert 3.9e9 < f0 < 4.1e9

    # Fallback when RL never reaches 8 dB inside the -3 dB lobe
    s11_poor = np.full_like(freqs, 0.7, dtype=np.complex128)
    _f0_f, _bw_f, fl_f, fh_f, _m_f, mode_f, _bw3_f = _detect_passband(freqs, s21, s11_poor)
    assert mode_f == "auto_3db_fallback"
    assert fh_f < 5.0e9 and fl_f > 3.0e9


def test_filter_audit_overcoupled_hump_still_abstains_and_proto_diagnostics() -> None:
    freqs = np.linspace(4.0e9, 6.0e9, 201)
    net = _make_butterworth_bpf(f0_hz=5.0e9, bw_hz=0.5e9, n_order=3, freqs_hz=freqs, q_loss=0.03)
    # Inject a passive mid-band RL < 8 dB mismatch hump while outer passband edges match
    s_mod = net.s.copy()
    hump_mask = (freqs >= 4.95e9) & (freqs <= 5.05e9)
    s_mod[hump_mask, 0, 0] = 0.48  # RL ~ 6.4 dB < 8 dB
    s_mod[hump_mask, 1, 1] = 0.48
    s_mod[hump_mask, 1, 0] = 0.78j  # |s11 +/- s21| = sqrt(0.48^2+0.78^2) = 0.916 <= 1.0
    s_mod[hump_mask, 0, 1] = 0.78j
    hump_net = NetworkData(freq_hz=freqs, s=s_mod, z0=net.z0, name="overcoupled_hump")

    res_hump = audit_filter_network(hump_net)
    assert res_hump.status == CheckStatus.OUT_OF_SCOPE
    assert res_hump.details["reason_code"] == "FILTER_MISMATCHED_RL_LT_8DB"
    assert res_hump.details["passband_detection_mode"] == "auto_rl_window"
    assert res_hump.details["bw_3db_hz"] > 0.0

    # Healthy filter in auto mode trims to RL >= 8 dB and exposes prototype_diagnostics
    res_ok = audit_filter_network(net)
    assert res_ok.details["passband_detection_mode"] == "auto_rl_window"
    assert "prototype_diagnostics" in res_ok.details
    pd = res_ok.details["prototype_diagnostics"]
    assert pd["derived"] is True
    assert pd["optimization_used"] is False
    assert isinstance(pd["reflection_zeros_hz"], list)
    assert pd["qe_estimate"] is not None and pd["qe_estimate"] > 0.0
    assert pd["km_estimate"] is not None and pd["km_estimate"] > 0.0


def test_filter_audit_non_passive_exit_2_cli_and_mcp(tmp_path: Path) -> None:
    freqs = np.linspace(4.0e9, 6.0e9, 41)
    s = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s[:, 1, 0] = 1.25  # non-passive gain > 1
    s[:, 0, 1] = 1.25
    net = NetworkData(freq_hz=freqs, s=s, z0=np.array([50.0 + 0j, 50.0 + 0j]), name="active_bad")
    s2p = write_touchstone(net, tmp_path / "active_filter.s2p")

    cli_res = runner.invoke(app, ["filter-audit", str(s2p), "--json"])
    assert cli_res.exit_code == 2
    payload = json.loads(cli_res.stdout)
    assert payload["tier"] == VerdictTier.HARD_VIOLATION.value
    assert payload["details"]["reason_code"] == "FILTER_NON_PASSIVE"

    mcp_res = rf_audit_filter(str(s2p))
    assert mcp_res["exit_code"] == 2
    assert mcp_res["is_error"] is True

    # CLI exits 3 when only one of --f0-ghz / --bw-ghz is provided (on a passive network)
    p_ok = write_touchstone(_make_butterworth_bpf(), tmp_path / "passive_filter.s2p")
    one_sided = runner.invoke(app, ["filter-audit", str(p_ok), "--f0-ghz", "5.0"])
    assert one_sided.exit_code == 3


def test_extract_cameron_picks_smaller_rmse_on_dual_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rfauto_contract.checks import filter_forensics as ff

    def _fake_try(omega, s_band, *, immittance_kind, **kwargs):
        if immittance_kind == "Y":
            return {"extracted": False, "reason_code": "Y_FAIL", "fit_rel_rmse": 0.42}
        return {"extracted": False, "reason_code": "Z_FAIL", "fit_rel_rmse": 0.11}

    monkeypatch.setattr(ff, "_try_transversal_from_immittance", _fake_try)
    om = np.linspace(-2.0, 2.0, 21)
    s = np.zeros((21, 2, 2), dtype=np.complex128)
    best = _extract_cameron_transversal(om, s)
    assert best["extracted"] is False
    assert best["reason_code"] == "Z_FAIL"
    assert best["fit_rel_rmse"] == pytest.approx(0.11)


def test_helm_cam_equiv_bridge_anisotropic_and_dc_lvs(tmp_path: Path) -> None:
    raw_ok = {
        "design_name": "syn_board_a",
        "ref_copper_layers": 4,
        "cand_copper_layers": 4,
        "max_hausdorff_um": 2.1,
        "tol_hausdorff_um": 5.0,
        "max_xor_ratio": 0.002,
        "tol_xor_ratio": 0.005,
        "chirality_determinant": 1.0,
        "scale_x": 1.0,
        "scale_z": 1.0,
        "scale_match": True,
        "dc_lvs": {"passed": True, "shorts": [], "opens": [], "port_swaps": []},
    }
    geom, dc_lvs = convert_helm_cam_equiv(raw_ok)
    assert geom.expected_layer_count == 4
    assert geom.actual_layer_count == 4
    assert geom.hausdorff_um == pytest.approx(2.1)
    assert geom.max_hausdorff_um == pytest.approx(5.0)
    assert dc_lvs is not None and dc_lvs["passed"] is True

    # Direct validation via @model_validator(mode="before")
    coerced = GeometricEquivSpec.model_validate(raw_ok)
    assert coerced.hausdorff_um == pytest.approx(2.1)

    # Normal GeometricEquivSpec keeps strict extra="forbid"
    with pytest.raises(ValidationError):
        GeometricEquivSpec.model_validate(
            {"expected_layer_count": 2, "actual_layer_count": 2, "unknown_key": 123}
        )

    # Anisotropic 2x / 0.5x must NOT cancel to 1.0
    aniso = dict(raw_ok, scale_x=2.0, scale_z=0.5, scale_match=False)
    geom_aniso, _ = convert_helm_cam_equiv(aniso)
    assert geom_aniso.scale_factor == pytest.approx(2.0)
    assert geom_aniso.scale_tol == pytest.approx(1e-6)

    # CLI with --cam-equiv-json and NO positional manifest
    ok_path = tmp_path / "helm_ok.json"
    ok_path.write_text(json.dumps(raw_ok), encoding="utf-8")
    cli_ok = runner.invoke(app, ["cam-signoff", "--cam-equiv-json", str(ok_path), "--json"])
    assert cli_ok.exit_code == 0
    rep_ok = json.loads(cli_ok.stdout)
    assert any(r["rule_id"] == "checks.cam.helm_dc_lvs" for r in rep_ok["results"])

    # scale_match: True must NOT bypass scale_tol=1e-6 HARD_VIOLATION (v1.8.0 fix)
    bypass_try = dict(raw_ok, scale_x=1.001, scale_z=1.0, scale_match=True)
    mcp_bypass = rf_audit_cam_signoff(cam_equiv_json=bypass_try)
    assert mcp_bypass["exit_code"] == 2
    assert mcp_bypass["is_error"] is True

    # DC-LVS short triggers HARD_VIOLATION exit 2
    bad_lvs = dict(raw_ok, dc_lvs={"passed": False, "shorts": ["NET1-GND"], "opens": []})
    bad_path = tmp_path / "helm_bad.json"
    bad_path.write_text(json.dumps(bad_lvs), encoding="utf-8")
    cli_bad = runner.invoke(app, ["cam-signoff", "--cam-equiv-json", str(bad_path), "--json"])
    assert cli_bad.exit_code == 2
    mcp_bad = rf_audit_cam_signoff(cam_equiv_json=bad_lvs)
    assert mcp_bad["exit_code"] == 2
    assert mcp_bad["is_error"] is True

    # sub_boards non-recursive support
    sb_manifest = CamSignoffManifest.model_validate(
        {
            "design_name": "panel",
            "sub_boards": [
                {
                    "name": "rf_tile_1",
                    "geometric_equiv": {
                        "expected_layer_count": 2,
                        "actual_layer_count": 2,
                        "hausdorff_um": 1.0,
                    },
                }
            ],
        }
    )
    sb_rep = evaluate_cam_signoff(sb_manifest)
    assert sb_rep["exit_code"] == 0
    assert sb_rep["sub_boards"][0]["name"] == "rf_tile_1"

    # Nested sub_boards forbidden (non-recursive)
    with pytest.raises(ValidationError):
        CamSignoffManifest.model_validate(
            {"design_name": "bad", "sub_boards": [{"name": "a", "sub_boards": []}]}
        )


def test_cad_cam_snp_phase_offset_remediation_hint(tmp_path: Path) -> None:
    freqs = np.linspace(1e9, 5e9, 41)
    s_cad = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s_cad[:, 0, 0] = 0.08 * np.exp(-1j * 2 * np.pi * freqs * 10e-12)
    s_cad[:, 1, 1] = 0.08 * np.exp(-1j * 2 * np.pi * freqs * 10e-12)
    s_cad[:, 1, 0] = 0.90 * np.exp(-1j * 2 * np.pi * freqs * 20e-12)
    s_cad[:, 0, 1] = s_cad[:, 1, 0]
    # Pure 15 ps port-delay / reference-plane offset on CAM side
    tau = 15e-12
    ph = np.exp(-1j * 2 * np.pi * freqs * tau)
    s_cam = s_cad.copy()
    s_cam[:, 0, 0] *= ph * ph
    s_cam[:, 1, 1] *= ph * ph
    s_cam[:, 1, 0] *= ph * ph
    s_cam[:, 0, 1] *= ph * ph

    p_cad = write_touchstone(
        NetworkData(freq_hz=freqs, s=s_cad, z0=np.array([50.0, 50.0], dtype=np.complex128)),
        tmp_path / "cad.s2p",
    )
    p_cam = write_touchstone(
        NetworkData(freq_hz=freqs, s=s_cam, z0=np.array([50.0, 50.0], dtype=np.complex128)),
        tmp_path / "cam.s2p",
    )
    rep = evaluate_cam_signoff(
        CamSignoffManifest(design_name="phase_offset_demo"),
        cad_snp_path=p_cad,
        cam_snp_path=p_cam,
    )
    assert rep["exit_code"] == 1
    arb = rep["results"][0]
    assert arb["status"] == "FAIL"
    assert arb["remediation_hint"] is not None
    assert "reference plane" in arb["remediation_hint"].lower()
    assert arb["details"]["phase_offset_suspected"] is True


def test_cross_tool_json_and_io_hardening(tmp_path: Path) -> None:
    # 1. phd_x_parameters 4D array support
    xs_re = np.zeros((2, 2, 2, 2), dtype=np.float64)
    xs_im = np.zeros((2, 2, 2, 2), dtype=np.float64)
    xs_re[1, 0, 0, 0] = 0.85
    phd_path = tmp_path / "phd_xparam.json"
    phd_path.write_text(
        json.dumps(
            {
                "model_kind": "phd_x_parameters",
                "n_ports": 2,
                "f0_hz": 3.5e9,
                "pin_dbm": 0.0,
                "x_s_re": xs_re.tolist(),
                "x_s_im": xs_im.tolist(),
            }
        ),
        encoding="utf-8",
    )
    res_phd = audit_large_signal_file(phd_path)
    assert res_phd["source_format"] == "phd_x_parameters"
    assert res_phd["exit_code"] == 0

    # 2. load_pull_receipt unwrap
    lp_path = tmp_path / "lp_wrapped.json"
    lp_path.write_text(
        json.dumps(
            {
                "load_pull_receipt": {
                    "z0_ohm": 50.0,
                    "states": [
                        {
                            "freq_hz": 3.5e9,
                            "gamma_l": [0.2, 0.1],
                            "pin_dbm": 10.0,
                            "pout_dbm": 25.0,
                            "pdc_w": 1.0,
                        }
                    ],
                }
            }
        ),
        encoding="utf-8",
    )
    res_lp = audit_large_signal_file(lp_path)
    assert res_lp["exit_code"] == 0
    assert res_lp["n_states"] == 1

    # 3. vna-12term complex [[re, im]] and [{"re": ..., "im": ...}] arrays
    r_vna = check_vna_12term_error_box(
        {
            "e00": [[0.005, 0.002], [0.004, -0.003]],
            "e11": [{"re": 0.02, "im": 0.01}, {"re": 0.01, "im": -0.02}],
            "e22": [0.02, 0.03],
        }
    )
    assert r_vna.status == CheckStatus.PASS

    # 4. rfpack files_sha256 verification + non-JSON member safety
    ts_bytes = b"# GHz S RI R 50\n1.0 0.0 0.0 1.0 0.0 1.0 0.0 0.0 0.0\n"
    ts_sha = hashlib.sha256(ts_bytes).hexdigest()
    note_bytes = b"synthetic readme note\n"
    bad_zip = tmp_path / "bad_sha.rfpack.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("nominal.s2p", ts_bytes)
        zf.writestr("notes.txt", note_bytes)
        zf.writestr(
            "manifest.json",
            json.dumps(
                {
                    "schema_version": "1.0",
                    "bundle_type": "rfauto_rfpack",
                    "touchstone": "nominal.s2p",
                    "touchstone_sha256": ts_sha,
                    "files": {"notes": "notes.txt"},
                    "files_sha256": {"notes": "0" * 64},
                }
            ),
        )
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_rfpack(bad_zip)

    ok_zip = tmp_path / "ok_non_json.rfpack.zip"
    with zipfile.ZipFile(ok_zip, "w") as zf:
        zf.writestr("nominal.s2p", ts_bytes)
        zf.writestr("notes.txt", note_bytes)
        zf.writestr(
            "manifest.json",
            json.dumps(
                {
                    "schema_version": "1.0",
                    "bundle_type": "rfauto_rfpack",
                    "touchstone": "nominal.s2p",
                    "touchstone_sha256": ts_sha,
                    "files": {"notes": "notes.txt"},
                    "files_sha256": {"notes": hashlib.sha256(note_bytes).hexdigest()},
                }
            ),
        )
    loaded = load_rfpack(ok_zip)
    assert loaded["payloads"]["notes"]["is_json"] is False

    # 5. feasibility --er ASCII help + array-scan missing --positions explicit error
    feas_help = runner.invoke(app, ["feasibility", "--help"])
    assert "er >= 1" in feas_help.stdout
    assert "εr" not in feas_help.stdout
    s2p = write_touchstone(_make_butterworth_bpf(), tmp_path / "arr.s2p")
    arr_res = runner.invoke(
        app, ["array-scan", str(s2p), "--positions", str(tmp_path / "no_such_pos.json")]
    )
    assert arr_res.exit_code == 3
    assert "not found" in (arr_res.stderr or arr_res.output).lower()

    # 6. resolve_glob_paths checks literal path existence before treating '[' as glob
    bracket_file = tmp_path / "dut[0].s2p"
    bracket_file.write_bytes(ts_bytes)
    resolved = resolve_glob_paths(["dut[0].s2p"], tmp_path)
    assert resolved == [bracket_file.resolve()]

    # 7. budget emit_stage_contracts preserves Unicode (allow_unicode=True)
    uni_budget = json.loads(json.dumps(DEMO_5P8GHZ_RX_BUDGET))
    uni_budget["name"] = "射频链路预算"
    uni_budget["stages"][0]["name"] = "天线"
    b_res = evaluate_link_budget(LinkBudgetSpec.model_validate(uni_budget))
    emitted = emit_stage_contracts(b_res, tmp_path / "stages")
    assert "\\u" not in emitted[0].read_text(encoding="utf-8")

    # 8. TS 2.1 strict non-UTF-8 still raises TouchstoneLoadError
    bad_ts21 = tmp_path / "bad_v21.ts"
    bad_ts21.write_bytes(b"[Version] 2.1\n! \xff\xfe bad bytes\n[End]\n")
    with pytest.raises(TouchstoneLoadError):
        load_touchstone(bad_ts21)
