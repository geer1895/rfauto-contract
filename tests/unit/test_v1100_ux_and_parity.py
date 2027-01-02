"""Regression tests for v1.10.0 Phase 1B UX polish and CLI/MCP parity."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from rfauto_contract import __version__
from rfauto_contract.checks.causality import check_causality
from rfauto_contract.core.enums import CheckStatus
from rfauto_contract.core.models import NetworkData
from rfauto_contract.integrations.cli import app
from rfauto_contract.integrations.mcp_server import rf_audit_sparam, rf_resource_bounds_catalog
from rfauto_contract.reporters.cli_rich import RichCliReporter
from rfauto_contract.services.catalog import RuleCatalogService
from rfauto_contract.services.diagnosis import diagnose_network
from rfauto_contract.services.presets import BOUND_PRESETS, resolve_demo_preset

REPO_ROOT = Path(__file__).resolve().parents[2]
runner = CliRunner()


def _write_ts1_s2p(path: Path, s21: float, *, s11: float = 0.05) -> Path:
    lines = ["# GHz S RI R 50"]
    for k in range(21):
        f = 1.0 + 0.2 * k
        lines.append(f"{f:.3f} {s11:.6f} 0.0 {s21:.6f} 0.0 {s21:.6f} 0.0 {s11:.6f} 0.0")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_v1100_cli_and_mcp_ruling1_parity(tmp_path: Path) -> None:
    # 1. Passive non-passive excess (sigma_max = 1.0235): BOTH must return FAIL, rc=1, hard=False
    p_excess = _write_ts1_s2p(tmp_path / "测试 滤波器.s2p", s21=0.9735, s11=0.05)
    cli_res = runner.invoke(
        app, ["diagnose", str(p_excess), "--origin", "em_simulation", "--json"]
    )
    cli_doc = json.loads(cli_res.stdout)
    mcp_doc = rf_audit_sparam(str(p_excess), artifact_origin="em_simulation")
    assert cli_res.exit_code == cli_doc["exit_code"] == 1
    assert mcp_doc["exit_code"] == 1
    assert cli_doc["overall_status"] == mcp_doc["overall_status"] == "FAIL"
    assert cli_doc["has_hard_violation"] is False
    assert mcp_doc["has_hard_violation"] is False

    # 2. Corrupt NaN S-parameter: BOTH must return FAIL, rc=2, hard=True
    p_nan = tmp_path / "nan_corrupt.s2p"
    rows = ["# GHz S RI R 50"] + [
        f"{1.0 + 0.2 * k:.3f} {'nan' if k == 5 else '0.05'} 0.0 0.9 0.0 0.9 0.0 0.05 0.0"
        for k in range(21)
    ]
    p_nan.write_text("\n".join(rows) + "\n", encoding="utf-8")
    cli_nan = runner.invoke(app, ["diagnose", str(p_nan), "--origin", "em_simulation", "--json"])
    cli_nan_doc = json.loads(cli_nan.stdout)
    mcp_nan_doc = rf_audit_sparam(str(p_nan), artifact_origin="em_simulation")
    assert cli_nan.exit_code == cli_nan_doc["exit_code"] == 2
    assert mcp_nan_doc["exit_code"] == 2
    assert cli_nan_doc["has_hard_violation"] is True
    assert mcp_nan_doc["has_hard_violation"] is True

    # 3. Active BFU520 preset: BOTH must return WARN, rc=0, hard=False
    bfu = resolve_demo_preset("bfu520")
    cli_amp = runner.invoke(app, ["diagnose", str(bfu), "--origin", "vna_measurement", "--json"])
    cli_amp_doc = json.loads(cli_amp.stdout)
    mcp_amp_doc = rf_audit_sparam(str(bfu), artifact_origin="vna_measurement")
    assert cli_amp.exit_code == cli_amp_doc["exit_code"] == 0
    assert mcp_amp_doc["exit_code"] == 0
    assert cli_amp_doc["overall_status"] == mcp_amp_doc["overall_status"] == "WARN"
    assert mcp_amp_doc["has_hard_violation"] is False


def test_v1100_python_m_and_diagnose_presets(tmp_path: Path) -> None:
    proc = subprocess.run(
        [sys.executable, "-B", "-m", "rfauto_contract", "--version"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert f"rf-contract {__version__}" in proc.stdout

    lst = runner.invoke(app, ["diagnose", "--list-presets", "--json"])
    assert lst.exit_code == 0
    names = [p["name"] for p in json.loads(lst.stdout)["presets"]]
    assert names == ["bfu520", "data_delay_short", "data_ro_1"]

    for name in names:
        origin = "vna_measurement" if name == "bfu520" else "em_simulation"
        res = runner.invoke(app, ["diagnose", "--preset", name, "--origin", origin, "--json"])
        doc = json.loads(res.stdout)
        assert res.exit_code == doc["exit_code"]
        assert doc["exit_code"] in (0, 1)

    bad = runner.invoke(app, ["diagnose", "--preset", "nonexistent", "--json"])
    assert bad.exit_code == 3
    both = runner.invoke(
        app, ["diagnose", str(resolve_demo_preset("bfu520")), "--preset", "bfu520", "--json"]
    )
    assert both.exit_code == 3


def test_v1100_causality_reason_code_and_rich_table_width() -> None:
    f_short = np.linspace(1e9, 2e9, 8)
    s_short = np.zeros((8, 2, 2), dtype=np.complex128)
    s_short[:, 1, 0] = s_short[:, 0, 1] = 0.9
    net_short = NetworkData(freq_hz=f_short, s=s_short, z0=np.array([50.0, 50.0]))
    r_cau = check_causality(net_short)
    assert r_cau.status == CheckStatus.OUT_OF_SCOPE
    assert r_cau.details["reason_code"] == "INSUFFICIENT_FREQ_POINTS"

    s_nan = s_short.copy()
    s_nan[2, 0, 0] = np.nan
    r_nan = check_causality(NetworkData(freq_hz=f_short, s=s_nan, z0=np.array([50.0, 50.0])))
    assert r_nan.status == CheckStatus.OUT_OF_SCOPE
    assert r_nan.details["reason_code"] == "NON_FINITE_INPUT"

    rep = diagnose_network(net_short, origin="em_simulation", name="table_check.s2p")
    rendered = RichCliReporter().render(rep)
    assert "Data integrity verified" in rendered
    assert "INSUFFICIENT_FREQ_POINTS" not in rendered or "insufficient" in rendered
    # Ensure no row is silently clipped to 5-char fragments like 'Pass…' / 'Reci…'
    assert "Pass…" not in rendered
    assert "Reci…" not in rendered
    assert "inte…" not in rendered


def test_v1100_41_bounds_docs_and_x03_noise_floor_dbm() -> None:
    assert __version__ == "1.10.1"
    cat = RuleCatalogService().summary()
    assert cat["bounds_count"] == 41
    assert cat["core_rf_count"] == 31
    assert cat["rf_system_count"] == 10
    assert "41 RF-Bounds" in (rf_resource_bounds_catalog.__doc__ or "")
    assert "41 RF-Bounds" in (RuleCatalogService.__doc__ or "")

    # X-03: noise_floor_dbm without target_sfdr_db reports achievable_sfdr_db + explicit note
    from rfauto_contract.bounds.packs.system import Iip3SfdrCascadeRule
    from rfauto_contract.core.models import ContractSpec

    dev_dict, cfg = BOUND_PRESETS["iip3_sfdr_cascade"]
    spec = ContractSpec(name="x03_test", device=dev_dict)
    cfg_no_sfdr = {k: v for k, v in cfg.items() if k != "target_sfdr_db"}
    cfg_no_sfdr["noise_floor_dbm"] = -100.0
    res = Iip3SfdrCascadeRule().evaluate(spec, cfg_no_sfdr, REPO_ROOT)
    assert res.details["achievable_sfdr_db"] > 60.0
    assert "target_sfdr_db" in str(res.details.get("note", ""))

    # Web UI honesty: no hardcoded 2,580+ / 2,581 in wheel-served UI copy
    idx_html = (REPO_ROOT / "src/rfauto_contract/web/static/index.html").read_text(encoding="utf-8")
    assert "2,580+" not in idx_html and "2,581" not in idx_html
    assert "?v=1.10.1" in idx_html
    guide_js = (REPO_ROOT / "src/rfauto_contract/web/static/guide.js").read_text(encoding="utf-8")
    assert "2,581" not in guide_js
    state_js = (REPO_ROOT / "src/rfauto_contract/web/static/state.js").read_text(encoding="utf-8")
    assert "dsTotalAvailable: 3" in state_js
    s1 = (REPO_ROOT / "skills/rfauto-contract/SKILL.md").read_bytes()
    s2 = (REPO_ROOT / ".agents/skills/rfauto-contract/SKILL.md").read_bytes()
    assert s1 == s2 and b"\r" not in s1


@pytest.mark.parametrize("rel", ["src/rfauto_contract/__main__.py"])
def test_v1100_main_module_exists(rel: str) -> None:
    assert (REPO_ROOT / rel).is_file()


def test_v1100_sdist_covers_wheel_force_include_presets() -> None:
    import tomllib

    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    hatch = data["tool"]["hatch"]["build"]["targets"]
    force_inc = hatch["wheel"]["force-include"]
    sdist_inc = {p.lstrip("/") for p in hatch["sdist"]["include"]}
    for src_rel in force_inc:
        assert (REPO_ROOT / src_rel).is_file(), f"Missing force-include source: {src_rel}"
        assert src_rel in sdist_inc, (
            f"wheel.force-include {src_rel!r} missing from sdist.include (breaks sdist->wheel)"
        )


def test_v1100_redteam_strict_origin_symmetric_passivity_and_reasons(tmp_path: Path) -> None:
    from rfauto_contract.bounds.registry import create_default_bound_registry
    from rfauto_contract.checks.filter_forensics import audit_filter_network
    from rfauto_contract.core.models import ContractSpec

    # 1a. strict=True parity on active BFU520 preset: BOTH CLI and MCP must return exit_code=1
    bfu = resolve_demo_preset("bfu520")
    cli_strict = runner.invoke(
        app, ["diagnose", str(bfu), "--origin", "vna_measurement", "--strict", "--json"]
    )
    cli_strict_doc = json.loads(cli_strict.stdout)
    mcp_strict = rf_audit_sparam(str(bfu), artifact_origin="vna_measurement", strict=True)
    assert cli_strict.exit_code == cli_strict_doc["exit_code"] == 1
    assert mcp_strict["exit_code"] == 1

    # 1b. origin kwarg alias + "auto" + conflict + invalid origin (zero silent drop / crash)
    vna_hdr = tmp_path / "sweep_hdr.s2p"
    rows = ["# GHz S RI R 50"] + [
        f"{1.0 + 0.2 * k:.3f} 0.0 0.0 1.003 0.0 1.003 0.0 0.0 0.0"
        for k in range(21)
    ]
    vna_hdr.write_text("! Rohde & Schwarz ZVA40\n" + "\n".join(rows) + "\n", encoding="utf-8")
    r_alias = rf_audit_sparam(str(vna_hdr), origin="vna_measurement")
    assert r_alias["artifact_origin"] == "vna_measurement"
    assert r_alias["exit_code"] == 0
    r_auto = rf_audit_sparam(str(vna_hdr), origin="auto")
    assert r_auto["artifact_origin"] == "vna_measurement"
    assert r_auto["origin_inferred"] is True
    assert r_auto["origin_inference_reason"] == "header_vna_signature"
    r_conflict = rf_audit_sparam(
        str(vna_hdr), artifact_origin="vna_measurement", origin="em_simulation"
    )
    assert r_conflict["exit_code"] == 3 and r_conflict["is_error"] is True
    r_bad_origin = rf_audit_sparam(str(vna_hdr), origin="bogus")
    assert r_bad_origin["exit_code"] == 3 and r_bad_origin["is_error"] is True

    # 2. Symmetric reciprocal non-passive 2-port (|S21|==|S12|==1.5) MUST NOT be excused as active
    p_sym = _write_ts1_s2p(tmp_path / "sym_blowup.s2p", s21=1.5, s11=0.1)
    cli_sym = runner.invoke(app, ["diagnose", str(p_sym), "--origin", "em_simulation", "--json"])
    cli_sym_doc = json.loads(cli_sym.stdout)
    mcp_sym = rf_audit_sparam(str(p_sym), origin="em_simulation")
    assert cli_sym_doc["metadata"]["detected_active"] is False
    assert mcp_sym["detected_active"] is False
    assert cli_sym.exit_code == cli_sym_doc["exit_code"] == 1
    assert mcp_sym["exit_code"] == 1
    assert cli_sym_doc["overall_status"] == mcp_sym["overall_status"] == "FAIL"
    assert any(
        c["code"] == "PASSIVITY_UNCONVERGED_MESH"
        for c in cli_sym_doc["metadata"]["root_causes"]
    )

    # 3a. root_causes branches on causality reason_code (8 pts -> INSUFFICIENT_FREQ_POINTS)
    f_8 = np.linspace(1e9, 2e9, 8)
    s_8 = np.zeros((8, 2, 2), dtype=np.complex128)
    s_8[:, 1, 0] = s_8[:, 0, 1] = 0.9
    rep_8 = diagnose_network(NetworkData(freq_hz=f_8, s=s_8, z0=np.array([50.0, 50.0])))
    rc_codes = [c["code"] for c in rep_8.metadata["root_causes"]]
    assert "INSUFFICIENT_FREQ_POINTS" in rc_codes
    assert "BANDWIDTH_TOO_NARROW_CAUSALITY" not in rc_codes

    # 3b. checks.tdr and checks.undersampling emit specific reason_code on short sweeps
    f_4 = np.linspace(1e9, 2e9, 4)
    s_4 = np.zeros((4, 2, 2), dtype=np.complex128)
    s_4[:, 1, 0] = s_4[:, 0, 1] = 0.9
    rep_4 = diagnose_network(NetworkData(freq_hz=f_4, s=s_4, z0=np.array([50.0, 50.0])))
    by_id = {r.rule_id: r for r in rep_4.results}
    assert by_id["checks.tdr"].details["reason_code"] == "INSUFFICIENT_FREQ_POINTS"
    assert by_id["checks.undersampling"].details["reason_code"] == "INSUFFICIENT_FREQ_POINTS"

    # 3c. BoundRegistry.evaluate sets specific non-generic reason_code on OUT_OF_SCOPE
    reg = create_default_bound_registry(load_entry_points=False)
    spec_oos = ContractSpec(
        name="oos_rc",
        device={"passive": True, "reciprocal": True, "num_ports": 2},
        bounds={
            "cohn_filter_loss": {
                "qu": 0.5,
                "order": 3,
                "f_low": "3.4 GHz",
                "f_high": "3.6 GHz",
            }
        },
    )
    b_res = reg.evaluate_all(spec_oos, tmp_path)
    assert b_res[0].status == CheckStatus.OUT_OF_SCOPE
    assert b_res[0].details["reason_code"] in {"MISSING_PRECONDITIONS", "OUT_OF_MODEL_SCOPE"}

    # 4. FILTER_NON_PASSIVE carries layered remediation hint (--z-ref 50 / VNA / EM mesh)
    f_flt = np.linspace(2e9, 4e9, 41)
    s_flt = np.zeros((41, 2, 2), dtype=np.complex128)
    s_flt[:, 1, 0] = s_flt[:, 0, 1] = 1.05
    r_flt = audit_filter_network(NetworkData(freq_hz=f_flt, s=s_flt, z0=np.array([50.0, 50.0])))
    assert r_flt.details["reason_code"] == "FILTER_NON_PASSIVE"
    assert r_flt.remediation_hint is not None
    assert "--z-ref 50" in r_flt.remediation_hint
    assert "VNA" in r_flt.remediation_hint
