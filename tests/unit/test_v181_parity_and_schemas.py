"""Regression tests for rfauto-contract v1.8.1 CLI/MCP parity, schemas, and honest docs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner

import rfauto_contract
from rfauto_contract.checks import time_domain as td_mod
from rfauto_contract.checks.cam_signoff import CamSignoffManifest
from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, NetworkData
from rfauto_contract.integrations import cli as cli_mod
from rfauto_contract.integrations.cli import app
from rfauto_contract.integrations.mcp_server import rf_diff_sparams
from rfauto_contract.io.contract_loader import export_contract_json_schema
from rfauto_contract.io.touchstone import write_touchstone
from rfauto_contract.services.budget import LinkBudgetSpec

REPO_ROOT = Path(__file__).resolve().parents[2]
runner = CliRunner()


def _write_passive_2p(
    path: Path, *, s21_scale: float = 0.85, z0: float = 50.0, port_names: tuple[str, ...] = ()
) -> Path:
    freqs = np.linspace(1.0e9, 4.0e9, 16)
    s = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    phase = np.exp(-1j * 2.0 * np.pi * freqs * 100e-12)
    s[:, 0, 0] = 0.05
    s[:, 1, 1] = 0.05
    s[:, 1, 0] = s21_scale * phase
    s[:, 0, 1] = s21_scale * phase
    net = NetworkData(
        freq_hz=freqs,
        s=s,
        z0=np.full(2, z0, dtype=np.complex128),
        name=path.stem,
        port_names=port_names,
    )
    write_touchstone(net, path)
    return path


def _write_passive_4p(path: Path, *, z0: float = 50.0) -> Path:
    freqs = np.linspace(1.0e9, 4.0e9, 16)
    s = np.zeros((freqs.size, 4, 4), dtype=np.complex128)
    phase = np.exp(-1j * 2.0 * np.pi * freqs * 80e-12)
    for i in range(4):
        s[:, i, i] = 0.05
    # Pair (1,3) coupled to (2,4) with clean differential transmission
    s[:, 2, 0] = s[:, 0, 2] = 0.7 * phase
    s[:, 3, 1] = s[:, 1, 3] = 0.7 * phase
    s[:, 1, 0] = s[:, 0, 1] = 0.05 * phase
    s[:, 3, 2] = s[:, 2, 3] = 0.05 * phase
    net = NetworkData(
        freq_hz=freqs,
        s=s,
        z0=np.full(4, z0, dtype=np.complex128),
        name=path.stem,
    )
    write_touchstone(net, path)
    return path


def test_v181_version_and_docs_sync() -> None:
    assert rfauto_contract.__version__ == "1.10.0"
    s1 = (REPO_ROOT / "skills" / "rfauto-contract" / "SKILL.md").read_bytes()
    s2 = (REPO_ROOT / ".agents" / "skills" / "rfauto-contract" / "SKILL.md").read_bytes()
    assert s1 == s2

    en_doc = (REPO_ROOT / "docs" / "TECHNICAL_OVERVIEW.md").read_text(encoding="utf-8")
    zh_doc = (REPO_ROOT / "docs" / "TECHNICAL_OVERVIEW_zh.md").read_text(encoding="utf-8")
    assert "linear-programming feasibility ball" not in en_doc
    assert "基于线性规划的可行域评估" not in zh_doc
    assert "4-axis feasibility" in en_doc
    assert "4 轴可行域评估" in zh_doc


@pytest.mark.parametrize(
    ("kind", "filename", "live_fn"),
    [
        ("contract", "rfauto_contract.schema.json", export_contract_json_schema),
        ("budget", "link-budget.schema.json", LinkBudgetSpec.model_json_schema),
        ("cam", "cam-signoff.schema.json", CamSignoffManifest.model_json_schema),
    ],
)
def test_all_three_persisted_schemas_zero_drift(
    kind: str, filename: str, live_fn: Any
) -> None:
    schema_path = REPO_ROOT / "schemas" / filename
    assert schema_path.is_file(), f"Missing persisted schema: {schema_path}"
    on_disk = json.loads(schema_path.read_text(encoding="utf-8"))
    live = live_fn()
    assert on_disk == live, (
        f"Schema drift in {filename}! "
        f"Regenerate via: rfauto-contract schema --kind {kind} --out schemas/{filename}"
    )

    res = runner.invoke(app, ["schema", "--kind", kind])
    assert res.exit_code == 0, res.output
    assert json.loads(res.stdout) == live


def test_cli_stability_diff_pairs_and_z_ref(tmp_path: Path) -> None:
    s4p = _write_passive_4p(tmp_path / "diff4.s4p", z0=50.0)
    res = runner.invoke(
        app,
        ["stability", str(s4p), "--diff-pairs", "1,3;2,4", "--json"],
    )
    assert res.exit_code == 0, res.output
    doc = json.loads(res.stdout)
    assert doc["n_ports"] == 4
    assert doc["differential_pairs"] == [[1, 3], [2, 4]]
    assert "differential_mode" in doc

    s2p = _write_passive_2p(tmp_path / "z50.s2p", z0=50.0)
    res50 = runner.invoke(app, ["stability", str(s2p), "--z-ref", "50", "--json"])
    res75 = runner.invoke(app, ["stability", str(s2p), "--z-ref", "75", "--json"])
    assert res50.exit_code == 0, res50.output
    assert res75.exit_code == 0, res75.output
    assert (
        json.loads(res50.stdout)["summary"]["min_mu1"]
        != json.loads(res75.stdout)["summary"]["min_mu1"]
    )

    bad = runner.invoke(app, ["stability", str(s4p), "--diff-pairs", "1,2,3"])
    assert bad.exit_code == 3


def test_cli_diagnose_z_ref_and_diff_pairs(tmp_path: Path) -> None:
    s4p = _write_passive_4p(tmp_path / "diag4.s4p", z0=50.0)
    res = runner.invoke(
        app,
        [
            "diagnose",
            str(s4p),
            "--z-ref",
            "75",
            "--diff-pairs",
            "[[1,2],[3,4]]",
            "--stability",
            "--json",
        ],
    )
    assert res.exit_code == 0, res.output
    doc = json.loads(res.stdout)
    assert doc["metadata"]["z_ref_ohm"] == 75.0
    assert doc["metadata"]["stability_analysis"]["n_ports"] == 4

    bad = runner.invoke(app, ["diagnose", str(s4p), "--diff-pairs", ""])
    assert bad.exit_code == 3


def test_cli_diff_arbitrate_json_and_markdown(tmp_path: Path) -> None:
    base = _write_passive_2p(tmp_path / "base.s2p", s21_scale=0.85, port_names=("IN", "OUT"))
    same = _write_passive_2p(tmp_path / "same.s2p", s21_scale=0.85, port_names=("IN", "OUT"))
    diff = _write_passive_2p(tmp_path / "diff.s2p", s21_scale=0.40, port_names=("IN", "OUT"))

    res_pass = runner.invoke(app, ["diff", str(base), str(same), "--arbitrate", "--json"])
    assert res_pass.exit_code == 0, res_pass.output
    doc_pass = json.loads(res_pass.stdout)
    assert doc_pass["rule_id"] == "checks.arbitration"
    assert doc_pass["status"] == "PASS"
    assert doc_pass["exit_code"] == 0

    res_md = runner.invoke(app, ["diff", str(base), str(same), "--arbitrate", "--markdown"])
    assert res_md.exit_code == 0, res_md.output
    assert "checks.arbitration" in res_md.stdout

    res_fail = runner.invoke(app, ["diff", str(base), str(diff), "--arbitrate", "--json"])
    assert res_fail.exit_code == 1, res_fail.output
    doc_fail = json.loads(res_fail.stdout)
    assert doc_fail["status"] == "FAIL"
    assert doc_fail["exit_code"] == 1

    res_both = runner.invoke(
        app, ["diff", str(base), str(same), "--arbitrate", "--markdown", "--json"]
    )
    assert res_both.exit_code == 3


def test_cli_array_scan_weights_and_scan_angles(tmp_path: Path) -> None:
    freqs = np.linspace(2.4e9, 2.5e9, 8)
    s = np.zeros((freqs.size, 4, 4), dtype=np.complex128)
    for i in range(4):
        s[:, i, i] = 0.08
        for j in range(4):
            if i != j:
                s[:, i, j] = 0.06 / abs(i - j) * np.exp(-1j * 0.3 * abs(i - j))
    s4p = tmp_path / "arr.s4p"
    write_touchstone(
        NetworkData(freq_hz=freqs, s=s, z0=np.full(4, 50.0, dtype=np.complex128), name="arr"),
        s4p,
    )
    pos = json.dumps([[0.0, 0.0], [0.06, 0.0], [0.12, 0.0], [0.18, 0.0]])
    weights_file = tmp_path / "weights.json"
    weights_file.write_text(
        json.dumps([1.0, [0.8, 0.2], {"re": 0.8, "im": -0.2}, 1.0]),
        encoding="utf-8",
    )
    angles_file = tmp_path / "angles.json"
    angles_file.write_text(json.dumps([[0.0, 0.0], [30.0, 0.0], [45.0, 90.0]]), encoding="utf-8")

    res = runner.invoke(
        app,
        [
            "array-scan",
            str(s4p),
            "--positions",
            pos,
            "--weights",
            str(weights_file),
            "--scan-angles-deg",
            str(angles_file),
            "--json",
        ],
    )
    assert res.exit_code == 0, res.output
    doc = json.loads(res.stdout)
    assert doc["n_scan_angles"] == 3

    res_inline = runner.invoke(
        app,
        [
            "array-scan",
            str(s4p),
            "--positions",
            pos,
            "--weights",
            "[1, 0.5, 0.5, 1]",
            "--scan-angles-deg",
            "[[0, 0], [20, 45]]",
            "--json",
        ],
    )
    assert res_inline.exit_code == 0, res_inline.output
    doc_inline = json.loads(res_inline.stdout)
    assert doc_inline["n_scan_angles"] == 2
    assert doc_inline["worst_active_gamma"] != doc["worst_active_gamma"]

    res_bad = runner.invoke(
        app,
        [
            "array-scan",
            str(s4p),
            "--positions",
            pos,
            "--weights",
            "not-a-file-or-json",
        ],
    )
    assert res_bad.exit_code == 3


def test_cli_tdr_defensive_fail_exit_codes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    s2p = _write_passive_2p(tmp_path / "tdr.s2p")

    def _fake_cond_fail(*_args: Any, **_kwargs: Any) -> CheckResult:
        return CheckResult(
            rule_id="checks.time_domain.tdr",
            category="time_domain",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.FAIL,
            message="synthetic conditional fail",
        )

    monkeypatch.setattr(td_mod, "check_tdr_profile", _fake_cond_fail)
    res1 = runner.invoke(app, ["tdr", str(s2p), "--json"])
    assert res1.exit_code == 1

    def _fake_hard_fail(*_args: Any, **_kwargs: Any) -> CheckResult:
        return CheckResult(
            rule_id="checks.time_domain.tdr",
            category="time_domain",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.FAIL,
            message="synthetic hard fail",
        )

    monkeypatch.setattr(td_mod, "check_tdr_profile", _fake_hard_fail)
    res2 = runner.invoke(app, ["tdr", str(s2p), "--json"])
    assert res2.exit_code == 2


def test_mcp_rf_diff_sparams_fail_on_out_of_scope_and_tool_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rfauto_contract.integrations import mcp_server

    base = _write_passive_2p(tmp_path / "b.s2p")
    cand = _write_passive_2p(tmp_path / "c.s2p")

    def _fake_oos(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return {
            "diff_status": "OUT_OF_SCOPE",
            "any_regression": False,
            "any_disagreement": False,
            "diverged": False,
        }

    monkeypatch.setattr(mcp_server, "diff_networks", _fake_oos)
    out_default = rf_diff_sparams(str(base), str(cand))
    assert out_default["exit_code"] == 0
    assert out_default["is_error"] is False

    out_strict = rf_diff_sparams(str(base), str(cand), fail_on_out_of_scope=True)
    assert out_strict["exit_code"] == 1
    assert out_strict["is_error"] is True

    out_sym = rf_diff_sparams(str(base), str(cand), symmetric=True, fail_on_out_of_scope=True)
    assert out_sym["exit_code"] == 1
    assert out_sym["is_error"] is True

    # Confirm MCP tool registration count remains exactly 25.
    mcp_src = (
        REPO_ROOT / "src" / "rfauto_contract" / "integrations" / "mcp_server.py"
    ).read_text(encoding="utf-8")
    assert mcp_src.count("server.tool()(") == 25
    assert cli_mod.app is not None
