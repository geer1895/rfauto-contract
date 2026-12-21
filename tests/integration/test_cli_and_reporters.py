"""Integration tests covering all 5 reporters and full Typer CLI command matrix."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from typer.testing import CliRunner

from rfauto_contract.core.models import NetworkData
from rfauto_contract.engine import ContractRunner
from rfauto_contract.integrations.cli import app
from rfauto_contract.io import write_touchstone
from rfauto_contract.reporters import (
    JsonReporter,
    JUnitXmlReporter,
    MarkdownPRReporter,
    RichCliReporter,
    SingleFileHtmlReporter,
)

runner = CliRunner()


def _make_filter_s2p(path: Path, *, f0: float = 3.5e9, loss_db: float = 1.0) -> Path:
    freqs = np.linspace(3.0e9, 4.0e9, 51)
    s_jw = 1j * 2.0 * np.pi * freqs
    w0 = 2.0 * np.pi * f0
    dw = 2.0 * np.pi * 0.4e9
    q = w0 / dw
    norm_s = q * (s_jw / w0 + w0 / s_jw)
    loss = 10.0 ** (-loss_db / 20.0)
    h = loss / (1.0 + np.sqrt(2.0) * norm_s + norm_s**2)
    r = np.sqrt(np.maximum(0.0, 1.0 - np.abs(h) ** 2))
    s = np.zeros((51, 2, 2), dtype=np.complex128)
    s[:, 1, 0] = h
    s[:, 0, 1] = h
    phase_r = np.angle(h) + np.pi / 2.0
    s[:, 0, 0] = 0.8 * r * np.exp(1j * phase_r)
    s[:, 1, 1] = 0.8 * r * np.exp(1j * phase_r)
    return write_touchstone(
        NetworkData(freq_hz=freqs, s=s, z0=np.array([50.0, 50.0], dtype=np.complex128)),
        path,
    )


def test_cli_init_check_formats_and_exit_codes(tmp_path: Path) -> None:
    cfg = tmp_path / "rf-contract.yaml"
    res_init = runner.invoke(app, ["init", str(cfg)])
    assert res_init.exit_code == 0
    assert cfg.exists()

    # Missing file returns exit code 3.
    res_missing = runner.invoke(app, ["check", str(tmp_path / "nope.yaml")])
    assert res_missing.exit_code == 3

    # Write a passing nominal.s2p matching init template bands.
    _make_filter_s2p(tmp_path / "nominal.s2p", f0=3.5e9, loss_db=0.8)
    out_dir = tmp_path / "reports"
    res_check = runner.invoke(
        app,
        ["check", str(cfg), "--format", "json,markdown,html,junit", "--out-dir", str(out_dir)],
    )
    assert res_check.exit_code in (0, 1)  # S11 from synthetic model may fail tight -15 dB RL
    assert (out_dir / "report.json").exists()
    assert (out_dir / "report.md").exists()
    assert (out_dir / "report.html").exists()
    assert (out_dir / "junit.xml").exists()

    # Verify XML and JSON parse cleanly and HTML has no external CDN refs.
    data = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    assert "rlvr_reward" in data
    html_text = (out_dir / "report.html").read_text(encoding="utf-8")
    assert "https://" not in html_text and "http://" not in html_text
    root = ET.fromstring((out_dir / "junit.xml").read_text(encoding="utf-8"))
    assert root.tag == "testsuite"

    # Hard Tier 1 violation returns exit code 2.
    bad_cfg = tmp_path / "impossible.yaml"
    bad_cfg.write_text(
        """
schema_version: "0.1"
name: "Impossible 3-port"
device:
  passive: true
  reciprocal: true
  num_ports: 3
bounds:
  lossless_reciprocal_3port:
    lossless_ideal: true
    all_ports_matched: true
""",
        encoding="utf-8",
    )
    res_bad = runner.invoke(app, ["bounds", str(bad_cfg), "--json"])
    assert res_bad.exit_code == 2
    assert json.loads(res_bad.stdout)["has_hard_violation"] is True


def test_cli_diff_validate_suite_and_score_runs(tmp_path: Path) -> None:
    base_s2p = _make_filter_s2p(tmp_path / "base.s2p", f0=3.5e9, loss_db=1.0)
    cand_s2p = _make_filter_s2p(tmp_path / "cand.s2p", f0=3.65e9, loss_db=1.0)
    cfg = tmp_path / "spec.yaml"
    cfg.write_text(
        """
schema_version: "0.1"
name: "Diff spec"
device:
  passive: true
  reciprocal: true
  num_ports: 2
specs:
  - id: il
    metric: s_db
    port_out: 2
    port_in: 1
    band: ["3.45 GHz", "3.55 GHz"]
    op: ">="
    limit: "-2.0 dB"
""",
        encoding="utf-8",
    )
    res_diff = runner.invoke(
        app, ["diff", str(base_s2p), str(cand_s2p), "--contract", str(cfg), "--markdown"]
    )
    assert res_diff.exit_code == 1  # Regression detected
    assert "## rf-contract S-Parameter Diff" in res_diff.stdout

    # validate-suite against examples/ succeeds (non-strict).
    examples_dir = Path(__file__).resolve().parents[2] / "examples"
    res_val = runner.invoke(app, ["validate-suite", str(examples_dir)])
    assert res_val.exit_code == 0

    # score-runs CLI
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    report = ContractRunner().run_file(cfg, bounds_only=True)
    (runs_dir / "r1.json").write_text(
        json.dumps([{"model": "m1", "task_id": "t1", "report": report.model_dump(mode="json")}]),
        encoding="utf-8",
    )
    out_lb = tmp_path / "leaderboard.json"
    res_score = runner.invoke(app, ["score-runs", str(runs_dir), "--k", "1", "--out", str(out_lb)])
    assert res_score.exit_code == 0
    assert json.loads(out_lb.read_text(encoding="utf-8"))["leaderboard"][0]["model"] == "m1"


def test_all_reporters_direct(tmp_path: Path) -> None:
    cfg = tmp_path / "c.yaml"
    cfg.write_text(
        """
schema_version: "0.1"
name: "Direct Reporter Test"
device:
  passive: true
  reciprocal: true
  num_ports: 2
""",
        encoding="utf-8",
    )
    rep = ContractRunner().run_file(cfg, bounds_only=True)
    for reporter in (
        RichCliReporter(),
        JsonReporter(),
        MarkdownPRReporter(),
        SingleFileHtmlReporter(),
        JUnitXmlReporter(),
    ):
        assert reporter.render(rep)
