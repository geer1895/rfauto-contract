"""Integration tests for v0.2 CLI features: inspect --init, lock, self-test, SARIF, SVG."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from typer.testing import CliRunner

from rfauto_contract.core.models import NetworkData
from rfauto_contract.integrations.cli import app
from rfauto_contract.io import write_touchstone

runner = CliRunner()


def _make_clean_s2p(path: Path) -> Path:
    freqs = np.linspace(3.0e9, 4.0e9, 41)
    s_jw = 1j * 2.0 * np.pi * freqs
    w0 = 2.0 * np.pi * 3.5e9
    dw = 2.0 * np.pi * 0.4e9
    q = w0 / dw
    norm_s = q * (s_jw / w0 + w0 / s_jw)
    h = 0.9 / (1.0 + np.sqrt(2.0) * norm_s + norm_s**2)
    r = np.sqrt(np.maximum(0.0, 1.0 - np.abs(h) ** 2))
    s = np.zeros((41, 2, 2), dtype=np.complex128)
    s[:, 1, 0] = h
    s[:, 0, 1] = h
    phase_r = np.angle(h) + np.pi / 2.0
    s[:, 0, 0] = 0.8 * r * np.exp(1j * phase_r)
    s[:, 1, 1] = 0.8 * r * np.exp(1j * phase_r)
    return write_touchstone(
        NetworkData(freq_hz=freqs, s=s, z0=np.array([50.0, 50.0], dtype=np.complex128)),
        path,
    )


def test_cli_inspect_init_and_check(tmp_path: Path) -> None:
    s2p = _make_clean_s2p(tmp_path / "filter.s2p")

    res_info = runner.invoke(app, ["inspect", str(s2p)])
    assert res_info.exit_code == 0
    info = json.loads(res_info.stdout)
    assert info["n_ports"] == 2
    assert info["n_freqs"] == 41

    cfg = tmp_path / "auto.yaml"
    res_init = runner.invoke(app, ["inspect", str(s2p), "--init", "-o", str(cfg)])
    assert res_init.exit_code == 0
    assert cfg.exists()

    # Refuses overwrite without --force.
    res_dup = runner.invoke(app, ["inspect", str(s2p), "--init", "-o", str(cfg)])
    assert res_dup.exit_code == 3

    out_dir = tmp_path / "rf_reports"
    res_check = runner.invoke(
        app,
        [
            "check",
            str(cfg),
            "--format",
            "json,markdown,html,sarif",
            "--out-dir",
            str(out_dir),
        ],
    )
    assert res_check.exit_code in (0, 1)

    sarif = json.loads((out_dir / "report.sarif").read_text(encoding="utf-8"))
    assert sarif["version"] == "2.1.0"
    assert sarif["runs"][0]["tool"]["driver"]["name"] == "rf-contract"
    assert sarif["runs"][0]["properties"]["contract_sha256"]

    html_text = (out_dir / "report.html").read_text(encoding="utf-8")
    assert "<svg" in html_text
    assert "<polyline" in html_text
    assert "http://" not in html_text and "https://" not in html_text


def test_cli_lock_tamper_and_self_test(tmp_path: Path) -> None:
    cfg = tmp_path / "frozen.yaml"
    cfg.write_text(
        """
schema_version: "0.1"
name: "Locked Contract"
device:
  passive: true
  reciprocal: true
  num_ports: 2
""",
        encoding="utf-8",
    )
    res_lock = runner.invoke(app, ["lock", str(cfg)])
    assert res_lock.exit_code == 0

    res_ok = runner.invoke(app, ["lock", str(cfg), "--verify"])
    assert res_ok.exit_code == 0

    # Tamper with contract -> exit code 2.
    cfg.write_text(cfg.read_text(encoding="utf-8") + "\n# tampered\n", encoding="utf-8")
    res_bad = runner.invoke(app, ["lock", str(cfg), "--verify"])
    assert res_bad.exit_code == 2

    # Self-test controls must pass.
    res_st = runner.invoke(app, ["self-test"])
    assert res_st.exit_code == 0
    assert "PASS (6/6 controls)" in res_st.stdout


def test_cli_stdout_stderr_separation_subprocess(tmp_path: Path) -> None:
    cfg = tmp_path / "pipe.yaml"
    cfg.write_text(
        """
schema_version: "0.1"
name: "Pipe Hygiene"
device:
  passive: true
  reciprocal: true
  num_ports: 2
""",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [sys.executable, "-m", "rfauto_contract.integrations.cli", "bounds", str(cfg), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    # stdout must be pure JSON with no banner prefix.
    parsed = json.loads(proc.stdout)
    assert parsed["contract_name"] == "Pipe Hygiene"
    # stderr carries the human status summary line.
    assert "[rf-contract]" in proc.stderr


def test_skill_progressive_disclosure_and_mirror() -> None:
    root = Path(__file__).resolve().parents[2]
    skill_md = root / "skills" / "rfauto-contract" / "SKILL.md"
    mirror_md = root / ".agents" / "skills" / "rfauto-contract" / "SKILL.md"
    assert skill_md.exists() and mirror_md.exists()
    text = skill_md.read_text(encoding="utf-8")
    assert text == mirror_md.read_text(encoding="utf-8")
    assert len(text.splitlines()) < 150
    for ref in ("bounds-assumptions.md", "schema-reference.md"):
        assert (root / "skills" / "rfauto-contract" / "references" / ref).exists()
        assert (root / ".agents" / "skills" / "rfauto-contract" / "references" / ref).exists()
