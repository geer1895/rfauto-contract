"""Regression test: `diagnose --strict --json` syncs JSON exit_code with process rc."""

from __future__ import annotations

import json
import math
from pathlib import Path

from typer.testing import CliRunner

from rfauto_contract.integrations.cli import app


def test_diagnose_strict_json_syncs_exit_code_on_warn(tmp_path: Path) -> None:
    # Auto-detected active amplifier -> WARN with exit_code=0 under default mode;
    # --strict must escalate exit_code to 1 and record strict_escalated=True.
    lines = ["# GHz S RI R 50"]
    for i in range(21):
        f_ghz = 2.0 + 0.1 * i
        ph = -2.0 * math.pi * f_ghz * 0.05
        s21_r, s21_i = 4.0 * math.cos(ph), 4.0 * math.sin(ph)
        s12_r, s12_i = 0.02 * math.cos(ph), 0.02 * math.sin(ph)
        lines.append(
            f"{f_ghz:.3f} 0.05 0.0 {s21_r:.8f} {s21_i:.8f} {s12_r:.8f} {s12_i:.8f} 0.05 0.0"
        )
    s2p = tmp_path / "warn_active.s2p"
    s2p.write_text("\n".join(lines) + "\n", encoding="utf-8")

    runner = CliRunner()
    res_base = runner.invoke(
        app, ["diagnose", str(s2p), "--origin", "em_simulation", "--json"]
    )
    assert res_base.exit_code == 0, res_base.stdout
    base_payload = json.loads(res_base.stdout)
    assert base_payload["overall_status"] == "WARN"
    assert base_payload["exit_code"] == 0

    res = runner.invoke(
        app, ["diagnose", str(s2p), "--origin", "em_simulation", "--strict", "--json"]
    )
    payload = json.loads(res.stdout)
    assert res.exit_code == 1
    assert payload["exit_code"] == 1
    assert payload["metadata"].get("strict_escalated") is True
