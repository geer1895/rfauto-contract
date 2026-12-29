"""Regression test: `diagnose --strict --json` syncs JSON exit_code with process rc."""

from __future__ import annotations

import json
import math
from pathlib import Path

from typer.testing import CliRunner

from rfauto_contract.integrations.cli import app


def test_diagnose_strict_json_syncs_exit_code_on_warn(tmp_path: Path) -> None:
    # Narrow-band lossless delay line -> triggers OUT_OF_SCOPE/WARN (undersampled phase jump)
    lines = ["# GHz S RI R 50"]
    for i in range(5):
        f_ghz = 9.0 + 0.5 * i
        ph = -2.0 * math.pi * f_ghz * 0.8
        lines.append(f"{f_ghz:.3f} 0.0 0.0 {math.cos(ph):.8f} {math.sin(ph):.8f} "
                     f"{math.cos(ph):.8f} {math.sin(ph):.8f} 0.0 0.0")
    s2p = tmp_path / "warn_line.s2p"
    s2p.write_text("\n".join(lines) + "\n", encoding="utf-8")

    runner = CliRunner()
    res = runner.invoke(
        app, ["diagnose", str(s2p), "--origin", "em_simulation", "--strict", "--json"]
    )
    payload = json.loads(res.stdout)
    assert res.exit_code == 1
    assert payload["exit_code"] == 1
    assert payload["metadata"].get("strict_escalated") is True
