"""Operation Agent-Native Polish regression tests for rfauto-contract v1.0.0."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from typer.testing import CliRunner

from rfauto_contract.core.enums import CheckStatus
from rfauto_contract.core.models import NetworkData
from rfauto_contract.integrations.cli import app
from rfauto_contract.services.diagnosis import diagnose_network

REPO_ROOT = Path(__file__).resolve().parents[2]
runner = CliRunner()


def test_active_diagnose_remediation_hint_is_active_aware() -> None:
    """Normal active 2-port keeps status=FAIL but gives active-aware hint, not passive bug."""
    freqs = np.linspace(1e9, 5e9, 21)
    s = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s[:, 0, 0] = 0.2
    s[:, 1, 1] = 0.2
    s[:, 1, 0] = 3.0  # +9.5 dB forward gain
    s[:, 0, 1] = 0.05
    net = NetworkData(freq_hz=freqs, s=s, z0=np.array([50.0, 50.0]), name="lna_demo")

    rep = diagnose_network(net, origin="vna_measurement")
    assert rep.metadata["detected_active"] is True
    r_pas = next(r for r in rep.results if r.rule_id == "checks.forensics.passivity")
    assert r_pas.status == CheckStatus.FAIL
    assert r_pas.remediation_hint is not None
    assert "active amplifier/transistor" in r_pas.remediation_hint.lower()
    assert "passive device exhibits artificial gain" not in r_pas.remediation_hint.lower()
    assert r_pas.interpretation is not None
    assert "detected_active=true" in r_pas.interpretation.lower()


def test_cli_schema_contract_and_budget_kinds(tmp_path: Path) -> None:
    r_default = runner.invoke(app, ["schema"])
    assert r_default.exit_code == 0
    s_default = json.loads(r_default.stdout)
    assert "properties" in s_default and "specs" in s_default["properties"]

    out_b = tmp_path / "budget.schema.json"
    r_budget = runner.invoke(app, ["schema", "--kind", "budget", "--out", str(out_b)])
    assert r_budget.exit_code == 0
    s_budget = json.loads(out_b.read_text(encoding="utf-8"))
    assert "properties" in s_budget and "stages" in s_budget["properties"]

    r_bad = runner.invoke(app, ["schema", "--kind", "bogus"])
    assert r_bad.exit_code == 3


def test_examples_link_budget_demo_runs_cleanly() -> None:
    demo_yaml = REPO_ROOT / "examples" / "link_budget_demo.yaml"
    assert demo_yaml.is_file()
    res = runner.invoke(app, ["budget", str(demo_yaml), "--json"])
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["overall_status"] == "PASS"
    assert data["total_nf_db"] is not None and data["total_nf_db"] <= 5.0
    assert data["total_gain_db"] is not None and data["total_gain_db"] >= 35.0
