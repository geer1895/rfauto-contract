"""Integration test for the pytest11 plugin helper and fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest

from rfauto_contract.engine import ContractRunner
from rfauto_contract.integrations.pytest_plugin import assert_rfauto_contract


def test_pytest_plugin_fixture_and_helper(
    tmp_path: Path, rfauto_contract_runner: ContractRunner
) -> None:
    assert isinstance(rfauto_contract_runner, ContractRunner)

    good = tmp_path / "good.yaml"
    good.write_text(
        """
schema_version: "0.1"
name: "Plugin Good"
device:
  passive: true
  reciprocal: true
  num_ports: 2
""",
        encoding="utf-8",
    )
    rep = assert_rfauto_contract(good, bounds_only=True)
    assert rep.exit_code == 0

    bad = tmp_path / "bad.yaml"
    bad.write_text(
        """
schema_version: "0.1"
name: "Plugin Bad"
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
    with pytest.raises(AssertionError, match="HARD_VIOLATION"):
        assert_rfauto_contract(bad, bounds_only=True)
