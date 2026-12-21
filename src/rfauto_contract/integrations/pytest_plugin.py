"""pytest11 plugin providing --rfauto-contract/--rf-contract options, fixtures, and helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from rfauto_contract.core.models import ContractReport
from rfauto_contract.engine.runner import ContractRunner


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register --rfauto-contract (and backward-compatible --rf-contract) CLI options."""
    group = parser.getgroup("rfauto-contract", "Declarative RF physical contract testing")
    group.addoption(
        "--rfauto-contract",
        "--rf-contract",
        dest="rfauto_contract_paths",
        action="append",
        default=[],
        help="Path(s) to rfauto-contract.yaml / rf-contract.yaml files to verify.",
    )


def assert_rfauto_contract(
    contract_path: str | Path,
    *,
    bounds_only: bool = False,
    allow_warn: bool = True,
) -> ContractReport:
    """Verify a contract YAML file and raise AssertionError on contract failure."""
    report = ContractRunner().run_file(contract_path, bounds_only=bounds_only)
    failed = report.exit_code != 0 or (not allow_warn and report.overall_status.value == "WARN")
    if failed:
        lines = [
            f"RF contract failed: {report.contract_name} "
            f"(status={report.overall_status.value}, exit_code={report.exit_code})"
        ]
        for r in report.results:
            if r.status.value in ("FAIL", "ERROR") or (not allow_warn and r.status.value == "WARN"):
                lines.append(f"  - [{r.tier.value}/{r.status.value}] {r.rule_id}: {r.message}")
                if r.remediation_hint:
                    lines.append(f"    hint: {r.remediation_hint}")
        raise AssertionError("\n".join(lines))
    return report


assert_rf_contract = assert_rfauto_contract


@pytest.fixture
def rf_contract_runner() -> ContractRunner:
    """Fixture providing a default ContractRunner instance."""
    return ContractRunner()


@pytest.fixture
def rfauto_contract_runner() -> ContractRunner:
    """Fixture providing a default ContractRunner instance."""
    return ContractRunner()


@pytest.fixture
def rf_contract_paths(pytestconfig: pytest.Config) -> list[Path]:
    """Fixture returning contract paths passed via --rfauto-contract / --rf-contract."""
    raw: Any = pytestconfig.getoption("rfauto_contract_paths")
    return [Path(p).resolve() for p in (raw or [])]


@pytest.fixture
def rfauto_contract_paths(pytestconfig: pytest.Config) -> list[Path]:
    """Fixture returning contract paths passed via --rfauto-contract / --rf-contract."""
    raw: Any = pytestconfig.getoption("rfauto_contract_paths")
    return [Path(p).resolve() for p in (raw or [])]
