"""Plugin protocols enforcing clean decoupling across bounds, checks, and reporters."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from rfauto_contract.core.models import CheckResult, ContractReport, ContractSpec, NetworkData


@dataclass(frozen=True, slots=True)
class PluginDescriptor:
    """Metadata describing a discovered ``importlib.metadata`` entry-point plugin."""

    group: str
    name: str
    value: str
    status: str  # "loaded" | "builtin_shadowed" | "duplicate_ignored" | "error"
    registered_ids: tuple[str, ...] = ()
    error: str = ""


class BoundRule(Protocol):
    """Protocol for pre-flight theoretical RF bound rules (RF-Bounds)."""

    rule_id: str
    provenance: str

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        """Return (is_applicable, checked_assumptions, skip_reason)."""
        ...

    def evaluate(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> CheckResult:
        """Evaluate the bound; must abstain with OUT_OF_SCOPE if preconditions fail."""
        ...


class CheckRule(Protocol):
    """Protocol for post-simulation / measurement checks."""

    rule_id: str

    def evaluate(
        self,
        spec: ContractSpec,
        nominal: NetworkData | None,
        *,
        secondary: NetworkData | None = None,
        corners: list[NetworkData] | None = None,
    ) -> list[CheckResult]:
        ...


class Reporter(Protocol):
    """Protocol for rendering ContractReport into CLI, JSON, HTML, Markdown, or JUnit."""

    format_name: str

    def render(self, report: ContractReport) -> str:
        ...
