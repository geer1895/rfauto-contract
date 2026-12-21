"""Registry for post-artifact check rules (specs, forensics, corners, arbitration)."""

from __future__ import annotations

from rfauto_contract.checks.arbitration import ArbitrationCheck
from rfauto_contract.checks.causality import CausalityCheck
from rfauto_contract.checks.corners import CornersCheck
from rfauto_contract.checks.forensics import ForensicsCheck
from rfauto_contract.checks.mask_assertions import MaskAssertionsCheck
from rfauto_contract.checks.undersampling import UndersamplingCheck
from rfauto_contract.core.protocols import CheckRule


class CheckRegistry:
    """Ordered extensible registry of CheckRule plugins."""

    def __init__(self) -> None:
        self._rules: dict[str, CheckRule] = {}

    def register(self, rule: CheckRule) -> None:
        self._rules[rule.rule_id] = rule

    def list_rules(self) -> list[CheckRule]:
        return list(self._rules.values())


def create_default_check_registry() -> CheckRegistry:
    """Create the default M2 check registry in canonical evaluation order."""
    registry = CheckRegistry()
    registry.register(ForensicsCheck())
    registry.register(CausalityCheck())
    registry.register(UndersamplingCheck())
    registry.register(MaskAssertionsCheck())
    registry.register(CornersCheck())
    registry.register(ArbitrationCheck())
    return registry
