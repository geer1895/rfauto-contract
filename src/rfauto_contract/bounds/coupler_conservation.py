"""Rule B18: Passive 4-port directional coupler power conservation & minimum thru loss."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractSpec
from rfauto_contract.core.units import parse_db


def compute_coupler_min_thru_loss_db(coupling_db: float) -> float:
    """Minimum thru-port insertion loss (dB, positive) for passive coupling factor C > 0 dB."""
    c_abs = abs(coupling_db)
    if c_abs <= 0.0:
        return math.inf
    c_pow = 10.0 ** (-c_abs / 10.0)
    if c_pow >= 1.0:
        return math.inf
    return float(-10.0 * math.log10(1.0 - c_pow))


class CouplerConservationRule:
    """B18 (Tier 1): Enforce passive 4-port coupler thru-loss conservation."""

    rule_id = "bounds.coupled_line_directivity"
    provenance = "D. M. Pozar, Microwave Engineering, 4th Ed., §7.1 & §7.6."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = base_dir
        assumptions: list[str] = []
        if not spec.device.passive:
            return False, assumptions, "device.passive is False."
        assumptions.append("device.passive == True")
        if config.get("coupling_db") is None:
            return False, assumptions, "Missing required 'coupling_db'."
        if config.get("max_thru_loss_db") is None and config.get("target_s21_db") is None:
            return False, assumptions, "Missing 'max_thru_loss_db' or 'target_s21_db'."
        return True, assumptions, ""

    def evaluate(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> CheckResult:
        ok, assumptions, reason = self.check_preconditions(spec, config, base_dir)
        if not ok:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.CONDITIONAL_BOUND,
                status=CheckStatus.OUT_OF_SCOPE,
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=f"Abstained: {reason}",
            )

        coupling_db = abs(parse_db(config["coupling_db"]))
        il_min_db = compute_coupler_min_thru_loss_db(coupling_db)
        if not math.isfinite(il_min_db):
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.FAIL,
                measured=abs(
                    parse_db(
                        config["max_thru_loss_db"]
                        if config.get("max_thru_loss_db") is not None
                        else config["target_s21_db"]
                    )
                ),
                limit=None,
                margin=None,
                units="dB",
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=(
                    f"Passive {coupling_db:.2f} dB coupler leaves zero power for the thru port "
                    "(infinite theoretical thru loss)."
                ),
                remediation_hint=(
                    "Require coupling_db > 0 dB for a passive power-splitting coupler."
                ),
                details={"coupling_db": coupling_db, "min_thru_loss_db": None},
            )
        if config.get("max_thru_loss_db") is not None:
            budget_db = abs(parse_db(config["max_thru_loss_db"]))
        else:
            budget_db = abs(parse_db(config["target_s21_db"]))

        margin = budget_db - il_min_db
        passed = margin >= 0.0
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.PASS if passed else CheckStatus.FAIL,
            measured=budget_db,
            limit=il_min_db,
            margin=margin,
            units="dB",
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"Passive {coupling_db:.2f} dB coupler requires thru loss >= {il_min_db:.3f} dB "
                f"(spec budget={budget_db:.3f} dB)."
            ),
            remediation_hint=(
                None
                if passed
                else (
                    f"Loosen coupling (higher dB) or relax thru insertion loss budget "
                    f">= {il_min_db:.3f} dB."
                )
            ),
            details={"coupling_db": coupling_db, "min_thru_loss_db": il_min_db},
        )
