"""Rule B37 (Tier 1): Exact quadrature I/Q image-rejection ratio (IRR) ceiling."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractSpec
from rfauto_contract.core.units import parse_angle_deg, parse_db


def compute_irr_db(amp_imbalance_db: float, phase_imbalance_deg: float) -> float:
    """Exact Razavi §4.2.3 image-rejection ratio (dB, positive)."""
    g = 10.0 ** (amp_imbalance_db / 20.0)
    dphi = math.radians(phase_imbalance_deg)
    num = 1.0 + 2.0 * g * math.cos(dphi) + g**2
    den = 1.0 - 2.0 * g * math.cos(dphi) + g**2
    if den < 1e-18:
        return math.inf
    return float(10.0 * math.log10(num / den))


class ImageRejectionIrrRule:
    """B37 (Tier 1): Exact I/Q image-rejection ceiling from gain & phase mismatch."""

    rule_id = "bounds.image_rejection_irr"
    provenance = "B. Razavi, RF Microelectronics, 2nd Ed., §4.2.3, Eq. (4.35)."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        for key in ("amp_imbalance_db", "phase_imbalance_deg", "target_irr_db"):
            if config.get(key) is None:
                return False, [], f"Missing required {key!r}."
        return True, ["quadrature_iq_architecture == True"], ""

    def evaluate(self, spec: ContractSpec, config: dict[str, Any], base_dir: Path) -> CheckResult:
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

        amp_db = abs(parse_db(config["amp_imbalance_db"]))
        phase_deg = abs(parse_angle_deg(config["phase_imbalance_deg"]))
        target_irr = abs(parse_db(config["target_irr_db"]))
        irr_max = compute_irr_db(amp_db, phase_deg)
        margin = irr_max - target_irr
        passed = margin >= 0.0
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.PASS if passed else CheckStatus.FAIL,
            measured=target_irr,
            limit=irr_max if math.isfinite(irr_max) else 999.0,
            margin=margin if math.isfinite(margin) else 999.0,
            units="dB",
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"I/Q mismatch (ΔA={amp_db:.2f} dB, Δφ={phase_deg:.2f} deg) max IRR="
                f"{irr_max:.2f} dB vs target {target_irr:.2f} dB."
            ),
            remediation_hint=(
                None
                if passed
                else "Add digital I/Q calibration or tighten LO quadrature phase/gain matching."
            ),
            details={"irr_max_db": irr_max if math.isfinite(irr_max) else None},
        )
