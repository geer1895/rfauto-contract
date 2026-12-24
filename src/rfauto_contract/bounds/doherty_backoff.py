"""Rule B35 (Tier 2): Ideal Raab (1987) Doherty PA drain efficiency at output back-off."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractSpec
from rfauto_contract.core.units import parse_db, parse_dimensionless


def compute_doherty_efficiency(obo_db: float, *, peak_obo_db: float = 6.0206) -> float:
    """Exact Raab (1987) ideal Class-B Doherty drain efficiency in [0, pi/4]."""
    if obo_db < 0.0 or peak_obo_db <= 0.0:
        raise ValueError("Require obo_db >= 0 and peak_obo_db > 0.")
    v = 10.0 ** (-obo_db / 20.0)
    alpha = 10.0 ** (-peak_obo_db / 20.0)
    if v <= alpha:
        return float((math.pi / 4.0) * (v / alpha))
    denom = (1.0 + alpha) * v - alpha
    if denom <= 0.0:
        return 0.0
    return float((math.pi / 4.0) * (v**2 / denom))


def compute_class_b_backoff_efficiency(obo_db: float) -> float:
    """Ideal Class-B drain efficiency at output power back-off."""
    if obo_db < 0.0:
        raise ValueError("Require obo_db >= 0.")
    return float((math.pi / 4.0) * (10.0 ** (-obo_db / 20.0)))


class DohertyBackoffEfficiencyRule:
    """B35 (Tier 2): Ideal Doherty PA load-modulated efficiency ceiling vs output back-off."""

    rule_id = "bounds.doherty_backoff_efficiency"
    provenance = "F. H. Raab, IEEE Trans. MTT, vol. 35, no. 11, pp. 1077–1083, Nov. 1987."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        for key in ("obo_db", "target_drain_efficiency"):
            if config.get(key) is None:
                return False, [], f"Missing required {key!r}."
        if parse_db(config["obo_db"]) < 0.0:
            return False, [], "obo_db must be >= 0 dB."
        peak = float(config.get("doherty_peak_obo_db", 6.0206))
        if peak <= 0.0:
            return False, [], "doherty_peak_obo_db must be > 0 dB."
        return True, ["ideal_zero_knee_doherty_class_b == True"], ""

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

        obo_db = parse_db(config["obo_db"])
        peak_obo = float(config.get("doherty_peak_obo_db", 6.0206))
        raw_tgt = parse_dimensionless(config["target_drain_efficiency"])
        if 1.0 < raw_tgt <= 1.5 or raw_tgt > 100.0 or raw_tgt < 0.0:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.FAIL,
                measured=raw_tgt,
                limit=1.0,
                margin=1.0 - raw_tgt,
                units="ratio",
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=(
                    f"Invalid target_drain_efficiency={raw_tgt:g}: expected fraction in [0, 1] "
                    "or percentage in (1.5, 100]."
                ),
            )
        tgt = raw_tgt / 100.0 if raw_tgt > 1.5 else raw_tgt
        eta_doh = compute_doherty_efficiency(obo_db, peak_obo_db=peak_obo)
        eta_b = compute_class_b_backoff_efficiency(obo_db)
        margin = eta_doh - tgt
        passed = margin >= 0.0
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.PASS if passed else CheckStatus.FAIL,
            measured=tgt,
            limit=eta_doh,
            margin=margin,
            units="ratio",
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"Doherty (peak OBO={peak_obo:.2f} dB) at OBO={obo_db:.2f} dB: "
                f"max ηD={eta_doh * 100:.2f}% (Class-B={eta_b * 100:.2f}%) vs "
                f"target {tgt * 100:.2f}%."
            ),
            remediation_hint=(
                None
                if passed
                else (
                    "Use asymmetric Doherty (larger peak_obo_db), envelope tracking, "
                    "or relax target."
                )
            ),
            details={
                "doherty_eta_max": eta_doh,
                "class_b_eta_max": eta_b,
                "gain_over_class_b_pct": (eta_doh - eta_b) * 100.0,
            },
        )
