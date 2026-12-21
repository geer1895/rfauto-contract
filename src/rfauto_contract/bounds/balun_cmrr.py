"""Rule B19 (Tier 1): Exact Balun / Differential-Pair CMRR from amplitude & phase imbalance."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractSpec
from rfauto_contract.core.units import parse_angle_deg, parse_db


def compute_balun_cmrr_db(amp_imbalance_db: float, phase_imbalance_deg: float) -> float:
    """Exact CMRR (dB, positive) for two differential arms with gain/phase imbalance.

    CMRR = |(1 + alpha * exp(j*dphi)) / (1 - alpha * exp(j*dphi))|
    Wait: for an ideal 180-deg balun, differential signal is (1 + alpha*e^{jdphi}) and
    common-mode leakage is (1 - alpha*e^{jdphi}). Zero imbalance => CMRR = +inf dB.
    """
    alpha = 10.0 ** (amp_imbalance_db / 20.0)
    dphi = math.radians(phase_imbalance_deg)
    diff_mag = abs(1.0 + alpha * complex(math.cos(dphi), math.sin(dphi)))
    cm_mag = abs(1.0 - alpha * complex(math.cos(dphi), math.sin(dphi)))
    if cm_mag < 1e-15:
        return math.inf
    return float(20.0 * math.log10(diff_mag / cm_mag))


class BalunCmrrRule:
    """B19 (Tier 1): Exact balun CMRR ceiling from amplitude & phase balance."""

    rule_id = "bounds.balun_phase_amp_balance"
    provenance = "D. M. Pozar, Microwave Engineering, 4th Ed., §7.8; balun balance identity."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        for key in ("amp_imbalance_db", "phase_imbalance_deg", "target_cmrr_db"):
            if config.get(key) is None:
                return False, [], f"Missing required {key!r}."
        return True, ["balun_2way_180deg == True"], ""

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

        amp_db = abs(parse_db(config["amp_imbalance_db"]))
        phase_deg = abs(parse_angle_deg(config["phase_imbalance_deg"]))
        target_cmrr = abs(parse_db(config["target_cmrr_db"]))
        cmrr_max = compute_balun_cmrr_db(amp_db, phase_deg)
        margin = cmrr_max - target_cmrr
        passed = margin >= 0.0
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.PASS if passed else CheckStatus.FAIL,
            measured=target_cmrr,
            limit=cmrr_max if math.isfinite(cmrr_max) else 999.0,
            margin=margin if math.isfinite(margin) else 999.0,
            units="dB",
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"Balun (ΔA={amp_db:.2f} dB, Δφ={phase_deg:.2f} deg) max CMRR="
                f"{cmrr_max:.2f} dB vs target {target_cmrr:.2f} dB."
            ),
            remediation_hint=(
                None
                if passed
                else "Tighten amplitude/phase imbalance or relax target_cmrr_db."
            ),
            details={"cmrr_max_db": cmrr_max if math.isfinite(cmrr_max) else None},
        )
