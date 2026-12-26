"""Rule B12 (Tier 2): Ideal power-amplifier drain efficiency & PAE ceilings (Class A/B/F)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractSpec
from rfauto_contract.core.units import db_to_linear_power, parse_db, parse_efficiency_ratio


def compute_pa_drain_efficiency_ceiling(
    pa_mode: str, *, conduction_angle_rad: float | None = None
) -> float:
    """Return ideal zero-knee drain efficiency ceiling in (0, 1]."""
    mode = pa_mode.strip().lower()
    if mode == "class_a":
        return 0.50
    if mode == "class_b":
        return float(math.pi / 4.0)  # 0.785398...
    if mode == "class_f_3rd":
        return 0.75
    if mode in ("class_f_ideal", "class_e", "class_e_f", "switching"):
        return 1.0
    if conduction_angle_rad is not None:
        # Half conduction angle theta in (0, pi]
        theta = conduction_angle_rad
        if not (0.0 < theta <= math.pi):
            raise ValueError(f"Half conduction angle must be in (0, pi], got {theta}")
        if theta < 1e-3:
            return 1.0
        num = 2.0 * theta - math.sin(2.0 * theta)
        den = 4.0 * (math.sin(theta) - theta * math.cos(theta))
        return float(num / den)
    raise ValueError(f"Unsupported pa_mode: {pa_mode!r}")


class PaEfficiencyRule:
    """B12: Ideal Fourier waveform drain-efficiency and PAE ceiling per PA class."""

    rule_id = "bounds.pa_efficiency"
    provenance = (
        "F. H. Raab, IEEE TMTT, 2001; "
        "P. Colantonio et al., High Efficiency RF and Microwave Solid State PAs."
    )

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        assumptions: list[str] = []
        if not config.get("pa_mode"):
            return (
                False,
                assumptions,
                "Missing explicit 'pa_mode' (e.g. class_a, class_b, class_f_3rd).",
            )
        if config.get("target_drain_efficiency") is None and config.get("target_pae") is None:
            return False, assumptions, "Provide 'target_drain_efficiency' or 'target_pae'."
        assumptions.append(f"pa_mode == {config['pa_mode']}")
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

        mode = str(config["pa_mode"])
        theta_rad = (
            math.radians(float(config["half_conduction_angle_deg"]))
            if config.get("half_conduction_angle_deg") is not None
            else None
        )
        try:
            eta_max = compute_pa_drain_efficiency_ceiling(mode, conduction_angle_rad=theta_rad)
        except ValueError as exc:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.CONDITIONAL_BOUND,
                status=CheckStatus.OUT_OF_SCOPE,
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=f"Abstained: {exc}",
            )

        if config.get("target_pae") is not None:
            if config.get("large_signal_gain_db") is None:
                return CheckResult(
                    rule_id=self.rule_id,
                    category="bound",
                    tier=VerdictTier.CONDITIONAL_BOUND,
                    status=CheckStatus.OUT_OF_SCOPE,
                    assumptions_checked=assumptions,
                    provenance=self.provenance,
                    message="Abstained: PAE bound requires explicit 'large_signal_gain_db'.",
                )
            g_lin = db_to_linear_power(parse_db(config["large_signal_gain_db"]))
            limit = max(0.0, eta_max * (1.0 - 1.0 / g_lin))
            raw_eff = config["target_pae"]
            metric_name = "PAE"
        else:
            limit = eta_max
            raw_eff = config["target_drain_efficiency"]
            metric_name = "drain_efficiency"

        try:
            measured = parse_efficiency_ratio(raw_eff)
        except ValueError as exc:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.FAIL,
                limit=1.0,
                units="ratio",
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=str(exc),
            )

        margin = limit - measured
        passed = margin >= 0.0
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.PASS if passed else CheckStatus.FAIL,
            measured=measured,
            limit=limit,
            margin=margin,
            units="ratio",
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"PA ({mode}) target {metric_name}={measured*100:.1f}% vs ideal ceiling "
                f"{limit*100:.1f}% (margin={margin*100:+.1f}%)."
            ),
            remediation_hint=(
                None
                if passed
                else (
                    f"Target {metric_name} exceeds the ideal {mode} Fourier waveform ceiling. "
                    "Add harmonic terminations (Class F/E/J) or relax the efficiency target."
                )
            ),
        )
