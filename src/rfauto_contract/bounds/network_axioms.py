"""Rule B1: Takagi singular-value bound for passive reciprocal 3-port networks."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from rfauto_contract.core.enums import CheckStatus, ComparisonOp, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractSpec
from rfauto_contract.core.units import db_to_linear_mag, parse_db

_MIN_WORST_MATCH_LINEAR = 1.0 / 3.0
_MIN_WORST_MATCH_DB = 20.0 * math.log10(_MIN_WORST_MATCH_LINEAR)  # -9.542425094393248 dB


def compute_3port_reflection_sum_bound(min_eigenmode_sigma: float = 1.0) -> float:
    """Tight Takagi singular-value lower bound on |S11| + |S22| + |S33|.

    For any passive reciprocal 3x3 symmetric S-matrix with singular values 1 >= s1 >= s2 >= s3:
        |S11| + |S22| + |S33| >= max(0, s2 + s3 - s1) >= max(0, 2 * sigma_min - 1).
    """
    if not (0.0 <= min_eigenmode_sigma <= 1.0):
        raise ValueError(f"min_eigenmode_sigma must be in [0, 1], got {min_eigenmode_sigma}")
    return float(max(0.0, 2.0 * min_eigenmode_sigma - 1.0))


def _infer_per_port_match_limits_db(
    spec: ContractSpec, config: dict[str, Any]
) -> dict[int, float]:
    """Infer overlapping-band reflection limits (dB) for ports 1, 2, 3."""
    explicit: dict[int, float] = {}
    for p in (1, 2, 3):
        raw = config.get(f"target_s{p}{p}_db")
        if raw is not None:
            explicit[p] = parse_db(raw)
    if len(explicit) == 3:
        return explicit

    if config.get("target_sii_db") is not None:
        val = parse_db(config["target_sii_db"])
        return {1: val, 2: val, 3: val}

    port_rules: dict[int, list[tuple[float, float, float]]] = {1: [], 2: [], 3: []}
    for rule in spec.specs:
        if (
            rule.metric == "s_db"
            and rule.port_in is not None
            and rule.port_out is not None
            and rule.port_in == rule.port_out
            and rule.port_in in port_rules
            and rule.op in (ComparisonOp.LE, ComparisonOp.LT)
        ):
            try:
                limit_db = parse_db(rule.limit)
            except ValueError:
                continue
            f_low, f_high = rule.band_hz
            port_rules[rule.port_in].append((f_low, f_high, limit_db))

    if not all(port_rules[p] for p in (1, 2, 3)):
        return {}

    best_limits: dict[int, float] = {}
    best_sum = math.inf
    for f1_lo, f1_hi, lim1 in port_rules[1]:
        for f2_lo, f2_hi, lim2 in port_rules[2]:
            for f3_lo, f3_hi, lim3 in port_rules[3]:
                if max(f1_lo, f2_lo, f3_lo) < min(f1_hi, f2_hi, f3_hi):
                    s_lin = sum(db_to_linear_mag(v) for v in (lim1, lim2, lim3))
                    if s_lin < best_sum:
                        best_sum = s_lin
                        best_limits = {1: lim1, 2: lim2, 3: lim3}
    return best_limits


class LosslessReciprocal3PortRule:
    """B1: Tight Takagi singular-value bound for passive reciprocal 3-port networks."""

    rule_id = "bounds.lossless_reciprocal_3port"
    provenance = (
        "D. M. Pozar, Microwave Engineering, 4th Ed., §7.1; "
        "Takagi hollow-matrix singular-value theorem: |S11|+|S22|+|S33| >= max(0, s2+s3-s1)."
    )

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = base_dir
        assumptions: list[str] = []

        if spec.device.num_ports != 3:
            return False, assumptions, f"num_ports={spec.device.num_ports} != 3."
        assumptions.append("device.num_ports == 3")

        if not spec.device.passive:
            return False, assumptions, "device.passive is False (active 3-ports are excluded)."
        assumptions.append("device.passive == True")

        if not spec.device.reciprocal:
            return (
                False,
                assumptions,
                "device.reciprocal is False (non-reciprocal circulators are excluded).",
            )
        assumptions.append("device.reciprocal == True")

        if config.get("internal_absorptive_elements") is True:
            return (
                False,
                assumptions,
                "internal_absorptive_elements=True (e.g. Wilkinson/Gysel dividers) excluded.",
            )

        has_sigma = config.get("min_eigenmode_sigma") is not None
        if config.get("lossless_ideal") is not True and not has_sigma:
            return (
                False,
                assumptions,
                "Neither lossless_ideal=True nor min_eigenmode_sigma declared "
                "(lossy networks such as Wilkinson dividers are allowed).",
            )
        if config.get("lossless_ideal") is True:
            assumptions.append("lossless_ideal == True (sigma_min = 1.0)")
        else:
            assumptions.append(f"min_eigenmode_sigma = {float(config['min_eigenmode_sigma']):.4f}")

        explicit_all_matched = config.get("all_ports_matched") is True
        per_port = _infer_per_port_match_limits_db(spec, config)
        if not explicit_all_matched and len(per_port) < 3:
            return (
                False,
                assumptions,
                "No simultaneous 3-port return-loss requirement declared "
                "(set all_ports_matched: true or specify overlapping S11/S22/S33 limits).",
            )
        if explicit_all_matched:
            assumptions.append("all_ports_matched == True")
        if len(per_port) == 3:
            assumptions.append(
                f"Sii limits = [{per_port[1]:.2f}, {per_port[2]:.2f}, {per_port[3]:.2f}] dB"
            )
        return True, assumptions, ""

    def evaluate(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> CheckResult:
        ok, assumptions, reason = self.check_preconditions(spec, config, base_dir)
        if not ok:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.OUT_OF_SCOPE,
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=f"Abstained: {reason}",
            )

        sigma_min = (
            1.0
            if config.get("lossless_ideal") is True
            else float(config["min_eigenmode_sigma"])
        )
        sum_bound = compute_3port_reflection_sum_bound(sigma_min)
        per_port = _infer_per_port_match_limits_db(spec, config)

        if config.get("all_ports_matched") is True and len(per_port) < 3:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.FAIL,
                measured=0.0,
                limit=sum_bound,
                margin=-sum_bound,
                units="sum|Sii|",
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=(
                    f"Impossible specification: passive reciprocal 3-port with "
                    f"sigma_min={sigma_min:.3f} requires |S11|+|S22|+|S33| >= {sum_bound:.4f}."
                ),
                remediation_hint=(
                    "Add internal isolation resistance (Wilkinson/Gysel), break reciprocity "
                    "(ferrite circulator), or relax at least one port's match."
                ),
            )

        assert len(per_port) == 3
        s_lin = [db_to_linear_mag(per_port[p]) for p in (1, 2, 3)]
        target_sum = sum(s_lin)
        margin_lin = target_sum - sum_bound
        passed = margin_lin >= -1e-12

        # Compute symmetric worst-port equivalent dB when all equal.
        eq_port_db = 20.0 * math.log10(max(sum_bound / 3.0, 1e-15)) if sum_bound > 0 else -math.inf
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.PASS if passed else CheckStatus.FAIL,
            measured=target_sum,
            limit=sum_bound,
            margin=margin_lin,
            units="sum|Sii|",
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"Takagi 3-port bound: target |S11|+|S22|+|S33| <= {target_sum:.4f} vs "
                f"required >= {sum_bound:.4f} (equal-port ceiling {eq_port_db:.2f} dB)."
            ),
            remediation_hint=(
                None
                if passed
                else (
                    f"Requested 3-port return losses violate the Takagi sum bound by "
                    f"{-margin_lin:.4f}. Introduce internal absorptive loss (Wilkinson), "
                    "use a non-reciprocal circulator, or relax port matching."
                )
            ),
            details={
                "sigma_min": sigma_min,
                "sum_bound": sum_bound,
                "target_sum": target_sum,
                "equal_port_ceiling_db": eq_port_db,
                "per_port_limits_db": per_port,
            },
        )
