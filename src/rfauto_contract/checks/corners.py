"""Process-corner batch evaluation, yield gate, Cpk capability, and Clopper-Pearson LCB."""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import beta as beta_dist

from rfauto_contract.checks.forensics import check_integrity, check_passivity, check_reciprocity
from rfauto_contract.checks.mask_assertions import evaluate_spec_rule
from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractSpec, NetworkData


def clopper_pearson_lower_95(passed: int, total: int, alpha: float = 0.05) -> float:
    """Exact one-sided (1 - alpha) Clopper-Pearson binomial lower confidence bound."""
    if total <= 0 or passed <= 0:
        return 0.0
    if passed >= total:
        return float(alpha ** (1.0 / total))
    return float(beta_dist.ppf(alpha, passed, total - passed + 1))


def evaluate_corners(spec: ContractSpec, corners: list[NetworkData]) -> CheckResult:
    """Evaluate all process-corner networks against spec masks and Tier 1 forensics."""
    min_yield = spec.corners.min_yield if spec.corners is not None else 1.0
    total = len(corners)
    if total == 0:
        return CheckResult(
            rule_id="checks.corners.yield",
            category="corners",
            tier=VerdictTier.SPEC_ASSERTION,
            status=CheckStatus.OUT_OF_SCOPE,
            message="Abstained: no corner artifacts provided.",
        )

    passed_count = 0
    worst_margin: float | None = None
    worst_corner_name = ""
    per_corner: list[dict[str, object]] = []
    corner_margins: list[float] = []

    for net in corners:
        label = net.source_path.name if net.source_path is not None else (net.name or "corner")
        corner_results: list[CheckResult] = [check_integrity(net)]
        if spec.forensics.check_passivity and spec.device.passive:
            corner_results.append(check_passivity(net, tol=spec.forensics.passivity_tol))
        if spec.forensics.check_reciprocity and spec.device.reciprocal:
            corner_results.append(check_reciprocity(net, tol=spec.forensics.reciprocity_tol))
        for rule in spec.specs:
            corner_results.append(evaluate_spec_rule(net, rule))

        corner_ok = all(
            r.status != CheckStatus.FAIL and r.status != CheckStatus.ERROR for r in corner_results
        )
        if corner_ok:
            passed_count += 1

        spec_margins = [
            r.margin for r in corner_results if r.category == "spec" and r.margin is not None
        ]
        c_worst_margin = min(spec_margins) if spec_margins else None
        if c_worst_margin is not None:
            corner_margins.append(float(c_worst_margin))
            if worst_margin is None or c_worst_margin < worst_margin:
                worst_margin = c_worst_margin
                worst_corner_name = label

        per_corner.append(
            {
                "corner": label,
                "passed": corner_ok,
                "worst_margin": c_worst_margin,
            }
        )

    yield_rate = passed_count / total
    yield_lcb_95 = clopper_pearson_lower_95(passed_count, total, alpha=0.05)
    margin = yield_rate - min_yield
    passed = margin >= 0.0

    margin_mean: float | None = None
    margin_std: float | None = None
    cpk: float | None = None
    if corner_margins:
        arr = np.asarray(corner_margins, dtype=np.float64)
        margin_mean = float(np.mean(arr))
        if arr.size >= 2:
            margin_std = float(np.std(arr, ddof=1))
            if margin_std > 0.0 and math.isfinite(margin_std):
                cpk = margin_mean / (3.0 * margin_std)

    stat_note = f" 95% LCB={yield_lcb_95*100:.1f}%."
    if cpk is not None:
        stat_note += f" Cpk={cpk:.2f}."

    return CheckResult(
        rule_id="checks.corners.yield",
        category="corners",
        tier=VerdictTier.SPEC_ASSERTION,
        status=CheckStatus.PASS if passed else CheckStatus.FAIL,
        measured=yield_rate,
        limit=min_yield,
        margin=margin,
        units="yield",
        message=(
            f"Process corner yield: {passed_count}/{total} ({yield_rate*100:.1f}%) "
            f"vs required >= {min_yield*100:.1f}%."
            + stat_note
            + (
                f" Worst corner: {worst_corner_name} (margin={worst_margin:+.3g})."
                if worst_margin is not None
                else ""
            )
        ),
        remediation_hint=(
            None
            if passed
            else (
                f"Corner yield {yield_rate*100:.1f}% falls below {min_yield*100:.1f}%. "
                f"Center the design away from failing corner '{worst_corner_name}'."
            )
        ),
        details={
            "total_corners": total,
            "passed_corners": passed_count,
            "yield_rate": yield_rate,
            "yield_lcb_95": round(yield_lcb_95, 6),
            "margin_mean": round(margin_mean, 6) if margin_mean is not None else None,
            "margin_std": round(margin_std, 6) if margin_std is not None else None,
            "cpk": round(cpk, 4) if cpk is not None else None,
            "worst_corner_file": worst_corner_name or None,
            "worst_corner_margin": worst_margin,
            "corners": per_corner,
        },
    )


class CornersCheck:
    """Wrapper adapting evaluate_corners to the CheckRule protocol."""

    rule_id = "checks.corners"

    def evaluate(
        self,
        spec: ContractSpec,
        nominal: NetworkData | None,
        *,
        secondary: NetworkData | None = None,
        corners: list[NetworkData] | None = None,
    ) -> list[CheckResult]:
        _ = (nominal, secondary)
        if not corners:
            return []
        if spec.corners is None:
            return []
        return [evaluate_corners(spec, corners)]
