"""Declarative frequency-band mask assertions with signed margins and worst_freq_hz."""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt

from rfauto_contract.core.enums import CheckStatus, ComparisonOp, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractSpec, NetworkData, SpecRuleConfig


def _compute_margin(
    values: npt.NDArray[np.float64], op: ComparisonOp, limit: float
) -> npt.NDArray[np.float64]:
    """Positive margin means satisfied; negative margin means violated."""
    if op in (ComparisonOp.LE, ComparisonOp.LT):
        return np.asarray(limit - values, dtype=np.float64)
    return np.asarray(values - limit, dtype=np.float64)


def _is_satisfied(margin: float, op: ComparisonOp) -> bool:
    if not math.isfinite(margin):
        return False
    if op in (ComparisonOp.LT, ComparisonOp.GT):
        return margin > 0.0
    return margin >= 0.0


def compute_mixed_mode_s(
    s: npt.NDArray[np.complex128], pairs: list[tuple[int, int]]
) -> npt.NDArray[np.complex128]:
    """Convert 4-port single-ended S to mixed-mode matrix [Sdd, Sdc; Scd, Scc]."""
    p1p, p1n = pairs[0][0] - 1, pairs[0][1] - 1
    p2p, p2n = pairs[1][0] - 1, pairs[1][1] - 1
    order = [p1p, p1n, p2p, p2n]
    s_ord = s[:, order, :][:, :, order]
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    m_mat = inv_sqrt2 * np.array(
        [
            [1.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, -1.0],
            [1.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 1.0],
        ],
        dtype=np.complex128,
    )
    return np.asarray(m_mat @ s_ord @ m_mat.T, dtype=np.complex128)


def _evaluate_metric(
    net: NetworkData,
    rule: SpecRuleConfig,
    mask: npt.NDArray[np.bool_],
    *,
    differential_pairs: list[tuple[int, int]] | None = None,
) -> tuple[npt.NDArray[np.float64], float, str]:
    """Delegate metric evaluation to the modular plugin-based MetricRegistry."""
    from rfauto_contract.checks.metrics import create_default_metric_registry

    return create_default_metric_registry().evaluate(
        net, rule, mask, differential_pairs=differential_pairs
    )


def evaluate_spec_rule(
    net: NetworkData,
    rule: SpecRuleConfig,
    *,
    differential_pairs: list[tuple[int, int]] | None = None,
) -> CheckResult:
    """Evaluate a single declarative spec rule against NetworkData."""
    f_low, f_high = rule.band_hz
    mask = (net.freq_hz >= f_low) & (net.freq_hz <= f_high)
    if not np.any(mask):
        return CheckResult(
            rule_id=rule.id,
            category="spec",
            tier=VerdictTier.SPEC_ASSERTION,
            status=CheckStatus.FAIL,
            message=(
                f"No frequency samples available in band "
                f"[{f_low/1e9:.4g}, {f_high/1e9:.4g}] GHz."
            ),
            remediation_hint="Expand the Touchstone sweep to cover the contract band.",
        )

    try:
        values, limit, units = _evaluate_metric(
            net, rule, mask, differential_pairs=differential_pairs
        )
    except ValueError as exc:
        return CheckResult(
            rule_id=rule.id,
            category="spec",
            tier=VerdictTier.SPEC_ASSERTION,
            status=CheckStatus.ERROR,
            message=str(exc),
        )

    sub_f = net.freq_hz[mask]
    if not np.all(np.isfinite(values)):
        bad_idx = int(np.argmax(~np.isfinite(values)))
        return CheckResult(
            rule_id=rule.id,
            category="spec",
            tier=VerdictTier.SPEC_ASSERTION,
            status=CheckStatus.FAIL,
            measured=None,
            limit=limit,
            margin=None,
            units=units,
            worst_freq_hz=float(sub_f[bad_idx]),
            message=f"Non-finite values encountered for metric '{rule.metric}'.",
            remediation_hint="Check S-parameter integrity and avoid singularities in band.",
        )

    margins = _compute_margin(values, rule.op, limit)
    worst_idx = int(np.argmin(margins))
    worst_margin = float(margins[worst_idx])
    worst_val = float(values[worst_idx])
    worst_freq = float(sub_f[worst_idx])
    passed = _is_satisfied(worst_margin, rule.op)

    return CheckResult(
        rule_id=rule.id,
        category="spec",
        tier=VerdictTier.SPEC_ASSERTION,
        status=CheckStatus.PASS if passed else CheckStatus.FAIL,
        measured=worst_val,
        limit=limit,
        margin=worst_margin,
        units=units,
        worst_freq_hz=worst_freq,
        message=(
            f"{rule.metric}: worst={worst_val:.4g} {units} vs {rule.op.value} {limit:.4g} {units} "
            f"at {worst_freq/1e9:.4g} GHz (margin={worst_margin:+.4g} {units})."
        ),
        remediation_hint=(
            None
            if passed
            else (
                f"Metric '{rule.id}' violates {rule.op.value} {limit:.4g} {units} by "
                f"{abs(worst_margin):.4g} {units} at {worst_freq/1e9:.4g} GHz."
            )
        ),
    )


class MaskAssertionsCheck:
    """Evaluate all declarative frequency-band assertions in spec.specs."""

    rule_id = "checks.mask_assertions"

    def evaluate(
        self,
        spec: ContractSpec,
        nominal: NetworkData | None,
        *,
        secondary: NetworkData | None = None,
        corners: list[NetworkData] | None = None,
    ) -> list[CheckResult]:
        _ = (secondary, corners)
        if nominal is None or not spec.specs:
            return []
        return [
            evaluate_spec_rule(
                nominal, rule, differential_pairs=spec.device.differential_pairs
            )
            for rule in spec.specs
        ]
