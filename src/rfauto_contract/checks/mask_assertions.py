"""Declarative frequency-band mask assertions with signed margins and worst_freq_hz."""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt

from rfauto_contract.checks.metrics import MetricRegistry, create_default_metric_registry
from rfauto_contract.core.enums import CheckStatus, ComparisonOp, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractSpec, NetworkData, SpecRuleConfig
from rfauto_contract.core.renorm import needs_renormalization, renormalize_network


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
    """Convert single-ended S to the mixed-mode matrix [Sdd, Sdc; Scd, Scc] for K pairs.

    ``pairs`` lists K (positive, negative) 1-based port pairs (K=2 for 4-port, 4 for
    8-port, 6 for 12-port). The result has shape (F, 2K, 2K) with differential rows/cols
    0..K-1 (in pair order) followed by common-mode rows/cols K..2K-1, computed as
    S_mm = M S_ord M^-1 with the real orthogonal M (M^-1 = M^T) of Bockelman-Eisenstadt.
    Ports not listed in ``pairs`` are excluded (block-diagonal identity leaves them out).
    Assumes a uniform real reference impedance on all paired ports (renormalize first).
    """
    n_pairs = len(pairs)
    if n_pairs < 1:
        raise ValueError("compute_mixed_mode_s requires at least one differential pair.")
    s_arr = np.asarray(s, dtype=np.complex128)
    n_ports = int(s_arr.shape[-1])
    order: list[int] = []
    for p_pos, p_neg in pairs:
        order.extend((int(p_pos) - 1, int(p_neg) - 1))
    if len(set(order)) != len(order) or any(p < 0 or p >= n_ports for p in order):
        raise ValueError(
            f"Invalid differential pairs {pairs!r} for a {n_ports}-port network "
            "(ports must be unique and 1-based in range)."
        )
    s_ord = s_arr[:, order, :][:, :, order]
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    m_mat = np.zeros((2 * n_pairs, 2 * n_pairs), dtype=np.complex128)
    for k in range(n_pairs):
        m_mat[k, 2 * k] = inv_sqrt2
        m_mat[k, 2 * k + 1] = -inv_sqrt2
        m_mat[n_pairs + k, 2 * k] = inv_sqrt2
        m_mat[n_pairs + k, 2 * k + 1] = inv_sqrt2
    return np.asarray(m_mat @ s_ord @ m_mat.T, dtype=np.complex128)


_DEFAULT_METRIC_REGISTRY: MetricRegistry | None = None


def _get_default_metric_registry() -> MetricRegistry:
    """Return process-wide cached default MetricRegistry (read-only built-ins)."""
    global _DEFAULT_METRIC_REGISTRY
    if _DEFAULT_METRIC_REGISTRY is None:
        _DEFAULT_METRIC_REGISTRY = create_default_metric_registry()
    return _DEFAULT_METRIC_REGISTRY


def _evaluate_metric(
    net: NetworkData,
    rule: SpecRuleConfig,
    mask: npt.NDArray[np.bool_],
    *,
    differential_pairs: list[tuple[int, int]] | None = None,
) -> tuple[npt.NDArray[np.float64], float, str]:
    """Delegate metric evaluation to the cached plugin-based MetricRegistry."""
    return _get_default_metric_registry().evaluate(
        net, rule, mask, differential_pairs=differential_pairs
    )


def evaluate_spec_rule(
    net: NetworkData,
    rule: SpecRuleConfig,
    *,
    differential_pairs: list[tuple[int, int]] | None = None,
    z_ref_ohm: float = 50.0,
) -> CheckResult:
    """Evaluate a single declarative spec rule against NetworkData.

    Networks with port reference impedances deviating from ``z_ref_ohm`` (default
    50 Ohm) are renormalized with the same Kurokawa/Frickey power-wave helper used
    by ``forensics.py`` and ``arbitration.py``.
    """
    eff_net = net
    renorm_details: dict[str, object] = {
        "renorm_applied": False,
        "renorm_z_ref_ohm": float(z_ref_ohm),
    }
    if net.is_finite and needs_renormalization(net.z0_matrix(), z_ref_ohm):
        try:
            eff_net = renormalize_network(net, z_ref=z_ref_ohm)
        except (ValueError, np.linalg.LinAlgError) as exc:
            return CheckResult(
                rule_id=rule.id,
                category="spec",
                tier=VerdictTier.SPEC_ASSERTION,
                status=CheckStatus.OUT_OF_SCOPE,
                message=(
                    f"Abstained: power-wave renormalization to {z_ref_ohm:g} Ohm failed ({exc})."
                ),
                details=renorm_details,
            )
        renorm_details = {
            "renorm_applied": True,
            "renorm_z_ref_ohm": float(z_ref_ohm),
            "renorm_provenance": "kurokawa_frickey_1994_power_wave",
        }

    f_low, f_high = rule.band_hz
    mask = (eff_net.freq_hz >= f_low) & (eff_net.freq_hz <= f_high)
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
            details=renorm_details,
        )

    try:
        values, limit, units = _evaluate_metric(
            eff_net, rule, mask, differential_pairs=differential_pairs
        )
    except ValueError as exc:
        return CheckResult(
            rule_id=rule.id,
            category="spec",
            tier=VerdictTier.SPEC_ASSERTION,
            status=CheckStatus.ERROR,
            message=str(exc),
            details=renorm_details,
        )

    sub_f = eff_net.freq_hz[mask]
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
            details=renorm_details,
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
        details=renorm_details,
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
        z_ref_ohm: float = 50.0,
    ) -> list[CheckResult]:
        _ = (secondary, corners)
        if nominal is None or not spec.specs:
            return []
        # Renormalize ONCE across the entire contract instead of once per spec rule.
        eff_net = nominal
        renorm_note: dict[str, object] = {
            "renorm_applied": False,
            "renorm_z_ref_ohm": float(z_ref_ohm),
        }
        if nominal.is_finite and needs_renormalization(nominal.z0_matrix(), z_ref_ohm):
            try:
                eff_net = renormalize_network(nominal, z_ref=z_ref_ohm)
                renorm_note = {
                    "renorm_applied": True,
                    "renorm_z_ref_ohm": float(z_ref_ohm),
                    "renorm_provenance": "kurokawa_frickey_1994_power_wave",
                }
            except (ValueError, np.linalg.LinAlgError) as exc:
                return [
                    CheckResult(
                        rule_id=rule.id,
                        category="spec",
                        tier=VerdictTier.SPEC_ASSERTION,
                        status=CheckStatus.OUT_OF_SCOPE,
                        message=(
                            f"Abstained: power-wave renormalization to {z_ref_ohm:g} Ohm "
                            f"failed ({exc})."
                        ),
                        details=renorm_note,
                    )
                    for rule in spec.specs
                ]
        out: list[CheckResult] = []
        for rule in spec.specs:
            res = evaluate_spec_rule(
                eff_net,
                rule,
                differential_pairs=spec.device.differential_pairs,
                z_ref_ohm=z_ref_ohm,
            )
            if renorm_note["renorm_applied"] and not res.details.get("renorm_applied"):
                merged = dict(res.details)
                merged.update(renorm_note)
                res = res.model_copy(update={"details": merged})
            out.append(res)
        return out
