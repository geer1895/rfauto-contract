"""Declarative frequency-band mask assertions with signed margins and worst_freq_hz."""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt

from rfauto_contract.checks.metrics import MetricRegistry, create_default_metric_registry
from rfauto_contract.core.enums import CheckStatus, ComparisonOp, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractSpec, NetworkData, SpecRuleConfig
from rfauto_contract.core.ports import detect_input_port, detect_output_ports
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


def _required_measured_entries(
    net: NetworkData,
    rule: SpecRuleConfig,
    differential_pairs: list[tuple[int, int]] | None,
) -> list[tuple[int, int]]:
    """Return 0-based (row, col) single-ended S entries needed to evaluate ``rule``."""
    m = rule.metric.strip().lower()
    if m in ("sdd_db", "sdd_mag", "scd_db", "sdc_db", "scc_db"):
        if not differential_pairs:
            return []
        k = len(differential_pairs)
        po = (rule.port_out - 1) if rule.port_out is not None else min(1, k - 1)
        pi = (rule.port_in - 1) if rule.port_in is not None else 0
        if not (0 <= po < k) or not (0 <= pi < k):
            return []
        pair_out = differential_pairs[po]
        pair_in = differential_pairs[pi]
        return [(r - 1, c - 1) for r in pair_out for c in pair_in]

    if m == "icr_db":
        if rule.port_out is None or rule.port_in is None:
            return []
        c = rule.port_in - 1
        return [(k, c) for k in range(net.n_ports)]

    if m == "phase_balance_deg":
        if net.n_ports < 3:
            return []
        p_in = (rule.port_in - 1) if rule.port_in is not None else detect_input_port(net)
        if not (0 <= p_in < net.n_ports):
            return []
        default_outs = detect_output_ports(net, p_in)
        if rule.port_out is not None and rule.port_out_2 is not None:
            out1, out2 = rule.port_out - 1, rule.port_out_2 - 1
        elif rule.port_out is not None:
            out1 = rule.port_out - 1
            out2 = next((k for k in default_outs if k != out1), -1)
        else:
            out1, out2 = default_outs[0], default_outs[1]
        if not (0 <= out1 < net.n_ports) or not (0 <= out2 < net.n_ports):
            return []
        return [(out1, p_in), (out2, p_in)]

    if m in (
        "stability_k",
        "stability_b1",
        "stability_mu",
        "stability_mu_prime",
        "mason_u_db",
        "mag_db",
        "msg_db",
    ):
        if net.n_ports != 2:
            return []
        return [(0, 0), (0, 1), (1, 0), (1, 1)]

    entries: list[tuple[int, int]] = []
    if rule.port_out is not None and rule.port_in is not None:
        entries.append((rule.port_out - 1, rule.port_in - 1))
    if rule.port_out_2 is not None and rule.port_in is not None:
        entries.append((rule.port_out_2 - 1, rule.port_in - 1))
    return entries


def evaluate_spec_rule(
    net: NetworkData,
    rule: SpecRuleConfig,
    *,
    differential_pairs: list[tuple[int, int]] | None = None,
    z_ref_ohm: float = 50.0,
    measured_mask: npt.NDArray[np.bool_] | None = None,
    min_band_coverage: float = 0.90,
) -> CheckResult:
    """Evaluate a single declarative spec rule against NetworkData.

    Networks with port reference impedances deviating from ``z_ref_ohm`` (default
    50 Ohm) are renormalized with the same Kurokawa/Frickey power-wave helper used
    by ``forensics.py`` and ``arbitration.py``. When ``measured_mask`` is partial,
    unmeasured required entries abstain as ``OUT_OF_SCOPE`` and renormalization is
    skipped so zero-filled placeholders never contaminate measured ports.
    """
    is_partial_mask = False
    if measured_mask is not None:
        m_arr = np.asarray(measured_mask, dtype=bool)
        if m_arr.shape != (net.n_ports, net.n_ports):
            return CheckResult(
                rule_id=rule.id,
                category="spec",
                tier=VerdictTier.SPEC_ASSERTION,
                status=CheckStatus.OUT_OF_SCOPE,
                message=(
                    f"Abstained: measured_mask shape {m_arr.shape} does not match "
                    f"({net.n_ports}, {net.n_ports})."
                ),
                details={"evidence_missing": "invalid_measured_mask"},
            )
        is_partial_mask = not bool(np.all(m_arr))
        req_entries = _required_measured_entries(net, rule, differential_pairs)
        out_of_range = [
            f"S{r + 1}{c + 1}"
            for r, c in req_entries
            if r < 0 or c < 0 or r >= net.n_ports or c >= net.n_ports
        ]
        if out_of_range:
            return CheckResult(
                rule_id=rule.id,
                category="spec",
                tier=VerdictTier.SPEC_ASSERTION,
                status=CheckStatus.ERROR,
                message=(
                    f"Port index out of range for {net.n_ports}-port network: "
                    f"{', '.join(out_of_range)}."
                ),
            )
        missing_pairs = [
            f"S{r + 1}{c + 1}"
            for r, c in dict.fromkeys(req_entries)
            if not bool(m_arr[r, c])
        ]
        if missing_pairs:
            return CheckResult(
                rule_id=rule.id,
                category="spec",
                tier=VerdictTier.SPEC_ASSERTION,
                status=CheckStatus.OUT_OF_SCOPE,
                message=(
                    f"Abstained: required port pair(s) {', '.join(missing_pairs)} are unmeasured "
                    "per measured_mask (missing evidence != pass)."
                ),
                remediation_hint=(
                    f"Simulate or measure {', '.join(missing_pairs)} before signing off "
                    f"rule '{rule.id}'."
                ),
                details={
                    "band_hz": [float(rule.band_hz[0]), float(rule.band_hz[1])],
                    "evidence_missing": "unmeasured_port_pair",
                    "missing_pairs": missing_pairs,
                    "measured_mask_applied": True,
                },
            )

    f_low, f_high = rule.band_hz
    band_hz_list = [float(f_low), float(f_high)]
    eff_net = net
    renorm_details: dict[str, object] = {
        "band_hz": band_hz_list,
        "renorm_applied": False,
        "renorm_z_ref_ohm": float(z_ref_ohm),
    }
    if is_partial_mask:
        renorm_details["renorm_skipped_reason"] = "partial_measured_mask"
    elif net.is_finite and needs_renormalization(net.z0_matrix(), z_ref_ohm):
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
            "band_hz": band_hz_list,
            "renorm_applied": True,
            "renorm_z_ref_ohm": float(z_ref_ohm),
            "renorm_provenance": "kurokawa_frickey_1994_power_wave",
        }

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
            details={
                **renorm_details,
                "evidence_missing": "no_band_samples",
                "coverage_ratio": 0.0,
            },
        )

    sub_f_cov = eff_net.freq_hz[mask]
    band_span = float(f_high - f_low)
    if band_span > 0.0:
        f_cov_lo = float(np.min(sub_f_cov))
        f_cov_hi = float(np.max(sub_f_cov))
        covered_span = (f_cov_hi - f_cov_lo) if sub_f_cov.size >= 2 else 0.0
        coverage_ratio = covered_span / band_span
        renorm_details["coverage_ratio"] = round(coverage_ratio, 6)
        renorm_details["min_band_coverage"] = float(min_band_coverage)
        # Allow discrete sweeps that bracket both band edges within a bounded fraction of
        # band_span (avoiding the tautology where any coarse step passes): require >= 2
        # samples inside the band, each edge gap <= (1 - min_band_coverage) * band_span,
        # and each edge bracket step <= 0.25 * band_span.
        freq_all = eff_net.freq_hz
        idx_all = np.flatnonzero(mask)
        i_first = int(idx_all[0])
        i_last = int(idx_all[-1])
        max_edge_gap = (1.0 - float(min_band_coverage)) * band_span * (1.0 + 1e-9)
        max_edge_step = 0.25 * band_span * (1.0 + 1e-9)
        left_gap = max(0.0, f_cov_lo - f_low)
        right_gap = max(0.0, f_high - f_cov_hi)
        left_step = float(f_cov_lo - freq_all[i_first - 1]) if i_first > 0 else math.inf
        right_step = (
            float(freq_all[i_last + 1] - f_cov_hi) if i_last < freq_all.size - 1 else math.inf
        )
        left_ok = (left_gap <= 1e-9) or (
            i_first > 0 and left_gap <= max_edge_gap and left_step <= max_edge_step
        )
        right_ok = (right_gap <= 1e-9) or (
            i_last < freq_all.size - 1 and right_gap <= max_edge_gap and right_step <= max_edge_step
        )
        endpoints_covered = bool(sub_f_cov.size >= 2 and left_ok and right_ok)
        renorm_details["endpoints_covered"] = endpoints_covered
        if sub_f_cov.size < 2 or (
            not endpoints_covered and coverage_ratio < float(min_band_coverage)
        ):
            return CheckResult(
                rule_id=rule.id,
                category="spec",
                tier=VerdictTier.SPEC_ASSERTION,
                status=CheckStatus.OUT_OF_SCOPE,
                message=(
                    f"Abstained: inadequate band coverage {coverage_ratio * 100.0:.2f}% "
                    f"(< {min_band_coverage * 100.0:.1f}%) for "
                    f"[{f_low/1e9:.4g}, {f_high/1e9:.4g}] GHz "
                    f"(samples cover [{f_cov_lo/1e9:.4g}, {f_cov_hi/1e9:.4g}] GHz)."
                ),
                remediation_hint=(
                    f"Extend the frequency sweep to cover at least "
                    f"{min_band_coverage * 100.0:.0f}% of [{f_low/1e9:.4g}, {f_high/1e9:.4g}] GHz."
                ),
                details={**renorm_details, "evidence_missing": "insufficient_band_coverage"},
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
        measured_mask: npt.NDArray[np.bool_] | None = None,
    ) -> list[CheckResult]:
        _ = (secondary, corners)
        if not spec.specs:
            return []
        if nominal is None:
            return [
                CheckResult(
                    rule_id=rule.id,
                    category="spec",
                    tier=VerdictTier.SPEC_ASSERTION,
                    status=CheckStatus.OUT_OF_SCOPE,
                    message=(
                        f"Abstained: no nominal S-parameter artifact provided for required "
                        f"spec '{rule.id}' (missing evidence != pass)."
                    ),
                    remediation_hint="Provide a nominal Touchstone/NetworkData artifact.",
                    details={"evidence_missing": "missing_nominal"},
                )
                for rule in spec.specs
            ]
        # Skip contract-wide renormalization when measured_mask is partial so zero-filled
        # unmeasured entries never contaminate measured entries.
        is_partial_mask = False
        if measured_mask is not None:
            m_arr = np.asarray(measured_mask, dtype=bool)
            if m_arr.shape == (nominal.n_ports, nominal.n_ports):
                is_partial_mask = not bool(np.all(m_arr))

        # Renormalize ONCE across the entire contract instead of once per spec rule.
        eff_net = nominal
        renorm_note: dict[str, object] = {
            "renorm_applied": False,
            "renorm_z_ref_ohm": float(z_ref_ohm),
        }
        if is_partial_mask:
            renorm_note["renorm_skipped_reason"] = "partial_measured_mask"
        elif nominal.is_finite and needs_renormalization(nominal.z0_matrix(), z_ref_ohm):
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
                measured_mask=measured_mask,
            )
            if renorm_note["renorm_applied"] and not res.details.get("renorm_applied"):
                merged = dict(res.details)
                merged.update(renorm_note)
                res = res.model_copy(update={"details": merged})
            out.append(res)
        return out
