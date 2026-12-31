"""Pre-flight multi-port passive power-conservation feasibility check (RF-017 / Gold-1)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from rfauto_contract.core.enums import CheckStatus, ComparisonOp, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractSpec, SpecRuleConfig
from rfauto_contract.core.units import parse_db

_DEFAULT_POWER_TOL = 1e-4


def _rule_linear_lower_bound(rule: SpecRuleConfig) -> float | None:
    """Extract linear magnitude lower bound L for S_ij >= L (or > L) rules."""
    if rule.op not in (ComparisonOp.GE, ComparisonOp.GT):
        return None
    if rule.port_out is None or rule.port_in is None:
        return None
    if rule.port_out < 1 or rule.port_in < 1:
        return None
    metric = rule.metric.strip().lower()
    if metric == "s_db":
        try:
            limit_db = parse_db(rule.limit)
        except ValueError:
            return None
        if not math.isfinite(limit_db):
            return None
        return float(10.0 ** (limit_db / 20.0))
    if metric == "s_mag":
        raw = rule.limit
        if isinstance(raw, bool):
            return None
        try:
            val = float(raw)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(val) or val < 0.0:
            return None
        return val
    return None


def _build_elementary_intervals(
    rules: list[tuple[float, float, int, int, float, str, bool]],
) -> list[tuple[float, float, bool]]:
    """Partition frequency bands into disjoint elementary intervals and closed points.

    Each returned item is ``(f_lo, f_hi, is_point)``. Open/closed overlap at a shared
    endpoint (e.g. ``[1, 2]`` and ``[2, 3]``) is checked via the closed point ``(2, 2, True)``.
    """
    pts = sorted({f for r in rules for f in (r[0], r[1])})
    intervals: list[tuple[float, float, bool]] = []
    for i in range(len(pts) - 1):
        if pts[i + 1] > pts[i]:
            intervals.append((pts[i], pts[i + 1], False))
    for p in pts:
        intervals.append((p, p, True))
    return intervals


def _rule_covers(
    r_lo: float, r_hi: float, a: float, b: float, is_point: bool
) -> bool:
    if is_point:
        return r_lo <= a <= r_hi
    return r_lo <= a and b <= r_hi


def evaluate_multiport_power_feasibility(
    spec: ContractSpec,
    *,
    tol: float = _DEFAULT_POWER_TOL,
) -> CheckResult:
    """Check passive power conservation sum_i L_{ij}^2 <= 1 (and row sums) per band slice.

    For any passive network, S^H S <= I implies every column (input excitation j) and
    every row (output port i) has sum of squared magnitudes <= 1 at every frequency f.
    """
    rule_id = "bounds.multiport_power_feasibility"
    provenance = (
        "Passive energy conservation (S^H S <= I, S S^H <= I): "
        "sum_i |S_ij(f)|^2 <= 1 and sum_j |S_ij(f)|^2 <= 1."
    )
    if not spec.device.passive:
        return CheckResult(
            rule_id=rule_id,
            category="bound",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.OUT_OF_SCOPE,
            assumptions_checked=["device.passive == False"],
            provenance=provenance,
            message="Abstained: device.passive is False (active gain excluded).",
        )

    parsed: list[tuple[float, float, int, int, float, str, bool]] = []
    for r in spec.specs:
        lb = _rule_linear_lower_bound(r)
        if lb is None:
            continue
        assert r.port_out is not None and r.port_in is not None
        f_lo, f_hi = r.band_hz
        parsed.append(
            (
                float(f_lo),
                float(f_hi),
                int(r.port_out),
                int(r.port_in),
                lb,
                r.id,
                r.op == ComparisonOp.GT,
            )
        )

    if not parsed:
        return CheckResult(
            rule_id=rule_id,
            category="bound",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.OUT_OF_SCOPE,
            assumptions_checked=["device.passive == True"],
            provenance=provenance,
            message="Abstained: no S-parameter magnitude lower-bound specs declared.",
        )

    intervals = _build_elementary_intervals(parsed)
    worst: dict[str, Any] | None = None
    max_power_seen = 0.0
    max_power_axis = "column"
    max_power_port = 1
    max_power_band: tuple[float, float] = (parsed[0][0], parsed[0][1])

    for a, b, is_point in intervals:
        active = [item for item in parsed if _rule_covers(item[0], item[1], a, b, is_point)]
        if not active:
            continue

        # Collapse duplicate rules on the same (port_out, port_in) to strictest lower bound.
        cell_best: dict[tuple[int, int], tuple[float, str, bool]] = {}
        for _, _, po, pi, lb, rid, is_strict in active:
            key = (po, pi)
            prev = cell_best.get(key)
            if prev is None or lb > prev[0] or (
                abs(lb - prev[0]) <= 1e-15 and is_strict and not prev[2]
            ):
                cell_best[key] = (lb, rid, is_strict)

        col_groups: dict[int, list[tuple[int, float, str, bool]]] = {}
        row_groups: dict[int, list[tuple[int, float, str, bool]]] = {}
        for (po, pi), (lb, rid, is_strict) in cell_best.items():
            col_groups.setdefault(pi, []).append((po, lb, rid, is_strict))
            row_groups.setdefault(po, []).append((pi, lb, rid, is_strict))

        for axis, groups in (("column", col_groups), ("row", row_groups)):
            for port_idx, entries in groups.items():
                p_min = sum(lb * lb for _, lb, _, _ in entries)
                any_strict = any(is_s for _, _, _, is_s in entries)
                if p_min > max_power_seen:
                    max_power_seen = p_min
                    max_power_axis = axis
                    max_power_port = port_idx
                    max_power_band = (a, b)
                violated = p_min > 1.0 + tol or (any_strict and p_min >= 1.0 + tol)
                is_wider = False
                if worst is not None:
                    wb_lo, wb_hi = worst["overlap_band_ghz"]
                    is_wider = (b - a) / 1e9 > (float(wb_hi) - float(wb_lo)) + 1e-12
                if violated and (
                    worst is None
                    or p_min > float(worst["minimum_required_power"]) + 1e-12
                    or (abs(p_min - float(worst["minimum_required_power"])) <= 1e-12 and is_wider)
                ):
                    rids = sorted(rid for _, _, rid, _ in entries)
                    n_paths = len(rids)
                    relax_db = 10.0 * math.log10(p_min)
                    equal_lim_db = -10.0 * math.log10(n_paths) if n_paths >= 1 else 0.0
                    worst = {
                        "check_axis": axis,
                        "input_port": port_idx if axis == "column" else None,
                        "output_port": port_idx if axis == "row" else None,
                        "conflicting_rules": rids,
                        "overlap_band_ghz": [round(a / 1e9, 6), round(b / 1e9, 6)],
                        "minimum_required_power": round(p_min, 6),
                        "minimum_common_relaxation_db": round(relax_db, 6),
                        "equal_split_ideal_limit_db": round(equal_lim_db, 4),
                    }

    if worst is not None:
        p_val = float(worst["minimum_required_power"])
        relax_db = float(worst["minimum_common_relaxation_db"])
        axis_label = (
            f"input port {worst['input_port']}"
            if worst["check_axis"] == "column"
            else f"output port {worst['output_port']}"
        )
        return CheckResult(
            rule_id=rule_id,
            category="bound",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.FAIL,
            measured=p_val,
            limit=1.0,
            margin=1.0 - p_val,
            units="linear_power",
            assumptions_checked=["device.passive == True"],
            provenance=provenance,
            message=(
                f"HARD_VIOLATION: passive power conservation infeasible on {axis_label} "
                f"over {worst['overlap_band_ghz']} GHz: P_min={p_val:.4f} > 1.0 "
                f"(rules={worst['conflicting_rules']}, min relaxation={relax_db:.4f} dB)."
            ),
            remediation_hint=(
                f"Relax the conflicting lower bounds by at least {relax_db:.4f} dB "
                f"(equal-split ideal ceiling for {len(worst['conflicting_rules'])} path(s): "
                f"{worst['equal_split_ideal_limit_db']:.4f} dB), separate their frequency bands, "
                "or declare device.passive: false for an active network."
            ),
            details=worst,
        )

    return CheckResult(
        rule_id=rule_id,
        category="bound",
        tier=VerdictTier.HARD_VIOLATION,
        status=CheckStatus.PASS,
        measured=round(max_power_seen, 6),
        limit=1.0,
        margin=round(1.0 - max_power_seen, 6),
        units="linear_power",
        assumptions_checked=["device.passive == True"],
        provenance=provenance,
        message=(
            f"Passive power-conservation pre-flight OK: max required power "
            f"P_min={max_power_seen:.4f} <= 1.0 ({max_power_axis} port {max_power_port}, "
            f"{max_power_band[0]/1e9:.4g}-{max_power_band[1]/1e9:.4g} GHz)."
        ),
        details={
            "check_axis": max_power_axis,
            "max_required_power": round(max_power_seen, 6),
            "overlap_band_ghz": [
                round(max_power_band[0] / 1e9, 6),
                round(max_power_band[1] / 1e9, 6),
            ],
            "minimum_common_relaxation_db": 0.0,
        },
    )


class MultiportPowerFeasibilityRule:
    """Gold-1 (RF-017): Pre-solve passive multi-port power-sum conservation bound."""

    rule_id = "bounds.multiport_power_feasibility"
    provenance = (
        "Passive scattering energy conservation (S^H S <= I, S S^H <= I): "
        "overlapping S-parameter lower bounds cannot demand total power > 1."
    )

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = base_dir
        if not spec.device.passive:
            return False, [], "device.passive is False."
        has_cfg_lb = isinstance(config.get("lower_bounds"), list) and bool(config["lower_bounds"])
        if not spec.specs and not has_cfg_lb:
            return False, ["device.passive == True"], "No spec rules declared."
        return True, ["device.passive == True"], ""

    def evaluate(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> CheckResult:
        _ = base_dir
        raw_tol = config.get("tol", _DEFAULT_POWER_TOL)
        if isinstance(raw_tol, bool):
            raise ValueError(f"tol={raw_tol!r} must be a finite number >= 0.")
        tol = float(raw_tol)
        if not math.isfinite(tol) or tol < 0.0:
            raise ValueError(f"tol={raw_tol!r} must be a finite number >= 0.")
        eff_spec = spec
        raw_lb = config.get("lower_bounds")
        if not spec.specs and isinstance(raw_lb, list) and raw_lb:
            synth_rules: list[SpecRuleConfig] = []
            for idx, item in enumerate(raw_lb):
                if not isinstance(item, dict):
                    continue
                p_out = int(item.get("port_out", idx + 2))
                p_in = int(item.get("port_in", 1))
                if not (1 <= p_out <= spec.device.num_ports):
                    raise ValueError(
                        f"lower_bounds[{idx}].port_out={p_out} "
                        f"outside [1, {spec.device.num_ports}]."
                    )
                if not (1 <= p_in <= spec.device.num_ports):
                    raise ValueError(
                        f"lower_bounds[{idx}].port_in={p_in} outside [1, {spec.device.num_ports}]."
                    )
                synth_rules.append(
                    SpecRuleConfig(
                        id=str(item.get("id") or f"lb_{idx + 1}"),
                        metric="s_db",
                        port_out=p_out,
                        port_in=p_in,
                        band=tuple(item.get("band") or (1.0e9, 2.0e9)),  # type: ignore[arg-type]
                        op=ComparisonOp.GE,
                        limit=float(item["limit_db"]),
                    )
                )
            if synth_rules:
                eff_spec = spec.model_copy(update={"specs": synth_rules})
        return evaluate_multiport_power_feasibility(eff_spec, tol=tol)
