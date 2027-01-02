"""ContractRunner orchestrating Bounds -> Forensics -> Specs -> Corners -> Arbitration."""

from __future__ import annotations

import math
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from rfauto_contract.bounds.registry import BoundRegistry, create_default_bound_registry
from rfauto_contract.checks.arbitration import (
    _build_symmetric_overlap_grid,
    _resample_mag_phase,
    arbitrate_solvers,
)
from rfauto_contract.checks.forensics import ForensicsCheck
from rfauto_contract.checks.mask_assertions import MaskAssertionsCheck, evaluate_spec_rule
from rfauto_contract.checks.metrics import create_default_metric_registry
from rfauto_contract.checks.registry import CheckRegistry, create_default_check_registry
from rfauto_contract.core.enums import CheckStatus, ComparisonOp, VerdictTier
from rfauto_contract.core.models import (
    CheckResult,
    ContractReport,
    ContractSpec,
    NetworkData,
)
from rfauto_contract.core.ports import infer_port_alignment, permute_network
from rfauto_contract.core.renorm import needs_renormalization, renormalize_network
from rfauto_contract.io.contract_loader import (
    LoadedContract,
    compute_contract_sha256,
    load_contract,
    resolve_glob_paths,
)
from rfauto_contract.io.touchstone import TouchstoneLoadError, load_touchstone


def _compute_credibility_states(
    spec: ContractSpec,
    results: list[CheckResult],
    *,
    has_hard: bool,
    has_fail: bool,
    forensics_clean: bool,
    bounds_only: bool = False,
    nominal_present: bool = True,
) -> dict[str, Any]:
    """Compute §65.1 seven-state credibility dictionary (missing evidence != zero violation)."""
    execution_success = not any(r.status == CheckStatus.ERROR for r in results)
    numerically_converged: bool | None = None
    blocking_reasons: list[str] = []

    evidence_complete = True
    if bounds_only:
        if spec.specs:
            evidence_complete = False
            blocking_reasons.append("bounds_only_preflight")
    else:
        if spec.specs and not nominal_present:
            evidence_complete = False
            blocking_reasons.append("missing_nominal_artifact")
        for r in results:
            if r.category == "spec" and r.status == CheckStatus.OUT_OF_SCOPE:
                evidence_complete = False
                ev_code = str((r.details or {}).get("evidence_missing") or "out_of_scope")
                blocking_reasons.append(f"spec:{r.rule_id}:{ev_code}")
            elif (
                r.category == "spec"
                and r.status == CheckStatus.FAIL
                and r.details.get("evidence_missing")
            ):
                evidence_complete = False
                blocking_reasons.append(f"spec:{r.rule_id}:{r.details['evidence_missing']}")
            elif r.rule_id == "checks.forensics.passivity" and r.details.get(
                "partial_necessary_condition_only"
            ):
                evidence_complete = False
                blocking_reasons.append("partial_measured_mask:passivity_necessary_only")
            elif r.details.get("measured_mask_ignored"):
                evidence_complete = False
                if "measured_mask_ignored" not in blocking_reasons:
                    blocking_reasons.append("measured_mask_ignored")
            elif r.rule_id == "checks.pdn.signoff" and r.details.get("singular_pole_detected"):
                blocking_reasons.append("pdn:singular_anti_resonance_pole")

    if bounds_only:
        physics_verified = False
        if has_hard:
            blocking_reasons.append("hard_violation_in_bounds")
    elif not nominal_present:
        physics_verified = False
        blocking_reasons.append("missing_nominal_physics_unverified")
    else:
        passivity_oos = any(
            r.rule_id == "checks.forensics.passivity"
            and r.status == CheckStatus.OUT_OF_SCOPE
            and spec.device.passive
            for r in results
        )
        passivity_partial = any(
            r.rule_id == "checks.forensics.passivity"
            and r.details.get("full_passivity_proven") is False
            and spec.device.passive
            for r in results
        )
        physics_verified = bool(
            forensics_clean and not has_hard and not passivity_oos and not passivity_partial
        )
        if not forensics_clean:
            blocking_reasons.append("forensics_not_clean")
        if has_hard:
            blocking_reasons.append("hard_violation")
        if passivity_oos:
            blocking_reasons.append("passivity_out_of_scope")
        if passivity_partial:
            blocking_reasons.append("partial_passivity_not_proven")

    spec_results = [r for r in results if r.category == "spec"]
    if spec.specs:
        spec_satisfied = bool(
            evidence_complete
            and spec_results
            and all(r.status == CheckStatus.PASS for r in spec_results)
        )
    else:
        spec_satisfied = bool(evidence_complete and not has_fail and not has_hard)
    if (
        not spec_satisfied
        and spec.specs
        and not any("spec:" in b for b in blocking_reasons)
        and any(r.status == CheckStatus.FAIL for r in spec_results)
    ):
        blocking_reasons.append("spec_failed")

    eligible_for_ranking = bool(
        execution_success
        and evidence_complete
        and (numerically_converged is not False)
        and physics_verified
    )
    signoff_eligible = bool(
        eligible_for_ranking
        and spec_satisfied
        and not has_fail
        and not has_hard
    )
    return {
        "schema_version": "1.0",
        "execution_success": execution_success,
        "numerically_converged": numerically_converged,
        "evidence_complete": evidence_complete,
        "physics_verified": physics_verified,
        "spec_satisfied": spec_satisfied,
        "eligible_for_ranking": eligible_for_ranking,
        "signoff_eligible": signoff_eligible,
        "blocking_reasons": blocking_reasons,
    }


def _apply_error_bar_verdict(
    report: ContractReport, eb_eval: Mapping[str, Any]
) -> ContractReport:
    """Apply zero-trust error-bar certification verdict escalation without clobbering."""
    from rfauto_contract.checks.error_bar_cert import CERT_FAIL, CERT_PASS

    cred = dict(report.metadata.get("credibility_states") or {})
    eb_status = str(eb_eval["overall_status"])
    cred["error_bar_status"] = eb_status
    num_conv = eb_eval.get("numerically_converged")
    reasons = list(cred.get("blocking_reasons") or [])
    changed = False
    new_ec = int(report.exit_code)
    new_overall = report.overall_status

    if isinstance(num_conv, bool):
        cred["numerically_converged"] = num_conv
        if not num_conv:
            cred["eligible_for_ranking"] = False
            cred["signoff_eligible"] = False
            if "numerically_not_converged" not in reasons:
                reasons.append("numerically_not_converged")
            new_ec = max(new_ec, 1)
            if new_overall in (CheckStatus.PASS, CheckStatus.WARN):
                new_overall = CheckStatus.OUT_OF_SCOPE
            changed = True

    if eb_status != CERT_PASS:
        cred["signoff_eligible"] = False
        tag = f"error_bar:{eb_status.lower()}"
        if tag not in reasons:
            reasons.append(tag)
        new_ec = max(new_ec, 1)
        if eb_status == CERT_FAIL and new_ec < 2:
            new_overall = CheckStatus.FAIL
        elif new_overall in (CheckStatus.PASS, CheckStatus.WARN):
            new_overall = CheckStatus.OUT_OF_SCOPE
        changed = True

    cred["blocking_reasons"] = reasons
    if changed:
        return report.model_copy(
            update={
                "overall_status": new_overall,
                "exit_code": new_ec,
                "metadata": {**report.metadata, "credibility_states": cred},
            }
        )
    report.metadata["credibility_states"] = cred
    return report


def _summarize_report(
    spec: ContractSpec,
    results: list[CheckResult],
    *,
    contract_sha256: str | None = None,
    bounds_only: bool = False,
    nominal_present: bool = True,
) -> ContractReport:
    from rfauto_contract.benchmark.scoring import compute_rlvr_reward

    has_hard = any(
        r.tier == VerdictTier.HARD_VIOLATION and r.status == CheckStatus.FAIL
        for r in results
    )
    has_fail = any(r.status in (CheckStatus.FAIL, CheckStatus.ERROR) for r in results)
    has_warn = any(r.status == CheckStatus.WARN for r in results)
    spec_oos = (not bounds_only) and any(
        r.category == "spec" and r.status == CheckStatus.OUT_OF_SCOPE for r in results
    )
    missing_nom_for_specs = (not bounds_only) and bool(spec.specs) and (not nominal_present)

    forensics_clean = all(
        r.status != CheckStatus.FAIL
        for r in results
        if r.category == "forensics"
    )
    cred_states = _compute_credibility_states(
        spec,
        results,
        has_hard=has_hard,
        has_fail=has_fail,
        forensics_clean=forensics_clean,
        bounds_only=bounds_only,
        nominal_present=nominal_present,
    )
    incomplete_evidence = (not bounds_only) and (
        spec_oos
        or missing_nom_for_specs
        or (not cred_states["evidence_complete"])
        or (not cred_states["physics_verified"])
    )

    has_config_error = any(
        r.status == CheckStatus.ERROR
        and (r.details.get("unknown_keys") or r.details.get("unknown_rule_key"))
        for r in results
    )
    all_bounds_oos = (
        bounds_only
        and bool(results)
        and all(r.status == CheckStatus.OUT_OF_SCOPE for r in results)
    )
    if has_config_error:
        overall = CheckStatus.ERROR
        exit_code = 3
    elif has_hard:
        overall = CheckStatus.FAIL
        exit_code = 2
    elif has_fail:
        overall = CheckStatus.FAIL
        exit_code = 1
    elif incomplete_evidence or all_bounds_oos:
        # Unified with diagnose_network: incomplete required evidence -> OUT_OF_SCOPE, exit 1.
        overall = CheckStatus.OUT_OF_SCOPE
        exit_code = 1
    elif has_warn:
        overall = CheckStatus.WARN
        exit_code = 0
    else:
        overall = CheckStatus.PASS
        exit_code = 0

    spec_margins = [r.margin for r in results if r.category == "spec" and r.margin is not None]
    worst_spec_margin = min(spec_margins) if spec_margins else None

    corner_res = [
        r for r in results if r.rule_id == "checks.corners.yield" and r.measured is not None
    ]
    corner_yield = corner_res[0].measured if corner_res else None

    draft = ContractReport(
        schema_version=spec.schema_version,
        contract_name=spec.name,
        contract_sha256=contract_sha256,
        task_id=spec.benchmark.task_id if spec.benchmark is not None else None,
        overall_status=overall,
        exit_code=exit_code,
        has_hard_violation=has_hard,
        worst_spec_margin=worst_spec_margin,
        corner_yield=corner_yield,
        forensics_clean=forensics_clean,
        results=results,
        metadata={"credibility_states": cred_states},
    )
    reward = compute_rlvr_reward(draft)
    return draft.model_copy(update={"rlvr_reward": reward})


def _eval_op_mask(
    vals: np.ndarray, op: ComparisonOp, limit: float
) -> np.ndarray:
    finite = np.isfinite(vals)
    if op == ComparisonOp.LE:
        return np.asarray(finite & (vals <= limit + 1e-12), dtype=bool)
    if op == ComparisonOp.LT:
        return np.asarray(finite & (vals < limit), dtype=bool)
    if op == ComparisonOp.GE:
        return np.asarray(finite & (vals >= limit - 1e-12), dtype=bool)
    return np.asarray(finite & (vals > limit), dtype=bool)


def _compute_pass_fail_matrix(
    base: NetworkData,
    candidate: NetworkData,
    spec: ContractSpec,
) -> dict[str, Any]:
    """Compute a symmetric 4-cell per-frequency pass/fail disagreement matrix."""
    empty: dict[str, Any] = {
        "evaluated_points": 0,
        "both_pass": 0,
        "both_fail": 0,
        "only_base_pass": 0,
        "only_candidate_pass": 0,
        "both_pass_frac": 0.0,
        "both_fail_frac": 0.0,
        "only_base_pass_frac": 0.0,
        "only_candidate_pass_frac": 0.0,
        "disagreement_bands_ghz": [],
        "worst_port_pair": None,
        "worst_disagreement_freq_hz": None,
    }
    if (
        not spec.specs
        or base.n_ports != candidate.n_ports
        or not base.is_finite
        or not candidate.is_finite
        or not base.is_freq_strictly_ascending
        or not candidate.is_freq_strictly_ascending
    ):
        return empty

    try:
        b_ren = renormalize_network(base, z_ref=50.0)
        c_ren = renormalize_network(candidate, z_ref=50.0)
    except ValueError:
        return empty

    f_lo = max(float(b_ren.freq_hz[0]), float(c_ren.freq_hz[0]))
    f_hi = min(float(b_ren.freq_hz[-1]), float(c_ren.freq_hz[-1]))
    if f_lo > f_hi:
        return empty
    if f_lo == f_hi:
        grid = np.array([f_lo], dtype=np.float64)
    else:
        grid, _, _ = _build_symmetric_overlap_grid(b_ren.freq_hz, c_ren.freq_hz, f_lo, f_hi)

    n_p = b_ren.n_ports
    n_g = int(grid.size)
    sb = np.empty((n_g, n_p, n_p), dtype=np.complex128)
    sc = np.empty((n_g, n_p, n_p), dtype=np.complex128)
    for i in range(n_p):
        for j in range(n_p):
            sb[:, i, j] = _resample_mag_phase(b_ren.freq_hz, b_ren.s[:, i, j], grid)
            sc[:, i, j] = _resample_mag_phase(c_ren.freq_hz, c_ren.s[:, i, j], grid)

    z0_u = np.full(n_p, 50.0 + 0j, dtype=np.complex128)
    b_grid = NetworkData(
        freq_hz=grid, s=sb, z0=z0_u, name=b_ren.name, port_names=b_ren.port_names
    )
    c_grid = NetworkData(
        freq_hz=grid, s=sc, z0=z0_u, name=c_ren.name, port_names=c_ren.port_names
    )

    mreg = create_default_metric_registry()
    covered = np.zeros(n_g, dtype=bool)
    base_all_pass = np.ones(n_g, dtype=bool)
    cand_all_pass = np.ones(n_g, dtype=bool)
    worst_diff = -1.0
    worst_pair: str | None = None
    worst_freq: float | None = None

    for rule in spec.specs:
        r_lo, r_hi = rule.band_hz
        mask = (grid >= r_lo) & (grid <= r_hi)
        if not bool(np.any(mask)):
            continue
        try:
            vals_b, limit_v, _ = mreg.evaluate(
                b_grid, rule, mask, differential_pairs=spec.device.differential_pairs
            )
            vals_c, _, _ = mreg.evaluate(
                c_grid, rule, mask, differential_pairs=spec.device.differential_pairs
            )
        except ValueError:
            continue
        if vals_b.shape != vals_c.shape or vals_b.size != int(np.sum(mask)):
            continue
        pass_b = _eval_op_mask(vals_b, rule.op, limit_v)
        pass_c = _eval_op_mask(vals_c, rule.op, limit_v)
        g_idx = np.flatnonzero(mask)
        covered[g_idx] = True
        base_all_pass[g_idx] &= pass_b
        cand_all_pass[g_idx] &= pass_c
        disagree_local = pass_b != pass_c
        if bool(np.any(disagree_local)):
            label = (
                f"S{rule.port_out}{rule.port_in}"
                if (rule.port_out is not None and rule.port_in is not None)
                else rule.metric
            )
            d_indices = np.flatnonzero(disagree_local)
            for li in d_indices:
                vb = float(vals_b[li])
                vc = float(vals_c[li])
                mag_d = abs(vc - vb) if (math.isfinite(vb) and math.isfinite(vc)) else math.inf
                if mag_d > worst_diff:
                    worst_diff = mag_d
                    worst_pair = label
                    worst_freq = float(grid[g_idx[li]])

    n_eval = int(np.sum(covered))
    if n_eval == 0:
        return empty

    both_pass = int(np.sum(covered & base_all_pass & cand_all_pass))
    both_fail = int(np.sum(covered & ~base_all_pass & ~cand_all_pass))
    only_base = int(np.sum(covered & base_all_pass & ~cand_all_pass))
    only_cand = int(np.sum(covered & ~base_all_pass & cand_all_pass))
    disagree_mask = covered & (base_all_pass != cand_all_pass)

    bands: list[dict[str, Any]] = []
    start_i: int | None = None
    for k in range(n_g):
        if disagree_mask[k]:
            if start_i is None:
                start_i = k
        elif start_i is not None:
            bands.append(
                {
                    "f_start_ghz": round(float(grid[start_i]) / 1e9, 6),
                    "f_end_ghz": round(float(grid[k - 1]) / 1e9, 6),
                    "points": int(k - start_i),
                }
            )
            start_i = None
    if start_i is not None:
        bands.append(
            {
                "f_start_ghz": round(float(grid[start_i]) / 1e9, 6),
                "f_end_ghz": round(float(grid[n_g - 1]) / 1e9, 6),
                "points": int(n_g - start_i),
            }
        )

    return {
        "evaluated_points": n_eval,
        "both_pass": both_pass,
        "both_fail": both_fail,
        "only_base_pass": only_base,
        "only_candidate_pass": only_cand,
        "both_pass_frac": round(both_pass / n_eval, 6),
        "both_fail_frac": round(both_fail / n_eval, 6),
        "only_base_pass_frac": round(only_base / n_eval, 6),
        "only_candidate_pass_frac": round(only_cand / n_eval, 6),
        "disagreement_bands_ghz": bands,
        "worst_port_pair": worst_pair,
        "worst_disagreement_freq_hz": worst_freq,
    }


def diff_networks(
    base: NetworkData,
    candidate: NetworkData,
    spec: ContractSpec | None = None,
    *,
    max_mag_diff_db: float | None = None,
    max_complex_rel_err: float | None = None,
    symmetric: bool = False,
    fail_on_disagreement: bool = False,
    port_map: Sequence[int] | None = None,
    auto_align_ports: bool = False,
) -> dict[str, Any]:
    """Produce a structured semantic diff between two S-parameter networks.

    Default behavior preserves v1.4.x fields and exit semantics. Pass ``symmetric=True``
    or ``fail_on_disagreement=True`` for order-invariant bidirectional verdicts.
    """
    port_alignment_applied: dict[str, Any] | None = None
    cand_eff = candidate
    if port_map is not None:
        explicit_map = [int(p) for p in port_map]
        cand_eff = permute_network(candidate, explicit_map)
        port_alignment_applied = {"mode": "explicit", "port_map": explicit_map}
    elif auto_align_ports:
        inferred = infer_port_alignment(base, candidate)
        if inferred is not None and inferred != list(range(1, base.n_ports + 1)):
            cand_eff = permute_network(candidate, inferred)
            port_alignment_applied = {
                "mode": "auto_by_port_names",
                "port_map": inferred,
            }

    arb_kw: dict[str, Any] = {}
    if max_mag_diff_db is not None:
        arb_kw["max_mag_diff_db"] = max_mag_diff_db
    if max_complex_rel_err is not None:
        arb_kw["max_complex_rel_err"] = max_complex_rel_err
    arb = arbitrate_solvers(base, cand_eff, **arb_kw)
    spec_deltas: list[dict[str, Any]] = []
    pass_fail_matrix: dict[str, Any] | None = None
    if spec is not None:
        for rule in spec.specs:
            r_base = evaluate_spec_rule(
                base, rule, differential_pairs=spec.device.differential_pairs
            )
            r_cand = evaluate_spec_rule(
                cand_eff, rule, differential_pairs=spec.device.differential_pairs
            )
            delta = (
                (r_cand.margin - r_base.margin)
                if (r_base.margin is not None and r_cand.margin is not None)
                else None
            )
            spec_deltas.append(
                {
                    "rule_id": rule.id,
                    "base_status": r_base.status.value,
                    "candidate_status": r_cand.status.value,
                    "base_margin": r_base.margin,
                    "candidate_margin": r_cand.margin,
                    "margin_delta": delta,
                    "units": r_cand.units or r_base.units,
                    "regressed": bool(delta is not None and delta < -1e-9),
                    "improved": bool(delta is not None and delta > 1e-9),
                }
            )
        pass_fail_matrix = _compute_pass_fail_matrix(base, cand_eff, spec)

    mean_mag_diff_db = arb.details.get("mean_mag_diff_db")
    max_db_val = arb.details.get("max_mag_diff_db")
    max_rel_val = arb.details.get("max_complex_rel_err")
    threshold_exceeded = bool(
        (
            max_mag_diff_db is not None
            and (
                (max_db_val is not None and float(max_db_val) > max_mag_diff_db)
                or (max_db_val is None and arb.status == CheckStatus.FAIL)
            )
        )
        or (
            max_complex_rel_err is not None
            and (
                (max_rel_val is not None and float(max_rel_val) > max_complex_rel_err)
                or (max_rel_val is None and arb.status == CheckStatus.FAIL)
            )
        )
    )
    has_contract = spec is not None
    contract_regressed = any(bool(d["regressed"]) for d in spec_deltas)
    diverged = bool(arb.status == CheckStatus.FAIL or threshold_exceeded)
    any_regression = bool(contract_regressed or threshold_exceeded)

    if pass_fail_matrix is not None:
        pf_disagree = bool(
            pass_fail_matrix["only_base_pass"] > 0
            or pass_fail_matrix["only_candidate_pass"] > 0
        )
        rule_disagree = any(d["base_status"] != d["candidate_status"] for d in spec_deltas)
        any_disagreement = bool(pf_disagree or rule_disagree or threshold_exceeded)
        any_improvement = bool(
            any(bool(d["improved"]) for d in spec_deltas)
            or pass_fail_matrix["only_candidate_pass"] > 0
        )
        if any_disagreement:
            bidirectional_status = "DISAGREE"
        elif pass_fail_matrix["both_fail"] > 0 or any(
            d["base_status"] == "FAIL" and d["candidate_status"] == "FAIL"
            for d in spec_deltas
        ):
            bidirectional_status = "AGREE_FAIL"
        elif arb.status == CheckStatus.OUT_OF_SCOPE and pass_fail_matrix["evaluated_points"] == 0:
            bidirectional_status = "OUT_OF_SCOPE"
        else:
            bidirectional_status = "AGREE_PASS"
    else:
        any_disagreement = bool(diverged)
        any_improvement = False
        if diverged:
            bidirectional_status = "DISAGREE"
        elif arb.status == CheckStatus.OUT_OF_SCOPE:
            bidirectional_status = "OUT_OF_SCOPE"
        else:
            bidirectional_status = "AGREE_PASS"

    if symmetric or fail_on_disagreement:
        diff_status = bidirectional_status
    elif any_regression:
        diff_status = "REGRESSED"
    elif arb.status == CheckStatus.OUT_OF_SCOPE:
        diff_status = "OUT_OF_SCOPE"
    elif diverged and not has_contract:
        diff_status = "DIVERGED_NO_CONTRACT"
    elif diverged:
        diff_status = "DIVERGED"
    elif not has_contract:
        diff_status = "ALIGNED_NO_CONTRACT"
    else:
        diff_status = "OK"

    out: dict[str, Any] = {
        "base": str(base.source_path) if base.source_path else base.name,
        "candidate": str(candidate.source_path) if candidate.source_path else candidate.name,
        "overlap_max_mag_diff_db": max_db_val,
        "overlap_mean_mag_diff_db": mean_mag_diff_db,
        "overlap_max_complex_abs_diff": arb.details.get("max_complex_abs_diff"),
        "overlap_complex_rel_err": max_rel_val,
        "overlap_grid_points": arb.details.get("overlap_grid_points"),
        "only_in_base_count": arb.details.get("only_in_base_count"),
        "only_in_candidate_count": arb.details.get("only_in_candidate_count"),
        "center_freq_shift_hz": arb.details.get("center_freq_shift_hz"),
        "center_freq_metric_channel": arb.details.get("center_freq_metric_channel"),
        "worst_mag_diff_pair": arb.details.get("worst_mag_diff_pair"),
        "per_pair_max_mag_diff_db": arb.details.get("per_pair_max_mag_diff_db"),
        "diagnostic_code": arb.details.get("diagnostic_code"),
        "arbitration_status": arb.status.value,
        "has_contract": has_contract,
        "diverged": diverged,
        "diff_status": diff_status,
        "bidirectional_status": bidirectional_status,
        "any_disagreement": any_disagreement,
        "any_improvement": any_improvement,
        "port_delays_ps": arb.details.get("port_delays_ps"),
        "suggested_deembed_delay_ps": arb.details.get("suggested_deembed_delay_ps"),
        "deembed_guidance": arb.details.get("deembed_guidance", ""),
        "z0_mismatch": arb.details.get("z0_mismatch", False),
        "port_permutation_suspected": bool(arb.details.get("port_permutation_suspected", False)),
        "suggested_port_map": arb.details.get("suggested_port_map"),
        "port_alignment_applied": port_alignment_applied,
        "spec_deltas": spec_deltas,
        "any_regression": any_regression,
    }
    if pass_fail_matrix is not None:
        out["pass_fail_matrix"] = pass_fail_matrix
    return out


class ContractRunner:
    """Deterministic orchestrator consuming ContractSpec + static artifacts (zero solver/LLM)."""

    def __init__(
        self,
        *,
        bound_registry: BoundRegistry | None = None,
        check_registry: CheckRegistry | None = None,
    ) -> None:
        self.bound_registry = bound_registry or create_default_bound_registry()
        self.check_registry = check_registry or create_default_check_registry()

    def run_in_memory(
        self,
        spec: ContractSpec,
        *,
        base_dir: Path | None = None,
        nominal: NetworkData | None = None,
        secondary: NetworkData | None = None,
        corners: list[NetworkData] | None = None,
        bounds_only: bool = False,
        contract_sha256: str | None = None,
        measured_mask: np.ndarray | None = None,
        accuracy_cert: Mapping[str, Any] | str | Path | None = None,
    ) -> ContractReport:
        """Run contract verification on already-loaded NetworkData objects."""
        anchor = (base_dir if base_dir is not None else Path.cwd()).resolve()
        results: list[CheckResult] = self.bound_registry.evaluate_all(spec, anchor)
        nom_present = nominal is not None
        if not bounds_only:
            for check in self.check_registry.list_rules():
                if isinstance(check, (ForensicsCheck, MaskAssertionsCheck)):
                    results.extend(
                        check.evaluate(
                            spec,
                            nominal,
                            secondary=secondary,
                            corners=corners,
                            measured_mask=measured_mask,
                        )
                    )
                else:
                    results.extend(
                        check.evaluate(spec, nominal, secondary=secondary, corners=corners)
                    )
        report = _summarize_report(
            spec,
            results,
            contract_sha256=contract_sha256,
            bounds_only=bounds_only,
            nominal_present=nom_present,
        )
        if spec.uncertainty is not None and not bounds_only:
            u_raw = spec.uncertainty
            if any(k in u_raw for k in ("u_mag", "u_phase_deg", "cov_ri")) and nominal is not None:
                from rfauto_contract.checks.uncertainty import propagate_sparam_uncertainty_margin

                # C5 (RF-006): Propagate GUM uncertainty on the SAME renormalized network
                # (z_ref_ohm = 50 Ohm) used by MaskAssertionsCheck.
                is_partial_mask = False
                if measured_mask is not None:
                    m_arr = np.asarray(measured_mask, dtype=bool)
                    if m_arr.shape == (nominal.n_ports, nominal.n_ports):
                        is_partial_mask = not bool(np.all(m_arr))
                eff_gum_net = nominal
                gum_renorm_applied = False
                if (
                    not is_partial_mask
                    and nominal.is_finite
                    and needs_renormalization(nominal.z0_matrix(), 50.0)
                ):
                    try:
                        eff_gum_net = renormalize_network(nominal, z_ref=50.0)
                        gum_renorm_applied = True
                    except (ValueError, np.linalg.LinAlgError):
                        eff_gum_net = nominal

                spec_res_u = [
                    r
                    for r in results
                    if r.category == "spec"
                    and r.measured is not None
                    and r.worst_freq_hz is not None
                ]
                for sr_item in spec_res_u:
                    sr_cfg = next((s for s in spec.specs if s.id == sr_item.rule_id), None)
                    if (
                        sr_cfg is None
                        or sr_cfg.port_out is None
                        or sr_cfg.port_in is None
                        or sr_cfg.metric not in ("s_db", "s_mag", "s_phase_deg")
                    ):
                        continue
                    f_idx = int(
                        np.argmin(np.abs(eff_gum_net.freq_hz - float(sr_item.worst_freq_hz or 0.0)))
                    )
                    s_val = complex(eff_gum_net.s[f_idx, sr_cfg.port_out - 1, sr_cfg.port_in - 1])
                    gum_out = propagate_sparam_uncertainty_margin(
                        s_val,
                        float(sr_item.limit or 0.0),
                        op=sr_cfg.op.value,
                        metric=sr_cfg.metric,  # type: ignore[arg-type]
                        u_mag=u_raw.get("u_mag"),
                        u_phase_deg=u_raw.get("u_phase_deg"),
                        cov_ri=u_raw.get("cov_ri"),
                        confidence_level=float(u_raw.get("confidence_level", 0.95)),
                        coverage_factor=u_raw.get("coverage_factor"),
                    )
                    cls_name = str(gum_out["classification"])
                    u_status = (
                        CheckStatus.PASS
                        if cls_name == "PASS"
                        else (CheckStatus.FAIL if cls_name == "FAIL" else CheckStatus.WARN)
                    )
                    results.append(
                        CheckResult(
                            rule_id=f"checks.uncertainty.sparam.{sr_item.rule_id}",
                            category="uncertainty",
                            tier=VerdictTier.CONDITIONAL_BOUND,
                            status=u_status,
                            measured=float(gum_out["measured"]),
                            limit=float(gum_out["limit"]),
                            margin=float(gum_out["margin"]),
                            units=str(gum_out["units"]),
                            worst_freq_hz=float(eff_gum_net.freq_hz[f_idx]),
                            provenance="GUM JCGM 100:2008 VNA S-parameter propagation",
                            message=(
                                f"VNA GUM [{cls_name}]: {sr_item.rule_id} "
                                f"y={gum_out['measured']:.4g} ± {gum_out['u_expanded']:.4g} "
                                f"{gum_out['units']} (margin={gum_out['margin']:+.4g})."
                            ),
                            details={
                                **gum_out,
                                "gum_classification": cls_name,
                                "renorm_applied": gum_renorm_applied,
                                "renorm_z_ref_ohm": 50.0,
                            },
                        )
                    )
                report = _summarize_report(
                    spec,
                    results,
                    contract_sha256=contract_sha256,
                    bounds_only=bounds_only,
                    nominal_present=nom_present,
                )
            else:
                from rfauto_contract.checks.uncertainty import (
                    UncertaintyBudget,
                    evaluate_guard_band,
                )

                try:
                    u_budget = UncertaintyBudget.model_validate(u_raw)
                except Exception as exc:
                    results.append(
                        CheckResult(
                            rule_id="checks.uncertainty.budget",
                            category="uncertainty",
                            tier=VerdictTier.SPEC_ASSERTION,
                            status=CheckStatus.ERROR,
                            message=f"Invalid uncertainty budget: {exc}",
                        )
                    )
                    report = _summarize_report(
                        spec,
                        results,
                        contract_sha256=contract_sha256,
                        bounds_only=bounds_only,
                        nominal_present=nom_present,
                    )
                else:
                    spec_res = [
                        r for r in results if r.category == "spec" and r.measured is not None
                    ]
                    if spec_res:
                        worst_r = min(
                            spec_res,
                            key=lambda r: r.margin if r.margin is not None else float("inf"),
                        )
                        rule_op = next(
                            (sr.op.value for sr in spec.specs if sr.id == worst_r.rule_id), "<="
                        )
                        results.append(
                            evaluate_guard_band(
                                float(worst_r.measured or 0.0),
                                float(worst_r.limit or 0.0),
                                op=rule_op,
                                uncertainty=u_budget,
                                rule_id=f"checks.uncertainty.guard_band.{worst_r.rule_id}",
                                units=worst_r.units,
                            )
                        )
                        report = _summarize_report(
                            spec,
                            results,
                            contract_sha256=contract_sha256,
                            bounds_only=bounds_only,
                            nominal_present=nom_present,
                        )
        if spec.si_pi is not None and not bounds_only and nominal is not None:
            from rfauto_contract.checks.si_pi_channel import (
                SiPiChannelSpec,
                evaluate_si_pi_channel,
            )

            try:
                si_spec = SiPiChannelSpec.model_validate(spec.si_pi)
            except Exception as exc:
                results.append(
                    CheckResult(
                        rule_id="checks.si_pi.channel",
                        category="si_pi",
                        tier=VerdictTier.SPEC_ASSERTION,
                        status=CheckStatus.ERROR,
                        message=f"Invalid si_pi channel spec: {exc}",
                    )
                )
            else:
                results.append(evaluate_si_pi_channel(nominal, si_spec))
            report = _summarize_report(
                spec,
                results,
                contract_sha256=contract_sha256,
                bounds_only=bounds_only,
                nominal_present=nom_present,
            )
        if spec.pdn is not None and not bounds_only and nominal is not None:
            from rfauto_contract.checks.pdn_signoff import (
                PdnSignoffSpec,
                evaluate_pdn_signoff,
            )

            try:
                pdn_spec = PdnSignoffSpec.model_validate(spec.pdn)
            except Exception as exc:
                results.append(
                    CheckResult(
                        rule_id="checks.pdn.signoff",
                        category="pdn",
                        tier=VerdictTier.SPEC_ASSERTION,
                        status=CheckStatus.ERROR,
                        message=f"Invalid pdn signoff spec: {exc}",
                    )
                )
            else:
                results.append(evaluate_pdn_signoff(nominal, pdn_spec))
            report = _summarize_report(
                spec,
                results,
                contract_sha256=contract_sha256,
                bounds_only=bounds_only,
                nominal_present=nom_present,
            )
        from rfauto_contract.services.root_cause import summarize_root_causes

        report.metadata["root_causes"] = summarize_root_causes(report)
        if any(
            r.category in ("bound", "bounds") and r.status == CheckStatus.FAIL
            for r in report.results
        ):
            from rfauto_contract.services.feasibility import compute_report_muc_relaxations

            report.metadata["minimal_relaxations"] = compute_report_muc_relaxations(
                report.results
            )
        if accuracy_cert is not None:
            from rfauto_contract.checks.error_bar_cert import (
                evaluate_error_bar_certification,
                load_error_bars_cert_doc,
            )

            eb_doc = load_error_bars_cert_doc(accuracy_cert)
            eb_eval = evaluate_error_bar_certification(
                spec, nominal, report, eb_doc, measured_mask=measured_mask
            )
            report.metadata["accuracy_certificate"] = eb_doc
            report.metadata["error_bar_certification"] = eb_eval
            report = _apply_error_bar_verdict(report, eb_eval)
        return report

    def run_loaded(
        self,
        loaded: LoadedContract,
        *,
        bounds_only: bool = False,
        artifact_overrides: Mapping[str, str | Path | list[str | Path]] | None = None,
        accuracy_cert: Mapping[str, Any] | str | Path | None = None,
    ) -> ContractReport:
        """Load referenced artifacts relative to loaded.base_dir and execute all checks."""
        sha = (
            compute_contract_sha256(loaded.source_path)
            if loaded.source_path.exists() and loaded.source_path.is_file()
            else None
        )
        if bounds_only:
            return self.run_in_memory(
                loaded.spec,
                base_dir=loaded.base_dir,
                bounds_only=True,
                contract_sha256=sha,
            )

        overrides = artifact_overrides or {}

        def _load_opt(
            key: str, default_path: Path | None
        ) -> tuple[NetworkData | None, CheckResult | None]:
            raw = overrides.get(key)
            target: Path | None
            if raw is not None and not isinstance(raw, list):
                target = Path(raw).resolve()
            else:
                target = default_path
            if target is None:
                return None, None
            try:
                return load_touchstone(target), None
            except TouchstoneLoadError as exc:
                return None, CheckResult(
                    rule_id=f"io.artifact.{key}",
                    category="io",
                    tier=VerdictTier.HARD_VIOLATION,
                    status=CheckStatus.ERROR,
                    message=str(exc),
                )

        load_errors: list[CheckResult] = []
        nominal, err_nom = _load_opt("nominal", loaded.resolve_nominal_path())
        if err_nom is not None:
            load_errors.append(err_nom)

        secondary, err_sec = _load_opt("secondary_solver", loaded.resolve_secondary_path())
        if err_sec is not None:
            load_errors.append(err_sec)

        corner_nets: list[NetworkData] = []
        raw_corners = overrides.get("corners")
        if isinstance(raw_corners, list):
            corner_paths = resolve_glob_paths([str(p) for p in raw_corners], loaded.base_dir)
        else:
            corner_paths = loaded.resolve_corner_paths()

        for c_path in corner_paths:
            try:
                corner_nets.append(load_touchstone(c_path))
            except TouchstoneLoadError as exc:
                load_errors.append(
                    CheckResult(
                        rule_id=f"io.artifact.corner.{c_path.name}",
                        category="io",
                        tier=VerdictTier.SPEC_ASSERTION,
                        status=CheckStatus.ERROR,
                        message=str(exc),
                    )
                )

        report = self.run_in_memory(
            loaded.spec,
            base_dir=loaded.base_dir,
            nominal=nominal,
            secondary=secondary,
            corners=corner_nets or None,
            bounds_only=False,
            contract_sha256=sha,
            accuracy_cert=accuracy_cert,
        )
        if load_errors:
            return _summarize_report(
                loaded.spec, [*report.results, *load_errors], contract_sha256=sha
            )
        return report

    def run_file(
        self,
        contract_path: str | Path,
        *,
        bounds_only: bool = False,
        artifact_overrides: Mapping[str, str | Path | list[str | Path]] | None = None,
        accuracy_cert: Mapping[str, Any] | str | Path | None = None,
    ) -> ContractReport:
        """Load a YAML contract file and execute full or bounds-only verification."""
        loaded = load_contract(contract_path)
        return self.run_loaded(
            loaded,
            bounds_only=bounds_only,
            artifact_overrides=artifact_overrides,
            accuracy_cert=accuracy_cert,
        )

    def run_rfpack(
        self,
        rfpack_path: str | Path,
        *,
        contract: ContractSpec | str | Path | None = None,
        base_dir: Path | None = None,
        artifact_origin: str = "em_simulation",
        measured_mask: np.ndarray | None = None,
    ) -> ContractReport:
        """Verify a neutral ``.rfpack.zip`` bundle (SHA-256 + forensics + optional contract)."""
        from rfauto_contract.io.rfpack import load_rfpack
        from rfauto_contract.services.diagnosis import diagnose_network

        src = Path(rfpack_path).resolve()
        loaded = load_rfpack(src)
        payloads: dict[str, Any] = loaded["payloads"]
        suffix = Path(loaded["touchstone_name"]).suffix or ".s2p"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
            tf.write(loaded["touchstone_bytes"])
            tmp_ts = Path(tf.name)
        try:
            nominal = load_touchstone(tmp_ts)
        finally:
            tmp_ts.unlink(missing_ok=True)

        from rfauto_contract.checks.error_bar_cert import ERROR_BAR_SCHEMA_VERSION

        emb_cert_raw = payloads.get("accuracy_certificate")
        auto_eb_cert: dict[str, Any] | None = (
            emb_cert_raw
            if isinstance(emb_cert_raw, dict)
            and (
                "error_bars" in emb_cert_raw
                or emb_cert_raw.get("schema_version") == ERROR_BAR_SCHEMA_VERSION
            )
            else None
        )
        if contract is None:
            report = diagnose_network(
                nominal,
                origin=artifact_origin,
                name=loaded["touchstone_name"],
                measured_mask=measured_mask,
            )
        elif isinstance(contract, ContractSpec):
            report = self.run_in_memory(
                contract,
                base_dir=base_dir or src.parent,
                nominal=nominal,
                measured_mask=measured_mask,
                accuracy_cert=auto_eb_cert,
            )
        else:
            loaded_contract = load_contract(contract)
            sha = (
                compute_contract_sha256(loaded_contract.source_path)
                if loaded_contract.source_path.is_file()
                else None
            )
            report = self.run_in_memory(
                loaded_contract.spec,
                base_dir=base_dir or loaded_contract.base_dir,
                nominal=nominal,
                contract_sha256=sha,
                measured_mask=measured_mask,
                accuracy_cert=auto_eb_cert,
            )

        report.metadata["rfpack_verified"] = True
        report.metadata["rfpack_path"] = str(src)
        report.metadata["touchstone_name"] = loaded["touchstone_name"]
        report.metadata["touchstone_sha256"] = loaded["touchstone_sha256"]
        report.metadata["rfpack_payload_keys"] = sorted(payloads.keys())
        if isinstance(payloads.get("accuracy_certificate"), dict):
            report.metadata["accuracy_certificate"] = payloads["accuracy_certificate"]
        kb_raw = payloads.get("kb_provenance")
        if isinstance(kb_raw, dict) and isinstance(kb_raw.get("notes"), list):
            report.metadata["kb_notes"] = kb_raw["notes"]
        extra_keys = {
            k: v
            for k, v in payloads.items()
            if k not in ("contract_report", "accuracy_certificate", "kb_provenance")
        }
        if extra_keys:
            report.metadata["rfpack_payloads"] = extra_keys

        # Validate embedded v2 payloads deterministically (read-only).
        payload_checks: list[CheckResult] = []
        is_passive = True
        if isinstance(contract, ContractSpec):
            is_passive = bool(contract.device.passive)
        elif contract is not None:
            try:
                is_passive = bool(load_contract(contract).spec.device.passive)
            except Exception:
                is_passive = True

        mq = payloads.get("mesh_quality")
        if isinstance(mq, dict) and not mq:
            payload_checks.append(
                CheckResult(
                    rule_id="rfpack.mesh_quality",
                    category="rfpack",
                    tier=VerdictTier.SPEC_ASSERTION,
                    status=CheckStatus.OUT_OF_SCOPE,
                    message="mesh_quality payload is empty; no fields available to verify.",
                    details=mq,
                )
            )
        elif isinstance(mq, dict):
            n_inv = int(mq.get("n_inverted") or 0)
            n_hang = int(mq.get("n_hanging_nodes") or 0)
            min_q = mq.get("min_quality")
            if n_inv > 0:
                payload_checks.append(
                    CheckResult(
                        rule_id="rfpack.mesh_quality",
                        category="rfpack",
                        tier=VerdictTier.HARD_VIOLATION,
                        status=CheckStatus.FAIL,
                        measured=float(n_inv),
                        limit=0.0,
                        margin=float(-n_inv),
                        units="elements",
                        message=f"HARD_VIOLATION: mesh_quality reports {n_inv} inverted elements.",
                        remediation_hint="Repair mesh inversion before trusting EM S-parameters.",
                        details=mq,
                    )
                )
            elif n_hang > 0 or (min_q is not None and float(min_q) < 1e-4):
                payload_checks.append(
                    CheckResult(
                        rule_id="rfpack.mesh_quality",
                        category="rfpack",
                        tier=VerdictTier.MODEL_BENCHMARK,
                        status=CheckStatus.WARN,
                        measured=float(n_hang),
                        limit=0.0,
                        message=(
                            f"mesh_quality warning: hanging_nodes={n_hang}, min_quality={min_q}."
                        ),
                        details=mq,
                    )
                )
            else:
                payload_checks.append(
                    CheckResult(
                        rule_id="rfpack.mesh_quality",
                        category="rfpack",
                        tier=VerdictTier.SPEC_ASSERTION,
                        status=CheckStatus.PASS,
                        measured=0.0,
                        limit=0.0,
                        message="mesh_quality OK (0 inverted elements).",
                        details=mq,
                    )
                )

        ff = payloads.get("farfield")
        if isinstance(ff, dict) and not ff:
            payload_checks.append(
                CheckResult(
                    rule_id="rfpack.farfield",
                    category="rfpack",
                    tier=VerdictTier.SPEC_ASSERTION,
                    status=CheckStatus.OUT_OF_SCOPE,
                    message="farfield payload is empty; no fields available to verify.",
                    details=ff,
                )
            )
        elif isinstance(ff, dict):
            eta = ff.get("radiation_efficiency")
            eta_tot = ff.get("total_efficiency")
            psr = ff.get("poynting_sphere_ratio")
            ff_issues: list[str] = []
            if is_passive and eta is not None and float(eta) > 1.0 + 1e-3:
                ff_issues.append(f"radiation_efficiency={float(eta):.4f} > 1.0")
            if is_passive and eta_tot is not None and float(eta_tot) > 1.0 + 1e-3:
                ff_issues.append(f"total_efficiency={float(eta_tot):.4f} > 1.0")
            if (
                eta is not None
                and eta_tot is not None
                and float(eta_tot) > float(eta) + 1e-3
            ):
                ff_issues.append(
                    f"total_efficiency={float(eta_tot):.4f} > "
                    f"radiation_efficiency={float(eta):.4f}"
                )
            for opt_k in ("front_to_back_db", "axial_ratio_db"):
                if ff.get(opt_k) is not None and not math.isfinite(float(ff[opt_k])):
                    ff_issues.append(f"non-finite {opt_k}")
            if ff_issues:
                payload_checks.append(
                    CheckResult(
                        rule_id="rfpack.farfield",
                        category="rfpack",
                        tier=VerdictTier.HARD_VIOLATION,
                        status=CheckStatus.FAIL,
                        measured=float(eta) if eta is not None else None,
                        limit=1.0,
                        margin=(1.0 - float(eta)) if eta is not None else None,
                        units="ratio",
                        message=(
                            "HARD_VIOLATION: farfield physical inconsistency: "
                            + "; ".join(ff_issues)
                            + "."
                        ),
                        remediation_hint="Audit radiation boundary and power normalization.",
                        details=ff,
                    )
                )
            elif psr is not None and abs(float(psr) - 1.0) > 0.25:
                payload_checks.append(
                    CheckResult(
                        rule_id="rfpack.farfield",
                        category="rfpack",
                        tier=VerdictTier.MODEL_BENCHMARK,
                        status=CheckStatus.WARN,
                        measured=float(psr),
                        limit=1.0,
                        message=f"farfield poynting_sphere_ratio={float(psr):.3f} deviates from 1.",
                        details=ff,
                    )
                )
            else:
                payload_checks.append(
                    CheckResult(
                        rule_id="rfpack.farfield",
                        category="rfpack",
                        tier=VerdictTier.SPEC_ASSERTION,
                        status=CheckStatus.PASS,
                        measured=float(eta) if eta is not None else None,
                        limit=1.0,
                        message="farfield payload passed physical consistency checks.",
                        details=ff,
                    )
                )

        td = payloads.get("thermal_drift")
        if isinstance(td, dict) and not td:
            payload_checks.append(
                CheckResult(
                    rule_id="rfpack.thermal_drift",
                    category="rfpack",
                    tier=VerdictTier.SPEC_ASSERTION,
                    status=CheckStatus.OUT_OF_SCOPE,
                    message="thermal_drift payload is empty; no fields available to verify.",
                    details=td,
                )
            )
        elif isinstance(td, dict):
            if td.get("converged") is False:
                payload_checks.append(
                    CheckResult(
                        rule_id="rfpack.thermal_drift",
                        category="rfpack",
                        tier=VerdictTier.SPEC_ASSERTION,
                        status=CheckStatus.FAIL,
                        message="thermal_drift payload reports converged=False.",
                        details=td,
                    )
                )
            else:
                payload_checks.append(
                    CheckResult(
                        rule_id="rfpack.thermal_drift",
                        category="rfpack",
                        tier=VerdictTier.SPEC_ASSERTION,
                        status=CheckStatus.PASS,
                        message="thermal_drift payload converged / recorded.",
                        details=td,
                    )
                )

        cp = payloads.get("calibration_profile")
        if isinstance(cp, dict):
            has_er = "er_nominal" in cp and cp.get("er_nominal") is not None
            has_td = "tan_delta_nominal" in cp and cp.get("tan_delta_nominal") is not None
            has_ver = "profile_version" in cp
            if has_er or has_td or has_ver:
                pver = str(cp.get("profile_version") or "").strip()
                bad_reasons: list[str] = []
                er_val: float | None = None
                td_val: float | None = None
                if has_er:
                    try:
                        er_val = float(cp["er_nominal"])
                        if not math.isfinite(er_val) or er_val <= 0.0:
                            bad_reasons.append(f"invalid er_nominal={cp['er_nominal']!r}")
                    except (TypeError, ValueError):
                        bad_reasons.append(f"non-numeric er_nominal={cp['er_nominal']!r}")
                if has_td:
                    try:
                        td_val = float(cp["tan_delta_nominal"])
                        if not math.isfinite(td_val) or td_val < 0.0:
                            bad_reasons.append(
                                f"invalid tan_delta_nominal={cp['tan_delta_nominal']!r}"
                            )
                    except (TypeError, ValueError):
                        bad_reasons.append(
                            f"non-numeric tan_delta_nominal={cp['tan_delta_nominal']!r}"
                        )
                if (has_er or has_td) and not pver:
                    bad_reasons.append("missing profile_version")
                if bad_reasons:
                    payload_checks.append(
                        CheckResult(
                            rule_id="rfpack.calibration_profile",
                            category="rfpack",
                            tier=VerdictTier.SPEC_ASSERTION,
                            status=CheckStatus.FAIL,
                            message=(
                                "calibration_profile invalid: " + "; ".join(bad_reasons) + "."
                            ),
                            details=cp,
                        )
                    )
                elif has_er and pver:
                    note_td = (
                        f", tan_delta={td_val}"
                        if has_td
                        else ", tan_delta_nominal not provided"
                    )
                    payload_checks.append(
                        CheckResult(
                            rule_id="rfpack.calibration_profile",
                            category="rfpack",
                            tier=VerdictTier.SPEC_ASSERTION,
                            status=CheckStatus.PASS,
                            message=(
                                f"calibration_profile v{pver} validated "
                                f"(er={er_val}{note_td})."
                            ),
                            details=cp,
                        )
                    )
                else:
                    payload_checks.append(
                        CheckResult(
                            rule_id="rfpack.calibration_profile",
                            category="rfpack",
                            tier=VerdictTier.SPEC_ASSERTION,
                            status=CheckStatus.OUT_OF_SCOPE,
                            message=(
                                "calibration_profile recorded partial metadata "
                                "(er_nominal or profile_version not provided)."
                            ),
                            details=cp,
                        )
                    )
            else:
                payload_checks.append(
                    CheckResult(
                        rule_id="rfpack.calibration_profile",
                        category="rfpack",
                        tier=VerdictTier.SPEC_ASSERTION,
                        status=CheckStatus.OUT_OF_SCOPE,
                        message=(
                            "calibration_profile recorded metadata only "
                            "(no physical calibration parameters provided)."
                        ),
                        details=cp,
                    )
                )

        # Extended .rfpack.zip thermodynamic, energy-balance, nonlinear & layout audits.
        pa = payloads.get("poynting_audit")
        if isinstance(pa, dict) and not pa:
            payload_checks.append(
                CheckResult(
                    rule_id="rfpack.poynting_audit",
                    category="rfpack",
                    tier=VerdictTier.SPEC_ASSERTION,
                    status=CheckStatus.OUT_OF_SCOPE,
                    message="poynting_audit payload is empty; no fields available to verify.",
                    details=pa,
                )
            )
        elif isinstance(pa, dict):
            pa_passed = pa.get("passed")
            pa_err = pa.get(
                "max_power_balance_residual",
                pa.get("max_rel_err", pa.get("max_abs_err", pa.get("balance_residual"))),
            )
            pa_err_f = float(pa_err) if pa_err is not None else None
            pa_hard_issues: list[str] = []
            pa_warn_issues: list[str] = []
            if pa_passed is False:
                pa_hard_issues.append("passed=False")
            if pa_err_f is not None and (not math.isfinite(pa_err_f) or pa_err_f > 0.05):
                pa_hard_issues.append(f"residual={pa_err_f} > 0.05")
            elif pa_err_f is not None and pa_err_f > 0.01:
                pa_warn_issues.append(f"residual={pa_err_f:.4f} > 0.01")
            max_sv_pa = pa.get("max_s_singular_value")
            if is_passive and max_sv_pa is not None:
                msv_f = float(max_sv_pa)
                if not math.isfinite(msv_f) or msv_f > 1.0 + 1e-2:
                    pa_hard_issues.append(f"passive max_s_singular_value={msv_f:.5f} > 1.01")
            pml_leak = pa.get("pml_wall_leakage_ratio")
            if pml_leak is not None:
                pl_f = float(pml_leak)
                if not math.isfinite(pl_f) or pl_f < -1e-6 or pl_f > 0.25:
                    pa_hard_issues.append(f"pml_wall_leakage_ratio={pl_f} out of bounds")
                elif pl_f > 0.05:
                    pa_warn_issues.append(f"pml_wall_leakage_ratio={pl_f:.4f} > 0.05")
            if pa_hard_issues:
                pa_margin = (
                    (0.05 - pa_err_f)
                    if (pa_err_f is not None and math.isfinite(pa_err_f))
                    else None
                )
                payload_checks.append(
                    CheckResult(
                        rule_id="rfpack.poynting_audit",
                        category="rfpack",
                        tier=VerdictTier.HARD_VIOLATION,
                        status=CheckStatus.FAIL,
                        measured=pa_err_f,
                        limit=0.05,
                        margin=pa_margin,
                        units="rel_err",
                        message=(
                            "HARD_VIOLATION: poynting_audit failed energy balance ("
                            + "; ".join(pa_hard_issues)
                            + ")."
                        ),
                        remediation_hint=(
                            "Inspect EM power normalization, PML reflections, "
                            "and port orthogonality."
                        ),
                        details=pa,
                    )
                )
            elif pa_warn_issues:
                payload_checks.append(
                    CheckResult(
                        rule_id="rfpack.poynting_audit",
                        category="rfpack",
                        tier=VerdictTier.MODEL_BENCHMARK,
                        status=CheckStatus.WARN,
                        measured=pa_err_f,
                        limit=0.01,
                        margin=(0.01 - pa_err_f) if pa_err_f is not None else None,
                        units="rel_err",
                        message="poynting_audit warning: " + "; ".join(pa_warn_issues) + ".",
                        details=pa,
                    )
                )
            else:
                payload_checks.append(
                    CheckResult(
                        rule_id="rfpack.poynting_audit",
                        category="rfpack",
                        tier=VerdictTier.SPEC_ASSERTION,
                        status=CheckStatus.PASS,
                        measured=pa_err_f,
                        limit=0.05,
                        message="poynting_audit passed complex Poynting power-balance check.",
                        details=pa,
                    )
                )

        hb = payloads.get("hb_receipt")
        if isinstance(hb, dict) and not hb:
            payload_checks.append(
                CheckResult(
                    rule_id="rfpack.hb_receipt",
                    category="rfpack",
                    tier=VerdictTier.SPEC_ASSERTION,
                    status=CheckStatus.OUT_OF_SCOPE,
                    message="hb_receipt payload is empty; no fields available to verify.",
                    details=hb,
                )
            )
        elif isinstance(hb, dict):
            hb_hard: list[str] = []
            hb_warns: list[str] = []
            hb_raw_metrics = hb.get("metrics")
            hb_metrics: dict[str, Any] = (
                hb_raw_metrics if isinstance(hb_raw_metrics, dict) else {}
            )

            def _hb_val(*keys: str) -> Any:
                for k in keys:
                    if k in hb_metrics and hb_metrics[k] is not None:
                        return hb_metrics[k]
                    if k in hb and hb[k] is not None:
                        return hb[k]
                return None

            if hb.get("converged") is False:
                hb_warns.append("HB solver reported converged=False")

            pae_raw = _hb_val("pae_pct")
            pae_ratio = _hb_val("pae")
            if pae_raw is not None:
                pv = float(pae_raw)
                if not math.isfinite(pv) or pv > 100.5 or pv < -0.5:
                    hb_hard.append(f"PAE={pv:.2f}% outside physical [0, 100]%")
            elif pae_ratio is not None:
                pv_r = float(pae_ratio)
                # Accept ratio in [0, 1] or percentage if clearly > 1.5
                if (
                    not math.isfinite(pv_r)
                    or pv_r < -0.005
                    or (1.005 < pv_r <= 1.5)
                    or pv_r > 100.5
                ):
                    hb_hard.append(f"PAE={pv_r:.4f} outside physical bounds")
            eta_d = _hb_val("drain_eff_pct", "drain_efficiency")
            if eta_d is not None:
                ed = float(eta_d)
                is_pct_key = (
                    "drain_eff_pct" in hb_metrics or "drain_eff_pct" in hb or ed > 1.5
                )
                max_ed = 100.5 if is_pct_key else 1.005
                if not math.isfinite(ed) or ed < -0.5 or ed > max_ed:
                    hb_hard.append(f"drain_efficiency={ed:.4f} outside physical bounds")
            p_dc = _hb_val("p_dc_w")
            p_in_raw = _hb_val("p_in_w")
            p_out_raw = _hb_val("p_out_w")
            p_in_dbm = _hb_val("p_in_dbm")
            p_out_dbm = _hb_val("p_out_dbm")
            p_in_w = (
                float(p_in_raw)
                if p_in_raw is not None
                else (1e-3 * (10.0 ** (float(p_in_dbm) / 10.0)) if p_in_dbm is not None else None)
            )
            p_out_w = (
                float(p_out_raw)
                if p_out_raw is not None
                else (
                    1e-3 * (10.0 ** (float(p_out_dbm) / 10.0))
                    if p_out_dbm is not None
                    else None
                )
            )
            p_diss = _hb_val("p_diss_w")
            if p_dc is not None and p_in_w is not None and p_out_w is not None:
                supply = float(p_dc) + p_in_w
                if p_out_w > supply + max(1e-3, 0.02 * abs(supply)):
                    hb_hard.append(
                        f"energy conservation violated: P_out={p_out_w:.4g} W > "
                        f"P_dc+P_in={supply:.4g} W"
                    )
                if p_diss is not None and float(p_diss) < -1e-3:
                    hb_hard.append(f"negative dissipated power P_diss={float(p_diss):.4g} W")
            tj = _hb_val("t_j_c", "t_max_c")
            tj_max = _hb_val("t_j_max_c")
            if tj is not None:
                tj_f = float(tj)
                if not math.isfinite(tj_f) or tj_f < -273.15:
                    hb_hard.append(f"unphysical junction temperature T_j={tj_f} C")
                elif tj_max is not None and tj_f > float(tj_max):
                    hb_hard.append(
                        f"thermal SOA exceeded: T_j={tj_f:.1f} C > {float(tj_max):.1f} C"
                    )
                elif tj_f > 200.0:
                    hb_warns.append(f"elevated junction temperature T_j={tj_f:.1f} C (> 200 C)")
            v_pk = _hb_val("v_ds_peak_v")
            v_bk = _hb_val("v_bk_v")
            if v_pk is not None and v_bk is not None and float(v_pk) > float(v_bk):
                hb_warns.append(
                    f"SOA voltage warning: V_ds_peak={float(v_pk):.2f} V > "
                    f"V_bk={float(v_bk):.2f} V"
                )
            if hb_hard:
                payload_checks.append(
                    CheckResult(
                        rule_id="rfpack.hb_receipt",
                        category="rfpack",
                        tier=VerdictTier.HARD_VIOLATION,
                        status=CheckStatus.FAIL,
                        message=(
                            "HARD_VIOLATION: hb_receipt thermodynamic/conservation error: "
                            + "; ".join(hb_hard)
                            + "."
                        ),
                        remediation_hint=(
                            "Audit DC bias power accounting, harmonic truncation, "
                            "and thermal coupling."
                        ),
                        details=hb,
                    )
                )
            elif hb_warns:
                payload_checks.append(
                    CheckResult(
                        rule_id="rfpack.hb_receipt",
                        category="rfpack",
                        tier=VerdictTier.MODEL_BENCHMARK,
                        status=CheckStatus.WARN,
                        message="hb_receipt SOA/thermal warning: " + "; ".join(hb_warns) + ".",
                        details=hb,
                    )
                )
            else:
                payload_checks.append(
                    CheckResult(
                        rule_id="rfpack.hb_receipt",
                        category="rfpack",
                        tier=VerdictTier.SPEC_ASSERTION,
                        status=CheckStatus.PASS,
                        message="hb_receipt passed PAE/energy-balance/thermal sanity checks.",
                        details=hb,
                    )
                )

        lp = payloads.get("load_pull_receipt")
        if isinstance(lp, dict) and not lp:
            payload_checks.append(
                CheckResult(
                    rule_id="rfpack.load_pull_receipt",
                    category="rfpack",
                    tier=VerdictTier.SPEC_ASSERTION,
                    status=CheckStatus.OUT_OF_SCOPE,
                    message="load_pull_receipt payload is empty; no fields available to verify.",
                    details=lp,
                )
            )
        elif isinstance(lp, dict):
            lp_hard: list[str] = []
            lp_warns: list[str] = []

            def _check_lp_opt_point(label: str, obj: Any) -> None:
                if not isinstance(obj, dict):
                    return
                pae_v = obj.get("pae_pct")
                if pae_v is not None:
                    mp = float(pae_v)
                    if not math.isfinite(mp) or mp > 100.5 or mp < -0.5:
                        lp_hard.append(f"{label}.pae_pct={mp:.2f}% outside [0, 100]%")
                pout_v = obj.get("p_out_dbm")
                if pout_v is not None and not math.isfinite(float(pout_v)):
                    lp_hard.append(f"non-finite {label}.p_out_dbm")
                g_re = obj.get("gamma_re")
                g_im = obj.get("gamma_im")
                if g_re is not None or g_im is not None:
                    gr = float(g_re or 0.0)
                    gi = float(g_im or 0.0)
                    gm_opt = math.hypot(gr, gi)
                    if not math.isfinite(gm_opt) or gm_opt >= 1.0:
                        lp_hard.append(
                            f"|{label}.Gamma_L|={gm_opt:.4f} >= 1.0 (outside passive Smith chart)"
                        )
                tj_v = obj.get("t_j_c")
                if tj_v is not None:
                    tjf = float(tj_v)
                    if not math.isfinite(tjf) or tjf < -273.15:
                        lp_hard.append(f"unphysical {label}.t_j_c={tjf} C")
                    elif tjf > 200.0:
                        lp_warns.append(f"elevated {label}.t_j_c={tjf:.1f} C (> 200 C)")

            # Canonical rfauto-helm nested opt_pae / opt_pout + thermal_summary.
            _check_lp_opt_point("opt_pae", lp.get("opt_pae"))
            _check_lp_opt_point("opt_pout", lp.get("opt_pout"))
            tsum = lp.get("thermal_summary")
            if isinstance(tsum, dict):
                t_max_lp = tsum.get("t_j_max_c", tsum.get("max_t_j_c"))
                if t_max_lp is not None:
                    tml = float(t_max_lp)
                    if not math.isfinite(tml) or tml < -273.15:
                        lp_hard.append(f"unphysical thermal_summary.t_j_max_c={tml} C")

            # Flat compatibility aliases.
            max_pae = lp.get("max_pae_pct", lp.get("peak_pae_pct"))
            if max_pae is not None:
                mp = float(max_pae)
                if not math.isfinite(mp) or mp > 100.5 or mp < -0.5:
                    lp_hard.append(f"max_pae_pct={mp:.2f}% outside [0, 100]%")
            g_mag = lp.get("opt_gamma_mag", lp.get("max_gamma_mag", lp.get("gamma_max")))
            if g_mag is not None:
                gm = float(g_mag)
                if not math.isfinite(gm) or gm >= 1.0:
                    lp_hard.append(f"|Gamma_L|={gm:.4f} >= 1.0 (outside passive Smith chart)")
            p_out_dbm = lp.get("max_pout_dbm", lp.get("peak_pout_dbm"))
            if p_out_dbm is not None and not math.isfinite(float(p_out_dbm)):
                lp_hard.append("non-finite max_pout_dbm")
            if lp.get("converged") is False:
                lp_warns.append("load-pull sweep reported converged=False")
            n_pts = lp.get("n_points")
            n_conv = lp.get("n_converged")
            if n_pts is not None and n_conv is not None and int(n_conv) < int(n_pts):
                lp_warns.append(f"partial convergence: n_converged={int(n_conv)} < {int(n_pts)}")
            if lp_hard:
                payload_checks.append(
                    CheckResult(
                        rule_id="rfpack.load_pull_receipt",
                        category="rfpack",
                        tier=VerdictTier.HARD_VIOLATION,
                        status=CheckStatus.FAIL,
                        message=(
                            "HARD_VIOLATION: load_pull_receipt sanity error: "
                            + "; ".join(lp_hard)
                            + "."
                        ),
                        details=lp,
                    )
                )
            elif lp_warns:
                payload_checks.append(
                    CheckResult(
                        rule_id="rfpack.load_pull_receipt",
                        category="rfpack",
                        tier=VerdictTier.MODEL_BENCHMARK,
                        status=CheckStatus.WARN,
                        message="load_pull_receipt warning: " + "; ".join(lp_warns) + ".",
                        details=lp,
                    )
                )
            else:
                payload_checks.append(
                    CheckResult(
                        rule_id="rfpack.load_pull_receipt",
                        category="rfpack",
                        tier=VerdictTier.SPEC_ASSERTION,
                        status=CheckStatus.PASS,
                        message="load_pull_receipt passed Smith/PAE/convergence checks.",
                        details=lp,
                    )
                )

        lports = payloads.get("layout_ports")
        if isinstance(lports, dict):
            raw_ports = lports.get("ports")
            if isinstance(raw_ports, list):
                lp_err: list[str] = []
                seen_ids: set[str] = set()
                for idx_p, ent in enumerate(raw_ports):
                    if not isinstance(ent, dict):
                        lp_err.append(f"port[{idx_p}] is not an object")
                        continue
                    pid = str(ent.get("id", ent.get("port_id", ent.get("index", idx_p + 1))))
                    if pid in seen_ids:
                        lp_err.append(f"duplicate port id {pid!r}")
                    seen_ids.add(pid)
                    z0_val = ent.get("z0_ohm", ent.get("z0"))
                    if z0_val is not None:
                        zf = float(z0_val)
                        if not math.isfinite(zf) or zf <= 0.0:
                            lp_err.append(f"invalid z0={zf!r} on port {pid!r}")
                if lp_err:
                    payload_checks.append(
                        CheckResult(
                            rule_id="rfpack.layout_ports",
                            category="rfpack",
                            tier=VerdictTier.HARD_VIOLATION,
                            status=CheckStatus.FAIL,
                            message="layout_ports validation failed: " + "; ".join(lp_err) + ".",
                            details=lports,
                        )
                    )
                else:
                    payload_checks.append(
                        CheckResult(
                            rule_id="rfpack.layout_ports",
                            category="rfpack",
                            tier=VerdictTier.SPEC_ASSERTION,
                            status=CheckStatus.PASS,
                            measured=float(len(raw_ports)),
                            message=f"layout_ports validated ({len(raw_ports)} unique port(s)).",
                            details=lports,
                        )
                    )
            else:
                payload_checks.append(
                    CheckResult(
                        rule_id="rfpack.layout_ports",
                        category="rfpack",
                        tier=VerdictTier.SPEC_ASSERTION,
                        status=CheckStatus.OUT_OF_SCOPE,
                        message="layout_ports recorded metadata only (no 'ports' list).",
                        details=lports,
                    )
                )

        if payload_checks:
            merged_results = [*report.results, *payload_checks]
            prev_cred = dict(report.metadata.get("credibility_states") or {})
            meta_keep = {k: v for k, v in report.metadata.items() if k != "credibility_states"}
            if isinstance(contract, ContractSpec):
                ref_spec = contract
            elif contract is not None:
                ref_spec = load_contract(contract).spec
            else:
                from rfauto_contract.core.models import DeviceCapabilities

                ref_spec = ContractSpec(
                    name=report.contract_name,
                    device=DeviceCapabilities(
                        passive=is_passive,
                        reciprocal=is_passive,
                        num_ports=max(1, int(report.metadata.get("n_ports") or 2)),
                    ),
                )
            report = _summarize_report(
                ref_spec, merged_results, contract_sha256=report.contract_sha256
            )
            report.metadata.update(meta_keep)
            new_cred = dict(report.metadata.get("credibility_states") or {})
            merged_reasons = list(new_cred.get("blocking_reasons") or [])
            for reason in prev_cred.get("blocking_reasons") or []:
                if reason not in merged_reasons:
                    merged_reasons.append(reason)
            new_cred["blocking_reasons"] = merged_reasons
            for key in (
                "execution_success",
                "evidence_complete",
                "physics_verified",
                "numerically_converged",
            ):
                if prev_cred.get(key) is False:
                    new_cred[key] = False
            new_cred["eligible_for_ranking"] = bool(
                new_cred.get("execution_success")
                and new_cred.get("evidence_complete")
                and (new_cred.get("numerically_converged") is not False)
                and new_cred.get("physics_verified")
            )
            if contract is None:
                new_cred["spec_satisfied"] = None
                new_cred["signoff_eligible"] = False
            else:
                if prev_cred.get("signoff_eligible") is False:
                    new_cred["signoff_eligible"] = False
                if not new_cred.get("eligible_for_ranking"):
                    new_cred["signoff_eligible"] = False
            report.metadata["credibility_states"] = new_cred
            eb_eval_keep = report.metadata.get("error_bar_certification")
            if isinstance(eb_eval_keep, Mapping):
                report = _apply_error_bar_verdict(report, eb_eval_keep)
        return report
