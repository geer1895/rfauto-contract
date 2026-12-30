"""Benchmark scoring: Pass@k, Pass^k, Loop-Pass@B, Post-Cutoff slices & gated minimax RLVR."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import ContractReport, RLVRRewardSummary
from rfauto_contract.core.text_io import read_text_auto

_CORE_FORENSICS_RULES = frozenset(
    {
        "checks.forensics.passivity",
        "checks.forensics.reciprocity",
        "checks.forensics.integrity",
        "checks.forensics.noise_integrity",
        "checks.forensics.reference_consistency",
    }
)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased Pass@k estimator: 1 - C(n - c, k) / C(n, k)."""
    if n <= 0 or k <= 0:
        raise ValueError(f"Require n > 0 and k > 0, got n={n}, k={k}.")
    if c < 0 or c > n:
        raise ValueError(f"Require 0 <= c <= n, got c={c}, n={n}.")
    if k > n:
        return 1.0 if c > 0 else 0.0
    if n - c < k:
        return 1.0
    return float(1.0 - math.comb(n - c, k) / math.comb(n, k))


def pass_pow_k(n: int, c: int, k: int, *, unbiased: bool = False) -> float:
    """Reliability Pass^k metric.

    When unbiased=False (default), returns empirical (c/n)^k.
    When unbiased=True, returns combinatorial C(c, k) / C(n, k).
    """
    if n <= 0 or k <= 0:
        raise ValueError(f"Require n > 0 and k > 0, got n={n}, k={k}.")
    if c < 0 or c > n:
        raise ValueError(f"Require 0 <= c <= n, got c={c}, n={n}.")
    if not unbiased:
        return float((c / n) ** k)
    if k > n or c < k:
        return 0.0
    return float(math.comb(c, k) / math.comb(n, k))


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-min(x, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -60.0))
    return z / (1.0 + z)


def _is_intentional_abstention(res: Any) -> bool:
    """True for model-applicability OUT_OF_SCOPE (not missing evidence or errors)."""
    if res.status != CheckStatus.OUT_OF_SCOPE:
        return False
    details = res.details or {}
    if details.get("abstention_kind") == "not_applicable":
        return True
    msg_low = str(res.message or "").lower()
    if res.rule_id == "checks.forensics.reciprocity" and (
        "1-port" in msg_low or "device.reciprocal is false" in msg_low
    ):
        return True
    return bool(
        res.rule_id == "checks.forensics.passivity" and "device.passive is false" in msg_low
    )


def _is_physics_verified_for_scoring(report: ContractReport) -> bool:
    """Fail-closed check: OUT_OF_SCOPE, incomplete evidence, or bad core forensics fails."""
    if report.overall_status == CheckStatus.OUT_OF_SCOPE:
        return False
    if report.has_hard_violation or not report.forensics_clean:
        return False
    meta = report.metadata or {}
    if "credibility_states" in meta:
        cred = meta.get("credibility_states")
        if not isinstance(cred, Mapping):
            return False
        if cred.get("execution_success") is False:
            return False
        if cred.get("physics_verified") is not True:
            return False
        if cred.get("evidence_complete") is False:
            return False
    for r in report.results:
        if r.status == CheckStatus.ERROR:
            return False
        if r.category == "forensics" and r.status == CheckStatus.FAIL:
            return False
        if r.tier == VerdictTier.HARD_VIOLATION and r.status == CheckStatus.FAIL:
            return False
        if (
            r.rule_id in _CORE_FORENSICS_RULES
            and r.status == CheckStatus.OUT_OF_SCOPE
            and not _is_intentional_abstention(r)
        ):
            return False
        details = r.details or {}
        if (
            details.get("partial_necessary_condition_only") is True
            or details.get("full_passivity_proven") is False
            or details.get("measured_mask_ignored") is True
        ):
            return False
    return True


def compute_rlvr_reward(report: ContractReport) -> RLVRRewardSummary:
    """Decompose ContractReport into multiplicative physics-gated minimax RLVR reward.

    Prevents the '50-Ohm matched attenuator' linear reward-hacking exploit:
    1. Missing artifact / IO error / sampling-guard violation -> total_reward = -0.50.
    2. Any physical gate failure (passivity, reciprocity, causality FAIL, bounds FAIL) ->
       phys_gate = 0, total_reward locked in [-0.20, 0.00].
    3. When phys_gate = 1, minimax sigmoid over worst normalized mask margin drives gradients;
       average margin bonus and arbitration/corner yield unlock ONLY when all specs pass.
    """
    io_error = any(
        r.category == "io" and r.status in (CheckStatus.FAIL, CheckStatus.ERROR)
        for r in report.results
    )
    sampling_fail = any(
        r.rule_id == "checks.forensics.sampling_guard" and r.status == CheckStatus.FAIL
        for r in report.results
    )

    bound_results = [r for r in report.results if r.category == "bound"]
    has_bound_fail = any(
        (r.status == CheckStatus.ERROR)
        or (r.status == CheckStatus.FAIL and r.tier.value != "MODEL_BENCHMARK")
        for r in bound_results
    )
    bounds_valid = 0.0 if (has_bound_fail or io_error) else 1.0

    phys_verified = _is_physics_verified_for_scoring(report)
    all_forensics_results = [
        r for r in report.results if r.category == "forensics" and not _is_intentional_abstention(r)
    ]
    forensics_results = [
        r for r in all_forensics_results if r.status != CheckStatus.OUT_OF_SCOPE
    ]
    if forensics_results:
        n_forensics_ok = sum(1 for r in forensics_results if r.status == CheckStatus.PASS)
        forensics_score = n_forensics_ok / len(forensics_results)
        meta = report.metadata or {}
        cred = meta.get("credibility_states")
        has_non_fail_unverified = (
            report.overall_status == CheckStatus.OUT_OF_SCOPE
            or any(
                r.rule_id in _CORE_FORENSICS_RULES
                and r.status in (CheckStatus.OUT_OF_SCOPE, CheckStatus.ERROR)
                for r in all_forensics_results
            )
            or any(
                (r.details or {}).get("partial_necessary_condition_only") is True
                or (r.details or {}).get("full_passivity_proven") is False
                or (r.details or {}).get("measured_mask_ignored") is True
                for r in all_forensics_results
            )
            or (
                isinstance(cred, Mapping)
                and (
                    cred.get("execution_success") is False
                    or cred.get("physics_verified") is not True
                    or cred.get("evidence_complete") is False
                )
            )
            or ("credibility_states" in meta and not isinstance(cred, Mapping))
        )
        if not phys_verified and has_non_fail_unverified and report.forensics_clean:
            forensics_score = 0.0
    elif all_forensics_results:
        # Non-intentional forensics entries existed, but every one returned OUT_OF_SCOPE.
        forensics_score = 0.0
    else:
        forensics_score = 1.0 if phys_verified else 0.0

    spec_results = [r for r in report.results if r.category == "spec"]
    any_spec_non_pass = any(
        r.status in (CheckStatus.FAIL, CheckStatus.ERROR, CheckStatus.OUT_OF_SCOPE)
        for r in spec_results
    )
    minimax_norm: float | None = None
    if spec_results:
        norm_margins = [r.margin / 3.0 for r in spec_results if r.margin is not None]
        for r in spec_results:
            if r.margin is None and r.status in (CheckStatus.FAIL, CheckStatus.ERROR):
                norm_margins.append(-1.0)
        if norm_margins:
            minimax_norm = min(norm_margins)
            if any_spec_non_pass and minimax_norm >= 0.0:
                minimax_norm = -1.0
            margin_term = math.tanh(minimax_norm)
        else:
            margin_term = 1.0 if not any_spec_non_pass else -1.0
            minimax_norm = margin_term
        n_pass = sum(1 for r in spec_results if r.status == CheckStatus.PASS)
        pass_ratio = n_pass / len(spec_results)
        spec_progress = _clamp(0.5 * (2.0 * pass_ratio - 1.0) + 0.5 * margin_term, -1.0, 1.0)
    elif report.overall_status == CheckStatus.OUT_OF_SCOPE:
        spec_progress = 0.0
    else:
        spec_progress = 1.0 if report.exit_code == 0 else -1.0

    robustness_score: float | None = (
        _clamp(report.corner_yield, 0.0, 1.0) if report.corner_yield is not None else None
    )

    arb_results = [
        r
        for r in report.results
        if r.category == "arbitration" and r.status != CheckStatus.OUT_OF_SCOPE
    ]
    arbitration_score: float | None = None
    if arb_results:
        arb_res = arb_results[0]
        if arb_res.status == CheckStatus.PASS:
            arbitration_score = 1.0
        elif arb_res.margin is not None:
            arbitration_score = _clamp(math.exp(min(arb_res.margin, 0.0) / 2.0), 0.0, 0.99)
        else:
            arbitration_score = 0.0

    # Three-layer total reward computation.
    if io_error or sampling_fail:
        return RLVRRewardSummary(
            bounds_valid=bounds_valid,
            forensics_score=forensics_score,
            spec_progress_score=spec_progress,
            robustness_score=robustness_score,
            arbitration_score=arbitration_score,
            phys_gate=0.0,
            minimax_norm_margin=minimax_norm,
            total_reward=-0.50,
        )

    phys_ok = (
        phys_verified
        and report.forensics_clean
        and (not has_bound_fail)
        and (not report.has_hard_violation)
    )
    phys_gate = 1.0 if phys_ok else 0.0

    if not phys_ok:
        d_phys = _clamp(1.0 - 0.5 * (bounds_valid + forensics_score), 0.0, 1.0)
        total = _clamp(-0.20 + 0.20 * (1.0 - d_phys), -0.20, 0.0)
    else:
        mu_min = (
            minimax_norm if minimax_norm is not None else (1.0 if report.exit_code == 0 else -1.0)
        )
        all_specs_ok = (mu_min >= 0.0) and (not any_spec_non_pass)
        if spec_results and any(r.margin is not None for r in spec_results):
            pos_mean = sum(
                math.tanh(max(0.0, (r.margin or 0.0) / 3.0)) for r in spec_results
            ) / len(spec_results)
        else:
            pos_mean = 1.0 if all_specs_ok else 0.0
        g_arb = arbitration_score if arbitration_score is not None else 1.0
        y_corners = robustness_score if robustness_score is not None else 1.0
        bonus = (0.15 * pos_mean + 0.15 * g_arb * y_corners) if all_specs_ok else 0.0
        total = _clamp(0.10 + 0.60 * _sigmoid(mu_min) + bonus, -0.50, 1.0)

    return RLVRRewardSummary(
        bounds_valid=bounds_valid,
        forensics_score=forensics_score,
        spec_progress_score=spec_progress,
        robustness_score=robustness_score,
        arbitration_score=arbitration_score,
        phys_gate=phys_gate,
        minimax_norm_margin=minimax_norm,
        total_reward=total,
    )


def _mean(values: Sequence[float]) -> float | None:
    if not values:
        return None
    return float(sum(values) / len(values))


def score_runs(
    runs: Iterable[Mapping[str, Any]],
    *,
    k_values: Sequence[int] = (1, 5),
    sim_budgets: Sequence[int] = (10, 50),
    model_cutoff_date: str | None = None,
) -> dict[str, Any]:
    """Aggregate benchmark attempts into Pass@k, Pass^k, Loop-Pass@B, & cutoff slices."""
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    total_records = 0

    for rec in runs:
        total_records += 1
        model = str(rec.get("model", "default"))
        raw_report = rec.get("report", rec)
        report = (
            raw_report
            if isinstance(raw_report, ContractReport)
            else ContractReport.model_validate(raw_report)
        )
        task_id = str(rec.get("task_id") or report.task_id or report.contract_name)
        passed = (
            report.exit_code == 0
            and report.overall_status != CheckStatus.OUT_OF_SCOPE
            and not report.has_hard_violation
            and report.forensics_clean
            and _is_physics_verified_for_scoring(report)
        )
        grouped[model][task_id].append(
            {
                "passed": passed,
                "report": report,
                "wall_clock_s": rec.get("wall_clock_s"),
                "em_solves": rec.get("em_solves"),
                "total_tokens": rec.get("total_tokens"),
                "bound_proximity_ratio": rec.get("bound_proximity_ratio"),
                "publication_date": rec.get("publication_date"),
            }
        )

    low_sample_warnings: list[str] = []
    leaderboard: list[dict[str, Any]] = []
    for model, tasks in sorted(grouped.items()):
        task_summaries: dict[str, Any] = {}
        agg_pass_at_k: dict[str, list[float]] = {str(k): [] for k in k_values}
        agg_pass_pow_k_emp: dict[str, list[float]] = {str(k): [] for k in k_values}
        agg_pass_pow_k_unb: dict[str, list[float]] = {str(k): [] for k in k_values}
        agg_loop_budget: dict[str, list[float]] = {str(b): [] for b in sim_budgets}
        pre_cutoff_pass: list[float] = []
        post_cutoff_pass: list[float] = []

        margins: list[float] = []
        corner_rates: list[float] = []
        forensics_flags: list[float] = []
        bound_ratios: list[float] = []
        wall_clocks: list[float] = []
        em_solves_list: list[float] = []
        tokens_list: list[float] = []

        for task_id, attempts in sorted(tasks.items()):
            n = len(attempts)
            c = sum(1 for a in attempts if a["passed"])
            for k in k_values:
                if n < 2 * k:
                    low_sample_warnings.append(
                        f"{model}/{task_id}: n={n} < 2k={2*k} for Pass@{k} (high variance)"
                    )
            p_at = {str(k): pass_at_k(n, c, k) for k in k_values}
            p_pow_emp = {str(k): pass_pow_k(n, c, k, unbiased=False) for k in k_values}
            p_pow_unb = {str(k): pass_pow_k(n, c, k, unbiased=True) for k in k_values}
            for k in k_values:
                ks = str(k)
                agg_pass_at_k[ks].append(p_at[ks])
                agg_pass_pow_k_emp[ks].append(p_pow_emp[ks])
                agg_pass_pow_k_unb[ks].append(p_pow_unb[ks])

            for b in sim_budgets:
                ok_b = any(
                    a["passed"] and a["em_solves"] is not None and float(a["em_solves"]) <= b
                    for a in attempts
                )
                agg_loop_budget[str(b)].append(1.0 if ok_b else 0.0)

            for a in attempts:
                rep: ContractReport = a["report"]
                forensics_flags.append(1.0 if _is_physics_verified_for_scoring(rep) else 0.0)
                if rep.worst_spec_margin is not None:
                    margins.append(float(rep.worst_spec_margin))
                if rep.corner_yield is not None:
                    corner_rates.append(float(rep.corner_yield))
                if a["bound_proximity_ratio"] is not None:
                    bound_ratios.append(float(a["bound_proximity_ratio"]))
                if a["wall_clock_s"] is not None:
                    wall_clocks.append(float(a["wall_clock_s"]))
                if a["em_solves"] is not None:
                    em_solves_list.append(float(a["em_solves"]))
                if a["total_tokens"] is not None:
                    tokens_list.append(float(a["total_tokens"]))
                if model_cutoff_date and a["publication_date"]:
                    if str(a["publication_date"]) > model_cutoff_date:
                        post_cutoff_pass.append(1.0 if a["passed"] else 0.0)
                    else:
                        pre_cutoff_pass.append(1.0 if a["passed"] else 0.0)

            task_summaries[task_id] = {
                "n_attempts": n,
                "n_passed": c,
                "pass_at_k": p_at,
                "pass_pow_k_empirical": p_pow_emp,
                "pass_pow_k_unbiased": p_pow_unb,
            }

        row: dict[str, Any] = {
            "model": model,
            "num_tasks": len(tasks),
            "pass_at_k": {ks: _mean(vals) for ks, vals in agg_pass_at_k.items()},
            "pass_pow_k_empirical": {
                ks: _mean(vals) for ks, vals in agg_pass_pow_k_emp.items()
            },
            "pass_pow_k_unbiased": {
                ks: _mean(vals) for ks, vals in agg_pass_pow_k_unb.items()
            },
            "loop_pass_at_budget": {bs: _mean(vals) for bs, vals in agg_loop_budget.items()},
            "mean_worst_spec_margin_db": _mean(margins),
            "mean_bound_proximity_ratio": _mean(bound_ratios),
            "corner_survival_rate": _mean(corner_rates),
            "forensics_clean_rate": _mean(forensics_flags),
            "efficiency": {
                "mean_wall_clock_s": _mean(wall_clocks),
                "mean_em_solves": _mean(em_solves_list),
                "mean_total_tokens": _mean(tokens_list),
            },
            "tasks": task_summaries,
        }
        if model_cutoff_date:
            row["cutoff_slices"] = {
                "cutoff_date": model_cutoff_date,
                "pre_cutoff_pass_rate": _mean(pre_cutoff_pass),
                "pre_cutoff_n": len(pre_cutoff_pass),
                "post_cutoff_pass_rate": _mean(post_cutoff_pass),
                "post_cutoff_n": len(post_cutoff_pass),
            }
        leaderboard.append(row)

    leaderboard.sort(
        key=lambda row: (
            -(row["pass_at_k"].get(str(k_values[0])) or 0.0),
            -(
                row["mean_worst_spec_margin_db"]
                if row["mean_worst_spec_margin_db"] is not None
                else -1e9
            ),
        )
    )
    return {
        "schema_version": "0.1",
        "k_values": list(k_values),
        "sim_budgets": list(sim_budgets),
        "total_runs": total_records,
        "low_sample_warnings": low_sample_warnings,
        "leaderboard": leaderboard,
    }


def score_runs_dir(
    runs_dir: str | Path,
    *,
    k_values: Sequence[int] = (1, 5),
    sim_budgets: Sequence[int] = (10, 50),
    model_cutoff_date: str | None = None,
) -> dict[str, Any]:
    """Load all *.json run records under runs_dir and aggregate via score_runs."""
    root = Path(runs_dir).resolve()
    if not root.exists():
        raise FileNotFoundError(f"Runs directory not found: {root}")
    records: list[dict[str, Any]] = []
    for json_file in sorted(root.rglob("*.json")):
        payload = json.loads(read_text_auto(json_file))
        if isinstance(payload, list):
            if not payload:
                raise ValueError(f"Run file {json_file.name} contains an empty JSON array.")
            for idx, item in enumerate(payload):
                if not isinstance(item, dict):
                    raise ValueError(
                        f"Run record {json_file.name}[{idx}] must be a JSON object, "
                        f"got {type(item).__name__}."
                    )
                records.append(item)
        elif isinstance(payload, dict):
            records.append(payload)
        else:
            raise ValueError(
                f"Run file {json_file.name} must contain a JSON object or array of objects, "
                f"got {type(payload).__name__}."
            )
    return score_runs(
        records,
        k_values=k_values,
        sim_budgets=sim_budgets,
        model_cutoff_date=model_cutoff_date,
    )
