"""Process-corner batch evaluation, yield gate, Cpk capability, and Clopper-Pearson LCB."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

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


def evaluate_corners(
    spec: ContractSpec,
    corners: list[NetworkData],
    *,
    gradients: Mapping[str, float] | None = None,
    nominal_params: Mapping[str, float] | None = None,
    param_tolerances: Mapping[str, float] | None = None,
    provided_corner_params: Sequence[Mapping[str, float]] | None = None,
    nominal_margin: float | None = None,
) -> CheckResult:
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
            corner_results.append(
                check_passivity(
                    net,
                    tol=spec.forensics.passivity_tol,
                    artifact_origin=spec.device.artifact_origin,
                )
            )
        if spec.forensics.check_reciprocity and spec.device.reciprocal:
            corner_results.append(
                check_reciprocity(
                    net,
                    tol=spec.forensics.reciprocity_tol,
                    artifact_origin=spec.device.artifact_origin,
                )
            )
        for rule in spec.specs:
            corner_results.append(
                evaluate_spec_rule(
                    net,
                    rule,
                    differential_pairs=spec.device.differential_pairs,
                )
            )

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

    wcc_info: dict[str, Any] | None = None
    if gradients and nominal_params and param_tolerances:
        eff_nom_margin = (
            nominal_margin
            if nominal_margin is not None
            else (margin_mean if margin_mean is not None else 0.0)
        )
        wcc_info = screen_adjoint_wcc(
            nominal_params=nominal_params,
            param_tolerances=param_tolerances,
            margin_gradients=gradients,
            nominal_margin=eff_nom_margin,
            provided_corners=provided_corner_params,
        )
        if wcc_info["coverage_gap"]:
            stat_note += " CORNER_COVERAGE_GAP detected."

    details_out: dict[str, Any] = {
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
    }
    if wcc_info is not None:
        details_out["adjoint_wcc"] = wcc_info
        if wcc_info["coverage_gap"]:
            details_out["diagnostic_code"] = "CORNER_COVERAGE_GAP"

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
        details=details_out,
    )


def screen_adjoint_wcc(
    *,
    nominal_params: Mapping[str, float],
    param_tolerances: Mapping[str, float],
    margin_gradients: Mapping[str, float],
    nominal_margin: float,
    provided_corners: Sequence[Mapping[str, float]] | None = None,
    max_corners: int = 10,
    cosine_tol: float = 0.7,
    gap_tol: float = 0.05,
) -> dict[str, Any]:
    """Adjoint-guided worst-case corner (WCC) screening with CORNER_COVERAGE_GAP audit."""
    keys = [
        k
        for k in nominal_params
        if k in param_tolerances and k in margin_gradients and param_tolerances[k] > 0.0
    ]
    if not keys:
        return {
            "diagnostic_code": "OUT_OF_SCOPE",
            "coverage_gap": False,
            "recommended_corners": [],
            "predicted_worst_margin": nominal_margin,
        }

    k_cap = max(1, min(int(max_corners), 10))
    nom_vec = np.array([float(nominal_params[k]) for k in keys], dtype=np.float64)
    tol_vec = np.array([float(param_tolerances[k]) for k in keys], dtype=np.float64)
    grad_vec = np.array([float(margin_gradients[k]) for k in keys], dtype=np.float64)

    # Worst-case linearized direction: delta* = -sign(grad) * tol
    signs = np.where(grad_vec >= 0.0, -1.0, 1.0)
    delta_star = signs * tol_vec
    pred_worst = float(nominal_margin + np.dot(grad_vec, delta_star))

    def _entry(rank: int, label: str, delta: np.ndarray) -> dict[str, Any]:
        params = {k: round(float(nom_vec[i] + delta[i]), 10) for i, k in enumerate(keys)}
        return {
            "rank": rank,
            "label": label,
            "params": params,
            "delta": {k: round(float(delta[i]), 10) for i, k in enumerate(keys)},
            "predicted_margin": round(float(nominal_margin + np.dot(grad_vec, delta)), 8),
        }

    recs: list[dict[str, Any]] = [_entry(1, "full_adjoint_wcc", delta_star)]
    # Single-parameter flips ordered by |grad_k * tol_k| impact
    impacts = sorted(
        range(len(keys)),
        key=lambda i: abs(float(grad_vec[i] * tol_vec[i])),
        reverse=True,
    )
    for idx_k in impacts:
        if len(recs) >= k_cap:
            break
        d_single = np.zeros_like(delta_star)
        d_single[idx_k] = delta_star[idx_k]
        recs.append(_entry(len(recs) + 1, f"single_{keys[idx_k]}", d_single))

    # Pairwise worst flips if budget allows
    for pos_a in range(len(impacts)):
        if len(recs) >= k_cap:
            break
        for pos_b in range(pos_a + 1, len(impacts)):
            if len(recs) >= k_cap:
                break
            ia, ib = impacts[pos_a], impacts[pos_b]
            d_pair = np.zeros_like(delta_star)
            d_pair[ia] = delta_star[ia]
            d_pair[ib] = delta_star[ib]
            recs.append(_entry(len(recs) + 1, f"pair_{keys[ia]}_{keys[ib]}", d_pair))

    # Coverage audit against any provided corners
    coverage_gap = False
    best_cos = 0.0
    min_provided_lin: float | None = None
    norm_star = float(np.linalg.norm(delta_star))
    if provided_corner_list := list(provided_corners or []):
        for pc in provided_corner_list:
            d_prov = np.array(
                [float(pc.get(k, nominal_params[k])) - float(nominal_params[k]) for k in keys],
                dtype=np.float64,
            )
            m_prov = float(nominal_margin + np.dot(grad_vec, d_prov))
            if min_provided_lin is None or m_prov < min_provided_lin:
                min_provided_lin = m_prov
            n_prov = float(np.linalg.norm(d_prov))
            if n_prov > 1e-15 and norm_star > 1e-15:
                cos_val = float(np.dot(d_prov, delta_star) / (n_prov * norm_star))
                best_cos = max(best_cos, cos_val)
        if best_cos < cosine_tol and (
            min_provided_lin is None or pred_worst < min_provided_lin - gap_tol
        ):
            coverage_gap = True

    return {
        "diagnostic_code": "CORNER_COVERAGE_GAP" if coverage_gap else "CORNER_COVERAGE_OK",
        "coverage_gap": coverage_gap,
        "best_cosine_similarity": round(best_cos, 6),
        "predicted_worst_margin": round(pred_worst, 8),
        "min_provided_linear_margin": (
            round(min_provided_lin, 8) if min_provided_lin is not None else None
        ),
        "wcc_params": recs[0]["params"],
        "recommended_corners": recs,
    }


def _log_diag_gaussian_pdf(
    x: np.ndarray, mean: np.ndarray, std: np.ndarray
) -> np.ndarray:
    z = (x - mean) / std
    return np.asarray(
        -0.5 * np.sum(z * z + 2.0 * np.log(std) + math.log(2.0 * math.pi), axis=1),
        dtype=np.float64,
    )


def estimate_yield_importance_sampling(
    margins_fn: Callable[[np.ndarray], np.ndarray],
    *,
    nominal_mean: np.ndarray,
    nominal_std: np.ndarray,
    proposal_mean: np.ndarray,
    proposal_std: np.ndarray,
    n_samples: int = 500,
    seed: int = 0,
    ess_warn_ratio: float = 0.1,
) -> dict[str, Any]:
    """Deterministic Importance Sampling failure-probability estimator with Kish ESS guard."""
    rng = np.random.default_rng(seed)
    mu0 = np.asarray(nominal_mean, dtype=np.float64)
    sd0 = np.asarray(nominal_std, dtype=np.float64)
    muq = np.asarray(proposal_mean, dtype=np.float64)
    sdq = np.asarray(proposal_std, dtype=np.float64)

    x = rng.normal(loc=muq, scale=sdq, size=(n_samples, mu0.size))
    log_w = _log_diag_gaussian_pdf(x, mu0, sd0) - _log_diag_gaussian_pdf(x, muq, sdq)
    w = np.exp(np.clip(log_w, -700.0, 700.0))
    w_sum = float(np.sum(w))
    w_sq_sum = float(np.sum(w * w))
    ess = (w_sum * w_sum) / max(w_sq_sum, 1e-30)
    ess_ratio = ess / max(n_samples, 1)

    margins = np.asarray(margins_fn(x), dtype=np.float64)
    fail_ind = (margins < 0.0).astype(np.float64)
    # Unbiased IS estimator: (1/N) * sum(w_i * I(m_i < 0)).
    pf_is = float(np.mean(w * fail_ind))
    return {
        "pf_estimate": round(pf_is, 10),
        "yield_estimate": round(1.0 - pf_is, 10),
        "n_samples": int(n_samples),
        "ess": round(ess, 4),
        "ess_ratio": round(ess_ratio, 6),
        "ess_collapsed": bool(ess_ratio < ess_warn_ratio),
    }


def estimate_yield_subset_simulation(
    margins_fn: Callable[[np.ndarray], np.ndarray],
    *,
    nominal_mean: np.ndarray,
    nominal_std: np.ndarray,
    n_per_level: int = 200,
    p0: float = 0.1,
    max_levels: int = 8,
    seed: int = 0,
) -> dict[str, Any]:
    """Deterministic Au & Beck (2001) Subset Simulation for rare-event failure probability."""
    rng = np.random.default_rng(seed)
    mu = np.asarray(nominal_mean, dtype=np.float64)
    sd = np.asarray(nominal_std, dtype=np.float64)
    d = int(mu.size)

    u = rng.normal(0.0, 1.0, size=(n_per_level, d))
    g = np.asarray(margins_fn(mu + sd * u), dtype=np.float64)
    n_evals = int(n_per_level)

    levels: list[float] = []
    level_probs: list[float] = []
    pf_prod = 1.0

    for _lvl in range(max_levels):
        k_keep = max(1, int(round(p0 * n_per_level)))
        order = np.argsort(g)
        b_lvl = float(g[order[k_keep - 1]])
        if b_lvl <= 0.0:
            p_last = float(np.mean(g < 0.0))
            levels.append(0.0)
            level_probs.append(round(p_last, 8))
            pf_prod *= p_last
            break
        levels.append(round(b_lvl, 8))
        p_curr = float(k_keep / n_per_level)
        level_probs.append(round(p_curr, 8))
        pf_prod *= p_curr

        # Seed chains from lowest-margin samples in standard normal space.
        seeds_u = u[order[:k_keep]]
        seeds_g = g[order[:k_keep]]
        n_per_chain = max(1, int(math.ceil(n_per_level / k_keep)))
        new_u: list[np.ndarray] = []
        new_g: list[float] = []
        for c_idx in range(k_keep):
            cur_u = seeds_u[c_idx].copy()
            cur_g = float(seeds_g[c_idx])
            new_u.append(cur_u.copy())
            new_g.append(cur_g)
            for _step in range(n_per_chain - 1):
                if len(new_u) >= n_per_level:
                    break
                cand_u = rng.normal(loc=0.5 * cur_u, scale=math.sqrt(1.0 - 0.25))
                # OU/Crank-Nicolson proposal already preserves N(0,I) with acceptance ratio = 1.
                cand_g = float(np.asarray(margins_fn((mu + sd * cand_u)[None, :]))[0])
                n_evals += 1
                if cand_g <= b_lvl:
                    cur_u = cand_u
                    cur_g = cand_g
                new_u.append(cur_u.copy())
                new_g.append(cur_g)
        u = np.asarray(new_u[:n_per_level], dtype=np.float64)
        g = np.asarray(new_g[:n_per_level], dtype=np.float64)

    return {
        "pf_estimate": round(float(pf_prod), 10),
        "yield_estimate": round(float(1.0 - pf_prod), 10),
        "levels": levels,
        "level_probs": level_probs,
        "n_evals": n_evals,
    }


def compute_split_conformal_margin_bound(
    cal_true_margins: Sequence[float],
    cal_pred_margins: Sequence[float],
    pred_margin: float,
    *,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Finite-sample Split Conformal Prediction lower bound on predicted margin."""
    y_true = np.asarray(cal_true_margins, dtype=np.float64)
    y_pred = np.asarray(cal_pred_margins, dtype=np.float64)
    if y_true.ndim != 1 or y_true.size == 0 or y_true.shape != y_pred.shape:
        raise ValueError("Calibration arrays must be non-empty 1D arrays of equal shape.")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha!r}")

    residuals = np.sort(np.abs(y_true - y_pred))
    n_cal = int(residuals.size)
    k_rank = int(math.ceil((n_cal + 1) * (1.0 - alpha)))
    q_idx = min(max(k_rank - 1, 0), n_cal - 1)
    q_alpha = float(residuals[q_idx])
    lower = float(pred_margin - q_alpha)
    return {
        "q_alpha": round(q_alpha, 8),
        "predicted_margin": round(float(pred_margin), 8),
        "lower_margin_bound": round(lower, 8),
        "coverage_target": round(1.0 - alpha, 6),
        "n_cal": n_cal,
    }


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
