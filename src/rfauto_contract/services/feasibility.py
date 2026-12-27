"""Honest per-rule pre-flight physical feasibility checks & constraint-relaxation hints.

Evaluates 4 canonical single-bound analytical limits independently (Bode-Fano,
Chu-Harrington, Cohn finite-Qu filter loss, and Friis noise floor) without claiming
a synthetic 4D coupled polytope proof.
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np

from rfauto_contract.bounds.analytical_bounds import (
    compute_chu_q,
    compute_cohn_il_db,
    compute_friis_nf_db,
    compute_max_fbw,
    compute_passive_loss_noise_factor,
)
from rfauto_contract.bounds.bode_fano import compute_bode_fano_min_gamma
from rfauto_contract.core.enums import CheckStatus
from rfauto_contract.core.units import linear_power_to_db
from rfauto_contract.reporters.feasibility_report import (
    render_feasibility_html as render_feasibility_html,
)
from rfauto_contract.reporters.feasibility_report import (
    render_feasibility_markdown as render_feasibility_markdown,
)

_REF_LNA_NF_DB = 1.0
_REF_LNA_GAIN_DB = 16.0
_REF_MATCH_GAMMA = 10.0 ** (-10.0 / 20.0)  # VSWR ~ 1.92 (-10 dB return loss)


def _normalize_prior_points(
    prior_points: list[dict[str, Any]] | None = None,
    spec_targets: dict[str, Any] | list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Normalize explicit prior_points and/or spec_targets.json entries."""
    raw_items: list[dict[str, Any]] = [
        pt for pt in (prior_points or []) if isinstance(pt, dict)
    ]
    if isinstance(spec_targets, dict):
        for key in ("prior_points", "targets", "pareto_points", "specs"):
            cand = spec_targets.get(key)
            if isinstance(cand, list):
                raw_items.extend(p for p in cand if isinstance(p, dict))
                break
        else:
            if any(k in spec_targets for k in ("f_ghz", "bw_frac", "fbw", "il_db", "rl_db")):
                raw_items.append(spec_targets)
    elif isinstance(spec_targets, list):
        raw_items.extend(p for p in spec_targets if isinstance(p, dict))

    cleaned: list[dict[str, Any]] = []
    for pt in raw_items:
        bw = pt.get("bw_frac") if pt.get("bw_frac") is not None else pt.get("fbw")
        ka_val = pt.get("ka")
        cleaned.append(
            {
                "label": str(pt.get("label") or pt.get("name") or "prior"),
                "f_ghz": float(pt["f_ghz"]) if pt.get("f_ghz") is not None else None,
                "bw_frac": float(bw) if bw is not None else None,
                "il_db": float(pt["il_db"]) if pt.get("il_db") is not None else None,
                "rl_db": float(pt["rl_db"]) if pt.get("rl_db") is not None else None,
                "ka": float(ka_val) if ka_val is not None else None,
                "physics_verified": pt.get("physics_verified"),
            }
        )
    return cleaned


def _solve_min_ka_for_fbw(target_fbw: float, *, efficiency: float = 0.9) -> float:
    """Invert McLean Q + exact RLC FBW via monotonic bisection."""
    lo, hi = 0.05, 5.0
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        q_chu = compute_chu_q(mid, dual_mode=False)
        fbw_mid = compute_max_fbw(
            q_chu, efficiency=efficiency, max_gamma=_REF_MATCH_GAMMA, matching_stages="none"
        )
        if fbw_mid >= target_fbw:
            hi = mid
        else:
            lo = mid
    return float(0.5 * (lo + hi))


def compute_feasibility_map(
    *,
    f_ghz: float,
    bw_frac: float,
    er: float | None = None,
    loss_budget_db: float | None = None,
    prior_points: list[dict[str, Any]] | None = None,
    spec_targets: dict[str, Any] | list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute honest per-rule single-bound pre-flight feasibility checks."""
    if not math.isfinite(f_ghz) or f_ghz <= 0.0:
        raise ValueError(f"f_ghz must be finite and > 0, got {f_ghz!r}")
    if not math.isfinite(bw_frac) or not (0.0 < bw_frac < 1.5):
        raise ValueError(f"bw_frac must be in (0, 1.5), got {bw_frac!r}")
    if er is not None and (not math.isfinite(er) or er < 1.0):
        raise ValueError(f"er must be finite and >= 1.0, got {er!r}")
    if loss_budget_db is not None and (not math.isfinite(loss_budget_db) or loss_budget_db < 0.0):
        raise ValueError(f"loss_budget_db must be finite and >= 0, got {loss_budget_db!r}")

    f0_hz = f_ghz * 1.0e9
    f_low_hz = f0_hz * (1.0 - 0.5 * bw_frac)
    f_high_hz = f0_hz * (1.0 + 0.5 * bw_frac)
    if f_low_hz <= 0.0:
        raise ValueError(f"Fractional bandwidth bw_frac={bw_frac} yields non-positive f_low.")

    # 1. Bode-Fano canonical parallel RC reference load (RC = 1 / w0).
    r_ref = 50.0
    c_ref = 1.0 / (2.0 * math.pi * f0_hz * r_ref)
    gamma_min = compute_bode_fano_min_gamma(
        "parallel_rc",
        r_ohm=r_ref,
        f_low_hz=f_low_hz,
        f_high_hz=f_high_hz,
        c_f=c_ref,
    )
    rl_ceiling_db = -20.0 * math.log10(max(gamma_min, 1e-12))
    bf_score = max(0.0, min(1.0, rl_ceiling_db / 30.0))

    # 2. Chu-Harrington small-antenna bound (minimum ka needed for target bw_frac at eta=0.9).
    q_chu_half = compute_chu_q(0.5, dual_mode=False)
    max_fbw_ka05 = compute_max_fbw(
        q_chu_half, efficiency=0.9, max_gamma=_REF_MATCH_GAMMA, matching_stages="none"
    )
    min_ka_req = _solve_min_ka_for_fbw(bw_frac, efficiency=0.9)
    chu_score = max(0.0, min(1.0, 1.0 - (min_ka_req - 0.25) / 1.75))

    # 3. Cohn narrowband finite-Qu filter insertion loss (valid only for FBW <= 0.15).
    qu_ref = 200.0 if er is None else max(80.0, 260.0 / math.sqrt(er / 2.2))
    cohn_entry: dict[str, Any]
    if bw_frac <= 0.15:
        il_ord3 = compute_cohn_il_db(
            3, fbw=bw_frac, qu=qu_ref, prototype="chebyshev", ripple_db=0.1
        )
        il_ord5 = compute_cohn_il_db(
            5, fbw=bw_frac, qu=qu_ref, prototype="chebyshev", ripple_db=0.1
        )
        if loss_budget_db is not None:
            margin_db = loss_budget_db - il_ord3
            cohn_status = "PASS" if margin_db >= 0.0 else "FAIL"
            cohn_score = max(0.0, min(1.0, 0.5 + margin_db / max(loss_budget_db, 1.0)))
        else:
            margin_db = None
            cohn_status = "PASS" if il_ord3 <= 3.0 else "WARN"
            cohn_score = max(0.0, min(1.0, 1.0 - il_ord3 / 6.0))
        cohn_entry = {
            "status": cohn_status,
            "qu_assumed": round(qu_ref, 1),
            "il_order3_db": round(il_ord3, 3),
            "il_order5_db": round(il_ord5, 3),
            "loss_budget_db": loss_budget_db,
            "margin_order3_db": round(margin_db, 3) if margin_db is not None else None,
            "score": round(cohn_score, 3),
            "derived": True,
            "provenance": "bounds.cohn_filter_loss (Chebyshev 0.1 dB, FBW <= 0.15)",
        }
        pre_loss_for_friis = loss_budget_db if loss_budget_db is not None else il_ord3
    else:
        cohn_entry = {
            "status": "OUT_OF_SCOPE",
            "reason": f"bw_frac={bw_frac:.3f} > 0.15 exceeds Cohn narrowband scope.",
            "qu_assumed": round(qu_ref, 1),
            "il_order3_db": None,
            "il_order5_db": None,
            "loss_budget_db": loss_budget_db,
            "margin_order3_db": None,
            "score": 0.5,
            "derived": True,
            "provenance": "bounds.cohn_filter_loss",
        }
        pre_loss_for_friis = loss_budget_db if loss_budget_db is not None else 0.5

    # 4. Friis thermal noise floor with passive pre-loss + reference 1.0 dB LNA stage.
    f_pre = compute_passive_loss_noise_factor(pre_loss_for_friis, physical_temp_k=290.0)
    pre_nf_db = linear_power_to_db(f_pre)
    nf_floor_db = compute_friis_nf_db(
        [(pre_nf_db, -pre_loss_for_friis), (_REF_LNA_NF_DB, _REF_LNA_GAIN_DB)]
    )
    friis_score = max(0.0, min(1.0, 1.0 - (nf_floor_db - 1.0) / 6.0))

    priors_clean = _normalize_prior_points(prior_points, spec_targets)
    axes = {
        "bode_fano": {
            "status": "PASS" if rl_ceiling_db >= 10.0 else "WARN",
            "min_gamma": round(gamma_min, 5),
            "rl_ceiling_db": round(rl_ceiling_db, 2),
            "score": round(bf_score, 3),
            "derived": True,
            "provenance": "bounds.bode_fano_canonical (parallel RC, R=50 Ohm, RC=1/w0)",
        },
        "chu_harrington": {
            "status": "PASS" if min_ka_req <= 1.2 else "WARN",
            "max_fbw_at_ka_0p5": round(max_fbw_ka05, 4),
            "min_ka_required": round(min_ka_req, 3),
            "score": round(chu_score, 3),
            "derived": True,
            "provenance": "bounds.chu_harrington (McLean Q, eta=0.9, RL>=10 dB)",
        },
        "cohn_loss": cohn_entry,
        "friis_noise": {
            "status": "PASS" if nf_floor_db <= 4.0 else "WARN",
            "pre_loss_db": round(pre_loss_for_friis, 3),
            "ref_lna_nf_db": _REF_LNA_NF_DB,
            "system_nf_floor_db": round(nf_floor_db, 3),
            "score": round(friis_score, 3),
            "derived": True,
            "provenance": "bounds.friis_noise (T=290 K + 1.0 dB / 16 dB ref LNA)",
        },
    }
    any_fail = any(ax["status"] == "FAIL" for ax in axes.values())
    result: dict[str, Any] = {
        "schema_version": "1.0",
        "derived": True,
        "not_a_solver_result": True,
        "mode": "per_rule_single_bound",
        "feasible": not any_fail,
        "inputs": {
            "f_ghz": round(f_ghz, 6),
            "bw_frac": round(bw_frac, 6),
            "f_low_ghz": round(f_low_hz / 1.0e9, 6),
            "f_high_ghz": round(f_high_hz / 1.0e9, 6),
            "er": er,
            "loss_budget_db": loss_budget_db,
        },
        "axes": axes,
        "prior_points": priors_clean,
    }
    result["minimal_relaxations"] = compute_minimal_relaxations(result)
    json.dumps(result, allow_nan=False)
    return result


def compute_minimal_relaxations(feas_result: dict[str, Any]) -> list[dict[str, Any]]:
    """Return ranked analytical single- and pair-parameter relaxation hints."""
    inp = feas_result.get("inputs") or {}
    axes = feas_result.get("axes") or {}

    f_ghz = float(inp.get("f_ghz", 3.5))
    bw_frac = float(inp.get("bw_frac", 0.06))
    er = inp.get("er")
    loss_budget_db = inp.get("loss_budget_db")
    f0_hz = f_ghz * 1.0e9
    qu_ref = 200.0 if er is None else max(80.0, 260.0 / math.sqrt(float(er) / 2.2))

    cohn = axes.get("cohn_loss") or {}
    bf = axes.get("bode_fano") or {}
    chu = axes.get("chu_harrington") or {}
    friis = axes.get("friis_noise") or {}

    violated = [
        name
        for name, cond in (
            ("cohn_loss", cohn.get("status") == "FAIL"),
            ("bode_fano", bf.get("status") == "WARN"),
            ("chu_harrington", chu.get("status") == "WARN"),
            ("friis_noise", friis.get("status") == "WARN"),
        )
        if cond
    ]
    if not violated:
        return []

    relaxations: list[dict[str, Any]] = []
    il_ord3 = cohn.get("il_order3_db")
    if (
        loss_budget_db is not None
        and il_ord3 is not None
        and float(loss_budget_db) < float(il_ord3)
    ):
        cur_lb = float(loss_budget_db)
        req_lb = round(float(il_ord3) + 0.1, 3)
        delta_pct = round(100.0 * (req_lb - cur_lb) / max(cur_lb, 0.1), 1)
        relaxations.append(
            {
                "kind": "single",
                "conflict_core": sorted(set(violated)),
                "changes": {"loss_budget_db": {"from": round(cur_lb, 3), "to": req_lb}},
                "normalized_cost": round((req_lb - cur_lb) / max(cur_lb, 0.5), 4),
                "summary": (
                    f"Raise loss_budget_db from {cur_lb:.2f} dB to {req_lb:.2f} dB "
                    f"(+{delta_pct}%) to clear 3rd-order Cohn IL floor ({float(il_ord3):.2f} dB)."
                ),
            }
        )
        if bw_frac <= 0.15:
            for cand_bw in np.linspace(bw_frac + 0.005, 0.15, 60):
                cand_il = compute_cohn_il_db(
                    3, fbw=float(cand_bw), qu=qu_ref, prototype="chebyshev", ripple_db=0.1
                )
                if cand_il <= cur_lb:
                    req_bw = round(float(cand_bw), 4)
                    relaxations.append(
                        {
                            "kind": "single",
                            "conflict_core": ["cohn_loss", "loss_budget"],
                            "changes": {"bw_frac": {"from": round(bw_frac, 4), "to": req_bw}},
                            "normalized_cost": round((req_bw - bw_frac) / max(bw_frac, 0.01), 4),
                            "summary": (
                                f"Widen bw_frac from {bw_frac:.4f} to {req_bw:.4f} "
                                f"so 3rd-order Cohn IL drops to <= {cur_lb:.2f} dB "
                                f"at Qu={qu_ref:.0f}."
                            ),
                        }
                    )
                    break
        if cur_lb > 0.05:
            req_qu = round(qu_ref * (float(il_ord3) / cur_lb) * 1.05, 1)
            relaxations.append(
                {
                    "kind": "single",
                    "conflict_core": ["cohn_loss", "loss_budget"],
                    "changes": {"qu_ref": {"from": round(qu_ref, 1), "to": req_qu}},
                    "normalized_cost": round((req_qu - qu_ref) / max(qu_ref, 1.0), 4),
                    "summary": (
                        f"Increase resonator unloaded Q_u from {qu_ref:.0f} to {req_qu:.0f} "
                        f"to meet {cur_lb:.2f} dB loss budget."
                    ),
                }
            )
        if chu.get("min_ka_required") is not None and bw_frac <= 0.15:
            mid_bw = round(min(0.15, bw_frac * 1.35), 4)
            il_mid = compute_cohn_il_db(
                3, fbw=mid_bw, qu=qu_ref, prototype="chebyshev", ripple_db=0.1
            )
            new_lb = round(max(cur_lb, il_mid + 0.05), 3)
            new_ka = round(_solve_min_ka_for_fbw(mid_bw, efficiency=0.9), 3)
            pair_cost = (
                abs(mid_bw - bw_frac) / max(bw_frac, 0.01)
                + abs(new_lb - cur_lb) / max(cur_lb, 0.5)
            )
            relaxations.append(
                {
                    "kind": "pair",
                    "conflict_core": sorted(set(violated)),
                    "changes": {
                        "bw_frac": {"from": round(bw_frac, 4), "to": mid_bw},
                        "loss_budget_db": {"from": round(cur_lb, 3), "to": new_lb},
                        "implied_min_ka": new_ka,
                    },
                    "normalized_cost": round(pair_cost, 4),
                    "summary": (
                        f"Jointly relax bw_frac ({bw_frac:.4f} -> {mid_bw:.4f}) and "
                        f"loss_budget_db ({cur_lb:.2f} -> {new_lb:.2f} dB; min ka={new_ka:.3f})."
                    ),
                }
            )

    rl_ceil = bf.get("rl_ceiling_db")
    if rl_ceil is not None and float(rl_ceil) < 10.0:
        r_ref = 50.0
        c_ref = 1.0 / (2.0 * math.pi * f0_hz * r_ref)
        for frac in np.linspace(bw_frac * 0.95, max(0.01, bw_frac * 0.1), 40):
            g_m = compute_bode_fano_min_gamma(
                "parallel_rc",
                r_ohm=r_ref,
                f_low_hz=f0_hz * (1.0 - 0.5 * float(frac)),
                f_high_hz=f0_hz * (1.0 + 0.5 * float(frac)),
                c_f=c_ref,
            )
            rl_m = -20.0 * math.log10(max(g_m, 1e-12))
            if rl_m >= 10.0:
                req_bw = round(float(frac), 4)
                relaxations.append(
                    {
                        "kind": "single",
                        "conflict_core": ["bode_fano"],
                        "changes": {"bw_frac": {"from": round(bw_frac, 4), "to": req_bw}},
                        "normalized_cost": round(abs(bw_frac - req_bw) / max(bw_frac, 0.01), 4),
                        "summary": (
                            f"Narrow bw_frac from {bw_frac:.4f} to {req_bw:.4f} "
                            f"to lift Bode-Fano RL ceiling ({float(rl_ceil):.2f} dB -> >= 10 dB)."
                        ),
                    }
                )
                break

    relaxations.sort(key=lambda r: float(r["normalized_cost"]))
    return relaxations


def compute_report_muc_relaxations(results: list[Any]) -> list[dict[str, Any]]:
    """Build structured constraint-relaxation hints from failed pre-flight bound CheckResults."""
    relaxations: list[dict[str, Any]] = []
    failed_bounds = [
        r
        for r in results
        if getattr(r, "category", None) in ("bound", "bounds")
        and getattr(r, "status", None) == CheckStatus.FAIL
    ]
    for r in failed_bounds:
        margin = getattr(r, "margin", None)
        deficit = round(abs(float(margin)), 6) if margin is not None else None
        units = str(getattr(r, "units", "") or "")
        measured = getattr(r, "measured", None)
        limit = getattr(r, "limit", None)
        relaxations.append(
            {
                "kind": "single",
                "conflict_core": [str(r.rule_id)],
                "measured": measured,
                "limit": limit,
                "deficit": deficit,
                "units": units,
                "summary": (
                    f"Relax {r.rule_id} target by at least {deficit} {units} "
                    f"(measured={measured}, limit={limit})."
                    if deficit is not None
                    else str(r.remediation_hint or r.message)
                ),
            }
        )
    if len(failed_bounds) >= 2:
        relaxations.append(
            {
                "kind": "pair",
                "conflict_core": [str(r.rule_id) for r in failed_bounds],
                "summary": (
                    f"{len(failed_bounds)} coupled bounds failed simultaneously "
                    f"({', '.join(str(r.rule_id) for r in failed_bounds)}); "
                    "apply the listed single-bound relaxations together to restore feasibility."
                ),
            }
        )
    return relaxations
