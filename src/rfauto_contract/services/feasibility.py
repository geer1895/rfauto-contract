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


def _opt_finite_float(raw: Any) -> tuple[float | None, bool]:
    """Return (float_or_none, is_bad_nonfinite)."""
    if raw is None:
        return None, False
    if isinstance(raw, bool):
        return None, True
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None, True
    if not math.isfinite(val):
        return None, True
    return val, False


def _normalize_prior_points(
    prior_points: list[dict[str, Any]] | None = None,
    spec_targets: dict[str, Any] | list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Normalize explicit prior_points and/or spec_targets.json entries."""
    tagged_items: list[tuple[str, dict[str, Any]]] = [
        ("prior_point", pt) for pt in (prior_points or []) if isinstance(pt, dict)
    ]
    _target_keys = (
        "f_ghz",
        "bw_frac",
        "fbw",
        "il_db",
        "s21_min_db",
        "rl_db",
        "s11_max_db",
        "nf_db",
        "ka",
        "order",
    )
    if isinstance(spec_targets, dict):
        list_keys = ("prior_points", "targets", "pareto_points", "specs")
        for key in list_keys:
            cand = spec_targets.get(key)
            if isinstance(cand, list):
                src = "prior_point" if key == "prior_points" else "spec_target"
                tagged_items.extend((src, p) for p in cand if isinstance(p, dict))
        if any(k in spec_targets for k in _target_keys):
            tagged_items.append(("spec_target", spec_targets))
    elif isinstance(spec_targets, list):
        tagged_items.extend(("spec_target", p) for p in spec_targets if isinstance(p, dict))

    cleaned: list[dict[str, Any]] = []
    for source, pt in tagged_items:
        raw_bw = pt.get("bw_frac") if pt.get("bw_frac") is not None else pt.get("fbw")
        f_val, f_bad = _opt_finite_float(pt.get("f_ghz"))
        bw_val, bw_bad = _opt_finite_float(raw_bw)
        il_val, il_bad = _opt_finite_float(pt.get("il_db"))
        s21_val, s21_bad = _opt_finite_float(pt.get("s21_min_db"))
        rl_val, rl_bad = _opt_finite_float(pt.get("rl_db"))
        s11_val, s11_bad = _opt_finite_float(pt.get("s11_max_db"))
        nf_val, nf_bad = _opt_finite_float(pt.get("nf_db"))
        ka_val, ka_bad = _opt_finite_float(pt.get("ka"))
        bad_fields = [
            name
            for name, bad in (
                ("f_ghz", f_bad),
                ("bw_frac", bw_bad),
                ("il_db", il_bad),
                ("s21_min_db", s21_bad),
                ("rl_db", rl_bad),
                ("s11_max_db", s11_bad),
                ("nf_db", nf_bad),
                ("ka", ka_bad),
            )
            if bad
        ]
        order_val: int | None = None
        raw_order = pt.get("order")
        if raw_order is not None:
            if isinstance(raw_order, bool):
                bad_fields.append("order")
            else:
                try:
                    cand_ord = int(raw_order)
                    if isinstance(raw_order, float) and (
                        not math.isfinite(raw_order) or raw_order != cand_ord
                    ):
                        bad_fields.append("order")
                    elif cand_ord >= 1:
                        order_val = cand_ord
                    else:
                        bad_fields.append("order")
                except (TypeError, ValueError):
                    bad_fields.append("order")
        entry: dict[str, Any] = {
            "label": str(pt.get("label") or pt.get("name") or source),
            "source": source,
            "f_ghz": f_val,
            "bw_frac": bw_val,
            "il_db": il_val,
            "s21_min_db": s21_val,
            "rl_db": rl_val,
            "s11_max_db": s11_val,
            "nf_db": nf_val,
            "ka": ka_val,
            "order": order_val,
            "physics_verified": pt.get("physics_verified"),
        }
        if bad_fields:
            entry["_invalid_fields"] = bad_fields
        cleaned.append(entry)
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


def _evaluate_targets_against_axes(
    entries: list[dict[str, Any]],
    *,
    f_ghz: float,
    bw_frac: float,
    qu_ref: float,
    rl_ceiling_db: float,
    min_ka_req: float,
    cohn_il_order3_db: float | None,
    nf_floor_db: float,
) -> list[dict[str, Any]]:
    """Compare declared spec_targets / prior_points directly against the 4 physical bounds."""
    reasons: list[dict[str, Any]] = []
    f0_hz = f_ghz * 1.0e9
    r_ref = 50.0
    c_ref = 1.0 / (2.0 * math.pi * f0_hz * r_ref)

    for entry in entries:
        label = str(entry.get("label") or "target")
        source = str(entry.get("source") or "spec_target")
        inv_fields = entry.get("_invalid_fields") or []
        for fld in inv_fields:
            reasons.append(
                {
                    "axis": "input",
                    "reason_code": "NON_FINITE_TARGET",
                    "source": source,
                    "label": label,
                    "field": fld,
                    "target_value": None,
                    "bound_value": None,
                    "message": f"{label}: field {fld!r} is non-finite or non-numeric.",
                }
            )

        t_f_raw = entry.get("f_ghz")
        if t_f_raw is not None and float(t_f_raw) <= 0.0:
            reasons.append(
                {
                    "axis": "input",
                    "reason_code": "INVALID_F_GHZ",
                    "source": source,
                    "label": label,
                    "field": "f_ghz",
                    "target_value": round(float(t_f_raw), 6),
                    "bound_value": 0.0,
                    "message": f"{label}: f_ghz={t_f_raw} must be > 0.",
                }
            )

        t_bw_raw = entry.get("bw_frac")
        t_bw_val: float | None = float(t_bw_raw) if t_bw_raw is not None else None
        use_t_bw = t_bw_val is not None and source == "spec_target" and 0.0 < t_bw_val < 1.5
        use_wider_prior_bw = (
            t_bw_val is not None
            and source == "prior_point"
            and bw_frac < t_bw_val < 1.5
        )
        if t_bw_val is not None and not (0.0 < t_bw_val < 1.5):
            reasons.append(
                {
                    "axis": "chu_harrington",
                    "reason_code": "INVALID_BW_FRAC",
                    "source": source,
                    "label": label,
                    "field": "bw_frac",
                    "target_value": round(t_bw_val, 6),
                    "bound_value": None,
                    "message": f"{label}: bw_frac={t_bw_val} must be in (0, 1.5).",
                }
            )

        # 1. Bode-Fano return loss ceiling (rl_db / s11_max_db).
        rl_checks: list[tuple[str, float]] = []
        if entry.get("rl_db") is not None:
            rl_checks.append(("rl_db", float(entry["rl_db"])))
        if entry.get("s11_max_db") is not None:
            rl_checks.append(("s11_max_db", -float(entry["s11_max_db"])))
        if rl_checks:
            eff_rl_ceil = rl_ceiling_db
            if (use_t_bw or use_wider_prior_bw) and t_bw_val is not None and t_bw_val != bw_frac:
                t_f_lo = f0_hz * (1.0 - 0.5 * t_bw_val)
                t_f_hi = f0_hz * (1.0 + 0.5 * t_bw_val)
                if t_f_lo > 0.0:
                    t_gamma = compute_bode_fano_min_gamma(
                        "parallel_rc",
                        r_ohm=r_ref,
                        f_low_hz=t_f_lo,
                        f_high_hz=t_f_hi,
                        c_f=c_ref,
                    )
                    eff_rl_ceil = min(
                        eff_rl_ceil, -20.0 * math.log10(max(t_gamma, 1e-12))
                    )
            for field_name, rl_req in rl_checks:
                if rl_req < 0.0:
                    reasons.append(
                        {
                            "axis": "bode_fano",
                            "reason_code": "RL_NEGATIVE_NON_PASSIVE",
                            "source": source,
                            "label": label,
                            "field": field_name,
                            "target_value": round(rl_req, 3),
                            "bound_value": 0.0,
                            "message": (
                                f"{label}: required RL={rl_req:.2f} dB < 0 dB "
                                "implies |S11| > 1 (non-passive reflection gain)."
                            ),
                        }
                    )
                elif rl_req >= 240.0 and eff_rl_ceil >= 240.0:
                    reasons.append(
                        {
                            "axis": "bode_fano",
                            "reason_code": "RL_EXCEEDS_BODE_FANO_CEILING",
                            "source": source,
                            "label": label,
                            "field": field_name,
                            "target_value": round(rl_req, 3),
                            "bound_value": round(eff_rl_ceil, 2),
                            "message": (
                                f"{label}: required RL={rl_req:.2f} dB hits/exceeds "
                                f"Bode-Fano ceiling ({eff_rl_ceil:.2f} dB)."
                            ),
                        }
                    )
                elif rl_req > eff_rl_ceil:
                    reasons.append(
                        {
                            "axis": "bode_fano",
                            "reason_code": "RL_EXCEEDS_BODE_FANO_CEILING",
                            "source": source,
                            "label": label,
                            "field": field_name,
                            "target_value": round(rl_req, 3),
                            "bound_value": round(eff_rl_ceil, 2),
                            "message": (
                                f"{label}: required RL={rl_req:.2f} dB exceeds "
                                f"Bode-Fano ceiling ({eff_rl_ceil:.2f} dB)."
                            ),
                        }
                    )

        # 2. Cohn finite-Qu filter insertion loss floor (il_db / s21_min_db).
        il_checks: list[tuple[str, float]] = []
        if entry.get("il_db") is not None:
            il_checks.append(("il_db", float(entry["il_db"])))
        if entry.get("s21_min_db") is not None:
            il_checks.append(("s21_min_db", -float(entry["s21_min_db"])))
        if il_checks:
            eff_bw_il = t_bw_val if (use_t_bw and t_bw_val is not None) else bw_frac
            ord_req = entry.get("order")
            if eff_bw_il > 0.15:
                # Target fractional bandwidth exceeds Cohn narrowband scope (FBW <= 0.15);
                # keep passive IL >= 0 dB check below, but never inherit query's Cohn floor.
                il_floor: float | None = None
            elif ord_req is not None or use_t_bw:
                il_floor = compute_cohn_il_db(
                    int(ord_req or 3),
                    fbw=eff_bw_il,
                    qu=qu_ref,
                    prototype="chebyshev",
                    ripple_db=0.1,
                )
            else:
                il_floor = cohn_il_order3_db
            for field_name, il_req in il_checks:
                if il_req < 0.0:
                    reasons.append(
                        {
                            "axis": "cohn_loss",
                            "reason_code": "IL_NEGATIVE_NON_PASSIVE",
                            "source": source,
                            "label": label,
                            "field": field_name,
                            "target_value": round(il_req, 3),
                            "bound_value": 0.0,
                            "message": (
                                f"{label}: required IL={il_req:.3f} dB < 0 dB "
                                "implies net power gain (non-passive)."
                            ),
                        }
                    )
                elif il_floor is not None and il_req < float(il_floor):
                    reasons.append(
                        {
                            "axis": "cohn_loss",
                            "reason_code": "IL_BELOW_COHN_FLOOR",
                            "source": source,
                            "label": label,
                            "field": field_name,
                            "target_value": round(il_req, 3),
                            "bound_value": round(float(il_floor), 3),
                            "message": (
                                f"{label}: required IL={il_req:.3f} dB is below "
                                f"Cohn finite-Qu floor ({float(il_floor):.3f} dB)."
                            ),
                        }
                    )

        # 3. Friis thermal noise figure floor (nf_db).
        if entry.get("nf_db") is not None:
            nf_req = float(entry["nf_db"])
            if nf_req < 0.0:
                reasons.append(
                    {
                        "axis": "friis_noise",
                        "reason_code": "NF_NEGATIVE_UNPHYSICAL",
                        "source": source,
                        "label": label,
                        "field": "nf_db",
                        "target_value": round(nf_req, 3),
                        "bound_value": 0.0,
                        "message": f"{label}: required NF={nf_req:.3f} dB < 0 dB is unphysical.",
                    }
                )
            elif nf_req < nf_floor_db:
                reasons.append(
                    {
                        "axis": "friis_noise",
                        "reason_code": "NF_BELOW_FRIIS_FLOOR",
                        "source": source,
                        "label": label,
                        "field": "nf_db",
                        "target_value": round(nf_req, 3),
                        "bound_value": round(nf_floor_db, 3),
                        "message": (
                            f"{label}: required NF={nf_req:.3f} dB is below "
                            f"Friis floor ({nf_floor_db:.3f} dB)."
                        ),
                    }
                )

        # 4. Chu-Harrington small-antenna electrical size bound (ka).
        if entry.get("ka") is not None:
            ka_req = float(entry["ka"])
            eff_ka_floor = (
                _solve_min_ka_for_fbw(t_bw_val, efficiency=0.9)
                if (use_t_bw and t_bw_val is not None and t_bw_val != bw_frac)
                else min_ka_req
            )
            if ka_req <= 0.0:
                reasons.append(
                    {
                        "axis": "chu_harrington",
                        "reason_code": "KA_NON_POSITIVE",
                        "source": source,
                        "label": label,
                        "field": "ka",
                        "target_value": round(ka_req, 3),
                        "bound_value": 0.0,
                        "message": f"{label}: electrical size ka={ka_req:.3f} must be > 0.",
                    }
                )
            elif ka_req < eff_ka_floor:
                reasons.append(
                    {
                        "axis": "chu_harrington",
                        "reason_code": "KA_BELOW_CHU_HARRINGTON_BOUND",
                        "source": source,
                        "label": label,
                        "field": "ka",
                        "target_value": round(ka_req, 3),
                        "bound_value": round(eff_ka_floor, 3),
                        "message": (
                            f"{label}: ka={ka_req:.3f} is below Chu-Harrington "
                            f"minimum ({eff_ka_floor:.3f}) for target bandwidth."
                        ),
                    }
                )

    return reasons


def compute_feasibility_map(
    *,
    f_ghz: float,
    bw_frac: float,
    er: float | None = None,
    loss_budget_db: float | None = None,
    prior_points: list[dict[str, Any]] | None = None,
    spec_targets: dict[str, Any] | list[dict[str, Any]] | None = None,
    strict: bool = False,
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
    target_reasons = _evaluate_targets_against_axes(
        priors_clean,
        f_ghz=f_ghz,
        bw_frac=bw_frac,
        qu_ref=qu_ref,
        rl_ceiling_db=rl_ceiling_db,
        min_ka_req=min_ka_req,
        cohn_il_order3_db=cohn_entry.get("il_order3_db"),
        nf_floor_db=nf_floor_db,
    )
    reasons: list[dict[str, Any]] = list(target_reasons)
    for tr in target_reasons:
        ax_name = str(tr.get("axis", ""))
        if ax_name in axes:
            axes[ax_name]["status"] = "FAIL"
            axes[ax_name].setdefault("target_violations", []).append(tr)

    any_fail = any(ax["status"] == "FAIL" for ax in axes.values()) or bool(target_reasons)
    if strict:
        for ax_name, ax_doc in axes.items():
            if ax_doc["status"] == "WARN":
                reasons.append(
                    {
                        "axis": ax_name,
                        "reason_code": "STRICT_WARN_ESCALATED",
                        "source": "strict_mode",
                        "label": ax_name,
                        "field": "status",
                        "target_value": "WARN",
                        "bound_value": "PASS",
                        "message": f"Axis {ax_name} returned WARN under strict=True.",
                    }
                )
    any_warn_strict = strict and any(ax["status"] == "WARN" for ax in axes.values())
    feasible = (not any_fail) and (not any_warn_strict)
    prior_warnings: list[str] = []
    unverified_prior_count = 0
    for pt in priors_clean:
        if pt.get("source") == "prior_point" and pt.get("physics_verified") is not True:
            unverified_prior_count += 1
            prior_warnings.append(
                f"Prior point {pt.get('label')!r} has physics_verified="
                f"{pt.get('physics_verified')!r} (unverified); treat derived feasibility "
                "guidance as advisory only."
            )
    result: dict[str, Any] = {
        "schema_version": "1.0",
        "derived": True,
        "not_a_solver_result": True,
        "mode": "per_rule_single_bound",
        "strict": bool(strict),
        "feasible": feasible,
        "reasons": reasons,
        "target_violations": target_reasons,
        "warnings": prior_warnings,
        "unverified_prior_count": unverified_prior_count,
        "inputs": {
            "f_ghz": round(f_ghz, 6),
            "bw_frac": round(bw_frac, 6),
            "f_low_ghz": round(f_low_hz / 1.0e9, 6),
            "f_high_ghz": round(f_high_hz / 1.0e9, 6),
            "er": er,
            "loss_budget_db": loss_budget_db,
        },
        "axes": axes,
        "prior_points": [
            {k: v for k, v in pt.items() if not k.startswith("_")} for pt in priors_clean
        ],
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
    target_violations = list(feas_result.get("target_violations") or [])
    if not violated and not target_violations:
        return []

    relaxations: list[dict[str, Any]] = []
    for tv in target_violations:
        t_val = tv.get("target_value")
        b_val = tv.get("bound_value")
        fld = str(tv.get("field") or "")
        ax_name = str(tv.get("axis") or "")
        if t_val is not None and b_val is not None and fld:
            disp_from = float(t_val)
            disp_to = float(b_val)
            if fld in ("s21_min_db", "s11_max_db"):
                disp_from = -disp_from
                disp_to = -disp_to
            denom = max(abs(disp_to), 1.0)
            norm_cost = round(abs(disp_from - disp_to) / denom, 4)
            relaxations.append(
                {
                    "kind": "single",
                    "conflict_core": [ax_name],
                    "changes": {fld: {"from": round(disp_from, 3), "to": round(disp_to, 3)}},
                    "normalized_cost": norm_cost,
                    "summary": (
                        f"Relax {tv.get('label', 'target')}.{fld} from {disp_from:.3g} "
                        f"to {disp_to:.3g} ({tv.get('reason_code', 'BOUND_VIOLATION')})."
                    ),
                }
            )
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
