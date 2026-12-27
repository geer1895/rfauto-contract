"""Deterministic pre-flight physical feasibility map & zero-CDN SVG radar report."""

from __future__ import annotations

import html
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linprog

from rfauto_contract.bounds.analytical_bounds import (
    compute_chu_q,
    compute_cohn_il_db,
    compute_friis_nf_db,
    compute_max_fbw,
    compute_passive_loss_noise_factor,
)
from rfauto_contract.bounds.bode_fano import compute_bode_fano_min_gamma
from rfauto_contract.bounds.registry import create_default_bound_registry
from rfauto_contract.core.enums import CheckStatus
from rfauto_contract.core.models import ContractSpec
from rfauto_contract.core.units import linear_power_to_db
from rfauto_contract.reporters.design_tokens import render_theme_css
from rfauto_contract.services.presets import BOUND_PRESETS

_REF_LNA_NF_DB = 1.0
_REF_LNA_GAIN_DB = 16.0
_REF_MATCH_GAMMA = 10.0 ** (-10.0 / 20.0)  # VSWR ~ 1.92 (-10 dB return loss)
_POLYTOPE_VARS = ("fbw", "rl_db", "il_db", "ka")


def _normalize_prior_points(
    prior_points: list[dict[str, Any]] | None = None,
    spec_targets: dict[str, Any] | list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Normalize explicit prior_points and/or rfauto-kb spec_targets.json entries."""
    raw_items: list[dict[str, Any]] = []
    for pt in prior_points or []:
        if isinstance(pt, dict):
            raw_items.append(pt)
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


def _safe_upper_halfspace(
    fn_vals: np.ndarray, xs: np.ndarray, x_anchor: float
) -> tuple[float, float]:
    """Return (slope, intercept) with y <= slope*x + intercept <= fn(x) for all x on grid."""
    idx = int(np.argmin(np.abs(xs - x_anchor)))
    i0 = max(0, idx - 1)
    i1 = min(len(xs) - 1, idx + 1)
    slope = float((fn_vals[i1] - fn_vals[i0]) / max(xs[i1] - xs[i0], 1e-12))
    intercept = float(np.min(fn_vals - slope * xs)) - 1e-6
    return slope, intercept


def _safe_secant_lower_halfspace(
    fn_vals: np.ndarray, xs: np.ndarray
) -> tuple[float, float]:
    """Return (slope, intercept) chord with y >= slope*x + intercept >= fn(x) on grid."""
    x0, x1 = float(xs[0]), float(xs[-1])
    y0, y1 = float(fn_vals[0]), float(fn_vals[-1])
    slope = (y1 - y0) / max(x1 - x0, 1e-12)
    base_int = y0 - slope * x0
    shift = float(np.max(fn_vals - (slope * xs + base_int)))
    return slope, base_int + max(0.0, shift) + 1e-6


def _slice_polygon_2d(
    a_full: np.ndarray,
    b_full: np.ndarray,
    center: np.ndarray,
    ix: int,
    iy: int,
) -> list[list[float]]:
    """Compute CCW convex polygon vertices of a 2D slice through center."""
    p_rows: list[list[float]] = []
    q_rhs: list[float] = []
    fixed_mask = np.ones(a_full.shape[1], dtype=bool)
    fixed_mask[ix] = False
    fixed_mask[iy] = False
    for row, rhs in zip(a_full, b_full, strict=True):
        ax = float(row[ix])
        ay = float(row[iy])
        if abs(ax) < 1e-14 and abs(ay) < 1e-14:
            continue
        rem = float(np.dot(row[fixed_mask], center[fixed_mask]))
        p_rows.append([ax, ay])
        q_rhs.append(float(rhs) - rem)

    if len(p_rows) < 3:
        return []
    a2 = np.asarray(p_rows, dtype=np.float64)
    b2 = np.asarray(q_rhs, dtype=np.float64)
    pts: list[tuple[float, float]] = []
    n_h = len(a2)
    for i in range(n_h):
        for j in range(i + 1, n_h):
            det = float(a2[i, 0] * a2[j, 1] - a2[i, 1] * a2[j, 0])
            if abs(det) < 1e-12:
                continue
            vx = float((b2[i] * a2[j, 1] - b2[j] * a2[i, 1]) / det)
            vy = float((a2[i, 0] * b2[j] - a2[j, 0] * b2[i]) / det)
            if not (math.isfinite(vx) and math.isfinite(vy)):
                continue
            if np.all(a2 @ np.array([vx, vy]) <= b2 + 1e-7) and not any(
                abs(vx - px) < 1e-6 and abs(vy - py) < 1e-6 for px, py in pts
            ):
                pts.append((vx, vy))
    if len(pts) < 3:
        return []
    cx = sum(p[0] for p in pts) / len(pts)
    cy = sum(p[1] for p in pts) / len(pts)
    pts.sort(key=lambda p: math.atan2(p[1] - cy, p[0] - cx))
    return [[round(p[0], 6), round(p[1], 6)] for p in pts]


def _check_point_exact(
    pt: dict[str, float],
    *,
    f0_hz: float,
    qu_ref: float,
    cohn_active: bool,
    loss_budget_db: float | None,
) -> tuple[bool, list[str]]:
    """Back-check a candidate point against exact nonlinear canonical bounds."""
    fbw = float(pt["fbw"])
    rl_db = float(pt["rl_db"])
    il_db = float(pt["il_db"])
    ka = float(pt["ka"])
    violations: list[str] = []

    if not (0.0 < fbw < 1.5 and ka > 0.0 and il_db >= 0.0):
        return False, ["box_domain"]

    f_low_hz = f0_hz * (1.0 - 0.5 * fbw)
    f_high_hz = f0_hz * (1.0 + 0.5 * fbw)
    if f_low_hz <= 0.0:
        return False, ["f_low_nonpositive"]
    r_ref = 50.0
    c_ref = 1.0 / (2.0 * math.pi * f0_hz * r_ref)
    g_min = compute_bode_fano_min_gamma(
        "parallel_rc", r_ohm=r_ref, f_low_hz=f_low_hz, f_high_hz=f_high_hz, c_f=c_ref
    )
    rl_lim = -20.0 * math.log10(max(g_min, 1e-12))
    if rl_db > rl_lim + 1e-5:
        violations.append(f"bode_fano:{rl_db:.3f}>{rl_lim:.3f}")

    q_chu = compute_chu_q(ka, dual_mode=False)
    fbw_lim = compute_max_fbw(
        q_chu, efficiency=0.9, max_gamma=_REF_MATCH_GAMMA, matching_stages="none"
    )
    if fbw > fbw_lim + 1e-5:
        violations.append(f"chu_harrington:{fbw:.4f}>{fbw_lim:.4f}")

    if cohn_active and fbw <= 0.15:
        il_min = compute_cohn_il_db(3, fbw=fbw, qu=qu_ref, prototype="chebyshev", ripple_db=0.1)
        if il_db < il_min - 1e-5:
            violations.append(f"cohn_loss:{il_db:.3f}<{il_min:.3f}")

    if loss_budget_db is not None and il_db > loss_budget_db + 1e-5:
        violations.append(f"loss_budget:{il_db:.3f}>{loss_budget_db:.3f}")

    return len(violations) == 0, violations


def compute_feasibility_polytope(
    *,
    f_ghz: float,
    bw_frac: float,
    er: float | None = None,
    loss_budget_db: float | None = None,
    prior_points: list[dict[str, Any]] | None = None,
    spec_targets: dict[str, Any] | list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Synthesize a certified inner feasibility polytope & Chebyshev ball (4 coupled bounds)."""
    if not math.isfinite(f_ghz) or f_ghz <= 0.0:
        raise ValueError(f"f_ghz must be finite and > 0, got {f_ghz!r}")
    if not math.isfinite(bw_frac) or not (0.0 < bw_frac < 1.5):
        raise ValueError(f"bw_frac must be in (0, 1.5), got {bw_frac!r}")
    if er is not None and (not math.isfinite(er) or er < 1.0):
        raise ValueError(f"er must be finite and >= 1.0, got {er!r}")
    if loss_budget_db is not None and (not math.isfinite(loss_budget_db) or loss_budget_db < 0.0):
        raise ValueError(f"loss_budget_db must be finite and >= 0, got {loss_budget_db!r}")

    f0_hz = f_ghz * 1.0e9
    r_ref = 50.0
    c_ref = 1.0 / (2.0 * math.pi * f0_hz * r_ref)
    qu_ref = 200.0 if er is None else max(80.0, 260.0 / math.sqrt(er / 2.2))
    cohn_active = bw_frac <= 0.15

    if cohn_active:
        fbw_lo = max(0.015, round(bw_frac * 0.4, 4))
        fbw_hi = 0.15
        if loss_budget_db is not None:
            # Prune strictly infeasible narrow-FBW region where Cohn IL > loss_budget_db.
            probe_grid = np.linspace(fbw_lo, fbw_hi, 401)
            for pf in probe_grid:
                il_p = compute_cohn_il_db(
                    3, fbw=float(pf), qu=qu_ref, prototype="chebyshev", ripple_db=0.1
                )
                if il_p <= loss_budget_db:
                    fbw_lo = round(float(pf), 5)
                    break
            else:
                fbw_lo = fbw_hi
        rl_lo, rl_hi = 6.0, 26.0
        il_lo = 0.2
        il_hi = max(il_lo + 0.2, min(6.0, loss_budget_db)) if loss_budget_db is not None else 6.0
        ka_lo, ka_hi = 0.35, 2.0
    else:
        fbw_lo = max(0.05, round(bw_frac * 0.5, 4))
        fbw_hi = min(1.0, round(bw_frac * 1.4, 4))
        rl_lo, rl_hi = 6.0, 24.0
        il_lo = 0.2
        il_hi = max(il_lo + 0.5, min(8.0, loss_budget_db)) if loss_budget_db is not None else 6.0
        ka_lo, ka_hi = 0.5, 3.0

    lb = np.array([fbw_lo, rl_lo, il_lo, ka_lo], dtype=np.float64)
    ub = np.array([fbw_hi, rl_hi, il_hi, ka_hi], dtype=np.float64)
    span = np.maximum(ub - lb, 1e-9)

    halfspaces: list[tuple[str, list[float], float]] = []
    # Box half-spaces in physical coordinates [fbw, rl_db, il_db, ka]
    for i, name in enumerate(_POLYTOPE_VARS):
        row_hi = [0.0, 0.0, 0.0, 0.0]
        row_hi[i] = 1.0
        halfspaces.append((f"box.{name}_max", row_hi, float(ub[i])))
        row_lo = [0.0, 0.0, 0.0, 0.0]
        row_lo[i] = -1.0
        halfspaces.append((f"box.{name}_min", row_lo, float(-lb[i])))

    fbw_grid = np.linspace(fbw_lo, fbw_hi, 201)
    # 1. Bode-Fano conservative inner half-spaces: rl_db <= slope*fbw + intercept
    rl_bf_vals = np.array(
        [
            -20.0
            * math.log10(
                max(
                    compute_bode_fano_min_gamma(
                        "parallel_rc",
                        r_ohm=r_ref,
                        f_low_hz=f0_hz * (1.0 - 0.5 * float(f)),
                        f_high_hz=f0_hz * (1.0 + 0.5 * float(f)),
                        c_f=c_ref,
                    ),
                    1e-12,
                )
            )
            for f in fbw_grid
        ],
        dtype=np.float64,
    )
    for frac in (0.2, 0.5, 0.85):
        anc = fbw_lo + frac * (fbw_hi - fbw_lo)
        m_bf, c_bf = _safe_upper_halfspace(rl_bf_vals, fbw_grid, anc)
        halfspaces.append((f"bode_fano@{anc:.3f}", [-m_bf, 1.0, 0.0, 0.0], c_bf))

    # 2. Chu-Harrington conservative inner half-spaces: fbw <= slope*ka + intercept
    ka_grid = np.linspace(ka_lo, ka_hi, 201)
    fbw_chu_vals = np.array(
        [
            compute_max_fbw(
                compute_chu_q(float(k), dual_mode=False),
                efficiency=0.9,
                max_gamma=_REF_MATCH_GAMMA,
                matching_stages="none",
            )
            for k in ka_grid
        ],
        dtype=np.float64,
    )
    for frac in (0.2, 0.5, 0.85):
        anc = ka_lo + frac * (ka_hi - ka_lo)
        m_chu, c_chu = _safe_upper_halfspace(fbw_chu_vals, ka_grid, anc)
        halfspaces.append((f"chu_harrington@{anc:.2f}", [1.0, 0.0, 0.0, -m_chu], c_chu))

    # 3. Cohn narrowband loss conservative inner half-space: il_db >= slope*fbw + intercept
    if cohn_active and fbw_hi > fbw_lo + 1e-6:
        il_cohn_vals = np.array(
            [
                compute_cohn_il_db(
                    3, fbw=float(f), qu=qu_ref, prototype="chebyshev", ripple_db=0.1
                )
                for f in fbw_grid
            ],
            dtype=np.float64,
        )
        m_c, c_c = _safe_secant_lower_halfspace(il_cohn_vals, fbw_grid)
        halfspaces.append(("cohn_loss_chord", [m_c, 0.0, -1.0, 0.0], -c_c))
        # Also add tighter upper-half secant (if loss_budget is tight) to stay faithful.
        mid_i = len(fbw_grid) // 2
        if loss_budget_db is not None and float(il_cohn_vals[mid_i]) < loss_budget_db:
            m_c2, c_c2 = _safe_secant_lower_halfspace(il_cohn_vals[mid_i:], fbw_grid[mid_i:])
            # Shift conservatively over the FULL [fbw_lo, fbw_hi] grid so no false positives occur.
            shift_full = float(np.max(il_cohn_vals - (m_c2 * fbw_grid + c_c2)))
            if shift_full <= 1e-5:
                halfspaces.append(("cohn_loss_hi_chord", [m_c2, 0.0, -1.0, 0.0], -c_c2))

    # 4. Explicit insertion-loss budget (when provided)
    if loss_budget_db is not None:
        halfspaces.append(("loss_budget_max", [0.0, 0.0, 1.0, 0.0], float(loss_budget_db)))

    a_phys = np.asarray([h[1] for h in halfspaces], dtype=np.float64)
    b_phys = np.asarray([h[2] for h in halfspaces], dtype=np.float64)

    # Transform to normalized cube u = (x - lb) / span in [0, 1]^4 for Chebyshev ball LP.
    a_norm = a_phys * span[None, :]
    b_norm = b_phys - a_phys @ lb
    row_norms = np.linalg.norm(a_norm, axis=1, keepdims=True)
    # Maximize r subject to a_norm @ u + ||a_norm||_2 * r <= b_norm, r >= 0
    c_obj = np.array([0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float64)
    a_ub = np.hstack([a_norm, row_norms])
    bounds_lp = [(0.0, 1.0)] * 4 + [(0.0, None)]
    lp = linprog(c_obj, A_ub=a_ub, b_ub=b_norm, bounds=bounds_lp, method="highs")

    feasible = bool(lp.success and lp.x is not None and float(lp.x[4]) >= 0.0)
    if feasible and lp.x is not None:
        u_c = np.asarray(lp.x[:4], dtype=np.float64)
        r_norm = max(0.0, float(lp.x[4]))
        x_c = lb + u_c * span
    else:
        u_c = np.full(4, 0.5, dtype=np.float64)
        r_norm = 0.0
        x_c = lb + u_c * span

    center_dict = {name: round(float(x_c[i]), 5) for i, name in enumerate(_POLYTOPE_VARS)}
    radius_axis = {
        name: round(float(r_norm * span[i]), 5) for i, name in enumerate(_POLYTOPE_VARS)
    }

    # Compute 2D certified polygon slices through the Chebyshev ball center.
    slice_specs = (
        ("fbw_vs_rl", 0, 1, "FBW", "RL (dB)"),
        ("fbw_vs_il", 0, 2, "FBW", "IL (dB)"),
        ("ka_vs_fbw", 3, 0, "ka", "FBW"),
    )
    slices: dict[str, dict[str, Any]] = {}
    false_positives: list[dict[str, Any]] = []
    backcheck_count = 0

    if feasible:
        ok_c, v_c = _check_point_exact(
            center_dict,
            f0_hz=f0_hz,
            qu_ref=qu_ref,
            cohn_active=cohn_active,
            loss_budget_db=loss_budget_db,
        )
        backcheck_count += 1
        if not ok_c:
            false_positives.append({"where": "chebyshev_center", "violations": v_c})

    for s_key, ix, iy, x_lbl, y_lbl in slice_specs:
        verts = _slice_polygon_2d(a_phys, b_phys, x_c, ix, iy) if feasible else []
        verified_verts: list[list[float]] = []
        for idx_v, (vx, vy) in enumerate(verts):
            cand = x_c.copy()
            cand[ix] = vx
            cand[iy] = vy
            pt_d = {name: float(cand[i]) for i, name in enumerate(_POLYTOPE_VARS)}
            ok_v, v_list = _check_point_exact(
                pt_d,
                f0_hz=f0_hz,
                qu_ref=qu_ref,
                cohn_active=cohn_active,
                loss_budget_db=loss_budget_db,
            )
            backcheck_count += 1
            if ok_v:
                verified_verts.append([round(vx, 5), round(vy, 5)])
            else:
                false_positives.append(
                    {"where": f"{s_key}[{idx_v}]", "violations": v_list}
                )
        slices[s_key] = {
            "x_var": _POLYTOPE_VARS[ix],
            "y_var": _POLYTOPE_VARS[iy],
            "x_label": x_lbl,
            "y_label": y_lbl,
            "x_range": [round(float(lb[ix]), 5), round(float(ub[ix]), 5)],
            "y_range": [round(float(lb[iy]), 5), round(float(ub[iy]), 5)],
            "center": [round(float(x_c[ix]), 5), round(float(x_c[iy]), 5)],
            "radii": [
                round(float(r_norm * span[ix]), 5),
                round(float(r_norm * span[iy]), 5),
            ],
            "vertices": verified_verts,
        }

    # Note: honest canonical polytope verification checks the 4 nonlinear constraints
    # actually coupled into the half-space model (Bode-Fano, Chu-Harrington, Cohn, loss_budget).
    # It does NOT run default presets for unrelated rules and pretend they were verified.
    reg = create_default_bound_registry()
    canonical_coupled = [
        "bounds.bode_fano_canonical",
        "bounds.chu_harrington",
        "bounds.cohn_filter_loss",
        "bounds.friis_noise",
    ]
    status_counts = {"PASS": 0, "WARN": 0, "FAIL": 0, "OUT_OF_SCOPE": 0}
    evaluated_ids: list[str] = []
    for rid in canonical_coupled:
        rule = reg.get(rid)
        if rule is None:
            continue
        short_key = rid.removeprefix("bounds.")
        p_dev, p_cfg = BOUND_PRESETS[short_key]
        cfg = dict(p_cfg)
        if short_key == "bode_fano_canonical":
            cfg.update(
                {
                    "f_low": f0_hz * (1.0 - 0.5 * center_dict["fbw"]),
                    "f_high": f0_hz * (1.0 + 0.5 * center_dict["fbw"]),
                    "target_s11_db": -center_dict["rl_db"],
                }
            )
        elif short_key == "cohn_filter_loss":
            cfg.update(
                {
                    "f_low": f0_hz * (1.0 - 0.5 * center_dict["fbw"]),
                    "f_high": f0_hz * (1.0 + 0.5 * center_dict["fbw"]),
                    "qu": qu_ref,
                }
            )
        elif short_key == "friis_noise":
            cfg.update({"target_system_nf_db": max(2.0, center_dict["il_db"] + 1.5)})
        spec_obj = ContractSpec.model_validate(
            {
                "schema_version": "0.1",
                "name": f"Polytope check {short_key}",
                "device": p_dev,
                "bounds": {short_key: cfg},
            }
        )
        res = rule.evaluate(spec_obj, cfg, Path.cwd())
        st = res.status.value if isinstance(res.status, CheckStatus) else str(res.status)
        status_counts[st] = status_counts.get(st, 0) + 1
        evaluated_ids.append(rid)

    priors_clean = _normalize_prior_points(prior_points, spec_targets)
    pre_loss_c = center_dict["il_db"]
    f_pre_c = compute_passive_loss_noise_factor(pre_loss_c, physical_temp_k=290.0)
    nf_floor_c = compute_friis_nf_db(
        [(linear_power_to_db(f_pre_c), -pre_loss_c), (_REF_LNA_NF_DB, _REF_LNA_GAIN_DB)]
    )

    out: dict[str, Any] = {
        "schema_version": "1.0",
        "derived": True,
        "not_a_solver_result": True,
        "feasible": feasible and len(false_positives) == 0,
        "variables": list(_POLYTOPE_VARS),
        "box": {
            name: [round(float(lb[i]), 5), round(float(ub[i]), 5)]
            for i, name in enumerate(_POLYTOPE_VARS)
        },
        "halfspace_count": len(halfspaces),
        "halfspaces": [
            {"id": hid, "a": [round(float(v), 6) for v in row], "b": round(float(rhs), 6)}
            for hid, row, rhs in halfspaces
        ],
        "chebyshev_ball": {
            "center": center_dict,
            "radius_normalized": round(r_norm, 5),
            "radius_per_axis": radius_axis,
            "system_nf_floor_db_at_center": round(nf_floor_c, 3),
        },
        "slices": slices,
        "prior_points": priors_clean,
        "bounds_verification": {
            "bounds_total": len(evaluated_ids),
            "bounds_evaluated": len(evaluated_ids),
            "status_counts": status_counts,
            "cohn_scope": "ACTIVE" if cohn_active else "OUT_OF_SCOPE",
            "backcheck_count": backcheck_count,
            "false_positive_count": len(false_positives),
            "false_positives": false_positives,
            "verified_zero_false_positives": len(false_positives) == 0,
        },
    }
    json.dumps(out, allow_nan=False)
    return out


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
    """Compute a deterministic pre-flight RF feasibility map + certified polytope."""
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

    # 1. Bode-Fano canonical reference load: parallel RC with normalized RC time constant = 1 / w0.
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
    polytope = compute_feasibility_polytope(
        f_ghz=f_ghz,
        bw_frac=bw_frac,
        er=er,
        loss_budget_db=loss_budget_db,
        prior_points=prior_points,
        spec_targets=spec_targets,
    )

    result: dict[str, Any] = {
        "schema_version": "1.0",
        "derived": True,
        "not_a_solver_result": True,
        "inputs": {
            "f_ghz": round(f_ghz, 6),
            "bw_frac": round(bw_frac, 6),
            "f_low_ghz": round(f_low_hz / 1.0e9, 6),
            "f_high_ghz": round(f_high_hz / 1.0e9, 6),
            "er": er,
            "loss_budget_db": loss_budget_db,
        },
        "axes": {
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
        },
        "prior_points": priors_clean,
        "polytope": polytope,
    }
    result["minimal_relaxations"] = compute_minimal_relaxations(result)
    json.dumps(result, allow_nan=False)
    return result


def compute_minimal_relaxations(feas_result: dict[str, Any]) -> list[dict[str, Any]]:
    """Compute ranked constraint-relaxation hints for coupled pre-flight bounds.

    When one or more coupled bounds fail (e.g., Cohn loss vs loss_budget_db, Bode-Fano
    matching ceiling, or Chu-Harrington small-antenna ka), return ranked single-parameter
    and pair-parameter relaxation suggestions that restore feasibility. Note: these are
    analytical heuristic hints over the active bound formulas, not a formal SAT/SMT solver.
    """
    inp = feas_result.get("inputs") or {}
    axes = feas_result.get("axes") or {}
    poly = feas_result.get("polytope") or {}

    f_ghz = float(inp.get("f_ghz", 3.5))
    bw_frac = float(inp.get("bw_frac", 0.06))
    er = inp.get("er")
    loss_budget_db = inp.get("loss_budget_db")
    f0_hz = f_ghz * 1.0e9
    qu_ref = 200.0 if er is None else max(80.0, 260.0 / math.sqrt(float(er) / 2.2))

    violated: list[str] = []
    cohn = axes.get("cohn_loss") or {}
    bf = axes.get("bode_fano") or {}
    chu = axes.get("chu_harrington") or {}
    friis = axes.get("friis_noise") or {}

    if cohn.get("status") == "FAIL":
        violated.append("cohn_loss")
    if bf.get("status") == "WARN":
        violated.append("bode_fano")
    if chu.get("status") == "WARN":
        violated.append("chu_harrington")
    if friis.get("status") == "WARN":
        violated.append("friis_noise")
    if not poly.get("feasible", True) and "coupled_polytope" not in violated:
        violated.append("coupled_polytope")

    if not violated:
        return []

    relaxations: list[dict[str, Any]] = []

    # 1. Single-parameter: relax loss_budget_db to meet Cohn order-3 floor + 0.1 dB margin.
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

    # 2. Single-parameter: widen bw_frac so Cohn IL fits inside loss_budget_db.
    if (
        loss_budget_db is not None
        and bw_frac <= 0.15
        and il_ord3 is not None
        and float(loss_budget_db) < float(il_ord3)
    ):
        cur_lb = float(loss_budget_db)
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
                            f"so 3rd-order Cohn IL drops to <= {cur_lb:.2f} dB at Qu={qu_ref:.0f}."
                        ),
                    }
                )
                break

    # 3. Single-parameter: raise resonator unloaded Qu (lower-loss dielectric/cavity).
    if (
        loss_budget_db is not None
        and bw_frac <= 0.15
        and il_ord3 is not None
        and float(loss_budget_db) < float(il_ord3)
    ):
        cur_lb = float(loss_budget_db)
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

    # 4. Bode-Fano: narrow bw_frac to clear RL >= 10 dB ceiling.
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

    # 5. Pair relaxation when both Chu-Harrington and Cohn/loss_budget are stressed.
    min_ka_req = chu.get("min_ka_required")
    if (
        loss_budget_db is not None
        and il_ord3 is not None
        and float(loss_budget_db) < float(il_ord3)
        and min_ka_req is not None
        and bw_frac <= 0.15
    ):
        cur_lb = float(loss_budget_db)
        mid_bw = round(min(0.15, bw_frac * 1.35), 4)
        il_mid = compute_cohn_il_db(3, fbw=mid_bw, qu=qu_ref, prototype="chebyshev", ripple_db=0.1)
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

    # 6. Coupled polytope fallback when LP is infeasible without an explicit Cohn FAIL flag.
    if not poly.get("feasible", True) and not relaxations:
        relaxations.append(
            {
                "kind": "single",
                "conflict_core": ["coupled_polytope"],
                "changes": {"loss_budget_db": {"from": loss_budget_db, "to": "relax_+1dB"}},
                "normalized_cost": 1.0,
                "summary": (
                    "Inner feasibility polytope is empty; relax insertion-loss budget or "
                    "widen allowed ka / FBW bounds."
                ),
            }
        )

    relaxations.sort(key=lambda r: float(r["normalized_cost"]))
    return relaxations


def compute_report_muc_relaxations(results: list[Any]) -> list[dict[str, Any]]:
    """Build structured constraint-relaxation hints from failed pre-flight bound CheckResults.

    Function name retained for backward compatibility; emits analytical margin-deficit hints
    (not a formal SMT Minimal Unsatisfiable Core proof).
    """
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
                    else (str(r.remediation_hint or r.message))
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


def render_feasibility_html(data: dict[str, Any]) -> str:
    """Render a standalone zero-CDN dual-theme bilingual SVG radar HTML for a feasibility map."""
    esc = html.escape
    theme_css = render_theme_css(brace_escape=False)
    axes = data["axes"]
    labels = [
        ("Bode-Fano", float(axes["bode_fano"]["score"]), axes["bode_fano"]["status"]),
        (
            "Chu-Harrington",
            float(axes["chu_harrington"]["score"]),
            axes["chu_harrington"]["status"],
        ),
        ("Cohn Loss", float(axes["cohn_loss"]["score"]), axes["cohn_loss"]["status"]),
        ("Friis Noise", float(axes["friis_noise"]["score"]), axes["friis_noise"]["status"]),
    ]

    cx, cy, radius = 270.0, 180.0, 102.0
    angles = [-math.pi / 2.0, 0.0, math.pi / 2.0, math.pi]

    def _pt(r_frac: float, angle: float) -> tuple[float, float]:
        return cx + radius * r_frac * math.cos(angle), cy + radius * r_frac * math.sin(angle)

    grid_polys: list[str] = []
    for ring in (0.25, 0.5, 0.75, 1.0):
        pts = " ".join(f"{_pt(ring, a)[0]:.1f},{_pt(ring, a)[1]:.1f}" for a in angles)
        grid_polys.append(
            f'<polygon points="{pts}" fill="none" stroke="var(--grid-major)" stroke-width="1"/>'
        )
    spokes: list[str] = []
    lbl_nodes: list[str] = []
    data_pts: list[str] = []
    dots: list[str] = []
    for (name, score, status), angle in zip(labels, angles, strict=True):
        x_end, y_end = _pt(1.0, angle)
        spokes.append(
            f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{x_end:.1f}" y2="{y_end:.1f}" '
            'stroke="var(--border-strong)" stroke-width="1"/>'
        )
        lx, ly = _pt(1.22, angle)
        anchor = "middle"
        y_first = ly - 4.0
        if math.cos(angle) > 0.3:
            anchor = "start"
            lx += 4.0
        elif math.cos(angle) < -0.3:
            anchor = "end"
            lx -= 4.0
        elif math.sin(angle) < -0.3:
            y_first = ly - 16.0
        else:
            y_first = ly + 6.0
        lbl_nodes.append(
            f'<text x="{lx:.1f}" y="{y_first:.1f}" text-anchor="{anchor}" '
            f'fill="var(--t1)" font-size="12" font-weight="600">'
            f'<tspan x="{lx:.1f}" dy="0">{esc(name)}</tspan>'
            f'<tspan x="{lx:.1f}" dy="15" fill="var(--t3)" font-size="11" font-weight="500">'
            f"{score * 100:.0f}% · {esc(str(status))}</tspan></text>"
        )
        dx, dy = _pt(max(0.05, min(1.0, score)), angle)
        data_pts.append(f"{dx:.1f},{dy:.1f}")
        dots.append(f'<circle cx="{dx:.1f}" cy="{dy:.1f}" r="4.5" fill="var(--int)"/>')

    radar_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 540 360" '
        'width="100%" style="max-width:540px;display:block;margin:0 auto">'
        + "".join(grid_polys)
        + "".join(spokes)
        + f'<polygon points="{" ".join(data_pts)}" fill="var(--int-soft)" '
        'stroke="var(--int)" stroke-width="2"/>'
        + "".join(dots)
        + "".join(lbl_nodes)
        + "</svg>"
    )

    inp = data["inputs"]
    cohn = axes["cohn_loss"]
    rows = [
        (
            "Bode-Fano",
            "exp_bf",
            axes["bode_fano"]["status"],
            f"RL ceiling {axes['bode_fano']['rl_ceiling_db']} dB "
            f"(|Γ|min={axes['bode_fano']['min_gamma']})",
            axes["bode_fano"]["provenance"],
        ),
        (
            "Chu-Harrington",
            "exp_chu",
            axes["chu_harrington"]["status"],
            f"min ka = {axes['chu_harrington']['min_ka_required']} "
            f"(FBW@ka=0.5: {axes['chu_harrington']['max_fbw_at_ka_0p5']})",
            axes["chu_harrington"]["provenance"],
        ),
        (
            "Cohn Loss",
            "exp_cohn",
            cohn["status"],
            (
                f"IL3={cohn['il_order3_db']} dB, IL5={cohn['il_order5_db']} dB "
                f"(Qu={cohn['qu_assumed']})"
                if cohn["il_order3_db"] is not None
                else str(cohn.get("reason", "OUT_OF_SCOPE"))
            ),
            cohn["provenance"],
        ),
        (
            "Friis Noise",
            "exp_friis",
            axes["friis_noise"]["status"],
            f"NF floor = {axes['friis_noise']['system_nf_floor_db']} dB "
            f"(pre-loss={axes['friis_noise']['pre_loss_db']} dB)",
            axes["friis_noise"]["provenance"],
        ),
    ]
    rows_html = "".join(
        f"<tr><td><strong>{esc(n)}</strong>"
        f"<div class='plain' data-i18n='{exp_k}'></div></td>"
        f"<td><code>{esc(str(st))}</code></td>"
        f"<td class='est'>{esc(val)}</td>"
        f"<td class='prov'>{esc(prov)}</td></tr>"
        for n, exp_k, st, val, prov in rows
    )

    priors = data.get("prior_points") or []
    prior_card = ""
    if priors:
        p_rows = "".join(
            f"<tr><td>{esc(str(p.get('label', 'prior')))}</td>"
            f"<td>{esc(str(p.get('f_ghz', '-')))} GHz</td>"
            f"<td>{esc(str(p.get('bw_frac', '-')))}</td>"
            f"<td>{esc(str(p.get('il_db', '-')))} dB</td>"
            f"<td>{esc(str(p.get('rl_db', '-')))} dB</td>"
            f"<td><code>{esc(str(p.get('physics_verified', '-')))}</code></td></tr>"
            for p in priors
        )
        prior_card = (
            '<div class="card"><div class="head">'
            '<h2 data-i18n="prior_t">历史先验参考点（派生数据）</h2></div>'
            '<div class="body table-scroll"><table><thead><tr>'
            "<th>Label</th><th>f0</th><th>FBW</th><th>IL</th><th>RL</th><th>Verified</th>"
            f"</tr></thead><tbody>{p_rows}</tbody></table></div></div>"
        )

    poly = data.get("polytope") or {}
    poly_card = ""
    if isinstance(poly, dict) and isinstance(poly.get("slices"), dict):
        slice_svgs: list[str] = []
        priors_all = poly.get("prior_points") or priors
        for s_key in ("fbw_vs_rl", "fbw_vs_il", "ka_vs_fbw"):
            sl = poly["slices"].get(s_key)
            if not isinstance(sl, dict):
                continue
            xr = sl.get("x_range") or [0.0, 1.0]
            yr = sl.get("y_range") or [0.0, 1.0]
            x0, x1 = float(xr[0]), float(xr[1])
            y0, y1 = float(yr[0]), float(yr[1])
            dx = max(x1 - x0, 1e-9)
            dy = max(y1 - y0, 1e-9)
            w, h, pad_l, pad_r, pad_t, pad_b = 320.0, 220.0, 44.0, 16.0, 22.0, 34.0
            pw, ph = w - pad_l - pad_r, h - pad_t - pad_b

            def _sx(val: float, _x0: float = x0, _dx: float = dx, _pl: float = pad_l, _pw: float = pw) -> float:  # noqa: E501
                return _pl + ((val - _x0) / _dx) * _pw

            def _sy(val: float, _y0: float = y0, _dy: float = dy, _pt: float = pad_t, _ph: float = ph) -> float:  # noqa: E501
                return _pt + _ph - ((val - _y0) / _dy) * _ph

            verts = sl.get("vertices") or []
            poly_el = ""
            if len(verts) >= 3:
                p_str = " ".join(f"{_sx(float(vx)):.1f},{_sy(float(vy)):.1f}" for vx, vy in verts)
                poly_el = (
                    f'<polygon points="{p_str}" fill="var(--int-soft)" '
                    'stroke="var(--int)" stroke-width="1.8"/>'
                )
            cx_v, cy_v = sl.get("center") or [0.5 * (x0 + x1), 0.5 * (y0 + y1)]
            rx_v, ry_v = sl.get("radii") or [0.0, 0.0]
            ell_el = (
                f'<ellipse cx="{_sx(float(cx_v)):.1f}" cy="{_sy(float(cy_v)):.1f}" '
                f'rx="{max(1.5, (float(rx_v) / dx) * pw):.1f}" '
                f'ry="{max(1.5, (float(ry_v) / dy) * ph):.1f}" '
                'fill="var(--copper-dim)" stroke="var(--copper)" stroke-width="1.5" '
                'stroke-dasharray="4 3"/>'
                f'<circle cx="{_sx(float(cx_v)):.1f}" cy="{_sy(float(cy_v)):.1f}" '
                'r="3.5" fill="var(--copper)"/>'
            )
            xv_name = str(sl.get("x_var", ""))
            yv_name = str(sl.get("y_var", ""))
            ovl_dots: list[str] = []
            for p_item in priors_all:
                pk_map = {"fbw": "bw_frac", "rl_db": "rl_db", "il_db": "il_db", "ka": "ka"}
                px_raw = p_item.get(pk_map.get(xv_name, xv_name))
                py_raw = p_item.get(pk_map.get(yv_name, yv_name))
                if px_raw is None or py_raw is None:
                    continue
                px_f, py_f = float(px_raw), float(py_raw)
                if x0 <= px_f <= x1 and y0 <= py_f <= y1:
                    ovl_dots.append(
                        f'<circle cx="{_sx(px_f):.1f}" cy="{_sy(py_f):.1f}" r="4" '
                        'fill="var(--ok)" stroke="var(--surface)" stroke-width="1"/>'
                    )
            svg_s = (
                f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w:.0f} {h:.0f}" '
                'width="100%" style="display:block">'
                f'<rect x="{pad_l:.0f}" y="{pad_t:.0f}" width="{pw:.0f}" height="{ph:.0f}" '
                'fill="none" stroke="var(--grid-major)" stroke-width="1"/>'
                + poly_el
                + ell_el
                + "".join(ovl_dots)
                + f'<text x="{pad_l + pw / 2:.1f}" y="{h - 8:.1f}" text-anchor="middle" '
                f'fill="var(--t2)" font-size="11">{esc(str(sl.get("x_label", xv_name)))}</text>'
                f'<text x="14" y="{pad_t + ph / 2:.1f}" text-anchor="middle" '
                f'transform="rotate(-90 14 {pad_t + ph / 2:.1f})" '
                f'fill="var(--t2)" font-size="11">{esc(str(sl.get("y_label", yv_name)))}</text>'
                f'<text x="{pad_l + 4:.1f}" y="14" fill="var(--t1)" font-size="11" '
                f'font-weight="600">{esc(s_key)}</text>'
                "</svg>"
            )
            slice_svgs.append(f'<div style="min-width:0">{svg_s}</div>')
        bv = poly.get("bounds_verification") or {}
        cb = poly.get("chebyshev_ball") or {}
        poly_card = (
            '<div class="card"><div class="head">'
            '<h2 data-i18n="poly_t">认证可行域多胞体切片与 Chebyshev 球</h2>'
            f'<span class="prov">4-bound FP={esc(str(bv.get("false_positive_count", 0)))} '
            f'· r_norm={esc(str(cb.get("radius_normalized", 0)))}</span></div>'
            '<div class="body" style="display:grid;grid-template-columns:'
            'repeat(auto-fit,minmax(260px,1fr));gap:12px">'
            + "".join(slice_svgs)
            + "</div></div>"
        )

    return f"""<!DOCTYPE html>
<html lang="zh-CN" data-theme="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>rfauto-contract — Physical Feasibility Map</title>
<style>
{theme_css}
* {{ box-sizing: border-box; }}
body {{
  margin: 0; padding: 20px; background: var(--canvas); color: var(--t1);
  font-family: "Inter", "Segoe UI", "PingFang SC", "Microsoft YaHei UI", system-ui, sans-serif;
}}
.wrap {{ max-width: 1120px; margin: 0 auto; display: grid; gap: 14px; min-width: 0; }}
.card {{
  background: var(--surface); border: 1px solid var(--bezel); border-radius: 8px;
  min-width: 0; overflow: hidden;
}}
.head {{
  display: flex; justify-content: space-between; align-items: center; gap: 10px;
  padding: 12px 16px; border-bottom: 1px solid var(--border); flex-wrap: wrap;
}}
.head h1, .head h2 {{ margin: 0; font-size: 15px; }}
.toolbar {{ display: flex; gap: 8px; align-items: center; }}
.body {{ padding: 14px 16px; min-width: 0; }}
.grid {{
  display: grid; grid-template-columns: minmax(0, 1.1fr) minmax(0, 1.3fr);
  gap: 16px; align-items: center;
}}
.table-scroll {{ overflow-x: auto; max-width: 100%; }}
table {{ width: 100%; border-collapse: collapse; font-size: 12.2px; }}
th, td {{
  border-bottom: 1px solid var(--border); padding: 8px 8px; text-align: left;
  vertical-align: top; overflow-wrap: anywhere;
}}
th {{ font-size: 11px; color: var(--t3); background: var(--raised); white-space: nowrap; }}
.plain {{ color: var(--t2); font-size: 11px; margin-top: 2px; line-height: 1.4; }}
.est {{ font-family: ui-monospace, Consolas, monospace; font-size: 11.5px; }}
.prov {{ color: var(--t3); font-size: 11px; }}
.btn {{
  padding: 5px 10px; border-radius: 5px; border: 1px solid var(--border-strong);
  background: var(--raised); color: var(--t1); cursor: pointer; font-size: 12px;
  white-space: nowrap;
}}
@media (max-width: 880px) {{ .grid {{ grid-template-columns: minmax(0, 1fr); }} }}
</style>
</head>
<body>
<div class="wrap">
  <div class="card">
    <div class="head">
      <h1>
        <span data-i18n="title">仿真前物理可行性雷达图</span>
        · f0={inp["f_ghz"]} GHz · FBW={inp["bw_frac"]}
      </h1>
      <div class="toolbar">
        <button class="btn" id="langBtn" onclick="toggleLang()">EN</button>
        <button class="btn" id="thBtn" onclick="toggleTheme()">Bench Dark</button>
      </div>
    </div>
    <div class="body grid">
      <div>{radar_svg}</div>
      <div class="table-scroll">
        <table>
          <thead><tr>
            <th data-i18n="th_bound">物理极限</th>
            <th data-i18n="th_status">状态</th>
            <th data-i18n="th_est">参考估算</th>
            <th data-i18n="th_prov">公式出处</th>
          </tr></thead>
          <tbody>{rows_html}</tbody>
        </table>
        <p class="prov" data-i18n="foot_note">
          派生解析预审结果（not_a_solver_result=True），零外网 CDN 依赖。
        </p>
      </div>
    </div>
  </div>
  {poly_card}
  {prior_card}
</div>
<script>
const LANGS = {{
  zh: {{
    title: '仿真前物理可行性雷达图',
    th_bound: '物理极限', th_status: '状态', th_est: '参考估算', th_prov: '公式出处',
    prior_t: '历史先验参考点（派生数据）',
    poly_t: '认证可行域多胞体切片与 Chebyshev 球',
    exp_bf: '给定宽带负载下，无耗匹配网络能做到的最佳回波损耗上限。',
    exp_chu: '给定带宽与效率要求时，电小天线所需的最小电尺寸 ka 下界。',
    exp_cohn: '窄带滤波器（FBW ≤ 15%）在有限品质因数 Qu 下的最低插入损耗估算。',
    exp_friis: '前置损耗在室温热噪声下叠加参考 LNA 后的系统噪声系数底线。',
    foot_note: '派生解析预审结果（not_a_solver_result=True），零外网 CDN 依赖。',
    lang_btn: 'EN',
  }},
  en: {{
    title: 'Pre-Flight Physical Feasibility Map',
    th_bound: 'Bound', th_status: 'Status', th_est: 'Estimate', th_prov: 'Provenance',
    prior_t: 'Prior Points Overlay (Derived)',
    poly_t: 'Certified Feasibility Polytope Slices & Chebyshev Ball',
    exp_bf: 'Best return-loss ceiling achievable by a lossless matching network over this band.',
    exp_chu: 'Minimum electrical size ka required for a small antenna to meet this bandwidth.',
    exp_cohn: 'Minimum midband insertion loss for a narrowband (FBW ≤ 15%) finite-Qu filter.',
    exp_friis: 'System noise-figure floor from passive pre-loss at 290 K plus a 1 dB ref LNA.',
    foot_note: 'Derived analytical screening (not_a_solver_result=True). Zero-CDN.',
    lang_btn: '中文',
  }},
}};
let curLang = 'zh';
function applyLang(l) {{
  curLang = l === 'en' ? 'en' : 'zh';
  document.documentElement.lang = curLang === 'zh' ? 'zh-CN' : 'en';
  const d = LANGS[curLang];
  document.querySelectorAll('[data-i18n]').forEach(el => {{
    if (d[el.dataset.i18n]) el.textContent = d[el.dataset.i18n];
  }});
  document.getElementById('langBtn').textContent = d.lang_btn;
}}
function toggleLang() {{ applyLang(curLang === 'zh' ? 'en' : 'zh'); }}
function toggleTheme() {{
  const cur = document.documentElement.getAttribute('data-theme') || 'dark';
  const next = cur === 'dark' ? 'paper' : 'dark';
  document.documentElement.setAttribute('data-theme', next);
  document.getElementById('thBtn').textContent = next === 'dark' ? 'Bench Dark' : 'Lab Paper';
}}
applyLang('zh');
</script>
</body>
</html>
"""
