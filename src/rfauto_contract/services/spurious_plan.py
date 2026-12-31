"""Interval-arithmetic mixer spurious planning service (m * f_LO +/- n * f_RF)."""

from __future__ import annotations

import json
import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

# Typical double-balanced mixer isolation/spur table (dBc relative to desired 1x1 output).
DEFAULT_SPUR_TABLE_DBC: dict[str, float] = {
    "0x1": -25.0,
    "1x0": -30.0,
    "2x1": -35.0,
    "1x2": -45.0,
    "3x1": -18.0,
    "1x3": -55.0,
    "2x2": -58.0,
    "3x2": -52.0,
    "2x3": -62.0,
    "3x3": -48.0,
    "4x1": -65.0,
    "1x4": -70.0,
    "5x1": -42.0,
}


class SpuriousPlanSpec(BaseModel):
    """Strict input specification for mixer spurious frequency planning."""

    model_config = ConfigDict(extra="forbid")

    f_rf_min_hz: float = Field(gt=0.0)
    f_rf_max_hz: float = Field(gt=0.0)
    f_if_min_hz: float = Field(gt=0.0)
    f_if_max_hz: float = Field(gt=0.0)
    f_lo_min_hz: float | None = Field(default=None, gt=0.0)
    f_lo_max_hz: float | None = Field(default=None, gt=0.0)
    injection: Literal["high_side", "low_side", "auto"] = "auto"
    mode: Literal["downconvert", "upconvert"] = "downconvert"
    max_m: int = Field(default=5, ge=1, le=12)
    max_n: int = Field(default=5, ge=1, le=12)
    guard_band_hz: float = Field(default=0.0, ge=0.0)
    target_sfdr_dbc: float = Field(default=55.0, gt=0.0)
    spur_table_dbc: dict[str, float] | None = None

    @model_validator(mode="after")
    def _validate_bands(self) -> SpuriousPlanSpec:
        if self.f_rf_max_hz < self.f_rf_min_hz:
            raise ValueError("f_rf_max_hz must be >= f_rf_min_hz.")
        if self.f_if_max_hz < self.f_if_min_hz:
            raise ValueError("f_if_max_hz must be >= f_if_min_hz.")
        if (self.f_lo_min_hz is None) != (self.f_lo_max_hz is None):
            raise ValueError("Provide both f_lo_min_hz and f_lo_max_hz, or omit both.")
        if (
            self.f_lo_min_hz is not None
            and self.f_lo_max_hz is not None
            and self.f_lo_max_hz < self.f_lo_min_hz
        ):
            raise ValueError("f_lo_max_hz must be >= f_lo_min_hz.")
        return self


def _abs_interval(lo: float, hi: float) -> tuple[float, float]:
    """Exact range of |x| for x in [lo, hi]."""
    if lo <= 0.0 <= hi:
        return 0.0, max(abs(lo), abs(hi))
    return min(abs(lo), abs(hi)), max(abs(lo), abs(hi))


def _lookup_spur_dbc(m: int, n: int, table: dict[str, float]) -> float:
    key = f"{m}x{n}"
    if key in table:
        return float(table[key])
    # Conservative empirical falloff for unlisted higher-order products.
    return float(max(-110.0, -20.0 - 10.0 * (m + n)))


def _evaluate_side(
    spec: SpuriousPlanSpec,
    side: Literal["high_side", "low_side"],
    table: dict[str, float],
) -> dict[str, Any]:
    f_rf_lo, f_rf_hi = spec.f_rf_min_hz, spec.f_rf_max_hz
    f_if_lo, f_if_hi = spec.f_if_min_hz, spec.f_if_max_hz
    f_if_mid = 0.5 * (f_if_lo + f_if_hi)
    f_rf_mid = 0.5 * (f_rf_lo + f_rf_hi)
    coupled_lo = spec.f_lo_min_hz is None or spec.f_lo_max_hz is None
    if not coupled_lo:
        assert spec.f_lo_min_hz is not None and spec.f_lo_max_hz is not None
        lo_min, lo_max = spec.f_lo_min_hz, spec.f_lo_max_hz
    elif side == "high_side":
        if spec.mode == "upconvert":
            # High-side LO for upconversion: f_LO > f_out (= f_IF), i.e. f_LO = f_IF + f_RF.
            lo_min = f_if_lo + f_rf_lo
            lo_max = f_if_hi + f_rf_hi
        else:
            lo_min = f_rf_lo + f_if_mid
            lo_max = f_rf_hi + f_if_mid
    else:
        if spec.mode == "upconvert":
            # Low-side LO for upconversion: f_LO < f_out (= f_IF), i.e. f_LO = f_IF - f_RF.
            lo_min = f_if_lo - f_rf_hi
            lo_max = f_if_hi - f_rf_lo
            if lo_max <= 0.0:
                return {
                    "injection": side,
                    "applicable": False,
                    "reason": "Upconversion low-side LO (f_IF - f_RF) is non-positive.",
                    "lo_range_hz": None,
                    "f_lo_range_hz": None,
                    "hit_count": 0,
                    "in_band_hit_count": 0,
                    "critical_hit_count": 0,
                    "hits": [],
                    "nearest_miss_hz": None,
                    "nearest_miss_dbc": None,
                    "worst_spur_dbc": None,
                    "score": 1e12,
                }
            lo_min = max(0.0, lo_min)
        elif f_rf_lo < f_if_mid:
            return {
                "injection": side,
                "applicable": False,
                "reason": "Low-side LO would be negative (f_rf_min < f_if_mid).",
                "lo_range_hz": None,
                "f_lo_range_hz": None,
                "hit_count": 0,
                "in_band_hit_count": 0,
                "critical_hit_count": 0,
                "hits": [],
                "nearest_miss_hz": None,
                "nearest_miss_dbc": None,
                "worst_spur_dbc": None,
                "score": 1e12,
            }
        else:
            lo_min = f_rf_lo - f_if_mid
            lo_max = f_rf_hi - f_if_mid

    if_guard_lo = max(0.0, f_if_lo - spec.guard_band_hz)
    if_guard_hi = f_if_hi + spec.guard_band_hz

    hits: list[dict[str, Any]] = []
    nearest_miss_hz = float("inf")
    nearest_miss_dbc: float | None = None

    for m in range(spec.max_m + 1):
        for n in range(spec.max_n + 1):
            if m == 0 and n == 0:
                continue
            for sign in (-1, 1):
                # Exclude the desired fundamental product.
                if spec.mode == "downconvert" and m == 1 and n == 1 and sign == -1:
                    continue
                if spec.mode == "upconvert" and (
                    (side == "high_side" and m == 1 and n == 1 and sign == -1)
                    or (side == "low_side" and m == 1 and n == 1 and sign == 1)
                ):
                    continue
                if m == 0 and sign == -1:
                    continue
                if n == 0 and sign == -1:
                    continue
                if coupled_lo:
                    # Exact coupled interval over BOTH f_RF in [f_rf_lo, f_rf_hi] and
                    # f_IF in [f_if_lo, f_if_hi] (fixes half-IF 2*LO - 2*RF collapsing to a point).
                    if spec.mode == "upconvert":
                        # high_side: f_LO = f_IF + f_RF => m*(f_IF + f_RF) + sign*n*f_RF
                        # low_side:  f_LO = f_IF - f_RF => m*(f_IF - f_RF) + sign*n*f_RF
                        off_sign = m
                        slope = (m if side == "high_side" else -m) + sign * n
                    else:
                        off_sign = m if side == "high_side" else -m
                        slope = m + sign * n
                    corners = [
                        slope * f_rf_lo + off_sign * f_if_lo,
                        slope * f_rf_lo + off_sign * f_if_hi,
                        slope * f_rf_hi + off_sign * f_if_lo,
                        slope * f_rf_hi + off_sign * f_if_hi,
                    ]
                    raw_lo, raw_hi = min(corners), max(corners)
                else:
                    raw_lo = m * lo_min + sign * n * (f_rf_hi if sign < 0 else f_rf_lo)
                    raw_hi = m * lo_max + sign * n * (f_rf_lo if sign < 0 else f_rf_hi)
                s_lo, s_hi = _abs_interval(raw_lo, raw_hi)
                ov_lo = max(s_lo, if_guard_lo)
                ov_hi = min(s_hi, if_guard_hi)
                lvl_dbc = _lookup_spur_dbc(m, n, table)
                if ov_hi >= ov_lo:
                    severity = (
                        "CRITICAL"
                        if lvl_dbc > -spec.target_sfdr_dbc
                        else "WARN"
                        if lvl_dbc > -spec.target_sfdr_dbc - 10.0
                        else "LOW"
                    )
                    hits.append(
                        {
                            "m": m,
                            "n": n,
                            "sign": "+" if sign > 0 else "-",
                            "order": m + n,
                            "expr": f"|{m}*LO {'+' if sign > 0 else '-'} {n}*RF|",
                            "spur_band_hz": [round(s_lo, 2), round(s_hi, 2)],
                            "overlap_if_hz": round(ov_hi - ov_lo, 2),
                            "est_level_dbc": round(lvl_dbc, 2),
                            "severity": severity,
                        }
                    )
                else:
                    dist = min(abs(s_lo - if_guard_hi), abs(if_guard_lo - s_hi))
                    if dist < nearest_miss_hz:
                        nearest_miss_hz = dist
                        nearest_miss_dbc = lvl_dbc

    hits.sort(key=lambda h: (-float(h["est_level_dbc"]), int(h["order"])))
    crit_cnt = sum(1 for h in hits if h["severity"] == "CRITICAL")
    worst_dbc: float | None = float(hits[0]["est_level_dbc"]) if hits else None

    # Deterministic IF filter rejection advice based on nearest-miss spur
    req_rej_db = (
        max(0.0, nearest_miss_dbc + spec.target_sfdr_dbc)
        if nearest_miss_dbc is not None
        else 0.0
    )
    filter_advice = (
        f"Require >= {req_rej_db:.1f} dB rejection at {nearest_miss_hz / 1e6:.2f} MHz offset "
        f"from IF guard band."
        if math.isfinite(nearest_miss_hz) and nearest_miss_dbc is not None and req_rej_db > 0.0
        else "No critical out-of-band adjacent spur requires extra IF selectivity."
    )
    score = (
        crit_cnt * 1000.0
        + (max(0.0, worst_dbc + 120.0) * 5.0 if worst_dbc is not None else 0.0)
        + len(hits)
    )
    return {
        "injection": side,
        "f_lo_range_hz": [round(lo_min, 2), round(lo_max, 2)],
        "f_rf_mid_hz": round(f_rf_mid, 2),
        "in_band_hit_count": len(hits),
        "critical_hit_count": crit_cnt,
        "worst_spur_dbc": round(worst_dbc, 2) if worst_dbc is not None else None,
        "nearest_miss_hz": round(nearest_miss_hz, 2) if math.isfinite(nearest_miss_hz) else None,
        "nearest_miss_dbc": round(nearest_miss_dbc, 2) if nearest_miss_dbc is not None else None,
        "score": round(score, 3),
        "filter_advice": filter_advice,
        "hits": hits,
    }


def evaluate_spurious_plan(spec: SpuriousPlanSpec) -> dict[str, Any]:
    """Enumerate mixer spurious products via exact interval arithmetic."""
    table = dict(DEFAULT_SPUR_TABLE_DBC)
    if spec.spur_table_dbc:
        table.update(spec.spur_table_dbc)

    sides: list[Literal["high_side", "low_side"]] = (
        ["high_side", "low_side"] if spec.injection == "auto" else [spec.injection]
    )
    results = {s: _evaluate_side(spec, s, table) for s in sides}
    best_side = min(sides, key=lambda s: float(results[s]["score"]))
    best_applicable = bool(results[best_side].get("applicable", True))
    status_str = (
        "FAIL"
        if (not best_applicable or results[best_side]["critical_hit_count"] > 0)
        else "PASS"
    )
    out: dict[str, Any] = {
        "schema_version": "1.0",
        "derived": True,
        "mode": spec.mode,
        "recommended_injection": best_side,
        "target_sfdr_dbc": spec.target_sfdr_dbc,
        "max_m": spec.max_m,
        "max_n": spec.max_n,
        "guard_band_hz": spec.guard_band_hz,
        "status": status_str,
        "plans": results,
    }
    if not best_applicable and results[best_side].get("reason"):
        out["reason"] = results[best_side]["reason"]
    json.dumps(out, allow_nan=False)
    return out
