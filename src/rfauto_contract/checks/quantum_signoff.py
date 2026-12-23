"""Read-only RFPack v3 quantum_epr.json & superconducting EPR/Foster signoff."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult


def _parse_finite(
    payload: Mapping[str, Any], key: str, *, override: float | None = None
) -> tuple[float | None, str | None]:
    raw = override if override is not None else payload.get(key)
    if raw is None:
        return None, None
    if isinstance(raw, bool):
        return None, f"{key} must be numeric, got bool {raw!r}"
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None, f"{key} is non-numeric: {raw!r}"
    if not math.isfinite(val):
        return None, f"{key} is non-finite: {raw!r}"
    return val, None


def _hard_fail(rule_id: str, message: str, payload: Mapping[str, Any]) -> CheckResult:
    return CheckResult(
        rule_id=rule_id,
        category="rfpack",
        tier=VerdictTier.HARD_VIOLATION,
        status=CheckStatus.FAIL,
        provenance="RFPack v3 cryogenic quantum EPR & Foster sum-rule signoff.",
        message=f"HARD_VIOLATION: {message}",
        details=dict(payload),
    )


def check_quantum_epr_payload(
    payload: Mapping[str, Any],
    *,
    t1_min_us: float | None = None,
    n_bar: float | None = None,
) -> CheckResult:
    """Validate §15.1 quantum_epr.json (modes, EPR matrix, Foster sum rule, Purcell T1)."""
    rule_id = "rfpack.quantum_epr"
    for key in (
        "purcell_t1_us",
        "tls_q_factor",
        "tls_t1_us",
        "kinetic_inductance_nh_per_sq",
        "alpha_k",
        "n_crit",
        "temperature_mk",
    ):
        val, err = _parse_finite(payload, key)
        if err is not None:
            return _hard_fail(rule_id, err, payload)
        if key == "purcell_t1_us" and val is not None and val <= 0.0:
            return _hard_fail(rule_id, f"purcell_t1_us={val} must be > 0.", payload)
        if key == "alpha_k" and val is not None and not (0.0 <= val <= 1.0):
            return _hard_fail(rule_id, f"alpha_k={val} must lie in [0, 1].", payload)
        if key == "temperature_mk" and val is not None and val < 0.0:
            return _hard_fail(rule_id, f"temperature_mk={val} cannot be negative.", payload)

    t1_req, err = _parse_finite(payload, "t1_min_us", override=t1_min_us)
    if err is not None:
        return _hard_fail(rule_id, err, payload)
    n_bar_val, err = _parse_finite(payload, "n_bar", override=n_bar)
    if err is not None:
        return _hard_fail(rule_id, err, payload)

    modes = payload.get("modes_ghz")
    if isinstance(modes, list):
        for idx, m in enumerate(modes):
            if isinstance(m, bool) or not isinstance(m, (int, float)) or not math.isfinite(m):
                return _hard_fail(rule_id, f"modes_ghz[{idx}] is invalid: {m!r}.", payload)
            if float(m) <= 0.0:
                return _hard_fail(rule_id, f"modes_ghz[{idx}]={m} must be > 0.", payload)

    epr = payload.get("epr_matrix")
    if isinstance(epr, list) and epr:
        n_cols: int | None = None
        col_sums: list[float] = []
        for r_idx, row in enumerate(epr):
            if not isinstance(row, list):
                return _hard_fail(rule_id, f"epr_matrix[{r_idx}] must be a list.", payload)
            if n_cols is None:
                n_cols = len(row)
                col_sums = [0.0] * n_cols
            elif len(row) != n_cols:
                return _hard_fail(rule_id, "epr_matrix rows must have equal length.", payload)
            for c_idx, cell in enumerate(row):
                if (
                    isinstance(cell, bool)
                    or not isinstance(cell, (int, float))
                    or not math.isfinite(cell)
                ):
                    return _hard_fail(
                        rule_id, f"epr_matrix[{r_idx}][{c_idx}] invalid: {cell!r}.", payload
                    )
                fv = float(cell)
                if fv < 0.0 or fv > 1.0 + 1e-9:
                    return _hard_fail(
                        rule_id,
                        f"epr_matrix[{r_idx}][{c_idx}]={fv} violates [0, 1] bound.",
                        payload,
                    )
                col_sums[c_idx] += fv
        for c_idx, csum in enumerate(col_sums):
            if csum > 1.0 + 1e-6:
                return _hard_fail(
                    rule_id,
                    f"Foster EPR sum rule violated at junction {c_idx}: sum={csum:.6f} > 1.0.",
                    payload,
                )

    chi = payload.get("chi_mhz")
    if isinstance(chi, list):
        for r_idx, entry in enumerate(chi):
            vals = entry if isinstance(entry, list) else [entry]
            for v in vals:
                if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                    return _hard_fail(rule_id, f"chi_mhz[{r_idx}] non-finite: {v!r}.", payload)

    tls = payload.get("tls_epr_interfaces")
    if isinstance(tls, Mapping):
        t_sum = 0.0
        for tk, tv in tls.items():
            if isinstance(tv, bool) or not isinstance(tv, (int, float)) or not math.isfinite(tv):
                return _hard_fail(rule_id, f"tls_epr_interfaces[{tk}] invalid: {tv!r}.", payload)
            fv = float(tv)
            if fv < 0.0 or fv > 1.0 + 1e-9:
                return _hard_fail(
                    rule_id, f"tls_epr_interfaces[{tk}]={fv} violates [0, 1] bound.", payload
                )
            t_sum += fv
        if t_sum > 1.0 + 1e-6:
            return _hard_fail(
                rule_id,
                f"TLS participation sum={t_sum:.6f} exceeds 1.0 energy bound.",
                payload,
            )

    failures: list[str] = []
    purcell_t1 = payload.get("purcell_t1_us")
    if t1_req is not None and purcell_t1 is not None and float(purcell_t1) < t1_req:
        failures.append(f"purcell_t1_us={float(purcell_t1):.2f} < t1_min_us={t1_req:.2f}")
    n_crit = payload.get("n_crit")
    if n_bar_val is not None and n_crit is not None and n_bar_val > float(n_crit):
        failures.append(f"n_bar={n_bar_val:.2f} > n_crit={float(n_crit):.2f}")

    if failures:
        return CheckResult(
            rule_id=rule_id,
            category="rfpack",
            tier=VerdictTier.SPEC_ASSERTION,
            status=CheckStatus.FAIL,
            provenance="RFPack v3 cryogenic quantum EPR signoff.",
            message="quantum_epr target missed: " + "; ".join(failures) + ".",
            details=dict(payload),
        )

    return CheckResult(
        rule_id=rule_id,
        category="rfpack",
        tier=VerdictTier.SPEC_ASSERTION,
        status=CheckStatus.PASS,
        measured=float(purcell_t1) if isinstance(purcell_t1, (int, float)) else None,
        units="us" if isinstance(purcell_t1, (int, float)) else "",
        provenance="RFPack v3 cryogenic quantum EPR & Foster sum-rule signoff.",
        message="quantum_epr payload passed EPR/Foster/Purcell validation.",
        details=dict(payload),
    )
