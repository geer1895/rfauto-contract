"""Read-only 3D thermo-elastic Ruze & multipactor/corona RFPack signoff checks."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from rfauto_contract.bounds.array_mimo_ruze import compute_ruze_gain_loss_db
from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult

_C0 = 299_792_458.0


def _parse_finite_float(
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


def _hard_fail(
    rule_id: str,
    message: str,
    payload: Mapping[str, Any],
    *,
    measured: float | None = None,
    limit: float | None = None,
    margin: float | None = None,
    units: str = "",
    hint: str = "",
) -> CheckResult:
    return CheckResult(
        rule_id=rule_id,
        category="rfpack",
        tier=VerdictTier.HARD_VIOLATION,
        status=CheckStatus.FAIL,
        measured=measured,
        limit=limit,
        margin=margin,
        units=units,
        provenance="RFPack v3 multiphysics physical consistency & breakdown signoff.",
        message=f"HARD_VIOLATION: {message}",
        remediation_hint=hint,
        details=dict(payload),
    )


def check_multiphysics_stress_payload(
    payload: Mapping[str, Any],
    *,
    t_limit_c: float | None = None,
    yield_strength_mpa: float | None = None,
    max_ruze_loss_db: float | None = None,
) -> CheckResult:
    """Validate §15.1 multiphysics_stress.json with Ruze gain-loss & sidelobe attribution."""
    rule_id = "rfpack.multiphysics_stress"
    numeric_keys = (
        "t_max_c",
        "von_mises_max_mpa",
        "max_displacement_um",
        "surface_rms_um",
        "delta_f0_hz",
        "freq_hz",
        "safety_factor",
    )
    vals: dict[str, float | None] = {}
    for key in numeric_keys:
        val, err = _parse_finite_float(payload, key)
        if err is not None:
            return _hard_fail(rule_id, err, payload, hint="Fix non-finite/invalid stress fields.")
        vals[key] = val

    t_lim, err = _parse_finite_float(payload, "t_limit_c", override=t_limit_c)
    if err is not None:
        return _hard_fail(rule_id, err, payload)
    y_lim, err = _parse_finite_float(payload, "yield_strength_mpa", override=yield_strength_mpa)
    if err is not None:
        return _hard_fail(rule_id, err, payload)
    ruze_lim, err = _parse_finite_float(payload, "max_ruze_loss_db", override=max_ruze_loss_db)
    if err is not None:
        return _hard_fail(rule_id, err, payload)

    t_max_c = vals["t_max_c"]
    vm_mpa = vals["von_mises_max_mpa"]
    disp_um = vals["max_displacement_um"]
    rms_um = vals["surface_rms_um"]
    freq_hz = vals["freq_hz"]
    sf = vals["safety_factor"]

    if t_max_c is not None and t_max_c < -273.15:
        return _hard_fail(
            rule_id,
            f"t_max_c={t_max_c:.2f} C is below absolute zero (-273.15 C).",
            payload,
            measured=t_max_c,
            limit=-273.15,
            margin=t_max_c - (-273.15),
            units="C",
        )
    if vm_mpa is not None and vm_mpa < 0.0:
        return _hard_fail(
            rule_id,
            f"von_mises_max_mpa={vm_mpa:.4f} cannot be negative.",
            payload,
            measured=vm_mpa,
            limit=0.0,
            margin=vm_mpa,
            units="MPa",
        )
    if disp_um is not None and disp_um < 0.0:
        return _hard_fail(
            rule_id,
            f"max_displacement_um={disp_um:.4f} cannot be negative.",
            payload,
            measured=disp_um,
            limit=0.0,
            margin=disp_um,
            units="um",
        )
    if rms_um is not None and rms_um < 0.0:
        return _hard_fail(
            rule_id,
            f"surface_rms_um={rms_um:.4f} cannot be negative.",
            payload,
            measured=rms_um,
            limit=0.0,
            margin=rms_um,
            units="um",
        )
    if freq_hz is not None and freq_hz <= 0.0:
        return _hard_fail(
            rule_id,
            f"freq_hz={freq_hz!r} must be strictly positive.",
            payload,
            measured=freq_hz,
            limit=0.0,
            units="Hz",
        )
    if y_lim is not None and y_lim <= 0.0:
        return _hard_fail(
            rule_id,
            f"yield_strength_mpa={y_lim!r} must be strictly positive.",
            payload,
            measured=y_lim,
            limit=0.0,
            units="MPa",
        )
    if ruze_lim is not None and ruze_lim < 0.0:
        return _hard_fail(
            rule_id,
            f"max_ruze_loss_db={ruze_lim!r} cannot be negative.",
            payload,
            measured=ruze_lim,
            limit=0.0,
            units="dB",
        )

    ruze_loss_db: float | None = None
    scatter_frac: float | None = None
    est_sll_rise_db: float | None = None
    if rms_um is not None and freq_hz is not None:
        sigma_m = rms_um * 1e-6
        ruze_loss_db = abs(compute_ruze_gain_loss_db(sigma_m, freq_hz))
        lam = _C0 / freq_hz
        phase_var = (4.0 * math.pi * sigma_m / lam) ** 2
        scatter_frac = max(0.0, 1.0 - math.exp(-phase_var))
        # Scatter-floor estimate referenced to a nominal -20 dB sidelobe level.
        est_sll_rise_db = 10.0 * math.log10(1.0 + scatter_frac / 0.01)

    details = dict(payload)
    if ruze_loss_db is not None:
        details["ruze_loss_db"] = round(ruze_loss_db, 9)
        details["ruze_scatter_fraction"] = round(scatter_frac or 0.0, 9)
        details["est_sll_rise_db_ref20"] = round(est_sll_rise_db or 0.0, 9)

    if payload.get("converged") is False:
        if payload.get("hard_violation") is True:
            return _hard_fail(
                rule_id,
                "multiphysics_stress failed to converge and flagged hard_violation=True.",
                details,
            )
        return CheckResult(
            rule_id=rule_id,
            category="rfpack",
            tier=VerdictTier.SPEC_ASSERTION,
            status=CheckStatus.FAIL,
            provenance="RFPack v3 thermo-elastic/Ruze signoff.",
            message="multiphysics_stress reported converged=False.",
            remediation_hint="Re-run coupled EM-thermo-elastic solver until convergence.",
            details=details,
        )

    failures: list[str] = []
    margins: list[float] = []
    if y_lim is not None and vm_mpa is not None:
        s_margin = y_lim - vm_mpa
        margins.append(s_margin)
        if s_margin < 0.0:
            failures.append(f"von_mises={vm_mpa:.2f} MPa > yield={y_lim:.2f} MPa")
    if sf is not None and sf < 1.0:
        failures.append(f"safety_factor={sf:.3f} < 1.0")
    if t_lim is not None and t_max_c is not None:
        t_margin = t_lim - t_max_c
        margins.append(t_margin)
        if t_margin < 0.0:
            failures.append(f"t_max_c={t_max_c:.2f} C > limit={t_lim:.2f} C")
    if ruze_lim is not None and ruze_loss_db is not None:
        r_margin = ruze_lim - ruze_loss_db
        margins.append(r_margin)
        if r_margin < 0.0:
            failures.append(f"ruze_loss={ruze_loss_db:.4f} dB > max={ruze_lim:.4f} dB")

    if failures:
        return CheckResult(
            rule_id=rule_id,
            category="rfpack",
            tier=VerdictTier.SPEC_ASSERTION,
            status=CheckStatus.FAIL,
            measured=round(ruze_loss_db, 6) if ruze_loss_db is not None else vm_mpa,
            limit=ruze_lim if ruze_lim is not None else y_lim,
            margin=round(min(margins), 6) if margins else None,
            units="dB" if ruze_loss_db is not None and ruze_lim is not None else "MPa",
            provenance="RFPack v3 thermo-elastic + Ruze (1966) combined signoff.",
            message="multiphysics_stress limit exceeded: " + "; ".join(failures) + ".",
            remediation_hint="Reduce thermal load, stiffen enclosure, or relax operating power.",
            details=details,
        )

    parts = ["multiphysics_stress PASS"]
    if t_max_c is not None:
        parts.append(f"Tmax={t_max_c:.1f} C")
    if vm_mpa is not None:
        parts.append(f"VM={vm_mpa:.2f} MPa")
    if ruze_loss_db is not None:
        parts.append(f"Ruze={ruze_loss_db:.4f} dB")
    return CheckResult(
        rule_id=rule_id,
        category="rfpack",
        tier=VerdictTier.SPEC_ASSERTION,
        status=CheckStatus.PASS,
        measured=round(ruze_loss_db, 6) if ruze_loss_db is not None else vm_mpa,
        limit=ruze_lim if ruze_lim is not None else y_lim,
        margin=round(min(margins), 6) if margins else None,
        units="dB" if ruze_loss_db is not None and ruze_lim is not None else "MPa",
        provenance="RFPack v3 thermo-elastic + Ruze (1966) combined signoff.",
        message=", ".join(parts) + ".",
        details=details,
    )


def check_multipactor_margin_payload(
    payload: Mapping[str, Any],
    *,
    min_margin_db: float = 6.0,
) -> CheckResult:
    """Validate §15.1 multipactor_margin.json (vacuum multipactor & Paschen corona)."""
    rule_id = "rfpack.multipactor_margin"
    numeric_keys = (
        "margin_db",
        "corona_margin_db",
        "p_threshold_w",
        "corona_threshold_w",
        "p_operating_w",
        "gap_mm",
        "e_peak_v_per_m",
        "sey_max",
        "pressure_torr",
        "freq_ghz",
    )
    vals: dict[str, float | None] = {}
    for key in numeric_keys:
        val, err = _parse_finite_float(payload, key)
        if err is not None:
            return _hard_fail(
                rule_id,
                err,
                payload,
                hint="Fix non-finite/invalid multipactor margin fields.",
            )
        vals[key] = val

    margin_db = vals["margin_db"]
    corona_db = vals["corona_margin_db"]
    p_th = vals["p_threshold_w"]
    gap_mm = vals["gap_mm"]
    raw_status = str(payload.get("status") or "").strip().upper()

    if p_th is not None and p_th < 0.0:
        return _hard_fail(
            rule_id,
            f"p_threshold_w={p_th:.4f} W cannot be negative.",
            payload,
            measured=p_th,
            limit=0.0,
            margin=p_th,
            units="W",
        )
    if gap_mm is not None and gap_mm <= 0.0:
        return _hard_fail(
            rule_id,
            f"gap_mm={gap_mm:.4f} mm must be strictly positive.",
            payload,
            measured=gap_mm,
            limit=0.0,
            units="mm",
        )

    margin_candidates = [m for m in (margin_db, corona_db) if m is not None]
    eff_margin = min(margin_candidates) if margin_candidates else None

    if raw_status == "HARD_VIOLATION" or (eff_margin is not None and eff_margin < 0.0):
        return _hard_fail(
            rule_id,
            (
                f"RF breakdown condition detected (effective margin={eff_margin:.3f} dB, "
                f"status={raw_status or 'N/A'})."
                if eff_margin is not None
                else f"Multipactor payload reported status={raw_status}."
            ),
            payload,
            measured=round(eff_margin, 6) if eff_margin is not None else None,
            limit=0.0,
            margin=round(eff_margin, 6) if eff_margin is not None else None,
            units="dB",
            hint="Increase gap, apply low-SEY coating (TiN/Alodine), or reduce RF power.",
        )

    if raw_status == "OUT_OF_SCOPE" and eff_margin is None:
        return CheckResult(
            rule_id=rule_id,
            category="rfpack",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.OUT_OF_SCOPE,
            provenance="RFPack v3 multipactor / Paschen corona signoff.",
            message="multipactor_margin payload abstained (OUT_OF_SCOPE).",
            details=dict(payload),
        )

    if raw_status == "FAIL" or (eff_margin is not None and eff_margin < min_margin_db):
        return CheckResult(
            rule_id=rule_id,
            category="rfpack",
            tier=VerdictTier.SPEC_ASSERTION,
            status=CheckStatus.FAIL,
            measured=round(eff_margin, 6) if eff_margin is not None else None,
            limit=float(min_margin_db),
            margin=round(eff_margin - min_margin_db, 6) if eff_margin is not None else None,
            units="dB",
            provenance="RFPack v3 multipactor / Paschen corona signoff.",
            message=(
                f"multipactor_margin below {min_margin_db:.1f} dB safety threshold "
                f"(margin={eff_margin:.3f} dB, status={raw_status or 'FAIL'})."
                if eff_margin is not None
                else f"multipactor_margin reported status={raw_status}."
            ),
            remediation_hint="Improve breakdown margin above spaceflight 6 dB threshold.",
            details=dict(payload),
        )

    if raw_status == "WARN":
        return CheckResult(
            rule_id=rule_id,
            category="rfpack",
            tier=VerdictTier.MODEL_BENCHMARK,
            status=CheckStatus.WARN,
            measured=round(eff_margin, 6) if eff_margin is not None else None,
            limit=float(min_margin_db),
            margin=round(eff_margin - min_margin_db, 6) if eff_margin is not None else None,
            units="dB",
            provenance="RFPack v3 multipactor / Paschen corona signoff.",
            message=f"multipactor_margin warning (margin={eff_margin}, status=WARN).",
            details=dict(payload),
        )

    return CheckResult(
        rule_id=rule_id,
        category="rfpack",
        tier=VerdictTier.SPEC_ASSERTION,
        status=CheckStatus.PASS,
        measured=round(eff_margin, 6) if eff_margin is not None else None,
        limit=float(min_margin_db),
        margin=round(eff_margin - min_margin_db, 6) if eff_margin is not None else None,
        units="dB",
        provenance="RFPack v3 multipactor / Paschen corona signoff.",
        message=(
            f"multipactor_margin PASS (margin={eff_margin:.3f} dB >= {min_margin_db:.1f} dB)."
            if eff_margin is not None
            else "multipactor_margin PASS."
        ),
        details=dict(payload),
    )
