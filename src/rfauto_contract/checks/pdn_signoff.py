"""Read-only Power Distribution Network (PDN) target impedance & anti-resonance signoff.

Supports 1-port self-impedance Z11(f) and 2-port Shunt-Thru Z21(f) from Touchstone
networks without mutating source files or applying silent passivity enforcement.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field
from scipy.signal import find_peaks

from rfauto_contract.checks.forensics import check_passivity
from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, NetworkData
from rfauto_contract.io.touchstone import load_touchstone


class PdnTargetBand(BaseModel):
    """Frequency-dependent PDN target impedance segment."""

    model_config = ConfigDict(extra="forbid")

    f_min_hz: float = Field(ge=0.0)
    f_max_hz: float = Field(gt=0.0)
    z_target_ohm: float = Field(gt=0.0)


class PdnSignoffSpec(BaseModel):
    """Strict configuration for PDN target impedance & anti-resonance verification."""

    model_config = ConfigDict(extra="forbid")

    vdd_v: float | None = Field(default=None, gt=0.0)
    ripple_frac: float = Field(default=0.03, gt=0.0, lt=1.0)
    ripple_v: float | None = Field(default=None, gt=0.0)
    delta_i_max_a: float | None = Field(default=None, gt=0.0)
    target_profile: list[PdnTargetBand] | None = None
    mode: Literal["auto", "z11", "shunt_thru_z21"] = "auto"
    z0_ohm: float | None = Field(default=None, gt=0.0)
    passivity_tol: float = Field(default=1e-3, gt=0.0)
    min_peak_prominence_ohm: float = Field(default=0.0, ge=0.0)


def _compute_target_curve(
    freqs_hz: npt.NDArray[np.float64], spec: PdnSignoffSpec
) -> tuple[npt.NDArray[np.float64] | None, float | None]:
    """Compute pointwise target impedance curve and nominal scalar baseline."""
    base_target: float | None = None
    if spec.vdd_v is not None and spec.delta_i_max_a is not None:
        v_rip = spec.ripple_v if spec.ripple_v is not None else spec.vdd_v * spec.ripple_frac
        base_target = float(v_rip / spec.delta_i_max_a)

    if base_target is None and not spec.target_profile:
        return None, None

    init_val = base_target if base_target is not None else float("inf")
    z_tgt = np.full(freqs_hz.size, init_val, dtype=np.float64)
    if spec.target_profile:
        for band in spec.target_profile:
            mask = (freqs_hz >= band.f_min_hz) & (freqs_hz <= band.f_max_hz)
            z_tgt[mask] = np.minimum(z_tgt[mask], float(band.z_target_ohm))
    if not np.any(np.isfinite(z_tgt)):
        return None, base_target
    return z_tgt, base_target


def _estimate_peak_q(
    freqs_hz: npt.NDArray[np.float64], z_mag: npt.NDArray[np.float64], idx: int
) -> float | None:
    """Estimate resonator Q factor from -3 dB (1/sqrt(2)) half-power bandwidth."""
    z_pk = float(z_mag[idx])
    f_pk = float(freqs_hz[idx])
    if z_pk <= 1e-12 or f_pk <= 0.0:
        return None
    level = z_pk / math.sqrt(2.0)
    lo = idx
    while lo > 0 and float(z_mag[lo - 1]) >= level:
        lo -= 1
    hi = idx
    while hi < z_mag.size - 1 and float(z_mag[hi + 1]) >= level:
        hi += 1
    bw = float(freqs_hz[hi] - freqs_hz[lo])
    if bw <= 1e-9:
        return None
    return round(f_pk / bw, 3)


def evaluate_pdn_signoff(
    pdn_source: NetworkData | str | Path,
    spec: PdnSignoffSpec | None = None,
) -> CheckResult:
    """Evaluate PDN impedance against target mask and detect anti-resonance peaks."""
    cfg = spec if spec is not None else PdnSignoffSpec()
    net = pdn_source if isinstance(pdn_source, NetworkData) else load_touchstone(pdn_source)

    if not net.is_finite or not net.is_freq_strictly_ascending or net.n_freqs < 4:
        return CheckResult(
            rule_id="checks.pdn.signoff",
            category="pdn",
            tier=VerdictTier.SPEC_ASSERTION,
            status=CheckStatus.OUT_OF_SCOPE,
            message="Abstained: PDN signoff requires >= 4 finite strictly ascending frequencies.",
        )

    z_tgt, base_target = _compute_target_curve(net.freq_hz, cfg)
    if z_tgt is None:
        return CheckResult(
            rule_id="checks.pdn.signoff",
            category="pdn",
            tier=VerdictTier.SPEC_ASSERTION,
            status=CheckStatus.OUT_OF_SCOPE,
            message=(
                "Abstained: provide (vdd_v, delta_i_max_a) or target_profile "
                "covering the sweep band."
            ),
        )

    # Hard passivity axiom guard: never silently clamp illegal active gain on passive PDN.
    pas = check_passivity(net, tol=cfg.passivity_tol)
    if pas.status == CheckStatus.FAIL:
        return CheckResult(
            rule_id="checks.pdn.signoff",
            category="pdn",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.FAIL,
            measured=pas.measured,
            limit=pas.limit,
            margin=pas.margin,
            units="singular_value",
            worst_freq_hz=pas.worst_freq_hz,
            provenance=(
                "PDN passive energy conservation axiom check (no silent passivity clamping)."
            ),
            message=(
                "HARD_VIOLATION: PDN network violates passivity; refusing silent enforcement. "
                + pas.message
            ),
            remediation_hint=(
                "Fix EM mesh/port setup or calibration; never clamp passivity to mask errors."
            ),
            details={
                "schema_version": "1.0",
                "status": "HARD_VIOLATION",
                "passivity_sigma_max": pas.measured,
                "derived": True,
            },
        )

    z0_val = cfg.z0_ohm if cfg.z0_ohm is not None else float(np.real(net.z0[0]))
    if not math.isfinite(z0_val) or z0_val <= 0.0:
        z0_val = 50.0

    use_shunt = cfg.mode == "shunt_thru_z21" or (cfg.mode == "auto" and net.n_ports >= 2)
    if use_shunt and net.n_ports >= 2:
        s21 = net.s[:, 1, 0]
        den = 1.0 - s21
        safe_den = np.where(np.abs(den) > 1e-12, den, 1e-12 + 0j)
        z_complex = 0.5 * z0_val * (s21 / safe_den)
        mode_used = "shunt_thru_z21"
    else:
        s11 = net.s[:, 0, 0]
        den = 1.0 - s11
        safe_den = np.where(np.abs(den) > 1e-12, den, 1e-12 + 0j)
        z_complex = z0_val * ((1.0 + s11) / safe_den)
        mode_used = "z11"

    z_mag = np.abs(z_complex)
    finite_mask = np.isfinite(z_tgt) & np.isfinite(z_mag)
    if not np.any(finite_mask):
        return CheckResult(
            rule_id="checks.pdn.signoff",
            category="pdn",
            tier=VerdictTier.SPEC_ASSERTION,
            status=CheckStatus.OUT_OF_SCOPE,
            message="Abstained: target_profile does not overlap channel frequency sweep.",
        )

    margins = np.where(finite_mask, z_tgt - z_mag, np.inf)
    worst_idx = int(np.argmin(margins))
    worst_margin_ohm = float(margins[worst_idx])
    worst_freq_hz = float(net.freq_hz[worst_idx])
    worst_z_ohm = float(z_mag[worst_idx])
    worst_tgt_ohm = float(z_tgt[worst_idx])

    # Detect anti-resonance peaks
    z_span = float(np.max(z_mag[finite_mask]) - np.min(z_mag[finite_mask]))
    prom = (
        cfg.min_peak_prominence_ohm
        if cfg.min_peak_prominence_ohm > 0.0
        else max(1e-5, 0.05 * z_span)
    )
    peak_indices, _ = find_peaks(z_mag, prominence=prom)
    anti_resonances: list[dict[str, Any]] = []
    for pidx in peak_indices:
        if not finite_mask[pidx]:
            continue
        zp = float(z_mag[pidx])
        zt = float(z_tgt[pidx])
        anti_resonances.append(
            {
                "freq_hz": round(float(net.freq_hz[pidx]), 2),
                "z_peak_ohm": round(zp, 6),
                "z_target_ohm": round(zt, 6),
                "q_est": _estimate_peak_q(net.freq_hz, z_mag, int(pidx)),
                "exceeds_target": bool(zp > zt),
            }
        )

    exceeded = worst_margin_ohm < 0.0
    status = CheckStatus.FAIL if exceeded else CheckStatus.PASS
    remediation = None
    if exceeded:
        # Suggest shunt capacitance targeting Xc ~= worst_tgt_ohm at worst_freq_hz.
        c_est_nf = 1.0 / max(2.0 * math.pi * worst_freq_hz * worst_tgt_ohm, 1e-18) * 1e9
        remediation = (
            f"Add decoupling capacitance (~{c_est_nf:.2f} nF) or controlled ESR damping "
            f"near {worst_freq_hz / 1e6:.2f} MHz to suppress |Z|={worst_z_ohm:.4g} Ohm "
            f"below target {worst_tgt_ohm:.4g} Ohm."
        )

    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "status": status.value,
        "mode_used": mode_used,
        "z0_ohm": round(z0_val, 4),
        "z_target_base_ohm": round(base_target, 6) if base_target is not None else None,
        "z_max_ohm": round(float(np.max(z_mag[finite_mask])), 6),
        "z_worst_ohm": round(worst_z_ohm, 6),
        "z_target_at_worst_ohm": round(worst_tgt_ohm, 6),
        "margin_ohm": round(worst_margin_ohm, 6),
        "worst_freq_hz": round(worst_freq_hz, 2),
        "anti_resonance_count": len(anti_resonances),
        "anti_resonances_exceeded": sum(1 for a in anti_resonances if a["exceeds_target"]),
        "anti_resonances": anti_resonances,
        "remediation_hint": remediation,
        "derived": True,
    }
    json.dumps(payload, allow_nan=False)

    return CheckResult(
        rule_id="checks.pdn.signoff",
        category="pdn",
        tier=VerdictTier.SPEC_ASSERTION,
        status=status,
        measured=round(worst_z_ohm, 6),
        limit=round(worst_tgt_ohm, 6),
        margin=round(worst_margin_ohm, 6),
        units="Ohm",
        worst_freq_hz=worst_freq_hz,
        provenance=f"PDN {mode_used} impedance & anti-resonance peak check.",
        message=(
            f"PDN ({mode_used}): worst |Z|={worst_z_ohm:.4g} Ohm vs "
            f"target {worst_tgt_ohm:.4g} Ohm at {worst_freq_hz / 1e6:.2f} MHz "
            f"(margin={worst_margin_ohm:.4g} Ohm, anti-resonances={len(anti_resonances)})."
        ),
        remediation_hint=remediation,
        details=payload,
    )


def _parse_pdn_finite(payload: dict[str, Any], key: str) -> tuple[float | None, str | None]:
    raw = payload.get(key)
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


def check_pdn_signoff_payload(payload: dict[str, Any]) -> CheckResult:
    """Validate §15.1 pdn_signoff.json including W14 3D Q3D / DC IR-Drop extensions."""
    rule_id = "rfpack.pdn_signoff"

    def _hv(msg: str) -> CheckResult:
        return CheckResult(
            rule_id=rule_id,
            category="rfpack",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.FAIL,
            provenance="RFPack v3 PDN impedance & 3D Q3D/IR-Drop signoff.",
            message=f"HARD_VIOLATION: {msg}",
            details=dict(payload),
        )

    vals: dict[str, float | None] = {}
    for key in (
        "z_target_ohm",
        "worst_z_ohm",
        "z_worst_ohm",
        "margin_ohm",
        "ir_drop_max_mv",
        "ir_drop_limit_mv",
        "ir_drop_margin_mv",
        "r_dc_mohm",
    ):
        v, err = _parse_pdn_finite(payload, key)
        if err is not None:
            return _hv(err)
        vals[key] = v

    raw_st = str(payload.get("status") or "").strip().upper()
    z_tgt = vals["z_target_ohm"]
    z_worst = vals["worst_z_ohm"] if vals["worst_z_ohm"] is not None else vals["z_worst_ohm"]
    z_margin = vals["margin_ohm"]
    ir_max = vals["ir_drop_max_mv"]
    ir_lim = vals["ir_drop_limit_mv"]
    ir_margin = vals["ir_drop_margin_mv"]
    r_dc = vals["r_dc_mohm"]

    if z_tgt is not None and z_tgt <= 0.0:
        return _hv(f"z_target_ohm={z_tgt} must be > 0.")
    if z_worst is not None and z_worst < 0.0:
        return _hv(f"worst_z_ohm={z_worst} cannot be negative.")
    if ir_max is not None and ir_max < 0.0:
        return _hv(f"ir_drop_max_mv={ir_max} cannot be negative.")
    if ir_lim is not None and ir_lim <= 0.0:
        return _hv(f"ir_drop_limit_mv={ir_lim} must be > 0.")
    if r_dc is not None and r_dc < 0.0:
        return _hv(f"r_dc_mohm={r_dc} cannot be negative.")
    if raw_st == "HARD_VIOLATION":
        return _hv("Embedded pdn_signoff status=HARD_VIOLATION.")

    failures: list[str] = []
    if z_margin is not None and z_margin < 0.0:
        failures.append(f"z_margin={z_margin:.6g} Ohm < 0")
    elif z_tgt is not None and z_worst is not None and z_worst > z_tgt:
        failures.append(f"worst_z={z_worst:.6g} Ohm > target={z_tgt:.6g} Ohm")
    if ir_margin is not None and ir_margin < 0.0:
        failures.append(f"ir_drop_margin={ir_margin:.4f} mV < 0")
    elif ir_max is not None and ir_lim is not None and ir_max > ir_lim:
        failures.append(f"ir_drop_max={ir_max:.4f} mV > limit={ir_lim:.4f} mV")
    if raw_st == "FAIL" and not failures:
        failures.append("status=FAIL")

    if failures:
        return CheckResult(
            rule_id=rule_id,
            category="rfpack",
            tier=VerdictTier.SPEC_ASSERTION,
            status=CheckStatus.FAIL,
            measured=z_worst,
            limit=z_tgt,
            margin=z_margin,
            units="Ohm",
            provenance="RFPack v3 PDN impedance & 3D Q3D/IR-Drop signoff.",
            message="pdn_signoff FAIL: " + "; ".join(failures) + ".",
            details=dict(payload),
        )
    if raw_st == "OUT_OF_SCOPE":
        return CheckResult(
            rule_id=rule_id,
            category="rfpack",
            tier=VerdictTier.SPEC_ASSERTION,
            status=CheckStatus.OUT_OF_SCOPE,
            message="Embedded pdn_signoff status=OUT_OF_SCOPE.",
            details=dict(payload),
        )
    if raw_st == "WARN":
        return CheckResult(
            rule_id=rule_id,
            category="rfpack",
            tier=VerdictTier.MODEL_BENCHMARK,
            status=CheckStatus.WARN,
            measured=z_worst,
            limit=z_tgt,
            margin=z_margin,
            units="Ohm",
            message="Embedded pdn_signoff status=WARN.",
            details=dict(payload),
        )
    return CheckResult(
        rule_id=rule_id,
        category="rfpack",
        tier=VerdictTier.SPEC_ASSERTION,
        status=CheckStatus.PASS,
        measured=z_worst,
        limit=z_tgt,
        margin=z_margin,
        units="Ohm",
        provenance="RFPack v3 PDN impedance & 3D Q3D/IR-Drop signoff.",
        message=f"Embedded pdn_signoff status={raw_st or 'PASS'}.",
        details=dict(payload),
    )
