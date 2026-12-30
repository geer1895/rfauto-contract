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

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    f_min_hz: float = Field(ge=0.0)
    f_max_hz: float = Field(gt=0.0)
    z_target_ohm: float = Field(gt=0.0)


class PdnSignoffSpec(BaseModel):
    """Strict configuration for PDN target impedance & anti-resonance verification."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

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
    # Guard: if the -3 dB half-power crossing was never reached inside the sweep bounds,
    # the peak bandwidth is truncated and Q cannot be honestly estimated.
    if (lo == 0 and float(z_mag[0]) >= level) or (
        hi == z_mag.size - 1 and float(z_mag[-1]) >= level
    ):
        return None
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

    z0_mat = net.z0_matrix()
    z0_src_raw = z0_mat[0, 0]
    z0_src = float(np.real(z0_src_raw))
    z0_val = cfg.z0_ohm if cfg.z0_ohm is not None else z0_src
    if not math.isfinite(z0_val) or z0_val <= 0.0:
        z0_val = 50.0

    # Renormalize S-parameters whenever target z0_ohm differs or net.z0 is non-uniform.
    s_eval = net.s
    z0_non_uniform = not np.allclose(z0_mat, z0_val, atol=1e-9, rtol=1e-9)
    if z0_non_uniform:
        from rfauto_contract.core.renorm import renormalize_network

        s_eval = renormalize_network(net, z_ref=z0_val).s

    if cfg.mode == "shunt_thru_z21" and net.n_ports < 2:
        return CheckResult(
            rule_id="checks.pdn.signoff",
            category="pdn",
            tier=VerdictTier.SPEC_ASSERTION,
            status=CheckStatus.OUT_OF_SCOPE,
            message=(
                f"Abstained: explicit mode='shunt_thru_z21' requires a >= 2-port network "
                f"(got {net.n_ports} port)."
            ),
            remediation_hint=(
                "Provide a 2-port shunt-thru measurement/simulation or set mode='z11' / 'auto'."
            ),
        )
    use_shunt = cfg.mode == "shunt_thru_z21" or (cfg.mode == "auto" and net.n_ports >= 2)
    shunt_consistency_err: float | None = None
    singular_mask = np.zeros(net.n_freqs, dtype=bool)
    if use_shunt and net.n_ports >= 2:
        s11 = s_eval[:, 0, 0]
        s21 = s_eval[:, 1, 0]
        shunt_consistency_err = float(np.max(np.abs((1.0 + s11) - s21)))
        if shunt_consistency_err > 0.15:
            return CheckResult(
                rule_id="checks.pdn.signoff",
                category="pdn",
                tier=VerdictTier.SPEC_ASSERTION,
                status=CheckStatus.OUT_OF_SCOPE,
                measured=round(shunt_consistency_err, 6),
                limit=0.15,
                units="abs",
                provenance="PDN 2-port shunt-thru consistency check |(1 + S11) - S21| <= 0.15.",
                message=(
                    f"Abstained: 2-port network violates shunt-thru relation "
                    f"max|(1+S11)-S21|={shunt_consistency_err:.4g} > 0.15 "
                    "(not a valid shunt-thru PDN fixture); refusing forced PASS/FAIL."
                ),
                remediation_hint=(
                    "Verify the 2-port network is wired in shunt-thru topology or pass mode='z11' "
                    "to evaluate true open-circuit Z11."
                ),
                details={
                    "schema_version": "1.0",
                    "status": "OUT_OF_SCOPE",
                    "mode_used": "shunt_thru_z21",
                    "z0_ohm": round(z0_val, 4),
                    "shunt_consistency_err": round(shunt_consistency_err, 6),
                    "shunt_relation_ok": False,
                    "derived": True,
                },
            )
        den = 1.0 - s21
        singular_mask = np.abs(den) <= 1e-12
        safe_den = np.where(~singular_mask, den, 1.0 + 0j)
        z_complex = np.where(~singular_mask, 0.5 * z0_val * (s21 / safe_den), np.inf + 0j)
        mode_used = "shunt_thru_z21"
    elif net.n_ports >= 2:
        # True open-circuit Z11 from Z = Z0 * (I + S) * (I - S)^(-1), NOT 50-Ohm terminated Zin.
        eye = np.eye(net.n_ports, dtype=np.complex128)[None, :, :]
        i_minus_s = eye - s_eval
        i_plus_s = eye + s_eval
        z_mat = np.empty_like(s_eval)
        for k in range(net.n_freqs):
            mat_k = i_minus_s[k]
            try:
                sv_k = np.linalg.svd(mat_k, compute_uv=False)
                if float(sv_k[-1]) <= 1e-12 * max(float(sv_k[0]), 1.0):
                    singular_mask[k] = True
                    z_mat[k] = np.full((net.n_ports, net.n_ports), np.inf + 0j)
                else:
                    sol = z0_val * np.linalg.solve(mat_k, i_plus_s[k])
                    if not np.isfinite(sol[0, 0]):
                        singular_mask[k] = True
                    z_mat[k] = sol
            except np.linalg.LinAlgError:
                singular_mask[k] = True
                z_mat[k] = np.full((net.n_ports, net.n_ports), np.inf + 0j)
        z_complex = z_mat[:, 0, 0]
        mode_used = "z11"
    else:
        s11 = s_eval[:, 0, 0]
        den = 1.0 - s11
        singular_mask = np.abs(den) <= 1e-12
        safe_den = np.where(~singular_mask, den, 1.0 + 0j)
        z_complex = np.where(~singular_mask, z0_val * ((1.0 + s11) / safe_den), np.inf + 0j)
        mode_used = "z11"

    z_mag = np.abs(z_complex)
    finite_mask = np.isfinite(z_tgt) & np.isfinite(z_mag) & (~singular_mask)
    singular_in_target = singular_mask & np.isfinite(z_tgt)
    if bool(np.any(singular_in_target)):
        sing_indices = [int(i) for i in np.flatnonzero(singular_in_target)]
        s_idx = sing_indices[0]
        s_freq_hz = float(net.freq_hz[s_idx])
        s_tgt_ohm = float(z_tgt[s_idx])
        anti_resonances_s: list[dict[str, Any]] = [
            {
                "freq_hz": round(float(net.freq_hz[i]), 2),
                "z_peak_ohm": None,
                "z_target_ohm": round(float(z_tgt[i]), 6),
                "q_est": None,
                "singular": True,
                "exceeds_target": True,
            }
            for i in sing_indices
        ]
        remediation_s = (
            f"Singular anti-resonance pole (|Z| -> inf, I - S singular) detected at "
            f"{s_freq_hz / 1e6:.2f} MHz exceeding target {s_tgt_ohm:.4g} Ohm. "
            "Add damping ESR or staggered decoupling capacitance to suppress the open-circuit pole."
        )
        payload_s: dict[str, Any] = {
            "schema_version": "1.0",
            "status": CheckStatus.FAIL.value,
            "mode_used": mode_used,
            "z0_ohm": round(z0_val, 4),
            "shunt_consistency_err": (
                round(shunt_consistency_err, 6) if shunt_consistency_err is not None else None
            ),
            "shunt_relation_ok": (
                bool(shunt_consistency_err <= 0.15) if shunt_consistency_err is not None else None
            ),
            "z_target_base_ohm": round(base_target, 6) if base_target is not None else None,
            "z_max_ohm": None,
            "z_worst_ohm": None,
            "z_target_at_worst_ohm": round(s_tgt_ohm, 6),
            "margin_ohm": None,
            "worst_freq_hz": round(s_freq_hz, 2),
            "singular_pole_detected": True,
            "singular_freqs_hz": [round(float(net.freq_hz[i]), 2) for i in sing_indices],
            "anti_resonance_count": len(anti_resonances_s),
            "anti_resonances_exceeded": len(anti_resonances_s),
            "anti_resonances": anti_resonances_s,
            "remediation_hint": remediation_s,
            "derived": True,
        }
        json.dumps(payload_s, allow_nan=False)
        return CheckResult(
            rule_id="checks.pdn.signoff",
            category="pdn",
            tier=VerdictTier.SPEC_ASSERTION,
            status=CheckStatus.FAIL,
            measured=None,
            limit=round(s_tgt_ohm, 6),
            margin=None,
            units="Ohm",
            worst_freq_hz=s_freq_hz,
            provenance=f"PDN {mode_used} impedance & anti-resonance singularity check (RF-008).",
            message=(
                f"PDN ({mode_used}) FAIL: singular anti-resonance pole "
                f"(I - S singular, |Z| -> inf) at {s_freq_hz / 1e6:.2f} MHz "
                f"exceeds target {s_tgt_ohm:.4g} Ohm."
            ),
            remediation_hint=remediation_s,
            details=payload_s,
        )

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
        "shunt_consistency_err": (
            round(shunt_consistency_err, 6) if shunt_consistency_err is not None else None
        ),
        "shunt_relation_ok": (
            bool(shunt_consistency_err <= 0.15) if shunt_consistency_err is not None else None
        ),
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
