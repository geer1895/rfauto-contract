"""Three-step decoupled dual-solver arbitration: renorm -> delay/polarity align -> freq shift."""

from __future__ import annotations

import itertools
import math

import numpy as np
import numpy.typing as npt
from scipy.interpolate import CubicSpline

from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractSpec, NetworkData
from rfauto_contract.core.renorm import renormalize_network
from rfauto_contract.core.units import parse_band_hz, parse_frequency_hz, parse_time_s


def _center_freq_hz(freqs: npt.NDArray[np.float64], s: npt.NDArray[np.complex128]) -> float | None:
    """Estimate passband/resonance center frequency from S21 peak (2+ ports) or S11 dip."""
    if s.shape[1] >= 2:
        mag = np.abs(s[:, 1, 0])
        if float(np.max(mag)) < 1e-4:
            return None
        return float(freqs[int(np.argmax(mag))])
    mag = np.abs(s[:, 0, 0])
    return float(freqs[int(np.argmin(mag))])


def _calibrate_port_offsets_and_polarity(
    grid_hz: npt.NDArray[np.float64],
    s_pri: npt.NDArray[np.complex128],
    s_sec: npt.NDArray[np.complex128],
    *,
    max_delay_s: float,
    allow_polarity_flip: bool,
) -> tuple[npt.NDArray[np.complex128], list[float], list[int], float]:
    """Fit per-port diagonal delay & 180-deg polarity flips minimizing ||S1 - Phi S2 Phi||."""
    n = s_pri.shape[1]
    raw_rms = float(np.linalg.norm(s_pri - s_sec) / max(float(np.linalg.norm(s_pri)), 1e-9))
    if max_delay_s <= 0.0 and not allow_polarity_flip:
        return s_sec, [0.0] * n, [1] * n, raw_rms

    # Only brute-force polarity combinations for reasonable port counts (<= 4).
    if allow_polarity_flip and n <= 4:
        pol_candidates = [
            list(c) for c in itertools.product((1, -1), repeat=n) if c[0] == 1
        ]
    else:
        pol_candidates = [[1] * n]

    w = 2.0 * np.pi * grid_hz
    best_rms = raw_rms
    best_s = s_sec
    best_delays = [0.0] * n
    best_pol = [1] * n

    # Fast reflection-based per-port delay estimation for each polarity sign vector.
    for pol in pol_candidates:
        pol_arr = np.array(pol, dtype=np.float64)
        pol_mat = np.outer(pol_arr, pol_arr)
        s_pol = s_sec * pol_mat[np.newaxis, :, :]

        delays = [0.0] * n
        if max_delay_s > 0.0:
            for p in range(n):
                r1 = s_pri[:, p, p]
                r2 = s_pol[:, p, p]
                valid = (np.abs(r1) > 0.05) & (np.abs(r2) > 0.05)
                if int(np.sum(valid)) >= 3:
                    # r1 ~ r2 * exp(-j*2*w*tau_p) => angle(r2/r1) ~ +2*w*tau_p
                    ratio = r2[valid] * np.conj(r1[valid])
                    unw = np.unwrap(np.angle(ratio))
                    slope = float(np.median(np.diff(unw) / np.maximum(np.diff(w[valid]), 1e-9)))
                    tau_est = float(np.clip(0.5 * slope, -max_delay_s, max_delay_s))
                    delays[p] = tau_est

        tau_arr = np.array(delays, dtype=np.float64)
        phase_mat = np.exp(-1j * w[:, np.newaxis, np.newaxis] * (
            tau_arr[np.newaxis, :, np.newaxis] + tau_arr[np.newaxis, np.newaxis, :]
        ))
        s_aligned = s_pol * phase_mat
        rms = float(np.linalg.norm(s_pri - s_aligned) / max(float(np.linalg.norm(s_pri)), 1e-9))
        if rms < best_rms:
            best_rms = rms
            best_s = s_aligned
            best_delays = delays
            best_pol = pol

    return best_s, best_delays, best_pol, best_rms


def arbitrate_solvers(
    primary: NetworkData,
    secondary: NetworkData,
    *,
    band_hz: tuple[float, float] | None = None,
    max_mag_diff_db: float = 1.0,
    max_complex_rel_err: float = 0.15,
    max_center_freq_shift_hz: float | None = None,
    max_center_freq_shift_pct: float | None = None,
    max_port_delay_s: float = 10e-12,
    allow_polarity_flip_detect: bool = True,
    noise_floor_db: float = -45.0,
) -> CheckResult:
    """Compare primary & secondary solvers with renorm, port delay/polarity check, & freq shift."""
    if primary.n_ports != secondary.n_ports:
        return CheckResult(
            rule_id="checks.arbitration",
            category="arbitration",
            tier=VerdictTier.SPEC_ASSERTION,
            status=CheckStatus.FAIL,
            message=(
                f"Port count mismatch between primary ({primary.n_ports}) and "
                f"secondary ({secondary.n_ports}) solvers."
            ),
        )
    if not (
        primary.is_finite
        and secondary.is_finite
        and primary.is_freq_strictly_ascending
        and secondary.is_freq_strictly_ascending
    ):
        return CheckResult(
            rule_id="checks.arbitration",
            category="arbitration",
            tier=VerdictTier.SPEC_ASSERTION,
            status=CheckStatus.OUT_OF_SCOPE,
            message="Abstained: both solvers must have finite, strictly ascending frequencies.",
        )

    # Check reference impedance consistency before renormalizing.
    if primary.z0.ndim == 1 and secondary.z0.ndim == 1:
        z0_mismatch = not bool(np.allclose(primary.z0, secondary.z0, rtol=1e-3, atol=1e-3))
    else:
        z0_mismatch = not bool(
            np.allclose(
                np.mean(primary.z0_matrix(), axis=0),
                np.mean(secondary.z0_matrix(), axis=0),
                rtol=1e-3,
                atol=1e-3,
            )
        )

    # Step 1: Power-wave renormalization to common 50 Ohm basis for fair comparison.
    pri_ren = renormalize_network(primary, z_ref=50.0)
    sec_ren = renormalize_network(secondary, z_ref=50.0)

    f_lo = max(float(pri_ren.freq_hz[0]), float(sec_ren.freq_hz[0]))
    f_hi = min(float(pri_ren.freq_hz[-1]), float(sec_ren.freq_hz[-1]))
    if band_hz is not None:
        f_lo = max(f_lo, band_hz[0])
        f_hi = min(f_hi, band_hz[1])

    if f_lo >= f_hi:
        return CheckResult(
            rule_id="checks.arbitration",
            category="arbitration",
            tier=VerdictTier.SPEC_ASSERTION,
            status=CheckStatus.OUT_OF_SCOPE,
            message="Abstained: primary and secondary solvers have no overlapping frequency band.",
        )

    grid = pri_ren.freq_hz[(pri_ren.freq_hz >= f_lo) & (pri_ren.freq_hz <= f_hi)]
    if grid.size < 4:
        grid = np.linspace(f_lo, f_hi, 101)

    n = pri_ren.n_ports
    s_pri = np.zeros((grid.size, n, n), dtype=np.complex128)
    s_sec = np.zeros((grid.size, n, n), dtype=np.complex128)
    for i in range(n):
        for j in range(n):
            s_pri[:, i, j] = (
                CubicSpline(pri_ren.freq_hz, pri_ren.s[:, i, j].real)(grid)
                + 1j * CubicSpline(pri_ren.freq_hz, pri_ren.s[:, i, j].imag)(grid)
            )
            s_sec[:, i, j] = (
                CubicSpline(sec_ren.freq_hz, sec_ren.s[:, i, j].real)(grid)
                + 1j * CubicSpline(sec_ren.freq_hz, sec_ren.s[:, i, j].imag)(grid)
            )

    raw_rms = float(np.linalg.norm(s_pri - s_sec) / max(float(np.linalg.norm(s_pri)), 1e-9))

    # Step 2: Detect port reference-plane offset or 180-deg polarity flip.
    s_aligned, port_delays_s, port_pol, aligned_rms = _calibrate_port_offsets_and_polarity(
        grid,
        s_pri,
        s_sec,
        max_delay_s=max_port_delay_s,
        allow_polarity_flip=allow_polarity_flip_detect,
    )

    err_norm = np.linalg.norm(s_pri - s_sec, axis=(1, 2))
    ref_norm = np.maximum(np.linalg.norm(s_pri, axis=(1, 2)), 1e-9)
    rel_err = err_norm / ref_norm
    worst_rel_idx = int(np.argmax(rel_err))
    max_rel = float(rel_err[worst_rel_idx])
    worst_rel_freq = float(grid[worst_rel_idx])

    offset_or_flip_detected = (
        (max_rel > max_complex_rel_err or raw_rms > max_complex_rel_err)
        and aligned_rms < 0.20 * raw_rms
        and (any(abs(d) > 0.05e-12 for d in port_delays_s) or any(p < 0 for p in port_pol))
    )

    mag1_db = 20.0 * np.log10(np.maximum(np.abs(s_pri), 1e-15))
    mag2_db = 20.0 * np.log10(np.maximum(np.abs(s_sec), 1e-15))
    active = (mag1_db > noise_floor_db) | (mag2_db > noise_floor_db)
    if np.any(active):
        diff_db = np.where(active, np.abs(mag1_db - mag2_db), 0.0)
        per_freq_db = np.max(diff_db, axis=(1, 2))
        worst_db_idx = int(np.argmax(per_freq_db))
        max_db = float(per_freq_db[worst_db_idx])
        worst_db_freq = float(grid[worst_db_idx])
    else:
        max_db = 0.0
        worst_db_freq = float(grid[0])

    # Step 3: Decoupled center-frequency shift (absolute Hz and percentage).
    f0_pri = _center_freq_hz(grid, s_pri)
    f0_sec = _center_freq_hz(grid, s_sec)
    freq_shift_hz = abs(f0_pri - f0_sec) if (f0_pri is not None and f0_sec is not None) else 0.0
    freq_shift_pct = (
        100.0 * freq_shift_hz / max(f0_pri, 1.0)
        if (f0_pri is not None and f0_sec is not None and f0_pri > 0.0)
        else 0.0
    )

    failures: list[str] = []
    if max_db > max_mag_diff_db:
        failures.append(
            f"max |ΔS| = {max_db:.2f} dB > {max_mag_diff_db:.2f} dB at {worst_db_freq/1e9:.4g} GHz"
        )
    if max_rel > max_complex_rel_err:
        failures.append(
            f"max complex rel err = {max_rel:.3f} > {max_complex_rel_err:.3f} "
            f"at {worst_rel_freq/1e9:.4g} GHz"
        )
    if max_center_freq_shift_hz is not None and freq_shift_hz > max_center_freq_shift_hz:
        failures.append(
            f"center freq shift = {freq_shift_hz/1e6:.1f} MHz > "
            f"{max_center_freq_shift_hz/1e6:.1f} MHz"
        )
    if max_center_freq_shift_pct is not None and freq_shift_pct > max_center_freq_shift_pct:
        failures.append(
            f"center freq shift = {freq_shift_pct:.2f}% > {max_center_freq_shift_pct:.2f}%"
        )
    if z0_mismatch:
        failures.append("reference impedance z0 mismatch between primary and secondary solvers")

    diag_code = (
        "PORT_REFERENCE_OFFSET_OR_FLIP"
        if offset_or_flip_detected
        else ("ALIGNED" if not failures else "SOLVER_DIVERGENCE")
    )
    margin_db = max_mag_diff_db - max_db
    passed = len(failures) == 0

    hint = None
    suggested_deembed_delay_ps: float | None = None
    deembed_guidance = ""
    if offset_or_flip_detected:
        delays_ps = [round(d * 1e12, 3) for d in port_delays_s]
        dominant = max(delays_ps, key=abs)
        if abs(dominant) > 0.05:
            suggested_deembed_delay_ps = float(dominant)
            deembed_terms = ", ".join(
                f"P{idx + 1}: {val:+.3f} ps"
                for idx, val in enumerate(delays_ps)
                if abs(val) > 0.05
            )
            deembed_guidance = (
                f"De-embed port reference plane(s) ({deembed_terms}; "
                f"dominant shift {dominant:+.3f} ps) and re-check phase alignment."
            )
        else:
            deembed_guidance = (
                f"Polarity flip detected (polarity={port_pol}). "
                "Verify port integration line orientation."
            )
        hint = (
            f"Residual drops by {100.0*(1.0 - aligned_rms/max(raw_rms, 1e-9)):.1f}% after "
            f"port calibration (delays_ps={delays_ps}, polarity={port_pol}). "
            "Check port integration line direction and reference-plane de-embedding."
        )
    elif not passed:
        hint = (
            "Reconcile mesh density, boundary conditions, port de-embedding, or port "
            "numbering between the primary and secondary EM solvers."
        )

    return CheckResult(
        rule_id="checks.arbitration",
        category="arbitration",
        tier=VerdictTier.SPEC_ASSERTION,
        status=CheckStatus.PASS if passed else CheckStatus.FAIL,
        measured=max_db if math.isfinite(max_db) else None,
        limit=max_mag_diff_db,
        margin=margin_db,
        units="dB",
        worst_freq_hz=worst_db_freq if max_db >= 0.0 else worst_rel_freq,
        message=(
            f"Dual-solver arbitration passed: max |ΔS|={max_db:.2f} dB, "
            f"complex rel err={max_rel:.3f}, Δf0={freq_shift_hz/1e6:.1f} MHz "
            f"({freq_shift_pct:.2f}%)."
            if passed
            else f"Dual-solver disagreement [{diag_code}]: {'; '.join(failures)}."
        ),
        remediation_hint=hint,
        details={
            "diagnostic_code": diag_code,
            "max_mag_diff_db": max_db,
            "max_complex_rel_err": max_rel,
            "raw_complex_rms": raw_rms,
            "aligned_complex_rms": aligned_rms,
            "port_delays_ps": [d * 1e12 for d in port_delays_s],
            "port_polarity": port_pol,
            "suggested_deembed_delay_ps": suggested_deembed_delay_ps,
            "deembed_guidance": deembed_guidance,
            "center_freq_shift_hz": freq_shift_hz,
            "center_freq_shift_pct": freq_shift_pct,
            "z0_mismatch": z0_mismatch,
        },
    )


class ArbitrationCheck:
    """Wrapper adapting arbitrate_solvers to the CheckRule protocol."""

    rule_id = "checks.arbitration"

    def evaluate(
        self,
        spec: ContractSpec,
        nominal: NetworkData | None,
        *,
        secondary: NetworkData | None = None,
        corners: list[NetworkData] | None = None,
    ) -> list[CheckResult]:
        _ = corners
        if spec.arbitration is None or not spec.arbitration.enabled:
            return []
        if nominal is None or secondary is None:
            return [
                CheckResult(
                    rule_id="checks.arbitration",
                    category="arbitration",
                    tier=VerdictTier.SPEC_ASSERTION,
                    status=CheckStatus.OUT_OF_SCOPE,
                    message=(
                        "Abstained: arbitration enabled but nominal or secondary .sNp missing."
                    ),
                )
            ]

        band_hz = parse_band_hz(spec.arbitration.band) if spec.arbitration.band else None
        max_shift = (
            parse_frequency_hz(spec.arbitration.max_center_freq_shift)
            if spec.arbitration.max_center_freq_shift is not None
            else None
        )
        max_delay_s = (
            parse_time_s(spec.arbitration.max_port_delay_calibration)
            if spec.arbitration.max_port_delay_calibration is not None
            else 0.0
        )
        return [
            arbitrate_solvers(
                nominal,
                secondary,
                band_hz=band_hz,
                max_mag_diff_db=spec.arbitration.max_mag_diff_db,
                max_complex_rel_err=spec.arbitration.max_complex_rel_err,
                max_center_freq_shift_hz=max_shift,
                max_center_freq_shift_pct=spec.arbitration.max_center_freq_shift_pct,
                max_port_delay_s=max_delay_s,
                allow_polarity_flip_detect=spec.arbitration.allow_port_polarity_flip_detect,
            )
        ]
