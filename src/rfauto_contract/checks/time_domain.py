"""Time-domain TDR impedance profile and impulse precursor forensics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, NetworkData


@dataclass(frozen=True, slots=True)
class TdrProfile:
    """Computed time-domain reflectometry (TDR) response for a single port."""

    time_s: npt.NDArray[np.float64]
    impulse: npt.NDArray[np.float64]
    step_rho: npt.NDArray[np.float64]
    z_ohm: npt.NDArray[np.float64]
    z_min_ohm: float
    z_max_ohm: float
    peak_discontinuity_time_s: float
    precursor_energy_ratio: float
    est_delay_s: float


def compute_tdr_profile(
    net: NetworkData,
    *,
    port: int = 1,
    z_ref: float = 50.0,
    pad_factor: int = 8,
) -> TdrProfile:
    """Compute windowed Hermitian IRFFT step-response TDR profile Z(t) for S_pp(f)."""
    if port < 1 or port > net.n_ports:
        raise ValueError(f"port={port} out of range [1, {net.n_ports}]")
    if net.n_freqs < 4:
        raise ValueError("TDR requires at least 4 frequency samples.")

    freqs = net.freq_hz
    s_pp = net.s[:, port - 1, port - 1]
    f_max = float(freqs[-1])
    # Resample onto a uniform DC-anchored grid [0, f_max] for valid Hermitian irfft.
    n_u = min(max(net.n_freqs, 64), 1024)
    f_u = np.linspace(0.0, f_max, n_u)
    df = float(f_u[1] - f_u[0])
    s_re = np.interp(f_u, freqs, s_pp.real)
    s_im = np.interp(f_u, freqs, s_pp.imag)
    # Enforce real DC value for real-valued impulse response.
    s_im[0] = 0.0
    s_u = s_re + 1j * s_im

    # One-sided Kaiser window (beta=6) preserves low sidelobes for step impedance.
    win_full = np.kaiser(2 * n_u - 1, 6.0)
    win = win_full[n_u - 1 :]
    s_win = s_u * win

    n_fft = max(256, 2 * (n_u - 1) * max(1, pad_factor))
    h_raw = np.fft.irfft(s_win, n=n_fft)
    # Shift negative times to the front so precursor region (t < 0) is explicit.
    half = n_fft // 2
    impulse_shifted = np.roll(h_raw, half)
    # Normalize impulse response so step of constant rho = 1 integrates to 1.
    dc_scale = float(np.sum(np.fft.irfft(win, n=n_fft)))
    if abs(dc_scale) > 1e-12:
        impulse_shifted = impulse_shifted / dc_scale

    dt = 1.0 / (n_fft * df)
    time_s = (np.arange(n_fft, dtype=np.float64) - half) * dt
    step_rho = np.cumsum(impulse_shifted)
    rho_clipped = np.clip(step_rho, -0.98, 0.98)
    z_ohm = z_ref * (1.0 + rho_clipped) / (1.0 - rho_clipped)

    causal_mask = time_s >= 0.0
    precursor_mask = time_s < -2.0 * (1.0 / max(f_max, 1.0))
    total_energy = float(np.sum(impulse_shifted**2)) + 1e-30
    precursor_energy = float(np.sum(impulse_shifted[precursor_mask] ** 2))
    precursor_ratio = precursor_energy / total_energy

    causal_imp = np.abs(np.where(causal_mask, impulse_shifted, 0.0))
    peak_idx = int(np.argmax(causal_imp))
    peak_time = float(time_s[peak_idx])

    # Keep physical viewing window [0, 0.85 * T_max] for Z min/max summary.
    t_view_hi = 0.85 * float(time_s[-1])
    view_mask = (time_s >= 0.0) & (time_s <= t_view_hi)
    z_view = z_ohm[view_mask] if np.any(view_mask) else z_ohm[causal_mask]

    est_delay = 0.0
    if net.n_ports >= 2:
        s21 = net.s[:, 1, 0]
        valid = np.abs(s21) > 1e-5
        if int(np.sum(valid)) >= 3:
            d_w = 2.0 * np.pi * np.diff(freqs)
            d_phi = np.angle(s21[1:] * np.conj(s21[:-1]))
            est_delay = float(max(0.0, -float(np.median(d_phi / np.where(d_w > 0, d_w, 1.0)))))

    return TdrProfile(
        time_s=np.asarray(time_s, dtype=np.float64),
        impulse=np.asarray(impulse_shifted, dtype=np.float64),
        step_rho=np.asarray(step_rho, dtype=np.float64),
        z_ohm=np.asarray(z_ohm, dtype=np.float64),
        z_min_ohm=float(np.min(z_view)),
        z_max_ohm=float(np.max(z_view)),
        peak_discontinuity_time_s=peak_time,
        precursor_energy_ratio=float(precursor_ratio),
        est_delay_s=est_delay,
    )


def check_tdr_profile(
    net: NetworkData,
    *,
    port: int = 1,
    z_ref: float = 50.0,
    z_min_limit: float | None = None,
    z_max_limit: float | None = None,
    max_precursor_ratio: float = 0.05,
) -> CheckResult:
    """Audit TDR precursor energy ratio and optional characteristic impedance bounds."""
    if not net.is_finite or not net.is_freq_strictly_ascending or net.n_freqs < 8:
        return CheckResult(
            rule_id="checks.tdr",
            category="forensics",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.OUT_OF_SCOPE,
            message="Abstained: TDR requires >= 8 finite strictly ascending frequency points.",
        )

    prof = compute_tdr_profile(net, port=port, z_ref=z_ref)
    issues: list[str] = []
    if prof.precursor_energy_ratio > max_precursor_ratio:
        issues.append(
            f"acausal precursor energy {prof.precursor_energy_ratio*100:.2f}% > "
            f"{max_precursor_ratio*100:.2f}%"
        )
    if z_min_limit is not None and prof.z_min_ohm < z_min_limit:
        issues.append(f"Z_min={prof.z_min_ohm:.1f} Ohm < {z_min_limit:.1f} Ohm")
    if z_max_limit is not None and prof.z_max_ohm > z_max_limit:
        issues.append(f"Z_max={prof.z_max_ohm:.1f} Ohm > {z_max_limit:.1f} Ohm")

    status = CheckStatus.WARN if issues else CheckStatus.PASS
    margin = max_precursor_ratio - prof.precursor_energy_ratio
    return CheckResult(
        rule_id="checks.tdr",
        category="forensics",
        tier=VerdictTier.MODEL_BENCHMARK,
        status=status,
        measured=prof.precursor_energy_ratio,
        limit=max_precursor_ratio,
        margin=margin,
        units="ratio",
        worst_freq_hz=None,
        provenance="Windowed Hermitian IRFFT TDR step response (Kaiser beta=6).",
        message=(
            f"TDR port-{port}: Z=[{prof.z_min_ohm:.1f}, {prof.z_max_ohm:.1f}] Ohm, "
            f"peak discontinuity at {prof.peak_discontinuity_time_s*1e12:.1f} ps, "
            f"precursor={prof.precursor_energy_ratio*100:.2f}%."
            + (f" Issues: {'; '.join(issues)}." if issues else "")
        ),
        details={
            "z_min_ohm": prof.z_min_ohm,
            "z_max_ohm": prof.z_max_ohm,
            "peak_discontinuity_ps": prof.peak_discontinuity_time_s * 1e12,
            "precursor_energy_ratio": prof.precursor_energy_ratio,
            "est_delay_ps": prof.est_delay_s * 1e12,
        },
    )
