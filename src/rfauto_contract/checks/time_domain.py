"""Time-domain TDR impedance profile and impulse precursor forensics."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt

from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, NetworkData

TdrMethod = Literal["auto", "hermitian_irfft", "causal_windowed_tdr"]

_MAX_TDR_GRID_POINTS = 8192
_C0_M_PER_S = 299_792_458.0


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
    method_used: str = "hermitian_irfft"
    clamped_from_freqs: int | None = None
    warning: str | None = None


def localize_tdr_fault(
    prof: TdrProfile,
    *,
    z_ref: float = 50.0,
    eps_eff: float | None = None,
) -> dict[str, object]:
    """Localize the dominant TDR discontinuity (mm distance when eps_eff is known + polarity)."""
    if eps_eff is not None and (not math.isfinite(eps_eff) or eps_eff <= 0.0):
        raise ValueError(f"eps_eff must be finite and > 0, got {eps_eff!r}")

    causal_mask = prof.time_s >= 0.0
    causal_idx = np.where(causal_mask)[0]
    if causal_idx.size == 0:
        return {
            "peak_time_ps": 0.0,
            "one_way_delay_ps": 0.0,
            "distance_mm": 0.0 if eps_eff is not None else None,
            "eps_eff": eps_eff,
            "polarity": "matched",
            "peak_rho": 0.0,
            "peak_z_ohm": float(z_ref),
            "delta_z_ohm": 0.0,
        }

    # Find dominant causal discontinuity in the viewing window [0, 0.85 * T_max].
    t_hi = 0.85 * float(prof.time_s[-1])
    view_idx = np.where((prof.time_s >= 0.0) & (prof.time_s <= t_hi))[0]
    if view_idx.size == 0:
        view_idx = causal_idx
    local_pos = int(np.argmax(np.abs(prof.impulse[view_idx])))
    peak_idx = int(view_idx[local_pos])
    peak_time_s = max(0.0, float(prof.time_s[peak_idx]))
    one_way_s = 0.5 * peak_time_s

    rho_center = float(prof.step_rho[peak_idx])
    imp_val = float(prof.impulse[peak_idx])
    z_val = float(prof.z_ohm[peak_idx])
    # Measure impedance step relative to the baseline right before the peak, and evaluate
    # settled post-pulse reflection coefficient (a symmetric windowed pulse integrates to
    # only half its final step value right at peak_idx).
    half_win = max(1, int(view_idx.size // 40))
    pre_idx = max(int(view_idx[0]), peak_idx - half_win)
    post_idx = min(int(view_idx[-1]), peak_idx + half_win)
    z_base = float(prof.z_ohm[pre_idx])
    z_post = float(prof.z_ohm[post_idx])
    rho_post = float(prof.step_rho[post_idx])
    rho_ref = rho_post if abs(rho_post) >= abs(rho_center) else rho_center
    z_ref_peak = z_post if abs(z_post - z_ref) >= abs(z_val - z_ref) else z_val
    delta_z = z_ref_peak - z_base

    if rho_ref >= 0.85 or z_ref_peak >= 4.0 * z_ref:
        polarity = "open"
    elif rho_ref <= -0.85 or z_ref_peak <= 0.25 * z_ref:
        polarity = "short"
    elif abs(delta_z) < 0.5 and abs(imp_val) < 1e-3:
        polarity = "matched"
    elif imp_val >= 0.0 or delta_z > 0.0:
        polarity = "inductive_peak"
    else:
        polarity = "capacitive_dip"

    distance_mm: float | None = None
    if eps_eff is not None:
        v_p = _C0_M_PER_S / math.sqrt(float(eps_eff))
        distance_mm = round(v_p * one_way_s * 1e3, 4)

    return {
        "peak_time_ps": round(peak_time_s * 1e12, 4),
        "one_way_delay_ps": round(one_way_s * 1e12, 4),
        "distance_mm": distance_mm,
        "eps_eff": float(eps_eff) if eps_eff is not None else None,
        "polarity": polarity,
        "peak_rho": round(rho_ref, 6),
        "peak_z_ohm": round(z_ref_peak, 4),
        "delta_z_ohm": round(delta_z, 4),
    }


def _blackman_harris_half_window(n_u: int) -> npt.NDArray[np.float64]:
    """One-sided 4-term Blackman-Harris window (-92 dB sidelobes)."""
    idx = np.arange(2 * n_u - 1, dtype=np.float64)
    den = float(max(2 * n_u - 2, 1))
    a0, a1, a2, a3 = 0.35875, 0.48829, 0.14128, 0.01168
    w_full = (
        a0
        - a1 * np.cos(2.0 * math.pi * idx / den)
        + a2 * np.cos(4.0 * math.pi * idx / den)
        - a3 * np.cos(6.0 * math.pi * idx / den)
    )
    return np.asarray(w_full[n_u - 1 :], dtype=np.float64)


def compute_tdr_profiles_batch(
    net: NetworkData,
    *,
    ports: list[int] | None = None,
    z_ref: float | None = None,
    pad_factor: int = 8,
    taper_frac: float = 0.0,
    method: TdrMethod = "auto",
) -> list[TdrProfile]:
    """Compute TDR profiles for multiple ports using a single batched np.fft.irfft call."""
    if net.n_freqs < 4:
        raise ValueError("TDR requires at least 4 frequency samples.")
    if z_ref is not None and (not math.isfinite(z_ref) or z_ref <= 0.0):
        raise ValueError(f"z_ref must be finite and > 0, got {z_ref!r}")
    port_list = list(range(1, net.n_ports + 1)) if ports is None else list(ports)
    for p in port_list:
        if p < 1 or p > net.n_ports:
            raise ValueError(f"port={p} out of range [1, {net.n_ports}]")
    if not port_list:
        return []
    z0_row = net.z0_matrix()[0]
    s_eval = net.s
    if z_ref is not None:
        from rfauto_contract.core.renorm import renormalize_network

        if not np.allclose(z0_row, z_ref, atol=1e-9, rtol=1e-9):
            s_eval = renormalize_network(net, z_ref=float(z_ref)).s
    port_z_refs: list[float] = []
    for p in port_list:
        if z_ref is not None:
            port_z_refs.append(float(z_ref))
        else:
            zp = float(np.real(z0_row[p - 1]))
            port_z_refs.append(zp if math.isfinite(zp) and zp > 0.0 else 50.0)

    freqs = net.freq_hz
    f_min = float(freqs[0])
    f_max = float(freqs[-1])
    if method == "auto":
        eff_method = (
            "causal_windowed_tdr"
            if f_min > 0.0 and (f_min / max(f_max, 1.0)) > 0.02
            else "hermitian_irfft"
        )
    elif method in ("hermitian_irfft", "causal_windowed_tdr"):
        eff_method = method
    else:
        raise ValueError(
            f"Unsupported TDR method {method!r}; expected 'auto', 'hermitian_irfft', "
            "or 'causal_windowed_tdr'."
        )

    clamped_from_freqs: int | None = None
    tdr_warning: str | None = None
    if net.n_freqs > _MAX_TDR_GRID_POINTS:
        n_u = _MAX_TDR_GRID_POINTS
        clamped_from_freqs = int(net.n_freqs)
        tdr_warning = (
            f"Input sweep ({net.n_freqs} points) resampled to {_MAX_TDR_GRID_POINTS} uniform "
            "points for TDR IRFFT; inspect high-delay aliasing if time window is tight."
        )
    else:
        n_u = max(net.n_freqs, 64)
    f_u = np.linspace(0.0, f_max, n_u)
    df = float(f_u[1] - f_u[0])
    n_p = len(port_list)
    s_u = np.empty((n_p, n_u), dtype=np.complex128)
    lo_mask = f_u < f_min

    for idx_k, port in enumerate(port_list):
        s_pp = s_eval[:, port - 1, port - 1]
        s_re = np.interp(f_u, freqs, s_pp.real)
        s_im = np.interp(f_u, freqs, s_pp.imag)
        if f_min > 0.0 and float(np.abs(s_pp[0])) > 1e-9 and bool(np.any(lo_mask)):
            mag_0 = float(np.abs(s_pp[0]))
            if freqs.size >= 3 and float(np.abs(s_pp[1])) > 1e-9:
                f_lo_seg = freqs[: min(6, freqs.size)]
                ph_lo = np.unwrap(np.angle(s_pp[: f_lo_seg.size]))
                slope = float(
                    np.median(np.diff(ph_lo) / np.maximum(np.diff(f_lo_seg), 1.0))
                )
                if eff_method == "causal_windowed_tdr":
                    mag_seg = np.abs(s_pp[: f_lo_seg.size])
                    dmag_df = float(
                        np.median(np.diff(mag_seg) / np.maximum(np.diff(f_lo_seg), 1.0))
                    )
                    u_lo = f_u[lo_mask] / max(f_min, 1.0)
                    if slope > 1e-11:
                        ph_ext = ph_lo[0] + slope * (f_u[lo_mask] - f_min)
                        mag_ext = np.full_like(u_lo, mag_0)
                    else:
                        ph_dc_raw = float(ph_lo[0] - slope * f_min)
                        ph_dc = round(ph_dc_raw / math.pi) * math.pi
                        ph_ext = ph_dc + (ph_lo[0] - ph_dc) * u_lo
                        mag_raw = mag_0 + dmag_df * (f_u[lo_mask] - f_min)
                        mag_ext = np.clip(mag_raw, 0.0, max(mag_0 * 1.05, 1e-9))
                else:
                    ph_dc_raw = float(ph_lo[0] - slope * f_min)
                    ph_dc = round(ph_dc_raw / math.pi) * math.pi
                    ph_ext = ph_dc + (ph_lo[0] - ph_dc) * (f_u[lo_mask] / f_min)
                    mag_ext = np.full_like(ph_ext, mag_0)
            else:
                ph_dc = 0.0 if s_pp[0].real >= 0.0 else math.pi
                ph_ext = ph_dc + (np.angle(s_pp[0]) - ph_dc) * (f_u[lo_mask] / f_min)
                mag_ext = np.full_like(ph_ext, mag_0)
            s_lo = mag_ext * np.exp(1j * ph_ext)
            s_re[lo_mask] = s_lo.real
            s_im[lo_mask] = s_lo.imag
        s_im[0] = 0.0
        s_u[idx_k] = s_re + 1j * s_im

    if eff_method == "causal_windowed_tdr":
        win = _blackman_harris_half_window(n_u)
    else:
        win = np.kaiser(2 * n_u - 1, 6.0)[n_u - 1 :]
    if taper_frac > 0.0:
        n_tap = max(2, int(round(min(0.45, taper_frac) * n_u)))
        win = win.copy()
        win[-n_tap:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, n_tap)))

    n_fft = max(256, 2 * (n_u - 1) * max(1, pad_factor))
    # Single batched IRFFT across all requested ports!
    h_raw_batch = np.fft.irfft(s_u * win[None, :], n=n_fft, axis=1)
    half = n_fft // 2
    impulse_batch = np.roll(h_raw_batch, half, axis=1)
    dc_scale = float(np.sum(np.fft.irfft(win, n=n_fft)))
    if abs(dc_scale) > 1e-12:
        impulse_batch = impulse_batch / dc_scale

    dt = 1.0 / (n_fft * df)
    time_s = (np.arange(n_fft, dtype=np.float64) - half) * dt
    step_batch = np.cumsum(impulse_batch, axis=1)
    rho_clipped = np.clip(step_batch, -0.98, 0.98)
    z_refs_col = np.asarray(port_z_refs, dtype=np.float64)[:, None]
    z_batch = z_refs_col * (1.0 + rho_clipped) / (1.0 - rho_clipped)

    causal_mask = time_s >= 0.0
    precursor_mask = time_s < -2.0 * (1.0 / max(f_max, 1.0))
    t_view_hi = 0.85 * float(time_s[-1])
    view_mask = (time_s >= 0.0) & (time_s <= t_view_hi)
    has_view = bool(np.any(view_mask))

    est_delay = 0.0
    if net.n_ports >= 2:
        s21 = net.s[:, 1, 0]
        valid = np.abs(s21) > 1e-5
        if int(np.sum(valid)) >= 3:
            d_w = 2.0 * np.pi * np.diff(freqs)
            d_phi = np.angle(s21[1:] * np.conj(s21[:-1]))
            pair_valid = valid[1:] & valid[:-1] & (d_w > 0.0)
            if np.any(pair_valid):
                est_delay = float(max(0.0, -float(np.median(d_phi[pair_valid] / d_w[pair_valid]))))

    profiles: list[TdrProfile] = []
    for idx_k in range(n_p):
        imp = impulse_batch[idx_k]
        step_rho = step_batch[idx_k]
        z_ohm = z_batch[idx_k]
        total_e = float(np.sum(imp * imp)) + 1e-30
        prec_e = float(np.sum(imp[precursor_mask] ** 2))
        causal_imp = np.abs(np.where(causal_mask, imp, 0.0))
        peak_idx = int(np.argmax(causal_imp))
        z_view = z_ohm[view_mask] if has_view else z_ohm[causal_mask]
        profiles.append(
            TdrProfile(
                time_s=time_s,
                impulse=np.asarray(imp, dtype=np.float64),
                step_rho=np.asarray(step_rho, dtype=np.float64),
                z_ohm=np.asarray(z_ohm, dtype=np.float64),
                z_min_ohm=float(np.min(z_view)),
                z_max_ohm=float(np.max(z_view)),
                peak_discontinuity_time_s=float(time_s[peak_idx]),
                precursor_energy_ratio=float(prec_e / total_e),
                est_delay_s=est_delay,
                method_used=eff_method,
                clamped_from_freqs=clamped_from_freqs,
                warning=tdr_warning,
            )
        )
    return profiles


def compute_tdr_profile(
    net: NetworkData,
    *,
    port: int = 1,
    z_ref: float | None = None,
    pad_factor: int = 8,
    taper_frac: float = 0.0,
    method: TdrMethod = "auto",
) -> TdrProfile:
    """Compute windowed Hermitian IRFFT or artifact-resistant non-DC TDR profile Z(t)."""
    return compute_tdr_profiles_batch(
        net,
        ports=[port],
        z_ref=z_ref,
        pad_factor=pad_factor,
        taper_frac=taper_frac,
        method=method,
    )[0]


def check_tdr_profile(
    net: NetworkData,
    *,
    port: int = 1,
    z_ref: float | None = None,
    z_min_limit: float | None = None,
    z_max_limit: float | None = None,
    max_precursor_ratio: float = 0.05,
    method: TdrMethod = "auto",
    eps_eff: float | None = None,
) -> CheckResult:
    """Audit TDR precursor energy ratio, optional impedance bounds, and mm fault localization."""
    if z_ref is not None and (not math.isfinite(z_ref) or z_ref <= 0.0):
        raise ValueError(f"z_ref must be finite and > 0, got {z_ref!r}")
    if eps_eff is not None and (not math.isfinite(eps_eff) or eps_eff <= 0.0):
        raise ValueError(f"eps_eff must be finite and > 0, got {eps_eff!r}")
    if port < 1 or port > net.n_ports:
        raise ValueError(f"port={port} out of range [1, {net.n_ports}]")
    if not net.is_finite or not net.is_freq_strictly_ascending or net.n_freqs < 8:
        tdr_rc = (
            "NON_FINITE_INPUT"
            if not net.is_finite
            else (
                "NON_ASCENDING_FREQUENCIES"
                if not net.is_freq_strictly_ascending
                else "INSUFFICIENT_FREQ_POINTS"
            )
        )
        return CheckResult(
            rule_id="checks.tdr",
            category="forensics",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.OUT_OF_SCOPE,
            message="Abstained: TDR requires >= 8 finite strictly ascending frequency points.",
            details={"reason_code": tdr_rc},
        )

    z0_mat = net.z0_matrix()
    nonpositive_mask = ~np.isfinite(z0_mat.real) | (z0_mat.real <= 0.0)
    if bool(np.any(nonpositive_mask)):
        bad_ports = [
            int(p_idx) + 1
            for p_idx in range(net.n_ports)
            if bool(np.any(nonpositive_mask[:, p_idx]))
        ]
        return CheckResult(
            rule_id="checks.tdr",
            category="forensics",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.OUT_OF_SCOPE,
            message=(
                "TDR skipped: port reference impedance has non-positive real part "
                "(Re(z0) <= 0); power-wave renormalization is undefined."
            ),
            details={
                "reason_code": "NON_POSITIVE_REAL_Z0",
                "nonpositive_ports": bad_ports,
            },
        )
    eff_z_ref = float(z_ref) if z_ref is not None else float(np.real(z0_mat[0, port - 1]))
    if not math.isfinite(eff_z_ref) or eff_z_ref <= 0.0:
        eff_z_ref = 50.0
    prof = compute_tdr_profile(net, port=port, z_ref=eff_z_ref, method=method)
    loc = localize_tdr_fault(prof, z_ref=eff_z_ref, eps_eff=eps_eff)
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
    prov = (
        "Causal low-frequency extrapolation + Blackman-Harris windowed zero-padded IRFFT TDR "
        "(NOT inverse-filter deconvolution)."
        if prof.method_used == "causal_windowed_tdr"
        else "Windowed Hermitian IRFFT TDR step response (Kaiser beta=6)."
    )
    if prof.warning:
        issues.append(prof.warning)
    dist_note = (
        f" (~{loc['distance_mm']} mm at eps_eff={eps_eff:g}, {loc['polarity']})"
        if loc["distance_mm"] is not None
        else f" ({loc['polarity']})"
    )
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
        provenance=prov,
        message=(
            f"TDR port-{port} ({prof.method_used}): "
            f"Z=[{prof.z_min_ohm:.1f}, {prof.z_max_ohm:.1f}] Ohm, "
            f"peak discontinuity at {prof.peak_discontinuity_time_s*1e12:.1f} ps{dist_note}, "
            f"precursor={prof.precursor_energy_ratio*100:.2f}%."
            + (f" Issues: {'; '.join(issues)}." if issues else "")
        ),
        details={
            "z_ref_ohm": eff_z_ref,
            "z_min_ohm": prof.z_min_ohm,
            "z_max_ohm": prof.z_max_ohm,
            "peak_discontinuity_ps": prof.peak_discontinuity_time_s * 1e12,
            "precursor_energy_ratio": prof.precursor_energy_ratio,
            "est_delay_ps": prof.est_delay_s * 1e12,
            "method_used": prof.method_used,
            "clamped_from_freqs": prof.clamped_from_freqs,
            "warning": prof.warning,
            "is_inverse_deconvolution": False,
            "fault_localization": loc,
        },
    )
