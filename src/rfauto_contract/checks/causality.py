"""Two-stage band-limited causality check: Triverio FDR primary + causal VF secondary confirm."""

from __future__ import annotations

import math
import warnings

import numpy as np
import numpy.typing as npt
from scipy import integrate, signal

from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractSpec, NetworkData
from rfauto_contract.core.units import db_to_linear_mag, parse_db


def _estimate_conservative_delay(
    freqs_hz: npt.NDArray[np.float64], h: npt.NDArray[np.complex128]
) -> float:
    """Return conservative front delay tau0 >= 0 only when median step phase > 15 deg."""
    if freqs_hz.size < 4:
        return 0.0
    d_w = 2.0 * np.pi * np.diff(freqs_hz)
    # Use local conjugate-product angle to stay immune to 2pi wrapping.
    prod = h[1:] * np.conj(h[:-1])
    valid = (np.abs(h[1:]) > 1e-6) & (np.abs(h[:-1]) > 1e-6) & (d_w > 0.0)
    if int(np.sum(valid)) < 3:
        return 0.0
    d_phi = np.angle(prod[valid])
    median_step_deg = float(np.median(np.abs(np.degrees(d_phi))))
    if median_step_deg <= 15.0:
        return 0.0
    tau_local = -d_phi / d_w[valid]
    return float(max(0.0, float(np.percentile(tau_local, 5.0))))


def _compute_triverio_grid_data(
    freqs_hz: npt.NDArray[np.float64],
    *,
    is_passive: bool,
) -> dict[str, object]:
    """Precompute frequency-grid quantities shared across all S_ij channels."""
    if freqs_hz.size > 801:
        sub = np.linspace(0, freqs_hz.size - 1, 601, dtype=int)
        freqs_use = freqs_hz[sub]
    else:
        sub = None
        freqs_use = freqs_hz

    pos_mask: npt.NDArray[np.bool_] | None = freqs_use > 0.0
    if pos_mask is not None and not np.all(pos_mask):
        freqs_use = freqs_use[pos_mask]
    else:
        pos_mask = None

    if freqs_use.size < 8:
        return {"too_short": True, "freqs_use": freqs_use, "sub": sub, "pos_mask": pos_mask}

    w_raw = 2.0 * np.pi * freqs_use
    w_max = float(w_raw[-1])
    w_pos = w_raw / w_max
    w_min = float(w_pos[0])
    w_cut = 0.9
    b_filt, a_filt = signal.cheby1(5, 3.0, w_cut, btype="low", analog=True, output="ba")
    s_pos = 1j * w_pos
    f_pos = np.asarray(
        np.polyval(b_filt, s_pos) / np.polyval(a_filt, s_pos), dtype=np.complex128
    )
    w_neg = -w_pos[::-1]

    eval_lo = max(1.05 * w_min, 0.01)
    eval_hi = 0.95
    eval_idx = np.where((w_pos >= eval_lo) & (w_pos <= eval_hi))[0]
    if eval_idx.size == 0:
        eval_idx = np.arange(1, max(2, w_pos.size - 1))
    if eval_idx.size > 25:
        eval_idx = eval_idx[np.linspace(0, eval_idx.size - 1, 25, dtype=int)]

    wk_arr = w_pos[eval_idx]
    f_wk_arr = f_pos[eval_idx]
    # Precompute 2D denominator matrices (E, F) for vectorized quadrature across all eval points.
    diff_pos = wk_arr[:, None] - w_pos[None, :]
    mask_diag = np.abs(diff_pos) <= 1e-12
    inv_diff_pos = np.where(mask_diag, 0.0, 1.0 / np.where(mask_diag, 1.0, diff_pos))
    diff_neg = wk_arr[:, None] - w_neg[None, :]
    inv_diff_neg = 1.0 / np.where(np.abs(diff_neg) > 1e-12, diff_neg, 1e-12)

    num_log = np.maximum(np.abs((wk_arr + 1.0) * (wk_arr - w_min)), 1e-15)
    den_log = np.maximum(np.abs((wk_arr + w_min) * (1.0 - wk_arr)), 1e-15)
    pv_log_arr = np.log(num_log / den_log)

    # Precompute uniform trapezoidal quadrature weights along w_pos and w_neg.
    dw_pos = np.diff(w_pos)
    trap_w_pos = np.zeros_like(w_pos)
    trap_w_pos[:-1] += 0.5 * dw_pos
    trap_w_pos[1:] += 0.5 * dw_pos
    dw_neg = np.diff(w_neg)
    trap_w_neg = np.zeros_like(w_neg)
    trap_w_neg[:-1] += 0.5 * dw_neg
    trap_w_neg[1:] += 0.5 * dw_neg

    # Precompute unit-bound (m_bound=1.0) truncation integrals once per sweep
    # using inline scalar Horner evaluation (avoids 2000+ np.polyval dispatch overheads).
    b_tuple = tuple(float(c) for c in b_filt)
    a_tuple = tuple(float(c) for c in a_filt)

    def _f_scalar_abs(alpha: float) -> float:
        s = 1j * alpha
        num = 0.0j
        for c in b_tuple:
            num = num * s + c
        den = 0.0j
        for c in a_tuple:
            den = den * s + c
        return float(abs(num / den))

    trunc_unit = np.empty(wk_arr.size, dtype=np.float64)
    for k_i, wk in enumerate(wk_arr):
        f_wk_abs = float(abs(f_wk_arr[k_i]))
        if f_wk_abs < 1e-12:
            trunc_unit[k_i] = 1.0
            continue
        low_int = 0.0
        if w_min > 1e-9:
            low_val, _ = integrate.quad(
                lambda a, wkv=float(wk): _f_scalar_abs(a) / max(abs(wkv - a), 1e-12),
                -w_min,
                w_min,
                limit=60,
            )
            low_int = float(low_val)
        hi_pos, _ = integrate.quad(
            lambda b, wkv=float(wk): (
                _f_scalar_abs(1.0 / b) / max(abs(wkv * b - 1.0) * abs(b), 1e-12)
            ),
            1e-6,
            1.0,
            limit=60,
        )
        hi_neg, _ = integrate.quad(
            lambda b, wkv=float(wk): (
                _f_scalar_abs(1.0 / b) / max(abs(wkv * b - 1.0) * abs(b), 1e-12)
            ),
            -1.0,
            -1e-6,
            limit=60,
        )
        trunc_unit[k_i] = 0.5 * (low_int + float(hi_pos) + float(hi_neg)) / (math.pi * f_wk_abs)

    return {
        "too_short": False,
        "sub": sub,
        "pos_mask": pos_mask,
        "freqs_use": freqs_use,
        "w_raw": w_raw,
        "w_pos": w_pos,
        "w_neg": w_neg,
        "w_min": w_min,
        "f_pos": f_pos,
        "eval_idx": eval_idx,
        "wk_arr": wk_arr,
        "f_wk_arr": f_wk_arr,
        "mask_diag": mask_diag,
        "inv_diff_pos": inv_diff_pos,
        "inv_diff_neg": inv_diff_neg,
        "pv_log_arr": pv_log_arr,
        "trap_w_pos": trap_w_pos,
        "trap_w_neg": trap_w_neg,
        "trunc_unit": trunc_unit,
        "is_passive": is_passive,
    }


def _triverio_fdr_channel(
    freqs_hz: npt.NDArray[np.float64],
    h_raw: npt.NDArray[np.complex128],
    *,
    is_passive: bool,
    noise_floor: float,
    grid_data: dict[str, object] | None = None,
) -> dict[str, float]:
    """Run vectorized Triverio (2013/2014) filtered dispersion relation on one S_ij(f)."""
    gd = (
        grid_data
        if grid_data is not None
        else _compute_triverio_grid_data(freqs_hz, is_passive=is_passive)
    )
    if gd["too_short"]:
        freqs_use = gd["freqs_use"]
        assert isinstance(freqs_use, np.ndarray)
        return {
            "tau0_s": 0.0,
            "max_recon_err": 0.0,
            "max_excess": -math.inf,
            "min_trunc_half": 1.0,
            "worst_freq_hz": float(freqs_use[0]) if freqs_use.size else 0.0,
        }

    sub = gd["sub"]
    pos_mask = gd["pos_mask"]
    h_use = h_raw[sub] if isinstance(sub, np.ndarray) else h_raw
    if isinstance(pos_mask, np.ndarray):
        h_use = h_use[pos_mask]
    freqs_use = gd["freqs_use"]
    w_raw = gd["w_raw"]
    w_pos = gd["w_pos"]
    w_neg = gd["w_neg"]
    f_pos = gd["f_pos"]
    eval_idx = gd["eval_idx"]
    f_wk_arr = gd["f_wk_arr"]
    mask_diag = gd["mask_diag"]
    inv_diff_pos = gd["inv_diff_pos"]
    inv_diff_neg = gd["inv_diff_neg"]
    pv_log_arr = gd["pv_log_arr"]
    trap_w_pos = gd["trap_w_pos"]
    trap_w_neg = gd["trap_w_neg"]
    trunc_unit = gd["trunc_unit"]
    assert isinstance(freqs_use, np.ndarray)
    assert isinstance(w_raw, np.ndarray)
    assert isinstance(w_pos, np.ndarray)
    assert isinstance(w_neg, np.ndarray)
    assert isinstance(f_pos, np.ndarray)
    assert isinstance(eval_idx, np.ndarray)
    assert isinstance(f_wk_arr, np.ndarray)
    assert isinstance(mask_diag, np.ndarray)
    assert isinstance(inv_diff_pos, np.ndarray)
    assert isinstance(inv_diff_neg, np.ndarray)
    assert isinstance(pv_log_arr, np.ndarray)
    assert isinstance(trap_w_pos, np.ndarray)
    assert isinstance(trap_w_neg, np.ndarray)
    assert isinstance(trunc_unit, np.ndarray)

    tau0 = _estimate_conservative_delay(freqs_use, h_use)
    h_d = h_use * np.exp(1j * w_raw * tau0) if tau0 > 0.0 else h_use
    m_bound = 1.0 if is_passive else max(1.0, 1.2 * float(np.max(np.abs(h_d))))

    g_pos = f_pos * h_d
    dg_pos = np.gradient(g_pos, w_pos)
    g_neg = np.conj(g_pos[::-1])
    gk_arr = g_pos[eval_idx]
    dgk_arr = dg_pos[eval_idx]

    # Vectorized broadcasted Cauchy principal value integrands: shape (E, F).
    q_pos = (g_pos[None, :] - gk_arr[:, None]) * inv_diff_pos
    q_pos = np.where(mask_diag, -dgk_arr[:, None], q_pos)
    q_neg = (g_neg[None, :] - gk_arr[:, None]) * inv_diff_neg

    # Fast matrix-vector trapezoidal rule + Simpson cross-check.
    pv_pos_trap = q_pos @ trap_w_pos
    pv_neg_trap = q_neg @ trap_w_neg
    pv_pos_simp = integrate.simpson(y=q_pos, x=w_pos, axis=1)
    pv_neg_simp = integrate.simpson(y=q_neg, x=w_neg, axis=1)

    g_hat_trap = (pv_pos_trap + pv_neg_trap + gk_arr * pv_log_arr) / (1j * math.pi)
    g_hat_simp = (pv_pos_simp + pv_neg_simp + gk_arr * pv_log_arr) / (1j * math.pi)

    f_valid = np.abs(f_wk_arr) >= 1e-12
    f_safe = np.where(f_valid, f_wk_arr, 1.0 + 0j)
    recon_trap = 0.5 * np.abs((g_hat_trap - gk_arr) / f_safe)
    recon_simp = 0.5 * np.abs((g_hat_simp - gk_arr) / f_safe)
    good = f_valid & np.isfinite(recon_trap) & np.isfinite(recon_simp)
    if not bool(np.any(good)):
        return {
            "tau0_s": tau0,
            "max_recon_err": 0.0,
            "max_excess": -math.inf,
            "min_trunc_half": float(np.min(trunc_unit * m_bound)) if trunc_unit.size else 1.0,
            "worst_freq_hz": float(freqs_use[eval_idx[0]]),
        }

    disc_err = 0.5 * np.abs(recon_simp - recon_trap)
    trunc_half = trunc_unit * m_bound
    bound = trunc_half + disc_err + noise_floor
    excess = np.where(good, recon_simp - bound, -math.inf)
    recon_masked = np.where(good, recon_simp, -1.0)
    idx_ex = int(np.argmax(excess))
    return {
        "tau0_s": tau0,
        "max_recon_err": float(np.max(recon_masked)),
        "max_excess": float(excess[idx_ex]),
        "min_trunc_half": float(np.min(trunc_half[good])),
        "worst_freq_hz": float(freqs_use[eval_idx[idx_ex]]),
    }


def analyze_bode_blaschke_phase(
    freqs_hz: npt.NDArray[np.float64],
    h_raw: npt.NDArray[np.complex128],
) -> dict[str, object]:
    """Separate Bode log-magnitude minimum phase from RHP all-pass Blaschke excess phase.

    Causal non-minimum-phase networks exhibit excess phase lagging relative to the Bode
    Hilbert minimum-phase prediction due to either RHP zeros (Blaschke all-pass factor
    (s - z0)/(s + z0*)) or positive transport delay exp(-j*w*tau). Genuinely non-causal
    networks exhibit negative excess delay (phase advance) or RHP poles.
    """
    if freqs_hz.size < 16 or not bool(np.all(np.isfinite(h_raw))):
        return {
            "available": False,
            "classification": "insufficient_samples",
            "rhp_zeros_count": 0,
            "rhp_poles_count": 0,
            "linear_excess_delay_ps": None,
            "max_excess_phase_deg": None,
        }

    f_min = float(freqs_hz[0])
    f_max = float(freqs_hz[-1])
    if f_min <= 0.0:
        pos = freqs_hz > 0.0
        f_use = freqs_hz[pos]
        h_use = h_raw[pos]
    else:
        f_use = freqs_hz
        h_use = h_raw
    if f_use.size < 12:
        return {
            "available": False,
            "classification": "insufficient_samples",
            "rhp_zeros_count": 0,
            "rhp_poles_count": 0,
            "linear_excess_delay_ps": None,
            "max_excess_phase_deg": None,
        }

    # Check bandwidth coverage for Bode log-magnitude Hilbert transform.
    dc_gap = float(f_use[0]) / max(f_max, 1.0)
    if dc_gap > 0.15:
        return {
            "available": False,
            "classification": "insufficient_bandwidth",
            "dc_gap_ratio": round(dc_gap, 4),
            "rhp_zeros_count": 0,
            "rhp_poles_count": 0,
            "linear_excess_delay_ps": None,
            "max_excess_phase_deg": None,
        }

    # Guard against periodic even-mirror FFT cepstrum ringing on band-truncated steep
    # rolloff lowpass or bandpass filters (e.g., 5-pole Butterworth LPF + 20 ps line).
    mag_abs = np.abs(h_use)
    mag_db = 20.0 * np.log10(np.maximum(mag_abs, 1e-12))
    max_db = float(np.max(mag_db))
    rolloff_db = max_db - float(mag_db[-1])
    is_bandpass = dc_gap > 0.05
    is_steep_rolloff = rolloff_db > 15.0
    if is_steep_rolloff or is_bandpass:
        reason = (
            "bandpass_truncated"
            if is_bandpass and not is_steep_rolloff
            else (
                "bandpass_and_steep_rolloff"
                if is_bandpass and is_steep_rolloff
                else "steep_rolloff_tail_truncated"
            )
        )
        return {
            "available": False,
            "classification": "band_truncated_response",
            "reason_code": "BAND_TRUNCATED_RESPONSE",
            "truncation_reason": reason,
            "rolloff_db": round(rolloff_db, 3),
            "dc_gap_ratio": round(dc_gap, 4),
            "rhp_zeros_count": 0,
            "rhp_poles_count": 0,
            "linear_excess_delay_ps": None,
            "max_excess_phase_deg": None,
            "deferred_to": "triverio_fdr_and_causal_vf",
        }

    # Compute Bode minimum-phase phi_min(w) from ln|H(w)| via symmetric odd Hilbert integral
    # (discrete trapezoidal Hilbert transform on uniform grid interpolated over [0, f_max]).
    n_u = min(max(f_use.size, 64), 256)
    f_u = np.linspace(0.0, f_max, n_u)
    mag_u = np.interp(f_u, f_use, mag_abs)
    mag_u[0] = mag_u[1]
    ln_mag = np.log(np.maximum(mag_u, 1e-12))
    # Even-symmetric spectrum for FFT-based discrete Hilbert transform (minimum-phase cepstrum).
    ln_sym = np.concatenate([ln_mag, ln_mag[-2:0:-1]])
    cep = np.fft.ifft(ln_sym)
    n_sym = ln_sym.size
    win_mp = np.zeros(n_sym, dtype=np.float64)
    win_mp[0] = 1.0
    win_mp[1 : n_sym // 2] = 2.0
    if n_sym % 2 == 0:
        win_mp[n_sym // 2] = 1.0
    phi_min_u = np.imag(np.fft.fft(cep * win_mp))[:n_u]
    phi_min = np.interp(f_use, f_u, phi_min_u)

    # Observed unwrapped phase minus Bode minimum phase gives excess phase (all-pass + delay).
    phi_obs = np.unwrap(np.angle(h_use))
    phi_exc = phi_obs - phi_min
    # Estimate linear excess delay tau_exc from interior slope d(phi_exc)/dw.
    i_lo = max(1, int(0.1 * f_use.size))
    i_hi = min(f_use.size - 1, int(0.9 * f_use.size))
    w_int = 2.0 * math.pi * f_use[i_lo:i_hi]
    p_int = phi_exc[i_lo:i_hi]
    if w_int.size >= 4:
        slope, intercept = np.polyfit(w_int, p_int, deg=1)
        tau_exc_s = -float(slope)
        phi_blaschke = p_int - (slope * w_int + intercept)
    else:
        tau_exc_s = 0.0
        phi_blaschke = np.zeros(1, dtype=np.float64)

    # Conjugate-symmetric (+/- j*omega) AAA poles/zeros with Froissart doublet residue pruning.
    rhp_zeros = 0
    rhp_poles = 0
    pruned_doublets = 0
    try:
        from rfauto_contract.checks.aaa import aaa_fit, aaa_poles, aaa_zeros

        step = max(1, f_use.size // 61)
        f_sub = f_use[::step]
        h_sub = h_use[::step]
        h_env = h_sub * np.exp(1j * 2.0 * math.pi * f_sub * max(0.0, tau_exc_s))
        f_span = max(float(f_sub[-1]), 1.0)
        x_pos = f_sub / f_span
        # Enforce Hermitian conjugate symmetry across (-j*omega, +j*omega).
        x_sym = np.concatenate([-x_pos[::-1], x_pos])
        h_sym = np.concatenate([np.conj(h_env[::-1]), h_env])
        z_sym = np.asarray(1j * x_sym, dtype=np.complex128)
        zj, fj, wj = aaa_fit(z_sym, h_sym, tol=2e-3, max_order=min(16, z_sym.size // 4))
        if zj.size >= 2:
            poles = aaa_poles(zj, wj)
            zeros = aaa_zeros(zj, fj, wj)
            # Linear least-squares residue solve for Froissart doublet pruning (|res| < 1e-4).
            finite_p = poles[np.isfinite(poles) & (np.abs(poles) < 50.0)]
            if finite_p.size > 0:
                cauchy = 1.0 / (z_sym[:, None] - finite_p[None, :])
                phi_ls = np.hstack([cauchy, np.ones((z_sym.size, 1), dtype=np.complex128)])
                coef_ls, _, _, _ = np.linalg.lstsq(phi_ls, h_sym, rcond=None)
                res_mag = np.abs(coef_ls[: finite_p.size])
                keep_p = res_mag >= 1e-4
                pruned_doublets = int(np.sum(~keep_p))
                clean_p = finite_p[keep_p]
                rhp_poles = int(
                    np.sum(
                        (clean_p.real > 0.05) & (clean_p.imag >= 0.0) & (clean_p.imag <= 1.0)
                    )
                )
            # Prune zeros coincident with poles (Froissart pole-zero doublets).
            for z0 in zeros:
                if not (math.isfinite(z0.real) and math.isfinite(z0.imag)):
                    continue
                if z0.real > 0.05 and 0.0 <= z0.imag <= 1.0:
                    if finite_p.size > 0 and float(np.min(np.abs(finite_p - z0))) < 1e-2:
                        pruned_doublets += 1
                        continue
                    rhp_zeros += 1
    except Exception:
        pass

    max_bl_deg = float(np.max(np.abs(np.degrees(phi_blaschke))))
    max_exc_deg = float(np.max(np.abs(np.degrees(phi_exc - phi_exc[0]))))
    if tau_exc_s < -5e-12 or rhp_poles > 0:
        classification = "non_causal_phase_advance"
    elif rhp_zeros > 0 and max_bl_deg > 10.0:
        classification = "causal_allpass_non_minimum_phase"
    elif tau_exc_s > 5e-12:
        classification = "excess_transport_delay"
    else:
        classification = "minimum_phase"

    return {
        "available": True,
        "classification": classification,
        "linear_excess_delay_ps": round(tau_exc_s * 1e12, 3),
        "max_excess_phase_deg": round(max_exc_deg, 3),
        "max_blaschke_residual_deg": round(max_bl_deg, 3),
        "rhp_zeros_count": rhp_zeros,
        "rhp_poles_count": rhp_poles,
        "pruned_doublets": pruned_doublets,
        "dc_gap_ratio": round(dc_gap, 4),
    }


def _fit_causal_vf_residual(
    net: NetworkData,
    *,
    max_poles_total: int = 40,
    channel: tuple[int, int] | None = None,
    tau0_s: float = 0.0,
) -> tuple[float, int, bool]:
    """Secondary confirmation: strictly LHP-pole Vector Fitting on normalized, de-delayed data.

    Strips the Stage-1 conservative front delay ``tau0_s`` before fitting so electrically long
    cables/lines do not blow up pole counts, enforces anti-aliasing decimation
    (``max_phase_step_rad <= pi/4``), and normalizes frequencies to ``[0, 1]`` for O(1)
    conditioning of the pole-relocation linear system.

    Returns ``(best_rmse, best_order, vf_converged)``.
    """
    import skrf
    from skrf.vectorFitting import VectorFitting

    freqs = net.freq_hz
    s_mat = net.s
    z0_mat = net.z0_matrix()
    if channel is not None:
        i, j = channel
        s_fit = s_mat[:, i : i + 1, j : j + 1].copy()
        z0_fit = z0_mat[:, j : j + 1].copy()
    else:
        s_fit = s_mat.copy()
        z0_fit = z0_mat.copy()

    # Strip conservative front delay tau0_s before VF so long lines fit with low order.
    if tau0_s > 0.0:
        phase_peel = np.exp(1j * 2.0 * math.pi * freqs * tau0_s)
        s_fit = s_fit * phase_peel[:, None, None]

    # Anti-aliasing decimation: ensure adjacent phase step stays <= pi/4 rad.
    if freqs.size > 301:
        max_phase_step_limit = math.pi / 4.0
        target_pts = 301
        chosen_sub: npt.NDArray[np.int_] | None = None
        while target_pts <= min(freqs.size, 1201):
            sub = np.linspace(0, freqs.size - 1, target_pts, dtype=int)
            sub = np.unique(sub)
            s_sub = s_fit[sub]
            max_step = 0.0
            for ii in range(s_sub.shape[1]):
                for jj in range(s_sub.shape[2]):
                    ch = s_sub[:, ii, jj]
                    valid = (np.abs(ch[1:]) > 1e-6) & (np.abs(ch[:-1]) > 1e-6)
                    if bool(np.any(valid)):
                        dphi = np.abs(np.angle(ch[1:][valid] * np.conj(ch[:-1][valid])))
                        max_step = max(max_step, float(np.max(dphi)))
            chosen_sub = sub
            if max_step <= max_phase_step_limit:
                break
            target_pts = freqs.size if target_pts >= 900 else target_pts * 2
        if chosen_sub is not None:
            freqs = freqs[chosen_sub]
            s_fit = s_fit[chosen_sub]
            z0_fit = z0_fit[chosen_sub]

    # Normalize frequencies to [0, 1] so Cauchy / pole-relocation matrices stay O(1).
    f_scale = max(float(freqs[-1]), 1.0)
    f_norm = freqs / f_scale
    freq = skrf.Frequency.from_f(f_norm, unit="Hz")
    ntwk = skrf.Network(frequency=freq, s=s_fit, z0=z0_fit)

    best_rmse = math.inf
    best_order = 0
    best_converged = False
    candidate_orders = [(2, 2), (2, 4), (3, 6), (4, 10), (4, 16)]
    max_safe = min(max_poles_total, max(2, freqs.size // 3))

    for n_real, n_cmplx in candidate_orders:
        order = n_real + 2 * n_cmplx
        if order > max_safe:
            continue
        try:
            vf = VectorFitting(ntwk)
            with warnings.catch_warnings(record=True) as caught, np.errstate(all="ignore"):
                warnings.simplefilter("always")
                vf.vector_fit(
                    n_poles_real=n_real,
                    n_poles_cmplx=n_cmplx,
                    init_pole_spacing="lin",
                    fit_constant=True,
                    fit_proportional=False,
                    enforce_dc=False,
                )
            did_not_converge = any(
                "did not converge" in str(w.message).lower()
                or "maximum number of iterations" in str(w.message).lower()
                for w in caught
            )
            poles = np.asarray(vf.poles, dtype=np.complex128)
            if poles.size > 0 and not np.all(poles.real < 0.0):
                continue

            worst_rel = 0.0
            n_ch = int(s_fit.shape[1])
            for ii in range(n_ch):
                for jj in range(n_ch):
                    rms = float(vf.get_rms_error(ii, jj))
                    ref = float(np.sqrt(np.mean(np.abs(s_fit[:, ii, jj]) ** 2)))
                    worst_rel = max(worst_rel, rms / max(ref, 1e-6))
            converged_here = not did_not_converge
            if math.isfinite(worst_rel) and (
                (converged_here and not best_converged)
                or (converged_here == best_converged and worst_rel < best_rmse)
            ):
                best_rmse = worst_rel
                best_order = order
                best_converged = converged_here
            if best_converged and best_rmse < 1e-3:
                break
        except Exception:
            continue

    return best_rmse, best_order, best_converged


def check_causality(
    net: NetworkData,
    *,
    rmse_tol: float = 0.05,
    mode: str = "warn",
    is_passive: bool = True,
    artifact_origin: str = "em_simulation",
    vna_noise_floor: str | float | None = None,
    max_pairs: int | None = 12,
) -> CheckResult:
    """Two-stage band-limited causality check (Triverio FDR + causal VF confirmation)."""
    if mode == "off":
        return CheckResult(
            rule_id="checks.causality",
            category="forensics",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.SKIPPED,
            message="Causality check disabled (causality_mode='off').",
        )

    if not net.is_finite or not net.is_freq_strictly_ascending:
        return CheckResult(
            rule_id="checks.causality",
            category="forensics",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.OUT_OF_SCOPE,
            message="Abstained: causality requires finite, strictly ascending frequencies.",
            details={
                "reason_code": (
                    "NON_FINITE_INPUT" if not net.is_finite else "NON_ASCENDING_FREQUENCIES"
                )
            },
        )

    if net.n_freqs < 16:
        return CheckResult(
            rule_id="checks.causality",
            category="forensics",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.OUT_OF_SCOPE,
            message=(
                f"Abstained: only {net.n_freqs} frequency points (< 16) is insufficient "
                "for Triverio FDR / causal rational confirmation."
            ),
            details={"reason_code": "INSUFFICIENT_FREQ_POINTS"},
        )

    if vna_noise_floor is not None:
        noise_floor = db_to_linear_mag(parse_db(vna_noise_floor))
    elif artifact_origin == "vna_measurement":
        noise_floor = 3e-3
    else:
        noise_floor = 1e-3

    # Stage 1: Triverio 5th-order Chebyshev minimum-phase filtered dispersion relation (FDR).
    worst_excess = -math.inf
    worst_recon = 0.0
    worst_freq = float(net.freq_hz[0])
    worst_min_trunc = 0.0
    max_tau0 = 0.0
    worst_tau0 = 0.0

    from rfauto_contract.checks.forensics import select_dominant_pairs

    pairs = select_dominant_pairs(net.s, max_pairs=max_pairs)
    worst_pair = pairs[0]
    grid_data = _compute_triverio_grid_data(net.freq_hz, is_passive=is_passive)
    for i, j in pairs:
        ch = _triverio_fdr_channel(
            net.freq_hz,
            net.s[:, i, j],
            is_passive=is_passive,
            noise_floor=noise_floor,
            grid_data=grid_data,
        )
        max_tau0 = max(max_tau0, ch["tau0_s"])
        worst_min_trunc = max(worst_min_trunc, ch["min_trunc_half"])
        if ch["max_recon_err"] > worst_recon:
            worst_recon = ch["max_recon_err"]
        if ch["max_excess"] > worst_excess:
            worst_excess = ch["max_excess"]
            worst_freq = ch["worst_freq_hz"]
            worst_pair = (i, j)
            worst_tau0 = ch["tau0_s"]

    if worst_min_trunc > 0.20:
        f_min_hz = float(net.freq_hz[0])
        f_max_hz = float(net.freq_hz[-1])
        dc_gap_ratio = f_min_hz / max(f_max_hz, 1.0)
        decade_cov = math.log10(max(f_max_hz, 1.0) / max(f_min_hz, 1.0)) if f_min_hz > 0.0 else 0.0
        coverage_ratio = min(1.0, 0.20 / max(worst_min_trunc, 1e-12))
        dominant_gap = "low_frequency_dc_gap" if dc_gap_ratio > 0.05 else "high_frequency_tail"
        return CheckResult(
            rule_id="checks.causality",
            category="forensics",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.OUT_OF_SCOPE,
            measured=worst_min_trunc,
            limit=0.20,
            margin=0.20 - worst_min_trunc,
            units="trunc_bound",
            provenance=(
                "P. Triverio, IEEE MWCL Feb. 2014 (Filtered Dispersion Relations)."
            ),
            message=(
                f"Abstained (BANDWIDTH_TOO_NARROW_FOR_CAUSALITY): minimum FDR truncation "
                f"uncertainty {worst_min_trunc:.3f} > 0.20 "
                f"(coverage_ratio={coverage_ratio:.2%}, f_min/f_max={dc_gap_ratio:.3f}, "
                f"span={decade_cov:.2f} dec, dominant={dominant_gap})."
            ),
            remediation_hint=(
                "Extend sweep closer to DC (below 0.05*f_max) to shrink the low-frequency "
                "truncation integral."
                if dominant_gap == "low_frequency_dc_gap"
                else "Extend upper frequency f_max and maintain low-frequency coverage to bring "
                "FDR truncation uncertainty below 0.20."
            ),
            details={
                "method": "triverio_fdr_two_stage",
                "reason_code": "BANDWIDTH_TOO_NARROW_FOR_CAUSALITY",
                "min_trunc_half": worst_min_trunc,
                "required_trunc_limit": 0.20,
                "coverage_ratio": round(coverage_ratio, 4),
                "f_min_hz": f_min_hz,
                "f_max_hz": f_max_hz,
                "f_span_hz": f_max_hz - f_min_hz,
                "dc_gap_ratio": round(dc_gap_ratio, 6),
                "decade_coverage": round(decade_cov, 4),
                "dominant_truncation_source": dominant_gap,
                "explanation": (
                    "Band-limited Hilbert/FDR dispersion relations cannot distinguish genuine "
                    "non-causality from missing out-of-band energy when the minimum truncation "
                    "bound exceeds 0.20. Reporting OUT_OF_SCOPE prevents false causality verdicts."
                ),
            },
        )

    bode_blaschke = analyze_bode_blaschke_phase(
        net.freq_hz, net.s[:, worst_pair[0], worst_pair[1]]
    )

    if worst_excess <= 0.0:
        return CheckResult(
            rule_id="checks.causality",
            category="forensics",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.PASS,
            measured=worst_recon,
            limit=max(0.0, worst_recon - worst_excess),
            margin=-worst_excess,
            units="fdr_err",
            worst_freq_hz=worst_freq,
            provenance=(
                "Stage 1 Triverio minimum-phase Filtered Dispersion Relations "
                "(5th-order Chebyshev-I, missing DC & HF bounds integrated)."
            ),
            message=(
                f"Causality PASS (Triverio FDR): max recon err={worst_recon:.4f}, "
                f"margin={-worst_excess:+.4f}, peeled delay={max_tau0*1e12:.2f} ps."
            ),
            details={
                "method": "triverio_fdr_two_stage",
                "stage2_triggered": False,
                "peeled_delay_s": max_tau0,
                "min_trunc_half": worst_min_trunc,
                "noise_floor": noise_floor,
                "bode_blaschke": bode_blaschke,
            },
        )

    # Stage 2: FDR exceeded bound -> confirm with strictly LHP causal Vector Fitting.
    vf_rmse, order_used, vf_converged = _fit_causal_vf_residual(
        net, channel=worst_pair, tau0_s=worst_tau0
    )
    vf_gate = max(min(rmse_tol, 0.05), 3.0 * noise_floor)
    if not math.isfinite(vf_rmse) or not vf_converged:
        status = CheckStatus.WARN if mode != "fail" else CheckStatus.FAIL
        return CheckResult(
            rule_id="checks.causality",
            category="forensics",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=status,
            measured=worst_recon,
            limit=None,
            margin=-worst_excess,
            units="fdr_err",
            worst_freq_hz=worst_freq,
            message=(
                f"Causality FDR exceeded bound by {worst_excess:.4f} at "
                f"{worst_freq/1e9:.4g} GHz; causal VF confirmation did not converge."
            ),
            details={
                "method": "triverio_fdr_two_stage",
                "stage2_triggered": True,
                "vf_converged": False,
                "peeled_delay_s": worst_tau0,
                "vf_rel_rmse": vf_rmse if math.isfinite(vf_rmse) else None,
                "bode_blaschke": bode_blaschke,
            },
        )

    # If causal VF fits cleanly (<= vf_gate), FDR overshoot was quadrature error -> WARN only.
    if vf_rmse <= vf_gate:
        return CheckResult(
            rule_id="checks.causality",
            category="forensics",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.WARN,
            measured=vf_rmse,
            limit=vf_gate,
            margin=vf_gate - vf_rmse,
            units="rel_rmse",
            worst_freq_hz=worst_freq,
            message=(
                f"Causality FDR flagged excess ({worst_excess:.4f}) at {worst_freq/1e9:.4g} GHz, "
                f"but Stage 2 causal VF (order={order_used}) achieved RMSE={vf_rmse:.4f} "
                f"<= {vf_gate:.4f} (likely high-Q quadrature error; downgraded to WARN)."
            ),
            details={
                "method": "triverio_fdr_two_stage",
                "stage2_triggered": True,
                "vf_converged": True,
                "vf_order": order_used,
                "vf_rel_rmse": vf_rmse,
                "peeled_delay_s": worst_tau0,
                "fdr_excess": worst_excess,
                "bode_blaschke": bode_blaschke,
            },
        )

    fail_status = CheckStatus.FAIL if mode == "fail" else CheckStatus.WARN
    return CheckResult(
        rule_id="checks.causality",
        category="forensics",
        tier=VerdictTier.CONDITIONAL_BOUND,
        status=fail_status,
        measured=vf_rmse,
        limit=vf_gate,
        margin=vf_gate - vf_rmse,
        units="rel_rmse",
        worst_freq_hz=worst_freq,
        provenance=(
            "Two-stage Triverio FDR + strictly LHP-pole Vector Fitting confirmation."
        ),
        message=(
            f"Causality violation confirmed by both Triverio FDR (excess={worst_excess:.4f}) "
            f"and causal VF (order={order_used}, RMSE={vf_rmse:.4f} > {vf_gate:.4f}) "
            f"near {worst_freq/1e9:.4g} GHz."
        ),
        remediation_hint=(
            "Inspect causal material dispersion settings, sweep bandwidth, or time-gating "
            "windowing. Do not hide violations with post-hoc Enforce Causality."
        ),
        details={
            "method": "triverio_fdr_two_stage",
            "stage2_triggered": True,
            "vf_converged": True,
            "vf_order": order_used,
            "vf_rel_rmse": vf_rmse,
            "peeled_delay_s": worst_tau0,
            "fdr_excess": worst_excess,
            "bode_blaschke": bode_blaschke,
        },
    )


class CausalityCheck:
    """Wrapper adapting check_causality to the CheckRule protocol."""

    rule_id = "checks.causality"

    def evaluate(
        self,
        spec: ContractSpec,
        nominal: NetworkData | None,
        *,
        secondary: NetworkData | None = None,
        corners: list[NetworkData] | None = None,
    ) -> list[CheckResult]:
        _ = (secondary, corners)
        if nominal is None or not spec.forensics.check_causality:
            return []
        return [
            check_causality(
                nominal,
                rmse_tol=spec.forensics.causality_rmse_tol,
                mode=spec.forensics.causality_mode,
                is_passive=spec.device.passive,
                artifact_origin=spec.device.artifact_origin,
                vna_noise_floor=spec.forensics.vna_noise_floor,
            )
        ]
