"""Two-stage band-limited causality check: Triverio FDR primary + causal VF secondary confirm."""

from __future__ import annotations

import math
import threading
import warnings

import numpy as np
import numpy.typing as npt
from scipy import integrate, signal

from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractSpec, NetworkData
from rfauto_contract.core.units import db_to_linear_mag, parse_db

_VF_LOCK = threading.Lock()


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


def _eval_cheby1_min_phase(
    w_norm: npt.NDArray[np.float64], w_cut_norm: float
) -> npt.NDArray[np.complex128]:
    """Evaluate 5th-order 3 dB ripple analog Chebyshev-I minimum-phase lowpass F(j*w_norm)."""
    b, a = signal.cheby1(5, 3.0, w_cut_norm, btype="low", analog=True, output="ba")
    s = 1j * w_norm
    num = np.polyval(b, s)
    den = np.polyval(a, s)
    return np.asarray(num / den, dtype=np.complex128)


def _triverio_fdr_channel(
    freqs_hz: npt.NDArray[np.float64],
    h_raw: npt.NDArray[np.complex128],
    *,
    is_passive: bool,
    noise_floor: float,
    trunc_cache: dict[tuple[float, float], float] | None = None,
) -> dict[str, float]:
    """Run Triverio (2013/2014) filtered dispersion relation on a single S_ij(f) channel."""
    # Decimate extremely dense sweeps (> 801 pts) uniformly for fast O(K^2) quadrature.
    if freqs_hz.size > 801:
        sub = np.linspace(0, freqs_hz.size - 1, 601, dtype=int)
        freqs_hz = freqs_hz[sub]
        h_raw = h_raw[sub]

    # Guard against DC (f == 0 Hz): skip exact zero from symmetric negative mirror.
    pos_mask = freqs_hz > 0.0
    if not np.all(pos_mask):
        freqs_hz = freqs_hz[pos_mask]
        h_raw = h_raw[pos_mask]
    if freqs_hz.size < 8:
        return {
            "tau0_s": 0.0,
            "max_recon_err": 0.0,
            "max_excess": -math.inf,
            "min_trunc_half": 1.0,
            "worst_freq_hz": float(freqs_hz[0]) if freqs_hz.size else 0.0,
        }

    tau0 = _estimate_conservative_delay(freqs_hz, h_raw)
    w_raw = 2.0 * np.pi * freqs_hz
    h_d = h_raw * np.exp(1j * w_raw * tau0) if tau0 > 0.0 else h_raw

    # Normalize frequency so w_max == 1.0 for numerical conditioning.
    w_max = float(w_raw[-1])
    w_pos = w_raw / w_max
    w_min = float(w_pos[0])
    w_cut = 0.9

    b_filt, a_filt = signal.cheby1(5, 3.0, w_cut, btype="low", analog=True, output="ba")

    def _f_scalar(alpha: float) -> complex:
        s = 1j * alpha
        return complex(np.polyval(b_filt, s) / np.polyval(a_filt, s))

    f_pos = _eval_cheby1_min_phase(w_pos, w_cut)
    g_pos = f_pos * h_d
    dg_pos = np.gradient(g_pos, w_pos)

    # Symmetric measured band: [-w_max, -w_min] U [w_min, w_max] (strictly excludes 0).
    w_neg = -w_pos[::-1]
    g_neg = np.conj(g_pos[::-1])

    # Evaluation band shrunk by 5% at edges to avoid boundary singularity artifacts.
    eval_lo = max(1.05 * w_min, 0.01)
    eval_hi = 0.95 * 1.0
    eval_idx = np.where((w_pos >= eval_lo) & (w_pos <= eval_hi))[0]
    if eval_idx.size == 0:
        eval_idx = np.arange(1, max(2, w_pos.size - 1))

    m_bound = 1.0 if is_passive else max(1.0, 1.2 * float(np.max(np.abs(h_d))))

    # Pre-check truncation uncertainty with memoization keyed by (wk, m_bound).
    def _trunc_bound(wk: float) -> float:
        ckey = (round(wk, 8), round(m_bound, 4))
        if trunc_cache is not None and ckey in trunc_cache:
            return trunc_cache[ckey]
        f_wk_abs = abs(_f_scalar(wk))
        if f_wk_abs < 1e-12:
            val = 1.0
        else:
            # Missing low-frequency band (-w_min, w_min)
            low_int = 0.0
            if w_min > 1e-9:
                low_val, _ = integrate.quad(
                    lambda a: abs(_f_scalar(a)) / max(abs(wk - a), 1e-12),
                    -w_min,
                    w_min,
                    limit=60,
                )
                low_int = float(low_val)
            # Missing high-frequency band |alpha| > 1 via substitution beta = 1 / alpha.
            hi_pos, _ = integrate.quad(
                lambda b: abs(_f_scalar(1.0 / b)) / max(abs(wk * b - 1.0) * abs(b), 1e-12),
                1e-6,
                1.0,
                limit=60,
            )
            hi_neg, _ = integrate.quad(
                lambda b: abs(_f_scalar(1.0 / b)) / max(abs(wk * b - 1.0) * abs(b), 1e-12),
                -1.0,
                -1e-6,
                limit=60,
            )
            total = m_bound * (low_int + float(hi_pos) + float(hi_neg)) / (math.pi * f_wk_abs)
            val = float(0.5 * total)
        if trunc_cache is not None:
            trunc_cache[ckey] = val
        return val

    # Subsample up to 25 evaluation frequencies for fast deterministic quadrature.
    if eval_idx.size > 25:
        pick = np.linspace(0, eval_idx.size - 1, 25, dtype=int)
        eval_idx = eval_idx[pick]

    max_excess = -math.inf
    max_recon_err = 0.0
    worst_freq_hz = float(freqs_hz[eval_idx[0]])
    min_trunc_half = math.inf

    for idx in eval_idx:
        wk = float(w_pos[idx])
        gk = complex(g_pos[idx])
        dgk = complex(dg_pos[idx])
        f_wk = complex(f_pos[idx])
        if abs(f_wk) < 1e-12:
            continue

        # Positive-band integrand with singularity subtraction at w == wk.
        q_pos = np.empty_like(g_pos)
        mask_p = np.abs(w_pos - wk) > 1e-12
        q_pos[mask_p] = (g_pos[mask_p] - gk) / (wk - w_pos[mask_p])
        q_pos[~mask_p] = -dgk

        # Negative-band integrand (no singularity since wk > 0 and w_neg < 0).
        q_neg = (g_neg - gk) / np.where(np.abs(wk - w_neg) > 1e-12, wk - w_neg, 1e-12)

        pv_pos_trap = complex(np.trapezoid(q_pos, w_pos))
        pv_neg_trap = complex(np.trapezoid(q_neg, w_neg))
        pv_pos_simp = complex(integrate.simpson(y=q_pos, x=w_pos))
        pv_neg_simp = complex(integrate.simpson(y=q_neg, x=w_neg))

        # Analytic principal value of 1 / (wk - alpha) over [-1, -w_min] U [w_min, 1].
        num_log = max(abs((wk + 1.0) * (wk - w_min)), 1e-15)
        den_log = max(abs((wk + w_min) * (1.0 - wk)), 1e-15)
        pv_log = math.log(num_log / den_log)
        g_hat_trap = (pv_pos_trap + pv_neg_trap + gk * pv_log) / (1j * math.pi)
        g_hat_simp = (pv_pos_simp + pv_neg_simp + gk * pv_log) / (1j * math.pi)

        recon_trap = 0.5 * abs((g_hat_trap - gk) / f_wk)
        recon_simp = 0.5 * abs((g_hat_simp - gk) / f_wk)
        if not (math.isfinite(recon_trap) and math.isfinite(recon_simp)):
            continue
        disc_err = 0.5 * abs(recon_simp - recon_trap)
        trunc_half = _trunc_bound(wk)
        min_trunc_half = min(min_trunc_half, trunc_half)

        bound = trunc_half + disc_err + noise_floor
        excess = recon_simp - bound
        if recon_simp > max_recon_err:
            max_recon_err = float(recon_simp)
        if excess > max_excess:
            max_excess = float(excess)
            worst_freq_hz = float(freqs_hz[idx])

    return {
        "tau0_s": tau0,
        "max_recon_err": max_recon_err,
        "max_excess": max_excess,
        "min_trunc_half": min_trunc_half,
        "worst_freq_hz": worst_freq_hz,
    }


def _fit_causal_vf_residual(
    net: NetworkData,
    *,
    max_poles_total: int = 40,
    channel: tuple[int, int] | None = None,
) -> tuple[float, int]:
    """Secondary confirmation: strictly LHP-pole Vector Fitting on subsampled worst channel."""
    import skrf
    from skrf.vectorFitting import VectorFitting

    # Decimate dense sweeps (e.g. 6401 pts -> 301 pts) and fit worst channel only for speed.
    freqs = net.freq_hz
    s_mat = net.s
    z0_mat = net.z0_matrix()
    if channel is not None:
        i, j = channel
        s_fit = s_mat[:, i : i + 1, j : j + 1]
        z0_fit = z0_mat[:, j : j + 1]
    else:
        s_fit = s_mat
        z0_fit = z0_mat
    if freqs.size > 301:
        sub = np.linspace(0, freqs.size - 1, 301, dtype=int)
        freqs = freqs[sub]
        s_fit = s_fit[sub]
        z0_fit = z0_fit[sub]

    freq = skrf.Frequency.from_f(freqs, unit="Hz")
    ntwk = skrf.Network(frequency=freq, s=s_fit.copy(), z0=z0_fit.copy())

    best_rmse = math.inf
    best_order = 0
    candidate_orders = [(2, 2), (2, 4), (3, 6), (4, 10), (4, 16)]
    max_safe = min(max_poles_total, max(2, freqs.size // 3))

    for n_real, n_cmplx in candidate_orders:
        order = n_real + 2 * n_cmplx
        if order > max_safe:
            continue
        try:
            with _VF_LOCK, warnings.catch_warnings():
                warnings.simplefilter("ignore")
                vf = VectorFitting(ntwk)
                vf.vector_fit(
                    n_poles_real=n_real,
                    n_poles_cmplx=n_cmplx,
                    init_pole_spacing="lin",
                    fit_constant=True,
                    fit_proportional=False,
                    enforce_dc=False,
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
            if math.isfinite(worst_rel) and worst_rel < best_rmse:
                best_rmse = worst_rel
                best_order = order
            if best_rmse < 1e-3:
                break
        except Exception:
            continue

    return best_rmse, best_order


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
    worst_min_trunc = math.inf
    max_tau0 = 0.0

    from rfauto_contract.checks.forensics import select_dominant_pairs

    pairs = select_dominant_pairs(net.s, max_pairs=max_pairs)
    worst_pair = pairs[0]
    trunc_cache: dict[tuple[float, float], float] = {}
    for i, j in pairs:
        ch = _triverio_fdr_channel(
            net.freq_hz,
            net.s[:, i, j],
            is_passive=is_passive,
            noise_floor=noise_floor,
            trunc_cache=trunc_cache,
        )
        max_tau0 = max(max_tau0, ch["tau0_s"])
        worst_min_trunc = min(worst_min_trunc, ch["min_trunc_half"])
        if ch["max_recon_err"] > worst_recon:
            worst_recon = ch["max_recon_err"]
        if ch["max_excess"] > worst_excess:
            worst_excess = ch["max_excess"]
            worst_freq = ch["worst_freq_hz"]
            worst_pair = (i, j)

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
            },
        )

    # Stage 2: FDR exceeded bound -> confirm with strictly LHP causal Vector Fitting.
    vf_rmse, order_used = _fit_causal_vf_residual(net, channel=worst_pair)
    vf_gate = max(min(rmse_tol, 0.05), 3.0 * noise_floor)
    if not math.isfinite(vf_rmse):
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
                "vf_order": order_used,
                "vf_rel_rmse": vf_rmse,
                "fdr_excess": worst_excess,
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
            "vf_order": order_used,
            "vf_rel_rmse": vf_rmse,
            "fdr_excess": worst_excess,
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
