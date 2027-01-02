"""Four-step undersampling detector: Nyquist, median-delay peel, AAA gap & pole FWHM."""

from __future__ import annotations

import math

import numpy as np

from rfauto_contract.checks.aaa import aaa_eval, aaa_fit, aaa_poles, sketched_matrix_aaa
from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractSpec, NetworkData
from rfauto_contract.core.units import db_to_linear_mag, parse_db


def _select_undersampling_pairs(
    s: np.ndarray, *, max_pairs: int | None
) -> list[tuple[int, int]]:
    """Select all reflections + energy/curvature-ranked crosstalk pairs for N >= 8."""
    n_ports = int(s.shape[1])
    if max_pairs is None or n_ports <= 4 or n_ports * n_ports <= max_pairs:
        return [(i, j) for i in range(n_ports) for j in range(n_ports)]
    diags = [(i, i) for i in range(n_ports)]
    # Ensure N >= 8 covers all N reflections plus at least N top crosstalk pairs.
    eff_max = max(max_pairs, 2 * n_ports) if n_ports >= 8 else max_pairs
    off_scores: list[tuple[float, int, int]] = []
    for i in range(n_ports):
        for j in range(n_ports):
            if i == j:
                continue
            sij = s[:, i, j]
            energy = float(np.mean(np.abs(sij) ** 2))
            mag_db = 20.0 * np.log10(np.maximum(np.abs(sij), 1e-15))
            curv = float(np.max(np.abs(np.diff(mag_db, n=2)))) if mag_db.size >= 3 else 0.0
            # Weighted score ensures weak narrow crosstalk notches are not skipped.
            score = energy + 1e-3 * curv
            off_scores.append((score, i, j))
    off_scores.sort(key=lambda item: item[0], reverse=True)
    budget = max(0, eff_max - len(diags))
    chosen_off = [(i, j) for _, i, j in off_scores[:budget]]
    chosen_set = set(diags) | set(chosen_off)

    # Eliminate P > 4 truncation blind spot: always inspect top-8 narrowband curvature pairs
    # across ALL P^2 entries so weak isolated crosstalk resonances are never dropped.
    curv_scores: list[tuple[float, int, int]] = []
    for i in range(n_ports):
        for j in range(n_ports):
            if (i, j) in chosen_set:
                continue
            sij = s[:, i, j]
            if float(np.max(np.abs(sij))) < 1e-3:
                continue
            d2_lin = float(np.max(np.abs(np.diff(sij, n=2)))) if sij.size >= 3 else 0.0
            if d2_lin > 1e-3:
                curv_scores.append((d2_lin, i, j))
    curv_scores.sort(key=lambda item: item[0], reverse=True)
    extra_curv = [(i, j) for _, i, j in curv_scores[:8]]
    return diags + chosen_off + extra_curv


def check_undersampling(
    net: NetworkData,
    *,
    max_phase_step_deg: float = 60.0,
    notch_min_points: int = 3,
    curvature_sigma_thresh: float = 12.0,
    noise_floor: float | None = None,
    max_pairs: int | None = 12,
    phase_mag_floor_db: float = -20.5,
) -> CheckResult:
    """Detect coarse-sweep undersampling and hidden mid-grid resonances via detrended AAA."""
    if not net.is_finite or not net.is_freq_strictly_ascending or net.n_freqs < 5:
        us_rc = (
            "NON_FINITE_INPUT"
            if not net.is_finite
            else (
                "NON_ASCENDING_FREQUENCIES"
                if not net.is_freq_strictly_ascending
                else "INSUFFICIENT_FREQ_POINTS"
            )
        )
        return CheckResult(
            rule_id="checks.undersampling",
            category="forensics",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.OUT_OF_SCOPE,
            message="Abstained: requires >= 5 finite strictly ascending frequency points.",
            details={"reason_code": us_rc},
        )

    freqs = net.freq_hz
    f_lo = float(freqs[0])
    f_hi = float(freqs[-1])
    f_span = max(f_hi - f_lo, 1.0)
    f_norm = (freqs - f_lo) / f_span
    step_norm = float(np.median(np.diff(f_norm)))
    fine_grid = np.linspace(0.0, 1.0, min(max(20 * (net.n_freqs - 1) + 1, 201), 2001))

    sigma_n = noise_floor if noise_floor is not None else 1e-3
    aaa_tol = max(2e-3, 3.0 * sigma_n)

    worst_phase_jump = 0.0
    worst_phase_freq = f_lo
    nyquist_step_deg = 0.0
    sparse_notches: list[dict[str, float]] = []
    worst_curv_z = 0.0
    worst_aaa_gap = 0.0
    worst_aaa_freq = f_lo
    max_r_fine_mag = 0.0
    intergrid_blowup_pairs: list[dict[str, float | str]] = []
    min_pole_fwhm_ratio = math.inf
    hidden_resonances: list[dict[str, float]] = []
    aaa_warnings: list[dict[str, str]] = []
    aaa_fallback_pairs: list[str] = []
    deep_null_steps_masked = 0

    # For P > 4, run deterministic sketched_matrix_aaa across ALL P^2 entries
    # alongside per-pair checks so weak narrowband crosstalk spikes are never missed.
    sketched_aaa_ran = False
    if net.n_ports > 4 and net.n_freqs >= 11:
        try:
            sub_sk = (
                np.linspace(0, f_norm.size - 1, 201, dtype=int)
                if f_norm.size > 201
                else np.arange(f_norm.size, dtype=int)
            )
            f_sk_in = f_norm[sub_sk]
            f_sk_hz = freqs[sub_sk]
            step_sk_norm = float(np.median(np.diff(f_sk_in))) if f_sk_in.size >= 2 else step_norm
            # Peel per-channel median linear group delay before sketchAAA so pure
            # propagation delay does not trigger spurious high-order rational gaps.
            s_sk_in = net.s[sub_sk].copy()
            if f_sk_hz.size >= 3:
                d_w_sk = 2.0 * np.pi * np.diff(f_sk_hz)
                for ii in range(net.n_ports):
                    for jj in range(net.n_ports):
                        sig_sk = s_sk_in[:, ii, jj]
                        if float(np.max(np.abs(sig_sk))) < 1e-3:
                            continue
                        prod_sk = sig_sk[1:] * np.conj(sig_sk[:-1])
                        d_phi_sk = np.angle(prod_sk)
                        valid_sk = (np.abs(sig_sk[1:]) > 1e-4) & (np.abs(sig_sk[:-1]) > 1e-4)
                        if int(np.sum(valid_sk)) >= 2:
                            tau_sk = -float(np.median(d_phi_sk[valid_sk] / d_w_sk[valid_sk]))
                            s_sk_in[:, ii, jj] = sig_sk * np.exp(
                                1j * 2.0 * np.pi * f_sk_hz * tau_sk
                            )
            zj_s, fj_s, wj_s, _ = sketched_matrix_aaa(
                f_sk_in, s_sk_in, tol=aaa_tol, max_order=min(20, f_sk_in.size // 2), n_sketches=8
            )
            sketched_aaa_ran = True
            if zj_s.size >= 2:
                interior_sk = (fine_grid >= 0.02) & (fine_grid <= 0.98)
                sk_gap_max = 0.0
                for ch_i in range(fj_s.shape[1]):
                    r_sk_fine = aaa_eval(fine_grid, zj_s, fj_s[:, ch_i], wj_s)
                    fin_m = np.isfinite(r_sk_fine) & interior_sk
                    if bool(np.any(fin_m)):
                        sk_peak = float(np.max(np.abs(r_sk_fine[fin_m])))
                        max_r_fine_mag = max(max_r_fine_mag, sk_peak)
                        sk_lin = aaa_eval(f_sk_in, zj_s, fj_s[:, ch_i], wj_s)
                        if bool(np.all(np.isfinite(sk_lin))):
                            lin_f = (
                                np.interp(fine_grid, f_sk_in, sk_lin.real)
                                + 1j * np.interp(fine_grid, f_sk_in, sk_lin.imag)
                            )
                            gap_s_arr = np.abs(r_sk_fine - lin_f)
                            gap_s_arr = np.where(fin_m, gap_s_arr, -1.0)
                            ig_idx = int(np.argmax(gap_s_arr))
                            g_val = float(gap_s_arr[ig_idx])
                            if g_val > sk_gap_max:
                                sk_gap_max = g_val
                            if g_val > worst_aaa_gap:
                                worst_aaa_gap = g_val
                                worst_aaa_freq = float(f_lo + fine_grid[ig_idx] * f_span)
                poles_s = aaa_poles(zj_s, wj_s)
                for p_s in poles_s:
                    if 0.01 < p_s.real < 0.99 and abs(p_s.imag) > 1e-9:
                        fwhm_s = float(2.0 * abs(p_s.imag) / max(step_sk_norm, 1e-12))
                        min_pole_fwhm_ratio = min(min_pole_fwhm_ratio, fwhm_s)
                        if sk_gap_max > 0.05 and fwhm_s < 1.5:
                            hidden_resonances.append(
                                {
                                    "freq_hz": float(f_lo + p_s.real * f_span),
                                    "fwhm_ratio": fwhm_s,
                                    "intergrid_gap": sk_gap_max,
                                }
                            )
        except Exception as exc:
            aaa_warnings.append(
                {
                    "pair": "sketched_all_ports",
                    "error_type": type(exc).__name__,
                    "message": str(exc),
                }
            )

    pairs = _select_undersampling_pairs(net.s, max_pairs=max_pairs)
    for i, j in pairs:
        sij = net.s[:, i, j]
        mag_db = 20.0 * np.log10(np.maximum(np.abs(sij), 1e-15))
        if float(np.max(mag_db)) < -60.0:
            continue

        # Step 1: Nyquist phase-aliasing guard via wrapped conjugate product.
        d_w = 2.0 * np.pi * np.diff(freqs)
        prod = sij[1:] * np.conj(sij[:-1])
        d_phi_wrap = np.angle(prod)
        med_step_deg = float(np.median(np.abs(np.degrees(d_phi_wrap))))
        nyquist_step_deg = max(nyquist_step_deg, med_step_deg)

        # Step 2: High-breakdown median local group-delay peeling (immune to local notches).
        tau_hat = -float(np.median(d_phi_wrap / d_w))
        s_env = sij * np.exp(1j * 2.0 * np.pi * freqs * tau_hat)

        # Detrended residual phase jump on the slow-varying envelope, masking deep nulls.
        res_step_deg = np.abs(np.degrees(np.angle(s_env[1:] * np.conj(s_env[:-1]))))
        valid_step = (mag_db[:-1] >= phase_mag_floor_db) & (mag_db[1:] >= phase_mag_floor_db)
        deep_null_steps_masked += int(np.sum(~valid_step))
        if bool(np.any(valid_step)):
            masked_steps = np.where(valid_step, res_step_deg, -1.0)
            idx_p = int(np.argmax(masked_steps))
            if float(masked_steps[idx_p]) > worst_phase_jump:
                worst_phase_jump = float(masked_steps[idx_p])
                worst_phase_freq = float(0.5 * (freqs[idx_p] + freqs[idx_p + 1]))

        # Step 3: Noise-floored AAA barycentric rational inter-grid gap (capped for speed).
        if net.n_freqs >= 11:
            try:
                if f_norm.size > 251:
                    sub_aaa = np.linspace(0, f_norm.size - 1, 251, dtype=int)
                    f_aaa = f_norm[sub_aaa]
                    s_aaa = s_env[sub_aaa]
                else:
                    f_aaa = f_norm
                    s_aaa = s_env
                zj, fj, wj = aaa_fit(
                    f_aaa, s_aaa, tol=aaa_tol, max_order=min(24, f_aaa.size // 2)
                )
                if zj.size >= 3:
                    r_fine = aaa_eval(fine_grid, zj, fj, wj)
                    r_mag = np.abs(r_fine)
                    finite_r = np.isfinite(r_mag)
                    interior = (fine_grid >= 0.02) & (fine_grid <= 0.98)
                    interior_finite = interior & finite_r
                    if not bool(np.any(interior_finite)):
                        continue
                    peak_r_mag = float(np.max(r_mag[interior_finite]))
                    max_r_fine_mag = max(max_r_fine_mag, peak_r_mag)
                    if peak_r_mag > 1.2:
                        blow_idx = int(
                            np.argmax(np.where(interior_finite, r_mag, -1.0))
                        )
                        intergrid_blowup_pairs.append(
                            {
                                "pair": f"S{i + 1}{j + 1}",
                                "freq_hz": float(f_lo + fine_grid[blow_idx] * f_span),
                                "max_mag": round(peak_r_mag, 6),
                            }
                        )
                    # Do NOT silently clip |r_fine| > 1.2 — preserve inter-grid spikes honestly.
                    lin_re = np.interp(fine_grid, f_norm, s_env.real)
                    lin_im = np.interp(fine_grid, f_norm, s_env.imag)
                    raw_gap_arr = np.abs(r_fine - (lin_re + 1j * lin_im))
                    idx_g = int(np.argmax(np.where(interior_finite, raw_gap_arr, -1.0)))
                    gap_val = float(raw_gap_arr[idx_g])
                    if gap_val > worst_aaa_gap:
                        worst_aaa_gap = gap_val
                        worst_aaa_freq = float(f_lo + fine_grid[idx_g] * f_span)

                    # Step 4: Arrowhead-matrix pole FWHM ratio check.
                    poles = aaa_poles(zj, wj)
                    in_band_poles = [
                        p for p in poles if 0.01 < p.real < 0.99 and abs(p.imag) > 1e-9
                    ]
                    for p in in_band_poles:
                        fwhm_ratio = float(2.0 * abs(p.imag) / max(step_norm, 1e-12))
                        min_pole_fwhm_ratio = min(min_pole_fwhm_ratio, fwhm_ratio)
                        if gap_val > 0.05 and fwhm_ratio < 1.5:
                            hidden_resonances.append(
                                {
                                    "freq_hz": float(f_lo + p.real * f_span),
                                    "fwhm_ratio": fwhm_ratio,
                                    "intergrid_gap": gap_val,
                                }
                            )
            except Exception as exc:
                pair_label = f"S{i + 1}{j + 1}"
                aaa_warnings.append(
                    {
                        "pair": pair_label,
                        "error_type": type(exc).__name__,
                        "message": str(exc),
                    }
                )
                aaa_fallback_pairs.append(pair_label)

        # Fallback explicit sparse narrow notch detector (< 3 pts in 3 dB window).
        baseline = float(np.median(mag_db))
        for k in range(1, net.n_freqs - 1):
            if max(float(mag_db[k - 1]), float(mag_db[k + 1])) < phase_mag_floor_db:
                continue
            if mag_db[k] < mag_db[k - 1] and mag_db[k] < mag_db[k + 1]:
                depth_db = min(
                    float(mag_db[k - 1] - mag_db[k]), float(mag_db[k + 1] - mag_db[k])
                )
                if depth_db >= 6.0 and mag_db[k] < baseline - 4.0:
                    left = k
                    while left > 0 and mag_db[left - 1] <= mag_db[k] + 3.0:
                        left -= 1
                    right = k
                    while right < net.n_freqs - 1 and mag_db[right + 1] <= mag_db[k] + 3.0:
                        right += 1
                    pts_in_notch = right - left + 1
                    if pts_in_notch < notch_min_points:
                        sparse_notches.append(
                            {
                                "freq_hz": float(freqs[k]),
                                "depth_db": depth_db,
                                "points": float(pts_in_notch),
                            }
                        )

        d2 = np.abs(np.diff(mag_db, n=2))
        med_d2 = float(np.median(d2))
        mad_d2 = float(np.median(np.abs(d2 - med_d2)))
        z_scores = (d2 - med_d2) / max(1.4826 * mad_d2, 0.5)
        idx_c = int(np.argmax(z_scores))
        if float(z_scores[idx_c]) > worst_curv_z and float(d2[idx_c]) > 3.0:
            worst_curv_z = float(z_scores[idx_c])

    if nyquist_step_deg > 135.0:
        return CheckResult(
            rule_id="checks.undersampling",
            category="forensics",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.FAIL,
            measured=nyquist_step_deg,
            limit=135.0,
            margin=135.0 - nyquist_step_deg,
            units="deg",
            message=(
                f"NYQUIST_DELAY_UNDERSAMPLED: median step phase rotation "
                f"{nyquist_step_deg:.1f} deg > 135.0 deg."
            ),
            remediation_hint=(
                "Halve the frequency sweep step so median phase advance stays well below 135 deg."
            ),
            details={
                "reason_code": "NYQUIST_DELAY_UNDERSAMPLED",
                "pairs_checked": len(pairs),
                "aaa_warnings": aaa_warnings,
                "aaa_fallback_pairs": aaa_fallback_pairs,
            },
        )

    has_phase_warn = worst_phase_jump > max_phase_step_deg
    has_notch_warn = len(sparse_notches) > 0
    has_blowup = len(intergrid_blowup_pairs) > 0
    has_aaa_res = len(hidden_resonances) > 0 or (worst_aaa_gap > 0.15) or has_blowup
    margin_deg = max_phase_step_deg - worst_phase_jump

    if has_phase_warn or has_notch_warn or has_aaa_res:
        reasons: list[str] = []
        worst_freq = worst_phase_freq
        if has_aaa_res:
            if hidden_resonances:
                res0 = hidden_resonances[0]
                worst_freq = float(res0["freq_hz"])
                reasons.append(
                    f"UNDERSAMPLED_RESONANCE near {worst_freq/1e9:.4g} GHz "
                    f"(AAA gap={worst_aaa_gap:.3f}, FWHM ratio={res0['fwhm_ratio']:.2f})"
                )
            elif has_blowup:
                b0 = intergrid_blowup_pairs[0]
                worst_freq = float(b0["freq_hz"])
                reasons.append(
                    f"AAA intergrid magnitude spike |R|={float(b0['max_mag']):.3f} > 1.2 "
                    f"on {b0['pair']} near {worst_freq/1e9:.4g} GHz"
                )
            else:
                worst_freq = worst_aaa_freq
                reasons.append(
                    f"AAA intergrid gap={worst_aaa_gap:.3f} > 0.15 near {worst_freq/1e9:.4g} GHz"
                )
        if has_phase_warn:
            reasons.append(
                f"detrended phase jump {worst_phase_jump:.1f} deg > {max_phase_step_deg:.1f} deg"
            )
        if has_notch_warn:
            if not has_aaa_res:
                worst_freq = float(sparse_notches[0]["freq_hz"])
            reasons.append(
                f"{len(sparse_notches)} sparse notch(es) with < {notch_min_points} pts"
            )
        return CheckResult(
            rule_id="checks.undersampling",
            category="forensics",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.WARN,
            measured=worst_phase_jump,
            limit=max_phase_step_deg,
            margin=margin_deg,
            units="deg",
            worst_freq_hz=worst_freq,
            message=f"Possible undersampling detected: {'; '.join(reasons)}.",
            remediation_hint=(
                "Refine the frequency sweep around flagged frequencies "
                "(>= 5 points across each -3 dB notch width)."
            ),
            details={
                "reason_code": "UNDERSAMPLED_RESONANCE" if has_aaa_res else "SPARSE_SWEEP",
                "sparse_notches": sparse_notches,
                "hidden_resonances": hidden_resonances,
                "intergrid_blowup_pairs": intergrid_blowup_pairs,
                "max_r_fine_mag": round(max_r_fine_mag, 6),
                "aaa_intergrid_gap": worst_aaa_gap,
                "min_pole_fwhm_ratio": (
                    min_pole_fwhm_ratio if math.isfinite(min_pole_fwhm_ratio) else None
                ),
                "max_curvature_z": worst_curv_z,
                "median_raw_phase_step_deg": nyquist_step_deg,
                "pairs_checked": len(pairs),
                "sketched_aaa_ran": sketched_aaa_ran,
                "phase_mag_floor_db": phase_mag_floor_db,
                "deep_null_steps_masked": deep_null_steps_masked,
                "aaa_warnings": aaa_warnings,
                "aaa_fallback_pairs": aaa_fallback_pairs,
            },
        )

    return CheckResult(
        rule_id="checks.undersampling",
        category="forensics",
        tier=VerdictTier.CONDITIONAL_BOUND,
        status=CheckStatus.PASS,
        measured=worst_phase_jump,
        limit=max_phase_step_deg,
        margin=margin_deg,
        units="deg",
        worst_freq_hz=worst_phase_freq,
        message=(
            f"Sampling density adequate: max detrended phase jump = {worst_phase_jump:.1f} deg, "
            f"AAA intergrid gap = {worst_aaa_gap:.4f}."
        ),
        details={
            "aaa_intergrid_gap": worst_aaa_gap,
            "max_r_fine_mag": round(max_r_fine_mag, 6),
            "intergrid_blowup_pairs": [],
            "min_pole_fwhm_ratio": (
                min_pole_fwhm_ratio if math.isfinite(min_pole_fwhm_ratio) else None
            ),
            "max_curvature_z": worst_curv_z,
            "median_raw_phase_step_deg": nyquist_step_deg,
            "pairs_checked": len(pairs),
            "sketched_aaa_ran": sketched_aaa_ran,
            "phase_mag_floor_db": phase_mag_floor_db,
            "deep_null_steps_masked": deep_null_steps_masked,
            "aaa_warnings": aaa_warnings,
            "aaa_fallback_pairs": aaa_fallback_pairs,
        },
    )


class UndersamplingCheck:
    """Wrapper adapting check_undersampling to the CheckRule protocol."""

    rule_id = "checks.undersampling"

    def evaluate(
        self,
        spec: ContractSpec,
        nominal: NetworkData | None,
        *,
        secondary: NetworkData | None = None,
        corners: list[NetworkData] | None = None,
    ) -> list[CheckResult]:
        _ = (secondary, corners)
        if nominal is None or not spec.forensics.check_undersampling:
            return []
        nf = (
            db_to_linear_mag(parse_db(spec.forensics.vna_noise_floor))
            if spec.forensics.vna_noise_floor is not None
            else (3e-3 if spec.device.artifact_origin == "vna_measurement" else 1e-3)
        )
        return [
            check_undersampling(
                nominal,
                max_phase_step_deg=spec.forensics.max_phase_step_deg,
                noise_floor=nf,
            )
        ]
