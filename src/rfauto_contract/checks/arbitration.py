"""Three-step decoupled dual-solver arbitration: renorm -> delay/polarity align -> freq shift."""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.interpolate import CubicSpline

from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractSpec, NetworkData
from rfauto_contract.core.ports import infer_port_alignment
from rfauto_contract.core.renorm import renormalize_network
from rfauto_contract.core.units import parse_band_hz, parse_frequency_hz, parse_time_s

FSV_CONVENTION_ID = "rfauto_contract_6tier_0.1_0.2_0.4_0.8_1.6"


def _fsv_grade(gdm: float) -> str:
    """Qualitatively grade global GDM (rfauto_contract 6-tier: 0.1/0.2/0.4/0.8/1.6)."""
    if not math.isfinite(gdm):
        return "Very Poor"
    if gdm < 0.1:
        return "Excellent"
    if gdm < 0.2:
        return "Very Good"
    if gdm < 0.4:
        return "Good"
    if gdm < 0.8:
        return "Fair"
    if gdm < 1.6:
        return "Poor"
    return "Very Poor"


def compute_fsv_metrics(
    freq_hz: npt.NDArray[np.float64],
    d1: npt.NDArray[np.float64],
    d2: npt.NDArray[np.float64],
) -> dict[str, Any]:
    """Compute FSV (ADM, FDM, GDM, qualitative grade, and explicit convention tag).

    Splits each real curve into DC, low-frequency (Lo), and high-frequency (Hi)
    spectral bands using the 40% cumulative FFT energy breakpoint. Note that
    ``rfauto_contract_6tier_0.1_0.2_0.4_0.8_1.6`` thresholds differ from IEEE
    Std 1597.1-2008 (0.1/0.2/0.3/0.4/0.5/0.6); callers should inspect
    ``fsv_convention``.
    """
    f_arr = np.asarray(freq_hz, dtype=np.float64)
    a1 = np.asarray(d1, dtype=np.float64)
    a2 = np.asarray(d2, dtype=np.float64)
    n = int(a1.size)
    if n < 4 or a2.size != n or f_arr.size != n:
        return {
            "adm": None,
            "fdm": None,
            "gdm": None,
            "grade": "INSUFFICIENT_SAMPLES",
            "fsv_convention": FSV_CONVENTION_ID,
        }
    if not (np.all(np.isfinite(a1)) and np.all(np.isfinite(a2))):
        return {
            "adm": math.inf,
            "fdm": math.inf,
            "gdm": math.inf,
            "grade": "Very Poor",
            "fsv_convention": FSV_CONVENTION_ID,
        }

    # DC offset removal before spectral split (IEEE Std 1597.1 §4.2).
    dc1 = float(np.mean(a1))
    dc2 = float(np.mean(a2))
    x1 = a1 - dc1
    x2 = a2 - dc2
    spec1 = np.fft.rfft(x1)
    spec2 = np.fft.rfft(x2)
    energy = np.abs(spec1) ** 2 + np.abs(spec2) ** 2
    n_spec = int(energy.size)
    cum_e = np.cumsum(energy)
    total_e = float(cum_e[-1]) if n_spec > 0 else 0.0

    if total_e <= 1e-24:
        # Identical flat / constant curves -> pure DC difference normalized safely.
        dc_diff = abs(dc1 - dc2)
        scale = max(abs(dc1), abs(dc2), 1.0)
        adm = dc_diff / scale
        return {
            "adm": float(adm),
            "fdm": 0.0,
            "gdm": float(adm),
            "grade": _fsv_grade(adm),
            "fsv_convention": FSV_CONVENTION_ID,
        }

    bp_hits = np.flatnonzero(cum_e >= 0.40 * total_e)
    bp = int(bp_hits[0]) if bp_hits.size > 0 else max(1, n_spec // 3)
    bp = max(1, min(bp, max(1, n_spec - 1)))

    # Smooth low/high band split via complementary linear ramp over ±1 bin (avoids Gibbs jump).
    lo_mask = np.zeros(n_spec, dtype=np.float64)
    lo_mask[:bp] = 1.0
    if bp < n_spec:
        lo_mask[bp] = 0.5
    hi_mask = 1.0 - lo_mask

    lo1 = np.fft.irfft(spec1 * lo_mask, n=n)
    lo2 = np.fft.irfft(spec2 * lo_mask, n=n)
    hi1 = np.fft.irfft(spec1 * hi_mask, n=n)
    hi2 = np.fft.irfft(spec2 * hi_mask, n=n)

    # Amplitude Difference Measure (ADM) with 1 dB floor avoiding 0 dB ODM singularity.
    lo_env = float(np.mean(np.abs(lo1) + np.abs(lo2)))
    odm_num = abs(dc1 - dc2)
    odm_den = max(abs(dc1) + abs(dc2), lo_env, 1.0)
    adm_pts = np.abs(lo1 - lo2) / max(lo_env, 0.5)
    if odm_num > 1e-12:
        adm_pts = adm_pts + (odm_num / odm_den) * np.exp(-np.abs(lo1 - lo2))
    adm_tot = float(np.mean(adm_pts))

    # Feature Difference Measure (FDM): 1st deriv of Lo + 1st & 2nd deriv of Hi.
    # Floor denominators at 1e-2 to suppress numerical ripple noise on flat ~0 dB lines.
    if np.all(np.diff(f_arr) > 0.0):
        # Scale frequency to normalized [0, N-1] range so FDM scale matches IEEE 1597.1.
        f_span = float(f_arr[-1] - f_arr[0])
        x_coord = (f_arr - float(f_arr[0])) / max(f_span, 1e-30) * float(n - 1)
        d_lo1 = np.gradient(lo1, x_coord)
        d_lo2 = np.gradient(lo2, x_coord)
        d_hi1 = np.gradient(hi1, x_coord)
        d_hi2 = np.gradient(hi2, x_coord)
        d2_hi1 = np.gradient(d_hi1, x_coord)
        d2_hi2 = np.gradient(d_hi2, x_coord)
    else:
        d_lo1 = np.gradient(lo1)
        d_lo2 = np.gradient(lo2)
        d_hi1 = np.gradient(hi1)
        d_hi2 = np.gradient(hi2)
        d2_hi1 = np.gradient(d_hi1)
        d2_hi2 = np.gradient(d_hi2)

    # IEEE Std 1597.1-2008 Clause 5.2 exact FDM divisors: 2/N, 6/N, 7.2/N
    # and FDM(f) = 2 * (|FDM1| + |FDM2| + |FDM3|).
    # Floor at 5e-2 suppresses sub-0.01 dB ripple noise on near-flat ~0 dB lines
    # without affecting curves with real spectral variation.
    den1 = max((2.0 / float(n)) * float(np.sum(np.abs(d_lo1) + np.abs(d_lo2))), 5e-2)
    den2 = max((6.0 / float(n)) * float(np.sum(np.abs(d_hi1) + np.abs(d_hi2))), 5e-2)
    den3 = max((7.2 / float(n)) * float(np.sum(np.abs(d2_hi1) + np.abs(d2_hi2))), 5e-2)
    fdm1 = np.abs(d_lo1 - d_lo2) / den1
    fdm2 = np.abs(d_hi1 - d_hi2) / den2
    fdm3 = np.abs(d2_hi1 - d2_hi2) / den3
    fdm_pts = 2.0 * (np.abs(fdm1) + np.abs(fdm2) + np.abs(fdm3))
    fdm_tot = float(np.mean(fdm_pts))

    gdm_pts = np.sqrt(adm_pts**2 + fdm_pts**2)
    gdm_tot = float(np.mean(gdm_pts))
    return {
        "adm": round(adm_tot, 6),
        "fdm": round(fdm_tot, 6),
        "gdm": round(gdm_tot, 6),
        "grade": _fsv_grade(gdm_tot),
        "fsv_convention": FSV_CONVENTION_ID,
    }


def _resample_mag_phase(
    src_f: npt.NDArray[np.float64],
    src_s: npt.NDArray[np.complex128],
    grid: npt.NDArray[np.float64],
) -> npt.NDArray[np.complex128]:
    """Resample complex S-parameter via magnitude + unwrapped phase (anti-ringing)."""
    mag = np.abs(src_s)
    if float(np.min(mag)) > 1e-6 and src_f.size >= 4:
        phase_unw = np.unwrap(np.angle(src_s))
        mag_i = np.maximum(CubicSpline(src_f, mag)(grid), 0.0)
        ph_i = CubicSpline(src_f, phase_unw)(grid)
        return np.asarray(mag_i * np.exp(1j * ph_i), dtype=np.complex128)
    if src_f.size >= 4:
        return np.asarray(
            CubicSpline(src_f, src_s.real)(grid) + 1j * CubicSpline(src_f, src_s.imag)(grid),
            dtype=np.complex128,
        )
    return np.asarray(
        np.interp(grid, src_f, src_s.real) + 1j * np.interp(grid, src_f, src_s.imag),
        dtype=np.complex128,
    )


def _detect_port_polarity_fast(
    s_pri: npt.NDArray[np.complex128],
    s_sec: npt.NDArray[np.complex128],
) -> list[int]:
    """O(N^2) correlation graph polarity detection for large multi-port networks (N > 4)."""
    n = int(s_pri.shape[1])
    if n <= 1:
        return [1] * n
    # Pairwise signed energy correlation (diagonal entries are invariant to polarity).
    corr = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            val = float(
                np.real(
                    np.sum(s_pri[:, i, j] * np.conj(s_sec[:, i, j]))
                    + np.sum(s_pri[:, j, i] * np.conj(s_sec[:, j, i]))
                )
            )
            corr[i, j] = corr[j, i] = val

    pol = [1] * n
    assigned: set[int] = {0}
    while len(assigned) < n:
        best_node = -1
        best_abs = -1.0
        best_sign = 1
        for i in range(n):
            if i in assigned:
                continue
            score = sum(pol[j] * corr[i, j] for j in assigned)
            if abs(score) > best_abs:
                best_abs = abs(score)
                best_node = i
                best_sign = 1 if score >= 0.0 else -1
        if best_node < 0:
            break
        pol[best_node] = best_sign
        assigned.add(best_node)

    # Coordinate-ascent refinement passes (keeps port 0 anchored to +1).
    for _ in range(2):
        changed = False
        for i in range(1, n):
            score = sum(pol[j] * corr[i, j] for j in range(n) if j != i)
            new_sign = 1 if score >= 0.0 else -1
            if new_sign != pol[i]:
                pol[i] = new_sign
                changed = True
        if not changed:
            break
    return pol


def _build_symmetric_overlap_grid(
    f_pri: npt.NDArray[np.float64],
    f_sec: npt.NDArray[np.float64],
    f_lo: float,
    f_hi: float,
    rtol: float = 1e-9,
    atol: float = 1e-3,
) -> tuple[npt.NDArray[np.float64], int, int]:
    """Build a symmetric deduplicated union overlap grid on [f_lo, f_hi].

    Returns ``(grid, only_in_base_count, only_in_candidate_count)`` where
    ``grid(A, B)`` and ``grid(B, A)`` are bit-exact identical.
    """
    a = np.asarray(f_pri, dtype=np.float64)
    b = np.asarray(f_sec, dtype=np.float64)
    a_in = np.sort(a[(a >= f_lo) & (a <= f_hi)])
    b_in = np.sort(b[(b >= f_lo) & (b <= f_hi)])

    def _count_only_in(
        src: npt.NDArray[np.float64], ref: npt.NDArray[np.float64]
    ) -> int:
        if src.size == 0:
            return 0
        if ref.size == 0:
            return int(src.size)
        idx = np.searchsorted(ref, src, side="left")
        right_idx = np.minimum(idx, ref.size - 1)
        left_idx = np.maximum(idx - 1, 0)
        nearest = np.minimum(np.abs(src - ref[left_idx]), np.abs(ref[right_idx] - src))
        tol = np.maximum(rtol * np.abs(src), atol)
        return int(np.sum(nearest > tol))

    only_in_base = _count_only_in(a_in, b_in)
    only_in_cand = _count_only_in(b_in, a_in)

    combined = np.concatenate([a_in, b_in])
    if combined.size == 0:
        return np.array([f_lo, f_hi], dtype=np.float64), only_in_base, only_in_cand
    combined.sort()

    clusters: list[float] = []
    c_start = 0
    n_tot = int(combined.size)
    for i in range(1, n_tot):
        prev = float(combined[i - 1])
        cur = float(combined[i])
        tol = max(rtol * max(abs(prev), abs(cur)), atol)
        if abs(cur - prev) > tol:
            clusters.append(float(np.mean(combined[c_start:i])))
            c_start = i
    clusters.append(float(np.mean(combined[c_start:n_tot])))
    grid = np.asarray(clusters, dtype=np.float64)
    if grid.size < 2 and f_lo < f_hi:
        grid = np.array([f_lo, f_hi], dtype=np.float64)
    return grid, only_in_base, only_in_cand


def _select_center_freq_channel(
    s_pri: npt.NDArray[np.complex128],
    s_sec: npt.NDArray[np.complex128],
) -> tuple[int, int, str]:
    """Select the highest-energy shared off-diagonal channel (row, col, label)."""
    n = int(s_pri.shape[1])
    if n <= 1:
        return 0, 0, "S11"
    best_pair: tuple[int, int] | None = None
    best_energy = -1.0
    best_peak = 0.0
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            peak = float(
                np.max(np.maximum(np.abs(s_pri[:, i, j]), np.abs(s_sec[:, i, j])))
            )
            if peak < 1e-4:
                continue
            energy = float(
                np.mean(np.abs(s_pri[:, i, j]) ** 2 + np.abs(s_sec[:, i, j]) ** 2)
            )
            if energy > best_energy * (1.0 + 1e-12) + 1e-15 or (
                abs(energy - best_energy) <= max(1e-12 * best_energy, 1e-15)
                and (i, j) == (1, 0)
            ):
                best_energy = energy
                best_peak = peak
                best_pair = (i, j)
    if best_pair is not None and best_peak >= 1e-4:
        ri, cj = best_pair
        return ri, cj, f"S{ri + 1}{cj + 1}"
    return 0, 0, "S11"


def _center_freq_hz(
    freqs: npt.NDArray[np.float64],
    s: npt.NDArray[np.complex128],
    channel: tuple[int, int] | None = None,
) -> float | None:
    """Estimate passband/resonance center frequency from chosen channel (default S21/S11)."""
    if channel is not None:
        row, col = channel
        mag = np.abs(s[:, row, col])
        if row == col:
            return float(freqs[int(np.argmin(mag))])
        if float(np.max(mag)) < 1e-4:
            return None
        return float(freqs[int(np.argmax(mag))])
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
    sym_denom = max(float(np.linalg.norm(s_pri)), float(np.linalg.norm(s_sec)), 1e-9)
    raw_rms = float(np.linalg.norm(s_pri - s_sec) / sym_denom)
    if max_delay_s <= 0.0 and not allow_polarity_flip:
        return s_sec, [0.0] * n, [1] * n, raw_rms

    # Step 1: Fit per-port delays from reflections (polarity-invariant).
    w = 2.0 * np.pi * grid_hz
    delays_base = [0.0] * n
    if max_delay_s > 0.0:
        for p in range(n):
            r1 = s_pri[:, p, p]
            r2 = s_sec[:, p, p]
            valid = (np.abs(r1) > 0.05) & (np.abs(r2) > 0.05)
            if int(np.sum(valid)) >= 3:
                ratio = r2[valid] * np.conj(r1[valid])
                unw = np.unwrap(np.angle(ratio))
                slope = float(np.median(np.diff(unw) / np.maximum(np.diff(w[valid]), 1e-9)))
                delays_base[p] = float(np.clip(0.5 * slope, -max_delay_s, max_delay_s))

    # For N <= 4 use exact brute-force polarity enumeration; for N > 4 use O(N^2) graph.
    if allow_polarity_flip and n <= 4:
        pol_candidates = [
            list(c) for c in itertools.product((1, -1), repeat=n) if c[0] == 1
        ]
    elif allow_polarity_flip and n > 4:
        tau_b = np.array(delays_base, dtype=np.float64)
        ph_b = np.exp(
            -1j * w[:, np.newaxis, np.newaxis] * (
                tau_b[np.newaxis, :, np.newaxis] + tau_b[np.newaxis, np.newaxis, :]
            )
        )
        pol_candidates = [[1] * n, _detect_port_polarity_fast(s_pri, s_sec * ph_b)]
    else:
        pol_candidates = [[1] * n]

    best_rms = raw_rms
    best_s = s_sec
    best_delays = [0.0] * n
    best_pol = [1] * n

    for pol in pol_candidates:
        pol_arr = np.array(pol, dtype=np.float64)
        pol_mat = np.outer(pol_arr, pol_arr)
        s_pol = s_sec * pol_mat[np.newaxis, :, :]
        delays = list(delays_base)
        tau_arr = np.array(delays, dtype=np.float64)
        phase_mat = np.exp(
            -1j * w[:, np.newaxis, np.newaxis] * (
                tau_arr[np.newaxis, :, np.newaxis] + tau_arr[np.newaxis, np.newaxis, :]
            )
        )
        s_aligned = s_pol * phase_mat
        rms = float(np.linalg.norm(s_pri - s_aligned) / sym_denom)
        if rms < best_rms:
            best_rms = rms
            best_s = s_aligned
            best_delays = delays
            best_pol = pol

    return best_s, best_delays, best_pol, best_rms


def compute_phase_closure_diff(
    base_net: NetworkData,
    cand_net: NetworkData,
    *,
    min_trans_mag: float = 1e-3,
    max_quads: int = 8,
) -> dict[str, Any]:
    """Reference-plane- and polarity-invariant 4-port closure phase comparison (Gold-6).

    Computes Phi = arg(S31 * S42 * conj(S32) * conj(S41)) on valid 4-port quads. Under
    any diagonal unitary port phase/delay/polarity transform S' = D S D, Phi is exact-
    invariant. Abstains honestly (OUT_OF_SCOPE) when n_ports < 4 or magnitudes fall
    below ``min_trans_mag``.
    """
    if base_net.n_ports < 4 or cand_net.n_ports < 4 or base_net.n_ports != cand_net.n_ports:
        return {
            "status": "OUT_OF_SCOPE",
            "reason": (
                f"requires matching networks with >= 4 ports "
                f"(got {base_net.n_ports}, {cand_net.n_ports})"
            ),
            "min_trans_mag": float(min_trans_mag),
            "quads": [],
            "max_abs_diff_deg": None,
        }
    if not (
        base_net.is_finite
        and cand_net.is_finite
        and base_net.is_freq_strictly_ascending
        and cand_net.is_freq_strictly_ascending
    ):
        return {
            "status": "OUT_OF_SCOPE",
            "reason": "requires finite, strictly ascending frequencies",
            "min_trans_mag": float(min_trans_mag),
            "quads": [],
            "max_abs_diff_deg": None,
        }

    b_ren = renormalize_network(base_net, z_ref=50.0)
    c_ren = renormalize_network(cand_net, z_ref=50.0)
    f_lo = max(float(b_ren.freq_hz[0]), float(c_ren.freq_hz[0]))
    f_hi = min(float(b_ren.freq_hz[-1]), float(c_ren.freq_hz[-1]))
    if f_lo >= f_hi:
        return {
            "status": "OUT_OF_SCOPE",
            "reason": "no overlapping frequency band",
            "min_trans_mag": float(min_trans_mag),
            "quads": [],
            "max_abs_diff_deg": None,
        }
    grid, _, _ = _build_symmetric_overlap_grid(b_ren.freq_hz, c_ren.freq_hz, f_lo, f_hi)
    n = b_ren.n_ports
    sb = np.empty((grid.size, n, n), dtype=np.complex128)
    sc = np.empty((grid.size, n, n), dtype=np.complex128)
    for i in range(n):
        for j in range(n):
            sb[:, i, j] = _resample_mag_phase(b_ren.freq_hz, b_ren.s[:, i, j], grid)
            sc[:, i, j] = _resample_mag_phase(c_ren.freq_hz, c_ren.s[:, i, j], grid)

    quad_results: list[dict[str, Any]] = []
    worst_abs_deg: float | None = None
    for idx_q, (q0, q1, q2, q3) in enumerate(itertools.combinations(range(n), 4)):
        if idx_q >= max_quads:
            break
        # Test all 3 distinct 2-vs-2 quad pairings (covers IEEE coupler numbering too).
        pairings = (
            ((q0, q1), (q2, q3)),
            ((q0, q3), (q1, q2)),
            ((q0, q2), (q1, q3)),
        )
        for (a1, a2), (b1, b2) in pairings:
            b_31, b_42 = sb[:, b1, a1], sb[:, b2, a2]
            b_32, b_41 = sb[:, b1, a2], sb[:, b2, a1]
            c_31, c_42 = sc[:, b1, a1], sc[:, b2, a2]
            c_32, c_41 = sc[:, b1, a2], sc[:, b2, a1]
            valid = (
                (np.abs(b_31) >= min_trans_mag)
                & (np.abs(b_42) >= min_trans_mag)
                & (np.abs(b_32) >= min_trans_mag)
                & (np.abs(b_41) >= min_trans_mag)
                & (np.abs(c_31) >= min_trans_mag)
                & (np.abs(c_42) >= min_trans_mag)
                & (np.abs(c_32) >= min_trans_mag)
                & (np.abs(c_41) >= min_trans_mag)
            )
            if not bool(np.any(valid)):
                continue
            zb = b_31[valid] * b_42[valid] * np.conj(b_32[valid]) * np.conj(b_41[valid])
            zc = c_31[valid] * c_42[valid] * np.conj(c_32[valid]) * np.conj(c_41[valid])
            diff_deg = np.degrees(np.angle(zc * np.conj(zb)))
            max_d = float(np.max(np.abs(diff_deg)))
            rms_d = float(np.sqrt(np.mean(diff_deg * diff_deg)))
            w_idx = int(np.argmax(np.abs(diff_deg)))
            f_valid = grid[valid]
            quad_results.append(
                {
                    "ports": [q0 + 1, q1 + 1, q2 + 1, q3 + 1],
                    "pairing": [[a1 + 1, a2 + 1], [b1 + 1, b2 + 1]],
                    "valid_points": int(np.sum(valid)),
                    "max_abs_diff_deg": round(max_d, 6),
                    "rms_diff_deg": round(rms_d, 6),
                    "worst_freq_hz": float(f_valid[w_idx]),
                }
            )
            if worst_abs_deg is None or max_d > worst_abs_deg:
                worst_abs_deg = max_d

    if not quad_results:
        return {
            "status": "OUT_OF_SCOPE",
            "reason": (
                f"all 4-port transmission magnitudes fell below min_trans_mag={min_trans_mag}"
            ),
            "min_trans_mag": float(min_trans_mag),
            "quads": [],
            "max_abs_diff_deg": None,
        }
    return {
        "status": "OK",
        "min_trans_mag": float(min_trans_mag),
        "quads": quad_results,
        "max_abs_diff_deg": round(float(worst_abs_deg or 0.0), 6),
    }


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
    mag_floor_db: float | None = None,
) -> CheckResult:
    """Compare primary & secondary solvers with renorm, port delay/polarity check, & freq shift."""

    def _require_finite(
        val: float,
        name: str,
        *,
        min_val: float | None = None,
        max_val: float | None = None,
    ) -> float:
        if isinstance(val, bool) or not math.isfinite(float(val)):
            raise ValueError(f"{name} must be a finite number, got {val!r}.")
        fval = float(val)
        if min_val is not None and fval < min_val:
            raise ValueError(f"{name} must be >= {min_val:g}, got {val!r}.")
        if max_val is not None and fval > max_val:
            raise ValueError(f"{name} must be <= {max_val:g}, got {val!r}.")
        return fval

    max_mag_diff_db = _require_finite(max_mag_diff_db, "max_mag_diff_db", min_val=0.0)
    max_complex_rel_err = _require_finite(max_complex_rel_err, "max_complex_rel_err", min_val=0.0)
    max_port_delay_s = _require_finite(max_port_delay_s, "max_port_delay_s", min_val=0.0)
    noise_floor_db = _require_finite(noise_floor_db, "noise_floor_db")
    if noise_floor_db >= 0.0:
        raise ValueError(
            f"noise_floor_db must be finite and < 0 dB, got {noise_floor_db!r}."
        )
    if max_center_freq_shift_hz is not None:
        max_center_freq_shift_hz = _require_finite(
            max_center_freq_shift_hz, "max_center_freq_shift_hz", min_val=0.0
        )
    if max_center_freq_shift_pct is not None:
        max_center_freq_shift_pct = _require_finite(
            max_center_freq_shift_pct, "max_center_freq_shift_pct", min_val=0.0
        )
    if mag_floor_db is not None:
        mag_floor_db = _require_finite(mag_floor_db, "mag_floor_db", max_val=0.0)
    diag_floor_db = -25.0 if mag_floor_db is None else mag_floor_db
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
        reason_code = (
            "NON_FINITE_INPUT"
            if not (primary.is_finite and secondary.is_finite)
            else "NON_ASCENDING_FREQUENCIES"
        )
        return CheckResult(
            rule_id="checks.arbitration",
            category="arbitration",
            tier=VerdictTier.SPEC_ASSERTION,
            status=CheckStatus.OUT_OF_SCOPE,
            message="Abstained: both solvers must have finite, strictly ascending frequencies.",
            details={"reason_code": reason_code},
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

    grid, only_in_base_count, only_in_candidate_count = _build_symmetric_overlap_grid(
        pri_ren.freq_hz, sec_ren.freq_hz, f_lo, f_hi
    )

    n = pri_ren.n_ports
    s_pri = np.zeros((grid.size, n, n), dtype=np.complex128)
    s_sec = np.zeros((grid.size, n, n), dtype=np.complex128)
    for i in range(n):
        for j in range(n):
            s_pri[:, i, j] = _resample_mag_phase(pri_ren.freq_hz, pri_ren.s[:, i, j], grid)
            s_sec[:, i, j] = _resample_mag_phase(sec_ren.freq_hz, sec_ren.s[:, i, j], grid)

    raw_rms = float(
        np.linalg.norm(s_pri - s_sec)
        / max(float(np.linalg.norm(s_pri)), float(np.linalg.norm(s_sec)), 1e-9)
    )

    # Step 2: Detect port reference-plane offset or 180-deg polarity flip.
    s_aligned, port_delays_s, port_pol, aligned_rms = _calibrate_port_offsets_and_polarity(
        grid,
        s_pri,
        s_sec,
        max_delay_s=max_port_delay_s,
        allow_polarity_flip=allow_polarity_flip_detect,
    )

    # IEEE Std 1597.1 FSV metrics computed on noise-floor-clamped active dB magnitudes.
    fsv_list: list[dict[str, Any]] = []
    for i in range(n):
        for j in range(n):
            raw_m1_db = 20.0 * np.log10(np.maximum(np.abs(s_pri[:, i, j]), 1e-15))
            raw_m2_db = 20.0 * np.log10(np.maximum(np.abs(s_sec[:, i, j]), 1e-15))
            if float(np.max(np.maximum(raw_m1_db, raw_m2_db))) > noise_floor_db:
                m1_db = np.maximum(raw_m1_db, noise_floor_db)
                m2_db = np.maximum(raw_m2_db, noise_floor_db)
                fsv_list.append(compute_fsv_metrics(grid, m1_db, m2_db))
    valid_fsv = [f for f in fsv_list if f.get("gdm") is not None]
    if valid_fsv:
        fsv_adm = float(np.mean([float(f["adm"]) for f in valid_fsv]))
        fsv_fdm = float(np.mean([float(f["fdm"]) for f in valid_fsv]))
        fsv_gdm = float(np.mean([float(f["gdm"]) for f in valid_fsv]))
        fsv_summary: dict[str, Any] = {
            "adm": round(fsv_adm, 6),
            "fdm": round(fsv_fdm, 6),
            "gdm": round(fsv_gdm, 6),
            "grade": _fsv_grade(fsv_gdm),
            "fsv_convention": FSV_CONVENTION_ID,
        }
    elif fsv_list:
        fsv_summary = {
            "adm": None,
            "fdm": None,
            "gdm": None,
            "grade": "INSUFFICIENT_SAMPLES",
            "fsv_convention": FSV_CONVENTION_ID,
        }
    else:
        fsv_summary = {
            "adm": 0.0,
            "fdm": 0.0,
            "gdm": 0.0,
            "grade": _fsv_grade(0.0),
            "fsv_convention": FSV_CONVENTION_ID,
        }

    err_norm = np.linalg.norm(s_pri - s_sec, axis=(1, 2))
    norm_pri = np.linalg.norm(s_pri, axis=(1, 2))
    norm_sec = np.linalg.norm(s_sec, axis=(1, 2))
    ref_norm = np.maximum(np.maximum(norm_pri, norm_sec), 1e-9)
    rel_err = err_norm / ref_norm
    worst_rel_idx = int(np.argmax(rel_err))
    max_rel = float(rel_err[worst_rel_idx])
    worst_rel_freq = float(grid[worst_rel_idx])

    offset_or_flip_detected = (
        (max_rel > max_complex_rel_err or raw_rms > max_complex_rel_err)
        and aligned_rms < 0.20 * raw_rms
        and (any(abs(d) > 0.05e-12 for d in port_delays_s) or any(p < 0 for p in port_pol))
    )

    # Detect port-name permutation between primary and secondary without mutating data.
    align_order = infer_port_alignment(primary, secondary)
    port_perm_suspected = bool(
        align_order is not None and align_order != list(range(1, primary.n_ports + 1))
    )
    perm_warning = (
        f"PORT_PERMUTATION_SUSPECTED: port_names match under permutation "
        f"--port-map {','.join(str(p) for p in align_order)}."
        if port_perm_suspected and align_order is not None
        else ""
    )

    raw_mag1_db = 20.0 * np.log10(np.maximum(np.abs(s_pri), 1e-15))
    raw_mag2_db = 20.0 * np.log10(np.maximum(np.abs(s_sec), 1e-15))
    active = (raw_mag1_db > noise_floor_db) | (raw_mag2_db > noise_floor_db)
    mag1_db = np.maximum(raw_mag1_db, noise_floor_db)
    mag2_db = np.maximum(raw_mag2_db, noise_floor_db)
    diff_db = np.where(active, np.abs(mag1_db - mag2_db), 0.0)
    above_floor = active & (np.maximum(raw_mag1_db, raw_mag2_db) >= diag_floor_db)
    max_mag_diff_db_above_floor: float | None = (
        float(np.max(diff_db[above_floor])) if np.any(above_floor) else None
    )
    deep_notch_pairs: list[str] = []
    if np.any(active):
        for i in range(n):
            for j in range(n):
                exc_ij = active[:, i, j] & (diff_db[:, i, j] > max_mag_diff_db)
                if np.any(exc_ij) and not np.any(exc_ij & above_floor[:, i, j]):
                    deep_notch_pairs.append(f"S{i + 1}{j + 1}")
    per_pair_max_mag_diff_db: dict[str, float] = {}
    worst_mag_diff_pair: str | None = None
    if np.any(active):
        mean_mag_diff_db = float(np.mean(diff_db[active]))
        per_freq_db = np.max(diff_db, axis=(1, 2))
        worst_db_idx = int(np.argmax(per_freq_db))
        max_db = float(per_freq_db[worst_db_idx])
        worst_db_freq = float(grid[worst_db_idx])
        worst_pair_val = -1.0
        for i in range(n):
            for j in range(n):
                lbl = f"S{i + 1}{j + 1}"
                p_act = active[:, i, j]
                p_max = float(np.max(diff_db[:, i, j][p_act])) if np.any(p_act) else 0.0
                per_pair_max_mag_diff_db[lbl] = p_max
                if np.any(p_act) and p_max > worst_pair_val:
                    worst_pair_val = p_max
                    worst_mag_diff_pair = lbl
    else:
        mean_mag_diff_db = 0.0
        max_db = 0.0
        worst_db_freq = float(grid[0])
        for i in range(n):
            for j in range(n):
                per_pair_max_mag_diff_db[f"S{i + 1}{j + 1}"] = 0.0
    max_complex_abs_diff = float(np.max(np.abs(s_pri - s_sec)))
    db_exceeded = bool(np.any(active & (diff_db > max_mag_diff_db)))
    above_floor_exceeded = bool(np.any(above_floor & (diff_db > max_mag_diff_db)))
    deep_notch_only_db_divergence = bool(
        max_rel <= max_complex_rel_err and db_exceeded and not above_floor_exceeded
    )

    # Step 3: Decoupled center-frequency shift (absolute Hz and symmetric percentage).
    cf_row, cf_col, cf_channel = _select_center_freq_channel(s_pri, s_sec)
    f0_pri = _center_freq_hz(grid, s_pri, channel=(cf_row, cf_col))
    f0_sec = _center_freq_hz(grid, s_sec, channel=(cf_row, cf_col))
    freq_shift_hz = abs(f0_pri - f0_sec) if (f0_pri is not None and f0_sec is not None) else 0.0
    freq_shift_pct = (
        100.0 * freq_shift_hz / max(0.5 * (f0_pri + f0_sec), 1.0)
        if (f0_pri is not None and f0_sec is not None and (f0_pri + f0_sec) > 0.0)
        else 0.0
    )

    failures: list[str] = []
    if mag_floor_db is None:
        eval_db: float | None = max_db
        if max_db > max_mag_diff_db:
            failures.append(
                f"max |ΔS| = {max_db:.2f} dB > {max_mag_diff_db:.2f} dB "
                f"at {worst_db_freq/1e9:.4g} GHz"
            )
    else:
        eval_db = max_mag_diff_db_above_floor
        if eval_db is not None and eval_db > max_mag_diff_db:
            failures.append(
                f"max |ΔS| (above {diag_floor_db:g} dB floor) = {eval_db:.2f} dB > "
                f"{max_mag_diff_db:.2f} dB"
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

    if port_perm_suspected:
        diag_code = "PORT_PERMUTATION_SUSPECTED"
    elif offset_or_flip_detected:
        diag_code = "PORT_REFERENCE_OFFSET_OR_FLIP"
    else:
        diag_code = "ALIGNED" if not failures else "SOLVER_DIVERGENCE"
    margin_db = (max_mag_diff_db - eval_db) if eval_db is not None else None
    passed = len(failures) == 0

    hint = None
    suggested_deembed_delay_ps: float | None = None
    deembed_guidance = ""
    if port_perm_suspected and align_order is not None:
        hint = (
            f"{perm_warning} Re-run diff with --port-map "
            f"{','.join(str(p) for p in align_order)} or --auto-align-ports."
        )
    elif offset_or_flip_detected:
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
        measured=(
            eval_db
            if (eval_db is not None and math.isfinite(eval_db))
            else None
        ),
        limit=max_mag_diff_db,
        margin=margin_db,
        units="dB",
        worst_freq_hz=worst_db_freq if max_db >= 0.0 else worst_rel_freq,
        message=(
            (
                f"Dual-solver arbitration passed: max |ΔS|={max_db:.2f} dB, "
                f"complex rel err={max_rel:.3f}, Δf0={freq_shift_hz/1e6:.1f} MHz "
                f"({freq_shift_pct:.2f}%)."
                + (f" [{perm_warning}]" if port_perm_suspected else "")
            )
            if passed
            else f"Dual-solver disagreement [{diag_code}]: {'; '.join(failures)}."
        ),
        remediation_hint=hint,
        details={
            "diagnostic_code": diag_code,
            "max_mag_diff_db": max_db,
            "mag_floor_db": diag_floor_db,
            "mag_floor_db_applied": mag_floor_db is not None,
            "max_mag_diff_db_above_floor": max_mag_diff_db_above_floor,
            "deep_notch_only_db_divergence": deep_notch_only_db_divergence,
            "deep_notch_pairs": deep_notch_pairs,
            "mean_mag_diff_db": mean_mag_diff_db,
            "worst_mag_diff_pair": worst_mag_diff_pair,
            "per_pair_max_mag_diff_db": per_pair_max_mag_diff_db,
            "max_complex_abs_diff": max_complex_abs_diff,
            "max_complex_rel_err": max_rel,
            "raw_complex_rms": raw_rms,
            "aligned_complex_rms": aligned_rms,
            "overlap_grid_points": int(grid.size),
            "only_in_base_count": int(only_in_base_count),
            "only_in_candidate_count": int(only_in_candidate_count),
            "center_freq_metric_channel": cf_channel,
            "port_delays_ps": [d * 1e12 for d in port_delays_s],
            "port_polarity": port_pol,
            "suggested_deembed_delay_ps": suggested_deembed_delay_ps,
            "deembed_guidance": deembed_guidance,
            "center_freq_shift_hz": freq_shift_hz,
            "center_freq_shift_pct": freq_shift_pct,
            "z0_mismatch": z0_mismatch,
            "port_permutation_suspected": port_perm_suspected,
            "suggested_port_map": align_order if port_perm_suspected else None,
            "port_permutation_warning": perm_warning,
            "fsv": fsv_summary,
            **(
                {"phase_closure": compute_phase_closure_diff(pri_ren, sec_ren)}
                if n >= 4
                else {}
            ),
        },
    )


def arbitrate_consensus(
    networks: Mapping[str, NetworkData],
    *,
    outlier_gdm_threshold: float = 0.4,
    band_hz: tuple[float, float] | None = None,
    max_mag_diff_db: float = 1.0,
    max_complex_rel_err: float = 0.15,
    max_port_delay_s: float = 10e-12,
    allow_polarity_flip_detect: bool = True,
) -> dict[str, Any]:
    """K >= 3 multi-solver consensus arbitration via pairwise IEEE Std 1597.1 FSV GDM."""
    names = list(networks.keys())
    k = len(names)
    if k < 3:
        raise ValueError(f"Consensus arbitration requires at least 3 solvers, got {k}.")

    gdm_matrix = np.zeros((k, k), dtype=np.float64)
    pairwise: list[dict[str, Any]] = []
    for i in range(k):
        for j in range(i + 1, k):
            res = arbitrate_solvers(
                networks[names[i]],
                networks[names[j]],
                band_hz=band_hz,
                max_mag_diff_db=max_mag_diff_db,
                max_complex_rel_err=max_complex_rel_err,
                max_port_delay_s=max_port_delay_s,
                allow_polarity_flip_detect=allow_polarity_flip_detect,
            )
            fsv = res.details.get("fsv") or {}
            raw_gdm = fsv.get("gdm")
            gdm = float(raw_gdm) if raw_gdm is not None else math.inf
            gdm_matrix[i, j] = gdm_matrix[j, i] = gdm
            pairwise.append(
                {
                    "pair": [names[i], names[j]],
                    "status": res.status.value,
                    "diagnostic_code": res.details.get("diagnostic_code"),
                    "gdm": round(gdm, 6) if math.isfinite(gdm) else None,
                    "grade": fsv.get("grade", "Very Poor"),
                }
            )

    row_sums = [
        float(np.sum([gdm_matrix[i, j] for j in range(k) if j != i])) for i in range(k)
    ]
    medoid_idx = int(np.argmin(row_sums))
    medoid_name = names[medoid_idx]

    median_gdm: dict[str, float] = {}
    outliers: list[str] = []
    for i, name in enumerate(names):
        others = [gdm_matrix[i, j] for j in range(k) if j != i]
        med_val = float(np.median(others))
        median_gdm[name] = round(med_val, 6) if math.isfinite(med_val) else 999.0
        if med_val > outlier_gdm_threshold:
            outliers.append(name)

    return {
        "names": names,
        "medoid": medoid_name,
        "gdm_matrix": [
            [round(float(v), 6) if math.isfinite(v) else None for v in row]
            for row in gdm_matrix
        ],
        "median_gdm_by_solver": median_gdm,
        "outliers": outliers,
        "outlier_gdm_threshold": float(outlier_gdm_threshold),
        "consensus_grade": _fsv_grade(median_gdm[medoid_name]),
        "pairwise_verdicts": pairwise,
    }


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
