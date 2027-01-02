"""Read-only RF filter forensics: poles/zeros, unloaded Q_u, and Cameron N+2 synthesis.

STRICT GRAVEYARD T-10 RULE:
- Zero blind/global detuned Gauss-Newton optimization from garbage initial points.
- Zero mutation or silent passivity enforcement of source Touchstone files.
- If passband return loss < 8 dB, matrix conversion is ill-conditioned, or direct
  analytic rational synthesis (+ optional bounded monotone local polish over real-symmetric
  transversal parameters) fails residual/conditioning gates, Cameron N+2 coupling matrix
  extraction MUST abstain honestly with CheckStatus.OUT_OF_SCOPE.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.optimize import least_squares

from rfauto_contract.checks.aaa import aaa_eval, aaa_fit, aaa_poles
from rfauto_contract.checks.aaa import aaa_zeros as _aaa_zeros
from rfauto_contract.checks.forensics import check_passivity, check_reciprocity
from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, NetworkData
from rfauto_contract.core.renorm import renormalize_network

# Approximate sum(g_k) for Chebyshev 0.1 dB ripple lowpass prototype (Pozar Table 8.5 / Cohn 1959).
_CHEBY_01DB_SUM_G: dict[int, float] = {
    1: 0.3052,
    2: 1.4487,
    3: 3.2104,
    4: 4.5396,
    5: 6.1355,
    6: 7.4981,
    7: 9.0764,
    8: 10.4530,
    9: 12.0205,
    10: 13.4059,
    11: 14.9660,
    12: 16.3570,
}


def _detect_passband(
    freqs: npt.NDArray[np.float64],
    s21: npt.NDArray[np.complex128],
    s11: npt.NDArray[np.complex128] | None = None,
    *,
    f0_hz: float | None = None,
    bw_hz: float | None = None,
    passband_rl_gate_db: float = 8.0,
) -> tuple[float, float, float, float, npt.NDArray[np.bool_], str, float]:
    """Return (f0, bw, f_lo, f_hi, pb_mask, mode, bw_3db_hz).

    In auto mode, scans contiguously left/right from peak S21 along the -3 dB main lobe
    (avoiding bridging harmonic passbands). Inside that lobe, trims to the outer span
    where RL >= passband_rl_gate_db when >= 2 matched points exist ("auto_rl_window"),
    preserving any mid-band RL < gate hump so the T-10 gate still abstains honestly.
    """
    if (f0_hz is None) != (bw_hz is None):
        raise ValueError("Specify both f0_hz and bw_hz, or omit both.")
    if bw_hz is not None and (not math.isfinite(bw_hz) or bw_hz <= 0.0):
        raise ValueError(f"bw_hz must be finite and > 0, got {bw_hz!r}.")
    if f0_hz is not None and (not math.isfinite(f0_hz) or f0_hz <= 0.0):
        raise ValueError(f"f0_hz must be finite and > 0, got {f0_hz!r}.")

    s21_db = 20.0 * np.log10(np.maximum(np.abs(s21), 1e-15))
    peak_idx = int(np.argmax(s21_db))
    thresh = float(s21_db[peak_idx]) - 3.0
    lo_idx = peak_idx
    while lo_idx > 0 and float(s21_db[lo_idx - 1]) >= thresh:
        lo_idx -= 1
    hi_idx = peak_idx
    while hi_idx + 1 < freqs.size and float(s21_db[hi_idx + 1]) >= thresh:
        hi_idx += 1
    if hi_idx > lo_idx:
        f3_lo = float(freqs[lo_idx])
        f3_hi = float(freqs[hi_idx])
    else:
        f3_lo = float(freqs[0])
        f3_hi = float(freqs[-1])
    bw_3db_hz = max(f3_hi - f3_lo, 1.0)

    if f0_hz is not None and bw_hz is not None:
        f_lo = f0_hz - 0.5 * bw_hz
        f_hi = f0_hz + 0.5 * bw_hz
        mask = (freqs >= f_lo) & (freqs <= f_hi)
        return (
            float(f0_hz),
            float(bw_hz),
            float(f_lo),
            float(f_hi),
            mask,
            "explicit",
            float(bw_3db_hz),
        )

    mode = "auto_3db_fallback"
    f_lo, f_hi = f3_lo, f3_hi
    if s11 is not None and hi_idx > lo_idx:
        lobe_freqs = freqs[lo_idx : hi_idx + 1]
        lobe_s11_db = 20.0 * np.log10(np.maximum(np.abs(s11[lo_idx : hi_idx + 1]), 1e-15))
        rl_db = -lobe_s11_db
        matched = np.where(rl_db >= passband_rl_gate_db)[0]
        if matched.size >= 2 and float(lobe_freqs[matched[-1]]) > float(lobe_freqs[matched[0]]):
            f_lo = float(lobe_freqs[matched[0]])
            f_hi = float(lobe_freqs[matched[-1]])
            mode = "auto_rl_window"

    bw_est = max(f_hi - f_lo, 1.0)
    f0_est = math.sqrt(max(f_lo * f_hi, 1.0)) if f_lo > 0.0 else 0.5 * (f_lo + f_hi)
    mask = (freqs >= f_lo) & (freqs <= f_hi)
    return float(f0_est), float(bw_est), f_lo, f_hi, mask, mode, float(bw_3db_hz)


def _reconstruct_s_from_cameron(
    omega: npt.NDArray[np.float64],
    m_mat: npt.NDArray[np.float64],
    *,
    immittance_kind: str,
    delta_loss: float = 0.0,
) -> npt.NDArray[np.complex128]:
    """Reconstruct 2-port S(Omega) directly from a real-symmetric (N+2)x(N+2) Cameron M.

    Uses the exact transversal Schur complement:
        M_eq(Omega) = j * M_pp + M_pr @ (delta*I + j*(Omega*I + M_rr))^{-1} @ M_rp
    followed by S = (I - M_eq)(I + M_eq)^{-1} for ``Y`` or S = (M_eq - I)(M_eq + I)^{-1}
    for dual ``Z``.
    """
    n_tot = m_mat.shape[0]
    n_ord = n_tot - 2
    eye2 = np.eye(2, dtype=np.complex128)
    port_idx = [0, n_tot - 1]
    res_idx = list(range(1, n_tot - 1))
    m_pp = m_mat[np.ix_(port_idx, port_idx)]
    m_pr = m_mat[np.ix_(port_idx, res_idx)]
    m_rp = m_mat[np.ix_(res_idx, port_idx)]
    m_rr = m_mat[np.ix_(res_idx, res_idx)]
    eye_r = np.eye(n_ord, dtype=np.complex128)
    s_out = np.empty((omega.size, 2, 2), dtype=np.complex128)
    for k, w in enumerate(omega):
        a_rr = (delta_loss * eye_r) + 1j * (float(w) * eye_r + m_rr)
        m_eq = 1j * m_pp + m_pr @ np.linalg.solve(a_rr, m_rp)
        i_plus = eye2 + m_eq
        if immittance_kind == "Y":
            s_out[k] = np.linalg.solve(i_plus, eye2 - m_eq)
        else:
            s_out[k] = np.linalg.solve(i_plus, m_eq - eye2)
    return s_out


def _reconstruct_s_transversal_fast(
    omega: npt.NDArray[np.float64],
    m_ss: float,
    m_ll: float,
    m_sl: float,
    lam: npt.NDArray[np.float64],
    m_s: npt.NDArray[np.float64],
    m_l: npt.NDArray[np.float64],
    delta_loss: float,
    immittance_kind: str,
) -> tuple[npt.NDArray[np.complex128], npt.NDArray[np.complex128], npt.NDArray[np.complex128]]:
    """Closed-form vectorized S(Omega) for diagonal-core transversal Cameron N+2 matrix."""
    denom = delta_loss + 1j * (omega[:, None] + lam[None, :])
    inv_d = 1.0 / denom
    y11 = 1j * m_ss + inv_d @ (m_s * m_s)
    y22 = 1j * m_ll + inv_d @ (m_l * m_l)
    y12 = 1j * m_sl + inv_d @ (m_s * m_l)
    a = 1.0 + y11
    d = 1.0 + y22
    det = a * d - y12 * y12
    inv_det = 1.0 / det
    s11 = 2.0 * d * inv_det - 1.0
    s22 = 2.0 * a * inv_det - 1.0
    s21 = -2.0 * y12 * inv_det
    if immittance_kind == "Z":
        return -s11, -s21, -s22
    return s11, s21, s22


def _polish_cameron_transversal(
    omega: npt.NDArray[np.float64],
    s_band: npt.NDArray[np.complex128],
    m_init: npt.NDArray[np.float64],
    delta_init: float,
    *,
    immittance_kind: str,
    rmse_init: float,
    max_nfev: int = 80,
) -> tuple[npt.NDArray[np.float64], float, float, bool]:
    """Bounded deterministic TRF local polish on symmetric real transversal Cameron N+2.

    Enforces:
    - Real symmetric coupling matrix M = M^T and non-negative uniform damping delta_loss >= 0.
    - Tight local box bounds around the algebraic initialization + hard max_nfev cap.
    - Strict monotone guard: accepts polished parameters ONLY if RMSE strictly decreases
      and reconstructed S(Omega) is finite and passive (sigma_max <= 1 + 1e-9).
    """
    n_ord = m_init.shape[0] - 2
    if n_ord < 1 or n_ord > 8 or not math.isfinite(rmse_init):
        return m_init, delta_init, rmse_init, False

    m_ss0 = float(m_init[0, 0])
    m_ll0 = float(m_init[n_ord + 1, n_ord + 1])
    m_sl0 = float(m_init[0, n_ord + 1])
    lam0 = np.diag(m_init[1 : n_ord + 1, 1 : n_ord + 1]).astype(np.float64, copy=True)
    m_s0 = m_init[0, 1 : n_ord + 1].astype(np.float64, copy=True)
    m_l0 = m_init[n_ord + 1, 1 : n_ord + 1].astype(np.float64, copy=True)
    d0 = max(0.0, float(delta_init))

    x0 = np.concatenate(([m_ss0, m_ll0, m_sl0], lam0, m_s0, m_l0, [d0]))
    if not bool(np.all(np.isfinite(x0))):
        return m_init, delta_init, rmse_init, False

    lb = np.empty_like(x0)
    ub = np.empty_like(x0)
    # Port self/direct couplings
    for idx in range(3):
        pad = max(0.5, 0.5 * abs(float(x0[idx])))
        lb[idx] = float(x0[idx]) - pad
        ub[idx] = float(x0[idx]) + pad
    # Resonator eigenvalues lambda_k
    for k in range(n_ord):
        idx = 3 + k
        pad = max(0.75, 0.5 * abs(float(x0[idx])))
        lb[idx] = float(x0[idx]) - pad
        ub[idx] = float(x0[idx]) + pad
    # Source/load transversal couplings m_sk, m_lk (allow recovery if noise clamped one to 0)
    for k in range(2 * n_ord):
        idx = 3 + n_ord + k
        pad = max(0.75, 0.75 * abs(float(x0[idx])))
        lb[idx] = float(x0[idx]) - pad
        ub[idx] = float(x0[idx]) + pad
    # Uniform resonator damping delta_loss >= 0
    lb[-1] = 0.0
    ub[-1] = max(0.5, 2.5 * d0 + 0.05)

    s11_t = s_band[:, 0, 0]
    s21_t = s_band[:, 1, 0]
    s22_t = s_band[:, 1, 1]
    s_norm = max(float(np.linalg.norm(s_band)), 1e-12)
    rt2 = math.sqrt(2.0)

    def _unpack(x: npt.NDArray[np.float64]) -> tuple[
        float, float, float, npt.NDArray[np.float64], npt.NDArray[np.float64],
        npt.NDArray[np.float64], float,
    ]:
        return (
            float(x[0]),
            float(x[1]),
            float(x[2]),
            x[3 : 3 + n_ord],
            x[3 + n_ord : 3 + 2 * n_ord],
            x[3 + 2 * n_ord : 3 + 3 * n_ord],
            float(x[-1]),
        )

    def _res(x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        m_ss, m_ll, m_sl, lam, m_s, m_l, dlt = _unpack(x)
        try:
            s11_h, s21_h, s22_h = _reconstruct_s_transversal_fast(
                omega, m_ss, m_ll, m_sl, lam, m_s, m_l, dlt, immittance_kind
            )
        except Exception:
            return np.full(6 * omega.size, 1e3, dtype=np.float64)
        e11 = (s11_h - s11_t) / s_norm
        e21 = (rt2 * (s21_h - s21_t)) / s_norm
        e22 = (s22_h - s22_t) / s_norm
        vec = np.concatenate((e11.real, e11.imag, e21.real, e21.imag, e22.real, e22.imag))
        if not bool(np.all(np.isfinite(vec))):
            return np.full(6 * omega.size, 1e3, dtype=np.float64)
        return vec

    try:
        opt = least_squares(
            _res,
            x0,
            bounds=(lb, ub),
            method="trf",
            x_scale="jac",
            ftol=1e-9,
            xtol=1e-9,
            gtol=1e-9,
            max_nfev=max_nfev,
        )
    except Exception:
        return m_init, delta_init, rmse_init, False

    x_best = opt.x
    if not bool(np.all(np.isfinite(x_best))):
        return m_init, delta_init, rmse_init, False

    m_ss_b, m_ll_b, m_sl_b, lam_b, m_s_b, m_l_b, dlt_b = _unpack(x_best)
    dlt_b = max(0.0, dlt_b)
    m_cand = np.zeros_like(m_init)
    m_cand[0, 0] = m_ss_b
    m_cand[n_ord + 1, n_ord + 1] = m_ll_b
    m_cand[0, n_ord + 1] = m_sl_b
    m_cand[n_ord + 1, 0] = m_sl_b
    for k in range(n_ord):
        m_cand[k + 1, k + 1] = float(lam_b[k])
        m_cand[0, k + 1] = float(m_s_b[k])
        m_cand[k + 1, 0] = float(m_s_b[k])
        m_cand[n_ord + 1, k + 1] = float(m_l_b[k])
        m_cand[k + 1, n_ord + 1] = float(m_l_b[k])

    try:
        s_cand = _reconstruct_s_from_cameron(
            omega, m_cand, immittance_kind=immittance_kind, delta_loss=dlt_b
        )
    except np.linalg.LinAlgError:
        return m_init, delta_init, rmse_init, False

    if not bool(np.all(np.isfinite(s_cand))):
        return m_init, delta_init, rmse_init, False
    # Explicit passivity verification (no silent passivity enforcement).
    sigma_max = float(np.max(np.linalg.svd(s_cand, compute_uv=False)))
    if not math.isfinite(sigma_max) or sigma_max > 1.0 + 1e-9:
        return m_init, delta_init, rmse_init, False

    rmse_cand = float(np.linalg.norm(s_cand - s_band)) / s_norm
    if not math.isfinite(rmse_cand) or rmse_cand >= rmse_init - 1e-9:
        return m_init, delta_init, rmse_init, False
    return m_cand, dlt_b, rmse_cand, True


def _discover_common_immittance_poles(
    s_var: npt.NDArray[np.complex128],
    m_imm: npt.NDArray[np.complex128],
    *,
    max_order: int,
    n_f: int,
) -> tuple[list[complex], int]:
    """Discover common poles across [M11, M21, M22] with Froissart residue-energy pruning."""
    raw_all: list[complex] = []
    channels = (m_imm[:, 0, 0], m_imm[:, 1, 0], m_imm[:, 1, 1])
    aaa_max = min(max_order + 2, max(4, n_f // 3))
    for ch in channels:
        if float(np.max(np.abs(ch))) < 1e-12:
            continue
        try:
            zj, _, wj = aaa_fit(
                s_var, np.asarray(ch, dtype=np.complex128), tol=1e-5, max_order=aaa_max
            )
            p_ch = aaa_poles(zj, wj)
            for p in p_ch:
                if math.isfinite(p.real) and math.isfinite(p.imag) and abs(p.imag) <= 4.0:
                    raw_all.append(complex(p))
        except Exception:
            continue

    if not raw_all:
        return [], 0

    # Merge nearly identical poles discovered across separate immittance entries.
    merged: list[complex] = []
    for p in sorted(raw_all, key=lambda c: (abs(c.real), c.imag)):
        if any(abs(p - q) < 2e-2 for q in merged):
            continue
        merged.append(p)

    # Filter by common-pole residue energy (Froissart doublet pruning).
    pruned = 0
    if merged:
        p_arr = np.asarray(merged, dtype=np.complex128)
        cauchy = 1.0 / (s_var[:, None] - p_arr[None, :])
        phi = np.hstack([cauchy, np.ones((n_f, 1), dtype=np.complex128)])
        if float(np.linalg.cond(phi)) < 1e10:
            v_vec = np.column_stack([m_imm[:, 0, 0], m_imm[:, 1, 0], m_imm[:, 1, 1]])
            coef, _, _, _ = np.linalg.lstsq(phi, v_vec, rcond=None)
            res = coef[: p_arr.size, :]
            energy = np.sqrt(
                np.abs(res[:, 0]) ** 2 + 2.0 * np.abs(res[:, 1]) ** 2 + np.abs(res[:, 2]) ** 2
            )
            max_e = float(np.max(energy)) if energy.size else 0.0
            if max_e > 0.0:
                kept_pairs: list[tuple[complex, float]] = []
                for p_c, e_c in zip(merged, energy, strict=True):
                    if float(e_c) / max_e >= 1e-3:
                        kept_pairs.append((p_c, float(e_c)))
                    else:
                        pruned += 1
                # Positive-real passive immittances have poles in the closed LHP (Re(p) <= 0).
                # Prioritize LHP poles with significant residue energy (>= 1% of max) so
                # neither RHP spur artifacts nor weak noise doublets evict true filter poles.
                kept_pairs.sort(
                    key=lambda item: (
                        0 if item[0].real <= 1e-6 else 1,
                        0 if (item[1] / max_e) >= 1e-2 else 1,
                        abs(item[0].real),
                        item[0].imag,
                    )
                )
                return [item[0] for item in kept_pairs], pruned

    merged.sort(key=lambda p: abs(p.real))
    return merged, pruned


def _try_transversal_from_immittance(
    omega: npt.NDArray[np.float64],
    s_band: npt.NDArray[np.complex128],
    *,
    immittance_kind: str,
    max_order: int,
    fit_rmse_gate: float,
    cond_gate: float,
    explicit_order: int | None,
    delta_loss: float = 0.0,
) -> dict[str, Any]:
    """Attempt direct analytic Cameron N+2 synthesis from Y or dual Z immittance."""
    n_f = omega.size
    eye2 = np.eye(2, dtype=np.complex128)
    if immittance_kind == "Y":
        denom_mat = eye2[None, :, :] + s_band
        num_mat = eye2[None, :, :] - s_band
    else:  # dual "Z"
        denom_mat = eye2[None, :, :] - s_band
        num_mat = eye2[None, :, :] + s_band

    max_denom_cond = float(np.max(np.linalg.cond(denom_mat)))
    if not math.isfinite(max_denom_cond) or max_denom_cond > cond_gate:
        return {
            "extracted": False,
            "reason_code": "CAMERON_Y_CONVERSION_ILL_CONDITIONED",
            "reason": (
                f"cond(I {'+' if immittance_kind == 'Y' else '-'} S) = {max_denom_cond:.2e} "
                f"exceeds gate {cond_gate:.1e}; refusing singular conversion."
            ),
        }

    m_imm = np.asarray(np.linalg.solve(denom_mat, num_mat), dtype=np.complex128)
    s_var = np.asarray(1j * omega, dtype=np.complex128)

    try:
        cand_poles, pruned_poles = _discover_common_immittance_poles(
            s_var, m_imm, max_order=max_order, n_f=n_f
        )
    except Exception as exc:
        return {
            "extracted": False,
            "reason_code": "CAMERON_AAA_FAILED",
            "reason": f"AAA pole discovery failed ({type(exc).__name__}: {exc}).",
        }

    if explicit_order is not None:
        if len(cand_poles) < explicit_order:
            return {
                "extracted": False,
                "reason_code": "CAMERON_POLE_COUNT_MISMATCH",
                "reason": (
                    f"Requested order N={explicit_order}, but AAA resolved only "
                    f"{len(cand_poles)} in-band poles in {immittance_kind}."
                ),
            }
        poles = cand_poles[:explicit_order]
    else:
        poles = cand_poles[:max_order]

    n_ord = len(poles)
    if n_ord < 1:
        return {
            "extracted": False,
            "reason_code": "CAMERON_NO_INBAND_POLES",
            "reason": f"No in-band rational poles resolved from {immittance_kind}(j*Omega).",
        }

    p_arr = np.asarray(poles, dtype=np.complex128)
    cauchy = 1.0 / (s_var[:, None] - p_arr[None, :])
    phi = np.hstack([cauchy, np.ones((n_f, 1), dtype=np.complex128)])
    phi_cond = float(np.linalg.cond(phi))
    if not math.isfinite(phi_cond) or phi_cond > cond_gate:
        return {
            "extracted": False,
            "reason_code": "CAMERON_CONDITIONING_GATE_FAILED",
            "reason": (
                f"Cauchy residue matrix cond={phi_cond:.2e} exceeds gate {cond_gate:.1e}; "
                "abstaining without detuned Gauss-Newton optimization."
            ),
            "cauchy_cond": phi_cond,
        }

    v_vec = np.column_stack([m_imm[:, 0, 0], m_imm[:, 1, 0], m_imm[:, 1, 1]])
    coef, _, _, _ = np.linalg.lstsq(phi, v_vec, rcond=None)
    res_11 = coef[:n_ord, 0]
    res_21 = coef[:n_ord, 1]
    res_22 = coef[:n_ord, 2]
    d_11, d_21, d_22 = coef[n_ord, 0], coef[n_ord, 1], coef[n_ord, 2]

    # Build the real-symmetric (N+2)x(N+2) coupling matrix FIRST, then reconstruct S(Omega)
    # from the FINAL real-symmetric (M, delta_loss) so fit_rel_rmse honestly reflects M.
    m_mat = np.zeros((n_ord + 2, n_ord + 2), dtype=np.float64)
    m_mat[0, 0] = float(d_11.imag)
    m_mat[n_ord + 1, n_ord + 1] = float(d_22.imag)
    m_sl = float(d_21.imag)
    m_mat[0, n_ord + 1] = m_sl
    m_mat[n_ord + 1, 0] = m_sl
    for k in range(n_ord):
        m_mat[k + 1, k + 1] = -float(p_arr[k].imag)
        r11_mag = max(0.0, float(res_11[k].real))
        r22_mag = max(0.0, float(res_22[k].real))
        m_sk = math.sqrt(r11_mag)
        sign_l = 1.0 if float(res_21[k].real) >= 0.0 else -1.0
        m_lk = sign_l * math.sqrt(r22_mag)
        m_mat[0, k + 1] = m_sk
        m_mat[k + 1, 0] = m_sk
        m_mat[n_ord + 1, k + 1] = m_lk
        m_mat[k + 1, n_ord + 1] = m_lk

    damps = [-float(p.real) for p in p_arr if math.isfinite(p.real)]
    med_damp = float(np.median(damps)) if damps else float("nan")
    if math.isfinite(med_damp):
        # Immittance poles p_k = -alpha - j*lambda_k directly yield exact uniform damping alpha;
        # avoid injecting approximate Cohn 0.1 dB Chebyshev loss into lossless filters.
        eff_delta = med_damp if med_damp > 1e-4 else 0.0
    else:
        eff_delta = max(0.0, float(delta_loss))

    try:
        s_recon = _reconstruct_s_from_cameron(
            omega, m_mat, immittance_kind=immittance_kind, delta_loss=eff_delta
        )
    except np.linalg.LinAlgError:
        return {
            "extracted": False,
            "reason_code": "CAMERON_RECON_SINGULAR",
            "reason": (
                f"Final Cameron M ({immittance_kind}) reconstruction is singular; abstaining."
            ),
        }

    rel_rmse = float(np.linalg.norm(s_recon - s_band)) / max(float(np.linalg.norm(s_band)), 1e-12)
    rmse_before_polish = rel_rmse
    polish_applied = False
    # Fast-path short-circuit when algebraic fit is already tight (< 1e-3); otherwise run
    # bounded deterministic TRF local polish over symmetric real transversal parameters
    # ONLY when all selected prototype poles are physically passive (closed LHP, Re(p) <= 0),
    # preventing polish from absorbing non-passive RHP parasitic-spur poles.
    poles_lhp = bool(np.all(p_arr.real <= 1e-6))
    if poles_lhp and math.isfinite(rel_rmse) and 1e-3 <= rel_rmse <= 0.75:
        m_mat, eff_delta, rel_rmse, polish_applied = _polish_cameron_transversal(
            omega,
            s_band,
            m_mat,
            eff_delta,
            immittance_kind=immittance_kind,
            rmse_init=rel_rmse,
        )

    if not math.isfinite(rel_rmse) or rel_rmse > fit_rmse_gate:
        return {
            "extracted": False,
            "reason_code": "CAMERON_FIT_RESIDUAL_EXCEEDED",
            "reason": (
                f"Direct transversal {immittance_kind}-synthesis final-M RMSE={rel_rmse:.4f} > "
                f"gate {fit_rmse_gate:.4f}; abstaining honestly."
            ),
            "fit_rel_rmse": round(rel_rmse, 6),
            "cauchy_cond": round(phi_cond, 2),
            "polish_applied": polish_applied,
            "rmse_before_polish": (
                round(rmse_before_polish, 6) if math.isfinite(rmse_before_polish) else None
            ),
            "rmse_after_polish": round(rel_rmse, 6) if math.isfinite(rel_rmse) else None,
        }

    return {
        "extracted": True,
        "topology": f"cameron_n_plus_2_transversal_{immittance_kind.lower()}",
        "immittance": immittance_kind,
        "order": n_ord,
        "matrix_size": n_ord + 2,
        "coupling_matrix": [[round(float(v), 6) for v in row] for row in m_mat],
        "delta_loss_proto": round(eff_delta, 6),
        "pruned_immittance_poles": pruned_poles,
        "direct_y_imag": {
            "y11_imag": round(float(m_mat[0, 0]), 6),
            "y21_imag": round(float(m_mat[0, n_ord + 1]), 6),
            "y22_imag": round(float(m_mat[n_ord + 1, n_ord + 1]), 6),
        },
        "poles_proto": [[round(float(p.real), 6), round(float(p.imag), 6)] for p in p_arr],
        "fit_rel_rmse": round(rel_rmse, 6),
        "polish_applied": polish_applied,
        "rmse_before_polish": round(rmse_before_polish, 6),
        "rmse_after_polish": round(rel_rmse, 6),
        "cauchy_cond": round(phi_cond, 2),
        "max_i_plus_s_cond": round(max_denom_cond, 2),
    }


def _estimate_oob_port_phase_loading(
    freqs: npt.NDArray[np.float64],
    omega: npt.NDArray[np.float64],
    s_mat: npt.NDArray[np.complex128],
    *,
    oob_omega_min: float = 2.5,
    min_refl_mag: float = 0.7,
    min_points: int = 4,
) -> dict[str, Any]:
    """Estimate port phase-loading theta_k(f) = phi_0k + 2*pi*f*tau_k from far OOB S_kk.

    Uses a contiguous far out-of-band segment (upper or lower stopband, never bridging
    across the passband) where |S_kk| >= min_refl_mag so reflection phase accurately tracks
    -2 * theta_k(f) mod pi. Falls back honestly if insufficient OOB points are present.
    """
    n_f = freqs.size
    if n_f < min_points:
        return {"available": False, "reason": "insufficient_oob_points"}

    phis_0: list[float] = []
    taus_s: list[float] = []
    sides: list[str] = []
    for p in range(2):
        s_pp = s_mat[:, p, p]
        mag = np.abs(s_pp)
        lo_mask = (omega <= -oob_omega_min) & (mag >= min_refl_mag)
        hi_mask = (omega >= oob_omega_min) & (mag >= min_refl_mag)
        n_lo = int(np.sum(lo_mask))
        n_hi = int(np.sum(hi_mask))
        if max(n_lo, n_hi) < min_points:
            return {
                "available": False,
                "reason": "insufficient_oob_points",
                "port": p + 1,
                "oob_low_count": n_lo,
                "oob_high_count": n_hi,
            }
        # Pick the stopband side with more high-reflection samples.
        if n_hi >= n_lo:
            seg_mask = hi_mask
            sides.append("upper")
        else:
            seg_mask = lo_mask
            sides.append("lower")
        f_seg = freqs[seg_mask]
        om_seg = omega[seg_mask]
        ph_seg = np.unwrap(np.angle(s_pp[seg_mask]))
        # Exact closed-form linear least squares (zero nonlinear optimization, T-10 compliant):
        #   angle(S_kk) ~= a + b * (f - f_c) + c * (1 / Omega)
        # Separating the 1/Omega asymptotic filter reflection tail prevents slope bias from
        # mis-estimating port line delay tau_k on finite stopbands.
        f_span = float(f_seg[-1] - f_seg[0])
        if f_span <= 0.0:
            slope = 0.0
            intercept = float(np.median(ph_seg))
        elif f_seg.size >= 6 and np.all(np.abs(om_seg) > 1e-6):
            f_center = float(np.mean(f_seg))
            fc = (f_seg - f_center) / f_span
            inv_om = 1.0 / om_seg
            design = np.column_stack([np.ones_like(fc), fc, inv_om])
            if float(np.linalg.cond(design)) < 1e6:
                coef, *_ = np.linalg.lstsq(design, ph_seg, rcond=None)
                slope = float(coef[1]) / f_span
                intercept = float(coef[0]) - slope * f_center
            else:
                fc_raw = f_seg - f_center
                denom = float(np.dot(fc_raw, fc_raw))
                slope = float(np.dot(fc_raw, ph_seg - float(np.mean(ph_seg))) / denom)
                intercept = float(np.mean(ph_seg)) - slope * f_center
        else:
            f_center = float(np.mean(f_seg))
            fc_raw = f_seg - f_center
            denom = float(np.dot(fc_raw, fc_raw))
            slope = (
                float(np.dot(fc_raw, ph_seg - float(np.mean(ph_seg))) / denom)
                if denom > 0.0
                else 0.0
            )
            intercept = float(np.mean(ph_seg)) - slope * f_center
        tau_k = -slope / (4.0 * math.pi)
        # Wrap phase offset at f=0 into (-pi/2, pi/2] (mod pi from S_kk -> +/-1 ambiguity).
        phi_raw = -0.5 * intercept
        phi_k = ((phi_raw + 0.5 * math.pi) % math.pi) - 0.5 * math.pi
        phis_0.append(float(phi_k))
        taus_s.append(float(tau_k))

    max_phase_rad = max(abs(phis_0[0]), abs(phis_0[1]))
    max_tau_ps = max(abs(taus_s[0]), abs(taus_s[1])) * 1e12
    return {
        "available": True,
        "significant": bool(max_phase_rad > 0.05 or max_tau_ps > 0.5),
        "phi0_rad": phis_0,
        "phi0_deg": [round(math.degrees(v), 3) for v in phis_0],
        "tau_ps": [round(v * 1e12, 4) for v in taus_s],
        "tau_s": taus_s,
        "sides_used": sides,
    }


def _apply_port_phase_deembed(
    freqs: npt.NDArray[np.float64],
    s_mat: npt.NDArray[np.complex128],
    phi0_rad: list[float],
    tau_s: list[float],
) -> npt.NDArray[np.complex128]:
    """Apply unitary port phase de-embedding D_inv(f) S(f) D_inv(f)."""
    theta = (
        np.asarray(phi0_rad, dtype=np.float64)[None, :]
        + 2.0 * math.pi * freqs[:, None] * np.asarray(tau_s, dtype=np.float64)[None, :]
    )
    d_inv = np.exp(1j * theta)
    return np.asarray(s_mat * d_inv[:, :, None] * d_inv[:, None, :], dtype=np.complex128)


def _extract_cameron_transversal(
    omega: npt.NDArray[np.float64],
    s_band: npt.NDArray[np.complex128],
    *,
    max_order: int = 8,
    fit_rmse_gate: float = 0.05,
    cond_gate: float = 1e8,
    explicit_order: int | None = None,
    delta_loss: float = 0.0,
) -> dict[str, Any]:
    """Read-only conditioning-gated Cameron (2003) transversal N+2 coupling matrix synthesis.

    Evaluates short-circuit admittance Y = (I - S)(I + S)^{-1} and dual impedance
    Z = (I + S)(I - S)^{-1}, optionally followed by bounded deterministic local TRF polish
    when initial RMSE >= 1e-3. Abstains cleanly on ill-conditioning or high residual.
    """
    res_y = _try_transversal_from_immittance(
        omega,
        s_band,
        immittance_kind="Y",
        max_order=max_order,
        fit_rmse_gate=fit_rmse_gate,
        cond_gate=cond_gate,
        explicit_order=explicit_order,
        delta_loss=delta_loss,
    )
    if res_y["extracted"]:
        return res_y
    res_z = _try_transversal_from_immittance(
        omega,
        s_band,
        immittance_kind="Z",
        max_order=max_order,
        fit_rmse_gate=fit_rmse_gate,
        cond_gate=cond_gate,
        explicit_order=explicit_order,
        delta_loss=delta_loss,
    )
    if res_z["extracted"]:
        return res_z
    rmse_y = res_y.get("fit_rel_rmse")
    rmse_z = res_z.get("fit_rel_rmse")
    if isinstance(rmse_y, (int, float)) and isinstance(rmse_z, (int, float)):
        return res_z if float(rmse_z) < float(rmse_y) else res_y
    if not isinstance(rmse_y, (int, float)) and isinstance(rmse_z, (int, float)):
        return res_z
    return res_y


def _compute_prototype_diagnostics(
    freqs: npt.NDArray[np.float64],
    s21: npt.NDArray[np.complex128],
    s11: npt.NDArray[np.complex128],
    pb_mask: npt.NDArray[np.bool_],
    *,
    f0: float,
    bw: float,
    est_order: int,
    poles_proto: list[list[float]],
) -> dict[str, Any]:
    """Read-only analytical prototype diagnostics (zero nonlinear optimization)."""
    pb_idx = np.where(pb_mask)[0]
    s11_mag = np.abs(s11)
    s21_mag = np.abs(s21)

    refl_zeros_hz: list[float] = []
    s21_peaks_hz: list[float] = []
    if pb_idx.size >= 3:
        for k in range(1, pb_idx.size - 1):
            i_prev, i_cur, i_next = int(pb_idx[k - 1]), int(pb_idx[k]), int(pb_idx[k + 1])
            mc = float(s11_mag[i_cur])
            ml = float(s11_mag[i_prev])
            mr = float(s11_mag[i_next])
            if mc <= ml and mc <= mr and (mc < ml or mc < mr):
                refl_zeros_hz.append(round(float(freqs[i_cur]), 2))
            pc = float(s21_mag[i_cur])
            pl = float(s21_mag[i_prev])
            pr = float(s21_mag[i_next])
            if pc >= pl and pc >= pr and (pc > pl or pc > pr):
                s21_peaks_hz.append(round(float(freqs[i_cur]), 2))

    # Group delay across passband (center & edge).
    qe_estimate: float | None = None
    gd_center_ns: float | None = None
    gd_edge_ns: float | None = None
    if freqs.size >= 3 and pb_idx.size >= 2:
        phase_rad = np.unwrap(np.angle(s21))
        omega_rad = 2.0 * np.pi * freqs
        gd_s = -np.gradient(phase_rad, omega_rad)
        f_pb = freqs[pb_idx]
        gd_pb = gd_s[pb_idx]
        gd_center_s = float(np.interp(f0, f_pb, gd_pb))
        gd_edge_s = float(0.5 * (gd_pb[0] + gd_pb[-1]))
        if math.isfinite(gd_center_s):
            gd_center_ns = round(gd_center_s * 1e9, 4)
        if math.isfinite(gd_edge_s):
            gd_edge_ns = round(gd_edge_s * 1e9, 4)
        if math.isfinite(gd_center_s) and gd_center_s > 0.0 and est_order >= 1:
            qe_estimate = round((2.0 * math.pi * f0 * gd_center_s) / max(est_order, 1), 4)

    # Inter-resonator coupling coefficient k_m estimate (zero nonlinear optimization).
    km_estimate: float | None = None
    km_method: str | None = None
    fbw = bw / max(f0, 1.0)
    if len(s21_peaks_hz) >= 2 and s21_peaks_hz[1] > s21_peaks_hz[0]:
        f1, f2 = s21_peaks_hz[0], s21_peaks_hz[1]
        km_estimate = round((f2 * f2 - f1 * f1) / max(f2 * f2 + f1 * f1, 1.0), 6)
        km_method = "s21_peak_splitting"
    elif len(refl_zeros_hz) >= 2 and refl_zeros_hz[1] > refl_zeros_hz[0]:
        f1, f2 = refl_zeros_hz[0], refl_zeros_hz[1]
        km_estimate = round((f2 * f2 - f1 * f1) / max(f2 * f2 + f1 * f1, 1.0), 6)
        km_method = "reflection_zero_splitting"
    elif len(poles_proto) >= 2:
        imags = sorted(float(p[1]) for p in poles_proto)
        diffs = [imags[i + 1] - imags[i] for i in range(len(imags) - 1) if imags[i + 1] > imags[i]]
        if diffs:
            km_estimate = round(fbw * (sum(diffs) / len(diffs)), 6)
            km_method = "aaa_pole_spacing"

    return {
        "derived": True,
        "optimization_used": False,
        "reflection_zeros_hz": refl_zeros_hz,
        "reflection_zero_freqs_hz": refl_zeros_hz,
        "qe_estimate": qe_estimate,
        "qe_from_gd": qe_estimate,
        "km_estimate": km_estimate,
        "coupling_k_from_zeros": (
            km_estimate if km_method == "reflection_zero_splitting" else None
        ),
        "km_method": km_method,
        "gd_center_ns": gd_center_ns,
        "gd_edge_ns": gd_edge_ns,
    }


def audit_filter_network(
    net: NetworkData,
    *,
    f0_hz: float | None = None,
    bw_hz: float | None = None,
    n_order: int | None = None,
    passband_rl_gate_db: float = 8.0,
    fit_rmse_gate: float = 0.05,
    cond_gate: float = 1e8,
    z_ref_ohm: float = 50.0,
    deembed_port_phases: bool = True,
) -> CheckResult:
    """Read-only filter forensics: poles/zeros, Q_u estimate, and gated Cameron N+2 matrix.

    Enforces the strict graveyard T-10 rule: NO detuned Gauss-Newton optimization. Abstains
    with CheckStatus.OUT_OF_SCOPE whenever passband return loss < passband_rl_gate_db (8 dB)
    or algebraic synthesis conditioning/fit gates fail.
    """
    rule_id = "checks.filter_forensics"
    for p_name, p_val in (
        ("passband_rl_gate_db", passband_rl_gate_db),
        ("fit_rmse_gate", fit_rmse_gate),
        ("cond_gate", cond_gate),
        ("z_ref_ohm", z_ref_ohm),
    ):
        if not math.isfinite(float(p_val)):
            raise ValueError(f"{p_name} must be finite, got {p_val!r}.")
    if z_ref_ohm <= 0.0:
        raise ValueError(f"z_ref_ohm must be > 0, got {z_ref_ohm!r}.")
    if net.n_ports != 2:
        return CheckResult(
            rule_id=rule_id,
            category="forensics",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.OUT_OF_SCOPE,
            message=f"Abstained: filter forensics requires a 2-port network (got {net.n_ports}).",
        )
    if not net.is_finite or not net.is_freq_strictly_ascending or net.n_freqs < 11:
        return CheckResult(
            rule_id=rule_id,
            category="forensics",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.OUT_OF_SCOPE,
            message="Abstained: requires >= 11 finite strictly ascending frequency points.",
        )

    ren = renormalize_network(net, z_ref=z_ref_ohm)
    r_pas = check_passivity(ren, artifact_origin="vna_measurement", z_ref_ohm=z_ref_ohm)
    if r_pas.status == CheckStatus.FAIL:
        return CheckResult(
            rule_id=rule_id,
            category="forensics",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.FAIL,
            measured=r_pas.measured,
            limit=r_pas.limit,
            margin=r_pas.margin,
            units=r_pas.units or "sigma_max",
            worst_freq_hz=r_pas.worst_freq_hz,
            provenance="Passivity axiom guard before Cameron (2003) filter forensics.",
            message=(
                f"HARD_VIOLATION: filter network violates passivity ({r_pas.message}); "
                "refusing silent passivity enforcement."
            ),
            remediation_hint=(
                "Cameron N+2 extraction requires a strictly passive network (no silent passivity "
                "enforcement). Check: (1) VNA SOLT/TRL calibration & cable drift (if measured) or "
                "unified target impedance ('--z-ref 50'); (2) EM mesh Delta-S convergence, port "
                "de-embedding planes, and radiation boundaries (if simulated)."
            ),
            details={
                "reason_code": "FILTER_NON_PASSIVE",
                "passivity_status": r_pas.status.value,
                "passivity_sigma_max": r_pas.measured,
                "cameron_extracted": False,
                "coupling_matrix": None,
            },
        )
    r_rec = check_reciprocity(ren, artifact_origin="vna_measurement", z_ref_ohm=z_ref_ohm)
    if r_rec.status == CheckStatus.FAIL:
        return CheckResult(
            rule_id=rule_id,
            category="forensics",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.OUT_OF_SCOPE,
            measured=r_rec.measured,
            limit=r_rec.limit,
            margin=r_rec.margin,
            units=r_rec.units or "|S - S^T|",
            worst_freq_hz=r_rec.worst_freq_hz,
            provenance="Reciprocity guard before symmetric Cameron (2003) N+2 synthesis.",
            message=(
                f"Abstained (FILTER_NON_RECIPROCAL): {r_rec.message} "
                "Refusing to silently symmetrize S21/S12."
            ),
            remediation_hint=(
                "Cameron N+2 coupling matrix synthesis requires a reciprocal 2-port (S = S^T)."
            ),
            details={
                "reason_code": "FILTER_NON_RECIPROCAL",
                "reciprocity_max_err": r_rec.measured,
                "cameron_extracted": False,
                "coupling_matrix": None,
            },
        )
    freqs = ren.freq_hz
    s21 = ren.s[:, 1, 0]
    s11 = ren.s[:, 0, 0]
    f0, bw, f_lo, f_hi, pb_mask, pb_mode, bw_3db_hz = _detect_passband(
        freqs,
        s21,
        s11,
        f0_hz=f0_hz,
        bw_hz=bw_hz,
        passband_rl_gate_db=passband_rl_gate_db,
    )
    if not bool(np.any(pb_mask)):
        return CheckResult(
            rule_id=rule_id,
            category="forensics",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.OUT_OF_SCOPE,
            message="Abstained: no frequency samples fall inside the specified passband.",
        )

    s11_pb_db = 20.0 * np.log10(np.maximum(np.abs(s11[pb_mask]), 1e-15))
    min_rl_db = float(-np.max(s11_pb_db))
    s21_pb_db = 20.0 * np.log10(np.maximum(np.abs(s21[pb_mask]), 1e-15))
    min_passband_il_db = float(-np.max(s21_pb_db))
    # Compute true midband insertion loss at f0 (not ripple-peak minimum loss).
    s21_f0_mag = float(np.interp(f0, freqs, np.abs(s21)))
    midband_il_db = float(-20.0 * math.log10(max(s21_f0_mag, 1e-15)))
    fbw = bw / max(f0, 1.0)

    # STRICT GRAVEYARD T-10 GATE: abstain immediately when passband RL < 8 dB.
    if min_rl_db < passband_rl_gate_db:
        return CheckResult(
            rule_id=rule_id,
            category="forensics",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.OUT_OF_SCOPE,
            measured=round(min_rl_db, 4),
            limit=passband_rl_gate_db,
            margin=round(min_rl_db - passband_rl_gate_db, 4),
            units="dB",
            provenance="Cameron (2003) / T-10 conditioning-gated read-only filter forensics.",
            message=(
                f"Abstained (FILTER_MISMATCHED_RL_LT_8DB): passband min RL={min_rl_db:.2f} dB "
                f"< gate {passband_rl_gate_db:.2f} dB. Refusing detuned Gauss-Newton coupling "
                "matrix extraction (graveyard T-10 rule)."
            ),
            remediation_hint=(
                "Tune/match the filter passband to RL >= 8 dB before attempting read-only "
                "Cameron N+2 coupling matrix synthesis."
            ),
            details={
                "reason_code": "FILTER_MISMATCHED_RL_LT_8DB",
                "passband_detection_mode": pb_mode,
                "bw_3db_hz": round(bw_3db_hz, 2),
                "f0_hz": round(f0, 2),
                "bw_hz": round(bw, 2),
                "fbw": round(fbw, 6),
                "min_passband_rl_db": round(min_rl_db, 4),
                "midband_il_db": round(midband_il_db, 4),
                "cameron_extracted": False,
                "coupling_matrix": None,
            },
        )

    # Lowpass prototype frequency transform Omega = (f0/BW) * (f/f0 - f0/f).
    safe_f = np.maximum(freqs, 1.0)
    omega = (f0 / max(bw, 1.0)) * (safe_f / max(f0, 1.0) - max(f0, 1.0) / safe_f)
    # Focus on reasonable prototype window |Omega| <= 6 around the passband.
    win_mask = np.abs(omega) <= 6.0
    if int(np.sum(win_mask)) < 9:
        win_mask = np.ones(freqs.size, dtype=bool)
    om_w = omega[win_mask]
    s_w = ren.s[win_mask]

    # Pole/zero extraction on S21(j*Omega) via AAA barycentric approximation.
    s_var = np.asarray(1j * om_w, dtype=np.complex128)
    poles_out: list[list[float]] = []
    zeros_out: list[list[float]] = []
    pruned_froissart_count = 0
    s21_fit_rel: float | None = None
    try:
        zj, fj, wj = aaa_fit(s_var, s_w[:, 1, 0], tol=1e-3, max_order=min(16, om_w.size // 2))
        if zj.size >= 2:
            r_s21 = aaa_eval(s_var, zj, fj, wj)
            s21_fit_rel = float(np.linalg.norm(s_w[:, 1, 0] - r_s21)) / max(
                float(np.linalg.norm(s_w[:, 1, 0])), 1e-12
            )
            raw_p = aaa_poles(zj, wj)
            raw_z = _aaa_zeros(zj, fj, wj)
            in_band_p = [
                complex(p)
                for p in sorted(raw_p, key=lambda c: c.imag)
                if math.isfinite(p.real) and math.isfinite(p.imag) and abs(p.imag) <= 6.0
            ]
            # Prune Froissart doublets (|res| / max_res < 1e-3) before estimating filter order.
            if in_band_p:
                p_arr_s = np.asarray(in_band_p, dtype=np.complex128)
                cauchy_s = 1.0 / (s_var[:, None] - p_arr_s[None, :])
                phi_s = np.hstack([cauchy_s, np.ones((s_var.size, 1), dtype=np.complex128)])
                coef_s, _, _, _ = np.linalg.lstsq(phi_s, s_w[:, 1, 0], rcond=None)
                res_mags = np.abs(coef_s[: p_arr_s.size])
                max_res = float(np.max(res_mags)) if res_mags.size else 0.0
                if max_res > 0.0:
                    kept_p: list[complex] = []
                    for p_c, rm in zip(in_band_p, res_mags, strict=True):
                        if float(rm) / max_res >= 1e-3:
                            kept_p.append(p_c)
                        else:
                            pruned_froissart_count += 1
                    in_band_p = kept_p
            poles_out = [[round(float(p.real), 6), round(float(p.imag), 6)] for p in in_band_p]
            zeros_out = [
                [round(float(z.real), 6), round(float(z.imag), 6)]
                for z in sorted(raw_z, key=lambda c: c.imag)
                if math.isfinite(z.real) and math.isfinite(z.imag) and abs(z.imag) <= 10.0
            ]
    except Exception:
        poles_out = []
        zeros_out = []

    est_order = n_order if n_order is not None else max(1, min(12, len(poles_out)))
    # Unloaded Q_u estimate (Cohn 1959 dissipation loss formula).
    qu_est: float | None = None
    qu_note = "lossless_or_insufficient_loss"
    delta_loss_proto = 0.0
    if midband_il_db > 0.02 and fbw > 0.0:
        sum_g = _CHEBY_01DB_SUM_G.get(max(1, min(12, est_order)), 1.45 * est_order)
        qu_est = round(4.342944819 * sum_g / (fbw * midband_il_db), 2)
        qu_note = "cohn_1959_cheby_0p1db_estimate"
        if qu_est > 0.0:
            delta_loss_proto = 1.0 / (fbw * qu_est)

    cameron = _extract_cameron_transversal(
        om_w,
        s_w,
        max_order=min(8, max(2, est_order)),
        fit_rmse_gate=fit_rmse_gate,
        cond_gate=cond_gate,
        explicit_order=n_order,
        delta_loss=delta_loss_proto,
    )
    fit_win_mask = win_mask
    fit_omega_cap = 6.0
    if not cameron["extracted"]:
        # Distributed higher-order modes outside the near-passband window can break
        # low-order lumped Cameron N+2 fitting on wideband sweeps. Retry tighter
        # physically valid near-passband windows (always >= 2.5*BW half-span, spanning
        # [-0.9, +0.9] in Omega) without relaxing fit_rmse_gate or RL >= 8 dB.
        min_pts_req = max(9, 2 * (n_order if n_order is not None else 2) + 3)
        for om_cap in (4.0, 3.0, 2.5):
            sub_mask = np.abs(omega) <= om_cap
            if int(np.sum(sub_mask)) < min_pts_req:
                continue
            om_sub = omega[sub_mask]
            if float(np.min(om_sub)) > -0.9 or float(np.max(om_sub)) < 0.9:
                continue
            sub_max_ord = (
                min(8, max(2, n_order))
                if n_order is not None
                else min(8, max(2, min(est_order, int(om_sub.size) // 4)))
            )
            cand_sub = _extract_cameron_transversal(
                om_sub,
                ren.s[sub_mask],
                max_order=sub_max_ord,
                fit_rmse_gate=fit_rmse_gate,
                cond_gate=cond_gate,
                explicit_order=n_order,
                delta_loss=delta_loss_proto,
            )
            if cand_sub["extracted"]:
                cameron = cand_sub
                fit_win_mask = sub_mask
                fit_omega_cap = om_cap
                break
            prev_rmse = cameron.get("fit_rel_rmse")
            new_rmse = cand_sub.get("fit_rel_rmse")
            if (
                isinstance(new_rmse, (int, float))
                and math.isfinite(float(new_rmse))
                and (
                    not isinstance(prev_rmse, (int, float))
                    or not math.isfinite(float(prev_rmse))
                    or float(new_rmse) < float(prev_rmse)
                )
            ):
                cameron = cand_sub
                fit_win_mask = sub_mask
                fit_omega_cap = om_cap

    # Optional/auto out-of-band port phase-loading de-embedding before Cameron N+2 extraction.
    port_phase_deembed: dict[str, Any] = {"applied": False, "reason": "disabled"}
    if deembed_port_phases:
        est = _estimate_oob_port_phase_loading(freqs, omega, ren.s)
        if not est.get("available"):
            port_phase_deembed = {
                "applied": False,
                "reason": str(est.get("reason", "insufficient_oob_points")),
            }
        elif (not cameron["extracted"]) or est.get("significant"):
            candidate_windows: list[tuple[float, npt.NDArray[np.bool_]]] = [
                (fit_omega_cap, fit_win_mask)
            ]
            if not cameron["extracted"]:
                min_pts_req = max(9, 2 * (n_order if n_order is not None else 2) + 3)
                for om_cap in (6.0, 4.0, 3.0, 2.5):
                    if abs(om_cap - fit_omega_cap) < 1e-9:
                        continue
                    sub_mask = np.abs(omega) <= om_cap
                    if int(np.sum(sub_mask)) < min_pts_req:
                        continue
                    om_sub = omega[sub_mask]
                    if float(np.min(om_sub)) <= -0.9 and float(np.max(om_sub)) >= 0.9:
                        candidate_windows.append((om_cap, sub_mask))
            best_cam = cameron
            best_win_mask = fit_win_mask
            best_om_cap = fit_omega_cap
            best_meta: dict[str, Any] = {
                "applied": False,
                "reason": "raw_better_or_equal",
                "estimated_phi0_deg": est["phi0_deg"],
                "estimated_tau_ps": est["tau_ps"],
                "sides_used": est["sides_used"],
            }
            base_phi = list(est["phi0_rad"])
            base_tau = list(est["tau_s"])
            raw_rmse = (
                float(cameron["fit_rel_rmse"])
                if cameron.get("extracted")
                and isinstance(cameron.get("fit_rel_rmse"), (int, float))
                else math.inf
            )
            # Test nominal phase estimate plus pi/2 branch for S_kk -> +/-1 ambiguity.
            for om_cap_c, c_mask in candidate_windows:
                f_c = freqs[c_mask]
                om_c = omega[c_mask]
                s_c = ren.s[c_mask]
                for shift_1 in (0.0, 0.5 * math.pi):
                    for shift_2 in (0.0, 0.5 * math.pi):
                        cand_phi = [base_phi[0] + shift_1, base_phi[1] + shift_2]
                        s_c_de = _apply_port_phase_deembed(f_c, s_c, cand_phi, base_tau)
                        cand_cam = _extract_cameron_transversal(
                            om_c,
                            s_c_de,
                            max_order=min(8, max(2, est_order)),
                            fit_rmse_gate=fit_rmse_gate,
                            cond_gate=cond_gate,
                            explicit_order=n_order,
                            delta_loss=delta_loss_proto,
                        )
                        if cand_cam["extracted"]:
                            cand_rmse = float(cand_cam["fit_rel_rmse"])
                            if (not best_cam["extracted"]) or (cand_rmse < raw_rmse - 1e-4):
                                best_cam = cand_cam
                                best_win_mask = c_mask
                                best_om_cap = om_cap_c
                                raw_rmse = cand_rmse
                                best_meta = {
                                    "applied": True,
                                    "reason": "oob_phase_loading_removed",
                                    "estimated_phi0_deg": [
                                        round(math.degrees(cand_phi[0]), 3),
                                        round(math.degrees(cand_phi[1]), 3),
                                    ],
                                    "estimated_tau_ps": est["tau_ps"],
                                    "sides_used": est["sides_used"],
                                    "fit_rel_rmse_after": cand_rmse,
                                }
                if best_cam["extracted"]:
                    break
            cameron = best_cam
            fit_win_mask = best_win_mask
            fit_omega_cap = best_om_cap
            port_phase_deembed = best_meta
        else:
            port_phase_deembed = {
                "applied": False,
                "reason": "no_significant_phase_loading",
                "estimated_phi0_deg": est["phi0_deg"],
                "estimated_tau_ps": est["tau_ps"],
            }

    f_fit_arr = freqs[fit_win_mask]
    fit_window_hz = [round(float(f_fit_arr[0]), 2), round(float(f_fit_arr[-1]), 2)]

    # Sync est_order and Cohn Q_u estimate to the extracted Cameron order when auto-detected,
    # preventing spurious OOB poles inside |Omega| <= 6 from inflating Q_u several-fold.
    if (
        cameron.get("extracted")
        and n_order is None
        and isinstance(cameron.get("order"), int)
        and int(cameron["order"]) >= 1
        and int(cameron["order"]) != est_order
    ):
        est_order = int(cameron["order"])
        if midband_il_db > 0.02 and fbw > 0.0:
            sum_g = _CHEBY_01DB_SUM_G.get(max(1, min(12, est_order)), 1.45 * est_order)
            qu_est = round(4.342944819 * sum_g / (fbw * midband_il_db), 2)
            qu_note = "cohn_1959_cheby_0p1db_estimate"

    proto_diag = _compute_prototype_diagnostics(
        freqs,
        s21,
        s11,
        pb_mask,
        f0=f0,
        bw=bw,
        est_order=est_order,
        poles_proto=poles_out,
    )

    details: dict[str, Any] = {
        "passband_detection_mode": pb_mode,
        "bw_3db_hz": round(bw_3db_hz, 2),
        "bw_matched_hz": round(bw, 2) if pb_mode == "auto_rl_window" else None,
        "fit_window_hz": fit_window_hz,
        "fit_omega_max": float(fit_omega_cap),
        "f0_hz": round(f0, 2),
        "bw_hz": round(bw, 2),
        "f_low_hz": round(f_lo, 2),
        "f_high_hz": round(f_hi, 2),
        "fbw": round(fbw, 6),
        "min_passband_rl_db": round(min_rl_db, 4),
        "midband_il_db": round(midband_il_db, 4),
        "min_passband_il_db": round(min_passband_il_db, 4),
        "estimated_order": est_order,
        "qu_estimate": qu_est,
        "qu_method": qu_note,
        "s21_fit_rel_rmse": round(s21_fit_rel, 6) if s21_fit_rel is not None else None,
        "pruned_froissart_count": pruned_froissart_count,
        "poles_proto": poles_out,
        "transmission_zeros_proto": zeros_out,
        "prototype_diagnostics": proto_diag,
        "port_phase_deembed": port_phase_deembed,
        "cameron_extracted": bool(cameron["extracted"]),
        "cameron": cameron,
        "coupling_matrix": cameron.get("coupling_matrix"),
    }

    if not cameron["extracted"]:
        details["reason_code"] = cameron.get("reason_code", "CAMERON_CONDITIONING_GATE_FAILED")
        return CheckResult(
            rule_id=rule_id,
            category="forensics",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.OUT_OF_SCOPE,
            measured=round(min_rl_db, 4),
            limit=passband_rl_gate_db,
            margin=round(min_rl_db - passband_rl_gate_db, 4),
            units="dB",
            provenance="Cameron (2003) / Cohn (1959) read-only filter forensics (T-10 gated).",
            message=(
                f"Filter forensics partial (poles={len(poles_out)}, zeros={len(zeros_out)}, "
                f"Q_u~{qu_est}); Cameron N+2 abstained ({cameron.get('reason')})."
            ),
            details=details,
        )

    return CheckResult(
        rule_id=rule_id,
        category="forensics",
        tier=VerdictTier.CONDITIONAL_BOUND,
        status=CheckStatus.PASS,
        measured=round(min_rl_db, 4),
        limit=passband_rl_gate_db,
        margin=round(min_rl_db - passband_rl_gate_db, 4),
        units="dB",
        provenance=(
            "Cameron (2003) / Cohn (1959) read-only filter forensics "
            "(bounded deterministic local polish)."
            if cameron.get("polish_applied")
            else "Cameron (2003) / Cohn (1959) read-only filter forensics (direct algebraic)."
        ),
        message=(
            f"Filter forensics PASS: f0={f0/1e9:.4g} GHz, BW={bw/1e6:.4g} MHz, "
            f"min RL={min_rl_db:.2f} dB, IL={midband_il_db:.2f} dB, Q_u~{qu_est}, "
            f"Cameron {cameron['order']}+2 matrix RMSE={cameron['fit_rel_rmse']:.4f}."
        ),
        details=details,
    )
