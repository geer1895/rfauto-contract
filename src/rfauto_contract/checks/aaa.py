"""AAA (Adaptive Antoulas-Anderson) barycentric rational approximation with noise floor."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from scipy import linalg


def aaa_fit(
    z: npt.NDArray[np.float64] | npt.NDArray[np.complex128],
    f: npt.NDArray[np.complex128],
    *,
    tol: float = 2e-3,
    max_order: int = 30,
) -> tuple[npt.NDArray[np.complex128], npt.NDArray[np.complex128], npt.NDArray[np.complex128]]:
    """Fit a barycentric rational approximant R(z) to samples (z, f).

    Returns (support_points z_j, support_values f_j, barycentric_weights w_j).
    Stops when max|f - R(z)| <= tol * max|f| to avoid fitting noise into Froissart doublets.
    """
    z_arr = np.asarray(z, dtype=np.complex128).ravel()
    f_arr = np.asarray(f, dtype=np.complex128).ravel()
    if z_arr.shape != f_arr.shape or z_arr.size < 3:
        raise ValueError("z and f must be 1D arrays of equal length >= 3.")

    m_total = z_arr.size
    f_scale = max(float(np.max(np.abs(f_arr))), 1e-12)
    abs_tol = max(tol, 1e-12) * f_scale

    # Initialize with mean value; select point of largest error.
    selected: list[int] = []
    remaining = list(range(m_total))
    r_eval = np.full(m_total, np.mean(f_arr), dtype=np.complex128)

    zj = np.array([], dtype=np.complex128)
    fj = np.array([], dtype=np.complex128)
    wj = np.array([], dtype=np.complex128)

    n_max = min(max_order, m_total - 1)
    for _ in range(n_max):
        errs = np.abs(f_arr - r_eval)
        if selected:
            errs[selected] = -1.0
        next_idx = int(np.argmax(errs))
        if errs[next_idx] <= abs_tol and len(selected) >= 2:
            break
        selected.append(next_idx)
        remaining = [i for i in range(m_total) if i not in selected]
        if not remaining:
            break

        zj = z_arr[selected]
        fj = f_arr[selected]
        zr = z_arr[remaining]
        fr = f_arr[remaining]

        # Build Loewner matrix A_ij = (fr_i - fj_j) / (zr_i - zj_j)
        denom = zr[:, np.newaxis] - zj[np.newaxis, :]
        denom = np.where(np.abs(denom) > 1e-30, denom, 1e-30)
        loewner = (fr[:, np.newaxis] - fj[np.newaxis, :]) / denom
        use_full = loewner.shape[0] < loewner.shape[1]
        _, _, vh = np.linalg.svd(loewner, full_matrices=use_full)
        wj = vh[-1, :].conj()

        # Evaluate current rational model on remaining points.
        c_mat = 1.0 / denom
        num = c_mat @ (wj * fj)
        den = c_mat @ wj
        r_eval = f_arr.copy()
        r_eval[remaining] = num / np.where(np.abs(den) > 1e-30, den, 1e-30)

        if float(np.max(np.abs(fr - r_eval[remaining]))) <= abs_tol:
            break

    return zj, fj, wj


def aaa_eval(
    z_eval: npt.NDArray[np.float64] | npt.NDArray[np.complex128],
    zj: npt.NDArray[np.complex128],
    fj: npt.NDArray[np.complex128],
    wj: npt.NDArray[np.complex128],
) -> npt.NDArray[np.complex128]:
    """Evaluate barycentric rational model (zj, fj, wj) safely at points z_eval."""
    ze = np.asarray(z_eval, dtype=np.complex128).ravel()
    if zj.size == 0:
        return np.zeros(ze.shape, dtype=np.complex128)
    out = np.empty(ze.shape, dtype=np.complex128)
    diff = ze[:, np.newaxis] - zj[np.newaxis, :]
    exact_mask = np.abs(diff) < 1e-14
    has_exact = np.any(exact_mask, axis=1)

    non_exact = ~has_exact
    if np.any(non_exact):
        c_mat = 1.0 / diff[non_exact]
        num = c_mat @ (wj * fj)
        den = c_mat @ wj
        out[non_exact] = num / np.where(np.abs(den) > 1e-30, den, 1e-30)
    if np.any(has_exact):
        for idx in np.where(has_exact)[0]:
            j = int(np.argmax(exact_mask[idx]))
            out[idx] = fj[j]
    return out


def aaa_poles(
    zj: npt.NDArray[np.complex128],
    wj: npt.NDArray[np.complex128],
) -> npt.NDArray[np.complex128]:
    """Compute finite poles of an AAA rational approximant via arrowhead eigenvalue problem."""
    m = zj.size
    if m <= 1:
        return np.array([], dtype=np.complex128)
    b_mat = np.eye(m + 1, dtype=np.complex128)
    b_mat[0, 0] = 0.0
    e_mat = np.zeros((m + 1, m + 1), dtype=np.complex128)
    e_mat[0, 1:] = wj
    e_mat[1:, 0] = 1.0
    e_mat[1:, 1:] = np.diag(zj)

    eigvals = linalg.eigvals(e_mat, b_mat)
    finite = np.isfinite(eigvals) & (np.abs(eigvals) < 1e12)
    return np.asarray(eigvals[finite], dtype=np.complex128)


def aaa_zeros(
    zj: npt.NDArray[np.complex128],
    fj: npt.NDArray[np.complex128],
    wj: npt.NDArray[np.complex128],
) -> npt.NDArray[np.complex128]:
    """Compute finite zeros of an AAA barycentric rational function via arrowhead pencil."""
    m = zj.size
    if m <= 1:
        return np.array([], dtype=np.complex128)
    wf = wj * fj
    if float(np.max(np.abs(wf))) < 1e-15:
        return np.array([], dtype=np.complex128)
    b_mat = np.eye(m + 1, dtype=np.complex128)
    b_mat[0, 0] = 0.0
    e_mat = np.zeros((m + 1, m + 1), dtype=np.complex128)
    e_mat[0, 1:] = wf
    e_mat[1:, 0] = 1.0
    e_mat[1:, 1:] = np.diag(zj)

    eigvals = linalg.eigvals(e_mat, b_mat)
    finite = np.isfinite(eigvals) & (np.abs(eigvals) < 1e12)
    return np.asarray(eigvals[finite], dtype=np.complex128)
