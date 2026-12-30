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


def sketched_matrix_aaa(
    z: npt.NDArray[np.float64] | npt.NDArray[np.complex128],
    s_mats: npt.NDArray[np.complex128],
    *,
    tol: float = 2e-3,
    max_order: int = 24,
    n_sketches: int = 8,
) -> tuple[
    npt.NDArray[np.complex128],
    npt.NDArray[np.complex128],
    npt.NDArray[np.complex128],
    npt.NDArray[np.complex128],
]:
    """Deterministic multi-port sketchAAA (SIAM SISC '24) across all ``P^2`` channels.

    Mean-centers each entry along frequency, projects all ``P^2`` entries onto a
    deterministic orthogonalized Rademacher sketch of width ``min(P^2, n_sketches)``,
    and solves a single shared Loewner SVD to yield shared support nodes ``zj``,
    sketched values ``fj_sk``, barycentric weights ``wj``, and full support tensor
    ``fj_full`` of shape ``(m, P, P)``.
    """
    z_arr = np.asarray(z, dtype=np.complex128).ravel()
    s_arr = np.asarray(s_mats, dtype=np.complex128)
    if s_arr.ndim != 3 or s_arr.shape[0] != z_arr.size or z_arr.size < 3:
        raise ValueError("s_mats must have shape (n_freqs, P, P) matching z of length >= 3.")
    m_total, n_p, _ = s_arr.shape
    s_flat = s_arr.reshape(m_total, n_p * n_p)
    n_ch = int(s_flat.shape[1])
    n_sk = max(1, min(n_ch, int(n_sketches)))

    if n_ch <= n_sk:
        f_sk = s_flat.copy()
    else:
        # Deterministic SplitMix64 Rademacher sketch (zero RNG state)
        c_idx = np.arange(n_ch, dtype=np.uint64)[:, np.newaxis]
        k_idx = np.arange(n_sk, dtype=np.uint64)[np.newaxis, :]
        h = (c_idx * np.uint64(0x9E3779B97F4A7C15)) ^ (
            (k_idx + np.uint64(1)) * np.uint64(0xBF58476D1CE4E5B9)
        )
        h = (h ^ (h >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        h = (h ^ (h >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        h = h ^ (h >> np.uint64(31))
        raw = np.where((h & np.uint64(1)) == 0, 1.0, -1.0).astype(np.float64)
        q_real, _ = np.linalg.qr(raw, mode="reduced")
        q_sk = q_real.astype(np.complex128)
        s_centered = s_flat - np.mean(s_flat, axis=0, keepdims=True)
        f_sk = s_centered @ q_sk
        # Guard against SplitMix64 sketch null-space (e.g. symmetric reciprocal 4P modes):
        # augment the sketch with the leading residual direction & top-curvature channels
        # when uncaptured residual energy is non-trivial.
        s_norm = float(np.linalg.norm(s_centered))
        if s_norm > 1e-12:
            proj_res = s_centered - f_sk @ q_sk.conj().T
            res_norm = float(np.linalg.norm(proj_res))
            if res_norm > 1e-6 * s_norm:
                extra_vecs: list[npt.NDArray[np.complex128]] = []
                _, _, vh_res = np.linalg.svd(proj_res, full_matrices=False)
                if vh_res.shape[0] >= 1:
                    extra_vecs.append(vh_res[0, :].conj())
                if m_total >= 3:
                    curv = np.max(np.abs(np.diff(s_centered, n=2, axis=0)), axis=0)
                    top_curv = np.argsort(curv)[::-1][: min(2, n_ch)]
                    for c_i in top_curv:
                        if float(curv[c_i]) > 1e-6 * s_norm:
                            e_vec = np.zeros(n_ch, dtype=np.complex128)
                            e_vec[int(c_i)] = 1.0
                            extra_vecs.append(e_vec)
                if extra_vecs:
                    q_aug = np.column_stack([q_sk, *extra_vecs])
                    q_aug_orth, _ = np.linalg.qr(q_aug, mode="reduced")
                    f_sk = s_centered @ q_aug_orth
                    n_sk = int(f_sk.shape[1])

    f_scale = max(float(np.max(np.abs(f_sk))), 1e-12)
    abs_tol = max(float(tol), 1e-12) * f_scale
    selected: list[int] = []
    f_mean = np.mean(f_sk, axis=0, keepdims=True)
    r_eval = np.repeat(f_mean, m_total, axis=0)

    zj = np.array([], dtype=np.complex128)
    fj_sk = np.zeros((0, n_sk), dtype=np.complex128)
    wj = np.array([], dtype=np.complex128)

    n_max = min(int(max_order), m_total - 1)
    for _ in range(n_max):
        errs = np.max(np.abs(f_sk - r_eval), axis=1)
        if selected:
            errs[selected] = -1.0
        next_idx = int(np.argmax(errs))
        if float(errs[next_idx]) <= abs_tol and len(selected) >= 2:
            break
        selected.append(next_idx)
        mask = np.ones(m_total, dtype=bool)
        mask[selected] = False
        remaining = np.flatnonzero(mask)
        if remaining.size == 0:
            break

        zj = z_arr[selected]
        fj_sk = f_sk[selected, :]
        zr = z_arr[remaining]
        fr_sk = f_sk[remaining, :]

        denom = zr[:, np.newaxis] - zj[np.newaxis, :]
        denom = np.where(np.abs(denom) > 1e-30, denom, 1e-30)
        loewner = np.vstack([(fr_sk[:, c : c + 1] - fj_sk[:, c].T) / denom for c in range(n_sk)])
        use_full = loewner.shape[0] < loewner.shape[1]
        _, _, vh = np.linalg.svd(loewner, full_matrices=use_full)
        wj = vh[-1, :].conj()

        c_mat = 1.0 / denom
        den = c_mat @ wj
        den_safe = np.where(np.abs(den) > 1e-30, den, 1e-30)
        r_eval = f_sk.copy()
        for c in range(n_sk):
            r_eval[remaining, c] = (c_mat @ (wj * fj_sk[:, c])) / den_safe
        if float(np.max(np.abs(fr_sk - r_eval[remaining, :]))) <= abs_tol:
            break

    fj_full = s_arr[selected] if selected else np.zeros((0, n_p, n_p), dtype=np.complex128)
    return zj, fj_sk, wj, fj_full
