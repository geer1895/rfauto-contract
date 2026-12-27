"""Shared canonical RF network math helpers (zero duplication across modules)."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt


def redheffer_star_2port(
    s_a: npt.NDArray[np.complex128],
    s_b: npt.NDArray[np.complex128],
) -> npt.NDArray[np.complex128]:
    """Exact vectorized 2-port Redheffer star product S_A (*) S_B over shape (F, 2, 2).

    Singularity-free at S21=0 (unlike T-matrix cascades) and lossless-safe.
    """
    a11, a12 = s_a[:, 0, 0], s_a[:, 0, 1]
    a21, a22 = s_a[:, 1, 0], s_a[:, 1, 1]
    b11, b12 = s_b[:, 0, 0], s_b[:, 0, 1]
    b21, b22 = s_b[:, 1, 0], s_b[:, 1, 1]
    denom = 1.0 - b11 * a22
    safe_den = np.where(np.abs(denom) > 1e-15, denom, 1e-15 + 0j)
    out = np.empty_like(s_a, dtype=np.complex128)
    out[:, 0, 0] = a11 + (a12 * b11 * a21) / safe_den
    out[:, 0, 1] = (a12 * b12) / safe_den
    out[:, 1, 0] = (b21 * a21) / safe_den
    out[:, 1, 1] = b22 + (b21 * a22 * b12) / safe_den
    return out
