"""Pure-NumPy Kurokawa/Frickey (1994) power-wave S-parameter renormalization."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from rfauto_contract.core.models import NetworkData


def needs_renormalization(
    z0: npt.NDArray[np.complex128], z_ref: float = 50.0, *, tol: float = 1e-9
) -> bool:
    """Return True if any port/frequency impedance deviates from real uniform z_ref."""
    target = complex(z_ref, 0.0)
    return not bool(np.allclose(z0, target, rtol=tol, atol=tol))


def renormalize_s(
    s: npt.NDArray[np.complex128],
    z0: npt.NDArray[np.complex128],
    z_ref: float = 50.0,
) -> npt.NDArray[np.complex128]:
    """Renormalize power-wave S-parameters from port impedances z0 to uniform real z_ref.

    Uses Frickey (IEEE TMTT 1994, Eq. 11-13) / Kurokawa transformation (verified to ~3e-16
    against scikit-rf ``renormalize_s(..., s_def="power")``):
        r_k = (z_new - z_old) / (z_new + conj(z_old))
        a_k = (1 - conj(r_k)) / |1 - r_k| * sqrt(1 - |r_k|^2)
        S_new = A^{-1} (S - R^H) (I - R S)^{-1} A^H
    """
    if z_ref <= 0.0 or not np.isfinite(z_ref):
        raise ValueError(f"z_ref must be finite and positive real, got {z_ref!r}")
    s_arr = np.asarray(s, dtype=np.complex128)
    z0_arr = np.asarray(z0, dtype=np.complex128)
    if s_arr.ndim != 3 or s_arr.shape[1] != s_arr.shape[2]:
        raise ValueError(f"Expected S shape (F, N, N), got {s_arr.shape}")
    n_freqs, n_ports, _ = s_arr.shape

    if z0_arr.shape == (n_ports,):
        z0_mat = np.broadcast_to(z0_arr[np.newaxis, :], (n_freqs, n_ports))
    elif z0_arr.shape == (n_freqs, n_ports):
        z0_mat = z0_arr
    else:
        raise ValueError(
            f"Expected z0 shape ({n_ports},) or ({n_freqs}, {n_ports}), got {z0_arr.shape}"
        )

    if not needs_renormalization(z0_mat, z_ref):
        return s_arr.copy()

    if np.any(z0_mat.real <= 0.0):
        raise ValueError("All port reference impedances must satisfy Re(z0) > 0 for power waves.")

    z_new = complex(z_ref, 0.0)
    eye = np.eye(n_ports, dtype=np.complex128)[np.newaxis, :, :]
    r_vec = (z_new - z0_mat) / (z_new + np.conj(z0_mat))  # (F, N)
    a_vec = (
        (1.0 - np.conj(r_vec))
        / np.abs(1.0 - r_vec)
        * np.sqrt(np.maximum(1.0 - np.abs(r_vec) ** 2, 1e-30))
    )  # (F, N)
    # Batched 3D diagonal multiplication & solve (zero per-frequency Python loop).
    r_mat = r_vec[:, :, np.newaxis] * eye
    r_h = np.conj(r_vec)[:, :, np.newaxis] * eye
    a_mat = a_vec[:, :, np.newaxis] * eye
    a_h = np.conj(a_vec)[:, :, np.newaxis] * eye
    inner = np.linalg.solve(eye - r_mat @ s_arr, a_h)
    return np.asarray(np.linalg.solve(a_mat, (s_arr - r_h) @ inner), dtype=np.complex128)


def renormalize_network(net: NetworkData, z_ref: float = 50.0) -> NetworkData:
    """Return a NetworkData renormalized to uniform real z_ref (or net itself if unchanged).

    Noise parameters (``net.noise``) are preserved unchanged: they are referenced to their
    own ``NoiseData.z0_ohm`` (independent of the S-parameter port impedances), and every
    downstream consumer maps source reflections into that frame via a Moebius transform.
    """
    if not net.is_finite:
        return net
    z0_mat = net.z0_matrix()
    if not needs_renormalization(z0_mat, z_ref):
        return net
    if np.any(z0_mat.real <= 0.0):
        raise ValueError("All port reference impedances must satisfy Re(z0) > 0 for power waves.")
    s_new = renormalize_s(net.s, z0_mat, z_ref=z_ref)
    z0_new = np.full(net.n_ports, complex(z_ref, 0.0), dtype=np.complex128)
    return NetworkData(
        freq_hz=net.freq_hz,
        s=s_new,
        z0=z0_new,
        source_path=net.source_path,
        name=net.name,
        noise=net.noise,
        reference_issues=net.reference_issues,
        port_names=net.port_names,
        is_renormalized=net.is_renormalized,
        header_warnings=net.header_warnings,
    )
