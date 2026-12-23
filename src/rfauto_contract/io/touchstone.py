"""Touchstone (.sNp / .ts) adapter: pure-NumPy fast loader with lazy scikit-rf fallback."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from rfauto_contract.core.models import NetworkData, NoiseData
from rfauto_contract.io.touchstone_fast import FallbackToSkrf, parse_touchstone_fast


class TouchstoneLoadError(Exception):
    """Raised when a Touchstone (.sNp / .ts) file cannot be read or converted to NetworkData."""


def _extract_noise_data(ntwk: Any) -> NoiseData | None:
    """Safely extract 2-port noise parameters (Fmin, Gamma_opt, Rn) from a skrf.Network."""
    try:
        is_noisy = bool(getattr(ntwk, "noisy", False))
        if not is_noisy:
            return None
        nf_obj = getattr(ntwk, "noise_freq", None)
        if nf_obj is None:
            nf_obj = getattr(ntwk, "f_noise", None)
        if nf_obj is None:
            return None
        f_noise = np.asarray(getattr(nf_obj, "f", nf_obj), dtype=np.float64)
        nfmin_db = np.asarray(ntwk.nfmin_db, dtype=np.float64)
        gamma_opt = np.asarray(ntwk.g_opt, dtype=np.complex128)
        rn_ohm = np.asarray(ntwk.rn, dtype=np.float64)
        z0_arr = np.asarray(ntwk.z0, dtype=np.complex128)
        z0_val = float(z0_arr[0, 0].real) if z0_arr.ndim == 2 else float(z0_arr[0].real)
        if not np.isfinite(z0_val) or z0_val <= 0.0:
            z0_val = 50.0
        if f_noise.size == 0 or not (
            np.all(np.isfinite(f_noise))
            and np.all(np.isfinite(nfmin_db))
            and np.all(np.isfinite(gamma_opt))
            and np.all(np.isfinite(rn_ohm))
        ):
            return None
        return NoiseData(
            freq_hz=f_noise,
            nfmin_db=nfmin_db,
            gamma_opt=gamma_opt,
            rn_ohm=rn_ohm,
            z0_ohm=z0_val,
        )
    except Exception:  # noqa: BLE001
        return None


def from_skrf_network(ntwk: Any, *, source_path: Path | None = None) -> NetworkData:
    """Convert an in-memory ``skrf.Network`` object into an immutable ``NetworkData``."""
    freq_hz = np.asarray(ntwk.f, dtype=np.float64)
    if freq_hz.size == 0:
        raise ValueError("Touchstone file contains zero frequency points.")
    s = np.asarray(ntwk.s, dtype=np.complex128)
    z0_raw = np.asarray(ntwk.z0, dtype=np.complex128)

    if (
        z0_raw.ndim == 2
        and z0_raw.shape[0] > 0
        and np.array_equal(z0_raw, np.broadcast_to(z0_raw[0], z0_raw.shape))
    ):
        z0 = np.asarray(z0_raw[0], dtype=np.complex128)
    else:
        z0 = z0_raw

    noise = _extract_noise_data(ntwk)
    name = getattr(ntwk, "name", None) or (source_path.stem if source_path is not None else "")
    return NetworkData(
        freq_hz=freq_hz,
        s=s,
        z0=z0,
        source_path=source_path,
        name=str(name),
        noise=noise,
    )


def load_touchstone(path: str | Path) -> NetworkData:
    """Load `.sNp` / `.ts` (v1/v2/v2.1 mixed-mode), CITIFILE `.cti`, or MDIF `.mdf` read-only."""
    file_path = Path(path).resolve()
    if not file_path.exists():
        raise TouchstoneLoadError(f"Touchstone file not found: {file_path}")
    if not file_path.is_file():
        raise TouchstoneLoadError(f"Touchstone path is not a file: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix == ".cti":
        from rfauto_contract.io.citifile import load_citifile

        return load_citifile(file_path)
    if suffix == ".mdf":
        from rfauto_contract.io.mdif import load_mdif

        ds = load_mdif(file_path)
        if not ds.blocks:
            raise TouchstoneLoadError(f"MDIF file contains zero blocks: {file_path}")
        return ds.blocks[0].network

    # Dispatch Touchstone 2.1 / mixed-mode headers directly to touchstone21 parser.
    try:
        head = file_path.read_text(encoding="utf-8", errors="ignore")[:4096].lower()
    except OSError as exc:
        raise TouchstoneLoadError(f"Failed to read {file_path}: {exc}") from exc
    if ("[version]" in head and "2.1" in head) or "[mixed-mode order]" in head:
        from rfauto_contract.io.touchstone21 import load_touchstone_v21

        return load_touchstone_v21(file_path)

    try:
        return parse_touchstone_fast(file_path)
    except FallbackToSkrf:
        pass
    except (ValueError, IndexError) as exc:
        raise TouchstoneLoadError(f"Invalid Touchstone file {file_path}: {exc}") from exc

    try:
        import skrf

        ntwk = skrf.Network(str(file_path))
    except Exception as exc:
        raise TouchstoneLoadError(f"Failed to parse Touchstone file {file_path}: {exc}") from exc

    try:
        return from_skrf_network(ntwk, source_path=file_path)
    except (ValueError, IndexError) as exc:
        raise TouchstoneLoadError(f"Invalid network data in {file_path}: {exc}") from exc


def write_touchstone(
    data: NetworkData,
    path: str | Path,
    *,
    freq_unit: str = "ghz",
    fmt: str = "ri",
) -> Path:
    """Write a NetworkData instance to a standard Touchstone (.sNp) file."""
    import skrf

    target = Path(path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)

    freq = skrf.Frequency.from_f(data.freq_hz, unit="Hz")
    freq.unit = freq_unit
    z0_mat = data.z0_matrix()
    ntwk = skrf.Network(
        frequency=freq,
        s=data.s.copy(),
        z0=z0_mat.copy(),
        name=data.name or target.stem,
    )
    ntwk.write_touchstone(
        filename=target.stem,
        dir=str(target.parent),
        form=fmt,
        write_z0=True,
    )
    expected = target.parent / f"{target.stem}.s{data.n_ports}p"
    if expected != target and expected.exists():
        expected.replace(target)
    return target
