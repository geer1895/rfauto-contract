"""Touchstone (.sNp / .ts) adapter: pure-NumPy fast loader with lazy scikit-rf fallback."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import numpy as np

from rfauto_contract.core.models import NetworkData, NoiseData
from rfauto_contract.core.text_io import PROGRESSIVE_ENCODINGS, decode_text_bytes
from rfauto_contract.io.touchstone_fast import (
    FallbackToSkrf,
    parse_touchstone_comments,
    parse_touchstone_fast,
)


class TouchstoneLoadError(Exception):
    """Raised when a Touchstone (.sNp / .ts) file cannot be read or converted to NetworkData."""


def _extract_noise_from_touchstone_file(file_path: Path) -> tuple[bool, NoiseData | None]:
    """Read raw [Noise Data] directly from a Touchstone 2.x file without skrf warnings.

    Returns ``(has_noise_section, noise_data)``. Avoiding ``skrf.Network``'s noise
    correlation-matrix getters prevents divide-by-zero / invalid-sqrt RuntimeWarnings
    on files such as ``ts_ex_17.ts``.
    """
    import contextlib

    from rfauto_contract.core.text_io import read_text_auto
    from rfauto_contract.io.touchstone_fast import _build_noise_data, _parse_option_tokens

    try:
        text = read_text_auto(
            file_path, errors="replace", fallback_encodings=PROGRESSIVE_ENCODINGS
        )
    except OSError:
        return False, None

    freq_scale = 1e9
    z0_norm = 50.0
    in_noise = False
    has_noise_section = False
    noise_chunks: list[str] = []
    for raw in text.splitlines():
        clean = raw.split("!", 1)[0].strip()
        if not clean:
            continue
        if clean.startswith("#"):
            with contextlib.suppress(Exception):
                freq_scale, _, _, z0_norm = _parse_option_tokens(clean[1:].split())
            continue
        if clean.startswith("["):
            low = clean.lower()
            if low.startswith("[noise data]"):
                in_noise = True
                has_noise_section = True
            else:
                in_noise = False
            continue
        if in_noise:
            noise_chunks.append(clean)

    if not has_noise_section:
        return False, None
    if not noise_chunks:
        return True, None
    try:
        tokens = [float(t) for t in " ".join(noise_chunks).split()]
        return True, _build_noise_data(tokens, freq_scale, z0_norm)
    except Exception:  # noqa: BLE001
        return True, None


def _extract_noise_data(ntwk: Any, *, source_path: Path | None = None) -> NoiseData | None:
    """Safely extract 2-port noise parameters (Fmin, Gamma_opt, Rn)."""
    import warnings

    if source_path is not None and source_path.is_file():
        has_native, native_noise = _extract_noise_from_touchstone_file(source_path)
        if has_native:
            return native_noise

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
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore", RuntimeWarning)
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

    noise = _extract_noise_data(ntwk, source_path=source_path)
    port_names: tuple[str, ...] = ()
    is_renorm: bool | None = None
    hdr_warnings: tuple[str, ...] = ()
    if source_path is not None and source_path.is_file():
        from rfauto_contract.core.text_io import read_text_auto

        try:
            raw_text = read_text_auto(
                source_path, errors="replace", fallback_encodings=PROGRESSIVE_ENCODINGS
            )
            port_names, is_renorm, hdr_warnings = parse_touchstone_comments(
                raw_text.splitlines(), int(s.shape[1])
            )
        except OSError:
            pass
    name = getattr(ntwk, "name", None) or (source_path.stem if source_path is not None else "")
    return NetworkData(
        freq_hz=freq_hz,
        s=s,
        z0=z0,
        source_path=source_path,
        name=str(name),
        noise=noise,
        port_names=port_names,
        is_renormalized=is_renorm,
        header_warnings=hdr_warnings,
    )


_VERSION_RE = re.compile(r"^\[version\]\s*([0-9.]+)", re.IGNORECASE)
_SNIFF_MAX_BYTES = 16 * 1024 * 1024


def _sniff_needs_v21(file_path: Path) -> bool:
    """Stream the header (not just the first 4 KB) to detect TS 2.1 / mixed-mode files.

    Scans line by line, skipping comments and [Begin Information] blocks, and stops at
    the first [Network Data] / [Noise Data] keyword or bare numeric data row (TS 1.x),
    with a hard 16 MB safety cap. Matches ``[Version] 2.1`` exactly (a stray "2.1" in a
    comment no longer misroutes the file).
    """
    read = 0
    in_info = False
    seen_keyword = False
    with file_path.open("rb") as fh:
        raw_head = fh.read(_SNIFF_MAX_BYTES)
    text = decode_text_bytes(
        raw_head, errors="replace", fallback_encodings=PROGRESSIVE_ENCODINGS
    )
    for raw in text.splitlines():
        read += len(raw)
        if read > _SNIFF_MAX_BYTES:
            break
        line = raw.split("!", 1)[0].strip().lower()
        if not line:
            continue
        if in_info:
            if line.startswith("[end information]"):
                in_info = False
            continue
        if line.startswith("[begin information]"):
            in_info = True
            continue
        if line.startswith("["):
            seen_keyword = True
        m_ver = _VERSION_RE.match(line)
        if m_ver:
            if m_ver.group(1) == "2.1":
                return True
            continue
        if line.startswith("[mixed-mode order]"):
            return True
        if line.startswith(("[network data]", "[noise data]", "[end]")):
            break
        if not seen_keyword and (line[0].isdigit() or line[0] in "+-."):
            # TS 1.x data row reached (TS 2.x numeric [Reference] rows keep scanning).
            break
    return False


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
        import warnings

        from rfauto_contract.io.mdif import load_mdif

        ds = load_mdif(file_path)
        if not ds.blocks:
            raise TouchstoneLoadError(f"MDIF file contains zero blocks: {file_path}")
        if len(ds.blocks) > 1:
            warnings.warn(
                f"MDIF file {file_path.name} contains {len(ds.blocks)} sweep blocks; "
                "load_touchstone returned block 0 only. Use load_mdif() to inspect all blocks.",
                UserWarning,
                stacklevel=2,
            )
        return ds.blocks[0].network

    # Dispatch Touchstone 2.1 / mixed-mode headers directly to touchstone21 parser.
    try:
        needs_v21 = _sniff_needs_v21(file_path)
    except OSError as exc:
        raise TouchstoneLoadError(f"Failed to read {file_path}: {exc}") from exc
    if needs_v21:
        from rfauto_contract.io.touchstone21 import load_touchstone_v21

        return load_touchstone_v21(file_path)

    try:
        return parse_touchstone_fast(file_path)
    except FallbackToSkrf:
        pass
    except (ValueError, IndexError) as exc:
        raise TouchstoneLoadError(f"Invalid Touchstone file {file_path}: {exc}") from exc

    try:
        import io

        import skrf

        from rfauto_contract.core.text_io import read_text_auto

        buf = io.StringIO(
            read_text_auto(
                file_path, errors="replace", fallback_encodings=PROGRESSIVE_ENCODINGS
            )
        )
        buf.name = str(file_path)
        ntwk = skrf.Network(buf)
    except Exception as exc:
        raise TouchstoneLoadError(f"Failed to parse Touchstone file {file_path}: {exc}") from exc

    try:
        return from_skrf_network(ntwk, source_path=file_path)
    except (ValueError, IndexError) as exc:
        raise TouchstoneLoadError(f"Invalid network data in {file_path}: {exc}") from exc


_WRITE_FREQ_SCALE: dict[str, float] = {
    "HZ": 1.0,
    "KHZ": 1.0e3,
    "MHZ": 1.0e6,
    "GHZ": 1.0e9,
}


def write_touchstone(
    data: NetworkData,
    path: str | Path,
    *,
    freq_unit: str = "ghz",
    fmt: str = "ri",
) -> Path:
    """Write a NetworkData instance to a standard Touchstone (.sNp) file in pure UTF-8.

    Avoids scikit-rf's ``get_extn()`` truncation bug on multi-dot filenames (e.g.
    ``foo_s0.75.s2p``) and its ``ISO-8859-1`` encoding crash on Unicode comments/paths.
    Follows Touchstone v1.1 line wrapping (max 4 complex pairs per row for N >= 5) and
    preserves ``port_names``, ``is_renormalized=False``, and complex/varying ``z0``.
    """
    unit_u = freq_unit.strip().upper()
    if unit_u not in _WRITE_FREQ_SCALE:
        raise ValueError(
            f"Unsupported freq_unit {freq_unit!r}; expected one of: HZ, KHZ, MHZ, GHZ."
        )
    fmt_u = fmt.strip().upper()
    if fmt_u not in ("RI", "MA", "DB"):
        raise ValueError(f"Unsupported Touchstone format {fmt!r}; expected RI, MA, or DB.")

    target = Path(path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    freq_scale = _WRITE_FREQ_SCALE[unit_u]
    n_ports = data.n_ports
    z0_mat = data.z0_matrix()

    lines: list[str] = []
    if data.name:
        clean_name = " ".join(str(data.name).splitlines()).strip()
        if clean_name:
            lines.append(f"! {clean_name}")
    if data.port_names:
        for k, p_name in enumerate(data.port_names[:n_ports], start=1):
            clean_pn = " ".join(str(p_name).splitlines()).strip()
            if clean_pn:
                lines.append(f"! Port[{k}] = {clean_pn}")
    if data.is_renormalized is False:
        lines.append("!Data is not renormalized")

    z0_first_real = float(z0_mat[0, 0].real) if np.isfinite(z0_mat[0, 0].real) else 50.0
    is_real_z0 = bool(np.all(np.isfinite(z0_mat)) and np.allclose(z0_mat.imag, 0.0, atol=1e-12))
    is_uniform_real = is_real_z0 and bool(np.allclose(z0_mat.real, z0_first_real, atol=1e-9))
    is_const_freq = bool(
        data.n_freqs <= 1
        or (np.all(np.isfinite(z0_mat)) and np.allclose(z0_mat, z0_mat[0:1, :], atol=1e-9))
    )

    r_opt = z0_first_real if is_uniform_real else 50.0
    if not is_uniform_real:
        if is_const_freq:
            pairs_z = " ".join(
                f"{float(z0_mat[0, p].real):.10g} {float(z0_mat[0, p].imag):.10g}"
                for p in range(n_ports)
            )
            lines.append(f"! Port Impedance {pairs_z}")
        else:
            for k in range(data.n_freqs):
                pairs_z = " ".join(
                    f"{float(z0_mat[k, p].real):.10g} {float(z0_mat[k, p].imag):.10g}"
                    for p in range(n_ports)
                )
                lines.append(f"! Port Impedance {pairs_z}")

    lines.append(f"# {unit_u} S {fmt_u} R {r_opt:.10g}")

    for k in range(data.n_freqs):
        f_val = float(data.freq_hz[k]) / freq_scale
        f_str = f"{f_val:.10g}"
        if n_ports == 1:
            p00 = _format_ts_complex_pair(complex(data.s[k, 0, 0]), fmt_u)
            lines.append(f"{f_str} {p00}")
        elif n_ports == 2:
            pairs = [
                _format_ts_complex_pair(complex(data.s[k, 0, 0]), fmt_u),
                _format_ts_complex_pair(complex(data.s[k, 1, 0]), fmt_u),
                _format_ts_complex_pair(complex(data.s[k, 0, 1]), fmt_u),
                _format_ts_complex_pair(complex(data.s[k, 1, 1]), fmt_u),
            ]
            lines.append(f"{f_str} " + " ".join(pairs))
        else:
            for r in range(n_ports):
                row_pairs = [
                    _format_ts_complex_pair(complex(data.s[k, r, c]), fmt_u)
                    for c in range(n_ports)
                ]
                # Touchstone v1.1: up to 4 complex pairs per line.
                for chunk_start in range(0, len(row_pairs), 4):
                    chunk = " ".join(row_pairs[chunk_start : chunk_start + 4])
                    prefix = f"{f_str} " if (r == 0 and chunk_start == 0) else "  "
                    lines.append(prefix + chunk)

    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


def _format_ts_complex_pair(val: complex, fmt: str) -> str:
    if fmt == "RI":
        return f"{val.real:.10g} {val.imag:.10g}"
    if fmt == "MA":
        return f"{abs(val):.10g} {math.degrees(math.atan2(val.imag, val.real)):.10g}"
    if fmt == "DB":
        mag_db = 20.0 * math.log10(max(abs(val), 1e-15))
        return f"{mag_db:.10g} {math.degrees(math.atan2(val.imag, val.real)):.10g}"
    raise ValueError(f"Unsupported Touchstone format: {fmt!r}")


def _write_ts_noise_block(
    lines: list[str],
    noise: Any,
    raw_noise_lines: list[str] | None,
) -> None:
    if raw_noise_lines is not None:
        lines.append("[Noise Data]")
        lines.extend(raw_noise_lines)
        return
    if noise is None:
        return
    lines.append("[Noise Data]")
    z0_n = float(noise.z0_ohm)
    for i in range(noise.freq_hz.shape[0]):
        f_ghz = float(noise.freq_hz[i]) / 1e9
        nfmin = float(noise.nfmin_db[i])
        g = complex(noise.gamma_opt[i])
        g_mag = abs(g)
        g_ang = math.degrees(math.atan2(g.imag, g.real))
        rn_norm = float(noise.rn_ohm[i]) / z0_n
        lines.append(
            f"{f_ghz:.10g} {nfmin:.8g} {g_mag:.8g} {g_ang:.8g} {rn_norm:.8g}"
        )


def write_touchstone_file(
    net: NetworkData,
    out_path: str | Path,
    *,
    fmt: str = "RI",
    touchstone_version: str = "1.0",
    mixed_mode_order: list[str] | None = None,
    mixed_mode_ref_ohm: list[float] | None = None,
    raw_noise_lines: list[str] | None = None,
    comment: str | None = None,
    force: bool = False,
    source_path: Path | None = None,
) -> Path:
    """Write a NetworkData object to a Touchstone 1.x or 2.1 file without touching source."""
    dst = Path(out_path).resolve()
    if source_path is not None and dst == Path(source_path).resolve():
        raise ValueError(f"Refusing to overwrite input source file: {dst}")
    if dst.exists() and not force:
        raise FileExistsError(f"Refusing to overwrite existing file: {dst} (pass force=True).")

    fmt_u = fmt.upper()
    if fmt_u not in ("RI", "MA", "DB"):
        raise ValueError(f"Unsupported format {fmt!r}; expected RI, MA, or DB.")

    n_ports = net.n_ports
    z0_row = net.z0_matrix()[0].real
    z0_uniform = bool(np.allclose(z0_row, z0_row[0], atol=1e-9))
    use_v21 = (
        touchstone_version in ("2.0", "2.1")
        or mixed_mode_order is not None
        or mixed_mode_ref_ohm is not None
        or not z0_uniform
        or (net.noise is not None and n_ports == 2)
        or raw_noise_lines is not None
    )

    lines: list[str] = []
    if comment:
        lines.append(f"! {comment}")

    if use_v21:
        ver = "2.1" if mixed_mode_order is not None or touchstone_version == "2.1" else "2.0"
        lines.append(f"[Version] {ver}")
        opt_r = (
            float(net.noise.z0_ohm)
            if (net.noise is not None and n_ports == 2 and float(net.noise.z0_ohm) > 0.0)
            else 50.0
        )
        lines.append(f"# GHZ S {fmt_u} R {opt_r:.8g}")
        lines.append(f"[Number of Ports] {n_ports}")
        if n_ports == 2:
            lines.append("[Two-Port Data Order] 21_12")
        lines.append(f"[Number of Frequencies] {net.n_freqs}")
        if net.noise is not None and n_ports == 2:
            lines.append(f"[Number of Noise Frequencies] {net.noise.freq_hz.shape[0]}")
        elif raw_noise_lines is not None and n_ports == 2:
            lines.append(f"[Number of Noise Frequencies] {len(raw_noise_lines)}")
        if mixed_mode_ref_ohm is not None:
            refs_str = " ".join(f"{r:.8g}" for r in mixed_mode_ref_ohm)
            lines.append(f"[Reference] {refs_str}")
        else:
            refs_str = " ".join(f"{float(r):.8g}" for r in z0_row)
            lines.append(f"[Reference] {refs_str}")
        if mixed_mode_order is not None:
            lines.append(f"[Mixed-Mode Order] {' '.join(mixed_mode_order)}")
        lines.append("[Matrix Format] Full")
        lines.append("[Network Data]")
    else:
        lines.append(f"# GHZ S {fmt_u} R {float(z0_row[0]):.8g}")

    for k in range(net.n_freqs):
        f_ghz = float(net.freq_hz[k]) / 1e9
        if n_ports == 2:
            pairs = [
                _format_ts_complex_pair(complex(net.s[k, 0, 0]), fmt_u),
                _format_ts_complex_pair(complex(net.s[k, 1, 0]), fmt_u),
                _format_ts_complex_pair(complex(net.s[k, 0, 1]), fmt_u),
                _format_ts_complex_pair(complex(net.s[k, 1, 1]), fmt_u),
            ]
            lines.append(f"{f_ghz:.10g} " + " ".join(pairs))
        else:
            for r in range(n_ports):
                row_pairs = [
                    _format_ts_complex_pair(complex(net.s[k, r, c]), fmt_u)
                    for c in range(n_ports)
                ]
                prefix = f"{f_ghz:.10g} " if r == 0 else "  "
                lines.append(prefix + " ".join(row_pairs))

    if use_v21 and (net.noise is not None or raw_noise_lines is not None):
        _write_ts_noise_block(lines, net.noise, raw_noise_lines)
    if use_v21:
        lines.append("[End]")

    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dst
