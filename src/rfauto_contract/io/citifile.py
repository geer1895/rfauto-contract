"""Read-only Keysight/HP CITIFILE (A.01.00 / A.01.01) parser -> NetworkData."""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np

from rfauto_contract.core.models import NetworkData
from rfauto_contract.core.text_io import PROGRESSIVE_ENCODINGS, read_text_auto
from rfauto_contract.io.touchstone import TouchstoneLoadError

_DATA_RE = re.compile(r"^DATA\s+S\[(\d+),(\d+)\]\s+(RI|MAGANGLE|DBANGLE)$", re.IGNORECASE)
_VAR_RE = re.compile(r"^VAR\s+(\S+)\s+(\S+)\s+(\d+)$", re.IGNORECASE)


def _pair_to_complex(a: float, b: float, fmt: str) -> complex:
    if fmt == "RI":
        return complex(a, b)
    if fmt == "MAGANGLE":
        rad = math.radians(b)
        return complex(a * math.cos(rad), a * math.sin(rad))
    if fmt == "DBANGLE":
        mag = 10.0 ** (a / 20.0)
        rad = math.radians(b)
        return complex(mag * math.cos(rad), mag * math.sin(rad))
    raise TouchstoneLoadError(f"Unsupported CITIFILE data format: {fmt!r}")


def parse_citifile_text(
    text: str,
    *,
    source_path: Path | None = None,
    z0_ohm: float = 50.0,
) -> NetworkData:
    """Parse CITIFILE A.01.00 / A.01.01 text into an immutable NetworkData object."""
    lines = [
        ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")
    ]
    if not lines or not lines[0].upper().startswith("CITIFILE"):
        raise TouchstoneLoadError("Missing CITIFILE header line.")

    name = source_path.name if source_path is not None else "citifile_network"
    n_freqs_decl: int | None = None
    data_specs: list[tuple[int, int, str] | None] = []
    freqs_list: list[float] = []
    data_blocks: list[list[tuple[float, float]]] = []

    i = 1
    while i < len(lines):
        ln = lines[i]
        up = ln.upper()
        if up.startswith("NAME "):
            name = ln.split(None, 1)[1].strip()
        elif up.startswith("VAR "):
            mv = _VAR_RE.match(ln)
            if mv and mv.group(1).upper() == "FREQ":
                n_freqs_decl = int(mv.group(3))
        elif up.startswith("DATA "):
            md = _DATA_RE.match(ln)
            if md:
                data_specs.append((int(md.group(1)), int(md.group(2)), md.group(3).upper()))
            else:
                # Tolerate non-S auxiliary DATA blocks (e.g., DATA Z0, DATA NOISE).
                data_specs.append(None)
        elif up == "VAR_LIST_BEGIN":
            i += 1
            while i < len(lines) and lines[i].upper() != "VAR_LIST_END":
                freqs_list.append(float(lines[i]))
                i += 1
        elif up == "BEGIN":
            cur_spec = data_specs[len(data_blocks)] if len(data_blocks) < len(data_specs) else None
            i += 1
            rows: list[tuple[float, float]] = []
            while i < len(lines) and lines[i].upper() != "END":
                if cur_spec is not None:
                    parts = [p.strip() for p in lines[i].replace(",", " ").split() if p.strip()]
                    if len(parts) < 2:
                        raise TouchstoneLoadError(f"Malformed CITIFILE data row: {lines[i]!r}")
                    rows.append((float(parts[0]), float(parts[1])))
                i += 1
            data_blocks.append(rows)
        i += 1

    if not freqs_list:
        raise TouchstoneLoadError("CITIFILE missing VAR_LIST_BEGIN frequency values.")
    if n_freqs_decl is not None and len(freqs_list) != n_freqs_decl:
        raise TouchstoneLoadError(
            f"CITIFILE declared {n_freqs_decl} frequencies, found {len(freqs_list)}."
        )
    if not data_specs or len(data_blocks) != len(data_specs):
        raise TouchstoneLoadError(
            f"CITIFILE DATA count ({len(data_specs)}) != BEGIN/END block count "
            f"({len(data_blocks)})."
        )

    s_pairs = [
        (spec, rows)
        for spec, rows in zip(data_specs, data_blocks, strict=True)
        if spec is not None
    ]
    if not s_pairs:
        raise TouchstoneLoadError("CITIFILE contains no S[i,j] DATA blocks.")

    n_freqs = len(freqs_list)
    n_ports = max(max(r, c) for (r, c, _), _ in s_pairs)
    s_mat = np.zeros((n_freqs, n_ports, n_ports), dtype=np.complex128)
    for (r_idx, c_idx, fmt), rows in s_pairs:
        if len(rows) != n_freqs:
            raise TouchstoneLoadError(
                f"CITIFILE block S[{r_idx},{c_idx}] has {len(rows)} rows, expected {n_freqs}."
            )
        for k, (a, b) in enumerate(rows):
            # Non-finite S-parameters are preserved read-only so checks.forensics.integrity
            # reports HARD_VIOLATION (matching touchstone_fast.py).
            s_mat[k, r_idx - 1, c_idx - 1] = _pair_to_complex(a, b, fmt)

    return NetworkData(
        freq_hz=np.asarray(freqs_list, dtype=np.float64),
        s=s_mat,
        z0=np.full(n_ports, z0_ohm, dtype=np.complex128),
        name=name,
        source_path=source_path,
    )


def load_citifile(path: str | Path, *, z0_ohm: float = 50.0) -> NetworkData:
    """Read-only load of a CITIFILE (.cti) file."""
    src = Path(path)
    if not src.is_file():
        raise TouchstoneLoadError(f"CITIFILE not found: {src}")
    try:
        text = read_text_auto(src, fallback_encodings=PROGRESSIVE_ENCODINGS)
    except UnicodeDecodeError as exc:
        raise TouchstoneLoadError(f"Failed to decode CITIFILE {src}: {exc}") from exc
    return parse_citifile_text(text, source_path=src, z0_ohm=z0_ohm)
