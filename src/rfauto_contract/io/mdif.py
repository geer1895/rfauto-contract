"""Read-only Generalized MDIF (.mdf) multi-sweep parser -> MdifDataset."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from rfauto_contract.core.models import NetworkData
from rfauto_contract.core.text_io import PROGRESSIVE_ENCODINGS, read_text_auto
from rfauto_contract.io.touchstone import TouchstoneLoadError

_VAR_DECL_RE = re.compile(
    r"^VAR\s+(\S+)\s*\(\s*(real|int|integer|string)\s*\)\s*=\s*(.+)$",
    re.IGNORECASE,
)
_S_COL_RE = re.compile(r"^S\[(\d+),(\d+)\]$", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class MdifBlock:
    """Single swept operating point / corner extracted from an MDIF file."""

    block_name: str
    params: dict[str, Any]
    network: NetworkData


@dataclass(frozen=True, slots=True)
class MdifDataset:
    """Collection of swept NetworkData blocks parsed from a Generalized MDIF (.mdf) file."""

    blocks: list[MdifBlock]
    var_names: list[str]
    source_path: Path | None = None


def _coerce_var(raw: str, kind: str) -> Any:
    k = kind.lower()
    val = raw.strip()
    if k == "string":
        if len(val) >= 2 and val[0] == '"' and val[-1] == '"':
            return val[1:-1]
        return val
    if k in ("int", "integer"):
        return int(float(val))
    return float(val)


def _pair_to_complex(a: float, b: float, fmt: str) -> complex:
    if fmt == "RI":
        return complex(a, b)
    if fmt == "MA":
        rad = math.radians(b)
        return complex(a * math.cos(rad), a * math.sin(rad))
    if fmt == "DB":
        mag = 10.0 ** (a / 20.0)
        rad = math.radians(b)
        return complex(mag * math.cos(rad), mag * math.sin(rad))
    raise TouchstoneLoadError(f"Unsupported MDIF data format: {fmt!r}")


def _parse_block_data(
    block_name: str,
    header_cols: list[str],
    rows: list[list[float]],
    fmt: str,
    f_scale: float,
    z0_ohm: float,
    source_path: Path | None,
) -> NetworkData:
    if not rows:
        raise TouchstoneLoadError(f"Empty MDIF block {block_name!r}.")

    # Determine S-matrix coordinates and exact row column offsets (skipping non-S columns).
    col_specs: list[tuple[int, int, int]] = []  # (r, c, col_offset)
    if header_cols:
        cur_off = 1
        col_i = 1
        while col_i < len(header_cols):
            raw_col = header_cols[col_i]
            clean_col = re.sub(r"\([^)]*\)", "", raw_col)
            ms = _S_COL_RE.match(clean_col)
            if ms:
                col_specs.append((int(ms.group(1)) - 1, int(ms.group(2)) - 1, cur_off))
                cur_off += 2
                col_i += 1
            elif (
                "(real)" in raw_col.lower()
                and col_i + 1 < len(header_cols)
                and "(imag)" in header_cols[col_i + 1].lower()
            ):
                cur_off += 2
                col_i += 2
            elif "(complex)" in raw_col.lower():
                cur_off += 2
                col_i += 1
            else:
                cur_off += 1
                col_i += 1
        expected_len = cur_off
    coords = [(r, c) for r, c, _ in col_specs]
    n_vals = len(rows[0]) - 1
    if not coords:
        # Infer standard Touchstone order when % header omits explicit S[i,j] names.
        n_pairs = n_vals // 2
        n_p = int(round(math.sqrt(n_pairs)))
        if n_p * n_p != n_pairs or n_p < 1:
            raise TouchstoneLoadError(
                f"Cannot infer port count for MDIF block {block_name!r} with {n_vals} values/row."
            )
        if n_p == 2:
            coords = [(0, 0), (1, 0), (0, 1), (1, 1)]
        else:
            coords = [(r, c) for r in range(n_p) for c in range(n_p)]
        col_specs = [(r, c, 1 + 2 * idx) for idx, (r, c) in enumerate(coords)]
        expected_len = 1 + 2 * len(coords)
    n_ports = max(max(r, c) for r, c in coords) + 1

    freqs = np.zeros(len(rows), dtype=np.float64)
    s_mat = np.zeros((len(rows), n_ports, n_ports), dtype=np.complex128)
    for k, row in enumerate(rows):
        if len(row) < expected_len:
            raise TouchstoneLoadError(
                f"MDIF block {block_name!r} row {k} has {len(row)} values, expected {expected_len}."
            )
        freqs[k] = row[0] * f_scale
        for r, c, off in col_specs:
            s_mat[k, r, c] = _pair_to_complex(row[off], row[off + 1], fmt)

    return NetworkData(
        freq_hz=freqs,
        s=s_mat,
        z0=np.full(n_ports, z0_ohm, dtype=np.complex128),
        name=block_name,
        source_path=source_path,
    )


def parse_mdif_text(
    text: str,
    *,
    source_path: Path | None = None,
    default_z0_ohm: float = 50.0,
) -> MdifDataset:
    """Parse Generalized MDIF (.mdf) multi-parameter sweep text into MdifDataset."""
    cur_vars: dict[str, Any] = {}
    all_var_names: list[str] = []
    blocks: list[MdifBlock] = []
    in_block = False
    block_name = ""
    header_cols: list[str] = []
    rows: list[list[float]] = []
    fmt = "RI"
    f_scale = 1.0
    z0_val = default_z0_ohm

    for raw_line in text.splitlines():
        line = raw_line.split("!", 1)[0].strip()
        if not line:
            continue
        if line.startswith("#"):
            toks = line[1:].upper().split()
            j = 0
            while j < len(toks):
                t = toks[j]
                if t == "HZ":
                    f_scale = 1.0
                elif t == "KHZ":
                    f_scale = 1e3
                elif t == "MHZ":
                    f_scale = 1e6
                elif t == "GHZ":
                    f_scale = 1e9
                elif t in ("RI", "MA", "DB"):
                    fmt = t
                elif t == "R" and j + 1 < len(toks):
                    z0_val = float(toks[j + 1])
                    j += 1
                j += 1
            continue
        mv = _VAR_DECL_RE.match(line)
        if mv:
            vname = mv.group(1)
            vval = _coerce_var(mv.group(3), mv.group(2))
            cur_vars[vname] = vval
            if vname not in all_var_names:
                all_var_names.append(vname)
            continue
        up = line.upper()
        if up.startswith("BEGIN"):
            in_block = True
            parts = line.split(None, 1)
            block_name = parts[1].strip() if len(parts) > 1 else f"block_{len(blocks)}"
            if block_name.upper() == "DSCRDATA":
                raise TouchstoneLoadError(
                    f"Unsupported non-S-parameter MDIF block {block_name!r} "
                    f"(discrete/metadata block)."
                )
            header_cols = []
            rows = []
            continue
        if up.startswith("END") and in_block:
            net = _parse_block_data(
                block_name, header_cols, rows, fmt, f_scale, z0_val, source_path
            )
            blocks.append(MdifBlock(block_name=block_name, params=dict(cur_vars), network=net))
            in_block = False
            continue
        if in_block:
            if line.startswith("%"):
                # Preserve (real)/(imag)/(complex) qualifiers for column-offset tracking.
                header_cols = line[1:].split()
            else:
                try:
                    rows.append([float(x) for x in line.replace(",", " ").split()])
                except ValueError as exc:
                    raise TouchstoneLoadError(
                        f"Unsupported non-S-parameter or non-numeric MDIF block "
                        f"{block_name!r}: {exc}"
                    ) from exc

    if not blocks:
        raise TouchstoneLoadError("MDIF file contains no valid BEGIN..END data blocks.")
    return MdifDataset(blocks=blocks, var_names=all_var_names, source_path=source_path)


def load_mdif(path: str | Path, *, default_z0_ohm: float = 50.0) -> MdifDataset:
    """Read-only load of a Generalized MDIF (.mdf) file."""
    src = Path(path)
    if not src.is_file():
        raise TouchstoneLoadError(f"MDIF file not found: {src}")
    try:
        text = read_text_auto(src, fallback_encodings=PROGRESSIVE_ENCODINGS)
    except UnicodeDecodeError as exc:
        raise TouchstoneLoadError(f"Failed to decode MDIF file {src}: {exc}") from exc
    return parse_mdif_text(
        text, source_path=src, default_z0_ohm=default_z0_ohm
    )
