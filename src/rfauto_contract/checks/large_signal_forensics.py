"""Read-only large-signal forensics for raw X-parameter (.xnp) and Load-Pull datasets.

Checks thermodynamic energy conservation, PAE/drain-efficiency consistency, passive Smith
region boundaries, small-signal X^(S) vs .s2p correspondence, low-drive conjugate X^(T)
leakage, and optional thermal junction SOA without mutating source files.
"""

from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np

from rfauto_contract.core.renorm import renormalize_network
from rfauto_contract.core.text_io import read_text_auto
from rfauto_contract.io.touchstone import TouchstoneLoadError, load_touchstone

_FREQ_SCALES = {
    "HZ": 1.0,
    "KHZ": 1e3,
    "MHZ": 1e6,
    "GHZ": 1e9,
}

_X_S_RE = re.compile(r"^xs(\d)(\d)_(re|im)$")
_X_T_RE = re.compile(r"^xt(\d)(\d)_(re|im)$")
_MDIF_VAR_RE = re.compile(
    r"^VAR\s+(\S+)\s*(?:\(\s*(real|int|integer|string)\s*\))?\s*=\s*(.+)$",
    re.IGNORECASE,
)
_MDIF_XS_COL_RE = re.compile(r"^x[_]?s(?:\[?(\d+)[_,](\d+)\]?|(\d)(\d))$", re.IGNORECASE)
_MDIF_XT_COL_RE = re.compile(r"^x[_]?t(?:\[?(\d+)[_,](\d+)\]?|(\d)(\d))$", re.IGNORECASE)
_MDIF_XS4_COL_RE = re.compile(
    r"^x[_]?s\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]$", re.IGNORECASE
)
_MDIF_XT4_COL_RE = re.compile(
    r"^x[_]?t\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]$", re.IGNORECASE
)
_MDIF_XF_COL_RE = re.compile(r"^x[_]?f\[\s*(\d+)\s*,\s*(\d+)\s*\]$", re.IGNORECASE)
_MDIF_S_COL_RE = re.compile(r"^s\[(\d+),(\d+)\]$", re.IGNORECASE)


def _parse_option_line_ls(
    line: str, f_scale: float, data_fmt: str, z0_val: float, label: str
) -> tuple[float, str, float]:
    """Shared parser for ``# <UNIT> [RI|MA|DB] R <Z0>`` option lines."""
    toks = line[1:].upper().split()
    i = 0
    while i < len(toks):
        tok = toks[i]
        if tok in _FREQ_SCALES:
            f_scale = _FREQ_SCALES[tok]
        elif tok in ("RI", "MA", "DB"):
            data_fmt = tok
        elif tok == "R" and i + 1 < len(toks):
            z0_val = _parse_float(toks[i + 1], f"{label} R")
            i += 1
        i += 1
    return f_scale, data_fmt, z0_val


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
    raise ValueError(f"Unsupported complex format {fmt!r}; expected RI, MA, or DB.")


def _parse_mdif_xnp_text(text: str, src: Path) -> dict[str, Any]:
    """Parse Keysight MDIF-formatted ``.xnp`` (``VAR`` / ``BEGIN`` / ``END`` blocks)."""
    f_scale = 1.0
    z0_val = 50.0
    data_fmt = "RI"
    outer_vars: dict[str, Any] = {}
    block_vars: dict[str, Any] = {}
    in_block = False
    block_name = ""
    header_cols: list[str] = []
    block_rows: list[list[float]] = []
    points: list[dict[str, Any]] = []

    def _flush_block() -> None:
        nonlocal header_cols, block_rows, block_name
        if not block_rows:
            return
        eff_vars = {**outer_vars, **block_vars}
        # Map header columns (handling % freq(real) XS[1,1](complex) and XS[p,h,q,k](complex))
        clean_cols: list[tuple[str, str]] = []
        for raw_c in header_cols:
            low = raw_c.lower()
            kind = "complex" if "(complex)" in low else "real"
            base = re.sub(r"\([^)]*\)", "", raw_c).strip()
            clean_cols.append((base, kind))

        freq_off: int | None = None
        local_f_scale = f_scale
        pin_off: int | None = None
        opt_offs: dict[str, int] = {}
        xs_pairs: dict[tuple[int, int], tuple[int, int]] = {}
        xt_pairs: dict[tuple[int, int], tuple[int, int]] = {}
        xs4_pairs: dict[tuple[int, int, int, int], tuple[int, int]] = {}
        xt4_pairs: dict[tuple[int, int, int, int], tuple[int, int]] = {}
        xf_pairs: dict[tuple[int, int], tuple[int, int]] = {}
        xs_ri: dict[tuple[int, int, str], int] = {}
        xt_ri: dict[tuple[int, int, str], int] = {}
        harm_off: int | None = None

        cur_off = 0
        idx_c = 0
        while idx_c < len(clean_cols):
            base, kind = clean_cols[idx_c]
            norm = _norm_key(base)
            b_low = base.lower()
            if norm in ("freq_hz", "f_hz"):
                freq_off = cur_off
                local_f_scale = 1.0
                cur_off += 1
                idx_c += 1
                continue
            if norm in ("freq_ghz", "f_ghz"):
                freq_off = cur_off
                local_f_scale = 1e9
                cur_off += 1
                idx_c += 1
                continue
            if norm in ("freq_mhz", "f_mhz"):
                freq_off = cur_off
                local_f_scale = 1e6
                cur_off += 1
                idx_c += 1
                continue
            if norm in ("freq", "frequency", "fund_1", "f0"):
                freq_off = cur_off
                cur_off += 1
                idx_c += 1
                continue
            if norm in ("pin_dbm", "pin", "pavs_dbm", "power_dbm"):
                pin_off = cur_off
                cur_off += 1
                idx_c += 1
                continue
            if norm in ("harm", "harmonic", "h", "order"):
                harm_off = cur_off
                cur_off += 1
                idx_c += 1
                continue
            if norm in ("pout_dbm", "pdc_w", "pdiss_w", "pae_pct", "drain_eff_pct", "imd3_dbc"):
                opt_offs[norm] = cur_off
                cur_off += 1
                idx_c += 1
                continue

            m_xs4 = _MDIF_XS4_COL_RE.match(b_low)
            m_xt4 = _MDIF_XT4_COL_RE.match(b_low)
            m_xf = _MDIF_XF_COL_RE.match(b_low)
            if m_xs4 and kind == "complex":
                p_i, h_i, q_i, k_i = (int(g) for g in m_xs4.groups())
                xs4_pairs[(p_i, h_i, q_i, k_i)] = (cur_off, cur_off + 1)
                if h_i == 1 and k_i == 1:
                    xs_pairs[(p_i - 1, q_i - 1)] = (cur_off, cur_off + 1)
                cur_off += 2
                idx_c += 1
                continue
            if m_xt4 and kind == "complex":
                p_i, h_i, q_i, k_i = (int(g) for g in m_xt4.groups())
                xt4_pairs[(p_i, h_i, q_i, k_i)] = (cur_off, cur_off + 1)
                if h_i == 1 and k_i == 1:
                    xt_pairs[(p_i - 1, q_i - 1)] = (cur_off, cur_off + 1)
                cur_off += 2
                idx_c += 1
                continue
            if m_xf and kind == "complex":
                p_i, h_i = int(m_xf.group(1)), int(m_xf.group(2))
                xf_pairs[(p_i, h_i)] = (cur_off, cur_off + 1)
                cur_off += 2
                idx_c += 1
                continue

            m_xs = _MDIF_XS_COL_RE.match(b_low) or _MDIF_S_COL_RE.match(b_low)
            m_xt = _MDIF_XT_COL_RE.match(b_low)
            if m_xs and kind == "complex":
                g = m_xs.groups()
                r = int(g[0] or g[2]) - 1
                c = int(g[1] or g[3]) - 1
                xs_pairs[(r, c)] = (cur_off, cur_off + 1)
                cur_off += 2
                idx_c += 1
                continue
            if m_xt and kind == "complex":
                g = m_xt.groups()
                r = int(g[0] or g[2]) - 1
                c = int(g[1] or g[3]) - 1
                xt_pairs[(r, c)] = (cur_off, cur_off + 1)
                cur_off += 2
                idx_c += 1
                continue
            ms_ri = _X_S_RE.match(norm)
            if ms_ri:
                xs_ri[(int(ms_ri.group(1)) - 1, int(ms_ri.group(2)) - 1, ms_ri.group(3))] = cur_off
                cur_off += 1
                idx_c += 1
                continue
            mt_ri = _X_T_RE.match(norm)
            if mt_ri:
                xt_ri[(int(mt_ri.group(1)) - 1, int(mt_ri.group(2)) - 1, mt_ri.group(3))] = cur_off
                cur_off += 1
                idx_c += 1
                continue
            cur_off += 2 if kind == "complex" else 1
            idx_c += 1

        var_freq: float | None = None
        for vk in ("freq_hz", "freq_ghz", "freq", "fund_1", "f0"):
            if vk in eff_vars:
                raw_vf = eff_vars[vk]
                if isinstance(raw_vf, (int, float)):
                    var_freq = float(raw_vf) * (1e9 if vk == "freq_ghz" else f_scale)
                    break
        var_pin: float | None = None
        for pk in ("pin_dbm", "pin", "pavs_dbm", "drive_dbm"):
            if pk in eff_vars and isinstance(eff_vars[pk], (int, float)):
                var_pin = float(eff_vars[pk])
                break

        if xs_pairs:
            n_ports = max(max(r, c) for r, c in xs_pairs) + 1
        elif xs_ri:
            n_ports = max(max(r, c) for r, c, _ in xs_ri) + 1
        elif xs4_pairs:
            n_ports = max(max(p_i, q_i) for p_i, _, q_i, _ in xs4_pairs)
        else:
            # Skip non-X-parameter MDIF metadata blocks (e.g. DC/bias tables)
            return

        harm_points_by_h: dict[int, list[dict[str, Any]]] = {}
        for row in block_rows:
            harm_idx = (
                int(round(row[harm_off]))
                if (harm_off is not None and harm_off < len(row))
                else 1
            )
            if freq_off is not None and freq_off < len(row):
                f_hz = row[freq_off] * local_f_scale
            elif var_freq is not None:
                f_hz = var_freq
            else:
                raise ValueError(
                    f"MDIF .xnp block {block_name!r} missing frequency column or VAR freq."
                )
            x_s = [
                [
                    _pair_to_complex(row[xs_pairs[(r, c)][0]], row[xs_pairs[(r, c)][1]], data_fmt)
                    if (r, c) in xs_pairs
                    else complex(
                        row[xs_ri[(r, c, "re")]] if (r, c, "re") in xs_ri else 0.0,
                        row[xs_ri[(r, c, "im")]] if (r, c, "im") in xs_ri else 0.0,
                    )
                    for c in range(n_ports)
                ]
                for r in range(n_ports)
            ]
            x_t: list[list[complex]] | None = None
            if xt_pairs or xt_ri:
                x_t = [
                    [
                        _pair_to_complex(
                            row[xt_pairs[(r, c)][0]], row[xt_pairs[(r, c)][1]], data_fmt
                        )
                        if (r, c) in xt_pairs
                        else complex(
                            row[xt_ri[(r, c, "re")]] if (r, c, "re") in xt_ri else 0.0,
                            row[xt_ri[(r, c, "im")]] if (r, c, "im") in xt_ri else 0.0,
                        )
                        for c in range(n_ports)
                    ]
                    for r in range(n_ports)
                ]
            pin_val = (
                row[pin_off] if (pin_off is not None and pin_off < len(row)) else var_pin
            )
            if harm_idx != 1:
                harm_points_by_h.setdefault(harm_idx, []).append(
                    {"freq_hz": f_hz, "harmonic": harm_idx, "x_s": x_s, "x_t": x_t}
                )
                continue
            rec: dict[str, Any] = {
                "freq_hz": f_hz,
                "pin_dbm": pin_val,
                "x_s": x_s,
                "x_t": x_t,
            }
            # Preserve higher-order 4-index X-parameters (h >= 2 or k >= 2) and XF terms.
            xs_h: dict[str, complex] = {}
            for (p_i, h_i, q_i, k_i), (i_a, i_b) in xs4_pairs.items():
                if (h_i != 1 or k_i != 1) and max(i_a, i_b) < len(row):
                    xs_h[f"{p_i},{h_i},{q_i},{k_i}"] = _pair_to_complex(
                        row[i_a], row[i_b], data_fmt
                    )
            if xs_h:
                rec["x_s_harmonics"] = xs_h
            xt_h: dict[str, complex] = {}
            for (p_i, h_i, q_i, k_i), (i_a, i_b) in xt4_pairs.items():
                if (h_i != 1 or k_i != 1) and max(i_a, i_b) < len(row):
                    xt_h[f"{p_i},{h_i},{q_i},{k_i}"] = _pair_to_complex(
                        row[i_a], row[i_b], data_fmt
                    )
            if xt_h:
                rec["x_t_harmonics"] = xt_h
            if xf_pairs:
                xf_d: dict[str, complex] = {}
                for (p_i, h_i), (i_a, i_b) in xf_pairs.items():
                    if max(i_a, i_b) < len(row):
                        xf_d[f"{p_i},{h_i}"] = _pair_to_complex(row[i_a], row[i_b], data_fmt)
                if xf_d:
                    rec["x_f"] = xf_d
            for opt_k, off in opt_offs.items():
                if off < len(row):
                    rec[opt_k] = row[off]
            points.append(rec)
        if harm_points_by_h and points:
            points[-1]["higher_harmonic_rows"] = harm_points_by_h

    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.split("!", 1)[0].strip()
        if not line:
            continue
        if line.startswith("#"):
            f_scale, data_fmt, z0_val = _parse_option_line_ls(
                line, f_scale, data_fmt, z0_val, f"line {lineno}"
            )
            continue
        m_var = _MDIF_VAR_RE.match(line)
        if m_var:
            vname = _norm_key(m_var.group(1))
            vkind = (m_var.group(2) or "real").lower()
            vraw = m_var.group(3).strip()
            parsed_val: Any
            if vkind == "string":
                parsed_val = vraw.strip('"')
            elif vkind in ("int", "integer"):
                parsed_val = int(float(vraw))
            else:
                try:
                    parsed_val = float(vraw)
                except ValueError:
                    parsed_val = vraw
            if in_block:
                block_vars[vname] = parsed_val
            else:
                outer_vars[vname] = parsed_val
            continue
        up = line.upper()
        if up.startswith("BEGIN"):
            in_block = True
            block_name = line.split(None, 1)[1].strip() if len(line.split()) > 1 else "XDATA"
            block_vars = {}
            header_cols = []
            block_rows = []
            continue
        if up == "END" or up.startswith("END "):
            if in_block:
                _flush_block()
                in_block = False
                block_vars = {}
            continue
        if in_block:
            if line.startswith("%"):
                header_cols = line[1:].replace(",", " ").replace("\t", " ").split()
                # Rejoin tokens like S[1,1](complex) if split at comma inside brackets
                merged: list[str] = []
                for tok in header_cols:
                    if merged and "[" in merged[-1] and "]" not in merged[-1]:
                        merged[-1] = merged[-1] + "," + tok
                    else:
                        merged.append(tok)
                header_cols = merged
                continue
            vals_raw = line.replace(",", " ").replace("\t", " ").split()
            try:
                block_rows.append([_parse_float(v, f"line {lineno}") for v in vals_raw])
            except ValueError:
                continue

    if in_block and block_rows:
        _flush_block()
    if not points:
        raise ValueError(f"MDIF .xnp file contains no X-parameter data points: {src}")
    return {
        "format": "xnp_mdif",
        "source_path": str(src),
        "z0_ohm": z0_val,
        "points": points,
    }


def _finite_or_none(val: float | None, digits: int = 8) -> float | None:
    if val is None or not math.isfinite(val):
        return None
    return round(float(val), digits)


def _dbm_to_w(dbm: float) -> float:
    return float(10.0 ** ((dbm - 30.0) / 10.0))


def _w_to_dbm(watts: float) -> float | None:
    if watts <= 0.0 or not math.isfinite(watts):
        return None
    return 10.0 * math.log10(watts) + 30.0


def _norm_key(raw: str) -> str:
    s = raw.strip().lower()
    s = s.replace("%", "pct")
    s = re.sub(r"[^a-z0-9]+", "_", s)
    return s.strip("_")


def _parse_float(raw: Any, label: str) -> float:
    try:
        return float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Non-numeric value for {label}: {raw!r}") from exc


def _parse_complex_pair(obj: Any) -> complex:
    if isinstance(obj, complex):
        return obj
    if isinstance(obj, dict):
        if "re" in obj and "im" in obj:
            return complex(_parse_float(obj["re"], "re"), _parse_float(obj["im"], "im"))
        if "mag" in obj and "phase_deg" in obj:
            mag = _parse_float(obj["mag"], "mag")
            ang = math.radians(_parse_float(obj["phase_deg"], "phase_deg"))
            return complex(mag * math.cos(ang), mag * math.sin(ang))
    if isinstance(obj, (list, tuple)) and len(obj) == 2:
        return complex(_parse_float(obj[0], "complex[0]"), _parse_float(obj[1], "complex[1]"))
    if isinstance(obj, str):
        parts = [p for p in obj.replace(",", " ").split() if p]
        if len(parts) == 2:
            return complex(
                _parse_float(parts[0], "complex[0]"),
                _parse_float(parts[1], "complex[1]"),
            )
        if len(parts) == 1:
            return complex(_parse_float(parts[0], "complex[0]"), 0.0)
    if isinstance(obj, (int, float)):
        return complex(float(obj), 0.0)
    raise ValueError(f"Unsupported complex representation: {obj!r}")


def _parse_matrix(raw: Any, label: str) -> list[list[complex]]:
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{label} must be a non-empty 2D list.")
    n = len(raw)
    mat: list[list[complex]] = []
    for r_idx, row in enumerate(raw):
        if not isinstance(row, list) or len(row) != n:
            raise ValueError(f"{label} row {r_idx} must have length {n}.")
        mat.append([_parse_complex_pair(cell) for cell in row])
    return mat


def parse_xnp_file(path: str | Path) -> dict[str, Any]:
    """Parse a raw .xnp dataset (JSON schema or tabular/option-line text) read-only."""
    src = Path(path)
    if not src.is_file():
        raise ValueError(f"X-parameter file not found: {src}")
    try:
        text = read_text_auto(src, errors="replace")
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"Failed to read X-parameter file {src}: {exc}") from exc
    stripped = text.strip()
    if not stripped:
        raise ValueError(f"X-parameter file is empty: {src}")

    if stripped.startswith("{"):
        try:
            doc = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in X-parameter file {src}: {exc}") from exc
        if not isinstance(doc, dict):
            raise ValueError("JSON .xnp root must be an object.")
        z0 = _parse_float(doc.get("z0_ohm", 50.0), "z0_ohm")
        raw_pts = doc.get("points")
        if isinstance(raw_pts, list) and raw_pts:
            points: list[dict[str, Any]] = []
            for idx, pt in enumerate(raw_pts):
                if not isinstance(pt, dict):
                    raise ValueError(f".xnp point {idx} must be an object.")
                if "freq_hz" in pt:
                    f_hz = _parse_float(pt["freq_hz"], f"points[{idx}].freq_hz")
                elif "freq_ghz" in pt:
                    f_hz = _parse_float(pt["freq_ghz"], f"points[{idx}].freq_ghz") * 1e9
                else:
                    raise ValueError(f".xnp point {idx} missing freq_hz / freq_ghz.")
                pin_dbm = (
                    _parse_float(pt["pin_dbm"], f"points[{idx}].pin_dbm")
                    if pt.get("pin_dbm") is not None
                    else None
                )
                if "x_s" in pt:
                    x_s = _parse_matrix(pt["x_s"], f"points[{idx}].x_s")
                elif "x_s_re" in pt:
                    xs_re = np.asarray(pt["x_s_re"], dtype=np.float64)
                    xs_im = np.asarray(pt.get("x_s_im", np.zeros_like(xs_re)), dtype=np.float64)
                    if (
                        xs_re.shape != xs_im.shape
                        or xs_re.ndim != 2
                        or xs_re.shape[0] != xs_re.shape[1]
                    ):
                        raise ValueError(
                            f".xnp point {idx} x_s_re/x_s_im must be square 2D arrays."
                        )
                    x_s = [
                        [
                            complex(float(xs_re[r, c]), float(xs_im[r, c]))
                            for c in range(xs_re.shape[1])
                        ]
                        for r in range(xs_re.shape[0])
                    ]
                else:
                    raise ValueError(f".xnp point {idx} missing 'x_s' matrix.")
                if pt.get("x_t") is not None:
                    x_t: list[list[complex]] | None = _parse_matrix(pt["x_t"], f"points[{idx}].x_t")
                elif pt.get("x_t_re") is not None:
                    xt_re = np.asarray(pt["x_t_re"], dtype=np.float64)
                    xt_im = np.asarray(pt.get("x_t_im", np.zeros_like(xt_re)), dtype=np.float64)
                    if (
                        xt_re.shape != xt_im.shape
                        or xt_re.ndim != 2
                        or xt_re.shape[0] != xt_re.shape[1]
                    ):
                        raise ValueError(
                            f".xnp point {idx} x_t_re/x_t_im must be square 2D arrays."
                        )
                    x_t = [
                        [
                            complex(float(xt_re[r, c]), float(xt_im[r, c]))
                            for c in range(xt_re.shape[1])
                        ]
                        for r in range(xt_re.shape[0])
                    ]
                else:
                    x_t = None
                if x_t is not None and len(x_t) != len(x_s):
                    raise ValueError(f".xnp point {idx} x_t shape must match x_s shape.")
                rec: dict[str, Any] = {
                    "freq_hz": f_hz,
                    "pin_dbm": pin_dbm,
                    "x_s": x_s,
                    "x_t": x_t,
                }
                for opt_k in (
                    "pout_dbm",
                    "pdc_w",
                    "pdiss_w",
                    "pae_pct",
                    "drain_eff_pct",
                    "imd3_dbc",
                ):
                    if pt.get(opt_k) is not None:
                        rec[opt_k] = _parse_float(pt[opt_k], f"points[{idx}].{opt_k}")
                points.append(rec)
            fmt_tag = (
                "phd_x_parameters"
                if doc.get("model_kind") == "phd_x_parameters"
                else "xnp_json"
            )
            return {
                "format": fmt_tag,
                "source_path": str(src),
                "z0_ohm": z0,
                "points": points,
            }

        if doc.get("model_kind") == "phd_x_parameters" or "x_s_re" in doc:
            return _parse_phd_x_parameters_doc(doc, src, z0)

        raise ValueError("JSON .xnp must contain a non-empty 'points' array.")

    # Detect Keysight MDIF .xnp format (VAR / BEGIN / END blocks).
    if re.search(r"^\s*(?:VAR\s+|BEGIN\s+)", text, flags=re.IGNORECASE | re.MULTILINE):
        return _parse_mdif_xnp_text(text, src)

    # Text tabular .xnp parser with optional # <UNIT> ... R <Z0> line.
    f_scale = 1.0
    z0_val = 50.0
    header_cols: list[str] | None = None
    data_rows: list[list[float]] = []

    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.split("!", 1)[0].strip()
        if not line:
            continue
        if line.startswith("#"):
            f_scale, _, z0_val = _parse_option_line_ls(
                line, f_scale, "RI", z0_val, f"line {lineno}"
            )
            continue
        if header_cols is None:
            cand = line.replace(",", " ").replace("\t", " ").split()
            if any(ch.isalpha() for ch in cand[0]):
                header_cols = [_norm_key(c) for c in cand]
                continue
            raise ValueError(
                f"Text .xnp line {lineno}: expected column header before numeric rows."
            )
        vals_raw = line.replace(",", " ").replace("\t", " ").split()
        if len(vals_raw) != len(header_cols):
            raise ValueError(
                f"Text .xnp line {lineno}: got {len(vals_raw)} columns, "
                f"expected {len(header_cols)}."
            )
        data_rows.append([_parse_float(v, f"line {lineno}") for v in vals_raw])

    if not header_cols or not data_rows:
        raise ValueError(f"Text .xnp file contains no tabular data rows: {src}")

    idx_map = {name: i for i, name in enumerate(header_cols)}
    freq_col = None
    local_f_scale = f_scale
    for cand_name, sc in (
        ("freq_hz", 1.0),
        ("f_hz", 1.0),
        ("freq_ghz", 1e9),
        ("f_ghz", 1e9),
        ("freq_mhz", 1e6),
        ("freq", f_scale),
        ("frequency", f_scale),
    ):
        if cand_name in idx_map:
            freq_col = idx_map[cand_name]
            local_f_scale = sc
            break
    if freq_col is None:
        raise ValueError("Text .xnp missing frequency column (freq_hz / freq_ghz / freq).")

    xs_coords: dict[tuple[int, int, str], int] = {}
    xt_coords: dict[tuple[int, int, str], int] = {}
    for name, ci in idx_map.items():
        ms = _X_S_RE.match(name)
        if ms:
            xs_coords[(int(ms.group(1)) - 1, int(ms.group(2)) - 1, ms.group(3))] = ci
        mt = _X_T_RE.match(name)
        if mt:
            xt_coords[(int(mt.group(1)) - 1, int(mt.group(2)) - 1, mt.group(3))] = ci
    if not xs_coords:
        raise ValueError("Text .xnp missing X_S columns (e.g. xs11_re, xs11_im, ...).")

    n_ports = max(max(r, c) for r, c, _ in xs_coords) + 1
    points = []
    for row in data_rows:
        x_s = [
            [
                complex(
                    row[xs_coords[(r, c, "re")]] if (r, c, "re") in xs_coords else 0.0,
                    row[xs_coords[(r, c, "im")]] if (r, c, "im") in xs_coords else 0.0,
                )
                for c in range(n_ports)
            ]
            for r in range(n_ports)
        ]
        x_t = None
        if xt_coords:
            x_t = [
                [
                    complex(
                        row[xt_coords[(r, c, "re")]] if (r, c, "re") in xt_coords else 0.0,
                        row[xt_coords[(r, c, "im")]] if (r, c, "im") in xt_coords else 0.0,
                    )
                    for c in range(n_ports)
                ]
                for r in range(n_ports)
            ]
        rec = {
            "freq_hz": row[freq_col] * local_f_scale,
            "pin_dbm": row[idx_map["pin_dbm"]] if "pin_dbm" in idx_map else None,
            "x_s": x_s,
            "x_t": x_t,
        }
        for opt_k in ("pout_dbm", "pdc_w", "pdiss_w", "pae_pct", "drain_eff_pct", "imd3_dbc"):
            if opt_k in idx_map:
                rec[opt_k] = row[idx_map[opt_k]]
        points.append(rec)

    return {
        "format": "xnp_text",
        "source_path": str(src),
        "z0_ohm": z0_val,
        "points": points,
    }


def _parse_phd_x_parameters_doc(doc: dict[str, Any], src: Path, z0: float) -> dict[str, Any]:
    """Parse ``rfauto-helm`` ``model_kind == 'phd_x_parameters'`` 4D X_S/X_T JSON arrays."""
    if "x_s_re" not in doc:
        raise ValueError("phd_x_parameters JSON missing required 'x_s_re' array.")
    xs_re = np.asarray(doc["x_s_re"], dtype=np.float64)
    xs_im = np.asarray(doc.get("x_s_im", np.zeros_like(xs_re)), dtype=np.float64)
    if xs_re.shape != xs_im.shape:
        raise ValueError(
            f"phd_x_parameters x_s_re shape {xs_re.shape} != x_s_im shape {xs_im.shape}."
        )
    xs_c = xs_re + 1j * xs_im

    xt_c: np.ndarray | None = None
    if doc.get("x_t_re") is not None:
        xt_re = np.asarray(doc["x_t_re"], dtype=np.float64)
        xt_im = np.asarray(doc.get("x_t_im", np.zeros_like(xt_re)), dtype=np.float64)
        if xt_re.shape != xt_im.shape or xt_re.shape != xs_re.shape:
            raise ValueError("phd_x_parameters x_t_re/x_t_im shapes must match x_s_re.")
        xt_c = xt_re + 1j * xt_im

    n_ports_hint = doc.get("n_ports")
    n_ports_int = int(n_ports_hint) if isinstance(n_ports_hint, (int, float)) else None

    if "f0_hz" in doc and doc["f0_hz"] is not None:
        freqs = [_parse_float(doc["f0_hz"], "f0_hz")]
    elif "freq_hz" in doc and doc["freq_hz"] is not None:
        freqs = [_parse_float(doc["freq_hz"], "freq_hz")]
    elif "f0_ghz" in doc and doc["f0_ghz"] is not None:
        freqs = [_parse_float(doc["f0_ghz"], "f0_ghz") * 1e9]
    elif isinstance(doc.get("freqs_hz"), list) and doc["freqs_hz"]:
        freqs = [_parse_float(v, f"freqs_hz[{i}]") for i, v in enumerate(doc["freqs_hz"])]
    else:
        raise ValueError("phd_x_parameters JSON missing f0_hz / freq_hz / freqs_hz.")

    def _to_2d_list(mat: np.ndarray) -> list[list[complex]]:
        return [
            [complex(mat[r, c]) for c in range(mat.shape[1])]
            for r in range(mat.shape[0])
        ]

    xs_mats: list[np.ndarray]
    xt_mats: list[np.ndarray | None]
    if xs_c.ndim == 2 and xs_c.shape[0] == xs_c.shape[1]:
        xs_mats = [xs_c]
        xt_mats = [xt_c] if xt_c is not None else [None]
    elif xs_c.ndim == 4:
        n1, _n2, n3, n4 = xs_c.shape
        if (n_ports_int is not None and (n1, n3) == (n_ports_int, n_ports_int)) or (
            n_ports_int is None and n1 == n3 and n3 != n4
        ):
            # (n_ports, n_harm, n_ports, n_harm) -> fundamental harmonic index 0
            xs_mats = [xs_c[:, 0, :, 0]]
            xt_mats = [xt_c[:, 0, :, 0]] if xt_c is not None else [None]
        elif (n_ports_int is not None and (n3, n4) == (n_ports_int, n_ports_int)) or (
            n3 == n4
        ):
            # (n_pts_or_ports, n_harm, n_ports, n_ports)
            if len(freqs) > 1 and n1 == len(freqs):
                xs_mats = [xs_c[i, 0, :, :] for i in range(n1)]
                xt_mats = (
                    [xt_c[i, 0, :, :] for i in range(n1)]
                    if xt_c is not None
                    else [None] * n1
                )
            else:
                xs_mats = [xs_c[0, 0, :, :]]
                xt_mats = [xt_c[0, 0, :, :]] if xt_c is not None else [None]
        else:
            raise ValueError(f"Unsupported 4D phd_x_parameters shape: {xs_c.shape}")
    else:
        raise ValueError(f"Unsupported phd_x_parameters x_s_re shape: {xs_c.shape}")

    raw_pin = doc.get("pin_dbm")
    points: list[dict[str, Any]] = []
    for idx, x_s_mat in enumerate(xs_mats):
        f_hz = freqs[idx] if idx < len(freqs) else freqs[0]
        if isinstance(raw_pin, list):
            pin_val = _parse_float(raw_pin[idx], f"pin_dbm[{idx}]") if idx < len(raw_pin) else None
        elif raw_pin is not None:
            pin_val = _parse_float(raw_pin, "pin_dbm")
        else:
            pin_val = None
        x_t_mat = xt_mats[idx]
        rec: dict[str, Any] = {
            "freq_hz": f_hz,
            "pin_dbm": pin_val,
            "x_s": _to_2d_list(x_s_mat),
            "x_t": _to_2d_list(x_t_mat) if x_t_mat is not None else None,
        }
        for opt_k in ("pout_dbm", "pdc_w", "pdiss_w", "pae_pct", "drain_eff_pct", "imd3_dbc"):
            if doc.get(opt_k) is not None and not isinstance(doc[opt_k], (list, dict)):
                rec[opt_k] = _parse_float(doc[opt_k], opt_k)
        points.append(rec)

    return {
        "format": "phd_x_parameters",
        "source_path": str(src),
        "z0_ohm": z0,
        "points": points,
    }


def _extract_lp_state(
    raw_map: dict[str, Any],
    z0_ohm: float,
    f_scale: float,
    idx: int,
) -> dict[str, Any]:
    norm = {_norm_key(str(k)): v for k, v in raw_map.items()}
    state: dict[str, Any] = {}

    if "freq_hz" in norm and norm["freq_hz"] is not None:
        state["freq_hz"] = _parse_float(norm["freq_hz"], f"state[{idx}].freq_hz")
    elif "freq_ghz" in norm and norm["freq_ghz"] is not None:
        state["freq_hz"] = _parse_float(norm["freq_ghz"], f"state[{idx}].freq_ghz") * 1e9
    elif "freq_mhz" in norm and norm["freq_mhz"] is not None:
        state["freq_hz"] = _parse_float(norm["freq_mhz"], f"state[{idx}].freq_mhz") * 1e6
    elif "freq" in norm and norm["freq"] is not None:
        state["freq_hz"] = _parse_float(norm["freq"], f"state[{idx}].freq") * f_scale
    else:
        state["freq_hz"] = None

    # Load termination: Gamma_L directly or Z_L -> Gamma_L.
    gamma_l: complex | None = None
    re_k = next((k for k in ("gamma_l_re", "re_gamma_l", "gammal_re") if k in norm), None)
    im_k = next((k for k in ("gamma_l_im", "im_gamma_l", "gammal_im") if k in norm), None)
    if re_k is not None and im_k is not None:
        gamma_l = complex(
            _parse_float(norm[re_k], f"state[{idx}].{re_k}"),
            _parse_float(norm[im_k], f"state[{idx}].{im_k}"),
        )
    elif "gamma_l_mag" in norm and any(
        k in norm for k in ("gamma_l_phase_deg", "gamma_l_ang", "gamma_l_ang_deg")
    ):
        ang_k = next(
            k for k in ("gamma_l_phase_deg", "gamma_l_ang", "gamma_l_ang_deg") if k in norm
        )
        mag = _parse_float(norm["gamma_l_mag"], f"state[{idx}].gamma_l_mag")
        ang = math.radians(_parse_float(norm[ang_k], f"state[{idx}].{ang_k}"))
        gamma_l = complex(mag * math.cos(ang), mag * math.sin(ang))
    elif "gamma_l" in norm and norm["gamma_l"] is not None:
        gamma_l = _parse_complex_pair(norm["gamma_l"])
    elif any(k in norm for k in ("zl_re", "r_l", "rl")) and any(
        k in norm for k in ("zl_im", "x_l", "xl")
    ):
        rk = next(k for k in ("zl_re", "r_l", "rl") if k in norm)
        xk = next(k for k in ("zl_im", "x_l", "xl") if k in norm)
        z_l = complex(
            _parse_float(norm[rk], f"state[{idx}].{rk}"),
            _parse_float(norm[xk], f"state[{idx}].{xk}"),
        )
        denom = z_l + z0_ohm
        gamma_l = (
            complex(float("inf"), 0.0) if abs(denom) < 1e-15 else (z_l - z0_ohm) / denom
        )
    if gamma_l is None:
        raise ValueError(f"Load-Pull state[{idx}] missing Gamma_L or Z_L specification.")
    state["gamma_l"] = gamma_l

    if "pin_w" in norm and norm["pin_w"] is not None:
        state["pin_w"] = _parse_float(norm["pin_w"], f"state[{idx}].pin_w")
        state["pin_dbm"] = _w_to_dbm(state["pin_w"])
    elif "pin_dbm" in norm and norm["pin_dbm"] is not None:
        state["pin_dbm"] = _parse_float(norm["pin_dbm"], f"state[{idx}].pin_dbm")
        state["pin_w"] = _dbm_to_w(state["pin_dbm"])
    else:
        state["pin_w"] = None
        state["pin_dbm"] = None

    if "pout_w" in norm and norm["pout_w"] is not None:
        state["pout_w"] = _parse_float(norm["pout_w"], f"state[{idx}].pout_w")
        state["pout_dbm"] = _w_to_dbm(state["pout_w"])
    elif "pout_dbm" in norm and norm["pout_dbm"] is not None:
        state["pout_dbm"] = _parse_float(norm["pout_dbm"], f"state[{idx}].pout_dbm")
        state["pout_w"] = _dbm_to_w(state["pout_dbm"])
    else:
        state["pout_w"] = None
        state["pout_dbm"] = None

    if "pdc_w" in norm and norm["pdc_w"] is not None:
        state["pdc_w"] = _parse_float(norm["pdc_w"], f"state[{idx}].pdc_w")
    elif "pdc_mw" in norm and norm["pdc_mw"] is not None:
        state["pdc_w"] = _parse_float(norm["pdc_mw"], f"state[{idx}].pdc_mw") * 1e-3
    elif "vdc" in norm and "idc" in norm:
        state["pdc_w"] = _parse_float(norm["vdc"], f"state[{idx}].vdc") * _parse_float(
            norm["idc"], f"state[{idx}].idc"
        )
    elif "vdd" in norm and "idd" in norm:
        state["pdc_w"] = _parse_float(norm["vdd"], f"state[{idx}].vdd") * _parse_float(
            norm["idd"], f"state[{idx}].idd"
        )
    elif "vds" in norm and "ids" in norm:
        state["pdc_w"] = _parse_float(norm["vds"], f"state[{idx}].vds") * _parse_float(
            norm["ids"], f"state[{idx}].ids"
        )
    else:
        state["pdc_w"] = None

    if "pdiss_w" in norm and norm["pdiss_w"] is not None:
        state["pdiss_w"] = _parse_float(norm["pdiss_w"], f"state[{idx}].pdiss_w")
    elif (
        state["pdc_w"] is not None
        and state["pin_w"] is not None
        and state["pout_w"] is not None
    ):
        state["pdiss_w"] = state["pdc_w"] + state["pin_w"] - state["pout_w"]
    else:
        state["pdiss_w"] = None

    if "pae_pct" in norm and norm["pae_pct"] is not None:
        state["pae_pct"] = _parse_float(norm["pae_pct"], f"state[{idx}].pae_pct")
    elif "pae_frac" in norm and norm["pae_frac"] is not None:
        state["pae_pct"] = _parse_float(norm["pae_frac"], f"state[{idx}].pae_frac") * 100.0
    elif "pae" in norm and norm["pae"] is not None:
        raw_pae = _parse_float(norm["pae"], f"state[{idx}].pae")
        # Disambiguate fractional PAE (e.g. 0.55) from percentage (55.0) using physics
        # when Pin/Pout/Pdc are available; otherwise treat (0, 1] as percentage only if
        # clearly inconsistent with fraction.
        if 0.0 < raw_pae <= 1.0:
            p_dc = state.get("pdc_w")
            p_out = state.get("pout_w")
            p_in = state.get("pin_w")
            if p_dc is not None and p_out is not None and p_in is not None and p_dc > 1e-6:
                phys_pct = 100.0 * (p_out - p_in) / p_dc
                if abs(raw_pae * 100.0 - phys_pct) < abs(raw_pae - phys_pct):
                    raw_pae *= 100.0
        state["pae_pct"] = raw_pae
    else:
        state["pae_pct"] = None

    if "drain_eff_pct" in norm and norm["drain_eff_pct"] is not None:
        state["drain_eff_pct"] = _parse_float(
            norm["drain_eff_pct"], f"state[{idx}].drain_eff_pct"
        )
    elif "de_pct" in norm and norm["de_pct"] is not None:
        state["drain_eff_pct"] = _parse_float(norm["de_pct"], f"state[{idx}].de_pct")
    else:
        state["drain_eff_pct"] = None

    if "gain_db" in norm and norm["gain_db"] is not None:
        state["gain_db"] = _parse_float(norm["gain_db"], f"state[{idx}].gain_db")
    elif state["pout_dbm"] is not None and state["pin_dbm"] is not None:
        state["gain_db"] = state["pout_dbm"] - state["pin_dbm"]
    else:
        state["gain_db"] = None

    if "imd3_dbc" in norm and norm["imd3_dbc"] is not None:
        state["imd3_dbc"] = _parse_float(norm["imd3_dbc"], f"state[{idx}].imd3_dbc")
    else:
        state["imd3_dbc"] = None

    if state["pout_w"] is None and state["pae_pct"] is None and state["gain_db"] is None:
        raise ValueError(
            f"Load-Pull state[{idx}] missing power/efficiency columns (pout/pae/gain)."
        )
    return state


def parse_load_pull_file(path: str | Path, *, z0_ohm: float = 50.0) -> dict[str, Any]:
    """Parse a raw Load-Pull dataset (.json, .csv, .tsv, .lp, .txt) read-only."""
    src = Path(path)
    if not src.is_file():
        raise ValueError(f"Load-Pull file not found: {src}")
    try:
        text = read_text_auto(src, errors="replace")
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"Failed to read Load-Pull file {src}: {exc}") from exc
    stripped = text.strip()
    if not stripped:
        raise ValueError(f"Load-Pull file is empty: {src}")

    if stripped.startswith("{") or stripped.startswith("["):
        try:
            doc = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in Load-Pull file {src}: {exc}") from exc
        if isinstance(doc, list):
            raw_states = doc
            local_z0 = z0_ohm
        elif isinstance(doc, dict):
            if isinstance(doc.get("load_pull_receipt"), dict):
                doc = doc["load_pull_receipt"]
            local_z0 = _parse_float(doc.get("z0_ohm", z0_ohm), "z0_ohm")
            states_val = doc.get("states")
            if not isinstance(states_val, list):
                raise ValueError("JSON Load-Pull object must contain a 'states' list.")
            raw_states = states_val
        else:
            raise ValueError("JSON Load-Pull root must be a list or object.")
        if not raw_states:
            raise ValueError("Load-Pull dataset contains zero states.")
        states = [
            _extract_lp_state(s, local_z0, 1.0, i)
            for i, s in enumerate(raw_states)
            if isinstance(s, dict)
        ]
        if len(states) != len(raw_states):
            raise ValueError("Every entry in Load-Pull 'states' must be an object.")
        return {
            "format": "load_pull_json",
            "source_path": str(src),
            "z0_ohm": local_z0,
            "states": states,
        }

    # Text CSV / TSV / Maury (.lp) / Focus (.lpd) / whitespace-delimited table
    f_scale = 1.0
    local_z0 = z0_ohm
    body_lines: list[str] = []
    block_states: list[dict[str, Any]] = []
    cur_block: dict[str, Any] | None = None
    in_lp_block = False
    for raw_line in text.splitlines():
        clean = raw_line.split("!", 1)[0].split("//", 1)[0].strip()
        if not clean or clean.startswith("*"):
            continue
        if clean.startswith("#"):
            f_scale, _, local_z0 = _parse_option_line_ls(
                clean, f_scale, "RI", local_z0, "option line"
            )
            continue
        up = clean.upper()
        if up.startswith(("POINT", "BEGIN")):
            in_lp_block = True
            cur_block = {}
            continue
        if in_lp_block and (up == "END" or up.startswith("END ")):
            if cur_block:
                block_states.append(
                    _extract_lp_state(cur_block, local_z0, f_scale, len(block_states))
                )
            cur_block = None
            in_lp_block = False
            continue
        if in_lp_block and cur_block is not None and "=" in clean:
            k_raw, v_raw = clean.split("=", 1)
            cur_block[k_raw.strip()] = v_raw.strip()
            continue
        body_lines.append(clean)

    if block_states:
        return {
            "format": "load_pull_block",
            "source_path": str(src),
            "z0_ohm": local_z0,
            "states": block_states,
        }

    if len(body_lines) < 2:
        raise ValueError(f"Load-Pull table requires a header and >= 1 data row: {src}")

    header_line = body_lines[0]
    if "," in header_line:
        reader = csv.DictReader(body_lines)
        rows = list(reader)
        if not rows or not reader.fieldnames:
            raise ValueError(f"Load-Pull CSV has no data rows: {src}")
        states = []
        for idx, row in enumerate(rows):
            if None in row:
                raise ValueError(f"Load-Pull CSV row {idx + 1} has extra columns.")
            states.append(_extract_lp_state(dict(row), local_z0, f_scale, idx))
    elif "\t" in header_line:
        reader = csv.DictReader(body_lines, delimiter="\t")
        rows = list(reader)
        if not rows or not reader.fieldnames:
            raise ValueError(f"Load-Pull TSV has no data rows: {src}")
        states = []
        for idx, row in enumerate(rows):
            if None in row:
                raise ValueError(f"Load-Pull TSV row {idx + 1} has extra columns.")
            states.append(_extract_lp_state(dict(row), local_z0, f_scale, idx))
    else:
        hdr = header_line.split()
        states = []
        for idx, data_line in enumerate(body_lines[1:]):
            parts = data_line.split()
            if len(parts) != len(hdr):
                raise ValueError(
                    f"Load-Pull row {idx + 1}: got {len(parts)} columns, expected {len(hdr)}."
                )
            states.append(
                _extract_lp_state(dict(zip(hdr, parts, strict=True)), local_z0, f_scale, idx)
            )

    return {
        "format": "load_pull_table",
        "source_path": str(src),
        "z0_ohm": local_z0,
        "states": states,
    }


def _check_power_point(
    rec: dict[str, Any],
    idx: int,
    energy_tol_w: float,
    hard_violations: list[str],
) -> None:
    p_in = rec.get("pin_w")
    if p_in is None and rec.get("pin_dbm") is not None:
        p_in = _dbm_to_w(float(rec["pin_dbm"]))
    p_out = rec.get("pout_w")
    if p_out is None and rec.get("pout_dbm") is not None:
        p_out = _dbm_to_w(float(rec["pout_dbm"]))
    p_dc = rec.get("pdc_w")
    p_diss = rec.get("pdiss_w")
    if p_diss is None and p_dc is not None and p_in is not None and p_out is not None:
        p_diss = p_dc + p_in - p_out
    pae = rec.get("pae_pct")
    de = rec.get("drain_eff_pct")

    for name, val in (
        ("pin_w", p_in),
        ("pout_w", p_out),
        ("pdc_w", p_dc),
        ("pdiss_w", p_diss),
        ("pae_pct", pae),
        ("drain_eff_pct", de),
    ):
        if val is not None and not math.isfinite(float(val)):
            hard_violations.append(f"state[{idx}]: non-finite {name}")
            return

    if p_in is not None and p_in < -energy_tol_w:
        hard_violations.append(f"state[{idx}]: negative input power (Pin={p_in:.4g} W < 0)")
    if p_out is not None and p_out < -energy_tol_w:
        hard_violations.append(f"state[{idx}]: negative output power (Pout={p_out:.4g} W < 0)")
    if p_dc is not None and p_dc < -energy_tol_w:
        hard_violations.append(f"state[{idx}]: negative DC power (Pdc={p_dc:.4g} W < 0)")
    if (
        p_in is not None
        and p_out is not None
        and p_dc is not None
        and p_out > p_in + p_dc + energy_tol_w
    ):
        hard_violations.append(
            f"state[{idx}]: energy conservation violation "
            f"(Pout={p_out:.4g} W > Pin+Pdc={p_in + p_dc:.4g} W)"
        )
    if p_diss is not None and p_diss < -energy_tol_w:
        hard_violations.append(
            f"state[{idx}]: negative dissipation (Pdiss={p_diss:.4g} W < 0)"
        )
    if de is not None and (de > 100.1 or de < -0.5):
        hard_violations.append(
            f"state[{idx}]: invalid drain efficiency DE={de:.2f}% (outside [-0.5, 100.1]%)"
        )
    if pae is not None and pae > 100.1:
        hard_violations.append(f"state[{idx}]: impossible PAE={pae:.2f}% (> 100.1%)")
    if pae is not None and de is not None and pae > de + 0.2:
        hard_violations.append(
            f"state[{idx}]: PAE={pae:.2f}% exceeds drain efficiency DE={de:.2f}%"
        )
    if (
        de is not None
        and p_out is not None
        and p_dc is not None
        and p_dc > energy_tol_w
    ):
        de_phys = 100.0 * p_out / p_dc
        if abs(de - de_phys) > 1.5:
            hard_violations.append(
                f"state[{idx}]: reported drain_eff_pct={de:.2f}% contradicts physical "
                f"100*Pout/Pdc={de_phys:.2f}%"
            )
    if (
        pae is not None
        and p_in is not None
        and p_out is not None
        and p_dc is not None
        and p_dc > energy_tol_w
    ):
        pae_phys = 100.0 * (p_out - p_in) / p_dc
        if abs(pae - pae_phys) > 1.5:
            hard_violations.append(
                f"state[{idx}]: reported PAE={pae:.2f}% contradicts physical "
                f"100*(Pout-Pin)/Pdc={pae_phys:.2f}%"
            )


def _audit_xnp(
    parsed: dict[str, Any],
    *,
    small_signal_s2p: str | Path | None,
    z0_ohm: float,
    rth_k_per_w: float | None,
    t_amb_c: float,
    tj_max_c: float | None,
    energy_tol_w: float,
    small_signal_tol: float,
) -> dict[str, Any]:
    points: list[dict[str, Any]] = parsed["points"]
    hard_violations: list[str] = []
    tier2_failures: list[str] = []
    max_pdiss_w: float | None = None
    harmonic_orders: set[int] = set()
    harmonic_term_count = 0
    harmonic_energy_sum = 0.0

    for idx, pt in enumerate(points):
        f_hz = float(pt["freq_hz"])
        if not math.isfinite(f_hz) or f_hz < 0.0:
            hard_violations.append(f"point[{idx}]: invalid freq_hz={f_hz!r}")
        if pt.get("pin_dbm") is not None and not math.isfinite(float(pt["pin_dbm"])):
            hard_violations.append(f"point[{idx}]: non-finite pin_dbm")
        xs = np.asarray(pt["x_s"], dtype=np.complex128)
        if not np.all(np.isfinite(xs)):
            hard_violations.append(f"point[{idx}]: non-finite X^(S) matrix")
        if pt.get("x_t") is not None:
            xt = np.asarray(pt["x_t"], dtype=np.complex128)
            if not np.all(np.isfinite(xt)):
                hard_violations.append(f"point[{idx}]: non-finite X^(T) matrix")
        # Audit parsed 4-index higher-order X-parameters and XF terms.
        for field_name in ("x_s_harmonics", "x_t_harmonics"):
            hmap = pt.get(field_name)
            if isinstance(hmap, dict):
                for hkey, hval in hmap.items():
                    cv = complex(hval)
                    harmonic_term_count += 1
                    if not (math.isfinite(cv.real) and math.isfinite(cv.imag)):
                        hard_violations.append(
                            f"point[{idx}]: non-finite {field_name}[{hkey}]"
                        )
                    else:
                        harmonic_energy_sum += abs(cv) ** 2
                    key_parts = str(hkey).split(",")
                    if len(key_parts) == 4:
                        for ord_tok in (key_parts[1], key_parts[3]):
                            if ord_tok.isdigit():
                                harmonic_orders.add(int(ord_tok))
        xf_map = pt.get("x_f")
        if isinstance(xf_map, dict):
            for xfk, xfv in xf_map.items():
                cv = complex(xfv)
                harmonic_term_count += 1
                if not (math.isfinite(cv.real) and math.isfinite(cv.imag)):
                    hard_violations.append(f"point[{idx}]: non-finite x_f[{xfk}]")
                else:
                    harmonic_energy_sum += abs(cv) ** 2
                xf_parts = str(xfk).split(",")
                if len(xf_parts) == 2 and xf_parts[1].isdigit():
                    harmonic_orders.add(int(xf_parts[1]))
        h_rows = pt.get("higher_harmonic_rows")
        if isinstance(h_rows, dict):
            for h_ord, rows_list in h_rows.items():
                if isinstance(h_ord, int):
                    harmonic_orders.add(h_ord)
                for h_row in rows_list or []:
                    h_xs = np.asarray(h_row["x_s"], dtype=np.complex128)
                    harmonic_term_count += int(h_xs.size)
                    if not np.all(np.isfinite(h_xs)):
                        hard_violations.append(
                            f"point[{idx}]: non-finite higher_harmonic_rows[h={h_ord}].x_s"
                        )
                    else:
                        harmonic_energy_sum += float(np.sum(np.abs(h_xs) ** 2))
                    if h_row.get("x_t") is not None:
                        h_xt = np.asarray(h_row["x_t"], dtype=np.complex128)
                        harmonic_term_count += int(h_xt.size)
                        if not np.all(np.isfinite(h_xt)):
                            hard_violations.append(
                                f"point[{idx}]: non-finite higher_harmonic_rows[h={h_ord}].x_t"
                            )
                        else:
                            harmonic_energy_sum += float(np.sum(np.abs(h_xt) ** 2))
        _check_power_point(pt, idx, energy_tol_w, hard_violations)
        pdiss = pt.get("pdiss_w")
        if pdiss is None and pt.get("pdc_w") is not None and pt.get("pout_dbm") is not None:
            pin_w = _dbm_to_w(float(pt["pin_dbm"])) if pt.get("pin_dbm") is not None else 0.0
            pdiss = float(pt["pdc_w"]) + pin_w - _dbm_to_w(float(pt["pout_dbm"]))
        if pdiss is not None and math.isfinite(float(pdiss)):
            max_pdiss_w = (
                float(pdiss) if max_pdiss_w is None else max(max_pdiss_w, float(pdiss))
            )

    # Identify lowest-drive operating points for X^(T)/X^(S) & .s2p correspondence.
    has_pin = all(
        pt.get("pin_dbm") is not None and math.isfinite(float(pt["pin_dbm"]))
        for pt in points
    )
    if has_pin:
        min_pin = min(float(pt["pin_dbm"]) for pt in points)
        low_pts = [pt for pt in points if abs(float(pt["pin_dbm"]) - min_pin) <= 1e-6]
    else:
        min_pin = None
        low_pts = points

    # Guard: high-drive-only datasets (min Pin > 0 dBm) are NOT small-signal regimes;
    # do not emit false X^(T)/X^(S) or .s2p correspondence failures.
    high_drive_only = min_pin is not None and min_pin > 0.0
    small_signal_note: str | None = None
    if high_drive_only:
        small_signal_note = (
            f"Skipped small-signal X^(T)/X^(S) and .s2p checks: lowest drive "
            f"min_pin={min_pin:.2f} dBm > 0 dBm (large-signal regime)."
        )

    max_xt_ratio: float | None = None
    if not high_drive_only:
        for pt in low_pts:
            if pt.get("x_t") is None:
                continue
            xs = np.asarray(pt["x_s"], dtype=np.complex128)
            xt = np.asarray(pt["x_t"], dtype=np.complex128)
            if not (np.all(np.isfinite(xs)) and np.all(np.isfinite(xt))):
                continue
            xs_norm = max(float(np.linalg.norm(xs)), 1e-12)
            ratio = float(np.linalg.norm(xt)) / xs_norm
            max_xt_ratio = ratio if max_xt_ratio is None else max(max_xt_ratio, ratio)
        if max_xt_ratio is not None and max_xt_ratio > 0.15:
            tier2_failures.append(
                f"low-drive conjugate term |X^(T)|/|X^(S)|={max_xt_ratio:.4f} > 0.15"
            )

    s2p_max_err: float | None = None
    if small_signal_s2p is not None and not high_drive_only:
        try:
            ref_net = load_touchstone(Path(small_signal_s2p))
            ref_ren = renormalize_network(ref_net, z_ref=z0_ohm)
        except (TouchstoneLoadError, OSError, ValueError) as exc:
            raise ValueError(f"Failed to load small_signal_s2p: {exc}") from exc
        if not ref_ren.is_finite:
            raise ValueError("Reference small_signal_s2p contains non-finite S-parameters.")
        ref_f = ref_ren.freq_hz
        ref_s = ref_ren.s
        src_z0 = float(parsed.get("z0_ohm", z0_ohm))
        max_err = 0.0
        compared = 0
        for pt in low_pts:
            xs = np.asarray(pt["x_s"], dtype=np.complex128)
            if xs.shape != (ref_ren.n_ports, ref_ren.n_ports):
                raise ValueError(
                    f"X^(S) shape {xs.shape} does not match reference .s2p "
                    f"({ref_ren.n_ports}, {ref_ren.n_ports})."
                )
            f_hz = float(pt["freq_hz"])
            if not math.isfinite(f_hz):
                continue
            if abs(src_z0 - z0_ohm) > 1e-6:
                from rfauto_contract.core.models import NetworkData

                xs_net = NetworkData(
                    freq_hz=np.array([f_hz], dtype=np.float64),
                    s=xs[None, :, :],
                    z0=np.full(ref_ren.n_ports, src_z0, dtype=np.complex128),
                )
                xs = renormalize_network(xs_net, z_ref=z0_ohm).s[0]
            if f_hz < float(ref_f[0]) - 1e-6 or f_hz > float(ref_f[-1]) + 1e-6:
                continue
            s_ref_pt = np.empty_like(xs)
            for r in range(ref_ren.n_ports):
                for c in range(ref_ren.n_ports):
                    s_ref_pt[r, c] = complex(
                        float(np.interp(f_hz, ref_f, ref_s[:, r, c].real)),
                        float(np.interp(f_hz, ref_f, ref_s[:, r, c].imag)),
                    )
            err = float(np.max(np.abs(xs - s_ref_pt)))
            max_err = max(max_err, err)
            compared += 1
        if compared == 0:
            tier2_failures.append(
                "no overlapping frequencies between low-drive .xnp points and small_signal_s2p"
            )
        else:
            s2p_max_err = max_err
            if s2p_max_err > small_signal_tol:
                tier2_failures.append(
                    f"low-drive X^(S) vs .s2p max |Delta S|={s2p_max_err:.5f} > "
                    f"{small_signal_tol:.5f}"
                )

    tj_est_c: float | None = None
    if rth_k_per_w is not None and max_pdiss_w is not None:
        tj_est_c = t_amb_c + rth_k_per_w * max_pdiss_w
        if tj_max_c is not None and tj_est_c > tj_max_c:
            tier2_failures.append(
                f"thermal SOA exceeded: Tj_est={tj_est_c:.2f} C > Tj_max={tj_max_c:.2f} C"
            )

    opt_pae = _max_opt(points, "pae_pct")
    opt_pout = _max_opt(points, "pout_dbm")
    opt_imd3 = _min_opt(points, "imd3_dbc")
    gains = [
        float(pt["pout_dbm"]) - float(pt["pin_dbm"])
        for pt in points
        if pt.get("pout_dbm") is not None
        and pt.get("pin_dbm") is not None
        and math.isfinite(float(pt["pout_dbm"]))
        and math.isfinite(float(pt["pin_dbm"]))
    ]
    opt_gain = max(gains) if gains else None

    if hard_violations:
        status = "HARD_VIOLATION"
        exit_code = 2
    elif tier2_failures:
        status = "FAIL"
        exit_code = 1
    else:
        status = "PASS"
        exit_code = 0

    return {
        "source_format": parsed["format"],
        "source_path": parsed["source_path"],
        "status": status,
        "exit_code": exit_code,
        "n_states": len(points),
        "lowest_drive_dbm": _finite_or_none(min_pin, 4),
        "small_signal_max_delta_s": _finite_or_none(s2p_max_err, 6),
        "low_drive_xt_over_xs": _finite_or_none(max_xt_ratio, 6),
        "opt_pae": _finite_or_none(opt_pae, 4),
        "opt_pout_dbm": _finite_or_none(opt_pout, 4),
        "opt_gain_db": _finite_or_none(opt_gain, 4),
        "opt_imd3_dbc": _finite_or_none(opt_imd3, 4),
        "thermal_summary": {
            "max_pdiss_w": _finite_or_none(max_pdiss_w, 6),
            "rth_k_per_w": _finite_or_none(rth_k_per_w, 4),
            "t_amb_c": _finite_or_none(t_amb_c, 2),
            "tj_max_c": _finite_or_none(tj_max_c, 2),
            "tj_est_c": _finite_or_none(tj_est_c, 2),
        },
        "hard_violations": hard_violations,
        "tier2_failures": tier2_failures,
        "small_signal_note": small_signal_note,
        "harmonic_summary": {
            "orders": sorted(harmonic_orders),
            "term_count": harmonic_term_count,
            "total_energy": round(harmonic_energy_sum, 8),
        },
        "passivity_enforced_silently": False,
    }


def _max_opt(items: list[dict[str, Any]], key: str) -> float | None:
    vals = [
        float(it[key])
        for it in items
        if it.get(key) is not None and math.isfinite(float(it[key]))
    ]
    return max(vals) if vals else None


def _min_opt(items: list[dict[str, Any]], key: str) -> float | None:
    vals = [
        float(it[key])
        for it in items
        if it.get(key) is not None and math.isfinite(float(it[key]))
    ]
    return min(vals) if vals else None


def _audit_load_pull(
    parsed: dict[str, Any],
    *,
    rth_k_per_w: float | None,
    t_amb_c: float,
    tj_max_c: float | None,
    energy_tol_w: float,
) -> dict[str, Any]:
    states: list[dict[str, Any]] = parsed["states"]
    hard_violations: list[str] = []
    tier2_failures: list[str] = []
    max_gamma_mag = 0.0
    max_pdiss_w: float | None = None

    for idx, st in enumerate(states):
        g = complex(st["gamma_l"])
        if not (math.isfinite(g.real) and math.isfinite(g.imag)):
            hard_violations.append(f"state[{idx}]: non-finite Gamma_L")
        else:
            gm = abs(g)
            max_gamma_mag = max(max_gamma_mag, gm)
            if gm > 1.0 + 1e-4:
                hard_violations.append(
                    f"state[{idx}]: non-passive load termination |Gamma_L|={gm:.6f} > 1.0"
                )
        for fk in ("freq_hz", "pin_dbm", "pout_dbm", "gain_db", "imd3_dbc"):
            fv = st.get(fk)
            if fv is not None and not math.isfinite(float(fv)):
                hard_violations.append(f"state[{idx}]: non-finite {fk}")
        _check_power_point(st, idx, energy_tol_w, hard_violations)
        pdiss = st.get("pdiss_w")
        if pdiss is not None and math.isfinite(float(pdiss)):
            max_pdiss_w = (
                float(pdiss) if max_pdiss_w is None else max(max_pdiss_w, float(pdiss))
            )

    tj_est_c: float | None = None
    if rth_k_per_w is not None and max_pdiss_w is not None:
        tj_est_c = t_amb_c + rth_k_per_w * max_pdiss_w
        if tj_max_c is not None and tj_est_c > tj_max_c:
            tier2_failures.append(
                f"thermal SOA exceeded: Tj_est={tj_est_c:.2f} C > Tj_max={tj_max_c:.2f} C"
            )

    if hard_violations:
        status = "HARD_VIOLATION"
        exit_code = 2
    elif tier2_failures:
        status = "FAIL"
        exit_code = 1
    else:
        status = "PASS"
        exit_code = 0

    return {
        "source_format": parsed["format"],
        "source_path": parsed["source_path"],
        "status": status,
        "exit_code": exit_code,
        "n_states": len(states),
        "max_gamma_l_mag": _finite_or_none(max_gamma_mag, 6),
        "opt_pae": _finite_or_none(_max_opt(states, "pae_pct"), 4),
        "opt_pout_dbm": _finite_or_none(_max_opt(states, "pout_dbm"), 4),
        "opt_gain_db": _finite_or_none(_max_opt(states, "gain_db"), 4),
        "opt_imd3_dbc": _finite_or_none(_min_opt(states, "imd3_dbc"), 4),
        "thermal_summary": {
            "max_pdiss_w": _finite_or_none(max_pdiss_w, 6),
            "rth_k_per_w": _finite_or_none(rth_k_per_w, 4),
            "t_amb_c": _finite_or_none(t_amb_c, 2),
            "tj_max_c": _finite_or_none(tj_max_c, 2),
            "tj_est_c": _finite_or_none(tj_est_c, 2),
        },
        "hard_violations": hard_violations,
        "tier2_failures": tier2_failures,
        "passivity_enforced_silently": False,
    }


def audit_large_signal_file(
    path: str | Path,
    *,
    small_signal_s2p: str | Path | None = None,
    z0_ohm: float = 50.0,
    rth_k_per_w: float | None = None,
    t_amb_c: float = 25.0,
    tj_max_c: float | None = None,
    energy_tol_w: float = 1e-4,
    small_signal_tol: float = 0.05,
) -> dict[str, Any]:
    """Dispatch and audit a raw .xnp or Load-Pull file strictly read-only."""
    if not math.isfinite(z0_ohm) or z0_ohm <= 0.0:
        raise ValueError(f"z0_ohm must be finite and > 0, got {z0_ohm!r}")
    if rth_k_per_w is not None and (not math.isfinite(rth_k_per_w) or rth_k_per_w <= 0.0):
        raise ValueError(f"rth_k_per_w must be finite and > 0, got {rth_k_per_w!r}")
    if not math.isfinite(t_amb_c):
        raise ValueError(f"t_amb_c must be finite, got {t_amb_c!r}")
    if tj_max_c is not None and not math.isfinite(tj_max_c):
        raise ValueError(f"tj_max_c must be finite, got {tj_max_c!r}")
    if not math.isfinite(energy_tol_w) or energy_tol_w < 0.0:
        raise ValueError(f"energy_tol_w must be finite and >= 0, got {energy_tol_w!r}")
    if not math.isfinite(small_signal_tol) or small_signal_tol < 0.0:
        raise ValueError(f"small_signal_tol must be finite and >= 0, got {small_signal_tol!r}")
    src = Path(path)
    if not src.is_file():
        raise ValueError(f"Large-signal file not found: {src}")
    suffix = src.suffix.lower()
    if suffix == ".xnp":
        parsed = parse_xnp_file(src)
        return _audit_xnp(
            parsed,
            small_signal_s2p=small_signal_s2p,
            z0_ohm=z0_ohm,
            rth_k_per_w=rth_k_per_w,
            t_amb_c=t_amb_c,
            tj_max_c=tj_max_c,
            energy_tol_w=energy_tol_w,
            small_signal_tol=small_signal_tol,
        )
    if suffix == ".json":
        try:
            doc = json.loads(read_text_auto(src, errors="replace"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid JSON in {src}: {exc}") from exc
        if isinstance(doc, dict) and (
            doc.get("model_kind") == "phd_x_parameters"
            or "x_s_re" in doc
            or ("points" in doc and "states" not in doc and "load_pull_receipt" not in doc)
        ):
            parsed = parse_xnp_file(src)
            return _audit_xnp(
                parsed,
                small_signal_s2p=small_signal_s2p,
                z0_ohm=z0_ohm,
                rth_k_per_w=rth_k_per_w,
                t_amb_c=t_amb_c,
                tj_max_c=tj_max_c,
                energy_tol_w=energy_tol_w,
                small_signal_tol=small_signal_tol,
            )
    parsed = parse_load_pull_file(src, z0_ohm=z0_ohm)
    return _audit_load_pull(
        parsed,
        rth_k_per_w=rth_k_per_w,
        t_amb_c=t_amb_c,
        tj_max_c=tj_max_c,
        energy_tol_w=energy_tol_w,
    )
