"""Pure-NumPy zero-skrf Touchstone 1.0 (.sNp) and 2.0 (.ts) parser."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from rfauto_contract.core.models import NetworkData, NoiseData
from rfauto_contract.core.text_io import PROGRESSIVE_ENCODINGS, read_text_auto

_PORT_NAME_RE = re.compile(r"!\s*port\s*\[\s*(\d+)\s*\]\s*=\s*(.+?)\s*$", re.IGNORECASE)
_NOT_RENORM_RE = re.compile(r"!\s*data\s+is\s+not\s+renormalized\b", re.IGNORECASE)
_PORT_IMP_RE = re.compile(r"!\s*port\s+impedances?\b\s*[:=]?\s*(.*)$", re.IGNORECASE)
_FORTRAN_D_EXP_RE = re.compile(r"(?<![A-Za-z_])(\d+(?:\.\d*)?|\.\d+)[dD]([+-]?\d+)\b")
_TIGHT_MINUS_RE = re.compile(r"(?<=[0-9.])-(?=[0-9.])")
_FLOAT_TOKEN_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")


def _normalize_dirty_numeric_line(line: str) -> str:
    """Normalize legacy Fortran D exponents and missing-space minus signs in data rows."""
    norm = _FORTRAN_D_EXP_RE.sub(r"\1E\2", line) if ("d" in line or "D" in line) else line
    if "-" in norm[1:]:
        norm = _TIGHT_MINUS_RE.sub(" -", norm)
    return norm


_COMPLEX_TOKEN_RE = re.compile(
    r"^([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
    r"\s*([+-])\s*"
    r"(?:[jJ]\s*\*?\s*(\d+(?:\.\d*)?|\.\d+(?:[eE][+-]?\d+)?)|"
    r"(\d+(?:\.\d*)?|\.\d+(?:[eE][+-]?\d+)?)\s*\*?\s*[jJ])$"
)
_PURE_IMAG_RE = re.compile(
    r"^([+-]?)(?:[jJ]\s*\*?\s*(\d+(?:\.\d*)?|\.\d+(?:[eE][+-]?\d+)?)|"
    r"(\d+(?:\.\d*)?|\.\d+(?:[eE][+-]?\d+)?)\s*\*?\s*[jJ])$"
)


def parse_touchstone_comments(
    lines: Sequence[str],
    n_ports: int,
) -> tuple[tuple[str, ...], bool | None, tuple[str, ...]]:
    """Parse standard Touchstone metadata comments shared across all loaders.

    Extracts:
      - ``! Port[k] = <name>`` (case-insensitive, 1-based sparse indices allowed)
      - ``!Data is not renormalized`` (sets ``is_renormalized=False`` + warning)

    Returns ``(port_names, is_renormalized, header_warnings)``.
    """
    names_by_port: dict[int, str] = {}
    is_renormalized: bool | None = None
    warnings_out: list[str] = []

    for raw in lines:
        if "!" not in raw:
            continue
        comment_part = raw[raw.find("!") :]
        m_port = _PORT_NAME_RE.search(comment_part)
        if m_port:
            idx_1 = int(m_port.group(1))
            label = m_port.group(2).strip()
            if 1 <= idx_1 <= n_ports and label:
                names_by_port[idx_1] = label
            continue
        if _NOT_RENORM_RE.search(comment_part) and is_renormalized is not False:
            is_renormalized = False
            warnings_out.append(
                "Header indicates data is not renormalized (!Data is not renormalized)."
            )

    if names_by_port:
        port_names = tuple(names_by_port.get(k, "") for k in range(1, n_ports + 1))
    else:
        port_names = ()
    return port_names, is_renormalized, tuple(warnings_out)


def _collapse_spaced_complex(text: str) -> list[str]:
    """Collapse '50 + j*2.5' / '50 - j 2.5' into single complex tokens before splitting."""
    def _join_match(m: re.Match[str]) -> str:
        imag_part = re.sub(r"\s+", "", m.group(3))
        return f"{m.group(1)}{m.group(2)}{imag_part}"

    collapsed = re.sub(
        r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
        r"\s*([+-])\s*"
        r"([jJ]\s*\*?\s*(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|"
        r"(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?\s*\*?\s*[jJ])",
        _join_match,
        text,
    )
    return [tok.strip(",;") for tok in collapsed.split() if tok.strip(",;")]


def _parse_impedance_row(payload: str, n_ports: int) -> list[complex] | None:
    """Parse one '! Port Impedance' numeric payload into complex values, or None."""
    if not payload.strip():
        return None
    tokens = _collapse_spaced_complex(payload)
    if not tokens:
        return None

    # First check if all tokens are plain real floats (HFSS (re, im) pairs or real Z0).
    if all(_FLOAT_TOKEN_RE.match(t) for t in tokens):
        vals = [float(t) for t in tokens]
        if len(vals) == 2 * n_ports:
            return [complex(vals[2 * k], vals[2 * k + 1]) for k in range(n_ports)]
        if len(vals) == n_ports:
            return [complex(v, 0.0) for v in vals]
        # Partial wrapped line (even number of floats for continuation assembly).
        if len(vals) % 2 == 0 and len(vals) < 2 * n_ports:
            return [complex(vals[2 * k], vals[2 * k + 1]) for k in range(len(vals) // 2)]
        return None

    # Otherwise check explicit complex tokens (e.g. 50+0j, 75-j2.5).
    out: list[complex] = []
    for tok in tokens:
        m_c = _COMPLEX_TOKEN_RE.match(tok)
        if m_c:
            re_v = float(m_c.group(1))
            sign = -1.0 if m_c.group(2) == "-" else 1.0
            im_v = float(m_c.group(3) or m_c.group(4))
            out.append(complex(re_v, sign * im_v))
            continue
        m_i = _PURE_IMAG_RE.match(tok)
        if m_i:
            sign = -1.0 if m_i.group(1) == "-" else 1.0
            im_v = float(m_i.group(2) or m_i.group(3))
            out.append(complex(0.0, sign * im_v))
            continue
        if _FLOAT_TOKEN_RE.match(tok):
            out.append(complex(float(tok), 0.0))
            continue
        return None
    return out if out else None


def _parse_port_impedances(
    lines: Sequence[str],
    n_ports: int,
    n_freqs: int,
) -> tuple[bool, np.ndarray | None]:
    """Detect and parse ``! Port Impedance ...`` comments into complex ``z0``.

    Returns ``(has_port_impedance_comment, z0_array_or_None)``.
    If ``has_port_impedance_comment`` is True and values cannot be unambiguously mapped
    to ``(n_ports,)`` or ``(n_freqs, n_ports)``, raises ``FallbackToSkrf`` instead of
    silently defaulting to 50 Ohm.
    """
    seen_marker = False
    collected: list[complex] = []
    in_cont = False

    def _is_pure_numeric_comment(body: str) -> bool:
        toks = _collapse_spaced_complex(body)
        if not toks:
            return False
        for t in toks:
            if (
                _FLOAT_TOKEN_RE.match(t)
                or _COMPLEX_TOKEN_RE.match(t)
                or _PURE_IMAG_RE.match(t)
            ):
                continue
            return False
        return True

    for raw in lines:
        stripped = raw.strip()
        if not stripped.startswith("!"):
            in_cont = False
            continue
        m = _PORT_IMP_RE.match(stripped)
        if m:
            seen_marker = True
            payload = m.group(1).strip()
            # Skip label-only header lines like "! Port Impedance  Port[1]  Port[2]".
            if not payload or re.search(r"port\s*\[", payload, re.IGNORECASE):
                in_cont = False
                continue
            if not _is_pure_numeric_comment(payload):
                in_cont = False
                continue
            parsed = _parse_impedance_row(payload, n_ports)
            if parsed is None:
                raise FallbackToSkrf(
                    f"Unparseable '! Port Impedance' line: {stripped!r}"
                )
            collected.extend(parsed)
            in_cont = (len(collected) % n_ports) != 0
            continue
        if in_cont:
            body = stripped[1:].strip()
            if _is_pure_numeric_comment(body):
                parsed = _parse_impedance_row(body, n_ports)
                if parsed is None:
                    raise FallbackToSkrf(
                        f"Unparseable '! Port Impedance' continuation line: {stripped!r}"
                    )
                collected.extend(parsed)
                in_cont = (len(collected) % n_ports) != 0
                continue
            in_cont = False

    if not seen_marker:
        return False, None
    if not collected:
        raise FallbackToSkrf("'! Port Impedance' comment present but no numeric values parsed.")
    if len(collected) == n_freqs * n_ports:
        mat = np.asarray(collected, dtype=np.complex128).reshape(n_freqs, n_ports)
        if n_freqs > 1 and np.allclose(mat, mat[0:1, :], rtol=0.0, atol=0.0):
            return True, mat[0].copy()
        return True, mat
    if len(collected) == n_ports:
        return True, np.asarray(collected, dtype=np.complex128)
    raise FallbackToSkrf(
        f"'! Port Impedance' value count {len(collected)} does not match "
        f"{n_ports} (constant) or {n_freqs * n_ports} (per-frequency)."
    )

_FREQ_SCALE: dict[str, float] = {
    "HZ": 1.0,
    "KHZ": 1e3,
    "MHZ": 1e6,
    "GHZ": 1e9,
}


class FallbackToSkrf(Exception):
    """Raised when a Touchstone feature requires scikit-rf fallback (Y/Z/H/G, mixed-mode, etc.)."""


def _strip_comment(line: str) -> str:
    idx = line.find("!")
    return line[:idx] if idx >= 0 else line


def _pairs_to_complex(vals: np.ndarray, fmt: str) -> np.ndarray:
    a = vals[..., 0]
    b = vals[..., 1]
    if fmt == "RI":
        return np.asarray(a + 1j * b, dtype=np.complex128)
    if fmt == "MA":
        rad = np.deg2rad(b)
        return np.asarray(a * (np.cos(rad) + 1j * np.sin(rad)), dtype=np.complex128)
    if fmt == "DB":
        mag = np.power(10.0, a / 20.0)
        rad = np.deg2rad(b)
        return np.asarray(mag * (np.cos(rad) + 1j * np.sin(rad)), dtype=np.complex128)
    raise FallbackToSkrf(f"Unsupported Touchstone format: {fmt!r}")


def _parse_option_tokens(tokens: list[str]) -> tuple[float, str, str, float]:
    freq_unit = "GHZ"
    param = "S"
    fmt = "MA"
    z0_val = 50.0
    i = 0
    while i < len(tokens):
        tok = tokens[i].upper()
        if tok in _FREQ_SCALE:
            freq_unit = tok
        elif tok in ("S", "Y", "Z", "H", "G"):
            param = tok
        elif tok in ("RI", "MA", "DB"):
            fmt = tok
        elif tok == "R":
            if i + 1 >= len(tokens):
                raise FallbackToSkrf("Option line ends with 'R' (per-frequency Port Impedance).")
            try:
                z0_val = float(tokens[i + 1])
            except ValueError as exc:
                raise FallbackToSkrf(f"Complex/exotic R token {tokens[i + 1]!r}") from exc
            i += 1
        i += 1
    if param != "S":
        raise FallbackToSkrf(f"Non-S parameter type {param!r} delegates to scikit-rf.")
    return _FREQ_SCALE[freq_unit], param, fmt, z0_val


def _infer_n_ports(path: Path) -> int:
    suf = path.suffix.lower()
    if suf.startswith(".s") and suf.endswith("p") and suf[2:-1].isdigit():
        return int(suf[2:-1])
    raise FallbackToSkrf(f"Cannot infer port count from suffix {suf!r}")


def _build_noise_data(
    noise_tokens: list[float], freq_scale: float, z0_norm: float
) -> NoiseData | None:
    if not noise_tokens:
        return None
    if len(noise_tokens) % 5 != 0:
        raise FallbackToSkrf("Irregular noise block token count.")
    arr = np.asarray(noise_tokens, dtype=np.float64).reshape(-1, 5)
    f_noise = arr[:, 0] * freq_scale
    nfmin_db = arr[:, 1]
    mag = arr[:, 2]
    ang = np.deg2rad(arr[:, 3])
    g_opt = mag * (np.cos(ang) + 1j * np.sin(ang))
    rn_ohm = arr[:, 4] * z0_norm
    # Non-finite entries are preserved (never silently dropped) so read-only forensics
    # (NoiseData.integrity_issues) can report them; noise metrics refuse corrupt blocks.
    return NoiseData(
        freq_hz=f_noise,
        nfmin_db=nfmin_db,
        gamma_opt=g_opt,
        rn_ohm=rn_ohm,
        z0_ohm=z0_norm,
    )


def _assemble_matrix(
    raw_pairs: np.ndarray,
    n_freqs: int,
    n_ports: int,
    fmt: str,
    *,
    matrix_format: str = "FULL",
    two_port_order: str = "21_12",
) -> np.ndarray:
    cplx = _pairs_to_complex(raw_pairs, fmt)
    s_mat = np.zeros((n_freqs, n_ports, n_ports), dtype=np.complex128)
    mf = matrix_format.upper()
    if mf == "FULL":
        s_mat = cplx.reshape(n_freqs, n_ports, n_ports)
        if n_ports == 2 and two_port_order == "21_12":
            # File row order: S11, S21, S12, S22 -> swap indices (0, 1) and (1, 0)
            s_out = s_mat.copy()
            s_out[:, 0, 1] = s_mat[:, 1, 0]
            s_out[:, 1, 0] = s_mat[:, 0, 1]
            return s_out
        return s_mat
    if mf == "LOWER":
        idx = 0
        for r in range(n_ports):
            for c in range(r + 1):
                s_mat[:, r, c] = cplx[:, idx]
                if r != c:
                    s_mat[:, c, r] = cplx[:, idx]
                idx += 1
        return s_mat
    if mf == "UPPER":
        idx = 0
        for r in range(n_ports):
            for c in range(r, n_ports):
                s_mat[:, r, c] = cplx[:, idx]
                if r != c:
                    s_mat[:, c, r] = cplx[:, idx]
                idx += 1
        return s_mat
    raise FallbackToSkrf(f"Unsupported matrix format: {matrix_format!r}")


def _looks_like_noise_block(remaining_clean_lines: list[str], prev_freq: float) -> bool:
    """Distinguish a genuine TS 1.0 2-port noise block from a descending S-param sweep.

    In TS 1.0, noise rows contain 5 tokens ``(f, Fmin, |Gamma_opt|, ang, Rn)`` and start at
    a restarted frequency ``<= prev_freq``. A descending 2-port S-parameter sweep also has
    ``f <= prev_freq`` on every row, and when ``(n_freqs - 1) * 9`` is divisible by 5 (e.g.
    21 points -> 180 tokens) the token-count check alone cannot tell them apart.
    """
    if not remaining_clean_lines:
        return False
    first_parts = remaining_clean_lines[0].split()
    if len(first_parts) == 0:
        return False
    line_lens: list[int] = []
    tokens: list[float] = []
    for ln in remaining_clean_lines:
        parts = ln.split()
        if not parts:
            continue
        line_lens.append(len(parts))
        try:
            tokens.extend(float(p) for p in parts)
        except ValueError:
            return False
    if not tokens:
        return False
    n_tok = len(tokens)
    # A valid 2-port noise block always has token count divisible by 5.
    if n_tok % 5 != 0:
        return False
    # If every remaining line is a 9-token S-param row (or token stream is an exact multiple
    # of 9 with strictly descending frequencies at stride 9), treat it as S-parameters unless
    # the lines themselves look like 5-token ascending noise rows.
    if n_tok % 9 == 0:
        s_freqs = tokens[0::9]
        s_all_finite = all(math.isfinite(f) for f in s_freqs)
        s_descending = (
            len(s_freqs) >= 1
            and s_all_finite
            and s_freqs[0] < prev_freq
            and all(s_freqs[i] > s_freqs[i + 1] for i in range(len(s_freqs) - 1))
        )
        n_freqs = tokens[0::5]
        n_ascending = (
            len(n_freqs) >= 2
            and all(math.isfinite(f) for f in n_freqs)
            and all(n_freqs[i] < n_freqs[i + 1] for i in range(len(n_freqs) - 1))
        )
        all_five_tok_lines = all(ln == 5 for ln in line_lens)
        if s_descending and not (all_five_tok_lines and n_ascending):
            return False
        if len(first_parts) >= 9 and not n_ascending:
            return False
    # Check for a trailing noise block after a descending S-param sweep:
    # if the first line has 9 tokens and the remaining lines match 9-token S-params followed
    # by 5-token noise, only flip to noise once we actually reach the 5-token section.
    if len(first_parts) == 9 and n_tok > 9:
        n_freqs = tokens[0::5]
        n_ascending = (
            len(n_freqs) >= 2
            and all(math.isfinite(f) for f in n_freqs)
            and all(n_freqs[i] < n_freqs[i + 1] for i in range(len(n_freqs) - 1))
        )
        if not n_ascending:
            try:
                next_f = float(first_parts[0])
            except ValueError:
                return False
            if math.isfinite(next_f) and next_f < prev_freq:
                # Look ahead: is the next 9-token record also strictly descending?
                second_f = tokens[9]
                if math.isfinite(second_f) and second_f < next_f:
                    return False
    return True


def _parse_ts1(lines: list[str], path: Path) -> NetworkData:
    n_ports = _infer_n_ports(path)
    freq_scale = 1e9
    fmt = "MA"
    z0_val = 50.0
    option_seen = False

    record_len = 1 + 2 * n_ports * n_ports
    data_chunks: list[str] = []
    noise_chunks: list[str] = []
    in_noise = False
    prev_freq = -math.inf
    tok_count = 0

    cleaned_lines: list[str] = []
    for raw_line in lines:
        clean = _strip_comment(raw_line).strip()
        if not clean:
            continue
        if clean.startswith("["):
            raise FallbackToSkrf("Bracket keyword encountered in TS1 file.")
        if clean.startswith("#"):
            if option_seen:
                continue
            freq_scale, _, fmt, z0_val = _parse_option_tokens(clean[1:].split())
            option_seen = True
            continue
        cleaned_lines.append(_normalize_dirty_numeric_line(clean))

    for idx_ln, clean in enumerate(cleaned_lines):
        if n_ports == 2:
            parts = clean.split()
            if not in_noise and tok_count > 0 and tok_count % record_len == 0:
                try:
                    cur_f = float(parts[0])
                except ValueError:
                    cur_f = math.nan
                if (
                    math.isfinite(cur_f)
                    and math.isfinite(prev_freq)
                    and cur_f <= prev_freq
                    and _looks_like_noise_block(cleaned_lines[idx_ln:], prev_freq)
                ):
                    in_noise = True
            if in_noise:
                noise_chunks.append(clean)
            else:
                if tok_count % record_len == 0:
                    try:
                        prev_freq = float(parts[0])
                    except ValueError:
                        prev_freq = math.nan
                tok_count += len(parts)
                data_chunks.append(clean)
        else:
            data_chunks.append(clean)

    if not data_chunks:
        raise ValueError("Touchstone file contains zero frequency points.")
    num_arr = np.fromstring(" ".join(data_chunks), sep=" ", dtype=np.float64)
    if num_arr.size == 0:
        raise ValueError("Touchstone file contains zero frequency points.")
    if num_arr.size % record_len != 0:
        raise FallbackToSkrf(
            f"Token count {num_arr.size} is not a multiple of record size {record_len}."
        )

    arr = num_arr.reshape(-1, record_len)
    freqs = arr[:, 0] * freq_scale
    raw_pairs = arr[:, 1:].reshape(arr.shape[0], n_ports * n_ports, 2)
    s_mat = _assemble_matrix(
        raw_pairs,
        arr.shape[0],
        n_ports,
        fmt,
        matrix_format="FULL",
        two_port_order="21_12",
    )
    z0_arr = np.full(n_ports, complex(z0_val, 0.0), dtype=np.complex128)
    has_pi, parsed_z0 = _parse_port_impedances(lines, n_ports, arr.shape[0])
    if has_pi and parsed_z0 is not None:
        z0_arr = parsed_z0
    port_names, is_renorm, hdr_warnings = parse_touchstone_comments(lines, n_ports)
    if not (bool(np.all(np.isfinite(freqs))) and bool(np.all(np.isfinite(s_mat)))):
        hdr_warnings = (
            *hdr_warnings,
            "NON_FINITE_DATA: Touchstone contains NaN or Inf values in frequency or S-parameters.",
        )
    noise: NoiseData | None = None
    if n_ports == 2 and noise_chunks:
        noise_arr = np.fromstring(" ".join(noise_chunks), sep=" ", dtype=np.float64)
        noise = _build_noise_data(noise_arr.tolist(), freq_scale, z0_val)
    return NetworkData(
        freq_hz=freqs,
        s=s_mat,
        z0=z0_arr,
        source_path=path,
        name=path.stem,
        noise=noise,
        port_names=port_names,
        is_renormalized=is_renorm,
        header_warnings=hdr_warnings,
    )


def _parse_ts2(lines: list[str], path: Path) -> NetworkData:
    """Parse Touchstone 2.0 keyword files.

    [Two-Port Data Order] is required by the TS 2.0 spec for 2-port files; when a
    non-conforming file omits it, ``21_12`` (TS 1.x legacy order, scikit-rf default) is
    assumed, identical to ``touchstone21.parse_touchstone_v21_text``.
    """
    freq_scale = 1e9
    fmt = "MA"
    z0_default = 50.0
    n_ports: int | None = None
    n_freqs: int | None = None
    n_noise_freqs: int | None = None
    two_port_order = "21_12"
    matrix_format = "FULL"
    ref_vals: list[float] = []
    net_chunks: list[str] = []
    noise_chunks: list[str] = []
    section = "HEADER"

    for raw_line in lines:
        clean = _strip_comment(raw_line).strip()
        if not clean:
            continue
        if section == "INFO":
            if clean.upper().startswith("[END INFORMATION]"):
                section = "HEADER"
            continue
        if clean.startswith("#"):
            freq_scale, _, fmt, z0_default = _parse_option_tokens(clean[1:].split())
            continue
        if clean.startswith("["):
            end_br = clean.find("]")
            if end_br < 0:
                raise ValueError(f"Malformed TS2 keyword line: {clean!r}")
            kw = clean[1:end_br].strip().upper()
            rest = clean[end_br + 1 :].strip()
            if kw == "VERSION":
                continue
            if kw == "NUMBER OF PORTS":
                n_ports = int(rest.split()[0])
                section = "HEADER"
            elif kw == "TWO-PORT DATA ORDER":
                two_port_order = rest.split()[0].upper()
                if two_port_order not in ("21_12", "12_21"):
                    raise FallbackToSkrf(f"Unsupported Two-Port Data Order: {two_port_order!r}")
            elif kw == "NUMBER OF FREQUENCIES":
                n_freqs = int(rest.split()[0])
            elif kw == "NUMBER OF NOISE FREQUENCIES":
                n_noise_freqs = int(rest.split()[0])
                continue
            elif kw == "REFERENCE":
                section = "REFERENCE"
                if rest:
                    ref_vals.extend(float(x) for x in rest.split())
            elif kw == "MATRIX FORMAT":
                matrix_format = rest.split()[0].upper()
                section = "HEADER"
            elif kw == "NETWORK DATA":
                section = "NETWORK"
                if rest:
                    net_chunks.append(_normalize_dirty_numeric_line(rest))
            elif kw == "NOISE DATA":
                section = "NOISE"
                if rest:
                    noise_chunks.append(_normalize_dirty_numeric_line(rest))
            elif kw == "END":
                break
            elif kw in ("MIXED-MODE ORDER", "BEGIN INFORMATION", "DEFINE DATA"):
                if kw == "BEGIN INFORMATION":
                    section = "INFO"
                else:
                    raise FallbackToSkrf(f"TS2 keyword [{kw}] delegates to scikit-rf.")
            elif kw == "END INFORMATION":
                section = "HEADER"
            else:
                raise FallbackToSkrf(f"Unhandled TS2 keyword: [{kw}]")
            continue

        if section == "INFO":
            continue
        if section == "REFERENCE":
            ref_vals.extend(float(x) for x in clean.split())
        elif section == "NETWORK":
            net_chunks.append(_normalize_dirty_numeric_line(clean))
        elif section == "NOISE":
            noise_chunks.append(_normalize_dirty_numeric_line(clean))

    if n_ports is None or n_ports <= 0:
        raise ValueError("TS2 file missing valid [Number of Ports].")
    if not net_chunks:
        raise ValueError("Touchstone file contains zero frequency points.")

    if matrix_format == "FULL":
        n_entries = n_ports * n_ports
    elif matrix_format in ("LOWER", "UPPER"):
        n_entries = n_ports * (n_ports + 1) // 2
    else:
        raise FallbackToSkrf(f"Unsupported matrix format: {matrix_format!r}")

    net_arr = np.fromstring(" ".join(net_chunks), sep=" ", dtype=np.float64)
    record_len = 1 + 2 * n_entries
    if net_arr.size == 0:
        raise ValueError("Touchstone file contains zero frequency points.")
    if net_arr.size % record_len != 0:
        raise FallbackToSkrf(
            f"TS2 token count {net_arr.size} is not a multiple of record size {record_len}."
        )
    actual_freqs = net_arr.size // record_len
    if n_freqs is not None and actual_freqs != n_freqs:
        raise FallbackToSkrf(f"TS2 declared {n_freqs} freqs, found {actual_freqs}.")

    arr = net_arr.reshape(actual_freqs, record_len)
    freqs = arr[:, 0] * freq_scale
    raw_pairs = arr[:, 1:].reshape(actual_freqs, n_entries, 2)
    s_mat = _assemble_matrix(
        raw_pairs,
        actual_freqs,
        n_ports,
        fmt,
        matrix_format=matrix_format,
        two_port_order=two_port_order,
    )

    if len(ref_vals) == n_ports:
        z0_arr = np.asarray(ref_vals, dtype=np.complex128)
    elif len(ref_vals) == 1:
        z0_arr = np.full(n_ports, complex(ref_vals[0], 0.0), dtype=np.complex128)
    elif not ref_vals:
        z0_arr = np.full(n_ports, complex(z0_default, 0.0), dtype=np.complex128)
    else:
        raise FallbackToSkrf(f"Unexpected [Reference] length {len(ref_vals)} for {n_ports}P.")
    has_pi, parsed_z0 = _parse_port_impedances(lines, n_ports, actual_freqs)
    if has_pi and parsed_z0 is not None and not ref_vals:
        z0_arr = parsed_z0
    port_names, is_renorm, hdr_warnings = parse_touchstone_comments(lines, n_ports)
    if not (bool(np.all(np.isfinite(freqs))) and bool(np.all(np.isfinite(s_mat)))):
        hdr_warnings = (
            *hdr_warnings,
            "NON_FINITE_DATA: Touchstone contains NaN or Inf values in frequency or S-parameters.",
        )
    # Touchstone 2.x spec: [Noise Data] Rn is normalized to the option line # ... R <val>.
    z0_noise = float(z0_default)

    noise_tokens_arr = (
        np.fromstring(" ".join(noise_chunks), sep=" ", dtype=np.float64)
        if noise_chunks
        else np.array([], dtype=np.float64)
    )
    if (
        n_noise_freqs is not None
        and noise_tokens_arr.size > 0
        and noise_tokens_arr.size % 5 == 0
        and noise_tokens_arr.size // 5 != n_noise_freqs
    ):
        raise FallbackToSkrf(
            f"TS2 declared {n_noise_freqs} noise freqs, found {noise_tokens_arr.size // 5}."
        )
    noise = (
        _build_noise_data(noise_tokens_arr.tolist(), freq_scale, z0_noise)
        if n_ports == 2 and noise_tokens_arr.size > 0
        else None
    )
    return NetworkData(
        freq_hz=freqs,
        s=s_mat,
        z0=z0_arr,
        source_path=path,
        name=path.stem,
        noise=noise,
        port_names=port_names,
        is_renormalized=is_renorm,
        header_warnings=hdr_warnings,
    )


def parse_touchstone_fast(path: Path) -> NetworkData:
    """Parse Touchstone 1.0/2.0 strictly in pure NumPy (zero scikit-rf import)."""
    try:
        text = read_text_auto(path, errors="replace", fallback_encodings=PROGRESSIVE_ENCODINGS)
    except UnicodeDecodeError as exc:
        from rfauto_contract.io.touchstone import TouchstoneLoadError

        raise TouchstoneLoadError(f"Failed to decode Touchstone file {path}: {exc}") from exc
    lines = text.splitlines()
    if path.suffix.lower() == ".ts":
        return _parse_ts2(lines, path)
    for raw in lines:
        s = _strip_comment(raw).strip()
        if not s:
            continue
        if s.upper().startswith("[VERSION]"):
            return _parse_ts2(lines, path)
        break
    return _parse_ts1(lines, path)
