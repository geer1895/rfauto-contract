"""Read-only Touchstone 2.0 / 2.1 parser with full Mixed-Mode unitary transform.

Supports [Version], [Number of Ports], [Two-Port Data Order] (12_21 / 21_12),
[Number of Frequencies], [Number of Noise Frequencies], [Reference], [Matrix Format]
(Full / Lower / Upper), [Mixed-Mode Order] (e.g. ``D1,2 D3,4 C1,2 C3,4`` or the
hyphenated ``D1-2`` spelling, with exact S_se = M^H S_mm M), [Begin Information] ..
[End Information] (skipped verbatim), [Network Data], multi-line wrapped [Noise Data],
and [End]. Never mutates source files.

Two-port default order: the Touchstone 2.0/2.1 specification makes [Two-Port Data
Order] *required* for 2-port files. When a non-conforming file omits it, both this
parser and ``touchstone_fast`` assume ``21_12`` (the Touchstone 1.x legacy column order
S11 S21 S12 S22, also scikit-rf's default), so the two loaders never disagree.
"""

from __future__ import annotations

import math
import re
import warnings
from pathlib import Path

import numpy as np
import numpy.typing as npt

from rfauto_contract.core.models import NetworkData, NoiseData
from rfauto_contract.core.text_io import read_text_auto
from rfauto_contract.io.touchstone import TouchstoneLoadError

_FREQ_SCALE: dict[str, float] = {
    "HZ": 1.0,
    "KHZ": 1.0e3,
    "MHZ": 1.0e6,
    "GHZ": 1.0e9,
}
_MM_TOKEN_RE = re.compile(r"^([SDC])(\d+)(?:[,\-](\d+))?$", re.IGNORECASE)
_KW_RE = re.compile(r"^\[([^\]]+)\]\s*(.*)$")


class TouchstoneConsistencyWarning(UserWarning):
    """Non-fatal Touchstone header inconsistency (data is still loaded read-only)."""


def _to_complex(a: float, b: float, fmt: str) -> complex:
    if fmt == "RI":
        return complex(a, b)
    if fmt == "MA":
        rad = math.radians(b)
        return complex(a * math.cos(rad), a * math.sin(rad))
    if fmt == "DB":
        mag = 10.0 ** (a / 20.0)
        rad = math.radians(b)
        return complex(mag * math.cos(rad), mag * math.sin(rad))
    raise TouchstoneLoadError(f"Unsupported Touchstone data format: {fmt!r}")


def build_mixed_mode_transform(
    mm_tokens: list[str], n_ports: int
) -> npt.NDArray[np.complex128]:
    """Build exact orthogonal/unitary mixed-mode matrix M such that S_mm = M @ S_se @ M.H."""
    if len(mm_tokens) != n_ports:
        raise TouchstoneLoadError(
            f"[Mixed-Mode Order] has {len(mm_tokens)} tokens, expected {n_ports}."
        )
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    m_mat = np.zeros((n_ports, n_ports), dtype=np.complex128)
    for row_i, raw in enumerate(mm_tokens):
        mt = _MM_TOKEN_RE.match(raw.strip())
        if not mt:
            raise TouchstoneLoadError(f"Invalid [Mixed-Mode Order] token: {raw!r}")
        kind = mt.group(1).upper()
        p1 = int(mt.group(2))
        p2_raw = mt.group(3)
        if not (1 <= p1 <= n_ports):
            raise TouchstoneLoadError(f"Mixed-mode port {p1} out of range [1, {n_ports}].")
        if kind == "S":
            m_mat[row_i, p1 - 1] = 1.0
        else:
            if p2_raw is None:
                raise TouchstoneLoadError(f"Mixed-mode token {raw!r} requires two ports.")
            p2 = int(p2_raw)
            if not (1 <= p2 <= n_ports) or p1 == p2:
                raise TouchstoneLoadError(f"Invalid mixed-mode port pair in {raw!r}.")
            if kind == "D":
                m_mat[row_i, p1 - 1] = inv_sqrt2
                m_mat[row_i, p2 - 1] = -inv_sqrt2
            else:  # C
                m_mat[row_i, p1 - 1] = inv_sqrt2
                m_mat[row_i, p2 - 1] = inv_sqrt2
    ortho_err = float(np.linalg.norm(m_mat.conj().T @ m_mat - np.eye(n_ports), ord="fro"))
    if ortho_err > 1e-12:
        raise TouchstoneLoadError(
            f"[Mixed-Mode Order] does not form a unitary transform (err={ortho_err:.3e})."
        )
    return m_mat


def _parse_option_line(line: str) -> tuple[float, str, float]:
    toks = line[1:].strip().upper().split()
    f_scale = 1.0e9
    fmt = "MA"
    z_ref = 50.0
    i = 0
    while i < len(toks):
        t = toks[i]
        if t in _FREQ_SCALE:
            f_scale = _FREQ_SCALE[t]
        elif t in ("RI", "MA", "DB"):
            fmt = t
        elif t == "S":
            pass
        elif t == "R" and i + 1 < len(toks):
            z_ref = float(toks[i + 1])
            i += 1
        elif t in ("Y", "Z", "H", "G"):
            raise TouchstoneLoadError(
                f"Touchstone 2.1 fast parser currently supports S-parameters only, got {t!r}."
            )
        i += 1
    return f_scale, fmt, z_ref


def parse_touchstone_v21_text(
    text: str,
    *,
    source_path: Path | None = None,
    convert_mixed_mode_to_se: bool = True,
) -> NetworkData:
    """Parse Touchstone 2.0/2.1 content string into an immutable NetworkData object."""
    version = ""
    n_ports: int | None = None
    two_port_order = "21_12"
    n_freqs_declared: int | None = None
    n_noise_declared: int | None = None
    matrix_format = "FULL"
    ref_values: list[float] = []
    mm_tokens: list[str] = []
    f_scale = 1.0e9
    fmt = "MA"
    default_z0 = 50.0
    option_seen = False

    section = ""
    net_chunks: list[str] = []
    noise_chunks: list[str] = []
    in_info = False

    for raw_line in text.splitlines():
        line = raw_line.split("!", 1)[0].strip()
        if not line:
            continue
        if in_info:
            if line.lower().startswith("[end information]"):
                in_info = False
            continue
        if line.startswith("#") and not option_seen:
            f_scale, fmt, default_z0 = _parse_option_line(line)
            option_seen = True
            continue
        m_kw = _KW_RE.match(line)
        if m_kw:
            kw = m_kw.group(1).strip().lower()
            rest = m_kw.group(2).strip()
            if kw == "version":
                version = rest
                if version not in ("2.0", "2.1"):
                    raise TouchstoneLoadError(
                        f"Unsupported Touchstone v2 [Version]: {version!r} (expected 2.0/2.1)."
                    )
                section = ""
            elif kw == "number of ports":
                n_ports = int(rest)
                if n_ports < 1:
                    raise TouchstoneLoadError(f"Invalid [Number of Ports]: {n_ports}")
                section = ""
            elif kw == "two-port data order":
                two_port_order = rest.upper()
                if two_port_order not in ("12_21", "21_12"):
                    raise TouchstoneLoadError(
                        f"Invalid [Two-Port Data Order]: {two_port_order!r}"
                    )
                section = ""
            elif kw == "number of frequencies":
                n_freqs_declared = int(rest)
                if n_freqs_declared < 1:
                    raise TouchstoneLoadError(
                        f"Invalid [Number of Frequencies]: {n_freqs_declared}"
                    )
                section = ""
            elif kw == "number of noise frequencies":
                n_noise_declared = int(rest)
                if n_noise_declared < 1:
                    raise TouchstoneLoadError(
                        f"Invalid [Number of Noise Frequencies]: {n_noise_declared}"
                    )
                section = ""
            elif kw == "begin information":
                in_info = True
                section = ""
            elif kw == "matrix format":
                matrix_format = rest.upper()
                if matrix_format not in ("FULL", "LOWER", "UPPER"):
                    raise TouchstoneLoadError(f"Invalid [Matrix Format]: {matrix_format!r}")
                section = ""
            elif kw == "reference":
                section = "reference"
                if rest:
                    ref_values.extend(float(x) for x in rest.split())
            elif kw == "mixed-mode order":
                section = "mixed_mode"
                if rest:
                    mm_tokens.extend(rest.split())
            elif kw == "network data":
                section = "network"
                if rest:
                    net_chunks.append(rest)
            elif kw == "noise data":
                section = "noise"
                if rest:
                    noise_chunks.append(rest)
            elif kw == "end":
                break
            else:
                section = ""
            continue

        if section == "reference":
            ref_values.extend(float(x) for x in line.split())
        elif section == "mixed_mode":
            mm_tokens.extend(line.split())
        elif section == "network":
            net_chunks.append(line)
        elif section == "noise":
            # Wrapped rows are legal: accumulate a token stream, reshape to 5-tuples later.
            noise_chunks.append(line)

    if not version:
        raise TouchstoneLoadError("Missing required [Version] 2.0/2.1 header.")
    if n_ports is None:
        raise TouchstoneLoadError("Missing required [Number of Ports] header.")
    if not net_chunks:
        raise TouchstoneLoadError("Missing or empty [Network Data] section.")

    net_arr = np.fromstring(" ".join(net_chunks), sep=" ", dtype=np.float64)
    if net_arr.size == 0:
        raise TouchstoneLoadError("Missing or empty [Network Data] section.")

    n_entries = n_ports * n_ports if matrix_format == "FULL" else n_ports * (n_ports + 1) // 2
    vals_per_freq = 1 + 2 * n_entries
    if net_arr.size % vals_per_freq != 0:
        raise TouchstoneLoadError(
            f"[Network Data] value count {net_arr.size} is not divisible by "
            f"{vals_per_freq} for {n_ports}-port {matrix_format} matrix."
        )
    n_freqs = net_arr.size // vals_per_freq
    if n_freqs_declared is not None and n_freqs != n_freqs_declared:
        raise TouchstoneLoadError(
            f"Declared [Number of Frequencies]={n_freqs_declared}, parsed {n_freqs}."
        )

    arr2d = net_arr.reshape(n_freqs, vals_per_freq)
    freqs = arr2d[:, 0] * f_scale
    if not bool(np.all(np.isfinite(freqs))):
        bad_row = int(np.argmax(~np.isfinite(freqs)))
        raise TouchstoneLoadError(f"Non-finite frequency at row {bad_row}: {freqs[bad_row]!r}")

    pairs = arr2d[:, 1:].reshape(n_freqs, n_entries, 2)
    a_vals = pairs[..., 0]
    b_vals = pairs[..., 1]
    if fmt == "RI":
        cplx = np.asarray(a_vals + 1j * b_vals, dtype=np.complex128)
    elif fmt == "MA":
        rad = np.deg2rad(b_vals)
        cplx = np.asarray(a_vals * (np.cos(rad) + 1j * np.sin(rad)), dtype=np.complex128)
    elif fmt == "DB":
        mag = np.power(10.0, a_vals / 20.0)
        rad = np.deg2rad(b_vals)
        cplx = np.asarray(mag * (np.cos(rad) + 1j * np.sin(rad)), dtype=np.complex128)
    else:
        raise TouchstoneLoadError(f"Unsupported Touchstone data format: {fmt!r}")

    if matrix_format == "FULL":
        s_mat = cplx.reshape(n_freqs, n_ports, n_ports)
        if not bool(np.all(np.isfinite(s_mat))):
            bad_pos = np.argwhere(~np.isfinite(s_mat))[0]
            raise TouchstoneLoadError(
                f"Non-finite S-parameter at row {int(bad_pos[0])}, "
                f"({int(bad_pos[1]) + 1},{int(bad_pos[2]) + 1})."
            )
        if n_ports == 2 and two_port_order == "21_12":
            s_out = s_mat.copy()
            s_out[:, 0, 1] = s_mat[:, 1, 0]
            s_out[:, 1, 0] = s_mat[:, 0, 1]
            s_mat = s_out
    elif matrix_format == "LOWER":
        s_mat = np.zeros((n_freqs, n_ports, n_ports), dtype=np.complex128)
        idx_c = 0
        for r in range(n_ports):
            for c in range(r + 1):
                s_mat[:, r, c] = cplx[:, idx_c]
                if r != c:
                    s_mat[:, c, r] = cplx[:, idx_c]
                idx_c += 1
    else:  # UPPER
        s_mat = np.zeros((n_freqs, n_ports, n_ports), dtype=np.complex128)
        idx_c = 0
        for r in range(n_ports):
            for c in range(r, n_ports):
                s_mat[:, r, c] = cplx[:, idx_c]
                if r != c:
                    s_mat[:, c, r] = cplx[:, idx_c]
                idx_c += 1

    if ref_values:
        if len(ref_values) == 1:
            z0 = np.full(n_ports, ref_values[0], dtype=np.complex128)
        elif len(ref_values) == n_ports:
            z0 = np.asarray(ref_values, dtype=np.complex128)
        else:
            raise TouchstoneLoadError(
                f"[Reference] has {len(ref_values)} impedances, expected 1 or {n_ports}."
            )
    else:
        z0 = np.full(n_ports, default_z0, dtype=np.complex128)

    ref_issues: list[str] = []
    if mm_tokens and convert_mixed_mode_to_se:
        m_mat = build_mixed_mode_transform(mm_tokens, n_ports)
        # Exact inverse unitary transform: S_se = M^H @ S_mm @ M
        m_h = m_mat.conj().T
        s_mat = np.asarray(m_h[None, :, :] @ s_mat @ m_mat[None, :, :], dtype=np.complex128)
        # Reference impedances. Touchstone 2.x lists [Reference] per *single-ended* port
        # (port order), with implied mode references Z_D = 2 Z_se, Z_C = Z_se / 2, i.e.
        # Z_D = 4 Z_C. Some writers instead list one reference per mixed-mode row; that
        # legacy layout is recognised only when every (D, C) pair is mode-consistent
        # (Z_D == 4 Z_C per row), in which case Z_se = Z_D / 2 = 2 Z_C. Otherwise the
        # spec-conforming per-port reading is used, and a pair whose single-ended
        # references differ or whose row-wise Z_D/Z_C violates Z_D == 4 Z_C records a
        # consistency warning and populates NetworkData.reference_issues.
        z0_se = np.empty(n_ports, dtype=np.complex128)
        z0_assigned = np.zeros(n_ports, dtype=bool)
        pair_refs: dict[tuple[int, int], dict[str, complex]] = {}
        row_single: dict[int, complex] = {}
        for row_i, raw_tok in enumerate(mm_tokens):
            mt = _MM_TOKEN_RE.match(raw_tok.strip())
            if not mt:
                continue
            kind = mt.group(1).upper()
            p1 = int(mt.group(2)) - 1
            if kind == "S":
                row_single[p1] = complex(z0[row_i])
            else:
                p2 = int(mt.group(3)) - 1
                pair_refs.setdefault((min(p1, p2), max(p1, p2)), {})[kind] = complex(z0[row_i])

        def _mode_consistent(refs: dict[str, complex]) -> bool:
            if "D" not in refs or "C" not in refs:
                return False
            z_d, z_c = refs["D"], refs["C"]
            return abs(z_d - 4.0 * z_c) <= 1e-9 * max(abs(z_d), 1.0)

        legacy_rows = (
            len(ref_values) == n_ports
            and bool(pair_refs)
            and all(_mode_consistent(r) for r in pair_refs.values())
        )
        if legacy_rows:
            for p_se, z_s in row_single.items():
                z0_se[p_se] = z_s
                z0_assigned[p_se] = True
            for (pa, pb), refs in pair_refs.items():
                z0_se[pa] = z0_se[pb] = 0.5 * refs["D"]
                z0_assigned[pa] = z0_assigned[pb] = True
            if np.all(z0_assigned):
                z0 = z0_se
        else:
            d_vals = {r["D"] for r in pair_refs.values() if "D" in r}
            c_vals = {r["C"] for r in pair_refs.values() if "C" in r}
            # Detect uniform row-wise mixed-mode [Reference] violating Z_D == 4*Z_C
            # (e.g. [Reference] 100 100 40 40 with D1,2 D3,4 C1,2 C3,4) while avoiding
            # false positives on valid spec per-port SE files like ts_ex_16.ts.
            row_wise_mm_mismatch = (
                len(ref_values) == n_ports
                and not row_single
                and len(d_vals) == 1
                and len(c_vals) == 1
                and abs(next(iter(d_vals)) - next(iter(c_vals)))
                > 1e-9 * max(abs(next(iter(d_vals))), 1.0)
                and not all(_mode_consistent(r) for r in pair_refs.values())
            )
            for pa, pb in sorted(pair_refs):
                if abs(z0[pa] - z0[pb]) > 1e-9 * max(abs(z0[pa]), 1.0):
                    z_d = complex(z0[pa] + z0[pb])
                    z_c = complex(z0[pa] * z0[pb] / (z0[pa] + z0[pb]))
                    msg = (
                        f"[Reference] inconsistency for pair ({pa + 1},{pb + 1}): asymmetric "
                        f"single-ended references {z0[pa].real:g}/{z0[pb].real:g} Ohm give "
                        f"Z_D={z_d.real:g} Ohm != 4*Z_C={4.0 * z_c.real:g} Ohm; the uncoupled "
                        "mixed-mode reference is ill-defined."
                    )
                    ref_issues.append(msg)
                    warnings.warn(msg, TouchstoneConsistencyWarning, stacklevel=2)
                elif row_wise_mm_mismatch:
                    refs = pair_refs[(pa, pb)]
                    z_d, z_c = refs["D"], refs["C"]
                    msg = (
                        f"[Reference] mixed-mode mismatch for pair ({pa + 1},{pb + 1}): "
                        f"Z_D={z_d.real:g} Ohm != 4*Z_C={4.0 * z_c.real:g} Ohm "
                        f"(Z_C={z_c.real:g} Ohm)."
                    )
                    ref_issues.append(msg)
                    warnings.warn(msg, TouchstoneConsistencyWarning, stacklevel=2)

    noise_data: NoiseData | None = None
    if noise_chunks:
        noise_arr = np.fromstring(" ".join(noise_chunks), sep=" ", dtype=np.float64)
        if noise_arr.size % 5 != 0:
            raise TouchstoneLoadError(
                f"[Noise Data] token count {noise_arr.size} is not a multiple of 5 "
                "(freq, NFmin, |Gamma_opt|, angle, Rn)."
            )
        n_arr = noise_arr.reshape(-1, 5)
        if n_noise_declared is not None and n_arr.shape[0] != n_noise_declared:
            raise TouchstoneLoadError(
                f"Declared [Number of Noise Frequencies]={n_noise_declared}, "
                f"parsed {n_arr.shape[0]}."
            )
        # Non-finite noise entries are preserved (not silently dropped) so read-only
        # forensics (NoiseData.integrity_issues) can report them; metrics refuse them.
        nf_f = n_arr[:, 0] * f_scale
        nf_min = n_arr[:, 1]
        g_mag = n_arr[:, 2]
        g_ang = np.radians(n_arr[:, 3])
        g_opt = g_mag * (np.cos(g_ang) + 1j * np.sin(g_ang))
        rn_norm = n_arr[:, 4]
        noise_data = NoiseData(
            freq_hz=nf_f,
            nfmin_db=nf_min,
            gamma_opt=np.asarray(g_opt, dtype=np.complex128),
            rn_ohm=rn_norm * float(np.real(z0[0])),
            z0_ohm=float(np.real(z0[0])),
        )

    label = source_path.name if source_path is not None else "touchstone_v21"
    return NetworkData(
        freq_hz=freqs,
        s=s_mat,
        z0=z0,
        noise=noise_data,
        name=label,
        source_path=source_path,
        reference_issues=tuple(ref_issues),
    )


def load_touchstone_v21(
    path: str | Path,
    *,
    convert_mixed_mode_to_se: bool = True,
) -> NetworkData:
    """Read-only load of a Touchstone 2.0/2.1 file."""
    src = Path(path)
    if not src.is_file():
        raise TouchstoneLoadError(f"Touchstone 2.1 file not found: {src}")
    try:
        text = read_text_auto(src)
    except UnicodeDecodeError as exc:
        raise TouchstoneLoadError(f"Failed to decode Touchstone 2.1 file {src}: {exc}") from exc
    return parse_touchstone_v21_text(
        text,
        source_path=src,
        convert_mixed_mode_to_se=convert_mixed_mode_to_se,
    )
