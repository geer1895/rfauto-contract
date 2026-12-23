"""Read-only nonlinear X-parameter (.xnp) and Load-Pull (.lp) parser."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class XParamLoadError(ValueError):
    """Raised when an X-parameter (.xnp) or Load-Pull file is malformed."""


@dataclass(frozen=True, slots=True)
class XParamPoint:
    """Single operating point holding harmonic incident/scattered waves and X(F/S/T) terms."""

    freq_hz: float
    p_dc_w: float
    a_waves: dict[tuple[int, int], complex]
    b_waves: dict[tuple[int, int], complex]
    x_s: dict[str, complex] = field(default_factory=dict)
    x_t: dict[str, complex] = field(default_factory=dict)
    bias: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class XParamDataset:
    """Immutable parsed X-parameter (.xnp) dataset with source SHA-256."""

    points: list[XParamPoint]
    source_sha256: str
    z0_ohm: float = 50.0
    source_path: Path | None = None


@dataclass(frozen=True, slots=True)
class LoadPullPoint:
    """Single Load-Pull impedance sweep operating point."""

    gamma_load: complex
    p_in_w: float
    p_out_w: float
    p_dc_w: float = 0.0
    p_refl_w: float = 0.0
    freq_hz: float = 0.0


@dataclass(frozen=True, slots=True)
class LoadPullDataset:
    """Immutable parsed Load-Pull dataset with source SHA-256."""

    points: list[LoadPullPoint]
    source_sha256: str
    z0_ohm: float = 50.0
    passive_tuner: bool = True
    source_path: Path | None = None


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _parse_complex_pair(re_s: str, im_s: str) -> complex:
    val = complex(float(re_s), float(im_s))
    if not (math.isfinite(val.real) and math.isfinite(val.imag)):
        raise XParamLoadError(f"Non-finite complex value: ({re_s}, {im_s})")
    return val


def parse_xnp_text(
    text: str, *, source_path: Path | None = None, source_sha256: str | None = None
) -> XParamDataset:
    """Parse simplified/standard text X-parameter (.xnp) blocks without mutating source files."""
    if not text.strip():
        raise XParamLoadError("Empty X-parameter (.xnp) content.")
    z0 = 50.0
    cur_bias: dict[str, float] = {}
    cur_freq = 0.0
    cur_p_dc = 0.0
    a_waves: dict[tuple[int, int], complex] = {}
    b_waves: dict[tuple[int, int], complex] = {}
    x_s: dict[str, complex] = {}
    x_t: dict[str, complex] = {}
    points: list[XParamPoint] = []
    in_block = False

    for raw in text.splitlines():
        line = raw.split("!", 1)[0].strip()
        if not line:
            continue
        up = line.upper()
        if up.startswith("#"):
            toks = up[1:].split()
            for idx, tok in enumerate(toks):
                if tok == "R" and idx + 1 < len(toks):
                    z0 = float(toks[idx + 1])
            continue
        if up.startswith("VAR "):
            # VAR Name = value
            rhs = line[4:].split("=", 1)
            if len(rhs) == 2:
                k = rhs[0].strip().split("(", 1)[0].strip()
                v = float(rhs[1].strip())
                if not math.isfinite(v):
                    raise XParamLoadError(f"Non-finite VAR {k!r}: {v!r}")
                if k.lower() in ("p_dc", "pdc", "p_dc_w"):
                    cur_p_dc = v
                elif k.lower() in ("freq", "freq_hz"):
                    cur_freq = v
                else:
                    cur_bias[k] = v
            continue
        if up.startswith("BEGIN"):
            in_block = True
            a_waves, b_waves, x_s, x_t = {}, {}, {}, {}
            continue
        if up.startswith("END") and in_block:
            points.append(
                XParamPoint(
                    freq_hz=cur_freq,
                    p_dc_w=cur_p_dc,
                    a_waves=dict(a_waves),
                    b_waves=dict(b_waves),
                    x_s=dict(x_s),
                    x_t=dict(x_t),
                    bias=dict(cur_bias),
                )
            )
            in_block = False
            continue
        if in_block:
            parts = line.replace(",", " ").split()
            tag = parts[0].upper()
            if tag == "FREQ" and len(parts) >= 2:
                cur_freq = float(parts[1])
            elif tag in ("PDC", "P_DC") and len(parts) >= 2:
                cur_p_dc = float(parts[1])
            elif tag == "A" and len(parts) >= 5:
                a_waves[(int(parts[1]), int(parts[2]))] = _parse_complex_pair(parts[3], parts[4])
            elif tag in ("B", "XF") and len(parts) >= 5:
                b_waves[(int(parts[1]), int(parts[2]))] = _parse_complex_pair(parts[3], parts[4])
            elif tag == "XS" and len(parts) >= 4:
                x_s[parts[1]] = _parse_complex_pair(parts[2], parts[3])
            elif tag == "XT" and len(parts) >= 4:
                x_t[parts[1]] = _parse_complex_pair(parts[2], parts[3])

    if not points:
        raise XParamLoadError("X-parameter (.xnp) contains no BEGIN..END blocks.")
    return XParamDataset(
        points=points,
        source_sha256=source_sha256 or _sha256_text(text),
        z0_ohm=z0,
        source_path=source_path,
    )


def load_xnp(path: str | Path) -> XParamDataset:
    """Read-only load of an X-parameter (.xnp) file."""
    src = Path(path)
    if not src.is_file():
        raise XParamLoadError(f"X-parameter file not found: {src}")
    raw = src.read_bytes()
    return parse_xnp_text(
        raw.decode("utf-8"),
        source_path=src,
        source_sha256=hashlib.sha256(raw).hexdigest(),
    )


def parse_loadpull_text(
    text: str,
    *,
    source_path: Path | None = None,
    z0_ohm: float = 50.0,
    passive_tuner: bool = True,
    source_sha256: str | None = None,
) -> LoadPullDataset:
    """Parse JSON or CSV/whitespace Load-Pull sweep table (strict allow_nan=False)."""
    raw = text.strip()
    if not raw:
        raise XParamLoadError("Empty Load-Pull dataset.")
    pts: list[LoadPullPoint] = []
    if raw.startswith("{") or raw.startswith("["):
        data = json.loads(raw)
        rows: list[dict[str, Any]] = data["points"] if isinstance(data, dict) else data
        if isinstance(data, dict):
            z0_ohm = float(data.get("z0_ohm", z0_ohm))
            passive_tuner = bool(data.get("passive_tuner", passive_tuner))
        for r in rows:
            g = complex(float(r["gamma_re"]), float(r["gamma_im"]))
            pt = LoadPullPoint(
                gamma_load=g,
                p_in_w=float(r["p_in_w"]),
                p_out_w=float(r["p_out_w"]),
                p_dc_w=float(r.get("p_dc_w", 0.0)),
                p_refl_w=float(r.get("p_refl_w", 0.0)),
                freq_hz=float(r.get("freq_hz", 0.0)),
            )
            pts.append(pt)
    else:
        for line in raw.splitlines():
            s = line.split("!", 1)[0].split("#", 1)[0].strip()
            if not s or s.lower().startswith("gamma"):
                continue
            vals = [float(x) for x in s.replace(",", " ").split()]
            if len(vals) < 4:
                raise XParamLoadError(f"Malformed Load-Pull row: {line!r}")
            pts.append(
                LoadPullPoint(
                    gamma_load=complex(vals[0], vals[1]),
                    p_in_w=vals[2],
                    p_out_w=vals[3],
                    p_dc_w=vals[4] if len(vals) > 4 else 0.0,
                    p_refl_w=vals[5] if len(vals) > 5 else 0.0,
                    freq_hz=vals[6] if len(vals) > 6 else 0.0,
                )
            )
    if not pts:
        raise XParamLoadError("Load-Pull dataset contains zero points.")
    for pt in pts:
        vals_chk = (
            pt.gamma_load.real,
            pt.gamma_load.imag,
            pt.p_in_w,
            pt.p_out_w,
            pt.p_dc_w,
            pt.p_refl_w,
        )
        if not all(math.isfinite(v) for v in vals_chk):
            raise XParamLoadError("Non-finite value in Load-Pull point.")
    return LoadPullDataset(
        points=pts,
        source_sha256=source_sha256 or _sha256_text(text),
        z0_ohm=z0_ohm,
        passive_tuner=passive_tuner,
        source_path=source_path,
    )


def load_loadpull(path: str | Path, *, passive_tuner: bool = True) -> LoadPullDataset:
    """Read-only load of a Load-Pull (.lp / .json / .csv) file."""
    src = Path(path)
    if not src.is_file():
        raise XParamLoadError(f"Load-Pull file not found: {src}")
    raw = src.read_bytes()
    return parse_loadpull_text(
        raw.decode("utf-8"),
        source_path=src,
        passive_tuner=passive_tuner,
        source_sha256=hashlib.sha256(raw).hexdigest(),
    )
