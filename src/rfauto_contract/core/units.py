"""Lightweight deterministic physical unit parser (no heavy runtime dependencies)."""

from __future__ import annotations

import math
import re
from typing import Any

_NUMBER_UNIT_RE = re.compile(
    r"^\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*([A-Za-z_ΩΩμµ°%]*)\s*$"
)

_FREQ_SCALE: dict[str, float] = {
    "hz": 1.0,
    "khz": 1e3,
    "mhz": 1e6,
    "ghz": 1e9,
    "thz": 1e12,
}

_LENGTH_SCALE: dict[str, float] = {
    "km": 1e3,
    "m": 1.0,
    "cm": 1e-2,
    "mm": 1e-3,
    "um": 1e-6,
    "μm": 1e-6,
    "µm": 1e-6,
    "nm": 1e-9,
    "mil": 25.4e-6,
    "in": 0.0254,
}

_TIME_SCALE: dict[str, float] = {
    "s": 1.0,
    "ms": 1e-3,
    "us": 1e-6,
    "μs": 1e-6,
    "µs": 1e-6,
    "ns": 1e-9,
    "ps": 1e-12,
    "fs": 1e-15,
}

# Case-sensitive impedance table to distinguish mOhm (1e-3) from MOhm (1e6).
_IMPEDANCE_SCALE: dict[str, float] = {
    "ohm": 1.0,
    "ohms": 1.0,
    "Ohm": 1.0,
    "Ohms": 1.0,
    "OHM": 1.0,
    "OHMS": 1.0,
    "Ω": 1.0,
    "Ω": 1.0,
    "mohm": 1e-3,
    "mohms": 1e-3,
    "mOhm": 1e-3,
    "mOhms": 1e-3,
    "mΩ": 1e-3,
    "mΩ": 1e-3,
    "kohm": 1e3,
    "kohms": 1e3,
    "kOhm": 1e3,
    "kOhms": 1e3,
    "KOhm": 1e3,
    "KOhms": 1e3,
    "KOHM": 1e3,
    "KOHMS": 1e3,
    "kΩ": 1e3,
    "kΩ": 1e3,
    "KΩ": 1e3,
    "KΩ": 1e3,
    "Mohm": 1e6,
    "Mohms": 1e6,
    "MOhm": 1e6,
    "MOhms": 1e6,
    "MOHM": 1e6,
    "MOHMS": 1e6,
    "MΩ": 1e6,
    "MΩ": 1e6,
    "gohm": 1e9,
    "gohms": 1e9,
    "gOhm": 1e9,
    "gOhms": 1e9,
    "GOhm": 1e9,
    "GOhms": 1e9,
    "GOHM": 1e9,
    "GOHMS": 1e9,
    "gΩ": 1e9,
    "gΩ": 1e9,
    "GΩ": 1e9,
    "GΩ": 1e9,
}

_CAPACITANCE_SCALE: dict[str, float] = {
    "f": 1.0,
    "mf": 1e-3,
    "uf": 1e-6,
    "μf": 1e-6,
    "µf": 1e-6,
    "nf": 1e-9,
    "pf": 1e-12,
    "ff": 1e-15,
    "af": 1e-18,
}

_INDUCTANCE_SCALE: dict[str, float] = {
    "h": 1.0,
    "mh": 1e-3,
    "uh": 1e-6,
    "μh": 1e-6,
    "µh": 1e-6,
    "nh": 1e-9,
    "ph": 1e-12,
    "fh": 1e-15,
}


def _split_value_unit(raw: str | float | int) -> tuple[float, str]:
    if isinstance(raw, bool):
        raise ValueError(f"Boolean value is not a valid physical quantity: {raw!r}")
    if isinstance(raw, (int, float)):
        val = float(raw)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite physical quantity is not allowed: {raw!r}")
        return val, ""
    if not isinstance(raw, str):
        raise ValueError(f"Unable to parse physical quantity: {raw!r}")
    match = _NUMBER_UNIT_RE.match(raw)
    if not match:
        raise ValueError(f"Unable to parse physical quantity: {raw!r}")
    val = float(match.group(1))
    if not math.isfinite(val):
        raise ValueError(f"Non-finite physical quantity is not allowed: {raw!r}")
    return val, match.group(2)


def parse_frequency_hz(raw: str | float | int) -> float:
    """Parse a frequency expression (e.g. '3.5 GHz', 1e9) into Hz."""
    val, unit = _split_value_unit(raw)
    if not unit:
        return val
    scale = _FREQ_SCALE.get(unit.lower())
    if scale is None:
        raise ValueError(f"Unsupported frequency unit {unit!r} in {raw!r}")
    return val * scale


def parse_length_m(raw: str | float | int) -> float:
    """Parse a length expression (e.g. '25 mm', '20 um', '10 mil') into meters."""
    val, unit = _split_value_unit(raw)
    if not unit:
        return val
    scale = _LENGTH_SCALE.get(unit.lower())
    if scale is None:
        raise ValueError(f"Unsupported length unit {unit!r} in {raw!r}")
    return val * scale


def parse_time_s(raw: str | float | int) -> float:
    """Parse a time / group-delay expression (e.g. '1.2 ns', '-0.3 ns') into seconds."""
    val, unit = _split_value_unit(raw)
    if not unit:
        return val
    scale = _TIME_SCALE.get(unit.lower())
    if scale is None:
        raise ValueError(f"Unsupported time unit {unit!r} in {raw!r}")
    return val * scale


def parse_impedance_ohm(raw: str | float | int) -> float:
    """Parse an impedance expression (e.g. '50 Ohm', '37 Ω', '1.5 mOhm', '2 MOhm') into Ohms."""
    val, unit = _split_value_unit(raw)
    if not unit:
        return val
    scale = _IMPEDANCE_SCALE.get(unit)
    if scale is None:
        raise ValueError(f"Unsupported impedance unit {unit!r} in {raw!r}")
    return val * scale


def parse_capacitance_f(raw: str | float | int) -> float:
    """Parse a capacitance expression (e.g. '10 pF', '1.2 uF') into Farads."""
    val, unit = _split_value_unit(raw)
    if not unit:
        return val
    scale = _CAPACITANCE_SCALE.get(unit.lower())
    if scale is None:
        raise ValueError(f"Unsupported capacitance unit {unit!r} in {raw!r}")
    return val * scale


def parse_inductance_h(raw: str | float | int) -> float:
    """Parse an inductance expression (e.g. '2.2 nH', '10 uH') into Henries."""
    val, unit = _split_value_unit(raw)
    if not unit:
        return val
    scale = _INDUCTANCE_SCALE.get(unit.lower())
    if scale is None:
        raise ValueError(f"Unsupported inductance unit {unit!r} in {raw!r}")
    return val * scale


def parse_db(raw: str | float | int) -> float:
    """Parse a relative dB quantity (e.g. '-15 dB', -1.8); rejects absolute units like 'dBm'."""
    val, unit = _split_value_unit(raw)
    if not unit or unit.lower() == "db":
        return val
    raise ValueError(f"Unsupported dB unit {unit!r} in {raw!r}")


def parse_power_dbm(raw: str | float | int) -> float:
    """Parse an absolute power level in dBm (e.g. '10 dBm', '-90 dBm', 30)."""
    val, unit = _split_value_unit(raw)
    if not unit or unit.lower() == "dbm":
        return val
    raise ValueError(f"Unsupported power unit {unit!r} in {raw!r} (expected dBm)")


def parse_gain_dbi(raw: str | float | int) -> float:
    """Parse an antenna gain in dBi (accepts bare number, 'dBi', or 'dB'; rejects 'dBm')."""
    val, unit = _split_value_unit(raw)
    if not unit or unit.lower() in ("dbi", "db"):
        return val
    raise ValueError(f"Unsupported gain unit {unit!r} in {raw!r} (expected dBi or dB)")


def parse_dbc_hz(raw: str | float | int) -> float:
    """Parse a phase-noise spectral density in dBc/Hz (e.g. '-120 dBc/Hz', -120)."""
    if isinstance(raw, str):
        cleaned = raw.strip()
        if cleaned.lower().endswith("dbc/hz"):
            num_part = cleaned[:-6].strip()
            val, unit = _split_value_unit(num_part)
            if not unit:
                return val
            raise ValueError(f"Unsupported phase-noise unit in {raw!r} (expected dBc/Hz)")
        if cleaned.lower().endswith("dbc"):
            num_part = cleaned[:-3].strip()
            val, unit = _split_value_unit(num_part)
            if not unit:
                return val
            raise ValueError(f"Unsupported phase-noise unit in {raw!r} (expected dBc/Hz)")
    val, unit = _split_value_unit(raw)
    if not unit or unit.lower() == "db":
        return val
    raise ValueError(f"Unsupported phase-noise unit {unit!r} in {raw!r} (expected dBc/Hz)")


def parse_percent_points(raw: str | float | int) -> float:
    """Parse a percentage-point field (e.g. ``target_evm_pct``): 5 and '5%' both return 5.0."""
    val, unit = _split_value_unit(raw)
    if not unit or unit == "%":
        return val
    raise ValueError(f"Unsupported percent unit {unit!r} in {raw!r}")


def parse_efficiency_ratio(raw: str | float | int) -> float:
    """Parse an efficiency into ratio [0, 1] consistently across PA rules.

    - Strings with ``%``: divided by 100 and strictly bounded to [0, 1].
    - Bare scalars in [0, 1]: returned as fraction.
    - Bare scalars in (2, 100]: treated as percentage and divided by 100.
    - Bare scalars < 0, in (1, 2] (ambiguous / super-unity), or > 100: raise ValueError.
    """
    val, unit = _split_value_unit(raw)
    if unit == "%":
        ratio = val / 100.0
        if not (0.0 <= ratio <= 1.0):
            raise ValueError(f"Efficiency {raw!r} out of physical range [0%, 100%].")
        return ratio
    if unit:
        raise ValueError(f"Unsupported efficiency unit {unit!r} in {raw!r}")
    if val < 0.0 or val > 100.0 or (1.0 < val <= 2.0):
        raise ValueError(
            f"Invalid efficiency {val:g}: expected fraction in [0, 1] or percentage in (2, 100]."
        )
    return val / 100.0 if val > 2.0 else val


def parse_dimensionless(raw: str | float | int) -> float:
    """Parse a dimensionless scalar or percentage (e.g. '0.85', '85%')."""
    val, unit = _split_value_unit(raw)
    if not unit:
        return val
    if unit == "%":
        return val / 100.0
    raise ValueError(f"Unsupported dimensionless unit {unit!r} in {raw!r}")


def parse_angle_deg(raw: str | float | int) -> float:
    """Parse an angle expression (e.g. '90 deg', '45°', '1.5708 rad') into degrees."""
    val, unit = _split_value_unit(raw)
    if not unit or unit.lower() == "deg" or unit == "°":
        return val
    if unit.lower() == "rad":
        return math.degrees(val)
    raise ValueError(f"Unsupported angle unit {unit!r} in {raw!r}")


def parse_band_hz(band: tuple[str | float | int, str | float | int]) -> tuple[float, float]:
    """Parse a (f_low, f_high) frequency band and enforce 0 <= f_low < f_high."""
    f_low = parse_frequency_hz(band[0])
    f_high = parse_frequency_hz(band[1])
    if f_low < 0.0:
        raise ValueError(f"Band lower frequency must be >= 0 Hz, got {f_low!r} from {band[0]!r}")
    if f_low >= f_high:
        raise ValueError(
            f"Band lower frequency ({f_low} Hz) must be strictly less than upper ({f_high} Hz)"
        )
    return f_low, f_high


def parse_db_or_scalar(raw: str | float | int) -> tuple[float, str]:
    """Parse a limit string such as '-15.0 dB', '1.05', or '0.8 ns' into (value, unit)."""
    return _split_value_unit(raw)


def db_to_linear_mag(db: float) -> float:
    """Convert amplitude/voltage decibels (20*log10) to linear magnitude."""
    if isinstance(db, bool) or not math.isfinite(db):
        raise ValueError(f"dB value must be a finite number, got {db!r}")
    return float(10.0 ** (db / 20.0))


def linear_mag_to_db(mag: float) -> float:
    """Convert positive linear amplitude/voltage magnitude to decibels (20*log10)."""
    if isinstance(mag, bool) or not math.isfinite(mag) or mag <= 0.0:
        raise ValueError(f"Linear magnitude must be finite and > 0, got {mag!r}")
    return float(20.0 * math.log10(mag))


def db_to_linear_power(db: float) -> float:
    """Convert power decibels (10*log10) to linear power ratio."""
    if isinstance(db, bool) or not math.isfinite(db):
        raise ValueError(f"dB value must be a finite number, got {db!r}")
    return float(10.0 ** (db / 10.0))


def linear_power_to_db(ratio: float) -> float:
    """Convert positive linear power ratio to decibels (10*log10)."""
    if isinstance(ratio, bool) or not math.isfinite(ratio) or ratio <= 0.0:
        raise ValueError(f"Linear power ratio must be finite and > 0, got {ratio!r}")
    return float(10.0 * math.log10(ratio))


def parse_bool(raw: Any, *, default: bool | None = None) -> bool:
    """Parse strict boolean flags (bool, 0/1, or true/false/yes/no/on/off strings)."""
    if raw is None:
        if default is not None:
            return default
        raise ValueError("Boolean value cannot be None.")
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, int):
        if raw in (0, 1):
            return bool(raw)
        raise ValueError(f"Invalid boolean integer: {raw!r} (expected 0 or 1).")
    if isinstance(raw, str):
        norm = raw.strip().lower()
        if norm in ("true", "1", "yes", "on"):
            return True
        if norm in ("false", "0", "no", "off"):
            return False
        raise ValueError(
            f"Invalid boolean string {raw!r}; expected true/false, yes/no, on/off, or 1/0."
        )
    raise ValueError(f"Invalid boolean value of type {type(raw).__name__}: {raw!r}")
