"""Shared physical constants and input guards for analytical RF-Bounds domain packs."""

from __future__ import annotations

import math
from typing import Any

_C0 = 299_792_458.0
_MU0 = 4.0e-7 * math.pi
_ETA0 = 376.730313668
_K_BOLTZMANN = 1.380649e-23


def _parse_finite_float(
    raw: Any,
    name: str,
    *,
    positive: bool = False,
    non_negative: bool = False,
) -> float:
    """Parse a finite real number (rejecting bool, NaN, Inf) with optional sign constraint."""
    if isinstance(raw, bool):
        raise ValueError(f"{name} must be a finite number, got bool {raw!r}.")
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {name}: {raw!r}") from exc
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {raw!r}.")
    if positive and val <= 0.0:
        raise ValueError(f"{name} must be > 0, got {val:g}.")
    if non_negative and val < 0.0:
        raise ValueError(f"{name} must be >= 0, got {val:g}.")
    return val
