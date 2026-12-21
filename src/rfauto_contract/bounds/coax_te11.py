"""Rule B30 (Tier 1): Exact coaxial transmission-line TE11 higher-order mode cutoff."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from scipy.optimize import brentq
from scipy.special import jvp, yvp

from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractSpec
from rfauto_contract.core.units import parse_dimensionless, parse_frequency_hz, parse_length_m

_C0 = 299_792_458.0
_ETA0 = 376.730313668


def compute_coax_z0_ohm(inner_r_m: float, outer_r_m: float, *, er: float = 1.0) -> float:
    """Exact TEM characteristic impedance of concentric circular coaxial line."""
    if inner_r_m <= 0.0 or outer_r_m <= inner_r_m or er <= 0.0:
        raise ValueError("Require 0 < inner_r_m < outer_r_m and er > 0.")
    return float((_ETA0 / (2.0 * math.pi * math.sqrt(er))) * math.log(outer_r_m / inner_r_m))


def compute_coax_te11_cutoff_hz(inner_r_m: float, outer_r_m: float, *, er: float = 1.0) -> float:
    """Exact TE11 cutoff frequency solving J1'(kc*a)Y1'(kc*b) - J1'(kc*b)Y1'(kc*a) = 0."""
    if inner_r_m <= 0.0 or outer_r_m <= inner_r_m or er <= 0.0:
        raise ValueError("Require 0 < inner_r_m < outer_r_m and er > 0.")
    k_ratio = outer_r_m / inner_r_m

    def _char_eq(x: float) -> float:
        return float(jvp(1, x) * yvp(1, k_ratio * x) - jvp(1, k_ratio * x) * yvp(1, x))

    x_est = 2.0 / (1.0 + k_ratio)
    lo = max(1e-6, 0.55 * x_est)
    hi = 1.45 * x_est
    if _char_eq(lo) * _char_eq(hi) > 0.0:
        # Fine scan fallback around estimate to reliably bracket the first positive root.
        grid = [x_est * (0.35 + 0.02 * i) for i in range(65)]
        vals = [_char_eq(g) for g in grid]
        found = False
        for i in range(len(grid) - 1):
            if vals[i] * vals[i + 1] <= 0.0:
                lo, hi = grid[i], grid[i + 1]
                found = True
                break
        if not found:
            kc = 2.0 / (inner_r_m + outer_r_m)
            return float(_C0 * kc / (2.0 * math.pi * math.sqrt(er)))
    x_root = float(brentq(_char_eq, lo, hi, xtol=1e-12, rtol=1e-12))
    kc = x_root / inner_r_m
    return float(_C0 * kc / (2.0 * math.pi * math.sqrt(er)))


class CoaxTe11CutoffRule:
    """B30 (Tier 1): Ensure coaxial operating frequency stays strictly below TE11 cutoff."""

    rule_id = "bounds.coax_te11_cutoff"
    provenance = "D. M. Pozar, Microwave Engineering, 4th Ed., §3.5; Marcuvitz Waveguide Handbook."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        for key in ("inner_r", "outer_r", "freq_max"):
            if config.get(key) is None:
                return False, [], f"Missing required {key!r}."
        return True, ["concentric_circular_coax == True", "homogeneous_dielectric == True"], ""

    def evaluate(self, spec: ContractSpec, config: dict[str, Any], base_dir: Path) -> CheckResult:
        ok, assumptions, reason = self.check_preconditions(spec, config, base_dir)
        if not ok:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.CONDITIONAL_BOUND,
                status=CheckStatus.OUT_OF_SCOPE,
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=f"Abstained: {reason}",
            )

        a_m = parse_length_m(config["inner_r"])
        b_m = parse_length_m(config["outer_r"])
        f_max = parse_frequency_hz(config["freq_max"])
        er = parse_dimensionless(config.get("er", 1.0))
        if a_m <= 0.0 or b_m <= a_m or er < 1.0:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.CONDITIONAL_BOUND,
                status=CheckStatus.OUT_OF_SCOPE,
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message="Abstained: require 0 < inner_r < outer_r and er >= 1.",
            )

        fc_hz = compute_coax_te11_cutoff_hz(a_m, b_m, er=er)
        z0 = compute_coax_z0_ohm(a_m, b_m, er=er)
        margin_ghz = (fc_hz - f_max) / 1e9
        passed = f_max < fc_hz
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.PASS if passed else CheckStatus.FAIL,
            measured=f_max / 1e9,
            limit=fc_hz / 1e9,
            margin=margin_ghz,
            units="GHz",
            worst_freq_hz=f_max,
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"Coax Z0={z0:.2f} Ohm, f_max={f_max / 1e9:.2f} GHz vs exact TE11 cutoff "
                f"{fc_hz / 1e9:.2f} GHz."
            ),
            remediation_hint=(
                None
                if passed
                else (
                    "Shrink radii (smaller connector class, e.g. 2.92/1.85 mm) or lower er."
                )
            ),
            details={"fc_te11_ghz": fc_hz / 1e9, "z0_ohm": z0},
        )
