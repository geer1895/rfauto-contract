"""Rule B27 (Tier 1/2): Coaxial & rectangular waveguide RF dielectric breakdown power ceiling."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractSpec
from rfauto_contract.core.units import parse_dimensionless, parse_frequency_hz, parse_length_m

_C0 = 299_792_458.0
_ETA0 = 376.730313668


def compute_coax_max_power_w(
    inner_r_m: float,
    outer_r_m: float,
    e_max_v_per_m: float,
    *,
    er: float = 1.0,
) -> float:
    """Peak RF power handling (W) limited by electric field at coax inner conductor."""
    if inner_r_m <= 0.0 or outer_r_m <= inner_r_m:
        raise ValueError("Require 0 < inner_r_m < outer_r_m.")
    eta = _ETA0 / math.sqrt(er)
    num = math.pi * (e_max_v_per_m**2) * (inner_r_m**2) * math.log(outer_r_m / inner_r_m)
    return float(num / eta)


def compute_rect_wg_te10_max_power_w(
    a_m: float,
    b_m: float,
    freq_hz: float,
    e_max_v_per_m: float,
    *,
    er: float = 1.0,
) -> float:
    """Peak RF power handling (W) for rectangular waveguide TE_10 mode."""
    fc = _C0 / (2.0 * a_m * math.sqrt(er))
    if freq_hz <= fc:
        return 0.0
    z_te = (_ETA0 / math.sqrt(er)) / math.sqrt(1.0 - (fc / freq_hz) ** 2)
    return float((a_m * b_m * (e_max_v_per_m**2)) / (4.0 * z_te))


class PowerHandlingBreakdownRule:
    """B27: Enforce coax & waveguide peak RF power dielectric breakdown ceiling."""

    rule_id = "bounds.power_handling_breakdown"
    provenance = "D. M. Pozar, Microwave Engineering, 4th Ed., §3.3 & §3.5."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        geom = str(config.get("geometry", "coax")).lower()
        if geom not in ("coax", "waveguide"):
            return (
                False,
                [],
                f"Unsupported geometry {geom!r} (expected 'coax' or 'waveguide').",
            )
        if config.get("target_power_w") is None or config.get("e_max_v_per_m") is None:
            return False, [], "Missing 'target_power_w' or 'e_max_v_per_m'."
        if geom == "coax" and (config.get("inner_r") is None or config.get("outer_r") is None):
            return False, [], "Coax requires 'inner_r' and 'outer_r'."
        if geom == "waveguide" and not all(config.get(k) for k in ("a", "b", "freq")):
            return False, [], "Waveguide requires 'a', 'b', and 'freq'."
        return True, [f"geometry == {geom}"], ""

    def evaluate(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> CheckResult:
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

        geom = str(config.get("geometry", "coax")).lower()
        e_max = float(config["e_max_v_per_m"])
        er = parse_dimensionless(config.get("er", 1.0))
        if geom == "coax":
            p_max = compute_coax_max_power_w(
                parse_length_m(config["inner_r"]),
                parse_length_m(config["outer_r"]),
                e_max,
                er=er,
            )
        else:
            p_max = compute_rect_wg_te10_max_power_w(
                parse_length_m(config["a"]),
                parse_length_m(config["b"]),
                parse_frequency_hz(config["freq"]),
                e_max,
                er=er,
            )
        p_tgt = float(config["target_power_w"])
        margin = p_max - p_tgt
        passed = margin >= 0.0
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.PASS if passed else CheckStatus.FAIL,
            measured=p_tgt,
            limit=p_max,
            margin=margin,
            units="W",
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=f"{geom.title()} breakdown ceiling={p_max:.1f} W vs target {p_tgt:.1f} W.",
            remediation_hint=(
                None
                if passed
                else (
                    "Increase cross-section dimensions, pressurize gas, "
                    "or use higher E_max filler."
                )
            ),
        )
