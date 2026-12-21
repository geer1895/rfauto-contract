"""Rule B9 (Tier 2): Rozanov (2000) metal-backed absorber thickness-bandwidth causal limit."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractSpec
from rfauto_contract.core.units import parse_db, parse_frequency_hz, parse_length_m

_C0 = 299_792_458.0


def compute_rozanov_min_thickness_m(
    f_low_hz: float,
    f_high_hz: float,
    target_reflection_db: float,
    *,
    mu_static: float = 1.0,
) -> float:
    """Compute minimum total thickness d (m) for a metal-backed absorber over [f_low, f_high]."""
    if f_low_hz <= 0.0 or f_high_hz <= f_low_hz:
        raise ValueError("Require 0 < f_low < f_high.")
    if mu_static <= 0.0:
        raise ValueError("mu_static must be > 0.")
    lam_max = _C0 / f_low_hz
    lam_min = _C0 / f_high_hz
    ln_r = abs(target_reflection_db) * math.log(10.0) / 20.0
    return float((lam_max - lam_min) * ln_r / (2.0 * (math.pi**2) * mu_static))


class RozanovAbsorberRule:
    """B9: Rozanov (IEEE TAP 2000) causal thickness-bandwidth limit for metal-backed absorbers."""

    rule_id = "bounds.rozanov_absorber"
    provenance = (
        "K. N. Rozanov, IEEE Trans. Antennas Propag., Aug. 2000, vol. 48, no. 8, pp. 1230-1234."
    )

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = base_dir
        assumptions: list[str] = []
        if not spec.device.passive:
            return False, assumptions, "device.passive is False."
        assumptions.append("device.passive == True")
        if config.get("metal_backed") is not True:
            return False, assumptions, "metal_backed must be explicitly True."
        assumptions.append("metal_backed == True")
        if config.get("normal_incidence") is not True:
            return False, assumptions, "normal_incidence must be explicitly True."
        assumptions.append("normal_incidence == True")
        if config.get("mu_static") is None:
            return False, assumptions, "Missing explicit static permeability 'mu_static'."
        for req in ("f_low", "f_high", "thickness", "target_reflection_db"):
            if config.get(req) is None:
                return False, assumptions, f"Missing required parameter {req!r}."
        return True, assumptions, ""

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

        f_low = parse_frequency_hz(config["f_low"])
        f_high = parse_frequency_hz(config["f_high"])
        d_actual_m = parse_length_m(config["thickness"])
        r_db = parse_db(config["target_reflection_db"])
        mu_static = float(config["mu_static"])
        assumptions.append(f"mu_static = {mu_static:g}")

        d_min_m = compute_rozanov_min_thickness_m(f_low, f_high, r_db, mu_static=mu_static)
        margin_mm = (d_actual_m - d_min_m) * 1e3
        passed = margin_mm >= 0.0

        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.PASS if passed else CheckStatus.FAIL,
            measured=d_actual_m * 1e3,
            limit=d_min_m * 1e3,
            margin=margin_mm,
            units="mm",
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"Rozanov minimum thickness is {d_min_m*1e3:.2f} mm for {r_db:.1f} dB absorption "
                f"across [{f_low/1e9:.3g}, {f_high/1e9:.3g}] GHz (mu_s={mu_static:g}); "
                f"declared thickness is {d_actual_m*1e3:.2f} mm."
            ),
            remediation_hint=(
                None
                if passed
                else (
                    f"Absorber is {-margin_mm:.2f} mm too thin for the Rozanov causal bound. "
                    "Increase thickness, add magnetic permeability, reduce bandwidth, or relax "
                    "reflection target."
                )
            ),
        )
