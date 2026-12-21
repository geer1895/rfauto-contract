"""Rule B34 (Tier 1): Balanis Fraunhofer far-field & reactive near-field boundary distance."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractSpec
from rfauto_contract.core.units import parse_frequency_hz, parse_length_m

_C0 = 299_792_458.0


def compute_field_boundaries_m(freq_hz: float, aperture_d_m: float) -> tuple[float, float]:
    """Return (r_reactive_near_m, r_fraunhofer_far_m) per Balanis §2.2.4."""
    if freq_hz <= 0.0 or aperture_d_m <= 0.0:
        raise ValueError("freq_hz and aperture_d_m must be strictly positive.")
    lam = _C0 / freq_hz
    r_react = 0.62 * math.sqrt((aperture_d_m**3) / lam)
    r_ff = max(2.0 * (aperture_d_m**2) / lam, 2.0 * aperture_d_m, 2.0 * lam)
    return float(r_react), float(r_ff)


def compute_spherical_phase_error_deg(
    freq_hz: float, aperture_d_m: float, distance_m: float
) -> float:
    """Exact center-to-edge spherical wave phase taper (degrees)."""
    lam = _C0 / freq_hz
    path_diff = math.hypot(distance_m, 0.5 * aperture_d_m) - distance_m
    return float(360.0 * path_diff / lam)


class AntennaFarFieldDistanceRule:
    """B34 (Tier 1): Guard antenna gain/pattern measurements against near-field errors."""

    rule_id = "bounds.antenna_far_field_distance"
    provenance = "C. A. Balanis, Antenna Theory, 4th Ed., §2.2.4 (Fraunhofer 2D^2/λ criterion)."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        for key in ("freq", "aperture_d", "chamber_distance"):
            if config.get(key) is None:
                return False, [], f"Missing required {key!r}."
        return True, ["far_field_measurement_claimed == True"], ""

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

        freq_hz = parse_frequency_hz(config["freq"])
        d_m = parse_length_m(config["aperture_d"])
        r_m = parse_length_m(config["chamber_distance"])
        r_react, r_ff = compute_field_boundaries_m(freq_hz, d_m)
        phase_err = compute_spherical_phase_error_deg(freq_hz, d_m, r_m)
        margin = r_m - r_ff
        passed = margin >= 0.0
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.PASS if passed else CheckStatus.FAIL,
            measured=r_m,
            limit=r_ff,
            margin=margin,
            units="m",
            worst_freq_hz=freq_hz,
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"Chamber R={r_m:.3f} m vs Fraunhofer R_FF={r_ff:.3f} m "
                f"(phase error={phase_err:.1f} deg, reactive<{r_react:.3f} m)."
            ),
            remediation_hint=(
                None
                if passed
                else (
                    "Increase range to >= 2D^2/λ or use CATR/near-field-to-far-field transform."
                )
            ),
            details={
                "r_fraunhofer_m": r_ff,
                "r_reactive_m": r_react,
                "spherical_phase_error_deg": phase_err,
            },
        )
