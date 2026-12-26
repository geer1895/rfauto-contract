"""Rule B10 (Tier 2): Planar aperture gain bound & phased-array grating-lobe spacing limit."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractSpec
from rfauto_contract.core.units import (
    parse_angle_deg,
    parse_dimensionless,
    parse_frequency_hz,
    parse_gain_dbi,
    parse_length_m,
)

_C0 = 299_792_458.0


def compute_max_aperture_gain_dbi(
    area_m2: float,
    freq_hz: float,
    *,
    efficiency: float = 1.0,
    scan_angle_deg: float = 0.0,
) -> float:
    """Upper bound on realized planar-aperture gain (dBi) at scan angle theta."""
    lam = _C0 / freq_hz
    cos_t = max(math.cos(math.radians(abs(scan_angle_deg))), 1e-6)
    g_lin = efficiency * (4.0 * math.pi * area_m2 * cos_t) / (lam * lam)
    return float(10.0 * math.log10(max(g_lin, 1e-15)))


def compute_max_grating_free_spacing_m(
    f_max_hz: float,
    max_scan_deg: float,
    *,
    lattice: str = "rectangular",
) -> float:
    """Maximum element spacing d (m) avoiding grating lobes at highest operating frequency."""
    lam_min = _C0 / f_max_hz
    sin_t = math.sin(math.radians(abs(max_scan_deg)))
    factor = 2.0 / math.sqrt(3.0) if lattice == "triangular" else 1.0
    return float(factor * lam_min / (1.0 + sin_t))


class ApertureArrayRule:
    """B10: Non-superdirective planar aperture gain and highest-frequency grating-lobe bound."""

    rule_id = "bounds.aperture_array"
    provenance = (
        "R. F. Harrington, 1958; Phased-Array Grating-Lobe Condition at f_max (lambda_min)."
    )

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        assumptions: list[str] = []
        if config.get("superdirective_exempt") is True:
            return False, assumptions, "superdirective_exempt=True bypasses aperture gain bound."
        assumptions.append("superdirective_exempt == False")

        has_aperture = (
            config.get("aperture_area_m2") is not None
            and config.get("target_gain_dbi") is not None
            and config.get("freq") is not None
        )
        has_array = (
            config.get("element_spacing") is not None
            and config.get("f_max") is not None
            and config.get("max_scan_deg") is not None
        )
        if not has_aperture and not has_array:
            return (
                False,
                assumptions,
                "Provide aperture params (aperture_area_m2, freq, target_gain_dbi) "
                "and/or array params (element_spacing, f_max, max_scan_deg).",
            )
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

        details: dict[str, Any] = {}
        failures: list[str] = []
        primary_margin: float | None = None
        measured: float | None = None
        limit: float | None = None
        units = ""

        if (
            config.get("aperture_area_m2") is not None
            and config.get("target_gain_dbi") is not None
            and config.get("freq") is not None
        ):
            area = float(config["aperture_area_m2"])
            freq = parse_frequency_hz(config["freq"])
            eff = (
                parse_dimensionless(config["radiation_efficiency"])
                if config.get("radiation_efficiency") is not None
                else 1.0
            )
            if eff > 1.0:
                return CheckResult(
                    rule_id=self.rule_id,
                    category="bound",
                    tier=VerdictTier.HARD_VIOLATION,
                    status=CheckStatus.FAIL,
                    measured=eff,
                    limit=1.0,
                    margin=1.0 - eff,
                    units="ratio",
                    assumptions_checked=assumptions,
                    provenance=self.provenance,
                    message=(
                        f"HARD_VIOLATION: radiation_efficiency={eff:g} > 1.0 violates "
                        "passive energy conservation."
                    ),
                )
            if eff <= 0.0 or area <= 0.0 or freq <= 0.0:
                return CheckResult(
                    rule_id=self.rule_id,
                    category="bound",
                    tier=VerdictTier.CONDITIONAL_BOUND,
                    status=CheckStatus.OUT_OF_SCOPE,
                    assumptions_checked=assumptions,
                    provenance=self.provenance,
                    message=(
                        "Abstained: require aperture_area_m2 > 0, freq > 0, and "
                        "0 < radiation_efficiency <= 1.0."
                    ),
                )
            scan = parse_angle_deg(config.get("scan_angle_deg", 0.0))
            target_dbi = parse_gain_dbi(config["target_gain_dbi"])
            g_max_dbi = compute_max_aperture_gain_dbi(
                area, freq, efficiency=eff, scan_angle_deg=scan
            )
            m_db = g_max_dbi - target_dbi
            details["aperture_max_gain_dbi"] = g_max_dbi
            details["aperture_margin_db"] = m_db
            measured, limit, primary_margin, units = target_dbi, g_max_dbi, m_db, "dBi"
            if m_db < 0.0:
                failures.append(
                    f"target gain {target_dbi:.2f} dBi > aperture ceiling {g_max_dbi:.2f} dBi"
                )

        if (
            config.get("element_spacing") is not None
            and config.get("f_max") is not None
            and config.get("max_scan_deg") is not None
        ):
            d_m = parse_length_m(config["element_spacing"])
            f_max = parse_frequency_hz(config["f_max"])
            scan_max = parse_angle_deg(config["max_scan_deg"])
            lattice = str(config.get("lattice_type", "rectangular")).lower()
            d_max_m = compute_max_grating_free_spacing_m(f_max, scan_max, lattice=lattice)
            m_mm = (d_max_m - d_m) * 1e3
            details["max_spacing_mm"] = d_max_m * 1e3
            details["spacing_margin_mm"] = m_mm
            if primary_margin is None or m_mm < 0.0:
                measured, limit, primary_margin, units = d_m * 1e3, d_max_m * 1e3, m_mm, "mm"
            if m_mm < 0.0:
                failures.append(
                    f"spacing {d_m*1e3:.2f} mm > grating-free max {d_max_m*1e3:.2f} mm "
                    f"at f_max={f_max/1e9:.3g} GHz"
                )

        passed = not failures
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.PASS if passed else CheckStatus.FAIL,
            measured=measured,
            limit=limit,
            margin=primary_margin,
            units=units,
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                "Aperture/array physical bounds satisfied."
                if passed
                else f"Aperture/array bound violated: {'; '.join(failures)}."
            ),
            remediation_hint=(
                None
                if passed
                else "Enlarge physical aperture, tighten element spacing for f_max, or narrow scan."
            ),
            details=details,
        )
