"""Antenna aperture, electrically small Q, far-field, and absorber bounds (4 rules)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from rfauto_contract.bounds.packs._common import _C0, _parse_finite_float
from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractSpec
from rfauto_contract.core.protocols import BoundRule
from rfauto_contract.core.units import (
    db_to_linear_mag,
    parse_angle_deg,
    parse_bool,
    parse_db,
    parse_dimensionless,
    parse_frequency_hz,
    parse_gain_dbi,
    parse_length_m,
)

# --- aperture_array ---

def compute_max_aperture_gain_dbi(
    area_m2: float,
    freq_hz: float,
    *,
    efficiency: float = 1.0,
    scan_angle_deg: float = 0.0,
) -> float:
    """Upper bound on realized planar-aperture gain (dBi) at scan angle theta."""
    if not (math.isfinite(area_m2) and area_m2 > 0.0):
        raise ValueError(f"area_m2 must be finite > 0, got {area_m2!r}.")
    if not (math.isfinite(freq_hz) and freq_hz > 0.0):
        raise ValueError(f"freq_hz must be finite > 0, got {freq_hz!r}.")
    if not (math.isfinite(efficiency) and 0.0 < efficiency <= 1.0):
        raise ValueError(f"efficiency must be in (0, 1], got {efficiency!r}.")
    if not (math.isfinite(scan_angle_deg) and 0.0 <= abs(scan_angle_deg) <= 90.0):
        raise ValueError(f"scan_angle_deg must be in [-90, 90], got {scan_angle_deg!r}.")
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
    if not (math.isfinite(f_max_hz) and f_max_hz > 0.0):
        raise ValueError(f"f_max_hz must be finite > 0, got {f_max_hz!r}.")
    if not (math.isfinite(max_scan_deg) and 0.0 <= max_scan_deg <= 90.0):
        raise ValueError(f"max_scan_deg must be in [0, 90], got {max_scan_deg!r}.")
    lat = lattice.strip().lower()
    if lat not in ("rectangular", "triangular"):
        raise ValueError(
            f"Unsupported lattice {lattice!r}; expected 'rectangular' or 'triangular'."
        )
    lam_min = _C0 / f_max_hz
    sin_t = math.sin(math.radians(max_scan_deg))
    factor = 2.0 / math.sqrt(3.0) if lat == "triangular" else 1.0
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
            try:
                area = _parse_finite_float(config["aperture_area_m2"], "aperture_area_m2")
                freq = parse_frequency_hz(config["freq"])
                eff = (
                    parse_dimensionless(config["radiation_efficiency"])
                    if config.get("radiation_efficiency") is not None
                    else 1.0
                )
            except ValueError as exc:
                return CheckResult(
                    rule_id=self.rule_id,
                    category="bound",
                    tier=VerdictTier.CONDITIONAL_BOUND,
                    status=CheckStatus.OUT_OF_SCOPE,
                    assumptions_checked=assumptions,
                    provenance=self.provenance,
                    message=f"Abstained: {exc}",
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
            try:
                d_m = parse_length_m(config["element_spacing"])
                f_max = parse_frequency_hz(config["f_max"])
                scan_max = parse_angle_deg(config["max_scan_deg"])
                lattice = str(config.get("lattice_type", "rectangular")).strip().lower()
                if not (math.isfinite(d_m) and d_m > 0.0):
                    raise ValueError(f"element_spacing must be > 0, got {d_m!r}.")
                d_max_m = compute_max_grating_free_spacing_m(f_max, scan_max, lattice=lattice)
            except ValueError as exc:
                return CheckResult(
                    rule_id=self.rule_id,
                    category="bound",
                    tier=VerdictTier.CONDITIONAL_BOUND,
                    status=CheckStatus.ERROR,
                    assumptions_checked=assumptions,
                    provenance=self.provenance,
                    message=f"Invalid array parameters: {exc}",
                )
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


# --- chu_harrington ---

SPEED_OF_LIGHT_M_S = 299_792_458.0


_VALID_GROUND_MODES = frozenset(
    {"full_chassis_included", "infinite_pec_image", "free_space_isolated"}
)


def compute_chu_q(ka: float, *, dual_mode: bool = False) -> float:
    """Exact McLean closed-form Chu radiation Q lower bound for sphere size ka."""
    if ka <= 0.0 or not math.isfinite(ka):
        raise ValueError(f"ka must be finite and > 0, got {ka!r}")
    inv_ka = 1.0 / ka
    c_pol = 0.5 if dual_mode else 1.0
    return c_pol * inv_ka**3 + inv_ka


def compute_exact_rlc_fbw(q_loaded: float, *, max_gamma: float) -> float:
    """Exact series-RLC arithmetic fractional bandwidth for unmatched single resonance.

    Eliminates the +1.55% (Q=2) to +22.47% (Q=0.5) low-Q overestimate of the Yaghjian-Best
    approximation: delta = (V - 1) / (Q * sqrt(V)) = 2|Gamma| / (Q * sqrt(1 - |Gamma|^2)),
    FBW_arith = delta / sqrt(1 + delta^2 / 4).
    """
    if q_loaded <= 0.0 or not math.isfinite(q_loaded):
        raise ValueError(f"q_loaded must be > 0, got {q_loaded!r}")
    if not (0.0 < max_gamma < 1.0):
        raise ValueError(f"max_gamma must be in (0, 1), got {max_gamma!r}")
    delta = (2.0 * max_gamma) / (q_loaded * math.sqrt(1.0 - max_gamma**2))
    return float(delta / math.sqrt(1.0 + 0.25 * delta * delta))


def compute_max_fbw(
    q_chu: float,
    *,
    efficiency: float,
    max_gamma: float,
    matching_stages: str = "none",
) -> float:
    """Compute FBW upper bound for either unmatched single resonance or Bode-Fano matching."""
    q_loaded = efficiency * q_chu
    if q_loaded <= 0.0 or not math.isfinite(q_loaded):
        raise ValueError(f"q_loaded must be > 0, got {q_loaded!r}")
    if not (0.0 < efficiency <= 1.0):
        raise ValueError(f"efficiency must be in (0, 1], got {efficiency!r}")
    if not (0.0 < max_gamma < 1.0):
        raise ValueError(f"max_gamma must be in (0, 1), got {max_gamma!r}")
    if matching_stages == "multi_stage":
        # External lossless multi-stage matching widens bandwidth by ~4x (at VSWR=2) vs unmatched.
        return float(math.pi / (q_loaded * math.log(1.0 / max_gamma)))
    return compute_exact_rlc_fbw(q_loaded, max_gamma=max_gamma)


class ChuHarringtonRule:
    """B4: Chu-Harrington / McLean Q bound with polarization, ground, efficiency & matching."""

    rule_id = "bounds.chu_harrington"
    provenance = (
        "L. J. Chu, J. Appl. Phys., 1948; "
        "J. S. McLean, IEEE TAP, 1996; "
        "A. D. Yaghjian & S. R. Best, IEEE TAP, 2005."
    )

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = base_dir
        assumptions: list[str] = []

        if not spec.device.passive:
            return False, assumptions, "device.passive is False."
        assumptions.append("device.passive == True")

        if config.get("non_foster") is True:
            return False, assumptions, "non_foster=True bypasses passive Chu Q limits."
        assumptions.append("non_foster == False")

        # Mandatory ground-plane envelope guard (accepts either legacy bool or explicit enum).
        gp_mode = config.get("ground_plane_mode")
        gp_bool = config.get("ground_plane_included_in_radius")
        if gp_mode is not None:
            if str(gp_mode) not in _VALID_GROUND_MODES:
                return (
                    False,
                    assumptions,
                    f"Invalid ground_plane_mode={gp_mode!r}; expected one of "
                    f"{sorted(_VALID_GROUND_MODES)}.",
                )
            assumptions.append(f"ground_plane_mode == {gp_mode}")
        elif gp_bool is True:
            assumptions.append("ground_plane_included_in_radius == True")
        else:
            return (
                False,
                assumptions,
                "ground_plane_included_in_radius or ground_plane_mode must be explicitly declared. "
                "PCB ground planes enlarge the effective radiating sphere.",
            )

        raw_eff = config.get("min_radiation_efficiency", config.get("radiation_efficiency_min"))
        if raw_eff is None:
            return False, assumptions, "Missing mandatory min_radiation_efficiency in (0, 1]."
        try:
            eff = parse_dimensionless(raw_eff)
        except ValueError as exc:
            return False, assumptions, f"Invalid min_radiation_efficiency: {exc}"
        if not (0.0 < eff <= 1.0):
            return False, assumptions, f"min_radiation_efficiency must be in (0, 1], got {eff}."
        assumptions.append(f"min_radiation_efficiency = {eff:.3g}")

        raw_f0 = config.get("f0", config.get("center_freq"))
        raw_radius = config.get("enclosing_sphere_radius", config.get("radius"))
        if raw_f0 is None or raw_radius is None:
            return False, assumptions, "Missing 'f0' or 'enclosing_sphere_radius'."
        try:
            f0 = parse_frequency_hz(raw_f0)
            radius_m = parse_length_m(raw_radius)
        except ValueError as exc:
            return False, assumptions, f"Invalid frequency or radius: {exc}"
        if f0 <= 0.0 or radius_m <= 0.0:
            return False, assumptions, "f0 and enclosing_sphere_radius must be positive."

        ka = (2.0 * math.pi * f0 / SPEED_OF_LIGHT_M_S) * radius_m
        if ka > 1.0:
            return (
                False,
                assumptions,
                f"Electrical size ka={ka:.3f} > 1.0 exceeds the single-mode small-antenna regime.",
            )
        assumptions.append(f"ka = {ka:.4f} <= 1.0")

        if config.get("target_s11_db") is None:
            return False, assumptions, "Missing target_s11_db."
        if config.get("target_fbw") is None and config.get("target_bandwidth") is None:
            return False, assumptions, "Missing target_fbw or target_bandwidth."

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

        raw_f0 = config.get("f0", config.get("center_freq"))
        raw_radius = config.get("enclosing_sphere_radius", config.get("radius"))
        assert raw_f0 is not None and raw_radius is not None
        f0 = parse_frequency_hz(raw_f0)
        radius_m = parse_length_m(raw_radius)
        raw_eff = config.get("min_radiation_efficiency", config.get("radiation_efficiency_min"))
        assert raw_eff is not None
        eff = parse_dimensionless(raw_eff)

        # Conservative default: unless single_mode_linear_pol is explicitly True, allow dual-mode
        # (unless legacy dual_mode=False is explicitly passed).
        if "dual_mode" in config:
            dual_mode = parse_bool(config["dual_mode"])
        elif "single_mode_linear_pol" in config:
            dual_mode = not parse_bool(config["single_mode_linear_pol"])
        else:
            dual_mode = True

        # Safe default: assume external matching may be used unless matching_stages == "none".
        matching_stages = str(config.get("matching_stages", "multi_stage")).strip().lower()
        if matching_stages not in ("none", "multi_stage"):
            matching_stages = "multi_stage"

        target_s11_db = parse_db(config["target_s11_db"])
        max_gamma = db_to_linear_mag(target_s11_db)
        if max_gamma >= 1.0:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.CONDITIONAL_BOUND,
                status=CheckStatus.OUT_OF_SCOPE,
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=f"Abstained: target_s11_db={target_s11_db} yields |Gamma| >= 1.",
            )

        if config.get("target_fbw") is not None:
            target_fbw = parse_dimensionless(config["target_fbw"])
        else:
            target_fbw = parse_frequency_hz(config["target_bandwidth"]) / f0
        if target_fbw <= 0.0:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.CONDITIONAL_BOUND,
                status=CheckStatus.OUT_OF_SCOPE,
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=f"Abstained: target fractional bandwidth must be > 0, got {target_fbw:g}.",
            )

        ka = (2.0 * math.pi * f0 / SPEED_OF_LIGHT_M_S) * radius_m
        q_chu = compute_chu_q(ka, dual_mode=dual_mode)
        max_fbw = compute_max_fbw(
            q_chu, efficiency=eff, max_gamma=max_gamma, matching_stages=matching_stages
        )
        margin_fbw = max_fbw - target_fbw
        passed = margin_fbw >= 0.0

        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.PASS if passed else CheckStatus.FAIL,
            measured=target_fbw,
            limit=max_fbw,
            margin=margin_fbw,
            units="FBW",
            assumptions_checked=[
                *assumptions,
                f"polarization = {'dual_mode' if dual_mode else 'single_mode_linear'}",
                f"matching_stages = {matching_stages}",
            ],
            provenance=self.provenance,
            message=(
                f"Chu-Harrington ({'dual' if dual_mode else 'single'}-mode, "
                f"matching={matching_stages}, ka={ka:.4f}, Q_Chu={q_chu:.2f}, eta={eff:.2f}) "
                f"caps FBW <= {max_fbw:.4f}; target FBW is {target_fbw:.4f}."
            ),
            remediation_hint=(
                None
                if passed
                else (
                    "Target fractional bandwidth exceeds the efficiency-adjusted Chu-Harrington "
                    "limit. Enlarge the enclosing sphere/ground plane, add multi-stage matching, "
                    "relax return loss, accept lower radiation efficiency, or narrow bandwidth."
                )
            ),
            details={
                "ka": ka,
                "q_chu": q_chu,
                "dual_mode": dual_mode,
                "matching_stages": matching_stages,
                "gamma_max": max_gamma,
            },
        )


# --- far_field ---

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

        try:
            freq_hz = parse_frequency_hz(config["freq"])
            d_m = parse_length_m(config["aperture_d"])
            r_m = parse_length_m(config["chamber_distance"])
            if freq_hz <= 0.0 or d_m <= 0.0 or r_m < 0.0:
                raise ValueError(
                    "require freq > 0, aperture_d > 0, and chamber_distance >= 0."
                )
        except ValueError as exc:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.CONDITIONAL_BOUND,
                status=CheckStatus.OUT_OF_SCOPE,
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=f"Abstained: {exc}",
            )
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


# --- rozanov_absorber ---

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

        try:
            f_low = parse_frequency_hz(config["f_low"])
            f_high = parse_frequency_hz(config["f_high"])
            d_actual_m = parse_length_m(config["thickness"])
            r_db = parse_db(config["target_reflection_db"])
            mu_static = _parse_finite_float(config["mu_static"], "mu_static", positive=True)
            if f_low <= 0.0 or f_high <= f_low or d_actual_m < 0.0:
                raise ValueError("require 0 < f_low < f_high and thickness >= 0.")
        except ValueError as exc:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.CONDITIONAL_BOUND,
                status=CheckStatus.OUT_OF_SCOPE,
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=f"Abstained: {exc}",
            )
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


def get_rules() -> list[tuple[BoundRule, tuple[str, ...]]]:
    """Return (rule_instance, yaml_aliases) pairs for this bound pack."""
    return [
        (ApertureArrayRule(), ('aperture', 'grating_lobe')),
        (ChuHarringtonRule(), ('chu', 'esa_q', 'small_antenna')),
        (AntennaFarFieldDistanceRule(), ('far_field', 'fraunhofer')),
        (RozanovAbsorberRule(), ('rozanov',)),
    ]
