"""Consolidated analytical RF-Bounds rules and closed-form physics helpers (32 rules).

Consolidates the pure-analytical textbook RF bounds (zero Touchstone/.sNp loading) into
one cohesive module while preserving all canonical rule IDs, VerdictTiers, preconditions,
formulas, and provenances verbatim. The 8 S-parameter / data-driven bound modules remain
separate under ``rfauto_contract.bounds``.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import brentq
from scipy.special import ellipk, jn_zeros, jnp_zeros, jvp, yvp

from rfauto_contract.core.enums import CheckStatus, ComparisonOp, DeviceTopology, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractSpec
from rfauto_contract.core.units import (
    db_to_linear_mag,
    db_to_linear_power,
    linear_power_to_db,
    parse_angle_deg,
    parse_bool,
    parse_db,
    parse_dbc_hz,
    parse_dimensionless,
    parse_efficiency_ratio,
    parse_frequency_hz,
    parse_gain_dbi,
    parse_impedance_ohm,
    parse_length_m,
    parse_percent_points,
    parse_power_dbm,
    parse_time_s,
)

_C0 = 299_792_458.0
_MU0 = 4.0e-7 * math.pi
_ETA0 = 376.730313668
_K_BOLTZMANN = 1.380649e-23


# --- adc_enob ---

def compute_adc_enob_ceiling(
    n_bits: float, f_in_hz: float, jitter_s: float
) -> tuple[float, float, float]:
    """Return (snr_quant_db, snr_jitter_db, enob_ceiling) for ideal full-scale sine wave."""
    snr_q_db = 6.0206 * n_bits + 1.7609
    if jitter_s <= 0.0:
        return snr_q_db, math.inf, n_bits
    snr_j_db = -20.0 * math.log10(2.0 * math.pi * f_in_hz * jitter_s)
    # Power sum of uncorrelated noise sources
    total_lin = 1.0 / (10.0 ** (-snr_q_db / 10.0) + 10.0 ** (-snr_j_db / 10.0))
    sinad_db = 10.0 * math.log10(total_lin)
    enob = (sinad_db - 1.7609) / 6.0206
    return float(snr_q_db), float(snr_j_db), float(enob)


class AdcEnobJitterRule:
    """B28 (Tier 1): Enforce clock aperture-jitter + quantization ENOB ceiling."""

    rule_id = "bounds.thermal_noise_adc_enob"
    provenance = "R. H. Walden, IEEE JSAC, 1999; IEEE Std 1241."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        for key in ("n_bits", "f_in", "jitter", "target_enob"):
            if config.get(key) is None:
                return False, [], f"Missing required {key!r}."
        return True, ["full_scale_sinusoid == True"], ""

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

        n_bits = float(config["n_bits"])
        f_in = parse_frequency_hz(config["f_in"])
        jitter_s = parse_time_s(config["jitter"])
        target_enob = float(config["target_enob"])
        snr_q, snr_j, enob_max = compute_adc_enob_ceiling(n_bits, f_in, jitter_s)
        margin = enob_max - target_enob
        passed = margin >= 0.0
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.PASS if passed else CheckStatus.FAIL,
            measured=target_enob,
            limit=enob_max,
            margin=margin,
            units="bits",
            worst_freq_hz=f_in,
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"ADC ENOB ceiling={enob_max:.2f} bits vs target {target_enob:.2f} bits "
                f"(SNR_q={snr_q:.1f} dB, SNR_j={snr_j:.1f} dB)."
            ),
            remediation_hint=(
                None
                if passed
                else (
                    "Reduce clock RMS jitter, lower input IF frequency, "
                    "or increase ADC resolution."
                )
            ),
            details={"snr_quant_db": snr_q, "snr_jitter_db": snr_j, "enob_max": enob_max},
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


# --- balun_cmrr ---

def compute_balun_cmrr_db(amp_imbalance_db: float, phase_imbalance_deg: float) -> float:
    """Exact CMRR (dB, positive) for two differential arms with gain/phase imbalance.

    CMRR = |(1 + alpha * exp(j*dphi)) / (1 - alpha * exp(j*dphi))|
    Wait: for an ideal 180-deg balun, differential signal is (1 + alpha*e^{jdphi}) and
    common-mode leakage is (1 - alpha*e^{jdphi}). Zero imbalance => CMRR = +inf dB.
    """
    alpha = 10.0 ** (amp_imbalance_db / 20.0)
    dphi = math.radians(phase_imbalance_deg)
    diff_mag = abs(1.0 + alpha * complex(math.cos(dphi), math.sin(dphi)))
    cm_mag = abs(1.0 - alpha * complex(math.cos(dphi), math.sin(dphi)))
    if cm_mag < 1e-15:
        return math.inf
    return float(20.0 * math.log10(diff_mag / cm_mag))


class BalunCmrrRule:
    """B19 (Tier 1): Exact balun CMRR ceiling from amplitude & phase balance."""

    rule_id = "bounds.balun_phase_amp_balance"
    provenance = "D. M. Pozar, Microwave Engineering, 4th Ed., §7.8; balun balance identity."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        for key in ("amp_imbalance_db", "phase_imbalance_deg", "target_cmrr_db"):
            if config.get(key) is None:
                return False, [], f"Missing required {key!r}."
        return True, ["balun_2way_180deg == True"], ""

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

        amp_db = abs(parse_db(config["amp_imbalance_db"]))
        phase_deg = abs(parse_angle_deg(config["phase_imbalance_deg"]))
        target_cmrr = abs(parse_db(config["target_cmrr_db"]))
        cmrr_max = compute_balun_cmrr_db(amp_db, phase_deg)
        margin = cmrr_max - target_cmrr
        passed = margin >= 0.0
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.PASS if passed else CheckStatus.FAIL,
            measured=target_cmrr,
            limit=cmrr_max if math.isfinite(cmrr_max) else 999.0,
            margin=margin if math.isfinite(margin) else 999.0,
            units="dB",
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"Balun (ΔA={amp_db:.2f} dB, Δφ={phase_deg:.2f} deg) max CMRR="
                f"{cmrr_max:.2f} dB vs target {target_cmrr:.2f} dB."
            ),
            remediation_hint=(
                None
                if passed
                else "Tighten amplitude/phase imbalance or relax target_cmrr_db."
            ),
            details={"cmrr_max_db": cmrr_max if math.isfinite(cmrr_max) else None},
        )


# --- bondwire_via ---

def compute_bondwire_inductance_h(
    length_m: float, diameter_m: float, *, rf_skin_limit: bool = True
) -> float:
    """Rosa/Grover cylindrical wire self-inductance (valid for length/diameter >= 4)."""
    if length_m <= 0.0 or diameter_m <= 0.0:
        raise ValueError("length_m and diameter_m must be positive.")
    c_term = 1.0 if rf_skin_limit else 0.75
    ratio = 4.0 * length_m / diameter_m
    if ratio <= math.exp(c_term):
        raise ValueError("Aspect ratio l/d too small for Rosa/Grover wire formula.")
    return float((_MU0 * length_m / (2.0 * math.pi)) * (math.log(ratio) - c_term))


def compute_via_inductance_h(height_m: float, diameter_m: float) -> float:
    """Goldfarb & Pucel (IEEE MGWL 1991) grounded through-via inductance."""
    if height_m <= 0.0 or diameter_m <= 0.0:
        raise ValueError("height_m and diameter_m must be positive.")
    r = 0.5 * diameter_m
    hyp = math.hypot(r, height_m)
    return float(
        (_MU0 / (2.0 * math.pi)) * (height_m * math.log((height_m + hyp) / r) + 1.5 * (r - hyp))
    )


def compute_series_inductor_s11_db(
    inductance_h: float, freq_hz: float, *, z0_ohm: float = 50.0
) -> float:
    """Exact |S11| (dB) of a series inductance L between Z0 terminations."""
    xl = 2.0 * math.pi * freq_hz * inductance_h
    gamma = xl / math.hypot(2.0 * z0_ohm, xl)
    return float(20.0 * math.log10(max(gamma, 1e-12)))


class BondwireViaInductanceRule:
    """B33 (Tier 2): Parasitic inductance and series-mismatch ceiling for bondwires & vias."""

    rule_id = "bounds.bondwire_via_inductance"
    provenance = "E. B. Rosa (NBS 1908); Goldfarb & Pucel, IEEE MGWL vol. 1, no. 6, 1991."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        struct = str(config.get("structure", "bondwire")).lower()
        if struct not in ("bondwire", "via"):
            return False, [], f"Unknown structure {struct!r}; use 'bondwire' or 'via'."
        len_key = "length" if config.get("length") is not None else "height"
        if config.get(len_key) is None or config.get("diameter") is None:
            return False, [], "Missing required 'length'/'height' and 'diameter'."
        if struct == "bondwire":
            d_check = parse_length_m(config["diameter"])
            l_check = parse_length_m(config[len_key])
            if d_check <= 0.0 or l_check <= 0.0:
                return False, [], "Bondwire 'length' and 'diameter' must be strictly positive."
            if l_check / d_check < 4.0:
                return False, [], "Rosa/Grover bondwire formula requires length/diameter >= 4."
        if config.get("max_s11_db") is None and config.get("max_inductance_nh") is None:
            return False, [], "Provide 'max_s11_db' and/or 'max_inductance_nh'."
        return True, [f"structure == {struct}"], ""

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

        struct = str(config.get("structure", "bondwire")).lower()
        len_key = "length" if config.get("length") is not None else "height"
        len_m = parse_length_m(config[len_key])
        d_m = parse_length_m(config["diameter"])
        rf_skin = parse_bool(config.get("rf_skin_limit", True), default=True)
        l_h = (
            compute_bondwire_inductance_h(len_m, d_m, rf_skin_limit=rf_skin)
            if struct == "bondwire"
            else compute_via_inductance_h(len_m, d_m)
        )
        l_nh = l_h * 1e9
        freq_hz = parse_frequency_hz(config.get("freq", "10 GHz"))
        z0 = parse_impedance_ohm(config.get("z0_ohm", 50.0))
        s11_db = compute_series_inductor_s11_db(l_h, freq_hz, z0_ohm=z0)

        if config.get("max_s11_db") is not None:
            lim_db = -abs(parse_db(config["max_s11_db"]))
            margin = lim_db - s11_db
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.CONDITIONAL_BOUND,
                status=CheckStatus.PASS if margin >= 0.0 else CheckStatus.FAIL,
                measured=s11_db,
                limit=lim_db,
                margin=margin,
                units="dB",
                worst_freq_hz=freq_hz,
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=(
                    f"{struct} L={l_nh:.3f} nH gives |S11|={s11_db:.2f} dB at "
                    f"{freq_hz / 1e9:.2f} GHz (limit <= {lim_db:.2f} dB)."
                ),
                remediation_hint=(
                    None
                    if margin >= 0.0
                    else (
                    "Shorten interconnect, parallel multiple wires/vias, or use flip-chip bumps."
                )
                ),
                details={"inductance_nh": l_nh, "s11_db": s11_db},
            )

        max_l = float(config["max_inductance_nh"])
        margin = max_l - l_nh
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.PASS if margin >= 0.0 else CheckStatus.FAIL,
            measured=l_nh,
            limit=max_l,
            margin=margin,
            units="nH",
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=f"{struct} L={l_nh:.3f} nH vs limit {max_l:.3f} nH.",
            details={"inductance_nh": l_nh, "s11_db": s11_db},
        )


# --- cavity_q ---

def compute_rect_te101_qu(
    a_m: float,
    b_m: float,
    d_m: float,
    *,
    er: float = 1.0,
    tan_delta: float = 0.0,
    sigma_s_per_m: float = 5.8e7,
) -> float:
    """Exact unloaded Q_u for rectangular metallic cavity TE_101 mode (Pozar Eq. 6.46)."""
    eta = _ETA0 / math.sqrt(er)
    f_res = (_C0 / (2.0 * math.sqrt(er))) * math.sqrt((1.0 / a_m) ** 2 + (1.0 / d_m) ** 2)
    rs = math.sqrt(math.pi * f_res * _MU0 / sigma_s_per_m)
    k_ad = (a_m**2 + d_m**2) ** 1.5
    denom_geo = 2.0 * (a_m**3) * b_m + 2.0 * b_m * (d_m**3) + a_m * (d_m**3) + (a_m**3) * d_m
    q_c = (k_ad * b_m * eta * math.pi) / (2.0 * rs * denom_geo)
    inv_q = (1.0 / q_c) + max(tan_delta, 0.0)
    return float(1.0 / inv_q) if inv_q > 0.0 else math.inf


def compute_cyl_tm010_qu(
    radius_m: float,
    height_m: float,
    *,
    er: float = 1.0,
    tan_delta: float = 0.0,
    sigma_s_per_m: float = 5.8e7,
) -> float:
    """Exact unloaded Q_u for cylindrical metallic cavity TM_010 mode (Pozar Eq. 6.60)."""
    p01 = 2.404825557695773
    eta = _ETA0 / math.sqrt(er)
    f_res = (_C0 * p01) / (2.0 * math.pi * radius_m * math.sqrt(er))
    rs = math.sqrt(math.pi * f_res * _MU0 / sigma_s_per_m)
    q_c = (eta * p01) / (2.0 * rs * (1.0 + radius_m / height_m))
    inv_q = (1.0 / q_c) + max(tan_delta, 0.0)
    return float(1.0 / inv_q) if inv_q > 0.0 else math.inf


class CavityQFactorRule:
    """B26 (Tier 2): Reject target unloaded Q_u exceeding metallic cavity physics."""

    rule_id = "bounds.q_factor_resonator_cavity"
    provenance = "D. M. Pozar, Microwave Engineering, 4th Ed., §6.3 (Eq. 6.46 & 6.60)."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        geom = str(config.get("geometry", "rectangular")).lower()
        if geom not in ("rectangular", "cylindrical"):
            return (
                False,
                [],
                f"Unsupported cavity geometry {geom!r} (expected 'rectangular' or 'cylindrical').",
            )
        if config.get("target_qu") is None:
            return False, [], "Missing required 'target_qu'."
        if geom == "rectangular" and not all(config.get(k) for k in ("a", "b", "d")):
            return False, [], "Rectangular TE101 cavity requires 'a', 'b', 'd'."
        if geom == "cylindrical" and not all(config.get(k) for k in ("radius", "height")):
            return False, [], "Cylindrical TM010 cavity requires 'radius' and 'height'."
        return True, [f"cavity_geometry == {geom}"], ""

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

        geom = str(config.get("geometry", "rectangular")).lower()
        er = parse_dimensionless(config.get("er", 1.0))
        tan_d = parse_dimensionless(config.get("tan_delta", 0.0))
        sigma = float(config.get("sigma_s_per_m", 5.8e7))
        if geom == "rectangular":
            qu_max = compute_rect_te101_qu(
                parse_length_m(config["a"]),
                parse_length_m(config["b"]),
                parse_length_m(config["d"]),
                er=er,
                tan_delta=tan_d,
                sigma_s_per_m=sigma,
            )
        else:
            qu_max = compute_cyl_tm010_qu(
                parse_length_m(config["radius"]),
                parse_length_m(config["height"]),
                er=er,
                tan_delta=tan_d,
                sigma_s_per_m=sigma,
            )
        target_qu = float(config["target_qu"])
        margin = qu_max - target_qu
        passed = margin >= 0.0
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.PASS if passed else CheckStatus.FAIL,
            measured=target_qu,
            limit=qu_max,
            margin=margin,
            units="Qu",
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=f"{geom.title()} cavity Qu_max={qu_max:.1f} vs target Qu={target_qu:.1f}.",
            remediation_hint=(
                None
                if passed
                else "Enlarge cavity volume, silver-plate walls, or use lower tan_delta dielectric."
            ),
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


# --- coax_te11 ---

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


# --- cohn_loss ---

_DB_PER_NEPER = 10.0 / math.log(10.0)  # 4.342944819032518


def prototype_g_sum(order: int, *, prototype: str = "butterworth", ripple_db: float = 0.1) -> float:
    """Return sum_{i=1..N} g_i for standard normalized Butterworth or Chebyshev prototypes."""
    if order < 1:
        raise ValueError(f"Filter order must be >= 1, got {order}")
    proto = prototype.strip().lower()
    if proto == "butterworth":
        return float(
            sum(
                2.0 * math.sin((2 * k - 1) * math.pi / (2.0 * order))
                for k in range(1, order + 1)
            )
        )
    if proto == "chebyshev":
        if ripple_db <= 0.0:
            raise ValueError(f"Chebyshev ripple_db must be > 0, got {ripple_db}")
        beta = math.log(1.0 / math.tanh(ripple_db / 17.37177927613007))
        gamma = math.sinh(beta / (2.0 * order))
        a_k = [math.sin((2 * k - 1) * math.pi / (2.0 * order)) for k in range(1, order + 1)]
        b_k = [gamma**2 + math.sin(k * math.pi / order) ** 2 for k in range(1, order + 1)]
        g = [2.0 * a_k[0] / gamma]
        for k in range(1, order):
            g.append(4.0 * a_k[k - 1] * a_k[k] / (b_k[k - 1] * g[k - 1]))
        return float(sum(g))
    raise ValueError(f"Unsupported filter prototype: {prototype!r}")


def compute_cohn_il_db(
    order: int,
    *,
    fbw: float,
    qu: float,
    prototype: str = "butterworth",
    ripple_db: float = 0.1,
) -> float:
    """Estimate midband insertion loss IL0 (dB) via Cohn's narrowband finite-Qu formula."""
    if fbw <= 0.0 or not math.isfinite(fbw):
        raise ValueError(f"fbw must be finite and > 0, got {fbw!r}")
    if qu <= 0.0 or not math.isfinite(qu):
        raise ValueError(f"qu must be finite and > 0, got {qu!r}")
    g_sum = prototype_g_sum(order, prototype=prototype, ripple_db=ripple_db)
    return float(_DB_PER_NEPER * g_sum / (fbw * qu))


def _infer_passband_il_target_db(spec: ContractSpec) -> float | None:
    for rule in spec.specs:
        if (
            rule.metric == "s_db"
            and rule.port_out == 2
            and rule.port_in == 1
            and rule.op in (ComparisonOp.GE, ComparisonOp.GT)
        ):
            try:
                return parse_db(rule.limit)
            except ValueError:
                continue
    return None


class CohnFilterLossRule:
    """B7 (Tier 3): Ideal narrowband finite-Qu insertion-loss benchmark (WARN only, never FAIL)."""

    rule_id = "bounds.cohn_filter_loss"
    provenance = "S. B. Cohn, Proc. IRE, 1959; Matthaei, Young & Jones."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = base_dir
        assumptions: list[str] = []

        if spec.device.topology_class != DeviceTopology.FILTER:
            return (
                False,
                assumptions,
                f"topology_class={spec.device.topology_class.value!r} != 'filter'.",
            )
        assumptions.append("topology_class == filter")

        raw_order = config.get("order")
        raw_qu = config.get("estimated_qu", config.get("qu"))
        raw_f_low = config.get("f_low")
        raw_f_high = config.get("f_high")
        if any(v is None for v in (raw_order, raw_qu, raw_f_low, raw_f_high)):
            return False, assumptions, "Missing one of: order, estimated_qu, f_low, f_high."

        try:
            order = int(raw_order)  # type: ignore[arg-type]
            qu = float(raw_qu)  # type: ignore[arg-type]
            f_low = parse_frequency_hz(raw_f_low)  # type: ignore[arg-type]
            f_high = parse_frequency_hz(raw_f_high)  # type: ignore[arg-type]
        except (TypeError, ValueError) as exc:
            return False, assumptions, f"Invalid filter parameter: {exc}"

        if order < 1 or qu <= 0.0 or f_low <= 0.0 or f_high <= f_low:
            return False, assumptions, "Filter order, Qu, and band must be strictly positive."

        f0 = math.sqrt(f_low * f_high)
        fbw = (f_high - f_low) / f0
        if fbw > 0.15:
            return (
                False,
                assumptions,
                f"Fractional bandwidth FBW={fbw:.3f} > 0.15 exceeds Cohn narrowband scope.",
            )
        assumptions.append(f"narrowband FBW = {fbw:.4f} <= 0.15")
        assumptions.append(f"uniform resonator Qu = {qu:g}")
        return True, assumptions, ""

    def evaluate(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> CheckResult:
        ok, assumptions, reason = self.check_preconditions(spec, config, base_dir)
        if not ok:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.MODEL_BENCHMARK,
                status=CheckStatus.OUT_OF_SCOPE,
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=f"Abstained: {reason}",
            )

        order = int(config["order"])
        prototype = str(config.get("prototype", "butterworth"))
        ripple_db = float(config.get("ripple_db", 0.1))
        raw_qu = config.get("estimated_qu", config.get("qu"))
        assert raw_qu is not None
        qu = float(raw_qu)
        f_low = parse_frequency_hz(config["f_low"])
        f_high = parse_frequency_hz(config["f_high"])
        f0 = math.sqrt(f_low * f_high)
        fbw = (f_high - f_low) / f0

        il_est_db = compute_cohn_il_db(
            order, fbw=fbw, qu=qu, prototype=prototype, ripple_db=ripple_db
        )
        ideal_s21_db = -il_est_db
        target_s21_db = _infer_passband_il_target_db(spec)
        if target_s21_db is None:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.MODEL_BENCHMARK,
                status=CheckStatus.PASS,
                measured=None,
                limit=ideal_s21_db,
                margin=None,
                units="dB",
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=(
                    f"Cohn ideal midband loss estimate for N={order} {prototype} "
                    f"(FBW={fbw:.4f}, Qu={qu:g}) is {il_est_db:.2f} dB "
                    f"(S21 ~ {ideal_s21_db:.2f} dB)."
                ),
                details={"il_est_db": il_est_db, "fbw": fbw},
            )

        margin_db = ideal_s21_db - target_s21_db
        exceeds = margin_db < 0.0
        # Tier 3 MODEL_BENCHMARK: WARN only, never FAIL.
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.MODEL_BENCHMARK,
            status=CheckStatus.WARN if exceeds else CheckStatus.PASS,
            measured=target_s21_db,
            limit=ideal_s21_db,
            margin=margin_db,
            units="dB",
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"Cohn ideal midband S21 ~ {ideal_s21_db:.2f} dB (IL={il_est_db:.2f} dB) "
                f"vs target S21 >= {target_s21_db:.2f} dB "
                f"(N={order} {prototype}, FBW={fbw:.4f}, Qu={qu:g})."
            ),
            remediation_hint=(
                (
                    "Target insertion loss is tighter than the simplified Cohn uniform-Qu "
                    "estimate. Check resonator Qu assumption, feeding loss, or pre-distortion."
                )
                if exceeds
                else None
            ),
            details={
                "il_est_db": il_est_db,
                "fbw": fbw,
                "verdict_tag": "EXCEEDS_IDEAL_MODEL" if exceeds else "WITHIN_IDEAL_MODEL",
            },
        )


# --- coupler_conservation ---

def compute_coupler_min_thru_loss_db(coupling_db: float) -> float:
    """Minimum thru-port insertion loss (dB, positive) for passive coupling factor C > 0 dB."""
    c_abs = abs(coupling_db)
    if c_abs <= 0.0:
        return math.inf
    c_pow = 10.0 ** (-c_abs / 10.0)
    if c_pow >= 1.0:
        return math.inf
    return float(-10.0 * math.log10(1.0 - c_pow))


class CouplerConservationRule:
    """B18 (Tier 1): Enforce passive 4-port coupler thru-loss conservation."""

    rule_id = "bounds.coupled_line_directivity"
    provenance = "D. M. Pozar, Microwave Engineering, 4th Ed., §7.1 & §7.6."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = base_dir
        assumptions: list[str] = []
        if not spec.device.passive:
            return False, assumptions, "device.passive is False."
        assumptions.append("device.passive == True")
        if config.get("coupling_db") is None:
            return False, assumptions, "Missing required 'coupling_db'."
        if config.get("max_thru_loss_db") is None and config.get("target_s21_db") is None:
            return False, assumptions, "Missing 'max_thru_loss_db' or 'target_s21_db'."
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

        coupling_db = abs(parse_db(config["coupling_db"]))
        il_min_db = compute_coupler_min_thru_loss_db(coupling_db)
        if not math.isfinite(il_min_db):
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.FAIL,
                measured=abs(
                    parse_db(
                        config["max_thru_loss_db"]
                        if config.get("max_thru_loss_db") is not None
                        else config["target_s21_db"]
                    )
                ),
                limit=None,
                margin=None,
                units="dB",
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=(
                    f"Passive {coupling_db:.2f} dB coupler leaves zero power for the thru port "
                    "(infinite theoretical thru loss)."
                ),
                remediation_hint=(
                    "Require coupling_db > 0 dB for a passive power-splitting coupler."
                ),
                details={"coupling_db": coupling_db, "min_thru_loss_db": None},
            )
        if config.get("max_thru_loss_db") is not None:
            budget_db = abs(parse_db(config["max_thru_loss_db"]))
        else:
            budget_db = abs(parse_db(config["target_s21_db"]))

        margin = budget_db - il_min_db
        passed = margin >= 0.0
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.PASS if passed else CheckStatus.FAIL,
            measured=budget_db,
            limit=il_min_db,
            margin=margin,
            units="dB",
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"Passive {coupling_db:.2f} dB coupler requires thru loss >= {il_min_db:.3f} dB "
                f"(spec budget={budget_db:.3f} dB)."
            ),
            remediation_hint=(
                None
                if passed
                else (
                    f"Loosen coupling (higher dB) or relax thru insertion loss budget "
                    f">= {il_min_db:.3f} dB."
                )
            ),
            details={"coupling_db": coupling_db, "min_thru_loss_db": il_min_db},
        )


# --- diff_skew ---

def compute_skew_mode_conversion(
    freq_hz: float, skew_s: float, *, s21_lin: float = 1.0
) -> tuple[float, float]:
    """Return exact (|S_DD21|, |S_CD21|) for uniform intra-pair timing skew Δt.

    Power conservation identity: |S_DD21|^2 + |S_CD21|^2 == |S_21|^2 identically.
    """
    if freq_hz < 0.0 or skew_s < 0.0 or s21_lin < 0.0:
        raise ValueError("freq_hz, skew_s, and s21_lin must be non-negative.")
    phi = math.pi * freq_hz * skew_s
    return float(s21_lin * abs(math.cos(phi))), float(s21_lin * abs(math.sin(phi)))


class DiffSkewModeConversionRule:
    """B32 (Tier 1): Exact SCD21 mode-conversion ceiling caused by intra-pair skew Δt."""

    rule_id = "bounds.diff_skew_mode_conversion"
    provenance = "IEEE 802.3 mixed-mode S-parameters; Hall & Heck, Advanced Signal Integrity."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        for key in ("freq", "skew", "max_scd21_db"):
            if config.get(key) is None:
                return False, [], f"Missing required {key!r}."
        return True, ["matched_loss_lanes == True", "pure_intrapair_skew == True"], ""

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
        skew_s = abs(parse_time_s(config["skew"]))
        s21_db = float(config.get("s21_db", 0.0))
        s21_lin = 10.0 ** (s21_db / 20.0)
        max_scd21_db = parse_db(config["max_scd21_db"])
        sdd, scd = compute_skew_mode_conversion(freq_hz, skew_s, s21_lin=s21_lin)
        scd_db = 20.0 * math.log10(max(scd, 1e-12))
        margin = max_scd21_db - scd_db
        passed = margin >= 0.0
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.PASS if passed else CheckStatus.FAIL,
            measured=scd_db,
            limit=max_scd21_db,
            margin=margin,
            units="dB",
            worst_freq_hz=freq_hz,
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"Skew={skew_s * 1e12:.2f} ps at {freq_hz / 1e9:.2f} GHz forces "
                f"|SCD21|={scd_db:.2f} dB (limit <= {max_scd21_db:.2f} dB)."
            ),
            remediation_hint=(
                None
                if passed
                else (
                    "Tighten intra-pair length matching, reduce weave skew, or lower band."
                )
            ),
            details={"scd21_db": scd_db, "sdd21_lin": sdd, "scd21_lin": scd},
        )


# --- doherty_backoff ---

def compute_doherty_efficiency(obo_db: float, *, peak_obo_db: float = 6.0206) -> float:
    """Exact Raab (1987) ideal Class-B Doherty drain efficiency in [0, pi/4]."""
    if obo_db < 0.0 or peak_obo_db <= 0.0:
        raise ValueError("Require obo_db >= 0 and peak_obo_db > 0.")
    v = 10.0 ** (-obo_db / 20.0)
    alpha = 10.0 ** (-peak_obo_db / 20.0)
    if v <= alpha:
        return float((math.pi / 4.0) * (v / alpha))
    denom = (1.0 + alpha) * v - alpha
    if denom <= 0.0:
        return 0.0
    return float((math.pi / 4.0) * (v**2 / denom))


def compute_class_b_backoff_efficiency(obo_db: float) -> float:
    """Ideal Class-B drain efficiency at output power back-off."""
    if obo_db < 0.0:
        raise ValueError("Require obo_db >= 0.")
    return float((math.pi / 4.0) * (10.0 ** (-obo_db / 20.0)))


class DohertyBackoffEfficiencyRule:
    """B35 (Tier 2): Ideal Doherty PA load-modulated efficiency ceiling vs output back-off."""

    rule_id = "bounds.doherty_backoff_efficiency"
    provenance = "F. H. Raab, IEEE Trans. MTT, vol. 35, no. 11, pp. 1077–1083, Nov. 1987."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        for key in ("obo_db", "target_drain_efficiency"):
            if config.get(key) is None:
                return False, [], f"Missing required {key!r}."
        if parse_db(config["obo_db"]) < 0.0:
            return False, [], "obo_db must be >= 0 dB."
        peak = float(config.get("doherty_peak_obo_db", 6.0206))
        if peak <= 0.0:
            return False, [], "doherty_peak_obo_db must be > 0 dB."
        return True, ["ideal_zero_knee_doherty_class_b == True"], ""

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

        obo_db = parse_db(config["obo_db"])
        peak_obo = float(config.get("doherty_peak_obo_db", 6.0206))
        try:
            tgt = parse_efficiency_ratio(config["target_drain_efficiency"])
        except ValueError as exc:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.FAIL,
                limit=1.0,
                units="ratio",
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=str(exc),
            )
        eta_doh = compute_doherty_efficiency(obo_db, peak_obo_db=peak_obo)
        eta_b = compute_class_b_backoff_efficiency(obo_db)
        margin = eta_doh - tgt
        passed = margin >= 0.0
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.PASS if passed else CheckStatus.FAIL,
            measured=tgt,
            limit=eta_doh,
            margin=margin,
            units="ratio",
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"Doherty (peak OBO={peak_obo:.2f} dB) at OBO={obo_db:.2f} dB: "
                f"max ηD={eta_doh * 100:.2f}% (Class-B={eta_b * 100:.2f}%) vs "
                f"target {tgt * 100:.2f}%."
            ),
            remediation_hint=(
                None
                if passed
                else (
                    "Use asymmetric Doherty (larger peak_obo_db), envelope tracking, "
                    "or relax target."
                )
            ),
            details={
                "doherty_eta_max": eta_doh,
                "class_b_eta_max": eta_b,
                "gain_over_class_b_pct": (eta_doh - eta_b) * 100.0,
            },
        )


# --- evm_floor ---

def compute_evm_floor_pct(snr_db: float, *, rms_phase_noise_deg: float = 0.0) -> float:
    """Exact RMS EVM (%) floor combining AWGN and Gaussian LO phase noise."""
    snr_lin = 10.0 ** (snr_db / 10.0)
    sigma_phi = math.radians(abs(rms_phase_noise_deg))
    pn_var = 2.0 * (1.0 - math.exp(-0.5 * sigma_phi**2))
    evm_rms = math.sqrt((1.0 / snr_lin) + pn_var)
    return float(evm_rms * 100.0)


class EvmSnrPhaseNoiseRule:
    """B39 (Tier 1): Unavoidable RMS EVM lower bound from link SNR and LO integrated jitter."""

    rule_id = "bounds.evm_snr_phase_noise"
    provenance = "3GPP TS 38.101 / IEEE 802.11; AWGN + Gaussian phase-noise EVM identity."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        for key in ("snr_db", "target_evm_pct"):
            if config.get(key) is None:
                return False, [], f"Missing required {key!r}."
        if parse_percent_points(config["target_evm_pct"]) <= 0.0:
            return False, [], "target_evm_pct must be strictly positive."
        return True, ["uncorrelated_awgn_and_gaussian_phase_noise == True"], ""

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

        snr_db = parse_db(config["snr_db"])
        pn_deg = parse_dimensionless(config.get("rms_phase_noise_deg", 0.0))
        target_evm = parse_percent_points(config["target_evm_pct"])
        floor_evm = compute_evm_floor_pct(snr_db, rms_phase_noise_deg=pn_deg)
        margin = target_evm - floor_evm
        passed = margin >= 0.0
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.PASS if passed else CheckStatus.FAIL,
            measured=floor_evm,
            limit=target_evm,
            margin=margin,
            units="%",
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"EVM floor={floor_evm:.2f}% (SNR={snr_db:g} dB, σφ={pn_deg:g} deg) "
                f"vs target <= {target_evm:.2f}%."
            ),
            remediation_hint=(
                None
                if passed
                else "Increase link SNR, lower LO integrated phase noise, or step down QAM order."
            ),
            details={
                "evm_floor_pct": floor_evm,
                "evm_floor_db": 20.0 * math.log10(max(floor_evm / 100.0, 1e-12)),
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


# --- filter_order ---

def compute_min_filter_order(
    prototype: str,
    ws_ratio: float,
    passband_ripple_db: float,
    stopband_atten_db: float,
) -> int:
    """Return exact minimum integer filter order N for normalized stopband ws_ratio > 1."""
    if ws_ratio <= 1.0:
        raise ValueError(f"Normalized stopband ratio ws/wp must be > 1, got {ws_ratio}")
    if passband_ripple_db <= 0.0 or stopband_atten_db <= passband_ripple_db:
        raise ValueError("Require 0 < passband_ripple_db < stopband_atten_db.")
    eps_p = math.sqrt(10.0 ** (passband_ripple_db / 10.0) - 1.0)
    eps_s = math.sqrt(10.0 ** (stopband_atten_db / 10.0) - 1.0)
    proto = prototype.strip().lower()
    if proto == "butterworth":
        n_exact = math.log10(eps_s / eps_p) / math.log10(ws_ratio)
    elif proto in ("chebyshev", "chebyshev1", "cheby1"):
        n_exact = math.acosh(eps_s / eps_p) / math.acosh(ws_ratio)
    elif proto in ("elliptic", "cauer"):
        k = 1.0 / ws_ratio
        k1 = eps_p / eps_s
        m = k * k
        m1 = k1 * k1
        ratio = (float(ellipk(m)) * float(ellipk(1.0 - m1))) / (
            float(ellipk(1.0 - m)) * float(ellipk(m1))
        )
        n_exact = ratio
    else:
        raise ValueError(f"Unsupported filter prototype: {prototype!r}")
    return int(math.ceil(max(1.0, n_exact - 1e-12)))


class HarmonicFilterOrderRule:
    """B16 (Tier 1): Reject filter specs requesting fewer resonators than required."""

    rule_id = "bounds.harmonic_filter_order"
    provenance = "Matthaei-Young-Jones, Microwave Filters; Pozar §8.3; Cauer (1931)."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        for key in ("declared_order", "passband_ripple_db", "stopband_atten_db"):
            if config.get(key) is None:
                return False, [], f"Missing required {key!r}."
        if config.get("ws_ratio") is None and not (
            config.get("f_pass_edge") and config.get("f_stop_edge")
        ):
            return False, [], "Provide either 'ws_ratio' or ('f_pass_edge', 'f_stop_edge')."
        return True, ["prototype == explicit"], ""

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

        proto = str(config.get("prototype", "chebyshev"))
        declared = int(config["declared_order"])
        ripple_db = abs(parse_db(config["passband_ripple_db"]))
        atten_db = abs(parse_db(config["stopband_atten_db"]))
        if config.get("ws_ratio") is not None:
            ws_ratio = float(config["ws_ratio"])
        else:
            fp = parse_frequency_hz(config["f_pass_edge"])
            fs = parse_frequency_hz(config["f_stop_edge"])
            ws_ratio = max(fs / fp, fp / fs)

        try:
            n_min = compute_min_filter_order(proto, ws_ratio, ripple_db, atten_db)
        except ValueError as exc:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.CONDITIONAL_BOUND,
                status=CheckStatus.OUT_OF_SCOPE,
                provenance=self.provenance,
                message=f"Abstained: {exc}",
            )

        margin = float(declared - n_min)
        passed = declared >= n_min
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.PASS if passed else CheckStatus.FAIL,
            measured=float(declared),
            limit=float(n_min),
            margin=margin,
            units="order",
            assumptions_checked=[f"prototype == {proto}", f"ws_ratio = {ws_ratio:.4f}"],
            provenance=self.provenance,
            message=(
                f"{proto.title()} filter requires N >= {n_min} for {atten_db:.1f} dB at "
                f"ws/wp={ws_ratio:.3f} (declared N={declared})."
            ),
            remediation_hint=(
                None
                if passed
                else (
                    f"Increase filter order to >= {n_min}, add transmission zeros (elliptic), "
                    "or relax stopband attenuation / transition ratio."
                )
            ),
            details={"n_min": n_min, "declared_order": declared, "ws_ratio": ws_ratio},
        )


# --- friis_noise ---

IEEE_T0_K = 290.0


def compute_passive_loss_noise_factor(loss_db: float, *, physical_temp_k: float = 290.0) -> float:
    """Exact thermal noise factor for a passive lossy stage: F = 1 + (L - 1) * T_phys / 290."""
    if loss_db < 0.0:
        raise ValueError(f"Passive loss must be >= 0 dB, got {loss_db}")
    if physical_temp_k <= 0.0 or not math.isfinite(physical_temp_k):
        raise ValueError(f"physical_temp_k must be > 0 K, got {physical_temp_k}")
    loss_lin = db_to_linear_power(loss_db)
    return float(1.0 + (loss_lin - 1.0) * (physical_temp_k / IEEE_T0_K))


def compute_friis_nf_db(stages: list[tuple[float, float]]) -> float:
    """Compute cascaded noise figure in dB from (nf_db, available_gain_db) stage tuples."""
    if not stages:
        raise ValueError("At least one stage is required for Friis noise calculation.")
    f_total = 1.0
    cum_gain = 1.0
    for idx, (nf_db, gain_db) in enumerate(stages):
        f_i = db_to_linear_power(nf_db)
        g_i = db_to_linear_power(gain_db)
        if f_i < 1.0:
            raise ValueError(f"Stage {idx + 1} noise figure must be >= 0 dB, got {nf_db}.")
        if idx == 0:
            f_total = f_i
        else:
            f_total += (f_i - 1.0) / cum_gain
        cum_gain *= g_i
    return linear_power_to_db(f_total)


class FriisNoiseRule:
    """B6: Cascaded Friis noise floor bound (supports room & cryogenic passive front-end)."""

    rule_id = "bounds.friis_noise"
    provenance = "H. T. Friis, Proc. IRE, 1944; D. M. Pozar, Microwave Engineering, 4th Ed., §10.2."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        assumptions: list[str] = []

        temp_k = float(config.get("physical_temp_k", config.get("ambient_temp_k", IEEE_T0_K)))
        has_cryo_override = "physical_temp_k" in config
        if not math.isfinite(temp_k) or temp_k <= 0.0:
            return False, assumptions, f"Invalid physical temperature {temp_k} K."
        if not has_cryo_override and not (280.0 <= temp_k <= 300.0):
            return (
                False,
                assumptions,
                f"ambient_temp_k={temp_k} K is outside room-temperature Friis scope [280, 300] K. "
                "Specify 'physical_temp_k' explicitly for cryogenic passive-loss scaling.",
            )
        assumptions.append(f"physical_temp_k = {temp_k:.1f} K")
        assumptions.append("matched available-gain cascade (IEEE T0 = 290 K reference)")

        if config.get("target_system_nf_db") is None:
            return False, assumptions, "Missing 'target_system_nf_db'."

        has_stages = isinstance(config.get("stages"), list) and len(config["stages"]) > 0
        has_single = (
            config.get("pre_loss_db") is not None and config.get("stage1_nf_min_db") is not None
        )
        if not has_stages and not has_single:
            return (
                False,
                assumptions,
                "Provide either 'stages' list or ('pre_loss_db' + 'stage1_nf_min_db').",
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

        temp_k = float(config.get("physical_temp_k", config.get("ambient_temp_k", IEEE_T0_K)))
        target_nf_db = parse_db(config["target_system_nf_db"])
        if isinstance(config.get("stages"), list) and config["stages"]:
            stages = [
                (parse_db(st["nf_db"]), parse_db(st.get("gain_db", 0.0)))
                for st in config["stages"]
            ]
            nf_floor_db = compute_friis_nf_db(stages)
            mode = "multi_stage"
        else:
            pre_loss_db = parse_db(config["pre_loss_db"])
            stage1_nf_min_db = parse_db(config["stage1_nf_min_db"])
            if pre_loss_db < 0.0 or stage1_nf_min_db < 0.0:
                return CheckResult(
                    rule_id=self.rule_id,
                    category="bound",
                    tier=VerdictTier.CONDITIONAL_BOUND,
                    status=CheckStatus.OUT_OF_SCOPE,
                    assumptions_checked=assumptions,
                    provenance=self.provenance,
                    message="Abstained: pre_loss_db and stage1_nf_min_db must be >= 0 dB.",
                )
            f_pre = compute_passive_loss_noise_factor(pre_loss_db, physical_temp_k=temp_k)
            g_pre = 1.0 / db_to_linear_power(pre_loss_db)
            f_lna = db_to_linear_power(stage1_nf_min_db)
            nf_floor_db = linear_power_to_db(f_pre + (f_lna - 1.0) / g_pre)
            mode = "front_end_loss_plus_lna"

        margin_db = target_nf_db - nf_floor_db
        passed = margin_db >= 0.0

        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.PASS if passed else CheckStatus.FAIL,
            measured=target_nf_db,
            limit=nf_floor_db,
            margin=margin_db,
            units="dB",
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"Friis noise floor ({mode}, T_phys={temp_k:.1f} K) is {nf_floor_db:.2f} dB; "
                f"target system NF is {target_nf_db:.2f} dB."
            ),
            remediation_hint=(
                None
                if passed
                else (
                    f"Target system NF ({target_nf_db:.2f} dB) is {-margin_db:.2f} dB below "
                    f"the Friis noise floor ({nf_floor_db:.2f} dB). Reduce pre-LNA loss, cool "
                    "the front-end, select a lower-NFmin first stage, or relax the system NF spec."
                )
            ),
            details={"mode": mode, "physical_temp_k": temp_k},
        )


# --- iip3_sfdr ---

def compute_cascaded_iip3_dbm(stages: list[dict[str, float]]) -> float:
    """Exact power-sum cascaded IIP3 (dBm) for stages [{gain_db, iip3_dbm}, ...]."""
    if not stages:
        raise ValueError("stages must be non-empty.")
    inv_sum = 0.0
    g_prev_lin = 1.0
    for st in stages:
        iip3_mw = 10.0 ** (float(st["iip3_dbm"]) / 10.0)
        inv_sum += g_prev_lin / iip3_mw
        g_prev_lin *= 10.0 ** (float(st["gain_db"]) / 10.0)
    return float(10.0 * math.log10(1.0 / inv_sum))


def compute_sfdr_db(iip3_dbm: float, noise_floor_dbm: float) -> float:
    """Two-tone third-order spurious-free dynamic range SFDR = 2/3 * (IIP3 - N_floor)."""
    return float((2.0 / 3.0) * (iip3_dbm - noise_floor_dbm))


class Iip3SfdrCascadeRule:
    """B23: Enforce cascaded linearity (IIP3) and two-tone SFDR bounds."""

    rule_id = "bounds.iip3_sfdr_cascade"
    provenance = "B. Razavi, RF Microelectronics, 2nd Ed., §2.2; Pozar §14.3."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        if not config.get("stages"):
            return False, [], "Missing non-empty 'stages' list ([{gain_db, iip3_dbm}, ...])."
        if config.get("target_iip3_dbm") is None and config.get("target_sfdr_db") is None:
            return False, [], "Provide 'target_iip3_dbm' and/or 'target_sfdr_db'."
        return True, ["coherent_im3_worst_case == True"], ""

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

        norm_stages = [
            {
                "gain_db": parse_db(st["gain_db"]),
                "iip3_dbm": parse_power_dbm(st["iip3_dbm"]),
            }
            for st in list(config["stages"])
        ]
        iip3_tot = compute_cascaded_iip3_dbm(norm_stages)
        details: dict[str, Any] = {"cascaded_iip3_dbm": iip3_tot}
        if config.get("target_sfdr_db") is not None:
            bw_hz = parse_frequency_hz(config.get("bandwidth", "1 MHz"))
            nf_db = parse_db(config.get("rx_nf_db", 3.0))
            temp_k = float(config.get("temp_k", 290.0))
            if nf_db < 0.0:
                return CheckResult(
                    rule_id=self.rule_id,
                    category="bound",
                    tier=VerdictTier.HARD_VIOLATION,
                    status=CheckStatus.FAIL,
                    measured=nf_db,
                    limit=0.0,
                    margin=nf_db,
                    units="dB",
                    assumptions_checked=assumptions,
                    provenance=self.provenance,
                    message=f"HARD_VIOLATION: negative rx_nf_db={nf_db:g} dB (require >= 0 dB).",
                    details=details,
                )
            f_lin = 10.0 ** (nf_db / 10.0)
            t_eff = temp_k + (f_lin - 1.0) * 290.0
            n_floor = 10.0 * math.log10(_K_BOLTZMANN * t_eff * bw_hz * 1e3)
            sfdr = compute_sfdr_db(iip3_tot, n_floor)
            tgt = parse_db(config["target_sfdr_db"])
            margin = sfdr - tgt
            details["noise_floor_dbm"] = n_floor
            details["achievable_sfdr_db"] = sfdr
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.PASS if margin >= 0.0 else CheckStatus.FAIL,
                measured=sfdr,
                limit=tgt,
                margin=margin,
                units="dB",
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=(
                    f"Cascaded SFDR={sfdr:.2f} dB vs target {tgt:.2f} dB "
                    f"(IIP3={iip3_tot:.2f} dBm, N={n_floor:.2f} dBm)."
                ),
                details=details,
            )

        tgt_iip3 = parse_power_dbm(config["target_iip3_dbm"])
        margin = iip3_tot - tgt_iip3
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.PASS if margin >= 0.0 else CheckStatus.FAIL,
            measured=iip3_tot,
            limit=tgt_iip3,
            margin=margin,
            units="dBm",
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=f"Cascaded IIP3={iip3_tot:.2f} dBm vs target {tgt_iip3:.2f} dBm.",
            details=details,
        )


# --- image_rejection ---

def compute_irr_db(amp_imbalance_db: float, phase_imbalance_deg: float) -> float:
    """Exact Razavi §4.2.3 image-rejection ratio (dB, positive)."""
    g = 10.0 ** (amp_imbalance_db / 20.0)
    dphi = math.radians(phase_imbalance_deg)
    num = 1.0 + 2.0 * g * math.cos(dphi) + g**2
    den = 1.0 - 2.0 * g * math.cos(dphi) + g**2
    if den < 1e-18:
        return math.inf
    return float(10.0 * math.log10(num / den))


class ImageRejectionIrrRule:
    """B37 (Tier 1): Exact I/Q image-rejection ceiling from gain & phase mismatch."""

    rule_id = "bounds.image_rejection_irr"
    provenance = "B. Razavi, RF Microelectronics, 2nd Ed., §4.2.3, Eq. (4.35)."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        for key in ("amp_imbalance_db", "phase_imbalance_deg", "target_irr_db"):
            if config.get(key) is None:
                return False, [], f"Missing required {key!r}."
        return True, ["quadrature_iq_architecture == True"], ""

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

        amp_db = abs(parse_db(config["amp_imbalance_db"]))
        phase_deg = abs(parse_angle_deg(config["phase_imbalance_deg"]))
        target_irr = abs(parse_db(config["target_irr_db"]))
        irr_max = compute_irr_db(amp_db, phase_deg)
        margin = irr_max - target_irr
        passed = margin >= 0.0
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.PASS if passed else CheckStatus.FAIL,
            measured=target_irr,
            limit=irr_max if math.isfinite(irr_max) else 999.0,
            margin=margin if math.isfinite(margin) else 999.0,
            units="dB",
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"I/Q mismatch (ΔA={amp_db:.2f} dB, Δφ={phase_deg:.2f} deg) max IRR="
                f"{irr_max:.2f} dB vs target {target_irr:.2f} dB."
            ),
            remediation_hint=(
                None
                if passed
                else "Add digital I/Q calibration or tighten LO quadrature phase/gain matching."
            ),
            details={"irr_max_db": irr_max if math.isfinite(irr_max) else None},
        )


# --- link_budget ---

def compute_fspl_db(freq_hz: float, distance_m: float) -> float:
    """Free-space path loss in dB."""
    return float(20.0 * math.log10(4.0 * math.pi * distance_m * freq_hz / _C0))


def compute_shannon_capacity_bps(bandwidth_hz: float, snr_db: float) -> float:
    """Shannon-Hartley channel capacity C = B * log2(1 + SNR_lin) in bits/s."""
    snr_lin = 10.0 ** (snr_db / 10.0)
    return float(bandwidth_hz * math.log2(1.0 + snr_lin))


class LinkBudgetShannonRule:
    """B17 (Tier 1): Enforce FSPL, thermal noise floor, SNR, and Shannon capacity limits."""

    rule_id = "bounds.link_budget_shannon"
    provenance = "C. E. Shannon, BSTJ, 1948; H. T. Friis, Proc. IRE, 1946."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        required = ("freq", "distance", "tx_power_dbm", "bandwidth")
        for key in required:
            if config.get(key) is None:
                return False, [], f"Missing required {key!r}."
        if config.get("target_snr_db") is None and config.get("target_data_rate_bps") is None:
            return False, [], "Provide 'target_snr_db' and/or 'target_data_rate_bps'."
        return True, ["free_space_los == True"], ""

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

        freq_hz = parse_frequency_hz(config["freq"])
        dist_m = parse_length_m(config["distance"])
        tx_dbm = parse_power_dbm(config["tx_power_dbm"])
        gt_dbi = parse_gain_dbi(config.get("tx_gain_dbi", 0.0))
        gr_dbi = parse_gain_dbi(config.get("rx_gain_dbi", 0.0))
        bw_hz = parse_frequency_hz(config["bandwidth"])
        nf_db = parse_db(config.get("rx_nf_db", 0.0))
        temp_k = float(config.get("temp_k", 290.0))
        misc_loss_db = parse_db(config.get("misc_loss_db", 0.0))
        if nf_db < 0.0:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.FAIL,
                measured=nf_db,
                limit=0.0,
                margin=nf_db,
                units="dB",
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=f"HARD_VIOLATION: negative rx_nf_db={nf_db:g} dB (require >= 0 dB).",
            )

        fspl = compute_fspl_db(freq_hz, dist_m)
        rx_dbm = tx_dbm + gt_dbi + gr_dbi - fspl - misc_loss_db
        noise_dbm = 10.0 * math.log10(_K_BOLTZMANN * temp_k * bw_hz * 1e3) + nf_db
        snr_db = rx_dbm - noise_dbm
        capacity_bps = compute_shannon_capacity_bps(bw_hz, snr_db)

        details = {
            "fspl_db": fspl,
            "rx_power_dbm": rx_dbm,
            "noise_floor_dbm": noise_dbm,
            "achievable_snr_db": snr_db,
            "shannon_capacity_mbps": capacity_bps / 1e6,
        }

        if config.get("target_data_rate_bps") is not None:
            target_bps = float(config["target_data_rate_bps"])
            margin_mbps = (capacity_bps - target_bps) / 1e6
            passed = capacity_bps >= target_bps
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.PASS if passed else CheckStatus.FAIL,
                measured=target_bps / 1e6,
                limit=capacity_bps / 1e6,
                margin=margin_mbps,
                units="Mbps",
                worst_freq_hz=freq_hz,
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=(
                    f"Target rate {target_bps/1e6:.2f} Mbps vs Shannon ceiling "
                    f"{capacity_bps/1e6:.2f} Mbps (SNR={snr_db:.2f} dB, FSPL={fspl:.2f} dB)."
                ),
                remediation_hint=(
                    None
                    if passed
                    else "Increase EIRP, antenna gain, bandwidth, or reduce range / receiver NF."
                ),
                details=details,
            )

        target_snr = parse_db(config["target_snr_db"])
        margin = snr_db - target_snr
        passed = margin >= 0.0
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.PASS if passed else CheckStatus.FAIL,
            measured=snr_db,
            limit=target_snr,
            margin=margin,
            units="dB",
            worst_freq_hz=freq_hz,
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"Achievable SNR={snr_db:.2f} dB vs target {target_snr:.2f} dB "
                f"(FSPL={fspl:.2f} dB, C={capacity_bps/1e6:.2f} Mbps)."
            ),
            remediation_hint=(
                None
                if passed
                else "Increase EIRP, antenna gain, or reduce bandwidth / noise figure / range."
            ),
            details=details,
        )


# --- microstrip_mode ---

def compute_microstrip_eps_eff(w_over_h: float, er: float) -> float:
    """Hammerstad-Jensen static effective relative permittivity eps_eff for microstrip."""
    if w_over_h <= 0.0 or er < 1.0:
        raise ValueError("Require w/h > 0 and er >= 1.")
    base = 0.5 * (er + 1.0) + 0.5 * (er - 1.0) / math.sqrt(1.0 + 12.0 / w_over_h)
    if w_over_h < 1.0:
        base += 0.5 * (er - 1.0) * 0.04 * (1.0 - w_over_h) ** 2
    return float(base)


def compute_microstrip_higher_mode_cutoffs_hz(
    w_m: float, h_m: float, er: float
) -> tuple[float, float]:
    """Return (f_transverse_hz, f_te1_surface_wave_hz)."""
    f_t = _C0 / (2.0 * math.sqrt(er) * (w_m + 0.4 * h_m))
    f_te1 = _C0 / (4.0 * h_m * math.sqrt(max(er - 1.0, 1e-12))) if er > 1.0 else math.inf
    return float(f_t), float(f_te1)


class MicrostripModeRule:
    """B21 (Tier 2): Guard quasi-TEM microstrip operation below transverse/surface-wave modes."""

    rule_id = "bounds.microstrip_dispersion_mode"
    provenance = "Hammerstad & Jensen (IMS 1980); D. M. Pozar, Microwave Engineering, §3.8."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        for key in ("freq_max", "trace_width", "substrate_height", "er"):
            if config.get(key) is None:
                return False, [], f"Missing required {key!r}."
        return True, ["quasi_tem_microstrip == True"], ""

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

        f_max = parse_frequency_hz(config["freq_max"])
        w_m = parse_length_m(config["trace_width"])
        h_m = parse_length_m(config["substrate_height"])
        er = parse_dimensionless(config["er"])
        eps_eff = compute_microstrip_eps_eff(w_m / h_m, er)
        f_t, f_te1 = compute_microstrip_higher_mode_cutoffs_hz(w_m, h_m, er)
        f_lim = min(f_t, f_te1)
        margin_ghz = (f_lim - f_max) / 1e9
        passed = f_max < f_lim
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.PASS if passed else CheckStatus.FAIL,
            measured=f_max / 1e9,
            limit=f_lim / 1e9,
            margin=margin_ghz,
            units="GHz",
            worst_freq_hz=f_max,
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"Microstrip eps_eff={eps_eff:.3f}, f_max={f_max/1e9:.2f} GHz vs "
                f"min higher-mode cutoff={f_lim/1e9:.2f} GHz "
                f"(f_T={f_t/1e9:.2f}, f_TE1={f_te1/1e9:.2f} GHz)."
            ),
            remediation_hint=(
                None
                if passed
                else "Use thinner substrate (smaller h), lower er, or switch to CPWG / stripline."
            ),
            details={
                "eps_eff": eps_eff,
                "f_transverse_ghz": f_t / 1e9,
                "f_te1_surface_ghz": f_te1 / 1e9 if math.isfinite(f_te1) else None,
            },
        )


# --- mimo_capacity ---

def compute_mimo_jensen_upper_bound_bps(
    bandwidth_hz: float, snr_db: float, n_tx: int, n_rx: int, frob_norm_sq: float | None = None
) -> float:
    """Jensen upper bound C <= B * r * log2(1 + (SNR / N_tx) * (||H||_F^2 / r))."""
    r = min(n_tx, n_rx)
    h_sq = float(n_tx * n_rx) if frob_norm_sq is None else float(frob_norm_sq)
    snr_lin = 10.0 ** (snr_db / 10.0)
    return float(bandwidth_hz * r * math.log2(1.0 + (snr_lin / n_tx) * (h_sq / r)))


def compute_mimo_svd_capacity_bps(
    bandwidth_hz: float, snr_db: float, singular_values: list[float], n_tx: int
) -> float:
    """Exact equal-power Foschini-Telatar MIMO capacity from channel singular values."""
    snr_lin = 10.0 ** (snr_db / 10.0)
    return float(
        bandwidth_hz * sum(math.log2(1.0 + (snr_lin / n_tx) * (sv * sv)) for sv in singular_values)
    )


class MimoCapacitySvdRule:
    """B25 (Tier 1): Enforce exact Foschini-Telatar / Jensen MIMO spectral efficiency ceiling."""

    rule_id = "bounds.mimo_capacity_svd"
    provenance = "I. E. Telatar, Eur. Trans. Telecomm., 1999; Foschini & Gans, 1998."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        for key in ("bandwidth", "snr_db", "n_tx", "n_rx", "target_rate_bps"):
            if config.get(key) is None:
                return False, [], f"Missing required {key!r}."
        return True, ["equal_power_gaussian_inputs == True"], ""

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

        bw_hz = parse_frequency_hz(config["bandwidth"])
        snr_db = parse_db(config["snr_db"])
        n_tx = int(config["n_tx"])
        n_rx = int(config["n_rx"])
        target_bps = float(config["target_rate_bps"])

        if config.get("singular_values") is not None:
            sv = [float(x) for x in config["singular_values"]]
            cap_bps = compute_mimo_svd_capacity_bps(bw_hz, snr_db, sv, n_tx)
            frob_sq = float(np.sum(np.square(sv)))
        else:
            frob_sq = (
                float(config["frob_norm_sq"])
                if config.get("frob_norm_sq") is not None
                else float(n_tx * n_rx)
            )
            cap_bps = compute_mimo_jensen_upper_bound_bps(bw_hz, snr_db, n_tx, n_rx, frob_sq)

        margin_mbps = (cap_bps - target_bps) / 1e6
        passed = cap_bps >= target_bps
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.PASS if passed else CheckStatus.FAIL,
            measured=target_bps / 1e6,
            limit=cap_bps / 1e6,
            margin=margin_mbps,
            units="Mbps",
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"{n_tx}x{n_rx} MIMO target {target_bps/1e6:.2f} Mbps vs "
                f"ceiling {cap_bps/1e6:.2f} Mbps (SNR={snr_db:.1f} dB)."
            ),
            details={"capacity_mbps": cap_bps / 1e6, "frob_norm_sq": frob_sq},
        )


# --- multisection_transformer ---

def compute_multisection_max_fbw(
    z0_ohm: float,
    zl_ohm: float,
    n_sections: int,
    max_gamma: float,
    *,
    prototype: str = "chebyshev",
) -> float:
    """Exact theoretical maximum fractional bandwidth FBW = Δf/f0 (Pozar §5.5–§5.6).

    For N=1 returns the exact single-section quarter-wave transformer identity (Eq. 5.47).
    For N>=2 returns the Binomial (Eq. 5.56) or Chebyshev equiripple (Eq. 5.63) bound.
    Returns values in [0.0, 2.0].
    """
    if z0_ohm <= 0.0 or zl_ohm <= 0.0 or n_sections < 1:
        raise ValueError("Require z0_ohm > 0, zl_ohm > 0, n_sections >= 1.")
    if not (0.0 < max_gamma < 1.0):
        raise ValueError("Require 0 < max_gamma < 1.")
    if math.isclose(z0_ohm, zl_ohm, rel_tol=1e-12):
        return 2.0

    proto = prototype.lower()
    if n_sections == 1:
        ratio = (max_gamma / math.sqrt(1.0 - max_gamma**2)) * (
            2.0 * math.sqrt(z0_ohm * zl_ohm) / abs(zl_ohm - z0_ohm)
        )
        if ratio >= 1.0:
            return 2.0
        theta_m = math.acos(max(-1.0, min(1.0, ratio)))
        return float(max(0.0, 2.0 - (4.0 / math.pi) * theta_m))

    ln_ratio = abs(math.log(zl_ohm / z0_ohm))
    if proto == "binomial":
        # Pozar Eq. (5.56): Gamma(theta) = 2^(-N-1) * ln(ZL/Z0) * (2 cos theta)^N
        #                = 0.5 * ln(ZL/Z0) * cos^N(theta).
        a_coeff = (2.0 ** (-(n_sections + 1))) * ln_ratio
        if a_coeff <= 0.0:
            return 2.0
        cos_theta = 0.5 * ((max_gamma / a_coeff) ** (1.0 / n_sections))
        if cos_theta >= 1.0:
            return 2.0
        theta_m = math.acos(max(-1.0, min(1.0, cos_theta)))
        return float(max(0.0, 2.0 - (4.0 / math.pi) * theta_m))

    # Chebyshev equiripple transformer (Pozar §5.6)
    arg = ln_ratio / (2.0 * max_gamma)
    if arg <= 1.0:
        return 2.0
    sec_theta = math.cosh(math.acosh(arg) / n_sections)
    cos_theta = 1.0 / sec_theta
    theta_m = math.acos(max(-1.0, min(1.0, cos_theta)))
    return float(max(0.0, 2.0 - (4.0 / math.pi) * theta_m))


class MultisectionTransformerRule:
    """B29 (Tier 2): Max fractional bandwidth of N-section Binomial/Chebyshev transformer."""

    rule_id = "bounds.multisection_transformer"
    provenance = "D. M. Pozar, Microwave Engineering, 4th Ed., §5.4–§5.6 (Eq. 5.47, 5.56, 5.63)."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        for key in ("z0_ohm", "zl_ohm", "n_sections", "target_fbw"):
            if config.get(key) is None:
                return False, [], f"Missing required {key!r}."
        if config.get("target_s11_db") is None and config.get("max_gamma") is None:
            return False, [], "Provide 'target_s11_db' or 'max_gamma'."
        proto = str(config.get("prototype", "chebyshev")).lower()
        if proto not in ("chebyshev", "binomial"):
            return False, [], f"Unsupported prototype {proto!r}; use 'chebyshev' or 'binomial'."
        return (
            True,
            ["real_frequency_independent_load == True", f"prototype == {proto}"],
            "",
        )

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

        z0 = parse_impedance_ohm(config["z0_ohm"])
        zl = parse_impedance_ohm(config["zl_ohm"])
        n_sec = int(parse_dimensionless(config["n_sections"]))
        proto = str(config.get("prototype", "chebyshev")).lower()
        target_fbw = parse_dimensionless(config["target_fbw"])
        if config.get("max_gamma") is not None:
            gamma_m = parse_dimensionless(config["max_gamma"])
        else:
            s11_db = parse_db(config["target_s11_db"])
            gamma_m = 10.0 ** (-abs(s11_db) / 20.0)
        if n_sec < 1 or not (0.0 < gamma_m < 1.0) or z0 <= 0.0 or zl <= 0.0:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.CONDITIONAL_BOUND,
                status=CheckStatus.OUT_OF_SCOPE,
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message="Abstained: require z0, zl > 0, n_sections >= 1, 0 < max_gamma < 1.",
            )

        max_fbw = compute_multisection_max_fbw(z0, zl, n_sec, gamma_m, prototype=proto)
        margin = max_fbw - target_fbw
        passed = margin >= 0.0
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.PASS if passed else CheckStatus.FAIL,
            measured=target_fbw,
            limit=max_fbw,
            margin=margin,
            units="FBW",
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"{n_sec}-section {proto} ({z0:g}->{zl:g} Ohm, |Γ|≤{gamma_m:.4f}) "
                f"max FBW={max_fbw * 100:.2f}% vs target {target_fbw * 100:.2f}%."
            ),
            remediation_hint=(
                None
                if passed
                else (
                    "Increase n_sections, switch binomial->chebyshev, or relax target_s11_db."
                )
            ),
            details={"max_fbw": max_fbw, "max_gamma": gamma_m, "n_sections": n_sec},
        )


# --- p1db_iip3 ---

EXACT_CUBIC_IIP3_MINUS_IP1DB_DB: float = float(
    10.0 * math.log10(1.0 / (1.0 - 10.0 ** (-1.0 / 20.0)))
)


def compute_cubic_iip3_from_p1db_dbm(ip1db_dbm: float) -> float:
    """Exact theoretical IIP3 (dBm) for a memoryless compressive cubic device."""
    return float(ip1db_dbm + EXACT_CUBIC_IIP3_MINUS_IP1DB_DB)


class P1dbIip3CubicRule:
    """B40 (Tier 3): Check consistency between IP1dB and IIP3 under memoryless cubic model."""

    rule_id = "bounds.p1db_iip3_cubic_relation"
    provenance = "B. Razavi, RF Microelectronics, 2nd Ed., §2.2.3 (exact 9.6357 dB cubic relation)."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        if config.get("memoryless_cubic_compressive") is not True:
            return (
                False,
                [],
                "Declare 'memoryless_cubic_compressive: true' "
                "(high-order/Doherty/memory PAs may deviate).",
            )
        for key in ("ip1db_dbm", "iip3_dbm"):
            if config.get(key) is None:
                return False, [], f"Missing required {key!r}."
        return True, ["memoryless_cubic_compressive == True"], ""

    def evaluate(self, spec: ContractSpec, config: dict[str, Any], base_dir: Path) -> CheckResult:
        ok, assumptions, reason = self.check_preconditions(spec, config, base_dir)
        if not ok:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.MODEL_BENCHMARK,
                status=CheckStatus.OUT_OF_SCOPE,
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=f"Abstained: {reason}",
            )

        ip1db = parse_power_dbm(config["ip1db_dbm"])
        iip3 = parse_power_dbm(config["iip3_dbm"])
        tol_db = abs(parse_dimensionless(config.get("tol_db", 1.5)))
        delta_db = iip3 - ip1db
        err_db = abs(delta_db - EXACT_CUBIC_IIP3_MINUS_IP1DB_DB)
        margin = tol_db - err_db
        passed = margin >= 0.0
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.MODEL_BENCHMARK,
            status=CheckStatus.PASS if passed else CheckStatus.FAIL,
            measured=delta_db,
            limit=EXACT_CUBIC_IIP3_MINUS_IP1DB_DB,
            margin=margin,
            units="dB",
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"IIP3 - IP1dB = {delta_db:.2f} dB vs ideal cubic "
                f"{EXACT_CUBIC_IIP3_MINUS_IP1DB_DB:.2f} dB "
                f"(|err|={err_db:.2f} dB, tol={tol_db:.2f} dB)."
            ),
            remediation_hint=(
                None
                if passed
                else (
                    "Verify two-tone backoff, thermal memory effects, or 5th-order expansion."
                )
            ),
            details={"delta_db": delta_db, "ideal_delta_db": EXACT_CUBIC_IIP3_MINUS_IP1DB_DB},
        )


# --- pa_efficiency ---

def compute_pa_drain_efficiency_ceiling(
    pa_mode: str, *, conduction_angle_rad: float | None = None
) -> float:
    """Return ideal zero-knee drain efficiency ceiling in (0, 1]."""
    mode = pa_mode.strip().lower()
    if mode == "class_a":
        return 0.50
    if mode == "class_b":
        return float(math.pi / 4.0)  # 0.785398...
    if mode == "class_f_3rd":
        return 0.75
    if mode in ("class_f_ideal", "class_e", "class_e_f", "switching"):
        return 1.0
    if conduction_angle_rad is not None:
        # Half conduction angle theta in (0, pi]
        theta = conduction_angle_rad
        if not (0.0 < theta <= math.pi):
            raise ValueError(f"Half conduction angle must be in (0, pi], got {theta}")
        if theta < 1e-3:
            return 1.0
        num = 2.0 * theta - math.sin(2.0 * theta)
        den = 4.0 * (math.sin(theta) - theta * math.cos(theta))
        return float(num / den)
    raise ValueError(f"Unsupported pa_mode: {pa_mode!r}")


class PaEfficiencyRule:
    """B12: Ideal Fourier waveform drain-efficiency and PAE ceiling per PA class."""

    rule_id = "bounds.pa_efficiency"
    provenance = (
        "F. H. Raab, IEEE TMTT, 2001; "
        "P. Colantonio et al., High Efficiency RF and Microwave Solid State PAs."
    )

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        assumptions: list[str] = []
        if not config.get("pa_mode"):
            return (
                False,
                assumptions,
                "Missing explicit 'pa_mode' (e.g. class_a, class_b, class_f_3rd).",
            )
        if config.get("target_drain_efficiency") is None and config.get("target_pae") is None:
            return False, assumptions, "Provide 'target_drain_efficiency' or 'target_pae'."
        assumptions.append(f"pa_mode == {config['pa_mode']}")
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

        mode = str(config["pa_mode"])
        theta_rad = (
            math.radians(float(config["half_conduction_angle_deg"]))
            if config.get("half_conduction_angle_deg") is not None
            else None
        )
        try:
            eta_max = compute_pa_drain_efficiency_ceiling(mode, conduction_angle_rad=theta_rad)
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

        if config.get("target_pae") is not None:
            if config.get("large_signal_gain_db") is None:
                return CheckResult(
                    rule_id=self.rule_id,
                    category="bound",
                    tier=VerdictTier.CONDITIONAL_BOUND,
                    status=CheckStatus.OUT_OF_SCOPE,
                    assumptions_checked=assumptions,
                    provenance=self.provenance,
                    message="Abstained: PAE bound requires explicit 'large_signal_gain_db'.",
                )
            g_lin = db_to_linear_power(parse_db(config["large_signal_gain_db"]))
            limit = max(0.0, eta_max * (1.0 - 1.0 / g_lin))
            raw_eff = config["target_pae"]
            metric_name = "PAE"
        else:
            limit = eta_max
            raw_eff = config["target_drain_efficiency"]
            metric_name = "drain_efficiency"

        try:
            measured = parse_efficiency_ratio(raw_eff)
        except ValueError as exc:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.FAIL,
                limit=1.0,
                units="ratio",
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=str(exc),
            )

        margin = limit - measured
        passed = margin >= 0.0
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.PASS if passed else CheckStatus.FAIL,
            measured=measured,
            limit=limit,
            margin=margin,
            units="ratio",
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"PA ({mode}) target {metric_name}={measured*100:.1f}% vs ideal ceiling "
                f"{limit*100:.1f}% (margin={margin*100:+.1f}%)."
            ),
            remediation_hint=(
                None
                if passed
                else (
                    f"Target {metric_name} exceeds the ideal {mode} Fourier waveform ceiling. "
                    "Add harmonic terminations (Class F/E/J) or relax the efficiency target."
                )
            ),
        )


# --- pa_thermal ---

def compute_pa_junction_temp_c(
    p_out_w: float,
    pae: float,
    r_th_c_per_w: float,
    t_ambient_c: float,
    *,
    large_signal_gain_db: float = 15.0,
    duty_cycle: float = 1.0,
) -> tuple[float, float]:
    """Return exact (p_diss_avg_w, t_junction_c) from energy conservation."""
    if (
        p_out_w <= 0.0
        or not (0.0 < pae < 1.0)
        or r_th_c_per_w <= 0.0
        or not (0.0 < duty_cycle <= 1.0)
    ):
        raise ValueError("Invalid PA thermal parameters.")
    g_lin = max(10.0 ** (large_signal_gain_db / 10.0), 1.0001)
    p_diss_peak = p_out_w * (1.0 - 1.0 / g_lin) * (1.0 / pae - 1.0)
    p_diss_avg = duty_cycle * p_diss_peak
    t_j = t_ambient_c + p_diss_avg * r_th_c_per_w
    return float(p_diss_avg), float(t_j)


class PaThermalJunctionRule:
    """B36 (Tier 1): Enforce exact thermal junction ceiling from RF power, PAE, and R_th."""

    rule_id = "bounds.pa_thermal_junction"
    provenance = "S. C. Cripps, RF Power Amplifiers for Wireless Communications; thermal Ohm's law."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        if config.get("p_out_w") is None and config.get("p_out_dbm") is None:
            return False, [], "Provide 'p_out_w' or 'p_out_dbm'."
        for key in ("pae", "r_th_c_per_w", "t_ambient_c", "t_j_max_c"):
            if config.get(key) is None:
                return False, [], f"Missing required {key!r}."
        return True, ["steady_state_thermal_balance == True"], ""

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

        if config.get("p_out_w") is not None:
            p_out_w = parse_dimensionless(config["p_out_w"])
        else:
            p_out_w = 10.0 ** ((parse_power_dbm(config["p_out_dbm"]) - 30.0) / 10.0)
        try:
            pae = parse_efficiency_ratio(config["pae"])
        except ValueError as exc:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.FAIL,
                limit=1.0,
                units="ratio",
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=str(exc),
            )
        r_th = parse_dimensionless(config["r_th_c_per_w"])
        t_amb = parse_dimensionless(config["t_ambient_c"])
        t_j_max = parse_dimensionless(config["t_j_max_c"])
        gain_db = parse_db(config.get("gain_db", 15.0))
        duty = parse_dimensionless(config.get("duty_cycle", 1.0))
        if not (0.0 < pae < 1.0) or p_out_w <= 0.0 or r_th <= 0.0 or not (0.0 < duty <= 1.0):
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.CONDITIONAL_BOUND,
                status=CheckStatus.OUT_OF_SCOPE,
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message="Abstained: require p_out > 0, 0 < pae < 1, r_th > 0, 0 < duty_cycle <= 1.",
            )

        p_diss, t_j = compute_pa_junction_temp_c(
            p_out_w, pae, r_th, t_amb, large_signal_gain_db=gain_db, duty_cycle=duty
        )
        margin = t_j_max - t_j
        passed = margin >= 0.0
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.PASS if passed else CheckStatus.FAIL,
            measured=t_j,
            limit=t_j_max,
            margin=margin,
            units="C",
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"PA junction Tj={t_j:.1f} C (Pdiss={p_diss:.2f} W, PAE={pae * 100:.1f}%) "
                f"vs limit {t_j_max:.1f} C."
            ),
            remediation_hint=(
                None
                if passed
                else (
                    "Improve PAE, lower R_th (heatsink/GaN-on-SiC), reduce duty, or back off P_out."
                )
            ),
            details={"p_diss_w": p_diss, "t_junction_c": t_j, "p_out_w": p_out_w},
        )


# --- phase_noise_jitter ---

def compute_leeson_phase_noise_dbc_hz(
    f0_hz: float,
    offset_hz: float,
    q_loaded: float,
    p_sig_dbm: float,
    *,
    nf_db: float = 3.0,
    temp_k: float = 290.0,
) -> float:
    """Leeson (1966) thermal/Q-limited SSB phase noise floor in dBc/Hz."""
    f_lin = db_to_linear_power(nf_db)
    p_sig_w = 10.0 ** ((p_sig_dbm - 30.0) / 10.0)
    term = (f_lin * _K_BOLTZMANN * temp_k) / (2.0 * p_sig_w)
    mult = 1.0 + (f0_hz / (2.0 * q_loaded * offset_hz)) ** 2
    return float(10.0 * math.log10(max(term * mult, 1e-30)))


def integrate_phase_noise_to_jitter_s(
    f0_hz: float, offsets_hz: list[float], dbc_per_hz: list[float]
) -> float:
    """Exact piecewise power-law (log-log) integration from SSB L(f) [dBc/Hz] to RMS jitter [s]."""
    f_arr = np.asarray(offsets_hz, dtype=np.float64)
    l_lin = 10.0 ** (np.asarray(dbc_per_hz, dtype=np.float64) / 10.0)
    if f_arr.size < 2 or f0_hz <= 0.0:
        return 0.0
    integral = 0.0
    for i in range(f_arr.size - 1):
        f_a, f_b = float(f_arr[i]), float(f_arr[i + 1])
        l_a, l_b = float(l_lin[i]), float(l_lin[i + 1])
        if f_b <= f_a:
            continue
        if f_a <= 0.0 or l_a <= 0.0 or l_b <= 0.0:
            integral += 0.5 * (l_a + l_b) * (f_b - f_a)
            continue
        log_f = math.log(f_b / f_a)
        slope = math.log(l_b / l_a) / log_f
        p = slope + 1.0
        if abs(p * log_f) < 1e-6:
            integral += l_a * f_a * log_f * (1.0 + 0.5 * p * log_f)
        else:
            integral += l_a * f_a * math.expm1(p * log_f) / p
    area_rad2 = 2.0 * max(integral, 0.0)
    return float(math.sqrt(area_rad2) / (2.0 * math.pi * f0_hz))


class PhaseNoiseLeesonJitterRule:
    """B22: Leeson oscillator SSB phase-noise floor and RMS jitter lower bound."""

    rule_id = "bounds.phase_noise_leeson_jitter"
    provenance = "D. B. Leeson, Proc. IEEE, Feb. 1966; IEEE Std 1139."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        has_leeson = all(
            config.get(k) is not None
            for k in ("f0", "offset_freq", "q_loaded", "p_sig_dbm", "target_pn_dbc_hz")
        )
        has_jitter = all(
            config.get(k) is not None
            for k in ("f0", "offsets_hz", "dbc_per_hz", "max_jitter")
        )
        if not (has_leeson or has_jitter):
            return (
                False,
                [],
                "Provide Leeson fields (f0, offset_freq, q_loaded, p_sig_dbm, target_pn_dbc_hz) "
                "or jitter fields (f0, offsets_hz, dbc_per_hz, max_jitter).",
            )
        return True, ["leeson_linear_region == True"], ""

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

        f0 = parse_frequency_hz(config["f0"])
        if config.get("max_jitter") is not None:
            j_s = integrate_phase_noise_to_jitter_s(
                f0, list(config["offsets_hz"]), list(config["dbc_per_hz"])
            )
            j_lim = parse_time_s(config["max_jitter"])
            margin_fs = (j_lim - j_s) * 1e15
            passed = j_s <= j_lim
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.PASS if passed else CheckStatus.FAIL,
                measured=j_s * 1e15,
                limit=j_lim * 1e15,
                margin=margin_fs,
                units="fs",
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=f"Integrated RMS jitter = {j_s*1e15:.2f} fs vs limit {j_lim*1e15:.2f} fs.",
            )

        fm = parse_frequency_hz(config["offset_freq"])
        q_l = float(config["q_loaded"])
        p_sig = parse_power_dbm(config["p_sig_dbm"])
        nf_db = parse_db(config.get("nf_db", 3.0))
        if nf_db < 0.0:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.FAIL,
                measured=nf_db,
                limit=0.0,
                margin=nf_db,
                units="dB",
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=(
                    f"HARD_VIOLATION: negative noise figure nf_db={nf_db:g} dB violates "
                    "Leeson's thermal noise bound (NF >= 0 dB)."
                ),
            )
        if q_l <= 0.0 or f0 <= 0.0 or fm <= 0.0:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.CONDITIONAL_BOUND,
                status=CheckStatus.OUT_OF_SCOPE,
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message="Abstained: require f0 > 0, offset_freq > 0, and q_loaded > 0.",
            )
        pn_floor = compute_leeson_phase_noise_dbc_hz(f0, fm, q_l, p_sig, nf_db=nf_db)
        target_pn = parse_dbc_hz(config["target_pn_dbc_hz"])
        margin = target_pn - pn_floor
        passed = margin >= 0.0
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.PASS if passed else CheckStatus.FAIL,
            measured=target_pn,
            limit=pn_floor,
            margin=margin,
            units="dBc/Hz",
            worst_freq_hz=fm,
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"Leeson floor at {fm/1e3:.1f} kHz offset = {pn_floor:.2f} dBc/Hz "
                f"vs target {target_pn:.2f} dBc/Hz."
            ),
            remediation_hint=(
                None
                if passed
                else "Increase resonator loaded Q_L, oscillation signal power, or lower device NF."
            ),
        )


# --- power_breakdown ---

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


# --- radar_range ---

def compute_radar_rx_power_dbm(
    freq_hz: float,
    range_m: float,
    tx_power_dbm: float,
    gt_dbi: float,
    gr_dbi: float,
    rcs_m2: float,
    *,
    losses_db: float = 0.0,
) -> float:
    """Exact monostatic radar equation received power in dBm."""
    if freq_hz <= 0.0 or range_m <= 0.0:
        raise ValueError("freq_hz and range_m must be strictly positive.")
    lam = _C0 / freq_hz
    pt_w = 10.0 ** ((tx_power_dbm - 30.0) / 10.0)
    gt = 10.0 ** (gt_dbi / 10.0)
    gr = 10.0 ** (gr_dbi / 10.0)
    loss = 10.0 ** (losses_db / 10.0)
    pr_w = (pt_w * gt * gr * lam * lam * rcs_m2) / (((4.0 * math.pi) ** 3) * (range_m**4) * loss)
    return float(10.0 * math.log10(max(pr_w, 1e-30)) + 30.0)


class RadarRangeEquationRule:
    """B24 (Tier 1): Enforce exact monostatic radar received-power and SNR ceilings."""

    rule_id = "bounds.radar_range_equation"
    provenance = "M. I. Skolnik, Radar Handbook, 3rd Ed., Ch. 1; Pozar §14.1."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        for key in ("freq", "range", "tx_power_dbm", "rcs_m2", "bandwidth", "target_snr_db"):
            if config.get(key) is None:
                return False, [], f"Missing required {key!r}."
        return True, ["monostatic_free_space == True"], ""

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

        freq_hz = parse_frequency_hz(config["freq"])
        rng_m = parse_length_m(config["range"])
        tx_dbm = parse_power_dbm(config["tx_power_dbm"])
        gt = parse_gain_dbi(config.get("tx_gain_dbi", 0.0))
        gr = parse_gain_dbi(config.get("rx_gain_dbi", gt))
        rcs = float(config["rcs_m2"])
        bw_hz = parse_frequency_hz(config["bandwidth"])
        nf_db = parse_db(config.get("rx_nf_db", 0.0))
        losses_db = parse_db(config.get("losses_db", 0.0))
        temp_k = float(config.get("temp_k", 290.0))
        if nf_db < 0.0:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.FAIL,
                measured=nf_db,
                limit=0.0,
                margin=nf_db,
                units="dB",
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=f"HARD_VIOLATION: negative rx_nf_db={nf_db:g} dB (require >= 0 dB).",
            )

        pr_dbm = compute_radar_rx_power_dbm(
            freq_hz, rng_m, tx_dbm, gt, gr, rcs, losses_db=losses_db
        )
        n_dbm = 10.0 * math.log10(_K_BOLTZMANN * temp_k * bw_hz * 1e3) + nf_db
        snr_db = pr_dbm - n_dbm
        tgt_snr = parse_db(config["target_snr_db"])
        margin = snr_db - tgt_snr
        passed = margin >= 0.0
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.PASS if passed else CheckStatus.FAIL,
            measured=snr_db,
            limit=tgt_snr,
            margin=margin,
            units="dB",
            worst_freq_hz=freq_hz,
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"Radar SNR={snr_db:.2f} dB vs target {tgt_snr:.2f} dB "
                f"(P_r={pr_dbm:.2f} dBm, N={n_dbm:.2f} dBm, R={rng_m/1e3:.2f} km)."
            ),
            remediation_hint=(
                None
                if passed
                else "Increase transmit power, antenna gain, integration time, or reduce range."
            ),
            details={"rx_power_dbm": pr_dbm, "noise_floor_dbm": n_dbm},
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


# --- skin_effect_loss ---

_ALPHA_D_DB_COEFF = 20.0 * math.pi / math.log(10.0)


def compute_dielectric_loss_db_per_m(
    freq_hz: float, er_eff: float, tan_delta: float
) -> float:
    """Plane-wave / TEM dielectric attenuation constant alpha_d in dB/m."""
    if freq_hz <= 0.0 or er_eff <= 0.0:
        raise ValueError("freq_hz and er_eff must be strictly positive.")
    lam0 = _C0 / freq_hz
    return float(_ALPHA_D_DB_COEFF * math.sqrt(er_eff) * tan_delta / lam0)


def compute_hammerstad_roughness_factor(
    freq_hz: float, rms_roughness_m: float, sigma_s_per_m: float = 5.8e7
) -> float:
    """Hammerstad-Jensen surface roughness loss multiplier K_SR >= 1."""
    if rms_roughness_m <= 0.0:
        return 1.0
    if freq_hz <= 0.0 or sigma_s_per_m <= 0.0:
        raise ValueError("freq_hz and sigma_s_per_m must be strictly positive.")
    delta_s = 1.0 / math.sqrt(math.pi * freq_hz * _MU0 * sigma_s_per_m)
    return float(1.0 + (2.0 / math.pi) * math.atan(1.4 * (rms_roughness_m / delta_s) ** 2))


def compute_skin_depth_m(freq_hz: float, sigma_s_per_m: float = 5.8e7) -> float:
    """Conductor skin depth delta_s in meters."""
    if freq_hz <= 0.0 or sigma_s_per_m <= 0.0:
        raise ValueError("freq_hz and sigma_s_per_m must be strictly positive.")
    return float(1.0 / math.sqrt(math.pi * freq_hz * _MU0 * sigma_s_per_m))


class SkinEffectLossRule:
    """B15: Lower bound on passive PCB/interconnect insertion loss from dielectric & skin loss."""

    rule_id = "bounds.skin_effect_loss"
    provenance = "D. M. Pozar, Microwave Engineering, §2.7 & §3.8; Hammerstad & Jensen (IMS 1980)."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = base_dir
        assumptions: list[str] = []
        if not spec.device.passive:
            return False, assumptions, "device.passive is False."
        assumptions.append("device.passive == True")
        for key in ("freq", "length", "er_eff", "tan_delta", "max_loss_db"):
            if config.get(key) is None:
                return False, assumptions, f"Missing required parameter {key!r}."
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

        freq_hz = parse_frequency_hz(config["freq"])
        length_m = parse_length_m(config["length"])
        er_eff = parse_dimensionless(config["er_eff"])
        tan_d = parse_dimensionless(config["tan_delta"])
        max_loss_db = abs(parse_db(config["max_loss_db"]))

        alpha_d = compute_dielectric_loss_db_per_m(freq_hz, er_eff, tan_d)
        loss_diel_db = alpha_d * length_m

        # Optional conductor skin-effect loss estimate if width & z0 are declared.
        loss_cond_db = 0.0
        k_sr = 1.0
        sigma = float(config.get("sigma_s_per_m", 5.8e7))
        rq = parse_length_m(config["rms_roughness"]) if config.get("rms_roughness") else 0.0
        delta_s = compute_skin_depth_m(freq_hz, sigma)
        if config.get("trace_width") is not None and config.get("z0") is not None:
            width_m = parse_length_m(config["trace_width"])
            z0 = float(config["z0"])
            r_s = 1.0 / (sigma * delta_s)
            k_sr = compute_hammerstad_roughness_factor(freq_hz, rq, sigma)
            alpha_c_np = (r_s / (z0 * width_m)) * k_sr
            loss_cond_db = float(8.685889638 * alpha_c_np * length_m)

        min_total_loss_db = loss_diel_db + loss_cond_db
        margin = max_loss_db - min_total_loss_db
        passed = margin >= 0.0
        tier = (
            VerdictTier.MODEL_BENCHMARK
            if config.get("trace_width") is not None
            else VerdictTier.CONDITIONAL_BOUND
        )
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=tier,
            status=CheckStatus.PASS if passed else CheckStatus.FAIL,
            measured=min_total_loss_db,
            limit=max_loss_db,
            margin=margin,
            units="dB",
            worst_freq_hz=freq_hz,
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"Minimum causal trace loss = {min_total_loss_db:.3f} dB "
                f"(diel={loss_diel_db:.3f} dB, cond={loss_cond_db:.3f} dB, "
                f"K_SR={k_sr:.2f}) vs budget {max_loss_db:.3f} dB."
            ),
            remediation_hint=(
                None
                if passed
                else (
                    "Reduce trace length, choose lower tan_delta laminate, widen trace, "
                    "or use smoother copper foil."
                )
            ),
            details={
                "loss_dielectric_db": loss_diel_db,
                "loss_conductor_db": loss_cond_db,
                "skin_depth_um": delta_s * 1e6,
                "roughness_factor": k_sr,
            },
        )


# --- thermal_mds ---

_K_B = 1.380649e-23


def compute_mds_sensitivity_dbm(
    bandwidth_hz: float,
    nf_db: float,
    snr_min_db: float,
    *,
    temp_k: float = 290.0,
) -> float:
    """Exact IEEE receiver noise floor P_sens = 10log10(k*(T_s + (F-1)*290)*B*1e3) + SNR_min."""
    if bandwidth_hz <= 0.0 or temp_k <= 0.0:
        raise ValueError("bandwidth_hz and temp_k must be strictly positive.")
    f_lin = 10.0 ** (nf_db / 10.0)
    t_eff = temp_k + (f_lin - 1.0) * 290.0
    if t_eff <= 0.0:
        raise ValueError("Effective noise temperature must be strictly positive.")
    noise_dbm = 10.0 * math.log10(_K_B * t_eff * bandwidth_hz * 1e3)
    return float(noise_dbm + snr_min_db)


class ThermalMdsSensitivityRule:
    """B38 (Tier 1): Exact thermal kTB + NF + SNR receiver sensitivity lower bound."""

    rule_id = "bounds.thermal_mds_sensitivity"
    provenance = "IEEE Std 145/100; D. M. Pozar, Microwave Engineering, 4th Ed., §10.1."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        for key in ("bandwidth", "nf_db", "target_sensitivity_dbm"):
            if config.get(key) is None:
                return False, [], f"Missing required {key!r}."
        return True, ["matched_thermal_noise_floor == True"], ""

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

        bw_hz = parse_frequency_hz(config["bandwidth"])
        nf_db = parse_db(config["nf_db"])
        snr_min_db = parse_db(config.get("snr_min_db", 0.0))
        temp_k = parse_dimensionless(config.get("temp_k", 290.0))
        target_dbm = parse_power_dbm(config["target_sensitivity_dbm"])
        if nf_db < 0.0:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.FAIL,
                measured=nf_db,
                limit=0.0,
                margin=nf_db,
                units="dB",
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=(
                    f"HARD_VIOLATION: negative noise figure nf_db={nf_db:g} dB violates "
                    "the thermodynamic thermal noise floor (F >= 1, NF >= 0 dB)."
                ),
            )
        if bw_hz <= 0.0 or temp_k <= 0.0:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.CONDITIONAL_BOUND,
                status=CheckStatus.OUT_OF_SCOPE,
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message="Abstained: require bandwidth > 0 and temp_k > 0.",
            )

        mds_dbm = compute_mds_sensitivity_dbm(bw_hz, nf_db, snr_min_db, temp_k=temp_k)
        # Sensitivity lower bound: target_dbm >= mds_dbm is feasible.
        margin = target_dbm - mds_dbm
        passed = margin >= 0.0
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.PASS if passed else CheckStatus.FAIL,
            measured=target_dbm,
            limit=mds_dbm,
            margin=margin,
            units="dBm",
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"MDS floor={mds_dbm:.2f} dBm (BW={bw_hz / 1e6:g} MHz, NF={nf_db:g} dB, "
                f"T={temp_k:g} K, SNRmin={snr_min_db:g} dB) vs target {target_dbm:.2f} dBm."
            ),
            remediation_hint=(
                None
                if passed
                else (
                    "Lower receiver NF, narrow BW, add coding gain, or cool the front-end."
                )
            ),
            details={"mds_dbm": mds_dbm, "ktb_dbm": 10.0 * math.log10(_K_B * temp_k * bw_hz * 1e3)},
        )


# --- waveguide_cutoff ---

def compute_rect_wg_cutoff_hz(
    a_m: float, b_m: float, m: int, n: int, *, er: float = 1.0
) -> float:
    """Exact cutoff frequency for rectangular waveguide TE_mn / TM_mn mode."""
    if a_m <= 0.0 or b_m <= 0.0 or er <= 0.0:
        raise ValueError("Waveguide dimensions and er must be strictly positive.")
    return float((_C0 / (2.0 * math.sqrt(er))) * math.sqrt((m / a_m) ** 2 + (n / b_m) ** 2))


def compute_circ_wg_cutoff_hz(
    radius_m: float, n: int, m: int, *, mode_type: str = "TE", er: float = 1.0
) -> float:
    """Exact cutoff frequency for circular waveguide TE_nm (j'_nm) or TM_nm (j_nm)."""
    if radius_m <= 0.0 or m < 1 or n < 0 or er <= 0.0:
        raise ValueError("Invalid circular waveguide parameters.")
    root = (
        float(jnp_zeros(n, m)[m - 1])
        if mode_type.upper() == "TE"
        else float(jn_zeros(n, m)[m - 1])
    )
    return float((_C0 * root) / (2.0 * math.pi * radius_m * math.sqrt(er)))


class WaveguideCutoffRule:
    """B20 (Tier 1): Verify operating frequency lies strictly inside single-mode waveguide band."""

    rule_id = "bounds.waveguide_cutoff_mode"
    provenance = (
        "D. M. Pozar, Microwave Engineering, 4th Ed., §3.3 (Rectangular) & §3.4 (Circular)."
    )

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        geom = str(config.get("geometry", "rectangular")).lower()
        if geom not in ("rectangular", "circular"):
            return (
                False,
                [],
                f"Unsupported waveguide geometry {geom!r} (expected 'rectangular' or 'circular').",
            )
        mode = str(config.get("mode", "single_mode")).lower()
        if mode not in ("single_mode", "shielded_below_cutoff", "below_cutoff"):
            return (
                False,
                [],
                (
                    f"Unsupported waveguide mode {mode!r} "
                    "(expected 'single_mode', 'shielded_below_cutoff', or 'below_cutoff')."
                ),
            )
        freq_val = (
            config.get("freq")
            if config.get("freq") is not None
            else (
                config.get("freq_max")
                if mode in ("shielded_below_cutoff", "below_cutoff")
                else None
            )
        )
        if freq_val is None:
            return False, [], "Missing required 'freq'."
        if geom == "rectangular" and (config.get("a") is None or config.get("b") is None):
            return False, [], "Rectangular waveguide requires 'a' and 'b' dimensions."
        if geom == "circular" and config.get("radius") is None:
            return False, [], "Circular waveguide requires 'radius'."
        return True, [f"geometry == {geom}", f"mode == {mode}"], ""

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

        geom = str(config.get("geometry", "rectangular")).lower()
        mode = str(config.get("mode", "single_mode")).lower()
        is_below_cutoff_mode = mode in ("shielded_below_cutoff", "below_cutoff")
        raw_freq = (
            config["freq"]
            if config.get("freq") is not None
            else config["freq_max"]
        )
        freq_hz = parse_frequency_hz(raw_freq)
        er = parse_dimensionless(config.get("er", 1.0))
        if geom == "rectangular":
            a_m = parse_length_m(config["a"])
            b_m = parse_length_m(config["b"])
            fc_dom = compute_rect_wg_cutoff_hz(a_m, b_m, 1, 0, er=er)
            fc_next = min(
                compute_rect_wg_cutoff_hz(a_m, b_m, 2, 0, er=er),
                compute_rect_wg_cutoff_hz(a_m, b_m, 0, 1, er=er),
            )
            dom_name = "TE10"
        else:
            r_m = parse_length_m(config["radius"])
            fc_dom = compute_circ_wg_cutoff_hz(r_m, 1, 1, mode_type="TE", er=er)
            fc_next = compute_circ_wg_cutoff_hz(r_m, 0, 1, mode_type="TM", er=er)
            dom_name = "TE11"

        if is_below_cutoff_mode:
            passed = freq_hz < fc_dom
            margin_hz = fc_dom - freq_hz
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.PASS if passed else CheckStatus.FAIL,
                measured=freq_hz / 1e9,
                limit=fc_dom / 1e9,
                margin=margin_hz / 1e9,
                units="GHz",
                worst_freq_hz=freq_hz,
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=(
                    f"{geom.title()} WG {dom_name} shielded below-cutoff check: "
                    f"f={freq_hz/1e9:.3f} GHz vs fc={fc_dom/1e9:.3f} GHz."
                ),
                remediation_hint=(
                    None
                    if passed
                    else "Reduce aperture/channel width or height to raise fc above f_max."
                ),
                details={
                    "mode": mode,
                    "fc_dominant_ghz": fc_dom / 1e9,
                    "fc_next_mode_ghz": fc_next / 1e9,
                    "guide_wavelength_mm": None,
                },
            )

        single_mode = fc_dom < freq_hz < fc_next
        margin_hz = min(freq_hz - fc_dom, fc_next - freq_hz)
        lambda_g_mm = (
            (_C0 / math.sqrt(er)) / math.sqrt(freq_hz**2 - fc_dom**2) * 1e3
            if freq_hz > fc_dom
            else None
        )
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.PASS if single_mode else CheckStatus.FAIL,
            measured=freq_hz / 1e9,
            limit=fc_dom / 1e9 if freq_hz <= fc_dom else fc_next / 1e9,
            margin=margin_hz / 1e9,
            units="GHz",
            worst_freq_hz=freq_hz,
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"{geom.title()} WG {dom_name} single-mode window "
                f"[{fc_dom/1e9:.3f}, {fc_next/1e9:.3f}] GHz vs f={freq_hz/1e9:.3f} GHz."
            ),
            remediation_hint=(
                None
                if single_mode
                else (
                    "Frequency is below cutoff (evanescent)"
                    if freq_hz <= fc_dom
                    else "Frequency excites higher-order multimode propagation."
                )
            ),
            details={
                "mode": mode,
                "fc_dominant_ghz": fc_dom / 1e9,
                "fc_next_mode_ghz": fc_next / 1e9,
                "guide_wavelength_mm": lambda_g_mm,
            },
        )


# --- waveguide_loss ---

_NP_TO_DB = 8.685889638065035


def compute_rect_wg_te10_alpha_db_per_m(
    a_m: float,
    b_m: float,
    freq_hz: float,
    *,
    sigma_s_per_m: float = 5.8e7,
    er: float = 1.0,
) -> float:
    """Exact TE10 wall attenuation α_c (dB/m) per Pozar §3.3 Eq. (3.96).

    Returns math.inf for evanescent frequencies f <= f_c,TE10.
    """
    if a_m <= 0.0 or b_m <= 0.0 or sigma_s_per_m <= 0.0 or er <= 0.0 or freq_hz <= 0.0:
        raise ValueError("Waveguide geometry, conductivity, er, and freq must be positive.")
    fc = compute_rect_wg_cutoff_hz(a_m, b_m, 1, 0, er=er)
    if freq_hz <= fc:
        return math.inf
    w = 2.0 * math.pi * freq_hz
    k = w * math.sqrt(er) / _C0
    beta = math.sqrt(max(k**2 - (math.pi / a_m) ** 2, 1e-18))
    rs = math.sqrt(w * _MU0 / (2.0 * sigma_s_per_m))
    eta = _ETA0 / math.sqrt(er)
    alpha_np = (rs / (a_m**3 * b_m * beta * k * eta)) * (2.0 * b_m * math.pi**2 + a_m**3 * k**2)
    return float(alpha_np * _NP_TO_DB)


class WaveguideWallLossRule:
    """B31 (Tier 2): Lower bound on rectangular WG TE10 insertion loss from wall skin loss."""

    rule_id = "bounds.waveguide_wall_loss"
    provenance = "D. M. Pozar, Microwave Engineering, 4th Ed., §3.3, Eq. (3.96)."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        for key in ("a", "b", "freq", "length", "max_loss_db"):
            if config.get(key) is None:
                return False, [], f"Missing required {key!r}."
        a_m = parse_length_m(config["a"])
        b_m = parse_length_m(config["b"])
        freq_hz = parse_frequency_hz(config["freq"])
        er = parse_dimensionless(config.get("er", 1.0))
        fc = compute_rect_wg_cutoff_hz(a_m, b_m, 1, 0, er=er)
        if freq_hz <= fc:
            return (
                False,
                [],
                f"Frequency {freq_hz / 1e9:.3f} GHz <= TE10 cutoff "
                f"{fc / 1e9:.3f} GHz (evanescent).",
            )
        return True, ["propagating_te10_mode == True", "smooth_metallic_walls == True"], ""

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

        a_m = parse_length_m(config["a"])
        b_m = parse_length_m(config["b"])
        freq_hz = parse_frequency_hz(config["freq"])
        length_m = parse_length_m(config["length"])
        sigma = float(config.get("sigma_s_per_m", 5.8e7))
        er = parse_dimensionless(config.get("er", 1.0))
        max_loss_db = abs(parse_db(config["max_loss_db"]))
        alpha_db_m = compute_rect_wg_te10_alpha_db_per_m(
            a_m, b_m, freq_hz, sigma_s_per_m=sigma, er=er
        )
        min_loss_db = alpha_db_m * length_m
        margin = max_loss_db - min_loss_db
        passed = margin >= 0.0
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.PASS if passed else CheckStatus.FAIL,
            measured=min_loss_db,
            limit=max_loss_db,
            margin=margin,
            units="dB",
            worst_freq_hz=freq_hz,
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"TE10 wall loss = {min_loss_db:.4f} dB ({alpha_db_m:.3f} dB/m) "
                f"vs budget {max_loss_db:.4f} dB."
            ),
            remediation_hint=(
                None
                if passed
                else (
                    "Shorten waveguide run, use Ag/Cu plating, or step up to a larger guide."
                )
            ),
            details={"alpha_db_per_m": alpha_db_m, "min_loss_db": min_loss_db},
        )
