"""Rules B53-B57: first-principles EMC radiated/conducted/CM, slot SE & Schelkunoff ESD SE.

Note on copyright hygiene: no copyrighted regulatory limit tables (CISPR/FCC/MIL-STD) are
embedded here. Users supply explicit numeric limits (e.g. ``limit_dbuv_m`` / ``limit_dbuv``),
and every formula derives directly from classical electromagnetics (Paul, Ott, Schelkunoff).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractSpec
from rfauto_contract.core.units import parse_db, parse_frequency_hz, parse_length_m

_C0 = 299_792_458.0
_MU0 = 4.0e-7 * math.pi
_EPS0 = 1.0 / (_MU0 * _C0 * _C0)
_ETA0 = math.sqrt(_MU0 / _EPS0)
_NP_TO_DB = 20.0 / math.log(10.0)


def compute_emc_radiated_e_dbuv_m(
    mode: str,
    freq_hz: float,
    current_a: float,
    distance_m: float,
    *,
    loop_area_m2: float | None = None,
    dipole_len_m: float | None = None,
    ground_plane_factor: float = 1.0,
) -> float:
    """Far-field radiated E-field (dBuV/m) of a small DM loop or short CM electric dipole."""
    if freq_hz <= 0.0 or distance_m <= 0.0 or ground_plane_factor <= 0.0:
        raise ValueError("freq_hz, distance_m, and ground_plane_factor must be > 0.")
    if current_a < 0.0:
        raise ValueError("current_a must be >= 0.")
    kind = mode.strip().lower()
    if kind in ("loop", "dm_loop", "differential"):
        if loop_area_m2 is None or loop_area_m2 < 0.0:
            raise ValueError("loop_area_m2 must be provided and >= 0 for loop mode.")
        # E_phi = eta0 * k^2 * A * I / (4*pi*r) = pi * eta0 * f^2 * A * I / (c0^2 * r)
        e_v_m = ground_plane_factor * math.pi * _ETA0 * (freq_hz**2) * loop_area_m2 * current_a / (
            (_C0**2) * distance_m
        )
    elif kind in ("dipole", "cm_dipole", "common_mode"):
        if dipole_len_m is None or dipole_len_m < 0.0:
            raise ValueError("dipole_len_m must be provided and >= 0 for dipole mode.")
        # E_theta = eta0 * k * L * I / (4*pi*r) = eta0 * f * L * I / (2 * c0 * r)
        e_v_m = ground_plane_factor * _ETA0 * freq_hz * dipole_len_m * current_a / (
            2.0 * _C0 * distance_m
        )
    else:
        raise ValueError(f"Unsupported radiation mode: {mode!r} (expected 'loop' or 'dipole').")
    return float(20.0 * math.log10(max(e_v_m * 1.0e6, 1.0e-30)))


def compute_lisn_conducted_dbuv(
    noise_current_a: float,
    *,
    z_lisn_ohm: float = 50.0,
    filter_il_db: float = 0.0,
) -> float:
    """LISN conducted emission terminal voltage in dBuV."""
    if noise_current_a < 0.0:
        raise ValueError("noise_current_a must be >= 0.")
    if z_lisn_ohm <= 0.0:
        raise ValueError("z_lisn_ohm must be > 0.")
    if filter_il_db < 0.0:
        raise ValueError("Passive EMI filter insertion loss filter_il_db must be >= 0.")
    v_lisn = noise_current_a * z_lisn_ohm * (10.0 ** (-filter_il_db / 20.0))
    return float(20.0 * math.log10(max(v_lisn * 1.0e6, 1.0e-30)))


def compute_max_common_mode_current_a(
    limit_dbuv_m: float,
    freq_hz: float,
    cable_length_m: float,
    distance_m: float = 3.0,
    *,
    ground_plane_factor: float = 2.0,
) -> float:
    """Maximum allowable common-mode cable current (A) for a given radiated E-field limit."""
    if freq_hz <= 0.0 or cable_length_m <= 0.0 or distance_m <= 0.0 or ground_plane_factor <= 0.0:
        raise ValueError(
            "freq_hz, cable_length_m, distance_m, and ground_plane_factor must be > 0."
        )
    e_lim_v_m = 10.0 ** ((limit_dbuv_m - 120.0) / 20.0)
    # With ground_plane_factor=2, factor is mu0 = 4*pi*1e-7 ~ 1.256637e-6
    coeff = ground_plane_factor * (_ETA0 / (2.0 * _C0))
    return float(e_lim_v_m * distance_m / (coeff * freq_hz * cable_length_m))


def compute_aperture_slot_se_db(
    freq_hz: float,
    max_dim_m: float,
    *,
    thickness_m: float = 0.0,
    n_apertures: int = 1,
) -> float:
    """Slot diffraction + waveguide-below-cutoff shielding effectiveness upper bound (dB)."""
    if freq_hz <= 0.0 or max_dim_m <= 0.0:
        raise ValueError("freq_hz and max_dim_m must be > 0.")
    if thickness_m < 0.0:
        raise ValueError("thickness_m must be >= 0.")
    if n_apertures < 1:
        raise ValueError("n_apertures must be >= 1.")
    lam = _C0 / freq_hz
    if max_dim_m >= 0.5 * lam:
        return 0.0
    se_slot = 20.0 * math.log10(lam / (2.0 * max_dim_m))
    # Multiple identical apertures reduce effective SE by 10*log10(N) (conservative Ott model).
    se_slot = max(0.0, se_slot - 10.0 * math.log10(float(n_apertures)))
    # Waveguide-below-cutoff attenuation for deep aperture: (20*pi/ln(10)) * t / l_max
    se_wg = (_NP_TO_DB * math.pi * thickness_m / max_dim_m) if thickness_m > 0.0 else 0.0
    return float(max(0.0, se_slot + se_wg))


def compute_schelkunoff_se_db(
    freq_hz: float,
    thickness_m: float,
    sigma_s_per_m: float,
    *,
    mu_r: float = 1.0,
) -> tuple[float, float, float, float]:
    """Exact Schelkunoff plane-wave metallic enclosure SE = R + A + B (dB)."""
    if freq_hz <= 0.0 or thickness_m <= 0.0 or sigma_s_per_m <= 0.0 or mu_r <= 0.0:
        raise ValueError("freq_hz, thickness_m, sigma_s_per_m, and mu_r must be > 0.")
    omega = 2.0 * math.pi * freq_hz
    mu = _MU0 * mu_r
    delta = 1.0 / math.sqrt(math.pi * freq_hz * mu * sigma_s_per_m)
    eta_s_mag = math.sqrt(omega * mu / sigma_s_per_m)
    eta_s = complex(1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0)) * eta_s_mag

    r_db = 20.0 * math.log10(abs((_ETA0 + eta_s) ** 2 / (4.0 * _ETA0 * eta_s)))
    a_db = _NP_TO_DB * (thickness_m / delta)

    refl = (eta_s - _ETA0) / (eta_s + _ETA0)
    two_t_over_delta = 2.0 * thickness_m / delta
    if two_t_over_delta > 700.0:
        b_db = 0.0
    else:
        exp_term = math.exp(-two_t_over_delta) * complex(
            math.cos(-two_t_over_delta), math.sin(-two_t_over_delta)
        )
        b_val = abs(1.0 - (refl**2) * exp_term)
        b_db = 20.0 * math.log10(max(b_val, 1.0e-30))
    return float(r_db + a_db + b_db), float(r_db), float(a_db), float(b_db)


class EmcRadiatedEmissionRule:
    """B53 (Tier 1/2): First-principles DM loop / CM dipole far-field radiated emission bound."""

    rule_id = "bounds.emc_radiated_emission_dipole"
    provenance = "Paul, Introduction to EMC / Ott: small-loop & short-dipole far-field E-field."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        mode = str(config.get("mode") or "loop").strip().lower()
        req = ("freq", "current_a", "limit_dbuv_m")
        if any(config.get(k) is None for k in req):
            return False, [], "Provide mode, freq, current_a, and user-supplied limit_dbuv_m."
        if config.get("distance") is None and config.get("distance_m") is None:
            return False, [], "Provide measurement distance ('distance' or 'distance_m')."
        if mode in ("loop", "dm_loop", "differential") and config.get("loop_area_m2") is None:
            return False, [], "Provide loop_area_m2 for loop radiation mode."
        if (
            mode in ("dipole", "cm_dipole", "common_mode")
            and config.get("dipole_len_m") is None
            and config.get("length") is None
        ):
            return False, [], "Provide dipole_len_m (or length) for dipole radiation mode."
        return True, ["electrically_small_source == True", "far_field_measurement == True"], ""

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
                provenance=self.provenance,
                message=f"Abstained: {reason}",
            )
        mode = str(config.get("mode") or "loop")
        freq_hz = parse_frequency_hz(config["freq"])
        current_a = float(config["current_a"])
        dist_m = parse_length_m(config.get("distance") or config["distance_m"])
        limit_dbuv_m = parse_db(config["limit_dbuv_m"])
        gp = float(config.get("ground_plane_factor", 1.0))
        area = float(config["loop_area_m2"]) if config.get("loop_area_m2") is not None else None
        raw_len = (
            config.get("dipole_len_m")
            if config.get("dipole_len_m") is not None
            else config.get("length")
        )
        dlen = parse_length_m(raw_len) if raw_len is not None else None

        if (
            freq_hz <= 0.0
            or dist_m <= 0.0
            or current_a < 0.0
            or gp <= 0.0
            or (area is not None and area < 0.0)
            or (dlen is not None and dlen < 0.0)
        ):
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.FAIL,
                provenance=self.provenance,
                message="HARD_VIOLATION: non-physical radiated-emission geometry or current.",
            )

        e_dbuv_m = compute_emc_radiated_e_dbuv_m(
            mode,
            freq_hz,
            current_a,
            dist_m,
            loop_area_m2=area,
            dipole_len_m=dlen,
            ground_plane_factor=gp,
        )
        margin = limit_dbuv_m - e_dbuv_m
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.PASS if margin >= 0.0 else CheckStatus.FAIL,
            measured=round(e_dbuv_m, 4),
            limit=round(limit_dbuv_m, 4),
            margin=round(margin, 4),
            units="dBuV/m",
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"EMC radiated E ({mode}) = {e_dbuv_m:.2f} dBuV/m vs limit "
                f"{limit_dbuv_m:.2f} dBuV/m (margin={margin:+.2f} dB)."
            ),
            details={"mode": mode, "distance_m": dist_m, "ground_plane_factor": gp},
        )


class EmcConductedLisnRule:
    """B54 (Tier 1/2): LISN conducted emission voltage bound (user-supplied limit)."""

    rule_id = "bounds.emc_conducted_lisn_emission"
    provenance = "Paul, Introduction to EMC: LISN conducted emission terminal voltage."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        if config.get("noise_current_a") is None or config.get("limit_dbuv") is None:
            return False, [], "Provide noise_current_a and user-supplied limit_dbuv."
        return True, ["lisn_impedance_known == True"], ""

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
                provenance=self.provenance,
                message=f"Abstained: {reason}",
            )
        i_noise = float(config["noise_current_a"])
        limit_dbuv = parse_db(config["limit_dbuv"])
        z_lisn = float(config.get("z_lisn_ohm", 50.0))
        il_db = parse_db(config.get("filter_il_db", 0.0))
        if i_noise < 0.0 or z_lisn <= 0.0 or il_db < 0.0:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.FAIL,
                provenance=self.provenance,
                message=(
                    "HARD_VIOLATION: invalid LISN current/impedance or negative passive filter IL."
                ),
            )
        v_dbuv = compute_lisn_conducted_dbuv(i_noise, z_lisn_ohm=z_lisn, filter_il_db=il_db)
        margin = limit_dbuv - v_dbuv
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.PASS if margin >= 0.0 else CheckStatus.FAIL,
            measured=round(v_dbuv, 4),
            limit=round(limit_dbuv, 4),
            margin=round(margin, 4),
            units="dBuV",
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"LISN conducted V = {v_dbuv:.2f} dBuV vs limit {limit_dbuv:.2f} dBuV "
                f"(margin={margin:+.2f} dB)."
            ),
            details={"z_lisn_ohm": z_lisn, "filter_il_db": il_db},
        )


class EmcCommonModeCurrentRule:
    """B55 (Tier 1/2): Common-mode cable current limit from user-supplied radiated E limit."""

    rule_id = "bounds.emc_common_mode_cable_current"
    provenance = "Paul, Introduction to EMC: common-mode cable maximum allowable current."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        has_len = config.get("cable_length") is not None or config.get("cable_length_m") is not None
        if (
            config.get("freq") is None
            or not has_len
            or config.get("limit_dbuv_m") is None
            or config.get("measured_i_cm_a") is None
        ):
            return (
                False,
                [],
                "Provide freq, cable_length, limit_dbuv_m, and measured_i_cm_a.",
            )
        return True, ["electrically_short_cable_or_worst_case == True"], ""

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
                provenance=self.provenance,
                message=f"Abstained: {reason}",
            )
        freq_hz = parse_frequency_hz(config["freq"])
        raw_len = (
            config["cable_length"]
            if config.get("cable_length") is not None
            else config["cable_length_m"]
        )
        cable_m = parse_length_m(raw_len)
        dist_m = parse_length_m(config.get("distance", 3.0))
        limit_dbuv_m = parse_db(config["limit_dbuv_m"])
        i_meas = float(config["measured_i_cm_a"])
        gp = float(config.get("ground_plane_factor", 2.0))
        if freq_hz <= 0.0 or cable_m <= 0.0 or dist_m <= 0.0 or i_meas < 0.0 or gp <= 0.0:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.FAIL,
                provenance=self.provenance,
                message="HARD_VIOLATION: non-physical common-mode cable parameters.",
            )
        i_max = compute_max_common_mode_current_a(
            limit_dbuv_m, freq_hz, cable_m, dist_m, ground_plane_factor=gp
        )
        margin = i_max - i_meas
        choke_db = 20.0 * math.log10(i_meas / i_max) if i_meas > i_max > 0.0 else 0.0
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.PASS if margin >= 0.0 else CheckStatus.FAIL,
            measured=round(i_meas * 1.0e6, 4),
            limit=round(i_max * 1.0e6, 4),
            margin=round(margin * 1.0e6, 4),
            units="uA",
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"CM current = {i_meas * 1e6:.2f} uA vs max {i_max * 1e6:.2f} uA "
                f"(choke needed={choke_db:.2f} dB)."
            ),
            details={"choke_suppression_needed_db": round(choke_db, 4), "distance_m": dist_m},
        )


class EmcApertureSlotShieldingRule:
    """B56 (Tier 1/2): Aperture/slot diffraction & waveguide-below-cutoff SE bound."""

    rule_id = "bounds.emc_aperture_slot_shielding"
    provenance = "Ott, EMC Engineering: slot diffraction 20*log10(lambda/(2*l)) & WG cutoff."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        has_dim = config.get("max_dim") is not None or config.get("max_dim_m") is not None
        if config.get("freq") is None or not has_dim or config.get("claimed_se_db") is None:
            return False, [], "Provide freq, max_dim, and claimed_se_db."
        return True, ["single_enclosure_face == True"], ""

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
                provenance=self.provenance,
                message=f"Abstained: {reason}",
            )
        freq_hz = parse_frequency_hz(config["freq"])
        raw_dim = config["max_dim"] if config.get("max_dim") is not None else config["max_dim_m"]
        max_dim_m = parse_length_m(raw_dim)
        raw_t = (
            config["thickness"]
            if config.get("thickness") is not None
            else config.get("thickness_m")
        )
        thick_m = parse_length_m(raw_t) if raw_t is not None else 0.0
        n_ap = int(config.get("n_apertures", 1))
        claimed_se = parse_db(config["claimed_se_db"])
        if freq_hz <= 0.0 or max_dim_m <= 0.0 or thick_m < 0.0 or n_ap < 1 or claimed_se < 0.0:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.FAIL,
                provenance=self.provenance,
                message="HARD_VIOLATION: non-physical aperture slot geometry or negative SE.",
            )
        se_max = compute_aperture_slot_se_db(
            freq_hz, max_dim_m, thickness_m=thick_m, n_apertures=n_ap
        )
        margin = se_max - claimed_se
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.PASS if margin >= 0.0 else CheckStatus.FAIL,
            measured=round(claimed_se, 4),
            limit=round(se_max, 4),
            margin=round(margin, 4),
            units="dB",
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"Aperture SE claimed {claimed_se:.2f} dB vs ceiling {se_max:.2f} dB "
                f"(margin={margin:+.2f} dB)."
            ),
            details={"se_max_db": round(se_max, 6), "n_apertures": n_ap, "thickness_m": thick_m},
        )


class EsdMetallicEnclosureSeRule:
    """B57 (Tier 1/2): Schelkunoff metallic enclosure shielding effectiveness R + A + B."""

    rule_id = "bounds.esd_metallic_enclosure_se"
    provenance = "Schelkunoff (1943) / Ott: plane-wave metallic shield SE = R + A + B."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        has_t = config.get("thickness") is not None or config.get("thickness_m") is not None
        if (
            config.get("freq") is None
            or not has_t
            or config.get("sigma_s_per_m") is None
            or config.get("claimed_se_db") is None
        ):
            return False, [], "Provide freq, thickness, sigma_s_per_m, and claimed_se_db."
        return True, ["good_conductor_plane_wave == True", "no_unshielded_seams == True"], ""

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
                provenance=self.provenance,
                message=f"Abstained: {reason}",
            )
        freq_hz = parse_frequency_hz(config["freq"])
        raw_t = (
            config["thickness"]
            if config.get("thickness") is not None
            else config["thickness_m"]
        )
        thick_m = parse_length_m(raw_t)
        sigma = float(config["sigma_s_per_m"])
        mu_r = float(config.get("mu_r", 1.0))
        claimed_se = parse_db(config["claimed_se_db"])
        if freq_hz <= 0.0 or thick_m <= 0.0 or sigma <= 0.0 or mu_r <= 0.0 or claimed_se < 0.0:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.FAIL,
                provenance=self.provenance,
                message=(
                    "HARD_VIOLATION: Schelkunoff requires positive freq, thickness, sigma, mu_r, "
                    "and non-negative SE."
                ),
            )
        se_tot, r_db, a_db, b_db = compute_schelkunoff_se_db(freq_hz, thick_m, sigma, mu_r=mu_r)
        margin = se_tot - claimed_se
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.PASS if margin >= 0.0 else CheckStatus.FAIL,
            measured=round(claimed_se, 4),
            limit=round(se_tot, 4),
            margin=round(margin, 4),
            units="dB",
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"Schelkunoff SE claimed {claimed_se:.2f} dB vs {se_tot:.2f} dB "
                f"(R={r_db:.1f}, A={a_db:.1f}, B={b_db:.2f} dB; margin={margin:+.2f} dB)."
            ),
            details={
                "r_db": round(r_db, 4),
                "a_db": round(a_db, 4),
                "b_db": round(b_db, 4),
                "se_total_db": round(se_tot, 4),
            },
        )
