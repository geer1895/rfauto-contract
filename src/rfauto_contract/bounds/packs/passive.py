"""Passive waveguide, transmission-line, filter, coupler, balun & interconnect bounds (14 rules)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from scipy.optimize import brentq
from scipy.special import ellipk, jn_zeros, jnp_zeros, jvp, yvp

from rfauto_contract.bounds.packs._common import _C0, _ETA0, _MU0, _parse_finite_float
from rfauto_contract.core.enums import CheckStatus, ComparisonOp, DeviceTopology, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractSpec
from rfauto_contract.core.protocols import BoundRule
from rfauto_contract.core.units import (
    parse_angle_deg,
    parse_bool,
    parse_db,
    parse_dimensionless,
    parse_frequency_hz,
    parse_impedance_ohm,
    parse_length_m,
    parse_time_s,
)

# --- balun_cmrr ---

def compute_balun_cmrr_db(amp_imbalance_db: float, phase_imbalance_deg: float) -> float:
    """Exact CMRR (dB, positive) for two differential arms with gain/phase imbalance.

    CMRR = |(1 + alpha * exp(j*dphi)) / (1 - alpha * exp(j*dphi))|
    For an ideal 180-deg balun, differential signal is (1 + alpha*e^{jdphi}) and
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

        raw_amp = parse_db(config["amp_imbalance_db"])
        raw_phase = parse_angle_deg(config["phase_imbalance_deg"])
        raw_cmrr = parse_db(config["target_cmrr_db"])
        if raw_amp < 0.0 or raw_phase < 0.0 or raw_cmrr < 0.0:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.CONDITIONAL_BOUND,
                status=CheckStatus.ERROR,
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=(
                    "Invalid balun parameters: amp_imbalance_db, phase_imbalance_deg, "
                    "and target_cmrr_db must be >= 0."
                ),
            )
        amp_db = raw_amp
        phase_deg = raw_phase
        target_cmrr = raw_cmrr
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
        try:
            er = parse_dimensionless(config.get("er", 1.0))
            tan_d = parse_dimensionless(config.get("tan_delta", 0.0))
            sigma = _parse_finite_float(
                config.get("sigma_s_per_m", 5.8e7), "sigma_s_per_m", positive=True
            )
            target_qu = _parse_finite_float(config["target_qu"], "target_qu", positive=True)
            if er < 1.0 or tan_d < 0.0:
                raise ValueError("require er >= 1 and tan_delta >= 0.")
            if geom == "rectangular":
                a_m = parse_length_m(config["a"])
                b_m = parse_length_m(config["b"])
                d_m = parse_length_m(config["d"])
                if a_m <= 0.0 or b_m <= 0.0 or d_m <= 0.0:
                    raise ValueError("cavity dimensions a, b, d must be > 0.")
                qu_max = compute_rect_te101_qu(
                    a_m, b_m, d_m, er=er, tan_delta=tan_d, sigma_s_per_m=sigma
                )
            else:
                r_m = parse_length_m(config["radius"])
                h_m = parse_length_m(config["height"])
                if r_m <= 0.0 or h_m <= 0.0:
                    raise ValueError("cavity dimensions radius, height must be > 0.")
                qu_max = compute_cyl_tm010_qu(
                    r_m, h_m, er=er, tan_delta=tan_d, sigma_s_per_m=sigma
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


_MAX_PROTOTYPE_ORDER = 64


def prototype_g_sum(order: int, *, prototype: str = "butterworth", ripple_db: float = 0.1) -> float:
    """Return sum_{i=1..N} g_i for standard normalized Butterworth or Chebyshev prototypes."""
    if order < 1:
        raise ValueError(f"Filter order must be >= 1, got {order}")
    if order > _MAX_PROTOTYPE_ORDER:
        raise ValueError(
            f"Filter order must be <= {_MAX_PROTOTYPE_ORDER}, got {order}"
        )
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
            if isinstance(raw_order, bool):
                raise ValueError(f"order={raw_order!r} must be a positive integer (not bool).")
            if isinstance(raw_qu, bool):
                raise ValueError(
                    f"estimated_qu={raw_qu!r} must be a finite positive number (not bool)."
                )
            order_f = float(raw_order)  # type: ignore[arg-type]
            if not math.isfinite(order_f) or order_f != int(order_f) or int(order_f) < 1:
                raise ValueError(f"order={raw_order!r} must be a positive integer >= 1.")
            order = int(order_f)
            qu = float(raw_qu)  # type: ignore[arg-type]
            if not math.isfinite(qu):
                raise ValueError(f"estimated_qu={raw_qu!r} must be finite.")
            f_low = parse_frequency_hz(raw_f_low)  # type: ignore[arg-type]
            f_high = parse_frequency_hz(raw_f_high)  # type: ignore[arg-type]
        except (TypeError, ValueError) as exc:
            return False, assumptions, f"Invalid filter parameter: {exc}"

        if order < 1 or qu <= 0.0 or f_low <= 0.0 or f_high <= f_low:
            return False, assumptions, "Filter order, Qu, and band must be strictly positive."
        if order > _MAX_PROTOTYPE_ORDER:
            return (
                False,
                assumptions,
                f"Filter order={order} exceeds maximum supported prototype order "
                f"({_MAX_PROTOTYPE_ORDER}).",
            )

        f0 = math.sqrt(f_low * f_high)
        fbw = (f_high - f_low) / f0
        if fbw > 0.15:
            return (
                False,
                assumptions,
                f"Fractional bandwidth FBW={fbw:.3f} > 0.15 exceeds Cohn narrowband scope.",
            )
        if fbw * qu <= 1.0:
            return (
                False,
                assumptions,
                (
                    f"Low resonator Q (FBW*Qu={fbw * qu:.4g} <= 1.0; Qu={qu:g}, FBW={fbw:.4f}) "
                    "exceeds Cohn (1959) first-order high-Q dissipation approximation scope."
                ),
            )
        assumptions.append(f"narrowband FBW = {fbw:.4f} <= 0.15")
        assumptions.append(f"uniform resonator Qu = {qu:g} (FBW*Qu = {fbw * qu:.3g} > 1.0)")
        return True, assumptions, ""

    def evaluate(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> CheckResult:
        ok, assumptions, reason = self.check_preconditions(spec, config, base_dir)
        if not ok:
            det = (
                {"reason_code": "COHN_LOW_QU_OUT_OF_SCOPE"}
                if "FBW*Qu=" in reason
                else {}
            )
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.MODEL_BENCHMARK,
                status=CheckStatus.OUT_OF_SCOPE,
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=f"Abstained: {reason}",
                details=det,
            )

        order = int(config["order"])
        prototype = str(config.get("prototype", "butterworth"))
        raw_ripple = config.get("ripple_db", 0.1)
        if isinstance(raw_ripple, bool):
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.CONDITIONAL_BOUND,
                status=CheckStatus.ERROR,
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=f"Invalid ripple_db={raw_ripple!r}: must be finite > 0 dB.",
            )
        ripple_db = float(raw_ripple)
        if not math.isfinite(ripple_db) or ripple_db <= 0.0:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.CONDITIONAL_BOUND,
                status=CheckStatus.ERROR,
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=f"Invalid ripple_db={raw_ripple!r}: must be finite > 0 dB.",
            )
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

        raw_coupling = parse_db(config["coupling_db"])
        if raw_coupling < 0.0:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.CONDITIONAL_BOUND,
                status=CheckStatus.ERROR,
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=f"Invalid coupling_db={raw_coupling!r}: must be >= 0 dB.",
            )
        coupling_db = raw_coupling
        il_min_db = compute_coupler_min_thru_loss_db(coupling_db)
        if config.get("max_thru_loss_db") is not None:
            raw_budget = parse_db(config["max_thru_loss_db"])
            if raw_budget < 0.0:
                return CheckResult(
                    rule_id=self.rule_id,
                    category="bound",
                    tier=VerdictTier.HARD_VIOLATION,
                    status=CheckStatus.FAIL,
                    measured=raw_budget,
                    limit=0.0,
                    margin=raw_budget,
                    units="dB",
                    assumptions_checked=assumptions,
                    provenance=self.provenance,
                    message=f"HARD_VIOLATION: negative max_thru_loss_db={raw_budget:g} dB.",
                )
            budget_db = raw_budget
        else:
            raw_s21 = parse_db(config["target_s21_db"])
            if raw_s21 > 0.0:
                return CheckResult(
                    rule_id=self.rule_id,
                    category="bound",
                    tier=VerdictTier.HARD_VIOLATION,
                    status=CheckStatus.FAIL,
                    measured=raw_s21,
                    limit=0.0,
                    margin=-raw_s21,
                    units="dB",
                    assumptions_checked=assumptions,
                    provenance=self.provenance,
                    message=(
                        f"HARD_VIOLATION: positive target_s21_db={raw_s21:g} dB "
                        "implies power gain in a passive coupler."
                    ),
                )
            budget_db = abs(raw_s21)
        if not math.isfinite(il_min_db):
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.FAIL,
                measured=budget_db,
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
        raw_skew_s = parse_time_s(config["skew"])
        if freq_hz <= 0.0 or raw_skew_s < 0.0:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.CONDITIONAL_BOUND,
                status=CheckStatus.ERROR,
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=(
                    f"Invalid skew parameters: freq={freq_hz!r} (require > 0), "
                    f"skew={raw_skew_s!r} (require >= 0)."
                ),
            )
        skew_s = raw_skew_s
        raw_s21 = config.get("s21_db", 0.0)
        if isinstance(raw_s21, bool):
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.CONDITIONAL_BOUND,
                status=CheckStatus.ERROR,
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=f"Invalid s21_db={raw_s21!r}: must be a finite dB value.",
            )
        s21_db = float(raw_s21)
        if not math.isfinite(s21_db):
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.CONDITIONAL_BOUND,
                status=CheckStatus.ERROR,
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=f"Invalid s21_db={raw_s21!r}: must be a finite dB value.",
            )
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
        raw_decl = config["declared_order"]
        if isinstance(raw_decl, bool):
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.CONDITIONAL_BOUND,
                status=CheckStatus.ERROR,
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=f"Invalid declared_order={raw_decl!r}: expected positive integer.",
            )
        decl_f = float(raw_decl)
        if not math.isfinite(decl_f) or decl_f != int(decl_f) or int(decl_f) < 1:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.CONDITIONAL_BOUND,
                status=CheckStatus.ERROR,
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=f"Invalid declared_order={raw_decl!r}: expected positive integer >= 1.",
            )
        declared = int(decl_f)
        ripple_db = parse_db(config["passband_ripple_db"])
        atten_db = parse_db(config["stopband_atten_db"])
        if ripple_db <= 0.0 or atten_db <= 0.0:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.CONDITIONAL_BOUND,
                status=CheckStatus.ERROR,
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=(
                    "Invalid filter specs: passband_ripple_db and stopband_atten_db must be > 0."
                ),
            )
        if config.get("ws_ratio") is not None:
            raw_ws = config["ws_ratio"]
            if isinstance(raw_ws, bool):
                raise ValueError(f"ws_ratio={raw_ws!r} must be finite > 1.0.")
            ws_ratio = float(raw_ws)
        else:
            fp = parse_frequency_hz(config["f_pass_edge"])
            fs = parse_frequency_hz(config["f_stop_edge"])
            ws_ratio = max(fs / fp, fp / fs)
        if not math.isfinite(ws_ratio) or ws_ratio <= 1.0:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.CONDITIONAL_BOUND,
                status=CheckStatus.ERROR,
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=f"Invalid ws_ratio={ws_ratio!r}: must be finite > 1.0.",
            )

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
        raw_nsec = config["n_sections"]
        if isinstance(raw_nsec, bool):
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.CONDITIONAL_BOUND,
                status=CheckStatus.ERROR,
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=f"Invalid n_sections={raw_nsec!r}: expected integer >= 1.",
            )
        n_sec_f = parse_dimensionless(raw_nsec)
        if not math.isfinite(n_sec_f) or n_sec_f != int(n_sec_f) or int(n_sec_f) < 1:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.CONDITIONAL_BOUND,
                status=CheckStatus.ERROR,
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=f"Invalid n_sections={raw_nsec!r}: expected integer >= 1.",
            )
        n_sec = int(n_sec_f)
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


# --- power_breakdown ---

def compute_coax_max_power_w(
    inner_r_m: float,
    outer_r_m: float,
    e_max_v_per_m: float,
    *,
    er: float = 1.0,
) -> float:
    """Peak RF power handling (W) limited by electric field at coax inner conductor."""
    if (
        inner_r_m <= 0.0
        or outer_r_m <= inner_r_m
        or e_max_v_per_m <= 0.0
        or not math.isfinite(e_max_v_per_m)
        or er <= 0.0
    ):
        raise ValueError("Require 0 < inner_r_m < outer_r_m, e_max_v_per_m > 0, and er > 0.")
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
    if (
        a_m <= 0.0
        or b_m <= 0.0
        or freq_hz <= 0.0
        or e_max_v_per_m <= 0.0
        or not math.isfinite(e_max_v_per_m)
        or er <= 0.0
    ):
        raise ValueError("Require a_m, b_m, freq_hz, e_max_v_per_m, er > 0.")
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
        try:
            e_max = _parse_finite_float(config["e_max_v_per_m"], "e_max_v_per_m", positive=True)
            er = parse_dimensionless(config.get("er", 1.0))
            p_tgt = _parse_finite_float(
                config["target_power_w"], "target_power_w", non_negative=True
            )
            if er < 1.0:
                raise ValueError("er must be >= 1.")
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


# --- skin_effect_loss ---

_ALPHA_D_DB_COEFF = 20.0 * math.pi / math.log(10.0)


def compute_dielectric_loss_db_per_m(
    freq_hz: float, er_eff: float, tan_delta: float
) -> float:
    """Plane-wave / TEM dielectric attenuation constant alpha_d in dB/m."""
    if (
        freq_hz <= 0.0
        or er_eff <= 0.0
        or tan_delta < 0.0
        or not (math.isfinite(freq_hz) and math.isfinite(er_eff) and math.isfinite(tan_delta))
    ):
        raise ValueError("freq_hz > 0, er_eff > 0, and tan_delta >= 0 must be finite.")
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

        try:
            freq_hz = parse_frequency_hz(config["freq"])
            length_m = parse_length_m(config["length"])
            er_eff = parse_dimensionless(config["er_eff"])
            tan_d = parse_dimensionless(config["tan_delta"])
            max_loss_db = parse_db(config["max_loss_db"])
            if freq_hz <= 0.0 or length_m < 0.0 or er_eff < 1.0 or tan_d < 0.0:
                raise ValueError(
                    "require freq > 0, length >= 0, er_eff >= 1.0, and tan_delta >= 0."
                )
            if max_loss_db < 0.0:
                return CheckResult(
                    rule_id=self.rule_id,
                    category="bound",
                    tier=VerdictTier.HARD_VIOLATION,
                    status=CheckStatus.FAIL,
                    measured=max_loss_db,
                    limit=0.0,
                    margin=max_loss_db,
                    units="dB",
                    assumptions_checked=assumptions,
                    provenance=self.provenance,
                    message=f"HARD_VIOLATION: negative max_loss_db={max_loss_db:g} dB.",
                )
            alpha_d = compute_dielectric_loss_db_per_m(freq_hz, er_eff, tan_d)
            loss_diel_db = alpha_d * length_m

            # Optional conductor skin-effect loss estimate if width & z0 are declared.
            loss_cond_db = 0.0
            k_sr = 1.0
            sigma = _parse_finite_float(
                config.get("sigma_s_per_m", 5.8e7), "sigma_s_per_m", positive=True
            )
            rq = parse_length_m(config["rms_roughness"]) if config.get("rms_roughness") else 0.0
            if rq < 0.0:
                raise ValueError("rms_roughness must be >= 0.")
            delta_s = compute_skin_depth_m(freq_hz, sigma)
            if config.get("trace_width") is not None and config.get("z0") is not None:
                width_m = parse_length_m(config["trace_width"])
                z0 = parse_impedance_ohm(config["z0"])
                if width_m <= 0.0 or z0 <= 0.0:
                    raise ValueError("trace_width and z0 must be > 0.")
                r_s = 1.0 / (sigma * delta_s)
                k_sr = compute_hammerstad_roughness_factor(freq_hz, rq, sigma)
                alpha_c_np = (r_s / (z0 * width_m)) * k_sr
                loss_cond_db = float(8.685889638 * alpha_c_np * length_m)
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
        try:
            freq_hz = parse_frequency_hz(raw_freq)
            er = parse_dimensionless(config.get("er", 1.0))
            if freq_hz <= 0.0 or er < 1.0:
                raise ValueError("require freq > 0 and er >= 1.")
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
        try:
            a_m = parse_length_m(config["a"])
            b_m = parse_length_m(config["b"])
            freq_hz = parse_frequency_hz(config["freq"])
            length_m = parse_length_m(config["length"])
            er = parse_dimensionless(config.get("er", 1.0))
            _parse_finite_float(
                config.get("sigma_s_per_m", 5.8e7), "sigma_s_per_m", positive=True
            )
            if length_m < 0.0 or er < 1.0:
                raise ValueError("require length >= 0 and er >= 1.")
            fc = compute_rect_wg_cutoff_hz(a_m, b_m, 1, 0, er=er)
        except ValueError as exc:
            return False, [], str(exc)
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
        sigma = _parse_finite_float(
            config.get("sigma_s_per_m", 5.8e7), "sigma_s_per_m", positive=True
        )
        er = parse_dimensionless(config.get("er", 1.0))
        max_loss_db = parse_db(config["max_loss_db"])
        if a_m <= 0.0 or b_m <= 0.0 or freq_hz <= 0.0 or length_m < 0.0 or er < 1.0:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.CONDITIONAL_BOUND,
                status=CheckStatus.ERROR,
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message="Invalid waveguide parameters: require a,b,freq > 0, length >= 0, er >= 1.",
            )
        if max_loss_db < 0.0:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.FAIL,
                measured=max_loss_db,
                limit=0.0,
                margin=max_loss_db,
                units="dB",
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=f"HARD_VIOLATION: negative max_loss_db={max_loss_db:g} dB.",
            )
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


def get_rules() -> list[tuple[BoundRule, tuple[str, ...]]]:
    """Return (rule_instance, yaml_aliases) pairs for this bound pack."""
    return [
        (BalunCmrrRule(), ('balun_cmrr', 'cmrr')),
        (BondwireViaInductanceRule(), ('bondwire', 'via_inductance')),
        (CavityQFactorRule(), ('cavity_q', 'resonator_qu')),
        (CoaxTe11CutoffRule(), ('coax_cutoff', 'coax_tem')),
        (CohnFilterLossRule(), ('cohn_loss',)),
        (CouplerConservationRule(), ('coupler_power', 'hybrid_conservation')),
        (DiffSkewModeConversionRule(), ('diff_skew', 'scd21_skew')),
        (HarmonicFilterOrderRule(), ('filter_order', 'min_order')),
        (MicrostripModeRule(), ('microstrip_mode', 'surface_wave')),
        (MultisectionTransformerRule(), ('quarter_wave', 'chebyshev_transformer')),
        (PowerHandlingBreakdownRule(), ('power_breakdown', 'rf_breakdown')),
        (SkinEffectLossRule(), ('trace_loss', 'dielectric_loss')),
        (WaveguideCutoffRule(), ('waveguide_cutoff', 'wg_mode')),
        (WaveguideWallLossRule(), ('wg_loss', 'wg_attenuation')),
    ]
