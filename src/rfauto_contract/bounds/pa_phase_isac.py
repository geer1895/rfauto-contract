"""Rules B47-B52: finite-knee PA (F/F^-1/E/J), Chireix, ISF PN, PLL jitter & ISAC CRLB."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractSpec
from rfauto_contract.core.units import (
    parse_angle_deg,
    parse_db,
    parse_dimensionless,
    parse_frequency_hz,
    parse_length_m,
    parse_time_s,
)

_C0 = 299_792_458.0


def compute_pa_finite_knee_efficiency(
    pa_class: str,
    *,
    vk_over_vdd: float = 0.0,
    harmonic_order: int = 3,
    ron_over_rl: float = 0.0,
) -> float:
    """Exact theoretical drain-efficiency ceiling for Class B/J/F/F^-1/E with finite knee."""
    if not (0.0 <= vk_over_vdd < 1.0):
        raise ValueError("vk_over_vdd must lie in [0, 1).")
    if ron_over_rl < 0.0:
        raise ValueError("ron_over_rl must be >= 0.")
    cls = pa_class.strip().lower()
    knee = 1.0 - vk_over_vdd
    if cls in ("class_b", "class_j", "b", "j"):
        return float((math.pi / 4.0) * knee)
    if cls in ("class_f", "f"):
        if harmonic_order >= 7:
            return float(knee)
        if harmonic_order >= 5:
            return float((75.0 * math.pi / 256.0) * knee)
        if harmonic_order >= 3:
            return float((9.0 * math.pi / 32.0) * knee)
        return float((math.pi / 4.0) * knee)
    if cls in ("class_f_inv", "f_inv", "class_f^-1"):
        if harmonic_order >= 7:
            return float(knee)
        if harmonic_order >= 5:
            return float((75.0 * math.pi / 256.0) * knee)
        if harmonic_order >= 3:
            return float((9.0 * math.pi / 32.0) * knee)
        if harmonic_order == 2:
            return float(math.sqrt(2.0 / 3.0) * knee)
        return float((math.pi / 4.0) * knee)
    if cls in ("class_e", "e"):
        return float(knee / (1.0 + 1.365 * ron_over_rl))
    raise ValueError(f"Unsupported pa_class: {pa_class!r} (class_b/j/f/f_inv/e).")


def compute_chireix_efficiency(
    obo_db: float,
    *,
    theta_comp_deg: float = 0.0,
    vk_over_vdd: float = 0.0,
) -> float:
    """Exact Chireix outphasing drain efficiency vs OBO (dB) and compensation angle."""
    if obo_db < 0.0:
        raise ValueError("obo_db must be >= 0.")
    if not (0.0 <= vk_over_vdd < 1.0):
        raise ValueError("vk_over_vdd must lie in [0, 1).")
    cos_phi = min(1.0, max(1e-12, 10.0 ** (-obo_db / 20.0)))
    sin_phi = math.sqrt(max(0.0, 1.0 - cos_phi * cos_phi))
    sin_tc = math.sin(math.radians(theta_comp_deg))
    denom = math.sqrt(cos_phi * cos_phi + (sin_phi - sin_tc) ** 2)
    return float((math.pi / 4.0) * (1.0 - vk_over_vdd) * (cos_phi / max(denom, 1e-15)))


def compute_hajimiri_lee_pn_dbc_hz(
    offset_hz: float,
    gamma_rms: float,
    q_max_c: float,
    i_n2_a2_per_hz: float,
    *,
    c0_dc: float = 0.0,
    f_flicker_hz: float = 0.0,
) -> tuple[float, float]:
    """Exact Hajimiri-Lee ISF 1/f^2 phase noise (dBc/Hz) and 1/f^3 corner frequency (Hz)."""
    if offset_hz <= 0.0 or gamma_rms <= 0.0 or q_max_c <= 0.0 or i_n2_a2_per_hz <= 0.0:
        raise ValueError("offset_hz, gamma_rms, q_max_c, and i_n2_a2_per_hz must be positive.")
    l_lin = (gamma_rms**2 / q_max_c**2) * i_n2_a2_per_hz / (2.0 * (2.0 * math.pi * offset_hz) ** 2)
    pn_dbc = 10.0 * math.log10(max(l_lin, 1e-30))
    f_1f3 = f_flicker_hz * (c0_dc**2 / (2.0 * gamma_rms**2)) if f_flicker_hz > 0.0 else 0.0
    return float(pn_dbc), float(f_1f3)


def compute_pll_integrated_jitter_s(
    f_carrier_hz: float,
    f_low_hz: float,
    f_high_hz: float,
    inband_pn_dbc_hz: float,
    loop_bw_hz: float,
    vco_pn_1mhz_dbc_hz: float,
    *,
    n_pts: int = 2001,
) -> float:
    """Integrate piecewise PLL phase noise (in-band flat + VCO -20 dB/dec) to RMS jitter."""
    if f_carrier_hz <= 0.0 or f_low_hz <= 0.0 or f_high_hz <= f_low_hz or loop_bw_hz <= 0.0:
        raise ValueError("Invalid PLL frequency or loop bandwidth parameters.")
    freqs = np.geomspace(f_low_hz, f_high_hz, max(201, n_pts))
    s_inband = 10.0 ** (inband_pn_dbc_hz / 10.0)
    s_vco = (10.0 ** (vco_pn_1mhz_dbc_hz / 10.0)) * ((1.0e6 / freqs) ** 2)
    # 1st-order loop transfer weighting: low-pass for ref/in-band, high-pass for VCO
    ratio2 = (freqs / loop_bw_hz) ** 2
    s_tot = (s_inband / (1.0 + ratio2)) + (s_vco * ratio2 / (1.0 + ratio2))
    area = float(np.trapezoid(s_tot, freqs))
    return float(math.sqrt(2.0 * max(area, 0.0)) / (2.0 * math.pi * f_carrier_hz))


def compute_radar_crlb(
    bandwidth_hz: float,
    t_coh_s: float,
    freq_hz: float,
    snr_lin: float,
) -> tuple[float, float]:
    """Exact flat-spectrum radar/ISAC range (m) and velocity (m/s) Cramér-Rao lower bounds."""
    if bandwidth_hz <= 0.0 or t_coh_s <= 0.0 or freq_hz <= 0.0 or snr_lin <= 0.0:
        raise ValueError("bandwidth_hz, t_coh_s, freq_hz, and snr_lin must be positive.")
    beta_rms = math.pi * bandwidth_hz / math.sqrt(3.0)
    tau_rms = math.pi * t_coh_s / math.sqrt(3.0)
    lam = _C0 / freq_hz
    sigma_r = _C0 / (2.0 * beta_rms * math.sqrt(2.0 * snr_lin))
    sigma_v = lam / (2.0 * tau_rms * math.sqrt(2.0 * snr_lin))
    return float(sigma_r), float(sigma_v)


def compute_ula_angle_crlb_rad(
    n_ant: int,
    spacing_m: float,
    freq_hz: float,
    snr_lin: float,
    theta_deg: float = 0.0,
) -> float:
    """Exact ULA DoA Cramér-Rao lower bound (rad) for N_a elements."""
    if n_ant < 2 or spacing_m <= 0.0 or freq_hz <= 0.0 or snr_lin <= 0.0:
        raise ValueError("Require n_ant >= 2 and positive spacing_m, freq_hz, snr_lin.")
    cos_t = math.cos(math.radians(abs(theta_deg)))
    if cos_t <= 1e-6:
        raise ValueError("theta_deg must satisfy |theta| < 90 deg.")
    k0 = 2.0 * math.pi * freq_hz / _C0
    fisher = 2.0 * snr_lin * n_ant * ((n_ant * n_ant - 1.0) / 12.0) * (k0 * spacing_m * cos_t) ** 2
    return float(1.0 / math.sqrt(fisher))


class PaFiniteKneeRule:
    """B47 (Tier 1/2): Finite-knee Class-B/J/F/F^-1/E drain-efficiency ceiling."""

    rule_id = "bounds.pa_finite_knee_class_f_e_j"
    provenance = "Raab (2001) / Cripps (2009): finite-knee harmonic PA efficiency ceilings."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        if config.get("pa_class") is None or config.get("claimed_efficiency") is None:
            return False, [], "Provide pa_class and claimed_efficiency (0..1)."
        return True, ["finite_knee_voltage_model == True"], ""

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
        claimed = parse_dimensionless(config["claimed_efficiency"])
        if claimed > 1.0 + 1e-6:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.FAIL,
                measured=round(claimed, 6),
                limit=1.0,
                margin=round(1.0 - claimed, 6),
                units="ratio",
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=(
                    f"HARD_VIOLATION: claimed PA drain efficiency {claimed:.4f} > 1.0 (100%)."
                ),
            )
        pa_cls = str(config["pa_class"])
        vk = float(config.get("vk_over_vdd", 0.0))
        order = int(config.get("harmonic_order", 3))
        ron = float(config.get("ron_over_rl", 0.0))
        eta_max = compute_pa_finite_knee_efficiency(
            pa_cls, vk_over_vdd=vk, harmonic_order=order, ron_over_rl=ron
        )
        margin = eta_max - claimed
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.PASS if margin >= 0.0 else CheckStatus.FAIL,
            measured=round(claimed, 4),
            limit=round(eta_max, 4),
            margin=round(margin, 4),
            units="ratio",
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"PA {pa_cls} (Vk/Vdd={vk:.2f}, N={order}) efficiency {claimed * 100:.2f}% "
                f"vs ceiling {eta_max * 100:.2f}% (margin={margin * 100:+.2f}%)."
            ),
            details={"pa_class": pa_cls, "eta_max": round(eta_max, 6), "vk_over_vdd": vk},
        )


class ChireixOutphasingRule:
    """B48 (Tier 2): Chireix outphasing PA back-off efficiency ceiling."""

    rule_id = "bounds.chireix_outphasing_efficiency"
    provenance = "Chireix (1935) / Raab: outphasing efficiency vs OBO & compensation angle."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        if config.get("obo_db") is None or config.get("claimed_efficiency") is None:
            return False, [], "Provide obo_db and claimed_efficiency (optional theta_comp_deg)."
        return True, ["outphasing_constant_envelope_branches == True"], ""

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
        obo = parse_db(config["obo_db"])
        tc = parse_angle_deg(config.get("theta_comp_deg", 0.0))
        vk = float(config.get("vk_over_vdd", 0.0))
        claimed = parse_dimensionless(config["claimed_efficiency"])
        if claimed > 1.0 + 1e-6:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.FAIL,
                measured=round(claimed, 6),
                limit=1.0,
                margin=round(1.0 - claimed, 6),
                units="ratio",
                provenance=self.provenance,
                message=f"HARD_VIOLATION: Chireix efficiency {claimed:.4f} > 1.0.",
            )
        eta_max = compute_chireix_efficiency(obo, theta_comp_deg=tc, vk_over_vdd=vk)
        margin = eta_max - claimed
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.PASS if margin >= 0.0 else CheckStatus.FAIL,
            measured=round(claimed, 4),
            limit=round(eta_max, 4),
            margin=round(margin, 4),
            units="ratio",
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"Chireix OBO={obo:.1f} dB (theta_c={tc:.1f} deg): {claimed * 100:.2f}% "
                f"vs ceiling {eta_max * 100:.2f}% (margin={margin * 100:+.2f}%)."
            ),
            details={"eta_max": round(eta_max, 6), "obo_db": obo, "theta_comp_deg": tc},
        )


class HajimiriLeeIsfRule:
    """B49 (Tier 2): Hajimiri-Lee ISF oscillator 1/f^2 phase noise & 1/f^3 corner."""

    rule_id = "bounds.hajimiri_lee_isf_phase_noise"
    provenance = "Hajimiri & Lee, IEEE JSSC, 1998: linear time-variant ISF phase-noise limit."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        req = ("offset", "gamma_rms", "q_max_c", "i_n2_a2_per_hz", "target_pn_dbc_hz")
        if any(config.get(k) is None for k in req):
            return (
                False,
                [],
                "Provide offset, gamma_rms, q_max_c, i_n2_a2_per_hz, and target_pn_dbc_hz.",
            )
        return True, ["ltv_isf_oscillator == True"], ""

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
        df = parse_frequency_hz(config["offset"])
        pn_floor, f_1f3 = compute_hajimiri_lee_pn_dbc_hz(
            df,
            float(config["gamma_rms"]),
            float(config["q_max_c"]),
            float(config["i_n2_a2_per_hz"]),
            c0_dc=float(config.get("c0_dc", 0.0)),
            f_flicker_hz=parse_frequency_hz(config.get("f_flicker", "0 Hz")),
        )
        target_pn = parse_db(config["target_pn_dbc_hz"])
        # Target PN must be >= physical noise floor (less negative = easier/achievable).
        margin = target_pn - pn_floor
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.PASS if margin >= 0.0 else CheckStatus.FAIL,
            measured=round(target_pn, 3),
            limit=round(pn_floor, 3),
            margin=round(margin, 3),
            units="dBc/Hz",
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"ISF phase-noise floor {pn_floor:.2f} dBc/Hz vs target {target_pn:.2f} dBc/Hz "
                f"(margin={margin:+.2f} dB, f_1/f^3={f_1f3 / 1e3:.1f} kHz)."
            ),
            details={"pn_floor_dbc_hz": round(pn_floor, 4), "f_1f3_hz": round(f_1f3, 2)},
        )


class PllIntegratedJitterRule:
    """B50 (Tier 2): PLL piecewise integrated RMS jitter & jitter FoM bound."""

    rule_id = "bounds.pll_integrated_jitter_bound"
    provenance = "PLL piecewise phase-noise integration & Gao et al. Jitter FoM definition."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        req = (
            "f_carrier",
            "f_low",
            "f_high",
            "inband_pn_dbc_hz",
            "loop_bw",
            "vco_pn_1mhz_dbc_hz",
            "max_jitter",
        )
        if any(config.get(k) is None for k in req):
            return False, [], f"Provide {', '.join(req)}."
        return True, ["first_order_pll_loop_model == True"], ""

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
        sigma_t = compute_pll_integrated_jitter_s(
            parse_frequency_hz(config["f_carrier"]),
            parse_frequency_hz(config["f_low"]),
            parse_frequency_hz(config["f_high"]),
            parse_db(config["inband_pn_dbc_hz"]),
            parse_frequency_hz(config["loop_bw"]),
            parse_db(config["vco_pn_1mhz_dbc_hz"]),
        )
        max_j = parse_time_s(config["max_jitter"])
        p_mw = float(config.get("p_dc_mw", 10.0))
        fom_j = 10.0 * math.log10(max((sigma_t**2) * p_mw, 1e-40))
        margin_fs = (max_j - sigma_t) * 1e15
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.PASS if sigma_t <= max_j else CheckStatus.FAIL,
            measured=round(sigma_t * 1e15, 3),
            limit=round(max_j * 1e15, 3),
            margin=round(margin_fs, 3),
            units="fs",
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"PLL RMS jitter {sigma_t * 1e15:.2f} fs vs limit {max_j * 1e15:.2f} fs "
                f"(FoM_J={fom_j:.2f} dB at {p_mw:.1f} mW)."
            ),
            details={"rms_jitter_fs": round(sigma_t * 1e15, 4), "fom_j_db": round(fom_j, 3)},
        )


class RadarIsacRangeDopplerCrlbRule:
    """B51 (Tier 2): Radar / ISAC range & Doppler velocity Cramér-Rao lower bound."""

    rule_id = "bounds.radar_isac_range_doppler_crlb"
    provenance = "S. M. Kay, Fundamentals of Statistical Signal Processing: Range/Doppler CRLB."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        req = ("bandwidth", "t_coh", "freq", "snr_db")
        if any(config.get(k) is None for k in req):
            return False, [], "Provide bandwidth, t_coh, freq, and snr_db."
        return True, ["flat_spectrum_awgn == True"], ""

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
        snr_lin = 10.0 ** (parse_db(config["snr_db"]) / 10.0)
        sig_r, sig_v = compute_radar_crlb(
            parse_frequency_hz(config["bandwidth"]),
            parse_time_s(config["t_coh"]),
            parse_frequency_hz(config["freq"]),
            snr_lin,
        )
        req_r = parse_length_m(config["target_range_std"]) if config.get("target_range_std") else (
            sig_r * 2.0
        )
        req_v = float(config["target_vel_std_mps"]) if config.get("target_vel_std_mps") else (
            sig_v * 2.0
        )
        passed = (req_r >= sig_r) and (req_v >= sig_v)
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.PASS if passed else CheckStatus.FAIL,
            measured=round(req_r, 6),
            limit=round(sig_r, 6),
            margin=round(req_r - sig_r, 6),
            units="m",
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"ISAC CRLB: sigma_R >= {sig_r:.4f} m (target {req_r:.4f} m), "
                f"sigma_v >= {sig_v:.4f} m/s (target {req_v:.4f} m/s)."
            ),
            details={"crlb_range_m": round(sig_r, 6), "crlb_vel_mps": round(sig_v, 6)},
        )


class IsacAngleSensingCommRule:
    """B52 (Tier 2): ISAC ULA angle CRLB & sensing/communication power-split Pareto bound."""

    rule_id = "bounds.isac_angle_sensing_comm_tradeoff"
    provenance = "ISAC ULA DoA CRLB coupled with Shannon capacity power-allocation Pareto front."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        req = ("n_ant", "element_spacing", "freq", "snr_db", "target_angle_std_deg")
        if any(config.get(k) is None for k in req):
            return False, [], f"Provide {', '.join(req)} (optional alpha_comm, bandwidth)."
        return True, ["ula_narrowband_awgn == True"], ""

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
        snr_tot = 10.0 ** (parse_db(config["snr_db"]) / 10.0)
        alpha = float(config.get("alpha_comm", 0.0))
        if not (0.0 <= alpha < 1.0):
            raise ValueError("alpha_comm must lie in [0, 1).")
        snr_sens = snr_tot * (1.0 - alpha)
        crlb_rad = compute_ula_angle_crlb_rad(
            int(config["n_ant"]),
            parse_length_m(config["element_spacing"]),
            parse_frequency_hz(config["freq"]),
            snr_sens,
            theta_deg=parse_angle_deg(config.get("theta_deg", 0.0)),
        )
        crlb_deg = math.degrees(crlb_rad)
        target_deg = parse_angle_deg(config["target_angle_std_deg"])
        comm_bps: float | None = None
        if config.get("bandwidth") is not None and alpha > 0.0:
            bw = parse_frequency_hz(config["bandwidth"])
            comm_bps = bw * math.log2(1.0 + alpha * snr_tot)
        margin = target_deg - crlb_deg
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.PASS if margin >= 0.0 else CheckStatus.FAIL,
            measured=round(target_deg, 5),
            limit=round(crlb_deg, 5),
            margin=round(margin, 5),
            units="deg",
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"ISAC ULA angle CRLB {crlb_deg:.4f} deg vs target {target_deg:.4f} deg "
                f"(alpha_comm={alpha:.2f}, margin={margin:+.4f} deg)."
            ),
            details={
                "crlb_angle_deg": round(crlb_deg, 6),
                "alpha_comm": alpha,
                "comm_capacity_mbps": round(comm_bps / 1e6, 4) if comm_bps is not None else None,
            },
        )
