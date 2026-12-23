"""Rules B58-B62: cryogenic superconducting & quantum circuit first-principles bounds.

All formulas derive from peer-reviewed literature: Koch et al. (2007, PRA 76 042319),
Caves (1982, PRD 26 1817), Nigg et al. (2012, PRL 108 240502), and Pozar/cryo budgets.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractSpec
from rfauto_contract.core.units import parse_db, parse_frequency_hz

_H_PLANCK = 6.626_070_15e-34
_K_BOLTZMANN = 1.380_649e-23


def compute_purcell_t1_us(
    detuning_mhz: float,
    g_mhz: float,
    kappa_mhz: float,
    *,
    filter_factor: float = 1.0,
) -> float:
    """Single-mode Purcell relaxation limit T1_P (us) from cyclic rates in MHz."""
    if g_mhz <= 0.0 or kappa_mhz <= 0.0 or filter_factor < 1.0 or detuning_mhz == 0.0:
        raise ValueError("Require g_mhz>0, kappa_mhz>0, detuning_mhz!=0, filter_factor>=1.")
    # Convert cyclic kappa (MHz) to angular kappa_rad_per_us = 2*pi*kappa_mhz.
    return float((detuning_mhz**2) / (2.0 * math.pi * (g_mhz**2) * kappa_mhz) * filter_factor)


def compute_transmon_dispersive_chi_mhz(
    g_mhz: float,
    delta_mhz: float,
    alpha_mhz: float,
) -> float:
    """Exact Koch et al. (2007) transmon dispersive shift chi (MHz)."""
    if g_mhz <= 0.0 or delta_mhz == 0.0 or alpha_mhz == 0.0 or (delta_mhz + alpha_mhz) == 0.0:
        raise ValueError("Require g_mhz>0, delta_mhz!=0, alpha_mhz!=0, delta+alpha!=0.")
    return float(-(g_mhz**2) * alpha_mhz / (delta_mhz * (delta_mhz + alpha_mhz)))


def compute_critical_photon_ncrit(delta_mhz: float, g_mhz: float) -> float:
    """Dispersive readout critical photon number n_crit = Delta^2 / (4 g^2)."""
    if g_mhz <= 0.0 or delta_mhz == 0.0:
        raise ValueError("Require g_mhz>0 and delta_mhz!=0.")
    return float((delta_mhz**2) / (4.0 * (g_mhz**2)))


def compute_caves_noise_temp_min_k(freq_hz: float, gain_lin: float) -> float:
    """Caves (1982) phase-insensitive amplifier quantum noise temperature floor (K)."""
    if freq_hz <= 0.0 or gain_lin < 1.0:
        raise ValueError("Require freq_hz>0 and linear power gain_lin>=1.")
    return float((_H_PLANCK * freq_hz / (2.0 * _K_BOLTZMANN)) * (1.0 - 1.0 / gain_lin))


def compute_cryo_stage_power_w(
    n_lines: int,
    p_in_w: float,
    atten_db: float,
    *,
    p_passive_w: float = 0.0,
    p_active_w: float = 0.0,
) -> tuple[float, float]:
    """Return (p_total_w, p_rf_dissipated_w) for a cryogenic dilution-fridge plate."""
    if n_lines < 0 or p_in_w < 0.0 or atten_db < 0.0 or p_passive_w < 0.0 or p_active_w < 0.0:
        raise ValueError("Cryogenic readout power budget inputs must be non-negative.")
    p_rf_diss = float(n_lines) * p_in_w * (1.0 - 10.0 ** (-atten_db / 10.0))
    return float(p_passive_w + p_rf_diss + p_active_w), float(p_rf_diss)


def _resolve_detuning_mhz(config: dict[str, Any]) -> float | None:
    if config.get("detuning_mhz") is not None:
        return float(config["detuning_mhz"])
    if config.get("delta_mhz") is not None:
        return float(config["delta_mhz"])
    if config.get("f_q_ghz") is not None and config.get("f_r_ghz") is not None:
        return float((float(config["f_q_ghz"]) - float(config["f_r_ghz"])) * 1000.0)
    return None


class QuantumPurcellT1Rule:
    """B58 (Tier 1/2): Single-mode Purcell relaxation-time ceiling T1_P."""

    rule_id = "bounds.quantum_purcell_t1_limit"
    provenance = "Purcell (1946) / Koch et al. (2007): T1_P = (Delta^2 / (2*pi*g^2*kappa)) * F_P."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        delta = _resolve_detuning_mhz(config)
        if (
            delta is None
            or config.get("g_mhz") is None
            or config.get("kappa_mhz") is None
            or config.get("claimed_t1_us") is None
        ):
            return (
                False,
                [],
                "Provide detuning_mhz (or f_q_ghz & f_r_ghz), g_mhz, kappa_mhz, claimed_t1_us.",
            )
        return True, ["dispersive_coupling_single_mode == True"], ""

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
        delta = _resolve_detuning_mhz(config)
        assert delta is not None
        g_mhz = float(config["g_mhz"])
        kappa_mhz = float(config["kappa_mhz"])
        claimed_t1 = float(config["claimed_t1_us"])
        f_p = float(config.get("filter_factor", 1.0))
        if delta == 0.0 or g_mhz <= 0.0 or kappa_mhz <= 0.0 or claimed_t1 <= 0.0 or f_p < 1.0:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.FAIL,
                provenance=self.provenance,
                message="HARD_VIOLATION: non-physical Purcell parameters.",
            )
        t1_p = compute_purcell_t1_us(delta, g_mhz, kappa_mhz, filter_factor=f_p)
        margin = t1_p - claimed_t1
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.PASS if margin >= 0.0 else CheckStatus.FAIL,
            measured=round(claimed_t1, 4),
            limit=round(t1_p, 4),
            margin=round(margin, 4),
            units="us",
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"Purcell T1 claimed {claimed_t1:.2f} us vs ceiling {t1_p:.2f} us "
                f"(margin={margin:+.2f} us)."
            ),
            details={"t1_purcell_us": round(t1_p, 6), "filter_factor": f_p},
        )


class QuantumDispersiveChiRule:
    """B59 (Tier 1/2): Transmon dispersive shift chi consistency & regime check."""

    rule_id = "bounds.quantum_dispersive_chi_bound"
    provenance = (
        "Koch et al., Phys. Rev. A 76, 042319 (2007): chi = -g^2*alpha/(Delta*(Delta+alpha))."
    )

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        delta = _resolve_detuning_mhz(config)
        if (
            delta is None
            or config.get("g_mhz") is None
            or config.get("alpha_mhz") is None
            or config.get("claimed_chi_mhz") is None
        ):
            return (
                False,
                [],
                "Provide delta_mhz (or f_q_ghz & f_r_ghz), g_mhz, alpha_mhz, claimed_chi_mhz.",
            )
        return True, ["transmon_weakly_anharmonic_dispersive == True"], ""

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
        delta = _resolve_detuning_mhz(config)
        assert delta is not None
        g_mhz = float(config["g_mhz"])
        alpha = float(config["alpha_mhz"])
        claimed = float(config["claimed_chi_mhz"])
        if g_mhz <= 0.0 or delta == 0.0 or alpha == 0.0 or (delta + alpha) == 0.0:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.FAIL,
                provenance=self.provenance,
                message="HARD_VIOLATION: invalid/resonant transmon dispersive parameters.",
            )
        chi_th = compute_transmon_dispersive_chi_mhz(g_mhz, delta, alpha)
        g_over_delta = abs(g_mhz / delta)
        tol = float(config.get("tol_mhz", max(0.05, 0.1 * abs(chi_th))))
        err = abs(claimed - chi_th)
        margin = tol - err
        if g_over_delta >= 0.2:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.MODEL_BENCHMARK,
                status=CheckStatus.WARN,
                measured=round(claimed, 6),
                limit=round(chi_th, 6),
                margin=round(margin, 6),
                units="MHz",
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=(
                    f"Outside dispersive regime (|g/Delta|={g_over_delta:.3f} >= 0.2); "
                    f"2nd-order chi={chi_th:.4f} MHz."
                ),
                details={
                    "g_over_delta": round(g_over_delta, 4),
                    "chi_theory_mhz": round(chi_th, 6),
                },
            )
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.PASS if margin >= 0.0 else CheckStatus.FAIL,
            measured=round(claimed, 6),
            limit=round(chi_th, 6),
            margin=round(margin, 6),
            units="MHz",
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"Dispersive chi claimed {claimed:.4f} MHz vs Koch {chi_th:.4f} MHz "
                f"(tol={tol:.4f} MHz, err={err:.4f} MHz)."
            ),
            details={"g_over_delta": round(g_over_delta, 4), "chi_theory_mhz": round(chi_th, 6)},
        )


class QuantumCriticalPhotonRule:
    """B60 (Tier 1/2): Dispersive QND readout critical photon number n_crit ceiling."""

    rule_id = "bounds.quantum_critical_photon_ncrit"
    provenance = "Blais et al. (2004, PRA 69 062320): n_crit = Delta^2 / (4 g^2)."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        delta = _resolve_detuning_mhz(config)
        if delta is None or config.get("g_mhz") is None or config.get("n_bar") is None:
            return False, [], "Provide delta_mhz (or f_q_ghz & f_r_ghz), g_mhz, and n_bar."
        return True, ["qnd_dispersive_readout == True"], ""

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
        delta = _resolve_detuning_mhz(config)
        assert delta is not None
        g_mhz = float(config["g_mhz"])
        n_bar = float(config["n_bar"])
        if g_mhz <= 0.0 or delta == 0.0 or n_bar < 0.0:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.FAIL,
                provenance=self.provenance,
                message="HARD_VIOLATION: non-physical critical photon parameters.",
            )
        n_crit = compute_critical_photon_ncrit(delta, g_mhz)
        margin = n_crit - n_bar
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.PASS if margin >= 0.0 else CheckStatus.FAIL,
            measured=round(n_bar, 4),
            limit=round(n_crit, 4),
            margin=round(margin, 4),
            units="photons",
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"Readout n_bar={n_bar:.2f} vs n_crit={n_crit:.2f} photons "
                f"(margin={margin:+.2f})."
            ),
            details={"n_crit": round(n_crit, 6)},
        )


class QuantumCavesNoiseLimitRule:
    """B61 (Tier 1 axiom): Caves (1982) phase-insensitive amplifier quantum noise floor."""

    rule_id = "bounds.quantum_caves_noise_limit"
    provenance = "C. M. Caves, Phys. Rev. D 26, 1817 (1982): T_n >= (h*f / 2k_B) * (1 - 1/G)."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        if config.get("phase_sensitive") is True:
            return (
                False,
                [],
                "Phase-sensitive single-quadrature amplifier exempt from Caves floor.",
            )
        has_gain = config.get("gain_db") is not None or config.get("gain_lin") is not None
        if (
            config.get("freq") is None
            or not has_gain
            or config.get("claimed_noise_temp_k") is None
        ):
            return False, [], "Provide freq, gain_db (or gain_lin), and claimed_noise_temp_k."
        return True, ["phase_insensitive_linear_amp == True"], ""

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
        if config.get("gain_lin") is not None:
            gain_lin = float(config["gain_lin"])
        else:
            gain_lin = 10.0 ** (parse_db(config["gain_db"]) / 10.0)
        t_claimed = float(config["claimed_noise_temp_k"])
        if freq_hz <= 0.0 or gain_lin < 1.0 or t_claimed < 0.0:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.FAIL,
                provenance=self.provenance,
                message="HARD_VIOLATION: invalid Caves noise-limit parameters.",
            )
        t_min = compute_caves_noise_temp_min_k(freq_hz, gain_lin)
        margin = t_claimed - t_min
        if margin < -1e-12:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.FAIL,
                measured=round(t_claimed, 6),
                limit=round(t_min, 6),
                margin=round(margin, 6),
                units="K",
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=(
                    f"HARD_VIOLATION: claimed noise temp {t_claimed:.4f} K violates Caves "
                    f"quantum limit {t_min:.4f} K."
                ),
                details={"t_n_min_k": round(t_min, 6), "gain_lin": round(gain_lin, 4)},
            )
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.PASS,
            measured=round(t_claimed, 6),
            limit=round(t_min, 6),
            margin=round(margin, 6),
            units="K",
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"Noise temp {t_claimed:.4f} K >= Caves quantum limit {t_min:.4f} K "
                f"(margin={margin:+.4f} K)."
            ),
            details={"t_n_min_k": round(t_min, 6), "gain_lin": round(gain_lin, 4)},
        )


class CryoReadoutPowerBudgetRule:
    """B62 (Tier 1/2): Dilution-refrigerator stage thermal load budget."""

    rule_id = "bounds.cryo_readout_power_budget"
    provenance = "Cryogenic readout heat-load conservation (passive + RF atten + active DC)."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        has_pin = config.get("p_in_w") is not None or config.get("p_in_dbm") is not None
        if (
            config.get("n_lines") is None
            or not has_pin
            or config.get("atten_db") is None
            or config.get("cooling_power_w") is None
        ):
            return (
                False,
                [],
                "Provide n_lines, p_in_w (or p_in_dbm), atten_db, and cooling_power_w.",
            )
        return True, ["thermalized_stage_attenuators == True"], ""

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
        n_lines = int(config["n_lines"])
        if config.get("p_in_w") is not None:
            p_in_w = float(config["p_in_w"])
        else:
            p_in_w = 10.0 ** ((float(config["p_in_dbm"]) - 30.0) / 10.0)
        atten_db = parse_db(config["atten_db"])
        cooling_w = float(config["cooling_power_w"])
        p_pass = float(config.get("p_passive_w", 0.0))
        p_act = float(config.get("p_active_w", 0.0))
        if (
            n_lines < 0
            or p_in_w < 0.0
            or atten_db < 0.0
            or cooling_w <= 0.0
            or p_pass < 0.0
            or p_act < 0.0
        ):
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.FAIL,
                provenance=self.provenance,
                message="HARD_VIOLATION: negative power or non-positive cooling capacity.",
            )
        p_tot, p_rf = compute_cryo_stage_power_w(
            n_lines, p_in_w, atten_db, p_passive_w=p_pass, p_active_w=p_act
        )
        margin = cooling_w - p_tot
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.PASS if margin >= 0.0 else CheckStatus.FAIL,
            measured=round(p_tot, 9),
            limit=round(cooling_w, 9),
            margin=round(margin, 9),
            units="W",
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"Cryo stage load {p_tot:.3e} W vs cooling {cooling_w:.3e} W "
                f"(margin={margin:+.3e} W)."
            ),
            details={
                "p_rf_dissipated_w": p_rf,
                "p_passive_w": p_pass,
                "p_active_w": p_act,
            },
        )
