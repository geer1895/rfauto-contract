"""Core RF active amplifier, thermal, and noise-figure cascade bounds (4 rules)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from rfauto_contract.bounds.packs._common import _parse_finite_float
from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractSpec
from rfauto_contract.core.protocols import BoundRule
from rfauto_contract.core.units import (
    db_to_linear_power,
    linear_power_to_db,
    parse_db,
    parse_dimensionless,
    parse_efficiency_ratio,
    parse_power_dbm,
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
        try:
            obo_check = parse_db(config["obo_db"])
            _parse_finite_float(
                config.get("doherty_peak_obo_db", 6.0206),
                "doherty_peak_obo_db",
                positive=True,
            )
        except ValueError as exc:
            return False, [], str(exc)
        if obo_check < 0.0:
            return False, [], "obo_db must be >= 0 dB."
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
        peak_obo = _parse_finite_float(
            config.get("doherty_peak_obo_db", 6.0206),
            "doherty_peak_obo_db",
            positive=True,
        )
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

        try:
            temp_k = _parse_finite_float(
                config.get("physical_temp_k", config.get("ambient_temp_k", IEEE_T0_K)),
                "physical_temp_k",
                positive=True,
            )
        except ValueError as exc:
            return False, assumptions, str(exc)
        has_cryo_override = "physical_temp_k" in config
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

        temp_k = _parse_finite_float(
            config.get("physical_temp_k", config.get("ambient_temp_k", IEEE_T0_K)),
            "physical_temp_k",
            positive=True,
        )
        target_nf_db = parse_db(config["target_system_nf_db"])
        if target_nf_db < 0.0:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.FAIL,
                measured=target_nf_db,
                limit=0.0,
                margin=target_nf_db,
                units="dB",
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=f"HARD_VIOLATION: negative target_system_nf_db={target_nf_db:g} dB.",
            )
        if isinstance(config.get("stages"), list) and config["stages"]:
            try:
                stages = [
                    (parse_db(st["nf_db"]), parse_db(st.get("gain_db", 0.0)))
                    for st in config["stages"]
                ]
                if any(nf_s < 0.0 for nf_s, _ in stages):
                    raise ValueError("stage nf_db must be >= 0 dB.")
                nf_floor_db = compute_friis_nf_db(stages)
            except (KeyError, TypeError, ValueError) as exc:
                return CheckResult(
                    rule_id=self.rule_id,
                    category="bound",
                    tier=VerdictTier.CONDITIONAL_BOUND,
                    status=CheckStatus.OUT_OF_SCOPE,
                    assumptions_checked=assumptions,
                    provenance=self.provenance,
                    message=f"Abstained: {exc}",
                )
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
        try:
            theta_rad = (
                math.radians(
                    _parse_finite_float(
                        config["half_conduction_angle_deg"],
                        "half_conduction_angle_deg",
                    )
                )
                if config.get("half_conduction_angle_deg") is not None
                else None
            )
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
        if t_amb < -273.15 or t_j_max < -273.15:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.CONDITIONAL_BOUND,
                status=CheckStatus.ERROR,
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=(
                    "Invalid temperature: t_ambient_c and t_j_max_c must be >= -273.15 C (0 K)."
                ),
            )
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


def get_rules() -> list[tuple[BoundRule, tuple[str, ...]]]:
    """Return (rule_instance, yaml_aliases) pairs for this bound pack."""
    return [
        (DohertyBackoffEfficiencyRule(), ('doherty_eff', 'obo_efficiency')),
        (FriisNoiseRule(), ('friis',)),
        (PaEfficiencyRule(), ('pa_eff',)),
        (PaThermalJunctionRule(), ('pa_thermal', 'junction_temp')),
    ]
