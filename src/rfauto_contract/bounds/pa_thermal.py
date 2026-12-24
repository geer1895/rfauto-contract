"""Rule B36 (Tier 1): Exact PA DC-to-RF energy balance & thermal junction temperature ceiling."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractSpec
from rfauto_contract.core.units import parse_db, parse_dimensionless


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
            p_out_w = 10.0 ** ((parse_db(config["p_out_dbm"]) - 30.0) / 10.0)
        raw_pae = parse_dimensionless(config["pae"])
        if 1.0 < raw_pae <= 1.5 or raw_pae > 100.0:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.FAIL,
                measured=raw_pae,
                limit=1.0,
                margin=1.0 - raw_pae,
                units="ratio",
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=(
                    f"Invalid pae={raw_pae:g}: expected fraction in (0, 1] or percentage "
                    "in (1.5, 100]."
                ),
            )
        pae = raw_pae / 100.0 if raw_pae > 1.5 else raw_pae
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
