"""Rule B6: Cascaded Friis noise figure lower bound with arbitrary physical temperature support."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractSpec
from rfauto_contract.core.units import db_to_linear_power, linear_power_to_db, parse_db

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
