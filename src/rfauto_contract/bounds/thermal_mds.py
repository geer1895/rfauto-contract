"""Rule B38 (Tier 1): Exact kTB thermal noise floor & minimum detectable signal (MDS)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractSpec
from rfauto_contract.core.units import (
    parse_db,
    parse_dimensionless,
    parse_frequency_hz,
    parse_power_dbm,
)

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
