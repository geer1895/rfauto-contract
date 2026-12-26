"""Rule B39 (Tier 1): Exact RMS EVM lower bound from SNR and Gaussian LO phase noise."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractSpec
from rfauto_contract.core.units import parse_db, parse_dimensionless, parse_percent_points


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
