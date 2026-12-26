"""Rule B17: RF Link Budget (FSPL + thermal kTB noise floor) & Shannon Capacity bound."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractSpec
from rfauto_contract.core.units import (
    parse_db,
    parse_frequency_hz,
    parse_gain_dbi,
    parse_length_m,
    parse_power_dbm,
)

_C0 = 299_792_458.0
_K_BOLTZMANN = 1.380649e-23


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
