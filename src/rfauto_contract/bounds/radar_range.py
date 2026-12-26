"""Rule B24 (Tier 1): Exact monostatic radar range equation (R^-4 scaling) & SNR ceiling."""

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


def compute_radar_rx_power_dbm(
    freq_hz: float,
    range_m: float,
    tx_power_dbm: float,
    gt_dbi: float,
    gr_dbi: float,
    rcs_m2: float,
    *,
    losses_db: float = 0.0,
) -> float:
    """Exact monostatic radar equation received power in dBm."""
    if freq_hz <= 0.0 or range_m <= 0.0:
        raise ValueError("freq_hz and range_m must be strictly positive.")
    lam = _C0 / freq_hz
    pt_w = 10.0 ** ((tx_power_dbm - 30.0) / 10.0)
    gt = 10.0 ** (gt_dbi / 10.0)
    gr = 10.0 ** (gr_dbi / 10.0)
    loss = 10.0 ** (losses_db / 10.0)
    pr_w = (pt_w * gt * gr * lam * lam * rcs_m2) / (((4.0 * math.pi) ** 3) * (range_m**4) * loss)
    return float(10.0 * math.log10(max(pr_w, 1e-30)) + 30.0)


class RadarRangeEquationRule:
    """B24 (Tier 1): Enforce exact monostatic radar received-power and SNR ceilings."""

    rule_id = "bounds.radar_range_equation"
    provenance = "M. I. Skolnik, Radar Handbook, 3rd Ed., Ch. 1; Pozar §14.1."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        for key in ("freq", "range", "tx_power_dbm", "rcs_m2", "bandwidth", "target_snr_db"):
            if config.get(key) is None:
                return False, [], f"Missing required {key!r}."
        return True, ["monostatic_free_space == True"], ""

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
        rng_m = parse_length_m(config["range"])
        tx_dbm = parse_power_dbm(config["tx_power_dbm"])
        gt = parse_gain_dbi(config.get("tx_gain_dbi", 0.0))
        gr = parse_gain_dbi(config.get("rx_gain_dbi", gt))
        rcs = float(config["rcs_m2"])
        bw_hz = parse_frequency_hz(config["bandwidth"])
        nf_db = parse_db(config.get("rx_nf_db", 0.0))
        losses_db = parse_db(config.get("losses_db", 0.0))
        temp_k = float(config.get("temp_k", 290.0))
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

        pr_dbm = compute_radar_rx_power_dbm(
            freq_hz, rng_m, tx_dbm, gt, gr, rcs, losses_db=losses_db
        )
        n_dbm = 10.0 * math.log10(_K_BOLTZMANN * temp_k * bw_hz * 1e3) + nf_db
        snr_db = pr_dbm - n_dbm
        tgt_snr = parse_db(config["target_snr_db"])
        margin = snr_db - tgt_snr
        passed = margin >= 0.0
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.PASS if passed else CheckStatus.FAIL,
            measured=snr_db,
            limit=tgt_snr,
            margin=margin,
            units="dB",
            worst_freq_hz=freq_hz,
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"Radar SNR={snr_db:.2f} dB vs target {tgt_snr:.2f} dB "
                f"(P_r={pr_dbm:.2f} dBm, N={n_dbm:.2f} dBm, R={rng_m/1e3:.2f} km)."
            ),
            remediation_hint=(
                None
                if passed
                else "Increase transmit power, antenna gain, integration time, or reduce range."
            ),
            details={"rx_power_dbm": pr_dbm, "noise_floor_dbm": n_dbm},
        )
