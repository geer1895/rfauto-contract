"""Rule B25 (Tier 1): Foschini-Telatar MIMO channel capacity & Jensen upper bound."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractSpec
from rfauto_contract.core.units import parse_db, parse_frequency_hz


def compute_mimo_jensen_upper_bound_bps(
    bandwidth_hz: float, snr_db: float, n_tx: int, n_rx: int, frob_norm_sq: float | None = None
) -> float:
    """Jensen upper bound C <= B * r * log2(1 + (SNR / N_tx) * (||H||_F^2 / r))."""
    r = min(n_tx, n_rx)
    h_sq = float(n_tx * n_rx) if frob_norm_sq is None else float(frob_norm_sq)
    snr_lin = 10.0 ** (snr_db / 10.0)
    return float(bandwidth_hz * r * math.log2(1.0 + (snr_lin / n_tx) * (h_sq / r)))


def compute_mimo_svd_capacity_bps(
    bandwidth_hz: float, snr_db: float, singular_values: list[float], n_tx: int
) -> float:
    """Exact equal-power Foschini-Telatar MIMO capacity from channel singular values."""
    snr_lin = 10.0 ** (snr_db / 10.0)
    return float(
        bandwidth_hz * sum(math.log2(1.0 + (snr_lin / n_tx) * (sv * sv)) for sv in singular_values)
    )


class MimoCapacitySvdRule:
    """B25 (Tier 1): Enforce exact Foschini-Telatar / Jensen MIMO spectral efficiency ceiling."""

    rule_id = "bounds.mimo_capacity_svd"
    provenance = "I. E. Telatar, Eur. Trans. Telecomm., 1999; Foschini & Gans, 1998."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        for key in ("bandwidth", "snr_db", "n_tx", "n_rx", "target_rate_bps"):
            if config.get(key) is None:
                return False, [], f"Missing required {key!r}."
        return True, ["equal_power_gaussian_inputs == True"], ""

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

        bw_hz = parse_frequency_hz(config["bandwidth"])
        snr_db = parse_db(config["snr_db"])
        n_tx = int(config["n_tx"])
        n_rx = int(config["n_rx"])
        target_bps = float(config["target_rate_bps"])

        if config.get("singular_values") is not None:
            sv = [float(x) for x in config["singular_values"]]
            cap_bps = compute_mimo_svd_capacity_bps(bw_hz, snr_db, sv, n_tx)
            frob_sq = float(np.sum(np.square(sv)))
        else:
            frob_sq = (
                float(config["frob_norm_sq"])
                if config.get("frob_norm_sq") is not None
                else float(n_tx * n_rx)
            )
            cap_bps = compute_mimo_jensen_upper_bound_bps(bw_hz, snr_db, n_tx, n_rx, frob_sq)

        margin_mbps = (cap_bps - target_bps) / 1e6
        passed = cap_bps >= target_bps
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.PASS if passed else CheckStatus.FAIL,
            measured=target_bps / 1e6,
            limit=cap_bps / 1e6,
            margin=margin_mbps,
            units="Mbps",
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"{n_tx}x{n_rx} MIMO target {target_bps/1e6:.2f} Mbps vs "
                f"ceiling {cap_bps/1e6:.2f} Mbps (SNR={snr_db:.1f} dB)."
            ),
            details={"capacity_mbps": cap_bps / 1e6, "frob_norm_sq": frob_sq},
        )
