"""Rule B32 (Tier 1): Exact differential pair intra-pair skew to SCD21 mode conversion."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractSpec
from rfauto_contract.core.units import parse_db, parse_frequency_hz, parse_time_s


def compute_skew_mode_conversion(
    freq_hz: float, skew_s: float, *, s21_lin: float = 1.0
) -> tuple[float, float]:
    """Return exact (|S_DD21|, |S_CD21|) for uniform intra-pair timing skew Δt.

    Power conservation identity: |S_DD21|^2 + |S_CD21|^2 == |S_21|^2 identically.
    """
    if freq_hz < 0.0 or skew_s < 0.0 or s21_lin < 0.0:
        raise ValueError("freq_hz, skew_s, and s21_lin must be non-negative.")
    phi = math.pi * freq_hz * skew_s
    return float(s21_lin * abs(math.cos(phi))), float(s21_lin * abs(math.sin(phi)))


class DiffSkewModeConversionRule:
    """B32 (Tier 1): Exact SCD21 mode-conversion ceiling caused by intra-pair skew Δt."""

    rule_id = "bounds.diff_skew_mode_conversion"
    provenance = "IEEE 802.3 mixed-mode S-parameters; Hall & Heck, Advanced Signal Integrity."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        for key in ("freq", "skew", "max_scd21_db"):
            if config.get(key) is None:
                return False, [], f"Missing required {key!r}."
        return True, ["matched_loss_lanes == True", "pure_intrapair_skew == True"], ""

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

        freq_hz = parse_frequency_hz(config["freq"])
        skew_s = abs(parse_time_s(config["skew"]))
        s21_db = float(config.get("s21_db", 0.0))
        s21_lin = 10.0 ** (s21_db / 20.0)
        max_scd21_db = parse_db(config["max_scd21_db"])
        sdd, scd = compute_skew_mode_conversion(freq_hz, skew_s, s21_lin=s21_lin)
        scd_db = 20.0 * math.log10(max(scd, 1e-12))
        margin = max_scd21_db - scd_db
        passed = margin >= 0.0
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.PASS if passed else CheckStatus.FAIL,
            measured=scd_db,
            limit=max_scd21_db,
            margin=margin,
            units="dB",
            worst_freq_hz=freq_hz,
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"Skew={skew_s * 1e12:.2f} ps at {freq_hz / 1e9:.2f} GHz forces "
                f"|SCD21|={scd_db:.2f} dB (limit <= {max_scd21_db:.2f} dB)."
            ),
            remediation_hint=(
                None
                if passed
                else (
                    "Tighten intra-pair length matching, reduce weave skew, or lower band."
                )
            ),
            details={"scd21_db": scd_db, "sdd21_lin": sdd, "scd21_lin": scd},
        )
