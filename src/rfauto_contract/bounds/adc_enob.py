"""Rule B28 (Tier 1): Ideal ADC quantization + aperture-jitter SNR & ENOB ceiling."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractSpec
from rfauto_contract.core.units import parse_frequency_hz, parse_time_s


def compute_adc_enob_ceiling(
    n_bits: float, f_in_hz: float, jitter_s: float
) -> tuple[float, float, float]:
    """Return (snr_quant_db, snr_jitter_db, enob_ceiling) for ideal full-scale sine wave."""
    snr_q_db = 6.0206 * n_bits + 1.7609
    if jitter_s <= 0.0:
        return snr_q_db, math.inf, n_bits
    snr_j_db = -20.0 * math.log10(2.0 * math.pi * f_in_hz * jitter_s)
    # Power sum of uncorrelated noise sources
    total_lin = 1.0 / (10.0 ** (-snr_q_db / 10.0) + 10.0 ** (-snr_j_db / 10.0))
    sinad_db = 10.0 * math.log10(total_lin)
    enob = (sinad_db - 1.7609) / 6.0206
    return float(snr_q_db), float(snr_j_db), float(enob)


class AdcEnobJitterRule:
    """B28 (Tier 1): Enforce clock aperture-jitter + quantization ENOB ceiling."""

    rule_id = "bounds.thermal_noise_adc_enob"
    provenance = "R. H. Walden, IEEE JSAC, 1999; IEEE Std 1241."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        for key in ("n_bits", "f_in", "jitter", "target_enob"):
            if config.get(key) is None:
                return False, [], f"Missing required {key!r}."
        return True, ["full_scale_sinusoid == True"], ""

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

        n_bits = float(config["n_bits"])
        f_in = parse_frequency_hz(config["f_in"])
        jitter_s = parse_time_s(config["jitter"])
        target_enob = float(config["target_enob"])
        snr_q, snr_j, enob_max = compute_adc_enob_ceiling(n_bits, f_in, jitter_s)
        margin = enob_max - target_enob
        passed = margin >= 0.0
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.PASS if passed else CheckStatus.FAIL,
            measured=target_enob,
            limit=enob_max,
            margin=margin,
            units="bits",
            worst_freq_hz=f_in,
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"ADC ENOB ceiling={enob_max:.2f} bits vs target {target_enob:.2f} bits "
                f"(SNR_q={snr_q:.1f} dB, SNR_j={snr_j:.1f} dB)."
            ),
            remediation_hint=(
                None
                if passed
                else (
                    "Reduce clock RMS jitter, lower input IF frequency, "
                    "or increase ADC resolution."
                )
            ),
            details={"snr_quant_db": snr_q, "snr_jitter_db": snr_j, "enob_max": enob_max},
        )
