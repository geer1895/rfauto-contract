"""Rule B21 (Tier 2): Microstrip Hammerstad-Jensen eps_eff, transverse & surface-wave cutoff."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractSpec
from rfauto_contract.core.units import parse_dimensionless, parse_frequency_hz, parse_length_m

_C0 = 299_792_458.0


def compute_microstrip_eps_eff(w_over_h: float, er: float) -> float:
    """Hammerstad-Jensen static effective relative permittivity eps_eff for microstrip."""
    if w_over_h <= 0.0 or er < 1.0:
        raise ValueError("Require w/h > 0 and er >= 1.")
    base = 0.5 * (er + 1.0) + 0.5 * (er - 1.0) / math.sqrt(1.0 + 12.0 / w_over_h)
    if w_over_h < 1.0:
        base += 0.5 * (er - 1.0) * 0.04 * (1.0 - w_over_h) ** 2
    return float(base)


def compute_microstrip_higher_mode_cutoffs_hz(
    w_m: float, h_m: float, er: float
) -> tuple[float, float]:
    """Return (f_transverse_hz, f_te1_surface_wave_hz)."""
    f_t = _C0 / (2.0 * math.sqrt(er) * (w_m + 0.4 * h_m))
    f_te1 = _C0 / (4.0 * h_m * math.sqrt(max(er - 1.0, 1e-12))) if er > 1.0 else math.inf
    return float(f_t), float(f_te1)


class MicrostripModeRule:
    """B21 (Tier 2): Guard quasi-TEM microstrip operation below transverse/surface-wave modes."""

    rule_id = "bounds.microstrip_dispersion_mode"
    provenance = "Hammerstad & Jensen (IMS 1980); D. M. Pozar, Microwave Engineering, §3.8."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        for key in ("freq_max", "trace_width", "substrate_height", "er"):
            if config.get(key) is None:
                return False, [], f"Missing required {key!r}."
        return True, ["quasi_tem_microstrip == True"], ""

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

        f_max = parse_frequency_hz(config["freq_max"])
        w_m = parse_length_m(config["trace_width"])
        h_m = parse_length_m(config["substrate_height"])
        er = parse_dimensionless(config["er"])
        eps_eff = compute_microstrip_eps_eff(w_m / h_m, er)
        f_t, f_te1 = compute_microstrip_higher_mode_cutoffs_hz(w_m, h_m, er)
        f_lim = min(f_t, f_te1)
        margin_ghz = (f_lim - f_max) / 1e9
        passed = f_max < f_lim
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.PASS if passed else CheckStatus.FAIL,
            measured=f_max / 1e9,
            limit=f_lim / 1e9,
            margin=margin_ghz,
            units="GHz",
            worst_freq_hz=f_max,
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"Microstrip eps_eff={eps_eff:.3f}, f_max={f_max/1e9:.2f} GHz vs "
                f"min higher-mode cutoff={f_lim/1e9:.2f} GHz "
                f"(f_T={f_t/1e9:.2f}, f_TE1={f_te1/1e9:.2f} GHz)."
            ),
            remediation_hint=(
                None
                if passed
                else "Use thinner substrate (smaller h), lower er, or switch to CPWG / stripline."
            ),
            details={
                "eps_eff": eps_eff,
                "f_transverse_ghz": f_t / 1e9,
                "f_te1_surface_ghz": f_te1 / 1e9 if math.isfinite(f_te1) else None,
            },
        )
