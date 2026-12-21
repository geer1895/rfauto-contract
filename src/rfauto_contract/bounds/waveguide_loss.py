"""Rule B31 (Tier 2): Exact rectangular waveguide TE10 conductor wall attenuation."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from rfauto_contract.bounds.waveguide_cutoff import compute_rect_wg_cutoff_hz
from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractSpec
from rfauto_contract.core.units import (
    parse_db,
    parse_dimensionless,
    parse_frequency_hz,
    parse_length_m,
)

_C0 = 299_792_458.0
_MU0 = 4.0e-7 * math.pi
_ETA0 = 376.730313668
_NP_TO_DB = 8.685889638065035


def compute_rect_wg_te10_alpha_db_per_m(
    a_m: float,
    b_m: float,
    freq_hz: float,
    *,
    sigma_s_per_m: float = 5.8e7,
    er: float = 1.0,
) -> float:
    """Exact TE10 wall attenuation α_c (dB/m) per Pozar §3.3 Eq. (3.96).

    Returns math.inf for evanescent frequencies f <= f_c,TE10.
    """
    if a_m <= 0.0 or b_m <= 0.0 or sigma_s_per_m <= 0.0 or er <= 0.0 or freq_hz <= 0.0:
        raise ValueError("Waveguide geometry, conductivity, er, and freq must be positive.")
    fc = compute_rect_wg_cutoff_hz(a_m, b_m, 1, 0, er=er)
    if freq_hz <= fc:
        return math.inf
    w = 2.0 * math.pi * freq_hz
    k = w * math.sqrt(er) / _C0
    beta = math.sqrt(max(k**2 - (math.pi / a_m) ** 2, 1e-18))
    rs = math.sqrt(w * _MU0 / (2.0 * sigma_s_per_m))
    eta = _ETA0 / math.sqrt(er)
    alpha_np = (rs / (a_m**3 * b_m * beta * k * eta)) * (2.0 * b_m * math.pi**2 + a_m**3 * k**2)
    return float(alpha_np * _NP_TO_DB)


class WaveguideWallLossRule:
    """B31 (Tier 2): Lower bound on rectangular WG TE10 insertion loss from wall skin loss."""

    rule_id = "bounds.waveguide_wall_loss"
    provenance = "D. M. Pozar, Microwave Engineering, 4th Ed., §3.3, Eq. (3.96)."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        for key in ("a", "b", "freq", "length", "max_loss_db"):
            if config.get(key) is None:
                return False, [], f"Missing required {key!r}."
        a_m = parse_length_m(config["a"])
        b_m = parse_length_m(config["b"])
        freq_hz = parse_frequency_hz(config["freq"])
        er = parse_dimensionless(config.get("er", 1.0))
        fc = compute_rect_wg_cutoff_hz(a_m, b_m, 1, 0, er=er)
        if freq_hz <= fc:
            return (
                False,
                [],
                f"Frequency {freq_hz / 1e9:.3f} GHz <= TE10 cutoff "
                f"{fc / 1e9:.3f} GHz (evanescent).",
            )
        return True, ["propagating_te10_mode == True", "smooth_metallic_walls == True"], ""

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

        a_m = parse_length_m(config["a"])
        b_m = parse_length_m(config["b"])
        freq_hz = parse_frequency_hz(config["freq"])
        length_m = parse_length_m(config["length"])
        sigma = float(config.get("sigma_s_per_m", 5.8e7))
        er = parse_dimensionless(config.get("er", 1.0))
        max_loss_db = abs(parse_db(config["max_loss_db"]))
        alpha_db_m = compute_rect_wg_te10_alpha_db_per_m(
            a_m, b_m, freq_hz, sigma_s_per_m=sigma, er=er
        )
        min_loss_db = alpha_db_m * length_m
        margin = max_loss_db - min_loss_db
        passed = margin >= 0.0
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.PASS if passed else CheckStatus.FAIL,
            measured=min_loss_db,
            limit=max_loss_db,
            margin=margin,
            units="dB",
            worst_freq_hz=freq_hz,
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"TE10 wall loss = {min_loss_db:.4f} dB ({alpha_db_m:.3f} dB/m) "
                f"vs budget {max_loss_db:.4f} dB."
            ),
            remediation_hint=(
                None
                if passed
                else (
                    "Shorten waveguide run, use Ag/Cu plating, or step up to a larger guide."
                )
            ),
            details={"alpha_db_per_m": alpha_db_m, "min_loss_db": min_loss_db},
        )
