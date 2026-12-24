"""Rule B29 (Tier 2): Multisection Binomial & Chebyshev quarter-wave transformer bandwidth."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractSpec
from rfauto_contract.core.units import parse_db, parse_dimensionless, parse_impedance_ohm


def compute_multisection_max_fbw(
    z0_ohm: float,
    zl_ohm: float,
    n_sections: int,
    max_gamma: float,
    *,
    prototype: str = "chebyshev",
) -> float:
    """Exact theoretical maximum fractional bandwidth FBW = Δf/f0 (Pozar §5.5–§5.6).

    For N=1 returns the exact single-section quarter-wave transformer identity (Eq. 5.47).
    For N>=2 returns the Binomial (Eq. 5.56) or Chebyshev equiripple (Eq. 5.63) bound.
    Returns values in [0.0, 2.0].
    """
    if z0_ohm <= 0.0 or zl_ohm <= 0.0 or n_sections < 1:
        raise ValueError("Require z0_ohm > 0, zl_ohm > 0, n_sections >= 1.")
    if not (0.0 < max_gamma < 1.0):
        raise ValueError("Require 0 < max_gamma < 1.")
    if math.isclose(z0_ohm, zl_ohm, rel_tol=1e-12):
        return 2.0

    proto = prototype.lower()
    if n_sections == 1:
        ratio = (max_gamma / math.sqrt(1.0 - max_gamma**2)) * (
            2.0 * math.sqrt(z0_ohm * zl_ohm) / abs(zl_ohm - z0_ohm)
        )
        if ratio >= 1.0:
            return 2.0
        theta_m = math.acos(max(-1.0, min(1.0, ratio)))
        return float(max(0.0, 2.0 - (4.0 / math.pi) * theta_m))

    ln_ratio = abs(math.log(zl_ohm / z0_ohm))
    if proto == "binomial":
        # Pozar Eq. (5.56): Gamma(theta) = 2^(-N-1) * ln(ZL/Z0) * (2 cos theta)^N
        #                = 0.5 * ln(ZL/Z0) * cos^N(theta).
        a_coeff = (2.0 ** (-(n_sections + 1))) * ln_ratio
        if a_coeff <= 0.0:
            return 2.0
        cos_theta = 0.5 * ((max_gamma / a_coeff) ** (1.0 / n_sections))
        if cos_theta >= 1.0:
            return 2.0
        theta_m = math.acos(max(-1.0, min(1.0, cos_theta)))
        return float(max(0.0, 2.0 - (4.0 / math.pi) * theta_m))

    # Chebyshev equiripple transformer (Pozar §5.6)
    arg = ln_ratio / (2.0 * max_gamma)
    if arg <= 1.0:
        return 2.0
    sec_theta = math.cosh(math.acosh(arg) / n_sections)
    cos_theta = 1.0 / sec_theta
    theta_m = math.acos(max(-1.0, min(1.0, cos_theta)))
    return float(max(0.0, 2.0 - (4.0 / math.pi) * theta_m))


class MultisectionTransformerRule:
    """B29 (Tier 2): Max fractional bandwidth of N-section Binomial/Chebyshev transformer."""

    rule_id = "bounds.multisection_transformer"
    provenance = "D. M. Pozar, Microwave Engineering, 4th Ed., §5.4–§5.6 (Eq. 5.47, 5.56, 5.63)."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        for key in ("z0_ohm", "zl_ohm", "n_sections", "target_fbw"):
            if config.get(key) is None:
                return False, [], f"Missing required {key!r}."
        if config.get("target_s11_db") is None and config.get("max_gamma") is None:
            return False, [], "Provide 'target_s11_db' or 'max_gamma'."
        proto = str(config.get("prototype", "chebyshev")).lower()
        if proto not in ("chebyshev", "binomial"):
            return False, [], f"Unsupported prototype {proto!r}; use 'chebyshev' or 'binomial'."
        return (
            True,
            ["real_frequency_independent_load == True", f"prototype == {proto}"],
            "",
        )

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

        z0 = parse_impedance_ohm(config["z0_ohm"])
        zl = parse_impedance_ohm(config["zl_ohm"])
        n_sec = int(parse_dimensionless(config["n_sections"]))
        proto = str(config.get("prototype", "chebyshev")).lower()
        target_fbw = parse_dimensionless(config["target_fbw"])
        if config.get("max_gamma") is not None:
            gamma_m = parse_dimensionless(config["max_gamma"])
        else:
            s11_db = parse_db(config["target_s11_db"])
            gamma_m = 10.0 ** (-abs(s11_db) / 20.0)
        if n_sec < 1 or not (0.0 < gamma_m < 1.0) or z0 <= 0.0 or zl <= 0.0:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.CONDITIONAL_BOUND,
                status=CheckStatus.OUT_OF_SCOPE,
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message="Abstained: require z0, zl > 0, n_sections >= 1, 0 < max_gamma < 1.",
            )

        max_fbw = compute_multisection_max_fbw(z0, zl, n_sec, gamma_m, prototype=proto)
        margin = max_fbw - target_fbw
        passed = margin >= 0.0
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.PASS if passed else CheckStatus.FAIL,
            measured=target_fbw,
            limit=max_fbw,
            margin=margin,
            units="FBW",
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"{n_sec}-section {proto} ({z0:g}->{zl:g} Ohm, |Γ|≤{gamma_m:.4f}) "
                f"max FBW={max_fbw * 100:.2f}% vs target {target_fbw * 100:.2f}%."
            ),
            remediation_hint=(
                None
                if passed
                else (
                    "Increase n_sections, switch binomial->chebyshev, or relax target_s11_db."
                )
            ),
            details={"max_fbw": max_fbw, "max_gamma": gamma_m, "n_sections": n_sec},
        )
