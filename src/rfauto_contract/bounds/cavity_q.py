"""Rule B26 (Tier 2): Exact metallic cavity unloaded Q_u (rect TE101 / cyl TM010 / TE011)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractSpec
from rfauto_contract.core.units import parse_dimensionless, parse_length_m

_C0 = 299_792_458.0
_MU0 = 4.0e-7 * math.pi
_ETA0 = 376.730313668


def compute_rect_te101_qu(
    a_m: float,
    b_m: float,
    d_m: float,
    *,
    er: float = 1.0,
    tan_delta: float = 0.0,
    sigma_s_per_m: float = 5.8e7,
) -> float:
    """Exact unloaded Q_u for rectangular metallic cavity TE_101 mode (Pozar Eq. 6.46)."""
    eta = _ETA0 / math.sqrt(er)
    f_res = (_C0 / (2.0 * math.sqrt(er))) * math.sqrt((1.0 / a_m) ** 2 + (1.0 / d_m) ** 2)
    rs = math.sqrt(math.pi * f_res * _MU0 / sigma_s_per_m)
    k_ad = (a_m**2 + d_m**2) ** 1.5
    denom_geo = 2.0 * (a_m**3) * b_m + 2.0 * b_m * (d_m**3) + a_m * (d_m**3) + (a_m**3) * d_m
    q_c = (k_ad * b_m * eta * math.pi) / (2.0 * rs * denom_geo)
    inv_q = (1.0 / q_c) + max(tan_delta, 0.0)
    return float(1.0 / inv_q) if inv_q > 0.0 else math.inf


def compute_cyl_tm010_qu(
    radius_m: float,
    height_m: float,
    *,
    er: float = 1.0,
    tan_delta: float = 0.0,
    sigma_s_per_m: float = 5.8e7,
) -> float:
    """Exact unloaded Q_u for cylindrical metallic cavity TM_010 mode (Pozar Eq. 6.60)."""
    p01 = 2.404825557695773
    eta = _ETA0 / math.sqrt(er)
    f_res = (_C0 * p01) / (2.0 * math.pi * radius_m * math.sqrt(er))
    rs = math.sqrt(math.pi * f_res * _MU0 / sigma_s_per_m)
    q_c = (eta * p01) / (2.0 * rs * (1.0 + radius_m / height_m))
    inv_q = (1.0 / q_c) + max(tan_delta, 0.0)
    return float(1.0 / inv_q) if inv_q > 0.0 else math.inf


class CavityQFactorRule:
    """B26 (Tier 2): Reject target unloaded Q_u exceeding metallic cavity physics."""

    rule_id = "bounds.q_factor_resonator_cavity"
    provenance = "D. M. Pozar, Microwave Engineering, 4th Ed., §6.3 (Eq. 6.46 & 6.60)."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        geom = str(config.get("geometry", "rectangular")).lower()
        if geom not in ("rectangular", "cylindrical"):
            return (
                False,
                [],
                f"Unsupported cavity geometry {geom!r} (expected 'rectangular' or 'cylindrical').",
            )
        if config.get("target_qu") is None:
            return False, [], "Missing required 'target_qu'."
        if geom == "rectangular" and not all(config.get(k) for k in ("a", "b", "d")):
            return False, [], "Rectangular TE101 cavity requires 'a', 'b', 'd'."
        if geom == "cylindrical" and not all(config.get(k) for k in ("radius", "height")):
            return False, [], "Cylindrical TM010 cavity requires 'radius' and 'height'."
        return True, [f"cavity_geometry == {geom}"], ""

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

        geom = str(config.get("geometry", "rectangular")).lower()
        er = parse_dimensionless(config.get("er", 1.0))
        tan_d = parse_dimensionless(config.get("tan_delta", 0.0))
        sigma = float(config.get("sigma_s_per_m", 5.8e7))
        if geom == "rectangular":
            qu_max = compute_rect_te101_qu(
                parse_length_m(config["a"]),
                parse_length_m(config["b"]),
                parse_length_m(config["d"]),
                er=er,
                tan_delta=tan_d,
                sigma_s_per_m=sigma,
            )
        else:
            qu_max = compute_cyl_tm010_qu(
                parse_length_m(config["radius"]),
                parse_length_m(config["height"]),
                er=er,
                tan_delta=tan_d,
                sigma_s_per_m=sigma,
            )
        target_qu = float(config["target_qu"])
        margin = qu_max - target_qu
        passed = margin >= 0.0
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.PASS if passed else CheckStatus.FAIL,
            measured=target_qu,
            limit=qu_max,
            margin=margin,
            units="Qu",
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=f"{geom.title()} cavity Qu_max={qu_max:.1f} vs target Qu={target_qu:.1f}.",
            remediation_hint=(
                None
                if passed
                else "Enlarge cavity volume, silver-plate walls, or use lower tan_delta dielectric."
            ),
        )
