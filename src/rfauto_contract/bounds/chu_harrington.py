"""Rule B4: Guarded Chu-Harrington / McLean / Yaghjian-Best / Bode-Fano small-antenna bound."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractSpec
from rfauto_contract.core.units import (
    db_to_linear_mag,
    parse_bool,
    parse_db,
    parse_dimensionless,
    parse_frequency_hz,
    parse_length_m,
)

SPEED_OF_LIGHT_M_S = 299_792_458.0
_VALID_GROUND_MODES = frozenset(
    {"full_chassis_included", "infinite_pec_image", "free_space_isolated"}
)


def compute_chu_q(ka: float, *, dual_mode: bool = False) -> float:
    """Exact McLean closed-form Chu radiation Q lower bound for sphere size ka."""
    if ka <= 0.0 or not math.isfinite(ka):
        raise ValueError(f"ka must be finite and > 0, got {ka!r}")
    inv_ka = 1.0 / ka
    c_pol = 0.5 if dual_mode else 1.0
    return c_pol * inv_ka**3 + inv_ka


def compute_exact_rlc_fbw(q_loaded: float, *, max_gamma: float) -> float:
    """Exact series-RLC arithmetic fractional bandwidth for unmatched single resonance.

    Eliminates the +1.55% (Q=2) to +22.47% (Q=0.5) low-Q overestimate of the Yaghjian-Best
    approximation: delta = (V - 1) / (Q * sqrt(V)) = 2|Gamma| / (Q * sqrt(1 - |Gamma|^2)),
    FBW_arith = delta / sqrt(1 + delta^2 / 4).
    """
    if q_loaded <= 0.0 or not math.isfinite(q_loaded):
        raise ValueError(f"q_loaded must be > 0, got {q_loaded!r}")
    if not (0.0 < max_gamma < 1.0):
        raise ValueError(f"max_gamma must be in (0, 1), got {max_gamma!r}")
    delta = (2.0 * max_gamma) / (q_loaded * math.sqrt(1.0 - max_gamma**2))
    return float(delta / math.sqrt(1.0 + 0.25 * delta * delta))


def compute_max_fbw(
    q_chu: float,
    *,
    efficiency: float,
    max_gamma: float,
    matching_stages: str = "none",
) -> float:
    """Compute FBW upper bound for either unmatched single resonance or Bode-Fano matching."""
    q_loaded = efficiency * q_chu
    if q_loaded <= 0.0 or not math.isfinite(q_loaded):
        raise ValueError(f"q_loaded must be > 0, got {q_loaded!r}")
    if not (0.0 < efficiency <= 1.0):
        raise ValueError(f"efficiency must be in (0, 1], got {efficiency!r}")
    if not (0.0 < max_gamma < 1.0):
        raise ValueError(f"max_gamma must be in (0, 1), got {max_gamma!r}")
    if matching_stages == "multi_stage":
        # External lossless multi-stage matching widens bandwidth by ~4x (at VSWR=2) vs unmatched.
        return float(math.pi / (q_loaded * math.log(1.0 / max_gamma)))
    return compute_exact_rlc_fbw(q_loaded, max_gamma=max_gamma)


class ChuHarringtonRule:
    """B4: Chu-Harrington / McLean Q bound with polarization, ground, efficiency & matching."""

    rule_id = "bounds.chu_harrington"
    provenance = (
        "L. J. Chu, J. Appl. Phys., 1948; "
        "J. S. McLean, IEEE TAP, 1996; "
        "A. D. Yaghjian & S. R. Best, IEEE TAP, 2005."
    )

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = base_dir
        assumptions: list[str] = []

        if not spec.device.passive:
            return False, assumptions, "device.passive is False."
        assumptions.append("device.passive == True")

        if config.get("non_foster") is True:
            return False, assumptions, "non_foster=True bypasses passive Chu Q limits."
        assumptions.append("non_foster == False")

        # Mandatory ground-plane envelope guard (accepts either legacy bool or explicit enum).
        gp_mode = config.get("ground_plane_mode")
        gp_bool = config.get("ground_plane_included_in_radius")
        if gp_mode is not None:
            if str(gp_mode) not in _VALID_GROUND_MODES:
                return (
                    False,
                    assumptions,
                    f"Invalid ground_plane_mode={gp_mode!r}; expected one of "
                    f"{sorted(_VALID_GROUND_MODES)}.",
                )
            assumptions.append(f"ground_plane_mode == {gp_mode}")
        elif gp_bool is True:
            assumptions.append("ground_plane_included_in_radius == True")
        else:
            return (
                False,
                assumptions,
                "ground_plane_included_in_radius or ground_plane_mode must be explicitly declared. "
                "PCB ground planes enlarge the effective radiating sphere.",
            )

        raw_eff = config.get("min_radiation_efficiency", config.get("radiation_efficiency_min"))
        if raw_eff is None:
            return False, assumptions, "Missing mandatory min_radiation_efficiency in (0, 1]."
        try:
            eff = parse_dimensionless(raw_eff)
        except ValueError as exc:
            return False, assumptions, f"Invalid min_radiation_efficiency: {exc}"
        if not (0.0 < eff <= 1.0):
            return False, assumptions, f"min_radiation_efficiency must be in (0, 1], got {eff}."
        assumptions.append(f"min_radiation_efficiency = {eff:.3g}")

        raw_f0 = config.get("f0", config.get("center_freq"))
        raw_radius = config.get("enclosing_sphere_radius", config.get("radius"))
        if raw_f0 is None or raw_radius is None:
            return False, assumptions, "Missing 'f0' or 'enclosing_sphere_radius'."
        try:
            f0 = parse_frequency_hz(raw_f0)
            radius_m = parse_length_m(raw_radius)
        except ValueError as exc:
            return False, assumptions, f"Invalid frequency or radius: {exc}"
        if f0 <= 0.0 or radius_m <= 0.0:
            return False, assumptions, "f0 and enclosing_sphere_radius must be positive."

        ka = (2.0 * math.pi * f0 / SPEED_OF_LIGHT_M_S) * radius_m
        if ka > 1.0:
            return (
                False,
                assumptions,
                f"Electrical size ka={ka:.3f} > 1.0 exceeds the single-mode small-antenna regime.",
            )
        assumptions.append(f"ka = {ka:.4f} <= 1.0")

        if config.get("target_s11_db") is None:
            return False, assumptions, "Missing target_s11_db."
        if config.get("target_fbw") is None and config.get("target_bandwidth") is None:
            return False, assumptions, "Missing target_fbw or target_bandwidth."

        return True, assumptions, ""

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

        raw_f0 = config.get("f0", config.get("center_freq"))
        raw_radius = config.get("enclosing_sphere_radius", config.get("radius"))
        assert raw_f0 is not None and raw_radius is not None
        f0 = parse_frequency_hz(raw_f0)
        radius_m = parse_length_m(raw_radius)
        raw_eff = config.get("min_radiation_efficiency", config.get("radiation_efficiency_min"))
        assert raw_eff is not None
        eff = parse_dimensionless(raw_eff)

        # Conservative default: unless single_mode_linear_pol is explicitly True, allow dual-mode
        # (unless legacy dual_mode=False is explicitly passed).
        if "dual_mode" in config:
            dual_mode = parse_bool(config["dual_mode"])
        elif "single_mode_linear_pol" in config:
            dual_mode = not parse_bool(config["single_mode_linear_pol"])
        else:
            dual_mode = True

        # Safe default: assume external matching may be used unless matching_stages == "none".
        matching_stages = str(config.get("matching_stages", "multi_stage")).strip().lower()
        if matching_stages not in ("none", "multi_stage"):
            matching_stages = "multi_stage"

        target_s11_db = parse_db(config["target_s11_db"])
        max_gamma = db_to_linear_mag(target_s11_db)
        if max_gamma >= 1.0:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.CONDITIONAL_BOUND,
                status=CheckStatus.OUT_OF_SCOPE,
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=f"Abstained: target_s11_db={target_s11_db} yields |Gamma| >= 1.",
            )

        if config.get("target_fbw") is not None:
            target_fbw = parse_dimensionless(config["target_fbw"])
        else:
            target_fbw = parse_frequency_hz(config["target_bandwidth"]) / f0
        if target_fbw <= 0.0:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.CONDITIONAL_BOUND,
                status=CheckStatus.OUT_OF_SCOPE,
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=f"Abstained: target fractional bandwidth must be > 0, got {target_fbw:g}.",
            )

        ka = (2.0 * math.pi * f0 / SPEED_OF_LIGHT_M_S) * radius_m
        q_chu = compute_chu_q(ka, dual_mode=dual_mode)
        max_fbw = compute_max_fbw(
            q_chu, efficiency=eff, max_gamma=max_gamma, matching_stages=matching_stages
        )
        margin_fbw = max_fbw - target_fbw
        passed = margin_fbw >= 0.0

        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.PASS if passed else CheckStatus.FAIL,
            measured=target_fbw,
            limit=max_fbw,
            margin=margin_fbw,
            units="FBW",
            assumptions_checked=[
                *assumptions,
                f"polarization = {'dual_mode' if dual_mode else 'single_mode_linear'}",
                f"matching_stages = {matching_stages}",
            ],
            provenance=self.provenance,
            message=(
                f"Chu-Harrington ({'dual' if dual_mode else 'single'}-mode, "
                f"matching={matching_stages}, ka={ka:.4f}, Q_Chu={q_chu:.2f}, eta={eff:.2f}) "
                f"caps FBW <= {max_fbw:.4f}; target FBW is {target_fbw:.4f}."
            ),
            remediation_hint=(
                None
                if passed
                else (
                    "Target fractional bandwidth exceeds the efficiency-adjusted Chu-Harrington "
                    "limit. Enlarge the enclosing sphere/ground plane, add multi-stage matching, "
                    "relax return loss, accept lower radiation efficiency, or narrow bandwidth."
                )
            ),
            details={
                "ka": ka,
                "q_chu": q_chu,
                "dual_mode": dual_mode,
                "matching_stages": matching_stages,
                "gamma_max": max_gamma,
            },
        )
