"""Rule B20 (Tier 1): Exact rectangular & circular metallic waveguide cutoff & single-mode band."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from scipy.special import jn_zeros, jnp_zeros

from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractSpec
from rfauto_contract.core.units import parse_dimensionless, parse_frequency_hz, parse_length_m

_C0 = 299_792_458.0


def compute_rect_wg_cutoff_hz(
    a_m: float, b_m: float, m: int, n: int, *, er: float = 1.0
) -> float:
    """Exact cutoff frequency for rectangular waveguide TE_mn / TM_mn mode."""
    if a_m <= 0.0 or b_m <= 0.0 or er <= 0.0:
        raise ValueError("Waveguide dimensions and er must be strictly positive.")
    return float((_C0 / (2.0 * math.sqrt(er))) * math.sqrt((m / a_m) ** 2 + (n / b_m) ** 2))


def compute_circ_wg_cutoff_hz(
    radius_m: float, n: int, m: int, *, mode_type: str = "TE", er: float = 1.0
) -> float:
    """Exact cutoff frequency for circular waveguide TE_nm (j'_nm) or TM_nm (j_nm)."""
    if radius_m <= 0.0 or m < 1 or n < 0 or er <= 0.0:
        raise ValueError("Invalid circular waveguide parameters.")
    root = (
        float(jnp_zeros(n, m)[m - 1])
        if mode_type.upper() == "TE"
        else float(jn_zeros(n, m)[m - 1])
    )
    return float((_C0 * root) / (2.0 * math.pi * radius_m * math.sqrt(er)))


class WaveguideCutoffRule:
    """B20 (Tier 1): Verify operating frequency lies strictly inside single-mode waveguide band."""

    rule_id = "bounds.waveguide_cutoff_mode"
    provenance = (
        "D. M. Pozar, Microwave Engineering, 4th Ed., §3.3 (Rectangular) & §3.4 (Circular)."
    )

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        geom = str(config.get("geometry", "rectangular")).lower()
        if geom not in ("rectangular", "circular"):
            return (
                False,
                [],
                f"Unsupported waveguide geometry {geom!r} (expected 'rectangular' or 'circular').",
            )
        mode = str(config.get("mode", "single_mode")).lower()
        if mode not in ("single_mode", "shielded_below_cutoff", "below_cutoff"):
            return (
                False,
                [],
                (
                    f"Unsupported waveguide mode {mode!r} "
                    "(expected 'single_mode', 'shielded_below_cutoff', or 'below_cutoff')."
                ),
            )
        freq_val = (
            config.get("freq")
            if config.get("freq") is not None
            else (
                config.get("freq_max")
                if mode in ("shielded_below_cutoff", "below_cutoff")
                else None
            )
        )
        if freq_val is None:
            return False, [], "Missing required 'freq'."
        if geom == "rectangular" and (config.get("a") is None or config.get("b") is None):
            return False, [], "Rectangular waveguide requires 'a' and 'b' dimensions."
        if geom == "circular" and config.get("radius") is None:
            return False, [], "Circular waveguide requires 'radius'."
        return True, [f"geometry == {geom}", f"mode == {mode}"], ""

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
        mode = str(config.get("mode", "single_mode")).lower()
        is_below_cutoff_mode = mode in ("shielded_below_cutoff", "below_cutoff")
        raw_freq = (
            config["freq"]
            if config.get("freq") is not None
            else config["freq_max"]
        )
        freq_hz = parse_frequency_hz(raw_freq)
        er = parse_dimensionless(config.get("er", 1.0))
        if geom == "rectangular":
            a_m = parse_length_m(config["a"])
            b_m = parse_length_m(config["b"])
            fc_dom = compute_rect_wg_cutoff_hz(a_m, b_m, 1, 0, er=er)
            fc_next = min(
                compute_rect_wg_cutoff_hz(a_m, b_m, 2, 0, er=er),
                compute_rect_wg_cutoff_hz(a_m, b_m, 0, 1, er=er),
            )
            dom_name = "TE10"
        else:
            r_m = parse_length_m(config["radius"])
            fc_dom = compute_circ_wg_cutoff_hz(r_m, 1, 1, mode_type="TE", er=er)
            fc_next = compute_circ_wg_cutoff_hz(r_m, 0, 1, mode_type="TM", er=er)
            dom_name = "TE11"

        if is_below_cutoff_mode:
            passed = freq_hz < fc_dom
            margin_hz = fc_dom - freq_hz
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.PASS if passed else CheckStatus.FAIL,
                measured=freq_hz / 1e9,
                limit=fc_dom / 1e9,
                margin=margin_hz / 1e9,
                units="GHz",
                worst_freq_hz=freq_hz,
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=(
                    f"{geom.title()} WG {dom_name} shielded below-cutoff check: "
                    f"f={freq_hz/1e9:.3f} GHz vs fc={fc_dom/1e9:.3f} GHz."
                ),
                remediation_hint=(
                    None
                    if passed
                    else "Reduce aperture/channel width or height to raise fc above f_max."
                ),
                details={
                    "mode": mode,
                    "fc_dominant_ghz": fc_dom / 1e9,
                    "fc_next_mode_ghz": fc_next / 1e9,
                    "guide_wavelength_mm": None,
                },
            )

        single_mode = fc_dom < freq_hz < fc_next
        margin_hz = min(freq_hz - fc_dom, fc_next - freq_hz)
        lambda_g_mm = (
            (_C0 / math.sqrt(er)) / math.sqrt(freq_hz**2 - fc_dom**2) * 1e3
            if freq_hz > fc_dom
            else None
        )
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.PASS if single_mode else CheckStatus.FAIL,
            measured=freq_hz / 1e9,
            limit=fc_dom / 1e9 if freq_hz <= fc_dom else fc_next / 1e9,
            margin=margin_hz / 1e9,
            units="GHz",
            worst_freq_hz=freq_hz,
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"{geom.title()} WG {dom_name} single-mode window "
                f"[{fc_dom/1e9:.3f}, {fc_next/1e9:.3f}] GHz vs f={freq_hz/1e9:.3f} GHz."
            ),
            remediation_hint=(
                None
                if single_mode
                else (
                    "Frequency is below cutoff (evanescent)"
                    if freq_hz <= fc_dom
                    else "Frequency excites higher-order multimode propagation."
                )
            ),
            details={
                "mode": mode,
                "fc_dominant_ghz": fc_dom / 1e9,
                "fc_next_mode_ghz": fc_next / 1e9,
                "guide_wavelength_mm": lambda_g_mm,
            },
        )
