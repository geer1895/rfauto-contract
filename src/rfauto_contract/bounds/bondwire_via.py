"""Rule B33 (Tier 2): Bondwire (Rosa/Grover) & through-via (Goldfarb-Pucel) inductance limits."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractSpec
from rfauto_contract.core.units import (
    parse_bool,
    parse_db,
    parse_frequency_hz,
    parse_impedance_ohm,
    parse_length_m,
)

_MU0 = 4.0e-7 * math.pi


def compute_bondwire_inductance_h(
    length_m: float, diameter_m: float, *, rf_skin_limit: bool = True
) -> float:
    """Rosa/Grover cylindrical wire self-inductance (valid for length/diameter >= 4)."""
    if length_m <= 0.0 or diameter_m <= 0.0:
        raise ValueError("length_m and diameter_m must be positive.")
    c_term = 1.0 if rf_skin_limit else 0.75
    ratio = 4.0 * length_m / diameter_m
    if ratio <= math.exp(c_term):
        raise ValueError("Aspect ratio l/d too small for Rosa/Grover wire formula.")
    return float((_MU0 * length_m / (2.0 * math.pi)) * (math.log(ratio) - c_term))


def compute_via_inductance_h(height_m: float, diameter_m: float) -> float:
    """Goldfarb & Pucel (IEEE MGWL 1991) grounded through-via inductance."""
    if height_m <= 0.0 or diameter_m <= 0.0:
        raise ValueError("height_m and diameter_m must be positive.")
    r = 0.5 * diameter_m
    hyp = math.hypot(r, height_m)
    return float(
        (_MU0 / (2.0 * math.pi)) * (height_m * math.log((height_m + hyp) / r) + 1.5 * (r - hyp))
    )


def compute_series_inductor_s11_db(
    inductance_h: float, freq_hz: float, *, z0_ohm: float = 50.0
) -> float:
    """Exact |S11| (dB) of a series inductance L between Z0 terminations."""
    xl = 2.0 * math.pi * freq_hz * inductance_h
    gamma = xl / math.hypot(2.0 * z0_ohm, xl)
    return float(20.0 * math.log10(max(gamma, 1e-12)))


class BondwireViaInductanceRule:
    """B33 (Tier 2): Parasitic inductance and series-mismatch ceiling for bondwires & vias."""

    rule_id = "bounds.bondwire_via_inductance"
    provenance = "E. B. Rosa (NBS 1908); Goldfarb & Pucel, IEEE MGWL vol. 1, no. 6, 1991."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        struct = str(config.get("structure", "bondwire")).lower()
        if struct not in ("bondwire", "via"):
            return False, [], f"Unknown structure {struct!r}; use 'bondwire' or 'via'."
        len_key = "length" if config.get("length") is not None else "height"
        if config.get(len_key) is None or config.get("diameter") is None:
            return False, [], "Missing required 'length'/'height' and 'diameter'."
        if struct == "bondwire":
            d_check = parse_length_m(config["diameter"])
            l_check = parse_length_m(config[len_key])
            if d_check <= 0.0 or l_check <= 0.0:
                return False, [], "Bondwire 'length' and 'diameter' must be strictly positive."
            if l_check / d_check < 4.0:
                return False, [], "Rosa/Grover bondwire formula requires length/diameter >= 4."
        if config.get("max_s11_db") is None and config.get("max_inductance_nh") is None:
            return False, [], "Provide 'max_s11_db' and/or 'max_inductance_nh'."
        return True, [f"structure == {struct}"], ""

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

        struct = str(config.get("structure", "bondwire")).lower()
        len_key = "length" if config.get("length") is not None else "height"
        len_m = parse_length_m(config[len_key])
        d_m = parse_length_m(config["diameter"])
        rf_skin = parse_bool(config.get("rf_skin_limit", True), default=True)
        l_h = (
            compute_bondwire_inductance_h(len_m, d_m, rf_skin_limit=rf_skin)
            if struct == "bondwire"
            else compute_via_inductance_h(len_m, d_m)
        )
        l_nh = l_h * 1e9
        freq_hz = parse_frequency_hz(config.get("freq", "10 GHz"))
        z0 = parse_impedance_ohm(config.get("z0_ohm", 50.0))
        s11_db = compute_series_inductor_s11_db(l_h, freq_hz, z0_ohm=z0)

        if config.get("max_s11_db") is not None:
            lim_db = -abs(parse_db(config["max_s11_db"]))
            margin = lim_db - s11_db
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.CONDITIONAL_BOUND,
                status=CheckStatus.PASS if margin >= 0.0 else CheckStatus.FAIL,
                measured=s11_db,
                limit=lim_db,
                margin=margin,
                units="dB",
                worst_freq_hz=freq_hz,
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=(
                    f"{struct} L={l_nh:.3f} nH gives |S11|={s11_db:.2f} dB at "
                    f"{freq_hz / 1e9:.2f} GHz (limit <= {lim_db:.2f} dB)."
                ),
                remediation_hint=(
                    None
                    if margin >= 0.0
                    else (
                    "Shorten interconnect, parallel multiple wires/vias, or use flip-chip bumps."
                )
                ),
                details={"inductance_nh": l_nh, "s11_db": s11_db},
            )

        max_l = float(config["max_inductance_nh"])
        margin = max_l - l_nh
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.PASS if margin >= 0.0 else CheckStatus.FAIL,
            measured=l_nh,
            limit=max_l,
            margin=margin,
            units="nH",
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=f"{struct} L={l_nh:.3f} nH vs limit {max_l:.3f} nH.",
            details={"inductance_nh": l_nh, "s11_db": s11_db},
        )
