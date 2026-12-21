"""Rule B2: Classical analytical Bode-Fano broadband matching limits."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from rfauto_contract.core.enums import CheckStatus, ComparisonOp, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractSpec
from rfauto_contract.core.units import (
    parse_capacitance_f,
    parse_db,
    parse_frequency_hz,
    parse_impedance_ohm,
    parse_inductance_h,
)

_CANONICAL_LOADS = frozenset({"parallel_rc", "series_rl", "series_rc", "parallel_rl"})


def compute_bode_fano_min_gamma(
    load_type: str,
    *,
    r_ohm: float,
    f_low_hz: float,
    f_high_hz: float,
    c_f: float | None = None,
    l_h: float | None = None,
) -> float:
    """Return the minimum achievable in-band maximum reflection coefficient |Gamma_m|."""
    if load_type not in _CANONICAL_LOADS:
        raise ValueError(f"Unsupported canonical load type: {load_type!r}")
    if r_ohm <= 0.0 or not math.isfinite(r_ohm):
        raise ValueError(f"Resistance R must be finite and > 0 Ohm, got {r_ohm!r}")
    if f_low_hz <= 0.0 or f_high_hz <= f_low_hz:
        raise ValueError(
            f"Require 0 < f_low < f_high, got f_low={f_low_hz!r}, f_high={f_high_hz!r}"
        )

    w_low = 2.0 * math.pi * f_low_hz
    w_high = 2.0 * math.pi * f_high_hz
    delta_w = w_high - w_low

    if load_type == "parallel_rc":
        if c_f is None or c_f <= 0.0 or not math.isfinite(c_f):
            raise ValueError("parallel_rc requires positive finite capacitance c_f.")
        exponent = -math.pi / (delta_w * r_ohm * c_f)
    elif load_type == "series_rl":
        if l_h is None or l_h <= 0.0 or not math.isfinite(l_h):
            raise ValueError("series_rl requires positive finite inductance l_h.")
        exponent = -(math.pi * r_ohm) / (delta_w * l_h)
    elif load_type == "series_rc":
        if c_f is None or c_f <= 0.0 or not math.isfinite(c_f):
            raise ValueError("series_rc requires positive finite capacitance c_f.")
        exponent = -(math.pi * r_ohm * c_f) / (1.0 / w_low - 1.0 / w_high)
    else:  # parallel_rl
        if l_h is None or l_h <= 0.0 or not math.isfinite(l_h):
            raise ValueError("parallel_rl requires positive finite inductance l_h.")
        exponent = -(math.pi * l_h / r_ohm) / (1.0 / w_low - 1.0 / w_high)

    return float(math.exp(exponent))


def _resolve_target_s11_db(spec: ContractSpec, config: dict[str, Any]) -> float | None:
    if config.get("target_s11_db") is not None:
        return parse_db(config["target_s11_db"])
    candidates: list[float] = []
    for rule in spec.specs:
        if (
            rule.metric == "s_db"
            and rule.port_in == 1
            and rule.port_out == 1
            and rule.op in (ComparisonOp.LE, ComparisonOp.LT)
        ):
            try:
                candidates.append(parse_db(rule.limit))
            except ValueError:
                continue
    return min(candidates) if candidates else None


class BodeFanoCanonicalRule:
    """B2: Classical Bode-Fano limit for 4 canonical two-element RC/RL loads."""

    rule_id = "bounds.bode_fano_canonical"
    provenance = (
        "R. M. Fano, J. Franklin Inst., 1950; "
        "D. M. Pozar, Microwave Engineering, 4th Ed., §5.9."
    )

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = base_dir
        assumptions: list[str] = []

        if not spec.device.passive:
            return False, assumptions, "device.passive is False (active/non-Foster excluded)."
        assumptions.append("device.passive == True")

        if config.get("matching_network_lossless") is not True:
            return (
                False,
                assumptions,
                "matching_network_lossless is not explicitly True "
                "(lossy matching networks can surpass lossless Bode-Fano reflection limits).",
            )
        assumptions.append("matching_network_lossless == True")

        load_type = str(config.get("load_type", "")).strip().lower()
        if load_type not in _CANONICAL_LOADS:
            return (
                False,
                assumptions,
                f"load_type={load_type!r} is not one of {sorted(_CANONICAL_LOADS)}. "
                "Use bounds.nevanlinna_pick for arbitrary .s1p loads.",
            )
        assumptions.append(f"load_type == {load_type}")

        raw_r = config.get("r", config.get("r_ohm"))
        if raw_r is None:
            return False, assumptions, "Missing positive load resistance 'r' / 'r_ohm'."
        try:
            r_ohm = parse_impedance_ohm(raw_r)
        except ValueError as exc:
            return False, assumptions, f"Invalid resistance: {exc}"
        if r_ohm <= 0.0:
            return False, assumptions, f"Resistance must be > 0 Ohm, got {r_ohm}."
        assumptions.append(f"R = {r_ohm:g} Ohm")

        if load_type in ("parallel_rc", "series_rc"):
            raw_c = config.get("c", config.get("c_f"))
            if raw_c is None:
                return False, assumptions, f"{load_type} requires capacitance 'c' / 'c_f'."
            try:
                c_f = parse_capacitance_f(raw_c)
            except ValueError as exc:
                return False, assumptions, f"Invalid capacitance: {exc}"
            if c_f <= 0.0:
                return False, assumptions, f"Capacitance must be > 0 F, got {c_f}."
            assumptions.append(f"C = {c_f:.3e} F")
        else:
            raw_l = config.get("l", config.get("l_h"))
            if raw_l is None:
                return False, assumptions, f"{load_type} requires inductance 'l' / 'l_h'."
            try:
                l_h = parse_inductance_h(raw_l)
            except ValueError as exc:
                return False, assumptions, f"Invalid inductance: {exc}"
            if l_h <= 0.0:
                return False, assumptions, f"Inductance must be > 0 H, got {l_h}."
            assumptions.append(f"L = {l_h:.3e} H")

        raw_f_low = config.get("f_low")
        raw_f_high = config.get("f_high")
        if raw_f_low is None or raw_f_high is None:
            return False, assumptions, "Missing 'f_low' or 'f_high' band limits."
        try:
            f_low = parse_frequency_hz(raw_f_low)
            f_high = parse_frequency_hz(raw_f_high)
        except ValueError as exc:
            return False, assumptions, f"Invalid band frequency: {exc}"
        if f_low <= 0.0 or f_high <= f_low:
            return (
                False,
                assumptions,
                f"Require 0 < f_low < f_high, got ({f_low}, {f_high}) Hz.",
            )
        assumptions.append(f"band = [{f_low/1e9:.4g}, {f_high/1e9:.4g}] GHz")

        if _resolve_target_s11_db(spec, config) is None:
            return False, assumptions, "Missing target_s11_db (and no S11 <= spec found)."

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

        load_type = str(config["load_type"]).strip().lower()
        raw_r = config.get("r", config.get("r_ohm"))
        assert raw_r is not None
        r_ohm = parse_impedance_ohm(raw_r)
        raw_c = config.get("c", config.get("c_f"))
        c_f = (
            parse_capacitance_f(raw_c)
            if load_type in ("parallel_rc", "series_rc") and raw_c is not None
            else None
        )
        raw_l = config.get("l", config.get("l_h"))
        l_h = (
            parse_inductance_h(raw_l)
            if load_type in ("series_rl", "parallel_rl") and raw_l is not None
            else None
        )
        f_low = parse_frequency_hz(config["f_low"])
        f_high = parse_frequency_hz(config["f_high"])
        target_db = _resolve_target_s11_db(spec, config)
        assert target_db is not None

        gamma_min = compute_bode_fano_min_gamma(
            load_type,
            r_ohm=r_ohm,
            f_low_hz=f_low,
            f_high_hz=f_high,
            c_f=c_f,
            l_h=l_h,
        )
        rl_best_db = 20.0 * math.log10(gamma_min)
        margin_db = target_db - rl_best_db
        passed = margin_db >= 0.0

        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.PASS if passed else CheckStatus.FAIL,
            measured=target_db,
            limit=rl_best_db,
            margin=margin_db,
            units="dB",
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"Bode-Fano ({load_type}) best achievable max|S11| is {rl_best_db:.2f} dB "
                f"(|Gamma_m| >= {gamma_min:.4f}); target is {target_db:.2f} dB."
            ),
            remediation_hint=(
                None
                if passed
                else (
                    f"Target S11 ({target_db:.2f} dB) exceeds the lossless Bode-Fano ceiling "
                    f"({rl_best_db:.2f} dB) by {-margin_db:.2f} dB. Narrow the bandwidth, "
                    "reduce parasitic reactance, relax return loss, or allow resistive loss."
                )
            ),
            details={"gamma_min": gamma_min, "load_type": load_type},
        )
