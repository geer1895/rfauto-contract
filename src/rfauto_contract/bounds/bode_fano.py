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


def _bode_fano_exponent(
    load_type: str,
    *,
    r_ohm: float,
    f_low_hz: float,
    f_high_hz: float,
    c_f: float | None = None,
    l_h: float | None = None,
) -> float:
    """Compute the exact Bode-Fano ln(|Gamma_m|) exponent (negative float)."""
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
        return -math.pi / (delta_w * r_ohm * c_f)
    if load_type == "series_rl":
        if l_h is None or l_h <= 0.0 or not math.isfinite(l_h):
            raise ValueError("series_rl requires positive finite inductance l_h.")
        return -(math.pi * r_ohm) / (delta_w * l_h)
    if load_type == "series_rc":
        if c_f is None or c_f <= 0.0 or not math.isfinite(c_f):
            raise ValueError("series_rc requires positive finite capacitance c_f.")
        return -(math.pi * r_ohm * c_f) / (1.0 / w_low - 1.0 / w_high)
    # parallel_rl
    if l_h is None or l_h <= 0.0 or not math.isfinite(l_h):
        raise ValueError("parallel_rl requires positive finite inductance l_h.")
    return -(math.pi * l_h / r_ohm) / (1.0 / w_low - 1.0 / w_high)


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
    exponent = _bode_fano_exponent(
        load_type, r_ohm=r_ohm, f_low_hz=f_low_hz, f_high_hz=f_high_hz, c_f=c_f, l_h=l_h
    )
    return float(math.exp(max(exponent, -745.0)))


def _bode_fano_integral_pair(
    load_type: str,
    *,
    r_ohm: float,
    bands_db: list[tuple[float, float, float]],
    c_f: float | None = None,
    l_h: float | None = None,
) -> tuple[float, float]:
    """Return (required_integral, theoretical_limit) over disjoint S11 sub-bands.

    Overlapping rules are merged by taking the strictest (lowest) dB limit per slice.
    """
    if load_type == "parallel_rc":
        assert c_f is not None
        limit_val = math.pi / (r_ohm * c_f)
        inv_omega = False
    elif load_type == "series_rl":
        assert l_h is not None
        limit_val = (math.pi * r_ohm) / l_h
        inv_omega = False
    elif load_type == "series_rc":
        assert c_f is not None
        limit_val = math.pi * r_ohm * c_f
        inv_omega = True
    else:  # parallel_rl
        assert l_h is not None
        limit_val = (math.pi * l_h) / r_ohm
        inv_omega = True

    pts = sorted({f for fl, fh, _ in bands_db for f in (fl, fh)})
    req_total = 0.0
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        if b <= a:
            continue
        covering = [lim for fl, fh, lim in bands_db if fl <= a and b <= fh]
        if not covering:
            continue
        strictest_db = min(covering)
        ln_inv_gamma = max(0.0, -strictest_db * math.log(10.0) / 20.0)
        w_a = 2.0 * math.pi * a
        w_b = 2.0 * math.pi * b
        span = (1.0 / w_a - 1.0 / w_b) if inv_omega else (w_b - w_a)
        req_total += span * ln_inv_gamma
    return req_total, limit_val


def _collect_s11_bands_db(spec: ContractSpec) -> list[tuple[float, float, float]]:
    out: list[tuple[float, float, float]] = []
    for rule in spec.specs:
        if (
            rule.metric == "s_db"
            and rule.port_in == 1
            and rule.port_out == 1
            and rule.op in (ComparisonOp.LE, ComparisonOp.LT)
        ):
            try:
                f_lo, f_hi = rule.band_hz
                lim = parse_db(rule.limit)
            except ValueError:
                continue
            if f_lo > 0.0 and f_hi > f_lo and math.isfinite(lim):
                out.append((float(f_lo), float(f_hi), float(lim)))
    return out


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

        # Multi-band exact integral sum when target_s11_db is inferred from >= 2 S11 specs.
        s11_bands = _collect_s11_bands_db(spec)
        if config.get("target_s11_db") is None and len(s11_bands) >= 2:
            req_int, lim_int = _bode_fano_integral_pair(
                load_type, r_ohm=r_ohm, bands_db=s11_bands, c_f=c_f, l_h=l_h
            )
            passed = req_int <= lim_int * (1.0 + 1e-12)
            # Express equivalent worst-band ceiling in dB using the requested [f_low, f_high] span.
            exp_main = _bode_fano_exponent(
                load_type, r_ohm=r_ohm, f_low_hz=f_low, f_high_hz=f_high, c_f=c_f, l_h=l_h
            )
            rl_best_db = exp_main * (20.0 / math.log(10.0))
            gamma_min = float(math.exp(max(exp_main, -745.0)))
            ratio = req_int / max(lim_int, 1e-30)
            margin_rel = 1.0 - ratio
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.CONDITIONAL_BOUND,
                status=CheckStatus.PASS if passed else CheckStatus.FAIL,
                measured=req_int,
                limit=lim_int,
                margin=margin_rel,
                units="integral_ratio",
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=(
                    f"Bode-Fano ({load_type}, {len(s11_bands)} bands): "
                    f"sum integral={req_int:.4e} vs ceiling {lim_int:.4e} "
                    f"(ratio={ratio:.4f})."
                ),
                remediation_hint=(
                    None
                    if passed
                    else (
                        "Combined multi-band S11 integral exceeds the lossless Bode-Fano ceiling "
                        f"by {(ratio - 1.0) * 100.0:.1f}%. Narrow band(s) or relax return loss."
                    )
                ),
                details={
                    "gamma_min": gamma_min,
                    "load_type": load_type,
                    "multi_band_count": len(s11_bands),
                    "integral_required": req_int,
                    "integral_limit": lim_int,
                    "single_band_rl_best_db": rl_best_db,
                },
            )

        exp_val = _bode_fano_exponent(
            load_type,
            r_ohm=r_ohm,
            f_low_hz=f_low,
            f_high_hz=f_high,
            c_f=c_f,
            l_h=l_h,
        )
        gamma_min = float(math.exp(max(exp_val, -745.0)))
        rl_best_db = exp_val * (20.0 / math.log(10.0))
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
