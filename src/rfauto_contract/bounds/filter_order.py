"""Rule B16: Exact minimum analog filter order (Butterworth / Chebyshev / Elliptic)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from scipy.special import ellipk

from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractSpec
from rfauto_contract.core.units import parse_db, parse_frequency_hz


def compute_min_filter_order(
    prototype: str,
    ws_ratio: float,
    passband_ripple_db: float,
    stopband_atten_db: float,
) -> int:
    """Return exact minimum integer filter order N for normalized stopband ws_ratio > 1."""
    if ws_ratio <= 1.0:
        raise ValueError(f"Normalized stopband ratio ws/wp must be > 1, got {ws_ratio}")
    if passband_ripple_db <= 0.0 or stopband_atten_db <= passband_ripple_db:
        raise ValueError("Require 0 < passband_ripple_db < stopband_atten_db.")
    eps_p = math.sqrt(10.0 ** (passband_ripple_db / 10.0) - 1.0)
    eps_s = math.sqrt(10.0 ** (stopband_atten_db / 10.0) - 1.0)
    proto = prototype.strip().lower()
    if proto == "butterworth":
        n_exact = math.log10(eps_s / eps_p) / math.log10(ws_ratio)
    elif proto in ("chebyshev", "chebyshev1", "cheby1"):
        n_exact = math.acosh(eps_s / eps_p) / math.acosh(ws_ratio)
    elif proto in ("elliptic", "cauer"):
        k = 1.0 / ws_ratio
        k1 = eps_p / eps_s
        m = k * k
        m1 = k1 * k1
        ratio = (float(ellipk(m)) * float(ellipk(1.0 - m1))) / (
            float(ellipk(1.0 - m)) * float(ellipk(m1))
        )
        n_exact = ratio
    else:
        raise ValueError(f"Unsupported filter prototype: {prototype!r}")
    return int(math.ceil(max(1.0, n_exact - 1e-12)))


class HarmonicFilterOrderRule:
    """B16 (Tier 1): Reject filter specs requesting fewer resonators than required."""

    rule_id = "bounds.harmonic_filter_order"
    provenance = "Matthaei-Young-Jones, Microwave Filters; Pozar §8.3; Cauer (1931)."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        for key in ("declared_order", "passband_ripple_db", "stopband_atten_db"):
            if config.get(key) is None:
                return False, [], f"Missing required {key!r}."
        if config.get("ws_ratio") is None and not (
            config.get("f_pass_edge") and config.get("f_stop_edge")
        ):
            return False, [], "Provide either 'ws_ratio' or ('f_pass_edge', 'f_stop_edge')."
        return True, ["prototype == explicit"], ""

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

        proto = str(config.get("prototype", "chebyshev"))
        declared = int(config["declared_order"])
        ripple_db = abs(parse_db(config["passband_ripple_db"]))
        atten_db = abs(parse_db(config["stopband_atten_db"]))
        if config.get("ws_ratio") is not None:
            ws_ratio = float(config["ws_ratio"])
        else:
            fp = parse_frequency_hz(config["f_pass_edge"])
            fs = parse_frequency_hz(config["f_stop_edge"])
            ws_ratio = max(fs / fp, fp / fs)

        try:
            n_min = compute_min_filter_order(proto, ws_ratio, ripple_db, atten_db)
        except ValueError as exc:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.CONDITIONAL_BOUND,
                status=CheckStatus.OUT_OF_SCOPE,
                provenance=self.provenance,
                message=f"Abstained: {exc}",
            )

        margin = float(declared - n_min)
        passed = declared >= n_min
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.PASS if passed else CheckStatus.FAIL,
            measured=float(declared),
            limit=float(n_min),
            margin=margin,
            units="order",
            assumptions_checked=[f"prototype == {proto}", f"ws_ratio = {ws_ratio:.4f}"],
            provenance=self.provenance,
            message=(
                f"{proto.title()} filter requires N >= {n_min} for {atten_db:.1f} dB at "
                f"ws/wp={ws_ratio:.3f} (declared N={declared})."
            ),
            remediation_hint=(
                None
                if passed
                else (
                    f"Increase filter order to >= {n_min}, add transmission zeros (elliptic), "
                    "or relax stopband attenuation / transition ratio."
                )
            ),
            details={"n_min": n_min, "declared_order": declared, "ws_ratio": ws_ratio},
        )
