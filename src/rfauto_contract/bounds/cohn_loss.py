"""Rule B7 (Tier 3 MODEL_BENCHMARK): Cohn narrowband finite-Qu filter insertion loss reference."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from rfauto_contract.core.enums import CheckStatus, ComparisonOp, DeviceTopology, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractSpec
from rfauto_contract.core.units import parse_db, parse_frequency_hz

_DB_PER_NEPER = 10.0 / math.log(10.0)  # 4.342944819032518


def prototype_g_sum(order: int, *, prototype: str = "butterworth", ripple_db: float = 0.1) -> float:
    """Return sum_{i=1..N} g_i for standard normalized Butterworth or Chebyshev prototypes."""
    if order < 1:
        raise ValueError(f"Filter order must be >= 1, got {order}")
    proto = prototype.strip().lower()
    if proto == "butterworth":
        return float(
            sum(
                2.0 * math.sin((2 * k - 1) * math.pi / (2.0 * order))
                for k in range(1, order + 1)
            )
        )
    if proto == "chebyshev":
        if ripple_db <= 0.0:
            raise ValueError(f"Chebyshev ripple_db must be > 0, got {ripple_db}")
        beta = math.log(1.0 / math.tanh(ripple_db / 17.37177927613007))
        gamma = math.sinh(beta / (2.0 * order))
        a_k = [math.sin((2 * k - 1) * math.pi / (2.0 * order)) for k in range(1, order + 1)]
        b_k = [gamma**2 + math.sin(k * math.pi / order) ** 2 for k in range(1, order + 1)]
        g = [2.0 * a_k[0] / gamma]
        for k in range(1, order):
            g.append(4.0 * a_k[k - 1] * a_k[k] / (b_k[k - 1] * g[k - 1]))
        return float(sum(g))
    raise ValueError(f"Unsupported filter prototype: {prototype!r}")


def compute_cohn_il_db(
    order: int,
    *,
    fbw: float,
    qu: float,
    prototype: str = "butterworth",
    ripple_db: float = 0.1,
) -> float:
    """Estimate midband insertion loss IL0 (dB) via Cohn's narrowband finite-Qu formula."""
    if fbw <= 0.0 or not math.isfinite(fbw):
        raise ValueError(f"fbw must be finite and > 0, got {fbw!r}")
    if qu <= 0.0 or not math.isfinite(qu):
        raise ValueError(f"qu must be finite and > 0, got {qu!r}")
    g_sum = prototype_g_sum(order, prototype=prototype, ripple_db=ripple_db)
    return float(_DB_PER_NEPER * g_sum / (fbw * qu))


def _infer_passband_il_target_db(spec: ContractSpec) -> float | None:
    for rule in spec.specs:
        if (
            rule.metric == "s_db"
            and rule.port_out == 2
            and rule.port_in == 1
            and rule.op in (ComparisonOp.GE, ComparisonOp.GT)
        ):
            try:
                return parse_db(rule.limit)
            except ValueError:
                continue
    return None


class CohnFilterLossRule:
    """B7 (Tier 3): Ideal narrowband finite-Qu insertion-loss benchmark (WARN only, never FAIL)."""

    rule_id = "bounds.cohn_filter_loss"
    provenance = "S. B. Cohn, Proc. IRE, 1959; Matthaei, Young & Jones."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = base_dir
        assumptions: list[str] = []

        if spec.device.topology_class != DeviceTopology.FILTER:
            return (
                False,
                assumptions,
                f"topology_class={spec.device.topology_class.value!r} != 'filter'.",
            )
        assumptions.append("topology_class == filter")

        raw_order = config.get("order")
        raw_qu = config.get("estimated_qu", config.get("qu"))
        raw_f_low = config.get("f_low")
        raw_f_high = config.get("f_high")
        if any(v is None for v in (raw_order, raw_qu, raw_f_low, raw_f_high)):
            return False, assumptions, "Missing one of: order, estimated_qu, f_low, f_high."

        try:
            order = int(raw_order)  # type: ignore[arg-type]
            qu = float(raw_qu)  # type: ignore[arg-type]
            f_low = parse_frequency_hz(raw_f_low)  # type: ignore[arg-type]
            f_high = parse_frequency_hz(raw_f_high)  # type: ignore[arg-type]
        except (TypeError, ValueError) as exc:
            return False, assumptions, f"Invalid filter parameter: {exc}"

        if order < 1 or qu <= 0.0 or f_low <= 0.0 or f_high <= f_low:
            return False, assumptions, "Filter order, Qu, and band must be strictly positive."

        f0 = math.sqrt(f_low * f_high)
        fbw = (f_high - f_low) / f0
        if fbw > 0.15:
            return (
                False,
                assumptions,
                f"Fractional bandwidth FBW={fbw:.3f} > 0.15 exceeds Cohn narrowband scope.",
            )
        assumptions.append(f"narrowband FBW = {fbw:.4f} <= 0.15")
        assumptions.append(f"uniform resonator Qu = {qu:g}")
        return True, assumptions, ""

    def evaluate(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> CheckResult:
        ok, assumptions, reason = self.check_preconditions(spec, config, base_dir)
        if not ok:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.MODEL_BENCHMARK,
                status=CheckStatus.OUT_OF_SCOPE,
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=f"Abstained: {reason}",
            )

        order = int(config["order"])
        prototype = str(config.get("prototype", "butterworth"))
        ripple_db = float(config.get("ripple_db", 0.1))
        raw_qu = config.get("estimated_qu", config.get("qu"))
        assert raw_qu is not None
        qu = float(raw_qu)
        f_low = parse_frequency_hz(config["f_low"])
        f_high = parse_frequency_hz(config["f_high"])
        f0 = math.sqrt(f_low * f_high)
        fbw = (f_high - f_low) / f0

        il_est_db = compute_cohn_il_db(
            order, fbw=fbw, qu=qu, prototype=prototype, ripple_db=ripple_db
        )
        ideal_s21_db = -il_est_db
        target_s21_db = _infer_passband_il_target_db(spec)
        if target_s21_db is None:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.MODEL_BENCHMARK,
                status=CheckStatus.PASS,
                measured=None,
                limit=ideal_s21_db,
                margin=None,
                units="dB",
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=(
                    f"Cohn ideal midband loss estimate for N={order} {prototype} "
                    f"(FBW={fbw:.4f}, Qu={qu:g}) is {il_est_db:.2f} dB "
                    f"(S21 ~ {ideal_s21_db:.2f} dB)."
                ),
                details={"il_est_db": il_est_db, "fbw": fbw},
            )

        margin_db = ideal_s21_db - target_s21_db
        exceeds = margin_db < 0.0
        # Tier 3 MODEL_BENCHMARK: WARN only, never FAIL.
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.MODEL_BENCHMARK,
            status=CheckStatus.WARN if exceeds else CheckStatus.PASS,
            measured=target_s21_db,
            limit=ideal_s21_db,
            margin=margin_db,
            units="dB",
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"Cohn ideal midband S21 ~ {ideal_s21_db:.2f} dB (IL={il_est_db:.2f} dB) "
                f"vs target S21 >= {target_s21_db:.2f} dB "
                f"(N={order} {prototype}, FBW={fbw:.4f}, Qu={qu:g})."
            ),
            remediation_hint=(
                (
                    "Target insertion loss is tighter than the simplified Cohn uniform-Qu "
                    "estimate. Check resonator Qu assumption, feeding loss, or pre-distortion."
                )
                if exceeds
                else None
            ),
            details={
                "il_est_db": il_est_db,
                "fbw": fbw,
                "verdict_tag": "EXCEEDS_IDEAL_MODEL" if exceeds else "WITHIN_IDEAL_MODEL",
            },
        )
