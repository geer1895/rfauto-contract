"""Rule B40 (Tier 3 MODEL_BENCHMARK): Exact memoryless cubic IIP3 - IP1dB = 9.6357 dB identity."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractSpec
from rfauto_contract.core.units import parse_dimensionless, parse_power_dbm

EXACT_CUBIC_IIP3_MINUS_IP1DB_DB: float = float(
    10.0 * math.log10(1.0 / (1.0 - 10.0 ** (-1.0 / 20.0)))
)


def compute_cubic_iip3_from_p1db_dbm(ip1db_dbm: float) -> float:
    """Exact theoretical IIP3 (dBm) for a memoryless compressive cubic device."""
    return float(ip1db_dbm + EXACT_CUBIC_IIP3_MINUS_IP1DB_DB)


class P1dbIip3CubicRule:
    """B40 (Tier 3): Check consistency between IP1dB and IIP3 under memoryless cubic model."""

    rule_id = "bounds.p1db_iip3_cubic_relation"
    provenance = "B. Razavi, RF Microelectronics, 2nd Ed., §2.2.3 (exact 9.6357 dB cubic relation)."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        if config.get("memoryless_cubic_compressive") is not True:
            return (
                False,
                [],
                "Declare 'memoryless_cubic_compressive: true' "
                "(high-order/Doherty/memory PAs may deviate).",
            )
        for key in ("ip1db_dbm", "iip3_dbm"):
            if config.get(key) is None:
                return False, [], f"Missing required {key!r}."
        return True, ["memoryless_cubic_compressive == True"], ""

    def evaluate(self, spec: ContractSpec, config: dict[str, Any], base_dir: Path) -> CheckResult:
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

        ip1db = parse_power_dbm(config["ip1db_dbm"])
        iip3 = parse_power_dbm(config["iip3_dbm"])
        tol_db = abs(parse_dimensionless(config.get("tol_db", 1.5)))
        delta_db = iip3 - ip1db
        err_db = abs(delta_db - EXACT_CUBIC_IIP3_MINUS_IP1DB_DB)
        margin = tol_db - err_db
        passed = margin >= 0.0
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.MODEL_BENCHMARK,
            status=CheckStatus.PASS if passed else CheckStatus.FAIL,
            measured=delta_db,
            limit=EXACT_CUBIC_IIP3_MINUS_IP1DB_DB,
            margin=margin,
            units="dB",
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"IIP3 - IP1dB = {delta_db:.2f} dB vs ideal cubic "
                f"{EXACT_CUBIC_IIP3_MINUS_IP1DB_DB:.2f} dB "
                f"(|err|={err_db:.2f} dB, tol={tol_db:.2f} dB)."
            ),
            remediation_hint=(
                None
                if passed
                else (
                    "Verify two-tone backoff, thermal memory effects, or 5th-order expansion."
                )
            ),
            details={"delta_db": delta_db, "ideal_delta_db": EXACT_CUBIC_IIP3_MINUS_IP1DB_DB},
        )
