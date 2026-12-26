"""Rule B23 (Tier 1/2): Exact cascaded IIP3 and spurious-free dynamic range (SFDR)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractSpec
from rfauto_contract.core.units import parse_db, parse_frequency_hz, parse_power_dbm

_K_BOLTZMANN = 1.380649e-23


def compute_cascaded_iip3_dbm(stages: list[dict[str, float]]) -> float:
    """Exact power-sum cascaded IIP3 (dBm) for stages [{gain_db, iip3_dbm}, ...]."""
    if not stages:
        raise ValueError("stages must be non-empty.")
    inv_sum = 0.0
    g_prev_lin = 1.0
    for st in stages:
        iip3_mw = 10.0 ** (float(st["iip3_dbm"]) / 10.0)
        inv_sum += g_prev_lin / iip3_mw
        g_prev_lin *= 10.0 ** (float(st["gain_db"]) / 10.0)
    return float(10.0 * math.log10(1.0 / inv_sum))


def compute_sfdr_db(iip3_dbm: float, noise_floor_dbm: float) -> float:
    """Two-tone third-order spurious-free dynamic range SFDR = 2/3 * (IIP3 - N_floor)."""
    return float((2.0 / 3.0) * (iip3_dbm - noise_floor_dbm))


class Iip3SfdrCascadeRule:
    """B23: Enforce cascaded linearity (IIP3) and two-tone SFDR bounds."""

    rule_id = "bounds.iip3_sfdr_cascade"
    provenance = "B. Razavi, RF Microelectronics, 2nd Ed., §2.2; Pozar §14.3."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        if not config.get("stages"):
            return False, [], "Missing non-empty 'stages' list ([{gain_db, iip3_dbm}, ...])."
        if config.get("target_iip3_dbm") is None and config.get("target_sfdr_db") is None:
            return False, [], "Provide 'target_iip3_dbm' and/or 'target_sfdr_db'."
        return True, ["coherent_im3_worst_case == True"], ""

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

        norm_stages = [
            {
                "gain_db": parse_db(st["gain_db"]),
                "iip3_dbm": parse_power_dbm(st["iip3_dbm"]),
            }
            for st in list(config["stages"])
        ]
        iip3_tot = compute_cascaded_iip3_dbm(norm_stages)
        details: dict[str, Any] = {"cascaded_iip3_dbm": iip3_tot}
        if config.get("target_sfdr_db") is not None:
            bw_hz = parse_frequency_hz(config.get("bandwidth", "1 MHz"))
            nf_db = parse_db(config.get("rx_nf_db", 3.0))
            temp_k = float(config.get("temp_k", 290.0))
            if nf_db < 0.0:
                return CheckResult(
                    rule_id=self.rule_id,
                    category="bound",
                    tier=VerdictTier.HARD_VIOLATION,
                    status=CheckStatus.FAIL,
                    measured=nf_db,
                    limit=0.0,
                    margin=nf_db,
                    units="dB",
                    assumptions_checked=assumptions,
                    provenance=self.provenance,
                    message=f"HARD_VIOLATION: negative rx_nf_db={nf_db:g} dB (require >= 0 dB).",
                    details=details,
                )
            f_lin = 10.0 ** (nf_db / 10.0)
            t_eff = temp_k + (f_lin - 1.0) * 290.0
            n_floor = 10.0 * math.log10(_K_BOLTZMANN * t_eff * bw_hz * 1e3)
            sfdr = compute_sfdr_db(iip3_tot, n_floor)
            tgt = parse_db(config["target_sfdr_db"])
            margin = sfdr - tgt
            details["noise_floor_dbm"] = n_floor
            details["achievable_sfdr_db"] = sfdr
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.PASS if margin >= 0.0 else CheckStatus.FAIL,
                measured=sfdr,
                limit=tgt,
                margin=margin,
                units="dB",
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=(
                    f"Cascaded SFDR={sfdr:.2f} dB vs target {tgt:.2f} dB "
                    f"(IIP3={iip3_tot:.2f} dBm, N={n_floor:.2f} dBm)."
                ),
                details=details,
            )

        tgt_iip3 = parse_power_dbm(config["target_iip3_dbm"])
        margin = iip3_tot - tgt_iip3
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.PASS if margin >= 0.0 else CheckStatus.FAIL,
            measured=iip3_tot,
            limit=tgt_iip3,
            margin=margin,
            units="dBm",
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=f"Cascaded IIP3={iip3_tot:.2f} dBm vs target {tgt_iip3:.2f} dBm.",
            details=details,
        )
