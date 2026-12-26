"""Rule B22 (Tier 1/2): Leeson oscillator phase-noise floor & integrated RMS jitter."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractSpec
from rfauto_contract.core.units import (
    db_to_linear_power,
    parse_db,
    parse_dbc_hz,
    parse_frequency_hz,
    parse_power_dbm,
    parse_time_s,
)

_K_BOLTZMANN = 1.380649e-23


def compute_leeson_phase_noise_dbc_hz(
    f0_hz: float,
    offset_hz: float,
    q_loaded: float,
    p_sig_dbm: float,
    *,
    nf_db: float = 3.0,
    temp_k: float = 290.0,
) -> float:
    """Leeson (1966) thermal/Q-limited SSB phase noise floor in dBc/Hz."""
    f_lin = db_to_linear_power(nf_db)
    p_sig_w = 10.0 ** ((p_sig_dbm - 30.0) / 10.0)
    term = (f_lin * _K_BOLTZMANN * temp_k) / (2.0 * p_sig_w)
    mult = 1.0 + (f0_hz / (2.0 * q_loaded * offset_hz)) ** 2
    return float(10.0 * math.log10(max(term * mult, 1e-30)))


def integrate_phase_noise_to_jitter_s(
    f0_hz: float, offsets_hz: list[float], dbc_per_hz: list[float]
) -> float:
    """Exact piecewise power-law (log-log) integration from SSB L(f) [dBc/Hz] to RMS jitter [s]."""
    f_arr = np.asarray(offsets_hz, dtype=np.float64)
    l_lin = 10.0 ** (np.asarray(dbc_per_hz, dtype=np.float64) / 10.0)
    if f_arr.size < 2 or f0_hz <= 0.0:
        return 0.0
    integral = 0.0
    for i in range(f_arr.size - 1):
        f_a, f_b = float(f_arr[i]), float(f_arr[i + 1])
        l_a, l_b = float(l_lin[i]), float(l_lin[i + 1])
        if f_b <= f_a:
            continue
        if f_a <= 0.0 or l_a <= 0.0 or l_b <= 0.0:
            integral += 0.5 * (l_a + l_b) * (f_b - f_a)
            continue
        log_f = math.log(f_b / f_a)
        slope = math.log(l_b / l_a) / log_f
        p = slope + 1.0
        if abs(p * log_f) < 1e-6:
            integral += l_a * f_a * log_f * (1.0 + 0.5 * p * log_f)
        else:
            integral += l_a * f_a * math.expm1(p * log_f) / p
    area_rad2 = 2.0 * max(integral, 0.0)
    return float(math.sqrt(area_rad2) / (2.0 * math.pi * f0_hz))


class PhaseNoiseLeesonJitterRule:
    """B22: Leeson oscillator SSB phase-noise floor and RMS jitter lower bound."""

    rule_id = "bounds.phase_noise_leeson_jitter"
    provenance = "D. B. Leeson, Proc. IEEE, Feb. 1966; IEEE Std 1139."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        has_leeson = all(
            config.get(k) is not None
            for k in ("f0", "offset_freq", "q_loaded", "p_sig_dbm", "target_pn_dbc_hz")
        )
        has_jitter = all(
            config.get(k) is not None
            for k in ("f0", "offsets_hz", "dbc_per_hz", "max_jitter")
        )
        if not (has_leeson or has_jitter):
            return (
                False,
                [],
                "Provide Leeson fields (f0, offset_freq, q_loaded, p_sig_dbm, target_pn_dbc_hz) "
                "or jitter fields (f0, offsets_hz, dbc_per_hz, max_jitter).",
            )
        return True, ["leeson_linear_region == True"], ""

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

        f0 = parse_frequency_hz(config["f0"])
        if config.get("max_jitter") is not None:
            j_s = integrate_phase_noise_to_jitter_s(
                f0, list(config["offsets_hz"]), list(config["dbc_per_hz"])
            )
            j_lim = parse_time_s(config["max_jitter"])
            margin_fs = (j_lim - j_s) * 1e15
            passed = j_s <= j_lim
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.PASS if passed else CheckStatus.FAIL,
                measured=j_s * 1e15,
                limit=j_lim * 1e15,
                margin=margin_fs,
                units="fs",
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=f"Integrated RMS jitter = {j_s*1e15:.2f} fs vs limit {j_lim*1e15:.2f} fs.",
            )

        fm = parse_frequency_hz(config["offset_freq"])
        q_l = float(config["q_loaded"])
        p_sig = parse_power_dbm(config["p_sig_dbm"])
        nf_db = parse_db(config.get("nf_db", 3.0))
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
                message=(
                    f"HARD_VIOLATION: negative noise figure nf_db={nf_db:g} dB violates "
                    "Leeson's thermal noise bound (NF >= 0 dB)."
                ),
            )
        if q_l <= 0.0 or f0 <= 0.0 or fm <= 0.0:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.CONDITIONAL_BOUND,
                status=CheckStatus.OUT_OF_SCOPE,
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message="Abstained: require f0 > 0, offset_freq > 0, and q_loaded > 0.",
            )
        pn_floor = compute_leeson_phase_noise_dbc_hz(f0, fm, q_l, p_sig, nf_db=nf_db)
        target_pn = parse_dbc_hz(config["target_pn_dbc_hz"])
        margin = target_pn - pn_floor
        passed = margin >= 0.0
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.PASS if passed else CheckStatus.FAIL,
            measured=target_pn,
            limit=pn_floor,
            margin=margin,
            units="dBc/Hz",
            worst_freq_hz=fm,
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"Leeson floor at {fm/1e3:.1f} kHz offset = {pn_floor:.2f} dBc/Hz "
                f"vs target {target_pn:.2f} dBc/Hz."
            ),
            remediation_hint=(
                None
                if passed
                else "Increase resonator loaded Q_L, oscillation signal power, or lower device NF."
            ),
        )
