"""RF system link budget, linearity, phase noise, MIMO, radar, and ADC bounds (10 rules)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from rfauto_contract.bounds.packs._common import _C0, _K_BOLTZMANN, _parse_finite_float
from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractSpec
from rfauto_contract.core.protocols import BoundRule
from rfauto_contract.core.units import (
    db_to_linear_power,
    parse_angle_deg,
    parse_db,
    parse_dbc_hz,
    parse_dimensionless,
    parse_frequency_hz,
    parse_gain_dbi,
    parse_length_m,
    parse_percent_points,
    parse_power_dbm,
    parse_time_s,
)

# --- adc_enob ---

def compute_adc_enob_ceiling(
    n_bits: float, f_in_hz: float, jitter_s: float
) -> tuple[float, float, float]:
    """Return (snr_quant_db, snr_jitter_db, enob_ceiling) for ideal full-scale sine wave."""
    snr_q_db = 6.0206 * n_bits + 1.7609
    if jitter_s <= 0.0:
        return snr_q_db, math.inf, n_bits
    snr_j_db = -20.0 * math.log10(2.0 * math.pi * f_in_hz * jitter_s)
    # Power sum of uncorrelated noise sources
    total_lin = 1.0 / (10.0 ** (-snr_q_db / 10.0) + 10.0 ** (-snr_j_db / 10.0))
    sinad_db = 10.0 * math.log10(total_lin)
    enob = (sinad_db - 1.7609) / 6.0206
    return float(snr_q_db), float(snr_j_db), float(enob)


class AdcEnobJitterRule:
    """B28 (Tier 1): Enforce clock aperture-jitter + quantization ENOB ceiling."""

    rule_id = "bounds.thermal_noise_adc_enob"
    provenance = "R. H. Walden, IEEE JSAC, 1999; IEEE Std 1241."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        for key in ("n_bits", "f_in", "jitter", "target_enob"):
            if config.get(key) is None:
                return False, [], f"Missing required {key!r}."
        return True, ["full_scale_sinusoid == True"], ""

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

        try:
            raw_nbits = config["n_bits"]
            if isinstance(raw_nbits, bool):
                raise ValueError(f"n_bits={raw_nbits!r} must be a positive integer (not bool).")
            n_bits_f = _parse_finite_float(raw_nbits, "n_bits", positive=True)
            if n_bits_f != int(n_bits_f) or int(n_bits_f) < 1:
                raise ValueError(f"n_bits={raw_nbits!r} must be a positive integer >= 1.")
            n_bits = int(n_bits_f)
            f_in = parse_frequency_hz(config["f_in"])
            jitter_s = parse_time_s(config["jitter"])
            target_enob = _parse_finite_float(config["target_enob"], "target_enob")
            if f_in <= 0.0 or jitter_s < 0.0 or target_enob < 0.0:
                raise ValueError("require f_in > 0, jitter >= 0, and target_enob >= 0.")
        except ValueError as exc:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.CONDITIONAL_BOUND,
                status=CheckStatus.OUT_OF_SCOPE,
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=f"Abstained: {exc}",
            )
        snr_q, snr_j, enob_max = compute_adc_enob_ceiling(n_bits, f_in, jitter_s)
        margin = enob_max - target_enob
        passed = margin >= 0.0
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.PASS if passed else CheckStatus.FAIL,
            measured=target_enob,
            limit=enob_max,
            margin=margin,
            units="bits",
            worst_freq_hz=f_in,
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"ADC ENOB ceiling={enob_max:.2f} bits vs target {target_enob:.2f} bits "
                f"(SNR_q={snr_q:.1f} dB, SNR_j={snr_j:.1f} dB)."
            ),
            remediation_hint=(
                None
                if passed
                else (
                    "Reduce clock RMS jitter, lower input IF frequency, "
                    "or increase ADC resolution."
                )
            ),
            details={"snr_quant_db": snr_q, "snr_jitter_db": snr_j, "enob_max": enob_max},
        )


# --- evm_floor ---

def compute_evm_floor_pct(snr_db: float, *, rms_phase_noise_deg: float = 0.0) -> float:
    """Exact RMS EVM (%) floor combining AWGN and Gaussian LO phase noise."""
    snr_lin = 10.0 ** (snr_db / 10.0)
    sigma_phi = math.radians(abs(rms_phase_noise_deg))
    pn_var = 2.0 * (1.0 - math.exp(-0.5 * sigma_phi**2))
    evm_rms = math.sqrt((1.0 / snr_lin) + pn_var)
    return float(evm_rms * 100.0)


class EvmSnrPhaseNoiseRule:
    """B39 (Tier 1): Unavoidable RMS EVM lower bound from link SNR and LO integrated jitter."""

    rule_id = "bounds.evm_snr_phase_noise"
    provenance = "3GPP TS 38.101 / IEEE 802.11; AWGN + Gaussian phase-noise EVM identity."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        for key in ("snr_db", "target_evm_pct"):
            if config.get(key) is None:
                return False, [], f"Missing required {key!r}."
        if parse_percent_points(config["target_evm_pct"]) <= 0.0:
            return False, [], "target_evm_pct must be strictly positive."
        return True, ["uncorrelated_awgn_and_gaussian_phase_noise == True"], ""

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

        snr_db = parse_db(config["snr_db"])
        pn_deg = parse_dimensionless(config.get("rms_phase_noise_deg", 0.0))
        target_evm = parse_percent_points(config["target_evm_pct"])
        floor_evm = compute_evm_floor_pct(snr_db, rms_phase_noise_deg=pn_deg)
        margin = target_evm - floor_evm
        passed = margin >= 0.0
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.PASS if passed else CheckStatus.FAIL,
            measured=floor_evm,
            limit=target_evm,
            margin=margin,
            units="%",
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"EVM floor={floor_evm:.2f}% (SNR={snr_db:g} dB, σφ={pn_deg:g} deg) "
                f"vs target <= {target_evm:.2f}%."
            ),
            remediation_hint=(
                None
                if passed
                else "Increase link SNR, lower LO integrated phase noise, or step down QAM order."
            ),
            details={
                "evm_floor_pct": floor_evm,
                "evm_floor_db": 20.0 * math.log10(max(floor_evm / 100.0, 1e-12)),
            },
        )


# --- iip3_sfdr ---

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
        if config.get("noise_floor_dbm") is not None:
            n_floor_explicit = parse_power_dbm(config["noise_floor_dbm"])
            if not math.isfinite(n_floor_explicit):
                raise ValueError(
                    f"noise_floor_dbm={config['noise_floor_dbm']!r} must be finite."
                )
            details["noise_floor_dbm"] = n_floor_explicit
        else:
            n_floor_explicit = None
        if config.get("target_sfdr_db") is not None:
            if n_floor_explicit is not None:
                n_floor = n_floor_explicit
            else:
                try:
                    bw_hz = parse_frequency_hz(config.get("bandwidth", "1 MHz"))
                    nf_db = parse_db(config.get("rx_nf_db", 3.0))
                    temp_k = _parse_finite_float(
                        config.get("temp_k", 290.0), "temp_k", positive=True
                    )
                    if bw_hz <= 0.0:
                        raise ValueError("bandwidth must be > 0.")
                except ValueError as exc:
                    return CheckResult(
                        rule_id=self.rule_id,
                        category="bound",
                        tier=VerdictTier.CONDITIONAL_BOUND,
                        status=CheckStatus.OUT_OF_SCOPE,
                        assumptions_checked=assumptions,
                        provenance=self.provenance,
                        message=f"Abstained: {exc}",
                    )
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
                            f"HARD_VIOLATION: negative rx_nf_db={nf_db:g} dB (require >= 0 dB)."
                        ),
                        details=details,
                    )
                f_lin = 10.0 ** (nf_db / 10.0)
                t_eff = temp_k + (f_lin - 1.0) * 290.0
                n_floor = 10.0 * math.log10(_K_BOLTZMANN * t_eff * bw_hz * 1e3)
            sfdr = compute_sfdr_db(iip3_tot, n_floor)
            tgt = parse_db(config["target_sfdr_db"])
            sfdr_margin = sfdr - tgt
            details["noise_floor_dbm"] = n_floor
            details["achievable_sfdr_db"] = sfdr
            if config.get("target_iip3_dbm") is not None:
                tgt_iip3 = parse_power_dbm(config["target_iip3_dbm"])
                iip3_margin = iip3_tot - tgt_iip3
                details["target_iip3_dbm"] = tgt_iip3
                details["iip3_margin_db"] = iip3_margin
                details["target_sfdr_db"] = tgt
                details["sfdr_margin_db"] = sfdr_margin
                both_pass = sfdr_margin >= 0.0 and iip3_margin >= 0.0
                if iip3_margin < sfdr_margin:
                    meas, lim, margin, units = iip3_tot, tgt_iip3, iip3_margin, "dBm"
                else:
                    meas, lim, margin, units = sfdr, tgt, sfdr_margin, "dB"
                return CheckResult(
                    rule_id=self.rule_id,
                    category="bound",
                    tier=VerdictTier.HARD_VIOLATION,
                    status=CheckStatus.PASS if both_pass else CheckStatus.FAIL,
                    measured=meas,
                    limit=lim,
                    margin=margin,
                    units=units,
                    assumptions_checked=assumptions,
                    provenance=self.provenance,
                    message=(
                        f"Cascaded IIP3={iip3_tot:.2f} dBm (target {tgt_iip3:.2f} dBm), "
                        f"SFDR={sfdr:.2f} dB (target {tgt:.2f} dB, N={n_floor:.2f} dBm)."
                    ),
                    details=details,
                )
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.PASS if sfdr_margin >= 0.0 else CheckStatus.FAIL,
                measured=sfdr,
                limit=tgt,
                margin=sfdr_margin,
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
        if n_floor_explicit is not None:
            details["achievable_sfdr_db"] = compute_sfdr_db(iip3_tot, n_floor_explicit)
            details["note"] = (
                "noise_floor_dbm is only evaluated against pass/fail when "
                "target_sfdr_db is provided."
            )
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


# --- image_rejection ---

def compute_irr_db(amp_imbalance_db: float, phase_imbalance_deg: float) -> float:
    """Exact Razavi §4.2.3 image-rejection ratio (dB, positive)."""
    g = 10.0 ** (amp_imbalance_db / 20.0)
    dphi = math.radians(phase_imbalance_deg)
    num = 1.0 + 2.0 * g * math.cos(dphi) + g**2
    den = 1.0 - 2.0 * g * math.cos(dphi) + g**2
    if den < 1e-18:
        return math.inf
    return float(10.0 * math.log10(num / den))


class ImageRejectionIrrRule:
    """B37 (Tier 1): Exact I/Q image-rejection ceiling from gain & phase mismatch."""

    rule_id = "bounds.image_rejection_irr"
    provenance = "B. Razavi, RF Microelectronics, 2nd Ed., §4.2.3, Eq. (4.35)."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        for key in ("amp_imbalance_db", "phase_imbalance_deg", "target_irr_db"):
            if config.get(key) is None:
                return False, [], f"Missing required {key!r}."
        return True, ["quadrature_iq_architecture == True"], ""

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

        amp_db = abs(parse_db(config["amp_imbalance_db"]))
        phase_deg = abs(parse_angle_deg(config["phase_imbalance_deg"]))
        target_irr = abs(parse_db(config["target_irr_db"]))
        irr_max = compute_irr_db(amp_db, phase_deg)
        margin = irr_max - target_irr
        passed = margin >= 0.0
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.PASS if passed else CheckStatus.FAIL,
            measured=target_irr,
            limit=irr_max if math.isfinite(irr_max) else 999.0,
            margin=margin if math.isfinite(margin) else 999.0,
            units="dB",
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"I/Q mismatch (ΔA={amp_db:.2f} dB, Δφ={phase_deg:.2f} deg) max IRR="
                f"{irr_max:.2f} dB vs target {target_irr:.2f} dB."
            ),
            remediation_hint=(
                None
                if passed
                else "Add digital I/Q calibration or tighten LO quadrature phase/gain matching."
            ),
            details={"irr_max_db": irr_max if math.isfinite(irr_max) else None},
        )


# --- link_budget ---

def compute_fspl_db(freq_hz: float, distance_m: float) -> float:
    """Free-space path loss in dB."""
    return float(20.0 * math.log10(4.0 * math.pi * distance_m * freq_hz / _C0))


def compute_shannon_capacity_bps(bandwidth_hz: float, snr_db: float) -> float:
    """Shannon-Hartley channel capacity C = B * log2(1 + SNR_lin) in bits/s."""
    snr_lin = 10.0 ** (snr_db / 10.0)
    return float(bandwidth_hz * math.log2(1.0 + snr_lin))


class LinkBudgetShannonRule:
    """B17 (Tier 1): Enforce FSPL, thermal noise floor, SNR, and Shannon capacity limits."""

    rule_id = "bounds.link_budget_shannon"
    provenance = "C. E. Shannon, BSTJ, 1948; H. T. Friis, Proc. IRE, 1946."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        required = ("freq", "distance", "tx_power_dbm", "bandwidth")
        for key in required:
            if config.get(key) is None:
                return False, [], f"Missing required {key!r}."
        if config.get("target_snr_db") is None and config.get("target_data_rate_bps") is None:
            return False, [], "Provide 'target_snr_db' and/or 'target_data_rate_bps'."
        return True, ["free_space_los == True"], ""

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

        try:
            freq_hz = parse_frequency_hz(config["freq"])
            dist_m = parse_length_m(config["distance"])
            tx_dbm = parse_power_dbm(config["tx_power_dbm"])
            gt_dbi = parse_gain_dbi(config.get("tx_gain_dbi", 0.0))
            gr_dbi = parse_gain_dbi(config.get("rx_gain_dbi", 0.0))
            bw_hz = parse_frequency_hz(config["bandwidth"])
            nf_db = parse_db(config.get("rx_nf_db", 0.0))
            temp_k = _parse_finite_float(config.get("temp_k", 290.0), "temp_k", positive=True)
            misc_loss_db = parse_db(config.get("misc_loss_db", 0.0))
            if freq_hz <= 0.0 or dist_m <= 0.0 or bw_hz <= 0.0 or misc_loss_db < 0.0:
                raise ValueError(
                    "require freq > 0, distance > 0, bandwidth > 0, and misc_loss_db >= 0."
                )
        except ValueError as exc:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.CONDITIONAL_BOUND,
                status=CheckStatus.OUT_OF_SCOPE,
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=f"Abstained: {exc}",
            )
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
            )

        fspl = compute_fspl_db(freq_hz, dist_m)
        rx_dbm = tx_dbm + gt_dbi + gr_dbi - fspl - misc_loss_db
        noise_dbm = 10.0 * math.log10(_K_BOLTZMANN * temp_k * bw_hz * 1e3) + nf_db
        snr_db = rx_dbm - noise_dbm
        capacity_bps = compute_shannon_capacity_bps(bw_hz, snr_db)

        details = {
            "fspl_db": fspl,
            "rx_power_dbm": rx_dbm,
            "noise_floor_dbm": noise_dbm,
            "achievable_snr_db": snr_db,
            "shannon_capacity_mbps": capacity_bps / 1e6,
        }

        if config.get("target_data_rate_bps") is not None:
            target_bps = _parse_finite_float(
                config["target_data_rate_bps"], "target_data_rate_bps"
            )
            if target_bps < 0.0:
                return CheckResult(
                    rule_id=self.rule_id,
                    category="bound",
                    tier=VerdictTier.CONDITIONAL_BOUND,
                    status=CheckStatus.ERROR,
                    assumptions_checked=assumptions,
                    provenance=self.provenance,
                    message=f"Invalid target_data_rate_bps={target_bps!r}: must be >= 0.",
                )
            margin_mbps = (capacity_bps - target_bps) / 1e6
            passed = capacity_bps >= target_bps
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.PASS if passed else CheckStatus.FAIL,
                measured=target_bps / 1e6,
                limit=capacity_bps / 1e6,
                margin=margin_mbps,
                units="Mbps",
                worst_freq_hz=freq_hz,
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=(
                    f"Target rate {target_bps/1e6:.2f} Mbps vs Shannon ceiling "
                    f"{capacity_bps/1e6:.2f} Mbps (SNR={snr_db:.2f} dB, FSPL={fspl:.2f} dB)."
                ),
                remediation_hint=(
                    None
                    if passed
                    else "Increase EIRP, antenna gain, bandwidth, or reduce range / receiver NF."
                ),
                details=details,
            )

        target_snr = parse_db(config["target_snr_db"])
        margin = snr_db - target_snr
        passed = margin >= 0.0
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.PASS if passed else CheckStatus.FAIL,
            measured=snr_db,
            limit=target_snr,
            margin=margin,
            units="dB",
            worst_freq_hz=freq_hz,
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"Achievable SNR={snr_db:.2f} dB vs target {target_snr:.2f} dB "
                f"(FSPL={fspl:.2f} dB, C={capacity_bps/1e6:.2f} Mbps)."
            ),
            remediation_hint=(
                None
                if passed
                else "Increase EIRP, antenna gain, or reduce bandwidth / noise figure / range."
            ),
            details=details,
        )


# --- mimo_capacity ---

def compute_mimo_jensen_upper_bound_bps(
    bandwidth_hz: float, snr_db: float, n_tx: int, n_rx: int, frob_norm_sq: float | None = None
) -> float:
    """Jensen upper bound C <= B * r * log2(1 + (SNR / N_tx) * (||H||_F^2 / r))."""
    r = min(n_tx, n_rx)
    h_sq = float(n_tx * n_rx) if frob_norm_sq is None else float(frob_norm_sq)
    snr_lin = 10.0 ** (snr_db / 10.0)
    return float(bandwidth_hz * r * math.log2(1.0 + (snr_lin / n_tx) * (h_sq / r)))


def compute_mimo_svd_capacity_bps(
    bandwidth_hz: float, snr_db: float, singular_values: list[float], n_tx: int
) -> float:
    """Exact equal-power Foschini-Telatar MIMO capacity from channel singular values."""
    snr_lin = 10.0 ** (snr_db / 10.0)
    return float(
        bandwidth_hz * sum(math.log2(1.0 + (snr_lin / n_tx) * (sv * sv)) for sv in singular_values)
    )


class MimoCapacitySvdRule:
    """B25 (Tier 1): Enforce exact Foschini-Telatar / Jensen MIMO spectral efficiency ceiling."""

    rule_id = "bounds.mimo_capacity_svd"
    provenance = "I. E. Telatar, Eur. Trans. Telecomm., 1999; Foschini & Gans, 1998."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        for key in ("bandwidth", "snr_db", "n_tx", "n_rx", "target_rate_bps"):
            if config.get(key) is None:
                return False, [], f"Missing required {key!r}."
        return True, ["equal_power_gaussian_inputs == True"], ""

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

        try:
            bw_hz = parse_frequency_hz(config["bandwidth"])
            snr_db = parse_db(config["snr_db"])
            n_tx_f = _parse_finite_float(config["n_tx"], "n_tx", positive=True)
            n_rx_f = _parse_finite_float(config["n_rx"], "n_rx", positive=True)
            n_tx = int(n_tx_f)
            n_rx = int(n_rx_f)
            if n_tx != n_tx_f or n_rx != n_rx_f or bw_hz <= 0.0:
                raise ValueError("require bandwidth > 0 and integer n_tx, n_rx >= 1.")
            target_bps = _parse_finite_float(
                config["target_rate_bps"], "target_rate_bps", non_negative=True
            )

            if config.get("singular_values") is not None:
                sv = [
                    _parse_finite_float(x, "singular_value", non_negative=True)
                    for x in config["singular_values"]
                ]
                rank_cap = min(n_tx, n_rx)
                if len(sv) > rank_cap:
                    raise ValueError(
                        f"len(singular_values)={len(sv)} exceeds min(n_tx, n_rx)={rank_cap} "
                        f"for a {n_tx}x{n_rx} MIMO channel."
                    )
                cap_bps = compute_mimo_svd_capacity_bps(bw_hz, snr_db, sv, n_tx)
                frob_sq = float(np.sum(np.square(sv)))
            else:
                frob_sq = (
                    _parse_finite_float(
                        config["frob_norm_sq"], "frob_norm_sq", non_negative=True
                    )
                    if config.get("frob_norm_sq") is not None
                    else float(n_tx * n_rx)
                )
                cap_bps = compute_mimo_jensen_upper_bound_bps(bw_hz, snr_db, n_tx, n_rx, frob_sq)
        except (TypeError, ValueError) as exc:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.CONDITIONAL_BOUND,
                status=CheckStatus.OUT_OF_SCOPE,
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=f"Abstained: {exc}",
            )

        margin_mbps = (cap_bps - target_bps) / 1e6
        passed = cap_bps >= target_bps
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.PASS if passed else CheckStatus.FAIL,
            measured=target_bps / 1e6,
            limit=cap_bps / 1e6,
            margin=margin_mbps,
            units="Mbps",
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"{n_tx}x{n_rx} MIMO target {target_bps/1e6:.2f} Mbps vs "
                f"ceiling {cap_bps/1e6:.2f} Mbps (SNR={snr_db:.1f} dB)."
            ),
            details={"capacity_mbps": cap_bps / 1e6, "frob_norm_sq": frob_sq},
        )


# --- p1db_iip3 ---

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


# --- phase_noise_jitter ---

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
        raw_q = config["q_loaded"]
        if isinstance(raw_q, bool):
            raise ValueError(f"q_loaded={raw_q!r} must be finite > 0.")
        q_l = float(raw_q)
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
        if (
            not (math.isfinite(q_l) and math.isfinite(f0) and math.isfinite(fm))
            or q_l <= 0.0
            or f0 <= 0.0
            or fm <= 0.0
        ):
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.CONDITIONAL_BOUND,
                status=CheckStatus.OUT_OF_SCOPE,
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=(
                    "Abstained: require finite f0 > 0, offset_freq > 0, and q_loaded > 0."
                ),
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


# --- radar_range ---

def compute_radar_rx_power_dbm(
    freq_hz: float,
    range_m: float,
    tx_power_dbm: float,
    gt_dbi: float,
    gr_dbi: float,
    rcs_m2: float,
    *,
    losses_db: float = 0.0,
) -> float:
    """Exact monostatic radar equation received power in dBm."""
    if freq_hz <= 0.0 or range_m <= 0.0:
        raise ValueError("freq_hz and range_m must be strictly positive.")
    lam = _C0 / freq_hz
    pt_w = 10.0 ** ((tx_power_dbm - 30.0) / 10.0)
    gt = 10.0 ** (gt_dbi / 10.0)
    gr = 10.0 ** (gr_dbi / 10.0)
    loss = 10.0 ** (losses_db / 10.0)
    pr_w = (pt_w * gt * gr * lam * lam * rcs_m2) / (((4.0 * math.pi) ** 3) * (range_m**4) * loss)
    return float(10.0 * math.log10(max(pr_w, 1e-30)) + 30.0)


class RadarRangeEquationRule:
    """B24 (Tier 1): Enforce exact monostatic radar received-power and SNR ceilings."""

    rule_id = "bounds.radar_range_equation"
    provenance = "M. I. Skolnik, Radar Handbook, 3rd Ed., Ch. 1; Pozar §14.1."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        for key in ("freq", "range", "tx_power_dbm", "rcs_m2", "bandwidth", "target_snr_db"):
            if config.get(key) is None:
                return False, [], f"Missing required {key!r}."
        return True, ["monostatic_free_space == True"], ""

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

        try:
            freq_hz = parse_frequency_hz(config["freq"])
            rng_m = parse_length_m(config["range"])
            tx_dbm = parse_power_dbm(config["tx_power_dbm"])
            gt = parse_gain_dbi(config.get("tx_gain_dbi", 0.0))
            gr = parse_gain_dbi(config.get("rx_gain_dbi", gt))
            rcs = _parse_finite_float(config["rcs_m2"], "rcs_m2", positive=True)
            bw_hz = parse_frequency_hz(config["bandwidth"])
            nf_db = parse_db(config.get("rx_nf_db", 0.0))
            losses_db = parse_db(config.get("losses_db", 0.0))
            temp_k = _parse_finite_float(config.get("temp_k", 290.0), "temp_k", positive=True)
            if freq_hz <= 0.0 or rng_m <= 0.0 or bw_hz <= 0.0 or losses_db < 0.0:
                raise ValueError(
                    "require freq > 0, range > 0, bandwidth > 0, and losses_db >= 0."
                )
        except ValueError as exc:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.CONDITIONAL_BOUND,
                status=CheckStatus.OUT_OF_SCOPE,
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=f"Abstained: {exc}",
            )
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
            )

        pr_dbm = compute_radar_rx_power_dbm(
            freq_hz, rng_m, tx_dbm, gt, gr, rcs, losses_db=losses_db
        )
        n_dbm = 10.0 * math.log10(_K_BOLTZMANN * temp_k * bw_hz * 1e3) + nf_db
        snr_db = pr_dbm - n_dbm
        tgt_snr = parse_db(config["target_snr_db"])
        margin = snr_db - tgt_snr
        passed = margin >= 0.0
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.PASS if passed else CheckStatus.FAIL,
            measured=snr_db,
            limit=tgt_snr,
            margin=margin,
            units="dB",
            worst_freq_hz=freq_hz,
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"Radar SNR={snr_db:.2f} dB vs target {tgt_snr:.2f} dB "
                f"(P_r={pr_dbm:.2f} dBm, N={n_dbm:.2f} dBm, R={rng_m/1e3:.2f} km)."
            ),
            remediation_hint=(
                None
                if passed
                else "Increase transmit power, antenna gain, integration time, or reduce range."
            ),
            details={"rx_power_dbm": pr_dbm, "noise_floor_dbm": n_dbm},
        )


# --- thermal_mds ---

_K_B = 1.380649e-23


def compute_mds_sensitivity_dbm(
    bandwidth_hz: float,
    nf_db: float,
    snr_min_db: float,
    *,
    temp_k: float = 290.0,
) -> float:
    """Exact IEEE receiver noise floor P_sens = 10log10(k*(T_s + (F-1)*290)*B*1e3) + SNR_min."""
    if bandwidth_hz <= 0.0 or temp_k <= 0.0:
        raise ValueError("bandwidth_hz and temp_k must be strictly positive.")
    f_lin = 10.0 ** (nf_db / 10.0)
    t_eff = temp_k + (f_lin - 1.0) * 290.0
    if t_eff <= 0.0:
        raise ValueError("Effective noise temperature must be strictly positive.")
    noise_dbm = 10.0 * math.log10(_K_B * t_eff * bandwidth_hz * 1e3)
    return float(noise_dbm + snr_min_db)


class ThermalMdsSensitivityRule:
    """B38 (Tier 1): Exact thermal kTB + NF + SNR receiver sensitivity lower bound."""

    rule_id = "bounds.thermal_mds_sensitivity"
    provenance = "IEEE Std 145/100; D. M. Pozar, Microwave Engineering, 4th Ed., §10.1."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        for key in ("bandwidth", "nf_db", "target_sensitivity_dbm"):
            if config.get(key) is None:
                return False, [], f"Missing required {key!r}."
        return True, ["matched_thermal_noise_floor == True"], ""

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

        bw_hz = parse_frequency_hz(config["bandwidth"])
        nf_db = parse_db(config["nf_db"])
        snr_min_db = parse_db(config.get("snr_min_db", 0.0))
        temp_k = parse_dimensionless(config.get("temp_k", 290.0))
        target_dbm = parse_power_dbm(config["target_sensitivity_dbm"])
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
                    "the thermodynamic thermal noise floor (F >= 1, NF >= 0 dB)."
                ),
            )
        if bw_hz <= 0.0 or temp_k <= 0.0:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.CONDITIONAL_BOUND,
                status=CheckStatus.OUT_OF_SCOPE,
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message="Abstained: require bandwidth > 0 and temp_k > 0.",
            )

        mds_dbm = compute_mds_sensitivity_dbm(bw_hz, nf_db, snr_min_db, temp_k=temp_k)
        # Sensitivity lower bound: target_dbm >= mds_dbm is feasible.
        margin = target_dbm - mds_dbm
        passed = margin >= 0.0
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.PASS if passed else CheckStatus.FAIL,
            measured=target_dbm,
            limit=mds_dbm,
            margin=margin,
            units="dBm",
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"MDS floor={mds_dbm:.2f} dBm (BW={bw_hz / 1e6:g} MHz, NF={nf_db:g} dB, "
                f"T={temp_k:g} K, SNRmin={snr_min_db:g} dB) vs target {target_dbm:.2f} dBm."
            ),
            remediation_hint=(
                None
                if passed
                else (
                    "Lower receiver NF, narrow BW, add coding gain, or cool the front-end."
                )
            ),
            details={"mds_dbm": mds_dbm, "ktb_dbm": 10.0 * math.log10(_K_B * temp_k * bw_hz * 1e3)},
        )


def get_rules() -> list[tuple[BoundRule, tuple[str, ...]]]:
    """Return (rule_instance, yaml_aliases) pairs for this bound pack."""
    return [
        (AdcEnobJitterRule(), ('adc_enob', 'aperture_jitter')),
        (EvmSnrPhaseNoiseRule(), ('evm_floor', 'evm_snr')),
        (Iip3SfdrCascadeRule(), ('iip3_sfdr', 'linearity_cascade')),
        (ImageRejectionIrrRule(), ('irr', 'iq_image')),
        (LinkBudgetShannonRule(), ('link_budget', 'shannon_capacity')),
        (MimoCapacitySvdRule(), ('mimo_capacity', 'foschini_telatar')),
        (P1dbIip3CubicRule(), ('p1db_iip3', 'cubic_ip3')),
        (PhaseNoiseLeesonJitterRule(), ('phase_noise', 'leeson_jitter')),
        (RadarRangeEquationRule(), ('radar_range', 'radar_snr')),
        (ThermalMdsSensitivityRule(), ('mds', 'rx_sensitivity')),
    ]
