"""Rule B13: Exact 2-port noise circles, 50-Ohm NF, and Fmin lower bound."""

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
    parse_frequency_hz,
    parse_impedance_ohm,
)
from rfauto_contract.io.contract_loader import resolve_relative_path
from rfauto_contract.io.touchstone import TouchstoneLoadError, load_touchstone


def compute_noise_factor_at_gamma(
    nfmin_db: float,
    gamma_opt: complex,
    rn_ohm: float,
    gamma_s: complex,
    *,
    z0_ohm: float = 50.0,
) -> float:
    """Exact Friis/Pozar noise factor F(Gamma_s) for a linear noisy 2-port."""
    fmin_lin = db_to_linear_power(nfmin_db)
    rn_norm = rn_ohm / z0_ohm
    denom = (1.0 - abs(gamma_s) ** 2) * abs(1.0 + gamma_opt) ** 2
    if denom <= 1e-15:
        return math.inf
    return float(fmin_lin + (4.0 * rn_norm * abs(gamma_s - gamma_opt) ** 2) / denom)


def source_gamma_in_noise_frame(z_source_ohm: float, z0_ohm: float) -> complex:
    """Reflection coefficient of a real source impedance in the noise reference frame z0.

    Moebius map Gamma_s = (Z_s - Z0) / (Z_s + Z0); equals 0 only when Z_s == Z0. Used to
    evaluate the 50-Ohm NF when noise parameters are referenced to e.g. 75 Ohm.
    """
    if z0_ohm <= 0.0 or not math.isfinite(z0_ohm):
        raise ValueError(f"z0_ohm must be positive finite, got {z0_ohm!r}")
    if z_source_ohm < 0.0 or not math.isfinite(z_source_ohm):
        raise ValueError(f"z_source_ohm must be non-negative finite, got {z_source_ohm!r}")
    return complex((z_source_ohm - z0_ohm) / (z_source_ohm + z0_ohm))


def compute_noise_circle(
    nfmin_db: float,
    gamma_opt: complex,
    rn_ohm: float,
    target_nf_db: float,
    *,
    z0_ohm: float = 50.0,
) -> tuple[complex, float]:
    """Return constant noise-figure circle (center C_F, radius R_F) in Gamma_s plane."""
    f_min = db_to_linear_power(nfmin_db)
    f_tgt = db_to_linear_power(target_nf_db)
    if f_tgt < f_min:
        raise ValueError(f"target_nf_db={target_nf_db:.3f} < Fmin={nfmin_db:.3f} dB")
    rn_norm = rn_ohm / z0_ohm
    if rn_norm <= 0.0:
        return gamma_opt, 0.0
    n_param = (f_tgt - f_min) / (4.0 * rn_norm) * abs(1.0 + gamma_opt) ** 2
    center = gamma_opt / (1.0 + n_param)
    radius_sq = (n_param**2 + n_param * (1.0 - abs(gamma_opt) ** 2)) / (1.0 + n_param) ** 2
    return complex(center), float(math.sqrt(max(0.0, radius_sq)))


class NoiseCirclesMatchRule:
    """B13: Exact noise-figure floor (Fmin), 50-Ohm NF, and constant-NF circle geometry."""

    rule_id = "bounds.noise_circles_match"
    provenance = "D. M. Pozar, Microwave Engineering, 4th Ed., §12.3; G. Gonzalez, Ch. 4."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = base_dir
        assumptions: list[str] = []
        if not spec.device.linear_small_signal:
            return False, assumptions, "device.linear_small_signal is False."
        assumptions.append("device.linear_small_signal == True")
        if spec.device.num_ports != 2:
            return False, assumptions, f"Requires 2-port device, got {spec.device.num_ports}."
        assumptions.append("device.num_ports == 2")
        if config.get("target_nf_db") is None:
            return False, assumptions, "Missing required 'target_nf_db'."
        has_file = config.get("load_sparam") is not None
        has_explicit = (
            config.get("nfmin_db") is not None
            and config.get("gamma_opt") is not None
            and config.get("rn_ohm") is not None
        )
        if not (has_file or has_explicit):
            return (
                False,
                assumptions,
                "Provide either 'load_sparam' (with noise block) or explicit "
                "'nfmin_db', 'gamma_opt', and 'rn_ohm'.",
            )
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

        target_nf_db = parse_db(config["target_nf_db"])
        z0 = parse_impedance_ohm(config.get("z0", 50.0))
        if not math.isfinite(z0) or z0 <= 0.0:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.ERROR,
                provenance=self.provenance,
                message=f"Invalid noise reference impedance z0={z0!r} (require finite > 0 Ohm).",
                details={"reason_code": "INVALID_Z0"},
            )
        if not math.isfinite(target_nf_db) or target_nf_db < 0.0:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.FAIL,
                measured=target_nf_db if math.isfinite(target_nf_db) else None,
                limit=0.0,
                margin=target_nf_db if math.isfinite(target_nf_db) else None,
                units="dB",
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=f"HARD_VIOLATION: target_nf_db={target_nf_db!r} must be finite >= 0 dB.",
                details={"reason_code": "NEGATIVE_TARGET_NF"},
            )

        if config.get("load_sparam") is not None:
            sp_path = resolve_relative_path(str(config["load_sparam"]), base_dir)
            try:
                net = load_touchstone(sp_path)
            except TouchstoneLoadError as exc:
                return CheckResult(
                    rule_id=self.rule_id,
                    category="bound",
                    tier=VerdictTier.HARD_VIOLATION,
                    status=CheckStatus.ERROR,
                    provenance=self.provenance,
                    message=str(exc),
                )
            if net.noise is None:
                return CheckResult(
                    rule_id=self.rule_id,
                    category="bound",
                    tier=VerdictTier.CONDITIONAL_BOUND,
                    status=CheckStatus.OUT_OF_SCOPE,
                    assumptions_checked=assumptions,
                    provenance=self.provenance,
                    message=f"Abstained: Touchstone file {sp_path.name} contains no noise block.",
                )
            nf = net.noise
            nf_issues = nf.integrity_issues()
            if nf_issues:
                return CheckResult(
                    rule_id=self.rule_id,
                    category="bound",
                    tier=VerdictTier.CONDITIONAL_BOUND,
                    status=CheckStatus.OUT_OF_SCOPE,
                    assumptions_checked=assumptions,
                    provenance=self.provenance,
                    message=(
                        f"Abstained: noise block in {sp_path.name} fails integrity "
                        f"({'; '.join(nf_issues)})."
                    ),
                    details={"noise_integrity_issues": nf_issues},
                )
            freqs = nf.freq_hz
            nfmin_arr = nf.nfmin_db
            gopt_arr = nf.gamma_opt
            rn_arr = nf.rn_ohm
            z0 = nf.z0_ohm
            if config.get("band") is not None:
                f_lo = parse_frequency_hz(config["band"][0])
                f_hi = parse_frequency_hz(config["band"][1])
                mask = (freqs >= f_lo) & (freqs <= f_hi)
                if not np.any(mask):
                    return CheckResult(
                        rule_id=self.rule_id,
                        category="bound",
                        tier=VerdictTier.CONDITIONAL_BOUND,
                        status=CheckStatus.OUT_OF_SCOPE,
                        assumptions_checked=assumptions,
                        provenance=self.provenance,
                        message="Abstained: no noise data points inside requested band.",
                    )
                freqs = freqs[mask]
                nfmin_arr = nfmin_arr[mask]
                gopt_arr = gopt_arr[mask]
                rn_arr = rn_arr[mask]
            worst_idx = int(np.argmax(nfmin_arr))
            worst_f = float(freqs[worst_idx])
            fmin_worst = float(nfmin_arr[worst_idx])
            gopt_w = complex(gopt_arr[worst_idx])
            rn_w = float(rn_arr[worst_idx])
        else:
            fmin_worst = parse_db(config["nfmin_db"])
            gopt_w = complex(config["gamma_opt"])
            rn_w = parse_impedance_ohm(config["rn_ohm"])
            worst_f = None
            bad_noise: list[str] = []
            if not math.isfinite(fmin_worst) or fmin_worst < 0.0:
                bad_noise.append(f"nfmin_db={fmin_worst!r} < 0 dB")
            if (
                not (math.isfinite(gopt_w.real) and math.isfinite(gopt_w.imag))
                or abs(gopt_w) >= 1.0
            ):
                bad_noise.append(f"|gamma_opt|={abs(gopt_w):.4g} >= 1.0")
            if not math.isfinite(rn_w) or rn_w <= 0.0:
                bad_noise.append(f"rn_ohm={rn_w!r} <= 0 Ohm")
            if bad_noise:
                return CheckResult(
                    rule_id=self.rule_id,
                    category="bound",
                    tier=VerdictTier.HARD_VIOLATION,
                    status=CheckStatus.FAIL,
                    assumptions_checked=assumptions,
                    provenance=self.provenance,
                    message=f"HARD_VIOLATION: invalid noise parameters ({'; '.join(bad_noise)}).",
                    details={"reason_code": "INVALID_NOISE_PARAMS", "issues": bad_noise},
                )

        # 50-Ohm source mapped into the noise reference frame z0 (Moebius; 0 iff z0 == 50).
        try:
            nf_50_lin = compute_noise_factor_at_gamma(
                fmin_worst, gopt_w, rn_w, source_gamma_in_noise_frame(50.0, z0), z0_ohm=z0
            )
        except ValueError as exc:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.ERROR,
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=f"Noise circle error: {exc}",
            )
        nf_50_db = 10.0 * math.log10(max(nf_50_lin, 1e-12))
        margin = target_nf_db - fmin_worst
        if margin < 0.0:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.FAIL,
                measured=target_nf_db,
                limit=fmin_worst,
                margin=margin,
                units="dB",
                worst_freq_hz=worst_f,
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=(
                    f"Target NF ({target_nf_db:.2f} dB) is strictly below device Fmin "
                    f"({fmin_worst:.2f} dB); no passive input match can achieve it."
                ),
                remediation_hint=(
                    f"Relax target_nf_db >= {fmin_worst:.2f} dB or pick a lower-noise transistor."
                ),
                details={"nf_50ohm_db": nf_50_db, "rn_ohm": rn_w},
            )

        center, radius = compute_noise_circle(fmin_worst, gopt_w, rn_w, target_nf_db, z0_ohm=z0)
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.PASS,
            measured=target_nf_db,
            limit=fmin_worst,
            margin=margin,
            units="dB",
            worst_freq_hz=worst_f,
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"Noise target feasible (target={target_nf_db:.2f} dB >= Fmin={fmin_worst:.2f} dB, "
                f"50-Ohm NF={nf_50_db:.2f} dB, circle R_F={radius:.3f})."
            ),
            details={
                "nf_50ohm_db": nf_50_db,
                "circle_center_re": center.real,
                "circle_center_im": center.imag,
                "circle_radius": radius,
                "gamma_opt_abs": abs(gopt_w),
                "rn_ohm": rn_w,
            },
        )
