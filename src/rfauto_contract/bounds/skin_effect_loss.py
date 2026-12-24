"""Rule B15: Causal minimum transmission-line attenuation (dielectric + skin + roughness)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractSpec
from rfauto_contract.core.units import (
    parse_db,
    parse_dimensionless,
    parse_frequency_hz,
    parse_length_m,
)

_C0 = 299_792_458.0
_MU0 = 4.0e-7 * math.pi
# Exact dielectric attenuation coefficient: pi * (20 / ln 10) dB/Np = 27.2875... (formerly 27.3).
_ALPHA_D_DB_COEFF = 20.0 * math.pi / math.log(10.0)


def compute_dielectric_loss_db_per_m(
    freq_hz: float, er_eff: float, tan_delta: float
) -> float:
    """Plane-wave / TEM dielectric attenuation constant alpha_d in dB/m."""
    if freq_hz <= 0.0 or er_eff <= 0.0:
        raise ValueError("freq_hz and er_eff must be strictly positive.")
    lam0 = _C0 / freq_hz
    return float(_ALPHA_D_DB_COEFF * math.sqrt(er_eff) * tan_delta / lam0)


def compute_hammerstad_roughness_factor(
    freq_hz: float, rms_roughness_m: float, sigma_s_per_m: float = 5.8e7
) -> float:
    """Hammerstad-Jensen surface roughness loss multiplier K_SR >= 1."""
    if rms_roughness_m <= 0.0:
        return 1.0
    if freq_hz <= 0.0 or sigma_s_per_m <= 0.0:
        raise ValueError("freq_hz and sigma_s_per_m must be strictly positive.")
    delta_s = 1.0 / math.sqrt(math.pi * freq_hz * _MU0 * sigma_s_per_m)
    return float(1.0 + (2.0 / math.pi) * math.atan(1.4 * (rms_roughness_m / delta_s) ** 2))


def compute_skin_depth_m(freq_hz: float, sigma_s_per_m: float = 5.8e7) -> float:
    """Conductor skin depth delta_s in meters."""
    if freq_hz <= 0.0 or sigma_s_per_m <= 0.0:
        raise ValueError("freq_hz and sigma_s_per_m must be strictly positive.")
    return float(1.0 / math.sqrt(math.pi * freq_hz * _MU0 * sigma_s_per_m))


class SkinEffectLossRule:
    """B15: Lower bound on passive PCB/interconnect insertion loss from dielectric & skin loss."""

    rule_id = "bounds.skin_effect_loss"
    provenance = "D. M. Pozar, Microwave Engineering, §2.7 & §3.8; Hammerstad & Jensen (IMS 1980)."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = base_dir
        assumptions: list[str] = []
        if not spec.device.passive:
            return False, assumptions, "device.passive is False."
        assumptions.append("device.passive == True")
        for key in ("freq", "length", "er_eff", "tan_delta", "max_loss_db"):
            if config.get(key) is None:
                return False, assumptions, f"Missing required parameter {key!r}."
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

        freq_hz = parse_frequency_hz(config["freq"])
        length_m = parse_length_m(config["length"])
        er_eff = parse_dimensionless(config["er_eff"])
        tan_d = parse_dimensionless(config["tan_delta"])
        max_loss_db = abs(parse_db(config["max_loss_db"]))

        alpha_d = compute_dielectric_loss_db_per_m(freq_hz, er_eff, tan_d)
        loss_diel_db = alpha_d * length_m

        # Optional conductor skin-effect loss estimate if width & z0 are declared.
        loss_cond_db = 0.0
        k_sr = 1.0
        sigma = float(config.get("sigma_s_per_m", 5.8e7))
        rq = parse_length_m(config["rms_roughness"]) if config.get("rms_roughness") else 0.0
        delta_s = compute_skin_depth_m(freq_hz, sigma)
        if config.get("trace_width") is not None and config.get("z0") is not None:
            width_m = parse_length_m(config["trace_width"])
            z0 = float(config["z0"])
            r_s = 1.0 / (sigma * delta_s)
            k_sr = compute_hammerstad_roughness_factor(freq_hz, rq, sigma)
            alpha_c_np = (r_s / (z0 * width_m)) * k_sr
            loss_cond_db = float(8.685889638 * alpha_c_np * length_m)

        min_total_loss_db = loss_diel_db + loss_cond_db
        margin = max_loss_db - min_total_loss_db
        passed = margin >= 0.0
        tier = (
            VerdictTier.MODEL_BENCHMARK
            if config.get("trace_width") is not None
            else VerdictTier.CONDITIONAL_BOUND
        )
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=tier,
            status=CheckStatus.PASS if passed else CheckStatus.FAIL,
            measured=min_total_loss_db,
            limit=max_loss_db,
            margin=margin,
            units="dB",
            worst_freq_hz=freq_hz,
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"Minimum causal trace loss = {min_total_loss_db:.3f} dB "
                f"(diel={loss_diel_db:.3f} dB, cond={loss_cond_db:.3f} dB, "
                f"K_SR={k_sr:.2f}) vs budget {max_loss_db:.3f} dB."
            ),
            remediation_hint=(
                None
                if passed
                else (
                    "Reduce trace length, choose lower tan_delta laminate, widen trace, "
                    "or use smoother copper foil."
                )
            ),
            details={
                "loss_dielectric_db": loss_diel_db,
                "loss_conductor_db": loss_cond_db,
                "skin_depth_um": delta_s * 1e6,
                "roughness_factor": k_sr,
            },
        )
