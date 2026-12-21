"""Rule B14: 2-port stability circles (C_S, R_S, C_L, R_L), mu & mu' oscillation audit."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractSpec
from rfauto_contract.core.units import parse_frequency_hz
from rfauto_contract.io.contract_loader import resolve_relative_path
from rfauto_contract.io.touchstone import TouchstoneLoadError, load_touchstone


def compute_stability_circles(
    s: npt.NDArray[np.complex128],
) -> dict[str, npt.NDArray[np.float64] | npt.NDArray[np.complex128]]:
    """Compute source/load stability circles plus Edwards-Sinsky mu and mu' arrays."""
    s11 = s[:, 0, 0]
    s12 = s[:, 0, 1]
    s21 = s[:, 1, 0]
    s22 = s[:, 1, 1]
    delta = s11 * s22 - s12 * s21
    prod_mag = np.abs(s12 * s21)
    delta_sq = np.abs(delta) ** 2

    den_s = np.abs(s11) ** 2 - delta_sq
    den_l = np.abs(s22) ** 2 - delta_sq
    c_s = np.conj(s11 - delta * np.conj(s22)) / np.where(np.abs(den_s) > 1e-12, den_s, np.nan)
    r_s = prod_mag / np.where(np.abs(den_s) > 1e-12, np.abs(den_s), np.nan)
    c_l = np.conj(s22 - delta * np.conj(s11)) / np.where(np.abs(den_l) > 1e-12, den_l, np.nan)
    r_l = prod_mag / np.where(np.abs(den_l) > 1e-12, np.abs(den_l), np.nan)

    mu_den = np.abs(s22 - delta * np.conj(s11)) + prod_mag
    mu_p_den = np.abs(s11 - delta * np.conj(s22)) + prod_mag
    mu = (1.0 - np.abs(s11) ** 2) / np.maximum(mu_den, 1e-15)
    mu_prime = (1.0 - np.abs(s22) ** 2) / np.maximum(mu_p_den, 1e-15)

    return {
        "c_s": np.asarray(c_s, dtype=np.complex128),
        "r_s": np.asarray(r_s, dtype=np.float64),
        "c_l": np.asarray(c_l, dtype=np.complex128),
        "r_l": np.asarray(r_l, dtype=np.float64),
        "mu": np.asarray(mu, dtype=np.float64),
        "mu_prime": np.asarray(mu_prime, dtype=np.float64),
    }


class StabilityCirclesRule:
    """B14: Evaluate Edwards-Sinsky mu/mu' unconditional stability and 50-Ohm risk."""

    rule_id = "bounds.stability_circles"
    provenance = "M. L. Edwards & J. H. Sinsky, IEEE TMTT, 1992; G. Gonzalez, Ch. 3."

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
        if config.get("load_sparam") is None:
            return False, assumptions, "Missing required 'load_sparam' (.s2p file)."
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
        if net.n_ports != 2:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.CONDITIONAL_BOUND,
                status=CheckStatus.OUT_OF_SCOPE,
                provenance=self.provenance,
                message=f"Abstained: expected 2-port .s2p, got {net.n_ports} ports.",
            )

        freqs = net.freq_hz
        s_mat = net.s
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
                    provenance=self.provenance,
                    message="Abstained: no frequency samples in requested band.",
                )
            freqs = freqs[mask]
            s_mat = s_mat[mask]

        stab = compute_stability_circles(s_mat)
        mu_arr = np.asarray(stab["mu"], dtype=np.float64)
        mu_p_arr = np.asarray(stab["mu_prime"], dtype=np.float64)
        worst_idx = int(np.argmin(np.minimum(mu_arr, mu_p_arr)))
        min_mu = float(mu_arr[worst_idx])
        min_mu_p = float(mu_p_arr[worst_idx])
        min_both = min(min_mu, min_mu_p)
        worst_f = float(freqs[worst_idx])
        n_unstable = int(np.sum((mu_arr <= 1.0) | (mu_p_arr <= 1.0)))

        # Check if 50-Ohm termination sits inside unstable region (|S11|>1 or |S22|>1).
        origin_unstable = bool(
            np.any(np.abs(s_mat[:, 0, 0]) >= 1.0) or np.any(np.abs(s_mat[:, 1, 1]) >= 1.0)
        )
        require_uncond = bool(config.get("require_unconditional", False))
        tier = VerdictTier.HARD_VIOLATION if require_uncond else VerdictTier.CONDITIONAL_BOUND
        if n_unstable == 0 and not origin_unstable:
            status = CheckStatus.PASS
            msg = (
                f"Unconditionally stable across {freqs.size} pts: "
                f"min(mu)={min_mu:.3f}, min(mu')={min_mu_p:.3f} (> 1.0)."
            )
            hint = None
        else:
            status = CheckStatus.FAIL if require_uncond else CheckStatus.WARN
            msg = (
                f"Conditionally stable ({n_unstable}/{freqs.size} pts have mu or mu' <= 1.0; "
                f"worst={min_both:.3f} at {worst_f/1e9:.4g} GHz, "
                f"50-Ohm origin unstable={origin_unstable})."
            )
            hint = (
                "Add resistive stabilization (series gate/base or shunt drain/collector resistor) "
                "or verify source/load impedances stay outside the unstable circles."
            )
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=tier,
            status=status,
            measured=min_both,
            limit=1.0,
            margin=min_both - 1.0 if math.isfinite(min_both) else None,
            units="mu",
            worst_freq_hz=worst_f,
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=msg,
            remediation_hint=hint,
            details={
                "min_mu": min_mu,
                "min_mu_prime": min_mu_p,
                "unstable_points": n_unstable,
                "origin_50ohm_unstable": origin_unstable,
            },
        )
