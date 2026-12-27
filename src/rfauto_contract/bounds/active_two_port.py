"""Rule B5: Active small-signal 2-port exact invariants (K, mu, MAG, MSG, Mason U)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractSpec
from rfauto_contract.core.units import parse_band_hz, parse_bool, parse_db
from rfauto_contract.io.contract_loader import resolve_relative_path
from rfauto_contract.io.touchstone import TouchstoneLoadError, load_touchstone


def compute_two_port_invariants(
    s: npt.NDArray[np.complex128],
) -> dict[str, npt.NDArray[np.float64]]:
    """Compute exact K, mu, MSG, MAG, and Mason unilateral gain U for shape (F, 2, 2)."""
    if s.ndim != 3 or s.shape[1:] != (2, 2):
        raise ValueError(f"Expected 2-port S-parameter array (F, 2, 2), got {s.shape}")

    s11 = s[:, 0, 0]
    s12 = s[:, 0, 1]
    s21 = s[:, 1, 0]
    s22 = s[:, 1, 1]

    delta = s11 * s22 - s12 * s21
    prod_mag = np.abs(s12 * s21)
    safe_prod = np.where(prod_mag > 0.0, prod_mag, np.nan)

    stability_num = 1.0 - np.abs(s11) ** 2 - np.abs(s22) ** 2 + np.abs(delta) ** 2
    k_factor = stability_num / (2.0 * safe_prod)

    mu_denom = np.abs(s22 - delta * np.conj(s11)) + prod_mag
    mu_factor = (1.0 - np.abs(s11) ** 2) / np.where(mu_denom > 0.0, mu_denom, np.nan)

    safe_s12 = np.where(np.abs(s12) > 0.0, np.abs(s12), np.nan)
    msg_lin = np.abs(s21) / safe_s12

    # Edwards-Sinsky mu > 1 is the unique necessary & sufficient unconditional stability criterion.
    uncond_stable = np.isfinite(mu_factor) & (mu_factor > 1.0)
    # Cancellation-free K - sqrt(K^2 - 1) = 1 / (K + sqrt(K^2 - 1)), and exact unilateral MAG.
    is_unilateral = np.abs(s12) == 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        k_inv = np.where(
            uncond_stable & (k_factor >= 1.0),
            1.0 / (k_factor + np.sqrt(np.maximum(k_factor**2 - 1.0, 0.0))),
            np.nan,
        )
        unilat_mag_lin = np.where(
            (np.abs(s11) < 1.0) & (np.abs(s22) < 1.0),
            (np.abs(s21) ** 2)
            / np.maximum((1.0 - np.abs(s11) ** 2) * (1.0 - np.abs(s22) ** 2), 1e-30),
            np.nan,
        )
        mag_lin = np.where(
            is_unilateral,
            unilat_mag_lin,
            np.where(uncond_stable, msg_lin * k_inv, np.nan),
        )
    max_gain_no_neut_lin = np.where(uncond_stable | is_unilateral, mag_lin, msg_lin)

    # Singularity-free exact Mason's unilateral gain (analytic at S12 == 0, no 0/0 NaN):
    #   U = |S21 - S12|^2 / ((1 - |S11|^2 - |S22|^2 + |Delta|^2) - 2 Re(S21 * conj(S12)))
    u_num = np.abs(s21 - s12) ** 2
    u_den = stability_num - 2.0 * np.real(s21 * np.conj(s12))
    with np.errstate(divide="ignore", invalid="ignore"):
        mason_u_lin = np.where(u_den > 0.0, u_num / u_den, np.inf)

    def _to_db(arr: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        out = np.full(arr.shape, np.nan, dtype=np.float64)
        pos = np.isfinite(arr) & (arr > 0.0)
        out[pos] = 10.0 * np.log10(arr[pos])
        out[np.isposinf(arr)] = np.inf
        return out

    return {
        "k": np.asarray(k_factor.real, dtype=np.float64),
        "mu": np.asarray(mu_factor.real, dtype=np.float64),
        "delta_mag": np.asarray(np.abs(delta), dtype=np.float64),
        "msg_db": _to_db(np.asarray(msg_lin.real, dtype=np.float64)),
        "mag_db": _to_db(np.asarray(mag_lin.real, dtype=np.float64)),
        "max_gain_no_neut_db": _to_db(
            np.asarray(max_gain_no_neut_lin.real, dtype=np.float64)
        ),
        "mason_u_lin": np.asarray(mason_u_lin.real, dtype=np.float64),
        "mason_u_db": _to_db(np.asarray(mason_u_lin.real, dtype=np.float64)),
    }


class ActiveTwoPortRule:
    """B5: Exact small-signal 2-port stability & gain ceilings (MAG/MSG and Mason U)."""

    rule_id = "bounds.active_two_port"
    provenance = (
        "S. J. Mason, 1954; J. M. Rollett, 1962; "
        "M. L. Edwards & J. H. Sinsky, IEEE TMTT, 1992; "
        "G. Gonzalez, Microwave Transistor Amplifiers, 2nd Ed."
    )

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        assumptions: list[str] = []

        if not spec.device.linear_small_signal:
            return (
                False,
                assumptions,
                "device.linear_small_signal is False (large-signal PA compression excluded).",
            )
        assumptions.append("device.linear_small_signal == True")

        if spec.device.num_ports != 2:
            return False, assumptions, f"num_ports={spec.device.num_ports} != 2."
        assumptions.append("device.num_ports == 2")

        if config.get("single_stage_device") is not True:
            return (
                False,
                assumptions,
                "single_stage_device must be explicitly True "
                "(multi-stage cascades exceed single-device MAG/Mason U).",
            )
        assumptions.append("single_stage_device == True")

        raw_sparam = config.get("transistor_sparam")
        if not raw_sparam:
            return False, assumptions, "Missing 'transistor_sparam' path."
        sparam_path = resolve_relative_path(raw_sparam, base_dir)
        if not sparam_path.exists():
            return (
                False,
                assumptions,
                f"transistor_sparam file not found: {sparam_path}",
            )
        assumptions.append(f"transistor_sparam = {sparam_path.name}")

        if config.get("target_gain_db") is None:
            return False, assumptions, "Missing 'target_gain_db'."

        ext_neut = parse_bool(config.get("external_neutralization", False), default=False)
        assumptions.append(f"external_neutralization == {ext_neut}")

        return True, assumptions, ""

    def evaluate(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> CheckResult:
        ok, assumptions, reason = self.check_preconditions(spec, config, base_dir)
        if not ok:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.OUT_OF_SCOPE,
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=f"Abstained: {reason}",
            )

        sparam_path = resolve_relative_path(config["transistor_sparam"], base_dir)
        try:
            net = load_touchstone(sparam_path)
        except TouchstoneLoadError as exc:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.OUT_OF_SCOPE,
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=f"Abstained: failed to load transistor_sparam ({exc}).",
            )

        if net.n_ports != 2 or not net.is_finite:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.OUT_OF_SCOPE,
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message="Abstained: transistor_sparam must be a finite 2-port network.",
            )

        freq = net.freq_hz
        if config.get("target_band") is not None:
            band_raw = config["target_band"]
            f_low, f_high = parse_band_hz((band_raw[0], band_raw[1]))
            mask = (freq >= f_low) & (freq <= f_high)
            if not np.any(mask):
                return CheckResult(
                    rule_id=self.rule_id,
                    category="bound",
                    tier=VerdictTier.HARD_VIOLATION,
                    status=CheckStatus.OUT_OF_SCOPE,
                    assumptions_checked=assumptions,
                    provenance=self.provenance,
                    message=(
                        f"Abstained: transistor_sparam has no samples in "
                        f"[{f_low/1e9:.3g}, {f_high/1e9:.3g}] GHz."
                    ),
                )
        else:
            mask = np.ones(freq.shape, dtype=bool)

        inv = compute_two_port_invariants(net.s[mask])
        sub_freq = freq[mask]
        target_gain_db = parse_db(config["target_gain_db"])
        ext_neut = parse_bool(config.get("external_neutralization", False), default=False)

        ceiling_key = "mason_u_db" if ext_neut else "max_gain_no_neut_db"
        ceiling_name = "Mason U" if ext_neut else "MAG/MSG"
        ceiling_db = inv[ceiling_key]

        finite_mask = np.isfinite(ceiling_db)
        if not np.any(finite_mask):
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.OUT_OF_SCOPE,
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=f"Abstained: {ceiling_name} is non-finite across the target band.",
            )

        margins = ceiling_db[finite_mask] - target_gain_db
        sub_freq_finite = sub_freq[finite_mask]
        worst_idx = int(np.argmin(margins))
        worst_margin = float(margins[worst_idx])
        worst_limit = float(ceiling_db[finite_mask][worst_idx])
        worst_freq = float(sub_freq_finite[worst_idx])
        passed = worst_margin >= 0.0 and math.isfinite(worst_margin)

        min_mu = float(np.nanmin(inv["mu"]))
        min_k = float(np.nanmin(inv["k"]))

        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.PASS if passed else CheckStatus.FAIL,
            measured=target_gain_db,
            limit=worst_limit,
            margin=worst_margin,
            units="dB",
            worst_freq_hz=worst_freq,
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"Single-stage target gain {target_gain_db:.2f} dB vs {ceiling_name} ceiling "
                f"{worst_limit:.2f} dB at {worst_freq/1e9:.3f} GHz "
                f"(min K={min_k:.3f}, min mu={min_mu:.3f})."
            ),
            remediation_hint=(
                None
                if passed
                else (
                    f"Target gain exceeds single-stage {ceiling_name} by {-worst_margin:.2f} dB "
                    f"at {worst_freq/1e9:.3f} GHz. Cascade another stage, choose a higher-fmax "
                    "device/bias point, or relax the gain specification."
                )
            ),
            details={
                "ceiling_metric": ceiling_name,
                "min_k": min_k,
                "min_mu": min_mu,
                "unconditionally_stable_in_band": bool(min_mu > 1.0),
            },
        )
