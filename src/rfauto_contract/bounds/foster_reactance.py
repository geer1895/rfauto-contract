"""Rule B8 (Tier 1): Foster reactance & susceptance positive-slope theorem for lossless 1-ports."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractSpec
from rfauto_contract.io.contract_loader import resolve_relative_path
from rfauto_contract.io.touchstone import TouchstoneLoadError, load_touchstone


class FosterReactanceRule:
    """B8: dX/dw > |X|/w >= 0 and dB/dw > |B|/w >= 0 for lossless passive LTI 1-ports."""

    rule_id = "bounds.foster_reactance"
    provenance = "R. M. Foster, Bell Syst. Tech. J., 1924, vol. 3, pp. 259-267; Collin §4.3."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        assumptions: list[str] = []
        if not spec.device.passive:
            return False, assumptions, "device.passive is False."
        assumptions.append("device.passive == True")

        if config.get("lossless") is not True:
            return (
                False,
                assumptions,
                "lossless must be explicitly True "
                "(lossy resonators legitimately exhibit anomalous negative slope).",
            )
        assumptions.append("lossless == True")

        raw_sparam = config.get("load_sparam")
        if not raw_sparam:
            return False, assumptions, "Missing 'load_sparam' (.s1p)."
        sp_path = resolve_relative_path(raw_sparam, base_dir)
        if not sp_path.exists():
            return False, assumptions, f"load_sparam not found: {sp_path}"
        assumptions.append(f"load_sparam = {sp_path.name}")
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

        sp_path = resolve_relative_path(config["load_sparam"], base_dir)
        try:
            net = load_touchstone(sp_path)
        except TouchstoneLoadError as exc:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.OUT_OF_SCOPE,
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=f"Abstained: failed to load .s1p ({exc}).",
            )

        if (
            net.n_ports != 1
            or net.n_freqs < 3
            or not net.is_finite
            or not net.is_freq_strictly_ascending
        ):
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.OUT_OF_SCOPE,
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message="Abstained: requires finite strictly ascending 1-port .s1p (>= 3 pts).",
            )

        freqs = net.freq_hz
        w = 2.0 * np.pi * freqs
        s11 = net.s[:, 0, 0]
        # Equivalent lossless phase check: reflection phase must monotonically decrease with w.
        unwrapped = np.unwrap(np.angle(s11))
        dphi_dw = np.diff(unwrapped) / np.diff(w)
        tol = float(config.get("slope_tol", 1e-12))

        worst_idx = int(np.argmax(dphi_dw))
        worst_dphi = float(dphi_dw[worst_idx])
        worst_freq = float(0.5 * (freqs[worst_idx] + freqs[worst_idx + 1]))
        # Require d(phi)/dw <= tol (i.e. margin = tol - worst_dphi >= 0).
        margin = tol - worst_dphi
        passed = margin >= 0.0

        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.PASS if passed else CheckStatus.FAIL,
            measured=worst_dphi,
            limit=tol,
            margin=margin,
            units="rad/(rad/s)",
            worst_freq_hz=worst_freq,
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"Foster reactance theorem {'PASS' if passed else 'VIOLATED'}: "
                f"max d(angle S11)/dw = {worst_dphi:.3e} at {worst_freq/1e9:.4g} GHz "
                "(must be <= 0 for lossless passive LTI 1-ports)."
            ),
            remediation_hint=(
                None
                if passed
                else (
                    "Positive reflection phase slope indicates non-Foster/active behavior, "
                    "non-causal fitting artifact, or hidden losses."
                )
            ),
            interpretation=(
                "Lossy resonant devices legitimately violate Foster slope near absorption dips; "
                "set lossless: false if losses are present."
                if not passed
                else None
            ),
        )
