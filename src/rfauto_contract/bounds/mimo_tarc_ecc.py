"""Rule B11 (Tier 1/3): Multi-port TARC energy ceiling & lossy S-parameter ECC abstention guard."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractSpec
from rfauto_contract.core.renorm import renormalize_network
from rfauto_contract.core.units import parse_dimensionless
from rfauto_contract.io.contract_loader import resolve_relative_path
from rfauto_contract.io.touchstone import TouchstoneLoadError, load_touchstone


class MimoTarcEccRule:
    """B11: Verify TARC(a) <= sigma_max(S) <= 1 and guard lossy S-parameter ECC claims."""

    rule_id = "bounds.mimo_tarc_ecc"
    provenance = "M. S. Sharawi, Printed MIMO Antenna Engineering; fairbeam Issue #235."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = base_dir
        assumptions: list[str] = []
        if not spec.device.passive:
            return False, assumptions, "device.passive is False."
        assumptions.append("device.passive == True")
        if spec.device.num_ports < 2:
            return False, assumptions, "MIMO TARC/ECC requires num_ports >= 2."
        has_ecc = config.get("check_s_param_ecc") is True
        has_tarc = bool(config.get("sparam"))
        if not has_ecc and not has_tarc:
            return False, assumptions, "Specify 'sparam' for TARC or 'check_s_param_ecc: true'."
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

        # Guard: Refuse pure S-parameter ECC claim when radiation efficiency < 0.90.
        if config.get("check_s_param_ecc") is True:
            raw_eff = config.get("radiation_efficiency")
            if raw_eff is None:
                return CheckResult(
                    rule_id=self.rule_id,
                    category="bound",
                    tier=VerdictTier.MODEL_BENCHMARK,
                    status=CheckStatus.OUT_OF_SCOPE,
                    assumptions_checked=assumptions,
                    provenance=self.provenance,
                    message=(
                        "Abstained: S-parameter ECC requires declared radiation_efficiency >= 0.90 "
                        "or far-field complex radiation patterns."
                    ),
                )
            eff = parse_dimensionless(raw_eff)
            if eff < 0.90:
                return CheckResult(
                    rule_id=self.rule_id,
                    category="bound",
                    tier=VerdictTier.MODEL_BENCHMARK,
                    status=CheckStatus.WARN,
                    measured=eff,
                    limit=0.90,
                    margin=eff - 0.90,
                    units="efficiency",
                    assumptions_checked=[*assumptions, f"radiation_efficiency = {eff:.2f}"],
                    provenance=self.provenance,
                    message=(
                        f"S-parameter ECC rejected for lossy MIMO antenna (eta={eff:.2f} < 0.90): "
                        "high ohmic loss masks mutual coupling and yields fake low ECC."
                    ),
                    remediation_hint=(
                        "Compute ECC from 3D far-field complex radiation patterns "
                        "instead of S-parameters."
                    ),
                    details={"reason_code": "LOSSY_ECC_SPARAM_INVALID"},
                )

        raw_sp = config.get("sparam")
        if raw_sp:
            sp_path = resolve_relative_path(raw_sp, base_dir)
            try:
                net = renormalize_network(load_touchstone(sp_path), z_ref=50.0)
            except TouchstoneLoadError as exc:
                return CheckResult(
                    rule_id=self.rule_id,
                    category="bound",
                    tier=VerdictTier.HARD_VIOLATION,
                    status=CheckStatus.OUT_OF_SCOPE,
                    assumptions_checked=assumptions,
                    provenance=self.provenance,
                    message=f"Abstained: failed to load sparam ({exc}).",
                )
            sv = np.linalg.svd(net.s, compute_uv=False)
            sigma_max = np.max(sv, axis=1)
            worst_idx = int(np.argmax(sigma_max))
            worst_tarc = float(sigma_max[worst_idx])
            worst_freq = float(net.freq_hz[worst_idx])
            tol = float(config.get("tarc_tol", 1e-3))
            margin = (1.0 + tol) - worst_tarc
            passed = margin >= 0.0
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.PASS if passed else CheckStatus.FAIL,
                measured=worst_tarc,
                limit=1.0 + tol,
                margin=margin,
                units="TARC_max",
                worst_freq_hz=worst_freq,
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=(
                    f"Worst-case passive MIMO TARC ceiling sigma_max(S) = {worst_tarc:.5f} "
                    f"at {worst_freq/1e9:.4g} GHz (limit <= {1.0 + tol:.5f})."
                ),
            )

        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.MODEL_BENCHMARK,
            status=CheckStatus.PASS,
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message="MIMO ECC radiation efficiency guard satisfied (eta >= 0.90).",
        )
