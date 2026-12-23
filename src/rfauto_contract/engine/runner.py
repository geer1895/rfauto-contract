"""ContractRunner orchestrating Bounds -> Forensics -> Specs -> Corners -> Arbitration."""

from __future__ import annotations

import math
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from rfauto_contract.bounds.registry import BoundRegistry, create_default_bound_registry
from rfauto_contract.checks.arbitration import arbitrate_solvers
from rfauto_contract.checks.forensics import ForensicsCheck
from rfauto_contract.checks.mask_assertions import evaluate_spec_rule
from rfauto_contract.checks.registry import CheckRegistry, create_default_check_registry
from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import (
    CheckResult,
    ContractReport,
    ContractSpec,
    NetworkData,
)
from rfauto_contract.io.contract_loader import (
    LoadedContract,
    compute_contract_sha256,
    load_contract,
    resolve_glob_paths,
)
from rfauto_contract.io.touchstone import TouchstoneLoadError, load_touchstone


def _summarize_report(
    spec: ContractSpec,
    results: list[CheckResult],
    *,
    contract_sha256: str | None = None,
) -> ContractReport:
    from rfauto_contract.benchmark.scoring import compute_rlvr_reward

    has_hard = any(
        r.tier == VerdictTier.HARD_VIOLATION and r.status == CheckStatus.FAIL
        for r in results
    )
    has_fail = any(r.status in (CheckStatus.FAIL, CheckStatus.ERROR) for r in results)
    has_warn = any(r.status == CheckStatus.WARN for r in results)

    if has_hard:
        overall = CheckStatus.FAIL
        exit_code = 2
    elif has_fail:
        overall = CheckStatus.FAIL
        exit_code = 1
    elif has_warn:
        overall = CheckStatus.WARN
        exit_code = 0
    else:
        overall = CheckStatus.PASS
        exit_code = 0

    spec_margins = [r.margin for r in results if r.category == "spec" and r.margin is not None]
    worst_spec_margin = min(spec_margins) if spec_margins else None

    corner_res = [
        r for r in results if r.rule_id == "checks.corners.yield" and r.measured is not None
    ]
    corner_yield = corner_res[0].measured if corner_res else None

    forensics_clean = all(
        r.status != CheckStatus.FAIL
        for r in results
        if r.category == "forensics"
    )

    draft = ContractReport(
        schema_version=spec.schema_version,
        contract_name=spec.name,
        contract_sha256=contract_sha256,
        task_id=spec.benchmark.task_id if spec.benchmark is not None else None,
        overall_status=overall,
        exit_code=exit_code,
        has_hard_violation=has_hard,
        worst_spec_margin=worst_spec_margin,
        corner_yield=corner_yield,
        forensics_clean=forensics_clean,
        results=results,
    )
    reward = compute_rlvr_reward(draft)
    return draft.model_copy(update={"rlvr_reward": reward})


def diff_networks(
    base: NetworkData,
    candidate: NetworkData,
    spec: ContractSpec | None = None,
) -> dict[str, Any]:
    """Produce a structured semantic diff between two S-parameter networks."""
    arb = arbitrate_solvers(base, candidate)
    spec_deltas: list[dict[str, Any]] = []
    if spec is not None:
        for rule in spec.specs:
            r_base = evaluate_spec_rule(base, rule)
            r_cand = evaluate_spec_rule(candidate, rule)
            delta = (
                (r_cand.margin - r_base.margin)
                if (r_base.margin is not None and r_cand.margin is not None)
                else None
            )
            spec_deltas.append(
                {
                    "rule_id": rule.id,
                    "base_status": r_base.status.value,
                    "candidate_status": r_cand.status.value,
                    "base_margin": r_base.margin,
                    "candidate_margin": r_cand.margin,
                    "margin_delta": delta,
                    "units": r_cand.units or r_base.units,
                    "regressed": bool(delta is not None and delta < -1e-9),
                    "improved": bool(delta is not None and delta > 1e-9),
                }
            )

    f_lo = max(float(base.freq_hz[0]), float(candidate.freq_hz[0]))
    f_hi = min(float(base.freq_hz[-1]), float(candidate.freq_hz[-1]))
    mean_mag_diff_db = None
    if f_lo < f_hi and base.n_ports == candidate.n_ports and base.is_finite and candidate.is_finite:
        common = base.freq_hz[(base.freq_hz >= f_lo) & (base.freq_hz <= f_hi)]
        if common.size >= 2:
            mask_b = (base.freq_hz >= f_lo) & (base.freq_hz <= f_hi)
            m1 = 20.0 * np.log10(np.maximum(np.abs(base.s[mask_b]), 1e-15))
            c_idx = np.searchsorted(candidate.freq_hz, common)
            c_idx = np.clip(c_idx, 0, candidate.n_freqs - 1)
            m2 = 20.0 * np.log10(np.maximum(np.abs(candidate.s[c_idx]), 1e-15))
            mean_mag_diff_db = float(np.mean(np.abs(m1 - m2)))

    return {
        "base": str(base.source_path) if base.source_path else base.name,
        "candidate": str(candidate.source_path) if candidate.source_path else candidate.name,
        "overlap_max_mag_diff_db": arb.details.get("max_mag_diff_db"),
        "overlap_mean_mag_diff_db": mean_mag_diff_db,
        "overlap_complex_rel_err": arb.details.get("max_complex_rel_err"),
        "center_freq_shift_hz": arb.details.get("center_freq_shift_hz"),
        "diagnostic_code": arb.details.get("diagnostic_code"),
        "port_delays_ps": arb.details.get("port_delays_ps"),
        "suggested_deembed_delay_ps": arb.details.get("suggested_deembed_delay_ps"),
        "deembed_guidance": arb.details.get("deembed_guidance", ""),
        "z0_mismatch": arb.details.get("z0_mismatch", False),
        "spec_deltas": spec_deltas,
        "any_regression": any(bool(d["regressed"]) for d in spec_deltas),
    }


def _find_non_finite_value(obj: Any, path: str = "") -> str | None:
    """Recursively locate any NaN/Inf float or non-finite numeric string in a JSON-like payload."""
    if isinstance(obj, float):
        if not math.isfinite(obj):
            return f"{path or 'value'}={obj!r}"
        return None
    if isinstance(obj, str):
        tok = obj.strip().lower()
        if tok in (
            "nan",
            "+nan",
            "-nan",
            "inf",
            "+inf",
            "-inf",
            "infinity",
            "+infinity",
            "-infinity",
        ):
            return f"{path or 'value'}={obj!r}"
        return None
    if isinstance(obj, dict):
        for k, v in obj.items():
            sub = f"{path}.{k}" if path else str(k)
            hit = _find_non_finite_value(v, sub)
            if hit is not None:
                return hit
        return None
    if isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            sub = f"{path}[{idx}]"
            hit = _find_non_finite_value(item, sub)
            if hit is not None:
                return hit
        return None
    return None


def _parse_optional_sv(payload: dict[str, Any], key: str) -> tuple[float | None, str | None]:
    """Parse an optional singular-value field strictly (no bool/non-numeric/non-finite)."""
    raw = payload.get(key)
    if raw is None:
        return None, None
    if isinstance(raw, bool):
        return None, f"{key} must be numeric, got bool {raw!r}"
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None, f"{key} is non-numeric: {raw!r}"
    if not math.isfinite(val):
        return None, f"{key} is non-finite: {raw!r}"
    return val, None


class ContractRunner:
    """Deterministic orchestrator consuming ContractSpec + static artifacts (zero solver/LLM)."""

    def __init__(
        self,
        *,
        bound_registry: BoundRegistry | None = None,
        check_registry: CheckRegistry | None = None,
    ) -> None:
        self.bound_registry = bound_registry or create_default_bound_registry()
        self.check_registry = check_registry or create_default_check_registry()

    def run_in_memory(
        self,
        spec: ContractSpec,
        *,
        base_dir: Path | None = None,
        nominal: NetworkData | None = None,
        secondary: NetworkData | None = None,
        corners: list[NetworkData] | None = None,
        bounds_only: bool = False,
        contract_sha256: str | None = None,
        measured_mask: np.ndarray | None = None,
    ) -> ContractReport:
        """Run contract verification on already-loaded NetworkData objects."""
        anchor = (base_dir if base_dir is not None else Path.cwd()).resolve()
        results: list[CheckResult] = self.bound_registry.evaluate_all(spec, anchor)
        if not bounds_only:
            for check in self.check_registry.list_rules():
                if isinstance(check, ForensicsCheck):
                    results.extend(
                        check.evaluate(
                            spec,
                            nominal,
                            secondary=secondary,
                            corners=corners,
                            measured_mask=measured_mask,
                        )
                    )
                else:
                    results.extend(
                        check.evaluate(spec, nominal, secondary=secondary, corners=corners)
                    )
        report = _summarize_report(spec, results, contract_sha256=contract_sha256)
        if spec.uncertainty is not None and not bounds_only:
            from rfauto_contract.checks.uncertainty import UncertaintyBudget, evaluate_guard_band

            try:
                u_budget = UncertaintyBudget.model_validate(spec.uncertainty)
            except Exception as exc:
                results.append(
                    CheckResult(
                        rule_id="checks.uncertainty.budget",
                        category="uncertainty",
                        tier=VerdictTier.SPEC_ASSERTION,
                        status=CheckStatus.ERROR,
                        message=f"Invalid uncertainty budget: {exc}",
                    )
                )
                report = _summarize_report(spec, results, contract_sha256=contract_sha256)
            else:
                spec_res = [r for r in results if r.category == "spec" and r.measured is not None]
                if spec_res:
                    worst_r = min(
                        spec_res, key=lambda r: r.margin if r.margin is not None else float("inf")
                    )
                    rule_op = next(
                        (sr.op.value for sr in spec.specs if sr.id == worst_r.rule_id), "<="
                    )
                    results.append(
                        evaluate_guard_band(
                            float(worst_r.measured or 0.0),
                            float(worst_r.limit or 0.0),
                            op=rule_op,
                            uncertainty=u_budget,
                            rule_id=f"checks.uncertainty.guard_band.{worst_r.rule_id}",
                            units=worst_r.units,
                        )
                    )
                    report = _summarize_report(spec, results, contract_sha256=contract_sha256)
        if spec.si_pi is not None and not bounds_only and nominal is not None:
            from rfauto_contract.checks.si_pi_channel import (
                SiPiChannelSpec,
                evaluate_si_pi_channel,
            )

            try:
                si_spec = SiPiChannelSpec.model_validate(spec.si_pi)
            except Exception as exc:
                results.append(
                    CheckResult(
                        rule_id="checks.si_pi.channel",
                        category="si_pi",
                        tier=VerdictTier.SPEC_ASSERTION,
                        status=CheckStatus.ERROR,
                        message=f"Invalid si_pi channel spec: {exc}",
                    )
                )
            else:
                results.append(evaluate_si_pi_channel(nominal, si_spec))
            report = _summarize_report(spec, results, contract_sha256=contract_sha256)
        if spec.pdn is not None and not bounds_only and nominal is not None:
            from rfauto_contract.checks.pdn_signoff import (
                PdnSignoffSpec,
                evaluate_pdn_signoff,
            )

            try:
                pdn_spec = PdnSignoffSpec.model_validate(spec.pdn)
            except Exception as exc:
                results.append(
                    CheckResult(
                        rule_id="checks.pdn.signoff",
                        category="pdn",
                        tier=VerdictTier.SPEC_ASSERTION,
                        status=CheckStatus.ERROR,
                        message=f"Invalid pdn signoff spec: {exc}",
                    )
                )
            else:
                results.append(evaluate_pdn_signoff(nominal, pdn_spec))
            report = _summarize_report(spec, results, contract_sha256=contract_sha256)
        from rfauto_contract.services.root_cause import summarize_root_causes

        report.metadata["root_causes"] = summarize_root_causes(report)
        return report

    def run_loaded(
        self,
        loaded: LoadedContract,
        *,
        bounds_only: bool = False,
        artifact_overrides: Mapping[str, str | Path | list[str | Path]] | None = None,
    ) -> ContractReport:
        """Load referenced artifacts relative to loaded.base_dir and execute all checks."""
        sha = (
            compute_contract_sha256(loaded.source_path)
            if loaded.source_path.exists() and loaded.source_path.is_file()
            else None
        )
        if bounds_only:
            return self.run_in_memory(
                loaded.spec,
                base_dir=loaded.base_dir,
                bounds_only=True,
                contract_sha256=sha,
            )

        overrides = artifact_overrides or {}

        def _load_opt(
            key: str, default_path: Path | None
        ) -> tuple[NetworkData | None, CheckResult | None]:
            raw = overrides.get(key)
            target: Path | None
            if raw is not None and not isinstance(raw, list):
                target = Path(raw).resolve()
            else:
                target = default_path
            if target is None:
                return None, None
            try:
                return load_touchstone(target), None
            except TouchstoneLoadError as exc:
                return None, CheckResult(
                    rule_id=f"io.artifact.{key}",
                    category="io",
                    tier=VerdictTier.HARD_VIOLATION,
                    status=CheckStatus.ERROR,
                    message=str(exc),
                )

        load_errors: list[CheckResult] = []
        nominal, err_nom = _load_opt("nominal", loaded.resolve_nominal_path())
        if err_nom is not None:
            load_errors.append(err_nom)

        secondary, err_sec = _load_opt("secondary_solver", loaded.resolve_secondary_path())
        if err_sec is not None:
            load_errors.append(err_sec)

        corner_nets: list[NetworkData] = []
        raw_corners = overrides.get("corners")
        if isinstance(raw_corners, list):
            corner_paths = resolve_glob_paths([str(p) for p in raw_corners], loaded.base_dir)
        else:
            corner_paths = loaded.resolve_corner_paths()

        for c_path in corner_paths:
            try:
                corner_nets.append(load_touchstone(c_path))
            except TouchstoneLoadError as exc:
                load_errors.append(
                    CheckResult(
                        rule_id=f"io.artifact.corner.{c_path.name}",
                        category="io",
                        tier=VerdictTier.SPEC_ASSERTION,
                        status=CheckStatus.ERROR,
                        message=str(exc),
                    )
                )

        report = self.run_in_memory(
            loaded.spec,
            base_dir=loaded.base_dir,
            nominal=nominal,
            secondary=secondary,
            corners=corner_nets or None,
            bounds_only=False,
            contract_sha256=sha,
        )
        if load_errors:
            return _summarize_report(
                loaded.spec, [*report.results, *load_errors], contract_sha256=sha
            )
        return report

    def run_file(
        self,
        contract_path: str | Path,
        *,
        bounds_only: bool = False,
        artifact_overrides: Mapping[str, str | Path | list[str | Path]] | None = None,
    ) -> ContractReport:
        """Load a YAML contract file and execute full or bounds-only verification."""
        loaded = load_contract(contract_path)
        return self.run_loaded(
            loaded, bounds_only=bounds_only, artifact_overrides=artifact_overrides
        )

    def run_rfpack(
        self,
        rfpack_path: str | Path,
        *,
        contract: ContractSpec | str | Path | None = None,
        base_dir: Path | None = None,
        artifact_origin: str = "em_simulation",
        measured_mask: np.ndarray | None = None,
        verify_tapeout_cert: bool = True,
    ) -> ContractReport:
        """Verify a neutral ``.rfpack.zip`` bundle (SHA-256 + forensics + optional contract)."""
        from rfauto_contract.io.rfpack import load_rfpack
        from rfauto_contract.services.diagnosis import diagnose_network

        src = Path(rfpack_path).resolve()
        loaded = load_rfpack(src)
        payloads: dict[str, Any] = loaded["payloads"]
        suffix = Path(loaded["touchstone_name"]).suffix or ".s2p"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
            tf.write(loaded["touchstone_bytes"])
            tmp_ts = Path(tf.name)
        try:
            nominal = load_touchstone(tmp_ts)
        finally:
            tmp_ts.unlink(missing_ok=True)

        if contract is None:
            report = diagnose_network(
                nominal,
                origin=artifact_origin,
                name=loaded["touchstone_name"],
                measured_mask=measured_mask,
            )
        elif isinstance(contract, ContractSpec):
            report = self.run_in_memory(
                contract,
                base_dir=base_dir or src.parent,
                nominal=nominal,
                measured_mask=measured_mask,
            )
        else:
            loaded_contract = load_contract(contract)
            sha = (
                compute_contract_sha256(loaded_contract.source_path)
                if loaded_contract.source_path.is_file()
                else None
            )
            report = self.run_in_memory(
                loaded_contract.spec,
                base_dir=base_dir or loaded_contract.base_dir,
                nominal=nominal,
                contract_sha256=sha,
                measured_mask=measured_mask,
            )

        report.metadata["rfpack_verified"] = True
        report.metadata["rfpack_path"] = str(src)
        report.metadata["touchstone_name"] = loaded["touchstone_name"]
        report.metadata["touchstone_sha256"] = loaded["touchstone_sha256"]
        report.metadata["rfpack_payload_keys"] = sorted(payloads.keys())
        if isinstance(payloads.get("accuracy_certificate"), dict):
            report.metadata["accuracy_certificate"] = payloads["accuracy_certificate"]
        kb_raw = payloads.get("kb_provenance")
        if isinstance(kb_raw, dict) and isinstance(kb_raw.get("notes"), list):
            report.metadata["kb_notes"] = kb_raw["notes"]
        extra_keys = {
            k: v
            for k, v in payloads.items()
            if k not in ("contract_report", "accuracy_certificate", "kb_provenance")
        }
        if extra_keys:
            report.metadata["rfpack_payloads"] = extra_keys

        # Validate embedded v2/v3 payloads deterministically (read-only).
        payload_checks: list[CheckResult] = []
        is_passive = True
        if isinstance(contract, ContractSpec):
            is_passive = bool(contract.device.passive)
        elif contract is not None:
            try:
                is_passive = bool(load_contract(contract).spec.device.passive)
            except Exception:
                is_passive = True

        mq = payloads.get("mesh_quality")
        if isinstance(mq, dict):
            n_inv = int(mq.get("n_inverted") or 0)
            n_hang = int(mq.get("n_hanging_nodes") or 0)
            min_q = mq.get("min_quality")
            if n_inv > 0:
                payload_checks.append(
                    CheckResult(
                        rule_id="rfpack.mesh_quality",
                        category="rfpack",
                        tier=VerdictTier.HARD_VIOLATION,
                        status=CheckStatus.FAIL,
                        measured=float(n_inv),
                        limit=0.0,
                        margin=float(-n_inv),
                        units="elements",
                        message=f"HARD_VIOLATION: mesh_quality reports {n_inv} inverted elements.",
                        remediation_hint="Repair mesh inversion before trusting EM S-parameters.",
                        details=mq,
                    )
                )
            elif n_hang > 0 or (min_q is not None and float(min_q) < 1e-4):
                payload_checks.append(
                    CheckResult(
                        rule_id="rfpack.mesh_quality",
                        category="rfpack",
                        tier=VerdictTier.MODEL_BENCHMARK,
                        status=CheckStatus.WARN,
                        measured=float(n_hang),
                        limit=0.0,
                        message=(
                            f"mesh_quality warning: hanging_nodes={n_hang}, min_quality={min_q}."
                        ),
                        details=mq,
                    )
                )
            else:
                payload_checks.append(
                    CheckResult(
                        rule_id="rfpack.mesh_quality",
                        category="rfpack",
                        tier=VerdictTier.SPEC_ASSERTION,
                        status=CheckStatus.PASS,
                        measured=0.0,
                        limit=0.0,
                        message="mesh_quality OK (0 inverted elements).",
                        details=mq,
                    )
                )

        ff = payloads.get("farfield")
        if isinstance(ff, dict):
            eta = ff.get("radiation_efficiency")
            psr = ff.get("poynting_sphere_ratio")
            if is_passive and eta is not None and float(eta) > 1.0 + 1e-3:
                payload_checks.append(
                    CheckResult(
                        rule_id="rfpack.farfield",
                        category="rfpack",
                        tier=VerdictTier.HARD_VIOLATION,
                        status=CheckStatus.FAIL,
                        measured=float(eta),
                        limit=1.0,
                        margin=1.0 - float(eta),
                        units="ratio",
                        message=(
                            f"HARD_VIOLATION: passive farfield radiation_efficiency="
                            f"{float(eta):.4f} > 1.0."
                        ),
                        remediation_hint="Audit radiation boundary and power normalization.",
                        details=ff,
                    )
                )
            elif psr is not None and abs(float(psr) - 1.0) > 0.25:
                payload_checks.append(
                    CheckResult(
                        rule_id="rfpack.farfield",
                        category="rfpack",
                        tier=VerdictTier.MODEL_BENCHMARK,
                        status=CheckStatus.WARN,
                        measured=float(psr),
                        limit=1.0,
                        message=f"farfield poynting_sphere_ratio={float(psr):.3f} deviates from 1.",
                        details=ff,
                    )
                )
            else:
                payload_checks.append(
                    CheckResult(
                        rule_id="rfpack.farfield",
                        category="rfpack",
                        tier=VerdictTier.SPEC_ASSERTION,
                        status=CheckStatus.PASS,
                        measured=float(eta) if eta is not None else None,
                        limit=1.0,
                        message="farfield payload passed physical consistency checks.",
                        details=ff,
                    )
                )

        td = payloads.get("thermal_drift")
        if isinstance(td, dict):
            if td.get("converged") is False:
                payload_checks.append(
                    CheckResult(
                        rule_id="rfpack.thermal_drift",
                        category="rfpack",
                        tier=VerdictTier.SPEC_ASSERTION,
                        status=CheckStatus.FAIL,
                        message="thermal_drift payload reports converged=False.",
                        details=td,
                    )
                )
            else:
                payload_checks.append(
                    CheckResult(
                        rule_id="rfpack.thermal_drift",
                        category="rfpack",
                        tier=VerdictTier.SPEC_ASSERTION,
                        status=CheckStatus.PASS,
                        message="thermal_drift payload converged / recorded.",
                        details=td,
                    )
                )

        cp = payloads.get("calibration_profile")
        if isinstance(cp, dict):
            has_er = "er_nominal" in cp and cp.get("er_nominal") is not None
            has_td = "tan_delta_nominal" in cp and cp.get("tan_delta_nominal") is not None
            has_ver = "profile_version" in cp
            if has_er or has_td or has_ver:
                pver = str(cp.get("profile_version") or "").strip()
                bad_reasons: list[str] = []
                er_val: float | None = None
                td_val: float | None = None
                if has_er:
                    try:
                        er_val = float(cp["er_nominal"])
                        if not math.isfinite(er_val) or er_val <= 0.0:
                            bad_reasons.append(f"invalid er_nominal={cp['er_nominal']!r}")
                    except (TypeError, ValueError):
                        bad_reasons.append(f"non-numeric er_nominal={cp['er_nominal']!r}")
                if has_td:
                    try:
                        td_val = float(cp["tan_delta_nominal"])
                        if not math.isfinite(td_val) or td_val < 0.0:
                            bad_reasons.append(
                                f"invalid tan_delta_nominal={cp['tan_delta_nominal']!r}"
                            )
                    except (TypeError, ValueError):
                        bad_reasons.append(
                            f"non-numeric tan_delta_nominal={cp['tan_delta_nominal']!r}"
                        )
                if (has_er or has_td) and not pver:
                    bad_reasons.append("missing profile_version")
                if bad_reasons:
                    payload_checks.append(
                        CheckResult(
                            rule_id="rfpack.calibration_profile",
                            category="rfpack",
                            tier=VerdictTier.SPEC_ASSERTION,
                            status=CheckStatus.FAIL,
                            message=(
                                "calibration_profile invalid: " + "; ".join(bad_reasons) + "."
                            ),
                            details=cp,
                        )
                    )
                elif has_er and pver:
                    note_td = (
                        f", tan_delta={td_val}"
                        if has_td
                        else ", tan_delta_nominal not provided"
                    )
                    payload_checks.append(
                        CheckResult(
                            rule_id="rfpack.calibration_profile",
                            category="rfpack",
                            tier=VerdictTier.SPEC_ASSERTION,
                            status=CheckStatus.PASS,
                            message=(
                                f"calibration_profile v{pver} validated "
                                f"(er={er_val}{note_td})."
                            ),
                            details=cp,
                        )
                    )
                else:
                    payload_checks.append(
                        CheckResult(
                            rule_id="rfpack.calibration_profile",
                            category="rfpack",
                            tier=VerdictTier.SPEC_ASSERTION,
                            status=CheckStatus.OUT_OF_SCOPE,
                            message=(
                                "calibration_profile recorded partial metadata "
                                "(er_nominal or profile_version not provided)."
                            ),
                            details=cp,
                        )
                    )
            else:
                payload_checks.append(
                    CheckResult(
                        rule_id="rfpack.calibration_profile",
                        category="rfpack",
                        tier=VerdictTier.SPEC_ASSERTION,
                        status=CheckStatus.OUT_OF_SCOPE,
                        message=(
                            "calibration_profile recorded metadata only "
                            "(no physical calibration parameters provided)."
                        ),
                        details=cp,
                    )
                )

        si_blk = payloads.get("si_pi_com")
        if isinstance(si_blk, dict):
            report.metadata["si_pi_com"] = si_blk
            si_hard_reasons: list[str] = []
            raw_st = str(si_blk.get("status") or "PASS").strip().upper()
            if si_blk.get("passivity_enforced_silently") is True:
                si_hard_reasons.append("passivity_enforced_silently=True")
            if si_blk.get("aggressor_passive") is False:
                si_hard_reasons.append("aggressor_passive=False")
            if si_blk.get("hard_violation") is True:
                si_hard_reasons.append("hard_violation=True")
            if si_blk.get("exit_code") == 2:
                si_hard_reasons.append("exit_code=2")
            if raw_st == "HARD_VIOLATION":
                si_hard_reasons.append("status=HARD_VIOLATION")
            nf_hit = _find_non_finite_value(si_blk)
            if nf_hit is not None:
                si_hard_reasons.append(f"non-finite value ({nf_hit})")
            for sv_key in (
                "aggressor_max_singular_value",
                "max_singular_value",
                "passivity_sigma_max",
                "sigma_max",
            ):
                sv_val, sv_err = _parse_optional_sv(si_blk, sv_key)
                if sv_err is not None:
                    si_hard_reasons.append(sv_err)
                elif sv_val is not None and sv_val > 1.0 + 1e-3:
                    si_hard_reasons.append(f"{sv_key}={sv_val:.6g} > 1.001 (non-passive)")
            if si_hard_reasons:
                payload_checks.append(
                    CheckResult(
                        rule_id="rfpack.si_pi_com",
                        category="rfpack",
                        tier=VerdictTier.HARD_VIOLATION,
                        status=CheckStatus.FAIL,
                        measured=1.0,
                        limit=0.0,
                        margin=-1.0,
                        units="violations",
                        provenance="RFPack v3 SI/PI COM & aggressor passivity axiom guard.",
                        message=(
                            "HARD_VIOLATION: si_pi_com rejected ("
                            + "; ".join(si_hard_reasons)
                            + ")."
                        ),
                        remediation_hint=(
                            "Eliminate non-passive aggressors and never silently clamp passivity."
                        ),
                        details=si_blk,
                    )
                )
            else:
                st_enum = (
                    CheckStatus.FAIL
                    if raw_st == "FAIL"
                    else CheckStatus.WARN
                    if raw_st == "WARN"
                    else CheckStatus.OUT_OF_SCOPE
                    if raw_st == "OUT_OF_SCOPE"
                    else CheckStatus.PASS
                )
                payload_checks.append(
                    CheckResult(
                        rule_id="rfpack.si_pi_com",
                        category="rfpack",
                        tier=VerdictTier.SPEC_ASSERTION,
                        status=st_enum,
                        message=f"Embedded si_pi_com status={raw_st}.",
                        details=si_blk,
                    )
                )

        hil_blk = payloads.get("hil_measurement")
        if isinstance(hil_blk, dict):
            report.metadata["hil_measurement"] = hil_blk
            hil_hard_reasons: list[str] = []
            hil_st = str(hil_blk.get("status") or "PASS").strip().upper()
            if hil_blk.get("passivity_enforced_silently") is True:
                hil_hard_reasons.append("passivity_enforced_silently=True")
            if hil_blk.get("afr_passive_ok") is False:
                hil_hard_reasons.append("afr_passive_ok=False")
            if hil_blk.get("hard_violation") is True:
                hil_hard_reasons.append("hard_violation=True")
            if hil_blk.get("exit_code") == 2:
                hil_hard_reasons.append("exit_code=2")
            if hil_st == "HARD_VIOLATION":
                hil_hard_reasons.append("status=HARD_VIOLATION")
            nf_hil = _find_non_finite_value(hil_blk)
            if nf_hil is not None:
                hil_hard_reasons.append(f"non-finite value ({nf_hil})")
            dut_passive = not (
                hil_blk.get("passive") is False or hil_blk.get("dut_passive") is False
            )
            for sv_key in (
                "max_singular_value",
                "passivity_sigma_max",
                "afr_max_singular_value",
                "sigma_max",
            ):
                sv_val, sv_err = _parse_optional_sv(hil_blk, sv_key)
                if sv_err is not None:
                    hil_hard_reasons.append(sv_err)
                elif dut_passive and sv_val is not None and sv_val > 1.0 + 1e-3:
                    hil_hard_reasons.append(f"{sv_key}={sv_val:.6g} > 1.001 (non-passive DUT)")
            if hil_hard_reasons:
                payload_checks.append(
                    CheckResult(
                        rule_id="rfpack.hil_measurement",
                        category="rfpack",
                        tier=VerdictTier.HARD_VIOLATION,
                        status=CheckStatus.FAIL,
                        measured=1.0,
                        limit=0.0,
                        margin=-1.0,
                        units="violations",
                        provenance="RFPack v3 HIL measurement integrity & passivity axiom guard.",
                        message=(
                            "HARD_VIOLATION: hil_measurement rejected ("
                            + "; ".join(hil_hard_reasons)
                            + ")."
                        ),
                        remediation_hint=(
                            "Fix calibration/AFR fixture extraction; never silently clamp "
                            "passivity on HIL measurements."
                        ),
                        details=hil_blk,
                    )
                )
            else:
                hil_enum = (
                    CheckStatus.FAIL
                    if hil_st == "FAIL"
                    else CheckStatus.WARN
                    if hil_st == "WARN"
                    else CheckStatus.OUT_OF_SCOPE
                    if hil_st == "OUT_OF_SCOPE"
                    else CheckStatus.PASS
                )
                payload_checks.append(
                    CheckResult(
                        rule_id="rfpack.hil_measurement",
                        category="rfpack",
                        tier=VerdictTier.SPEC_ASSERTION,
                        status=hil_enum,
                        message=f"Embedded hil_measurement status={hil_st}.",
                        details=hil_blk,
                    )
                )

        ml_blk = payloads.get("merkle_lineage")
        if isinstance(ml_blk, dict):
            from rfauto_contract.checks.merkle_lineage import (
                _extract_parent_roots,
                compute_rfpack_merkle_root,
            )

            report.metadata["merkle_lineage"] = ml_blk
            ml_hard_reasons: list[str] = []
            ml_st = str(ml_blk.get("status") or "").strip().upper()
            if ml_st == "HARD_VIOLATION":
                ml_hard_reasons.append("status=HARD_VIOLATION")
            if ml_blk.get("exit_code") == 2:
                ml_hard_reasons.append("exit_code=2")
            if ml_blk.get("verified") is False:
                ml_hard_reasons.append("verified=False")
            nf_ml = _find_non_finite_value(ml_blk)
            if nf_ml is not None:
                ml_hard_reasons.append(f"non-finite value ({nf_ml})")

            computed_ml = compute_rfpack_merkle_root(src)
            c_root = str(computed_ml["merkle_root"]).lower()
            raw_decl = (
                ml_blk.get("bundle_merkle_root")
                or ml_blk.get("merkle_root")
                or ml_blk.get("root_hash")
            )
            decl_root: str | None = None
            if raw_decl is not None:
                if not isinstance(raw_decl, str) or not raw_decl.strip():
                    ml_hard_reasons.append(f"malformed declared merkle root: {raw_decl!r}")
                else:
                    decl_root = raw_decl.strip().lower()
                    if decl_root != c_root:
                        ml_hard_reasons.append(
                            f"declared merkle root {decl_root[:12]}... != recomputed "
                            f"{c_root[:12]}... (tampered bundle)"
                        )
            parent_roots = _extract_parent_roots(ml_blk)
            if c_root in parent_roots or (decl_root is not None and decl_root in parent_roots):
                ml_hard_reasons.append(f"self-loop detected in parent_roots ({c_root[:12]}...)")

            if ml_hard_reasons:
                payload_checks.append(
                    CheckResult(
                        rule_id="rfpack.merkle_lineage",
                        category="rfpack",
                        tier=VerdictTier.HARD_VIOLATION,
                        status=CheckStatus.FAIL,
                        measured=float(len(ml_hard_reasons)),
                        limit=0.0,
                        margin=float(-len(ml_hard_reasons)),
                        units="violations",
                        provenance="RFPack v3 single-bundle Merkle root & self-loop audit.",
                        message=(
                            "HARD_VIOLATION: merkle_lineage rejected ("
                            + "; ".join(ml_hard_reasons)
                            + ")."
                        ),
                        remediation_hint=(
                            "Rebuild bundle from untampered artifacts and remove self-loops."
                        ),
                        details={
                            **ml_blk,
                            "computed_merkle_root": c_root,
                            "declared_merkle_root": decl_root,
                        },
                    )
                )
            else:
                payload_checks.append(
                    CheckResult(
                        rule_id="rfpack.merkle_lineage",
                        category="rfpack",
                        tier=VerdictTier.SPEC_ASSERTION,
                        status=CheckStatus.PASS,
                        measured=0.0,
                        limit=0.0,
                        margin=0.0,
                        units="violations",
                        provenance="RFPack v3 single-bundle Merkle root & self-loop audit.",
                        message=(
                            f"merkle_lineage self-check PASS (root={c_root[:12]}..., "
                            f"parents={len(parent_roots)})."
                        ),
                        details={
                            **ml_blk,
                            "computed_merkle_root": c_root,
                            "declared_merkle_root": decl_root,
                        },
                    )
                )

        pdn_blk = payloads.get("pdn_signoff")
        if isinstance(pdn_blk, dict):
            from rfauto_contract.checks.pdn_signoff import check_pdn_signoff_payload

            report.metadata["pdn_signoff"] = pdn_blk
            payload_checks.append(check_pdn_signoff_payload(pdn_blk))

        qe_blk = payloads.get("quantum_epr")
        if isinstance(qe_blk, dict):
            from rfauto_contract.checks.quantum_signoff import check_quantum_epr_payload

            report.metadata["quantum_epr"] = qe_blk
            payload_checks.append(check_quantum_epr_payload(qe_blk))

        xp_blk = payloads.get("xparam_nonlinear")
        if isinstance(xp_blk, dict):
            from rfauto_contract.checks.xparam_forensics import check_xparam_rfpack_payload

            report.metadata["xparam_nonlinear"] = xp_blk
            payload_checks.append(check_xparam_rfpack_payload(xp_blk))

        ms_blk = payloads.get("multiphysics_stress")
        if isinstance(ms_blk, dict):
            from rfauto_contract.checks.multiphysics_signoff import (
                check_multiphysics_stress_payload,
            )

            report.metadata["multiphysics_stress"] = ms_blk
            payload_checks.append(check_multiphysics_stress_payload(ms_blk))

        mp_blk = payloads.get("multipactor_margin")
        if isinstance(mp_blk, dict):
            from rfauto_contract.checks.multiphysics_signoff import (
                check_multipactor_margin_payload,
            )

            report.metadata["multipactor_margin"] = mp_blk
            payload_checks.append(check_multipactor_margin_payload(mp_blk))

        fp_blk = payloads.get("formal_proof")
        if isinstance(fp_blk, dict):
            from rfauto_contract.services.broadband_synthesis import (
                verify_formal_proof_certificate,
            )

            report.metadata["formal_proof"] = fp_blk
            ok_seal, seal_msg = verify_formal_proof_certificate(fp_blk)
            if not ok_seal:
                payload_checks.append(
                    CheckResult(
                        rule_id="rfpack.formal_proof",
                        category="rfpack",
                        tier=VerdictTier.HARD_VIOLATION,
                        status=CheckStatus.FAIL,
                        message=f"HARD_VIOLATION: invalid formal_proof seal ({seal_msg}).",
                        details=fp_blk,
                    )
                )
            elif fp_blk.get("verified") is True and fp_blk.get("feasible") is False:
                payload_checks.append(
                    CheckResult(
                        rule_id="rfpack.formal_proof",
                        category="rfpack",
                        tier=VerdictTier.SPEC_ASSERTION,
                        status=CheckStatus.FAIL,
                        message=(
                            "Embedded formal_proof verified INFEASIBLE "
                            f"(unsat_core={fp_blk.get('unsat_core')})."
                        ),
                        details=fp_blk,
                    )
                )
            else:
                payload_checks.append(
                    CheckResult(
                        rule_id="rfpack.formal_proof",
                        category="rfpack",
                        tier=VerdictTier.SPEC_ASSERTION,
                        status=CheckStatus.PASS,
                        message=f"Embedded formal_proof verified (prover={fp_blk.get('prover')}).",
                        details=fp_blk,
                    )
                )

        tc_blk = payloads.get("tapeout_certificate")
        if verify_tapeout_cert and isinstance(tc_blk, dict):
            from rfauto_contract.checks.tapeout_gate import verify_tapeout_certificate_payload

            report.metadata["tapeout_certificate"] = tc_blk
            all_prior = [*report.results, *payload_checks]
            other_hard = any(
                r.tier == VerdictTier.HARD_VIOLATION and r.status == CheckStatus.FAIL
                for r in all_prior
            )
            other_fail = any(r.status == CheckStatus.FAIL for r in all_prior)
            payload_checks.append(
                verify_tapeout_certificate_payload(
                    tc_blk,
                    other_hard_violation=other_hard,
                    other_failed=other_fail,
                )
            )

        if payload_checks:
            merged_results = [*report.results, *payload_checks]
            meta_keep = dict(report.metadata)
            if isinstance(contract, ContractSpec):
                ref_spec = contract
            elif contract is not None:
                ref_spec = load_contract(contract).spec
            else:
                from rfauto_contract.core.models import DeviceCapabilities

                ref_spec = ContractSpec(
                    name=report.contract_name,
                    device=DeviceCapabilities(
                        passive=is_passive,
                        reciprocal=is_passive,
                        num_ports=max(1, int(report.metadata.get("n_ports") or 2)),
                    ),
                )
            report = _summarize_report(
                ref_spec, merged_results, contract_sha256=report.contract_sha256
            )
            report.metadata.update(meta_keep)
        return report
