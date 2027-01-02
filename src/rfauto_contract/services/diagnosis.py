"""Reusable diagnosis pipeline shared across CLI, MCP, Batch Engine, and Web Workbench."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from rfauto_contract.bounds.active_two_port import compute_two_port_invariants
from rfauto_contract.checks.causality import check_causality
from rfauto_contract.checks.forensics import (
    check_bosma_noise_consistency,
    check_integrity,
    check_intergrid_passivity,
    check_passivity,
    check_reciprocity,
)
from rfauto_contract.checks.time_domain import (
    check_tdr_profile,
    compute_tdr_profiles_batch,
    localize_tdr_fault,
)
from rfauto_contract.checks.undersampling import check_undersampling
from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractReport, NetworkData
from rfauto_contract.core.ports import port_name_for_index
from rfauto_contract.engine.cache import ResultCache, hash_file_sha256
from rfauto_contract.io.touchstone import load_touchstone


def _noise_integrity_result(net: NetworkData, issues: list[str]) -> CheckResult:
    """Read-only forensic verdict on the 2-port [Noise Data] block (never mutates it)."""
    nf = net.noise
    assert nf is not None
    details: dict[str, Any] = {
        "n_noise_freqs": int(nf.freq_hz.shape[0]),
        "noise_z0_ohm": float(nf.z0_ohm),
        "issues": issues,
    }
    finite_f = nf.freq_hz[np.isfinite(nf.freq_hz)]
    if finite_f.size:
        details["noise_f_min_ghz"] = float(np.min(finite_f) / 1e9)
        details["noise_f_max_ghz"] = float(np.max(finite_f) / 1e9)
    if issues:
        return CheckResult(
            rule_id="checks.forensics.noise_integrity",
            category="forensics",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.FAIL,
            message=f"Noise-parameter integrity violation: {'; '.join(issues)}.",
            remediation_hint=(
                "Re-export the [Noise Data] block with finite, strictly ascending frequencies, "
                "Fmin >= 0 dB, |Gamma_opt| < 1 and Rn > 0; noise metrics (nfmin_db, "
                "nf_50ohm_db) refuse to evaluate corrupted blocks."
            ),
            interpretation=(
                "Fmin < 0 dB, |Gamma_opt| >= 1 or Rn <= 0 are physically impossible for a "
                "linear noisy 2-port; the noise block is corrupt or mis-normalized."
            ),
            details=details,
        )
    return CheckResult(
        rule_id="checks.forensics.noise_integrity",
        category="forensics",
        tier=VerdictTier.HARD_VIOLATION,
        status=CheckStatus.PASS,
        message=f"Noise-parameter integrity verified ({details['n_noise_freqs']} points).",
        details=details,
    )


_VALID_ORIGINS = frozenset({"em_simulation", "vna_measurement"})


def _validate_origin(origin: str) -> str:
    val = str(origin).strip()
    if val not in _VALID_ORIGINS:
        raise ValueError(
            f"Unsupported artifact origin {origin!r}; expected one of: "
            f"{', '.join(sorted(_VALID_ORIGINS))}."
        )
    return val


def diagnose_network(
    net: NetworkData,
    *,
    origin: str = "em_simulation",
    name: str | None = None,
    measured_mask: np.ndarray | None = None,
    eps_eff: float | None = None,
    include_stability: bool = False,
    differential_pairs: list[tuple[int, int]] | None = None,
    z_ref_ohm: float | None = None,
) -> ContractReport:
    """Run zero-YAML X-Ray triage on an in-memory NetworkData object.

    ``measured_mask`` (rfauto partial-measurement discipline) is threaded consistently
    into integrity, passivity, and reciprocity so zero/NaN placeholders for unmeasured
    S_ij never contaminate measured entries (no renormalization across the mask).
    """
    origin = _validate_origin(origin)
    if z_ref_ohm is not None and measured_mask is None:
        from rfauto_contract.core.renorm import renormalize_network

        if not np.isfinite(float(z_ref_ohm)) or float(z_ref_ohm) <= 0.0:
            raise ValueError(f"z_ref_ohm must be finite and > 0, got {z_ref_ohm!r}")
        net = renormalize_network(net, z_ref=float(z_ref_ohm))
    r_int = check_integrity(net, measured_mask=measured_mask)
    r_pas = check_passivity(
        net,
        artifact_origin=origin,
        measured_mask=measured_mask,
        differential_pairs=differential_pairs,
    )
    is_active = False
    if r_pas.status == CheckStatus.FAIL and net.n_ports == 2 and net.is_finite:
        s21_mag = np.abs(net.s[:, 1, 0])
        s12_mag = np.abs(net.s[:, 0, 1])
        max_s21 = float(np.max(s21_mag))
        max_s12 = float(np.max(s12_mag))
        max_asym = float(np.max(np.abs(s21_mag - s12_mag)))
        has_unilateral_gain = max(max_s21, max_s12) > 1.02 and max_asym > 0.15
        has_strong_gain = float(r_pas.measured or 0.0) > 1.25 and max_asym > 0.15
        has_valid_noise_gain = (
            net.noise is not None and not net.noise.integrity_issues() and max_s21 > 1.02
        )
        is_active = has_unilateral_gain or has_strong_gain or has_valid_noise_gain
    if is_active:
        # Keep status=FAIL for strict read-only triage, but avoid mislabeling normal active devices.
        r_pas = r_pas.model_copy(
            update={
                "remediation_hint": (
                    "2-port network exhibits power gain (sigma_max > 1). This is expected for an "
                    "active amplifier/transistor (e.g. LNA/PA); declare device.passive: false and "
                    "check mu/stability circles. If this DUT is meant to be passive, inspect mesh "
                    "convergence, port calibration, or radiation boundaries (never silently clamp)."
                ),
                "interpretation": (
                    "Active gain detected (detected_active=True): sigma_max > 1 alone does NOT "
                    "indicate a broken simulation when auditing an active 2-port device."
                ),
            }
        )
    results = [r_int, r_pas]
    if (
        r_pas.status == CheckStatus.PASS
        and measured_mask is None
        and not is_active
        and net.n_ports <= 128
        and net.n_freqs >= 11
    ):
        r_ig = check_intergrid_passivity(net, artifact_origin=origin)
        if r_ig.status != CheckStatus.OUT_OF_SCOPE:
            results.append(r_ig)
    if net.is_renormalized is False:
        results.append(
            CheckResult(
                rule_id="checks.forensics.renormalization",
                category="forensics",
                tier=VerdictTier.MODEL_BENCHMARK,
                status=CheckStatus.WARN,
                message=(
                    "Data is not renormalized (!Data is not renormalized); verify per-port "
                    "reference impedances before comparing or interpreting S-parameters."
                ),
                remediation_hint=(
                    "Confirm per-port complex Z0 values (from '! Port Impedance' or [Reference]) "
                    "and re-run with '--z-ref 50' (or a common target Z0) before comparing across "
                    "solvers or specs."
                ),
                details={
                    "is_renormalized": False,
                    "header_warnings": list(net.header_warnings),
                },
            )
        )
    if net.reference_issues:
        results.append(
            CheckResult(
                rule_id="checks.forensics.reference_consistency",
                category="forensics",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.FAIL,
                message=(
                    f"Mixed-mode reference inconsistency: {'; '.join(net.reference_issues)}"
                ),
                remediation_hint=(
                    "Fix Touchstone [Reference] impedances so differential/common modes satisfy "
                    "Z_D = 4*Z_C (single-ended pair Z_se1 = Z_se2) before trusting mode conversion."
                ),
                interpretation=(
                    "Uncoupled mixed-mode transform is ill-defined when Z_D != 4*Z_C or pair "
                    "references are asymmetric."
                ),
                details={"issues": list(net.reference_issues)},
            )
        )
    noise_issues: list[str] | None = None
    if net.noise is not None:
        noise_issues = net.noise.integrity_issues()
        results.append(_noise_integrity_result(net, noise_issues))
        if not noise_issues and r_pas.status == CheckStatus.PASS and net.n_ports == 2:
            r_bosma = check_bosma_noise_consistency(net, is_passive=True)
            if r_bosma.status != CheckStatus.OUT_OF_SCOPE:
                results.append(r_bosma)
    if net.n_ports >= 2:
        results.append(
            check_reciprocity(
                net,
                artifact_origin=origin,
                measured_mask=measured_mask,
                differential_pairs=differential_pairs,
            )
        )
    results.append(
        check_causality(net, mode="warn", is_passive=not is_active, artifact_origin=origin)
    )
    results.append(check_undersampling(net))
    per_port_tdr: list[dict[str, Any]] = []
    worst_tdr = None
    if net.is_finite and net.is_freq_strictly_ascending and net.n_freqs >= 8:
        z0_mat = net.z0_matrix()
        nonpositive_mask = ~np.isfinite(z0_mat.real) | (z0_mat.real <= 0.0)
        if bool(np.any(nonpositive_mask)):
            bad_ports = [
                int(p_idx) + 1
                for p_idx in range(net.n_ports)
                if bool(np.any(nonpositive_mask[:, p_idx]))
            ]
            worst_tdr = CheckResult(
                rule_id="checks.tdr",
                category="forensics",
                tier=VerdictTier.CONDITIONAL_BOUND,
                status=CheckStatus.OUT_OF_SCOPE,
                message=(
                    "TDR skipped: port reference impedance has non-positive real part "
                    "(Re(z0) <= 0); power-wave renormalization is undefined."
                ),
                details={
                    "reason_code": "NON_POSITIVE_REAL_Z0",
                    "nonpositive_ports": bad_ports,
                },
            )
        else:
            z0_row = z0_mat[0]
            port_z_refs = [float(np.real(z0_row[p_idx])) for p_idx in range(net.n_ports)]
            all_ports = list(range(1, net.n_ports + 1))
            uniform_z_ref = len(set(round(z, 6) for z in port_z_refs)) == 1
            if uniform_z_ref:
                batch_profs = compute_tdr_profiles_batch(
                    net, ports=all_ports, z_ref=port_z_refs[0]
                )
            else:
                # Group ports sharing z_ref so we avoid per-port redundant IFFTs.
                prof_by_port: dict[int, Any] = {}
                by_z: dict[float, list[int]] = {}
                for p_idx, z_ref_p in enumerate(port_z_refs, start=1):
                    by_z.setdefault(round(z_ref_p, 6), []).append(p_idx)
                for z_key, p_group in by_z.items():
                    grp_profs = compute_tdr_profiles_batch(net, ports=p_group, z_ref=z_key)
                    for p_num, p_prof in zip(p_group, grp_profs, strict=True):
                        prof_by_port[p_num] = p_prof
                batch_profs = [prof_by_port[p] for p in all_ports]
            worst_port_idx = 1
            worst_precursor = -1.0
            for p_idx, (z_ref_p, prof) in enumerate(
                zip(port_z_refs, batch_profs, strict=True), start=1
            ):
                loc = localize_tdr_fault(prof, z_ref=z_ref_p, eps_eff=eps_eff)
                p_status = (
                    CheckStatus.WARN
                    if prof.precursor_energy_ratio > 0.05
                    else CheckStatus.PASS
                )
                tdr_entry: dict[str, Any] = {
                    "port": p_idx,
                    "z_ref_ohm": z_ref_p,
                    "status": p_status.value,
                    "z_min_ohm": prof.z_min_ohm,
                    "z_max_ohm": prof.z_max_ohm,
                    "peak_discontinuity_ps": prof.peak_discontinuity_time_s * 1e12,
                    "precursor_energy_ratio": prof.precursor_energy_ratio,
                    "fault_localization": loc,
                }
                p_label = port_name_for_index(net, p_idx)
                if p_label is not None:
                    tdr_entry["port_name"] = p_label
                per_port_tdr.append(tdr_entry)
                if prof.precursor_energy_ratio > worst_precursor:
                    worst_precursor = prof.precursor_energy_ratio
                    worst_port_idx = p_idx
            worst_tdr = check_tdr_profile(
                net, port=worst_port_idx, z_ref=port_z_refs[worst_port_idx - 1], eps_eff=eps_eff
            )
    else:
        worst_tdr = check_tdr_profile(net, port=1, eps_eff=eps_eff)
    if worst_tdr is not None:
        if per_port_tdr:
            worst_tdr.details["per_port_tdr"] = per_port_tdr
            worst_tdr.details["ports_checked"] = len(per_port_tdr)
        results.append(worst_tdr)

    active_summary: dict[str, float] | None = None
    if net.n_ports == 2 and net.is_finite:
        inv = compute_two_port_invariants(net.s)
        mu_vals = np.asarray(inv["mu"], dtype=np.float64)
        msg_vals = np.asarray(inv["msg_db"], dtype=np.float64)
        u_vals = np.asarray(inv["mason_u_db"], dtype=np.float64)
        active_summary = {
            "min_mu": float(np.nanmin(mu_vals)) if np.any(np.isfinite(mu_vals)) else 0.0,
            "max_msg_db": float(np.nanmax(msg_vals)) if np.any(np.isfinite(msg_vals)) else 0.0,
            "max_mason_u_db": float(np.nanmax(u_vals)) if np.any(np.isfinite(u_vals)) else 0.0,
        }
        if net.noise is not None and not noise_issues:
            nfmin_arr = np.asarray(net.noise.nfmin_db, dtype=np.float64)
            if np.any(np.isfinite(nfmin_arr)):
                active_summary["nfmin_min_db"] = float(np.nanmin(nfmin_arr))
                active_summary["nfmin_max_db"] = float(np.nanmax(nfmin_arr))

    label = name or (net.source_path.name if net.source_path else net.name or "network")
    # Ruling 1 (C-2): Corrupt data/noise integrity fails hard (exit_code=2, HARD_VIOLATION).
    # Any other physical check FAIL defaults to overall=FAIL, exit_code=1 unless this is an
    # auto-detected active amplifier whose only FAILs are active-expected passivity/reciprocity/
    # intergrid_passivity findings (which remain non-fatal WARN/exit_code=0).
    corrupt_fail = any(
        r.status == CheckStatus.FAIL
        and r.rule_id in ("checks.forensics.integrity", "checks.forensics.noise_integrity")
        for r in results
    )
    failed_rules = [r for r in results if r.status == CheckStatus.FAIL]
    active_expected_only = bool(
        is_active
        and failed_rules
        and all(
            r.rule_id
            in (
                "checks.forensics.passivity",
                "checks.forensics.reciprocity",
                "checks.forensics.intergrid_passivity",
            )
            for r in failed_rules
        )
    )
    mask_ignored = any(r.details.get("measured_mask_ignored") for r in results)
    partial_incomplete = any(
        r.details.get("partial_necessary_condition_only")
        or r.details.get("full_passivity_proven") is False
        for r in results
    )
    core_forensics_oos = any(
        r.rule_id in ("checks.forensics.passivity", "checks.forensics.reciprocity")
        and r.status == CheckStatus.OUT_OF_SCOPE
        for r in results
    )
    evidence_incomplete = bool(mask_ignored or partial_incomplete or core_forensics_oos)
    if corrupt_fail:
        overall = CheckStatus.FAIL
        exit_code = 2
    elif failed_rules and not active_expected_only:
        overall = CheckStatus.FAIL
        exit_code = 1
    elif active_expected_only:
        overall = CheckStatus.WARN
        exit_code = 1 if evidence_incomplete else 0
    elif evidence_incomplete:
        # Unified with ContractRunner.run_in_memory: incomplete evidence -> OUT_OF_SCOPE, exit 1.
        overall = CheckStatus.OUT_OF_SCOPE
        exit_code = 1
    elif any(r.status == CheckStatus.WARN for r in results):
        overall = CheckStatus.WARN
        exit_code = 0
    else:
        overall = CheckStatus.PASS
        exit_code = 0

    execution_success = not any(r.status == CheckStatus.ERROR for r in results)
    forensics_clean = all(r.status != CheckStatus.FAIL for r in results)
    blocking_reasons: list[str] = []
    if mask_ignored:
        blocking_reasons.append("measured_mask_ignored")
    if partial_incomplete:
        blocking_reasons.append("partial_measured_mask:passivity_necessary_only")
    if core_forensics_oos:
        for r in results:
            if (
                r.rule_id in ("checks.forensics.passivity", "checks.forensics.reciprocity")
                and r.status == CheckStatus.OUT_OF_SCOPE
            ):
                blocking_reasons.append(f"core_forensics_out_of_scope:{r.rule_id}")
    if not forensics_clean:
        blocking_reasons.append("forensics_not_clean")
    if corrupt_fail:
        blocking_reasons.append("hard_violation")
    evidence_complete = bool(not evidence_incomplete)
    physics_verified = bool(forensics_clean and not corrupt_fail and evidence_complete)
    eligible_for_ranking = bool(execution_success and evidence_complete and physics_verified)
    cred_states: dict[str, Any] = {
        "schema_version": "1.0",
        "execution_success": execution_success,
        "numerically_converged": None,
        "evidence_complete": evidence_complete,
        "physics_verified": physics_verified,
        "spec_satisfied": None,
        "eligible_for_ranking": eligible_for_ranking,
        "signoff_eligible": False,
        "blocking_reasons": blocking_reasons,
    }
    finite_f = net.freq_hz[np.isfinite(net.freq_hz)]
    f_min = float(np.min(finite_f) / 1e9) if finite_f.size else 0.0
    f_max = float(np.max(finite_f) / 1e9) if finite_f.size else 0.0
    stability_report: dict[str, Any] | None = None
    if include_stability and net.is_finite:
        from rfauto_contract.bounds.stability_circles import compute_stability_analysis

        if z_ref_ohm is not None and np.isfinite(float(z_ref_ohm)) and float(z_ref_ohm) > 0.0:
            eff_z_ref = float(z_ref_ohm)
        else:
            z0_real: npt.NDArray[np.float64] = np.asarray(
                net.z0_matrix().real, dtype=np.float64
            )
            z0_fin = z0_real[np.isfinite(z0_real) & (z0_real > 0.0)]
            eff_z_ref = float(np.median(z0_fin)) if z0_fin.size else 50.0
        stability_report = compute_stability_analysis(
            net,
            differential_pairs=differential_pairs,
            z_ref=eff_z_ref,
        )

    metadata: dict[str, Any] = {
        "n_ports": net.n_ports,
        "n_freqs": net.n_freqs,
        "f_min_ghz": f_min,
        "f_max_ghz": f_max,
        "has_noise": net.noise is not None,
        "noise_integrity": (
            None
            if noise_issues is None
            else {"clean": not noise_issues, "issues": noise_issues}
        ),
        "measured_mask_applied": measured_mask is not None,
        "detected_active": is_active,
        "artifact_origin": origin,
        "active_summary": active_summary,
        "credibility_states": cred_states,
    }
    if net.port_names:
        metadata["port_names"] = list(net.port_names)
    if net.is_renormalized is False:
        metadata["is_renormalized"] = False
        metadata["renormalization_warning"] = (
            "Data is not renormalized (!Data is not renormalized); verify per-port "
            "reference impedances before comparing or interpreting S-parameters."
        )
    if net.header_warnings:
        metadata["header_warnings"] = list(net.header_warnings)
    if stability_report is not None:
        metadata["stability_analysis"] = stability_report
    if eps_eff is not None:
        metadata["tdr_eps_eff"] = float(eps_eff)
    report = ContractReport(
        contract_name=f"X-Ray: {label}",
        overall_status=overall,
        exit_code=exit_code,
        has_hard_violation=corrupt_fail,
        forensics_clean=all(r.status != CheckStatus.FAIL for r in results),
        results=results,
        metadata=metadata,
    )
    from rfauto_contract.services.root_cause import summarize_root_causes

    report.metadata["root_causes"] = summarize_root_causes(report)
    return report


def diagnose_file(
    path: str | Path,
    *,
    origin: str = "em_simulation",
    cache: ResultCache | None = None,
) -> ContractReport:
    """Load a Touchstone file and run cached or fresh X-Ray diagnosis."""
    target = Path(path).resolve()
    origin_val = str(origin).strip()
    if origin_val == "auto":
        from rfauto_contract.engine.batch import infer_origin_with_reason

        eff_origin, origin_reason = infer_origin_with_reason(target)
        origin_inferred = True
    else:
        eff_origin = _validate_origin(origin_val)
        origin_reason = "explicit"
        origin_inferred = False

    cache_key: str | None = None
    if cache is not None:
        file_sha = hash_file_sha256(target)
        cache_key = cache.make_key(
            file_sha,
            {
                "op": "diagnose",
                "origin": eff_origin,
                "origin_inferred": origin_inferred,
                "origin_reason": origin_reason,
            },
        )
        hit = cache.get(cache_key)
        if hit is not None:
            return ContractReport.model_validate(hit)

    net = load_touchstone(target)
    report = diagnose_network(net, origin=eff_origin, name=target.name)
    if origin_inferred:
        report.metadata["origin"] = eff_origin
        report.metadata["origin_inferred"] = True
        report.metadata["origin_inference_reason"] = origin_reason
    if cache is not None and cache_key is not None:
        cache.put(cache_key, report.model_dump(mode="json"))
    return report
