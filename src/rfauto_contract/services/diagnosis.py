"""Reusable diagnosis pipeline shared across CLI, MCP, Batch Engine, and Web Workbench."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from rfauto_contract.bounds.active_two_port import compute_two_port_invariants
from rfauto_contract.checks.causality import check_causality
from rfauto_contract.checks.forensics import (
    check_integrity,
    check_passivity,
    check_reciprocity,
)
from rfauto_contract.checks.time_domain import check_tdr_profile
from rfauto_contract.checks.undersampling import check_undersampling
from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractReport, NetworkData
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


def diagnose_network(
    net: NetworkData,
    *,
    origin: str = "em_simulation",
    name: str | None = None,
    measured_mask: np.ndarray | None = None,
    eps_eff: float | None = None,
    include_stability: bool = False,
) -> ContractReport:
    """Run zero-YAML X-Ray triage on an in-memory NetworkData object.

    ``measured_mask`` (rfauto partial-measurement discipline) is threaded consistently
    into integrity, passivity, and reciprocity so zero/NaN placeholders for unmeasured
    S_ij never contaminate measured entries (no renormalization across the mask).
    """
    r_int = check_integrity(net, measured_mask=measured_mask)
    r_pas = check_passivity(net, artifact_origin=origin, measured_mask=measured_mask)
    is_active = False
    if r_pas.status == CheckStatus.FAIL and net.n_ports == 2 and net.is_finite:
        s21_mag = np.abs(net.s[:, 1, 0])
        s12_mag = np.abs(net.s[:, 0, 1])
        max_s21 = float(np.max(s21_mag))
        max_asym = float(np.max(np.abs(s21_mag - s12_mag)))
        has_unilateral_gain = max_s21 > 1.02 and max_asym > 0.15
        has_strong_gain = float(r_pas.measured or 0.0) > 1.25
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
    if net.n_ports >= 2:
        results.append(
            check_reciprocity(net, artifact_origin=origin, measured_mask=measured_mask)
        )
    results.append(
        check_causality(net, mode="warn", is_passive=not is_active, artifact_origin=origin)
    )
    results.append(check_undersampling(net))
    per_port_tdr: list[dict[str, Any]] = []
    worst_tdr = None
    for p_idx in range(1, net.n_ports + 1):
        r_p = check_tdr_profile(net, port=p_idx, eps_eff=eps_eff)
        if r_p.status == CheckStatus.OUT_OF_SCOPE:
            worst_tdr = r_p
            break
        per_port_tdr.append(
            {
                "port": p_idx,
                "status": r_p.status.value,
                "z_min_ohm": r_p.details.get("z_min_ohm"),
                "z_max_ohm": r_p.details.get("z_max_ohm"),
                "peak_discontinuity_ps": r_p.details.get("peak_discontinuity_ps"),
                "precursor_energy_ratio": r_p.details.get("precursor_energy_ratio"),
                "fault_localization": r_p.details.get("fault_localization"),
            }
        )
        if worst_tdr is None or float(r_p.measured or 0.0) > float(worst_tdr.measured or 0.0):
            worst_tdr = r_p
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
        if net.noise is not None:
            nfmin_arr = np.asarray(net.noise.nfmin_db, dtype=np.float64)
            if np.any(np.isfinite(nfmin_arr)):
                active_summary["nfmin_min_db"] = float(np.nanmin(nfmin_arr))
                active_summary["nfmin_max_db"] = float(np.nanmax(nfmin_arr))

    label = name or (net.source_path.name if net.source_path else net.name or "network")
    overall = (
        CheckStatus.WARN
        if any(r.status in (CheckStatus.WARN, CheckStatus.FAIL) for r in results)
        else CheckStatus.PASS
    )
    f_min = float(net.freq_hz[0] / 1e9) if np.isfinite(net.freq_hz[0]) else 0.0
    f_max = float(net.freq_hz[-1] / 1e9) if np.isfinite(net.freq_hz[-1]) else 0.0
    stability_report: dict[str, Any] | None = None
    if include_stability and net.is_finite:
        from rfauto_contract.bounds.stability_circles import compute_stability_analysis

        stability_report = compute_stability_analysis(net)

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
    }
    if stability_report is not None:
        metadata["stability_analysis"] = stability_report
    if eps_eff is not None:
        metadata["tdr_eps_eff"] = float(eps_eff)
    report = ContractReport(
        contract_name=f"X-Ray: {label}",
        overall_status=overall,
        exit_code=0,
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
    cache_key: str | None = None
    if cache is not None:
        file_sha = hash_file_sha256(target)
        cache_key = cache.make_key(file_sha, {"op": "diagnose", "origin": origin})
        hit = cache.get(cache_key)
        if hit is not None:
            return ContractReport.model_validate(hit)

    net = load_touchstone(target)
    report = diagnose_network(net, origin=origin, name=target.name)
    if cache is not None and cache_key is not None:
        cache.put(cache_key, report.model_dump(mode="json"))
    return report


def diagnose_any(
    obj: Any,
    *,
    origin: str = "em_simulation",
    name: str | None = None,
) -> ContractReport:
    """Run X-Ray diagnosis on NetworkData, Touchstone path, skrf.Network, or rfauto objects."""
    from rfauto_contract.plugins.rfauto import network_from_rfauto

    net, mask = network_from_rfauto(obj)
    return diagnose_network(net, origin=origin, name=name, measured_mask=mask)
