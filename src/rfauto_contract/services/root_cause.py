"""Actionable root-cause synthesis turning raw checks into concise RF engineering diagnoses."""

from __future__ import annotations

from typing import Any

from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import ContractReport


def summarize_root_causes(report: ContractReport) -> list[dict[str, Any]]:
    """Synthesize non-redundant engineering root causes and next actions from a ContractReport."""
    causes: list[dict[str, Any]] = []
    origin = str(report.metadata.get("artifact_origin") or "em_simulation")

    by_id = {r.rule_id: r for r in report.results}

    r_int = by_id.get("checks.forensics.integrity")
    if r_int is not None and r_int.status == CheckStatus.FAIL:
        causes.append(
            {
                "code": "DATA_INTEGRITY_NON_FINITE",
                "severity": "high",
                "summary": "S-parameter data failed integrity check (NaN/Inf or bad frequencies).",
                "evidence": r_int.message,
                "next_actions": [
                    "Re-export clean Touchstone data with strictly ascending unique frequencies "
                    "and finite complex entries.",
                ],
            }
        )

    r_nf_int = by_id.get("checks.forensics.noise_integrity")
    if r_nf_int is not None and r_nf_int.status == CheckStatus.FAIL:
        causes.append(
            {
                "code": "NOISE_DATA_CORRUPT",
                "severity": "high",
                "summary": "2-port [Noise Data] block violates physical integrity axioms.",
                "evidence": r_nf_int.message,
                "next_actions": [
                    "Re-export [Noise Data] with finite ascending frequencies, Fmin >= 0 dB, "
                    "|Gamma_opt| < 1, and Rn > 0.",
                ],
            }
        )

    r_pas = by_id.get("checks.forensics.passivity")
    detected_active = bool(report.metadata.get("detected_active", False))
    if r_pas is not None and r_pas.status == CheckStatus.FAIL:
        sigma = r_pas.measured
        if detected_active:
            causes.append(
                {
                    "code": "ACTIVE_DEVICE_GAIN_EXPECTED",
                    "severity": "info",
                    "summary": (
                        f"Active 2-port power gain detected (sigma_max={sigma:.4f}); "
                        "not a mesh-convergence defect."
                        if sigma is not None
                        else "Active 2-port power gain detected; not a mesh-convergence defect."
                    ),
                    "evidence": r_pas.message,
                    "next_actions": [
                        "Declare device.passive: false when auditing this DUT with a contract.",
                        "Inspect stability factors (K, B1, mu1, mu2) and stability circles.",
                    ],
                }
            )
        elif origin == "vna_measurement" and sigma is not None and sigma <= 1.03:
            causes.append(
                {
                    "code": "PASSIVITY_VNA_RIPPLE",
                    "severity": "warn",
                    "summary": f"Minor VNA passivity ripple (sigma_max={sigma:.4f}).",
                    "evidence": r_pas.message,
                    "next_actions": [
                        "Verify SOLT/TRL calibration kit & cable drift before re-measuring.",
                        "Do NOT silently enforce passivity to mask fixture errors.",
                    ],
                }
            )
        else:
            causes.append(
                {
                    "code": "PASSIVITY_UNCONVERGED_MESH",
                    "severity": "high",
                    "summary": "Artificial power gain violates passive energy conservation.",
                    "evidence": r_pas.message,
                    "next_actions": [
                        "If this is an active amplifier/oscillator, set device.passive: false.",
                        "Otherwise tighten EM mesh Delta-S and inspect port/boundary reflections.",
                    ],
                }
            )

    r_ig = by_id.get("checks.forensics.intergrid_passivity")
    if r_ig is not None and r_ig.status == CheckStatus.FAIL:
        causes.append(
            {
                "code": "HAMILTONIAN_INTERGRID_VIOLATION",
                "severity": "high",
                "summary": "Passivity violation detected strictly between frequency samples.",
                "evidence": r_ig.message,
                "next_actions": [
                    "Refine the frequency sweep around the flagged inter-grid frequency.",
                    "Do NOT silently apply passivity enforcement to hide resonant gain spikes.",
                ],
            }
        )

    r_cau = by_id.get("checks.causality")
    r_tdr = by_id.get("checks.tdr")
    if r_cau is not None and r_cau.status == CheckStatus.OUT_OF_SCOPE:
        cau_rc = str((r_cau.details or {}).get("reason_code") or "")
        if cau_rc == "INSUFFICIENT_FREQ_POINTS":
            causes.append(
                {
                    "code": "INSUFFICIENT_FREQ_POINTS",
                    "severity": "info",
                    "summary": "Insufficient frequency samples (< 16) for causality check.",
                    "evidence": r_cau.message,
                    "next_actions": [
                        "Export at least 16 strictly ascending frequency points for FDR causality."
                    ],
                }
            )
        elif cau_rc in ("NON_FINITE_INPUT", "NON_ASCENDING_FREQUENCIES"):
            causes.append(
                {
                    "code": cau_rc,
                    "severity": "info",
                    "summary": (
                        "Causality check abstained due to invalid frequency/S-parameter grid."
                    ),
                    "evidence": r_cau.message,
                    "next_actions": [
                        "Provide finite S-parameters on strictly ascending unique frequencies."
                    ],
                }
            )
        elif cau_rc == "BAND_TRUNCATED_RESPONSE":
            causes.append(
                {
                    "code": "BAND_TRUNCATED_RESPONSE",
                    "severity": "info",
                    "summary": (
                        "Band-truncated response prevented conclusive phase causality check."
                    ),
                    "evidence": r_cau.message,
                    "next_actions": [
                        "Extend sweep bandwidth past stopband skirts for conclusive causality."
                    ],
                }
            )
        else:
            causes.append(
                {
                    "code": "BANDWIDTH_TOO_NARROW_CAUSALITY",
                    "severity": "info",
                    "summary": "Bandwidth too narrow for conclusive FDR causality check.",
                    "evidence": r_cau.message,
                    "next_actions": [
                        "Extend sweep closer to DC and/or higher f_max for rigorous causality "
                        "signoff."
                    ],
                }
            )
    elif r_cau is not None and r_cau.status in (CheckStatus.FAIL, CheckStatus.WARN):
        tdr_note = ""
        if r_tdr is not None and r_tdr.status in (CheckStatus.FAIL, CheckStatus.WARN):
            tdr_note = f" TDR precursor confirmed: {r_tdr.message}"
        causes.append(
            {
                "code": "NON_CAUSAL_TDR_PRECURSOR",
                "severity": "high" if r_cau.status == CheckStatus.FAIL else "warn",
                "summary": "Dispersion / causality residual exceeded tolerance.",
                "evidence": r_cau.message + tdr_note,
                "next_actions": [
                    "Enable causal dielectric materials (Djordjevic-Sarkar) in the EM solver.",
                    "Check interpolation/fast-sweep accuracy and low-frequency DC coverage.",
                ],
            }
        )

    if (
        r_tdr is not None
        and r_tdr.status in (CheckStatus.FAIL, CheckStatus.WARN)
        and not (r_cau is not None and r_cau.status in (CheckStatus.FAIL, CheckStatus.WARN))
    ):
        causes.append(
            {
                "code": "TDR_PRECURSOR_OR_DISCONTINUITY",
                "severity": "high" if r_tdr.status == CheckStatus.FAIL else "warn",
                "summary": "TDR detected a precursor or impedance discontinuity.",
                "evidence": r_tdr.message,
                "next_actions": [
                    "Inspect launch/via transitions and de-embedding planes in TDR profile.",
                    "Check sweep bandwidth and dielectric dispersion if precursor energy is high.",
                ],
            }
        )

    r_bosma = by_id.get("checks.forensics.bosma_noise")
    if r_bosma is not None and r_bosma.status in (CheckStatus.FAIL, CheckStatus.WARN):
        causes.append(
            {
                "code": "BOSMA_NOISE_EQUILIBRIUM_MISMATCH",
                "severity": "high" if r_bosma.status == CheckStatus.FAIL else "warn",
                "summary": "Passive noise parameters deviate from Bosma thermodynamic equilibrium.",
                "evidence": r_bosma.message,
                "next_actions": [
                    "Verify noise-parameter temperature reference (290 K) and de-embedding loss.",
                ],
            }
        )

    for r_fix in report.results:
        if r_fix.rule_id.startswith("checks.fixture.") and r_fix.status in (
            CheckStatus.FAIL,
            CheckStatus.WARN,
        ):
            causes.append(
                {
                    "code": "FIXTURE_DEEMBED_ANOMALY",
                    "severity": "high" if r_fix.status == CheckStatus.FAIL else "warn",
                    "summary": f"Fixture / calibration check flagged {r_fix.rule_id}.",
                    "evidence": r_fix.message,
                    "next_actions": [
                        r_fix.remediation_hint
                        or "Inspect fixture symmetry, calibration standards, and de-embedding.",
                    ],
                }
            )

    r_ref = by_id.get("checks.forensics.reference_consistency")
    if r_ref is not None and r_ref.status == CheckStatus.FAIL:
        causes.append(
            {
                "code": "MIXED_MODE_REFERENCE_MISMATCH",
                "severity": "high",
                "summary": "Mixed-mode [Reference] violates Z_D = 4*Z_C or pair balance.",
                "evidence": r_ref.message,
                "next_actions": [
                    "Ensure single-ended pair references match and Z_D = 4*Z_C.",
                    "Re-export the Touchstone 2.1 file with consistent [Reference] entries.",
                ],
            }
        )

    r_rec = by_id.get("checks.forensics.reciprocity")
    if r_rec is not None and r_rec.status == CheckStatus.FAIL:
        causes.append(
            {
                "code": "NON_RECIPROCAL_NETWORK",
                "severity": "warn" if detected_active else "high",
                "summary": "Network violates reciprocity (S != S^T).",
                "evidence": r_rec.message,
                "next_actions": [
                    "For active amplifiers, isolators, or circulators, set device.reciprocal: "
                    "false.",
                    "For passive reciprocal structures, inspect port ordering and mesh symmetry.",
                ],
            }
        )

    r_us = by_id.get("checks.undersampling")
    if r_us is not None and r_us.status in (CheckStatus.FAIL, CheckStatus.WARN):
        causes.append(
            {
                "code": "UNDERSAMPLED_HIDDEN_RESONANCE",
                "severity": "high" if r_us.status == CheckStatus.FAIL else "warn",
                "summary": "Sweep grid may skip a sharp resonance or alias phase delay.",
                "evidence": r_us.message,
                "next_actions": [
                    "Refine frequency step around the flagged frequency (use adaptive sweep).",
                ],
            }
        )

    for r in report.results:
        if r.category in ("bound", "bounds") and r.status == CheckStatus.FAIL:
            causes.append(
                {
                    "code": "HARD_PHYSICS_BOUND_VIOLATION",
                    "severity": "high" if r.tier == VerdictTier.HARD_VIOLATION else "warn",
                    "summary": f"Spec exceeds physical bound {r.rule_id}.",
                    "evidence": r.message,
                    "next_actions": [
                        r.remediation_hint or "Relax target spec or revise device topology/volume."
                    ],
                }
            )

    r_arb = by_id.get("checks.arbitration")
    if r_arb is not None and r_arb.status == CheckStatus.FAIL:
        causes.append(
            {
                "code": "DUAL_SOLVER_PORT_DELAY_OR_FLIP",
                "severity": "high",
                "summary": "Primary and secondary solvers diverge beyond tolerance.",
                "evidence": r_arb.message,
                "next_actions": [
                    "Audit port de-embedding planes, mesh convergence, and dielectric models.",
                ],
            }
        )

    spec_fails = [
        r for r in report.results if r.category == "spec" and r.status == CheckStatus.FAIL
    ]
    if spec_fails:
        worst = min(spec_fails, key=lambda x: x.margin if x.margin is not None else 0.0)
        causes.append(
            {
                "code": "MASK_SPEC_MARGIN_DEFICIT",
                "severity": "high",
                "summary": f"{len(spec_fails)} spec mask(s) failed; worst is {worst.rule_id}.",
                "evidence": worst.message,
                "next_actions": [
                    worst.remediation_hint or "Tune geometry/matching to recover worst-band margin."
                ],
            }
        )

    return causes
