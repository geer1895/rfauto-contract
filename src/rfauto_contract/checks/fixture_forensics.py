"""Read-only IEEE Std 370 2x-Thru fixture & de-embedding quality forensics.

Distinguishes fixture over-/under-de-embedding and asymmetry artifacts from
genuine DUT defects without modifying source Touchstone files or enforcing passivity.
"""

from __future__ import annotations

import numpy as np

from rfauto_contract.checks.causality import check_causality
from rfauto_contract.checks.forensics import check_passivity, check_reciprocity
from rfauto_contract.checks.time_domain import compute_tdr_profile
from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, NetworkData
from rfauto_contract.core.renorm import renormalize_network


def check_fixture_2x_thru(
    net: NetworkData,
    *,
    passivity_tol: float = 1e-2,
    reciprocity_tol: float = 2e-2,
    symmetry_tol: float = 0.08,
    half_tdr_tol_ohm: float = 5.0,
    z_ref_ohm: float = 50.0,
) -> CheckResult:
    """Audit an IEEE Std 370 2x-Thru calibration fixture for quality and symmetry."""
    if net.n_ports != 2:
        return CheckResult(
            rule_id="checks.fixture.2x_thru",
            category="forensics",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.OUT_OF_SCOPE,
            message=(
                f"Abstained: IEEE Std 370 2x-Thru requires a 2-port network (got {net.n_ports})."
            ),
        )
    if not net.is_finite or not net.is_freq_strictly_ascending or net.n_freqs < 8:
        return CheckResult(
            rule_id="checks.fixture.2x_thru",
            category="forensics",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.OUT_OF_SCOPE,
            message="Abstained: requires >= 8 finite strictly ascending frequency points.",
        )

    ren = renormalize_network(net, z_ref=z_ref_ohm)
    r_pas = check_passivity(ren, tol=passivity_tol, artifact_origin="vna_measurement")
    r_rec = check_reciprocity(ren, tol=reciprocity_tol, artifact_origin="vna_measurement")
    r_cau = check_causality(ren, mode="warn", is_passive=True, artifact_origin="vna_measurement")

    sym_diff = float(np.max(np.abs(ren.s[:, 0, 0] - ren.s[:, 1, 1])))
    tdr1 = compute_tdr_profile(ren, port=1, z_ref=z_ref_ohm)
    tdr2 = compute_tdr_profile(ren, port=2, z_ref=z_ref_ohm)

    half_t = 0.5 * max(tdr1.est_delay_s, tdr2.est_delay_s)
    if half_t > 0.0:
        half_mask = (tdr1.time_s >= 0.0) & (tdr1.time_s <= half_t)
        half_tdr_diff = (
            float(np.max(np.abs(tdr1.z_ohm[half_mask] - tdr2.z_ohm[half_mask])))
            if np.any(half_mask)
            else 0.0
        )
    else:
        half_tdr_diff = 0.0

    issues: list[str] = []
    fixture_code = "CLEAN"
    tier = VerdictTier.CONDITIONAL_BOUND
    if r_pas.status == CheckStatus.FAIL:
        fixture_code = "FIXTURE_NON_PASSIVE"
        tier = VerdictTier.HARD_VIOLATION
        issues.append(f"passivity violation (sigma_max={r_pas.measured})")
    elif r_rec.status == CheckStatus.FAIL:
        fixture_code = "FIXTURE_NON_RECIPROCAL"
        tier = VerdictTier.HARD_VIOLATION
        issues.append(f"reciprocity violation (max|S-S^T|={r_rec.measured})")
    elif sym_diff > symmetry_tol or half_tdr_diff > half_tdr_tol_ohm:
        fixture_code = "FIXTURE_ASYMMETRY"
        issues.append(
            f"left-right asymmetry (max|S11-S22|={sym_diff:.4f}, "
            f"half-TDR delta={half_tdr_diff:.2f} Ohm)"
        )
    elif r_cau.status in (CheckStatus.FAIL, CheckStatus.WARN):
        fixture_code = "FIXTURE_NON_CAUSAL"
        issues.append(f"causality warning ({r_cau.message})")

    passed = fixture_code == "CLEAN"
    return CheckResult(
        rule_id="checks.fixture.2x_thru",
        category="forensics",
        tier=tier,
        status=CheckStatus.PASS if passed else (
            CheckStatus.FAIL if tier == VerdictTier.HARD_VIOLATION else CheckStatus.WARN
        ),
        measured=round(sym_diff, 6),
        limit=symmetry_tol,
        margin=round(symmetry_tol - sym_diff, 6),
        units="|S11-S22|",
        provenance="IEEE Std 370-2020 2x-Thru fixture quality forensics (read-only).",
        message=(
            f"IEEE 370 2x-Thru fixture [{fixture_code}]: max|S11-S22|={sym_diff:.4f}, "
            f"half-TDR diff={half_tdr_diff:.2f} Ohm."
            + (f" Issues: {'; '.join(issues)}." if issues else "")
        ),
        details={
            "classification": fixture_code,
            "symmetry_max_diff": round(sym_diff, 6),
            "half_tdr_max_diff_ohm": round(half_tdr_diff, 4),
            "passivity_status": r_pas.status.value,
            "reciprocity_status": r_rec.status.value,
            "causality_status": r_cau.status.value,
            "est_delay_ps": round(max(tdr1.est_delay_s, tdr2.est_delay_s) * 1e12, 3),
            "issues": issues,
        },
    )


def check_deembed_quality(
    net: NetworkData,
    *,
    precursor_limit: float = 0.04,
    z_min_physical_ohm: float = 10.0,
    z_max_physical_ohm: float = 180.0,
    launch_step_tol_ohm: float = 15.0,
    symmetry_tol: float = 0.15,
    z_ref_ohm: float = 50.0,
) -> CheckResult:
    """Classify fixture over-/under-de-embedding vs asymmetry vs DUT defect (read-only)."""
    if net.n_ports < 2:
        return CheckResult(
            rule_id="checks.fixture.deembed_quality",
            category="forensics",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.OUT_OF_SCOPE,
            message="Abstained: de-embedding forensics requires at least 2 ports.",
        )
    if not net.is_finite or not net.is_freq_strictly_ascending or net.n_freqs < 8:
        return CheckResult(
            rule_id="checks.fixture.deembed_quality",
            category="forensics",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.OUT_OF_SCOPE,
            message="Abstained: requires >= 8 finite strictly ascending frequency points.",
        )

    ren = renormalize_network(net, z_ref=z_ref_ohm)
    r_pas = check_passivity(ren, artifact_origin="vna_measurement")
    tdr1 = compute_tdr_profile(ren, port=1, z_ref=z_ref_ohm)
    tdr2 = compute_tdr_profile(ren, port=2, z_ref=z_ref_ohm)

    max_prec = max(tdr1.precursor_energy_ratio, tdr2.precursor_energy_ratio)
    sym_diff = float(np.max(np.abs(ren.s[:, 0, 0] - ren.s[:, 1, 1])))
    f_max = float(ren.freq_hz[-1])
    t_launch_hi = max(2.0 / max(f_max, 1.0), 0.10 * max(tdr1.est_delay_s, 1e-12))
    launch_mask = (tdr1.time_s >= 0.0) & (tdr1.time_s <= t_launch_hi)
    z_launch = tdr1.z_ohm[launch_mask] if np.any(launch_mask) else tdr1.z_ohm[tdr1.time_s >= 0.0]
    launch_dev = float(np.max(np.abs(z_launch - z_ref_ohm))) if z_launch.size else 0.0
    early_min_z = float(np.min(z_launch)) if z_launch.size else z_ref_ohm
    z_min_all = min(tdr1.z_min_ohm, tdr2.z_min_ohm)
    z_max_all = max(tdr1.z_max_ohm, tdr2.z_max_ohm)

    issues: list[str] = []
    if max_prec > precursor_limit or early_min_z < z_min_physical_ohm:
        classification = "FIXTURE_OVER_DEEMBED"
        issues.append(
            f"over-de-embedding artifact: precursor={max_prec * 100:.2f}%, "
            f"early Z_min={early_min_z:.1f} Ohm"
        )
    elif sym_diff > symmetry_tol and max_prec <= precursor_limit:
        classification = "FIXTURE_ASYMMETRY"
        issues.append(f"port reflection asymmetry max|S11-S22|={sym_diff:.4f} > {symmetry_tol:.2f}")
    elif launch_dev > launch_step_tol_ohm:
        classification = "FIXTURE_UNDER_DEEMBED"
        issues.append(
            f"residual launch impedance step={launch_dev:.1f} Ohm > {launch_step_tol_ohm:.1f} Ohm"
        )
    elif r_pas.status == CheckStatus.FAIL or z_min_all < z_min_physical_ohm or (
        z_max_all > z_max_physical_ohm
    ):
        classification = "DUT_DEFECT_SUSPECTED"
        issues.append(
            f"passivity={r_pas.status.value}, Z=[{z_min_all:.1f}, {z_max_all:.1f}] Ohm"
        )
    else:
        classification = "CLEAN"

    is_clean = classification == "CLEAN"
    return CheckResult(
        rule_id="checks.fixture.deembed_quality",
        category="forensics",
        tier=VerdictTier.MODEL_BENCHMARK,
        status=CheckStatus.PASS if is_clean else CheckStatus.WARN,
        measured=round(max_prec, 6),
        limit=precursor_limit,
        margin=round(precursor_limit - max_prec, 6),
        units="ratio",
        provenance="IEEE Std 370-2020 de-embedding quality forensics (read-only).",
        message=(
            f"De-embedding audit [{classification}]: precursor={max_prec * 100:.2f}%, "
            f"launch_dev={launch_dev:.1f} Ohm, |S11-S22|={sym_diff:.4f}."
            + (f" Issues: {'; '.join(issues)}." if issues else "")
        ),
        details={
            "classification": classification,
            "precursor_ratio_p1": round(tdr1.precursor_energy_ratio, 6),
            "precursor_ratio_p2": round(tdr2.precursor_energy_ratio, 6),
            "symmetry_max_diff": round(sym_diff, 6),
            "launch_z_dev_ohm": round(launch_dev, 4),
            "early_z_min_ohm": round(early_min_z, 4),
            "z_min_ohm": round(z_min_all, 4),
            "z_max_ohm": round(z_max_all, 4),
            "passivity_status": r_pas.status.value,
            "issues": issues,
        },
    )
