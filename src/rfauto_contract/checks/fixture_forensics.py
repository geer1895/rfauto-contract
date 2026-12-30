"""Read-only diagnostic fixture & de-embedding quality forensics (inspired by IEEE Std 370).

Distinguishes fixture over-/under-de-embedding and asymmetry artifacts from genuine DUT
defects using passivity, reciprocity, causality, symmetry, and TDR checks without modifying
source Touchstone files or silently enforcing passivity. Note: this is a lightweight
read-only diagnostic auditor, NOT a full certified IEEE Std 370-2020 Annex A/B/C
error-box extraction or ZC-de-embedding engine.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from rfauto_contract.checks.causality import check_causality
from rfauto_contract.checks.forensics import check_passivity, check_reciprocity
from rfauto_contract.checks.time_domain import compute_tdr_profile, localize_tdr_fault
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
    min_thru_s21_db: float = -10.0,
    max_abs_rho: float = 0.5,
    z_min_ohm: float = 10.0,
    z_max_ohm: float = 180.0,
    z_ref_ohm: float = 50.0,
    eps_eff: float | None = None,
    differential_pairs: list[tuple[int, int]] | None = None,
    scd21_limit_db: float = -25.0,
) -> CheckResult:
    """Audit an IEEE Std 370 2x-Thru fixture (2-port single-ended or 4-port differential)."""
    if net.n_ports == 4:
        return _check_fixture_2x_thru_diff_4p(
            net,
            passivity_tol=passivity_tol,
            reciprocity_tol=reciprocity_tol,
            symmetry_tol=symmetry_tol,
            half_tdr_tol_ohm=half_tdr_tol_ohm,
            min_thru_s21_db=min_thru_s21_db,
            max_abs_rho=max_abs_rho,
            z_min_ohm=z_min_ohm,
            z_max_ohm=z_max_ohm,
            z_ref_ohm=z_ref_ohm,
            eps_eff=eps_eff,
            differential_pairs=differential_pairs or [(1, 2), (3, 4)],
            scd21_limit_db=scd21_limit_db,
        )
    if net.n_ports != 2:
        return CheckResult(
            rule_id="checks.fixture.2x_thru",
            category="forensics",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.OUT_OF_SCOPE,
            message=(
                "Abstained: IEEE Std 370 2x-Thru requires a 2-port single-ended or "
                f"4-port differential network (got {net.n_ports})."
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

    # Round-trip TDR midpoint for a symmetric 2x-Thru fixture equals one-way delay tau.
    half_t = max(tdr1.est_delay_s, tdr2.est_delay_s)
    if half_t > 0.0:
        half_mask = (tdr1.time_s >= 0.0) & (tdr1.time_s <= half_t)
        half_tdr_diff = (
            float(np.max(np.abs(tdr1.z_ohm[half_mask] - tdr2.z_ohm[half_mask])))
            if np.any(half_mask)
            else 0.0
        )
    else:
        half_tdr_diff = 0.0

    fault_loc1 = localize_tdr_fault(tdr1, z_ref=z_ref_ohm, eps_eff=eps_eff)
    fault_loc2 = localize_tdr_fault(tdr2, z_ref=z_ref_ohm, eps_eff=eps_eff)
    med_s21_db = float(np.median(20.0 * np.log10(np.maximum(np.abs(ren.s[:, 1, 0]), 1e-12))))

    issues: list[str] = []
    fixture_code = "CLEAN"
    tier = VerdictTier.CONDITIONAL_BOUND
    status = CheckStatus.PASS
    if r_pas.status == CheckStatus.FAIL:
        fixture_code = "FIXTURE_NON_PASSIVE"
        tier = VerdictTier.HARD_VIOLATION
        status = CheckStatus.FAIL
        issues.append(f"passivity violation (sigma_max={r_pas.measured})")
    if r_rec.status == CheckStatus.FAIL:
        if fixture_code == "CLEAN":
            fixture_code = "FIXTURE_NON_RECIPROCAL"
            tier = VerdictTier.HARD_VIOLATION
            status = CheckStatus.FAIL
        issues.append(f"reciprocity violation (max|S-S^T|={r_rec.measured})")
    port_faults: list[str] = []
    for p_label, fl in (("P1", fault_loc1), ("P2", fault_loc2)):
        pol = str(fl.get("polarity", ""))
        raw_rho = fl.get("peak_rho")
        raw_z = fl.get("peak_z_ohm")
        p_rho = float(raw_rho) if isinstance(raw_rho, (int, float)) else 0.0
        p_z = float(raw_z) if isinstance(raw_z, (int, float)) else z_ref_ohm
        if (
            pol in ("short", "open")
            or abs(p_rho) > max_abs_rho
            or p_z < z_min_ohm
            or p_z > z_max_ohm
        ):
            port_faults.append(f"{p_label}({pol}, rho={p_rho:.3f}, Z={p_z:.1f} Ohm)")
    if port_faults:
        if status != CheckStatus.FAIL:
            fixture_code = "FIXTURE_SHORT_OR_OPEN"
            tier = VerdictTier.CONDITIONAL_BOUND
            status = CheckStatus.FAIL
        issues.append("short/open/impedance fault: " + ", ".join(port_faults))
    if med_s21_db < min_thru_s21_db:
        if status != CheckStatus.FAIL:
            fixture_code = "FIXTURE_THRU_FAULT"
            tier = VerdictTier.CONDITIONAL_BOUND
            status = CheckStatus.FAIL
        issues.append(f"low thru median|S21|={med_s21_db:.2f} dB < {min_thru_s21_db:.2f} dB")
    if sym_diff > symmetry_tol or half_tdr_diff > half_tdr_tol_ohm:
        if fixture_code == "CLEAN":
            fixture_code = "FIXTURE_ASYMMETRY"
            status = CheckStatus.WARN
        issues.append(
            f"left-right asymmetry (max|S11-S22|={sym_diff:.4f}, "
            f"half-TDR delta={half_tdr_diff:.2f} Ohm)"
        )
    if r_cau.status in (CheckStatus.FAIL, CheckStatus.WARN):
        if fixture_code == "CLEAN":
            fixture_code = "FIXTURE_NON_CAUSAL"
            status = CheckStatus.WARN
        issues.append(f"causality warning ({r_cau.message})")

    return CheckResult(
        rule_id="checks.fixture.2x_thru",
        category="forensics",
        tier=tier,
        status=status,
        measured=round(sym_diff, 6),
        limit=symmetry_tol,
        margin=round(symmetry_tol - sym_diff, 6),
        units="|S11-S22|",
        provenance="IEEE Std 370-inspired 2x-Thru diagnostic checks (not Annex A/B/C extraction).",
        message=(
            f"IEEE 370 2x-Thru fixture [{fixture_code}]: max|S11-S22|={sym_diff:.4f}, "
            f"half-TDR diff={half_tdr_diff:.2f} Ohm, median|S21|={med_s21_db:.2f} dB."
            + (f" Issues: {'; '.join(issues)}." if issues else "")
        ),
        details={
            "classification": fixture_code,
            "symmetry_max_diff": round(sym_diff, 6),
            "half_tdr_max_diff_ohm": round(half_tdr_diff, 4),
            "median_s21_db": round(med_s21_db, 4),
            "passivity_status": r_pas.status.value,
            "reciprocity_status": r_rec.status.value,
            "causality_status": r_cau.status.value,
            "est_delay_ps": round(max(tdr1.est_delay_s, tdr2.est_delay_s) * 1e12, 3),
            "fault_localization": fault_loc1,
            "fault_localization_port2": fault_loc2,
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
    eps_eff: float | None = None,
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
    tier = VerdictTier.MODEL_BENCHMARK
    status = CheckStatus.PASS
    if max_prec > precursor_limit or early_min_z < z_min_physical_ohm:
        classification = "FIXTURE_OVER_DEEMBED"
        status = CheckStatus.WARN
        issues.append(
            f"over-de-embedding artifact: precursor={max_prec * 100:.2f}%, "
            f"early Z_min={early_min_z:.1f} Ohm"
        )
    elif sym_diff > symmetry_tol and max_prec <= precursor_limit:
        classification = "FIXTURE_ASYMMETRY"
        status = CheckStatus.WARN
        issues.append(f"port reflection asymmetry max|S11-S22|={sym_diff:.4f} > {symmetry_tol:.2f}")
    elif launch_dev > launch_step_tol_ohm:
        classification = "FIXTURE_UNDER_DEEMBED"
        status = CheckStatus.WARN
        issues.append(
            f"residual launch impedance step={launch_dev:.1f} Ohm > {launch_step_tol_ohm:.1f} Ohm"
        )
    elif r_pas.status == CheckStatus.FAIL or z_min_all < z_min_physical_ohm or (
        z_max_all > z_max_physical_ohm
    ):
        classification = "DUT_DEFECT_SUSPECTED"
        status = CheckStatus.WARN
        issues.append(
            f"passivity={r_pas.status.value}, Z=[{z_min_all:.1f}, {z_max_all:.1f}] Ohm"
        )
    else:
        classification = "CLEAN"

    if r_pas.status == CheckStatus.FAIL:
        tier = VerdictTier.HARD_VIOLATION
        status = CheckStatus.FAIL
        pas_msg = f"passivity violation (sigma_max={r_pas.measured})"
        if pas_msg not in "; ".join(issues) and f"passivity={r_pas.status.value}" not in "; ".join(
            issues
        ):
            issues.insert(0, pas_msg)

    return CheckResult(
        rule_id="checks.fixture.deembed_quality",
        category="forensics",
        tier=tier,
        status=status,
        measured=round(max_prec, 6),
        limit=precursor_limit,
        margin=round(precursor_limit - max_prec, 6),
        units="ratio",
        provenance="IEEE Std 370-inspired de-embedding diagnostic checks (read-only).",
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
            "fault_localization": localize_tdr_fault(tdr1, z_ref=z_ref_ohm, eps_eff=eps_eff),
            "issues": issues,
        },
    )


def check_fixture_1x_reflect(
    net: NetworkData,
    *,
    port: int = 1,
    fixture_kind: str = "auto",
    passivity_tol: float = 1e-2,
    max_one_way_loss_db: float = 6.0,
    precursor_limit: float = 0.05,
    phase_tol_deg: float = 35.0,
    z_ref_ohm: float = 50.0,
    eps_eff: float | None = None,
) -> CheckResult:
    """Audit an IEEE Std 370 1x-Reflect (Open / Short) fixture without mutating source data."""
    if net.n_ports < 1 or not (1 <= port <= net.n_ports):
        return CheckResult(
            rule_id="checks.fixture.1x_reflect",
            category="forensics",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.OUT_OF_SCOPE,
            message=(
                f"Abstained: IEEE Std 370 1x-Reflect requires valid port in [1, {net.n_ports}]."
            ),
        )
    if not net.is_finite or not net.is_freq_strictly_ascending or net.n_freqs < 8:
        return CheckResult(
            rule_id="checks.fixture.1x_reflect",
            category="forensics",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.OUT_OF_SCOPE,
            message="Abstained: requires >= 8 finite strictly ascending frequency points.",
        )

    ren_full = renormalize_network(net, z_ref=z_ref_ohm)
    s11 = ren_full.s[:, port - 1, port - 1]
    net_1p = NetworkData(
        freq_hz=ren_full.freq_hz,
        s=s11[:, None, None],
        z0=np.array([z_ref_ohm + 0j], dtype=np.complex128),
        name=f"{net.name}_p{port}",
    )

    sigma_max = float(np.max(np.abs(s11)))
    if sigma_max > 1.0 + passivity_tol:
        worst_idx = int(np.argmax(np.abs(s11)))
        return CheckResult(
            rule_id="checks.fixture.1x_reflect",
            category="forensics",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.FAIL,
            measured=round(sigma_max, 6),
            limit=1.0 + passivity_tol,
            margin=round((1.0 + passivity_tol) - sigma_max, 6),
            units="|S11|",
            worst_freq_hz=float(ren_full.freq_hz[worst_idx]),
            provenance="IEEE Std 370-inspired 1x-Reflect diagnostic checks (read-only).",
            message=(
                f"HARD_VIOLATION: 1x-Reflect fixture violates passivity "
                f"(max|S{port}{port}|={sigma_max:.6f} > {1.0 + passivity_tol:.4f}); "
                "refusing silent passivity enforcement."
            ),
            details={"classification": "FIXTURE_NON_PASSIVE", "sigma_max": round(sigma_max, 6)},
        )

    med_s11_lin = float(np.median(np.abs(s11)))
    if med_s11_lin < 0.5 or bool(np.allclose(s11, 0.0)):
        return CheckResult(
            rule_id="checks.fixture.1x_reflect",
            category="forensics",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.FAIL,
            measured=round(med_s11_lin, 6),
            limit=0.5,
            margin=round(med_s11_lin - 0.5, 6),
            units="|S11|",
            provenance="IEEE Std 370-inspired 1x-Reflect diagnostic checks (read-only).",
            message=(
                f"IEEE 370 1x-Reflect [FIXTURE_LOW_REFLECTIVITY]: "
                f"median|S{port}{port}|={med_s11_lin:.4f} < 0.50 (matched/absorptive or zero)."
            ),
            details={
                "classification": "FIXTURE_LOW_REFLECTIVITY",
                "median_s11_mag": round(med_s11_lin, 6),
                "sigma_max": round(sigma_max, 6),
            },
        )

    one_way_loss_db = -0.5 * 20.0 * np.log10(np.maximum(np.abs(s11), 1e-12))
    med_one_way_loss = float(np.median(one_way_loss_db))
    tdr = compute_tdr_profile(net_1p, port=1, z_ref=z_ref_ohm)

    # Estimate round-trip delay from unwrapped phase slope (tau_rt = -d(phi)/d(omega)).
    phase = np.unwrap(np.angle(s11))
    omega = 2.0 * np.pi * ren_full.freq_hz
    f_min_hz = float(ren_full.freq_hz[0])
    f_max_hz = float(ren_full.freq_hz[-1])
    dc_gap_ratio = f_min_hz / max(f_max_hz, 1.0)
    se_intercept_deg = 0.0
    if omega.size >= 2 and float(omega[-1] - omega[0]) > 0.0:
        slope, intercept = np.polyfit(omega, phase, 1)
        tau_rt = max(0.0, float(-slope))
        if omega.size >= 3:
            resid = phase - (slope * omega + intercept)
            s_err2 = float(np.sum(resid * resid)) / max(1, omega.size - 2)
            w_mean = float(np.mean(omega))
            s_xx = float(np.sum((omega - w_mean) ** 2))
            if s_xx > 0.0:
                se_int_rad = math.sqrt(
                    max(0.0, s_err2 * (1.0 / omega.size + (w_mean * w_mean) / s_xx))
                )
                se_intercept_deg = math.degrees(se_int_rad)
    else:
        tau_rt = 0.0
        intercept = float(phase[0])

    # Band-limited f=0 extrapolation guard: when sweep starts far from DC and linear-fit
    # uncertainty at f=0 exceeds 15 deg, DC phase sign cannot be reliably inferred.
    dc_phase_ambiguous = dc_gap_ratio > 0.15 and se_intercept_deg > 15.0

    # Wrap de-embedded DC phase into (-180, 180] deg.
    dc_phase_deg = float((np.degrees(intercept) + 180.0) % 360.0 - 180.0)
    dev_open = abs((dc_phase_deg + 180.0) % 360.0 - 180.0)
    dev_short = abs((dc_phase_deg - 180.0 + 180.0) % 360.0 - 180.0)
    kind_norm = fixture_kind.strip().lower()
    if kind_norm == "auto":
        detected_kind = "open" if dev_open <= dev_short else "short"
        phase_dev_deg = min(dev_open, dev_short)
    elif kind_norm == "open":
        detected_kind = "open"
        phase_dev_deg = dev_open
    elif kind_norm == "short":
        detected_kind = "short"
        phase_dev_deg = dev_short
    else:
        raise ValueError(f"Unsupported fixture_kind: {fixture_kind!r} (auto | open | short).")

    issues: list[str] = []
    classification = "CLEAN"
    if tdr.precursor_energy_ratio > precursor_limit:
        classification = "FIXTURE_NON_CAUSAL"
        issues.append(
            f"causal precursor energy={tdr.precursor_energy_ratio * 100:.2f}% "
            f"> {precursor_limit * 100:.2f}%"
        )
    if not dc_phase_ambiguous and phase_dev_deg > phase_tol_deg:
        if classification == "CLEAN":
            classification = "FIXTURE_PHASE_SIGN_MISMATCH"
        issues.append(
            f"de-embedded phase {dc_phase_deg:.1f} deg deviates from {detected_kind} "
            f"by {phase_dev_deg:.1f} deg > {phase_tol_deg:.1f} deg"
        )
    if med_one_way_loss > max_one_way_loss_db:
        classification = "FIXTURE_EXCESS_LOSS" if classification == "CLEAN" else classification
        issues.append(
            f"median one-way loss {med_one_way_loss:.2f} dB > {max_one_way_loss_db:.2f} dB"
        )

    is_clean = classification == "CLEAN"
    return CheckResult(
        rule_id="checks.fixture.1x_reflect",
        category="forensics",
        tier=VerdictTier.CONDITIONAL_BOUND,
        status=CheckStatus.PASS if is_clean else CheckStatus.WARN,
        measured=round(med_one_way_loss, 4),
        limit=max_one_way_loss_db,
        margin=round(max_one_way_loss_db - med_one_way_loss, 4),
        units="dB",
        provenance="IEEE Std 370-inspired 1x-Reflect diagnostic checks (read-only).",
        message=(
            f"IEEE 370 1x-Reflect [{classification}] ({detected_kind}): "
            f"one-way loss={med_one_way_loss:.2f} dB, tau_rt={tau_rt * 1e12:.2f} ps, "
            f"DC phase={dc_phase_deg:.1f} deg, precursor={tdr.precursor_energy_ratio * 100:.2f}%."
            + (f" Issues: {'; '.join(issues)}." if issues else "")
        ),
        details={
            "classification": classification,
            "detected_kind": detected_kind,
            "sigma_max": round(sigma_max, 6),
            "median_one_way_loss_db": round(med_one_way_loss, 4),
            "round_trip_delay_ps": round(tau_rt * 1e12, 3),
            "tdr_delay_ps": round(tdr.est_delay_s * 1e12, 3),
            "dc_phase_deg": round(dc_phase_deg, 3),
            "dc_phase_ambiguous": dc_phase_ambiguous,
            "dc_intercept_se_deg": round(se_intercept_deg, 3),
            "phase_deviation_deg": round(phase_dev_deg, 3),
            "precursor_ratio": round(tdr.precursor_energy_ratio, 6),
            "fault_localization": localize_tdr_fault(tdr, z_ref=z_ref_ohm, eps_eff=eps_eff),
            "issues": issues,
        },
    )


def check_fixture_4n(
    net: NetworkData,
    *,
    passivity_tol: float = 1e-2,
    reciprocity_tol: float = 2e-2,
    scd21_limit_db: float = -20.0,
    skew_limit_ps: float = 10.0,
    min_sdd21_db: float = -10.0,
    z_ref_ohm: float = 50.0,
    differential_pairs: list[tuple[int, int]] | None = None,
) -> CheckResult:
    """Audit an IEEE Std 370 4N (4-port differential) fixture via mixed-mode conversion & skew."""
    from rfauto_contract.io.touchstone21 import build_mixed_mode_transform

    if net.n_ports != 4:
        return CheckResult(
            rule_id="checks.fixture.4n",
            category="forensics",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.OUT_OF_SCOPE,
            message=f"Abstained: IEEE Std 370 4N requires a 4-port network (got {net.n_ports}).",
        )
    if not net.is_finite or not net.is_freq_strictly_ascending or net.n_freqs < 8:
        return CheckResult(
            rule_id="checks.fixture.4n",
            category="forensics",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.OUT_OF_SCOPE,
            message="Abstained: requires >= 8 finite strictly ascending frequency points.",
        )

    pairs = differential_pairs or [(1, 2), (3, 4)]
    if len(pairs) != 2 or len({p for pair in pairs for p in pair}) != 4:
        raise ValueError(
            f"IEEE 370 4N requires 2 disjoint port pairs covering ports 1..4, got {pairs!r}."
        )
    (pa_p, pa_n), (pb_p, pb_n) = pairs
    mm_tokens = [f"D{pa_p},{pa_n}", f"D{pb_p},{pb_n}", f"C{pa_p},{pa_n}", f"C{pb_p},{pb_n}"]

    ren = renormalize_network(net, z_ref=z_ref_ohm)
    r_pas = check_passivity(ren, tol=passivity_tol, artifact_origin="vna_measurement")
    r_rec = check_reciprocity(ren, tol=reciprocity_tol, artifact_origin="vna_measurement")

    m_mat = build_mixed_mode_transform(mm_tokens, 4)
    s_mm = m_mat[None, :, :] @ ren.s @ m_mat.conj().T[None, :, :]

    sdd21_db = 20.0 * np.log10(np.maximum(np.abs(s_mm[:, 1, 0]), 1e-12))
    scc21_db = 20.0 * np.log10(np.maximum(np.abs(s_mm[:, 3, 2]), 1e-12))
    scd21_arr = np.abs(s_mm[:, 3, 0])
    scd21_db = 20.0 * np.log10(np.maximum(scd21_arr, 1e-12))
    sdc21_db = 20.0 * np.log10(np.maximum(np.abs(s_mm[:, 1, 2]), 1e-12))
    worst_scd_idx = int(np.argmax(scd21_db))
    max_scd21_db = float(scd21_db[worst_scd_idx])

    # Estimate intra-pair skew (ps) between paired thru paths (pa_p->pb_p vs pa_n->pb_n).
    omega = 2.0 * np.pi * ren.freq_hz
    span = float(omega[-1] - omega[0])
    if span > 0.0:
        sl_p = float(np.polyfit(omega, np.unwrap(np.angle(ren.s[:, pb_p - 1, pa_p - 1])), 1)[0])
        sl_n = float(np.polyfit(omega, np.unwrap(np.angle(ren.s[:, pb_n - 1, pa_n - 1])), 1)[0])
        skew_ps = abs(-sl_p - (-sl_n)) * 1e12
    else:
        skew_ps = 0.0

    med_sdd21_db = float(np.median(sdd21_db))
    issues: list[str] = []
    tier = VerdictTier.CONDITIONAL_BOUND
    classification = "CLEAN"
    status = CheckStatus.PASS
    if r_pas.status == CheckStatus.FAIL:
        classification = "FIXTURE_NON_PASSIVE"
        tier = VerdictTier.HARD_VIOLATION
        status = CheckStatus.FAIL
        issues.append(f"4-port passivity violation (sigma_max={r_pas.measured})")
    elif r_rec.status == CheckStatus.FAIL:
        classification = "FIXTURE_NON_RECIPROCAL"
        tier = VerdictTier.HARD_VIOLATION
        status = CheckStatus.FAIL
        issues.append(f"4-port reciprocity violation (max|S-S^T|={r_rec.measured})")
    else:
        if med_sdd21_db < min_sdd21_db:
            classification = "FIXTURE_THRU_FAULT"
            status = CheckStatus.FAIL
            issues.append(f"median|SDD21|={med_sdd21_db:.2f} dB < {min_sdd21_db:.2f} dB")
        if max_scd21_db > scd21_limit_db:
            if classification == "CLEAN":
                classification = "FIXTURE_MODE_CONVERSION_EXCESS"
                status = CheckStatus.WARN
            issues.append(f"max|SCD21|={max_scd21_db:.2f} dB > {scd21_limit_db:.2f} dB")
        if skew_ps > skew_limit_ps:
            if classification == "CLEAN":
                classification = "FIXTURE_INTRA_PAIR_SKEW"
                status = CheckStatus.WARN
            issues.append(f"intra-pair skew={skew_ps:.2f} ps > {skew_limit_ps:.2f} ps")

    return CheckResult(
        rule_id="checks.fixture.4n",
        category="forensics",
        tier=tier,
        status=status,
        measured=round(max_scd21_db, 4),
        limit=scd21_limit_db,
        margin=round(scd21_limit_db - max_scd21_db, 4),
        units="dB",
        worst_freq_hz=float(ren.freq_hz[worst_scd_idx]),
        provenance="IEEE Std 370-inspired 4N differential diagnostic checks (read-only).",
        message=(
            f"IEEE 370 4N [{classification}]: max|SCD21|={max_scd21_db:.2f} dB, "
            f"skew={skew_ps:.2f} ps, passivity={r_pas.status.value}, "
            f"reciprocity={r_rec.status.value}."
            + (f" Issues: {'; '.join(issues)}." if issues else "")
        ),
        details={
            "classification": classification,
            "max_scd21_db": round(max_scd21_db, 4),
            "max_sdc21_db": round(float(np.max(sdc21_db)), 4),
            "min_sdd21_db": round(float(np.min(sdd21_db)), 4),
            "median_sdd21_db": round(med_sdd21_db, 4),
            "min_scc21_db": round(float(np.min(scc21_db)), 4),
            "intra_pair_skew_ps": round(skew_ps, 4),
            "differential_pairs": [list(p) for p in pairs],
            "passivity_status": r_pas.status.value,
            "reciprocity_status": r_rec.status.value,
            "issues": issues,
        },
    )


def _check_fixture_2x_thru_diff_4p(
    net: NetworkData,
    *,
    passivity_tol: float,
    reciprocity_tol: float,
    symmetry_tol: float,
    half_tdr_tol_ohm: float,
    min_thru_s21_db: float,
    max_abs_rho: float,
    z_min_ohm: float,
    z_max_ohm: float,
    z_ref_ohm: float,
    eps_eff: float | None,
    differential_pairs: list[tuple[int, int]],
    scd21_limit_db: float,
) -> CheckResult:
    """Audit a 4-port differential IEEE Std 370 2x-Thru fixture via DD/CC/CD blocks."""
    from rfauto_contract.checks.mask_assertions import compute_mixed_mode_s

    if not net.is_finite or not net.is_freq_strictly_ascending or net.n_freqs < 8:
        return CheckResult(
            rule_id="checks.fixture.2x_thru",
            category="forensics",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.OUT_OF_SCOPE,
            message="Abstained: requires >= 8 finite strictly ascending frequency points.",
        )
    ren = renormalize_network(net, z_ref=z_ref_ohm)
    s_mm = compute_mixed_mode_s(ren.s, differential_pairs)
    z_dd_ohm = 2.0 * z_ref_ohm
    z_cc_ohm = 0.5 * z_ref_ohm
    z0_dd = np.full(2, complex(z_dd_ohm, 0.0), dtype=np.complex128)
    z0_cc = np.full(2, complex(z_cc_ohm, 0.0), dtype=np.complex128)
    dd_net = NetworkData(freq_hz=ren.freq_hz, s=s_mm[:, :2, :2], z0=z0_dd, name="dd_2x_thru")
    cc_net = NetworkData(freq_hz=ren.freq_hz, s=s_mm[:, 2:, 2:], z0=z0_cc, name="cc_2x_thru")
    r_dd = check_fixture_2x_thru(
        dd_net,
        passivity_tol=passivity_tol,
        reciprocity_tol=reciprocity_tol,
        symmetry_tol=symmetry_tol,
        half_tdr_tol_ohm=half_tdr_tol_ohm,
        min_thru_s21_db=min_thru_s21_db,
        max_abs_rho=max_abs_rho,
        z_min_ohm=z_min_ohm,
        z_max_ohm=z_max_ohm,
        z_ref_ohm=z_dd_ohm,
        eps_eff=eps_eff,
    )
    r_cc = check_fixture_2x_thru(
        cc_net,
        passivity_tol=passivity_tol,
        reciprocity_tol=reciprocity_tol,
        symmetry_tol=symmetry_tol,
        half_tdr_tol_ohm=half_tdr_tol_ohm,
        min_thru_s21_db=min_thru_s21_db,
        max_abs_rho=max_abs_rho,
        z_min_ohm=z_min_ohm,
        z_max_ohm=z_max_ohm,
        z_ref_ohm=z_cc_ohm,
        eps_eff=eps_eff,
    )
    scd21_db = 20.0 * np.log10(np.maximum(np.abs(s_mm[:, 3, 0]), 1e-15))
    max_scd21_db = float(np.max(scd21_db))
    issues: list[str] = []
    if r_dd.status != CheckStatus.PASS:
        issues.append(f"DD: {r_dd.details.get('classification', r_dd.status.value)}")
    if r_cc.status != CheckStatus.PASS:
        issues.append(f"CC: {r_cc.details.get('classification', r_cc.status.value)}")
    if max_scd21_db > scd21_limit_db:
        issues.append(f"mode conversion max|SCD21|={max_scd21_db:.2f} dB > {scd21_limit_db:.2f} dB")

    has_hard = r_dd.tier == VerdictTier.HARD_VIOLATION and r_dd.status == CheckStatus.FAIL
    has_hard = has_hard or (
        r_cc.tier == VerdictTier.HARD_VIOLATION and r_cc.status == CheckStatus.FAIL
    )
    has_fail = r_dd.status == CheckStatus.FAIL or r_cc.status == CheckStatus.FAIL
    status = (
        CheckStatus.PASS
        if not issues
        else (CheckStatus.FAIL if (has_hard or has_fail) else CheckStatus.WARN)
    )
    classification = (
        "CLEAN"
        if not issues
        else (
            "FIXTURE_HARD_VIOLATION"
            if has_hard
            else ("FIXTURE_DIFF_FAULT" if has_fail else "FIXTURE_DIFF_DEGRADED")
        )
    )
    worst_sym = max(float(r_dd.measured or 0.0), float(r_cc.measured or 0.0))
    return CheckResult(
        rule_id="checks.fixture.2x_thru",
        category="forensics",
        tier=VerdictTier.HARD_VIOLATION if has_hard else VerdictTier.CONDITIONAL_BOUND,
        status=status,
        measured=round(worst_sym, 6),
        limit=symmetry_tol,
        margin=round(symmetry_tol - worst_sym, 6),
        units="|S11-S22|",
        provenance="IEEE Std 370-inspired 4-port differential 2x-Thru diagnostics (DD/CC/CD).",
        message=(
            f"IEEE 370 4P diff 2x-Thru [{classification}]: "
            f"DD={r_dd.details.get('classification')}, CC={r_cc.details.get('classification')}, "
            f"max|SCD21|={max_scd21_db:.2f} dB."
            + (f" Issues: {'; '.join(issues)}." if issues else "")
        ),
        details={
            "classification": classification,
            "mode": "4p_differential",
            "differential_pairs": [list(p) for p in differential_pairs],
            "dd_result": r_dd.details,
            "cc_result": r_cc.details,
            "max_scd21_db": round(max_scd21_db, 4),
            "scd21_limit_db": scd21_limit_db,
            "issues": issues,
        },
    )


def check_trl_kit(
    thru_net: NetworkData,
    reflect_net: NetworkData,
    line_net: NetworkData,
    *,
    singularity_margin_deg: float = 20.0,
    min_reflect_mag: float = 0.80,
    max_thru_il_db: float = 3.0,
    z_ref_ohm: float = 50.0,
) -> CheckResult:
    """Audit a 3-standard TRL calibration kit (Thru, Reflect, Line) read-only.

    Checks passivity/reciprocity on all standards, Thru loss/match, Reflect magnitude,
    and Line electrical-length phase singularity proximity to 0/180 deg (Engen & Hoer 1979).
    """
    rule_id = "checks.fixture.trl_kit"
    for p_name, p_val in (
        ("singularity_margin_deg", singularity_margin_deg),
        ("min_reflect_mag", min_reflect_mag),
        ("max_thru_il_db", max_thru_il_db),
        ("z_ref_ohm", z_ref_ohm),
    ):
        if not math.isfinite(float(p_val)):
            raise ValueError(f"{p_name} must be finite, got {p_val!r}.")
    if z_ref_ohm <= 0.0:
        raise ValueError(f"z_ref_ohm must be > 0, got {z_ref_ohm!r}.")
    for label, net in (("thru", thru_net), ("reflect", reflect_net), ("line", line_net)):
        if not net.is_finite or not net.is_freq_strictly_ascending or net.n_freqs < 2:
            return CheckResult(
                rule_id=rule_id,
                category="forensics",
                tier=VerdictTier.CONDITIONAL_BOUND,
                status=CheckStatus.OUT_OF_SCOPE,
                message=f"Abstained: TRL {label} standard lacks valid finite ascending sweep.",
            )
    if thru_net.n_ports != 2 or line_net.n_ports != 2:
        return CheckResult(
            rule_id=rule_id,
            category="forensics",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.OUT_OF_SCOPE,
            message="Abstained: TRL Thru and Line standards must be 2-port networks.",
        )

    ren_t = renormalize_network(thru_net, z_ref=z_ref_ohm)
    ren_r = renormalize_network(reflect_net, z_ref=z_ref_ohm)
    ren_l = renormalize_network(line_net, z_ref=z_ref_ohm)

    f_ov_lo = max(float(ren_t.freq_hz[0]), float(ren_l.freq_hz[0]))
    f_ov_hi = min(float(ren_t.freq_hz[-1]), float(ren_l.freq_hz[-1]))
    if f_ov_hi <= f_ov_lo:
        return CheckResult(
            rule_id=rule_id,
            category="forensics",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.OUT_OF_SCOPE,
            message="Abstained: TRL Thru and Line frequency spans do not overlap.",
        )

    issues: list[str] = []
    has_hard = False
    for label, net in (("thru", ren_t), ("reflect", ren_r), ("line", ren_l)):
        rp = check_passivity(net, artifact_origin="vna_measurement", z_ref_ohm=z_ref_ohm)
        if rp.status == CheckStatus.FAIL:
            has_hard = True
            issues.append(f"{label} passivity fail (sigma_max={rp.measured:.4f})")
        if net.n_ports >= 2:
            rr = check_reciprocity(net, artifact_origin="vna_measurement", z_ref_ohm=z_ref_ohm)
            if rr.status == CheckStatus.FAIL:
                has_hard = True
                issues.append(f"{label} reciprocity fail (max|S-S^T|={rr.measured:.4f})")

    # Thru loss & match check
    thru_il_db = float(-np.min(20.0 * np.log10(np.maximum(np.abs(ren_t.s[:, 1, 0]), 1e-15))))
    if thru_il_db > max_thru_il_db:
        issues.append(f"thru max IL={thru_il_db:.2f} dB > {max_thru_il_db:.2f} dB")
    thru_max_match = float(
        max(np.max(np.abs(ren_t.s[:, 0, 0])), np.max(np.abs(ren_t.s[:, 1, 1])))
    )
    if thru_max_match > 0.3162:  # -10 dB return loss
        thru_rl_db = -20.0 * math.log10(max(thru_max_match, 1e-12))
        issues.append(f"thru poor match (min RL={thru_rl_db:.2f} dB < 10.0 dB)")
    line_max_match = float(
        max(np.max(np.abs(ren_l.s[:, 0, 0])), np.max(np.abs(ren_l.s[:, 1, 1])))
    )
    if line_max_match > 0.3162:
        line_rl_db = -20.0 * math.log10(max(line_max_match, 1e-12))
        issues.append(f"line poor match (min RL={line_rl_db:.2f} dB < 10.0 dB)")

    # Reflect strength check
    refl_mag = np.abs(ren_r.s[:, 0, 0])
    min_refl = float(np.min(refl_mag))
    if min_refl < min_reflect_mag:
        issues.append(f"reflect min|S11|={min_refl:.3f} < {min_reflect_mag:.2f}")

    # Line electrical-length phase relative to Thru (modulo 180 deg)
    # Match line phase onto Thru frequency grid strictly within overlap [f_ov_lo, f_ov_hi]
    # using unwrapped polar (mag, phase) interpolation to avoid chord phase distortion.
    l_mask = (ren_l.freq_hz >= f_ov_lo) & (ren_l.freq_hz <= f_ov_hi)
    l_freqs = ren_l.freq_hz[l_mask]
    if l_freqs.size < 2:
        return CheckResult(
            rule_id=rule_id,
            category="forensics",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.OUT_OF_SCOPE,
            message=(
                f"Abstained: TRL overlap has only {l_freqs.size} sample(s) "
                "(requires >= 2 for reliable phase-margin audit)."
            ),
        )
    l_s21 = ren_l.s[l_mask, 1, 0]
    t_s21 = ren_t.s[:, 1, 0]
    t_mag_on_l = np.interp(l_freqs, ren_t.freq_hz, np.abs(t_s21))
    t_ph_on_l = np.interp(l_freqs, ren_t.freq_hz, np.unwrap(np.angle(t_s21)))
    t_s21_on_l = t_mag_on_l * np.exp(1j * t_ph_on_l)
    rel_phase_rad = np.unwrap(np.angle(l_s21 * np.conj(t_s21_on_l)))
    phase_mod_deg = np.abs(np.degrees(rel_phase_rad)) % 180.0
    dist_sing_deg = np.minimum(phase_mod_deg, 180.0 - phase_mod_deg)
    min_dist_idx = int(np.argmin(dist_sing_deg))
    min_dist_deg = float(dist_sing_deg[min_dist_idx])
    singular_pts = int(np.sum(dist_sing_deg < singularity_margin_deg))
    if singular_pts > 0:
        issues.append(
            f"TRL line near 0/180 deg singularity at {singular_pts}/{l_freqs.size} pt(s) "
            f"(min margin={min_dist_deg:.1f} deg at {l_freqs[min_dist_idx]/1e9:.4g} GHz)"
        )

    classification = (
        "CLEAN"
        if not issues
        else (
            "TRL_STANDARD_NON_PASSIVE"
            if has_hard
            else ("TRL_PHASE_SINGULARITY" if singular_pts > 0 else "TRL_KIT_DEGRADED")
        )
    )
    status = (
        CheckStatus.PASS
        if not issues
        else (CheckStatus.FAIL if has_hard else CheckStatus.WARN)
    )
    return CheckResult(
        rule_id=rule_id,
        category="forensics",
        tier=VerdictTier.HARD_VIOLATION if has_hard else VerdictTier.CONDITIONAL_BOUND,
        status=status,
        measured=round(min_dist_deg, 3),
        limit=singularity_margin_deg,
        margin=round(min_dist_deg - singularity_margin_deg, 3),
        units="deg",
        worst_freq_hz=float(l_freqs[min_dist_idx]),
        provenance=(
            "Engen & Hoer (1979) TRL calibration kit phase-singularity & standard forensics."
        ),
        message=(
            f"TRL kit [{classification}]: min_phase_margin={min_dist_deg:.1f} deg, "
            f"singular_pts={singular_pts}, thru_max_IL={thru_il_db:.2f} dB, "
            f"reflect_min|S11|={min_refl:.3f}."
            + (f" Issues: {'; '.join(issues)}." if issues else "")
        ),
        details={
            "classification": classification,
            "min_phase_margin_deg": round(min_dist_deg, 3),
            "singular_points": singular_pts,
            "singularity_margin_deg": singularity_margin_deg,
            "thru_max_il_db": round(thru_il_db, 4),
            "reflect_min_mag": round(min_refl, 4),
            "issues": issues,
        },
    )


def check_vna_12term_error_box(
    error_terms: dict[str, Any],
    *,
    freqs_hz: np.ndarray | None = None,
    max_directivity_db: float = -30.0,
    max_isolation_db: float = -50.0,
    max_tracking_ripple_db: float = 1.5,
    passivity_tol: float = 1e-3,
    trl_line_phase_deg: np.ndarray | list[float] | None = None,
    trl_singularity_margin_deg: float = 20.0,
) -> CheckResult:
    """Audit TRL / SOLT / ECal 12-term VNA error box coefficients (read-only)."""
    for p_name, p_val in (
        ("max_directivity_db", max_directivity_db),
        ("max_isolation_db", max_isolation_db),
        ("max_tracking_ripple_db", max_tracking_ripple_db),
        ("passivity_tol", passivity_tol),
        ("trl_singularity_margin_deg", trl_singularity_margin_deg),
    ):
        if not math.isfinite(float(p_val)):
            raise ValueError(f"{p_name} must be finite, got {p_val!r}.")
    required = ("e00", "e11", "e22")
    missing = [k for k in required if k not in error_terms or error_terms[k] is None]
    if missing:
        return CheckResult(
            rule_id="checks.fixture.vna_12term",
            category="forensics",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.OUT_OF_SCOPE,
            message=f"Abstained: missing required 12-term error terms: {', '.join(missing)}.",
        )

    def _to_mag(val: Any) -> np.ndarray:
        if isinstance(val, dict) and "re" in val and "im" in val:
            return np.asarray(
                [abs(complex(float(val["re"]), float(val["im"])))], dtype=np.float64
            )
        if isinstance(val, (list, tuple)):
            if val and all(isinstance(el, dict) and "re" in el and "im" in el for el in val):
                return np.asarray(
                    [abs(complex(float(el["re"]), float(el["im"]))) for el in val],
                    dtype=np.float64,
                )
            if val and all(
                isinstance(el, (list, tuple)) and len(el) == 2 for el in val
            ):
                return np.asarray(
                    [abs(complex(float(el[0]), float(el[1]))) for el in val],
                    dtype=np.float64,
                )
        arr = np.atleast_1d(np.asarray(val, dtype=np.complex128))
        return np.asarray(np.abs(arr), dtype=np.float64)

    def _non_finite_res(term_label: str) -> CheckResult:
        return CheckResult(
            rule_id="checks.fixture.vna_12term",
            category="forensics",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.FAIL,
            provenance="12-Term VNA Error-Box Forensics (Engen & Hoer / SOLT / ECal).",
            message=f"HARD_VIOLATION: non-finite values detected in VNA error term {term_label}.",
            details={"classification": "ERROR_BOX_NON_FINITE", "term": term_label},
        )

    e00 = _to_mag(error_terms["e00"])
    e11 = _to_mag(error_terms["e11"])
    e22 = _to_mag(error_terms["e22"])
    for nm, arr_m in (("e00", e00), ("e11", e11), ("e22", e22)):
        if not np.all(np.isfinite(arr_m)):
            return _non_finite_res(nm)

    # Check reverse match terms if supplied.
    match_arrays = [e11, e22]
    for rev_m in ("e22_prime", "e22'", "e22r", "e11_prime", "e11'", "e11r"):
        if error_terms.get(rev_m) is not None:
            rm_arr = _to_mag(error_terms[rev_m])
            if not np.all(np.isfinite(rm_arr)):
                return _non_finite_res(rev_m)
            match_arrays.append(rm_arr)
    max_match = float(max(np.max(a) for a in match_arrays))

    max_e00 = float(np.max(e00))
    if max_e00 >= 1.0 + passivity_tol:
        return CheckResult(
            rule_id="checks.fixture.vna_12term",
            category="forensics",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.FAIL,
            measured=round(max_e00, 6),
            limit=1.0,
            margin=round(1.0 - max_e00, 6),
            units="|e00|",
            provenance="12-Term VNA Error-Box Forensics (Engen & Hoer / SOLT / ECal).",
            message=(
                f"HARD_VIOLATION: forward directivity e00 violates passivity "
                f"(max|e00|={max_e00:.6f} >= {1.0 + passivity_tol:.4f})."
            ),
            details={"classification": "ERROR_BOX_NON_PASSIVE", "max_e00": round(max_e00, 6)},
        )

    if max_match >= 1.0 + passivity_tol:
        return CheckResult(
            rule_id="checks.fixture.vna_12term",
            category="forensics",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.FAIL,
            measured=round(max_match, 6),
            limit=1.0,
            margin=round(1.0 - max_match, 6),
            units="|e_match|",
            provenance="12-Term VNA Error-Box Forensics (Engen & Hoer / SOLT / ECal).",
            message=(
                f"HARD_VIOLATION: source/load match term violates passivity "
                f"(max(|e11|,|e22|)={max_match:.6f} >= {1.0 + passivity_tol:.4f})."
            ),
            details={"classification": "ERROR_BOX_NON_PASSIVE", "max_match": round(max_match, 6)},
        )

    max_dir_db = float(20.0 * np.log10(max(max_e00, 1e-12)))
    issues: list[str] = []
    if max_dir_db > max_directivity_db:
        issues.append(f"directivity e00={max_dir_db:.2f} dB > {max_directivity_db:.2f} dB")

    # Check reverse directivity e33 if supplied.
    if error_terms.get("e33") is not None:
        e33 = _to_mag(error_terms["e33"])
        if not np.all(np.isfinite(e33)):
            return _non_finite_res("e33")
        max_e33 = float(np.max(e33))
        if max_e33 >= 1.0 + passivity_tol:
            return CheckResult(
                rule_id="checks.fixture.vna_12term",
                category="forensics",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.FAIL,
                measured=round(max_e33, 6),
                limit=1.0,
                margin=round(1.0 - max_e33, 6),
                units="|e33|",
                provenance="12-Term VNA Error-Box Forensics (Engen & Hoer / SOLT / ECal).",
                message=(
                    f"HARD_VIOLATION: reverse directivity e33 violates passivity "
                    f"(max|e33|={max_e33:.6f} >= {1.0 + passivity_tol:.4f})."
                ),
                details={"classification": "ERROR_BOX_NON_PASSIVE", "max_e33": round(max_e33, 6)},
            )
        e33_db = float(20.0 * np.log10(max(max_e33, 1e-12)))
        if e33_db > max_directivity_db:
            issues.append(f"reverse directivity e33={e33_db:.2f} dB > {max_directivity_db:.2f} dB")

    max_iso_db: float | None = None
    for iso_k in ("e30", "e03"):
        if error_terms.get(iso_k) is not None:
            iso_arr = _to_mag(error_terms[iso_k])
            if not np.all(np.isfinite(iso_arr)):
                return _non_finite_res(iso_k)
            iso_db = float(20.0 * np.log10(max(float(np.max(iso_arr)), 1e-12)))
            max_iso_db = iso_db if max_iso_db is None else max(max_iso_db, iso_db)
            if iso_db > max_isolation_db:
                issues.append(f"isolation {iso_k}={iso_db:.2f} dB > {max_isolation_db:.2f} dB")

    tracking_ripples: dict[str, float] = {}
    for tk in ("e10e01", "e10e32", "e23e32", "e23e01"):
        if error_terms.get(tk) is not None:
            raw_mag = _to_mag(error_terms[tk])
            if not np.all(np.isfinite(raw_mag)):
                return _non_finite_res(tk)
            mag = np.maximum(raw_mag, 1e-12)
            db = 20.0 * np.log10(mag)
            rip = float(np.max(db) - np.min(db))
            tracking_ripples[tk] = round(rip, 4)
            if rip > max_tracking_ripple_db:
                issues.append(
                    f"tracking {tk} ripple={rip:.2f} dB > {max_tracking_ripple_db:.2f} dB"
                )

    trl_singular_count = 0
    if trl_line_phase_deg is not None:
        ph_raw = np.asarray(trl_line_phase_deg, dtype=np.float64)
        if not np.all(np.isfinite(ph_raw)):
            return _non_finite_res("trl_line_phase_deg")
        ph = ph_raw % 180.0
        dist_sing = np.minimum(ph, 180.0 - ph)
        trl_singular_count = int(np.sum(dist_sing < trl_singularity_margin_deg))
        if trl_singular_count > 0:
            issues.append(
                f"TRL line phase near 0/180 deg at {trl_singular_count} point(s) "
                f"(margin={trl_singularity_margin_deg:.1f} deg)"
            )

    classification = "CLEAN" if not issues else (
        "TRL_PHASE_SINGULARITY"
        if trl_singular_count > 0 and len(issues) == 1
        else "ERROR_BOX_DEGRADED"
    )
    worst_freq: float | None = None
    if freqs_hz is not None and len(freqs_hz) == e00.size:
        worst_freq = float(np.asarray(freqs_hz, dtype=np.float64)[int(np.argmax(e00))])

    return CheckResult(
        rule_id="checks.fixture.vna_12term",
        category="forensics",
        tier=VerdictTier.CONDITIONAL_BOUND,
        status=CheckStatus.PASS if not issues else CheckStatus.WARN,
        measured=round(max_dir_db, 4),
        limit=max_directivity_db,
        margin=round(max_directivity_db - max_dir_db, 4),
        units="dB",
        worst_freq_hz=worst_freq,
        provenance="12-Term VNA Error-Box Forensics (Engen & Hoer / TRL / SOLT / ECal).",
        message=(
            f"VNA 12-term error box [{classification}]: max|e00|={max_dir_db:.2f} dB, "
            f"max|e11/e22|={max_match:.4f}, trl_singular={trl_singular_count}."
            + (f" Issues: {'; '.join(issues)}." if issues else "")
        ),
        details={
            "classification": classification,
            "max_directivity_db": round(max_dir_db, 4),
            "max_isolation_db": round(max_iso_db, 4) if max_iso_db is not None else None,
            "max_match": round(max_match, 6),
            "tracking_ripples_db": tracking_ripples,
            "trl_singular_count": trl_singular_count,
            "terms_present": sorted(str(k) for k in error_terms if error_terms[k] is not None),
            "issues": issues,
        },
    )
