"""S-parameter forensics: power-wave renorm, integrity, passivity, .T reciprocity, sampling."""

from __future__ import annotations

import numpy as np

from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractSpec, NetworkData
from rfauto_contract.core.renorm import needs_renormalization, renormalize_network
from rfauto_contract.core.units import parse_frequency_hz

# Default tolerances keyed by artifact_origin (IEEE Std 370-2020 aligned).
_DEFAULT_PASSIVITY_TOL: dict[str, float] = {
    "em_simulation": 5e-4,
    "vna_measurement": 8e-3,
}
_DEFAULT_RECIPROCITY_TOL: dict[str, float] = {
    "em_simulation": 1e-4,
    "vna_measurement": 1.5e-2,
}


def select_dominant_pairs(
    s: np.ndarray, *, max_pairs: int | None = 12
) -> list[tuple[int, int]]:
    """Return all (i, j) pairs for N <= 4, or diagonals + highest-energy off-diagonals."""
    n_ports = int(s.shape[1])
    if max_pairs is None or n_ports <= 4 or n_ports * n_ports <= max_pairs:
        return [(i, j) for i in range(n_ports) for j in range(n_ports)]
    diags = [(i, i) for i in range(n_ports)]
    off_energy: list[tuple[float, int, int]] = []
    for i in range(n_ports):
        for j in range(n_ports):
            if i == j:
                continue
            energy = float(np.mean(np.abs(s[:, i, j]) ** 2))
            off_energy.append((energy, i, j))
    off_energy.sort(key=lambda item: item[0], reverse=True)
    budget = max(0, max_pairs - len(diags))
    chosen_off = [(i, j) for _, i, j in off_energy[:budget]]
    return diags + chosen_off


def compute_2x2_sigma_max(s: np.ndarray) -> np.ndarray:
    """Compute exact largest singular value sigma_max for a batch of 2x2 matrices.

    Uses the vectorized closed-form Frobenius/determinant identity on well-conditioned
    finite entries, with a cancellation-free scaled sum-of-squares fallback for
    near-degenerate, unitary, or extreme-scale rows. Non-finite entries propagate
    NaN (or Inf when no NaN is present) without silent clamping.
    """
    arr = np.asarray(s, dtype=np.complex128)
    if arr.ndim != 3 or arr.shape[1] != 2 or arr.shape[2] != 2:
        raise ValueError(f"Expected array of shape (n_freqs, 2, 2), got {arr.shape}.")
    n = int(arr.shape[0])
    if n == 0:
        return np.empty(0, dtype=np.float64)

    s11 = arr[:, 0, 0]
    s12 = arr[:, 0, 1]
    s21 = arr[:, 1, 0]
    s22 = arr[:, 1, 1]

    with np.errstate(over="ignore", invalid="ignore"):
        frob2 = (
            s11.real * s11.real
            + s11.imag * s11.imag
            + s12.real * s12.real
            + s12.imag * s12.imag
            + s21.real * s21.real
            + s21.imag * s21.imag
            + s22.real * s22.real
            + s22.imag * s22.imag
        )
        det = s11 * s22 - s12 * s21
        det2 = det.real * det.real + det.imag * det.imag
        frob4 = frob2 * frob2
        disc = frob4 - 4.0 * det2

    safe = (
        np.isfinite(frob4)
        & np.isfinite(det2)
        & (frob2 >= 1e-200)
        & (frob2 <= 1e150)
    )
    well = safe & (disc >= 1e-2 * frob4)
    if np.all(well):
        return np.asarray(np.sqrt(0.5 * (frob2 + np.sqrt(disc))), dtype=np.float64)

    out = np.empty(n, dtype=np.float64)
    if np.any(well):
        out[well] = np.sqrt(0.5 * (frob2[well] + np.sqrt(disc[well])))

    rem = ~well
    sr = arr[rem]
    r11 = sr[:, 0, 0]
    r12 = sr[:, 0, 1]
    r21 = sr[:, 1, 0]
    r22 = sr[:, 1, 1]
    finite_row = np.isfinite(r11) & np.isfinite(r12) & np.isfinite(r21) & np.isfinite(r22)
    res = np.empty(int(sr.shape[0]), dtype=np.float64)

    if np.any(finite_row):
        a11 = r11[finite_row]
        a12 = r12[finite_row]
        a21 = r21[finite_row]
        a22 = r22[finite_row]
        scale = np.maximum(
            np.maximum(np.abs(a11), np.abs(a12)),
            np.maximum(np.abs(a21), np.abs(a22)),
        )
        nz = scale > 0.0
        vals = np.zeros(int(a11.shape[0]), dtype=np.float64)
        if np.any(nz):
            inv = 1.0 / scale[nz]
            u11 = a11[nz] * inv
            u12 = a12[nz] * inv
            u21 = a21[nz] * inv
            u22 = a22[nz] * inv
            d = u11 * u22 - u12 * u21
            ad = np.abs(d)
            with np.errstate(invalid="ignore", divide="ignore"):
                phase = np.where(ad > 0.0, d / np.where(ad > 0.0, ad, 1.0), 1.0 + 0.0j)
            p22 = phase * u22.conj()
            p21 = phase * u21.conj()
            t1 = np.abs(u11 + p22) ** 2 + np.abs(u12 - p21) ** 2
            t2 = np.abs(u11 - p22) ** 2 + np.abs(u12 + p21) ** 2
            vals[nz] = 0.5 * scale[nz] * (np.sqrt(t1) + np.sqrt(t2))
        res[finite_row] = vals

    if np.any(~finite_row):
        nf = sr[~finite_row]
        has_nan = np.any(np.isnan(nf), axis=(1, 2))
        res[~finite_row] = np.where(has_nan, np.nan, np.inf)

    out[rem] = res
    return out


def _compute_mixed_mode_blocks(s_mat: np.ndarray, n_ports: int) -> dict[str, np.ndarray] | None:
    """Split an even-port (4/8/12P...) matrix into DD/DC/CD/CC mixed-mode blocks."""
    if n_ports < 4 or n_ports % 2 != 0:
        return None
    from rfauto_contract.io.touchstone21 import build_mixed_mode_transform

    k = n_ports // 2
    tokens = [f"D{2 * i + 1},{2 * i + 2}" for i in range(k)] + [
        f"C{2 * i + 1},{2 * i + 2}" for i in range(k)
    ]
    m_mat = build_mixed_mode_transform(tokens, n_ports)
    s_mm = m_mat @ s_mat @ m_mat.conj().T
    return {
        "DD": s_mm[:k, :k],
        "DC": s_mm[:k, k:],
        "CD": s_mm[k:, :k],
        "CC": s_mm[k:, k:],
    }


def compute_passivity_blame(s_worst: np.ndarray, worst_freq_hz: float) -> dict[str, object]:
    """Attribute passivity violation energy to specific ports and (4/8/12P) mixed modes."""
    n_ports = int(s_worst.shape[0])
    u_mat, sv, vh = np.linalg.svd(s_worst)
    sigma_max = float(sv[0])
    out_weights = np.abs(u_mat[:, 0]) ** 2
    in_weights = np.abs(vh[0, :]) ** 2
    col_pow_excess = np.sum(np.abs(s_worst) ** 2, axis=0) - 1.0
    row_pow_excess = np.sum(np.abs(s_worst) ** 2, axis=1) - 1.0

    per_port: list[dict[str, object]] = []
    for p in range(n_ports):
        per_port.append(
            {
                "port": p + 1,
                "input_weight": round(float(in_weights[p]), 6),
                "output_weight": round(float(out_weights[p]), 6),
                "column_power_excess": round(float(col_pow_excess[p]), 6),
                "row_power_excess": round(float(row_pow_excess[p]), 6),
                "combined_share": round(float(0.5 * (in_weights[p] + out_weights[p])), 6),
            }
        )
    per_port.sort(key=lambda item: float(item["combined_share"]), reverse=True)  # type: ignore[arg-type]

    blame: dict[str, object] = {
        "worst_freq_hz": float(worst_freq_hz),
        "sigma_max": round(sigma_max, 6),
        "dominant_input_port": int(np.argmax(in_weights)) + 1,
        "dominant_output_port": int(np.argmax(out_weights)) + 1,
        "per_port": per_port,
    }
    blocks = _compute_mixed_mode_blocks(s_worst, n_ports)
    if blocks is not None:
        per_mode: dict[str, dict[str, float]] = {}
        mode_energies = {name: float(np.sum(np.abs(blk) ** 2)) for name, blk in blocks.items()}
        tot_e = max(sum(mode_energies.values()), 1e-30)
        for name, blk in blocks.items():
            blk_sv = np.linalg.svd(blk, compute_uv=False)
            per_mode[name] = {
                "sigma_max": round(float(blk_sv[0]), 6),
                "energy_share": round(mode_energies[name] / tot_e, 6),
                "excess_sigma": round(max(0.0, float(blk_sv[0]) - 1.0), 6),
            }
        blame["per_mode"] = per_mode
        blame["dominant_mode"] = max(per_mode.items(), key=lambda kv: kv[1]["sigma_max"])[0]
    return blame


def compute_reciprocity_blame(s_worst: np.ndarray, worst_freq_hz: float) -> dict[str, object]:
    """Attribute reciprocity violation energy |S - S^T| to port pairs, ports, and modes."""
    n_ports = int(s_worst.shape[0])
    asym = s_worst - s_worst.T
    abs_asym = np.abs(asym)
    sq_asym = abs_asym**2
    tot_sq = float(np.sum(sq_asym))
    denom = max(tot_sq, 1e-30)

    pairs: list[dict[str, object]] = []
    for i in range(n_ports):
        for j in range(i + 1, n_ports):
            err = float(abs_asym[i, j])
            share = float((2.0 * sq_asym[i, j]) / denom)
            pairs.append(
                {
                    "ports": [i + 1, j + 1],
                    "abs_diff": round(err, 6),
                    "energy_share": round(share, 6),
                }
            )
    pairs.sort(key=lambda item: float(item["abs_diff"]), reverse=True)  # type: ignore[arg-type]

    per_port: list[dict[str, object]] = []
    for p in range(n_ports):
        p_e = float(np.sum(sq_asym[p, :]))
        per_port.append(
            {
                "port": p + 1,
                "energy_share": round(p_e / denom, 6),
                "max_abs_diff": round(float(np.max(abs_asym[p, :])), 6),
            }
        )
    per_port.sort(key=lambda item: float(item["energy_share"]), reverse=True)  # type: ignore[arg-type]

    blame: dict[str, object] = {
        "worst_freq_hz": float(worst_freq_hz),
        "max_abs_diff": round(float(np.max(abs_asym)), 6),
        "dominant_pair": pairs[0]["ports"] if pairs else [],
        "port_pairs": pairs[:8],
        "per_port": per_port,
    }
    blocks = _compute_mixed_mode_blocks(asym, n_ports)
    if blocks is not None:
        per_mode: dict[str, dict[str, float]] = {}
        blk_e = {name: float(np.sum(np.abs(blk) ** 2)) for name, blk in blocks.items()}
        tot_me = max(sum(blk_e.values()), 1e-30)
        for name, blk in blocks.items():
            per_mode[name] = {
                "max_abs_diff": round(float(np.max(np.abs(blk))), 6),
                "energy_share": round(blk_e[name] / tot_me, 6),
            }
        blame["per_mode"] = per_mode
        blame["dominant_mode"] = max(per_mode.items(), key=lambda kv: kv[1]["max_abs_diff"])[0]
    return blame


def compute_pqmi_percent(sigma_max: np.ndarray) -> float:
    """Compute IEEE Std 370-2020 style Passivity Quality Metric (PQMi, 0..100%)."""
    excess = np.maximum(sigma_max - 1.0, 0.0)
    mean_excess = float(np.mean(excess))
    return float(max(0.0, min(100.0, 100.0 * (1.0 - mean_excess))))


def compute_rqmi_percent(rec_err: np.ndarray) -> float:
    """Compute IEEE Std 370-2020 style Reciprocity Quality Metric (RQMi, 0..100%)."""
    return float(max(0.0, min(100.0, 100.0 * (1.0 - float(np.mean(rec_err))))))


def _normalize_measured_mask(
    net: NetworkData, measured_mask: np.ndarray | None
) -> tuple[np.ndarray | None, bool]:
    """Return (bool mask or None, is_partial). Raises ValueError on shape mismatch.

    A mask that marks every entry as measured is equivalent to no mask.
    """
    if measured_mask is None:
        return None, False
    m = np.asarray(measured_mask, dtype=bool)
    if m.shape != (net.n_ports, net.n_ports):
        raise ValueError(
            f"measured_mask shape {m.shape} does not match ({net.n_ports}, {net.n_ports})."
        )
    return m, not bool(np.all(m))


def _zero_fill_unmeasured(net: NetworkData, m: np.ndarray) -> NetworkData:
    """Copy of net with unmeasured entries set to 0 (keeps NaN fill out of measured math)."""
    s_m = np.where(m[np.newaxis, :, :], net.s, 0.0 + 0.0j)
    return NetworkData(
        freq_hz=net.freq_hz,
        s=s_m,
        z0=net.z0,
        source_path=net.source_path,
        name=net.name,
        noise=net.noise,
    )


def check_integrity(net: NetworkData, *, measured_mask: np.ndarray | None = None) -> CheckResult:
    """Verify finite entries and strictly ascending frequency grid.

    With a ``measured_mask`` (rfauto partial-measurement discipline), only measured S
    entries are required to be finite; unmeasured placeholders (NaN or 0) are ignored.
    """
    issues: list[str] = []
    try:
        m, partial = _normalize_measured_mask(net, measured_mask)
        mask_error: str | None = None
    except ValueError as exc:
        m, partial = None, False
        mask_error = str(exc)
    if m is not None and partial:
        finite = bool(
            np.all(np.isfinite(net.freq_hz))
            and np.all(np.isfinite(net.z0))
            and np.all(np.isfinite(net.s[:, m]))
        )
    else:
        finite = net.is_finite
    if not finite:
        issues.append("contains NaN or Inf values")
    if not net.is_freq_strictly_ascending:
        issues.append("frequency vector is not strictly ascending")
    mask_details: dict[str, object] = (
        {"measured_mask_applied": True, "measured_entries": int(np.sum(m))}
        if m is not None and partial
        else {}
    )
    if mask_error is not None:
        mask_details["measured_mask_ignored"] = mask_error

    if issues:
        return CheckResult(
            rule_id="checks.forensics.integrity",
            category="forensics",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.FAIL,
            message=f"S-parameter integrity violation: {'; '.join(issues)}.",
            remediation_hint=(
                "Re-export clean Touchstone data with strictly ascending unique frequencies "
                "and no NaN/Inf entries."
            ),
            interpretation=(
                "Invalid numerical entries corrupt all downstream physical and spec checks; "
                "re-export the Touchstone file before interpreting any metric."
            ),
            details=mask_details,
        )
    return CheckResult(
        rule_id="checks.forensics.integrity",
        category="forensics",
        tier=VerdictTier.HARD_VIOLATION,
        status=CheckStatus.PASS,
        message=f"Data integrity verified ({net.n_freqs} points, {net.n_ports} ports).",
        details=mask_details,
    )


def check_sampling_guard(
    net: NetworkData,
    *,
    min_freq_points: int | None = None,
    max_freq_step_hz: float | None = None,
) -> CheckResult | None:
    """Enforce contract-locked minimum frequency density to block coarse-sweep cheating."""
    if min_freq_points is None and max_freq_step_hz is None:
        return None
    if not net.is_freq_strictly_ascending:
        return CheckResult(
            rule_id="checks.forensics.sampling_guard",
            category="forensics",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.FAIL,
            message="Sampling guard failed: frequency vector is not strictly ascending.",
        )

    issues: list[str] = []
    if min_freq_points is not None and net.n_freqs < min_freq_points:
        issues.append(f"n_freqs={net.n_freqs} < min_freq_points={min_freq_points}")

    max_step = float(np.max(np.diff(net.freq_hz))) if net.n_freqs > 1 else 0.0
    if max_freq_step_hz is not None and max_step > max_freq_step_hz * (1.0 + 1e-9):
        issues.append(
            f"max_freq_step={max_step/1e6:.3g} MHz > limit {max_freq_step_hz/1e6:.3g} MHz"
        )

    passed = not issues
    return CheckResult(
        rule_id="checks.forensics.sampling_guard",
        category="forensics",
        tier=VerdictTier.HARD_VIOLATION,
        status=CheckStatus.PASS if passed else CheckStatus.FAIL,
        measured=float(net.n_freqs),
        limit=float(min_freq_points) if min_freq_points is not None else None,
        margin=(
            float(net.n_freqs - min_freq_points) if min_freq_points is not None else 0.0
        ),
        units="points",
        message=(
            f"Sampling guard passed ({net.n_freqs} points, max step={max_step/1e6:.3g} MHz)."
            if passed
            else f"Sampling guard violation: {'; '.join(issues)}."
        ),
        remediation_hint=(
            None
            if passed
            else "Increase sweep point density to satisfy the frozen contract sampling_guard."
        ),
        details={"n_freqs": net.n_freqs, "max_step_hz": max_step},
    )


def check_passivity(
    net: NetworkData,
    *,
    tol: float | None = None,
    artifact_origin: str = "em_simulation",
    z_ref_ohm: float = 50.0,
    measured_mask: np.ndarray | None = None,
) -> CheckResult:
    """Check max_f sigma_max(S(f)) <= 1 + tol after power-wave renormalization to real z_ref.

    Partial ``measured_mask`` (some S_ij never measured, zero/NaN placeholders): the
    renormalization S' = A^-1 (S - R^H)(I - R S)^-1 A^H mixes every entry, so zero-filled
    placeholders would contaminate measured ones. Power-wave passivity ||S|| <= 1 holds in
    any reference with Re(z0) > 0, so the check is evaluated in the native frame (no
    renormalization) on the sound necessary condition sigma_max(S) >= max over measured
    sub-columns/sub-rows of their 2-norm. Zero-filled sigma_max itself is NOT used: zeroing
    entries can raise or lower the spectral norm.
    """
    try:
        m, partial = _normalize_measured_mask(net, measured_mask)
    except ValueError as exc:
        return CheckResult(
            rule_id="checks.forensics.passivity",
            category="forensics",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.OUT_OF_SCOPE,
            message=f"Abstained: {exc}",
        )
    if m is not None and partial:
        return _check_passivity_partial_mask(
            net,
            m,
            tol=tol,
            artifact_origin=artifact_origin,
            z_ref_ohm=z_ref_ohm,
        )
    if not net.is_finite:
        return CheckResult(
            rule_id="checks.forensics.passivity",
            category="forensics",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.OUT_OF_SCOPE,
            message="Abstained: cannot compute singular values on non-finite S-parameters.",
        )

    eff_tol = _DEFAULT_PASSIVITY_TOL.get(artifact_origin, 1e-3) if tol is None else tol
    try:
        renorm = renormalize_network(net, z_ref=z_ref_ohm)
    except (ValueError, np.linalg.LinAlgError) as exc:
        return CheckResult(
            rule_id="checks.forensics.passivity",
            category="forensics",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.OUT_OF_SCOPE,
            message=f"Abstained: power-wave renormalization failed ({exc}).",
        )

    if renorm.s.shape[1] == 2 and renorm.s.shape[2] == 2:
        sigma_max = compute_2x2_sigma_max(renorm.s)
    else:
        sv = np.linalg.svd(renorm.s, compute_uv=False)
        sigma_max = np.max(sv, axis=1)
    worst_idx = int(np.argmax(sigma_max))
    worst_sigma = float(sigma_max[worst_idx])
    worst_freq = float(renorm.freq_hz[worst_idx])
    pqmi = compute_pqmi_percent(sigma_max)

    limit = 1.0 + eff_tol
    margin = limit - worst_sigma
    # Never emit FAIL with non-negative margin; report PQMi in details/message for VNA runs.
    passed = margin >= 0.0
    details_out: dict[str, object] = {"pqmi_percent": pqmi, "renorm_z_ref_ohm": z_ref_ohm}
    if not passed:
        details_out["blame_attribution"] = compute_passivity_blame(
            renorm.s[worst_idx], worst_freq
        )

    return CheckResult(
        rule_id="checks.forensics.passivity",
        category="forensics",
        tier=VerdictTier.HARD_VIOLATION,
        status=CheckStatus.PASS if passed else CheckStatus.FAIL,
        measured=worst_sigma,
        limit=limit,
        margin=margin,
        units="sigma_max",
        worst_freq_hz=worst_freq,
        assumptions_checked=[
            "device.passive == True",
            f"artifact_origin == {artifact_origin}",
            f"power-wave renorm -> {z_ref_ohm:g} Ohm",
        ],
        provenance="Conservation of energy: ||S(jw)||_2 <= 1; IEEE Std 370-2020 PQMi.",
        message=(
            f"Passivity check ({artifact_origin}): max sigma_max(S) = {worst_sigma:.6f} at "
            f"{worst_freq/1e9:.4g} GHz (limit <= {limit:.6f}, PQMi={pqmi:.2f}%)."
        ),
        remediation_hint=(
            None
            if passed
            else (
                f"Passive device exhibits artificial gain (sigma_max={worst_sigma:.5f}) at "
                f"{worst_freq/1e9:.4g} GHz. Check mesh convergence, port calibration, or "
                "radiation boundary reflections. Do NOT silently enforce passivity to hide bugs."
            )
        ),
        interpretation=(
            "Passivity PASS only confirms energy conservation; it does NOT imply the device "
            "meets electrical frequency masks or cross-solver accuracy."
            if passed
            else (
                "If this DUT is actually an active amplifier/oscillator, set device.passive: false."
            )
        ),
        details=details_out,
    )


def _check_passivity_partial_mask(
    net: NetworkData,
    m: np.ndarray,
    *,
    tol: float | None,
    artifact_origin: str,
    z_ref_ohm: float,
) -> CheckResult:
    """Necessary-condition passivity on measured entries only (no renormalization)."""
    rule_id = "checks.forensics.passivity"
    base_details: dict[str, object] = {
        "measured_mask_applied": True,
        "measured_entries": int(np.sum(m)),
        "renorm_applied": False,
        "renorm_skipped_reason": (
            "partial measured_mask: power-wave renormalization would mix zero-filled "
            "unmeasured entries into measured ones"
        ),
        "passivity_bound": "measured_subcolumn_subrow_norm_lower_bound",
        "renorm_z_ref_ohm": z_ref_ohm,
    }
    finite = bool(
        np.all(np.isfinite(net.freq_hz))
        and np.all(np.isfinite(net.z0))
        and np.all(np.isfinite(net.s[:, m]))
    )
    if not finite:
        return CheckResult(
            rule_id=rule_id,
            category="forensics",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.OUT_OF_SCOPE,
            message="Abstained: measured S-parameter entries are non-finite.",
            details=base_details,
        )
    if not bool(np.any(m)):
        return CheckResult(
            rule_id=rule_id,
            category="forensics",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.OUT_OF_SCOPE,
            message="Abstained: measured_mask marks no S-parameter entry as measured.",
            details=base_details,
        )
    if bool(np.any(net.z0_matrix().real <= 0.0)):
        return CheckResult(
            rule_id=rule_id,
            category="forensics",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.OUT_OF_SCOPE,
            message="Abstained: power-wave passivity requires Re(z0) > 0 on every port.",
            details=base_details,
        )
    eff_tol = _DEFAULT_PASSIVITY_TOL.get(artifact_origin, 1e-3) if tol is None else tol
    p2 = np.where(m[np.newaxis, :, :], np.abs(net.s) ** 2, 0.0)
    col_norm = np.sqrt(np.sum(p2, axis=1))  # (F, N): measured part of each column
    row_norm = np.sqrt(np.sum(p2, axis=2))  # (F, N): measured part of each row
    sigma_lb = np.maximum(np.max(col_norm, axis=1), np.max(row_norm, axis=1))
    worst_idx = int(np.argmax(sigma_lb))
    worst_sigma = float(sigma_lb[worst_idx])
    worst_freq = float(net.freq_hz[worst_idx])
    limit = 1.0 + eff_tol
    margin = limit - worst_sigma
    passed = margin >= 0.0
    return CheckResult(
        rule_id=rule_id,
        category="forensics",
        tier=VerdictTier.HARD_VIOLATION,
        status=CheckStatus.PASS if passed else CheckStatus.FAIL,
        measured=worst_sigma,
        limit=limit,
        margin=margin,
        units="sigma_max_lower_bound",
        worst_freq_hz=worst_freq,
        assumptions_checked=[
            "device.passive == True",
            f"artifact_origin == {artifact_origin}",
            "measured_mask_applied == True",
            "native power-wave frame (Re(z0) > 0), no renormalization",
        ],
        provenance=(
            "Conservation of energy: ||S(jw)||_2 <= 1 in any power-wave reference with "
            "Re(z0) > 0; any sub-column/sub-row 2-norm lower-bounds ||S||_2."
        ),
        message=(
            f"Passivity necessary-condition check on measured entries ({artifact_origin}): "
            f"max sub-column/sub-row norm = {worst_sigma:.6f} at {worst_freq/1e9:.4g} GHz "
            f"(limit <= {limit:.6f}; unmeasured entries excluded, so PASS is necessary-only)."
        ),
        remediation_hint=(
            None
            if passed
            else (
                f"Measured entries alone already carry artificial gain (>= {worst_sigma:.5f}) "
                f"at {worst_freq/1e9:.4g} GHz. Check calibration/port setup. Do NOT silently "
                "enforce passivity to hide bugs."
            )
        ),
        details=base_details,
    )


def check_reciprocity(
    net: NetworkData,
    *,
    tol: float | None = None,
    artifact_origin: str = "em_simulation",
    z_ref_ohm: float = 50.0,
    measured_mask: np.ndarray | None = None,
) -> CheckResult:
    """Check max_f ||S(f) - S(f)^T||_inf <= tol after power-wave renormalization.

    Partial ``measured_mask``: renormalization would mix zero-filled unmeasured entries
    into measured ones, so it is skipped. With real (possibly non-uniform) port
    references the power-wave S of a reciprocal network is symmetric in the native
    frame (S = I - 2 R^1/2 (Z + R)^-1 R^1/2), so S - S^T is evaluated there on measured
    pairs only; complex references abstain (OUT_OF_SCOPE) with an explicit reason.
    """
    if net.n_ports < 2:
        return CheckResult(
            rule_id="checks.forensics.reciprocity",
            category="forensics",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.OUT_OF_SCOPE,
            message="Abstained: reciprocity is trivially satisfied for 1-port networks.",
        )
    try:
        m_norm, partial = _normalize_measured_mask(net, measured_mask)
    except ValueError:
        m_norm, partial = None, False
    eval_net = net
    renorm_skipped = False
    if m_norm is not None and partial:
        eval_net = _zero_fill_unmeasured(net, m_norm)
    if not eval_net.is_finite:
        return CheckResult(
            rule_id="checks.forensics.reciprocity",
            category="forensics",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.OUT_OF_SCOPE,
            message="Abstained: cannot evaluate reciprocity on non-finite S-parameters.",
        )

    eff_tol = _DEFAULT_RECIPROCITY_TOL.get(artifact_origin, 1e-3) if tol is None else tol
    if partial and needs_renormalization(eval_net.z0_matrix(), z_ref_ohm):
        if bool(np.any(np.abs(eval_net.z0_matrix().imag) > 0.0)):
            return CheckResult(
                rule_id="checks.forensics.reciprocity",
                category="forensics",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.OUT_OF_SCOPE,
                assumptions_checked=["measured_mask_applied == True"],
                message=(
                    "Abstained: partial measured_mask with complex port references; "
                    "renormalization would mix zero-filled unmeasured entries and S = S^T "
                    "does not hold in a complex power-wave frame."
                ),
                details={"measured_mask_applied": True, "renorm_applied": False},
            )
        renorm_skipped = True
    try:
        renorm = eval_net if renorm_skipped else renormalize_network(eval_net, z_ref=z_ref_ohm)
    except (ValueError, np.linalg.LinAlgError) as exc:
        return CheckResult(
            rule_id="checks.forensics.reciprocity",
            category="forensics",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.OUT_OF_SCOPE,
            message=f"Abstained: power-wave renormalization failed ({exc}).",
        )

    # Strictly non-conjugate transpose (.T), never Hermitian (.conj().T).
    diff = np.abs(renorm.s - np.swapaxes(renorm.s, 1, 2))
    mask_applied = False
    measured_pairs: list[tuple[int, int]] = []
    if measured_mask is not None:
        m = np.asarray(measured_mask, dtype=bool)
        if m.shape != (net.n_ports, net.n_ports):
            return CheckResult(
                rule_id="checks.forensics.reciprocity",
                category="forensics",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.OUT_OF_SCOPE,
                message=(
                    f"Abstained: measured_mask shape {m.shape} does not match "
                    f"({net.n_ports}, {net.n_ports})."
                ),
            )
        pair_mask = np.zeros((net.n_ports, net.n_ports), dtype=bool)
        for i in range(net.n_ports):
            for j in range(i + 1, net.n_ports):
                if bool(m[i, j]) and bool(m[j, i]):
                    pair_mask[i, j] = True
                    pair_mask[j, i] = True
                    measured_pairs.append((i + 1, j + 1))
        if not measured_pairs:
            return CheckResult(
                rule_id="checks.forensics.reciprocity",
                category="forensics",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.OUT_OF_SCOPE,
                assumptions_checked=["measured_mask_applied == True"],
                message=(
                    "No independently measured reciprocal port pairs per measured_mask "
                    "(rfauto #314 discipline)."
                ),
                details={"measured_mask_applied": True, "measured_pairs": []},
            )
        diff = np.where(pair_mask[None, :, :], diff, 0.0)
        mask_applied = True

    per_freq = np.max(diff, axis=(1, 2))
    worst_idx = int(np.argmax(per_freq))
    worst_err = float(per_freq[worst_idx])
    worst_freq = float(renorm.freq_hz[worst_idx])
    rqmi = compute_rqmi_percent(per_freq)
    margin = eff_tol - worst_err
    # Never emit FAIL with non-negative margin; report RQMi in details/message for VNA runs.
    passed = margin >= 0.0

    assumptions = [
        "device.reciprocal == True",
        f"artifact_origin == {artifact_origin}",
        f"power-wave renorm -> {z_ref_ohm:g} Ohm",
    ]
    if mask_applied:
        assumptions.append("measured_mask_applied == True")
    if renorm_skipped:
        assumptions[-2 if mask_applied else -1] = (
            "native real-reference power-wave frame (renorm skipped: partial measured_mask)"
        )

    rec_details: dict[str, object] = {
        "rqmi_percent": rqmi,
        "renorm_z_ref_ohm": z_ref_ohm,
        "measured_mask_applied": mask_applied,
        "measured_pairs": measured_pairs if mask_applied else None,
        "renorm_applied": renorm is not eval_net,
    }
    if not passed:
        rec_details["blame_attribution"] = compute_reciprocity_blame(
            renorm.s[worst_idx], worst_freq
        )

    return CheckResult(
        rule_id="checks.forensics.reciprocity",
        category="forensics",
        tier=VerdictTier.HARD_VIOLATION,
        status=CheckStatus.PASS if passed else CheckStatus.FAIL,
        measured=worst_err,
        limit=eff_tol,
        margin=margin,
        units="|S - S^T|",
        worst_freq_hz=worst_freq,
        assumptions_checked=assumptions,
        provenance="Lorentz reciprocity: S = S^T (non-conjugate transpose); IEEE Std 370 RQMi.",
        message=(
            f"Reciprocity check ({artifact_origin}): max |S - S^T| = {worst_err:.6g} at "
            f"{worst_freq/1e9:.4g} GHz (limit <= {eff_tol:.6g}, RQMi={rqmi:.2f}%)."
        ),
        remediation_hint=(
            None
            if passed
            else (
                f"Reciprocity violation (max |S - S^T|={worst_err:.5f}) at "
                f"{worst_freq/1e9:.4g} GHz. Check for asymmetric mesh/port excitation."
            )
        ),
        interpretation=(
            "If this DUT is a ferrite isolator, circulator, or active amplifier, non-reciprocity "
            "is expected physics: declare device.reciprocal: false instead of forcing symmetry."
            if not passed
            else None
        ),
        details=rec_details,
    )


class ForensicsCheck:
    """Run integrity, sampling guard, passivity, and reciprocity honoring origin tolerances."""

    rule_id = "checks.forensics"

    def evaluate(
        self,
        spec: ContractSpec,
        nominal: NetworkData | None,
        *,
        secondary: NetworkData | None = None,
        corners: list[NetworkData] | None = None,
        measured_mask: np.ndarray | None = None,
    ) -> list[CheckResult]:
        _ = (secondary, corners)
        if nominal is None:
            return []

        origin = spec.device.artifact_origin
        results: list[CheckResult] = [check_integrity(nominal, measured_mask=measured_mask)]

        max_step_hz = (
            parse_frequency_hz(spec.forensics.max_freq_step)
            if spec.forensics.max_freq_step is not None
            else None
        )
        sg = check_sampling_guard(
            nominal,
            min_freq_points=spec.forensics.min_freq_points,
            max_freq_step_hz=max_step_hz,
        )
        if sg is not None:
            results.append(sg)

        if spec.forensics.check_passivity:
            if spec.device.passive:
                results.append(
                    check_passivity(
                        nominal,
                        tol=spec.forensics.passivity_tol,
                        artifact_origin=origin,
                        measured_mask=measured_mask,
                    )
                )
            else:
                results.append(
                    CheckResult(
                        rule_id="checks.forensics.passivity",
                        category="forensics",
                        tier=VerdictTier.HARD_VIOLATION,
                        status=CheckStatus.OUT_OF_SCOPE,
                        message="Abstained: device.passive is False.",
                    )
                )

        if spec.forensics.check_reciprocity:
            if spec.device.reciprocal:
                results.append(
                    check_reciprocity(
                        nominal,
                        tol=spec.forensics.reciprocity_tol,
                        artifact_origin=origin,
                        measured_mask=measured_mask,
                    )
                )
            else:
                results.append(
                    CheckResult(
                        rule_id="checks.forensics.reciprocity",
                        category="forensics",
                        tier=VerdictTier.HARD_VIOLATION,
                        status=CheckStatus.OUT_OF_SCOPE,
                        message="Abstained: device.reciprocal is False.",
                    )
                )
        return results
