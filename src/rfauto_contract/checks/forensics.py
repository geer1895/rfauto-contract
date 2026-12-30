"""S-parameter forensics: power-wave renorm, integrity, passivity, .T reciprocity, sampling."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import linalg as scipy_linalg

from rfauto_contract.checks.aaa import aaa_fit, aaa_poles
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


def _compute_mixed_mode_blocks(
    s_mat: np.ndarray,
    n_ports: int,
    differential_pairs: list[tuple[int, int]] | None = None,
) -> dict[str, np.ndarray] | None:
    """Split an even-port (4/8/12P...) matrix into DD/DC/CD/CC mixed-mode blocks."""
    if n_ports < 4 or n_ports % 2 != 0:
        return None
    from rfauto_contract.io.touchstone21 import build_mixed_mode_transform

    if differential_pairs is not None:
        pairs = list(differential_pairs)
        k = len(pairs)
        if k * 2 != n_ports:
            return None
    else:
        k = n_ports // 2
        pairs = [(2 * i + 1, 2 * i + 2) for i in range(k)]
    tokens = [f"D{p1},{p2}" for p1, p2 in pairs] + [f"C{p1},{p2}" for p1, p2 in pairs]
    m_mat = build_mixed_mode_transform(tokens, n_ports)
    s_mm = m_mat @ s_mat @ m_mat.conj().T
    return {
        "DD": s_mm[:k, :k],
        "DC": s_mm[:k, k:],
        "CD": s_mm[k:, :k],
        "CC": s_mm[k:, k:],
    }


def compute_passivity_blame(
    s_worst: np.ndarray,
    worst_freq_hz: float,
    *,
    differential_pairs: list[tuple[int, int]] | None = None,
    port_names: tuple[str, ...] = (),
) -> dict[str, object]:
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
        entry: dict[str, object] = {
            "port": p + 1,
            "input_weight": round(float(in_weights[p]), 6),
            "output_weight": round(float(out_weights[p]), 6),
            "column_power_excess": round(float(col_pow_excess[p]), 6),
            "row_power_excess": round(float(row_pow_excess[p]), 6),
            "combined_share": round(float(0.5 * (in_weights[p] + out_weights[p])), 6),
        }
        if p < len(port_names) and port_names[p]:
            entry["port_name"] = port_names[p]
        per_port.append(entry)
    per_port.sort(key=lambda item: float(item["combined_share"]), reverse=True)  # type: ignore[arg-type]

    dom_in = int(np.argmax(in_weights)) + 1
    dom_out = int(np.argmax(out_weights)) + 1
    blame: dict[str, object] = {
        "worst_freq_hz": float(worst_freq_hz),
        "sigma_max": round(sigma_max, 6),
        "dominant_input_port": dom_in,
        "dominant_output_port": dom_out,
        "per_port": per_port,
    }
    if dom_in - 1 < len(port_names) and port_names[dom_in - 1]:
        blame["dominant_input_port_name"] = port_names[dom_in - 1]
    if dom_out - 1 < len(port_names) and port_names[dom_out - 1]:
        blame["dominant_output_port_name"] = port_names[dom_out - 1]
    blocks = _compute_mixed_mode_blocks(
        s_worst, n_ports, differential_pairs=differential_pairs
    )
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


def compute_reciprocity_blame(
    s_worst: np.ndarray,
    worst_freq_hz: float,
    *,
    differential_pairs: list[tuple[int, int]] | None = None,
    port_names: tuple[str, ...] = (),
) -> dict[str, object]:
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
            pair_entry: dict[str, object] = {
                "ports": [i + 1, j + 1],
                "abs_diff": round(err, 6),
                "energy_share": round(share, 6),
            }
            ni = port_names[i] if i < len(port_names) else ""
            nj = port_names[j] if j < len(port_names) else ""
            if ni or nj:
                pair_entry["port_names"] = [ni, nj]
            pairs.append(pair_entry)
    pairs.sort(key=lambda item: float(item["abs_diff"]), reverse=True)  # type: ignore[arg-type]

    per_port: list[dict[str, object]] = []
    for p in range(n_ports):
        p_e = float(np.sum(sq_asym[p, :]))
        p_entry: dict[str, object] = {
            "port": p + 1,
            "energy_share": round(p_e / denom, 6),
            "max_abs_diff": round(float(np.max(abs_asym[p, :])), 6),
        }
        if p < len(port_names) and port_names[p]:
            p_entry["port_name"] = port_names[p]
        per_port.append(p_entry)
    per_port.sort(key=lambda item: float(item["energy_share"]), reverse=True)  # type: ignore[arg-type]

    blame: dict[str, object] = {
        "worst_freq_hz": float(worst_freq_hz),
        "max_abs_diff": round(float(np.max(abs_asym)), 6),
        "dominant_pair": pairs[0]["ports"] if pairs else [],
        "port_pairs": pairs[:8],
        "per_port": per_port,
    }
    blocks = _compute_mixed_mode_blocks(asym, n_ports, differential_pairs=differential_pairs)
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
        reference_issues=net.reference_issues,
        port_names=net.port_names,
        is_renormalized=net.is_renormalized,
        header_warnings=net.header_warnings,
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
    differential_pairs: list[tuple[int, int]] | None = None,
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
            renorm.s[worst_idx],
            worst_freq,
            differential_pairs=differential_pairs,
            port_names=net.port_names,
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


def _maximal_measured_blocks(
    m: np.ndarray, *, max_blocks: int = 128
) -> list[tuple[list[int], list[int]]]:
    """Enumerate all fully-measured input cols, output rows, and maximal bicliques.

    Uses formal-concept closure over row support masks (no zero-padding of unmeasured
    entries). Caps generated concepts at ``max_blocks`` to avoid exponential blowup
    on pathological random partial masks while always including all 1-col / 1-row blocks.
    """
    n = int(m.shape[0])
    blocks: list[tuple[list[int], list[int]]] = []
    seen: set[tuple[tuple[int, ...], tuple[int, ...]]] = set()

    def _add(rows: list[int], cols: list[int]) -> None:
        if not rows or not cols:
            return
        key = (tuple(rows), tuple(cols))
        if key not in seen:
            seen.add(key)
            blocks.append((rows, cols))

    row_masks: list[int] = []
    for i in range(n):
        rm = 0
        for j in range(n):
            if bool(m[i, j]):
                rm |= 1 << j
        row_masks.append(rm)

    # Always include every non-empty single input column and single output row.
    for j in range(n):
        rows_j = [i for i in range(n) if bool(m[i, j])]
        _add(rows_j, [j])
    for i in range(n):
        cols_i = [j for j in range(n) if bool(m[i, j])]
        _add([i], cols_i)

    # Formal concept closure: start from unique non-empty row bitmasks and close by intersection.
    col_sets: set[int] = {rm for rm in row_masks if rm != 0}
    frontier = list(col_sets)
    while frontier and len(col_sets) < max_blocks:
        cur = frontier.pop()
        for rm in row_masks:
            if rm == 0:
                continue
            inter = cur & rm
            if inter != 0 and inter not in col_sets:
                col_sets.add(inter)
                frontier.append(inter)
                if len(col_sets) >= max_blocks:
                    break

    for c_mask in sorted(col_sets, key=lambda x: x.bit_count(), reverse=True):
        cols = [j for j in range(n) if (c_mask >> j) & 1]
        rows = [i for i in range(n) if (row_masks[i] & c_mask) == c_mask]
        _add(rows, cols)
    return blocks


def _check_passivity_partial_mask(
    net: NetworkData,
    m: np.ndarray,
    *,
    tol: float | None,
    artifact_origin: str,
    z_ref_ohm: float,
) -> CheckResult:
    """Necessary-condition passivity on fully-measured submatrices (no renormalization)."""
    rule_id = "checks.forensics.passivity"
    base_details: dict[str, object] = {
        "measured_mask_applied": True,
        "measured_entries": int(np.sum(m)),
        "renorm_applied": False,
        "renorm_skipped_reason": (
            "partial measured_mask: power-wave renormalization would mix zero-filled "
            "unmeasured entries into measured ones"
        ),
        "passivity_bound": "fully_measured_submatrix_svd_lower_bound",
        "renorm_z_ref_ohm": z_ref_ohm,
        "partial_necessary_condition_only": True,
        "full_passivity_proven": False,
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

    blocks = _maximal_measured_blocks(m)
    worst_sigma = -1.0
    worst_idx = 0
    worst_rows: list[int] = []
    worst_cols: list[int] = []
    worst_vh0: np.ndarray | None = None

    for rows, cols in blocks:
        sub_s = net.s[:, rows, :][:, :, cols]  # (F, |rows|, |cols|) — zero unmeasured entries!
        if len(rows) == 1 or len(cols) == 1:
            norms = np.sqrt(np.sum(np.abs(sub_s) ** 2, axis=(1, 2)))
            fi = int(np.argmax(norms))
            sig = float(norms[fi])
            if sig > worst_sigma:
                worst_sigma = sig
                worst_idx = fi
                worst_rows = rows
                worst_cols = cols
                # Store V^H row (row_vec / nrm) so v_inc = worst_vh0.conj() matches SVD.
                row_vec = sub_s[fi, 0, :] if len(rows) == 1 else np.array([1.0 + 0.0j])
                nrm = float(np.linalg.norm(row_vec))
                worst_vh0 = (
                    (row_vec / nrm)
                    if (len(rows) == 1 and nrm > 0.0)
                    else np.array([1.0 + 0.0j])
                )
        else:
            sv = np.linalg.svd(sub_s, compute_uv=False)
            sig_per_f = sv[:, 0]
            fi = int(np.argmax(sig_per_f))
            sig = float(sig_per_f[fi])
            if sig > worst_sigma:
                worst_sigma = sig
                worst_idx = fi
                worst_rows = rows
                worst_cols = cols
                _, _, vh = np.linalg.svd(sub_s[fi], full_matrices=False)
                worst_vh0 = vh[0, :]

    worst_freq = float(net.freq_hz[worst_idx])
    limit = 1.0 + eff_tol
    margin = limit - worst_sigma
    passed = margin >= 0.0

    # Construct coherent incident-wave witness on the winning submatrix.
    v_inc = worst_vh0.conj() if worst_vh0 is not None else np.array([1.0 + 0.0j])
    incident_wave: dict[str, list[float]] = {
        "amplitudes": [round(float(abs(z)), 6) for z in v_inc],
        "phases_deg": [round(float(math.degrees(math.atan2(z.imag, z.real))), 4) for z in v_inc],
    }
    details_out: dict[str, object] = {
        **base_details,
        "evidence": "fully_measured_submatrix",
        "excited_ports": [c + 1 for c in worst_cols],
        "observed_ports": [r + 1 for r in worst_rows],
        "sigma_lower_bound": round(worst_sigma, 6),
        "minimum_power_gain": round(worst_sigma * worst_sigma, 6),
        "incident_wave": incident_wave,
        "subblocks_checked": len(blocks),
    }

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
            "Re(z0) > 0; every fully-measured submatrix S_{I,J} satisfies "
            "sigma_max(S_{I,J}) <= ||S||_2."
        ),
        message=(
            f"Passivity necessary-condition check on fully-measured submatrix ({artifact_origin}): "
            f"max sigma_lb = {worst_sigma:.6f} at {worst_freq/1e9:.4g} GHz "
            f"(ports {details_out['excited_ports']} -> {details_out['observed_ports']}, "
            f"limit <= {limit:.6f}; partial_necessary_condition_only=True, "
            "full_passivity_proven=False)."
        ),
        remediation_hint=(
            None
            if passed
            else (
                f"Coherent excitation on fully-measured ports {details_out['excited_ports']} -> "
                f"{details_out['observed_ports']} yields artificial power gain "
                f"sigma_lb={worst_sigma:.5f} (gain={worst_sigma*worst_sigma:.4f}) at "
                f"{worst_freq/1e9:.4g} GHz. Check calibration/port setup. Do NOT silently "
                "enforce passivity to hide bugs."
            )
        ),
        details=details_out,
    )


def check_reciprocity(
    net: NetworkData,
    *,
    tol: float | None = None,
    artifact_origin: str = "em_simulation",
    z_ref_ohm: float = 50.0,
    measured_mask: np.ndarray | None = None,
    differential_pairs: list[tuple[int, int]] | None = None,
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
            details={"abstention_kind": "not_applicable"},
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
            renorm.s[worst_idx],
            worst_freq,
            differential_pairs=differential_pairs,
            port_names=net.port_names,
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


def _hamiltonian_imag_freqs(
    a_mat: np.ndarray,
    b_mat: np.ndarray,
    c_mat: np.ndarray,
    d_mat: np.ndarray,
    gamma: float,
    *,
    imag_tol: float = 1e-4,
    near_imag_tol: float = 5e-3,
    near_hits_out: list[float] | None = None,
) -> tuple[list[float], str]:
    """Return ``(w_hits, status)`` for the Boyd-Balakrishnan Hamiltonian pencil.

    For a strictly stable continuous-time system (A, B, C, D), sigma_max(G(jw)) crosses
    gamma iff jw is a purely imaginary eigenvalue of H(gamma) (Boyd, Balakrishnan & Kabamba
    1989; Grivet-Talocia & Gustavsen 2016). When cond(R) > 1e6 or cond(Q) > 1e6, switches
    to the inversion-free (2n + n_in + n_out) generalized bounded-real pencil (H_ext, E_ext).
    ``status`` is one of ``"ok"``, ``"extended_pencil"``, or ``"ill_conditioned"``.
    """
    n_state = int(a_mat.shape[0])
    n_out, n_in = d_mat.shape
    eye_in = np.eye(n_in, dtype=np.complex128)
    eye_out = np.eye(n_out, dtype=np.complex128)
    r_mat = d_mat.conj().T @ d_mat - (gamma * gamma) * eye_in
    q_mat = d_mat @ d_mat.conj().T - (gamma * gamma) * eye_out
    cond_r = float(np.linalg.cond(r_mat))
    cond_q = float(np.linalg.cond(q_mat))
    r_sv_min = float(np.min(np.linalg.svd(r_mat, compute_uv=False)))
    q_sv_min = float(np.min(np.linalg.svd(q_mat, compute_uv=False)))
    sv_floor = 1e-6 * gamma * gamma
    use_extended = (
        not (
            math.isfinite(cond_r)
            and math.isfinite(cond_q)
            and math.isfinite(r_sv_min)
            and math.isfinite(q_sv_min)
        )
        or cond_r > 1e6
        or cond_q > 1e6
        or r_sv_min < sv_floor
        or q_sv_min < sv_floor
    )

    try:
        if use_extended:
            z_nn = np.zeros((n_state, n_state), dtype=np.complex128)
            z_no = np.zeros((n_state, n_out), dtype=np.complex128)
            z_ni = np.zeros((n_state, n_in), dtype=np.complex128)
            z_on = np.zeros((n_out, n_state), dtype=np.complex128)
            z_in = np.zeros((n_in, n_state), dtype=np.complex128)
            h_ext = np.block(
                [
                    [a_mat, z_nn, b_mat, z_no],
                    [z_nn, -a_mat.conj().T, z_ni, -c_mat.conj().T],
                    [c_mat, z_on, d_mat, -gamma * eye_out],
                    [z_in, b_mat.conj().T, -gamma * eye_in, d_mat.conj().T],
                ]
            )
            e_ext = np.zeros_like(h_ext)
            e_ext[: 2 * n_state, : 2 * n_state] = np.eye(2 * n_state, dtype=np.complex128)
            eigvals = scipy_linalg.eigvals(h_ext, e_ext)
            status = "extended_pencil"
        else:
            r_inv_dh = np.linalg.solve(r_mat, d_mat.conj().T)
            r_inv_bh = np.linalg.solve(r_mat, b_mat.conj().T)
            q_inv_c = np.linalg.solve(q_mat, c_mat)

            h11 = a_mat - b_mat @ r_inv_dh @ c_mat
            h12 = -b_mat @ r_inv_bh
            h21 = (gamma * gamma) * (c_mat.conj().T @ q_inv_c)
            h22 = -h11.conj().T
            h_mat = np.block([[h11, h12], [h21, h22]])
            eigvals = scipy_linalg.eigvals(h_mat)
            status = "ok"
    except (np.linalg.LinAlgError, ValueError):
        return [], "ill_conditioned"

    a_scale = max(1.0, float(np.linalg.norm(a_mat, ord=np.inf))) if n_state > 0 else 1.0
    ev_cap = 1e12 * a_scale
    w_hits: list[float] = []
    near_hits: list[float] = []
    for ev in eigvals:
        if not (math.isfinite(ev.real) and math.isfinite(ev.imag)):
            continue
        if ev.imag <= 0.0 or (use_extended and abs(ev.imag) > ev_cap):
            continue
        scale = max(1.0, abs(ev.imag))
        rel_re = abs(ev.real) / scale
        if rel_re <= imag_tol:
            w_hits.append(float(ev.imag))
        elif rel_re <= near_imag_tol:
            near_hits.append(float(ev.imag))
    w_hits.sort()
    if near_hits_out is not None and near_hits:
        near_hits_out.extend(sorted(near_hits))
    return w_hits, status


def _refine_interval_peak(
    eval_fn: Any,
    w_a: float,
    w_b: float,
    *,
    n_sub: int = 17,
    n_gs: int = 18,
) -> tuple[float, float]:
    """Find maximum of scalar eval_fn(w) on (w_a, w_b) via midpoint/sub-grid + golden-section."""
    if w_b <= w_a:
        return w_a, float(eval_fn(w_a))
    # Always include exact midpoint plus a dense interior sub-grid.
    grid = np.linspace(w_a, w_b, max(3, int(n_sub)))
    best_i = 0
    best_v = -1.0
    vals = [float(eval_fn(float(w))) for w in grid]
    for idx, v in enumerate(vals):
        if v > best_v:
            best_v = v
            best_i = idx
    # Local golden-section maximization around the best sub-grid point.
    lo = float(grid[max(0, best_i - 1)])
    hi = float(grid[min(len(grid) - 1, best_i + 1)])
    inv_phi = (math.sqrt(5.0) - 1.0) * 0.5
    c = hi - inv_phi * (hi - lo)
    d = lo + inv_phi * (hi - lo)
    fc = float(eval_fn(c))
    fd = float(eval_fn(d))
    for _ in range(max(0, int(n_gs))):
        if fc < fd:
            lo = c
            c = d
            fc = fd
            d = lo + inv_phi * (hi - lo)
            fd = float(eval_fn(d))
        else:
            hi = d
            d = c
            fd = fc
            c = hi - inv_phi * (hi - lo)
            fc = float(eval_fn(c))
    w_opt = 0.5 * (lo + hi)
    v_opt = float(eval_fn(w_opt))
    if v_opt >= best_v:
        return w_opt, v_opt
    return float(grid[best_i]), best_v


def _collect_inter_crossing_probes(
    eval_fn: Any,
    w_hits: list[float],
    pole_imags: list[float],
) -> tuple[float | None, float]:
    """Probe Hamiltonian crossings, every interior inter-crossing interval, and LHP poles."""
    peak_w: float | None = None
    peak_val = 0.0

    def _consider(w_cand: float, val: float) -> None:
        nonlocal peak_w, peak_val
        if 0.0 < w_cand < 1.0 and math.isfinite(val) and val > peak_val:
            peak_val = val
            peak_w = float(w_cand)

    hits_in = sorted({float(w) for w in w_hits if 0.0 < w < 1.0})
    for wh in hits_in:
        _consider(wh, float(eval_fn(wh)))

    # Key RF-007 fix: between every consecutive Hamiltonian crossing (w_k, w_{k+1}),
    # probe midpoint (w_k + w_{k+1}) / 2 + sub-grid + golden-section peak refinement.
    for idx in range(len(hits_in) - 1):
        wa, wb = hits_in[idx], hits_in[idx + 1]
        if wb - wa > 1e-9:
            _consider(0.5 * (wa + wb), float(eval_fn(0.5 * (wa + wb))))
            wp, vp = _refine_interval_peak(eval_fn, wa, wb)
            _consider(wp, vp)

    # Probe LHP pole imaginary parts in case eigenvalue tolerance clipped a sharp spike.
    for pim in pole_imags:
        if 0.0 < pim < 1.0:
            _consider(pim, float(eval_fn(pim)))
    return peak_w, peak_val


def check_intergrid_passivity(
    net: NetworkData,
    *,
    tol: float | None = None,
    artifact_origin: str = "em_simulation",
    z_ref_ohm: float = 50.0,
    max_order: int = 18,
    fit_rel_tol: float = 0.04,
) -> CheckResult:
    """Detect passivity violations strictly BETWEEN discrete frequency samples.

    Fits a strictly stable rational state-space (A, B, C, D) model on normalized frequency
    using AAA/Loewner poles (no silent passivity enforcement, no nonlinear optimization),
    then checks imaginary-axis eigenvalues of the Boyd-Balakrishnan Hamiltonian matrix
    H(gamma) with gamma = 1 + tol. Candidate violations are verified by evaluating the
    fitted rational model at each eigenfrequency; poor fits abstain honestly (OUT_OF_SCOPE).
    """
    rule_id = "checks.forensics.intergrid_passivity"
    if not net.is_finite or not net.is_freq_strictly_ascending or net.n_freqs < 11:
        return CheckResult(
            rule_id=rule_id,
            category="forensics",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.OUT_OF_SCOPE,
            message="Abstained: requires >= 11 finite strictly ascending frequency points.",
        )
    if net.n_ports > 128:
        return CheckResult(
            rule_id=rule_id,
            category="forensics",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.OUT_OF_SCOPE,
            message=(
                f"Abstained: Hamiltonian inter-grid passivity supports N <= 128 ports "
                f"(exact full-matrix for N <= 16, subspace k=8 lower bound for 17 <= N <= 128; "
                f"got {net.n_ports})."
            ),
        )
    use_subspace_k8 = net.n_ports > 16
    evidence_scope = "subspace_lower_bound_k8" if use_subspace_k8 else "full_matrix_exact"

    eff_tol = _DEFAULT_PASSIVITY_TOL.get(artifact_origin, 1e-3) if tol is None else tol
    gamma = 1.0 + max(eff_tol, 1e-4)
    try:
        renorm = renormalize_network(net, z_ref=z_ref_ohm)
    except (ValueError, np.linalg.LinAlgError) as exc:
        return CheckResult(
            rule_id=rule_id,
            category="forensics",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.OUT_OF_SCOPE,
            message=f"Abstained: power-wave renormalization failed ({exc}).",
        )

    freqs = renorm.freq_hz
    f_lo = float(freqs[0])
    f_hi = float(freqs[-1])
    f_span = max(f_hi - f_lo, 1.0)
    f_norm = (freqs - f_lo) / f_span
    s_laplace = 1j * f_norm  # normalized s = j*w on w in [0, 1]

    # Subsample very dense sweeps for fast deterministic AAA pole discovery.
    if freqs.size > 201:
        sub = np.linspace(0, freqs.size - 1, 201, dtype=int)
        fn_fit = f_norm[sub]
        s_fit = renorm.s[sub]
    else:
        fn_fit = f_norm
        s_fit = renorm.s
    sl_fit = 1j * fn_fit

    # Compute a unitary common/per-port delay-peeled matrix S_peeled(f) = D(f) S(f) D(f)
    # (D(f) unitary => sigma_max(S_peeled(f)) == sigma_max(S(f)) at EVERY real frequency!).
    # Both AAA pole discovery and the coupled MIMO state-space fit MUST operate on this
    # exact same delay-peeled matrix so poles and transfer data stay mathematically aligned.
    n_ports = renorm.n_ports
    f_used_full = freqs
    sub_idx = np.linspace(0, freqs.size - 1, 201, dtype=int) if freqs.size > 201 else None
    f_used_fit = freqs[sub_idx] if sub_idx is not None else freqs

    def _est_delay(sig: np.ndarray, f_arr: np.ndarray) -> float:
        d_w = 2.0 * math.pi * np.diff(f_arr)
        d_phi = np.angle(sig[1:] * np.conj(sig[:-1]))
        valid_d = (np.abs(sig[1:]) > 1e-6) & (np.abs(sig[:-1]) > 1e-6) & (d_w > 0.0)
        if int(np.sum(valid_d)) >= 3:
            tau = max(0.0, -float(np.median(d_phi[valid_d] / d_w[valid_d])))
            # Only peel genuine propagation delays (>= 0.1 cycle across the sweep) so a
            # resonator's local phase slope is not distorted into spurious RHP poles.
            return tau if tau * f_span >= 0.1 else 0.0
        return 0.0

    port_delays = np.zeros(n_ports, dtype=np.float64)
    # Prefer off-diagonal transmission pair with highest energy for symmetric port delay split;
    # for 2-port networks also check reflection delays when S11/S22 carry clear energy.
    best_tx: tuple[float, int, int] | None = None
    for i in range(n_ports):
        for j in range(n_ports):
            if i == j:
                continue
            e_ij = float(np.mean(np.abs(s_fit[:, i, j]) ** 2))
            if e_ij > 1e-6 and (best_tx is None or e_ij > best_tx[0]):
                best_tx = (e_ij, i, j)
    if best_tx is not None:
        tau_tx = _est_delay(s_fit[:, best_tx[1], best_tx[2]], f_used_fit)
        port_delays[:] = 0.5 * tau_tx
    elif n_ports >= 1:
        for p_idx in range(n_ports):
            if float(np.mean(np.abs(s_fit[:, p_idx, p_idx]) ** 2)) > 1e-6:
                port_delays[p_idx] = 0.5 * _est_delay(s_fit[:, p_idx, p_idx], f_used_fit)

    # Apply unitary diagonal delay peeling D(f) = diag(exp(+j 2 pi f tau_k))
    d_full = np.exp(1j * 2.0 * math.pi * f_used_full[:, None] * port_delays[None, :])
    s_peeled_full = renorm.s * d_full[:, :, None] * d_full[:, None, :]
    s_peeled_fit = s_peeled_full[sub_idx] if sub_idx is not None else s_peeled_full
    mimo_delay_peeled_ps = [round(float(t * 1e12), 4) for t in port_delays]

    # Collect strictly LHP poles from active channels via AAA barycentric fitting
    # on delay-peeled envelopes (captures sharp inter-grid bumps via Lorentzian tails).
    pole_candidates: list[complex] = []
    flat_channels = 0
    worst_grid_sigma = float(
        np.max(np.linalg.svd(renorm.s, compute_uv=False))
    )
    # Sort by energy PLUS high-curvature score across ALL N >= 2 networks so weak
    # narrowband spikes (e.g. low-energy S14/S41 or ports 19-20) are never skipped.
    pair_energies: list[tuple[float, int, int]] = []
    all_entries_flat = True
    for i in range(n_ports):
        for j in range(n_ports):
            ch_ij = s_peeled_fit[:, i, j]
            e_ij = float(np.mean(np.abs(ch_ij) ** 2))
            ch_mean = complex(np.mean(ch_ij))
            ch_dev = float(np.max(np.abs(ch_ij - ch_mean)))
            ch_flat_tol = min(1e-3, 0.25 * max(gamma - abs(ch_mean), 0.0))
            if ch_dev > max(ch_flat_tol, 1e-12):
                # Allow pure constant-magnitude residual linear-phase delay channels.
                ch_is_pure_delay = False
                if ch_ij.size >= 3 and float(np.min(np.abs(ch_ij))) > 1e-6:
                    d_w_ch = 2.0 * math.pi * np.diff(f_used_fit)
                    d_ph_ch = np.angle(ch_ij[1:] * np.conj(ch_ij[:-1]))
                    tau_ch = -float(np.median(d_ph_ch / d_w_ch))
                    ch_res_p = ch_ij * np.exp(1j * 2.0 * math.pi * f_used_fit * tau_ch)
                    ch_res_mean = complex(np.mean(ch_res_p))
                    ch_res_dev = float(np.max(np.abs(ch_res_p - ch_res_mean)))
                    ch_is_pure_delay = ch_res_dev <= max(ch_flat_tol, 1e-12)
                if not ch_is_pure_delay:
                    all_entries_flat = False
            curv_ij = float(np.max(np.abs(np.diff(ch_ij, n=2)))) if ch_ij.size >= 3 else 0.0
            score_ij = (4.0 * curv_ij * curv_ij) + (4.0 * ch_dev * ch_dev) + e_ij
            if e_ij > 1e-6 or curv_ij > 1e-3 or ch_dev > 1e-3:
                pair_energies.append((score_ij, i, j))
    pair_energies.sort(reverse=True)

    # Check active channels directly on the unitary delay-peeled matrix S_peeled(f)
    # and harvest LHP poles for the coupled MIMO state-space Hamiltonian pencil.
    siso_violations: list[dict[str, float | str]] = []
    siso_ill_conditioned = False
    for _, i, j in pair_energies[:8]:
        env = s_peeled_fit[:, i, j]
        # Check if delay-peeled envelope is essentially constant (pure matched/delay line).
        # Shrink the flatness tolerance when |env_mean| approaches gamma so a subtle tail of
        # a narrowband inter-grid pole cannot hide behind the flat-channel fast path (RED-1B).
        env_mean = complex(np.mean(env))
        env_dev = float(np.max(np.abs(env - env_mean)))
        flat_tol = min(1e-3, 0.25 * max(gamma - abs(env_mean), 0.0))
        if env_dev <= max(flat_tol, 1e-12) and abs(env_mean) < gamma:
            flat_channels += 1
            continue
        z_fit = np.asarray(1j * fn_fit, dtype=np.complex128)
        try:
            zj, fj, wj = aaa_fit(
                z_fit,
                env,
                tol=1e-4,
                max_order=min(max_order, max(4, fn_fit.size // 3)),
            )
            poles = aaa_poles(zj, wj)
        except Exception:
            continue
        # Never hide genuine RHP poles — only build stable Hamiltonian from LHP poles.
        env_fit_vals = np.array([], dtype=np.complex128)
        if zj.size >= 2:
            from rfauto_contract.checks.aaa import aaa_eval

            env_fit_vals = aaa_eval(z_fit, zj, fj, wj)
            rel_err_ch = float(np.linalg.norm(env - env_fit_vals)) / max(
                float(np.linalg.norm(env)), 1e-12
            )
        else:
            rel_err_ch = 1.0
        # Retain the symmetric normalized conjugate band [-1.05, 1.05] so real lumped
        # filters whose negative-frequency conjugate poles sit below -0.05 (e.g. baseband /
        # wideband sweeps) keep exact rational residuals without dropping conjugate pairs.
        lhp_ch = [
            complex(p)
            for p in poles
            if math.isfinite(p.real)
            and math.isfinite(p.imag)
            and p.real < -1e-6
            and -1.05 <= p.imag <= 1.05
        ]
        # Build SISO state-space Hamiltonian directly on delay-peeled unitary envelope
        # (D(f) is unitary so |S_peeled_ij| == |S_ij| everywhere on real axis!).
        if lhp_ch and rel_err_ch <= fit_rel_tol:
            pole_candidates.extend(lhp_ch)
            n_p = len(lhp_ch)
            cauchy = 1.0 / (sl_fit[:, None] - np.asarray(lhp_ch, dtype=np.complex128)[None, :])
            reg_mat = np.hstack([cauchy, np.ones((sl_fit.size, 1), dtype=np.complex128)])
            coef, _, _, _ = np.linalg.lstsq(reg_mat, env, rcond=None)
            res_ch = coef[:n_p]
            d_ch = coef[n_p]
            pred_ch = reg_mat @ coef
            ls_rel = float(np.linalg.norm(env - pred_ch)) / max(float(np.linalg.norm(env)), 1e-12)
            if ls_rel <= fit_rel_tol and abs(d_ch) < gamma:
                a_siso = np.diag(np.asarray(lhp_ch, dtype=np.complex128))
                b_siso = np.ones((n_p, 1), dtype=np.complex128)
                c_siso = res_ch.reshape(1, n_p)
                d_siso = np.array([[d_ch]], dtype=np.complex128)
                near_siso: list[float] = []
                w_hits, siso_status = _hamiltonian_imag_freqs(
                    a_siso, b_siso, c_siso, d_siso, gamma, near_hits_out=near_siso
                )
                if siso_status == "ill_conditioned":
                    siso_ill_conditioned = True
                p_arr_ch = np.asarray(lhp_ch, dtype=np.complex128)

                def _eval_siso(
                    w_val: float,
                    _d: complex = complex(d_ch),
                    _r: np.ndarray = res_ch,
                    _p: np.ndarray = p_arr_ch,
                ) -> float:
                    return float(abs(complex(_d + np.sum(_r / (1j * w_val - _p)))))

                peak_w, peak_mag = _collect_inter_crossing_probes(
                    _eval_siso, w_hits, [float(p.imag) for p in lhp_ch] + near_siso
                )
                if peak_w is not None and peak_mag > gamma + max(2e-3, 1.5 * ls_rel):
                    f_viol = f_lo + peak_w * f_span
                    # Reject false positives sitting on a grid point if discrete grid passed.
                    nearest_dist = float(np.min(np.abs(freqs - f_viol)))
                    df_med = float(np.median(np.diff(freqs)))
                    if nearest_dist > 0.02 * df_med or peak_mag > max(
                        gamma, worst_grid_sigma + 1e-3
                    ):
                        siso_violations.append(
                            {
                                "pair": f"S{i + 1}{j + 1}",
                                "freq_hz": float(f_viol),
                                "sigma_lower_bound": round(peak_mag, 6),
                                "fit_rel_err": round(ls_rel, 6),
                            }
                        )
            elif ls_rel <= fit_rel_tol and abs(d_ch) >= gamma:
                # Non-bounded direct feedthrough (|d_ch| >= gamma): do not let spurious
                # out-of-band poles emit a false hard FAIL on a grid-passive channel.
                siso_ill_conditioned = True

    # Deduplicate shared poles (cluster within 1e-3) for coupled MIMO Hamiltonian pencil.
    unique_poles: list[complex] = []
    for p in sorted(pole_candidates, key=lambda c: (round(c.imag, 4), round(c.real, 4))):
        if not any(abs(p - q) < 1e-3 for q in unique_poles):
            unique_poles.append(p)
    unique_poles = unique_poles[: min(len(unique_poles), max_order)]

    mimo_peak_sigma = 0.0
    mimo_peak_freq: float | None = None
    mimo_fit_rel: float | None = None
    mimo_w_hits: list[float] = []
    mimo_ham_status: str | None = None
    abstain_reason: str | None = None
    if unique_poles:
        # For 17 <= N <= 128, project S_peeled onto deterministic top-k=8 SVD subspace
        # S_sub = U_k^H S_peeled V_k (unitary => sigma_max(S_sub) <= sigma_max(S)).
        if use_subspace_k8:
            k_sub = min(8, n_ports)
            s_centered_sub = s_peeled_full - np.mean(s_peeled_full, axis=0, keepdims=True)
            s_stack_r = s_centered_sub.transpose(1, 0, 2).reshape(n_ports, -1)
            u_all, _, _ = np.linalg.svd(s_stack_r, full_matrices=False)
            u_k = u_all[:, :k_sub]
            s_stack_c = s_centered_sub.reshape(-1, n_ports)
            _, _, vh_all = np.linalg.svd(s_stack_c, full_matrices=False)
            v_k = vh_all[:k_sub, :].conj().T
            s_mimo_full = np.einsum("ai,fab,bj->fij", u_k.conj(), s_peeled_full, v_k)
            n_mimo_ports = k_sub
        else:
            s_mimo_full = s_peeled_full
            n_mimo_ports = n_ports
        p_arr = np.asarray(unique_poles, dtype=np.complex128)
        n_m = p_arr.size
        cauchy_m = 1.0 / (s_laplace[:, None] - p_arr[None, :])
        phi = np.hstack([cauchy_m, np.ones((s_laplace.size, 1), dtype=np.complex128)])
        cond_phi = float(np.linalg.cond(phi))
        # Check conditioning honestly before trusting the fit (1-port & multi-port alike).
        if not math.isfinite(cond_phi) or cond_phi >= 1e9:
            abstain_reason = (
                f"MIMO Cauchy regressor ill-conditioned (cond={cond_phi:.2e} >= 1e9)"
            )
        else:
            # Fit MIMO state-space on the SAME delay-peeled unitary matrix (or k=8 projection)!
            y_flat = s_mimo_full.reshape(s_laplace.size, n_mimo_ports * n_mimo_ports)
            coef_m, _, _, _ = np.linalg.lstsq(phi, y_flat, rcond=None)
            pred_m = phi @ coef_m
            rel_m = float(np.linalg.norm(y_flat - pred_m)) / max(
                float(np.linalg.norm(y_flat)), 1e-12
            )
            mimo_fit_rel = rel_m
            rel_gate = min(fit_rel_tol, 0.015)
            if rel_m > rel_gate:
                abstain_reason = (
                    f"MIMO rational fit error exceeds threshold "
                    f"(rel_err={rel_m:.4f} > {rel_gate:.4f})"
                )
            else:
                r_mats = coef_m[:n_m, :].reshape(n_m, n_mimo_ports, n_mimo_ports)
                d_mat = coef_m[n_m, :].reshape(n_mimo_ports, n_mimo_ports)
                # Build complex state-space realization (A, B, C, D) of size n_m * n_mimo_ports;
                # never skip gamma - 1e-6 <= d_sv < gamma (extended pencil handles near-singular D).
                eye_p = np.eye(n_mimo_ports, dtype=np.complex128)
                a_m = np.kron(np.diag(p_arr), eye_p)
                b_m = np.vstack([eye_p for _ in range(n_m)])
                c_m = np.hstack([r_mats[k] for k in range(n_m)])
                mimo_near_hits: list[float] = []
                raw_hits, mimo_ham_status = _hamiltonian_imag_freqs(
                    a_m, b_m, c_m, d_mat, gamma, near_hits_out=mimo_near_hits
                )
                mimo_w_hits = [w for w in raw_hits if 0.0 < w < 1.0]
                if mimo_ham_status == "ill_conditioned":
                    abstain_reason = "MIMO Hamiltonian generalized pencil ill-conditioned"

                def _eval_mimo(
                    w_val: float,
                    _dm: np.ndarray = d_mat,
                    _rm: np.ndarray = r_mats,
                    _pa: np.ndarray = p_arr,
                ) -> float:
                    g_val = _dm + np.sum(
                        _rm / (1j * w_val - _pa)[:, None, None], axis=0
                    )
                    return float(np.max(np.linalg.svd(g_val, compute_uv=False)))

                m_peak_w, m_peak_sig = _collect_inter_crossing_probes(
                    _eval_mimo,
                    mimo_w_hits,
                    [float(p.imag) for p in unique_poles] + mimo_near_hits,
                )
                if m_peak_w is not None and m_peak_sig > mimo_peak_sigma:
                    mimo_peak_sigma = m_peak_sig
                    mimo_peak_freq = float(f_lo + m_peak_w * f_span)
    if siso_ill_conditioned and abstain_reason is None and worst_grid_sigma <= gamma:
        abstain_reason = "SISO Hamiltonian pencil ill-conditioned or |d_ch| >= gamma"

    if siso_violations:
        siso_violations.sort(key=lambda d: float(d["sigma_lower_bound"]), reverse=True)
        top = siso_violations[0]
        peak_s = float(top["sigma_lower_bound"])
        f_v = float(top["freq_hz"])
        return CheckResult(
            rule_id=rule_id,
            category="forensics",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.FAIL,
            measured=peak_s,
            limit=gamma,
            margin=gamma - peak_s,
            units="sigma_max",
            worst_freq_hz=f_v,
            assumptions_checked=[
                "device.passive == True",
                f"artifact_origin == {artifact_origin}",
                "hamiltonian_imag_axis_pencil",
            ],
            provenance=(
                "Boyd-Balakrishnan-Kabamba (1989) Hamiltonian pencil imaginary-axis test "
                "on AAA/Loewner rational fit (read-only; no passivity enforcement)."
            ),
            message=(
                f"Inter-grid passivity violation detected on {top['pair']} near "
                f"{f_v/1e9:.4g} GHz: rational peak |{top['pair']}|={peak_s:.5f} > "
                f"{gamma:.5f} (discrete grid max={worst_grid_sigma:.5f})."
            ),
            remediation_hint=(
                "Refine the frequency sweep around the flagged inter-grid frequency. "
                "Do NOT silently enforce passivity to mask uncaptured gain spikes."
            ),
            details={
                "method": "hamiltonian_aaa_rational",
                "evidence_scope": evidence_scope,
                "grid_max_sigma": round(worst_grid_sigma, 6),
                "siso_violations": siso_violations,
                "mimo_fit_rel_err": round(mimo_fit_rel, 6) if mimo_fit_rel is not None else None,
                "hamiltonian_hits_count": len(mimo_w_hits),
                "poles_used": len(unique_poles),
                "mimo_delay_peeled_ps": mimo_delay_peeled_ps,
            },
        )

    mimo_margin_gate = gamma + max(2e-3, 1.5 * (mimo_fit_rel or 0.0))
    if mimo_peak_freq is not None and mimo_peak_sigma > mimo_margin_gate:
        return CheckResult(
            rule_id=rule_id,
            category="forensics",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.FAIL,
            measured=mimo_peak_sigma,
            limit=gamma,
            margin=gamma - mimo_peak_sigma,
            units="sigma_max",
            worst_freq_hz=mimo_peak_freq,
            assumptions_checked=[
                "device.passive == True",
                f"artifact_origin == {artifact_origin}",
                "mimo_hamiltonian_imag_axis_pencil",
            ],
            provenance=(
                "Boyd-Balakrishnan-Kabamba (1989) coupled MIMO Hamiltonian pencil test "
                "on shared-pole rational state-space (read-only)."
            ),
            message=(
                f"Inter-grid coupled passivity violation detected near "
                f"{mimo_peak_freq/1e9:.4g} GHz: sigma_max={mimo_peak_sigma:.5f} > "
                f"{gamma:.5f} (discrete grid max={worst_grid_sigma:.5f})."
            ),
            remediation_hint=(
                "Refine frequency samples around the flagged frequency and inspect port/mesh "
                "convergence. Never apply silent passivity enforcement."
            ),
            details={
                "method": "hamiltonian_mimo_shared_pole",
                "evidence_scope": evidence_scope,
                "grid_max_sigma": round(worst_grid_sigma, 6),
                "mimo_fit_rel_err": round(mimo_fit_rel, 6) if mimo_fit_rel is not None else None,
                "hamiltonian_hits_count": len(mimo_w_hits),
                "poles_used": len(unique_poles),
                "mimo_delay_peeled_ps": mimo_delay_peeled_ps,
            },
        )

    if not pole_candidates:
        if flat_channels > 0 and all_entries_flat and worst_grid_sigma < gamma:
            return CheckResult(
                rule_id=rule_id,
                category="forensics",
                tier=VerdictTier.CONDITIONAL_BOUND,
                status=CheckStatus.PASS,
                measured=round(worst_grid_sigma, 6),
                limit=gamma,
                margin=round(gamma - worst_grid_sigma, 6),
                units="sigma_max",
                provenance=(
                    "Boyd-Balakrishnan-Kabamba (1989) Hamiltonian pencil check "
                    "(constant delay-peeled envelope; zero poles required)."
                ),
                message=(
                    f"Inter-grid passivity PASS: constant delay-peeled envelope "
                    f"({flat_channels} channel(s)), max sigma={worst_grid_sigma:.5f} < "
                    f"{gamma:.5f}."
                ),
                details={
                    "method": "hamiltonian_constant_envelope",
                    "evidence_scope": evidence_scope,
                    "grid_max_sigma": round(worst_grid_sigma, 6),
                    "flat_channels": flat_channels,
                    "poles_used": 0,
                },
            )
        return CheckResult(
            rule_id=rule_id,
            category="forensics",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.OUT_OF_SCOPE,
            message=(
                "Abstained: could not construct a well-conditioned strictly stable rational "
                "model for inter-grid Hamiltonian passivity verification."
            ),
            details={
                "method": "hamiltonian_aaa_rational",
                "evidence_scope": evidence_scope,
                "grid_max_sigma": round(worst_grid_sigma, 6),
                "poles_used": 0,
            },
        )

    if abstain_reason is not None:
        return CheckResult(
            rule_id=rule_id,
            category="forensics",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.OUT_OF_SCOPE,
            message=f"Abstained: {abstain_reason}.",
            details={
                "method": "hamiltonian_aaa_rational",
                "evidence_scope": evidence_scope,
                "evidence_complete": False,
                "signoff_eligible": False,
                "abstain_reason": abstain_reason,
                "grid_max_sigma": round(worst_grid_sigma, 6),
                "mimo_fit_rel_err": round(mimo_fit_rel, 6) if mimo_fit_rel is not None else None,
                "hamiltonian_hits_count": len(mimo_w_hits),
                "hamiltonian_status": mimo_ham_status,
                "poles_used": len(unique_poles),
                "mimo_delay_peeled_ps": mimo_delay_peeled_ps,
            },
        )

    eff_measured = max(worst_grid_sigma, mimo_peak_sigma)
    if eff_measured > gamma:
        if worst_grid_sigma <= gamma:
            # Discrete grid is passive and the rational peak lies inside fit error
            # (<= mimo_margin_gate): abstain rather than false-FAIL or negative-margin PASS.
            reason = (
                f"rational inter-grid overshoot ({mimo_peak_sigma:.5f} > {gamma:.5f}) "
                f"falls within fit uncertainty gate ({mimo_margin_gate:.5f})"
            )
            return CheckResult(
                rule_id=rule_id,
                category="forensics",
                tier=VerdictTier.CONDITIONAL_BOUND,
                status=CheckStatus.OUT_OF_SCOPE,
                measured=round(eff_measured, 6),
                limit=gamma,
                margin=round(gamma - eff_measured, 6),
                units="sigma_max",
                worst_freq_hz=mimo_peak_freq,
                message=f"Abstained: {reason}.",
                details={
                    "method": "hamiltonian_aaa_rational",
                    "evidence_scope": evidence_scope,
                    "evidence_complete": False,
                    "signoff_eligible": False,
                    "abstain_reason": reason,
                    "grid_max_sigma": round(worst_grid_sigma, 6),
                    "mimo_fit_rel_err": (
                        round(mimo_fit_rel, 6) if mimo_fit_rel is not None else None
                    ),
                    "hamiltonian_hits_count": len(mimo_w_hits),
                    "hamiltonian_status": mimo_ham_status,
                    "poles_used": len(unique_poles),
                    "mimo_delay_peeled_ps": mimo_delay_peeled_ps,
                },
            )
        worst_f = mimo_peak_freq
        if worst_f is None:
            grid_svs = np.max(np.linalg.svd(renorm.s, compute_uv=False), axis=1)
            worst_f = float(freqs[int(np.argmax(grid_svs))])
        return CheckResult(
            rule_id=rule_id,
            category="forensics",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.FAIL,
            measured=round(eff_measured, 6),
            limit=gamma,
            margin=round(gamma - eff_measured, 6),
            units="sigma_max",
            worst_freq_hz=worst_f,
            assumptions_checked=[
                "device.passive == True",
                f"artifact_origin == {artifact_origin}",
            ],
            provenance=(
                "Boyd-Balakrishnan-Kabamba (1989) Hamiltonian pencil imaginary-axis test "
                "on AAA/Loewner rational fit (read-only)."
            ),
            message=(
                f"Inter-grid passivity FAIL: max sigma={eff_measured:.5f} exceeds "
                f"limit={gamma:.5f} (margin={gamma - eff_measured:.5f})."
            ),
            remediation_hint=(
                "Inspect the passivity violation around worst_freq_hz and refine the sweep. "
                "Never silently apply passivity enforcement."
            ),
            details={
                "method": "hamiltonian_aaa_rational",
                "evidence_scope": evidence_scope,
                "grid_max_sigma": round(worst_grid_sigma, 6),
                "mimo_fit_rel_err": round(mimo_fit_rel, 6) if mimo_fit_rel is not None else None,
                "hamiltonian_hits_count": len(mimo_w_hits),
                "hamiltonian_status": mimo_ham_status,
                "poles_used": len(unique_poles),
                "mimo_delay_peeled_ps": mimo_delay_peeled_ps,
            },
        )
    return CheckResult(
        rule_id=rule_id,
        category="forensics",
        tier=VerdictTier.CONDITIONAL_BOUND,
        status=CheckStatus.PASS,
        measured=round(eff_measured, 6),
        limit=gamma,
        margin=round(gamma - eff_measured, 6),
        units="sigma_max",
        provenance=(
            "Boyd-Balakrishnan-Kabamba (1989) Hamiltonian pencil imaginary-axis test "
            "on AAA/Loewner rational fit (read-only)."
        ),
        message=(
            f"Inter-grid passivity PASS: no Hamiltonian imaginary-axis crossing above "
            f"{gamma:.5f} (poles={len(unique_poles)}, max sigma={eff_measured:.5f})."
        ),
        details={
            "method": "hamiltonian_aaa_rational",
            "evidence_scope": evidence_scope,
            "grid_max_sigma": round(worst_grid_sigma, 6),
            "mimo_fit_rel_err": round(mimo_fit_rel, 6) if mimo_fit_rel is not None else None,
            "hamiltonian_hits_count": len(mimo_w_hits),
            "hamiltonian_status": mimo_ham_status,
            "poles_used": len(unique_poles),
            "mimo_delay_peeled_ps": mimo_delay_peeled_ps,
        },
    )


def check_bosma_noise_consistency(
    net: NetworkData,
    *,
    is_passive: bool = True,
    tol_db: float = 0.5,
) -> CheckResult:
    """Verify Bosma passive-noise thermal-equilibrium consistency when NoiseData pairs with S.

    For a passive 2-port in thermal equilibrium at T0, F(Gamma_s) = 1 / G_a(Gamma_s)
    (Bosma 1967; Hillbrand & Russer 1976). Therefore, at every overlapping frequency,
    Fmin_lin >= 1 / G_a_max (lower bound for any passive device at T >= T0), and for
    equilibrium devices Fmin_lin ~ 1 / G_a_max.
    """
    rule_id = "checks.forensics.bosma_noise_consistency"
    if net.noise is None:
        return CheckResult(
            rule_id=rule_id,
            category="forensics",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.OUT_OF_SCOPE,
            message="Abstained: network carries no NoiseData block.",
        )
    if net.n_ports != 2 or not net.is_finite:
        return CheckResult(
            rule_id=rule_id,
            category="forensics",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.OUT_OF_SCOPE,
            message="Abstained: Bosma consistency requires a finite 2-port network.",
        )
    nf = net.noise
    nf_issues = nf.integrity_issues()
    if nf_issues:
        return CheckResult(
            rule_id=rule_id,
            category="forensics",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.FAIL,
            message=(
                "Bosma check aborted: noise block fails PSD/integrity "
                f"({'; '.join(nf_issues)})."
            ),
            details={"noise_integrity_issues": nf_issues},
        )
    if not is_passive:
        return CheckResult(
            rule_id=rule_id,
            category="forensics",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.OUT_OF_SCOPE,
            message="Abstained: Bosma equilibrium equality applies to passive 2-ports only.",
        )

    f_lo, f_hi = float(net.freq_hz[0]), float(net.freq_hz[-1])
    overlap = (nf.freq_hz >= f_lo) & (nf.freq_hz <= f_hi)
    if not bool(np.any(overlap)):
        return CheckResult(
            rule_id=rule_id,
            category="forensics",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.OUT_OF_SCOPE,
            message="Abstained: noise frequencies do not overlap S-parameter sweep.",
        )

    f_ov = nf.freq_hz[overlap]
    nfmin_ov = nf.nfmin_db[overlap]
    # Interpolate S-parameters at noise frequencies and compute maximum available power gain G_a.
    s_ov = np.empty((f_ov.size, 2, 2), dtype=np.complex128)
    for r in range(2):
        for c in range(2):
            s_ov[:, r, c] = np.interp(f_ov, net.freq_hz, net.s[:, r, c].real) + 1j * np.interp(
                f_ov, net.freq_hz, net.s[:, r, c].imag
            )
    s11, s12, s21, s22 = s_ov[:, 0, 0], s_ov[:, 0, 1], s_ov[:, 1, 0], s_ov[:, 1, 1]
    delta = s11 * s22 - s12 * s21
    num_k = 1.0 - np.abs(s11) ** 2 - np.abs(s22) ** 2 + np.abs(delta) ** 2
    den_k = 2.0 * np.maximum(np.abs(s12 * s21), 1e-15)
    k_val = num_k / den_k
    # For a passive 2-port with |S21| > 0, MAG = |S21/S12| * (K - sqrt(K^2 - 1)).
    s21_mag = np.abs(s21)
    s12_mag = np.abs(s12)
    valid = (s21_mag > 1e-6) & (s12_mag > 1e-6) & (k_val >= 1.0 - 1e-9)
    if not bool(np.any(valid)):
        return CheckResult(
            rule_id=rule_id,
            category="forensics",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.OUT_OF_SCOPE,
            message="Abstained: S-parameter points lack valid passive MAG for Bosma comparison.",
        )

    k_v = np.maximum(k_val[valid], 1.0)
    mag_lin = (s21_mag[valid] / s12_mag[valid]) * (k_v - np.sqrt(np.maximum(k_v * k_v - 1.0, 0.0)))
    mag_lin = np.clip(mag_lin, 1e-12, 1.0 + 1e-3)
    bosma_fmin_db = -10.0 * np.log10(mag_lin)
    meas_fmin_db = nfmin_ov[valid]
    diff_db = meas_fmin_db - bosma_fmin_db
    # Passive device at T >= T0 cannot have NFmin strictly below -10*log10(MAG) - tol_db.
    min_diff = float(np.min(diff_db))
    worst_abs_diff = float(np.max(np.abs(diff_db)))
    idx_bad = int(np.argmin(diff_db))
    worst_freq = float(f_ov[valid][idx_bad])

    if min_diff < -tol_db:
        return CheckResult(
            rule_id=rule_id,
            category="forensics",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.FAIL,
            measured=round(float(meas_fmin_db[idx_bad]), 4),
            limit=round(float(bosma_fmin_db[idx_bad]), 4),
            margin=round(min_diff, 4),
            units="dB",
            worst_freq_hz=worst_freq,
            provenance="Bosma (1967) passive noise-wave theorem: NFmin >= -10*log10(MAG) at T0.",
            message=(
                f"Bosma passive-noise violation at {worst_freq/1e9:.4g} GHz: "
                f"NFmin={float(meas_fmin_db[idx_bad]):.2f} dB < "
                f"loss-implied floor {float(bosma_fmin_db[idx_bad]):.2f} dB."
            ),
            details={
                "min_diff_db": round(min_diff, 4),
                "max_abs_diff_db": round(worst_abs_diff, 4),
                "tol_db": tol_db,
            },
        )

    status = CheckStatus.PASS if worst_abs_diff <= tol_db else CheckStatus.WARN
    return CheckResult(
        rule_id=rule_id,
        category="forensics",
        tier=VerdictTier.CONDITIONAL_BOUND,
        status=status,
        measured=round(worst_abs_diff, 4),
        limit=tol_db,
        margin=round(tol_db - worst_abs_diff, 4),
        units="dB",
        worst_freq_hz=worst_freq,
        provenance="Bosma (1967) passive noise-wave theorem: NFmin = -10*log10(MAG) at T0.",
        message=(
            f"Bosma passive-noise consistency {'PASS' if status == CheckStatus.PASS else 'WARN'}: "
            f"max|NFmin - IL_avail|={worst_abs_diff:.3f} dB (tol={tol_db:.2f} dB)."
        ),
        details={
            "min_diff_db": round(min_diff, 4),
            "max_abs_diff_db": round(worst_abs_diff, 4),
            "tol_db": tol_db,
        },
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
                r_pas = check_passivity(
                    nominal,
                    tol=spec.forensics.passivity_tol,
                    artifact_origin=origin,
                    measured_mask=measured_mask,
                )
                results.append(r_pas)
                if r_pas.status == CheckStatus.PASS and measured_mask is None:
                    results.append(
                        check_intergrid_passivity(
                            nominal,
                            tol=spec.forensics.passivity_tol,
                            artifact_origin=origin,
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
                        details={"abstention_kind": "not_applicable"},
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
                        details={"abstention_kind": "not_applicable"},
                    )
                )
        return results
