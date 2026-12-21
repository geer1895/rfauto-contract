"""Rule B3: Analytical Pick matrix + Helton (1981) direct jw-axis bound for discrete .s1p loads.

Important: Per spectral-stability theory, rational RHP-zero extraction from noisy discrete .s1p
data is mathematically ill-posed (-50 dB VNA noise splits a single real RHP zero into 4-6
spurious zeros). Discrete .s1p evaluation therefore uses Helton's direct jw-axis generalized
eigenvalue test with noise-ball relaxation and 5 mandatory OUT_OF_SCOPE guards.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy import linalg

from rfauto_contract.checks.undersampling import check_undersampling
from rfauto_contract.core.enums import CheckStatus, ComparisonOp, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractSpec, NetworkData
from rfauto_contract.core.units import db_to_linear_mag, parse_db, parse_frequency_hz
from rfauto_contract.io.contract_loader import resolve_relative_path
from rfauto_contract.io.touchstone import TouchstoneLoadError, load_touchstone


def pick_matrix(
    points: npt.NDArray[np.complex128],
    values: npt.NDArray[np.complex128],
    rho: float,
) -> npt.NDArray[np.complex128]:
    """Construct the normalized Pick matrix P_ij(rho) = (1 - w_i w_j* / rho^2) / (p_i + p_j*)."""
    p = np.asarray(points, dtype=np.complex128).ravel()
    w = np.asarray(values, dtype=np.complex128).ravel()
    if p.shape != w.shape or p.size == 0:
        raise ValueError("points and values must be non-empty 1D arrays of equal length.")
    if np.any(p.real <= 0.0):
        raise ValueError("All Pick interpolation points must lie strictly in the RHP (Re(p) > 0).")
    if not (rho > 0.0 and math.isfinite(rho)):
        raise ValueError(f"rho must be finite and > 0, got {rho!r}")

    denom = p[:, np.newaxis] + np.conj(p[np.newaxis, :])
    numer = 1.0 - (w[:, np.newaxis] * np.conj(w[np.newaxis, :])) / (rho * rho)
    mat = numer / denom
    return np.asarray(0.5 * (mat + np.conj(mat.T)), dtype=np.complex128)


def solve_pick_min_rho(
    points: npt.NDArray[np.complex128],
    values: npt.NDArray[np.complex128],
    *,
    tol: float = 1e-10,
) -> float:
    """Return the minimum rho > 0 such that the analytical Pick matrix P(rho) is PSD."""
    p = np.asarray(points, dtype=np.complex128).ravel()
    w = np.asarray(values, dtype=np.complex128).ravel()
    if p.shape != w.shape or p.size == 0:
        raise ValueError("points and values must be non-empty 1D arrays of equal length.")
    if np.any(p.real <= 0.0):
        raise ValueError("All Pick interpolation points must lie strictly in the RHP (Re(p) > 0).")

    denom = p[:, np.newaxis] + np.conj(p[np.newaxis, :])
    a_mat = 0.5 * (1.0 / denom + np.conj((1.0 / denom).T))
    b_raw = (w[:, np.newaxis] * np.conj(w[np.newaxis, :])) / denom
    b_mat = 0.5 * (b_raw + np.conj(b_raw.T))

    eigvals = linalg.eigvalsh(b_mat, a_mat)
    lambda_max = float(np.max(eigvals.real))
    if lambda_max <= 0.0:
        return 0.0
    rho_ge = math.sqrt(lambda_max)

    lo = max(0.0, rho_ge * 0.5)
    hi = max(rho_ge * 1.5, 1e-6)
    while float(np.min(linalg.eigvalsh(pick_matrix(p, w, hi)))) < -1e-11:
        hi *= 2.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if mid <= 0.0:
            break
        if float(np.min(linalg.eigvalsh(pick_matrix(p, w, mid)))) >= -1e-11:
            hi = mid
        else:
            lo = mid
        if hi - lo <= tol * max(1.0, hi):
            break
    return float(max(rho_ge, 0.5 * (lo + hi)) if abs(rho_ge - hi) > 1e-5 else rho_ge)


def _outer_from_abs(mag: npt.NDArray[np.float64]) -> npt.NDArray[np.complex128]:
    """Compute the outer H^infty(D) spectral factor with prescribed boundary modulus."""
    logm = np.log(np.maximum(mag, 1e-12))
    hat = np.fft.fft(logm) / logm.size
    an = np.zeros_like(hat)
    half = logm.size // 2
    an[0] = hat[0]
    an[1:half] = 2.0 * hat[1:half]
    an[half] = hat[half]
    return np.asarray(np.exp(np.fft.ifft(an * logm.size)), dtype=np.complex128)


def _helton_hankel_norm(
    gamma_l_band: npt.NDArray[np.complex128],
    band_weight: npt.NDArray[np.float64],
    rho: float,
    *,
    noise_floor: float,
    order_m: int,
) -> float:
    """Evaluate Helton (1981) Nehari-AAK Hankel norm ||H(c / R_o)||_2 via FFT outer factoring."""
    n_theta = gamma_l_band.size
    in_band_mask = band_weight > 0.0
    center = np.zeros(n_theta, dtype=np.complex128)
    radius = np.ones(n_theta, dtype=np.float64)

    g = gamma_l_band[in_band_mask]
    w_m = band_weight[in_band_mask]
    g_mag2 = np.minimum(np.abs(g) ** 2, 1.0 - 1e-6)
    # Log-linear C^1 cosine relaxation (rho in interior -> 1.0 at edges) avoids Gibbs overshoot
    # and guarantees a strict necessary lower bound.
    r_base = rho**w_m
    r_eff = np.minimum(0.9999, r_base + (2.0 * noise_floor) / np.maximum(1.0 - g_mag2, 1e-4))
    r2 = r_eff * r_eff
    denom = 1.0 - r2 * g_mag2
    center[in_band_mask] = np.conj(g) * (1.0 - r2) / denom
    radius[in_band_mask] = np.maximum(r_eff * (1.0 - g_mag2) / denom, 1e-6)

    r_o = _outer_from_abs(radius)
    q = center / r_o
    q_hat = np.fft.fft(q) / n_theta
    idx = np.arange(order_m)[:, np.newaxis] + np.arange(order_m)[np.newaxis, :] + 1
    hankel = q_hat[(-idx) % n_theta]
    return float(linalg.svdvals(hankel)[0])


def _helton_is_feasible(
    gamma_l_band: npt.NDArray[np.complex128],
    band_weight: npt.NDArray[np.float64],
    rho: float,
    *,
    noise_floor: float,
    order_m: int,
) -> bool:
    """Helton (1981) feasibility test: solvable iff ||Hankel(c / R_o)||_2 <= 1."""
    if rho >= 1.0 - 1e-6:
        return True
    if rho <= 0.0:
        return False
    return (
        _helton_hankel_norm(
            gamma_l_band, band_weight, rho, noise_floor=noise_floor, order_m=order_m
        )
        <= 1.0 + 1e-3
    )


def _estimate_single_resonance_q_bf(
    net: NetworkData, f_low_hz: float, f_high_hz: float
) -> float | None:
    """Estimate local single-resonance Yaghjian-Best Q_Z0 auxiliary Bode-Fano reference."""
    mask = (net.freq_hz >= f_low_hz) & (net.freq_hz <= f_high_hz)
    if int(np.sum(mask)) < 5:
        return None
    freqs = net.freq_hz[mask]
    s11 = net.s[mask, 0, 0]
    z0 = float(np.real(net.z0_matrix()[0, 0]))
    denom = np.where(np.abs(1.0 - s11) > 1e-6, 1.0 - s11, np.nan)
    z_in = z0 * (1.0 + s11) / denom
    r_in = z_in.real
    x_in = z_in.imag
    if not (np.all(np.isfinite(r_in)) and np.all(np.isfinite(x_in))):
        return None
    # Check if there is a clear single resonance (sign change of X).
    res_idx = int(np.argmin(np.abs(x_in)))
    if r_in[res_idx] <= 1e-3 or res_idx == 0 or res_idx == freqs.size - 1:
        return None
    w = 2.0 * np.pi * freqs
    dz_dw = np.gradient(z_in, w)
    q_z0 = float(w[res_idx] * abs(dz_dw[res_idx]) / (2.0 * r_in[res_idx]))
    if not math.isfinite(q_z0) or q_z0 <= 0.1:
        return None
    fbw = (f_high_hz - f_low_hz) / math.sqrt(f_low_hz * f_high_hz)
    # Auxiliary Bode-Fano lower bound: |Gamma| >= exp(-pi / (Q_Z0 * FBW))
    return float(math.exp(-math.pi / (q_z0 * fbw)))


def compute_s1p_helton_min_rho(
    net: NetworkData,
    f_low_hz: float,
    f_high_hz: float,
    *,
    noise_floor: float = 0.0,
    order_m: int = 96,
    n_theta: int = 2048,
    taper_frac: float = 0.05,
) -> tuple[float, dict[str, Any]]:
    """Compute a rigorous necessary lower bound on |Gamma_m| directly from jw-axis .s1p data.

    Uses Helton (1981) Cayley-mapped unit-circle outer spectral factorization + Nehari Hankel
    norm with passband C^1 cosine edge relaxation, noise-ball relaxation, and unconstrained
    passive out-of-band boundary (R=1, c=0).
    """
    w_low = 2.0 * math.pi * f_low_hz
    w_high = 2.0 * math.pi * f_high_hz
    w0 = math.sqrt(w_low * w_high)
    bw = f_high_hz - f_low_hz

    # Use ascending theta in [0, 2*pi) aligned with FFT frequency ordering.
    theta = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False) + (math.pi / n_theta)
    z = np.exp(1j * theta)
    w_theta = (w0 * (1.0 + z) / (1.0 - z)).imag
    f_abs = np.abs(w_theta) / (2.0 * math.pi)
    edge_dist = np.minimum(f_abs - f_low_hz, f_high_hz - f_abs)
    w_lin = np.clip(edge_dist / max(taper_frac * bw, 1e-6), 0.0, 1.0)
    band_weight = np.asarray(0.5 * (1.0 - np.cos(math.pi * w_lin)), dtype=np.float64)
    in_band = band_weight > 0.0

    # Interpolate complex load reflection directly along the measured jw axis.
    s_re = np.interp(f_abs, net.freq_hz, net.s[:, 0, 0].real)
    s_im = np.interp(f_abs, net.freq_hz, net.s[:, 0, 0].imag)
    gamma_l = s_re + 1j * np.where(w_theta >= 0.0, s_im, -s_im)

    if not np.any(in_band):
        return 0.0, {"method": "helton_1981_direct_jw", "in_band_theta_pts": 0}

    lo, hi = 1e-4, 1.0 - 1e-4
    if not _helton_is_feasible(gamma_l, band_weight, hi, noise_floor=noise_floor, order_m=order_m):
        rho_helton = 1.0
    elif _helton_is_feasible(gamma_l, band_weight, lo, noise_floor=noise_floor, order_m=order_m):
        rho_helton = 0.0
    else:
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            if _helton_is_feasible(
                gamma_l, band_weight, mid, noise_floor=noise_floor, order_m=order_m
            ):
                hi = mid
            else:
                lo = mid
            if hi - lo <= 1e-4:
                break
        rho_helton = float(lo)

    aux_q_bf = _estimate_single_resonance_q_bf(net, f_low_hz, f_high_hz)
    return rho_helton, {
        "method": "helton_1981_direct_jw",
        "order_m": order_m,
        "n_theta": n_theta,
        "in_band_theta_pts": int(np.sum(in_band)),
        "noise_floor": noise_floor,
        "rho_helton": rho_helton,
        "auxiliary_single_resonance_bf_rho": aux_q_bf,
    }


def compute_s1p_pick_min_rho(
    net: NetworkData,
    f_low_hz: float,
    f_high_hz: float,
    *,
    noise_floor: float = 0.0,
    fit_err_db_tol: float = -35.0,
) -> tuple[float, dict[str, Any]] | None:
    """Backward-compatible wrapper routing discrete .s1p loads to Helton (1981) direct jw test."""
    _ = fit_err_db_tol
    return compute_s1p_helton_min_rho(net, f_low_hz, f_high_hz, noise_floor=noise_floor)


def _resolve_target_s11_db(spec: ContractSpec, config: dict[str, Any]) -> float | None:
    if config.get("target_s11_db") is not None:
        return parse_db(config["target_s11_db"])
    for rule in spec.specs:
        if (
            rule.metric == "s_db"
            and rule.port_in == 1
            and rule.port_out == 1
            and rule.op in (ComparisonOp.LE, ComparisonOp.LT)
        ):
            try:
                return parse_db(rule.limit)
            except ValueError:
                continue
    return None


class NevanlinnaPickRule:
    """B3: Analytical Pick matrix + Helton (1981) direct jw-axis bound for discrete .s1p loads."""

    rule_id = "bounds.nevanlinna_pick"
    provenance = (
        "J. W. Helton, IEEE Trans. Circuits Syst., 1981; "
        "D. C. Youla, IEEE Trans. Circuit Theory, 1964; "
        "P. Delsarte, Y. Genin & Y. Kamp, Int. J. Circuit Theory Appl., 1981."
    )

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        assumptions: list[str] = []

        if not spec.device.passive:
            return False, assumptions, "device.passive is False."
        assumptions.append("device.passive == True")

        # Guard 5: Non-Foster / time-varying matching exemption.
        is_lossless_lti = (
            config.get("matching_network_lossless") is True
            or config.get("passive_lti_matching") is True
        )
        if not is_lossless_lti:
            return (
                False,
                assumptions,
                "passive_lti_matching / matching_network_lossless must be explicitly True.",
            )
        assumptions.append("passive_lti_matching == True")

        has_direct = "rhp_points" in config and "rhp_values" in config
        has_sparam = bool(config.get("load_sparam"))
        if not has_direct and not has_sparam:
            return (
                False,
                assumptions,
                "Provide either 'load_sparam' (.s1p) or ('rhp_points', 'rhp_values').",
            )

        if has_sparam:
            sparam_path = resolve_relative_path(config["load_sparam"], base_dir)
            if not sparam_path.exists():
                return False, assumptions, f"load_sparam file not found: {sparam_path}"
            if config.get("f_low") is None or config.get("f_high") is None:
                return False, assumptions, "load_sparam mode requires 'f_low' and 'f_high'."
            assumptions.append(f"load_sparam = {sparam_path.name}")
        else:
            assumptions.append("direct analytical RHP Pick interpolation constraints")

        if _resolve_target_s11_db(spec, config) is None:
            return False, assumptions, "Missing target_s11_db (and no S11 <= spec found)."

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

        target_db = _resolve_target_s11_db(spec, config)
        assert target_db is not None

        details: dict[str, Any] = {}
        tier = VerdictTier.HARD_VIOLATION

        if "rhp_points" in config and "rhp_values" in config:
            pts = np.array([complex(p) for p in config["rhp_points"]], dtype=np.complex128)
            vals = np.array([complex(v) for v in config["rhp_values"]], dtype=np.complex128)
            if np.any(pts.real <= 0.0):
                return CheckResult(
                    rule_id=self.rule_id,
                    category="bound",
                    tier=tier,
                    status=CheckStatus.OUT_OF_SCOPE,
                    assumptions_checked=assumptions,
                    provenance=self.provenance,
                    message="Abstained: all rhp_points must have Re(p) > 0.",
                )
            rho_min = solve_pick_min_rho(pts, vals)
            details["mode"] = "direct_pick"
        else:
            tier = VerdictTier.CONDITIONAL_BOUND
            sparam_path = resolve_relative_path(config["load_sparam"], base_dir)
            try:
                net = load_touchstone(sparam_path)
            except TouchstoneLoadError as exc:
                return CheckResult(
                    rule_id=self.rule_id,
                    category="bound",
                    tier=tier,
                    status=CheckStatus.OUT_OF_SCOPE,
                    assumptions_checked=assumptions,
                    provenance=self.provenance,
                    message=f"Abstained: failed to load .s1p ({exc}).",
                )

            if net.n_ports != 1 or not net.is_finite or not net.is_freq_strictly_ascending:
                return CheckResult(
                    rule_id=self.rule_id,
                    category="bound",
                    tier=tier,
                    status=CheckStatus.OUT_OF_SCOPE,
                    assumptions_checked=assumptions,
                    provenance=self.provenance,
                    message="Abstained: load_sparam must be a finite, ascending 1-port .s1p.",
                )

            raw_noise = config.get("vna_noise_floor", spec.forensics.vna_noise_floor)
            if raw_noise is not None:
                noise_floor = db_to_linear_mag(parse_db(raw_noise))
            elif spec.device.artifact_origin == "vna_measurement":
                noise_floor = 3e-3
            else:
                noise_floor = 0.0

            # Guard 1: Passive / calibration bound check.
            max_gamma = float(np.max(np.abs(net.s[:, 0, 0])))
            if max_gamma > 1.0 + max(noise_floor, 1e-6):
                return CheckResult(
                    rule_id=self.rule_id,
                    category="bound",
                    tier=tier,
                    status=CheckStatus.OUT_OF_SCOPE,
                    assumptions_checked=assumptions,
                    provenance=self.provenance,
                    message=(
                        f"Abstained (LOAD_NONPASSIVE): max|S_L|={max_gamma:.6f} > "
                        f"1 + noise ({1.0 + max(noise_floor, 1e-6):.6f})."
                    ),
                )

            # Guard 3: Forbid out-of-band extrapolation.
            f_low = parse_frequency_hz(config["f_low"])
            f_high = parse_frequency_hz(config["f_high"])
            if f_low < float(net.freq_hz[0]) or f_high > float(net.freq_hz[-1]) or f_low >= f_high:
                return CheckResult(
                    rule_id=self.rule_id,
                    category="bound",
                    tier=tier,
                    status=CheckStatus.OUT_OF_SCOPE,
                    assumptions_checked=assumptions,
                    provenance=self.provenance,
                    message=(
                        "Abstained (OUT_OF_BAND_EXTRAPOLATION): requested matching band "
                        f"[{f_low/1e9:.3g}, {f_high/1e9:.3g}] GHz lies outside .s1p range "
                        f"[{net.freq_hz[0]/1e9:.3g}, {net.freq_hz[-1]/1e9:.3g}] GHz."
                    ),
                )

            # Guard 2: In-band total-reflection boundary singularity.
            in_band_mask = (net.freq_hz >= f_low) & (net.freq_hz <= f_high)
            if not np.any(in_band_mask):
                return CheckResult(
                    rule_id=self.rule_id,
                    category="bound",
                    tier=tier,
                    status=CheckStatus.OUT_OF_SCOPE,
                    assumptions_checked=assumptions,
                    provenance=self.provenance,
                    message="Abstained: no .s1p frequency samples inside requested matching band.",
                )
            max_band_gamma = float(np.max(np.abs(net.s[in_band_mask, 0, 0])))
            singularity_limit = 1.0 - max(0.01, 2.0 * noise_floor)
            if max_band_gamma > singularity_limit:
                return CheckResult(
                    rule_id=self.rule_id,
                    category="bound",
                    tier=tier,
                    status=CheckStatus.OUT_OF_SCOPE,
                    assumptions_checked=assumptions,
                    provenance=self.provenance,
                    message=(
                        f"Abstained (NEAR_UNIT_CIRCLE_SINGULARITY): in-band max|S_L|="
                        f"{max_band_gamma:.5f} > {singularity_limit:.5f}."
                    ),
                )

            # Guard 4: Undersampled load check.
            if config.get("skip_sampling_guard") is not True:
                samp = check_undersampling(net)
                if samp.status == CheckStatus.WARN:
                    return CheckResult(
                        rule_id=self.rule_id,
                        category="bound",
                        tier=tier,
                        status=CheckStatus.OUT_OF_SCOPE,
                        assumptions_checked=assumptions,
                        provenance=self.provenance,
                        message=(
                            "Abstained (LOAD_UNDERSAMPLED): load .s1p failed undersampling check; "
                            "refine sweep before evaluating Helton matching limit."
                        ),
                    )

            rho_min, details = compute_s1p_helton_min_rho(
                net, f_low, f_high, noise_floor=noise_floor
            )
            details["mode"] = "s1p_helton_direct_jw"

        rl_best_db = 20.0 * math.log10(max(rho_min, 1e-15)) if rho_min > 0.0 else -math.inf
        margin_db = target_db - rl_best_db if math.isfinite(rl_best_db) else math.inf
        passed = margin_db >= 0.0
        details["rho_min"] = rho_min

        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=tier,
            status=CheckStatus.PASS if passed else CheckStatus.FAIL,
            measured=target_db,
            limit=rl_best_db if math.isfinite(rl_best_db) else None,
            margin=margin_db if math.isfinite(margin_db) else None,
            units="dB",
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"Helton/Pick necessary lower bound on max|Gamma_m| = {rho_min:.4f} "
                f"({rl_best_db:.2f} dB); target is {target_db:.2f} dB."
                if math.isfinite(rl_best_db)
                else f"No active reflection floor detected on band; target {target_db:.2f} dB OK."
            ),
            remediation_hint=(
                None
                if passed
                else (
                    f"Target S11 ({target_db:.2f} dB) exceeds the lossless matching limit "
                    f"({rl_best_db:.2f} dB) by {-margin_db:.2f} dB."
                )
            ),
            details=details,
        )
