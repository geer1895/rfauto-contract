"""Rule B14: 2-port stability circles (C_S, R_S, C_L, R_L), K/B1/mu/mu', MAG/MSG & N-port audit."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractSpec, NetworkData
from rfauto_contract.core.units import parse_bool, parse_frequency_hz
from rfauto_contract.io.contract_loader import resolve_relative_path
from rfauto_contract.io.touchstone import TouchstoneLoadError, load_touchstone


def compute_stability_circles(
    s: npt.NDArray[np.complex128],
) -> dict[str, npt.NDArray[np.float64] | npt.NDArray[np.complex128]]:
    """Compute source/load stability circles plus Edwards-Sinsky mu and mu' arrays."""
    s11 = s[:, 0, 0]
    s12 = s[:, 0, 1]
    s21 = s[:, 1, 0]
    s22 = s[:, 1, 1]
    delta = s11 * s22 - s12 * s21
    prod_mag = np.abs(s12 * s21)
    delta_sq = np.abs(delta) ** 2

    den_s = np.abs(s11) ** 2 - delta_sq
    den_l = np.abs(s22) ** 2 - delta_sq
    c_s = np.conj(s11 - delta * np.conj(s22)) / np.where(np.abs(den_s) > 1e-12, den_s, np.nan)
    r_s = prod_mag / np.where(np.abs(den_s) > 1e-12, np.abs(den_s), np.nan)
    c_l = np.conj(s22 - delta * np.conj(s11)) / np.where(np.abs(den_l) > 1e-12, den_l, np.nan)
    r_l = prod_mag / np.where(np.abs(den_l) > 1e-12, np.abs(den_l), np.nan)

    mu_den = np.abs(s22 - delta * np.conj(s11)) + prod_mag
    mu_p_den = np.abs(s11 - delta * np.conj(s22)) + prod_mag
    mu = (1.0 - np.abs(s11) ** 2) / np.maximum(mu_den, 1e-15)
    mu_prime = (1.0 - np.abs(s22) ** 2) / np.maximum(mu_p_den, 1e-15)

    return {
        "c_s": np.asarray(c_s, dtype=np.complex128),
        "r_s": np.asarray(r_s, dtype=np.float64),
        "c_l": np.asarray(c_l, dtype=np.complex128),
        "r_l": np.asarray(r_l, dtype=np.float64),
        "mu": np.asarray(mu, dtype=np.float64),
        "mu_prime": np.asarray(mu_prime, dtype=np.float64),
    }


def compute_b1_factor(s: npt.NDArray[np.complex128]) -> npt.NDArray[np.float64]:
    """Compute 2-port stability measure B1 = 1 + |S11|^2 - |S22|^2 - |Delta|^2."""
    s11 = s[:, 0, 0]
    s12 = s[:, 0, 1]
    s21 = s[:, 1, 0]
    s22 = s[:, 1, 1]
    delta = s11 * s22 - s12 * s21
    b1 = 1.0 + np.abs(s11) ** 2 - np.abs(s22) ** 2 - np.abs(delta) ** 2
    return np.asarray(b1.real, dtype=np.float64)


def _finite_float(val: float | complex | None, digits: int = 8) -> float | None:
    if val is None:
        return None
    fv = float(np.real(val))
    return round(fv, digits) if math.isfinite(fv) else None


def _complex_pair(val: complex) -> list[float] | None:
    re, im = float(val.real), float(val.imag)
    if math.isfinite(re) and math.isfinite(im):
        return [round(re, 8), round(im, 8)]
    return None


def _two_port_stability_summary(
    freqs: npt.NDArray[np.float64], s_mat: npt.NDArray[np.complex128]
) -> dict[str, Any]:
    """Compute compact 2-port Rollett/Edwards-Sinsky summary for a (F, 2, 2) block."""
    from rfauto_contract.bounds.active_two_port import compute_two_port_invariants

    inv = compute_two_port_invariants(s_mat)
    stab = compute_stability_circles(s_mat)
    k_arr = np.asarray(inv["k"], dtype=np.float64)
    b1_arr = compute_b1_factor(s_mat)
    mu1_arr = np.asarray(stab["mu"], dtype=np.float64)
    mu2_arr = np.asarray(stab["mu_prime"], dtype=np.float64)
    mag_arr = np.asarray(inv["mag_db"], dtype=np.float64)
    msg_arr = np.asarray(inv["msg_db"], dtype=np.float64)
    delta_mag = np.asarray(inv["delta_mag"], dtype=np.float64)
    worst_idx = int(np.argmin(np.minimum(mu1_arr, mu2_arr)))
    min_mu1 = float(np.nanmin(mu1_arr)) if np.any(np.isfinite(mu1_arr)) else float("nan")
    min_mu2 = float(np.nanmin(mu2_arr)) if np.any(np.isfinite(mu2_arr)) else float("nan")
    min_k = float(np.nanmin(k_arr)) if np.any(np.isfinite(k_arr)) else float("nan")
    min_b1 = float(np.nanmin(b1_arr)) if np.any(np.isfinite(b1_arr)) else float("nan")
    max_delta = float(np.nanmax(delta_mag))
    n_unstable = int(np.sum((mu1_arr <= 1.0) | (mu2_arr <= 1.0)))
    origin_unstable = bool(
        np.any(np.abs(s_mat[:, 0, 0]) >= 1.0) or np.any(np.abs(s_mat[:, 1, 1]) >= 1.0)
    )
    uncond_stable = (n_unstable == 0) and not origin_unstable
    rollett_uncond = bool(
        np.all(np.isfinite(k_arr) & (k_arr > 1.0) & (b1_arr > 0.0) & (delta_mag < 1.0))
    )
    max_mag = float(np.nanmax(mag_arr)) if np.any(np.isfinite(mag_arr)) else float("nan")
    max_msg = float(np.nanmax(msg_arr)) if np.any(np.isfinite(msg_arr)) else float("nan")
    return {
        "unconditionally_stable": bool(uncond_stable),
        "rollett_unconditionally_stable": rollett_uncond,
        "origin_50ohm_unstable": origin_unstable,
        "unstable_points": n_unstable,
        "worst_freq_hz": float(freqs[worst_idx]),
        "min_k": _finite_float(min_k),
        "min_b1": _finite_float(min_b1),
        "min_mu1": _finite_float(min_mu1),
        "min_mu2": _finite_float(min_mu2),
        "max_delta_mag": _finite_float(max_delta),
        "max_mag_db": _finite_float(max_mag),
        "max_msg_db": _finite_float(max_msg),
    }


def _multiport_nyquist_check(
    freqs: npt.NDArray[np.float64], s_mat: npt.NDArray[np.complex128]
) -> dict[str, Any]:
    """Read-only generalized Nyquist/determinant check for N-port networks.

    Evaluates det(I - S(f) * Gamma) across canonical passive uniform terminations
    Gamma = g * I (g in {1, -1, j, -j}) and checks spectral radius rho(S(f)) < 1.
    Passing this discrete corner screen is necessary (NOT sufficient for arbitrary
    passive loads); strict passivity sigma_max(S) < 1 remains the sufficient criterion.
    """
    n_ports = int(s_mat.shape[1])
    eye_n = np.eye(n_ports, dtype=np.complex128)
    eigvals = np.linalg.eigvals(s_mat)
    rho = np.max(np.abs(eigvals), axis=1)
    worst_rho_idx = int(np.argmax(rho))
    max_rho = float(rho[worst_rho_idx])

    corners = (1.0 + 0.0j, -1.0 + 0.0j, 1.0j, -1.0j)
    min_det_dist = math.inf
    worst_corner = "open"
    worst_det_freq = float(freqs[0])
    corner_names = ("open(+1)", "short(-1)", "ind(+j)", "cap(-j)")
    for g, cname in zip(corners, corner_names, strict=True):
        det_vals = np.linalg.det(eye_n[None, :, :] - g * s_mat)
        dists = np.abs(det_vals)
        idx = int(np.argmin(dists))
        d_min = float(dists[idx])
        if d_min < min_det_dist:
            min_det_dist = d_min
            worst_corner = cname
            worst_det_freq = float(freqs[idx])

    return {
        "max_spectral_radius": _finite_float(max_rho),
        "spectral_radius_lt_1": bool(max_rho < 1.0 - 1e-12),
        "worst_rho_freq_hz": float(freqs[worst_rho_idx]),
        "min_det_distance": _finite_float(min_det_dist),
        "worst_corner_termination": worst_corner,
        "worst_det_freq_hz": worst_det_freq,
        "corners_tested": list(corner_names),
        "note": (
            "Uniform corner Nyquist screen is necessary-only; arbitrary non-uniform passive "
            "terminations require sigma_max(S) < 1 (or exact structured singular value mu < 1)."
        ),
    }


def compute_stability_analysis(
    net: NetworkData,
    *,
    band_hz: tuple[float, float] | None = None,
    require_unconditional: bool = False,
    differential_pairs: list[tuple[int, int]] | None = None,
    z_ref: float = 50.0,
) -> dict[str, Any]:
    """Compute 2P stability, 2K-port differential/mixed-mode stability, or N-port audit."""
    if not math.isfinite(z_ref) or z_ref <= 0.0:
        raise ValueError(f"z_ref must be finite and > 0, got {z_ref!r}")
    freqs = net.freq_hz
    s_mat = net.s
    if band_hz is not None:
        f_lo, f_hi = band_hz
        mask = (freqs >= f_lo) & (freqs <= f_hi)
        if not np.any(mask):
            raise ValueError(
                f"No frequency samples in requested band [{f_lo / 1e9:.4g}, {f_hi / 1e9:.4g}] GHz."
            )
        freqs = freqs[mask]
        s_mat = s_mat[mask]

    if not np.all(np.isfinite(s_mat)):
        raise ValueError("Cannot compute stability analysis on non-finite S-parameters.")

    from rfauto_contract.core.renorm import needs_renormalization, renormalize_network

    z0_sub = net.z0[mask] if (band_hz is not None and net.z0.ndim == 2) else net.z0
    sub_net = NetworkData(freq_hz=freqs, s=s_mat, z0=z0_sub, name=net.name)
    if needs_renormalization(sub_net.z0_matrix(), z_ref):
        sub_net = renormalize_network(sub_net, z_ref=z_ref)
        s_mat = sub_net.s

    sv = np.linalg.svd(s_mat, compute_uv=False)
    sigma_max = np.max(sv, axis=1)
    worst_sig_idx = int(np.argmax(sigma_max))
    max_sigma = float(sigma_max[worst_sig_idx])
    passive_sufficient = max_sigma < 1.0 - 1e-12

    if net.n_ports != 2:
        nyquist = _multiport_nyquist_check(freqs, s_mat)
        # 2K-port differential/mixed-mode active stability (4P, 8P, 12P, ...).
        if net.n_ports >= 4 and net.n_ports % 2 == 0:
            from rfauto_contract.checks.mask_assertions import compute_mixed_mode_s

            k_pairs = net.n_ports // 2
            pairs = (
                differential_pairs
                if differential_pairs is not None
                else [(2 * idx + 1, 2 * idx + 2) for idx in range(k_pairs)]
            )
            mm_net = sub_net
            s_mm = compute_mixed_mode_s(mm_net.s, pairs)
            kp = len(pairs)
            s_dd = s_mm[:, :kp, :kp]
            s_dc = s_mm[:, :kp, kp:]
            s_cd = s_mm[:, kp:, :kp]
            s_cc = s_mm[:, kp:, kp:]

            sv_dc = np.linalg.svd(s_dc, compute_uv=False)
            sv_cd = np.linalg.svd(s_cd, compute_uv=False)
            max_sigma_dc = float(np.max(sv_dc))
            max_sigma_cd = float(np.max(sv_cd))
            max_cross = max(max_sigma_dc, max_sigma_cd)
            cross_db = 20.0 * math.log10(max(max_cross, 1e-15))
            decoupled_20db = max_cross < 0.1  # -20 dB cross-mode isolation

            if kp == 2:
                dd_summary = _two_port_stability_summary(freqs, s_dd)
                cc_summary = _two_port_stability_summary(freqs, s_cc)
                mu_dd_vals = [
                    v
                    for v in (dd_summary["min_mu1"], dd_summary["min_mu2"])
                    if v is not None
                ]
                mu_dd_min = min(mu_dd_vals) if mu_dd_vals else None
                mu_cc_vals = [
                    v
                    for v in (cc_summary["min_mu1"], cc_summary["min_mu2"])
                    if v is not None
                ]
                mu_cc_min = min(mu_cc_vals) if mu_cc_vals else None
                dd_stable = bool(dd_summary["unconditionally_stable"])
                cc_stable = bool(cc_summary["unconditionally_stable"])
                modal_stable = dd_stable and cc_stable and decoupled_20db
                uncond_flag = bool(passive_sufficient)
                if passive_sufficient:
                    status = "PASS"
                elif dd_stable and cc_stable and decoupled_20db:
                    status = "PASS" if not require_unconditional else "WARN"
                else:
                    status = "FAIL" if require_unconditional else "WARN"
                return {
                    "n_ports": net.n_ports,
                    "n_freqs": int(freqs.size),
                    "method": "mixed_mode_2k_stability",
                    "status": status,
                    "unconditionally_stable": uncond_flag,
                    "sufficient_passive_stable": bool(passive_sufficient),
                    "modal_decoupled_stable": modal_stable,
                    "max_sigma_max": round(max_sigma, 8),
                    "worst_freq_hz": float(freqs[worst_sig_idx]),
                    "differential_pairs": [list(p) for p in pairs],
                    "mu_dd_min": _finite_float(mu_dd_min) if mu_dd_min is not None else None,
                    "mu_cc_min": _finite_float(mu_cc_min) if mu_cc_min is not None else None,
                    "differential_mode": dd_summary,
                    "common_mode": cc_summary,
                    "cross_mode": {
                        "max_sigma_dc": round(max_sigma_dc, 8),
                        "max_sigma_cd": round(max_sigma_cd, 8),
                        "max_coupling_db": round(cross_db, 4),
                        "decoupled_20db": bool(decoupled_20db),
                    },
                    "nyquist_check": nyquist,
                    "note": (
                        "4-port mixed-mode stability evaluates exact Edwards-Sinsky mu1/mu2 on "
                        "2x2 DD and CC blocks plus cross-mode DC/CD coupling norms. "
                        "mu_DD > 1 & mu_CC > 1 is exact only when S_DC = S_CD = 0; nonzero "
                        "cross-mode coupling requires full 4-port mu/Nyquist verification."
                    ),
                }

            # Even N = 2K >= 6: report per-pair DD/CC max singular values & cross-mode norms.
            sv_dd = np.linalg.svd(s_dd, compute_uv=False)
            sv_cc = np.linalg.svd(s_cc, compute_uv=False)
            status = (
                "PASS"
                if passive_sufficient
                else ("FAIL" if require_unconditional else "WARN")
            )
            return {
                "n_ports": net.n_ports,
                "n_freqs": int(freqs.size),
                "method": "multiport_mixed_mode_and_passivity",
                "status": status,
                "unconditionally_stable": bool(passive_sufficient),
                "sufficient_passive_stable": bool(passive_sufficient),
                "max_sigma_max": round(max_sigma, 8),
                "worst_freq_hz": float(freqs[worst_sig_idx]),
                "differential_pairs": [list(p) for p in pairs],
                "dd_max_sigma_max": round(float(np.max(sv_dd)), 8),
                "cc_max_sigma_max": round(float(np.max(sv_cc)), 8),
                "cross_mode": {
                    "max_sigma_dc": round(max_sigma_dc, 8),
                    "max_sigma_cd": round(max_sigma_cd, 8),
                    "max_coupling_db": round(cross_db, 4),
                    "decoupled_20db": bool(decoupled_20db),
                },
                "nyquist_check": nyquist,
                "note": (
                    f"For {net.n_ports}-port ({kp}-pair) networks, sigma_max(S) < 1 is "
                    "sufficient for unconditional stability; mixed-mode DD/CC/DC/CD norms "
                    "and corner Nyquist determinant margins are reported as diagnostics."
                ),
            }

        # Odd N-port (e.g. 3-port, 5-port) or 1-port: strict passivity + Nyquist diagnostics.
        status = (
            "PASS"
            if passive_sufficient
            else ("FAIL" if require_unconditional else "WARN")
        )
        return {
            "n_ports": net.n_ports,
            "n_freqs": int(freqs.size),
            "method": "multiport_strict_passivity_and_nyquist",
            "status": status,
            "unconditionally_stable": bool(passive_sufficient),
            "sufficient_passive_stable": bool(passive_sufficient),
            "max_sigma_max": round(max_sigma, 8),
            "worst_freq_hz": float(freqs[worst_sig_idx]),
            "nyquist_check": nyquist,
            "note": (
                "For N != 2 odd-port networks, sigma_max(S) < 1 is a sufficient (not necessary) "
                "condition for unconditional stability across all passive terminations; "
                "generalized corner Nyquist margins are reported as necessary diagnostics."
            ),
        }

    from rfauto_contract.bounds.active_two_port import compute_two_port_invariants

    summary_2p = _two_port_stability_summary(freqs, s_mat)
    inv = compute_two_port_invariants(s_mat)
    stab = compute_stability_circles(s_mat)
    k_arr = np.asarray(inv["k"], dtype=np.float64)
    b1_arr = compute_b1_factor(s_mat)
    mu1_arr = np.asarray(stab["mu"], dtype=np.float64)
    mu2_arr = np.asarray(stab["mu_prime"], dtype=np.float64)
    mag_arr = np.asarray(inv["mag_db"], dtype=np.float64)
    msg_arr = np.asarray(inv["msg_db"], dtype=np.float64)
    c_s_arr = np.asarray(stab["c_s"], dtype=np.complex128)
    r_s_arr = np.asarray(stab["r_s"], dtype=np.float64)
    c_l_arr = np.asarray(stab["c_l"], dtype=np.complex128)
    r_l_arr = np.asarray(stab["r_l"], dtype=np.float64)

    worst_idx = int(np.argmin(np.minimum(mu1_arr, mu2_arr)))
    uncond_stable = bool(summary_2p["unconditionally_stable"])
    origin_unstable = bool(summary_2p["origin_50ohm_unstable"])
    n_unstable = int(summary_2p["unstable_points"])
    rollett_uncond = bool(summary_2p["rollett_unconditionally_stable"])

    # Compact worst-frequency circles + full arrays for programmatic callers.
    worst_circles = {
        "freq_hz": float(freqs[worst_idx]),
        "source": {
            "center": _complex_pair(complex(c_s_arr[worst_idx])),
            "radius": _finite_float(float(r_s_arr[worst_idx])),
            "origin_stable": bool(abs(s_mat[worst_idx, 1, 1]) < 1.0),
        },
        "load": {
            "center": _complex_pair(complex(c_l_arr[worst_idx])),
            "radius": _finite_float(float(r_l_arr[worst_idx])),
            "origin_stable": bool(abs(s_mat[worst_idx, 0, 0]) < 1.0),
        },
    }

    status = "PASS" if uncond_stable else ("FAIL" if require_unconditional else "WARN")
    return {
        "n_ports": 2,
        "n_freqs": int(freqs.size),
        "method": "two_port_rollett_edwards_sinsky",
        "status": status,
        "unconditionally_stable": uncond_stable,
        "rollett_unconditionally_stable": rollett_uncond,
        "sufficient_passive_stable": bool(passive_sufficient),
        "origin_50ohm_unstable": origin_unstable,
        "unstable_points": n_unstable,
        "worst_freq_hz": float(freqs[worst_idx]),
        "summary": {
            "min_k": summary_2p["min_k"],
            "min_b1": summary_2p["min_b1"],
            "min_mu1": summary_2p["min_mu1"],
            "min_mu2": summary_2p["min_mu2"],
            "max_delta_mag": summary_2p["max_delta_mag"],
            "max_sigma_max": _finite_float(max_sigma),
            "max_mag_db": summary_2p["max_mag_db"],
            "max_msg_db": summary_2p["max_msg_db"],
        },
        "worst_stability_circles": worst_circles,
        "series": {
            "freq_hz": [float(f) for f in freqs],
            "k": [_finite_float(v) for v in k_arr],
            "b1": [_finite_float(v) for v in b1_arr],
            "mu1": [_finite_float(v) for v in mu1_arr],
            "mu2": [_finite_float(v) for v in mu2_arr],
            "mag_db": [_finite_float(v) for v in mag_arr],
            "msg_db": [_finite_float(v) for v in msg_arr],
            "c_s": [_complex_pair(complex(v)) for v in c_s_arr],
            "r_s": [_finite_float(v) for v in r_s_arr],
            "c_l": [_complex_pair(complex(v)) for v in c_l_arr],
            "r_l": [_finite_float(v) for v in r_l_arr],
        },
    }


class StabilityCirclesRule:
    """B14: Evaluate Edwards-Sinsky mu/mu' unconditional stability and 50-Ohm risk."""

    rule_id = "bounds.stability_circles"
    provenance = "M. L. Edwards & J. H. Sinsky, IEEE TMTT, 1992; G. Gonzalez, Ch. 3."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = base_dir
        assumptions: list[str] = []
        if not spec.device.linear_small_signal:
            return False, assumptions, "device.linear_small_signal is False."
        assumptions.append("device.linear_small_signal == True")
        if spec.device.num_ports != 2:
            return False, assumptions, f"Requires 2-port device, got {spec.device.num_ports}."
        assumptions.append("device.num_ports == 2")
        if config.get("load_sparam") is None:
            return False, assumptions, "Missing required 'load_sparam' (.s2p file)."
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

        sp_path = resolve_relative_path(str(config["load_sparam"]), base_dir)
        try:
            net = load_touchstone(sp_path)
        except TouchstoneLoadError as exc:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.ERROR,
                provenance=self.provenance,
                message=str(exc),
            )
        if net.n_ports != 2:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.CONDITIONAL_BOUND,
                status=CheckStatus.OUT_OF_SCOPE,
                provenance=self.provenance,
                message=f"Abstained: expected 2-port .s2p, got {net.n_ports} ports.",
            )

        freqs = net.freq_hz
        s_mat = net.s
        z0_sub = net.z0
        if config.get("band") is not None:
            f_lo = parse_frequency_hz(config["band"][0])
            f_hi = parse_frequency_hz(config["band"][1])
            mask = (freqs >= f_lo) & (freqs <= f_hi)
            if not np.any(mask):
                return CheckResult(
                    rule_id=self.rule_id,
                    category="bound",
                    tier=VerdictTier.CONDITIONAL_BOUND,
                    status=CheckStatus.OUT_OF_SCOPE,
                    provenance=self.provenance,
                    message="Abstained: no frequency samples in requested band.",
                )
            freqs = freqs[mask]
            s_mat = s_mat[mask]
            if net.z0.ndim == 2:
                z0_sub = net.z0[mask]

        from rfauto_contract.core.renorm import needs_renormalization, renormalize_network

        z_ref = float(config.get("z_ref_ohm", 50.0))
        net_2p = NetworkData(freq_hz=freqs, s=s_mat, z0=z0_sub, name=net.name)
        if needs_renormalization(net_2p.z0_matrix(), z_ref):
            s_mat = renormalize_network(net_2p, z_ref=z_ref).s

        summary_2p = _two_port_stability_summary(freqs, s_mat)
        min_mu = float(summary_2p["min_mu1"]) if summary_2p["min_mu1"] is not None else math.nan
        min_mu_p = float(summary_2p["min_mu2"]) if summary_2p["min_mu2"] is not None else math.nan
        min_both = min(min_mu, min_mu_p)
        worst_f = float(summary_2p["worst_freq_hz"])
        n_unstable = int(summary_2p["unstable_points"])
        origin_unstable = bool(summary_2p["origin_50ohm_unstable"])
        require_uncond = parse_bool(config.get("require_unconditional", False), default=False)
        tier = VerdictTier.HARD_VIOLATION if require_uncond else VerdictTier.CONDITIONAL_BOUND
        if bool(summary_2p["unconditionally_stable"]):
            status = CheckStatus.PASS
            msg = (
                f"Unconditionally stable across {freqs.size} pts: "
                f"min(mu)={min_mu:.3f}, min(mu')={min_mu_p:.3f} (> 1.0)."
            )
            hint = None
        else:
            status = CheckStatus.FAIL if require_uncond else CheckStatus.WARN
            msg = (
                f"Conditionally stable ({n_unstable}/{freqs.size} pts have mu or mu' <= 1.0; "
                f"worst={min_both:.3f} at {worst_f/1e9:.4g} GHz, "
                f"50-Ohm origin unstable={origin_unstable})."
            )
            hint = (
                "Add resistive stabilization (series gate/base or shunt drain/collector resistor) "
                "or verify source/load impedances stay outside the unstable circles."
            )
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=tier,
            status=status,
            measured=min_both,
            limit=1.0,
            margin=min_both - 1.0 if math.isfinite(min_both) else None,
            units="mu",
            worst_freq_hz=worst_f,
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=msg,
            remediation_hint=hint,
            details={
                "min_mu": min_mu,
                "min_mu_prime": min_mu_p,
                "unstable_points": n_unstable,
                "origin_50ohm_unstable": origin_unstable,
            },
        )


def compute_ndf_loop_stability(
    freqs_hz: npt.NDArray[np.float64] | Sequence[float],
    *,
    return_ratios: npt.NDArray[np.complex128] | Sequence[Any] | None = None,
    loop_matrices: npt.NDArray[np.complex128] | Sequence[Any] | None = None,
    ndf: npt.NDArray[np.complex128] | Sequence[complex] | None = None,
    min_ndf_dist: float | None = None,
    min_gain_margin_db: float | None = None,
    min_phase_margin_deg: float | None = None,
    max_phase_step_deg: float = 120.0,
    strict_asymptote: bool = False,
) -> dict[str, Any]:
    """Read-only Platzker/Nyquist Normalized Determinant Function (NDF) loop stability audit.

    Evaluates exact Cauchy winding via wrapped adjacent phase deltas
    ``arg(NDF[i+1] * conj(NDF[i]))`` (zero branch-cut artifacts), enforces an
    undersampling ``OUT_OF_SCOPE`` guard when per-step phase exceeds
    ``max_phase_step_deg``, and reports negative-real-axis gain margin and
    ``|RR| = 1`` phase margin for single-loop inputs (``RR = NDF - 1``).
    """
    n_provided = sum(x is not None for x in (return_ratios, loop_matrices, ndf))
    if n_provided != 1:
        raise ValueError(
            "Provide exactly one of 'return_ratios', 'loop_matrices', or 'ndf'."
        )
    if max_phase_step_deg <= 0.0 or not math.isfinite(max_phase_step_deg):
        raise ValueError("max_phase_step_deg must be a finite positive number.")
    for p_name, p_val in (
        ("min_ndf_dist", min_ndf_dist),
        ("min_gain_margin_db", min_gain_margin_db),
        ("min_phase_margin_deg", min_phase_margin_deg),
    ):
        if p_val is not None and not math.isfinite(float(p_val)):
            raise ValueError(f"{p_name} must be finite, got {p_val!r}.")

    freqs = np.asarray(freqs_hz, dtype=np.float64)
    if freqs.ndim != 1 or freqs.size < 2:
        raise ValueError("freqs_hz must be a 1D array with at least 2 points.")
    if not np.all(np.isfinite(freqs)):
        raise ValueError("freqs_hz contains non-finite values.")
    if not np.all(np.diff(freqs) > 0.0):
        raise ValueError("freqs_hz must be strictly ascending.")

    single_loop_rr: npt.NDArray[np.complex128] | None = None
    if ndf is not None:
        ndf_arr = np.asarray(ndf, dtype=np.complex128)
        if ndf_arr.ndim != 1 or ndf_arr.size != freqs.size:
            raise ValueError("ndf must be a 1D complex array matching freqs_hz length.")
        input_mode = "ndf"
        n_loops = 1
        single_loop_rr = ndf_arr - 1.0
    elif return_ratios is not None:
        rr_arr = np.asarray(return_ratios, dtype=np.complex128)
        if rr_arr.ndim == 1:
            if rr_arr.size != freqs.size:
                raise ValueError("1D return_ratios length must match freqs_hz.")
            ndf_arr = 1.0 + rr_arr
            single_loop_rr = rr_arr
            input_mode = "single_loop_rr"
            n_loops = 1
        elif rr_arr.ndim == 2:
            if rr_arr.shape[0] != freqs.size or rr_arr.shape[1] < 1:
                raise ValueError("2D return_ratios must have shape (n_freqs, n_stages).")
            ndf_arr = np.prod(1.0 + rr_arr, axis=1)
            input_mode = "multistage_rr"
            n_loops = int(rr_arr.shape[1])
            if n_loops == 1:
                single_loop_rr = rr_arr[:, 0]
        else:
            raise ValueError("return_ratios must be 1D (F,) or 2D (F, M).")
    else:
        assert loop_matrices is not None
        lm = np.asarray(loop_matrices, dtype=np.complex128)
        if lm.ndim != 3 or lm.shape[0] != freqs.size or lm.shape[1] != lm.shape[2]:
            raise ValueError("loop_matrices must have shape (n_freqs, M, M).")
        if lm.shape[1] < 1:
            raise ValueError("loop_matrices must have M >= 1.")
        eye_m = np.eye(lm.shape[1], dtype=np.complex128)
        ndf_arr = np.linalg.det(eye_m[None, :, :] + lm)
        input_mode = "loop_matrix"
        n_loops = int(lm.shape[1])
        if n_loops == 1:
            single_loop_rr = lm[:, 0, 0]

    if not np.all(np.isfinite(ndf_arr)):
        raise ValueError("NDF contains non-finite values.")

    dists = np.abs(ndf_arr)
    worst_idx = int(np.argmin(dists))
    min_dist = float(dists[worst_idx])
    worst_freq = float(freqs[worst_idx])
    origin_zero_crossing = bool(min_dist <= 1e-6)

    # Exact adjacent phase deltas avoiding branch cuts.
    dphi = np.angle(ndf_arr[1:] * np.conj(ndf_arr[:-1]))
    max_step_deg = float(np.max(np.abs(np.degrees(dphi)))) if dphi.size else 0.0
    total_phase_rad = float(np.sum(dphi))
    net_phase_deg = float(math.degrees(total_phase_rad))

    # Full conjugate-symmetric contour [-inf, +inf]: CW encirclements = -dphi_pos / pi.
    cw_float = -total_phase_rad / math.pi
    asymptote_high_dist = float(abs(ndf_arr[-1] - 1.0))
    low_imag_ratio = float(abs(ndf_arr[0].imag) / max(abs(ndf_arr[0]), 1.0))
    # Closed DC check requires real-axis proximity; negative real DC values (e.g. odd
    # real RHP poles such as NDF(s)=(s-1)/(s+1)) are valid closed contours.
    dc_not_real = bool(low_imag_ratio > 0.25)
    open_contour = bool(asymptote_high_dist > 0.25 or dc_not_real)

    # Single-loop gain & phase margins on RR(f).
    gain_margin_db: float | None = None
    phase_margin_deg: float | None = None
    if single_loop_rr is not None:
        gm_candidates: list[float] = []
        pm_candidates: list[float] = []
        rr = single_loop_rr
        for i in range(rr.size - 1):
            r0, r1 = rr[i], rr[i + 1]
            # Negative real-axis crossing for Gain Margin.
            if (r0.imag == 0.0 and r0.real < 0.0) or (r0.imag * r1.imag < 0.0):
                if r0.imag == 0.0 and r0.real < 0.0:
                    rc = r0
                else:
                    t = -r0.imag / (r1.imag - r0.imag)
                    rc = r0 + t * (r1 - r0)
                if rc.real < -1e-12:
                    gm_candidates.append(-20.0 * math.log10(abs(rc.real)))
            # Unit-circle crossing |RR| == 1 for Phase Margin.
            m0, m1 = abs(r0) - 1.0, abs(r1) - 1.0
            if m0 == 0.0 or m0 * m1 < 0.0:
                if m0 == 0.0:
                    rc = r0
                else:
                    t = -m0 / (m1 - m0)
                    rc = r0 + t * (r1 - r0)
                # Signed distance to -1 (deg): 0 at -1, +60 at -120 deg, -20 at -200 deg.
                # In Q1 (arg(RR) in (0, +90) deg, e.g. +30 deg), -rc falls in Q3 (-150 deg),
                # which is actually a safe +150 deg phase margin away from -180 deg.
                pm_deg = math.degrees(math.atan2((-rc).imag, (-rc).real))
                if rc.real > 0.0 and rc.imag > 0.0:
                    pm_deg = abs(pm_deg)
                pm_candidates.append(pm_deg)
        if gm_candidates:
            gain_margin_db = min(gm_candidates)
        if pm_candidates:
            phase_margin_deg = min(pm_candidates)

    if max_step_deg > max_phase_step_deg and not origin_zero_crossing:
        return {
            "status": "OUT_OF_SCOPE",
            "exit_code": 0,
            "input_mode": input_mode,
            "n_freqs": int(freqs.size),
            "n_loops": n_loops,
            "origin_zero_crossing": origin_zero_crossing,
            "undersampled": True,
            "max_phase_step_deg": _finite_float(max_step_deg, 4),
            "min_ndf_dist": _finite_float(min_dist, 6),
            "worst_freq_hz": worst_freq,
            "net_phase_change_deg": _finite_float(net_phase_deg, 4),
            "cw_encirclements_float": _finite_float(cw_float, 4),
            "rhp_poles_estimated": None,
            "open_contour": open_contour,
            "asymptote_high_dist": _finite_float(asymptote_high_dist, 6),
            "gain_margin_db": _finite_float(gain_margin_db, 4),
            "phase_margin_deg": _finite_float(phase_margin_deg, 4),
            "hard_violations": [],
            "tier2_failures": [],
            "message": (
                f"Abstained: max adjacent NDF phase step {max_step_deg:.1f} deg exceeds "
                f"{max_phase_step_deg:.1f} deg; refine frequency grid to certify winding number."
            ),
            "passivity_enforced_silently": False,
        }

    # Estimate RHP closed-loop poles (assuming open-loop stable internal stages: Z = N_cw).
    # Also detect negative CCW encirclements (which indicate open-loop RHP poles or inverted
    # loop sign convention rather than a harmless zero).
    # NEVER round a fractional winding number on an open contour into a HARD_VIOLATION (RF-009).
    ccw_encirclements = 0
    winding_abstained = False
    if not open_contour:
        n_round = int(round(cw_float))
        rhp_poles_est = max(0, n_round)
        ccw_encirclements = max(0, -n_round)
    else:
        rhp_poles_est = 0
        winding_abstained = True

    hard_violations: list[str] = []
    tier2_failures: list[str] = []

    if origin_zero_crossing:
        hard_violations.append(
            f"NDF touches/crosses origin (min|NDF|={min_dist:.3e} at {worst_freq/1e9:.4g} GHz)"
        )
    if rhp_poles_est >= 1:
        hard_violations.append(
            f"Cauchy winding indicates {rhp_poles_est} clockwise encirclement(s) "
            f"(RHP closed-loop poles, net_phase={net_phase_deg:.1f} deg)"
        )
    if ccw_encirclements >= 1:
        tier2_failures.append(
            f"Cauchy winding indicates {ccw_encirclements} counter-clockwise encirclement(s) "
            f"(check open-loop RHP poles or return-ratio sign, net_phase={net_phase_deg:.1f} deg)"
        )

    if min_ndf_dist is not None and min_dist < min_ndf_dist:
        tier2_failures.append(
            f"min|NDF|={min_dist:.4f} < required min_ndf_dist={min_ndf_dist:.4f}"
        )
    if (
        min_gain_margin_db is not None
        and gain_margin_db is not None
        and gain_margin_db < min_gain_margin_db
    ):
        tier2_failures.append(
            f"gain_margin={gain_margin_db:.2f} dB < required {min_gain_margin_db:.2f} dB"
        )
    if (
        min_phase_margin_deg is not None
        and phase_margin_deg is not None
        and phase_margin_deg < min_phase_margin_deg
    ):
        tier2_failures.append(
            f"phase_margin={phase_margin_deg:.2f} deg < required {min_phase_margin_deg:.2f} deg"
        )
    if strict_asymptote and open_contour:
        tier2_failures.append(
            f"open Nyquist contour (|NDF(f_max)-1|={asymptote_high_dist:.3f}, "
            f"low_imag_ratio={low_imag_ratio:.3f})"
        )

    margin_missing = (
        (min_gain_margin_db is not None and gain_margin_db is None)
        or (min_phase_margin_deg is not None and phase_margin_deg is None)
    )
    if hard_violations:
        status = "HARD_VIOLATION"
        exit_code = 2
    elif tier2_failures:
        status = "FAIL"
        exit_code = 1
    elif margin_missing:
        status = "OUT_OF_SCOPE"
        exit_code = 0
    elif open_contour:
        status = "WARN"
        exit_code = 0
    else:
        status = "PASS"
        exit_code = 0

    return {
        "status": status,
        "exit_code": exit_code,
        "input_mode": input_mode,
        "n_freqs": int(freqs.size),
        "n_loops": n_loops,
        "origin_zero_crossing": origin_zero_crossing,
        "undersampled": False,
        "max_phase_step_deg": _finite_float(max_step_deg, 4),
        "min_ndf_dist": _finite_float(min_dist, 6),
        "worst_freq_hz": worst_freq,
        "net_phase_change_deg": _finite_float(net_phase_deg, 4),
        "cw_encirclements_float": _finite_float(cw_float, 4),
        "ccw_encirclements_estimated": ccw_encirclements,
        "rhp_poles_estimated": rhp_poles_est,
        "open_contour": open_contour,
        "winding_abstained": winding_abstained,
        "asymptote_high_dist": _finite_float(asymptote_high_dist, 6),
        "gain_margin_db": _finite_float(gain_margin_db, 4),
        "phase_margin_deg": _finite_float(phase_margin_deg, 4),
        "hard_violations": hard_violations,
        "tier2_failures": tier2_failures,
        "passivity_enforced_silently": False,
    }


def compute_load_mismatch_mobius_envelope(
    s_matrix: npt.NDArray[np.complex128],
    rho_load: float,
    *,
    freqs_hz: npt.NDArray[np.float64] | Sequence[float] | None = None,
) -> dict[str, Any]:
    """Exact 2-port Möbius worst-case |Gamma_in|_max = |C| + R over |Gamma_L| <= rho_load.

    For each frequency point, Gamma_in(Gamma_L) = S11 + S12*S21*Gamma_L / (1 - S22*Gamma_L)
    maps the closed disk |Gamma_L| <= rho onto a disk with center C and radius R provided
    D = 1 - rho^2 |S22|^2 > 0. Points where D <= 0 are flagged unstable without faking bounds.
    """
    if isinstance(rho_load, bool) or not math.isfinite(float(rho_load)):
        raise ValueError(f"rho_load must be finite in [0, 1), got {rho_load!r}")
    rho = float(rho_load)
    if rho < 0.0 or rho >= 1.0:
        raise ValueError(f"rho_load must be in [0, 1), got {rho!r}")

    s_arr = np.asarray(s_matrix, dtype=np.complex128)
    if s_arr.ndim == 2 and s_arr.shape == (2, 2):
        s_arr = s_arr[None, :, :]
    if s_arr.ndim != 3 or s_arr.shape[1:] != (2, 2):
        raise ValueError(f"Expected 2-port s_matrix shape (2, 2) or (F, 2, 2), got {s_arr.shape}")
    if not np.all(np.isfinite(s_arr)):
        raise ValueError("s_matrix contains non-finite values.")

    n_f = int(s_arr.shape[0])
    s11 = s_arr[:, 0, 0]
    s12 = s_arr[:, 0, 1]
    s21 = s_arr[:, 1, 0]
    s22 = s_arr[:, 1, 1]
    denom = 1.0 - (rho * rho) * (np.abs(s22) ** 2)
    prod = s12 * s21
    unstable_mask = denom <= 0.0

    gamma_in_max: list[float | None] = []
    s11_max_db: list[float | None] = []
    centers: list[list[float] | None] = []
    radii: list[float | None] = []
    worst_gamma: float | None = None
    worst_idx: int | None = None

    for k in range(n_f):
        if bool(unstable_mask[k]):
            gamma_in_max.append(None)
            s11_max_db.append(None)
            centers.append(None)
            radii.append(None)
            continue
        dk = float(denom[k])
        ck = complex(s11[k] + (rho * rho * prod[k] * np.conj(s22[k])) / dk)
        rk = float(rho * abs(prod[k]) / dk)
        gmax = float(abs(ck) + rk)
        gamma_in_max.append(gmax)
        s11_max_db.append(float(20.0 * math.log10(max(gmax, 1e-30))))
        centers.append([float(ck.real), float(ck.imag)])
        radii.append(rk)
        if worst_gamma is None or gmax > worst_gamma:
            worst_gamma = gmax
            worst_idx = k

    any_unstable = bool(np.any(unstable_mask))
    worst_freq_hz: float | None = None
    if freqs_hz is not None and worst_idx is not None:
        f_arr = np.asarray(freqs_hz, dtype=np.float64)
        if f_arr.size == n_f:
            worst_freq_hz = float(f_arr[worst_idx])

    return {
        "status": "OUT_OF_SCOPE" if any_unstable else "PASS",
        "unstable": any_unstable,
        "rho_load": rho,
        "n_freqs": n_f,
        "denominator_min": float(np.min(denom)),
        "worst_gamma_in_max": None if any_unstable else worst_gamma,
        "worst_s11_max_db": (
            None
            if (any_unstable or worst_gamma is None)
            else float(20.0 * math.log10(max(worst_gamma, 1e-30)))
        ),
        "worst_freq_hz": worst_freq_hz,
        "gamma_in_max": gamma_in_max,
        "s11_max_db": s11_max_db,
        "centers": centers,
        "radii": radii,
        "derived": True,
    }


def max_load_vswr_for_s11_limit(
    s_matrix: npt.NDArray[np.complex128],
    s11_limit_db: float,
    *,
    n_iter: int = 60,
) -> dict[str, Any]:
    """Invert the 2-port Möbius envelope to find the maximum allowable load VSWR."""
    if isinstance(s11_limit_db, bool) or not math.isfinite(float(s11_limit_db)):
        raise ValueError(f"s11_limit_db must be finite, got {s11_limit_db!r}")
    gamma_lim = float(10.0 ** (float(s11_limit_db) / 20.0))

    env0 = compute_load_mismatch_mobius_envelope(s_matrix, 0.0)
    g0 = env0["worst_gamma_in_max"]
    if env0["unstable"] or g0 is None or float(g0) > gamma_lim:
        return {
            "feasible": False,
            "s11_limit_db": float(s11_limit_db),
            "gamma_limit": gamma_lim,
            "max_rho_load": 0.0,
            "max_vswr_l": 1.0,
            "nominal_worst_s11_db": env0["worst_s11_max_db"],
            "derived": True,
        }

    # Check if even the boundary rho -> 1 stays within limit and stable.
    s_arr = np.asarray(s_matrix, dtype=np.complex128)
    if s_arr.ndim == 2:
        s_arr = s_arr[None, :, :]
    max_s22 = float(np.max(np.abs(s_arr[:, 1, 1])))
    rho_hi = min(1.0 - 1e-9, (1.0 / max(max_s22, 1e-12)) * (1.0 - 1e-9))
    rho_lo = 0.0
    env_hi = compute_load_mismatch_mobius_envelope(s_arr, rho_hi)
    if (
        (not env_hi["unstable"])
        and env_hi["worst_gamma_in_max"] is not None
        and float(env_hi["worst_gamma_in_max"]) <= gamma_lim
    ):
        max_rho = rho_hi
    else:
        for _ in range(max(1, int(n_iter))):
            mid = 0.5 * (rho_lo + rho_hi)
            env_m = compute_load_mismatch_mobius_envelope(s_arr, mid)
            gm = env_m["worst_gamma_in_max"]
            if (not env_m["unstable"]) and gm is not None and float(gm) <= gamma_lim:
                rho_lo = mid
            else:
                rho_hi = mid
        max_rho = rho_lo

    vswr_max = float((1.0 + max_rho) / max(1.0 - max_rho, 1e-15))
    return {
        "feasible": True,
        "s11_limit_db": float(s11_limit_db),
        "gamma_limit": gamma_lim,
        "max_rho_load": round(max_rho, 8),
        "max_vswr_l": round(vswr_max, 6),
        "nominal_worst_s11_db": env0["worst_s11_max_db"],
        "derived": True,
    }
