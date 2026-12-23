"""Rules B41-B46: Hannan/Wheeler arrays, Floquet scan blindness, MIMO 3D ECC/MEG/TRP, and Ruze."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractSpec
from rfauto_contract.core.units import (
    parse_angle_deg,
    parse_db,
    parse_dimensionless,
    parse_frequency_hz,
    parse_length_m,
)

_C0 = 299_792_458.0


def compute_hannan_element_gain_dbi(
    cell_area_m2: float,
    freq_hz: float,
    *,
    scan_angle_deg: float = 0.0,
    element_efficiency: float = 1.0,
) -> float:
    """Hannan (1964) embedded active-element gain ceiling (dBi) in a large periodic array."""
    if cell_area_m2 <= 0.0 or freq_hz <= 0.0 or element_efficiency <= 0.0:
        raise ValueError("cell_area_m2, freq_hz, and element_efficiency must be positive.")
    lam = _C0 / freq_hz
    cos_t = math.cos(math.radians(abs(scan_angle_deg)))
    if cos_t <= 0.0:
        raise ValueError("scan_angle_deg must satisfy |theta| < 90 deg.")
    g_lin = element_efficiency * (4.0 * math.pi * cell_area_m2 * cos_t) / (lam * lam)
    return float(10.0 * math.log10(max(g_lin, 1e-15)))


def compute_wheeler_grating_free_spacing_m(
    freq_max_hz: float,
    max_scan_deg: float,
    *,
    lattice: str = "rectangular",
) -> float:
    """Wheeler (1965) maximum grating-lobe-free element spacing (m) at highest frequency."""
    if freq_max_hz <= 0.0:
        raise ValueError("freq_max_hz must be positive.")
    lam = _C0 / freq_max_hz
    sin_t = math.sin(math.radians(abs(max_scan_deg)))
    factor = 2.0 / math.sqrt(3.0) if lattice.strip().lower() == "triangular" else 1.0
    return float(factor * lam / (1.0 + sin_t))


def solve_tm0_surface_wave_beta_k0(
    freq_hz: float,
    thickness_m: float,
    er: float,
) -> float:
    """Solve exact grounded-dielectric-slab TM0 surface-wave normalized beta_sw / k0."""
    if freq_hz <= 0.0 or thickness_m <= 0.0 or er <= 1.0:
        raise ValueError("Require freq_hz > 0, thickness_m > 0, and er > 1.0.")
    k0 = 2.0 * math.pi * freq_hz / _C0
    v = k0 * thickness_m * math.sqrt(er - 1.0)
    # TM0 has zero cutoff: root u lies strictly inside (0, min(v, pi/2)).
    hi_bound = min(v, 0.5 * math.pi)
    lo = 1e-12 * hi_bound
    hi = hi_bound * (1.0 - 1e-12)
    for _ in range(96):
        mid = 0.5 * (lo + hi)
        val = mid * math.tan(mid) - er * math.sqrt(max(v * v - mid * mid, 0.0))
        if val < 0.0:
            lo = mid
        else:
            hi = mid
    u = 0.5 * (lo + hi)
    # Use air decay constant w = sqrt(v^2 - u^2) = h*sqrt(beta^2 - k0^2), NOT dielectric u.
    w = math.sqrt(max(v * v - u * u, 0.0))
    return float(math.sqrt(1.0 + (w / max(k0 * thickness_m, 1e-15)) ** 2))


def compute_mimo_ecc_from_patterns(
    e1_theta: np.ndarray,
    e1_phi: np.ndarray,
    e2_theta: np.ndarray,
    e2_phi: np.ndarray,
    theta_rad: np.ndarray,
    d_theta: float,
    d_phi: float,
) -> float:
    """Exact 3D spherical far-field integral MIMO Envelope Correlation Coefficient (ECC)."""
    sin_t = np.sin(theta_rad)
    w = sin_t * d_theta * d_phi
    inner = np.sum((e1_theta * np.conj(e2_theta) + e1_phi * np.conj(e2_phi)) * w)
    p1 = float(np.real(np.sum((np.abs(e1_theta) ** 2 + np.abs(e1_phi) ** 2) * w)))
    p2 = float(np.real(np.sum((np.abs(e2_theta) ** 2 + np.abs(e2_phi) ** 2) * w)))
    if p1 <= 0.0 or p2 <= 0.0:
        raise ValueError("Far-field radiation pattern power integrals must be positive.")
    return float((abs(inner) ** 2) / (p1 * p2))


def compute_ruze_gain_loss_db(sigma_rms_m: float, freq_hz: float) -> float:
    """Exact Ruze (1966) surface-error gain loss in dB (negative value)."""
    if sigma_rms_m < 0.0 or freq_hz <= 0.0:
        raise ValueError("Require sigma_rms_m >= 0 and freq_hz > 0.")
    lam = _C0 / freq_hz
    phase_var = (4.0 * math.pi * sigma_rms_m / lam) ** 2
    # -10 * log10(exp(phase_var)) == -10 / ln(10) * (4*pi)^2 * (sigma/lambda)^2
    return float(-10.0 * math.log10(math.e) * phase_var)


def compute_ruze_max_sigma_rms_m(max_loss_db: float, freq_hz: float) -> float:
    """Invert Ruze formula to find maximum allowable surface RMS error (m)."""
    if max_loss_db < 0.0 or freq_hz <= 0.0:
        raise ValueError("Require max_loss_db >= 0 and freq_hz > 0.")
    lam = _C0 / freq_hz
    coeff = 10.0 * math.log10(math.e) * (4.0 * math.pi) ** 2
    return float(lam * math.sqrt(max_loss_db / coeff))


class HannanElementGainRule:
    """B41 (Tier 2): Hannan embedded active-element efficiency & gain ceiling."""

    rule_id = "bounds.hannan_element_gain_limit"
    provenance = "P. W. Hannan, IEEE Trans. AP, 1964: G_elem <= (4*pi*A_cell/lambda^2)*cos(theta)."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        req = ("cell_area_m2", "freq", "claimed_element_gain_dbi")
        if any(config.get(k) is None for k in req):
            return (
                False,
                [],
                "Provide cell_area_m2, freq, and claimed_element_gain_dbi "
                "(optional scan_angle_deg).",
            )
        return True, ["large_periodic_array == True", "grating_lobe_free == True"], ""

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
                provenance=self.provenance,
                message=f"Abstained: {reason}",
            )
        area = float(config["cell_area_m2"])
        freq = parse_frequency_hz(config["freq"])
        scan = parse_angle_deg(config.get("scan_angle_deg", 0.0))
        eff = (
            parse_dimensionless(config["element_efficiency"])
            if config.get("element_efficiency") is not None
            else 1.0
        )
        claimed = parse_db(config["claimed_element_gain_dbi"])
        if eff > 1.0 + 1e-6:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.FAIL,
                measured=round(eff, 6),
                limit=1.0,
                margin=round(1.0 - eff, 6),
                units="ratio",
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=f"Element efficiency {eff:.4f} exceeds 1.0 physical ceiling.",
            )
        g_max = compute_hannan_element_gain_dbi(
            area, freq, scan_angle_deg=scan, element_efficiency=eff
        )
        margin = g_max - claimed
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.PASS if margin >= 0.0 else CheckStatus.FAIL,
            measured=round(claimed, 4),
            limit=round(g_max, 4),
            margin=round(margin, 4),
            units="dBi",
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"Hannan element gain {claimed:.2f} dBi vs ceiling {g_max:.2f} dBi "
                f"at scan={scan:.1f} deg (margin={margin:+.2f} dB)."
            ),
            remediation_hint=(
                "Increase lattice area or reduce scan angle / check active S-parameter coupling."
                if margin < 0.0
                else ""
            ),
            details={
                "g_elem_max_dbi": round(g_max, 4),
                "scan_angle_deg": scan,
                "element_efficiency": eff,
            },
        )


class WheelerGratingLobeRule:
    """B42 (Tier 2): Wheeler current-sheet & grating-lobe-free scan spacing bound."""

    rule_id = "bounds.wheeler_grating_lobe_scan_limit"
    provenance = "H. A. Wheeler, IEEE Trans. AP, 1965: rectangular/triangular grating-lobe limit."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        req = ("element_spacing", "f_max", "max_scan_deg")
        if any(config.get(k) is None for k in req):
            return False, [], "Provide element_spacing, f_max, and max_scan_deg."
        return True, ["uniform_periodic_lattice == True"], ""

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
                provenance=self.provenance,
                message=f"Abstained: {reason}",
            )
        d_m = parse_length_m(config["element_spacing"])
        f_max = parse_frequency_hz(config["f_max"])
        theta_max = parse_angle_deg(config["max_scan_deg"])
        lattice = str(config.get("lattice", "rectangular")).strip().lower()
        d_lim = compute_wheeler_grating_free_spacing_m(f_max, theta_max, lattice=lattice)
        margin_mm = (d_lim - d_m) * 1e3
        scan_loss_db = -10.0 * math.log10(max(math.cos(math.radians(abs(theta_max))), 1e-9))
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.PASS if d_m <= d_lim else CheckStatus.FAIL,
            measured=round(d_m * 1e3, 4),
            limit=round(d_lim * 1e3, 4),
            margin=round(margin_mm, 4),
            units="mm",
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"Wheeler ({lattice}) spacing {d_m * 1e3:.3f} mm vs max {d_lim * 1e3:.3f} mm "
                f"for {theta_max:.1f} deg scan (projected cos(theta) loss={scan_loss_db:.2f} dB)."
            ),
            remediation_hint=(
                "Reduce element pitch or consider a triangular lattice to push grating lobes out."
                if d_m > d_lim
                else ""
            ),
            details={
                "lattice": lattice,
                "d_max_mm": round(d_lim * 1e3, 4),
                "projected_scan_loss_db": round(scan_loss_db, 4),
            },
        )


class ArrayScanBlindnessFloquetRule:
    """B43 (Tier 2): Grounded-dielectric-slab phased-array Floquet surface-wave scan blindness."""

    rule_id = "bounds.array_scan_blindness_floquet"
    provenance = "Pozar & Schaubert, IEEE Trans. AP, 1984: Floquet-TM0 surface-wave scan blindness."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        req = ("freq", "dx", "dy", "er", "substrate_thickness", "max_scan_deg")
        if any(config.get(k) is None for k in req):
            return (
                False,
                [],
                "Provide freq, dx, dy, er (>1), substrate_thickness, and max_scan_deg.",
            )
        return True, ["grounded_dielectric_slab == True"], ""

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
                provenance=self.provenance,
                message=f"Abstained: {reason}",
            )
        freq = parse_frequency_hz(config["freq"])
        dx = parse_length_m(config["dx"])
        dy = parse_length_m(config["dy"])
        er = float(config["er"])
        h_m = parse_length_m(config["substrate_thickness"])
        theta_max = parse_angle_deg(config["max_scan_deg"])
        phi_deg = parse_angle_deg(config.get("phi_deg", 0.0))
        tol = float(config.get("blindness_tol", 0.05))
        lam = _C0 / freq
        beta_k0 = solve_tm0_surface_wave_beta_k0(freq, h_m, er)

        phi = math.radians(phi_deg)
        c_phi, s_phi = math.cos(phi), math.sin(phi)
        harmonics = ((-1, 0), (0, -1), (1, 0), (0, 1), (-1, -1))
        min_dist = float("inf")
        blind_angle: float | None = None
        worst_harm = (-1, 0)
        thetas = np.linspace(0.0, theta_max, 181)
        for m, n in harmonics:
            kx = np.sin(np.radians(thetas)) * c_phi + m * (lam / dx)
            ky = np.sin(np.radians(thetas)) * s_phi + n * (lam / dy)
            r = np.sqrt(kx * kx + ky * ky)
            dist = np.abs(r - beta_k0)
            idx = int(np.argmin(dist))
            if float(dist[idx]) < min_dist:
                min_dist = float(dist[idx])
                worst_harm = (m, n)
                if float(dist[idx]) <= tol:
                    blind_angle = float(thetas[idx])

        passed = min_dist > tol
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.PASS if passed else CheckStatus.FAIL,
            measured=round(min_dist, 4),
            limit=tol,
            margin=round(min_dist - tol, 4),
            units="k/k0",
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"Floquet scan-blindness check: TM0 beta_sw/k0={beta_k0:.4f}, "
                f"min distance={min_dist:.4f} (harmonic {worst_harm}, tol={tol:.3f})"
                + (f", predicted blindness near {blind_angle:.1f} deg." if blind_angle else ".")
            ),
            remediation_hint=(
                "Thin the substrate, lower er, or add EBG/metal cavity walls to suppress TM0 waves."
                if not passed
                else ""
            ),
            details={
                "beta_sw_over_k0": round(beta_k0, 6),
                "min_distance_k0": round(min_dist, 6),
                "worst_harmonic": list(worst_harm),
                "predicted_blind_angle_deg": round(blind_angle, 2)
                if blind_angle is not None
                else None,
            },
        )


class MimoEcc3dPatternRule:
    """B44 (Tier 1/2): 3D far-field MIMO Envelope Correlation Coefficient (ECC) bound."""

    rule_id = "bounds.mimo_ecc_3d_pattern"
    provenance = "Blanch et al. (2003); Vaughan & Andersen (1987): 3D spherical pattern ECC <= 1."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        if config.get("ecc") is not None:
            return True, ["ecc_from_3d_farfield == True"], ""
        if config.get("e1_theta") is not None and config.get("e2_theta") is not None:
            return True, ["farfield_3d_grid_provided == True"], ""
        return False, [], "Provide scalar ecc or 3D far-field grids (e1_theta, e2_theta, ...)."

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
                provenance=self.provenance,
                message=f"Abstained: {reason}",
            )
        if config.get("ecc") is not None:
            ecc = float(config["ecc"])
        else:
            e1t = np.asarray(config["e1_theta"], dtype=np.complex128)
            e1p = np.asarray(config.get("e1_phi", np.zeros_like(e1t)), dtype=np.complex128)
            e2t = np.asarray(config["e2_theta"], dtype=np.complex128)
            e2p = np.asarray(config.get("e2_phi", np.zeros_like(e2t)), dtype=np.complex128)
            theta_rad = np.asarray(config["theta_rad"], dtype=np.float64)
            ecc = compute_mimo_ecc_from_patterns(
                e1t,
                e1p,
                e2t,
                e2p,
                theta_rad,
                float(config["d_theta"]),
                float(config["d_phi"]),
            )

        if ecc < -1e-6 or ecc > 1.0 + 1e-6:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.FAIL,
                measured=round(ecc, 6),
                limit=1.0,
                margin=round(1.0 - ecc, 6),
                units="ECC",
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=f"HARD_VIOLATION: Cauchy-Schwarz violated, ECC={ecc:.6f} outside [0, 1].",
            )
        ecc_max = float(config.get("ecc_max", 0.5))
        margin = ecc_max - ecc
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.PASS if margin >= 0.0 else CheckStatus.FAIL,
            measured=round(ecc, 6),
            limit=ecc_max,
            margin=round(margin, 6),
            units="ECC",
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=f"3D MIMO ECC={ecc:.4f} vs target limit {ecc_max:.4f} (margin={margin:+.4f}).",
            remediation_hint=(
                "Improve element spacing, orthogonality, or decoupling network."
                if margin < 0.0
                else ""
            ),
            details={"ecc": round(ecc, 6), "ecc_max": ecc_max},
        )


class MimoMegTrpConservationRule:
    """B45 (Tier 1): 3D far-field MIMO MEG balance & passive TRP energy conservation axiom."""

    rule_id = "bounds.mimo_meg_trp_conservation"
    provenance = "Energy conservation axiom: passive TRP <= P_in (eta_rad <= 1); MEG balance."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        has_trp = config.get("trp_w") is not None and config.get("p_in_w") is not None
        has_eta = config.get("rad_eff") is not None
        if not has_trp and not has_eta:
            return False, [], "Provide (trp_w, p_in_w) or rad_eff (optional meg1_db, meg2_db)."
        return True, ["passive_antenna == True"], ""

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
                provenance=self.provenance,
                message=f"Abstained: {reason}",
            )
        tol = float(config.get("tol", 1e-4))
        is_passive = bool(config.get("passive", spec.device.passive))
        if config.get("trp_w") is not None and config.get("p_in_w") is not None:
            trp_w = float(config["trp_w"])
            p_in_w = float(config["p_in_w"])
            if p_in_w <= 0.0:
                raise ValueError("p_in_w must be positive.")
            eta_rad = trp_w / p_in_w
        else:
            eta_rad = float(config["rad_eff"])

        if is_passive and eta_rad > 1.0 + tol:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.FAIL,
                measured=round(eta_rad, 6),
                limit=1.0,
                margin=round(1.0 - eta_rad, 6),
                units="eta_rad",
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=(
                    f"HARD_VIOLATION: passive TRP/P_in={eta_rad:.6f} > {1.0 + tol:.5f} "
                    "violates energy conservation."
                ),
                details={"eta_rad": round(eta_rad, 6), "passive": True},
            )
        if eta_rad < -tol:
            return CheckResult(
                rule_id=self.rule_id,
                category="bound",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.FAIL,
                measured=round(eta_rad, 6),
                limit=0.0,
                margin=round(eta_rad, 6),
                units="eta_rad",
                assumptions_checked=assumptions,
                provenance=self.provenance,
                message=f"HARD_VIOLATION: negative radiation efficiency eta_rad={eta_rad:.6f}.",
            )

        meg_diff_db: float | None = None
        meg_lim = float(config.get("max_meg_imbalance_db", 3.0))
        if config.get("meg1_db") is not None and config.get("meg2_db") is not None:
            meg_diff_db = abs(float(config["meg1_db"]) - float(config["meg2_db"]))
            if meg_diff_db > meg_lim:
                return CheckResult(
                    rule_id=self.rule_id,
                    category="bound",
                    tier=VerdictTier.CONDITIONAL_BOUND,
                    status=CheckStatus.FAIL,
                    measured=round(meg_diff_db, 4),
                    limit=meg_lim,
                    margin=round(meg_lim - meg_diff_db, 4),
                    units="dB",
                    assumptions_checked=assumptions,
                    provenance=self.provenance,
                    message=(
                        f"MIMO MEG imbalance {meg_diff_db:.2f} dB exceeds limit {meg_lim:.2f} dB "
                        f"(eta_rad={eta_rad:.4f})."
                    ),
                    details={
                        "eta_rad": round(eta_rad, 6),
                        "meg_imbalance_db": round(meg_diff_db, 4),
                    },
                )
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.PASS,
            measured=round(eta_rad, 6),
            limit=1.0,
            margin=round(1.0 - eta_rad, 6),
            units="eta_rad",
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"TRP conservation PASS: eta_rad={eta_rad:.4f} <= 1.0"
                + (f", |MEG1-MEG2|={meg_diff_db:.2f} dB." if meg_diff_db is not None else ".")
            ),
            details={"eta_rad": round(eta_rad, 6), "meg_imbalance_db": meg_diff_db},
        )


class RuzeSurfaceErrorLossRule:
    """B46 (Tier 2): Ruze reflector surface RMS error gain-loss bound."""

    rule_id = "bounds.ruze_surface_error_loss"
    provenance = "J. Ruze, Proc. IEEE, 1966: DeltaG_dB = -10*log10(exp((4*pi*sigma_rms/lambda)^2))."

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        _ = (spec, base_dir)
        req = ("sigma_rms", "freq", "max_loss_db")
        if any(config.get(k) is None for k in req):
            return False, [], "Provide sigma_rms, freq, and max_loss_db."
        return True, ["gaussian_uncorrelated_surface_error == True"], ""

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
                provenance=self.provenance,
                message=f"Abstained: {reason}",
            )
        sigma_m = parse_length_m(config["sigma_rms"])
        freq = parse_frequency_hz(config["freq"])
        max_loss = abs(float(config["max_loss_db"]))
        loss_db = abs(compute_ruze_gain_loss_db(sigma_m, freq))
        max_sigma_m = compute_ruze_max_sigma_rms_m(max_loss, freq)
        margin = max_loss - loss_db
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.PASS if margin >= 0.0 else CheckStatus.FAIL,
            measured=round(loss_db, 4),
            limit=round(max_loss, 4),
            margin=round(margin, 4),
            units="dB",
            assumptions_checked=assumptions,
            provenance=self.provenance,
            message=(
                f"Ruze surface-error loss {loss_db:.3f} dB vs budget {max_loss:.3f} dB "
                f"(max allowable sigma_rms={max_sigma_m * 1e3:.3f} mm)."
            ),
            remediation_hint=(
                f"Tighten reflector RMS tolerance to <= {max_sigma_m * 1e3:.3f} mm."
                if margin < 0.0
                else ""
            ),
            details={
                "ruze_loss_db": round(-loss_db, 4),
                "sigma_rms_mm": round(sigma_m * 1e3, 4),
                "max_sigma_rms_mm": round(max_sigma_m * 1e3, 4),
            },
        )
