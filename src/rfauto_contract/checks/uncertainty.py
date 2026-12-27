"""GUM (JCGM 100:2008) uncertainty propagation and ILAC-G8 guard-band decision rule."""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy.stats import norm as norm_dist
from scipy.stats import t as t_dist

from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult


class UncertaintyComponent(BaseModel):
    """Single Type A or Type B GUM uncertainty source."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    std_uncertainty: float = Field(ge=0.0)
    sensitivity: float = 1.0
    dof: float | None = Field(default=None, gt=0.0)
    kind: Literal["type_a", "type_b"] = "type_b"

    @model_validator(mode="after")
    def _check_finite(self) -> UncertaintyComponent:
        if not math.isfinite(self.std_uncertainty) or not math.isfinite(self.sensitivity):
            raise ValueError(f"Uncertainty component {self.name!r} must have finite values.")
        if self.dof is not None and not math.isfinite(self.dof):
            raise ValueError(f"Uncertainty component {self.name!r} dof must be finite.")
        return self


class UncertaintyBudget(BaseModel):
    """Complete GUM uncertainty budget with optional correlation matrix."""

    model_config = ConfigDict(extra="forbid")

    components: list[UncertaintyComponent] = Field(default_factory=list)
    correlations: list[list[float]] | None = None
    confidence_level: float = Field(default=0.95, gt=0.5, lt=1.0)

    @model_validator(mode="after")
    def _validate_correlations(self) -> UncertaintyBudget:
        if self.correlations is None:
            return self
        m = len(self.components)
        corr = np.asarray(self.correlations, dtype=np.float64)
        if corr.shape != (m, m):
            raise ValueError(
                f"Correlation matrix shape {corr.shape} does not match ({m}, {m})."
            )
        if not np.all(np.isfinite(corr)):
            raise ValueError("Correlation matrix must contain finite entries.")
        if not np.allclose(corr, corr.T, atol=1e-9):
            raise ValueError("Correlation matrix must be symmetric.")
        if not np.allclose(np.diag(corr), 1.0, atol=1e-9):
            raise ValueError("Correlation matrix diagonal must be 1.0.")
        if np.any(np.abs(corr) > 1.0 + 1e-9):
            raise ValueError("Correlation coefficients must lie in [-1, 1].")
        return self


def propagate_gum_uncertainty(budget: UncertaintyBudget) -> dict[str, Any]:
    """Propagate Type A/B uncertainty via GUM JCGM 100 and Welch-Satterthwaite DOF."""
    if not budget.components:
        raise ValueError("Uncertainty budget contains no components.")

    m = len(budget.components)
    s_vec = np.array(
        [c.sensitivity * c.std_uncertainty for c in budget.components], dtype=np.float64
    )
    if budget.correlations is not None:
        corr = np.asarray(budget.correlations, dtype=np.float64)
    else:
        corr = np.eye(m, dtype=np.float64)

    var_c = float(s_vec @ corr @ s_vec)
    if var_c < -1e-15:
        raise ValueError(
            f"Correlation matrix produced negative combined variance ({var_c:.3e})."
        )
    u_c = math.sqrt(max(0.0, var_c))

    # Welch-Satterthwaite effective degrees of freedom
    ws_denom = 0.0
    has_finite_dof = False
    for c_item, si in zip(budget.components, s_vec, strict=True):
        if c_item.dof is not None and abs(si) > 0.0:
            has_finite_dof = True
            ws_denom += (si**4) / c_item.dof

    alpha_tail = 0.5 + 0.5 * budget.confidence_level
    if not has_finite_dof or ws_denom <= 0.0 or u_c == 0.0:
        nu_eff = 1e9
        is_inf_dof = True
        k_factor = float(norm_dist.ppf(alpha_tail))
    else:
        nu_eff = max(1.0, min(1e9, (u_c**4) / ws_denom))
        is_inf_dof = False
        k_factor = float(t_dist.ppf(alpha_tail, df=nu_eff))

    u_exp = k_factor * u_c
    dom_idx = int(np.argmax(np.abs(s_vec)))
    return {
        "u_c": round(u_c, 10),
        "nu_eff": round(nu_eff, 6),
        "is_infinite_dof": is_inf_dof,
        "confidence_level": float(budget.confidence_level),
        "k_factor": round(k_factor, 8),
        "u_expanded": round(u_exp, 10),
        "dominant_component": budget.components[dom_idx].name,
    }


def evaluate_guard_band(
    measured: float,
    limit: float,
    *,
    op: str = "<=",
    uncertainty: UncertaintyBudget | None = None,
    rule_id: str = "checks.uncertainty.guard_band",
    units: str = "",
) -> CheckResult:
    """Apply ILAC-G8 / ISO 14253-1 guard-band acceptance rule with GUM U_95%."""
    if uncertainty is None or not uncertainty.components:
        return CheckResult(
            rule_id=rule_id,
            category="uncertainty",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.OUT_OF_SCOPE,
            measured=measured,
            limit=limit,
            units=units,
            provenance="GUM JCGM 100:2008 / ILAC-G8:09/2019",
            message="Abstained: no uncertainty budget supplied (cannot fabricate U_95%).",
        )

    gum = propagate_gum_uncertainty(uncertainty)
    u_exp = float(gum["u_expanded"])
    if op in ("<=", "<"):
        margin = limit - measured
    elif op in (">=", ">"):
        margin = measured - limit
    else:
        raise ValueError(f"Unsupported guard-band operator: {op!r}")

    if margin > u_exp:
        status = CheckStatus.PASS
        diag = "PASS_GUARD_BANDED"
        msg = (
            f"Guard-banded PASS: y={measured:.4g} ± {u_exp:.4g} {units} "
            f"(margin={margin:+.4g} > U={u_exp:.4g}, k={gum['k_factor']:.3f}, "
            f"nu_eff={gum['nu_eff']:.1f})."
        )
    elif margin >= -u_exp:
        status = CheckStatus.WARN
        diag = "GUARD_BAND_WARN"
        msg = (
            f"GUARD_BAND_WARN: y={measured:.4g} ± {u_exp:.4g} {units} overlaps limit {limit:.4g} "
            f"(-U <= margin={margin:+.4g} <= U={u_exp:.4g}, k={gum['k_factor']:.3f}, "
            f"nu_eff={gum['nu_eff']:.1f})."
        )
    else:
        status = CheckStatus.FAIL
        diag = "FAIL_OUT_OF_SPEC"
        msg = (
            f"Guard-banded FAIL: y={measured:.4g} ± {u_exp:.4g} {units} violates limit {limit:.4g} "
            f"(margin={margin:+.4g} < -U={-u_exp:.4g})."
        )

    return CheckResult(
        rule_id=rule_id,
        category="uncertainty",
        tier=VerdictTier.CONDITIONAL_BOUND,
        status=status,
        measured=measured,
        limit=limit,
        margin=margin,
        units=units,
        provenance="GUM JCGM 100:2008 / Welch-Satterthwaite / ILAC-G8",
        message=msg,
        details={
            **gum,
            "diagnostic_code": diag,
            "interval_low": round(measured - u_exp, 10),
            "interval_high": round(measured + u_exp, 10),
            "guard_band_margin": round(margin - u_exp, 10),
        },
    )


def propagate_complex_mc_jcgm102(
    nominal: complex,
    cov_ri: list[list[float]] | np.ndarray,
    *,
    n_samples: int = 5000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """JCGM 101/102 complex Monte Carlo uncertainty propagation (correlated Re/Im)."""
    if n_samples < 100:
        raise ValueError("n_samples must be >= 100.")
    cov = np.asarray(cov_ri, dtype=np.float64)
    if cov.shape != (2, 2) or not np.all(np.isfinite(cov)):
        raise ValueError("cov_ri must be a finite 2x2 real-imaginary covariance matrix.")
    cov_sym = 0.5 * (cov + cov.T)
    eigvals = np.linalg.eigvalsh(cov_sym)
    if float(np.min(eigvals)) < -1e-15:
        raise ValueError("cov_ri must be positive semi-definite.")

    rng = np.random.default_rng(seed)
    mu = np.array([nominal.real, nominal.imag], dtype=np.float64)
    cov_psd = np.zeros((2, 2), dtype=np.float64) if np.all(cov_sym == 0.0) else cov_sym
    samples = rng.multivariate_normal(mu, cov_psd, size=n_samples)
    z_samp = samples[:, 0] + 1j * samples[:, 1]
    emp_cov = np.cov(samples, rowvar=False)
    evals, evecs = np.linalg.eigh(emp_cov)
    # 2D chi-square scale factor for coverage ellipse: -2 * ln(1 - p)
    chi2_val = -2.0 * math.log(1.0 - confidence_level)
    semi_major = math.sqrt(max(float(evals[1]), 0.0) * chi2_val)
    semi_minor = math.sqrt(max(float(evals[0]), 0.0) * chi2_val)
    angle_deg = math.degrees(math.atan2(float(evecs[1, 1]), float(evecs[0, 1])))

    alpha_lo = 0.5 * (1.0 - confidence_level)
    alpha_hi = 1.0 - alpha_lo
    mags = np.abs(z_samp)
    phs = np.degrees(np.angle(z_samp))
    return {
        "method": "jcgm_102_complex_mc",
        "n_samples": int(n_samples),
        "confidence_level": float(confidence_level),
        "mean_re": round(float(np.mean(samples[:, 0])), 10),
        "mean_im": round(float(np.mean(samples[:, 1])), 10),
        "cov_ri": [
            [round(float(emp_cov[0, 0]), 12), round(float(emp_cov[0, 1]), 12)],
            [round(float(emp_cov[1, 0]), 12), round(float(emp_cov[1, 1]), 12)],
        ],
        "ellipse": {
            "semi_major": round(semi_major, 10),
            "semi_minor": round(semi_minor, 10),
            "angle_deg": round(angle_deg, 4),
            "chi2_factor": round(chi2_val, 6),
        },
        "mag_interval": [
            round(float(np.quantile(mags, alpha_lo)), 10),
            round(float(np.quantile(mags, alpha_hi)), 10),
        ],
        "phase_deg_interval": [
            round(float(np.quantile(phs, alpha_lo)), 4),
            round(float(np.quantile(phs, alpha_hi)), 4),
        ],
        "derived": True,
    }


def compute_vna_12term_sensitivities(
    *,
    mode: Literal["reflection", "transmission"] = "reflection",
    s11: complex = 0.5 + 0.0j,
    s21: complex = 0.8 + 0.0j,
    s12: complex | None = None,
    s22: complex | None = None,
) -> dict[str, float]:
    """Analytical first-order sensitivity magnitudes |dS_meas / d(e_i)| for 12-term VNA model.

    Reflection model (e00 directivity, e11 source match, e22 load match, e10e01 tracking):
        S11_m = e00 + e10e01 * S11_a / (1 - e11 * S11_a),
        S11_a = S11 + S12 * S21 * e22 / (1 - e22 * S22).
    Evaluated around nominal calibrated error box (e00=e11=e22=e30=0, tracking=1).

    Transmission model (e30 isolation/noise, e11 source match, e22 load match, e10e32 tracking):
        S21_m = e30 + e10e32 * S21 / ((1 - e11*S11)*(1 - e22*S22) - e11*e22*S12*S21).
    """
    s12_eff = s21 if s12 is None else s12
    s22_eff = s11 if s22 is None else s22
    mag11 = abs(s11)
    mag21 = abs(s21)
    mag22 = abs(s22_eff)
    if mode == "reflection":
        return {
            "directivity": 1.0,
            "source_match": float(mag11 * mag11),
            "load_match": float(abs(s12_eff * s21)),
            "refl_tracking": float(mag11),
            "trans_tracking": 0.0,
            "noise_floor": 1.0,
            "cable_drift": float(max(mag11, 1e-12)),
            "connector_repeat": float(max(mag11, 1e-12)),
        }
    if mode == "transmission":
        return {
            "directivity": 0.0,
            "source_match": float(mag11 * mag21),
            "load_match": float(mag22 * mag21),
            "refl_tracking": 0.0,
            "trans_tracking": float(mag21),
            "noise_floor": 1.0,
            "cable_drift": float(max(mag21, 1e-12)),
            "connector_repeat": float(max(mag21, 1e-12)),
        }
    raise ValueError(f"Unsupported mode {mode!r}; expected 'reflection' or 'transmission'.")


def build_euramet_cg12_vna_budget(
    *,
    directivity_u: float | None = None,
    source_match_u: float | None = None,
    load_match_u: float | None = None,
    refl_tracking_u: float | None = None,
    trans_tracking_u: float | None = None,
    noise_floor_u: float = 0.0,
    cable_drift_u: float = 0.0,
    connector_repeat_u: float = 0.0,
    confidence_level: float = 0.95,
    mode: Literal["reflection", "transmission"] = "reflection",
    s11: complex = 0.5 + 0.0j,
    s21: complex = 0.8 + 0.0j,
    s12: complex | None = None,
    s22: complex | None = None,
) -> dict[str, Any]:
    """Build EURAMET cg-12 VNA uncertainty budget with analytical 12-term Jacobians.

    Returns honest OUT_OF_SCOPE if required error-box standard uncertainties are missing.
    """
    req = (directivity_u, source_match_u, load_match_u, refl_tracking_u, trans_tracking_u)
    if any(v is None for v in req):
        return {
            "status": "OUT_OF_SCOPE",
            "message": "Abstained: supply directivity, source/load match & tracking terms.",
        }
    sens = compute_vna_12term_sensitivities(
        mode=mode, s11=s11, s21=s21, s12=s12, s22=s22
    )
    comps = [
        UncertaintyComponent(
            name="directivity",
            std_uncertainty=float(directivity_u or 0.0),
            sensitivity=sens["directivity"],
        ),
        UncertaintyComponent(
            name="source_match",
            std_uncertainty=float(source_match_u or 0.0),
            sensitivity=sens["source_match"],
        ),
        UncertaintyComponent(
            name="load_match",
            std_uncertainty=float(load_match_u or 0.0),
            sensitivity=sens["load_match"],
        ),
        UncertaintyComponent(
            name="refl_tracking",
            std_uncertainty=float(refl_tracking_u or 0.0),
            sensitivity=sens["refl_tracking"],
        ),
        UncertaintyComponent(
            name="trans_tracking",
            std_uncertainty=float(trans_tracking_u or 0.0),
            sensitivity=sens["trans_tracking"],
        ),
        UncertaintyComponent(
            name="noise_floor",
            std_uncertainty=noise_floor_u,
            sensitivity=sens["noise_floor"],
        ),
        UncertaintyComponent(
            name="cable_drift",
            std_uncertainty=cable_drift_u,
            sensitivity=sens["cable_drift"],
        ),
        UncertaintyComponent(
            name="connector_repeat",
            std_uncertainty=connector_repeat_u,
            sensitivity=sens["connector_repeat"],
            dof=5.0,
            kind="type_a",
        ),
    ]
    budget = UncertaintyBudget(components=comps, confidence_level=confidence_level)
    gum = propagate_gum_uncertainty(budget)
    return {
        "status": "PASS",
        "standard": "EURAMET cg-12",
        "mode": mode,
        "sensitivities": {k: round(v, 8) for k, v in sens.items()},
        "gum": gum,
        "derived": True,
    }


def build_ota_chamber_budget(
    *,
    probe_cal_db: float | None = None,
    cable_mismatch_db: float | None = None,
    quiet_zone_ripple_db: float | None = None,
    path_loss_db: float | None = None,
    temp_drift_db: float = 0.0,
) -> dict[str, Any]:
    """Build CTIA/3GPP OTA anechoic chamber k=2 expanded uncertainty budget (dB)."""
    req = (probe_cal_db, cable_mismatch_db, quiet_zone_ripple_db, path_loss_db)
    if any(v is None for v in req):
        return {
            "status": "OUT_OF_SCOPE",
            "message": "Abstained: supply probe_cal, cable_mismatch, quiet_zone_ripple, path_loss.",
        }
    comps = [
        UncertaintyComponent(name="probe_calibration", std_uncertainty=float(probe_cal_db or 0.0)),
        UncertaintyComponent(
            name="cable_mismatch", std_uncertainty=float(cable_mismatch_db or 0.0)
        ),
        UncertaintyComponent(
            name="quiet_zone_ripple", std_uncertainty=float(quiet_zone_ripple_db or 0.0)
        ),
        UncertaintyComponent(name="path_loss", std_uncertainty=float(path_loss_db or 0.0)),
        UncertaintyComponent(name="temp_drift", std_uncertainty=temp_drift_db),
    ]
    gum = propagate_gum_uncertainty(UncertaintyBudget(components=comps, confidence_level=0.9545))
    return {"status": "PASS", "standard": "CTIA/3GPP OTA", "gum": gum, "derived": True}


def evaluate_joint_corner_mc_yield(
    corners: list[float],
    limit: float,
    *,
    op: str = "<=",
    uncertainty: UncertaintyBudget | None = None,
    n_samples: int = 2000,
    seed: int = 42,
    min_yield: float = 0.90,
    confidence_level: float = 0.95,
) -> dict[str, Any]:
    """Joint PVT corner + GUM Monte Carlo yield signoff with Clopper-Pearson lower bound."""
    from scipy.stats import beta as beta_dist

    if not corners:
        return {"status": "OUT_OF_SCOPE", "exit_code": 0, "message": "Abstained: empty corners."}
    arr = np.asarray(corners, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        return {
            "status": "HARD_VIOLATION",
            "exit_code": 2,
            "message": "HARD_VIOLATION: non-finite corner value encountered.",
        }
    u_c = float(propagate_gum_uncertainty(uncertainty)["u_c"]) if uncertainty else 0.0
    rng = np.random.default_rng(seed)
    per_corner_yields: list[float] = []
    tot_pass = 0
    tot_n = arr.size * n_samples
    for val in arr:
        draws = (
            rng.normal(loc=float(val), scale=u_c, size=n_samples)
            if u_c > 0.0
            else np.full(n_samples, float(val))
        )
        if op in ("<=", "<"):
            ok_cnt = int(np.sum(draws <= limit))
        elif op in (">=", ">"):
            ok_cnt = int(np.sum(draws >= limit))
        else:
            raise ValueError(f"Unsupported operator: {op!r}")
        tot_pass += ok_cnt
        per_corner_yields.append(round(ok_cnt / n_samples, 6))

    joint_yield = tot_pass / tot_n
    worst_yield = min(per_corner_yields)
    alpha = 1.0 - confidence_level
    # Never inflate i.i.d. sample count by pooling correlated MC draws across distinct corners,
    # and never apply floor() cliff-collapse on small corner counts (e.g. 2.99 -> 2).
    n_indep = int(arr.size)
    k_corners_passed_mc = int(sum(1 for y in per_corner_yields if y >= min_yield))
    if u_c == 0.0:
        k_eff = float(sum(1 for y in per_corner_yields if y >= 1.0 - 1e-12))
        cp_method = "exact_binomial_corners"
    else:
        k_eff = float(sum(per_corner_yields))
        cp_method = "continuous_beta_corners"
    if k_eff <= 0.0:
        cp_lower = 0.0
    else:
        cp_lower = float(beta_dist.ppf(alpha, k_eff, max(n_indep - k_eff + 1.0, 1e-12)))
    passed = cp_lower >= min_yield
    return {
        "status": "PASS" if passed else "FAIL",
        "exit_code": 0 if passed else 1,
        "n_corners": int(arr.size),
        "n_samples_per_corner": int(n_samples),
        "u_c": round(u_c, 8),
        "per_corner_yields": per_corner_yields,
        "k_corners_passed_mc": k_corners_passed_mc,
        "k_effective_corners": round(k_eff, 6),
        "clopper_pearson_method": cp_method,
        "worst_corner_yield": round(worst_yield, 6),
        "joint_yield": round(joint_yield, 6),
        "clopper_pearson_lower": round(cp_lower, 6),
        "min_yield": float(min_yield),
        "derived": True,
    }


def propagate_sparam_uncertainty_margin(
    s_value: complex,
    limit: float,
    *,
    op: str = "<=",
    metric: Literal["s_db", "s_mag", "s_phase_deg"] = "s_db",
    u_mag: float | None = None,
    u_phase_deg: float | None = None,
    cov_ri: list[list[float]] | np.ndarray | None = None,
    confidence_level: float = 0.95,
    coverage_factor: float | None = None,
) -> dict[str, Any]:
    """Propagate VNA GUM uncertainty (u_mag, u_phase_deg, or 2x2 cov_ri) into S-param margin.

    Classifies the decision strictly into ``PASS`` (margin > U), ``UNCERTAIN``
    (-U <= margin <= U), or ``FAIL`` (margin < -U).
    """
    if u_mag is None and u_phase_deg is None and cov_ri is None:
        return {
            "classification": "OUT_OF_SCOPE",
            "status": CheckStatus.OUT_OF_SCOPE.value,
            "message": "Abstained: supply u_mag, u_phase_deg, or cov_ri.",
        }

    re = float(s_value.real)
    im = float(s_value.imag)
    mag = max(abs(complex(re, im)), 1e-15)
    phase_deg = math.degrees(math.atan2(im, re))

    if cov_ri is not None:
        cov = np.asarray(cov_ri, dtype=np.float64)
        if cov.shape != (2, 2) or not np.all(np.isfinite(cov)):
            raise ValueError("cov_ri must be a finite 2x2 matrix.")
        cov_sym = 0.5 * (cov + cov.T)
        if float(np.min(np.linalg.eigvalsh(cov_sym))) < -1e-15:
            raise ValueError("cov_ri must be positive semi-definite.")
        j_mag = np.array([re / mag, im / mag], dtype=np.float64)
        u_mag_eff = math.sqrt(max(0.0, float(j_mag @ cov_sym @ j_mag)))
        j_ph_rad = np.array([-im / (mag * mag), re / (mag * mag)], dtype=np.float64)
        u_phase_eff_deg = math.degrees(math.sqrt(max(0.0, float(j_ph_rad @ cov_sym @ j_ph_rad))))
    else:
        if u_mag is not None and (not math.isfinite(u_mag) or u_mag < 0.0):
            raise ValueError(f"u_mag must be finite and >= 0, got {u_mag!r}")
        if u_phase_deg is not None and (not math.isfinite(u_phase_deg) or u_phase_deg < 0.0):
            raise ValueError(f"u_phase_deg must be finite and >= 0, got {u_phase_deg!r}")
        u_mag_eff = float(u_mag or 0.0)
        u_phase_eff_deg = float(u_phase_deg or 0.0)

    alpha_tail = 0.5 + 0.5 * confidence_level
    k = float(coverage_factor) if coverage_factor is not None else float(norm_dist.ppf(alpha_tail))
    if not math.isfinite(k) or k <= 0.0:
        raise ValueError(f"coverage_factor must be finite and > 0, got {k!r}")

    if metric == "s_db":
        measured = 20.0 * math.log10(mag)
        u_c = (20.0 / math.log(10.0)) * (u_mag_eff / mag)
        units = "dB"
    elif metric == "s_mag":
        measured = mag
        u_c = u_mag_eff
        units = "linear"
    elif metric == "s_phase_deg":
        measured = phase_deg
        u_c = u_phase_eff_deg
        units = "deg"
    else:
        raise ValueError(f"Unsupported metric {metric!r}; expected s_db|s_mag|s_phase_deg.")

    u_exp = k * u_c
    if metric == "s_phase_deg":
        # Wrap circular phase difference into (-180, 180] deg across +/-180 deg branch cut.
        wrapped_diff = ((measured - limit + 180.0) % 360.0) - 180.0
        if op in ("<=", "<"):
            margin = -wrapped_diff
        elif op in (">=", ">"):
            margin = wrapped_diff
        else:
            raise ValueError(f"Unsupported operator: {op!r}")
    elif op in ("<=", "<"):
        margin = limit - measured
    elif op in (">=", ">"):
        margin = measured - limit
    else:
        raise ValueError(f"Unsupported operator: {op!r}")

    if margin > u_exp:
        classification = "PASS"
        check_status = CheckStatus.PASS
    elif margin >= -u_exp:
        classification = "UNCERTAIN"
        check_status = CheckStatus.WARN
    else:
        classification = "FAIL"
        check_status = CheckStatus.FAIL

    return {
        "classification": classification,
        "status": check_status.value,
        "metric": metric,
        "op": op,
        "measured": round(measured, 8),
        "limit": round(limit, 8),
        "margin": round(margin, 8),
        "units": units,
        "u_mag": round(u_mag_eff, 10),
        "u_phase_deg": round(u_phase_eff_deg, 8),
        "u_c": round(u_c, 10),
        "k_factor": round(k, 8),
        "confidence_level": float(confidence_level),
        "u_expanded": round(u_exp, 10),
        "interval_low": round(measured - u_exp, 8),
        "interval_high": round(measured + u_exp, 8),
        "derived": True,
    }
