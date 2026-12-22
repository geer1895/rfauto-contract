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
    elif margin >= 0.0:
        status = CheckStatus.WARN
        diag = "GUARD_BAND_WARN"
        msg = (
            f"GUARD_BAND_WARN: y={measured:.4g} ± {u_exp:.4g} {units} overlaps limit {limit:.4g} "
            f"(0 <= margin={margin:+.4g} <= U={u_exp:.4g}, k={gum['k_factor']:.3f}, "
            f"nu_eff={gum['nu_eff']:.1f})."
        )
    else:
        status = CheckStatus.FAIL
        diag = "FAIL_OUT_OF_SPEC"
        msg = (
            f"Guard-banded FAIL: y={measured:.4g} ± {u_exp:.4g} {units} violates limit {limit:.4g} "
            f"(margin={margin:+.4g} < 0)."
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
