"""Read-only nonlinear X-parameter (.xnp) & Load-Pull physical forensics."""

from __future__ import annotations

import math
from typing import Any

from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult
from rfauto_contract.io.xparam_xnp import LoadPullDataset, XParamDataset


def check_xparam_dataset(
    ds: XParamDataset,
    *,
    energy_tol: float = 1e-3,
    small_signal_xt_tol: float = 0.05,
) -> CheckResult:
    """Audit X-parameter multi-harmonic energy conservation & X^(T) small-signal consistency."""
    if not ds.points:
        return CheckResult(
            rule_id="checks.xparam.energy_consistency",
            category="forensics",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.OUT_OF_SCOPE,
            message="Abstained: empty X-parameter dataset.",
        )
    worst_ratio = 0.0
    max_xt = 0.0
    issues: list[str] = []
    for idx, pt in enumerate(ds.points):
        p_in = sum(abs(v) ** 2 for v in pt.a_waves.values())
        p_out = sum(abs(v) ** 2 for v in pt.b_waves.values())
        budget = p_in + max(0.0, pt.p_dc_w)
        if budget > 0.0:
            ratio = p_out / budget
            worst_ratio = max(worst_ratio, ratio)
            if ratio > 1.0 + energy_tol:
                return CheckResult(
                    rule_id="checks.xparam.energy_consistency",
                    category="forensics",
                    tier=VerdictTier.HARD_VIOLATION,
                    status=CheckStatus.FAIL,
                    measured=round(ratio, 6),
                    limit=1.0,
                    margin=round(1.0 - ratio, 6),
                    units="P_out/P_avail",
                    provenance="Multi-harmonic energy conservation axiom (read-only X-parameter).",
                    message=(
                        f"HARD_VIOLATION: point #{idx} violates nonlinear energy conservation "
                        f"(P_out={p_out:.4f} W > P_in+P_DC={budget:.4f} W, ratio={ratio:.4f})."
                    ),
                    details={
                        "point_index": idx,
                        "source_sha256": ds.source_sha256,
                        "p_in_w": round(p_in, 6),
                        "p_dc_w": round(pt.p_dc_w, 6),
                        "p_out_w": round(p_out, 6),
                    },
                )
        for v in pt.x_t.values():
            max_xt = max(max_xt, abs(v))
        # Small-signal check: if P_in < 1e-4 W and X^(T) is large, flag consistency warning.
        if p_in < 1e-4 and pt.x_t and max(abs(v) for v in pt.x_t.values()) > small_signal_xt_tol:
            issues.append(f"point #{idx} has large small-signal X^(T)={max_xt:.4f}")

    return CheckResult(
        rule_id="checks.xparam.energy_consistency",
        category="forensics",
        tier=VerdictTier.HARD_VIOLATION,
        status=CheckStatus.PASS if not issues else CheckStatus.WARN,
        measured=round(worst_ratio, 6),
        limit=1.0,
        margin=round(1.0 - worst_ratio, 6),
        units="P_out/P_avail",
        provenance="Multi-harmonic energy conservation axiom (read-only X-parameter).",
        message=(
            f"X-parameter audit: worst P_out/(P_in+P_DC)={worst_ratio:.4f}, "
            f"max|X^(T)|={max_xt:.4f}, points={len(ds.points)}."
            + (f" Issues: {'; '.join(issues)}." if issues else "")
        ),
        details={
            "source_sha256": ds.source_sha256,
            "n_points": len(ds.points),
            "worst_energy_ratio": round(worst_ratio, 6),
            "max_xt_mag": round(max_xt, 6),
            "issues": issues,
        },
    )


def check_loadpull_dataset(
    ds: LoadPullDataset,
    *,
    energy_tol: float = 1e-3,
    gamma_tol: float = 1e-4,
) -> CheckResult:
    """Audit Load-Pull sweep for energy conservation, PAE <= 100%, and reflection anomalies."""
    if not ds.points:
        return CheckResult(
            rule_id="checks.loadpull.forensics",
            category="forensics",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.OUT_OF_SCOPE,
            message="Abstained: empty Load-Pull dataset.",
        )
    max_pae = 0.0
    max_gamma = 0.0
    issues: list[str] = []
    for idx, pt in enumerate(ds.points):
        g_mag = abs(pt.gamma_load)
        max_gamma = max(max_gamma, g_mag)
        if ds.passive_tuner and g_mag > 1.0 + gamma_tol:
            return CheckResult(
                rule_id="checks.loadpull.forensics",
                category="forensics",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.FAIL,
                measured=round(g_mag, 6),
                limit=1.0,
                margin=round(1.0 - g_mag, 6),
                units="|Gamma_L|",
                provenance="Passive Load-Pull tuner reflection bound |Gamma_L| <= 1.",
                message=(
                    f"HARD_VIOLATION: passive tuner point #{idx} has |Gamma_L|={g_mag:.5f} > 1.0."
                ),
                details={"point_index": idx, "source_sha256": ds.source_sha256},
            )
        if not ds.passive_tuner and g_mag >= 1.0:
            issues.append(f"active load injection point #{idx} |Gamma_L|={g_mag:.4f}")

        p_avail = pt.p_in_w + max(0.0, pt.p_dc_w)
        p_total_out = pt.p_out_w + max(0.0, pt.p_refl_w)
        if p_avail > 0.0 and p_total_out > p_avail * (1.0 + energy_tol):
            ratio = p_total_out / p_avail
            return CheckResult(
                rule_id="checks.loadpull.forensics",
                category="forensics",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.FAIL,
                measured=round(ratio, 6),
                limit=1.0,
                margin=round(1.0 - ratio, 6),
                units="P_out/P_avail",
                provenance="Load-Pull energy conservation axiom.",
                message=(
                    f"HARD_VIOLATION: Load-Pull point #{idx} violates energy conservation "
                    f"(P_out+P_refl={p_total_out:.4f} W > P_in+P_DC={p_avail:.4f} W)."
                ),
                details={"point_index": idx, "source_sha256": ds.source_sha256},
            )
        if pt.p_dc_w > 0.0:
            pae = (pt.p_out_w - pt.p_in_w) / pt.p_dc_w
            max_pae = max(max_pae, pae)
            if pae > 1.0 + energy_tol:
                return CheckResult(
                    rule_id="checks.loadpull.forensics",
                    category="forensics",
                    tier=VerdictTier.HARD_VIOLATION,
                    status=CheckStatus.FAIL,
                    measured=round(pae * 100.0, 3),
                    limit=100.0,
                    margin=round(100.0 - pae * 100.0, 3),
                    units="%",
                    provenance="PAE conservation axiom PAE <= 100%.",
                    message=f"HARD_VIOLATION: Load-Pull point #{idx} claims PAE={pae * 100:.2f}%.",
                    details={"point_index": idx, "source_sha256": ds.source_sha256},
                )

    return CheckResult(
        rule_id="checks.loadpull.forensics",
        category="forensics",
        tier=VerdictTier.HARD_VIOLATION,
        status=CheckStatus.PASS if not issues else CheckStatus.WARN,
        measured=round(max_pae * 100.0, 3),
        limit=100.0,
        margin=round(100.0 - max_pae * 100.0, 3),
        units="%",
        provenance="Load-Pull energy conservation & reflection forensics (read-only).",
        message=(
            f"Load-Pull audit: max PAE={max_pae * 100:.2f}%, max|Gamma_L|={max_gamma:.4f}, "
            f"points={len(ds.points)}."
            + (f" Issues: {'; '.join(issues)}." if issues else "")
        ),
        details={
            "source_sha256": ds.source_sha256,
            "n_points": len(ds.points),
            "max_pae_pct": round(max_pae * 100.0, 3),
            "max_gamma_load": round(max_gamma, 6),
            "issues": issues,
        },
    )


def check_xparam_rfpack_payload(payload: dict[str, Any]) -> CheckResult:
    """Validate optional .rfpack.zip v3 'xparam_nonlinear' payload dict."""
    if not payload:
        return CheckResult(
            rule_id="rfpack.xparam_nonlinear",
            category="rfpack",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.OUT_OF_SCOPE,
            message="Abstained: empty xparam_nonlinear payload.",
        )
    p_in = float(payload.get("p_in_w", 0.0))
    p_dc = float(payload.get("p_dc_w", 0.0))
    p_out = float(payload.get("p_out_w", 0.0))
    p_refl = float(payload.get("p_refl_w", 0.0))
    if not all(math.isfinite(v) for v in (p_in, p_dc, p_out, p_refl)):
        return CheckResult(
            rule_id="rfpack.xparam_nonlinear",
            category="rfpack",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.FAIL,
            message="HARD_VIOLATION: non-finite values in xparam_nonlinear payload.",
        )
    if (p_in > 0.0 or p_dc > 0.0) and (p_out + p_refl) > (p_in + p_dc) * (1.0 + 1e-3):
        ratio = (p_out + p_refl) / max(p_in + p_dc, 1e-12)
        return CheckResult(
            rule_id="rfpack.xparam_nonlinear",
            category="rfpack",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.FAIL,
            measured=round(ratio, 6),
            limit=1.0,
            margin=round(1.0 - ratio, 6),
            message=(
                f"HARD_VIOLATION: embedded xparam_nonlinear violates energy conservation "
                f"({p_out + p_refl:.4f} W > {p_in + p_dc:.4f} W)."
            ),
            details=payload,
        )
    return CheckResult(
        rule_id="rfpack.xparam_nonlinear",
        category="rfpack",
        tier=VerdictTier.SPEC_ASSERTION,
        status=CheckStatus.PASS,
        message="Embedded xparam_nonlinear payload passed energy/integrity check.",
        details=payload,
    )
