"""Zero-trust numerical error-bar certification layer (schema: zero_trust_error_bars_v1).

Reads neutral solver ``accuracy_certificate.json`` ``error_bars`` payloads (zero cross-repo
imports) and computes exact nonlinear magnitude bounds from ``|S(f)| +/- delta_s_bar(f)``
without ever using the linear ``8.686 * dS / |S|`` approximation near deep notches.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from rfauto_contract.core.enums import CheckStatus, ComparisonOp
from rfauto_contract.core.models import ContractReport, ContractSpec, NetworkData
from rfauto_contract.core.renorm import needs_renormalization, renormalize_network
from rfauto_contract.core.text_io import read_text_auto
from rfauto_contract.core.units import parse_db, parse_dimensionless

ERROR_BAR_SCHEMA_VERSION = "zero_trust_error_bars_v1"

CERT_PASS = "CERTIFIED_PASS"
CERT_AMBIGUOUS = "AMBIGUOUS_WITHIN_ERROR_BAR"
CERT_FAIL = "CERTIFIED_FAIL"
CERT_UNESTIMATED = "UNESTIMATED_ERROR_BAR"


def _is_finite_non_bool(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _require_opt_nonneg(val: Any, name: str) -> float | None:
    if val is None:
        return None
    if not _is_finite_non_bool(val) or float(val) < 0.0:
        raise ValueError(f"{name} must be null or a finite number >= 0, got {val!r}.")
    return float(val)


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant {token!r} is not allowed in accuracy certificate.")


def _assert_json_finite(obj: Any, path: str) -> None:
    if isinstance(obj, float) and not math.isfinite(obj):
        raise ValueError(f"{path} contains non-finite float {obj!r}.")
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            _assert_json_finite(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for idx, v in enumerate(obj):
            _assert_json_finite(v, f"{path}[{idx}]")


def load_error_bars_cert_doc(source: Mapping[str, Any] | str | Path) -> dict[str, Any]:
    """Load an accuracy certificate dict from memory or a JSON file path."""
    if isinstance(source, (str, Path)):
        raw = json.loads(read_text_auto(Path(source)), parse_constant=_reject_json_constant)
        if not isinstance(raw, dict):
            raise ValueError(f"Expected JSON object in accuracy certificate: {source}")
        return raw
    if not isinstance(source, Mapping):
        raise ValueError(
            f"Expected Mapping or JSON path for accuracy_cert, got {type(source).__name__}."
        )
    return dict(source)


def parse_error_bars_cert(cert_doc: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and normalize a ``zero_trust_error_bars_v1`` payload (raises ValueError)."""
    if "error_bars" in cert_doc:
        eb_raw = cert_doc["error_bars"]
        if not isinstance(eb_raw, Mapping):
            raise ValueError("accuracy_certificate['error_bars'] must be a JSON object.")
        eb = dict(eb_raw)
    else:
        eb = dict(cert_doc)

    if eb.get("schema_version") != ERROR_BAR_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported error_bars schema_version={eb.get('schema_version')!r}; "
            f"expected {ERROR_BAR_SCHEMA_VERSION!r}."
        )

    unest = eb.get("unestimated_discretization")
    if not isinstance(unest, bool):
        raise ValueError(
            f"unestimated_discretization must be a boolean, got {unest!r}."
        )
    partial = eb.get("partial_error_bar", False)
    if not isinstance(partial, bool):
        raise ValueError(f"partial_error_bar must be a boolean, got {partial!r}.")

    raw_freqs = eb.get("freqs_hz")
    if not isinstance(raw_freqs, list) or not raw_freqs:
        raise ValueError("freqs_hz must be a non-empty list of finite strictly ascending floats.")
    freqs: list[float] = []
    for idx, fv in enumerate(raw_freqs):
        if not _is_finite_non_bool(fv) or float(fv) < 0.0:
            raise ValueError(f"freqs_hz[{idx}] must be finite >= 0, got {fv!r}.")
        f_num = float(fv)
        if freqs and f_num <= freqs[-1]:
            raise ValueError(
                f"freqs_hz must be strictly ascending (freqs_hz[{idx}]={f_num} <= {freqs[-1]})."
            )
        freqs.append(f_num)

    discrete_amr = _require_opt_nonneg(eb.get("discrete_amr_delta_s"), "discrete_amr_delta_s")
    solver_res = _require_opt_nonneg(eb.get("solver_residual_bound"), "solver_residual_bound")
    mor_bound = _require_opt_nonneg(eb.get("mor_roussopoulos_bound"), "mor_roussopoulos_bound")

    raw_bars = eb.get("s_param_error_bar_abs")
    bars: list[float] | None
    if raw_bars is None:
        bars = None
    else:
        if not isinstance(raw_bars, list):
            raise ValueError("s_param_error_bar_abs must be null or a list of finite floats >= 0.")
        if len(raw_bars) != len(freqs):
            raise ValueError(
                f"s_param_error_bar_abs length ({len(raw_bars)}) does not match "
                f"freqs_hz length ({len(freqs)})."
            )
        bars = []
        comp_floor = max(discrete_amr or 0.0, solver_res or 0.0, mor_bound or 0.0)
        for idx, bv in enumerate(raw_bars):
            if not _is_finite_non_bool(bv) or float(bv) < 0.0:
                raise ValueError(
                    f"s_param_error_bar_abs[{idx}] must be finite >= 0, got {bv!r}."
                )
            b_num = float(bv)
            if b_num < comp_floor - 1e-12:
                raise ValueError(
                    f"s_param_error_bar_abs[{idx}]={b_num!r} is smaller than declared "
                    f"component bound {comp_floor!r}."
                )
            bars.append(b_num)

    pm_raw = eb.get("port_mode_diag")
    pm_diag: dict[str, Any] | None = None
    if pm_raw is not None:
        if not isinstance(pm_raw, Mapping):
            raise ValueError("port_mode_diag must be null or a JSON object.")
        _assert_json_finite(pm_raw, "port_mode_diag")
        pm_diag = dict(pm_raw)
        n_modes = pm_diag.get("waveport_n_modes", 1)
        if n_modes != "auto" and (
            isinstance(n_modes, bool) or not isinstance(n_modes, int) or n_modes < 1
        ):
            raise ValueError(
                f"port_mode_diag.waveport_n_modes must be int >= 1 or 'auto', got {n_modes!r}."
            )
        hom = pm_diag.get("higher_order_mode_above_cutoff", False)
        if not isinstance(hom, bool):
            raise ValueError(
                "port_mode_diag.higher_order_mode_above_cutoff must be a boolean."
            )

    febi_raw = eb.get("febi_quadrature_diag")
    if febi_raw is not None:
        if not isinstance(febi_raw, Mapping):
            raise ValueError("febi_quadrature_diag must be null or a JSON object.")
        _assert_json_finite(febi_raw, "febi_quadrature_diag")

    vd_raw = eb.get("validity_domain")
    vd: dict[str, Any] | None = None
    if vd_raw is not None:
        if not isinstance(vd_raw, Mapping):
            raise ValueError("validity_domain must be null or a JSON object.")
        _assert_json_finite(vd_raw, "validity_domain")
        vd = dict(vd_raw)
        if "z0_ref_ohm" in vd and vd["z0_ref_ohm"] is not None:
            z0v = vd["z0_ref_ohm"]
            if not _is_finite_non_bool(z0v) or float(z0v) <= 0.0:
                raise ValueError(
                    f"validity_domain.z0_ref_ohm must be finite > 0, got {z0v!r}."
                )

    raw_num_conv = cert_doc.get("numerically_converged", eb.get("numerically_converged"))
    if raw_num_conv is not None and not isinstance(raw_num_conv, bool):
        raise ValueError(
            f"numerically_converged must be a boolean or null, got {raw_num_conv!r}."
        )
    num_conv: bool | None = raw_num_conv

    return {
        "schema_version": ERROR_BAR_SCHEMA_VERSION,
        "freqs_hz": freqs,
        "discrete_amr_delta_s": discrete_amr,
        "unestimated_discretization": unest,
        "solver_residual_bound": solver_res,
        "mor_roussopoulos_bound": mor_bound,
        "s_param_error_bar_abs": bars,
        "partial_error_bar": partial,
        "port_mode_diag": pm_diag,
        "febi_quadrature_diag": dict(febi_raw) if febi_raw is not None else None,
        "validity_domain": vd,
        "numerically_converged": num_conv,
    }


def _eval_op_all(vals: np.ndarray, op: ComparisonOp, limit: float) -> bool:
    if vals.size == 0 or not bool(np.all(np.isfinite(vals))):
        return False
    if op == ComparisonOp.LE:
        return bool(np.all(vals <= limit + 1e-12))
    if op == ComparisonOp.LT:
        return bool(np.all(vals < limit))
    if op == ComparisonOp.GE:
        return bool(np.all(vals >= limit - 1e-12))
    return bool(np.all(vals > limit))


def _worst_and_best_margin(
    val_lo: np.ndarray,
    val_hi: np.ndarray,
    op: ComparisonOp,
    limit: float,
) -> tuple[float, float]:
    if op in (ComparisonOp.LE, ComparisonOp.LT):
        # Upper value is worst-case; lower value is best-case.
        return float(np.min(limit - val_hi)), float(np.min(limit - val_lo))
    # Lower value is worst-case; upper value is best-case.
    return float(np.min(val_lo - limit)), float(np.min(val_hi - limit))


def evaluate_error_bar_certification(
    spec: ContractSpec,
    nominal: NetworkData | None,
    report: ContractReport,
    cert_doc: Mapping[str, Any] | None,
    *,
    z_ref_ohm: float = 50.0,
    measured_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Certify contract spec rules under exact nonlinear ``|S(f)| +/- delta_s_bar(f)`` bounds."""
    if cert_doc is None:
        missing_rules = [
            {
                "rule_id": rule.id,
                "metric": rule.metric,
                "band_hz": [float(rule.band_hz[0]), float(rule.band_hz[1])],
                "op": rule.op.value,
                "limit": rule.limit,
                "nominal_status": None,
                "status": CERT_UNESTIMATED,
                "reason": "missing_accuracy_certificate",
            }
            for rule in spec.specs
        ]
        return {
            "schema_version": ERROR_BAR_SCHEMA_VERSION,
            "overall_status": CERT_UNESTIMATED,
            "signoff_eligible_under_error_bar": False,
            "unestimated_discretization": True,
            "partial_error_bar": False,
            "all_zero_error_bars": False,
            "zero_or_null_components": True,
            "higher_order_mode_blocked": False,
            "port_mode_diag": None,
            "febi_quadrature_diag": None,
            "validity_domain": None,
            "numerically_converged": None,
            "rules": missing_rules,
        }

    eb = parse_error_bars_cert(cert_doc)
    cert_freqs = np.asarray(eb["freqs_hz"], dtype=np.float64)
    cert_bars_list: list[float] | None = eb["s_param_error_bar_abs"]
    cert_bars = (
        np.asarray(cert_bars_list, dtype=np.float64) if cert_bars_list is not None else None
    )
    pm_diag: dict[str, Any] | None = eb["port_mode_diag"]
    higher_order_blocked = bool(
        pm_diag is not None
        and pm_diag.get("higher_order_mode_above_cutoff") is True
        and pm_diag.get("waveport_n_modes") == 1
    )
    is_partial_eb = bool(eb["partial_error_bar"])
    amr_val = eb["discrete_amr_delta_s"]
    res_val = eb["solver_residual_bound"]
    has_required_components = (
        amr_val is not None
        and float(amr_val) > 0.0
        and res_val is not None
        and float(res_val) > 0.0
    )
    all_bars_zero = cert_bars is not None and (
        cert_bars.size == 0 or not bool(np.any(cert_bars > 0.0))
    )
    zero_or_null_components = not has_required_components
    unestimated_global = bool(
        eb["unestimated_discretization"]
        or is_partial_eb
        or cert_bars is None
        or zero_or_null_components
        or all_bars_zero
    )

    m_arr: np.ndarray | None = None
    is_partial_mask = False
    if measured_mask is not None and nominal is not None:
        cand_m = np.asarray(measured_mask, dtype=bool)
        if cand_m.ndim == 2 and cand_m.shape == (nominal.n_ports, nominal.n_ports):
            m_arr = cand_m
            is_partial_mask = not bool(np.all(cand_m))

    eff_net: NetworkData | None = None
    renorm_error: str | None = None
    if nominal is not None:
        if nominal.is_finite and needs_renormalization(nominal.z0_matrix(), z_ref_ohm):
            if is_partial_mask:
                renorm_error = "partial_measured_mask_renorm_blocked"
            else:
                try:
                    eff_net = renormalize_network(nominal, z_ref=z_ref_ohm)
                except (ValueError, np.linalg.LinAlgError) as exc:
                    renorm_error = str(exc)
        else:
            eff_net = nominal

    by_id = {r.rule_id: r for r in report.results if r.category == "spec"}
    rule_certs: list[dict[str, Any]] = []
    f_cert_lo = float(cert_freqs[0])
    f_cert_hi = float(cert_freqs[-1])

    for rule in spec.specs:
        f_lo, f_hi = rule.band_hz
        tol_lo = max(1e-9 * max(abs(f_lo), 1.0), 1e-6)
        tol_hi = max(1e-9 * max(abs(f_hi), 1.0), 1e-6)
        band_covered = bool(f_cert_lo <= f_lo + tol_lo and f_cert_hi >= f_hi - tol_hi)
        spec_res = by_id.get(rule.id)

        limit_parsed: float | None = None
        if rule.metric in ("s_db", "return_loss_db"):
            try:
                limit_parsed = float(parse_db(rule.limit))
            except ValueError:
                limit_parsed = None
        elif rule.metric == "s_mag":
            try:
                limit_parsed = float(parse_dimensionless(rule.limit))
            except ValueError:
                limit_parsed = None

        entry: dict[str, Any] = {
            "rule_id": rule.id,
            "metric": rule.metric,
            "band_hz": [float(f_lo), float(f_hi)],
            "op": rule.op.value,
            "limit": limit_parsed if limit_parsed is not None else rule.limit,
            "nominal_status": spec_res.status.value if spec_res is not None else None,
        }

        if higher_order_blocked:
            entry["status"] = CERT_UNESTIMATED
            entry["reason"] = "higher_order_mode_above_cutoff"
            rule_certs.append(entry)
            continue
        if unestimated_global or cert_bars is None:
            entry["status"] = CERT_UNESTIMATED
            if eb["unestimated_discretization"] or cert_bars is None:
                entry["reason"] = "unestimated_discretization"
            elif is_partial_eb:
                entry["reason"] = "partial_error_bar"
            elif zero_or_null_components:
                entry["reason"] = "missing_or_zero_error_bar_components"
            else:
                entry["reason"] = "all_zero_error_bars"
            rule_certs.append(entry)
            continue
        if eff_net is None:
            entry["status"] = CERT_UNESTIMATED
            entry["reason"] = renorm_error or "missing_nominal"
            rule_certs.append(entry)
            continue
        if not band_covered:
            entry["status"] = CERT_UNESTIMATED
            entry["reason"] = "error_bar_band_uncovered"
            rule_certs.append(entry)
            continue
        if rule.metric not in ("s_db", "return_loss_db", "s_mag"):
            entry["status"] = CERT_UNESTIMATED
            entry["reason"] = "metric_envelope_not_supported"
            rule_certs.append(entry)
            continue
        if rule.port_out is None or rule.port_in is None:
            entry["status"] = CERT_UNESTIMATED
            entry["reason"] = "missing_port_indices"
            rule_certs.append(entry)
            continue
        if (
            rule.port_out < 1
            or rule.port_in < 1
            or rule.port_out > eff_net.n_ports
            or rule.port_in > eff_net.n_ports
        ):
            entry["status"] = CERT_UNESTIMATED
            entry["reason"] = "port_out_of_range"
            rule_certs.append(entry)
            continue
        if m_arr is not None and not bool(m_arr[rule.port_out - 1, rule.port_in - 1]):
            entry["status"] = CERT_UNESTIMATED
            entry["reason"] = "unmeasured_port_pair"
            rule_certs.append(entry)
            continue

        mask = (eff_net.freq_hz >= f_lo) & (eff_net.freq_hz <= f_hi)
        if not bool(np.any(mask)):
            entry["status"] = CERT_UNESTIMATED
            entry["reason"] = "no_band_samples"
            rule_certs.append(entry)
            continue
        if spec_res is not None and spec_res.status == CheckStatus.OUT_OF_SCOPE:
            entry["status"] = CERT_UNESTIMATED
            ev_miss = (spec_res.details or {}).get("evidence_missing")
            entry["reason"] = str(ev_miss or "out_of_scope")
            rule_certs.append(entry)
            continue

        sub_f = eff_net.freq_hz[mask]
        s_mag = np.abs(eff_net.s[mask, rule.port_out - 1, rule.port_in - 1])
        if not bool(np.all(np.isfinite(s_mag))):
            entry["status"] = CERT_UNESTIMATED
            entry["reason"] = "non_finite_sparam"
            rule_certs.append(entry)
            continue

        d_bar = np.interp(sub_f, cert_freqs, cert_bars)
        if not bool(np.all(d_bar > 0.0)):
            entry["status"] = CERT_UNESTIMATED
            entry["reason"] = "zero_error_bar_in_band"
            rule_certs.append(entry)
            continue
        mag_lo = np.maximum(s_mag - d_bar, 1e-12)
        mag_hi = s_mag + d_bar

        if rule.metric == "s_db":
            val_lo = 20.0 * np.log10(mag_lo)
            val_hi = 20.0 * np.log10(mag_hi)
            units = "dB"
        elif rule.metric == "return_loss_db":
            val_lo = -20.0 * np.log10(mag_hi)
            val_hi = -20.0 * np.log10(mag_lo)
            units = "dB"
        else:
            val_lo = mag_lo
            val_hi = mag_hi
            units = "linear"

        if limit_parsed is None:
            entry["status"] = CERT_UNESTIMATED
            entry["reason"] = "unparseable_spec_limit"
            rule_certs.append(entry)
            continue
        limit = limit_parsed
        if rule.op in (ComparisonOp.LE, ComparisonOp.LT):
            worst_pass = _eval_op_all(val_hi, rule.op, limit)
            best_pass = _eval_op_all(val_lo, rule.op, limit)
        else:
            worst_pass = _eval_op_all(val_lo, rule.op, limit)
            best_pass = _eval_op_all(val_hi, rule.op, limit)
        worst_margin, best_margin = _worst_and_best_margin(val_lo, val_hi, rule.op, limit)

        if worst_pass:
            status = CERT_PASS
        elif not best_pass:
            status = CERT_FAIL
        else:
            status = CERT_AMBIGUOUS

        entry.update(
            {
                "status": status,
                "units": units,
                "max_error_bar_abs": round(float(np.max(d_bar)), 10),
                "worst_case_margin": round(worst_margin, 6),
                "best_case_margin": round(best_margin, 6),
                "envelope_min": round(float(np.min(val_lo)), 6),
                "envelope_max": round(float(np.max(val_hi)), 6),
            }
        )
        rule_certs.append(entry)

    statuses = [c["status"] for c in rule_certs]
    if any(s == CERT_FAIL for s in statuses):
        overall = CERT_FAIL
    elif any(s == CERT_UNESTIMATED for s in statuses):
        overall = CERT_UNESTIMATED
    elif any(s == CERT_AMBIGUOUS for s in statuses):
        overall = CERT_AMBIGUOUS
    elif not rule_certs and (
        nominal is None or eff_net is None or higher_order_blocked or unestimated_global
    ):
        overall = CERT_UNESTIMATED
    else:
        overall = CERT_PASS

    return {
        "schema_version": ERROR_BAR_SCHEMA_VERSION,
        "overall_status": overall,
        "signoff_eligible_under_error_bar": overall == CERT_PASS,
        "unestimated_discretization": eb["unestimated_discretization"],
        "partial_error_bar": eb["partial_error_bar"],
        "all_zero_error_bars": all_bars_zero,
        "zero_or_null_components": zero_or_null_components,
        "higher_order_mode_blocked": higher_order_blocked,
        "port_mode_diag": eb["port_mode_diag"],
        "febi_quadrature_diag": eb["febi_quadrature_diag"],
        "validity_domain": eb["validity_domain"],
        "numerically_converged": eb["numerically_converged"],
        "rules": rule_certs,
    }


def format_error_bar_markdown(cert_eval: Mapping[str, Any]) -> str:
    """Render a concise PR-friendly Markdown summary for zero-trust error-bar certification."""
    lines = [
        "### Zero-Trust Error-Bar Certification",
        f"- Overall: **`{cert_eval['overall_status']}`** "
        f"(schema `{cert_eval['schema_version']}`, "
        f"signoff_eligible_under_error_bar=`{cert_eval['signoff_eligible_under_error_bar']}`)",
    ]
    if cert_eval.get("higher_order_mode_blocked"):
        lines.append(
            "- Blocking flag: `higher_order_mode_above_cutoff=True` with `waveport_n_modes=1`."
        )
    rules = cert_eval.get("rules") or []
    if rules:
        lines.append("")
        lines.append("| Rule | Status | Nominal | Worst Margin | Best Margin | Reason |")
        lines.append("| :--- | :--- | :--- | ---: | ---: | :--- |")
        for r in rules:
            wm = f"{r['worst_case_margin']:.3f}" if r.get("worst_case_margin") is not None else "—"
            bm = f"{r['best_case_margin']:.3f}" if r.get("best_case_margin") is not None else "—"
            lines.append(
                f"| `{r['rule_id']}` | `{r['status']}` | `{r.get('nominal_status') or '—'}` | "
                f"{wm} | {bm} | {r.get('reason') or ''} |"
            )
    return "\n".join(lines)
