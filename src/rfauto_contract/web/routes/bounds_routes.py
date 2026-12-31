"""RF-Bounds evaluation, Pareto curves & interactive multi-stage cascade waterfall routes."""

from __future__ import annotations

import math
from typing import Any

from rfauto_contract.core.models import ContractSpec
from rfauto_contract.engine.runner import ContractRunner
from rfauto_contract.reporters.budget_report import render_budget_markdown
from rfauto_contract.services.budget import (
    DEMO_5P8GHZ_RX_BUDGET,
    LinkBudgetLoadError,
    LinkBudgetSpec,
    evaluate_link_budget,
    load_budget_from_text,
)
from rfauto_contract.services.datasets import DatasetCatalogService
from rfauto_contract.services.feasibility import compute_feasibility_map
from rfauto_contract.services.pareto import compute_pareto_curve
from rfauto_contract.web.routes.common import json_resp


def _compute_cascade_waterfall(stages: list[dict[str, Any]], temp_k: float) -> dict[str, Any]:
    """Delegate stage-by-stage Gain / Friis NF / IIP3 cascade to services.budget."""
    normalized: list[dict[str, Any]] = []
    for idx, raw in enumerate(stages):
        if not isinstance(raw, dict):
            raise ValueError(f"Stage {idx + 1} must be a JSON object, got {type(raw).__name__}.")
        g_db = float(raw.get("gain_db", 0.0))
        nf_db = float(raw.get("nf_db", 0.0))
        iip3_dbm = float(raw.get("iip3_dbm", 30.0))
        for fld, val in (("gain_db", g_db), ("nf_db", nf_db), ("iip3_dbm", iip3_dbm)):
            if not math.isfinite(val) or val < -200.0 or val > 200.0:
                raise ValueError(f"Stage {idx + 1} {fld} must be finite within [-200, 200] dB.")
        normalized.append(
            {
                "name": str(raw.get("name") or f"Stage {idx + 1}"),
                "kind": str(raw.get("kind") or "lna"),
                "gain_db": g_db,
                "nf_db": nf_db,
                "iip3_dbm": iip3_dbm,
                "temp_k": temp_k,
            }
        )
    spec = LinkBudgetSpec.model_validate(
        {
            "schema_version": "0.1",
            "name": "Interactive Cascade",
            "temp_k": temp_k,
            "stages": normalized,
        }
    )
    res = evaluate_link_budget(spec)
    rows = [
        {
            "index": r.index,
            "name": r.name,
            "gain_db": round(r.gain_db, 2) if r.gain_db is not None else 0.0,
            "nf_db": round(r.nf_db, 2) if r.nf_db is not None else 0.0,
            "iip3_dbm": round(r.iip3_dbm, 2) if r.iip3_dbm is not None else 0.0,
            "cum_gain_db": round(r.cum_gain_db, 2) if r.cum_gain_db is not None else 0.0,
            "cum_nf_db": round(r.cum_nf_db, 2) if r.cum_nf_db is not None else 0.0,
            "cum_iip3_dbm": round(r.cum_iip3_dbm, 2) if r.cum_iip3_dbm is not None else 0.0,
        }
        for r in res.stages
    ]
    return {
        "temp_k": temp_k,
        "total_gain_db": round(res.total_gain_db, 2) if res.total_gain_db is not None else 0.0,
        "total_nf_db": round(res.total_nf_db, 2) if res.total_nf_db is not None else 0.0,
        "total_iip3_dbm": round(res.total_iip3_dbm, 2) if res.total_iip3_dbm is not None else 0.0,
        "stages": rows,
    }


def handle_post_bounds_route(
    path: str, payload: dict[str, Any], ds_svc: DatasetCatalogService
) -> tuple[int, str, bytes] | None:
    if path == "/api/pareto":
        rule_key = str(payload.get("rule_key") or "").strip()
        config = payload.get("config") or {}
        if not rule_key:
            return json_resp(400, {"error": "Missing required 'rule_key'."})
        try:
            curve = compute_pareto_curve(rule_key, config if isinstance(config, dict) else {})
        except (ValueError, TypeError, ZeroDivisionError, OverflowError) as exc:
            return json_resp(200, {"rule_key": rule_key, "curve": None, "warning": str(exc)})
        return json_resp(200, {"rule_key": rule_key, "curve": curve})

    if path == "/api/cascade":
        raw_stages = payload.get("stages")
        if not isinstance(raw_stages, list) or not raw_stages:
            return json_resp(400, {"error": "Provide non-empty 'stages' list."})
        try:
            temp_k = float(payload.get("temp_k", 290.0))
            if not math.isfinite(temp_k) or temp_k <= 0.0:
                raise ValueError("temp_k must be positive and finite.")
            out = _compute_cascade_waterfall(raw_stages[:16], temp_k)
        except (TypeError, ValueError, OverflowError) as exc:
            return json_resp(422, {"error": str(exc)})
        return json_resp(200, out)

    if path == "/api/budget":
        try:
            raw_yaml = payload.get("budget_yaml")
            if raw_yaml is None:
                raw_yaml = payload.get("yaml")
            if isinstance(raw_yaml, str) and raw_yaml.strip():
                budget_spec = load_budget_from_text(raw_yaml, source_name="web_budget.yaml")
            elif payload.get("demo") is True or not payload.get("stages"):
                budget_spec = LinkBudgetSpec.model_validate(DEMO_5P8GHZ_RX_BUDGET)
            else:
                spec_doc = dict(payload)
                spec_doc.setdefault("schema_version", "0.1")
                spec_doc.setdefault("name", "Web Cascaded Link Budget")
                budget_spec = LinkBudgetSpec.model_validate(spec_doc)
        except (LinkBudgetLoadError, ValueError, TypeError) as exc:
            return json_resp(422, {"error": str(exc), "exit_code": 3})
        res = evaluate_link_budget(budget_spec)
        return json_resp(
            200,
            {
                "budget": res.model_dump(mode="json"),
                "markdown": render_budget_markdown(res),
                "demo_preset": DEMO_5P8GHZ_RX_BUDGET,
            },
        )

    if path == "/api/feasibility":
        try:
            f_ghz = float(payload.get("f_ghz", 3.5))
            bw_frac = float(payload.get("bw_frac", 0.06))
            raw_er = payload.get("er")
            er = float(raw_er) if raw_er not in (None, "") else None
            raw_lb = payload.get("loss_budget_db")
            loss_budget_db = float(raw_lb) if raw_lb not in (None, "") else None
            prior_points = payload.get("prior_points")
            if not isinstance(prior_points, list):
                prior_points = None
            spec_targets = payload.get("spec_targets")
            if not isinstance(spec_targets, (dict, list)):
                spec_targets = None
            if payload.get("demo") is True and prior_points is None and spec_targets is None:
                prior_points = [
                    {
                        "label": "n77_ref",
                        "f_ghz": 3.5,
                        "bw_frac": 0.06,
                        "il_db": 1.6,
                        "rl_db": 14.0,
                        "ka": 0.95,
                        "physics_verified": True,
                    },
                    {
                        "label": "compact_bpf",
                        "f_ghz": 3.5,
                        "bw_frac": 0.08,
                        "il_db": 1.35,
                        "rl_db": 12.5,
                        "ka": 1.15,
                        "physics_verified": True,
                    },
                ]
            fmap = compute_feasibility_map(
                f_ghz=f_ghz,
                bw_frac=bw_frac,
                er=er,
                loss_budget_db=loss_budget_db,
                prior_points=prior_points,
                spec_targets=spec_targets,
            )
        except (TypeError, ValueError) as exc:
            return json_resp(422, {"error": str(exc), "exit_code": 3})
        return json_resp(200, fmap)

    if path == "/api/bounds":
        rule_key = str(payload.get("rule_key") or "").strip()
        if not rule_key:
            return json_resp(400, {"error": "Missing required 'rule_key'."})
        device = payload.get("device") or {"passive": True, "reciprocal": True, "num_ports": 2}
        config = payload.get("config") or {}
        try:
            spec = ContractSpec.model_validate(
                {
                    "schema_version": "0.1",
                    "name": f"Web Bound: {rule_key}",
                    "device": device,
                    "bounds": {rule_key: config},
                }
            )
        except Exception as exc:  # noqa: BLE001
            return json_resp(422, {"error": str(exc)})
        rep = ContractRunner().run_in_memory(spec, base_dir=ds_svc.datasets_dir, bounds_only=True)
        if rep.exit_code == 3:
            err_msg = next(
                (r.message for r in rep.results if r.status.value == "ERROR"),
                f"Invalid bound rule key or configuration: {rule_key!r}.",
            )
            return json_resp(
                422,
                {
                    "error": err_msg,
                    "exit_code": 3,
                    "report": rep.model_dump(mode="json"),
                },
            )
        return json_resp(200, {"report": rep.model_dump(mode="json")})

    return None
