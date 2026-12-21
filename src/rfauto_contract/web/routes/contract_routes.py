"""YAML contract verification & multi-corner PVT yield/Cpk batch routes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from rfauto_contract.checks.corners import evaluate_corners
from rfauto_contract.core.enums import ComparisonOp
from rfauto_contract.core.units import parse_db
from rfauto_contract.engine.runner import ContractRunner
from rfauto_contract.io.contract_loader import ContractLoadError, load_contract_from_text
from rfauto_contract.io.touchstone import TouchstoneLoadError, load_touchstone
from rfauto_contract.reporters.charts import extract_interactive_chart_data
from rfauto_contract.services.datasets import DatasetCatalogService
from rfauto_contract.web.routes.common import json_resp, load_net_from_payload


def handle_post_contract_route(
    path: str, payload: dict[str, Any], ds_svc: DatasetCatalogService
) -> tuple[int, str, bytes] | None:
    if path == "/api/verify":
        yml = payload.get("contract_yaml")
        if not isinstance(yml, str) or not yml.strip():
            return json_resp(400, {"error": "Missing required 'contract_yaml' string."})
        try:
            loaded = load_contract_from_text(yml, source_name="workbench.yaml")
        except ContractLoadError as exc:
            return json_resp(422, {"error": str(exc)})
        try:
            net = load_net_from_payload(payload, ds_svc)
        except ValueError as exc:
            return json_resp(400, {"error": str(exc)})
        except FileNotFoundError as exc:
            return json_resp(404, {"error": str(exc)})
        except TouchstoneLoadError as exc:
            return json_resp(422, {"error": str(exc)})
        rep = ContractRunner().run_in_memory(loaded.spec, nominal=net, bounds_only=(net is None))
        out: dict[str, Any] = {"report": rep.model_dump(mode="json")}
        if net is not None:
            out["charts"] = extract_interactive_chart_data(net, loaded.spec)
        return json_resp(200, out)

    if path == "/api/batch":
        yml = payload.get("contract_yaml")
        if not isinstance(yml, str) or not yml.strip():
            return json_resp(400, {"error": "Missing required 'contract_yaml' string."})
        try:
            loaded = load_contract_from_text(yml, source_name="batch.yaml")
        except ContractLoadError as exc:
            return json_resp(422, {"error": str(exc)})
        ds_names = [str(x) for x in (payload.get("datasets") or [])][:40]
        uploads = list(payload.get("uploads") or [])[:40]
        nets = []
        for nm in ds_names:
            try:
                nets.append(load_touchstone(ds_svc.resolve_dataset_file(nm)))
            except (ValueError, FileNotFoundError, TouchstoneLoadError) as exc:
                return json_resp(400, {"error": f"Corner {nm!r}: {exc}"})
        for item in uploads:
            if not isinstance(item, dict) or item.get("content") is None:
                continue
            try:
                n_obj = load_net_from_payload(item, ds_svc)
                if n_obj is not None:
                    n_obj.name = Path(str(item.get("filename") or "corner.s2p")).name
                    nets.append(n_obj)
            except (ValueError, TouchstoneLoadError) as exc:
                return json_resp(422, {"error": str(exc)})
        if not nets:
            return json_resp(400, {"error": "Provide at least one corner dataset or upload."})
        corner_res = evaluate_corners(loaded.spec, nets)
        details = corner_res.details or {}
        per_corner_status = {
            str(entry.get("corner")): entry for entry in (details.get("corners") or [])
        }
        envelopes: list[dict[str, Any]] = []
        for net in nets:
            lbl = net.source_path.name if net.source_path is not None else (net.name or "corner")
            n_f = net.n_freqs
            idx = np.linspace(0, n_f - 1, min(n_f, 120), dtype=int)
            fg = [round(float(net.freq_hz[i] / 1e9), 4) for i in idx]
            s11_d = [
                round(float(20.0 * np.log10(max(abs(complex(net.s[i, 0, 0])), 1e-12))), 2)
                for i in idx
            ]
            s21_d = (
                [
                    round(float(20.0 * np.log10(max(abs(complex(net.s[i, 1, 0])), 1e-12))), 2)
                    for i in idx
                ]
                if net.n_ports >= 2
                else None
            )
            st = per_corner_status.get(lbl, {})
            wm = st.get("worst_margin")
            envelopes.append(
                {
                    "corner": lbl,
                    "passed": bool(st.get("passed", True)),
                    "worst_margin": round(float(wm), 3) if wm is not None else None,
                    "freq_ghz": fg,
                    "s11_db": s11_d,
                    "s21_db": s21_d,
                }
            )
        masks: list[dict[str, Any]] = []
        for r in loaded.spec.specs:
            if r.metric == "s_db":
                try:
                    fl, fh = r.band_hz
                    masks.append(
                        {
                            "id": r.id,
                            "pair": f"S{r.port_out}{r.port_in}",
                            "f_lo": fl / 1e9,
                            "f_hi": fh / 1e9,
                            "op": r.op.value if isinstance(r.op, ComparisonOp) else str(r.op),
                            "limit_db": parse_db(r.limit),
                        }
                    )
                except ValueError:
                    continue
        passed_count = sum(1 for e in envelopes if e["passed"])
        margins = [e["worst_margin"] for e in envelopes if e["worst_margin"] is not None]
        worst_margin = min(margins) if margins else None
        worst_corner = (
            min(
                (e for e in envelopes if e["worst_margin"] is not None),
                key=lambda x: float(x["worst_margin"]),
            )["corner"]
            if margins
            else None
        )
        return json_resp(
            200,
            {
                "result": corner_res.model_dump(mode="json"),
                "yield_rate": details.get("yield_rate", corner_res.measured),
                "yield_lcb_95": details.get("yield_lcb_95"),
                "cpk": details.get("cpk"),
                "passed_count": passed_count,
                "total_count": len(nets),
                "worst_corner": worst_corner,
                "worst_margin": worst_margin,
                "masks": masks,
                "envelopes": envelopes,
            },
        )

    return None
