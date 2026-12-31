"""YAML contract verification & multi-corner PVT yield/Cpk batch routes."""

from __future__ import annotations

import base64
import dataclasses
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

from rfauto_contract.checks.corners import evaluate_corners
from rfauto_contract.core.enums import ComparisonOp
from rfauto_contract.core.units import parse_db
from rfauto_contract.engine.runner import ContractRunner
from rfauto_contract.io.contract_loader import ContractLoadError, load_contract_from_text
from rfauto_contract.io.rfpack import load_rfpack
from rfauto_contract.io.touchstone import TouchstoneLoadError, load_touchstone
from rfauto_contract.reporters.charts import _safe_float, extract_interactive_chart_data
from rfauto_contract.services.datasets import DatasetCatalogService
from rfauto_contract.web.routes.common import json_resp, load_net_from_payload

MAX_RFPACK_UPLOAD_BYTES = 16 * 1024 * 1024


def handle_post_rfpack(raw_bytes: bytes, content_type: str = "") -> tuple[int, str, bytes]:
    """Validate an uploaded ``.rfpack.zip`` (raw bytes or JSON ``rfpack_base64``)."""
    import json

    if len(raw_bytes) > MAX_RFPACK_UPLOAD_BYTES:
        return json_resp(413, {"error": f"RFPack exceeds {MAX_RFPACK_UPLOAD_BYTES} byte limit."})
    if not raw_bytes:
        return json_resp(400, {"error": "Empty request body; send .rfpack.zip bytes."})

    zip_bytes = raw_bytes
    ct = content_type.lower()
    if "application/json" in ct or raw_bytes[:1] == b"{":
        try:
            body = json.loads(raw_bytes.decode("utf-8"))
            if not isinstance(body, dict) or not isinstance(body.get("rfpack_base64"), str):
                return json_resp(
                    400, {"error": "JSON body must contain string field 'rfpack_base64'."}
                )
            zip_bytes = base64.b64decode(body["rfpack_base64"], validate=True)
        except Exception as exc:  # noqa: BLE001
            return json_resp(400, {"error": f"Invalid base64 RFPack payload: {exc}"})
        if len(zip_bytes) > MAX_RFPACK_UPLOAD_BYTES:
            return json_resp(
                413, {"error": f"Decoded RFPack exceeds {MAX_RFPACK_UPLOAD_BYTES} byte limit."}
            )

    with tempfile.NamedTemporaryFile(suffix=".rfpack.zip", delete=False) as tf:
        tf.write(zip_bytes)
        tmp_path = Path(tf.name)
    try:
        loaded = load_rfpack(tmp_path)
    except (zipfile.BadZipFile, OSError, KeyError, json.JSONDecodeError) as exc:
        return json_resp(400, {"error": f"Invalid RFPack archive: {exc}"})
    except ValueError as exc:
        return json_resp(422, {"error": str(exc)})
    finally:
        tmp_path.unlink(missing_ok=True)

    payloads = loaded["payloads"]
    summary: dict[str, Any] = {}
    if isinstance(payloads.get("contract_report"), dict):
        cr = payloads["contract_report"]
        summary["overall_status"] = cr.get("overall_status")
        summary["exit_code"] = cr.get("exit_code")
        summary["forensics_clean"] = cr.get("forensics_clean")
    if isinstance(payloads.get("accuracy_certificate"), dict):
        cert = payloads["accuracy_certificate"]
        summary["accuracy_certificate_schema"] = cert.get("schema_version")
    v2_keys = (
        "thermal_drift",
        "gradients",
        "corner_manifest",
        "contract_mask",
        "farfield",
        "budget_context",
        "calibration_profile",
        "causal_receipt",
        "mesh_quality",
        "geometry_spec",
        "solver_hints",
        "poynting_audit",
        "hb_receipt",
        "load_pull_receipt",
        "layout_ports",
    )
    summary["v2_present_keys"] = [k for k in v2_keys if k in payloads]

    return json_resp(
        200,
        {
            "valid": True,
            "manifest": loaded["manifest"],
            "touchstone_name": loaded["touchstone_name"],
            "touchstone_sha256": loaded["touchstone_sha256"],
            "sha256_verified": loaded["sha256_verified"],
            "payload_keys": sorted(payloads.keys()),
            "payloads": payloads,
            "summary": summary,
        },
    )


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
        if rep.exit_code == 3:
            err_msg = next(
                (r.message for r in rep.results if r.status.value == "ERROR"),
                "Invalid contract configuration or unknown bound key.",
            )
            return json_resp(
                422,
                {
                    "error": err_msg,
                    "exit_code": 3,
                    "report": rep.model_dump(mode="json"),
                },
            )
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
        raw_ds = payload.get("datasets")
        raw_up = payload.get("uploads")
        if raw_ds is not None and not isinstance(raw_ds, list):
            return json_resp(400, {"error": "'datasets' must be a list."})
        if raw_up is not None and not isinstance(raw_up, list):
            return json_resp(400, {"error": "'uploads' must be a list."})
        ds_names = [str(x) for x in (raw_ds or [])][:40]
        uploads = list(raw_up or [])[:40]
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
                    n_obj = dataclasses.replace(
                        n_obj,
                        name=Path(str(item.get("filename") or "corner.s2p")).name,
                    )
                    nets.append(n_obj)
            except (ValueError, TouchstoneLoadError) as exc:
                return json_resp(422, {"error": str(exc)})
        if not nets:
            return json_resp(400, {"error": "Provide at least one corner dataset or upload."})
        corner_res = evaluate_corners(loaded.spec, nets)
        details = corner_res.details or {}
        corner_entries = list(details.get("corners") or [])
        envelopes: list[dict[str, Any]] = []
        for c_idx, net in enumerate(nets):
            lbl = net.source_path.name if net.source_path is not None else (net.name or "corner")
            n_f = net.n_freqs
            idx = np.linspace(0, n_f - 1, min(n_f, 120), dtype=int)
            fg = [_safe_float(net.freq_hz[i] / 1e9, 4) for i in idx]
            s11_d = [
                _safe_float(20.0 * np.log10(max(abs(complex(net.s[i, 0, 0])), 1e-12)), 2)
                for i in idx
            ]
            s21_d = (
                [
                    _safe_float(20.0 * np.log10(max(abs(complex(net.s[i, 1, 0])), 1e-12)), 2)
                    for i in idx
                ]
                if net.n_ports >= 2
                else None
            )
            st = corner_entries[c_idx] if c_idx < len(corner_entries) else {}
            wm = st.get("worst_margin")
            envelopes.append(
                {
                    "corner": lbl,
                    "passed": bool(st.get("passed", True)),
                    "worst_margin": _safe_float(wm, 3) if wm is not None else None,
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
