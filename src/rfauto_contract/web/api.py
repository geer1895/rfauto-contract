"""Declarative JSON API dispatcher for the local rfauto · Contract Web Workbench v2.0."""

from __future__ import annotations

import json
from pathlib import Path

from rfauto_contract.services.datasets import DatasetCatalogService
from rfauto_contract.web.routes.bounds_routes import handle_post_bounds_route
from rfauto_contract.web.routes.catalog_routes import (
    handle_get_catalog_route,
    handle_post_self_test,
)
from rfauto_contract.web.routes.common import json_resp
from rfauto_contract.web.routes.contract_routes import (
    handle_post_contract_route,
    handle_post_rfpack,
)
from rfauto_contract.web.routes.inspect_routes import handle_post_inspect_route
from rfauto_contract.web.routes.v5_routes import (
    handle_post_rfpack_v3_inspect,
    handle_post_v5_route,
)


def handle_api_request(
    method: str,
    path: str,
    query: str,
    body_bytes: bytes,
    datasets_dir: str | Path = Path("datasets/real_world"),
    content_type: str = "",
) -> tuple[int, str, bytes]:
    """Dispatch a single API request and return (http_status, content_type, body_bytes)."""
    verb = method.upper()
    ds_svc = DatasetCatalogService(datasets_dir)

    if verb == "GET":
        resp = handle_get_catalog_route(path, query, ds_svc)
        if resp is not None:
            return resp
        return json_resp(404, {"error": f"Unknown route: {verb} {path}"})

    if verb != "POST":
        return json_resp(404, {"error": f"Unknown route: {verb} {path}"})

    if path == "/api/rfpack":
        return handle_post_rfpack(body_bytes, content_type=content_type)
    if path == "/api/rfpack-v3-inspect":
        return handle_post_rfpack_v3_inspect(body_bytes, content_type=content_type)

    try:
        payload = json.loads(body_bytes.decode("utf-8")) if body_bytes else {}
        if not isinstance(payload, dict):
            return json_resp(400, {"error": "JSON body must be an object."})
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return json_resp(400, {"error": f"Invalid JSON body: {exc}"})

    resp = handle_post_self_test(path, payload)
    if resp is not None:
        return resp
    resp = handle_post_inspect_route(path, payload, ds_svc)
    if resp is not None:
        return resp
    resp = handle_post_bounds_route(path, payload, ds_svc)
    if resp is not None:
        return resp
    resp = handle_post_contract_route(path, payload, ds_svc)
    if resp is not None:
        return resp
    resp = handle_post_v5_route(path, payload)
    if resp is not None:
        return resp

    return json_resp(404, {"error": f"Unknown route: {verb} {path}"})
