"""Catalog, datasets (paginated multi-facet), showcase, health, i18n & self-test routes."""

from __future__ import annotations

from typing import Any
from urllib.parse import parse_qs

from rfauto_contract import __version__
from rfauto_contract.services.catalog import RuleCatalogService
from rfauto_contract.services.datasets import DatasetCatalogService
from rfauto_contract.services.self_test import run_referee_self_test
from rfauto_contract.web.i18n import i18n_bundle_json
from rfauto_contract.web.routes.common import build_showcase_payload, json_resp


def handle_get_catalog_route(
    path: str, query: str, ds_svc: DatasetCatalogService
) -> tuple[int, str, bytes] | None:
    if path == "/api/health":
        return json_resp(200, {"status": "ok", "version": __version__})
    if path == "/api/catalog":
        return json_resp(200, RuleCatalogService().summary())
    if path == "/api/i18n":
        return 200, "application/json; charset=utf-8", i18n_bundle_json().encode("utf-8")
    if path == "/api/showcase":
        return json_resp(200, build_showcase_payload(ds_svc))
    if path == "/api/datasets":
        qs = parse_qs(query)
        category = qs.get("category", [None])[0]
        raw_ports = qs.get("n_ports", [None])[0]
        n_ports = int(raw_ports) if raw_ports and raw_ports.isdigit() else None
        q = qs.get("q", [None])[0]
        source_origin = qs.get("source_origin", [None])[0]
        band = qs.get("band", [None])[0]
        corner_family = qs.get("corner_family", [None])[0]
        raw_noise = qs.get("has_noise", [None])[0]
        has_noise = True if raw_noise in ("1", "true", "yes") else None
        raw_page = qs.get("page", [None])[0]
        page = int(raw_page) if raw_page and raw_page.isdigit() else None
        raw_ps = qs.get("page_size", [None])[0]
        page_size = int(raw_ps) if raw_ps and raw_ps.isdigit() else 50
        raw_lim = qs.get("limit", [None])[0]
        limit = int(raw_lim) if raw_lim and raw_lim.isdigit() else 300
        return json_resp(
            200,
            ds_svc.list_datasets(
                category=category,
                n_ports=n_ports,
                query=q,
                source_origin=source_origin,
                band=band,
                has_noise=has_noise,
                corner_family=corner_family,
                page=page,
                page_size=page_size,
                limit=limit,
            ),
        )
    return None


def handle_post_self_test(path: str, payload: dict[str, Any]) -> tuple[int, str, bytes] | None:
    _ = payload
    if path == "/api/self-test":
        return json_resp(200, run_referee_self_test())
    return None
