"""Thin catalog facade re-exporting RuleCatalogService, DatasetCatalogService, and Pareto."""

from __future__ import annotations

import inspect
from typing import Any

from rfauto_contract.bounds.registry import create_default_bound_registry
from rfauto_contract.checks.metrics import create_default_metric_registry
from rfauto_contract.checks.registry import create_default_check_registry
from rfauto_contract.io.registry import create_default_format_registry
from rfauto_contract.services.datasets import DatasetCatalogService
from rfauto_contract.services.pareto import PARETO_RULE_KEYS, compute_pareto_curve
from rfauto_contract.services.presets import BOUND_PRESETS, SYSTEM_KEYS

__all__ = [
    "BOUND_PRESETS",
    "PARETO_RULE_KEYS",
    "SYSTEM_KEYS",
    "DatasetCatalogService",
    "RuleCatalogService",
    "compute_pareto_curve",
]


class RuleCatalogService:
    """Introspectable catalog of all 40 RF-Bounds rules (30 core_rf + 10 rf_system) & 29 metrics."""

    def list_bounds(self, *, domain: str | None = None) -> list[dict[str, Any]]:
        reg = create_default_bound_registry()
        items: list[dict[str, Any]] = []
        for rid in reg.list_rule_ids():
            rule = reg.get(rid)
            if rule is None:
                continue
            short_key = rid.removeprefix("bounds.")
            dom = "rf_system" if short_key in SYSTEM_KEYS else "core_rf"
            if domain and dom != domain:
                continue
            aliases = sorted(k for k, v in reg._aliases.items() if v == rid and k != short_key)
            p_dev, p_cfg = BOUND_PRESETS.get(
                short_key,
                ({"passive": True, "reciprocal": True, "num_ports": 2}, {}),
            )
            items.append(
                {
                    "rule_id": rid,
                    "short_key": short_key,
                    "domain": dom,
                    "aliases": aliases,
                    "summary": (inspect.getdoc(type(rule)) or "").splitlines()[0]
                    if inspect.getdoc(type(rule))
                    else "",
                    "provenance": getattr(rule, "provenance", ""),
                    "has_pareto": short_key in PARETO_RULE_KEYS,
                    "preset_device": p_dev,
                    "preset_config": p_cfg,
                }
            )
        return items

    def list_metrics(self) -> list[dict[str, str]]:
        reg = create_default_metric_registry()
        return [
            {
                "name": m.name,
                "category": m.category,
                "units": m.units,
                "description": m.description,
            }
            for m in reg.list_metrics()
        ]

    def list_checks(self) -> list[dict[str, str]]:
        reg = create_default_check_registry()
        return reg.list_catalog()

    def list_formats(self) -> list[dict[str, Any]]:
        reg = create_default_format_registry()
        return reg.list_formats()

    def list_plugins(self) -> dict[str, Any]:
        """Return inventory of all 4 entry-point-backed plugin registries."""
        breg = create_default_bound_registry()
        mreg = create_default_metric_registry()
        creg = create_default_check_registry()
        freg = create_default_format_registry()

        def _fmt_eps(eps: list[Any]) -> list[dict[str, Any]]:
            return [
                {
                    "group": p.group,
                    "name": p.name,
                    "value": p.value,
                    "status": p.status,
                    "registered_ids": list(p.registered_ids),
                    "error": p.error,
                }
                for p in eps
            ]

        return {
            "bounds": {
                "entry_point_group": "rfauto_contract.bounds",
                "count": len(breg.list_rule_ids()),
                "rule_ids": breg.list_rule_ids(),
                "loaded_count": len(breg.loaded_rule_ids()),
                "entry_points": _fmt_eps(breg.discovered_plugins()),
            },
            "metrics": {
                "entry_point_group": "rfauto_contract.metrics",
                "count": len(mreg.list_metrics()),
                "metric_names": [m.name for m in mreg.list_metrics()],
                "entry_points": _fmt_eps(mreg.discovered_plugins()),
            },
            "checks": {
                "entry_point_group": "rfauto_contract.checks",
                "count": len(creg.list_check_ids()),
                "pipeline_ids": creg.list_check_ids(kind="pipeline"),
                "standalone_ids": creg.list_check_ids(kind="standalone"),
                "checks": creg.list_catalog(),
                "entry_points": _fmt_eps(creg.discovered_plugins()),
            },
            "formats": {
                "entry_point_group": "rfauto_contract.formats",
                "count": len(freg.list_format_ids()),
                "format_ids": freg.list_format_ids(),
                "formats": freg.list_formats(),
                "entry_points": _fmt_eps(freg.discovered_plugins()),
            },
        }

    def summary(self) -> dict[str, Any]:
        from rfauto_contract import __version__

        bounds = self.list_bounds()
        metrics = self.list_metrics()
        core_cnt = sum(1 for b in bounds if b["domain"] == "core_rf")
        sys_cnt = sum(1 for b in bounds if b["domain"] == "rf_system")
        return {
            "version": __version__,
            "bounds_count": len(bounds),
            "core_rf_count": core_cnt,
            "rf_system_count": sys_cnt,
            "pareto_count": sum(1 for b in bounds if b["has_pareto"]),
            "metrics_count": len(metrics),
            "bounds": bounds,
            "metrics": metrics,
        }
