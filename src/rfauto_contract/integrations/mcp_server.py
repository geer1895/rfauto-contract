"""Optional read-only MCP server exposing 5 atomic tools + 2 catalog resources.

The tool & resource functions require zero MCP SDK dependency and can be imported directly.
Installing ``pip install -e ".[mcp]"`` enables ``create_mcp_server()`` and
``run_stdio_server()`` via lazy imports.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from rfauto_contract.core.enums import CheckStatus
from rfauto_contract.engine.runner import ContractRunner, diff_networks
from rfauto_contract.io.contract_loader import (
    ContractLoadError,
    load_contract,
    load_contract_from_text,
)
from rfauto_contract.io.touchstone import TouchstoneLoadError, load_touchstone
from rfauto_contract.services.budget import (
    LinkBudgetLoadError,
    evaluate_link_budget,
    load_budget_from_text,
)
from rfauto_contract.services.catalog import RuleCatalogService
from rfauto_contract.services.diagnosis import diagnose_network


def rf_check_bounds(contract_yaml: str) -> dict[str, Any]:
    """Evaluate pre-flight RF-Bounds rules from a raw YAML contract string."""
    try:
        loaded = load_contract_from_text(contract_yaml, source_name="mcp_inline.yaml")
    except ContractLoadError as exc:
        return {"error": str(exc), "exit_code": 3, "is_error": True}

    report = ContractRunner().run_loaded(loaded, bounds_only=True)
    out = report.model_dump(mode="json")
    out["is_error"] = report.exit_code != 0
    return out


def rf_check_contract(
    contract_path: str,
    artifact_overrides: Mapping[str, str | Path | list[str | Path]] | None = None,
) -> dict[str, Any]:
    """Run full contract verification on a YAML file with optional artifact overrides."""
    try:
        report = ContractRunner().run_file(
            contract_path,
            bounds_only=False,
            artifact_overrides=artifact_overrides,
        )
    except ContractLoadError as exc:
        return {"error": str(exc), "exit_code": 3, "is_error": True}
    out = report.model_dump(mode="json")
    out["is_error"] = report.exit_code != 0
    return out


def rf_audit_sparam(
    touchstone_path: str,
    *,
    passive: bool = True,
    reciprocal: bool = True,
    artifact_origin: str = "em_simulation",
) -> dict[str, Any]:
    """Audit a Touchstone (.sNp / .ts) file with forensics, TDR, and root-cause synthesis."""
    try:
        net = load_touchstone(touchstone_path)
    except TouchstoneLoadError as exc:
        return {"error": str(exc), "exit_code": 3, "is_error": True}

    report = diagnose_network(net, origin=artifact_origin)
    filtered = [
        r
        for r in report.results
        if (passive or r.rule_id != "checks.forensics.passivity")
        and (reciprocal or r.rule_id != "checks.forensics.reciprocity")
    ]
    forensics_clean = all(r.status != CheckStatus.FAIL for r in filtered)
    return {
        "source_path": str(net.source_path) if net.source_path else touchstone_path,
        "n_ports": net.n_ports,
        "n_freqs": net.n_freqs,
        "artifact_origin": artifact_origin,
        "forensics_clean": forensics_clean,
        "is_error": not forensics_clean,
        "root_causes": report.metadata.get("root_causes", []),
        "results": [r.model_dump(mode="json") for r in filtered],
    }


def rf_diff_sparams(
    base_path: str,
    candidate_path: str,
    contract_path: str | None = None,
    *,
    arbitrate: bool = False,
) -> dict[str, Any]:
    """Compute semantic diff or decoupled dual-solver arbitration between two .sNp files."""
    try:
        base_net = load_touchstone(base_path)
        cand_net = load_touchstone(candidate_path)
        spec = load_contract(contract_path).spec if contract_path is not None else None
    except (ContractLoadError, TouchstoneLoadError) as exc:
        return {"error": str(exc), "exit_code": 3, "is_error": True}
    if arbitrate:
        from rfauto_contract.checks.arbitration import arbitrate_solvers

        arb = arbitrate_solvers(base_net, cand_net)
        data = arb.model_dump(mode="json")
        data["is_error"] = arb.status == CheckStatus.FAIL
        return data
    out = diff_networks(base_net, cand_net, spec)
    out["is_error"] = bool(out.get("any_regression", False))
    return out


def rf_calc_link_budget(budget_yaml: str) -> dict[str, Any]:
    """Evaluate a cascaded RF link budget YAML (Gain/NF/IIP3/SFDR/MDS/EVM/ADC)."""
    try:
        spec = load_budget_from_text(budget_yaml, source_name="mcp_inline_budget.yaml")
    except LinkBudgetLoadError as exc:
        return {"error": str(exc), "exit_code": 3, "is_error": True}

    res = evaluate_link_budget(spec)
    out = res.model_dump(mode="json")
    out["is_error"] = res.exit_code != 0
    return out


def rf_resource_bounds_catalog() -> str:
    """Return JSON catalog of all 40 RF-Bounds rules (30 core_rf + 10 rf_system) and presets."""
    summary = RuleCatalogService().summary()
    return json.dumps(
        {
            "version": summary["version"],
            "bounds_count": summary["bounds_count"],
            "core_rf_count": summary["core_rf_count"],
            "rf_system_count": summary["rf_system_count"],
            "bounds": summary["bounds"],
        },
        indent=2,
    )


def rf_resource_metrics_catalog() -> str:
    """Return JSON catalog of all 26 declarative metrics."""
    summary = RuleCatalogService().summary()
    return json.dumps(
        {
            "version": summary["version"],
            "metrics_count": summary["metrics_count"],
            "metrics": summary["metrics"],
        },
        indent=2,
    )


def create_mcp_server() -> Any:
    """Instantiate a FastMCP server exposing 5 atomic tools + 2 read-only catalog resources."""
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError as exc:
        raise ImportError(
            "Optional MCP dependency is not installed. "
            'Install it with: pip install -e ".[mcp]" '
            "(or from GitHub Release / "
            "git+https://github.com/geer1895/rfauto-contract.git@v0.7.0#egg=rfauto-contract[mcp])"
        ) from exc

    server = FastMCP("rfauto-contract")
    server.tool()(rf_check_bounds)
    server.tool()(rf_check_contract)
    server.tool()(rf_audit_sparam)
    server.tool()(rf_diff_sparams)
    server.tool()(rf_calc_link_budget)
    server.resource("rfauto-contract://catalog/bounds")(rf_resource_bounds_catalog)
    server.resource("rfauto-contract://catalog/metrics")(rf_resource_metrics_catalog)
    return server


def run_stdio_server() -> None:
    """Run the rfauto-contract MCP server over stdio transport."""
    server = create_mcp_server()
    server.run(transport="stdio")
