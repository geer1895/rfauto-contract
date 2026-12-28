"""Application service layer (diagnosis, rule/dataset catalogs, cached verification)."""

from rfauto_contract.reporters.budget_report import (
    render_budget_html,
    render_budget_markdown,
)
from rfauto_contract.reporters.feasibility_report import render_feasibility_html
from rfauto_contract.services.budget import (
    DEMO_5P8GHZ_RX_BUDGET,
    ChainTargets,
    LinkBudgetLoadError,
    LinkBudgetResult,
    LinkBudgetSpec,
    StageSpec,
    emit_stage_contracts,
    evaluate_broadband_for_spec,
    evaluate_broadband_mismatch_budget,
    evaluate_link_budget,
    load_budget_file,
    load_budget_from_text,
)
from rfauto_contract.services.catalog import DatasetCatalogService, RuleCatalogService
from rfauto_contract.services.diagnosis import diagnose_file, diagnose_network
from rfauto_contract.services.feasibility import compute_feasibility_map
from rfauto_contract.services.self_test import run_referee_self_test

__all__ = [
    "DEMO_5P8GHZ_RX_BUDGET",
    "ChainTargets",
    "DatasetCatalogService",
    "LinkBudgetLoadError",
    "LinkBudgetResult",
    "LinkBudgetSpec",
    "RuleCatalogService",
    "StageSpec",
    "compute_feasibility_map",
    "diagnose_file",
    "diagnose_network",
    "emit_stage_contracts",
    "evaluate_broadband_for_spec",
    "evaluate_broadband_mismatch_budget",
    "evaluate_link_budget",
    "load_budget_file",
    "load_budget_from_text",
    "render_budget_html",
    "render_budget_markdown",
    "render_feasibility_html",
    "run_referee_self_test",
]
