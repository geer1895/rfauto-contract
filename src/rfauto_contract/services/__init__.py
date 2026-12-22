"""Application service layer (diagnosis, rule/dataset catalogs, cached verification)."""

from rfauto_contract.services.catalog import DatasetCatalogService, RuleCatalogService
from rfauto_contract.services.diagnosis import diagnose_file, diagnose_network
from rfauto_contract.services.feasibility import compute_feasibility_map, render_feasibility_html
from rfauto_contract.services.self_test import run_referee_self_test
from rfauto_contract.services.verification import VerificationService

__all__ = [
    "DatasetCatalogService",
    "RuleCatalogService",
    "VerificationService",
    "compute_feasibility_map",
    "diagnose_file",
    "diagnose_network",
    "render_feasibility_html",
    "run_referee_self_test",
]
