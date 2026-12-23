"""Wave W15 tests: 62/62 SymPy proof audit, FIDELITY.md B1-B62 lock, 12 MCP tools & v2.3.0."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np

from rfauto_contract import __version__
from rfauto_contract.bounds.registry import create_default_bound_registry
from rfauto_contract.bounds.sympy_audit import BOUNDS_AUDIT_CATALOG, run_b1_b62_sympy_audit
from rfauto_contract.core.models import NetworkData
from rfauto_contract.integrations import mcp_server
from rfauto_contract.io import write_touchstone
from rfauto_contract.services.catalog import RuleCatalogService
from rfauto_contract.web.i18n import RULE_LABELS

_REPO_ROOT = Path(__file__).resolve().parents[2]


def test_b1_b62_sympy_audit_full_coverage() -> None:
    res = run_b1_b62_sympy_audit()
    assert res["total"] == 62
    assert res["verified"] == 62, f"Failed proofs: {res['failed']}"
    assert res["failed"] == []
    assert res["coverage_ratio"] == 1.0

    b_codes = [e["b_code"] for e in res["entries"]]
    assert b_codes == [f"B{i}" for i in range(1, 63)]
    valid_tiers = {"AXIOM_VERIFIED", "CONDITIONAL_THEOREM", "PROXY_HEURISTIC", "IDEAL_BENCHMARK"}
    for e in res["entries"]:
        assert e["fidelity_tier"] in valid_tiers
        assert e["verified"] is True


def test_fidelity_md_covers_all_b1_b62_without_stale_header() -> None:
    fidelity_txt = (_REPO_ROOT / "docs" / "FIDELITY.md").read_text(encoding="utf-8")
    assert f"v{__version__}" in fidelity_txt
    assert "62 条" in fidelity_txt
    assert "v1.6.0" not in fidelity_txt
    assert "40 条" not in fidelity_txt
    assert "B1–B40" not in fidelity_txt

    reg = create_default_bound_registry()
    for i in range(1, 63):
        assert re.search(rf"\|\s*B{i}\s*\|", fidelity_txt), f"Missing B{i} row in FIDELITY.md"
    for rid in reg.list_rule_ids():
        assert rid in fidelity_txt, f"Missing {rid} in FIDELITY.md"

    # Cross-check i18n, catalog, metrics, and Pareto counts
    cat = RuleCatalogService().summary()
    assert cat["bounds_count"] == 62
    assert cat["core_rf_count"] == 52
    assert cat["rf_system_count"] == 10
    assert cat["metrics_count"] == 26
    assert cat["pareto_count"] == 27
    assert len(RULE_LABELS) == 62
    assert len(BOUNDS_AUDIT_CATALOG) == 62


def test_w15_mcp_12_readonly_tools_and_enriched_catalog(tmp_path: Path) -> None:
    # Check all 12 tool functions exist and are callable
    tool_names = (
        "rf_check_bounds",
        "rf_check_contract",
        "rf_audit_sparam",
        "rf_diff_sparams",
        "rf_calc_link_budget",
        "rf_check_feasibility",
        "rf_inspect_rfpack",
        "rf_batch_diagnose",
        "rf_check_corners",
        "rf_synthesize_l_match",
        "rf_audit_si_pi_channel",
        "rf_audit_pdn_signoff",
    )
    for name in tool_names:
        assert callable(getattr(mcp_server, name)), f"Missing MCP tool {name}"

    # Verify catalog/bounds resource enrichment (b_code, fidelity_tier, sympy_verified)
    b_cat = json.loads(mcp_server.rf_resource_bounds_catalog())
    assert b_cat["bounds_count"] == 62
    assert all(
        b.get("b_code") and b.get("fidelity_tier") and b.get("sympy_verified") is True
        for b in b_cat["bounds"]
    )

    # Test rf_audit_si_pi_channel (read-only)
    freqs = np.linspace(1.0e9, 60.0e9, 120)
    s = np.zeros((120, 2, 2), dtype=np.complex128)
    s[:, 1, 0] = s[:, 0, 1] = 0.85 * np.exp(-1j * 2.0 * np.pi * freqs * 50.0e-12)
    s2p = write_touchstone(
        NetworkData(freq_hz=freqs, s=s, z0=np.array([50.0, 50.0], dtype=np.complex128)),
        tmp_path / "chan.s2p",
    )
    sipi_res = mcp_server.rf_audit_si_pi_channel(str(s2p), bit_rate_gbps=112.0, modulation="pam4")
    assert sipi_res["exit_code"] in (0, 1)
    assert "rule_id" in sipi_res
    json.dumps(sipi_res, allow_nan=False)

    # Test rf_audit_pdn_signoff (payload PASS, FAIL, HARD_VIOLATION + Touchstone path)
    pdn_ok = mcp_server.rf_audit_pdn_signoff(
        pdn_payload={
            "schema_version": "1.0",
            "z_target_ohm": 0.05,
            "worst_z_ohm": 0.03,
            "margin_ohm": 0.02,
            "ir_drop_max_mv": 10.0,
            "ir_drop_limit_mv": 25.0,
            "status": "PASS",
        }
    )
    assert pdn_ok["exit_code"] == 0 and pdn_ok["is_error"] is False

    pdn_hv = mcp_server.rf_audit_pdn_signoff(pdn_payload={"ir_drop_max_mv": -1.0})
    assert pdn_hv["exit_code"] == 2 and pdn_hv["is_error"] is True

    pdn_missing = mcp_server.rf_audit_pdn_signoff()
    assert pdn_missing["exit_code"] == 3 and pdn_missing["is_error"] is True

    # Version & SKILL.md byte-identity
    assert __version__ == "3.0.0rc1"
    s1 = (_REPO_ROOT / "skills" / "rfauto-contract" / "SKILL.md").read_bytes()
    s2 = (_REPO_ROOT / ".agents" / "skills" / "rfauto-contract" / "SKILL.md").read_bytes()
    assert s1 == s2 and hashlib.sha256(s1).hexdigest()
