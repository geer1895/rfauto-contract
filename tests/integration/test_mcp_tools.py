"""Integration tests for the 5 atomic MCP tool functions and lazy SDK import."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from rfauto_contract.core.models import NetworkData
from rfauto_contract.integrations.mcp_server import (
    create_mcp_server,
    rf_audit_sparam,
    rf_calc_link_budget,
    rf_check_bounds,
    rf_check_contract,
    rf_diff_sparams,
)
from rfauto_contract.io import write_touchstone


def test_mcp_atomic_tools_end_to_end(tmp_path: Path) -> None:
    yaml_text = """
schema_version: "0.1"
name: "MCP Inline 3-port"
device:
  passive: true
  reciprocal: true
  num_ports: 3
bounds:
  lossless_reciprocal_3port:
    lossless_ideal: true
    all_ports_matched: true
"""
    bounds_out = rf_check_bounds(yaml_text)
    assert bounds_out["exit_code"] == 2
    assert bounds_out["has_hard_violation"] is True

    bad_yaml_out = rf_check_bounds("name: [broken")
    assert bad_yaml_out["exit_code"] == 3

    freqs = np.linspace(2e9, 4e9, 41)
    s_jw = 1j * 2.0 * np.pi * freqs
    w0 = 2.0 * np.pi * 3.0e9
    h = 0.8 / (1.0 + s_jw / w0)
    s1 = np.zeros((41, 2, 2), dtype=np.complex128)
    s1[:, 1, 0] = h
    s1[:, 0, 1] = h
    s2 = s1 * 0.9
    p1 = write_touchstone(
        NetworkData(freq_hz=freqs, s=s1, z0=np.array([50.0, 50.0], dtype=np.complex128)),
        tmp_path / "base.s2p",
    )
    p2 = write_touchstone(
        NetworkData(freq_hz=freqs, s=s2, z0=np.array([50.0, 50.0], dtype=np.complex128)),
        tmp_path / "cand.s2p",
    )

    audit = rf_audit_sparam(str(p1), passive=True, reciprocal=True)
    assert audit["forensics_clean"] is True
    assert audit["n_ports"] == 2
    assert isinstance(audit.get("root_causes"), list)
    assert any(r["rule_id"] == "checks.tdr" for r in audit["results"])

    from rfauto_contract.integrations.mcp_server import (
        rf_resource_bounds_catalog,
        rf_resource_metrics_catalog,
    )

    b_cat = json.loads(rf_resource_bounds_catalog())
    m_cat = json.loads(rf_resource_metrics_catalog())
    assert b_cat["bounds_count"] == 40 and b_cat["core_rf_count"] == 30
    assert m_cat["metrics_count"] == 29

    diff_out = rf_diff_sparams(str(p1), str(p2))
    assert diff_out["overlap_max_mag_diff_db"] > 0.5

    contract_path = tmp_path / "rf-contract.yaml"
    contract_path.write_text(
        """
schema_version: "0.1"
name: "MCP Disk Contract"
device:
  passive: true
  reciprocal: true
  num_ports: 2
artifacts:
  nominal: "./missing.s2p"
specs:
  - id: il
    metric: s_db
    port_out: 2
    port_in: 1
    band: ["2.5 GHz", "3.5 GHz"]
    op: ">="
    limit: "-6 dB"
forensics:
  check_causality: false
""",
        encoding="utf-8",
    )
    checked = rf_check_contract(str(contract_path), artifact_overrides={"nominal": str(p1)})
    assert checked["exit_code"] == 0
    assert checked["rlvr_reward"]["forensics_score"] == 1.0

    # Tool #5: rf_calc_link_budget
    budget_yaml = """
schema_version: "0.1"
name: "MCP RX Budget"
bandwidth: "10 MHz"
stages:
  - name: "BPF"
    kind: "filter"
    loss_db: 1.5
  - name: "LNA"
    kind: "lna"
    gain_db: 18.0
    nf_db: 1.2
    iip3_dbm: 4.0
targets:
  max_nf_db: 4.0
  min_gain_db: 15.0
"""
    b_ok = rf_calc_link_budget(budget_yaml)
    assert b_ok["exit_code"] == 0
    assert b_ok["is_error"] is False
    assert b_ok["total_gain_db"] == pytest.approx(16.5, abs=1e-3)

    b_hard = rf_calc_link_budget(
        budget_yaml + '  max_mds_dbm: -140.0\n'
    )
    assert b_hard["exit_code"] == 2
    assert b_hard["is_error"] is True

    b_bad = rf_calc_link_budget("name: [broken")
    assert b_bad["exit_code"] == 3
    assert b_bad["is_error"] is True


def _snapshot_tree(root: Path) -> dict[str, str]:
    import hashlib

    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def test_mcp_tools_are_strictly_read_only(tmp_path: Path) -> None:
    freqs = np.linspace(2e9, 4e9, 21)
    s1 = np.zeros((21, 2, 2), dtype=np.complex128)
    s1[:, 1, 0] = 0.85
    s1[:, 0, 1] = 0.85
    p1 = write_touchstone(
        NetworkData(freq_hz=freqs, s=s1, z0=np.array([50.0, 50.0], dtype=np.complex128)),
        tmp_path / "a.s2p",
    )
    p2 = write_touchstone(
        NetworkData(freq_hz=freqs, s=s1 * 0.95, z0=np.array([50.0, 50.0], dtype=np.complex128)),
        tmp_path / "b.s2p",
    )
    cfg = tmp_path / "rf-contract.yaml"
    cfg.write_text(
        """
schema_version: "0.1"
name: "Read-Only MCP Test"
device:
  passive: true
  reciprocal: true
  num_ports: 2
artifacts:
  nominal: "./a.s2p"
specs:
  - id: il
    metric: s_db
    port_out: 2
    port_in: 1
    band: ["2.5 GHz", "3.5 GHz"]
    op: ">="
    limit: "-3 dB"
forensics:
  check_causality: false
""",
        encoding="utf-8",
    )

    before = _snapshot_tree(tmp_path)
    assert rf_check_bounds(cfg.read_text(encoding="utf-8"))["exit_code"] == 0
    assert rf_audit_sparam(str(p1), passive=True, reciprocal=True)["forensics_clean"] is True
    assert rf_diff_sparams(str(p1), str(p2))["overlap_max_mag_diff_db"] > 0.0
    assert rf_check_contract(str(cfg))["exit_code"] == 0
    after = _snapshot_tree(tmp_path)
    assert after == before


def test_mcp_server_lazy_import_guard() -> None:
    if importlib.util.find_spec("mcp") is None:
        with pytest.raises(ImportError, match="rfauto-contract\\[mcp\\]"):
            create_mcp_server()
