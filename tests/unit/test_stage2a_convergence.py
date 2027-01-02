"""Stage 2A convergence tests: 40/40 SymPy audit, unified loader, fixture CLI/MCP & hygiene."""

from __future__ import annotations

import ast
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from sympy_bounds_audit import run_b1_b40_sympy_audit
from typer.testing import CliRunner

from rfauto_contract import __version__
from rfauto_contract.core.models import NetworkData
from rfauto_contract.integrations import mcp_server
from rfauto_contract.integrations.cli import app
from rfauto_contract.io.touchstone import load_touchstone, write_touchstone
from rfauto_contract.services.catalog import RuleCatalogService

REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_ROOT = REPO_ROOT / "src" / "rfauto_contract"


def test_stage2a_40_bounds_sympy_audit_and_invariants() -> None:
    assert __version__ == "1.10.0"
    cat = RuleCatalogService().summary()
    assert cat["bounds_count"] == 41
    assert cat["core_rf_count"] == 31
    assert cat["rf_system_count"] == 10
    assert cat["metrics_count"] == 29
    assert cat["pareto_count"] == 27

    audit = run_b1_b40_sympy_audit()
    assert audit["total"] == 40
    assert audit["verified"] == 40
    assert audit["failed"] == []
    assert audit["coverage_ratio"] == 1.0

    # Byte-identical SKILL.md mirrors
    s1 = (REPO_ROOT / "skills" / "rfauto-contract" / "SKILL.md").read_bytes()
    s2 = (REPO_ROOT / ".agents" / "skills" / "rfauto-contract" / "SKILL.md").read_bytes()
    assert s1 == s2 and hashlib.sha256(s1).hexdigest()


def test_stage2a_unified_loader_cti_mdf_ts21_and_diagnose(tmp_path: Path) -> None:
    runner = CliRunner()

    # CITIfile (.cti)
    cti_path = tmp_path / "thru.cti"
    cti_path.write_text(
        "CITIFILE A.01.01\n"
        "NAME DATA\n"
        "VAR FREQ MAG 3\n"
        "DATA S[1,1] RI\n"
        "DATA S[1,2] RI\n"
        "DATA S[2,1] RI\n"
        "DATA S[2,2] RI\n"
        "VAR_LIST_BEGIN\n"
        "1.0e9\n2.0e9\n3.0e9\n"
        "VAR_LIST_END\n"
        "BEGIN\n0.0,0.0\n0.0,0.0\n0.0,0.0\nEND\n"
        "BEGIN\n0.9,0.0\n0.9,0.0\n0.9,0.0\nEND\n"
        "BEGIN\n0.9,0.0\n0.9,0.0\n0.9,0.0\nEND\n"
        "BEGIN\n0.0,0.0\n0.0,0.0\n0.0,0.0\nEND\n",
        encoding="utf-8",
    )
    net_cti = load_touchstone(cti_path)
    assert net_cti.n_ports == 2 and net_cti.n_freqs == 3
    assert runner.invoke(app, ["diagnose", str(cti_path), "--json"]).exit_code == 0

    # MDIF (.mdf)
    mdf_path = tmp_path / "thru.mdf"
    mdf_path.write_text(
        "VAR freq(real) = 1.0e9\n"
        "BEGIN ACDATA\n"
        "% F S11 S12 S21 S22\n"
        "1.0e9 0.0 0.0 0.9 0.0 0.9 0.0 0.0 0.0\n"
        "2.0e9 0.0 0.0 0.9 0.0 0.9 0.0 0.0 0.0\n"
        "END\n",
        encoding="utf-8",
    )
    net_mdf = load_touchstone(mdf_path)
    assert net_mdf.n_ports == 2 and net_mdf.n_freqs == 2
    assert runner.invoke(app, ["diagnose", str(mdf_path), "--json"]).exit_code == 0

    # Touchstone 2.1 [Mixed-Mode Order]
    ts21 = tmp_path / "mm.s4p"
    ts21.write_text(
        "[Version] 2.1\n"
        "# GHz S RI R 50\n"
        "[Number of Ports] 4\n"
        "[Number of Frequencies] 1\n"
        "[Mixed-Mode Order] D1,2 D3,4 C1,2 C3,4\n"
        "[Network Data]\n"
        "1.0 0 0 0.9 0 0 0 0 0 "
        "0.9 0 0 0 0 0 0 0 "
        "0 0 0 0 0 0 0.8 0 "
        "0 0 0 0 0.8 0 0 0\n"
        "[End]\n",
        encoding="utf-8",
    )
    net_ts21 = load_touchstone(ts21)
    assert net_ts21.n_ports == 4 and net_ts21.n_freqs == 1
    assert runner.invoke(app, ["diagnose", str(ts21), "--json"]).exit_code == 0


def test_stage2a_fixture_cli_and_mcp_tool(tmp_path: Path) -> None:
    runner = CliRunner()
    freqs = np.linspace(1.0e9, 10.0e9, 31)
    s = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    t = 0.92 * np.exp(-1j * 2.0 * math.pi * freqs * 80e-12)
    s[:, 1, 0] = s[:, 0, 1] = t
    s[:, 0, 0] = s[:, 1, 1] = 0.02
    p_ok = write_touchstone(
        NetworkData(freq_hz=freqs, s=s, z0=np.array([50.0, 50.0]), name="thru_2x"),
        tmp_path / "thru_2x.s2p",
    )

    cli_res = runner.invoke(app, ["fixture", str(p_ok), "--mode", "2x-thru", "--json"])
    assert cli_res.exit_code == 0, cli_res.output
    data = json.loads(cli_res.stdout)
    assert data["rule_id"] == "checks.fixture.2x_thru"
    assert data["status"] == "PASS"

    mcp_res = mcp_server.rf_audit_fixture(str(p_ok), mode="2x-thru")
    assert mcp_res["exit_code"] == 0 and mcp_res["is_error"] is False
    assert mcp_res["rule_id"] == "checks.fixture.2x_thru"

    # Invalid mode returns clean exit_code 3
    bad_mode = mcp_server.rf_audit_fixture(str(p_ok), mode="bad-mode")  # type: ignore[arg-type]
    assert bad_mode["exit_code"] == 3 and bad_mode["is_error"] is True

    # Verify create_mcp_server registers 25 tools (24 read-only + 1 fixture writer) + 2 resources
    mcp_src = (_SRC_ROOT / "integrations" / "mcp_server.py").read_text(encoding="utf-8")
    tree = ast.parse(mcp_src)
    tool_calls = 0
    resource_calls = 0
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Call)
            and isinstance(node.func.func, ast.Attribute)
        ):
            if node.func.func.attr == "tool":
                tool_calls += 1
            elif node.func.func.attr == "resource":
                resource_calls += 1
    assert tool_calls == 25
    assert resource_calls == 2


def test_stage2a_zero_dead_modules() -> None:
    """Every non-__init__ module under src/rfauto_contract/ must be imported somewhere."""
    py_files = sorted(_SRC_ROOT.rglob("*.py"))
    mod_by_file: dict[str, Path] = {}
    for pf in py_files:
        rel = pf.relative_to(_SRC_ROOT).with_suffix("")
        parts = rel.parts[:-1] if rel.name == "__init__" else rel.parts
        mod = "rfauto_contract" if not parts else "rfauto_contract." + ".".join(parts)
        mod_by_file[mod] = pf

    imported: set[str] = set()
    scan_files = [*py_files, *(REPO_ROOT / "tests").rglob("*.py")]
    for sf in scan_files:
        tree = ast.parse(sf.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                if node.module.startswith("rfauto_contract"):
                    imported.add(node.module)
                    for alias in node.names:
                        imported.add(f"{node.module}.{alias.name}")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("rfauto_contract"):
                        imported.add(alias.name)

    # Entry points declared in pyproject.toml
    entry_mods = {
        "rfauto_contract",
        "rfauto_contract.__main__",
        "rfauto_contract.integrations.cli",
        "rfauto_contract.integrations.pytest_plugin",
        "rfauto_contract.integrations.rfauto_plugin",
        "rfauto_contract.integrations.mcp_server",
        "rfauto_contract.web.server",
    }
    dead = []
    for mod, pf in mod_by_file.items():
        if pf.name == "__init__.py" or mod in entry_mods:
            continue
        if mod not in imported:
            dead.append(mod)
    assert not dead, f"Dead/unreachable modules found: {dead}"
