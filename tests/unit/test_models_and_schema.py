"""Unit tests for core Pydantic models, NetworkData immutability, JSON Schema sync, and deps."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from rfauto_contract.core.enums import ComparisonOp
from rfauto_contract.core.models import (
    ArbitrationConfig,
    ContractSpec,
    NetworkData,
    SpecRuleConfig,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_PATH = REPO_ROOT / "schemas" / "rfauto_contract.schema.json"
CORE_DIR = REPO_ROOT / "src" / "rfauto_contract" / "core"


def _minimal_contract(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "schema_version": "0.1",
        "name": "Minimal Test",
        "device": {"passive": True, "reciprocal": True, "num_ports": 2},
    }
    base.update(overrides)
    return base


def test_network_data_immutable_and_validates_shapes() -> None:
    freq = np.array([1e9, 2e9, 3e9], dtype=np.float64)
    s = np.zeros((3, 2, 2), dtype=np.complex128)
    z0 = np.array([50.0, 50.0], dtype=np.complex128)

    net = NetworkData(freq_hz=freq, s=s, z0=z0, name="demo")
    # Mutating original input arrays must not mutate NetworkData.
    s[0, 0, 0] = 1.0 + 2.0j
    assert net.s[0, 0, 0] == 0.0
    assert net.n_freqs == 3
    assert net.n_ports == 2
    assert net.is_finite is True
    assert net.is_freq_strictly_ascending is True
    assert net.z0_matrix().shape == (3, 2)

    with pytest.raises(ValueError):
        net.s[0, 0, 0] = 0.5  # read-only ndarray
    with pytest.raises(ValueError):
        net.freq_hz[0] = 0.0
    with pytest.raises(ValueError):
        net.z0[0] = 75.0
    with pytest.raises(ValueError):
        net.z0_matrix()[0, 0] = 75.0

    # Bad shapes are rejected.
    with pytest.raises(ValueError):
        NetworkData(freq_hz=np.array([], dtype=np.float64), s=np.zeros((0, 2, 2)), z0=z0)
    with pytest.raises(ValueError):
        NetworkData(freq_hz=freq, s=np.zeros((2, 2, 2)), z0=z0)
    with pytest.raises(ValueError):
        NetworkData(freq_hz=freq, s=np.zeros((3, 2, 3)), z0=z0)
    with pytest.raises(ValueError):
        NetworkData(freq_hz=freq, s=np.zeros((3, 2, 2)), z0=np.array([50.0, 50.0, 50.0]))


def test_network_data_permits_forensic_defects() -> None:
    freq_bad = np.array([2e9, 1e9, 3e9], dtype=np.float64)
    s_nan = np.zeros((3, 1, 1), dtype=np.complex128)
    s_nan[1, 0, 0] = np.nan + 0j
    z0 = np.array([50.0], dtype=np.complex128)

    net = NetworkData(freq_hz=freq_bad, s=s_nan, z0=z0)
    assert net.is_finite is False
    assert net.is_freq_strictly_ascending is False


def test_contract_spec_strict_validation() -> None:
    with pytest.raises(ValidationError):
        ContractSpec.model_validate(_minimal_contract(unexpected_field=True))

    with pytest.raises(ValidationError):
        ContractSpec.model_validate(_minimal_contract(schema_version="0.2"))

    with pytest.raises(ValidationError):
        ContractSpec.model_validate(_minimal_contract(name=""))

    with pytest.raises(ValidationError):
        ContractSpec.model_validate(
            _minimal_contract(benchmark={"task_id": "", "tier": "L1"})
        )

    with pytest.raises(ValidationError):
        ContractSpec.model_validate(
            _minimal_contract(forensics={"causality_mode": "ignore"})
        )

    # Out-of-bounds port reference.
    with pytest.raises(ValidationError):
        ContractSpec.model_validate(
            _minimal_contract(
                specs=[
                    {
                        "id": "bad_port",
                        "metric": "s_db",
                        "port_out": 3,
                        "port_in": 1,
                        "band": ["1 GHz", "2 GHz"],
                        "op": "<=",
                        "limit": "-10 dB",
                    }
                ]
            )
        )

    # Duplicate spec IDs.
    dup_spec = {
        "id": "dup",
        "metric": "s_db",
        "port_out": 1,
        "port_in": 1,
        "band": ["1 GHz", "2 GHz"],
        "op": "<=",
        "limit": "-10 dB",
    }
    with pytest.raises(ValidationError):
        ContractSpec.model_validate(_minimal_contract(specs=[dup_spec, dup_spec]))

    # Reversed band.
    with pytest.raises(ValidationError):
        SpecRuleConfig(
            id="rev",
            metric="s_db",
            band=("3 GHz", "2 GHz"),
            op=ComparisonOp.LE,
            limit="-10 dB",
        )

    # Non-positive arbitration frequency shift.
    with pytest.raises(ValidationError):
        ArbitrationConfig(enabled=True, max_center_freq_shift="0 MHz")

    valid_rule = SpecRuleConfig(
        id="ok",
        metric="s_db",
        port_out=2,
        port_in=1,
        band=("3.4 GHz", "3.6 GHz"),
        op=ComparisonOp.GE,
        limit="-2 dB",
    )
    assert valid_rule.band_hz == (3.4e9, 3.6e9)


def _extract_object_node(schema: dict[str, Any], defs: dict[str, Any]) -> dict[str, Any]:
    if "$ref" in schema:
        ref_name = schema["$ref"].split("/")[-1]
        return defs[ref_name]  # type: ignore[no-any-return]
    for opt in schema.get("anyOf", []):
        if opt.get("type") != "null":
            return _extract_object_node(opt, defs)
    return schema


def test_json_schema_matches_pydantic_models() -> None:
    from rfauto_contract.io.contract_loader import export_contract_json_schema

    file_schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    live_schema = export_contract_json_schema()
    assert file_schema == live_schema, (
        "JSON Schema drifted from ContractSpec! "
        "Regenerate via: rfauto-contract schema --out schemas/rfauto_contract.schema.json"
    )


def test_core_has_no_forbidden_imports() -> None:
    forbidden_roots = {
        "skrf",
        "yaml",
        "typer",
        "rich",
        "scipy",
        "sympy",
        "mcp",
        "rfauto",
    }
    forbidden_subpkgs = {
        "rfauto_contract.io",
        "rfauto_contract.bounds",
        "rfauto_contract.checks",
        "rfauto_contract.engine",
        "rfauto_contract.benchmark",
        "rfauto_contract.reporters",
        "rfauto_contract.integrations",
        "rfauto_contract.services",
        "rfauto_contract.plugins",
        "rfauto_contract.web",
    }

    py_files = sorted(CORE_DIR.glob("*.py"))
    assert py_files

    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root not in forbidden_roots, f"{py_file}: imports {alias.name}"
                    for pkg in forbidden_subpkgs:
                        assert not alias.name.startswith(pkg), f"{py_file}: imports {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                assert root not in forbidden_roots, f"{py_file}: imports from {node.module}"
                for pkg in forbidden_subpkgs:
                    assert not node.module.startswith(pkg), f"{py_file}: imports from {node.module}"


def test_package_never_imports_rfauto_host() -> None:
    src_root = REPO_ROOT / "src" / "rfauto_contract"
    for py_file in sorted(src_root.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] != "rfauto", (
                        f"{py_file}: hard-imports rfauto host ({alias.name})"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] != "rfauto", (
                    f"{py_file}: hard-imports from rfauto host ({node.module})"
                )
