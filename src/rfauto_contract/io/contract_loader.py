"""YAML contract loader with strict anchor-relative path resolution."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from rfauto_contract.core.models import ContractSpec
from rfauto_contract.core.text_io import read_text_auto

_GLOB_CHARS = frozenset("*?[")


class ContractLoadError(Exception):
    """Raised when a contract YAML file cannot be read, parsed, or validated."""


def resolve_relative_path(raw_path: str | Path, base_dir: Path) -> Path:
    """Resolve a path relative to base_dir (never CWD) unless already absolute."""
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return candidate.resolve()
    return (base_dir / candidate).resolve()


def resolve_glob_paths(patterns: Sequence[str], base_dir: Path) -> list[Path]:
    """Expand glob patterns or explicit paths anchored to base_dir, sorted and deduplicated."""
    resolved: dict[Path, None] = {}
    for pattern in patterns:
        literal = resolve_relative_path(pattern, base_dir)
        if literal.exists() and not any(ch in pattern for ch in "*?"):
            resolved[literal] = None
        elif any(ch in pattern for ch in _GLOB_CHARS):
            pat_path = Path(pattern)
            if pat_path.is_absolute():
                anchor = Path(pat_path.anchor)
                rel_pattern = str(pat_path.relative_to(anchor))
                matches = sorted(p.resolve() for p in anchor.glob(rel_pattern))
            else:
                matches = sorted(p.resolve() for p in base_dir.glob(pattern))
            for match in matches:
                resolved[match] = None
        else:
            resolved[literal] = None
    return list(resolved.keys())


@dataclass(frozen=True, slots=True)
class LoadedContract:
    """Validated ContractSpec paired with its anchor directory for portable path resolution."""

    spec: ContractSpec
    source_path: Path
    base_dir: Path

    def resolve_path(self, raw: str | Path) -> Path:
        """Resolve any path referenced by this contract relative to base_dir."""
        return resolve_relative_path(raw, self.base_dir)

    def resolve_nominal_path(self) -> Path | None:
        """Return the anchored path for artifacts.nominal, or None if unset."""
        if self.spec.artifacts.nominal is None:
            return None
        return self.resolve_path(self.spec.artifacts.nominal)

    def resolve_secondary_path(self) -> Path | None:
        """Return the anchored path for artifacts.secondary_solver, or None if unset."""
        if self.spec.artifacts.secondary_solver is None:
            return None
        return self.resolve_path(self.spec.artifacts.secondary_solver)

    def resolve_corner_paths(self) -> list[Path]:
        """Expand and anchor artifacts.corners entries relative to base_dir."""
        if not self.spec.artifacts.corners:
            return []
        return resolve_glob_paths(self.spec.artifacts.corners, self.base_dir)


def _validate_raw_contract(raw: Any, origin: str) -> ContractSpec:
    if not isinstance(raw, dict):
        raise ContractLoadError(
            f"Contract root in {origin} must be a YAML mapping, got {type(raw).__name__}."
        )
    try:
        return ContractSpec.model_validate(raw)
    except ValidationError as exc:
        raise ContractLoadError(f"Contract validation failed for {origin}:\n{exc}") from exc


def load_contract(path: str | Path) -> LoadedContract:
    """Load and validate a rf-contract.yaml file, anchoring relative paths to its parent dir."""
    contract_path = Path(path).resolve()
    if not contract_path.exists():
        raise ContractLoadError(f"Contract file not found: {contract_path}")
    if not contract_path.is_file():
        raise ContractLoadError(f"Contract path is not a file: {contract_path}")
    try:
        text = read_text_auto(contract_path)
    except (OSError, UnicodeDecodeError) as exc:
        raise ContractLoadError(f"Failed to read contract file {contract_path}: {exc}") from exc
    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ContractLoadError(f"Invalid YAML syntax in {contract_path}: {exc}") from exc

    spec = _validate_raw_contract(raw, str(contract_path))
    return LoadedContract(spec=spec, source_path=contract_path, base_dir=contract_path.parent)


def compute_contract_sha256(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a contract YAML file for tamper detection."""
    file_path = Path(path).resolve()
    return hashlib.sha256(file_path.read_bytes()).hexdigest()


def write_contract_lock(contract_path: str | Path, lock_path: str | Path | None = None) -> Path:
    """Write a read-only SHA-256 signature lock file for a frozen rf-contract.yaml."""
    c_path = Path(contract_path).resolve()
    l_path = (
        Path(lock_path).resolve()
        if lock_path is not None
        else c_path.parent / f".{c_path.stem}.lock.json"
    )
    payload = {
        "contract_file": c_path.name,
        "sha256": compute_contract_sha256(c_path),
    }
    l_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return l_path


def verify_contract_lock(
    contract_path: str | Path, lock_path: str | Path | None = None
) -> tuple[bool, str]:
    """Verify contract SHA-256 against its lock file; returns (is_valid, message)."""
    c_path = Path(contract_path).resolve()
    l_path = (
        Path(lock_path).resolve()
        if lock_path is not None
        else c_path.parent / f".{c_path.stem}.lock.json"
    )
    if not l_path.exists():
        return False, f"Lock file not found: {l_path}"
    try:
        data = json.loads(read_text_auto(l_path))
        expected = str(data["sha256"])
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, KeyError) as exc:
        return False, f"Invalid lock file {l_path}: {exc}"
    actual = compute_contract_sha256(c_path)
    if actual != expected:
        return (
            False,
            f"SHA-256 mismatch for {c_path.name}: "
            f"expected {expected[:12]}..., got {actual[:12]}...",
        )
    return True, f"SHA-256 verified for {c_path.name} ({actual[:12]}...)."


def load_contract_from_text(
    yaml_text: str,
    base_dir: Path | None = None,
    *,
    source_name: str = "<memory>",
) -> LoadedContract:
    """Load and validate a contract YAML string without requiring a file on disk."""
    try:
        raw = yaml.safe_load(yaml_text)
    except yaml.YAMLError as exc:
        raise ContractLoadError(f"Invalid YAML syntax in {source_name}: {exc}") from exc

    spec = _validate_raw_contract(raw, source_name)
    anchor_dir = (base_dir if base_dir is not None else Path.cwd()).resolve()
    return LoadedContract(spec=spec, source_path=anchor_dir / source_name, base_dir=anchor_dir)


def export_contract_json_schema() -> dict[str, Any]:
    """Generate the canonical zero-drift JSON Schema directly from ContractSpec."""
    from rfauto_contract import __version__

    raw = ContractSpec.model_json_schema()
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "rfauto-contract://schemas/rfauto_contract.schema.json",
        "title": f"rfauto-contract Specification (v{__version__})",
        **raw,
    }
