"""Read-only binary Merkle tree root & cross-bundle lineage chain audit for .rfpack.zip v3."""

from __future__ import annotations

import hashlib
import json
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult
from rfauto_contract.io.rfpack import load_rfpack

_SELF_LINEAGE_MEMBERS = frozenset({"manifest.json", "merkle_lineage.json"})


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _compute_binary_merkle_root(leaf_hashes: Sequence[str]) -> str:
    """Compute canonical SHA-256 binary Merkle root over ordered hex leaf digests."""
    if not leaf_hashes:
        return _sha256_hex(b"")
    level = list(leaf_hashes)
    while len(level) > 1:
        if len(level) % 2 == 1:
            level.append(level[-1])
        next_level: list[str] = []
        for i in range(0, len(level), 2):
            combined = bytes.fromhex(level[i]) + bytes.fromhex(level[i + 1])
            next_level.append(_sha256_hex(combined))
        level = next_level
    return level[0]


def compute_rfpack_merkle_root(rfpack_path: str | Path) -> dict[str, Any]:
    """Independently compute the SHA-256 binary Merkle root of an `.rfpack.zip` bundle.

    ``merkle_lineage.json`` is excluded from the content Merkle leaves to avoid
    circular self-hashing; all other ZIP members (including ``manifest.json``,
    Touchstone data, and all signoff payloads) are hashed deterministically in
    sorted POSIX member-name order.
    """
    src = Path(rfpack_path)
    if not src.is_file():
        raise FileNotFoundError(f"RFPack bundle not found: {src}")

    leaves: list[dict[str, str]] = []
    manifest_leaves: list[dict[str, str]] = []
    excluded_members: list[str] = []
    with zipfile.ZipFile(src, "r") as zf:
        for name in sorted(zf.namelist()):
            if name.endswith("/"):
                continue
            member_sha = _sha256_hex(zf.read(name))
            manifest_leaves.append({"member": name, "sha256": member_sha})
            if name in _SELF_LINEAGE_MEMBERS:
                excluded_members.append(name)
                continue
            leaf_digest = _sha256_hex(f"{name}:{member_sha}".encode())
            leaves.append({"member": name, "sha256": member_sha, "leaf_sha256": leaf_digest})

    merkle_root = _compute_binary_merkle_root([row["leaf_sha256"] for row in leaves])
    manifest_blob = json.dumps(manifest_leaves, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return {
        "path": str(src),
        "bundle_name": src.name,
        "merkle_root": merkle_root,
        "bundle_manifest_sha256": _sha256_hex(manifest_blob),
        "leaf_count": len(leaves),
        "member_count": len(manifest_leaves),
        "excluded_self_members": excluded_members,
        "leaves": leaves,
    }


def _extract_parent_roots(lineage_payload: dict[str, Any]) -> list[str]:
    parents: list[str] = []
    raw_parents = lineage_payload.get("parent_roots")
    if isinstance(raw_parents, list):
        for item in raw_parents:
            if isinstance(item, str) and item.strip():
                parents.append(item.strip().lower())
    raw_single = lineage_payload.get("parent_root")
    if isinstance(raw_single, str) and raw_single.strip():
        low = raw_single.strip().lower()
        if low not in parents:
            parents.append(low)
    return parents


def _detect_cycle(edges: dict[str, list[str]]) -> list[str] | None:
    """3-color DFS returning a cycle path if a directed parent cycle exists."""
    state: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done
    stack: list[str] = []

    def dfs(node: str) -> list[str] | None:
        state[node] = 1
        stack.append(node)
        for nxt in edges.get(node, ()):
            if nxt not in edges:
                continue
            st = state.get(nxt, 0)
            if st == 1:
                idx = stack.index(nxt)
                return [*stack[idx:], nxt]
            if st == 0:
                found = dfs(nxt)
                if found is not None:
                    return found
        stack.pop()
        state[node] = 2
        return None

    for key in sorted(edges.keys()):
        if state.get(key, 0) == 0:
            found = dfs(key)
            if found is not None:
                return found
    return None


def audit_merkle_lineage_chain(
    bundle_paths: Sequence[str | Path],
    *,
    strict_declared_root: bool = True,
) -> dict[str, Any]:
    """Audit single or multi-bundle `.rfpack.zip v3` Merkle roots and DAG parent lineage.

    Returns ``PASS (exit_code == 0)`` for valid continuous chains, and
    ``HARD_VIOLATION (exit_code == 2)`` on tampered payload digests, mismatched
    declared Merkle roots, broken/missing parent links, or DAG cycles.
    """
    if not bundle_paths:
        raise ValueError("Provide at least one .rfpack.zip bundle path.")

    nodes: list[dict[str, Any]] = []
    violations: list[str] = []
    known_roots: set[str] = set()
    edges: dict[str, list[str]] = {}

    for raw_path in bundle_paths:
        p = Path(raw_path)
        computed = compute_rfpack_merkle_root(p)
        loaded = load_rfpack(p)
        payloads: dict[str, Any] = loaded["payloads"]
        lineage_raw = payloads.get("merkle_lineage")
        lineage_blk = lineage_raw if isinstance(lineage_raw, dict) else None

        c_root = str(computed["merkle_root"]).lower()
        known_roots.add(c_root)

        declared_root: str | None = None
        parent_roots: list[str] = []
        stage: str | None = None
        node_id: str | None = None
        if lineage_blk is not None:
            raw_decl = (
                lineage_blk.get("bundle_merkle_root")
                or lineage_blk.get("merkle_root")
                or lineage_blk.get("root_hash")
            )
            if isinstance(raw_decl, str) and raw_decl.strip():
                declared_root = raw_decl.strip().lower()
            parent_roots = _extract_parent_roots(lineage_blk)
            stage_raw = lineage_blk.get("stage")
            stage = str(stage_raw) if stage_raw is not None else None
            nid_raw = lineage_blk.get("node_id")
            node_id = str(nid_raw) if nid_raw is not None else None

        root_match: bool | None = None
        node_violations: list[str] = []
        if not loaded["sha256_verified"]:
            msg = f"{p.name}: Touchstone SHA-256 verification failed."
            node_violations.append(msg)
            violations.append(msg)

        if declared_root is not None:
            root_match = declared_root == c_root
            if strict_declared_root and not root_match:
                msg = (
                    f"{p.name}: declared Merkle root {declared_root[:12]}... "
                    f"!= recomputed {c_root[:12]}... (tampered payload)."
                )
                node_violations.append(msg)
                violations.append(msg)
        if c_root in parent_roots or (declared_root is not None and declared_root in parent_roots):
            msg = f"{p.name}: self-loop detected in parent_roots ({c_root[:12]}...)."
            node_violations.append(msg)
            violations.append(msg)

        edges[c_root] = list(parent_roots)
        nodes.append(
            {
                "bundle_name": p.name,
                "path": str(p),
                "node_id": node_id,
                "stage": stage,
                "computed_merkle_root": c_root,
                "declared_merkle_root": declared_root,
                "bundle_manifest_sha256": computed["bundle_manifest_sha256"],
                "root_match": root_match,
                "parent_roots": parent_roots,
                "leaf_count": computed["leaf_count"],
                "has_merkle_lineage": lineage_blk is not None,
                "violations": node_violations,
            }
        )

    # Check parent continuity across provided bundles
    for node in nodes:
        for pr in node["parent_roots"]:
            if pr not in known_roots:
                msg = (
                    f"{node['bundle_name']}: broken parent_root link "
                    f"{pr[:12]}... not found in audited bundle set."
                )
                node["violations"].append(msg)
                violations.append(msg)

    cycle = _detect_cycle(edges)
    if cycle is not None:
        short_cyc = " -> ".join(h[:10] for h in cycle)
        violations.append(f"DAG cycle detected in merkle_lineage: {short_cyc}.")

    exit_code = 2 if violations else 0
    status = "HARD_VIOLATION" if violations else "PASS"
    tier = (
        VerdictTier.HARD_VIOLATION.value if violations else VerdictTier.SPEC_ASSERTION.value
    )
    out: dict[str, Any] = {
        "schema_version": "1.0",
        "rule_id": "rfpack.merkle_lineage",
        "status": status,
        "tier": tier,
        "exit_code": exit_code,
        "chain_length": len(nodes),
        "dag_valid": cycle is None,
        "cycle": cycle,
        "root_hashes": [n["computed_merkle_root"] for n in nodes],
        "nodes": nodes,
        "violations": violations,
        "message": (
            f"merkle_lineage PASS ({len(nodes)} bundle(s), DAG verified)."
            if not violations
            else f"HARD_VIOLATION: {len(violations)} lineage violation(s): {'; '.join(violations)}"
        ),
        "derived": True,
    }
    json.dumps(out, allow_nan=False)
    return out


def merkle_audit_to_check_result(audit: dict[str, Any]) -> CheckResult:
    """Convert an ``audit_merkle_lineage_chain`` result dict into a ``CheckResult``."""
    is_bad = int(audit.get("exit_code", 0)) == 2
    return CheckResult(
        rule_id="rfpack.merkle_lineage",
        category="rfpack",
        tier=VerdictTier.HARD_VIOLATION if is_bad else VerdictTier.SPEC_ASSERTION,
        status=CheckStatus.FAIL if is_bad else CheckStatus.PASS,
        measured=float(len(audit.get("violations") or [])),
        limit=0.0,
        margin=float(-len(audit.get("violations") or [])),
        units="violations",
        provenance="RFPack v3 binary SHA-256 Merkle tree & DAG parent-chain audit.",
        message=str(audit.get("message") or ""),
        remediation_hint=(
            "Rebuild bundles from untampered artifacts and ensure acyclic parent_roots."
            if is_bad
            else None
        ),
        details=dict(audit),
    )
