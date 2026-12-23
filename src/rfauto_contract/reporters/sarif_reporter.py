"""SARIF 2.1.0 reporter with relative POSIX locations and deterministic partialFingerprints."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from rfauto_contract import __version__
from rfauto_contract.core.enums import CheckStatus
from rfauto_contract.core.models import ContractReport

_LEVEL_MAP: dict[CheckStatus, str] = {
    CheckStatus.FAIL: "error",
    CheckStatus.ERROR: "error",
    CheckStatus.WARN: "warning",
    CheckStatus.OUT_OF_SCOPE: "note",
    CheckStatus.SKIPPED: "none",
    CheckStatus.PASS: "none",
}
_DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z]:[/\\]+")


def _normalize_posix_rel_uri(raw: str | None) -> str:
    """Normalize artifact paths to relative POSIX URIs with zero drive letters."""
    if not raw:
        return "rf-contract.yaml"
    cleaned = _DRIVE_PREFIX_RE.sub("", str(raw).strip()).replace("\\", "/")
    while cleaned.startswith("/"):
        cleaned = cleaned[1:]
    parts = [p for p in cleaned.split("/") if p and p != "."]
    # Keep only safe relative tail segments when an absolute host path was passed.
    if ".." in parts:
        safe: list[str] = []
        for p in parts:
            if p == "..":
                continue
            safe.append(p)
        parts = safe
    return "/".join(parts[-2:]) if len(parts) > 2 else ("/".join(parts) or "rf-contract.yaml")


def _sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class SarifReporter:
    """Render ContractReport as deterministic SARIF 2.1.0 JSON."""

    format_name = "sarif"

    def render(self, report: ContractReport) -> str:
        rules: list[dict[str, Any]] = []
        seen_rules: set[str] = set()
        results: list[dict[str, Any]] = []

        artifact_raw = report.metadata.get("artifact_path") or report.metadata.get("file") or (
            report.contract_name
        )
        uri = _normalize_posix_rel_uri(str(artifact_raw))

        for r in report.results:
            if r.rule_id not in seen_rules:
                seen_rules.add(r.rule_id)
                rule_entry: dict[str, Any] = {
                    "id": r.rule_id,
                    "shortDescription": {"text": f"{r.category} ({r.tier.value})"},
                }
                if r.remediation_hint:
                    rule_entry["help"] = {"text": r.remediation_hint}
                rules.append(rule_entry)

            if r.status in (CheckStatus.PASS, CheckStatus.SKIPPED):
                continue

            freq_bucket = (
                f"{r.worst_freq_hz / 1e9:.6f}GHz" if r.worst_freq_hz is not None else "global"
            )
            loc_fingerprint = _sha256_hex(f"{uri}|{r.rule_id}|{r.status.value}|{freq_bucket}")
            rule_fingerprint = _sha256_hex(f"{r.rule_id}|{uri}")
            results.append(
                {
                    "ruleId": r.rule_id,
                    "level": _LEVEL_MAP.get(r.status, "warning"),
                    "message": {"text": r.message},
                    "locations": [
                        {
                            "physicalLocation": {
                                "artifactLocation": {"uri": uri},
                                "region": {"startLine": 1},
                            },
                            "logicalLocations": [
                                {
                                    "name": f"{r.rule_id}@{freq_bucket}",
                                    "kind": "rf-rule",
                                }
                            ],
                        }
                    ],
                    "partialFingerprints": {
                        "primaryLocationLineHash": loc_fingerprint,
                        "rfautoContractRuleHash/v1": rule_fingerprint,
                    },
                    "properties": {
                        "status": r.status.value,
                        "tier": r.tier.value,
                        "measured": r.measured,
                        "limit": r.limit,
                        "margin": r.margin,
                        "units": r.units,
                        "worst_freq_hz": r.worst_freq_hz,
                        "remediation_hint": r.remediation_hint,
                        "interpretation": r.interpretation,
                    },
                }
            )

        sarif_doc = {
            "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
            "version": "2.1.0",
            "runs": [
                {
                    "tool": {
                        "driver": {
                            "name": "rf-contract",
                            "semanticVersion": __version__,
                            "rules": rules,
                        }
                    },
                    "results": results,
                    "properties": {
                        "contract_name": report.contract_name,
                        "contract_sha256": report.contract_sha256,
                        "overall_status": report.overall_status.value,
                        "exit_code": report.exit_code,
                    },
                }
            ],
        }
        return json.dumps(sarif_doc, indent=2, allow_nan=False) + "\n"
