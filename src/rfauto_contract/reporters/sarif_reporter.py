"""SARIF 2.1.0 reporter for GitHub Code Scanning and automated security/quality dashboards."""

from __future__ import annotations

import json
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


class SarifReporter:
    """Render ContractReport as SARIF 2.1.0 JSON."""

    format_name = "sarif"

    def render(self, report: ContractReport) -> str:
        rules: list[dict[str, Any]] = []
        seen_rules: set[str] = set()
        results: list[dict[str, Any]] = []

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

            results.append(
                {
                    "ruleId": r.rule_id,
                    "level": _LEVEL_MAP.get(r.status, "warning"),
                    "message": {"text": r.message},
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
        return json.dumps(sarif_doc, indent=2) + "\n"
