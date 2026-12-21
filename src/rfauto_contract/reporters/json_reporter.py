"""Structured JSON reporter for CI pipelines, benchmark scoring, and AI coding agents."""

from __future__ import annotations

from rfauto_contract.core.models import ContractReport


class JsonReporter:
    """Render ContractReport as pretty-printed canonical JSON."""

    format_name = "json"

    def render(self, report: ContractReport) -> str:
        return report.model_dump_json(indent=2)
