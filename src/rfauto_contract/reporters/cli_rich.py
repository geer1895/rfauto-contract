"""Rich terminal reporter displaying colored adjudication tables and remediation hints."""

from __future__ import annotations

from io import StringIO

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from rfauto_contract.core.enums import CheckStatus
from rfauto_contract.core.models import ContractReport

_STATUS_STYLE: dict[CheckStatus, str] = {
    CheckStatus.PASS: "bold green",
    CheckStatus.FAIL: "bold red",
    CheckStatus.WARN: "bold yellow",
    CheckStatus.OUT_OF_SCOPE: "cyan",
    CheckStatus.SKIPPED: "dim",
    CheckStatus.ERROR: "bold magenta",
}


class RichCliReporter:
    """Render ContractReport using Rich tables for interactive terminal output."""

    format_name = "cli"

    def render(self, report: ContractReport) -> str:
        buf = StringIO()
        console = Console(file=buf, force_terminal=False, width=110)

        header_style = _STATUS_STYLE.get(report.overall_status, "white")
        summary_lines = [
            f"[bold]{report.contract_name}[/bold]",
            f"Overall: [{header_style}]{report.overall_status.value}[/{header_style}] "
            f"(exit code {report.exit_code})",
        ]
        if report.task_id:
            summary_lines.append(f"Task ID: {report.task_id}")
        if report.worst_spec_margin is not None:
            summary_lines.append(f"Worst spec margin: {report.worst_spec_margin:+.3f}")
        if report.corner_yield is not None:
            summary_lines.append(f"Corner yield: {report.corner_yield * 100:.1f}%")
        summary_lines.append(f"Forensics clean: {report.forensics_clean}")
        console.print(Panel("\n".join(summary_lines), title="rf-contract report"))

        table = Table(show_header=True, header_style="bold")
        table.add_column("Rule ID", no_wrap=True)
        table.add_column("Tier", no_wrap=True)
        table.add_column("Status", no_wrap=True)
        table.add_column("Measured", justify="right")
        table.add_column("Limit", justify="right")
        table.add_column("Margin", justify="right")
        table.add_column("Freq (GHz)", justify="right")
        table.add_column("Message")

        for r in report.results:
            st = _STATUS_STYLE.get(r.status, "white")
            measured = f"{r.measured:.4g} {r.units}".strip() if r.measured is not None else "-"
            limit = f"{r.limit:.4g} {r.units}".strip() if r.limit is not None else "-"
            margin = f"{r.margin:+.4g}" if r.margin is not None else "-"
            freq = f"{r.worst_freq_hz / 1e9:.4g}" if r.worst_freq_hz is not None else "-"
            table.add_row(
                r.rule_id,
                r.tier.value,
                f"[{st}]{r.status.value}[/{st}]",
                measured,
                limit,
                margin,
                freq,
                r.message,
            )
        console.print(table)

        hints = [r for r in report.results if r.remediation_hint]
        if hints:
            hint_lines = [f"- [bold]{r.rule_id}[/bold]: {r.remediation_hint}" for r in hints]
            console.print(Panel("\n".join(hint_lines), title="Remediation Hints"))

        return buf.getvalue()
