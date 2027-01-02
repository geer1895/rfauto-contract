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


_TIER_SHORT: dict[str, str] = {
    "HARD_VIOLATION": "HARD",
    "CONDITIONAL_BOUND": "COND",
    "MODEL_BENCHMARK": "BENCH",
    "SPEC_ASSERTION": "SPEC",
}


class RichCliReporter:
    """Render ContractReport using Rich tables for interactive terminal output."""

    format_name = "cli"

    def render(self, report: ContractReport) -> str:
        buf = StringIO()
        console = Console(file=buf, force_terminal=False, width=132)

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

        table = Table(show_header=True, header_style="bold", padding=(0, 1), expand=True)
        table.add_column("Rule ID", no_wrap=True)
        table.add_column("Tier", no_wrap=True)
        table.add_column("Status", no_wrap=True)
        table.add_column("Meas / Lim", justify="right", no_wrap=True)
        table.add_column("Margin", justify="right", no_wrap=True)
        table.add_column("GHz", justify="right", no_wrap=True)
        table.add_column("Message", ratio=1)

        for r in report.results:
            st = _STATUS_STYLE.get(r.status, "white")
            if r.measured is not None and r.limit is not None:
                meas_lim = f"{r.measured:.4g}/{r.limit:.4g}"
                if r.units:
                    meas_lim = f"{meas_lim} {r.units}"
            elif r.measured is not None:
                meas_lim = f"{r.measured:.4g} {r.units}".strip()
            elif r.limit is not None:
                meas_lim = f"-/{r.limit:.4g} {r.units}".strip()
            else:
                meas_lim = "-"
            margin = f"{r.margin:+.4g}" if r.margin is not None else "-"
            freq = f"{r.worst_freq_hz / 1e9:.4g}" if r.worst_freq_hz is not None else "-"
            tier_lbl = _TIER_SHORT.get(r.tier.value, r.tier.value)
            table.add_row(
                r.rule_id,
                tier_lbl,
                f"[{st}]{r.status.value}[/{st}]",
                meas_lim,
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
