"""CLI Rich, JSON, GitHub PR Markdown, single-file offline HTML/SVG, JUnit XML & SARIF 2.1."""

from rfauto_contract.reporters.charts import (
    extract_interactive_chart_data,
    render_mask_svg,
    render_smith_svg,
    render_tdr_svg,
)
from rfauto_contract.reporters.cli_rich import RichCliReporter
from rfauto_contract.reporters.html_singlefile import SingleFileHtmlReporter
from rfauto_contract.reporters.json_reporter import JsonReporter
from rfauto_contract.reporters.junit_xml import JUnitXmlReporter
from rfauto_contract.reporters.markdown_pr import (
    MarkdownPRReporter,
    diff_reports,
    render_diff_markdown,
    render_report_diff_markdown,
)
from rfauto_contract.reporters.sarif_reporter import SarifReporter

__all__ = [
    "JUnitXmlReporter",
    "JsonReporter",
    "MarkdownPRReporter",
    "RichCliReporter",
    "SarifReporter",
    "SingleFileHtmlReporter",
    "diff_reports",
    "extract_interactive_chart_data",
    "render_diff_markdown",
    "render_mask_svg",
    "render_report_diff_markdown",
    "render_smith_svg",
    "render_tdr_svg",
]
