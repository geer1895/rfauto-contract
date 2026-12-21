"""Loader for the modular zero-CDN rfauto · Contract Loop Bench v3.1 static SPA."""

from __future__ import annotations

from pathlib import Path

_INDEX_PATH = Path(__file__).resolve().parent / "static" / "index.html"


def build_workbench_html() -> str:
    """Return the semantic HTML5 shell for the modular zero-CDN Loop Bench v3.1 workbench."""
    return _INDEX_PATH.read_text(encoding="utf-8")


WORKBENCH_HTML = build_workbench_html()
