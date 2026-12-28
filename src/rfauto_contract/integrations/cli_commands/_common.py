"""Shared helpers, reporters, and starter templates for RFContract CLI commands."""

from __future__ import annotations

import contextlib
import importlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import typer

from rfauto_contract.core.models import ContractReport, ContractSpec, NetworkData
from rfauto_contract.core.protocols import Reporter
from rfauto_contract.core.text_io import read_text_auto
from rfauto_contract.reporters import (
    JsonReporter,
    JUnitXmlReporter,
    MarkdownPRReporter,
    RichCliReporter,
    SarifReporter,
    SingleFileHtmlReporter,
)

_REPORTERS: dict[str, tuple[Reporter, str]] = {
    "cli": (RichCliReporter(), "report.txt"),
    "json": (JsonReporter(), "report.json"),
    "markdown": (MarkdownPRReporter(), "report.md"),
    "md": (MarkdownPRReporter(), "report.md"),
    "html": (SingleFileHtmlReporter(), "report.html"),
    "junit": (JUnitXmlReporter(), "junit.xml"),
    "sarif": (SarifReporter(), "report.sarif"),
}
_MACHINE_FORMATS = frozenset({"json", "junit", "sarif"})

_INIT_TEMPLATE = """schema_version: "0.1"
name: "My RF Device Contract"
device:
  passive: true
  reciprocal: true
  linear_small_signal: true
  num_ports: 2
  topology_class: filter
  artifact_origin: em_simulation
artifacts:
  nominal: "./nominal.s2p"
specs:
  - id: passband_il
    metric: s_db
    port_out: 2
    port_in: 1
    band: ["3.4 GHz", "3.6 GHz"]
    op: ">="
    limit: "-1.8 dB"
  - id: passband_rl
    metric: s_db
    port_out: 1
    port_in: 1
    band: ["3.4 GHz", "3.6 GHz"]
    op: "<="
    limit: "-15.0 dB"
forensics:
  check_passivity: true
  check_reciprocity: true
  check_causality: true
  causality_mode: warn
  check_undersampling: true
"""


def _parse_diff_pairs(raw: str) -> list[tuple[int, int]]:
    """Parse differential port pairs from '1,2;3,4' or JSON '[[1,2],[3,4]]'."""
    dp_raw = raw.strip()
    if not dp_raw:
        raise ValueError("empty diff-pairs specification")
    if dp_raw.startswith("["):
        arr_p = json.loads(dp_raw)
        if not isinstance(arr_p, list):
            raise ValueError("JSON diff-pairs must be a list of [p1, p2] pairs.")
        out: list[tuple[int, int]] = []
        for item in arr_p:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise ValueError(f"Bad pair entry: {item!r}")
            out.append((int(item[0]), int(item[1])))
        if not out:
            raise ValueError("empty diff-pairs specification")
        return out
    parsed: list[tuple[int, int]] = []
    for chunk in dp_raw.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        parts = [x.strip() for x in chunk.split(",") if x.strip()]
        if len(parts) != 2:
            raise ValueError(f"Bad pair token: {chunk!r}")
        parsed.append((int(parts[0]), int(parts[1])))
    if not parsed:
        raise ValueError("empty diff-pairs specification")
    return parsed


def _parse_complex_weights(raw: str) -> list[complex]:
    """Parse excitation weights from JSON file path or inline JSON array."""
    w_path = Path(raw)
    if w_path.is_file():
        data = json.loads(read_text_auto(w_path))
    elif raw.lstrip().startswith("["):
        data = json.loads(raw)
    else:
        raise FileNotFoundError(
            f"Weights file not found (and not an inline JSON array): {raw}"
        )
    if not isinstance(data, list) or not data:
        raise ValueError("weights must be a non-empty JSON list.")
    weights: list[complex] = []
    for item in data:
        if isinstance(item, dict) and "re" in item and "im" in item:
            weights.append(complex(float(item["re"]), float(item["im"])))
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            weights.append(complex(float(item[0]), float(item[1])))
        elif isinstance(item, (int, float)) and not isinstance(item, bool):
            weights.append(complex(float(item), 0.0))
        else:
            raise ValueError(f"Unsupported weight entry: {item!r}")
    return weights


def _parse_scan_angles(raw: str) -> list[tuple[float, float]]:
    """Parse (theta_deg, phi_deg) scan angles from JSON file path or inline JSON array."""
    a_path = Path(raw)
    if a_path.is_file():
        data = json.loads(read_text_auto(a_path))
    elif raw.lstrip().startswith("["):
        data = json.loads(raw)
    else:
        raise FileNotFoundError(
            f"Scan angles file not found (and not an inline JSON array): {raw}"
        )
    if not isinstance(data, list) or not data:
        raise ValueError("scan_angles_deg must be a non-empty JSON list of [theta, phi] pairs.")
    angles: list[tuple[float, float]] = []
    for item in data:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError(f"Bad scan angle entry: {item!r}")
        th, ph = float(item[0]), float(item[1])
        if not (math.isfinite(th) and math.isfinite(ph)):
            raise ValueError(f"Non-finite scan angle entry: {item!r}")
        angles.append((th, ph))
    return angles


def _load_json_dict(path: Path, label: str) -> dict[str, Any]:
    """Load and validate a JSON object from disk."""
    try:
        parsed = json.loads(read_text_auto(path))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        typer.echo(f"{label} error: {exc}", err=True)
        raise typer.Exit(code=3) from exc
    if not isinstance(parsed, dict):
        typer.echo(f"{label} error: expected JSON object in {path}", err=True)
        raise typer.Exit(code=3)
    return parsed


def _query_kb_notes_optional(
    kb_home: Path | None, root_causes: list[Any], *, limit: int = 3
) -> list[dict[str, Any]]:
    """Optional read-only lookup in design-kb; silently skips when absent."""
    if kb_home is None:
        return []
    try:
        mod = importlib.import_module("design_kb.plugins.rfauto")
        fn = getattr(mod, "query_root_cause_notes", None)
        if not callable(fn):
            return []
        notes = fn(kb_home, root_causes, limit=limit)
        if isinstance(notes, list):
            return [dict(n) for n in notes if isinstance(n, dict)]
    except Exception:  # noqa: BLE001
        return []
    return []


def _emit_report(
    report: ContractReport,
    fmt_str: str,
    out_dir: Path | None,
    *,
    svg_plot: str | None = None,
    smith_svg: str | None = None,
    tdr_svg: str | None = None,
    nominal: NetworkData | None = None,
    spec: ContractSpec | None = None,
    touchstone_sha256: str | None = None,
    touchstone_name: str | None = None,
    accuracy_certificate: dict[str, Any] | None = None,
    kb_notes: list[dict[str, Any]] | None = None,
) -> None:
    formats = [f.strip().lower() for f in fmt_str.split(",") if f.strip()]
    if not formats:
        formats = ["cli"]
    if out_dir is None and len(formats) > 1:
        typer.echo(
            f"Multiple formats ({','.join(formats)}) require --out-dir to avoid dropping outputs.",
            err=True,
        )
        raise typer.Exit(code=3)

    for fmt in formats:
        entry = _REPORTERS.get(fmt)
        if entry is None:
            typer.echo(
                f"Unsupported format {fmt!r}. Choose from: cli,json,markdown,html,junit,sarif.",
                err=True,
            )
            raise typer.Exit(code=3)
        reporter, filename = entry
        if fmt == "html" and isinstance(reporter, SingleFileHtmlReporter):
            rendered = reporter.render(
                report,
                svg_plot=svg_plot,
                smith_svg=smith_svg,
                tdr_svg=tdr_svg,
                nominal=nominal,
                spec=spec,
                touchstone_sha256=touchstone_sha256,
                touchstone_name=touchstone_name,
                accuracy_certificate=accuracy_certificate,
                kb_notes=kb_notes,
            )
        else:
            rendered = reporter.render(report)
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / filename).write_text(rendered, encoding="utf-8")
        elif fmt == formats[0] or len(formats) == 1:
            typer.echo(rendered)
    if out_dir is not None:
        # Pipeline hygiene: human summary goes to stderr when writing report artifacts.
        typer.echo(RichCliReporter().render(report), err=True)


def _version_callback(value: bool) -> None:
    if value:
        from rfauto_contract import __version__

        typer.echo(f"rf-contract {__version__}")
        raise typer.Exit(code=0)


def _configure_console_encoding() -> None:
    """Prevent UnicodeEncodeError on Windows GBK consoles when printing warning glyphs."""
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            with contextlib.suppress(Exception):
                reconf(errors="replace")
