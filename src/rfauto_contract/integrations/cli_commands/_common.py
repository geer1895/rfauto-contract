"""Shared helpers, reporters, and starter templates for RFContract CLI commands."""

from __future__ import annotations

import contextlib
import importlib
import json
import math
import sys
from pathlib import Path
from typing import Any, NoReturn

import typer

from rfauto_contract.core.enums import CheckStatus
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


def _fail_cli(
    message: str,
    *,
    code: int = 3,
    error_code: str = "CLI_ERROR",
    as_json: bool = False,
    emit: bool = True,
    exc: BaseException | None = None,
) -> NoReturn:
    """Exit CLI with a unified error contract (structured JSON envelope when as_json=True)."""
    rc = int(code)
    if emit:
        if as_json:
            typer.echo(
                json.dumps(
                    {
                        "ok": False,
                        "exit_code": rc,
                        "error_code": error_code,
                        "message": message,
                    },
                    ensure_ascii=False,
                    allow_nan=False,
                )
            )
        else:
            typer.echo(message, err=True)
    if exc is not None:
        raise typer.Exit(code=rc) from exc
    raise typer.Exit(code=rc)


def _apply_undersampling_guard(
    net: NetworkData,
    payload: dict[str, Any],
    *,
    strict: bool = False,
) -> tuple[dict[str, Any], int]:
    """Attach undersampling diagnostics and abstain OUT_OF_SCOPE on severe undersampling."""
    from rfauto_contract.checks.undersampling import check_undersampling

    u_res = check_undersampling(net)
    cur_ec = int(payload.get("exit_code", 0))
    status_str = str(payload.get("status") or payload.get("overall_status") or "").upper()
    if u_res.status not in (CheckStatus.FAIL, CheckStatus.WARN):
        if strict and cur_ec == 0 and status_str in ("WARN", "OUT_OF_SCOPE"):
            updated = dict(payload)
            updated["exit_code"] = 1
            updated["strict_escalated"] = True
            return updated, 1
        payload["exit_code"] = cur_ec
        return payload, cur_ec

    u_dump = u_res.model_dump(mode="json")
    u_reason = str((u_res.details or {}).get("reason_code") or "")
    is_severe = (u_res.status == CheckStatus.FAIL) or (u_reason == "UNDERSAMPLED_RESONANCE")

    if is_severe and cur_ec != 2:
        abstain = dict(payload)
        abstain["status"] = CheckStatus.OUT_OF_SCOPE.value
        abstain["reason_code"] = "UNDERSAMPLED_RESONANCE"
        abstain["undersampling"] = u_dump
        abstain["remediation_hint"] = u_res.remediation_hint
        abstain["message"] = f"Abstained (UNDERSAMPLED_RESONANCE): {u_res.message}"
        ec = 1 if strict else 0
        abstain["exit_code"] = ec
        return abstain, ec

    updated = dict(payload)
    updated["undersampling"] = u_dump
    if strict and cur_ec == 0 and (
        u_res.status == CheckStatus.WARN or status_str in ("WARN", "OUT_OF_SCOPE")
    ):
        updated["exit_code"] = 1
        updated["strict_escalated"] = True
        return updated, 1
    updated["exit_code"] = cur_ec
    return updated, cur_ec


def _finalize_analysis_payload(payload: dict[str, Any], exit_code: int) -> dict[str, Any]:
    """Attach unified top-level exit_code, classification, and reason_code to analysis JSON."""
    ec = int(exit_code)
    out = dict(payload)
    out["exit_code"] = ec
    raw_status = str(out.get("status") or out.get("overall_status") or "").upper()
    raw_tier = str(out.get("tier") or "").upper()
    if raw_status == "FAIL" and (raw_tier == "HARD_VIOLATION" or ec == 2):
        classification = "HARD_VIOLATION"
    elif raw_status in ("PASS", "WARN", "OUT_OF_SCOPE", "FAIL", "ERROR", "HARD_VIOLATION"):
        classification = raw_status
    elif ec == 2:
        classification = "HARD_VIOLATION"
    elif ec == 3:
        classification = "ERROR"
    elif ec == 1:
        classification = "FAIL"
    else:
        classification = "PASS"
    out.setdefault("classification", classification)
    if out.get("reason_code") is None:
        details = out.get("details")
        if isinstance(details, dict) and details.get("reason_code") is not None:
            out["reason_code"] = details["reason_code"]
        else:
            out["reason_code"] = None
    return out


def _load_json_dict(path: Path, label: str, *, as_json: bool = False) -> dict[str, Any]:
    """Load and validate a JSON object from disk."""
    try:
        parsed = json.loads(read_text_auto(path))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        _fail_cli(
            f"{label} error: {exc}",
            code=3,
            error_code="JSON_LOAD_ERROR",
            as_json=as_json,
            exc=exc,
        )
    if not isinstance(parsed, dict):
        _fail_cli(
            f"{label} error: expected JSON object in {path}",
            code=3,
            error_code="JSON_SCHEMA_ERROR",
            as_json=as_json,
        )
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
        _fail_cli(
            f"Multiple formats ({','.join(formats)}) require --out-dir to avoid dropping outputs.",
            code=3,
            error_code="INVALID_FORMAT_OPTIONS",
            as_json=("json" in formats),
        )

    for fmt in formats:
        entry = _REPORTERS.get(fmt)
        if entry is None:
            _fail_cli(
                f"Unsupported format {fmt!r}. Choose from: cli,json,markdown,html,junit,sarif.",
                code=3,
                error_code="UNSUPPORTED_FORMAT",
                as_json=("json" in formats and out_dir is None),
            )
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
