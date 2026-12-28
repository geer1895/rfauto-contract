"""Typer CLI (check, bounds, diff, inspect, lock, self-test, validate-suite, score-runs, init)."""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import json
import math
import os
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import typer
import yaml

from rfauto_contract.benchmark.mutator import mutate_l1_tasks
from rfauto_contract.benchmark.scoring import score_runs_dir
from rfauto_contract.benchmark.validator import validate_suite as run_validate_suite
from rfauto_contract.core.models import ContractReport, ContractSpec, NetworkData
from rfauto_contract.core.protocols import Reporter
from rfauto_contract.core.text_io import read_text_auto
from rfauto_contract.engine.batch import batch_diagnose_dir
from rfauto_contract.engine.runner import ContractRunner, diff_networks
from rfauto_contract.io.contract_loader import (
    ContractLoadError,
    export_contract_json_schema,
    load_contract,
    verify_contract_lock,
    write_contract_lock,
)
from rfauto_contract.io.rfpack import (
    build_contract_from_prior,
    export_contract_mask,
    export_rfpack,
    load_corner_manifest,
    load_rfpack,
)
from rfauto_contract.io.touchstone import TouchstoneLoadError, load_touchstone
from rfauto_contract.reporters import (
    JsonReporter,
    JUnitXmlReporter,
    MarkdownPRReporter,
    RichCliReporter,
    SarifReporter,
    SingleFileHtmlReporter,
    diff_reports,
    render_diff_markdown,
    render_mask_svg,
    render_report_diff_markdown,
    render_smith_svg,
    render_tdr_svg,
)
from rfauto_contract.reporters.budget_report import (
    render_budget_html,
    render_budget_markdown,
)
from rfauto_contract.reporters.feasibility_report import render_feasibility_html
from rfauto_contract.services.budget import (
    LinkBudgetLoadError,
    emit_stage_contracts,
    evaluate_link_budget,
    load_budget_file,
)
from rfauto_contract.services.catalog import RuleCatalogService
from rfauto_contract.services.diagnosis import diagnose_network
from rfauto_contract.services.feasibility import compute_feasibility_map

app = typer.Typer(
    name="rfauto-contract",
    help="Standalone RF physical contract verifier & bounds oracle for the rfauto family.",
    no_args_is_help=True,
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


_configure_console_encoding()


@app.callback()
def _main_callback(
    version_flag: Annotated[
        bool,
        typer.Option(
            "--version",
            "-V",
            callback=_version_callback,
            is_eager=True,
            help="Print rf-contract version and exit.",
        ),
    ] = False,
) -> None:
    """Standalone RF physical contract verifier & bounds oracle for the rfauto family."""
    _configure_console_encoding()


@app.command()
def version() -> None:
    """Print rf-contract version."""
    from rfauto_contract import __version__

    typer.echo(f"rf-contract {__version__}")


@app.command()
def check(
    contract: Annotated[Path, typer.Argument(help="Path to rf-contract.yaml.")],
    fmt: Annotated[
        str, typer.Option("--format", help="Comma-separated: cli,json,markdown,html,junit,sarif.")
    ] = "cli",
    out_dir: Annotated[
        Path | None, typer.Option("--out-dir", help="Write formatted reports (e.g. rf_reports/).")
    ] = None,
    corners_manifest: Annotated[
        Path | None,
        typer.Option("--corners-manifest", help="Optional neutral corner_manifest.json."),
    ] = None,
    cert: Annotated[
        Path | None,
        typer.Option("--cert", help="Optional solver accuracy_certificate.json."),
    ] = None,
    export_mask: Annotated[
        Path | None,
        typer.Option("--export-mask", help="Optional output path for contract_mask.json."),
    ] = None,
    rfpack_out: Annotated[
        Path | None,
        typer.Option("--rfpack-out", help="Optional output path for .rfpack.zip bundle."),
    ] = None,
) -> None:
    """Run full physical contract verification (bounds -> forensics -> specs -> corners -> arb)."""
    try:
        loaded = load_contract(contract)
    except ContractLoadError as exc:
        typer.echo(f"Contract error: {exc}", err=True)
        raise typer.Exit(code=3) from exc

    artifact_overrides: dict[str, str | Path | list[str | Path]] | None = None
    manifest_doc: dict[str, Any] | None = None
    if corners_manifest is not None:
        try:
            manifest_doc = load_corner_manifest(corners_manifest)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            typer.echo(f"Corner manifest error: {exc}", err=True)
            raise typer.Exit(code=3) from exc
        corner_paths: list[str | Path] = [
            c["resolved_path"] for c in manifest_doc["corners"]
        ]
        artifact_overrides = {"corners": corner_paths}

    cert_doc = _load_json_dict(cert, "Certificate") if cert is not None else None

    svg_plot: str | None = None
    smith_svg: str | None = None
    tdr_svg: str | None = None
    nom_net: NetworkData | None = None
    nom_path = loaded.resolve_nominal_path()
    ts_sha: str | None = None
    ts_name: str | None = None
    if nom_path is not None and nom_path.is_file():
        ts_sha = hashlib.sha256(nom_path.read_bytes()).hexdigest()
        ts_name = nom_path.name
    if "html" in fmt.lower() and nom_path is not None and nom_path.exists():
        try:
            nom_net = load_touchstone(nom_path)
            svg_plot = render_mask_svg(nom_net, loaded.spec, include_xmlns=False)
            smith_svg = render_smith_svg(nom_net, include_xmlns=False)
            tdr_svg = render_tdr_svg(nom_net, include_xmlns=False)
        except TouchstoneLoadError:
            nom_net = None

    report = ContractRunner().run_loaded(
        loaded, bounds_only=False, artifact_overrides=artifact_overrides
    )
    if ts_sha is not None:
        report.metadata["touchstone_sha256"] = ts_sha
    if cert_doc is not None:
        report.metadata["accuracy_certificate"] = cert_doc

    mask_path: Path | None = None
    if export_mask is not None:
        mask_path = export_contract_mask(loaded.spec, export_mask)
        typer.echo(f"Wrote contract mask to {mask_path}", err=True)

    if rfpack_out is not None:
        if nom_path is None or not nom_path.is_file():
            typer.echo("Cannot create .rfpack.zip: nominal Touchstone file missing.", err=True)
            raise typer.Exit(code=3)
        mask_payload: Path | dict[str, Any] | None = mask_path
        if mask_payload is None and loaded.spec.specs:
            with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
                tmp_mask = Path(tf.name)
            try:
                export_contract_mask(loaded.spec, tmp_mask)
                mask_payload = json.loads(tmp_mask.read_text(encoding="utf-8"))
            finally:
                tmp_mask.unlink(missing_ok=True)
        out_bundle = export_rfpack(
            rfpack_out,
            nom_path,
            accuracy_certificate=cert_doc,
            contract_report=report.model_dump(mode="json"),
            contract_mask=mask_payload,
            corner_manifest=manifest_doc,
        )
        typer.echo(f"Wrote RFPack bundle to {out_bundle}", err=True)

    if out_dir is None and fmt.strip().lower() in _MACHINE_FORMATS:
        typer.echo(
            f"[rf-contract] {report.overall_status.value} (exit {report.exit_code})",
            err=True,
        )
    _emit_report(
        report,
        fmt,
        out_dir,
        svg_plot=svg_plot,
        smith_svg=smith_svg,
        tdr_svg=tdr_svg,
        nominal=nom_net,
        spec=loaded.spec,
        touchstone_sha256=ts_sha,
        touchstone_name=ts_name,
        accuracy_certificate=cert_doc,
    )
    if report.exit_code != 0:
        raise typer.Exit(code=report.exit_code)


@app.command()
def bounds(
    contract: Annotated[Path, typer.Argument(help="Path to rf-contract.yaml.")],
    as_json: Annotated[
        bool, typer.Option("--json", help="Emit structured JSON output to stdout.")
    ] = False,
) -> None:
    """Run fast pre-flight RF-Bounds feasibility checks (no .sNp artifact required)."""
    try:
        loaded = load_contract(contract)
    except ContractLoadError as exc:
        typer.echo(f"Contract error: {exc}", err=True)
        raise typer.Exit(code=3) from exc

    report = ContractRunner().run_loaded(loaded, bounds_only=True)
    if as_json:
        typer.echo(
            f"[rf-contract] {report.overall_status.value} (exit {report.exit_code})",
            err=True,
        )
        typer.echo(JsonReporter().render(report))
    else:
        typer.echo(RichCliReporter().render(report))
    if report.exit_code != 0:
        raise typer.Exit(code=report.exit_code)


@app.command()
def diff(
    base: Annotated[Path, typer.Argument(help="Baseline Touchstone (.sNp) file.")],
    candidate: Annotated[Path, typer.Argument(help="Candidate Touchstone (.sNp) file.")],
    contract: Annotated[
        Path | None, typer.Option("--contract", help="Optional rf-contract.yaml.")
    ] = None,
    max_delta_db: Annotated[
        float | None,
        typer.Option("--max-delta-db", help="Fail (exit 1) if max |Delta S| exceeds this (dB)."),
    ] = None,
    max_rel_err: Annotated[
        float | None,
        typer.Option("--max-rel-err", help="Fail (exit 1) if complex rel err exceeds this."),
    ] = None,
    fail_on_divergence: Annotated[
        bool,
        typer.Option(
            "--fail-on-divergence",
            help="Exit 1 whenever solver arbitration reports divergence.",
        ),
    ] = False,
    fail_on_out_of_scope: Annotated[
        bool,
        typer.Option(
            "--fail-on-out-of-scope",
            help="Exit 1 when diff status is OUT_OF_SCOPE (default preserves exit 0).",
        ),
    ] = False,
    symmetric: Annotated[
        bool,
        typer.Option(
            "--symmetric",
            help="Use order-invariant bidirectional status and symmetric exit code.",
        ),
    ] = False,
    fail_on_disagreement: Annotated[
        bool,
        typer.Option(
            "--fail-on-disagreement",
            help="Exit 1 symmetrically whenever base and candidate disagree.",
        ),
    ] = False,
    port_map: Annotated[
        str | None,
        typer.Option(
            "--port-map",
            help="1-based comma-separated permutation aligning candidate ports (e.g. '5,1,2,3,4').",
        ),
    ] = None,
    auto_align_ports: Annotated[
        bool,
        typer.Option(
            "--auto-align-ports",
            help="Automatically align candidate ports to base by exact normalized port_names.",
        ),
    ] = False,
    arbitrate: Annotated[
        bool,
        typer.Option(
            "--arbitrate",
            help="Run decoupled dual-solver arbitration (renorm -> delay/polarity -> freq shift).",
        ),
    ] = False,
    markdown: Annotated[
        bool, typer.Option("--markdown", help="Emit PR-friendly Markdown diff.")
    ] = False,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit structured JSON diff (default when not --markdown)."),
    ] = False,
) -> None:
    """Compute a semantic diff between two S-parameter files."""
    if markdown and as_json:
        typer.echo("Pass only one of --markdown or --json.", err=True)
        raise typer.Exit(code=3)

    parsed_port_map: list[int] | None = None
    if port_map is not None:
        try:
            parsed_port_map = [int(x.strip()) for x in port_map.split(",") if x.strip()]
            if not parsed_port_map:
                raise ValueError("empty port map")
        except ValueError as exc:
            typer.echo(f"Invalid --port-map {port_map!r}: {exc}", err=True)
            raise typer.Exit(code=3) from exc

    try:
        net_base = load_touchstone(base)
        net_cand = load_touchstone(candidate)
        spec = load_contract(contract).spec if contract is not None else None
    except (ContractLoadError, TouchstoneLoadError) as exc:
        typer.echo(f"Input error: {exc}", err=True)
        raise typer.Exit(code=3) from exc

    if arbitrate:
        from rfauto_contract.checks.arbitration import arbitrate_solvers
        from rfauto_contract.core.enums import CheckStatus, VerdictTier
        from rfauto_contract.core.ports import infer_port_alignment, permute_network

        if parsed_port_map is not None:
            try:
                net_cand = permute_network(net_cand, parsed_port_map)
            except ValueError as exc:
                typer.echo(f"Input error: {exc}", err=True)
                raise typer.Exit(code=3) from exc
        elif auto_align_ports:
            inferred = infer_port_alignment(net_base, net_cand)
            if inferred is not None and inferred != list(range(1, net_base.n_ports + 1)):
                net_cand = permute_network(net_cand, inferred)

        arb_kw: dict[str, Any] = {}
        if max_delta_db is not None:
            arb_kw["max_mag_diff_db"] = max_delta_db
        if max_rel_err is not None:
            arb_kw["max_complex_rel_err"] = max_rel_err
        arb = arbitrate_solvers(net_base, net_cand, **arb_kw)
        ec = (
            2
            if arb.status == CheckStatus.FAIL and arb.tier == VerdictTier.HARD_VIOLATION
            else (1 if arb.status == CheckStatus.FAIL else 0)
        )
        data = arb.model_dump(mode="json")
        data["exit_code"] = ec
        if markdown and not as_json:
            typer.echo(f"**{arb.status.value}** (`{arb.rule_id}`, exit `{ec}`): {arb.message}")
        else:
            typer.echo(json.dumps(data, indent=2, allow_nan=False))
        if ec != 0:
            raise typer.Exit(code=ec)
        return

    try:
        summary = diff_networks(
            net_base,
            net_cand,
            spec,
            max_mag_diff_db=max_delta_db,
            max_complex_rel_err=max_rel_err,
            symmetric=symmetric,
            fail_on_disagreement=fail_on_disagreement,
            port_map=parsed_port_map,
            auto_align_ports=auto_align_ports,
        )
    except ValueError as exc:
        typer.echo(f"Input error: {exc}", err=True)
        raise typer.Exit(code=3) from exc
    if markdown and not as_json:
        typer.echo(render_diff_markdown(summary))
    else:
        typer.echo(json.dumps(summary, indent=2, allow_nan=False))
    if symmetric or fail_on_disagreement:
        if summary.get("any_disagreement") or (
            fail_on_out_of_scope and summary.get("diff_status") == "OUT_OF_SCOPE"
        ):
            raise typer.Exit(code=1)
    elif (
        summary.get("any_regression")
        or (fail_on_divergence and summary.get("diverged"))
        or (fail_on_out_of_scope and summary.get("diff_status") == "OUT_OF_SCOPE")
    ):
        raise typer.Exit(code=1)


@app.command()
def inspect(
    sparam: Annotated[
        Path | None, typer.Argument(help="Touchstone (.sNp) file to inspect.")
    ] = None,
    init_contract: Annotated[
        bool, typer.Option("--init", help="Generate a starter rf-contract.yaml from file.")
    ] = False,
    from_prior: Annotated[
        Path | None,
        typer.Option(
            "--from-prior", help="Bootstrap contract draft from neutral spec_targets.json."
        ),
    ] = None,
    output: Annotated[
        Path, typer.Option("-o", "--output", help="Destination YAML path when using --init.")
    ] = Path("rf-contract.yaml"),
    force: Annotated[
        bool, typer.Option("--force", help="Overwrite existing YAML when using --init.")
    ] = False,
) -> None:
    """Inspect a Touchstone file or bootstrap a contract draft from spec_targets.json."""
    if from_prior is not None:
        if init_contract and output.exists() and not force:
            typer.echo(f"Refusing to overwrite existing file: {output} (pass --force).", err=True)
            raise typer.Exit(code=3)
        try:
            doc = build_contract_from_prior(from_prior, out_yaml=output if init_contract else None)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            typer.echo(f"Prior input error: {exc}", err=True)
            raise typer.Exit(code=3) from exc
        if init_contract:
            typer.echo(f"Generated prior-assisted contract draft at {output}")
        else:
            typer.echo(json.dumps(doc, indent=2, allow_nan=False))
        return

    if sparam is None:
        typer.echo("Provide a Touchstone file path or --from-prior <spec_targets.json>.", err=True)
        raise typer.Exit(code=3)

    try:
        net = load_touchstone(sparam)
    except TouchstoneLoadError as exc:
        typer.echo(f"Input error: {exc}", err=True)
        raise typer.Exit(code=3) from exc

    from rfauto_contract.core.ports import detect_input_port, select_dominant_transmission_pair
    from rfauto_contract.core.renorm import needs_renormalization, renormalize_network
    from rfauto_contract.reporters.charts import _safe_float

    p_in = detect_input_port(net) if net.n_ports >= 3 else 0
    dom_out, dom_in = select_dominant_transmission_pair(net, p_in)

    f_finite = net.freq_hz[np.isfinite(net.freq_hz)]
    if f_finite.size >= 1:
        f_lo_ghz = float(np.min(f_finite) / 1e9)
        f_hi_ghz = float(np.max(f_finite) / 1e9)
    else:
        f_lo_ghz, f_hi_ghz = 0.0, 0.0
    s11_db = 20.0 * np.log10(np.maximum(np.abs(net.s[:, 0, 0]), 1e-15))
    s11_fin = s11_db[np.isfinite(s11_db)]
    info: dict[str, Any] = {
        "file": str(net.source_path),
        "n_ports": net.n_ports,
        "n_freqs": net.n_freqs,
        "f_min_ghz": _safe_float(f_lo_ghz, 6),
        "f_max_ghz": _safe_float(f_hi_ghz, 6),
        "s11_max_db": _safe_float(float(np.max(s11_fin)), 2) if s11_fin.size else None,
        "s11_min_db": _safe_float(float(np.min(s11_fin)), 2) if s11_fin.size else None,
        "z0_real_ohm": [_safe_float(float(z.real), 3) for z in net.z0_matrix()[0]],
    }
    if net.port_names:
        info["port_names"] = list(net.port_names)
    if net.is_renormalized is False:
        info["is_renormalized"] = False
    if net.n_ports >= 2:
        s21_db = 20.0 * np.log10(np.maximum(np.abs(net.s[:, 1, 0]), 1e-15))
        s21_fin = s21_db[np.isfinite(s21_db)]
        info["s21_max_db"] = _safe_float(float(np.max(s21_fin)), 2) if s21_fin.size else None
        info["s21_min_db"] = _safe_float(float(np.min(s21_fin)), 2) if s21_fin.size else None
    if p_in != 0:
        info["detected_input_port"] = p_in + 1
        info["dominant_tx_pair"] = f"S{dom_out + 1}{dom_in + 1}"
        pin_db = 20.0 * np.log10(np.maximum(np.abs(net.s[:, p_in, p_in]), 1e-15))
        pin_fin = pin_db[np.isfinite(pin_db)]
        tx_db = 20.0 * np.log10(np.maximum(np.abs(net.s[:, dom_out, dom_in]), 1e-15))
        tx_fin = tx_db[np.isfinite(tx_db)]
        info["input_match_max_db"] = (
            _safe_float(float(np.max(pin_fin)), 2) if pin_fin.size else None
        )
        info["dominant_tx_min_db"] = (
            _safe_float(float(np.min(tx_fin)), 2) if tx_fin.size else None
        )

    if not init_contract:
        typer.echo(json.dumps(info, indent=2, allow_nan=False))
        return

    if output.exists() and not force:
        typer.echo(f"Refusing to overwrite existing file: {output} (pass --force).", err=True)
        raise typer.Exit(code=3)
    if not net.is_finite:
        typer.echo(
            "Cannot bootstrap contract from non-finite S-parameters (run 'diagnose' first).",
            err=True,
        )
        raise typer.Exit(code=3)

    # Match ContractRunner's 50 Ohm renormalization so healthy R!=50 or TS 2.1 files pass.
    eval_net = net
    if needs_renormalization(net.z0_matrix(), 50.0):
        try:
            eval_net = renormalize_network(net, z_ref=50.0)
        except ValueError as exc:
            typer.echo(f"Renormalization error during --init: {exc}", err=True)
            raise typer.Exit(code=3) from exc

    eval_match_db = 20.0 * np.log10(np.maximum(np.abs(eval_net.s[:, p_in, p_in]), 1e-15))
    if not np.all(np.isfinite(eval_match_db)):
        typer.echo(
            f"Cannot bootstrap contract: renormalized S{p_in + 1}{p_in + 1} "
            "contains non-finite values.",
            err=True,
        )
        raise typer.Exit(code=3)

    f_band_lo = f_lo_ghz
    f_band_hi = f_hi_ghz if f_hi_ghz > f_lo_ghz else (f_lo_ghz * 1.0001 if f_lo_ghz > 0 else 1e-6)
    band_strs = [f"{f_band_lo:.10g} GHz", f"{f_band_hi:.10g} GHz"]
    if band_strs[0] == band_strs[1]:
        f_band_hi = f_band_lo + max(abs(f_band_lo) * 1e-6, 1e-6)
        band_strs[1] = f"{f_band_hi:.10g} GHz"

    try:
        rel_sp = os.path.relpath(sparam.resolve(), output.resolve().parent).replace("\\", "/")
    except ValueError:
        rel_sp = str(sparam.resolve())
    match_p = p_in + 1
    specs: list[dict[str, object]] = [
        {
            "id": f"port{match_p}_match",
            "metric": "s_db",
            "port_out": match_p,
            "port_in": match_p,
            "band": band_strs,
            "op": "<=",
            "limit": f"{float(np.max(eval_match_db)) + 1.0:.2f} dB",
        }
    ]
    if eval_net.n_ports >= 2:
        tx_out, tx_in = (dom_out, dom_in) if p_in != 0 else (1, 0)
        eval_tx_db = 20.0 * np.log10(np.maximum(np.abs(eval_net.s[:, tx_out, tx_in]), 1e-15))
        if np.all(np.isfinite(eval_tx_db)):
            specs.append(
                {
                    "id": "insertion_loss",
                    "metric": "s_db",
                    "port_out": tx_out + 1,
                    "port_in": tx_in + 1,
                    "band": band_strs,
                    "op": ">=",
                    "limit": f"{float(np.min(eval_tx_db)) - 1.0:.2f} dB",
                }
            )
    doc = {
        "schema_version": "0.1",
        "name": f"Contract for {sparam.stem}",
        "device": {
            "passive": True,
            "reciprocal": True,
            "linear_small_signal": True,
            "num_ports": net.n_ports,
            "topology_class": "generic",
            "artifact_origin": "em_simulation",
        },
        "artifacts": {"nominal": rel_sp},
        "specs": specs,
        "forensics": {
            "check_passivity": True,
            "check_reciprocity": net.n_ports >= 2,
            "check_causality": True,
            "causality_mode": "warn",
            "check_undersampling": True,
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True), encoding="utf-8")
    typer.echo(f"Generated contract draft at {output}")


@app.command()
def lock(
    contract: Annotated[Path, typer.Argument(help="Path to rf-contract.yaml.")],
    verify: Annotated[
        bool, typer.Option("--verify", help="Verify contract against existing lock file.")
    ] = False,
    lock_file: Annotated[
        Path | None, typer.Option("--lock-file", help="Optional explicit lock file path.")
    ] = None,
) -> None:
    """Create or verify a SHA-256 tamper-detection lock file for a frozen contract."""
    if not contract.exists():
        typer.echo(f"Contract file not found: {contract}", err=True)
        raise typer.Exit(code=3)
    if verify:
        ok, msg = verify_contract_lock(contract, lock_file)
        typer.echo(msg, err=not ok)
        if not ok:
            raise typer.Exit(code=2)
    else:
        out_path = write_contract_lock(contract, lock_file)
        typer.echo(f"Wrote SHA-256 lock file: {out_path}")


@app.command("self-test")
def self_test() -> None:
    """Run built-in positive/negative control checks proving the judge is calibrated."""
    from rfauto_contract.services.self_test import run_referee_self_test

    res = run_referee_self_test()
    ok = bool(res["passed"])
    cnt = int(res["passed_count"])
    tot = int(res["total_count"])
    typer.echo(f"rf-contract self-test: {'PASS' if ok else 'FAIL'} ({cnt}/{tot} controls)")
    if not ok:
        raise typer.Exit(code=2)


@app.command("validate-suite")
def validate_suite_cmd(
    suite_path: Annotated[
        Path, typer.Argument(help="Directory of task card YAMLs or single YAML.")
    ],
    strict: Annotated[
        bool, typer.Option("--strict", help="Treat metadata/Tier-3 warnings as fail.")
    ] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Batch-validate benchmark task card YAMLs and block physically impossible problems."""
    try:
        rep = run_validate_suite(suite_path, strict=strict)
    except FileNotFoundError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=3) from exc

    if as_json:
        typer.echo(json.dumps(rep.to_dict(), indent=2))
    else:
        typer.echo(
            f"Suite validation: {rep.passed}/{rep.total} PASS, "
            f"{rep.warnings} WARN, {rep.failed} FAIL (strict={rep.strict})"
        )
        for item in rep.items:
            tag = item.status.value
            tid = item.task_id or item.path.name
            typer.echo(f"  [{tag}] {tid} ({item.path})")
            for issue in item.issues:
                typer.echo(f"      - {issue}")

    if not rep.ok:
        raise typer.Exit(code=2 if any(i.exit_code == 2 for i in rep.items) else 1)


@app.command("score-runs")
def score_runs_cmd(
    runs_dir: Annotated[
        Path, typer.Argument(help="Directory containing benchmark run JSON files.")
    ],
    k: Annotated[
        str, typer.Option("--k", help="Comma-separated k values for Pass@k / Pass^k.")
    ] = "1,5",
    cutoff: Annotated[
        str | None, typer.Option("--cutoff", help="Optional model cutoff YYYY-MM-DD.")
    ] = None,
    out: Annotated[
        Path | None, typer.Option("--out", help="Write leaderboard JSON to this path.")
    ] = None,
) -> None:
    """Aggregate multi-attempt benchmark run JSONs into Pass@k / Pass^k leaderboard."""
    try:
        k_values = [int(x.strip()) for x in k.split(",") if x.strip()]
        if not k_values or any(v <= 0 for v in k_values):
            raise ValueError("k values must be positive integers.")
        board = score_runs_dir(runs_dir, k_values=k_values, model_cutoff_date=cutoff)
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        typer.echo(f"Scoring error: {exc}", err=True)
        raise typer.Exit(code=3) from exc

    payload = json.dumps(board, indent=2)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(payload, encoding="utf-8")
        typer.echo(f"Wrote leaderboard to {out}", err=True)
    else:
        typer.echo(payload)


@app.command("diff-reports")
def diff_reports_cmd(
    base_json: Annotated[Path, typer.Argument(help="Baseline ContractReport JSON file.")],
    head_json: Annotated[Path, typer.Argument(help="Candidate ContractReport JSON file.")],
    markdown: Annotated[
        bool, typer.Option("--markdown", help="Emit PR-friendly 4-layer Markdown card.")
    ] = False,
) -> None:
    """Compare two ContractReport JSON files for margin and corner-yield regressions."""
    try:
        base_doc = json.loads(read_text_auto(base_json))
        head_doc = json.loads(read_text_auto(head_json))
        if not isinstance(base_doc, dict) or not isinstance(head_doc, dict):
            raise ValueError("Both report JSON files must contain top-level JSON objects.")
    except (OSError, UnicodeDecodeError, ValueError, json.JSONDecodeError) as exc:
        typer.echo(f"Report input error: {exc}", err=True)
        raise typer.Exit(code=3) from exc
    summary = diff_reports(base_doc, head_doc)
    if markdown:
        typer.echo(render_report_diff_markdown(summary))
    else:
        typer.echo(json.dumps(summary, indent=2))
    if summary.get("any_regression"):
        raise typer.Exit(code=1)


@app.command()
def diagnose(
    sparam: Annotated[Path, typer.Argument(help="Touchstone (.sNp / .ts) file to X-ray.")],
    origin: Annotated[
        str,
        typer.Option("--origin", help="Data origin: em_simulation or vna_measurement."),
    ] = "em_simulation",
    eps_eff: Annotated[
        float | None,
        typer.Option("--eps-eff", help="Effective permittivity for TDR mm fault localization."),
    ] = None,
    stability: Annotated[
        bool,
        typer.Option(
            "--stability",
            help="Include full stability analysis (K/B1/mu/circles/MAG/MSG).",
        ),
    ] = False,
    z_ref_ohm: Annotated[
        float | None,
        typer.Option("--z-ref", help="Optional target reference impedance (Ohm) to renormalize."),
    ] = None,
    diff_pairs: Annotated[
        str | None,
        typer.Option(
            "--diff-pairs",
            help='Optional differential port pairs, e.g. "1,2;3,4" or JSON [[1,2],[3,4]].',
        ),
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Emit structured JSON summary.")] = False,
    html_out: Annotated[
        Path | None,
        typer.Option("--html", help="Optional path to write full interactive HTML dashboard."),
    ] = None,
    cert: Annotated[
        Path | None,
        typer.Option("--cert", help="Optional solver accuracy_certificate.json."),
    ] = None,
    kb_home: Annotated[
        Path | None,
        typer.Option("--kb-home", help="Optional design-kb home for read-only failure notes."),
    ] = None,
    rfpack_out: Annotated[
        Path | None,
        typer.Option("--rfpack-out", help="Optional output path for .rfpack.zip bundle."),
    ] = None,
    strict: Annotated[
        bool,
        typer.Option(
            "--strict",
            help="Exit 1 on any warning or forensic failure (exit 2 on corrupt/hard violation).",
        ),
    ] = False,
) -> None:
    """Zero-YAML instant RF X-Ray triage for any Touchstone (.sNp / .ts) file."""
    from rfauto_contract.core.renorm import renormalize_network

    parsed_pairs: list[tuple[int, int]] | None = None
    if diff_pairs is not None:
        try:
            parsed_pairs = _parse_diff_pairs(diff_pairs)
        except Exception as exc:
            typer.echo(f"Invalid --diff-pairs: {exc}", err=True)
            raise typer.Exit(code=3) from exc

    try:
        net = load_touchstone(sparam)
    except TouchstoneLoadError as exc:
        typer.echo(f"Input error: {exc}", err=True)
        raise typer.Exit(code=3) from exc

    if z_ref_ohm is not None:
        try:
            net = renormalize_network(net, z_ref=float(z_ref_ohm))
        except ValueError as exc:
            typer.echo(f"Diagnose input error: {exc}", err=True)
            raise typer.Exit(code=3) from exc

    cert_doc = _load_json_dict(cert, "Certificate") if cert is not None else None
    ts_sha = hashlib.sha256(sparam.read_bytes()).hexdigest() if sparam.is_file() else None
    try:
        report = diagnose_network(
            net,
            origin=origin,
            name=sparam.name,
            eps_eff=eps_eff,
            include_stability=stability,
            differential_pairs=parsed_pairs,
        )
    except ValueError as exc:
        typer.echo(f"Diagnose input error: {exc}", err=True)
        raise typer.Exit(code=3) from exc
    if z_ref_ohm is not None:
        report.metadata["z_ref_ohm"] = float(z_ref_ohm)
    if ts_sha is not None:
        report.metadata["touchstone_sha256"] = ts_sha
    if cert_doc is not None:
        report.metadata["accuracy_certificate"] = cert_doc
    kb_notes = _query_kb_notes_optional(
        kb_home, list(report.metadata.get("root_causes") or []), limit=3
    )
    if kb_notes:
        report.metadata["kb_notes"] = kb_notes

    active_summary = report.metadata.get("active_summary")
    if html_out is not None:
        html_out.parent.mkdir(parents=True, exist_ok=True)
        html_out.write_text(
            SingleFileHtmlReporter().render(
                report,
                svg_plot=render_mask_svg(net, include_xmlns=False),
                smith_svg=render_smith_svg(net, include_xmlns=False),
                tdr_svg=render_tdr_svg(net, include_xmlns=False),
                nominal=net,
                touchstone_sha256=ts_sha,
                touchstone_name=sparam.name,
                accuracy_certificate=cert_doc,
                kb_notes=kb_notes or None,
            ),
            encoding="utf-8",
        )
        typer.echo(f"Wrote X-Ray HTML dashboard to {html_out}", err=True)

    if rfpack_out is not None:
        kb_prov = {"notes": kb_notes} if kb_notes else None
        out_bundle = export_rfpack(
            rfpack_out,
            sparam,
            accuracy_certificate=cert_doc,
            contract_report=report.model_dump(mode="json"),
            kb_provenance=kb_prov,
        )
        typer.echo(f"Wrote RFPack bundle to {out_bundle}", err=True)

    if as_json:
        typer.echo(report.model_dump_json(indent=2))
    else:
        typer.echo(RichCliReporter().render(report))
        if active_summary is not None:
            typer.echo(f"2-Port Summary: {json.dumps(active_summary)}")

    if report.exit_code != 0:
        raise typer.Exit(code=report.exit_code)
    if strict and (not report.forensics_clean or report.overall_status.value in ("WARN", "FAIL")):
        raise typer.Exit(code=1)


@app.command()
def feasibility(
    f_ghz: Annotated[float, typer.Option("--f-ghz", help="Center frequency in GHz.")],
    bw_frac: Annotated[float, typer.Option("--bw-frac", help="Fractional bandwidth (0..1.5).")],
    er: Annotated[float | None, typer.Option("--er", help="Optional substrate er >= 1.")] = None,
    loss_budget_db: Annotated[
        float | None, typer.Option("--loss-budget-db", help="Optional insertion-loss budget in dB.")
    ] = None,
    prior_points_file: Annotated[
        Path | None,
        typer.Option("--prior-points", help="Optional spec_targets.json for prior overlay."),
    ] = None,
    out: Annotated[
        Path | None, typer.Option("--out", help="Write feasibility map JSON.")
    ] = None,
    html_out: Annotated[
        Path | None, typer.Option("--html", help="Write zero-CDN SVG radar HTML report.")
    ] = None,
) -> None:
    """Compute a deterministic pre-flight RF physical feasibility map across 4 bounds."""
    prior_points: list[dict[str, Any]] | None = None
    if prior_points_file is not None:
        prior_doc = _load_json_dict(prior_points_file, "Prior points")
        for key in ("prior_points", "targets", "pareto_points"):
            raw_pts = prior_doc.get(key)
            if isinstance(raw_pts, list):
                prior_points = [dict(p) for p in raw_pts if isinstance(p, dict)]
                break
    try:
        result = compute_feasibility_map(
            f_ghz=f_ghz,
            bw_frac=bw_frac,
            er=er,
            loss_budget_db=loss_budget_db,
            prior_points=prior_points,
        )
    except ValueError as exc:
        typer.echo(f"Feasibility input error: {exc}", err=True)
        raise typer.Exit(code=3) from exc

    rendered = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(rendered + "\n", encoding="utf-8")
        typer.echo(f"Wrote feasibility map JSON to {out}", err=True)
    if html_out is not None:
        html_out.parent.mkdir(parents=True, exist_ok=True)
        html_out.write_text(render_feasibility_html(result), encoding="utf-8")
        typer.echo(f"Wrote feasibility radar HTML to {html_out}", err=True)
    if out is None:
        typer.echo(rendered)


@app.command("rfpack-inspect")
def rfpack_inspect(
    bundle: Annotated[Path, typer.Argument(help="Path to neutral .rfpack.zip bundle.")],
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON summary.")] = False,
    html_out: Annotated[
        Path | None, typer.Option("--html", help="Optional standalone HTML report output path.")
    ] = None,
) -> None:
    """Validate and inspect a neutral RFAuto Portable Bundle (.rfpack.zip)."""
    try:
        loaded = load_rfpack(bundle)
    except (
        FileNotFoundError,
        zipfile.BadZipFile,
        OSError,
        ValueError,
        json.JSONDecodeError,
    ) as exc:
        typer.echo(f"RFPack error: {exc}", err=True)
        raise typer.Exit(code=3) from exc

    from rfauto_contract.core.enums import CheckStatus

    payloads: dict[str, Any] = loaded["payloads"]
    embedded_cr = payloads.get("contract_report")
    embedded_cr_status: str | None = (
        str(embedded_cr.get("overall_status"))
        if isinstance(embedded_cr, dict) and embedded_cr.get("overall_status") is not None
        else None
    )
    suffix = Path(loaded["touchstone_name"]).suffix or ".s2p"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
        tf.write(loaded["touchstone_bytes"])
        tmp_ts = Path(tf.name)
    try:
        net = load_touchstone(tmp_ts)
        rep = ContractRunner().run_rfpack(bundle)
        if html_out is not None:
            html_out.parent.mkdir(parents=True, exist_ok=True)
            reporter = SingleFileHtmlReporter()
            html_out.write_text(
                reporter.render(
                    rep,
                    nominal=net,
                    touchstone_sha256=loaded["touchstone_sha256"],
                    touchstone_name=loaded["touchstone_name"],
                    accuracy_certificate=payloads.get("accuracy_certificate")
                    if isinstance(payloads.get("accuracy_certificate"), dict)
                    else None,
                    extra_payloads=payloads,
                    svg_plot=render_mask_svg(net, include_xmlns=False, use_css_tokens=True),
                    smith_svg=render_smith_svg(net, include_xmlns=False, use_css_tokens=True),
                    tdr_svg=render_tdr_svg(net, include_xmlns=False, use_css_tokens=True),
                ),
                encoding="utf-8",
            )
            typer.echo(f"Wrote RFPack HTML report to {html_out}", err=True)
    except (
        TouchstoneLoadError,
        ContractLoadError,
        zipfile.BadZipFile,
        OSError,
        ValueError,
        KeyError,
        json.JSONDecodeError,
    ) as exc:
        typer.echo(f"RFPack error: {exc}", err=True)
        raise typer.Exit(code=3) from exc
    finally:
        tmp_ts.unlink(missing_ok=True)

    overall_exit = 0 if loaded["sha256_verified"] else 2
    if int(rep.exit_code) > overall_exit:
        overall_exit = int(rep.exit_code)
    overall_status = (
        "HARD_VIOLATION"
        if overall_exit == 2
        else rep.overall_status.value
    )
    warnings_list = [
        r.model_dump(mode="json") for r in rep.results if r.status == CheckStatus.WARN
    ]
    failures_list = [
        r.model_dump(mode="json")
        for r in rep.results
        if r.status in (CheckStatus.FAIL, CheckStatus.ERROR)
    ]
    summary: dict[str, Any] = {
        "valid": True,
        "manifest": loaded["manifest"],
        "touchstone_name": loaded["touchstone_name"],
        "touchstone_sha256": loaded["touchstone_sha256"],
        "sha256_verified": loaded["sha256_verified"],
        "payload_keys": sorted(payloads.keys()),
        "overall_status": overall_status,
        "exit_code": overall_exit,
        "forensics_clean": bool(rep.forensics_clean),
        "warnings": warnings_list,
        "failures": failures_list,
        "root_causes": list(rep.metadata.get("root_causes") or []),
    }
    if embedded_cr_status is not None:
        summary["embedded_contract_report_status"] = embedded_cr_status

    if as_json:
        typer.echo(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False))
    else:
        typer.echo(
            f"RFPack {overall_status}: {loaded['touchstone_name']} "
            f"(sha256={loaded['touchstone_sha256'][:16]}..., "
            f"files={', '.join(summary['payload_keys']) or 'none'})"
        )
        for item in failures_list:
            typer.echo(f"  [FAIL] {item['rule_id']}: {item['message']}")
        for item in warnings_list:
            typer.echo(f"  [WARN] {item['rule_id']}: {item['message']}")
    if overall_exit != 0:
        raise typer.Exit(code=overall_exit)


@app.command("fixture")
def fixture_cmd(
    artifact: Annotated[Path, typer.Argument(help="Touchstone / CITIfile / MDIF network file.")],
    mode: Annotated[
        str,
        typer.Option("--mode", help="Fixture audit mode: 2x-thru | 1x-reflect | 4n | deembed."),
    ] = "2x-thru",
    port: Annotated[int, typer.Option("--port", help="Port index for 1x-reflect mode.")] = 1,
    z_ref_ohm: Annotated[
        float, typer.Option("--z-ref", help="Reference impedance in Ohm.")
    ] = 50.0,
    eps_eff: Annotated[
        float | None,
        typer.Option("--eps-eff", help="Effective permittivity for TDR mm fault localization."),
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Run read-only IEEE Std 370 fixture & de-embedding quality forensics."""
    from rfauto_contract.checks.fixture_forensics import (
        check_deembed_quality,
        check_fixture_1x_reflect,
        check_fixture_2x_thru,
        check_fixture_4n,
    )
    from rfauto_contract.core.enums import CheckStatus, VerdictTier

    mode_key = mode.strip().lower()
    if mode_key not in ("2x-thru", "1x-reflect", "4n", "deembed"):
        typer.echo(
            f"Unsupported fixture mode: {mode!r} (expected 2x-thru|1x-reflect|4n|deembed)",
            err=True,
        )
        raise typer.Exit(code=3)
    try:
        net = load_touchstone(artifact)
    except (TouchstoneLoadError, ValueError, FileNotFoundError) as exc:
        typer.echo(f"Fixture load error: {exc}", err=True)
        raise typer.Exit(code=3) from exc

    try:
        if mode_key == "2x-thru":
            res = check_fixture_2x_thru(net, z_ref_ohm=z_ref_ohm, eps_eff=eps_eff)
        elif mode_key == "1x-reflect":
            res = check_fixture_1x_reflect(net, port=port, z_ref_ohm=z_ref_ohm, eps_eff=eps_eff)
        elif mode_key == "4n":
            res = check_fixture_4n(net, z_ref_ohm=z_ref_ohm)
        else:
            res = check_deembed_quality(net, z_ref_ohm=z_ref_ohm, eps_eff=eps_eff)
    except ValueError as exc:
        typer.echo(f"Fixture parameter error: {exc}", err=True)
        raise typer.Exit(code=3) from exc

    if as_json:
        typer.echo(json.dumps(res.model_dump(mode="json"), indent=2, allow_nan=False))
    else:
        typer.echo(f"{res.status.value}: {res.message}")
    if res.status == CheckStatus.FAIL:
        raise typer.Exit(code=2 if res.tier == VerdictTier.HARD_VIOLATION else 1)


@app.command()
def budget(
    link_yaml: Annotated[Path, typer.Argument(help="Path to cascaded link budget YAML.")],
    as_json: Annotated[
        bool, typer.Option("--json", help="Emit structured JSON link budget result.")
    ] = False,
    markdown: Annotated[
        bool, typer.Option("--markdown", help="Emit PR-friendly Markdown report.")
    ] = False,
    html_out: Annotated[
        Path | None,
        typer.Option("--html", help="Write zero-CDN cascade waterfall HTML report."),
    ] = None,
    emit_contracts_dir: Annotated[
        Path | None,
        typer.Option(
            "--emit-contracts-dir",
            help="Emit a validated schema_version='0.1' rf-contract.yaml per stage.",
        ),
    ] = None,
    force: Annotated[
        bool, typer.Option("--force", help="Overwrite existing output files if present.")
    ] = False,
    broadband: Annotated[
        bool,
        typer.Option(
            "--broadband",
            help="Also run broadband Redheffer star-product mismatch cascade (strict passivity).",
        ),
    ] = False,
) -> None:
    """Evaluate a cascaded RF link budget (Gain, NF, IIP3, IP1dB, SFDR, MDS, EVM, ADC).

    Tip: run `rfauto-contract schema --kind budget` for the JSON Schema or try
    `examples/link_budget_demo.yaml`.
    """
    try:
        spec = load_budget_file(link_yaml)
    except LinkBudgetLoadError as exc:
        typer.echo(f"Link budget error: {exc}", err=True)
        raise typer.Exit(code=3) from exc

    if html_out is not None and html_out.exists() and not force:
        typer.echo(f"Refusing to overwrite existing file: {html_out} (pass --force).", err=True)
        raise typer.Exit(code=3)

    if emit_contracts_dir is not None and emit_contracts_dir.exists() and not force:
        existing_yamls = list(emit_contracts_dir.glob("*.yaml"))
        if existing_yamls:
            typer.echo(
                f"Refusing to overwrite existing stage contracts in {emit_contracts_dir} "
                "(pass --force).",
                err=True,
            )
            raise typer.Exit(code=3)

    base_dir = link_yaml.resolve().parent
    try:
        res = evaluate_link_budget(spec, base_dir=base_dir)
    except LinkBudgetLoadError as exc:
        typer.echo(f"Link budget error: {exc}", err=True)
        raise typer.Exit(code=3) from exc

    bb_res: dict[str, Any] | None = None
    if broadband:
        from rfauto_contract.services.budget import evaluate_broadband_for_spec

        try:
            bb_res = evaluate_broadband_for_spec(spec, base_dir=base_dir)
        except (LinkBudgetLoadError, ValueError, FileNotFoundError) as exc:
            typer.echo(f"Broadband budget error: {exc}", err=True)
            raise typer.Exit(code=3) from exc

    if html_out is not None:
        html_out.parent.mkdir(parents=True, exist_ok=True)
        html_out.write_text(render_budget_html(res), encoding="utf-8")
        typer.echo(f"Wrote link budget HTML to {html_out}", err=True)

    if emit_contracts_dir is not None:
        written = emit_stage_contracts(res, emit_contracts_dir)
        typer.echo(f"Emitted {len(written)} stage contract(s) to {emit_contracts_dir}", err=True)

    eff_exit = int(res.exit_code)
    if bb_res is not None:
        eff_exit = max(eff_exit, int(bb_res.get("exit_code", 0)))

    if as_json:
        if bb_res is not None:
            payload = res.model_dump(mode="json")
            payload["broadband"] = bb_res
            payload["exit_code"] = eff_exit
            typer.echo(json.dumps(payload, indent=2, allow_nan=False))
        else:
            typer.echo(res.model_dump_json(indent=2))
    elif markdown:
        typer.echo(render_budget_markdown(res))
    else:
        bb_note = ""
        if bb_res is not None:
            bb_note = (
                f" | BB={bb_res.get('status')}"
                f"(ripple={bb_res.get('mismatch_ripple_pp_db', 'N/A')} dB)"
            )
        typer.echo(
            f"[rf-contract budget] {res.name}: {res.overall_status.value} "
            f"(exit {eff_exit}) | G={res.total_gain_db} dB | "
            f"NF={res.total_nf_db} dB | IIP3={res.total_iip3_dbm} dBm | "
            f"SFDR={res.sfdr_db} dB | Bottleneck={res.bottleneck_stage or 'none'}{bb_note}"
        )

    if eff_exit != 0:
        raise typer.Exit(code=eff_exit)


@app.command()
def rules(
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON catalog.")] = False,
) -> None:
    """List all 40 RF-Bounds rules and 29 declarative metrics."""
    summary = RuleCatalogService().summary()
    if as_json:
        typer.echo(json.dumps(summary, indent=2))
        return
    typer.echo(
        f"rfauto-contract v{summary['version']}: "
        f"{summary['bounds_count']} RF-Bounds "
        f"({summary['core_rf_count']} core_rf, {summary['rf_system_count']} rf_system), "
        f"{summary['metrics_count']} Metrics"
    )
    typer.echo("\nRF-Bounds:")
    for b in summary["bounds"]:
        aliases = ", ".join(b["aliases"])
        typer.echo(f"  - [{b['domain']}] {b['rule_id']} (aliases: {aliases})")
    typer.echo("\nMetrics:")
    for m in summary["metrics"]:
        typer.echo(f"  - {m['name']} [{m['category']}] ({m['units']})")


@app.command()
def schema(
    kind: Annotated[
        str,
        typer.Option(
            "--kind",
            help="Schema target: 'contract' (default), 'budget', or 'cam'.",
        ),
    ] = "contract",
    out: Annotated[Path | None, typer.Option("--out", help="Write JSON Schema to file.")] = None,
) -> None:
    """Emit the canonical zero-drift JSON Schema generated from Pydantic spec models."""
    kind_norm = kind.strip().lower()
    if kind_norm == "contract":
        payload = export_contract_json_schema()
    elif kind_norm == "budget":
        from rfauto_contract.services.budget import LinkBudgetSpec

        payload = LinkBudgetSpec.model_json_schema()
    elif kind_norm == "cam":
        from rfauto_contract.checks.cam_signoff import CamSignoffManifest

        payload = CamSignoffManifest.model_json_schema()
    else:
        typer.echo(
            f"Unsupported --kind {kind!r}; expected 'contract', 'budget', or 'cam'.",
            err=True,
        )
        raise typer.Exit(code=3)
    rendered = json.dumps(payload, indent=2)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(rendered + "\n", encoding="utf-8")
        typer.echo(f"Wrote JSON Schema ({kind_norm}) to {out}", err=True)
    else:
        typer.echo(rendered)


@app.command("batch-diagnose")
def batch_diagnose_cmd(
    directory: Annotated[Path, typer.Argument(help="Directory of Touchstone files.")],
    origin: Annotated[
        str, typer.Option("--origin", help="auto | em_simulation | vna_measurement")
    ] = "auto",
    workers: Annotated[int, typer.Option("--workers", help="Worker thread count.")] = 4,
    no_cache: Annotated[bool, typer.Option("--no-cache", help="Disable result cache.")] = False,
    out: Annotated[Path | None, typer.Option("--out", help="Optional JSON summary output.")] = None,
) -> None:
    """Run parallel content-cached X-Ray diagnosis across an entire Touchstone folder."""
    try:
        res = batch_diagnose_dir(
            directory, origin=origin, workers=workers, use_cache=not no_cache
        )
    except (FileNotFoundError, ValueError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=3) from exc
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=2), encoding="utf-8")
        typer.echo(f"Wrote batch summary to {out}", err=True)
    typer.echo(
        f"Batch diagnosis: {res['parsed_ok']}/{res['total_files']} parsed ok, "
        f"parse_err={res['parse_errors']}, runtime_err={res['runtime_errors']}, "
        f"passivity_pass={res['passivity_pass']}, "
        f"causality(pass/warn/oos/fail)="
        f"{res['causality_pass']}/{res['causality_warn']}/"
        f"{res['causality_oos']}/{res['causality_fail']}, "
        f"elapsed={res['elapsed_s']}s"
    )


@app.command()
def web(
    host: Annotated[str, typer.Option("--host", help="Bind host.")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", help="Bind port.")] = 8765,
    datasets: Annotated[
        Path, typer.Option("--datasets", help="Touchstone dataset library directory.")
    ] = Path("datasets/real_world"),
) -> None:
    """Alias for `serve`: launch the local RF Engineering Web Workbench."""
    from rfauto_contract.web.server import serve_workbench

    serve_workbench(host=host, port=port, datasets_dir=datasets)


@app.command("mutate-task")
def mutate_task_cmd(
    prototype: Annotated[
        str,
        typer.Argument(help="bandpass_filter | matching_rc | small_antenna | lna_stage"),
    ],
    count: Annotated[int, typer.Option("--count", help="Number of task cards to generate.")] = 5,
    seed: Annotated[int, typer.Option("--seed", help="Deterministic RNG seed.")] = 42,
    out_dir: Annotated[
        Path, typer.Option("--out-dir", help="Directory to write generated YAML task cards.")
    ] = Path("rf_reports/mutated_tasks"),
) -> None:
    """Generate anti-contamination L1 RF task cards pre-screened by RF-Bounds."""
    try:
        items = mutate_l1_tasks(prototype, count=count, seed=seed, out_dir=out_dir)
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=3) from exc
    typer.echo(f"Generated {len(items)} feasible L1 task cards in {out_dir}")


@app.command("si-pi")
def si_pi_cmd(
    channel: Annotated[Path, typer.Argument(help="Touchstone .s2p/.s4p or SPICE .subckt file.")],
    bit_rate_gbps: Annotated[
        float, typer.Option("--bit-rate-gbps", help="Bit rate (Gbps).")
    ] = 10.0,
    modulation: Annotated[
        str, typer.Option("--modulation", help="Modulation: nrz | pam4.")
    ] = "nrz",
    v_swing_v: Annotated[float, typer.Option("--v-swing-v", help="Tx swing (Vpp).")] = 1.0,
    ctle_boost_db: Annotated[
        float, typer.Option("--ctle-boost-db", help="Optional CTLE boost at Nyquist (dB).")
    ] = 0.0,
    dfe_taps: Annotated[int, typer.Option("--dfe-taps", help="Optional Rx DFE tap count.")] = 0,
    min_eye_height_mv: Annotated[
        float, typer.Option("--min-eye-height-mv", help="Minimum eye height (mV).")
    ] = 100.0,
    min_eye_width_ui: Annotated[
        float, typer.Option("--min-eye-width-ui", help="Minimum eye width (UI).")
    ] = 0.35,
    min_com_db: Annotated[
        float | None, typer.Option("--min-com-db", help="Optional minimum PAM4/NRZ COM (dB).")
    ] = None,
    min_erl_db: Annotated[
        float | None, typer.Option("--min-erl-db", help="Optional minimum ERL (dB).")
    ] = None,
    optimize_eq: Annotated[
        bool,
        typer.Option("--optimize-eq", help="Enable deterministic CTLE/FFE/DFE EQ optimization."),
    ] = False,
    fext: Annotated[
        list[Path] | None,
        typer.Option("--fext", help="Optional FEXT aggressor Touchstone path (repeatable)."),
    ] = None,
    next_aggressor: Annotated[
        list[Path] | None,
        typer.Option("--next", help="Optional NEXT aggressor Touchstone path (repeatable)."),
    ] = None,
    diff_pairs: Annotated[
        str | None,
        typer.Option(
            "--diff-pairs",
            help='Optional differential port pairs, e.g. "1,2;3,4" or JSON [[1,2],[3,4]].',
        ),
    ] = None,
    out: Annotated[
        Path | None, typer.Option("--out", help="Optional si_pi_com JSON output path.")
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Run read-only SI/PI transient eye & simplified analytical COM/ERL signoff."""
    from typing import Literal, cast

    from rfauto_contract.checks.si_pi_channel import SiPiChannelSpec, evaluate_si_pi_channel
    from rfauto_contract.core.enums import CheckStatus, VerdictTier

    mod_low = modulation.strip().lower()
    if mod_low not in ("nrz", "pam4"):
        typer.echo(f"Unsupported modulation: {modulation!r} (expected nrz|pam4)", err=True)
        raise typer.Exit(code=3)
    parsed_pairs: list[tuple[int, int]] | None = None
    if diff_pairs is not None:
        try:
            parsed_pairs = _parse_diff_pairs(diff_pairs)
        except Exception as exc:
            typer.echo(f"Invalid --diff-pairs: {exc}", err=True)
            raise typer.Exit(code=3) from exc
    try:
        spec_kw: dict[str, Any] = {
            "bit_rate_gbps": bit_rate_gbps,
            "modulation": cast(Literal["nrz", "pam4"], mod_low),
            "v_swing_v": v_swing_v,
            "ctle_boost_db": ctle_boost_db,
            "dfe_taps": dfe_taps,
            "min_eye_height_mv": min_eye_height_mv,
            "min_eye_width_ui": min_eye_width_ui,
            "min_com_db": min_com_db,
            "min_erl_db": min_erl_db,
            "optimize_eq": optimize_eq,
        }
        if parsed_pairs is not None:
            spec_kw["diff_pairs"] = parsed_pairs
        spec = SiPiChannelSpec(**spec_kw)
        res = evaluate_si_pi_channel(
            channel,
            spec,
            fext_aggressors=list(fext) if fext else None,
            next_aggressors=list(next_aggressor) if next_aggressor else None,
        )
    except Exception as exc:
        typer.echo(f"SI/PI error: {exc}", err=True)
        raise typer.Exit(code=3) from exc
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(res.details, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    if as_json:
        typer.echo(json.dumps(res.model_dump(mode="json"), indent=2, allow_nan=False))
    else:
        typer.echo(f"{res.status.value}: {res.message}")
    if res.status == CheckStatus.FAIL:
        raise typer.Exit(code=2 if res.tier == VerdictTier.HARD_VIOLATION else 1)


@app.command("pdn")
def pdn_cmd(
    artifact: Annotated[Path, typer.Argument(help="1-port or 2-port Touchstone .sNp file.")],
    vdd_v: Annotated[float | None, typer.Option("--vdd-v", help="Rail supply voltage (V).")] = None,
    ripple_frac: Annotated[
        float, typer.Option("--ripple-frac", help="Allowed ripple fraction (0..1).")
    ] = 0.03,
    delta_i_max_a: Annotated[
        float | None, typer.Option("--delta-i-max-a", help="Max transient current step (A).")
    ] = None,
    mode: Annotated[
        str, typer.Option("--mode", help="auto | z11 | shunt_thru_z21.")
    ] = "auto",
    out: Annotated[
        Path | None, typer.Option("--out", help="Optional pdn_signoff JSON output path.")
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Run read-only PDN target impedance & anti-resonance signoff."""
    from typing import Literal, cast

    from rfauto_contract.checks.pdn_signoff import PdnSignoffSpec, evaluate_pdn_signoff
    from rfauto_contract.core.enums import CheckStatus, VerdictTier

    mode_low = mode.strip().lower()
    if mode_low not in ("auto", "z11", "shunt_thru_z21"):
        typer.echo(f"Unsupported mode: {mode!r}", err=True)
        raise typer.Exit(code=3)
    try:
        spec = PdnSignoffSpec(
            vdd_v=vdd_v,
            ripple_frac=ripple_frac,
            delta_i_max_a=delta_i_max_a,
            mode=cast(Literal["auto", "z11", "shunt_thru_z21"], mode_low),
        )
        res = evaluate_pdn_signoff(artifact, spec)
    except Exception as exc:
        typer.echo(f"PDN error: {exc}", err=True)
        raise typer.Exit(code=3) from exc
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(res.details, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    if as_json:
        typer.echo(json.dumps(res.model_dump(mode="json"), indent=2, allow_nan=False))
    else:
        typer.echo(f"{res.status.value}: {res.message}")
    if res.tier == VerdictTier.HARD_VIOLATION and res.status == CheckStatus.FAIL:
        raise typer.Exit(code=2)
    if res.status == CheckStatus.FAIL:
        raise typer.Exit(code=1)


@app.command("spurious")
def spurious_cmd(
    f_rf_min_ghz: Annotated[float, typer.Option("--f-rf-min-ghz", help="RF min freq (GHz).")],
    f_rf_max_ghz: Annotated[float, typer.Option("--f-rf-max-ghz", help="RF max freq (GHz).")],
    f_if_min_ghz: Annotated[float, typer.Option("--f-if-min-ghz", help="IF min freq (GHz).")],
    f_if_max_ghz: Annotated[float, typer.Option("--f-if-max-ghz", help="IF max freq (GHz).")],
    f_lo_min_ghz: Annotated[
        float | None, typer.Option("--f-lo-min-ghz", help="Optional explicit LO min freq (GHz).")
    ] = None,
    f_lo_max_ghz: Annotated[
        float | None, typer.Option("--f-lo-max-ghz", help="Optional explicit LO max freq (GHz).")
    ] = None,
    injection: Annotated[
        str, typer.Option("--injection", help="auto | high_side | low_side.")
    ] = "auto",
    mode: Annotated[
        str, typer.Option("--mode", help="downconvert | upconvert.")
    ] = "downconvert",
    max_m: Annotated[int, typer.Option("--max-m", help="Max LO harmonic order m.")] = 5,
    max_n: Annotated[int, typer.Option("--max-n", help="Max RF harmonic order n.")] = 5,
    guard_band_mhz: Annotated[
        float, typer.Option("--guard-band-mhz", help="IF guard band margin (MHz).")
    ] = 0.0,
    target_sfdr_dbc: Annotated[
        float, typer.Option("--target-sfdr-dbc", help="Target SFDR (dBc).")
    ] = 55.0,
    spur_table_dbc: Annotated[
        str | None,
        typer.Option(
            "--spur-table-dbc",
            help='Optional JSON string or path overriding spur table, e.g. \'{"2x2": -50}\'.',
        ),
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Enumerate mixer spurious products (m*f_LO +/- n*f_RF) via interval arithmetic."""
    from typing import Literal, cast

    from rfauto_contract.services.spurious_plan import SpuriousPlanSpec, evaluate_spurious_plan

    inj_low = injection.strip().lower()
    if inj_low not in ("auto", "high_side", "low_side"):
        typer.echo(f"Unsupported injection: {injection!r}", err=True)
        raise typer.Exit(code=3)
    mode_low = mode.strip().lower()
    if mode_low not in ("downconvert", "upconvert"):
        typer.echo(f"Unsupported mode: {mode!r}", err=True)
        raise typer.Exit(code=3)
    table_override: dict[str, float] | None = None
    if spur_table_dbc is not None:
        try:
            raw_p = Path(spur_table_dbc)
            raw_txt = raw_p.read_text(encoding="utf-8") if raw_p.is_file() else spur_table_dbc
            parsed_tbl = json.loads(raw_txt)
            if not isinstance(parsed_tbl, dict):
                raise ValueError("--spur-table-dbc must decode to a JSON object.")
            table_override = {str(k): float(v) for k, v in parsed_tbl.items()}
        except Exception as exc:
            typer.echo(f"Invalid --spur-table-dbc: {exc}", err=True)
            raise typer.Exit(code=3) from exc
    try:
        spec = SpuriousPlanSpec(
            f_rf_min_hz=f_rf_min_ghz * 1e9,
            f_rf_max_hz=f_rf_max_ghz * 1e9,
            f_if_min_hz=f_if_min_ghz * 1e9,
            f_if_max_hz=f_if_max_ghz * 1e9,
            f_lo_min_hz=(f_lo_min_ghz * 1e9) if f_lo_min_ghz is not None else None,
            f_lo_max_hz=(f_lo_max_ghz * 1e9) if f_lo_max_ghz is not None else None,
            injection=cast(Literal["high_side", "low_side", "auto"], inj_low),
            mode=cast(Literal["downconvert", "upconvert"], mode_low),
            max_m=max_m,
            max_n=max_n,
            guard_band_hz=guard_band_mhz * 1e6,
            target_sfdr_dbc=target_sfdr_dbc,
            spur_table_dbc=table_override,
        )
        res = evaluate_spurious_plan(spec)
    except Exception as exc:
        typer.echo(f"Spurious plan error: {exc}", err=True)
        raise typer.Exit(code=3) from exc
    if as_json:
        typer.echo(json.dumps(res, indent=2, allow_nan=False))
    else:
        best = res["recommended_injection"]
        plan = res["plans"][best]
        typer.echo(
            f"{res['status']}: recommended={best}, hits={plan['in_band_hit_count']}, "
            f"critical={plan['critical_hit_count']}, worst={plan['worst_spur_dbc']} dBc"
        )
    if res["status"] == "FAIL":
        raise typer.Exit(code=1)


@app.command("inject-fault")
def inject_fault_cmd(
    source: Annotated[Path, typer.Argument(help="Healthy source Touchstone (.sNp / .ts) file.")],
    fault: Annotated[
        str,
        typer.Option(
            "--fault",
            help=(
                "Fault type: non_passive | non_causal | fixture_deembed_error | "
                "reciprocity_break | mixed_mode_ref_mismatch | active_device_disguise | "
                "invalid_noise_data | undersampling_aliasing | intergrid_non_passive."
            ),
        ),
    ],
    out: Annotated[
        Path,
        typer.Option("--out", help="Output Touchstone path (must differ from source)."),
    ],
    manifest: Annotated[
        Path | None,
        typer.Option("--manifest", help="Optional output path for ground-truth manifest JSON."),
    ] = None,
    seed: Annotated[int, typer.Option("--seed", help="Deterministic RNG seed.")] = 42,
    param: Annotated[
        list[str] | None,
        typer.Option("--param", help="Repeatable key=value fault parameter override."),
    ] = None,
    fmt: Annotated[str, typer.Option("--fmt", help="Touchstone format: RI | MA | DB.")] = "RI",
    force: Annotated[bool, typer.Option("--force", help="Overwrite existing output file.")] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Emit manifest JSON to stdout.")] = False,
) -> None:
    """Deterministically inject a physical fault into a copy of a Touchstone file."""
    from rfauto_contract.forensics.fault_injector import inject_fault_file

    parsed_params: dict[str, Any] = {}
    for entry in param or []:
        if "=" not in entry:
            typer.echo(f"Invalid --param {entry!r}; expected key=value.", err=True)
            raise typer.Exit(code=3)
        k, v = entry.split("=", 1)
        try:
            parsed_params[k.strip()] = json.loads(v.strip())
        except json.JSONDecodeError:
            parsed_params[k.strip()] = v.strip()

    try:
        doc = inject_fault_file(
            source,
            fault,
            out,
            manifest_path=manifest,
            seed=seed,
            params=parsed_params or None,
            fmt=fmt,
            force=force,
        )
    except (TouchstoneLoadError, ValueError, FileExistsError, OSError) as exc:
        typer.echo(f"Fault injection error: {exc}", err=True)
        raise typer.Exit(code=3) from exc

    if as_json:
        typer.echo(json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=False))
    else:
        typer.echo(
            f"Injected {doc['fault_type']} -> {doc['output_path']} "
            f"(seed={doc['seed']}, flags={','.join(doc['expected_flags'])})"
        )


@app.command("stability")
def stability_cmd(
    sparam: Annotated[Path, typer.Argument(help="Touchstone (.sNp / .ts) file to analyze.")],
    band_low: Annotated[
        str | None, typer.Option("--band-low", help="Optional lower band edge (e.g. '2 GHz').")
    ] = None,
    band_high: Annotated[
        str | None, typer.Option("--band-high", help="Optional upper band edge (e.g. '6 GHz').")
    ] = None,
    require_unconditional: Annotated[
        bool,
        typer.Option("--require-unconditional", help="Exit 1 if not unconditionally stable."),
    ] = False,
    diff_pairs: Annotated[
        str | None,
        typer.Option(
            "--diff-pairs",
            help='Optional differential port pairs, e.g. "1,2;3,4" or JSON [[1,2],[3,4]].',
        ),
    ] = None,
    z_ref_ohm: Annotated[
        float, typer.Option("--z-ref", help="Reference impedance in Ohm.")
    ] = 50.0,
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Compute 2-port Rollett K/B1, Edwards-Sinsky mu1/mu2, circles, MAG/MSG or N-port check."""
    from rfauto_contract.bounds.stability_circles import compute_stability_analysis
    from rfauto_contract.core.units import parse_band_hz

    parsed_pairs: list[tuple[int, int]] | None = None
    if diff_pairs is not None:
        try:
            parsed_pairs = _parse_diff_pairs(diff_pairs)
        except Exception as exc:
            typer.echo(f"Invalid --diff-pairs: {exc}", err=True)
            raise typer.Exit(code=3) from exc

    try:
        net = load_touchstone(sparam)
        if (band_low is None) != (band_high is None):
            raise ValueError("Specify both --band-low and --band-high, or neither.")
        band_hz = (
            parse_band_hz((band_low, band_high))
            if (band_low is not None and band_high is not None)
            else None
        )
        res = compute_stability_analysis(
            net,
            band_hz=band_hz,
            require_unconditional=require_unconditional,
            differential_pairs=parsed_pairs,
            z_ref=z_ref_ohm,
        )
    except (TouchstoneLoadError, ValueError, FileNotFoundError) as exc:
        typer.echo(f"Stability error: {exc}", err=True)
        raise typer.Exit(code=3) from exc

    if as_json:
        typer.echo(json.dumps(res, indent=2, allow_nan=False))
    elif res["n_ports"] == 2:
        s = res["summary"]
        typer.echo(
            f"{res['status']}: uncond={res['unconditionally_stable']} "
            f"(min K={s['min_k']}, min B1={s['min_b1']}, min mu1={s['min_mu1']}, "
            f"min mu2={s['min_mu2']}, max MAG={s['max_mag_db']} dB, "
            f"max MSG={s['max_msg_db']} dB)"
        )
    else:
        typer.echo(
            f"{res['status']}: {res['n_ports']}-port sufficient passive stable="
            f"{res['sufficient_passive_stable']} (max sigma_max={res['max_sigma_max']})"
        )
    if res["status"] == "FAIL":
        raise typer.Exit(code=1)


@app.command("tdr")
def tdr_cmd(
    sparam: Annotated[Path, typer.Argument(help="Touchstone (.sNp / .ts) file for TDR audit.")],
    port: Annotated[int, typer.Option("--port", help="1-based port index.")] = 1,
    eps_eff: Annotated[
        float | None,
        typer.Option("--eps-eff", help="Effective permittivity for mm distance localization."),
    ] = None,
    z_ref_ohm: Annotated[
        float | None,
        typer.Option("--z-ref", help="Reference impedance in Ohm (defaults to port Z0)."),
    ] = None,
    method: Annotated[
        str,
        typer.Option(
            "--method",
            help="auto | hermitian_irfft | causal_windowed_tdr.",
        ),
    ] = "auto",
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Compute TDR impedance profile and millimeter-precision discontinuity localization."""
    from typing import Literal, cast

    from rfauto_contract.checks.time_domain import check_tdr_profile
    from rfauto_contract.core.enums import CheckStatus, VerdictTier

    m_low = method.strip().lower()
    if m_low not in ("auto", "hermitian_irfft", "causal_windowed_tdr"):
        typer.echo(f"Unsupported TDR method: {method!r}", err=True)
        raise typer.Exit(code=3)
    try:
        net = load_touchstone(sparam)
        res = check_tdr_profile(
            net,
            port=port,
            z_ref=z_ref_ohm,
            method=cast(
                Literal["auto", "hermitian_irfft", "causal_windowed_tdr"],
                m_low,
            ),
            eps_eff=eps_eff,
        )
    except (TouchstoneLoadError, ValueError, FileNotFoundError) as exc:
        typer.echo(f"TDR error: {exc}", err=True)
        raise typer.Exit(code=3) from exc

    if as_json:
        typer.echo(json.dumps(res.model_dump(mode="json"), indent=2, allow_nan=False))
    else:
        typer.echo(f"{res.status.value}: {res.message}")
    if res.status == CheckStatus.FAIL:
        raise typer.Exit(code=2 if res.tier == VerdictTier.HARD_VIOLATION else 1)


@app.command("batch-verify")
def batch_verify_cmd(
    files: Annotated[list[Path], typer.Argument(help="Touchstone (.sNp / .ts) files to verify.")],
    contract: Annotated[
        Path | None, typer.Option("--contract", help="Optional rf-contract.yaml.")
    ] = None,
    origin: Annotated[
        str, typer.Option("--origin", help="em_simulation | vna_measurement.")
    ] = "em_simulation",
    eps_eff: Annotated[
        float | None, typer.Option("--eps-eff", help="Optional eps_eff for TDR mm distance.")
    ] = None,
    stability: Annotated[
        bool, typer.Option("--stability", help="Include compact stability summary.")
    ] = False,
    workers: Annotated[int, typer.Option("--workers", help="Worker thread count.")] = 1,
    out: Annotated[Path | None, typer.Option("--out", help="Optional JSON output path.")] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = True,
) -> None:
    """Statelessly verify a batch of Touchstone networks with zero disk cache."""
    from rfauto_contract.services.batch_verify import verify_network_batch

    try:
        verdicts = verify_network_batch(
            files,
            contract=contract,
            origin=origin,
            include_stability=stability,
            eps_eff=eps_eff,
            max_workers=workers,
        )
    except (ContractLoadError, ValueError, FileNotFoundError) as exc:
        typer.echo(f"Batch verify error: {exc}", err=True)
        raise typer.Exit(code=3) from exc

    payload = {
        "count": len(verdicts),
        "passed": sum(1 for v in verdicts if v.get("ok")),
        "failed": sum(1 for v in verdicts if not v.get("ok")),
        "verdicts": verdicts,
    }
    rendered = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(rendered + "\n", encoding="utf-8")
        typer.echo(f"Wrote batch verification report to {out}", err=True)
    if as_json or out is None:
        typer.echo(rendered)
    worst_ec = max((int(v.get("exit_code", 0)) for v in verdicts), default=0)
    if worst_ec != 0:
        raise typer.Exit(code=worst_ec)


@app.command("filter-audit")
def filter_audit_cmd(
    sparam: Annotated[Path, typer.Argument(help="2-port filter Touchstone (.s2p / .ts) file.")],
    f0_ghz: Annotated[
        float | None, typer.Option("--f0-ghz", help="Optional center frequency in GHz.")
    ] = None,
    bw_ghz: Annotated[
        float | None, typer.Option("--bw-ghz", help="Optional passband width in GHz.")
    ] = None,
    order: Annotated[
        int | None, typer.Option("--order", help="Optional expected resonator order N.")
    ] = None,
    rl_gate_db: Annotated[
        float,
        typer.Option("--rl-gate-db", help="Minimum passband RL gate (T-10 default: 8.0 dB)."),
    ] = 8.0,
    z_ref_ohm: Annotated[
        float, typer.Option("--z-ref", help="Reference impedance in Ohm.")
    ] = 50.0,
    as_json: Annotated[bool, typer.Option("--json", help="Emit structured JSON output.")] = False,
) -> None:
    """Read-only filter forensics: poles/zeros, Q_u, and T-10 gated Cameron N+2 matrix."""
    from rfauto_contract.checks.filter_forensics import audit_filter_network
    from rfauto_contract.core.enums import CheckStatus, VerdictTier

    try:
        net = load_touchstone(sparam)
        res = audit_filter_network(
            net,
            f0_hz=(f0_ghz * 1e9) if f0_ghz is not None else None,
            bw_hz=(bw_ghz * 1e9) if bw_ghz is not None else None,
            n_order=order,
            passband_rl_gate_db=rl_gate_db,
            z_ref_ohm=z_ref_ohm,
        )
    except (TouchstoneLoadError, ValueError, FileNotFoundError) as exc:
        typer.echo(f"Filter audit error: {exc}", err=True)
        raise typer.Exit(code=3) from exc

    if as_json:
        typer.echo(json.dumps(res.model_dump(mode="json"), indent=2, allow_nan=False))
    else:
        typer.echo(f"{res.status.value}: {res.message}")
    if res.status == CheckStatus.FAIL:
        raise typer.Exit(code=2 if res.tier == VerdictTier.HARD_VIOLATION else 1)


@app.command("vna-12term")
def vna_12term_cmd(
    error_json: Annotated[
        Path, typer.Argument(help="JSON file containing 12-term VNA error box coefficients.")
    ],
    max_directivity_db: Annotated[
        float, typer.Option("--max-directivity-db", help="Directivity |e00| limit in dB.")
    ] = -30.0,
    max_isolation_db: Annotated[
        float, typer.Option("--max-isolation-db", help="Isolation |e30| limit in dB.")
    ] = -50.0,
    max_tracking_ripple_db: Annotated[
        float, typer.Option("--max-tracking-ripple-db", help="Tracking ripple limit in dB.")
    ] = 1.5,
    trl_margin_deg: Annotated[
        float,
        typer.Option("--trl-margin-deg", help="TRL phase singularity margin from 0/180 deg."),
    ] = 20.0,
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Audit TRL / SOLT / ECal 12-term VNA error box coefficients (read-only)."""
    from rfauto_contract.checks.fixture_forensics import check_vna_12term_error_box
    from rfauto_contract.core.enums import CheckStatus, VerdictTier

    doc = _load_json_dict(error_json, "VNA 12-term error box")
    error_terms = doc.get("error_terms", doc)
    if not isinstance(error_terms, dict):
        typer.echo("VNA 12-term error box error: 'error_terms' must be a JSON object.", err=True)
        raise typer.Exit(code=3)

    freqs_raw = doc.get("freqs_hz")
    trl_phase = doc.get("trl_line_phase_deg")
    try:
        freqs_arr = np.asarray(freqs_raw, dtype=np.float64) if freqs_raw is not None else None
        res = check_vna_12term_error_box(
            error_terms,
            freqs_hz=freqs_arr,
            max_directivity_db=max_directivity_db,
            max_isolation_db=max_isolation_db,
            max_tracking_ripple_db=max_tracking_ripple_db,
            trl_line_phase_deg=trl_phase,
            trl_singularity_margin_deg=trl_margin_deg,
        )
    except (TypeError, ValueError) as exc:
        typer.echo(f"VNA 12-term error box input error: {exc}", err=True)
        raise typer.Exit(code=3) from exc
    if as_json:
        typer.echo(json.dumps(res.model_dump(mode="json"), indent=2, allow_nan=False))
    else:
        typer.echo(f"{res.status.value}: {res.message}")
    if res.status == CheckStatus.FAIL:
        raise typer.Exit(code=2 if res.tier == VerdictTier.HARD_VIOLATION else 1)


@app.command("trl-kit")
def trl_kit_cmd(
    thru: Annotated[Path, typer.Argument(help="Thru standard 2-port Touchstone file.")],
    reflect: Annotated[Path, typer.Argument(help="Reflect standard Touchstone file.")],
    line: Annotated[Path, typer.Argument(help="Line standard 2-port Touchstone file.")],
    singularity_margin_deg: Annotated[
        float,
        typer.Option("--singularity-margin-deg", help="Margin from 0/180 deg singularity."),
    ] = 20.0,
    z_ref_ohm: Annotated[
        float, typer.Option("--z-ref", help="Reference impedance in Ohm.")
    ] = 50.0,
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Audit a 3-standard TRL calibration kit (Thru / Reflect / Line) read-only."""
    from rfauto_contract.checks.fixture_forensics import check_trl_kit
    from rfauto_contract.core.enums import CheckStatus, VerdictTier

    try:
        net_t = load_touchstone(thru)
        net_r = load_touchstone(reflect)
        net_l = load_touchstone(line)
        res = check_trl_kit(
            net_t,
            net_r,
            net_l,
            singularity_margin_deg=singularity_margin_deg,
            z_ref_ohm=z_ref_ohm,
        )
    except (TouchstoneLoadError, ValueError, FileNotFoundError) as exc:
        typer.echo(f"TRL kit error: {exc}", err=True)
        raise typer.Exit(code=3) from exc

    if as_json:
        typer.echo(json.dumps(res.model_dump(mode="json"), indent=2, allow_nan=False))
    else:
        typer.echo(f"{res.status.value}: {res.message}")
    if res.status == CheckStatus.FAIL:
        raise typer.Exit(code=2 if res.tier == VerdictTier.HARD_VIOLATION else 1)


@app.command("array-scan")
def array_scan_cmd(
    sparam: Annotated[
        Path, typer.Argument(help="Multi-port Touchstone (.sNp) array S-parameters.")
    ],
    positions: Annotated[
        str,
        typer.Option(
            "--positions",
            help="Element (x,y) coordinates in meters: JSON file path or inline JSON [[x,y],...].",
        ),
    ],
    theta_max_deg: Annotated[
        float, typer.Option("--theta-max-deg", help="Max scan elevation angle (deg).")
    ] = 60.0,
    theta_step_deg: Annotated[
        float, typer.Option("--theta-step-deg", help="Scan elevation step (deg).")
    ] = 15.0,
    phi_deg: Annotated[
        str, typer.Option("--phi-deg", help="Comma-separated azimuth scan planes (deg).")
    ] = "0,90",
    blindness_gamma: Annotated[
        float,
        typer.Option("--blindness-gamma", help="Active |Gamma| scan-blindness threshold (0..1]."),
    ] = 0.90,
    max_active_gamma: Annotated[
        float | None,
        typer.Option("--max-active-gamma", help="Optional max allowed active |Gamma|."),
    ] = None,
    z_ref_ohm: Annotated[
        float, typer.Option("--z-ref", help="Reference impedance in Ohm.")
    ] = 50.0,
    weights: Annotated[
        str | None,
        typer.Option(
            "--weights",
            help="Optional element excitation weights (JSON file or inline JSON list).",
        ),
    ] = None,
    scan_angles_deg: Annotated[
        str | None,
        typer.Option(
            "--scan-angles-deg",
            help="Optional explicit [theta, phi] scan angles (JSON file or inline JSON list).",
        ),
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Compute phased-array Active Reflection Coefficient (ARC), TARC & scan-blindness checks."""
    from rfauto_contract.bounds.mimo_tarc_ecc import compute_phased_array_active_scan

    try:
        net = load_touchstone(sparam)
        pos_path = Path(positions)
        if pos_path.is_file():
            raw_pos = json.loads(read_text_auto(pos_path))
        elif positions.lstrip().startswith("["):
            raw_pos = json.loads(positions)
        else:
            raise FileNotFoundError(
                f"Positions file not found (and not an inline JSON array): {positions}"
            )
        if not isinstance(raw_pos, list):
            raise ValueError("positions must be a JSON list of [x_m, y_m] pairs.")
        if not math.isfinite(blindness_gamma) or not math.isfinite(z_ref_ohm):
            raise ValueError("blindness_gamma and z_ref_ohm must be finite.")
        if max_active_gamma is not None and not math.isfinite(max_active_gamma):
            raise ValueError("max_active_gamma must be finite.")
        parsed_weights = _parse_complex_weights(weights) if weights is not None else None
        if scan_angles_deg is not None:
            angles = _parse_scan_angles(scan_angles_deg)
        else:
            if (
                not math.isfinite(theta_step_deg)
                or not math.isfinite(theta_max_deg)
                or theta_step_deg <= 0.0
                or theta_max_deg < 0.0
                or theta_max_deg > 180.0
            ):
                raise ValueError(
                    "theta_step_deg must be finite and > 0; "
                    "theta_max_deg must be finite in [0, 180]."
                )
            phis = [float(tok.strip()) for tok in phi_deg.split(",") if tok.strip()]
            if not phis or not all(math.isfinite(p) for p in phis):
                raise ValueError("phi_deg must contain at least one finite azimuth angle.")
            n_steps = int(math.floor((theta_max_deg + 1e-9) / theta_step_deg)) + 1
            if n_steps > 10_000:
                raise ValueError(
                    f"Scan grid has {n_steps} theta points (> 10000 limit); "
                    "increase --theta-step-deg."
                )
            thetas = [round(i * theta_step_deg, 6) for i in range(n_steps)]
            angles = [(th, ph) for ph in phis for th in thetas]
        res = compute_phased_array_active_scan(
            net,
            element_positions_m=raw_pos,
            scan_angles_deg=angles,
            weights=parsed_weights,
            blindness_gamma=blindness_gamma,
            active_gamma_limit=max_active_gamma,
            z_ref_ohm=z_ref_ohm,
        )
    except (
        TouchstoneLoadError,
        OSError,
        UnicodeDecodeError,
        ValueError,
        json.JSONDecodeError,
    ) as exc:
        typer.echo(f"Array scan error: {exc}", err=True)
        raise typer.Exit(code=3) from exc

    if as_json:
        typer.echo(json.dumps(res, indent=2, allow_nan=False))
    else:
        typer.echo(
            f"{res['status']}: max |Gamma_active|={res['worst_active_gamma']:.4f} "
            f"({res['worst_active_s11_db']:.2f} dB), max TARC={res['worst_tarc']:.4f}, "
            f"blindness={res['scan_blindness_detected']}, "
            f"reverse_power={res['reverse_power_hazard_detected']}"
        )
    if int(res["exit_code"]) != 0:
        raise typer.Exit(code=int(res["exit_code"]))


@app.command("ndf-stability")
def ndf_stability_cmd(
    input_json: Annotated[
        Path,
        typer.Argument(
            help=(
                "JSON file with 'freqs_hz' and one of 'return_ratios', "
                "'loop_matrices', or 'ndf' (complex entries as [re, im] or {'re','im'})."
            )
        ),
    ],
    min_ndf_dist: Annotated[
        float | None, typer.Option("--min-ndf-dist", help="Minimum allowed |NDF(f)| distance.")
    ] = None,
    min_gain_margin_db: Annotated[
        float | None, typer.Option("--min-gm-db", help="Minimum gain margin (dB).")
    ] = None,
    min_phase_margin_deg: Annotated[
        float | None, typer.Option("--min-pm-deg", help="Minimum phase margin (deg).")
    ] = None,
    max_phase_step_deg: Annotated[
        float, typer.Option("--max-phase-step-deg", help="Undersampling phase-step guard (deg).")
    ] = 120.0,
    strict_asymptote: Annotated[
        bool,
        typer.Option("--strict-asymptote", help="Fail (exit 1) if high/low asymptote is open."),
    ] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Audit internal multi-stage loop stability via NDF / Cauchy winding (read-only)."""
    from rfauto_contract.bounds.stability_circles import compute_ndf_loop_stability

    def _to_complex_array(raw: Any) -> Any:
        import numpy as np

        if isinstance(raw, dict) and "re" in raw and "im" in raw:
            return complex(float(raw["re"]), float(raw["im"]))
        if isinstance(raw, list):
            if (
                len(raw) == 2
                and all(isinstance(x, (int, float)) for x in raw)
            ):
                return complex(float(raw[0]), float(raw[1]))
            return np.asarray([_to_complex_array(x) for x in raw], dtype=np.complex128)
        return complex(float(raw), 0.0)

    doc = _load_json_dict(input_json, "NDF stability input")
    try:
        if "freqs_hz" not in doc:
            raise ValueError("Input JSON missing required 'freqs_hz' list.")
        kw: dict[str, Any] = {
            "min_ndf_dist": min_ndf_dist,
            "min_gain_margin_db": min_gain_margin_db,
            "min_phase_margin_deg": min_phase_margin_deg,
            "max_phase_step_deg": max_phase_step_deg,
            "strict_asymptote": strict_asymptote,
        }
        for key in ("return_ratios", "loop_matrices", "ndf"):
            if key in doc and doc[key] is not None:
                kw[key] = _to_complex_array(doc[key])
        res = compute_ndf_loop_stability(doc["freqs_hz"], **kw)
    except (ValueError, TypeError, KeyError) as exc:
        typer.echo(f"NDF stability error: {exc}", err=True)
        raise typer.Exit(code=3) from exc

    if as_json:
        typer.echo(json.dumps(res, indent=2, allow_nan=False))
    else:
        typer.echo(
            f"{res['status']}: mode={res['input_mode']}, min|NDF|={res['min_ndf_dist']}, "
            f"RHP={res['rhp_poles_estimated']}, GM={res['gain_margin_db']} dB, "
            f"PM={res['phase_margin_deg']} deg"
        )
    if int(res["exit_code"]) != 0:
        raise typer.Exit(code=int(res["exit_code"]))


@app.command("large-signal")
def large_signal_cmd(
    data_file: Annotated[
        Path,
        typer.Argument(help="Raw X-parameter (.xnp) or Load-Pull (.lp/.csv/.tsv/.json) file."),
    ],
    small_signal_s2p: Annotated[
        Path | None,
        typer.Option("--small-signal-s2p", help="Optional reference .s2p for X^(S) check."),
    ] = None,
    z0_ohm: Annotated[
        float, typer.Option("--z0", help="Reference impedance in Ohm.")
    ] = 50.0,
    rth_k_per_w: Annotated[
        float | None, typer.Option("--rth", help="Thermal resistance (K/W) for SOA check.")
    ] = None,
    t_amb_c: Annotated[
        float, typer.Option("--t-amb", help="Ambient temperature (C).")
    ] = 25.0,
    tj_max_c: Annotated[
        float | None, typer.Option("--tj-max", help="Max allowed junction temperature (C).")
    ] = None,
    energy_tol_w: Annotated[
        float, typer.Option("--energy-tol-w", help="Energy balance tolerance (W).")
    ] = 1e-4,
    small_signal_tol: Annotated[
        float, typer.Option("--small-signal-tol", help="Max allowed low-drive |X^(S)-S|.")
    ] = 0.05,
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Audit raw X-parameter (.xnp) or Load-Pull datasets read-only."""
    from rfauto_contract.checks.large_signal_forensics import audit_large_signal_file

    try:
        res = audit_large_signal_file(
            data_file,
            small_signal_s2p=small_signal_s2p,
            z0_ohm=z0_ohm,
            rth_k_per_w=rth_k_per_w,
            t_amb_c=t_amb_c,
            tj_max_c=tj_max_c,
            energy_tol_w=energy_tol_w,
            small_signal_tol=small_signal_tol,
        )
    except (ValueError, OSError) as exc:
        typer.echo(f"Large-signal error: {exc}", err=True)
        raise typer.Exit(code=3) from exc

    if as_json:
        typer.echo(json.dumps(res, indent=2, allow_nan=False))
    else:
        typer.echo(
            f"{res['status']}: format={res['source_format']}, states={res['n_states']}, "
            f"opt_PAE={res['opt_pae']}, opt_Pout={res['opt_pout_dbm']} dBm, "
            f"hard={len(res['hard_violations'])}, tier2={len(res['tier2_failures'])}"
        )
    if int(res["exit_code"]) != 0:
        raise typer.Exit(code=int(res["exit_code"]))


@app.command("cam-signoff")
def cam_signoff_cmd(
    manifest: Annotated[
        Path | None,
        typer.Argument(help="JSON manifest for geometric/LVS/RF-DFM CAM signoff."),
    ] = None,
    cam_equiv_json: Annotated[
        list[Path] | None,
        typer.Option(
            "--cam-equiv-json",
            help="Repeatable rfauto-helm cam-equiv JSON receipt path.",
        ),
    ] = None,
    ipc356: Annotated[
        Path | None,
        typer.Option("--ipc356", help="Optional IPC-D-356A (.d356) bare-board netlist."),
    ] = None,
    cad_snp: Annotated[
        Path | None,
        typer.Option("--cad-snp", help="Optional CAD reference Touchstone (.sNp) file."),
    ] = None,
    cam_snp: Annotated[
        Path | None,
        typer.Option("--cam-snp", help="Optional CAM re-imported Touchstone (.sNp) file."),
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Read-only manufacturing, IPC-D-356A LVS, RF-DFM & CAD-vs-CAM equivalence signoff."""
    from pydantic import ValidationError

    from rfauto_contract.checks.cam_signoff import CamSignoffManifest, evaluate_cam_signoff

    if manifest is None and not cam_equiv_json:
        typer.echo(
            "CAM signoff error: provide a manifest path or at least one --cam-equiv-json.",
            err=True,
        )
        raise typer.Exit(code=3)

    doc = _load_json_dict(manifest, "CAM signoff manifest") if manifest is not None else {}
    eq_docs: list[dict[str, Any]] = []
    for eq_path in cam_equiv_json or ():
        eq_docs.append(_load_json_dict(eq_path, "Helm cam-equiv JSON"))

    try:
        parsed = CamSignoffManifest.model_validate(doc)
        report = evaluate_cam_signoff(
            parsed,
            ipc356_path=ipc356,
            cad_snp_path=cad_snp,
            cam_snp_path=cam_snp,
            cam_equiv_docs=eq_docs or None,
        )
    except (ValidationError, OSError, ValueError) as exc:
        typer.echo(f"CAM signoff error: {exc}", err=True)
        raise typer.Exit(code=3) from exc

    if as_json:
        typer.echo(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    else:
        typer.echo(
            f"{report['overall_status']}: {report['design_name']} "
            f"(pass={report['passed_count']}, fail={report['failed_count']}, "
            f"oos={report['out_of_scope_count']})"
        )
    if int(report["exit_code"]) != 0:
        raise typer.Exit(code=int(report["exit_code"]))


@app.command()
def init(
    target: Annotated[
        Path, typer.Argument(help="Destination path for starter YAML contract.")
    ] = Path("rf-contract.yaml"),
    force: Annotated[
        bool, typer.Option("--force", help="Overwrite if file already exists.")
    ] = False,
) -> None:
    """Generate a minimal 60-second quickstart rf-contract.yaml file."""
    if target.exists() and not force:
        typer.echo(f"Refusing to overwrite existing file: {target} (pass --force).", err=True)
        raise typer.Exit(code=3)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(_INIT_TEMPLATE, encoding="utf-8")
    typer.echo(f"Created starter contract at {target}")


if __name__ == "__main__":
    app()
