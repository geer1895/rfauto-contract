"""Typer CLI (check, bounds, diff, inspect, lock, self-test, validate-suite, score-runs, init)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Annotated

import numpy as np
import typer
import yaml

from rfauto_contract.benchmark.mutator import mutate_l1_tasks
from rfauto_contract.benchmark.scoring import score_runs_dir
from rfauto_contract.benchmark.validator import validate_suite as run_validate_suite
from rfauto_contract.core.models import ContractReport, ContractSpec, NetworkData
from rfauto_contract.core.protocols import Reporter
from rfauto_contract.engine.batch import batch_diagnose_dir
from rfauto_contract.engine.runner import ContractRunner, diff_networks
from rfauto_contract.io.contract_loader import (
    ContractLoadError,
    export_contract_json_schema,
    load_contract,
    verify_contract_lock,
    write_contract_lock,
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
from rfauto_contract.services.catalog import RuleCatalogService
from rfauto_contract.services.diagnosis import diagnose_network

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
) -> None:
    formats = [f.strip().lower() for f in fmt_str.split(",") if f.strip()]
    if not formats:
        formats = ["cli"]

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
) -> None:
    """Run full physical contract verification (bounds -> forensics -> specs -> corners -> arb)."""
    try:
        loaded = load_contract(contract)
    except ContractLoadError as exc:
        typer.echo(f"Contract error: {exc}", err=True)
        raise typer.Exit(code=3) from exc

    svg_plot: str | None = None
    smith_svg: str | None = None
    tdr_svg: str | None = None
    nom_net: NetworkData | None = None
    if "html" in fmt.lower():
        nom_path = loaded.resolve_nominal_path()
        if nom_path is not None and nom_path.exists():
            try:
                nom_net = load_touchstone(nom_path)
                svg_plot = render_mask_svg(nom_net, loaded.spec, include_xmlns=False)
                smith_svg = render_smith_svg(nom_net, include_xmlns=False)
                tdr_svg = render_tdr_svg(nom_net, include_xmlns=False)
            except TouchstoneLoadError:
                nom_net = None

    report = ContractRunner().run_loaded(loaded, bounds_only=False)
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
    markdown: Annotated[
        bool, typer.Option("--markdown", help="Emit PR-friendly Markdown diff.")
    ] = False,
) -> None:
    """Compute a semantic diff between two S-parameter files."""
    try:
        net_base = load_touchstone(base)
        net_cand = load_touchstone(candidate)
        spec = load_contract(contract).spec if contract is not None else None
    except (ContractLoadError, TouchstoneLoadError) as exc:
        typer.echo(f"Input error: {exc}", err=True)
        raise typer.Exit(code=3) from exc

    summary = diff_networks(net_base, net_cand, spec)
    if markdown:
        typer.echo(render_diff_markdown(summary))
    else:
        typer.echo(json.dumps(summary, indent=2))
    if summary.get("any_regression"):
        raise typer.Exit(code=1)


@app.command()
def inspect(
    sparam: Annotated[Path, typer.Argument(help="Touchstone (.sNp) file to inspect.")],
    init_contract: Annotated[
        bool, typer.Option("--init", help="Generate a starter rf-contract.yaml from file.")
    ] = False,
    output: Annotated[
        Path, typer.Option("-o", "--output", help="Destination YAML path when using --init.")
    ] = Path("rf-contract.yaml"),
    force: Annotated[
        bool, typer.Option("--force", help="Overwrite existing YAML when using --init.")
    ] = False,
) -> None:
    """Inspect a Touchstone file and optionally bootstrap a valid contract YAML in 5 seconds."""
    try:
        net = load_touchstone(sparam)
    except TouchstoneLoadError as exc:
        typer.echo(f"Input error: {exc}", err=True)
        raise typer.Exit(code=3) from exc

    f_lo_ghz = float(net.freq_hz[0] / 1e9)
    f_hi_ghz = float(net.freq_hz[-1] / 1e9)
    s11_db = 20.0 * np.log10(np.maximum(np.abs(net.s[:, 0, 0]), 1e-15))
    info = {
        "file": str(net.source_path),
        "n_ports": net.n_ports,
        "n_freqs": net.n_freqs,
        "f_min_ghz": round(f_lo_ghz, 4),
        "f_max_ghz": round(f_hi_ghz, 4),
        "s11_max_db": round(float(np.max(s11_db)), 2),
        "s11_min_db": round(float(np.min(s11_db)), 2),
        "z0_real_ohm": [round(float(z.real), 3) for z in net.z0_matrix()[0]],
    }
    if net.n_ports >= 2:
        s21_db = 20.0 * np.log10(np.maximum(np.abs(net.s[:, 1, 0]), 1e-15))
        info["s21_max_db"] = round(float(np.max(s21_db)), 2)
        info["s21_min_db"] = round(float(np.min(s21_db)), 2)

    if not init_contract:
        typer.echo(json.dumps(info, indent=2))
        return

    if output.exists() and not force:
        typer.echo(f"Refusing to overwrite existing file: {output} (pass --force).", err=True)
        raise typer.Exit(code=3)

    try:
        rel_sp = os.path.relpath(sparam.resolve(), output.resolve().parent).replace("\\", "/")
    except ValueError:
        rel_sp = str(sparam.resolve())
    specs: list[dict[str, object]] = [
        {
            "id": "port1_match",
            "metric": "s_db",
            "port_out": 1,
            "port_in": 1,
            "band": [f"{f_lo_ghz:.4g} GHz", f"{f_hi_ghz:.4g} GHz"],
            "op": "<=",
            "limit": f"{float(np.max(s11_db)) + 1.0:.2f} dB",
        }
    ]
    if net.n_ports >= 2:
        s21_min = float(np.min(20.0 * np.log10(np.maximum(np.abs(net.s[:, 1, 0]), 1e-15))))
        specs.append(
            {
                "id": "insertion_loss",
                "metric": "s_db",
                "port_out": 2,
                "port_in": 1,
                "band": [f"{f_lo_ghz:.4g} GHz", f"{f_hi_ghz:.4g} GHz"],
                "op": ">=",
                "limit": f"{s21_min - 1.0:.2f} dB",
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
    output.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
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
        base_doc = json.loads(base_json.read_text(encoding="utf-8"))
        head_doc = json.loads(head_json.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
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
    as_json: Annotated[bool, typer.Option("--json", help="Emit structured JSON summary.")] = False,
    html_out: Annotated[
        Path | None,
        typer.Option("--html", help="Optional path to write full interactive HTML dashboard."),
    ] = None,
) -> None:
    """Zero-YAML instant RF X-Ray triage for any Touchstone (.sNp / .ts) file."""
    try:
        net = load_touchstone(sparam)
    except TouchstoneLoadError as exc:
        typer.echo(f"Input error: {exc}", err=True)
        raise typer.Exit(code=3) from exc

    report = diagnose_network(net, origin=origin, name=sparam.name)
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
            ),
            encoding="utf-8",
        )
        typer.echo(f"Wrote X-Ray HTML dashboard to {html_out}", err=True)

    if as_json:
        typer.echo(report.model_dump_json(indent=2))
    else:
        typer.echo(RichCliReporter().render(report))
        if active_summary is not None:
            typer.echo(f"2-Port Summary: {json.dumps(active_summary)}")


@app.command()
def rules(
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON catalog.")] = False,
) -> None:
    """List all 40 RF-Bounds rules and 26 declarative metrics."""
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
    out: Annotated[Path | None, typer.Option("--out", help="Write JSON Schema to file.")] = None,
) -> None:
    """Emit the canonical zero-drift JSON Schema generated from ContractSpec."""
    rendered = json.dumps(export_contract_json_schema(), indent=2)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(rendered + "\n", encoding="utf-8")
        typer.echo(f"Wrote JSON Schema to {out}", err=True)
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
    except FileNotFoundError as exc:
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
def serve(
    host: Annotated[str, typer.Option("--host", help="Bind host.")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", help="Bind port.")] = 8765,
    datasets: Annotated[
        Path, typer.Option("--datasets", help="Touchstone dataset library directory.")
    ] = Path("datasets/real_world"),
) -> None:
    """Launch the zero-CDN local RF Engineering Web Workbench."""
    from rfauto_contract.web.server import serve_workbench

    serve_workbench(host=host, port=port, datasets_dir=datasets)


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
