"""Core contract, bounds, catalog, plugins, schema, and Web Workbench CLI commands."""

from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path
from typing import Annotated, Any

import typer

from rfauto_contract.core.enums import CheckStatus
from rfauto_contract.core.models import NetworkData
from rfauto_contract.engine.runner import ContractRunner
from rfauto_contract.integrations.cli_commands._common import (
    _INIT_TEMPLATE,
    _MACHINE_FORMATS,
    _emit_report,
    _fail_cli,
    _load_json_dict,
)
from rfauto_contract.io.contract_loader import (
    ContractLoadError,
    export_contract_json_schema,
    load_contract,
    verify_contract_lock,
    write_contract_lock,
)
from rfauto_contract.io.rfpack import export_contract_mask, export_rfpack, load_corner_manifest
from rfauto_contract.io.touchstone import TouchstoneLoadError, load_touchstone
from rfauto_contract.reporters import (
    JsonReporter,
    RichCliReporter,
    render_mask_svg,
    render_smith_svg,
    render_tdr_svg,
)
from rfauto_contract.services.catalog import RuleCatalogService


def version() -> None:
    """Print rf-contract version."""
    from rfauto_contract import __version__

    typer.echo(f"rf-contract {__version__}")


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
    accuracy_cert: Annotated[
        Path | None,
        typer.Option(
            "--accuracy-cert",
            help="Optional zero-trust accuracy_certificate.json with error_bars.",
        ),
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
    err_as_json = "json" in [
        f.strip().lower() for f in fmt.split(",") if f.strip()
    ]
    try:
        loaded = load_contract(contract)
    except ContractLoadError as exc:
        _fail_cli(
            f"Contract error: {exc}",
            code=3,
            error_code="CONTRACT_LOAD_ERROR",
            as_json=err_as_json,
            exc=exc,
        )

    artifact_overrides: dict[str, str | Path | list[str | Path]] | None = None
    manifest_doc: dict[str, Any] | None = None
    if corners_manifest is not None:
        try:
            manifest_doc = load_corner_manifest(corners_manifest)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            _fail_cli(
                f"Corner manifest error: {exc}",
                code=3,
                error_code="CORNER_MANIFEST_ERROR",
                as_json=err_as_json,
                exc=exc,
            )
        corner_paths: list[str | Path] = [
            c["resolved_path"] for c in manifest_doc["corners"]
        ]
        artifact_overrides = {"corners": corner_paths}

    cert_doc = (
        _load_json_dict(cert, "Certificate", as_json=err_as_json) if cert is not None else None
    )
    eb_cert_doc = (
        _load_json_dict(accuracy_cert, "Accuracy certificate", as_json=err_as_json)
        if accuracy_cert is not None
        else None
    )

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

    try:
        report = ContractRunner().run_loaded(
            loaded,
            bounds_only=False,
            artifact_overrides=artifact_overrides,
            accuracy_cert=eb_cert_doc,
        )
    except ValueError as exc:
        _fail_cli(
            f"Invalid accuracy certificate: {exc}",
            code=3,
            error_code="INVALID_ERROR_BAR_CERT",
            as_json=err_as_json,
            exc=exc,
        )
    if ts_sha is not None:
        report.metadata["touchstone_sha256"] = ts_sha
    if cert_doc is not None and eb_cert_doc is None:
        report.metadata["accuracy_certificate"] = cert_doc

    mask_path: Path | None = None
    if export_mask is not None:
        mask_path = export_contract_mask(loaded.spec, export_mask)
        typer.echo(f"Wrote contract mask to {mask_path}", err=True)

    if rfpack_out is not None:
        if nom_path is None or not nom_path.is_file():
            _fail_cli(
                "Cannot create .rfpack.zip: nominal Touchstone file missing.",
                code=3,
                error_code="MISSING_NOMINAL_ARTIFACT",
                as_json=err_as_json,
            )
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
        accuracy_certificate=eb_cert_doc if eb_cert_doc is not None else cert_doc,
    )
    eb_eval = report.metadata.get("error_bar_certification")
    if (
        isinstance(eb_eval, dict)
        and out_dir is not None
        and any(f.strip().lower() in ("md", "markdown") for f in fmt.split(","))
    ):
        from rfauto_contract.checks.error_bar_cert import format_error_bar_markdown

        md_path = out_dir / "report.md"
        if md_path.is_file():
            existing_md = md_path.read_text(encoding="utf-8")
            md_path.write_text(
                existing_md.rstrip() + "\n\n" + format_error_bar_markdown(eb_eval) + "\n",
                encoding="utf-8",
            )
    if report.exit_code != 0:
        raise typer.Exit(code=report.exit_code)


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
        _fail_cli(
            f"Contract error: {exc}",
            code=3,
            error_code="CONTRACT_LOAD_ERROR",
            as_json=as_json,
            exc=exc,
        )

    report = ContractRunner().run_loaded(loaded, bounds_only=True)
    if as_json:
        for res_item in report.results:
            if res_item.status == CheckStatus.OUT_OF_SCOPE and not (
                res_item.details or {}
            ).get("reason_code"):
                res_item.details["reason_code"] = "OUT_OF_SCOPE"
        typer.echo(
            f"[rf-contract] {report.overall_status.value} (exit {report.exit_code})",
            err=True,
        )
        typer.echo(JsonReporter().render(report))
    else:
        typer.echo(RichCliReporter().render(report))
    if report.exit_code != 0:
        raise typer.Exit(code=report.exit_code)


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
        _fail_cli(
            f"Contract file not found: {contract}",
            code=3,
            error_code="FILE_NOT_FOUND",
            as_json=False,
        )
    if verify:
        ok, msg = verify_contract_lock(contract, lock_file)
        typer.echo(msg, err=not ok)
        if not ok:
            raise typer.Exit(code=2)
    else:
        out_path = write_contract_lock(contract, lock_file)
        typer.echo(f"Wrote SHA-256 lock file: {out_path}")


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
        _fail_cli(
            f"Refusing to overwrite existing file: {target} (pass --force).",
            code=3,
            error_code="FILE_EXISTS",
            as_json=False,
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(_INIT_TEMPLATE, encoding="utf-8")
    typer.echo(f"Created starter contract at {target}")


def rules(
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON catalog.")] = False,
) -> None:
    """List all 40 RF-Bounds rules and 29 declarative metrics."""
    summary = RuleCatalogService().summary()
    if as_json:
        summary = dict(summary)
        summary["exit_code"] = 0
        typer.echo(json.dumps(summary, indent=2, allow_nan=False))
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
        _fail_cli(
            f"Unsupported --kind {kind!r}; expected 'contract', 'budget', or 'cam'.",
            code=3,
            error_code="INVALID_SCHEMA_KIND",
            as_json=(out is None),
        )
    rendered = json.dumps(payload, indent=2, allow_nan=False)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(rendered + "\n", encoding="utf-8")
        typer.echo(f"Wrote JSON Schema ({kind_norm}) to {out}", err=True)
    else:
        typer.echo(rendered)


def web(
    host: Annotated[str, typer.Option("--host", help="Bind host.")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", help="Bind port.")] = 8765,
    datasets: Annotated[
        Path, typer.Option("--datasets", help="Touchstone dataset library directory.")
    ] = Path("datasets/real_world"),
) -> None:
    """Launch the local RF Engineering Web Workbench."""
    from rfauto_contract.web.server import serve_workbench

    serve_workbench(host=host, port=port, datasets_dir=datasets)


def plugins(
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """List all 4 entry-point-backed plugin registries (bounds, metrics, checks, formats)."""
    data = RuleCatalogService().list_plugins()
    if as_json:
        data = dict(data)
        data["exit_code"] = 0
        typer.echo(json.dumps(data, indent=2, allow_nan=False))
        return
    for kind in ("bounds", "metrics", "checks", "formats"):
        info = data[kind]
        eps = info["entry_points"]
        typer.echo(
            f"{kind:8s} count={info['count']:2d}  group={info['entry_point_group']}  "
            f"entry_points={len(eps)}"
        )
        for ep in eps:
            detail = f" ({ep['error']})" if ep["error"] else ""
            typer.echo(f"  - {ep['name']}: {ep['value']} [{ep['status']}]{detail}")


def register(app: typer.Typer) -> None:
    """Register this submodule's commands onto the Typer app."""
    app.command()(version)
    app.command()(check)
    app.command()(bounds)
    app.command()(lock)
    app.command()(init)
    app.command()(rules)
    app.command()(schema)
    app.command()(web)
    app.command()(plugins)
