"""Inspection, diagnosis, batch verification, diff, rfpack, and fault-injection commands."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import zipfile
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import typer
import yaml

from rfauto_contract.core.text_io import read_text_auto
from rfauto_contract.engine.batch import batch_diagnose_dir, infer_origin_with_reason
from rfauto_contract.engine.runner import ContractRunner, diff_networks
from rfauto_contract.integrations.cli_commands._common import (
    _fail_cli,
    _load_json_dict,
    _parse_diff_pairs,
    _query_kb_notes_optional,
)
from rfauto_contract.io.contract_loader import ContractLoadError, load_contract
from rfauto_contract.io.rfpack import build_contract_from_prior, export_rfpack, load_rfpack
from rfauto_contract.io.touchstone import TouchstoneLoadError, load_touchstone
from rfauto_contract.reporters import (
    RichCliReporter,
    SingleFileHtmlReporter,
    diff_reports,
    render_diff_markdown,
    render_mask_svg,
    render_report_diff_markdown,
    render_smith_svg,
    render_tdr_svg,
)
from rfauto_contract.services.diagnosis import diagnose_network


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
    mag_floor_db: Annotated[
        float | None,
        typer.Option(
            "--mag-floor-db",
            help=(
                "Opt-in arbitration magnitude floor (dB): ignore dB-difference blowup below "
                "floor while still enforcing complex relative error everywhere."
            ),
        ),
    ] = None,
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
        _fail_cli(
            "Pass only one of --markdown or --json.",
            code=3,
            error_code="INVALID_FLAGS",
            as_json=as_json,
        )

    parsed_port_map: list[int] | None = None
    if port_map is not None:
        try:
            parsed_port_map = [int(x.strip()) for x in port_map.split(",") if x.strip()]
            if not parsed_port_map:
                raise ValueError("empty port map")
        except ValueError as exc:
            _fail_cli(
                f"Invalid --port-map {port_map!r}: {exc}",
                code=3,
                error_code="INVALID_PORT_MAP",
                as_json=as_json,
                exc=exc,
            )

    try:
        net_base = load_touchstone(base)
        net_cand = load_touchstone(candidate)
        spec = load_contract(contract).spec if contract is not None else None
    except (ContractLoadError, TouchstoneLoadError) as exc:
        _fail_cli(
            f"Input error: {exc}",
            code=3,
            error_code="INPUT_LOAD_ERROR",
            as_json=as_json,
            exc=exc,
        )

    if not (net_base.is_finite and net_cand.is_finite):
        _fail_cli(
            "Input error: non-finite frequency or S-parameter values (NaN/Inf) "
            "are not allowed in diff.",
            code=3,
            error_code="INPUT_LOAD_ERROR",
            as_json=as_json,
        )

    if arbitrate:
        from rfauto_contract.checks.arbitration import arbitrate_solvers
        from rfauto_contract.core.enums import CheckStatus
        from rfauto_contract.core.ports import infer_port_alignment, permute_network

        if parsed_port_map is not None:
            try:
                net_cand = permute_network(net_cand, parsed_port_map)
            except ValueError as exc:
                _fail_cli(
                    f"Input error: {exc}",
                    code=3,
                    error_code="INVALID_PORT_MAP",
                    as_json=as_json,
                    exc=exc,
                )
        elif auto_align_ports:
            inferred = infer_port_alignment(net_base, net_cand)
            if inferred is not None and inferred != list(range(1, net_base.n_ports + 1)):
                net_cand = permute_network(net_cand, inferred)

        arb_kw: dict[str, Any] = {}
        if max_delta_db is not None:
            arb_kw["max_mag_diff_db"] = max_delta_db
        if max_rel_err is not None:
            arb_kw["max_complex_rel_err"] = max_rel_err
        if mag_floor_db is not None:
            arb_kw["mag_floor_db"] = mag_floor_db
        try:
            arb = arbitrate_solvers(net_base, net_cand, **arb_kw)
        except ValueError as exc:
            _fail_cli(
                f"Input error: {exc}",
                code=3,
                error_code="INVALID_ARBITRATION_PARAM",
                as_json=as_json,
                exc=exc,
            )
        ec = (
            1
            if (
                arb.status == CheckStatus.FAIL
                or (fail_on_out_of_scope and arb.status == CheckStatus.OUT_OF_SCOPE)
            )
            else 0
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

    if mag_floor_db is not None:
        _fail_cli(
            "--mag-floor-db requires --arbitrate.",
            code=3,
            error_code="INVALID_FLAGS",
            as_json=as_json,
        )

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
        _fail_cli(
            f"Input error: {exc}",
            code=3,
            error_code="DIFF_INPUT_ERROR",
            as_json=as_json,
            exc=exc,
        )
    diff_exit = 0
    if symmetric or fail_on_disagreement:
        if (
            summary.get("any_disagreement")
            or (fail_on_divergence and summary.get("diverged"))
            or (fail_on_out_of_scope and summary.get("diff_status") == "OUT_OF_SCOPE")
        ):
            diff_exit = 1
    elif (
        summary.get("any_regression")
        or (fail_on_divergence and summary.get("diverged"))
        or (fail_on_out_of_scope and summary.get("diff_status") == "OUT_OF_SCOPE")
    ):
        diff_exit = 1
    summary["exit_code"] = diff_exit
    if markdown and not as_json:
        typer.echo(render_diff_markdown(summary))
    else:
        typer.echo(json.dumps(summary, indent=2, allow_nan=False))
    if diff_exit != 0:
        raise typer.Exit(code=diff_exit)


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
            _fail_cli(
                f"Refusing to overwrite existing file: {output} (pass --force).",
                code=3,
                error_code="FILE_EXISTS",
                as_json=False,
            )
        try:
            doc = build_contract_from_prior(from_prior, out_yaml=output if init_contract else None)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            _fail_cli(
                f"Prior input error: {exc}",
                code=3,
                error_code="PRIOR_INPUT_ERROR",
                as_json=(not init_contract),
                exc=exc,
            )
        if init_contract:
            typer.echo(f"Generated prior-assisted contract draft at {output}")
        else:
            doc = dict(doc)
            doc["exit_code"] = 0
            typer.echo(json.dumps(doc, indent=2, allow_nan=False))
        return

    if sparam is None:
        _fail_cli(
            "Provide a Touchstone file path or --from-prior <spec_targets.json>.",
            code=3,
            error_code="MISSING_INPUT",
            as_json=(not init_contract),
        )

    try:
        net = load_touchstone(sparam)
    except TouchstoneLoadError as exc:
        _fail_cli(
            f"Input error: {exc}",
            code=3,
            error_code="TOUCHSTONE_LOAD_ERROR",
            as_json=(not init_contract),
            exc=exc,
        )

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
        info["exit_code"] = 0
        typer.echo(json.dumps(info, indent=2, allow_nan=False))
        return

    if output.exists() and not force:
        _fail_cli(
            f"Refusing to overwrite existing file: {output} (pass --force).",
            code=3,
            error_code="FILE_EXISTS",
            as_json=False,
        )
    if not net.is_finite:
        _fail_cli(
            "Cannot bootstrap contract from non-finite S-parameters (run 'diagnose' first).",
            code=3,
            error_code="NON_FINITE_SPARAM",
            as_json=False,
        )

    # Match ContractRunner's 50 Ohm renormalization so healthy R!=50 or TS 2.1 files pass.
    eval_net = net
    if needs_renormalization(net.z0_matrix(), 50.0):
        try:
            eval_net = renormalize_network(net, z_ref=50.0)
        except ValueError as exc:
            _fail_cli(
                f"Renormalization error during --init: {exc}",
                code=3,
                error_code="RENORM_ERROR",
                as_json=False,
                exc=exc,
            )

    eval_match_db = 20.0 * np.log10(np.maximum(np.abs(eval_net.s[:, p_in, p_in]), 1e-15))
    if not np.all(np.isfinite(eval_match_db)):
        _fail_cli(
            f"Cannot bootstrap contract: renormalized S{p_in + 1}{p_in + 1} "
            "contains non-finite values.",
            code=3,
            error_code="NON_FINITE_SPARAM",
            as_json=False,
        )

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


def diagnose(
    sparam: Annotated[
        Path | None, typer.Argument(help="Touchstone (.sNp / .ts) file to X-ray.")
    ] = None,
    preset: Annotated[
        str | None,
        typer.Option(
            "--preset",
            help="Built-in offline demo preset: bfu520, data_ro_1, or data_delay_short.",
        ),
    ] = None,
    list_presets: Annotated[
        bool,
        typer.Option(
            "--list-presets",
            help="List built-in offline demo Touchstone presets and exit.",
        ),
    ] = False,
    origin: Annotated[
        str,
        typer.Option("--origin", help="Data origin: em_simulation, vna_measurement, or auto."),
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
    from rfauto_contract.services.presets import DEMO_NETWORK_PRESETS, resolve_demo_preset

    if list_presets:
        items = [
            {"name": k, "filename": v}
            for k, v in sorted(DEMO_NETWORK_PRESETS.items())
        ]
        if as_json:
            typer.echo(json.dumps({"presets": items, "exit_code": 0}, indent=2, allow_nan=False))
        else:
            typer.echo("Built-in offline demo presets:")
            for it in items:
                typer.echo(f"  - {it['name']} ({it['filename']})")
        return

    if sparam is not None and preset is not None:
        _fail_cli(
            "Pass either a Touchstone file path or --preset, not both.",
            code=3,
            error_code="INVALID_INPUT",
            as_json=as_json,
        )
    if sparam is None:
        if preset is None:
            _fail_cli(
                "Provide a Touchstone file path or --preset <name> "
                "(try --list-presets).",
                code=3,
                error_code="MISSING_INPUT",
                as_json=as_json,
            )
        try:
            sparam = resolve_demo_preset(preset)
        except (ValueError, FileNotFoundError) as exc:
            _fail_cli(
                f"Preset error: {exc}",
                code=3,
                error_code="PRESET_NOT_FOUND",
                as_json=as_json,
                exc=exc,
            )

    parsed_pairs: list[tuple[int, int]] | None = None
    if diff_pairs is not None:
        try:
            parsed_pairs = _parse_diff_pairs(diff_pairs)
        except Exception as exc:
            _fail_cli(
                f"Invalid --diff-pairs: {exc}",
                code=3,
                error_code="INVALID_DIFF_PAIRS",
                as_json=as_json,
                exc=exc,
            )

    try:
        net = load_touchstone(sparam)
    except TouchstoneLoadError as exc:
        _fail_cli(
            f"Input error: {exc}",
            code=3,
            error_code="TOUCHSTONE_LOAD_ERROR",
            as_json=as_json,
            exc=exc,
        )

    if z_ref_ohm is not None:
        try:
            net = renormalize_network(net, z_ref=float(z_ref_ohm))
        except ValueError as exc:
            _fail_cli(
                f"Diagnose input error: {exc}",
                code=3,
                error_code="DIAGNOSE_INPUT_ERROR",
                as_json=as_json,
                exc=exc,
            )

    cert_doc = _load_json_dict(cert, "Certificate", as_json=as_json) if cert is not None else None
    ts_sha = hashlib.sha256(sparam.read_bytes()).hexdigest() if sparam.is_file() else None
    origin_val = origin.strip()
    if origin_val == "auto":
        eff_origin, origin_reason = infer_origin_with_reason(sparam)
        origin_inferred = True
    else:
        eff_origin = origin_val
        origin_reason = ""
        origin_inferred = False
    try:
        report = diagnose_network(
            net,
            origin=eff_origin,
            name=sparam.name,
            eps_eff=eps_eff,
            include_stability=stability,
            differential_pairs=parsed_pairs,
            z_ref_ohm=z_ref_ohm,
        )
    except ValueError as exc:
        _fail_cli(
            f"Diagnose input error: {exc}",
            code=3,
            error_code="DIAGNOSE_INPUT_ERROR",
            as_json=as_json,
            exc=exc,
        )
    if origin_inferred:
        report.metadata["origin"] = eff_origin
        report.metadata["origin_inferred"] = True
        report.metadata["origin_inference_reason"] = origin_reason
    if z_ref_ohm is not None:
        report.metadata["z_ref_ohm"] = float(z_ref_ohm)
    if ts_sha is not None:
        report.metadata["touchstone_sha256"] = ts_sha
    if cert_doc is not None:
        report.metadata["accuracy_certificate"] = cert_doc
        raw_num_conv = cert_doc.get("numerically_converged")
        if isinstance(raw_num_conv, bool):
            cred = dict(report.metadata.get("credibility_states") or {})
            cred["numerically_converged"] = raw_num_conv
            if not raw_num_conv:
                from rfauto_contract.core.enums import CheckStatus

                cred["eligible_for_ranking"] = False
                cred["signoff_eligible"] = False
                b_reasons = list(cred.get("blocking_reasons") or [])
                if "numerically_not_converged" not in b_reasons:
                    b_reasons.append("numerically_not_converged")
                cred["blocking_reasons"] = b_reasons
                if report.overall_status.value in ("PASS", "WARN"):
                    report.overall_status = CheckStatus.OUT_OF_SCOPE
                report.exit_code = max(int(report.exit_code), 1)
            report.metadata["credibility_states"] = cred
    kb_notes = _query_kb_notes_optional(
        kb_home, list(report.metadata.get("root_causes") or []), limit=3
    )
    if kb_notes:
        report.metadata["kb_notes"] = kb_notes

    strict_escalated = (
        strict
        and report.exit_code == 0
        and (
            not report.forensics_clean
            or report.overall_status.value in ("WARN", "FAIL", "OUT_OF_SCOPE")
        )
    )
    if strict_escalated:
        report.exit_code = 1
        report.metadata["strict_escalated"] = True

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
            typer.echo(f"2-Port Summary: {json.dumps(active_summary, allow_nan=False)}")

    if report.exit_code != 0:
        raise typer.Exit(code=report.exit_code)


def batch_diagnose_cmd(
    directory: Annotated[Path, typer.Argument(help="Directory of Touchstone files.")],
    origin: Annotated[
        str, typer.Option("--origin", help="auto | em_simulation | vna_measurement")
    ] = "auto",
    origin_manifest: Annotated[
        Path | None,
        typer.Option(
            "--origin-manifest",
            help="Optional JSON dict or 2-column CSV mapping file/rel_path to origin.",
        ),
    ] = None,
    workers: Annotated[int, typer.Option("--workers", help="Worker process count.")] = 4,
    no_cache: Annotated[bool, typer.Option("--no-cache", help="Disable result cache.")] = False,
    out: Annotated[Path | None, typer.Option("--out", help="Optional JSON summary output.")] = None,
) -> None:
    """Run parallel content-cached X-Ray diagnosis across an entire Touchstone folder."""
    try:
        res = batch_diagnose_dir(
            directory,
            origin=origin,
            workers=workers,
            use_cache=not no_cache,
            origin_manifest=origin_manifest,
        )
    except (FileNotFoundError, ValueError) as exc:
        _fail_cli(str(exc), code=3, error_code="BATCH_DIAGNOSE_ERROR", as_json=False, exc=exc)
    has_errors = int(res.get("parse_errors", 0)) > 0 or int(res.get("runtime_errors", 0)) > 0
    res["exit_code"] = 3 if has_errors else 0
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=2, allow_nan=False), encoding="utf-8")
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
    if has_errors:
        _fail_cli(
            "Batch diagnosis encountered parse or runtime errors.",
            code=3,
            error_code="BATCH_DIAGNOSE_ERRORS",
            as_json=False,
            emit=False,
        )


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
        _fail_cli(
            f"Batch verify error: {exc}",
            code=3,
            error_code="BATCH_VERIFY_ERROR",
            as_json=(as_json or out is None),
            exc=exc,
        )

    worst_ec = max((int(v.get("exit_code", 0)) for v in verdicts), default=0)
    payload = {
        "count": len(verdicts),
        "passed": sum(1 for v in verdicts if v.get("ok")),
        "failed": sum(1 for v in verdicts if not v.get("ok")),
        "exit_code": worst_ec,
        "verdicts": verdicts,
    }
    rendered = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(rendered + "\n", encoding="utf-8")
        typer.echo(f"Wrote batch verification report to {out}", err=True)
    if as_json or out is None:
        typer.echo(rendered)
    if worst_ec != 0:
        raise typer.Exit(code=worst_ec)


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
        _fail_cli(
            f"Report input error: {exc}",
            code=3,
            error_code="REPORT_INPUT_ERROR",
            as_json=(not markdown),
            exc=exc,
        )
    summary = diff_reports(base_doc, head_doc)
    diff_rep_ec = 1 if summary.get("any_regression") else 0
    summary["exit_code"] = diff_rep_ec
    if markdown:
        typer.echo(render_report_diff_markdown(summary))
    else:
        typer.echo(json.dumps(summary, indent=2, allow_nan=False))
    if diff_rep_ec != 0:
        raise typer.Exit(code=diff_rep_ec)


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
        _fail_cli(
            f"RFPack error: {exc}",
            code=3,
            error_code="RFPACK_LOAD_ERROR",
            as_json=as_json,
            exc=exc,
        )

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
        _fail_cli(
            f"RFPack error: {exc}",
            code=3,
            error_code="RFPACK_PROCESS_ERROR",
            as_json=as_json,
            exc=exc,
        )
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
    emb_cert = payloads.get("accuracy_certificate")
    if isinstance(emb_cert, dict) and "error_bars" in emb_cert:
        from rfauto_contract.checks.error_bar_cert import parse_error_bars_cert

        try:
            eb_parsed = parse_error_bars_cert(emb_cert)
        except ValueError as exc:
            _fail_cli(
                f"Invalid embedded error_bars certificate: {exc}",
                code=3,
                error_code="INVALID_ERROR_BAR_CERT",
                as_json=as_json,
                exc=exc,
            )
        summary["error_bars"] = eb_parsed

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
            _fail_cli(
                f"Invalid --param {entry!r}; expected key=value.",
                code=3,
                error_code="INVALID_PARAM",
                as_json=as_json,
            )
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
        _fail_cli(
            f"Fault injection error: {exc}",
            code=3,
            error_code="FAULT_INJECT_ERROR",
            as_json=as_json,
            exc=exc,
        )

    if as_json:
        doc = dict(doc)
        doc["exit_code"] = 0
        typer.echo(json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=False))
    else:
        typer.echo(
            f"Injected {doc['fault_type']} -> {doc['output_path']} "
            f"(seed={doc['seed']}, flags={','.join(doc['expected_flags'])})"
        )


def register(app: typer.Typer) -> None:
    """Register this submodule's commands onto the Typer app."""
    app.command()(diff)
    app.command()(inspect)
    app.command()(diagnose)
    app.command("batch-diagnose")(batch_diagnose_cmd)
    app.command("batch-verify")(batch_verify_cmd)
    app.command("diff-reports")(diff_reports_cmd)
    app.command("rfpack-inspect")(rfpack_inspect)
    app.command("inject-fault")(inject_fault_cmd)
