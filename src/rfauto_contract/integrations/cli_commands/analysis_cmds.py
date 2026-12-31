"""Domain physics, metrology, SI/PI, PDN, array, large-signal, and CAM signoff commands."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import typer

from rfauto_contract.core.text_io import read_text_auto
from rfauto_contract.integrations.cli_commands._common import (
    _apply_undersampling_guard,
    _fail_cli,
    _finalize_analysis_payload,
    _load_json_dict,
    _parse_complex_weights,
    _parse_diff_pairs,
    _parse_scan_angles,
)
from rfauto_contract.io.touchstone import TouchstoneLoadError, load_touchstone
from rfauto_contract.reporters.budget_report import render_budget_html, render_budget_markdown
from rfauto_contract.reporters.feasibility_report import render_feasibility_html
from rfauto_contract.services.budget import (
    LinkBudgetLoadError,
    emit_stage_contracts,
    evaluate_link_budget,
    load_budget_file,
)
from rfauto_contract.services.feasibility import compute_feasibility_map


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
    strict: Annotated[
        bool,
        typer.Option("--strict", help="Elevate WARN axes to infeasible (exit 1)."),
    ] = False,
) -> None:
    """Compute a deterministic pre-flight RF physical feasibility map across 4 bounds."""
    spec_targets_doc: dict[str, Any] | list[dict[str, Any]] | None = None
    if prior_points_file is not None:
        try:
            raw_prior = json.loads(read_text_auto(prior_points_file))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            _fail_cli(
                f"Prior points error: {exc}",
                code=3,
                error_code="JSON_LOAD_ERROR",
                as_json=(out is None),
                exc=exc,
            )
        if not isinstance(raw_prior, (dict, list)):
            _fail_cli(
                f"Prior points error: expected JSON object or array in {prior_points_file}",
                code=3,
                error_code="JSON_SCHEMA_ERROR",
                as_json=(out is None),
            )
        spec_targets_doc = raw_prior
    try:
        result = compute_feasibility_map(
            f_ghz=f_ghz,
            bw_frac=bw_frac,
            er=er,
            loss_budget_db=loss_budget_db,
            spec_targets=spec_targets_doc,
            strict=strict,
        )
    except ValueError as exc:
        _fail_cli(
            f"Feasibility input error: {exc}",
            code=3,
            error_code="FEASIBILITY_INPUT_ERROR",
            as_json=(out is None),
            exc=exc,
        )

    feasible = bool(result.get("feasible", True))
    f_ec = 0 if feasible else 1
    result = _finalize_analysis_payload(result, f_ec)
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
    if not feasible:
        raise typer.Exit(code=1)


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
    if as_json and markdown:
        _fail_cli(
            "Error: --json and --markdown are mutually exclusive on `budget`.",
            code=3,
            error_code="INVALID_FLAGS",
            as_json=as_json,
        )
    try:
        spec = load_budget_file(link_yaml)
    except LinkBudgetLoadError as exc:
        _fail_cli(
            f"Link budget error: {exc}",
            code=3,
            error_code="BUDGET_LOAD_ERROR",
            as_json=as_json,
            exc=exc,
        )

    if html_out is not None and html_out.exists() and not force:
        _fail_cli(
            f"Refusing to overwrite existing file: {html_out} (pass --force).",
            code=3,
            error_code="FILE_EXISTS",
            as_json=as_json,
        )

    if emit_contracts_dir is not None and emit_contracts_dir.exists() and not force:
        existing_yamls = list(emit_contracts_dir.glob("*.yaml"))
        if existing_yamls:
            _fail_cli(
                f"Refusing to overwrite existing stage contracts in {emit_contracts_dir} "
                "(pass --force).",
                code=3,
                error_code="FILE_EXISTS",
                as_json=as_json,
            )

    base_dir = link_yaml.resolve().parent
    try:
        res = evaluate_link_budget(spec, base_dir=base_dir)
    except LinkBudgetLoadError as exc:
        _fail_cli(
            f"Link budget error: {exc}",
            code=3,
            error_code="BUDGET_EVAL_ERROR",
            as_json=as_json,
            exc=exc,
        )

    bb_res: dict[str, Any] | None = None
    if broadband:
        from rfauto_contract.services.budget import evaluate_broadband_for_spec

        try:
            bb_res = evaluate_broadband_for_spec(spec, base_dir=base_dir)
        except (LinkBudgetLoadError, ValueError, FileNotFoundError) as exc:
            _fail_cli(
                f"Broadband budget error: {exc}",
                code=3,
                error_code="BUDGET_BROADBAND_ERROR",
                as_json=as_json,
                exc=exc,
            )

    eff_exit = int(res.exit_code)
    eff_status = res.overall_status.value
    if bb_res is not None:
        bb_ec = int(bb_res.get("exit_code", 0))
        if bb_ec > eff_exit:
            eff_exit = bb_ec
            eff_status = "FAIL" if eff_exit >= 1 else eff_status

    if html_out is not None:
        html_out.parent.mkdir(parents=True, exist_ok=True)
        res_html = (
            res.model_copy(update={"exit_code": eff_exit})
            if eff_exit != int(res.exit_code)
            else res
        )
        html_out.write_text(render_budget_html(res_html), encoding="utf-8")
        typer.echo(f"Wrote link budget HTML to {html_out}", err=True)

    if emit_contracts_dir is not None:
        written = emit_stage_contracts(res, emit_contracts_dir)
        typer.echo(f"Emitted {len(written)} stage contract(s) to {emit_contracts_dir}", err=True)

    if as_json:
        payload = res.model_dump(mode="json")
        if bb_res is not None:
            payload["broadband"] = bb_res
            if eff_exit != int(res.exit_code):
                payload["overall_status"] = eff_status
                payload["broadband_escalated"] = True
        payload = _finalize_analysis_payload(payload, eff_exit)
        typer.echo(json.dumps(payload, indent=2, allow_nan=False))
    elif markdown:
        md_txt = render_budget_markdown(res)
        if bb_res is not None and eff_exit != int(res.exit_code):
            md_txt = (
                f"> **Broadband Cascade Escalated**: status=`{bb_res.get('status')}`, "
                f"exit_code=`{eff_exit}`\n\n" + md_txt
            )
        typer.echo(md_txt)
    else:
        bb_note = ""
        if bb_res is not None:
            bb_note = (
                f" | BB={bb_res.get('status')}"
                f"(ripple={bb_res.get('mismatch_ripple_pp_db', 'N/A')} dB)"
            )
        typer.echo(
            f"[rf-contract budget] {res.name}: {eff_status} "
            f"(exit {eff_exit}) | G={res.total_gain_db} dB | "
            f"NF={res.total_nf_db} dB | IIP3={res.total_iip3_dbm} dBm | "
            f"SFDR={res.sfdr_db} dB | Bottleneck={res.bottleneck_stage or 'none'}{bb_note}"
        )

    if eff_exit != 0:
        raise typer.Exit(code=eff_exit)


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
    strict: Annotated[
        bool,
        typer.Option("--strict", help="Exit 1 on WARN or OUT_OF_SCOPE abstention."),
    ] = False,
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
        _fail_cli(
            f"Unsupported fixture mode: {mode!r} (expected 2x-thru|1x-reflect|4n|deembed)",
            code=3,
            error_code="INVALID_FIXTURE_MODE",
            as_json=as_json,
        )
    try:
        net = load_touchstone(artifact)
    except (TouchstoneLoadError, ValueError, FileNotFoundError) as exc:
        _fail_cli(
            f"Fixture load error: {exc}",
            code=3,
            error_code="FIXTURE_LOAD_ERROR",
            as_json=as_json,
            exc=exc,
        )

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
        _fail_cli(
            f"Fixture parameter error: {exc}",
            code=3,
            error_code="FIXTURE_PARAM_ERROR",
            as_json=as_json,
            exc=exc,
        )

    payload = res.model_dump(mode="json")
    ec = (
        2
        if res.status == CheckStatus.FAIL and res.tier == VerdictTier.HARD_VIOLATION
        else (1 if res.status == CheckStatus.FAIL else 0)
    )
    payload["exit_code"] = ec
    payload, ec = _apply_undersampling_guard(net, payload, strict=strict)
    payload = _finalize_analysis_payload(payload, ec)
    if as_json:
        typer.echo(json.dumps(payload, indent=2, allow_nan=False))
    else:
        typer.echo(f"{payload['status']}: {payload['message']}")
    if ec != 0:
        raise typer.Exit(code=ec)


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
    strict: Annotated[
        bool,
        typer.Option("--strict", help="Exit 1 on WARN or OUT_OF_SCOPE abstention."),
    ] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Run read-only SI/PI transient eye & simplified analytical COM/ERL signoff."""
    from typing import Literal, cast

    from rfauto_contract.checks.si_pi_channel import SiPiChannelSpec, evaluate_si_pi_channel
    from rfauto_contract.core.enums import CheckStatus, VerdictTier

    mod_low = modulation.strip().lower()
    if mod_low not in ("nrz", "pam4"):
        _fail_cli(
            f"Unsupported modulation: {modulation!r} (expected nrz|pam4)",
            code=3,
            error_code="INVALID_MODULATION",
            as_json=as_json,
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
        _fail_cli(
            f"SI/PI error: {exc}",
            code=3,
            error_code="SI_PI_ERROR",
            as_json=as_json,
            exc=exc,
        )
    payload = res.model_dump(mode="json")
    ec = (
        2
        if res.status == CheckStatus.FAIL and res.tier == VerdictTier.HARD_VIOLATION
        else (1 if res.status == CheckStatus.FAIL else 0)
    )
    payload["exit_code"] = ec
    if channel.suffix.lower() not in (".subckt", ".sp", ".cir", ".lib", ".inc"):
        try:
            net_ch = load_touchstone(channel)
        except Exception:  # noqa: BLE001
            net_ch = None
        if net_ch is not None:
            payload, ec = _apply_undersampling_guard(net_ch, payload, strict=strict)
    payload = _finalize_analysis_payload(payload, ec)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out_doc = (
            payload
            if payload.get("status") == CheckStatus.OUT_OF_SCOPE.value
            else res.details
        )
        out.write_text(
            json.dumps(out_doc, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    if as_json:
        typer.echo(json.dumps(payload, indent=2, allow_nan=False))
    else:
        typer.echo(f"{payload['status']}: {payload['message']}")
    if ec != 0:
        raise typer.Exit(code=ec)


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
    strict: Annotated[
        bool,
        typer.Option("--strict", help="Exit 1 on WARN or OUT_OF_SCOPE abstention."),
    ] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Run read-only PDN target impedance & anti-resonance signoff."""
    from typing import Literal, cast

    from rfauto_contract.checks.pdn_signoff import PdnSignoffSpec, evaluate_pdn_signoff
    from rfauto_contract.core.enums import CheckStatus, VerdictTier

    mode_low = mode.strip().lower()
    if mode_low not in ("auto", "z11", "shunt_thru_z21"):
        _fail_cli(
            f"Unsupported mode: {mode!r}",
            code=3,
            error_code="INVALID_PDN_MODE",
            as_json=as_json,
        )
    try:
        spec = PdnSignoffSpec(
            vdd_v=vdd_v,
            ripple_frac=ripple_frac,
            delta_i_max_a=delta_i_max_a,
            mode=cast(Literal["auto", "z11", "shunt_thru_z21"], mode_low),
        )
        res = evaluate_pdn_signoff(artifact, spec)
    except Exception as exc:
        _fail_cli(
            f"PDN error: {exc}",
            code=3,
            error_code="PDN_ERROR",
            as_json=as_json,
            exc=exc,
        )
    payload = res.model_dump(mode="json")
    ec = (
        2
        if res.tier == VerdictTier.HARD_VIOLATION and res.status == CheckStatus.FAIL
        else (1 if res.status == CheckStatus.FAIL else 0)
    )
    payload["exit_code"] = ec
    try:
        net_pdn = load_touchstone(artifact)
    except Exception:  # noqa: BLE001
        net_pdn = None
    if net_pdn is not None:
        payload, ec = _apply_undersampling_guard(net_pdn, payload, strict=strict)
    payload = _finalize_analysis_payload(payload, ec)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out_doc = (
            payload
            if payload.get("status") == CheckStatus.OUT_OF_SCOPE.value
            else res.details
        )
        out.write_text(
            json.dumps(out_doc, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    if as_json:
        typer.echo(json.dumps(payload, indent=2, allow_nan=False))
    else:
        typer.echo(f"{payload['status']}: {payload['message']}")
    if ec != 0:
        raise typer.Exit(code=ec)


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
        _fail_cli(
            f"Unsupported injection: {injection!r}",
            code=3,
            error_code="INVALID_INJECTION",
            as_json=as_json,
        )
    mode_low = mode.strip().lower()
    if mode_low not in ("downconvert", "upconvert"):
        _fail_cli(
            f"Unsupported mode: {mode!r}",
            code=3,
            error_code="INVALID_MODE",
            as_json=as_json,
        )
    table_override: dict[str, float] | None = None
    if spur_table_dbc is not None:
        try:
            raw_p = Path(spur_table_dbc)
            raw_txt = read_text_auto(raw_p) if raw_p.is_file() else spur_table_dbc
            parsed_tbl = json.loads(raw_txt)
            if not isinstance(parsed_tbl, dict):
                raise ValueError("--spur-table-dbc must decode to a JSON object.")
            table_override = {str(k): float(v) for k, v in parsed_tbl.items()}
        except Exception as exc:
            _fail_cli(
                f"Invalid --spur-table-dbc: {exc}",
                code=3,
                error_code="INVALID_SPUR_TABLE",
                as_json=as_json,
                exc=exc,
            )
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
        _fail_cli(
            f"Spurious plan error: {exc}",
            code=3,
            error_code="SPURIOUS_PLAN_ERROR",
            as_json=as_json,
            exc=exc,
        )
    sp_ec = 1 if res["status"] == "FAIL" else 0
    res = _finalize_analysis_payload(res, sp_ec)
    if as_json:
        typer.echo(json.dumps(res, indent=2, allow_nan=False))
    else:
        best = res["recommended_injection"]
        plan = res["plans"][best]
        typer.echo(
            f"{res['status']}: recommended={best}, hits={plan['in_band_hit_count']}, "
            f"critical={plan['critical_hit_count']}, worst={plan['worst_spur_dbc']} dBc"
        )
    if sp_ec != 0:
        raise typer.Exit(code=sp_ec)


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
    strict: Annotated[
        bool,
        typer.Option("--strict", help="Exit 1 on WARN or OUT_OF_SCOPE abstention."),
    ] = False,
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
            _fail_cli(
                f"Invalid --diff-pairs: {exc}",
                code=3,
                error_code="INVALID_DIFF_PAIRS",
                as_json=as_json,
                exc=exc,
            )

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
        _fail_cli(
            f"Stability error: {exc}",
            code=3,
            error_code="STABILITY_ERROR",
            as_json=as_json,
            exc=exc,
        )

    res["exit_code"] = 1 if res["status"] == "FAIL" else 0
    res, ec = _apply_undersampling_guard(net, res, strict=strict)
    res = _finalize_analysis_payload(res, ec)
    if as_json:
        typer.echo(json.dumps(res, indent=2, allow_nan=False))
    elif res.get("status") == "OUT_OF_SCOPE":
        typer.echo(f"{res['status']}: {res.get('message', '')}")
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
    if ec != 0:
        raise typer.Exit(code=ec)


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
    strict: Annotated[
        bool,
        typer.Option("--strict", help="Exit 1 on WARN or OUT_OF_SCOPE abstention."),
    ] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Compute TDR impedance profile and millimeter-precision discontinuity localization."""
    from typing import Literal, cast

    from rfauto_contract.checks.time_domain import check_tdr_profile
    from rfauto_contract.core.enums import CheckStatus, VerdictTier

    m_low = method.strip().lower()
    if m_low not in ("auto", "hermitian_irfft", "causal_windowed_tdr"):
        _fail_cli(
            f"Unsupported TDR method: {method!r}",
            code=3,
            error_code="INVALID_TDR_METHOD",
            as_json=as_json,
        )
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
        _fail_cli(
            f"TDR error: {exc}",
            code=3,
            error_code="TDR_ERROR",
            as_json=as_json,
            exc=exc,
        )

    payload = res.model_dump(mode="json")
    ec = (
        2
        if res.status == CheckStatus.FAIL and res.tier == VerdictTier.HARD_VIOLATION
        else (1 if res.status == CheckStatus.FAIL else 0)
    )
    payload["exit_code"] = ec
    payload, ec = _apply_undersampling_guard(net, payload, strict=strict)
    payload = _finalize_analysis_payload(payload, ec)
    if as_json:
        typer.echo(json.dumps(payload, indent=2, allow_nan=False))
    else:
        typer.echo(f"{payload['status']}: {payload['message']}")
    if ec != 0:
        raise typer.Exit(code=ec)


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
    strict: Annotated[
        bool,
        typer.Option("--strict", help="Exit 1 on WARN or OUT_OF_SCOPE abstention."),
    ] = False,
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
        _fail_cli(
            f"Filter audit error: {exc}",
            code=3,
            error_code="FILTER_AUDIT_ERROR",
            as_json=as_json,
            exc=exc,
        )

    payload = res.model_dump(mode="json")
    ec = (
        2
        if res.status == CheckStatus.FAIL and res.tier == VerdictTier.HARD_VIOLATION
        else (1 if res.status == CheckStatus.FAIL else 0)
    )
    payload["exit_code"] = ec
    payload, ec = _apply_undersampling_guard(net, payload, strict=strict)
    payload = _finalize_analysis_payload(payload, ec)
    if as_json:
        typer.echo(json.dumps(payload, indent=2, allow_nan=False))
    else:
        typer.echo(f"{payload['status']}: {payload['message']}")
    if ec != 0:
        raise typer.Exit(code=ec)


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

    doc = _load_json_dict(error_json, "VNA 12-term error box", as_json=as_json)
    error_terms = doc.get("error_terms", doc)
    if not isinstance(error_terms, dict):
        _fail_cli(
            "VNA 12-term error box error: 'error_terms' must be a JSON object.",
            code=3,
            error_code="JSON_SCHEMA_ERROR",
            as_json=as_json,
        )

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
        _fail_cli(
            f"VNA 12-term error box input error: {exc}",
            code=3,
            error_code="VNA_12TERM_ERROR",
            as_json=as_json,
            exc=exc,
        )
    payload = res.model_dump(mode="json")
    ec = (
        2
        if res.status == CheckStatus.FAIL and res.tier == VerdictTier.HARD_VIOLATION
        else (1 if res.status == CheckStatus.FAIL else 0)
    )
    payload["exit_code"] = ec
    if as_json:
        payload = _finalize_analysis_payload(payload, ec)
        typer.echo(json.dumps(payload, indent=2, allow_nan=False))
    else:
        typer.echo(f"{res.status.value}: {res.message}")
    if ec != 0:
        raise typer.Exit(code=ec)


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
    strict: Annotated[
        bool,
        typer.Option("--strict", help="Exit 1 on WARN or OUT_OF_SCOPE abstention."),
    ] = False,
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
        _fail_cli(
            f"TRL kit error: {exc}",
            code=3,
            error_code="TRL_KIT_ERROR",
            as_json=as_json,
            exc=exc,
        )

    payload = res.model_dump(mode="json")
    ec = (
        2
        if res.status == CheckStatus.FAIL and res.tier == VerdictTier.HARD_VIOLATION
        else (1 if res.status == CheckStatus.FAIL else 0)
    )
    payload["exit_code"] = ec
    for std_net in (net_t, net_r, net_l):
        payload, ec = _apply_undersampling_guard(std_net, payload, strict=strict)
        if payload.get("status") == CheckStatus.OUT_OF_SCOPE.value:
            break
    payload = _finalize_analysis_payload(payload, ec)
    if as_json:
        typer.echo(json.dumps(payload, indent=2, allow_nan=False))
    else:
        typer.echo(f"{payload['status']}: {payload['message']}")
    if ec != 0:
        raise typer.Exit(code=ec)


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
    strict: Annotated[
        bool,
        typer.Option("--strict", help="Exit 1 on WARN or OUT_OF_SCOPE abstention."),
    ] = False,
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
        _fail_cli(
            f"Array scan error: {exc}",
            code=3,
            error_code="ARRAY_SCAN_ERROR",
            as_json=as_json,
            exc=exc,
        )

    res, ec = _apply_undersampling_guard(net, res, strict=strict)
    res = _finalize_analysis_payload(res, ec)
    if as_json:
        typer.echo(json.dumps(res, indent=2, allow_nan=False))
    elif res.get("status") == "OUT_OF_SCOPE":
        typer.echo(f"{res['status']}: {res.get('message', '')}")
    else:
        typer.echo(
            f"{res['status']}: max |Gamma_active|={res['worst_active_gamma']:.4f} "
            f"({res['worst_active_s11_db']:.2f} dB), max TARC={res['worst_tarc']:.4f}, "
            f"blindness={res['scan_blindness_detected']}, "
            f"reverse_power={res['reverse_power_hazard_detected']}"
        )
    if ec != 0:
        raise typer.Exit(code=ec)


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

        if isinstance(raw, bool):
            raise ValueError(f"Boolean value not allowed in complex array: {raw!r}")
        if isinstance(raw, dict) and "re" in raw and "im" in raw:
            re_v, im_v = raw["re"], raw["im"]
            if isinstance(re_v, bool) or isinstance(im_v, bool):
                raise ValueError(f"Boolean value not allowed in complex entry: {raw!r}")
            return complex(float(re_v), float(im_v))
        if isinstance(raw, list):
            if (
                len(raw) == 2
                and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in raw)
            ):
                return complex(float(raw[0]), float(raw[1]))
            return np.asarray([_to_complex_array(x) for x in raw], dtype=np.complex128)
        return complex(float(raw), 0.0)

    doc = _load_json_dict(input_json, "NDF stability input", as_json=as_json)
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
        _fail_cli(
            f"NDF stability error: {exc}",
            code=3,
            error_code="NDF_STABILITY_ERROR",
            as_json=as_json,
            exc=exc,
        )

    ndf_ec = int(res["exit_code"])
    if as_json:
        res = _finalize_analysis_payload(res, ndf_ec)
        typer.echo(json.dumps(res, indent=2, allow_nan=False))
    else:
        typer.echo(
            f"{res['status']}: mode={res['input_mode']}, min|NDF|={res['min_ndf_dist']}, "
            f"RHP={res['rhp_poles_estimated']}, GM={res['gain_margin_db']} dB, "
            f"PM={res['phase_margin_deg']} deg"
        )
    if ndf_ec != 0:
        raise typer.Exit(code=ndf_ec)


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
        _fail_cli(
            f"Large-signal error: {exc}",
            code=3,
            error_code="LARGE_SIGNAL_ERROR",
            as_json=as_json,
            exc=exc,
        )

    ls_ec = int(res["exit_code"])
    if as_json:
        res = _finalize_analysis_payload(res, ls_ec)
        typer.echo(json.dumps(res, indent=2, allow_nan=False))
    else:
        typer.echo(
            f"{res['status']}: format={res['source_format']}, states={res['n_states']}, "
            f"opt_PAE={res['opt_pae']}, opt_Pout={res['opt_pout_dbm']} dBm, "
            f"hard={len(res['hard_violations'])}, tier2={len(res['tier2_failures'])}"
        )
    if ls_ec != 0:
        raise typer.Exit(code=ls_ec)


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
        typer.Option(
            "--ipc356",
            help=(
                "Optional IPC-D-356A (.d356) bare-board netlist "
                "(lvs.expected_nets must list all connected nets, incl. GND/power)."
            ),
        ),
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
        _fail_cli(
            "CAM signoff error: provide a manifest path or at least one --cam-equiv-json.",
            code=3,
            error_code="MISSING_INPUT",
            as_json=as_json,
        )

    doc = (
        _load_json_dict(manifest, "CAM signoff manifest", as_json=as_json)
        if manifest is not None
        else {}
    )
    eq_docs: list[dict[str, Any]] = []
    for eq_path in cam_equiv_json or ():
        eq_docs.append(_load_json_dict(eq_path, "Helm cam-equiv JSON", as_json=as_json))

    try:
        parsed = CamSignoffManifest.model_validate(doc)
        report = evaluate_cam_signoff(
            parsed,
            ipc356_path=ipc356,
            cad_snp_path=cad_snp,
            cam_snp_path=cam_snp,
            cam_equiv_docs=eq_docs or None,
        )
    except ValidationError as exc:
        _cam_equiv_keys = (
            "ref_copper_layers",
            "cand_copper_layers",
            "max_hausdorff_um",
            "xor_area_ratio",
        )
        geom_nested = doc.get("geometric_equiv")
        is_top_cam_equiv = any(k in doc for k in _cam_equiv_keys)
        is_nested_cam_equiv = isinstance(geom_nested, dict) and any(
            k in geom_nested for k in _cam_equiv_keys
        )
        if manifest is not None and (is_top_cam_equiv or is_nested_cam_equiv):
            loc = (
                "manifest['geometric_equiv']"
                if is_nested_cam_equiv and not is_top_cam_equiv
                else str(manifest)
            )
            _fail_cli(
                f"{loc} looks like an rfauto-helm cam-equiv receipt, not a CAM signoff "
                "manifest. Pass it via --cam-equiv-json <file> instead of embedding or passing "
                "it as the positional [manifest] argument.",
                code=3,
                error_code="CAM_EQUIV_PASSED_AS_MANIFEST",
                as_json=as_json,
                exc=exc,
            )
        _fail_cli(
            f"CAM signoff error: {exc}",
            code=3,
            error_code="CAM_SIGNOFF_ERROR",
            as_json=as_json,
            exc=exc,
        )
    except (OSError, ValueError) as exc:
        _fail_cli(
            f"CAM signoff error: {exc}",
            code=3,
            error_code="CAM_SIGNOFF_ERROR",
            as_json=as_json,
            exc=exc,
        )

    cam_ec = int(report["exit_code"])
    if as_json:
        report = _finalize_analysis_payload(report, cam_ec)
        typer.echo(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    else:
        typer.echo(
            f"{report['overall_status']}: {report['design_name']} "
            f"(pass={report['passed_count']}, fail={report['failed_count']}, "
            f"oos={report['out_of_scope_count']})"
        )
    if cam_ec != 0:
        raise typer.Exit(code=cam_ec)


def register(app: typer.Typer) -> None:
    """Register this submodule's commands onto the Typer app."""
    app.command()(feasibility)
    app.command()(budget)
    app.command("fixture")(fixture_cmd)
    app.command("si-pi")(si_pi_cmd)
    app.command("pdn")(pdn_cmd)
    app.command("spurious")(spurious_cmd)
    app.command("stability")(stability_cmd)
    app.command("tdr")(tdr_cmd)
    app.command("filter-audit")(filter_audit_cmd)
    app.command("vna-12term")(vna_12term_cmd)
    app.command("trl-kit")(trl_kit_cmd)
    app.command("array-scan")(array_scan_cmd)
    app.command("ndf-stability")(ndf_stability_cmd)
    app.command("large-signal")(large_signal_cmd)
    app.command("cam-signoff")(cam_signoff_cmd)
