"""Optional MCP server: 24 read-only tools + 1 fixture-writing tool + 2 catalog resources.

All tools are strictly read-only except ``rf_inject_fault``, which writes a fault-injected
copy of an input Touchstone file (never mutating the source file) for referee self-testing.
The tool & resource functions require zero MCP SDK dependency and can be imported directly.
Installing ``pip install -e ".[mcp]"`` enables ``create_mcp_server()`` and
``run_stdio_server()`` via lazy imports.
"""

from __future__ import annotations

import json
import zipfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import numpy as np

from rfauto_contract.checks.corners import evaluate_corners
from rfauto_contract.core.enums import CheckStatus
from rfauto_contract.core.renorm import renormalize_network
from rfauto_contract.engine.batch import batch_diagnose_dir
from rfauto_contract.engine.runner import ContractRunner, diff_networks
from rfauto_contract.io.contract_loader import (
    ContractLoadError,
    load_contract,
    load_contract_from_text,
)
from rfauto_contract.io.rfpack import load_rfpack
from rfauto_contract.io.touchstone import TouchstoneLoadError, load_touchstone
from rfauto_contract.services.budget import (
    LinkBudgetLoadError,
    evaluate_link_budget,
    load_budget_from_text,
)
from rfauto_contract.services.catalog import RuleCatalogService
from rfauto_contract.services.diagnosis import diagnose_network
from rfauto_contract.services.feasibility import compute_feasibility_map
from rfauto_contract.services.matching import synthesize_l_match


def rf_check_bounds(contract_yaml: str) -> dict[str, Any]:
    """Evaluate pre-flight RF-Bounds rules from a raw YAML contract string."""
    try:
        loaded = load_contract_from_text(contract_yaml, source_name="mcp_inline.yaml")
    except ContractLoadError as exc:
        return {"error": str(exc), "exit_code": 3, "is_error": True}

    report = ContractRunner().run_loaded(loaded, bounds_only=True)
    out = report.model_dump(mode="json")
    out["is_error"] = report.exit_code != 0
    return out


def rf_check_contract(
    contract_path: str,
    artifact_overrides: Mapping[str, str | Path | list[str | Path]] | None = None,
) -> dict[str, Any]:
    """Run full contract verification on a YAML file with optional artifact overrides."""
    try:
        report = ContractRunner().run_file(
            contract_path,
            bounds_only=False,
            artifact_overrides=artifact_overrides,
        )
    except ContractLoadError as exc:
        return {"error": str(exc), "exit_code": 3, "is_error": True}
    out = report.model_dump(mode="json")
    out["is_error"] = report.exit_code != 0
    return out


def rf_audit_sparam(
    touchstone_path: str,
    *,
    passive: bool = True,
    reciprocal: bool = True,
    artifact_origin: str = "em_simulation",
    origin: str | None = None,
    measured_mask: list[list[bool]] | None = None,
    z_ref_ohm: float | None = None,
    eps_eff: float | None = None,
    include_stability: bool = False,
    strict: bool = False,
    differential_pairs: list[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """Audit a Touchstone (.sNp / .ts / .cti / .mdf) file with forensics, TDR & root causes."""
    import hashlib

    raw_origin = artifact_origin
    if origin is not None:
        if artifact_origin != "em_simulation" and origin.strip() != artifact_origin.strip():
            return {
                "error": (
                    f"Conflicting origin arguments: origin={origin!r} vs "
                    f"artifact_origin={artifact_origin!r}."
                ),
                "exit_code": 3,
                "is_error": True,
            }
        raw_origin = origin

    try:
        net = load_touchstone(touchstone_path)
        src_p = Path(touchstone_path)
        ts_sha = hashlib.sha256(src_p.read_bytes()).hexdigest() if src_p.is_file() else None
    except (TouchstoneLoadError, OSError) as exc:
        return {"error": str(exc), "exit_code": 3, "is_error": True}

    if z_ref_ohm is not None:
        try:
            net = renormalize_network(net, z_ref=float(z_ref_ohm))
        except ValueError as exc:
            return {"error": str(exc), "exit_code": 3, "is_error": True}

    mask_arr: np.ndarray | None = None
    if measured_mask is not None:
        mask_arr = np.asarray(measured_mask, dtype=bool)
        if mask_arr.shape != (net.n_ports, net.n_ports):
            return {
                "error": (
                    f"measured_mask shape {mask_arr.shape} does not match "
                    f"({net.n_ports}, {net.n_ports})."
                ),
                "exit_code": 3,
                "is_error": True,
            }

    origin_val = str(raw_origin).strip()
    origin_inferred = False
    origin_reason = ""
    if origin_val == "auto":
        from rfauto_contract.engine.batch import infer_origin_with_reason

        eff_origin, origin_reason = infer_origin_with_reason(src_p)
        origin_inferred = True
    else:
        eff_origin = origin_val

    try:
        report = diagnose_network(
            net,
            origin=eff_origin,
            eps_eff=eps_eff,
            include_stability=include_stability,
            measured_mask=mask_arr,
            differential_pairs=differential_pairs,
            z_ref_ohm=z_ref_ohm,
        )
    except ValueError as exc:
        return {"error": str(exc), "exit_code": 3, "is_error": True}
    filtered = [
        r
        for r in report.results
        if (passive or r.rule_id != "checks.forensics.passivity")
        and (reciprocal or r.rule_id != "checks.forensics.reciprocity")
    ]
    mask_ignored = any(r.details.get("measured_mask_ignored") for r in filtered)
    partial_incomplete = any(
        r.details.get("partial_necessary_condition_only")
        or r.details.get("full_passivity_proven") is False
        for r in filtered
    )
    core_forensics_oos = any(
        r.rule_id in ("checks.forensics.passivity", "checks.forensics.reciprocity")
        and r.status == CheckStatus.OUT_OF_SCOPE
        for r in filtered
    )
    evidence_incomplete = bool(mask_ignored or partial_incomplete or core_forensics_oos)
    corrupt_fail = any(
        r.status == CheckStatus.FAIL
        and r.rule_id in ("checks.forensics.integrity", "checks.forensics.noise_integrity")
        for r in filtered
    )
    failed_rules = [r for r in filtered if r.status == CheckStatus.FAIL]
    is_active = bool(report.metadata.get("detected_active", False))
    active_expected_only = bool(
        is_active
        and failed_rules
        and all(
            r.rule_id
            in (
                "checks.forensics.passivity",
                "checks.forensics.reciprocity",
                "checks.forensics.intergrid_passivity",
            )
            for r in failed_rules
        )
    )
    any_warn = any(r.status == CheckStatus.WARN for r in filtered)
    forensics_clean = not failed_rules
    execution_success = not any(r.status == CheckStatus.ERROR for r in filtered)
    if corrupt_fail:
        overall_status = CheckStatus.FAIL.value
        exit_code = 2
    elif failed_rules and not active_expected_only:
        overall_status = CheckStatus.FAIL.value
        exit_code = 1
    elif active_expected_only:
        overall_status = CheckStatus.WARN.value
        exit_code = 1 if (evidence_incomplete or strict) else 0
    elif evidence_incomplete:
        overall_status = CheckStatus.OUT_OF_SCOPE.value
        exit_code = 1
    elif any_warn:
        overall_status = CheckStatus.WARN.value
        exit_code = 1 if strict else 0
    else:
        overall_status = CheckStatus.PASS.value
        exit_code = 0

    blocking_reasons: list[str] = []
    if mask_ignored:
        blocking_reasons.append("measured_mask_ignored")
    if partial_incomplete:
        blocking_reasons.append("partial_measured_mask:passivity_necessary_only")
    if core_forensics_oos:
        for r in filtered:
            if (
                r.rule_id in ("checks.forensics.passivity", "checks.forensics.reciprocity")
                and r.status == CheckStatus.OUT_OF_SCOPE
            ):
                blocking_reasons.append(f"core_forensics_out_of_scope:{r.rule_id}")
    if not forensics_clean:
        blocking_reasons.append("forensics_not_clean")
    if corrupt_fail:
        blocking_reasons.append("hard_violation")
    evidence_complete = bool(not evidence_incomplete)
    physics_verified = bool(forensics_clean and not corrupt_fail and evidence_complete)
    cred_states: dict[str, Any] = {
        "schema_version": "1.0",
        "execution_success": execution_success,
        "numerically_converged": None,
        "evidence_complete": evidence_complete,
        "physics_verified": physics_verified,
        "spec_satisfied": None,
        "eligible_for_ranking": bool(
            execution_success and evidence_complete and physics_verified
        ),
        "signoff_eligible": False,
        "blocking_reasons": blocking_reasons,
    }
    out: dict[str, Any] = {
        "source_path": str(net.source_path) if net.source_path else touchstone_path,
        "touchstone_sha256": ts_sha,
        "n_ports": net.n_ports,
        "n_freqs": net.n_freqs,
        "f_min_ghz": report.metadata.get("f_min_ghz"),
        "f_max_ghz": report.metadata.get("f_max_ghz"),
        "detected_active": bool(report.metadata.get("detected_active", False)),
        "active_summary": report.metadata.get("active_summary"),
        "z_ref_ohm": float(z_ref_ohm) if z_ref_ohm is not None else None,
        "artifact_origin": eff_origin,
        "overall_status": overall_status,
        "has_hard_violation": corrupt_fail,
        "forensics_clean": forensics_clean,
        "credibility_states": cred_states,
        "exit_code": exit_code,
        "is_error": exit_code != 0,
        "root_causes": report.metadata.get("root_causes", []),
        "results": [r.model_dump(mode="json") for r in filtered],
    }
    if origin_inferred:
        out["origin"] = eff_origin
        out["origin_inferred"] = True
        out["origin_inference_reason"] = origin_reason
    if include_stability and "stability_analysis" in report.metadata:
        out["stability_analysis"] = report.metadata["stability_analysis"]
    return out


def rf_diff_sparams(
    base_path: str,
    candidate_path: str,
    contract_path: str | None = None,
    *,
    arbitrate: bool = False,
    max_mag_diff_db: float | None = None,
    max_complex_rel_err: float | None = None,
    fail_on_divergence: bool = False,
    fail_on_out_of_scope: bool = False,
    symmetric: bool = False,
    fail_on_disagreement: bool = False,
    port_map: list[int] | None = None,
    auto_align_ports: bool = False,
) -> dict[str, Any]:
    """Compute semantic diff or decoupled dual-solver arbitration between two .sNp files."""
    try:
        base_net = load_touchstone(base_path)
        cand_net = load_touchstone(candidate_path)
        spec = load_contract(contract_path).spec if contract_path is not None else None
    except (ContractLoadError, TouchstoneLoadError) as exc:
        return {"error": str(exc), "exit_code": 3, "is_error": True}
    if arbitrate:
        from rfauto_contract.checks.arbitration import arbitrate_solvers
        from rfauto_contract.core.ports import infer_port_alignment, permute_network

        if port_map is not None:
            try:
                cand_net = permute_network(cand_net, port_map)
            except ValueError as exc:
                return {"error": str(exc), "exit_code": 3, "is_error": True}
        elif auto_align_ports:
            inferred = infer_port_alignment(base_net, cand_net)
            if inferred is not None and inferred != list(range(1, base_net.n_ports + 1)):
                cand_net = permute_network(cand_net, inferred)
        arb_kw: dict[str, Any] = {}
        if max_mag_diff_db is not None:
            arb_kw["max_mag_diff_db"] = max_mag_diff_db
        if max_complex_rel_err is not None:
            arb_kw["max_complex_rel_err"] = max_complex_rel_err
        arb = arbitrate_solvers(base_net, cand_net, **arb_kw)
        data = arb.model_dump(mode="json")
        ec = (
            2
            if arb.status == CheckStatus.FAIL and arb.tier.value == "HARD_VIOLATION"
            else (
                1
                if (
                    arb.status == CheckStatus.FAIL
                    or (fail_on_out_of_scope and arb.status == CheckStatus.OUT_OF_SCOPE)
                )
                else 0
            )
        )
        data["exit_code"] = ec
        data["is_error"] = ec != 0
        return data
    try:
        out = diff_networks(
            base_net,
            cand_net,
            spec,
            max_mag_diff_db=max_mag_diff_db,
            max_complex_rel_err=max_complex_rel_err,
            symmetric=symmetric,
            fail_on_disagreement=fail_on_disagreement,
            port_map=port_map,
            auto_align_ports=auto_align_ports,
        )
    except ValueError as exc:
        return {"error": str(exc), "exit_code": 3, "is_error": True}
    if symmetric or fail_on_disagreement:
        fail_flag = bool(
            out.get("any_disagreement", False)
            or (fail_on_divergence and out.get("diverged", False))
            or (fail_on_out_of_scope and out.get("diff_status") == "OUT_OF_SCOPE")
        )
    else:
        fail_flag = bool(
            out.get("any_regression", False)
            or (fail_on_divergence and out.get("diverged", False))
            or (fail_on_out_of_scope and out.get("diff_status") == "OUT_OF_SCOPE")
        )
    out["exit_code"] = 1 if fail_flag else 0
    out["is_error"] = fail_flag
    return out


def rf_calc_link_budget(
    budget_yaml: str,
    *,
    base_dir: str | None = None,
    broadband: bool = False,
) -> dict[str, Any]:
    """Evaluate a cascaded RF link budget YAML (optional broadband Redheffer cascade)."""
    try:
        spec = load_budget_from_text(budget_yaml, source_name="mcp_inline_budget.yaml")
    except LinkBudgetLoadError as exc:
        return {"error": str(exc), "exit_code": 3, "is_error": True}

    eff_base = Path(base_dir) if base_dir is not None else None
    try:
        res = evaluate_link_budget(spec, base_dir=eff_base)
    except LinkBudgetLoadError as exc:
        return {"error": str(exc), "exit_code": 3, "is_error": True}
    out = res.model_dump(mode="json")
    eff_exit = int(res.exit_code)
    if broadband:
        from rfauto_contract.services.budget import evaluate_broadband_for_spec

        try:
            bb = evaluate_broadband_for_spec(spec, base_dir=eff_base)
        except (LinkBudgetLoadError, ValueError, FileNotFoundError) as exc:
            return {"error": str(exc), "exit_code": 3, "is_error": True}
        out["broadband"] = bb
        bb_ec = int(bb.get("exit_code", 0))
        if bb_ec > eff_exit:
            eff_exit = bb_ec
            out["overall_status"] = "FAIL" if eff_exit >= 1 else out.get("overall_status")
            out["broadband_escalated"] = True
    out["exit_code"] = eff_exit
    out["is_error"] = eff_exit != 0
    return out


def rf_check_feasibility(
    f_ghz: float,
    bw_frac: float,
    *,
    er: float | None = None,
    loss_budget_db: float | None = None,
    prior_points: list[dict[str, Any]] | None = None,
    spec_targets: dict[str, Any] | list[dict[str, Any]] | None = None,
    strict: bool = False,
) -> dict[str, Any]:
    """Evaluate 4 independent pre-flight RF bounds with minimal relaxation hints."""
    try:
        out = compute_feasibility_map(
            f_ghz=f_ghz,
            bw_frac=bw_frac,
            er=er,
            loss_budget_db=loss_budget_db,
            prior_points=prior_points,
            spec_targets=spec_targets,
            strict=strict,
        )
    except ValueError as exc:
        return {"error": str(exc), "exit_code": 3, "is_error": True}
    ok = bool(out.get("feasible", False))
    out["exit_code"] = 0 if ok else 1
    out["is_error"] = not ok
    return out


def rf_inspect_rfpack(
    rfpack_path: str,
    contract_path: str | None = None,
) -> dict[str, Any]:
    """Validate and inspect a neutral .rfpack.zip bundle (SHA-256 + optional contract check)."""
    try:
        loaded = load_rfpack(rfpack_path)
    except (
        FileNotFoundError,
        zipfile.BadZipFile,
        OSError,
        ValueError,
        KeyError,
        json.JSONDecodeError,
    ) as exc:
        return {"error": str(exc), "exit_code": 3, "is_error": True}

    payloads: dict[str, Any] = loaded["payloads"]
    out: dict[str, Any] = {
        "valid": True,
        "manifest": loaded["manifest"],
        "touchstone_name": loaded["touchstone_name"],
        "touchstone_sha256": loaded["touchstone_sha256"],
        "sha256_verified": loaded["sha256_verified"],
        "payload_keys": sorted(payloads.keys()),
        "payloads": payloads,
        "exit_code": 0 if loaded["sha256_verified"] else 2,
        "is_error": not bool(loaded["sha256_verified"]),
    }
    try:
        rep = ContractRunner().run_rfpack(rfpack_path, contract=contract_path)
    except (ContractLoadError, TouchstoneLoadError, OSError, ValueError) as exc:
        return {"error": str(exc), "exit_code": 3, "is_error": True}
    warnings_list = [
        r.model_dump(mode="json") for r in rep.results if r.status == CheckStatus.WARN
    ]
    failures_list = [
        r.model_dump(mode="json")
        for r in rep.results
        if r.status in (CheckStatus.FAIL, CheckStatus.ERROR)
    ]
    out["contract_report"] = rep.model_dump(mode="json")
    out["overall_status"] = rep.overall_status.value
    out["forensics_clean"] = bool(rep.forensics_clean)
    out["warnings"] = warnings_list
    out["failures"] = failures_list
    out["root_causes"] = list(rep.metadata.get("root_causes") or [])
    if rep.exit_code > int(out["exit_code"]):
        out["exit_code"] = rep.exit_code
    if int(out["exit_code"]) == 2 and out.get("overall_status") in ("PASS", "WARN", "OUT_OF_SCOPE"):
        out["overall_status"] = "FAIL"
    out["is_error"] = int(out["exit_code"]) != 0
    return out


def rf_batch_diagnose(
    directory: str,
    *,
    origin: str = "auto",
    workers: int = 4,
    use_cache: bool = False,
) -> dict[str, Any]:
    """Run read-only parallel Touchstone diagnosis across a folder."""
    try:
        res = batch_diagnose_dir(directory, origin=origin, workers=workers, use_cache=use_cache)
    except (FileNotFoundError, ValueError) as exc:
        return {"error": str(exc), "exit_code": 3, "is_error": True}
    has_err = bool(res.get("parse_errors", 0) or res.get("runtime_errors", 0))
    res["exit_code"] = 3 if has_err else 0
    res["is_error"] = has_err
    return res


def rf_check_corners(
    contract_path: str,
    corner_paths: list[str],
    *,
    artifact_origin: str | None = None,
) -> dict[str, Any]:
    """Evaluate process-corner Touchstone files for yield, Cpk, and Clopper-Pearson LCB."""
    try:
        loaded = load_contract(contract_path)
        nets = [load_touchstone(p) for p in corner_paths]
        spec = loaded.spec
        if artifact_origin is not None:
            dev = spec.device.model_copy(update={"artifact_origin": artifact_origin})
            spec = spec.model_copy(update={"device": dev})
    except (ContractLoadError, TouchstoneLoadError, ValueError) as exc:
        return {"error": str(exc), "exit_code": 3, "is_error": True}
    res = evaluate_corners(spec, nets)
    out = res.model_dump(mode="json")
    ec = (
        2
        if res.status == CheckStatus.FAIL and res.tier.value == "HARD_VIOLATION"
        else (1 if res.status == CheckStatus.FAIL else 0)
    )
    out["exit_code"] = ec
    out["is_error"] = ec != 0
    return out


def rf_synthesize_l_match(
    touchstone_path: str,
    *,
    freq_hz: float | None = None,
    z0_ohm: float = 50.0,
    port: int = 1,
) -> dict[str, Any]:
    """Synthesize closed-form 2-element lossless L-section matching networks (Pozar §5.2)."""
    try:
        net = load_touchstone(touchstone_path)
    except TouchstoneLoadError as exc:
        return {"error": str(exc), "exit_code": 3, "is_error": True}
    out = synthesize_l_match(net, freq_hz=freq_hz, z0_ohm=z0_ohm, port=port)
    ok = bool(out.get("feasible", False))
    out["exit_code"] = 0 if ok else 1
    out["is_error"] = not ok
    return out


def rf_audit_si_pi_channel(
    touchstone_path: str,
    *,
    bit_rate_gbps: float = 112.0,
    modulation: Literal["nrz", "pam4"] = "pam4",
    v_swing_v: float = 0.8,
    ctle_boost_db: float = 0.0,
    dfe_taps: int = 0,
    min_eye_height_mv: float = 15.0,
    min_eye_width_ui: float = 0.20,
    min_com_db: float = 3.0,
    min_erl_db: float = 10.0,
    optimize_eq: bool = False,
    fext_paths: list[str] | None = None,
    next_paths: list[str] | None = None,
    diff_pairs: list[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """Read-only SI/PI channel signoff (.sNp/.subckt: COM + ERL + EQ + FEXT/NEXT)."""
    from rfauto_contract.checks.si_pi_channel import SiPiChannelSpec, evaluate_si_pi_channel

    try:
        spec_kw: dict[str, Any] = {
            "bit_rate_gbps": bit_rate_gbps,
            "modulation": modulation,
            "v_swing_v": v_swing_v,
            "ctle_boost_db": ctle_boost_db,
            "dfe_taps": dfe_taps,
            "min_eye_height_mv": min_eye_height_mv,
            "min_eye_width_ui": min_eye_width_ui,
            "min_com_db": min_com_db,
            "min_erl_db": min_erl_db,
            "optimize_eq": optimize_eq,
        }
        if diff_pairs is not None:
            spec_kw["diff_pairs"] = diff_pairs
        spec = SiPiChannelSpec(**spec_kw)
        # evaluate_si_pi_channel handles both Touchstone (.sNp) and SPICE .subckt natively.
        res = evaluate_si_pi_channel(
            touchstone_path,
            spec,
            fext_aggressors=fext_paths,
            next_aggressors=next_paths,
        )
    except (TouchstoneLoadError, ValueError, FileNotFoundError) as exc:
        return {"error": str(exc), "exit_code": 3, "is_error": True}
    out = res.model_dump(mode="json")
    out["exit_code"] = (
        2
        if res.status == CheckStatus.FAIL and res.tier.value == "HARD_VIOLATION"
        else 1
        if res.status == CheckStatus.FAIL
        else 0
    )
    out["is_error"] = out["exit_code"] != 0
    json.dumps(out, allow_nan=False)
    return out


def rf_audit_pdn_signoff(
    touchstone_path: str,
    *,
    vdd_v: float = 1.0,
    delta_i_max_a: float = 10.0,
    ripple_frac: float = 0.05,
    mode: Literal["auto", "z11", "shunt_thru_z21"] = "auto",
) -> dict[str, Any]:
    """Read-only PDN target-impedance & anti-resonance signoff from a 1/2-port Touchstone file."""
    from rfauto_contract.checks.pdn_signoff import (
        PdnSignoffSpec,
        evaluate_pdn_signoff,
    )

    try:
        net = load_touchstone(touchstone_path)
        spec = PdnSignoffSpec(
            vdd_v=vdd_v,
            delta_i_max_a=delta_i_max_a,
            ripple_frac=ripple_frac,
            mode=mode,
        )
    except (TouchstoneLoadError, ValueError) as exc:
        return {"error": str(exc), "exit_code": 3, "is_error": True}
    res = evaluate_pdn_signoff(net, spec)
    out = res.model_dump(mode="json")
    out["exit_code"] = (
        2
        if res.status == CheckStatus.FAIL and res.tier.value == "HARD_VIOLATION"
        else 1
        if res.status == CheckStatus.FAIL
        else 0
    )
    out["is_error"] = out["exit_code"] != 0
    json.dumps(out, allow_nan=False)
    return out


def rf_audit_fixture(
    touchstone_path: str,
    *,
    mode: Literal["2x-thru", "1x-reflect", "4n", "deembed"] = "2x-thru",
    port: int = 1,
    z_ref_ohm: float = 50.0,
    eps_eff: float | None = None,
) -> dict[str, Any]:
    """Read-only IEEE Std 370 fixture & de-embedding quality forensics (.sNp/.cti/.mdf)."""
    from rfauto_contract.checks.fixture_forensics import (
        check_deembed_quality,
        check_fixture_1x_reflect,
        check_fixture_2x_thru,
        check_fixture_4n,
    )

    mode_key = mode.strip().lower()
    if mode_key not in ("2x-thru", "1x-reflect", "4n", "deembed"):
        return {
            "error": f"Unsupported mode {mode!r}; expected 2x-thru|1x-reflect|4n|deembed.",
            "exit_code": 3,
            "is_error": True,
        }
    try:
        net = load_touchstone(touchstone_path)
        if mode_key == "2x-thru":
            res = check_fixture_2x_thru(net, z_ref_ohm=z_ref_ohm, eps_eff=eps_eff)
        elif mode_key == "1x-reflect":
            res = check_fixture_1x_reflect(net, port=port, z_ref_ohm=z_ref_ohm, eps_eff=eps_eff)
        elif mode_key == "4n":
            res = check_fixture_4n(net, z_ref_ohm=z_ref_ohm)
        else:
            res = check_deembed_quality(net, z_ref_ohm=z_ref_ohm, eps_eff=eps_eff)
    except (TouchstoneLoadError, ValueError, FileNotFoundError) as exc:
        return {"error": str(exc), "exit_code": 3, "is_error": True}
    out = res.model_dump(mode="json")
    out["exit_code"] = (
        2
        if res.status == CheckStatus.FAIL and res.tier.value == "HARD_VIOLATION"
        else 1
        if res.status == CheckStatus.FAIL
        else 0
    )
    out["is_error"] = out["exit_code"] != 0
    json.dumps(out, allow_nan=False)
    return out


def rf_resource_bounds_catalog() -> str:
    """Return JSON catalog of all 41 RF-Bounds rules (31 core_rf + 10 rf_system) and presets."""
    from rfauto_contract.bounds.catalog_meta import BOUNDS_AUDIT_BY_RULE_ID

    summary = RuleCatalogService().summary()
    enriched: list[dict[str, Any]] = []
    for item in summary["bounds"]:
        meta = BOUNDS_AUDIT_BY_RULE_ID.get(item["rule_id"], {})
        enriched.append(
            {
                **item,
                "b_code": meta.get("b_code"),
                "fidelity_tier": meta.get("fidelity_tier"),
                "sympy_verified": bool(meta),
            }
        )
    return json.dumps(
        {
            "version": summary["version"],
            "bounds_count": summary["bounds_count"],
            "core_rf_count": summary["core_rf_count"],
            "rf_system_count": summary["rf_system_count"],
            "bounds": enriched,
        },
        indent=2,
        allow_nan=False,
    )


def rf_resource_metrics_catalog() -> str:
    """Return JSON catalog of all 29 declarative metrics."""
    summary = RuleCatalogService().summary()
    return json.dumps(
        {
            "version": summary["version"],
            "metrics_count": summary["metrics_count"],
            "metrics": summary["metrics"],
        },
        indent=2,
        allow_nan=False,
    )


def rf_inject_fault(
    source_path: str,
    fault_type: str,
    out_path: str,
    *,
    manifest_path: str | None = None,
    seed: int = 42,
    params: dict[str, Any] | None = None,
    fmt: str = "RI",
    force: bool = False,
) -> dict[str, Any]:
    """[WRITE FIXTURE] Inject a physical fault into a NEW copy of a Touchstone file.

    Sole file-generating tool in this MCP server; never mutates ``source_path``.
    """
    from rfauto_contract.forensics.fault_injector import inject_fault_file

    try:
        doc = inject_fault_file(
            source_path,
            fault_type,
            out_path,
            manifest_path=manifest_path,
            seed=seed,
            params=params,
            fmt=fmt,
            force=force,
        )
    except (TouchstoneLoadError, ValueError, FileExistsError, OSError) as exc:
        return {"error": str(exc), "exit_code": 3, "is_error": True}
    doc["exit_code"] = 0
    doc["is_error"] = False
    json.dumps(doc, allow_nan=False)
    return doc


def rf_analyze_stability(
    touchstone_path: str,
    *,
    band_hz: tuple[float, float] | None = None,
    require_unconditional: bool = False,
    differential_pairs: list[tuple[int, int]] | None = None,
    z_ref_ohm: float = 50.0,
) -> dict[str, Any]:
    """Compute 2-port stability (K/B1/mu1/mu2/circles/MAG/MSG) or N-port passivity check."""
    from rfauto_contract.bounds.stability_circles import compute_stability_analysis

    try:
        net = load_touchstone(touchstone_path)
        res = compute_stability_analysis(
            net,
            band_hz=band_hz,
            require_unconditional=require_unconditional,
            differential_pairs=differential_pairs,
            z_ref=z_ref_ohm,
        )
    except (TouchstoneLoadError, ValueError, FileNotFoundError) as exc:
        return {"error": str(exc), "exit_code": 3, "is_error": True}
    res["exit_code"] = 1 if res["status"] == "FAIL" else 0
    res["is_error"] = res["status"] == "FAIL"
    json.dumps(res, allow_nan=False)
    return res


def rf_verify_batch(
    touchstone_paths: list[str],
    *,
    contract_path: str | None = None,
    origin: str = "em_simulation",
    include_stability: bool = False,
    eps_eff: float | None = None,
    max_workers: int = 1,
) -> dict[str, Any]:
    """Statelessly verify a batch of Touchstone files (zero cache, zero mutation)."""
    from rfauto_contract.services.batch_verify import verify_network_batch

    try:
        verdicts = verify_network_batch(
            touchstone_paths,
            contract=contract_path,
            origin=origin,
            include_stability=include_stability,
            eps_eff=eps_eff,
            max_workers=max_workers,
        )
    except (ContractLoadError, ValueError, FileNotFoundError) as exc:
        return {"error": str(exc), "exit_code": 3, "is_error": True}
    worst_ec = max((int(v.get("exit_code", 0)) for v in verdicts), default=0)
    out: dict[str, Any] = {
        "count": len(verdicts),
        "passed": sum(1 for v in verdicts if v.get("ok")),
        "failed": sum(1 for v in verdicts if not v.get("ok")),
        "verdicts": verdicts,
        "exit_code": worst_ec,
        "is_error": worst_ec != 0,
    }
    json.dumps(out, allow_nan=False)
    return out


def rf_audit_filter(
    touchstone_path: str,
    *,
    f0_hz: float | None = None,
    bw_hz: float | None = None,
    order: int | None = None,
    passband_rl_gate_db: float = 8.0,
    z_ref_ohm: float = 50.0,
) -> dict[str, Any]:
    """Read-only filter forensics: poles/zeros, Q_u, and T-10 gated Cameron N+2 synthesis."""
    from rfauto_contract.checks.filter_forensics import audit_filter_network

    try:
        net = load_touchstone(touchstone_path)
        res = audit_filter_network(
            net,
            f0_hz=f0_hz,
            bw_hz=bw_hz,
            n_order=order,
            passband_rl_gate_db=passband_rl_gate_db,
            z_ref_ohm=z_ref_ohm,
        )
    except (TouchstoneLoadError, ValueError, FileNotFoundError) as exc:
        return {"error": str(exc), "exit_code": 3, "is_error": True}
    out = res.model_dump(mode="json")
    out["exit_code"] = (
        2
        if res.status == CheckStatus.FAIL and res.tier.value == "HARD_VIOLATION"
        else 1
        if res.status == CheckStatus.FAIL
        else 0
    )
    out["is_error"] = out["exit_code"] != 0
    json.dumps(out, allow_nan=False)
    return out


def rf_plan_spurious(
    f_rf_min_ghz: float,
    f_rf_max_ghz: float,
    f_if_min_ghz: float,
    f_if_max_ghz: float,
    *,
    f_lo_min_ghz: float | None = None,
    f_lo_max_ghz: float | None = None,
    injection: Literal["high_side", "low_side", "auto"] = "auto",
    mode: Literal["downconvert", "upconvert"] = "downconvert",
    max_m: int = 5,
    max_n: int = 5,
    guard_band_mhz: float = 0.0,
    target_sfdr_dbc: float = 55.0,
    spur_table_dbc: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Enumerate mixer spurious products (m*f_LO +/- n*f_RF) via interval arithmetic."""
    from pydantic import ValidationError

    from rfauto_contract.services.spurious_plan import SpuriousPlanSpec, evaluate_spurious_plan

    try:
        spec = SpuriousPlanSpec(
            f_rf_min_hz=f_rf_min_ghz * 1e9,
            f_rf_max_hz=f_rf_max_ghz * 1e9,
            f_if_min_hz=f_if_min_ghz * 1e9,
            f_if_max_hz=f_if_max_ghz * 1e9,
            f_lo_min_hz=(f_lo_min_ghz * 1e9) if f_lo_min_ghz is not None else None,
            f_lo_max_hz=(f_lo_max_ghz * 1e9) if f_lo_max_ghz is not None else None,
            injection=injection,
            mode=mode,
            max_m=max_m,
            max_n=max_n,
            guard_band_hz=guard_band_mhz * 1e6,
            target_sfdr_dbc=target_sfdr_dbc,
            spur_table_dbc=spur_table_dbc,
        )
        out = evaluate_spurious_plan(spec)
    except (ValidationError, ValueError) as exc:
        return {"error": str(exc), "exit_code": 3, "is_error": True}
    out["exit_code"] = 1 if out["status"] == "FAIL" else 0
    out["is_error"] = out["status"] == "FAIL"
    json.dumps(out, allow_nan=False)
    return out


def rf_audit_cam_signoff(
    manifest_json: str | dict[str, Any] | None = None,
    *,
    cam_equiv_json: str | dict[str, Any] | list[str | dict[str, Any]] | None = None,
    ipc356_path: str | None = None,
    cad_snp_path: str | None = None,
    cam_snp_path: str | None = None,
) -> dict[str, Any]:
    """Read-only CAM equivalence, IPC-D-356A LVS, RF-DFM & CAD/CAM .sNp arbitration."""
    from pydantic import ValidationError

    from rfauto_contract.checks.cam_signoff import CamSignoffManifest, evaluate_cam_signoff

    try:
        if manifest_json is None and cam_equiv_json is None:
            raise ValueError("Provide manifest_json or cam_equiv_json.")
        if manifest_json is None:
            raw_doc: Any = {}
        else:
            raw_doc = (
                json.loads(manifest_json) if isinstance(manifest_json, str) else manifest_json
            )
        if not isinstance(raw_doc, dict):
            raise ValueError("manifest_json must decode to a JSON object.")

        eq_docs: list[dict[str, Any]] = []
        if cam_equiv_json is not None:
            items = cam_equiv_json if isinstance(cam_equiv_json, list) else [cam_equiv_json]
            for item in items:
                dec: Any = json.loads(item) if isinstance(item, str) else item
                if not isinstance(dec, dict):
                    raise ValueError("cam_equiv_json entries must decode to JSON objects.")
                eq_docs.append(dec)

        parsed = CamSignoffManifest.model_validate(raw_doc)
        out = evaluate_cam_signoff(
            parsed,
            ipc356_path=ipc356_path,
            cad_snp_path=cad_snp_path,
            cam_snp_path=cam_snp_path,
            cam_equiv_docs=eq_docs or None,
        )
    except (ValidationError, json.JSONDecodeError, OSError, ValueError) as exc:
        return {"error": str(exc), "exit_code": 3, "is_error": True}
    out["is_error"] = int(out["exit_code"]) != 0
    json.dumps(out, allow_nan=False)
    return out


def rf_analyze_tdr(
    touchstone_path: str,
    *,
    port: int = 1,
    z_ref_ohm: float | None = None,
    eps_eff: float | None = None,
    method: Literal["auto", "hermitian_irfft", "causal_windowed_tdr"] = "auto",
) -> dict[str, Any]:
    """Compute TDR impedance profile and millimeter-precision discontinuity localization."""
    from rfauto_contract.checks.time_domain import check_tdr_profile

    try:
        net = load_touchstone(touchstone_path)
        res = check_tdr_profile(
            net,
            port=port,
            z_ref=z_ref_ohm,
            method=method,
            eps_eff=eps_eff,
        )
    except (TouchstoneLoadError, ValueError, FileNotFoundError) as exc:
        return {"error": str(exc), "exit_code": 3, "is_error": True}
    out = res.model_dump(mode="json")
    ec = (
        2
        if res.status == CheckStatus.FAIL and res.tier.value == "HARD_VIOLATION"
        else (1 if res.status == CheckStatus.FAIL else 0)
    )
    out["exit_code"] = ec
    out["is_error"] = ec != 0
    json.dumps(out, allow_nan=False)
    return out


def rf_audit_vna_12term(
    error_terms: dict[str, Any],
    *,
    freqs_hz: list[float] | None = None,
    max_directivity_db: float = -30.0,
    max_isolation_db: float = -50.0,
    max_tracking_ripple_db: float = 1.5,
    trl_line_phase_deg: list[float] | None = None,
    trl_singularity_margin_deg: float = 20.0,
) -> dict[str, Any]:
    """Audit TRL / SOLT / ECal 12-term VNA error box coefficients (read-only)."""
    from rfauto_contract.checks.fixture_forensics import check_vna_12term_error_box

    try:
        f_arr = np.asarray(freqs_hz, dtype=np.float64) if freqs_hz is not None else None
        res = check_vna_12term_error_box(
            error_terms,
            freqs_hz=f_arr,
            max_directivity_db=max_directivity_db,
            max_isolation_db=max_isolation_db,
            max_tracking_ripple_db=max_tracking_ripple_db,
            trl_line_phase_deg=trl_line_phase_deg,
            trl_singularity_margin_deg=trl_singularity_margin_deg,
        )
    except (TypeError, ValueError) as exc:
        return {"error": str(exc), "exit_code": 3, "is_error": True}
    out = res.model_dump(mode="json")
    ec = (
        2
        if res.status == CheckStatus.FAIL and res.tier.value == "HARD_VIOLATION"
        else (1 if res.status == CheckStatus.FAIL else 0)
    )
    out["exit_code"] = ec
    out["is_error"] = ec != 0
    json.dumps(out, allow_nan=False)
    return out


def rf_audit_trl_kit(
    thru_path: str,
    reflect_path: str,
    line_path: str,
    *,
    singularity_margin_deg: float = 20.0,
    z_ref_ohm: float = 50.0,
) -> dict[str, Any]:
    """Audit a 3-standard TRL calibration kit (Thru, Reflect, Line) read-only."""
    from rfauto_contract.checks.fixture_forensics import check_trl_kit

    try:
        thru_net = load_touchstone(thru_path)
        refl_net = load_touchstone(reflect_path)
        line_net = load_touchstone(line_path)
        res = check_trl_kit(
            thru_net,
            refl_net,
            line_net,
            singularity_margin_deg=singularity_margin_deg,
            z_ref_ohm=z_ref_ohm,
        )
    except (TouchstoneLoadError, ValueError, FileNotFoundError) as exc:
        return {"error": str(exc), "exit_code": 3, "is_error": True}
    out = res.model_dump(mode="json")
    ec = (
        2
        if res.status == CheckStatus.FAIL and res.tier.value == "HARD_VIOLATION"
        else (1 if res.status == CheckStatus.FAIL else 0)
    )
    out["exit_code"] = ec
    out["is_error"] = ec != 0
    json.dumps(out, allow_nan=False)
    return out


def rf_audit_array_scan(
    touchstone_path: str,
    element_positions_m: list[list[float]],
    *,
    scan_angles_deg: list[tuple[float, float]] | None = None,
    theta_max_deg: float = 60.0,
    theta_step_deg: float = 15.0,
    phi_deg: list[float] | None = None,
    blindness_gamma: float = 0.90,
    active_gamma_limit: float | None = None,
    z_ref_ohm: float = 50.0,
    weights: list[float | complex] | None = None,
) -> dict[str, Any]:
    """Compute phased-array Active Reflection Coefficient (ARC), TARC & scan-blindness check."""
    import math

    from rfauto_contract.bounds.mimo_tarc_ecc import compute_phased_array_active_scan

    try:
        net = load_touchstone(touchstone_path)
        if scan_angles_deg is None:
            if not math.isfinite(theta_step_deg) or theta_step_deg <= 0.0:
                raise ValueError(
                    f"theta_step_deg must be finite and > 0, got {theta_step_deg!r}"
                )
            if not math.isfinite(theta_max_deg) or theta_max_deg < 0.0:
                raise ValueError(
                    f"theta_max_deg must be finite and >= 0, got {theta_max_deg!r}"
                )
            phis = phi_deg if phi_deg is not None else [0.0, 90.0]
            n_steps = int(math.floor((theta_max_deg + 1e-9) / theta_step_deg)) + 1
            if n_steps > 10_000:
                raise ValueError(
                    f"theta grid too large ({n_steps} steps > 10000); increase theta_step_deg."
                )
            thetas = [round(i * theta_step_deg, 6) for i in range(n_steps)]
            angles = [(th, ph) for ph in phis for th in thetas]
        else:
            angles = scan_angles_deg
        out: dict[str, Any] = compute_phased_array_active_scan(
            net,
            element_positions_m=element_positions_m,
            scan_angles_deg=angles,
            blindness_gamma=blindness_gamma,
            active_gamma_limit=active_gamma_limit,
            z_ref_ohm=z_ref_ohm,
            weights=weights,
        )
    except (TouchstoneLoadError, ValueError, FileNotFoundError) as exc:
        return {"error": str(exc), "exit_code": 3, "is_error": True}
    out["is_error"] = int(out["exit_code"]) != 0
    json.dumps(out, allow_nan=False)
    return out


def rf_audit_ndf_stability(
    freqs_hz: list[float],
    *,
    return_ratios: Any = None,
    loop_matrices: Any = None,
    ndf: Any = None,
    min_ndf_dist: float = 0.25,
    min_gain_margin_db: float | None = None,
    min_phase_margin_deg: float | None = None,
    max_phase_step_deg: float = 120.0,
    strict_asymptote: bool = False,
) -> dict[str, Any]:
    """Audit internal multi-stage loop stability via NDF / Cauchy winding (read-only)."""
    from rfauto_contract.bounds.stability_circles import compute_ndf_loop_stability

    def _to_complex_array(raw: Any) -> Any:
        if isinstance(raw, bool):
            raise ValueError(f"Boolean value not allowed in complex array: {raw!r}")
        if isinstance(raw, dict) and "re" in raw and "im" in raw:
            re_v, im_v = raw["re"], raw["im"]
            if isinstance(re_v, bool) or isinstance(im_v, bool):
                raise ValueError(f"Boolean value not allowed in complex entry: {raw!r}")
            return complex(float(re_v), float(im_v))
        if isinstance(raw, list):
            if len(raw) == 2 and all(
                isinstance(x, (int, float)) and not isinstance(x, bool) for x in raw
            ):
                return complex(float(raw[0]), float(raw[1]))
            return np.asarray([_to_complex_array(x) for x in raw], dtype=np.complex128)
        return complex(float(raw), 0.0)

    try:
        kw: dict[str, Any] = {
            "min_ndf_dist": min_ndf_dist,
            "min_gain_margin_db": min_gain_margin_db,
            "min_phase_margin_deg": min_phase_margin_deg,
            "max_phase_step_deg": max_phase_step_deg,
            "strict_asymptote": strict_asymptote,
        }
        if return_ratios is not None:
            kw["return_ratios"] = _to_complex_array(return_ratios)
        if loop_matrices is not None:
            kw["loop_matrices"] = _to_complex_array(loop_matrices)
        if ndf is not None:
            kw["ndf"] = _to_complex_array(ndf)
        out = compute_ndf_loop_stability(freqs_hz, **kw)
    except (ValueError, TypeError, KeyError) as exc:
        return {"error": str(exc), "exit_code": 3, "is_error": True}
    out["is_error"] = int(out["exit_code"]) != 0
    json.dumps(out, allow_nan=False)
    return out


def rf_audit_large_signal(
    data_path: str,
    *,
    small_signal_s2p: str | None = None,
    z0_ohm: float = 50.0,
    rth_k_per_w: float | None = None,
    t_amb_c: float = 25.0,
    tj_max_c: float | None = None,
    energy_tol_w: float = 1e-4,
    small_signal_tol: float = 0.05,
) -> dict[str, Any]:
    """Audit raw X-parameter (.xnp) or Load-Pull (.lp/.csv/.tsv/.json) datasets read-only."""
    from rfauto_contract.checks.large_signal_forensics import audit_large_signal_file

    try:
        out = audit_large_signal_file(
            data_path,
            small_signal_s2p=small_signal_s2p,
            z0_ohm=z0_ohm,
            rth_k_per_w=rth_k_per_w,
            t_amb_c=t_amb_c,
            tj_max_c=tj_max_c,
            energy_tol_w=energy_tol_w,
            small_signal_tol=small_signal_tol,
        )
    except (TouchstoneLoadError, OSError, ValueError, json.JSONDecodeError) as exc:
        return {"error": str(exc), "exit_code": 3, "is_error": True}
    out["is_error"] = int(out["exit_code"]) != 0
    json.dumps(out, allow_nan=False)
    return out


def _load_mcp_server_class() -> tuple[Any, bool]:
    """Load `MCPServer` (mcp 2.x) or `FastMCP` (mcp 1.x), distinguishing missing vs incompatible."""
    try:
        import mcp as _mcp_mod
    except ImportError as exc:
        raise ImportError(
            "Optional MCP dependency is not installed. "
            'Install it with: pip install -e ".[mcp]" '
            "(or from GitHub Release / "
            '"rfauto-contract[mcp] @ git+https://github.com/geer1895/rfauto-contract.git@v1.10.0")'
        ) from exc

    err_v2: ImportError | None = None
    try:
        from mcp.server.mcpserver import MCPServer

        return MCPServer, True
    except ImportError as exc:
        err_v2 = exc
    try:
        from mcp.server.fastmcp import FastMCP

        return FastMCP, False
    except ImportError as err_v1:
        mcp_ver = getattr(_mcp_mod, "__version__", "unknown")
        raise ImportError(
            f"Installed 'mcp' package (version={mcp_ver!r}) exposes neither "
            "'mcp.server.mcpserver.MCPServer' (2.x) nor 'mcp.server.fastmcp.FastMCP' (1.x): "
            f"v2={err_v2}; v1={err_v1}. Install 'mcp>=1.2.0,<3'."
        ) from err_v1


def create_mcp_server() -> Any:
    """Instantiate MCP server (mcp 1.x or 2.x): 24 read-only + rf_inject_fault + 2 resources."""
    from rfauto_contract import __version__

    server_cls, is_v2 = _load_mcp_server_class()
    if is_v2:
        server = server_cls(name="rfauto-contract", version=__version__)
    else:
        server = server_cls("rfauto-contract")
        inner = getattr(server, "_mcp_server", None)
        if inner is not None and hasattr(inner, "version"):
            inner.version = __version__
    server.tool()(rf_check_bounds)
    server.tool()(rf_check_contract)
    server.tool()(rf_audit_sparam)
    server.tool()(rf_diff_sparams)
    server.tool()(rf_calc_link_budget)
    server.tool()(rf_check_feasibility)
    server.tool()(rf_inspect_rfpack)
    server.tool()(rf_batch_diagnose)
    server.tool()(rf_check_corners)
    server.tool()(rf_synthesize_l_match)
    server.tool()(rf_audit_si_pi_channel)
    server.tool()(rf_audit_pdn_signoff)
    server.tool()(rf_audit_fixture)
    server.tool()(rf_inject_fault)
    server.tool()(rf_analyze_stability)
    server.tool()(rf_verify_batch)
    server.tool()(rf_audit_filter)
    server.tool()(rf_plan_spurious)
    server.tool()(rf_audit_cam_signoff)
    server.tool()(rf_analyze_tdr)
    server.tool()(rf_audit_vna_12term)
    server.tool()(rf_audit_trl_kit)
    server.tool()(rf_audit_array_scan)
    server.tool()(rf_audit_ndf_stability)
    server.tool()(rf_audit_large_signal)
    server.resource("rfauto-contract://catalog/bounds")(rf_resource_bounds_catalog)
    server.resource("rfauto-contract://catalog/metrics")(rf_resource_metrics_catalog)
    return server


def run_stdio_server() -> None:
    """Run the rfauto-contract MCP server over stdio transport."""
    server = create_mcp_server()
    server.run(transport="stdio")
