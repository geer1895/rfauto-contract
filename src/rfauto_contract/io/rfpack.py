"""Neutral portable interchange helpers (FAMILY_MASTER_STANDARD v1.0).

Supports:
- RFAuto Portable Bundle v1 (``.rfpack.zip``) export & verified load
- ``contract_mask.json`` export for downstream EM sweep masking
- ``corner_manifest.json`` loading with manifest-relative path resolution
- ``spec_targets.json`` -> ``ContractSpec`` draft conversion (prior-assisted bootstrap)
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import zipfile
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

import yaml

from rfauto_contract.core.enums import DeviceTopology
from rfauto_contract.core.models import ContractSpec
from rfauto_contract.core.text_io import decode_text_bytes, read_text_auto
from rfauto_contract.core.units import (
    parse_angle_deg,
    parse_db,
    parse_dimensionless,
    parse_frequency_hz,
    parse_impedance_ohm,
    parse_time_s,
)
from rfauto_contract.io.contract_loader import load_contract

RFPACK_SCHEMA_VERSION = "1.0"
RFPACK_BUNDLE_TYPE = "rfauto_rfpack"
_OPTIONAL_FILE_KEYS: tuple[str, ...] = (
    "accuracy_certificate",
    "contract_report",
    "gradients",
    "kb_provenance",
    "contract_mask",
    "corner_manifest",
    "solver_hints",
    "mesh_quality",
    "geometry_spec",
    # .rfpack.zip v2 unified optional payloads (backward-compatible schema_version="1.0")
    "farfield",
    "budget_context",
    "thermal_drift",
    "calibration_profile",
    "causal_receipt",
    # .rfpack.zip v2.1+ extended solver/EM/nonlinear/layout payloads (schema_version="1.0")
    "poynting_audit",
    "hb_receipt",
    "load_pull_receipt",
    "layout_ports",
)
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_WIN_DRIVE_RE = re.compile(r"^[A-Za-z]:")


def _validate_rel_member_path(raw: str) -> str:
    """Validate that a ZIP member path is strictly relative, normalized, and safe."""
    if not isinstance(raw, str) or not raw:
        raise ValueError(f"Empty or non-string bundle member path: {raw!r}")
    if "\x00" in raw:
        raise ValueError(f"Bundle member path contains NUL byte: {raw!r}")
    if "\\" in raw:
        raise ValueError(f"Bundle member path must use forward slashes: {raw!r}")
    if raw.startswith("/") or _WIN_DRIVE_RE.match(raw):
        raise ValueError(f"Absolute bundle member path is forbidden: {raw!r}")
    parts = PurePosixPath(raw).parts
    if not parts or any(p in ("", ".", "..") for p in parts):
        raise ValueError(f"Unsafe relative bundle member path: {raw!r}")
    return "/".join(parts)


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant {token!r} is forbidden in RFPack bundle.")


def _coerce_json_payload(value: Mapping[str, Any] | str | Path, key: str) -> dict[str, Any]:
    """Accept an in-memory JSON mapping or a path to a JSON file."""
    if isinstance(value, Mapping):
        data = dict(value)
    elif isinstance(value, (str, Path)):
        src = Path(value)
        if not src.is_file():
            raise FileNotFoundError(f"Payload file for {key!r} not found: {src}")
        parsed = json.loads(read_text_auto(src), parse_constant=_reject_json_constant)
        if not isinstance(parsed, dict):
            raise ValueError(f"Payload for {key!r} must be a JSON object.")
        data = parsed
    else:
        raise TypeError(
            f"Unsupported payload type for {key!r}: expected mapping or JSON path, "
            f"got {type(value).__name__}"
        )
    # Fail fast on NaN/Inf so every emitted bundle stays strictly JSON-compliant.
    json.dumps(data, allow_nan=False)
    return data


def _dump_strict_json(data: Mapping[str, Any]) -> str:
    return json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def export_rfpack(
    out_zip: str | Path,
    touchstone_path: str | Path,
    *,
    accuracy_certificate: Mapping[str, Any] | str | Path | None = None,
    contract_report: Mapping[str, Any] | str | Path | None = None,
    gradients: Mapping[str, Any] | str | Path | None = None,
    kb_provenance: Mapping[str, Any] | str | Path | None = None,
    contract_mask: Mapping[str, Any] | str | Path | None = None,
    corner_manifest: Mapping[str, Any] | str | Path | None = None,
    solver_hints: Mapping[str, Any] | str | Path | None = None,
    mesh_quality: Mapping[str, Any] | str | Path | None = None,
    geometry_spec: Mapping[str, Any] | str | Path | None = None,
    farfield: Mapping[str, Any] | str | Path | None = None,
    budget_context: Mapping[str, Any] | str | Path | None = None,
    thermal_drift: Mapping[str, Any] | str | Path | None = None,
    calibration_profile: Mapping[str, Any] | str | Path | None = None,
    causal_receipt: Mapping[str, Any] | str | Path | None = None,
    poynting_audit: Mapping[str, Any] | str | Path | None = None,
    hb_receipt: Mapping[str, Any] | str | Path | None = None,
    load_pull_receipt: Mapping[str, Any] | str | Path | None = None,
    layout_ports: Mapping[str, Any] | str | Path | None = None,
    created_by: str = "rfauto-contract",
) -> Path:
    """Create a neutral ``.rfpack.zip`` (schema 1.0) with Touchstone SHA-256 manifest."""
    ts_path = Path(touchstone_path)
    if not ts_path.is_file():
        raise FileNotFoundError(f"Touchstone file not found: {ts_path}")
    ts_bytes = ts_path.read_bytes()
    ts_sha = hashlib.sha256(ts_bytes).hexdigest()
    suffix = ts_path.suffix.lower() or ".s2p"
    ts_member = _validate_rel_member_path(f"nominal{suffix}")

    optional_inputs: dict[str, Mapping[str, Any] | str | Path | None] = {
        "accuracy_certificate": accuracy_certificate,
        "contract_report": contract_report,
        "gradients": gradients,
        "kb_provenance": kb_provenance,
        "contract_mask": contract_mask,
        "corner_manifest": corner_manifest,
        "solver_hints": solver_hints,
        "mesh_quality": mesh_quality,
        "geometry_spec": geometry_spec,
        "farfield": farfield,
        "budget_context": budget_context,
        "thermal_drift": thermal_drift,
        "calibration_profile": calibration_profile,
        "causal_receipt": causal_receipt,
        "poynting_audit": poynting_audit,
        "hb_receipt": hb_receipt,
        "load_pull_receipt": load_pull_receipt,
        "layout_ports": layout_ports,
    }
    files_map: dict[str, str] = {}
    encoded_json: dict[str, str] = {}
    for key in _OPTIONAL_FILE_KEYS:
        raw_val = optional_inputs[key]
        if raw_val is None:
            continue
        payload = _coerce_json_payload(raw_val, key)
        member = _validate_rel_member_path(f"{key}.json")
        files_map[key] = member
        encoded_json[member] = _dump_strict_json(payload)

    manifest: dict[str, Any] = {
        "schema_version": RFPACK_SCHEMA_VERSION,
        "bundle_type": RFPACK_BUNDLE_TYPE,
        "created_by": str(created_by),
        "created_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "touchstone": ts_member,
        "touchstone_sha256": ts_sha,
        "files": files_map,
    }

    dest = Path(out_zip)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dest, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("manifest.json", _dump_strict_json(manifest).encode("utf-8"))
        zf.writestr(ts_member, ts_bytes)
        for member, text in encoded_json.items():
            zf.writestr(member, text.encode("utf-8"))
    return dest.resolve()


def load_rfpack(zip_path: str | Path) -> dict[str, Any]:
    """Validate and load a neutral ``.rfpack.zip`` bundle (strict path & SHA-256 checks)."""
    src = Path(zip_path)
    if not src.is_file():
        raise FileNotFoundError(f"RFPack bundle not found: {src}")

    with zipfile.ZipFile(src, mode="r") as zf:
        safe_names: set[str] = set()
        for info in zf.infolist():
            if info.is_dir():
                continue
            safe_names.add(_validate_rel_member_path(info.filename))

        if "manifest.json" not in safe_names:
            raise ValueError("RFPack bundle missing required 'manifest.json'.")
        manifest = json.loads(
            decode_text_bytes(zf.read("manifest.json")),
            parse_constant=_reject_json_constant,
        )
        if not isinstance(manifest, dict):
            raise ValueError("RFPack 'manifest.json' must be a JSON object.")
        if manifest.get("bundle_type") != RFPACK_BUNDLE_TYPE:
            raise ValueError(
                f"Invalid bundle_type: expected {RFPACK_BUNDLE_TYPE!r}, "
                f"got {manifest.get('bundle_type')!r}."
            )
        if manifest.get("schema_version") != RFPACK_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported RFPack schema_version: expected {RFPACK_SCHEMA_VERSION!r}, "
                f"got {manifest.get('schema_version')!r}."
            )

        ts_member = _validate_rel_member_path(str(manifest.get("touchstone", "")))
        if ts_member not in safe_names:
            raise ValueError(f"Touchstone member {ts_member!r} missing from RFPack archive.")

        expected_sha = str(manifest.get("touchstone_sha256", "")).strip().lower()
        if not _HEX64_RE.match(expected_sha):
            raise ValueError(f"Invalid touchstone_sha256 digest in manifest: {expected_sha!r}")

        ts_bytes = zf.read(ts_member)
        actual_sha = hashlib.sha256(ts_bytes).hexdigest()
        if actual_sha != expected_sha:
            raise ValueError(
                f"Touchstone SHA-256 mismatch: expected {expected_sha}, got {actual_sha}."
            )

        raw_files = manifest.get("files") or {}
        if not isinstance(raw_files, dict):
            raise ValueError("Manifest 'files' field must be an object.")
        raw_files_sha = manifest.get("files_sha256")
        if raw_files_sha is not None and not isinstance(raw_files_sha, dict):
            raise ValueError("Manifest 'files_sha256' field must be an object.")
        verified_sha_keys: set[str] = set()
        payloads: dict[str, Any] = {}
        for key, rel_member in raw_files.items():
            member = _validate_rel_member_path(str(rel_member))
            if member not in safe_names:
                raise ValueError(f"Manifest file entry {key!r} ({member!r}) missing from archive.")
            raw_bytes = zf.read(member)
            member_sha = hashlib.sha256(raw_bytes).hexdigest()
            if isinstance(raw_files_sha, dict):
                sha_key: str | None = None
                if str(key) in raw_files_sha:
                    sha_key = str(key)
                elif member in raw_files_sha:
                    sha_key = member
                if sha_key is not None:
                    expected_fsha = str(raw_files_sha[sha_key]).strip().lower()
                    if not _HEX64_RE.match(expected_fsha):
                        raise ValueError(
                            f"Invalid files_sha256 digest for {sha_key!r}: {expected_fsha!r}"
                        )
                    if member_sha != expected_fsha:
                        raise ValueError(
                            f"RFPack file SHA-256 mismatch for {key!r} ({member!r}): "
                            f"expected {expected_fsha}, got {member_sha}."
                        )
                    verified_sha_keys.add(sha_key)
            if member.lower().endswith(".json"):
                payloads[str(key)] = json.loads(
                    decode_text_bytes(raw_bytes),
                    parse_constant=_reject_json_constant,
                )
            else:
                payloads[str(key)] = {
                    "member": member,
                    "size_bytes": len(raw_bytes),
                    "sha256": member_sha,
                    "is_json": False,
                }
        if isinstance(raw_files_sha, dict):
            for sha_key, raw_exp in raw_files_sha.items():
                if sha_key in verified_sha_keys:
                    continue
                member = _validate_rel_member_path(str(sha_key))
                if member not in safe_names:
                    raise ValueError(
                        f"Manifest files_sha256 entry {sha_key!r} missing from archive."
                    )
                expected_fsha = str(raw_exp).strip().lower()
                if not _HEX64_RE.match(expected_fsha):
                    raise ValueError(
                        f"Invalid files_sha256 digest for {sha_key!r}: {expected_fsha!r}"
                    )
                member_sha = hashlib.sha256(zf.read(member)).hexdigest()
                if member_sha != expected_fsha:
                    raise ValueError(
                        f"RFPack file SHA-256 mismatch for {member!r}: "
                        f"expected {expected_fsha}, got {member_sha}."
                    )

    return {
        "manifest": manifest,
        "touchstone_name": ts_member,
        "touchstone_bytes": ts_bytes,
        "touchstone_sha256": actual_sha,
        "sha256_verified": True,
        "payloads": payloads,
    }


def _spec_rule_to_mask_band(
    rule: Any, *, reference_impedance_ohm: float = 50.0
) -> dict[str, Any]:
    """Serialize a SpecRuleConfig into contract_mask.json v1.1 band format (§65.2).

    Strictly never stuffs non-dB values (e.g. linear ``s_mag=0.1``) into ``limit_db``.
    """
    f_min_hz, f_max_hz = rule.band_hz
    metric = str(rule.metric).strip()
    m_low = metric.lower()
    raw_lim = rule.limit
    if isinstance(raw_lim, bool):
        raise ValueError(f"Spec rule {rule.id!r}: boolean limit {raw_lim!r} is forbidden.")

    if m_low in ("s_db", "return_loss_db", "insertion_loss_db") or m_low.endswith("_db"):
        unit = "dB"
        limit_val = float(parse_db(raw_lim))
        limit_db: float | None = limit_val
    elif m_low in ("s_mag", "vswr"):
        unit = "linear"
        limit_val = float(parse_dimensionless(raw_lim))
        limit_db = None
    elif m_low in ("s_phase_deg", "phase_deg", "phase_balance_deg") or m_low.endswith("_deg"):
        unit = "deg"
        limit_val = float(parse_angle_deg(raw_lim))
        limit_db = None
    elif m_low.endswith("_ohm"):
        unit = "Ohm"
        limit_val = float(parse_impedance_ohm(raw_lim))
        limit_db = None
    elif m_low.endswith("_ns"):
        unit = "ns"
        limit_val = float(parse_time_s(raw_lim) * 1e9)
        limit_db = None
    else:
        unit = "linear"
        limit_val = float(parse_dimensionless(raw_lim))
        limit_db = None
    if not math.isfinite(limit_val):
        raise ValueError(f"Spec rule {rule.id!r}: non-finite limit {raw_lim!r} is forbidden.")

    op_val = str(rule.op.value)
    aggregation = "min" if op_val in (">=", ">") else "max"

    return {
        "id": str(rule.id),
        "f_min_hz": float(f_min_hz),
        "f_max_hz": float(f_max_hz),
        "metric": metric,
        "port_out": rule.port_out,
        "port_in": rule.port_in,
        "op": op_val,
        "limit": limit_val,
        "unit": unit,
        "limit_db": limit_db,
        "reference_impedance_ohm": float(reference_impedance_ohm),
        "aggregation": aggregation,
        "required": True,
        "evidence_kind": "directly_solved",
        "weight": 1.0,
    }


def export_contract_mask(
    spec_or_path: ContractSpec | str | Path,
    out_path: str | Path,
    *,
    reference_impedance_ohm: float = 50.0,
) -> Path:
    """Export declarative spec masks as neutral ``contract_mask.json`` (schema 1.1, §65.2)."""
    spec = (
        spec_or_path
        if isinstance(spec_or_path, ContractSpec)
        else load_contract(spec_or_path).spec
    )
    bands = [
        _spec_rule_to_mask_band(rule, reference_impedance_ohm=reference_impedance_ohm)
        for rule in spec.specs
    ]

    doc: dict[str, Any] = {
        "schema_version": "1.1",
        "source": "rfauto-contract",
        "reference_impedance_ohm": float(reference_impedance_ohm),
        "bands": bands,
        "fsi_window_hz": None,
    }
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(_dump_strict_json(doc), encoding="utf-8")
    return dest.resolve()


def load_corner_manifest(path: str | Path) -> dict[str, Any]:
    """Load and validate ``corner_manifest.json``, resolving relative paths cleanly."""
    manifest_path = Path(path).resolve()
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Corner manifest not found: {manifest_path}")
    raw = json.loads(read_text_auto(manifest_path))
    if not isinstance(raw, dict):
        raise ValueError("corner_manifest.json must be a JSON object.")
    schema_ver = raw.get("schema_version")
    if schema_ver is not None and str(schema_ver) != "1.0":
        raise ValueError(f"Unsupported corner_manifest schema_version: {schema_ver!r}")
    raw_corners = raw.get("corners")
    if not isinstance(raw_corners, list) or not raw_corners:
        raise ValueError("corner_manifest.json must contain a non-empty 'corners' list.")

    base_dir = manifest_path.parent
    resolved_corners: list[dict[str, Any]] = []
    for idx, entry in enumerate(raw_corners):
        if not isinstance(entry, dict):
            raise ValueError(f"Corner entry #{idx} must be an object.")
        cid = str(entry.get("id") or "").strip()
        cpath = str(entry.get("path") or "").strip()
        params = entry.get("params")
        if not cid:
            raise ValueError(f"Corner entry #{idx} missing required non-empty 'id'.")
        if not cpath:
            raise ValueError(f"Corner entry {cid!r} missing required non-empty 'path'.")
        if params is None:
            params_dict: dict[str, Any] = {}
        elif isinstance(params, dict):
            params_dict = dict(params)
        else:
            raise ValueError(f"Corner entry {cid!r} 'params' must be a JSON object.")
        cp = Path(cpath)
        abs_cpath = cp.resolve() if cp.is_absolute() else (base_dir / cp).resolve()
        resolved_corners.append(
            {
                "id": cid,
                "path": cpath,
                "resolved_path": str(abs_cpath),
                "params": params_dict,
            }
        )

    nominal_raw = raw.get("nominal_path")
    resolved_nominal: str | None = None
    if nominal_raw is not None and str(nominal_raw).strip():
        np_obj = Path(str(nominal_raw).strip())
        resolved_nominal = str(
            np_obj.resolve() if np_obj.is_absolute() else (base_dir / np_obj).resolve()
        )

    return {
        "schema_version": str(schema_ver or "1.0"),
        "source": str(raw.get("source") or "external"),
        "manifest_path": str(manifest_path),
        "nominal_path": str(nominal_raw) if nominal_raw is not None else None,
        "resolved_nominal_path": resolved_nominal,
        "corners": resolved_corners,
    }


def _map_template_topology(template: str) -> tuple[DeviceTopology, bool, bool]:
    key = template.strip().lower()
    if any(tok in key for tok in ("lna", "amp")):
        return DeviceTopology.LNA, False, False
    if "pa" in key.split("_"):
        return DeviceTopology.PA, False, False
    if "filter" in key or "bpf" in key or "cavity" in key:
        return DeviceTopology.FILTER, True, True
    if "antenna" in key or "patch" in key:
        return DeviceTopology.ANTENNA, True, True
    if "coupler" in key or "hybrid" in key:
        return DeviceTopology.COUPLER, True, True
    if "divider" in key or "wilkinson" in key:
        return DeviceTopology.DIVIDER, True, True
    if "match" in key:
        return DeviceTopology.MATCHING, True, True
    if "interconnect" in key or "line" in key or "via" in key:
        return DeviceTopology.INTERCONNECT, True, True
    return DeviceTopology.GENERIC, True, True


def build_contract_from_prior(
    spec_targets_path: str | Path,
    *,
    out_yaml: str | Path | None = None,
) -> dict[str, Any]:
    """Convert neutral ``spec_targets.json`` (schema 1.0) into a validated ContractSpec dict."""
    src = Path(spec_targets_path)
    if not src.is_file():
        raise FileNotFoundError(f"spec_targets.json not found: {src}")
    data = json.loads(read_text_auto(src))
    if not isinstance(data, dict):
        raise ValueError("spec_targets.json must be a JSON object.")

    band = data.get("band_ghz")
    if not isinstance(band, list) or len(band) != 2:
        raise ValueError("spec_targets.json must provide 'band_ghz' as [f_low_ghz, f_high_ghz].")
    f_lo_ghz = float(band[0])
    f_hi_ghz = float(band[1])
    if f_lo_ghz <= 0.0 or f_hi_ghz <= f_lo_ghz:
        raise ValueError(f"Invalid band_ghz in spec_targets.json: {band!r}")
    # Verify band parses cleanly via core unit parser.
    parse_frequency_hz(f"{f_lo_ghz} GHz")
    parse_frequency_hz(f"{f_hi_ghz} GHz")

    template = str(data.get("template") or "generic")
    topo, passive, reciprocal = _map_template_topology(template)
    band_str = [f"{f_lo_ghz:.6g} GHz", f"{f_hi_ghz:.6g} GHz"]

    specs: list[dict[str, Any]] = []
    if data.get("s21_min_db_p50") is not None:
        s21_lim = float(data["s21_min_db_p50"])
        specs.append(
            {
                "id": "passband_il",
                "metric": "s_db",
                "port_out": 2,
                "port_in": 1,
                "band": band_str,
                "op": ">=",
                "limit": f"{s21_lim:.2f} dB",
            }
        )
    if data.get("s11_max_db_p50") is not None:
        s11_lim = float(data["s11_max_db_p50"])
        specs.append(
            {
                "id": "passband_rl",
                "metric": "s_db",
                "port_out": 1,
                "port_in": 1,
                "band": band_str,
                "op": "<=",
                "limit": f"{s11_lim:.2f} dB",
            }
        )

    doc: dict[str, Any] = {
        "schema_version": "0.1",
        "name": f"Prior Contract ({template})",
        "description": (
            f"Derived from {src.name} (derived=True, not_a_solver_result=True). "
            "Review assumptions before freezing."
        ),
        "device": {
            "passive": passive,
            "reciprocal": reciprocal,
            "linear_small_signal": True,
            "num_ports": 2,
            "topology_class": topo.value,
            "artifact_origin": "em_simulation",
        },
        "specs": specs,
        "forensics": {
            "check_passivity": passive,
            "check_reciprocity": reciprocal,
            "check_causality": True,
            "causality_mode": "warn",
            "check_undersampling": True,
        },
    }
    # Guarantee schema validity before returning or writing.
    ContractSpec.model_validate(doc)

    if out_yaml is not None:
        dest = Path(out_yaml)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return doc


def build_adaptive_feedback(
    *,
    undersampling_result: Any | None = None,
    arbitration_result: Any | None = None,
    base_spec_or_mask: ContractSpec | Mapping[str, Any] | None = None,
    half_window_frac: float = 0.02,
    min_half_window_hz: float = 5e6,
    base_tol_rel: float = 1e-3,
) -> dict[str, dict[str, Any]]:
    """Build upgraded ``contract_mask`` and ``solver_hints`` from diagnostics.

    Strictly frequency/relative-only (zero absolute filesystem paths, ``allow_nan=False``)
    so downstream EM solvers (e.g. ``rfauto-helm``) can refine sweeps around missed
    resonances or cross-solver disagreements.
    """
    anchors: list[float] = []
    refine_windows: list[list[float]] = []
    refine_bands: list[list[float]] = []
    reasons: list[str] = []
    tol_rel = float(base_tol_rel)

    def _add_window(f_hz: float, weight: float, reason: str) -> None:
        if f_hz <= 0.0:
            return
        half_w = max(min_half_window_hz, abs(f_hz) * half_window_frac)
        f_lo = max(1.0, f_hz - half_w)
        f_hi = f_hz + half_w
        anchors.append(round(float(f_hz), 2))
        refine_bands.append([round(f_lo, 2), round(f_hi, 2)])
        refine_windows.append([round(f_lo, 2), round(f_hi, 2), round(float(weight), 3)])
        reasons.append(reason)

    if undersampling_result is not None:
        det = getattr(undersampling_result, "details", {}) or {}
        for item in det.get("hidden_resonances") or []:
            if isinstance(item, Mapping) and item.get("freq_hz") is not None:
                _add_window(float(item["freq_hz"]), 4.0, "undersampling_hidden_resonance")
                tol_rel = min(tol_rel, 5e-4)
        for item in det.get("sparse_notches") or []:
            if isinstance(item, Mapping) and item.get("freq_hz") is not None:
                _add_window(float(item["freq_hz"]), 3.0, "undersampling_sparse_notch")
                tol_rel = min(tol_rel, 5e-4)
        st_val = getattr(getattr(undersampling_result, "status", None), "value", "")
        wf = getattr(undersampling_result, "worst_freq_hz", None)
        if st_val in ("WARN", "FAIL") and wf is not None and not refine_bands:
            _add_window(float(wf), 2.5, f"undersampling_{st_val.lower()}")

    if arbitration_result is not None:
        det_a = getattr(arbitration_result, "details", {}) or {}
        st_a = getattr(getattr(arbitration_result, "status", None), "value", "")
        wf_a = getattr(arbitration_result, "worst_freq_hz", None)
        if st_a in ("FAIL", "WARN") and wf_a is not None:
            _add_window(
                float(wf_a),
                3.0,
                f"arbitration_{det_a.get('diagnostic_code') or st_a.lower()}",
            )
            max_db = det_a.get("max_mag_diff_db")
            if max_db is not None and float(max_db) > 1.0:
                tol_rel = min(tol_rel, 2e-4)

    # Deduplicate anchors while keeping deterministic sorted order.
    unique_anchors = sorted(set(anchors))

    if isinstance(base_spec_or_mask, ContractSpec):
        base_bands = [_spec_rule_to_mask_band(rule) for rule in base_spec_or_mask.specs]
        fsi_window = None
    elif isinstance(base_spec_or_mask, Mapping):
        base_bands = list(base_spec_or_mask.get("bands") or [])
        fsi_window = base_spec_or_mask.get("fsi_window_hz")
    else:
        base_bands = []
        fsi_window = None

    contract_mask: dict[str, Any] = {
        "schema_version": "1.1",
        "source": "rfauto-contract",
        "reference_impedance_ohm": 50.0,
        "bands": base_bands,
        "refine_windows_hz": refine_windows,
        "fsi_window_hz": fsi_window,
    }
    solver_hints: dict[str, Any] = {
        "schema_version": "1.0",
        "source": "rfauto-contract",
        "priority_anchor_freqs_hz": unique_anchors,
        "refinement_bands_hz": refine_bands,
        "suggested_tol_rel": round(tol_rel, 8),
        "reasons": sorted(set(reasons)),
    }
    json.dumps(contract_mask, allow_nan=False)
    json.dumps(solver_hints, allow_nan=False)
    return {"contract_mask": contract_mask, "solver_hints": solver_hints}


def export_adaptive_solver_hints(
    out_dir: str | Path,
    *,
    undersampling_result: Any | None = None,
    arbitration_result: Any | None = None,
    base_spec_or_mask: ContractSpec | Mapping[str, Any] | None = None,
    half_window_frac: float = 0.02,
    min_half_window_hz: float = 5e6,
    base_tol_rel: float = 1e-3,
) -> dict[str, Path]:
    """Write adaptive ``contract_mask.json`` and ``solver_hints.json`` to ``out_dir``."""
    payloads = build_adaptive_feedback(
        undersampling_result=undersampling_result,
        arbitration_result=arbitration_result,
        base_spec_or_mask=base_spec_or_mask,
        half_window_frac=half_window_frac,
        min_half_window_hz=min_half_window_hz,
        base_tol_rel=base_tol_rel,
    )
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    mask_path = dest / "contract_mask.json"
    hints_path = dest / "solver_hints.json"
    mask_path.write_text(_dump_strict_json(payloads["contract_mask"]), encoding="utf-8")
    hints_path.write_text(_dump_strict_json(payloads["solver_hints"]), encoding="utf-8")
    return {"contract_mask": mask_path.resolve(), "solver_hints": hints_path.resolve()}
