"""Parallel content-cached batch diagnosis engine (ProcessPoolExecutor / ThreadPoolExecutor)."""

from __future__ import annotations

import csv
import json
import re
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from rfauto_contract.core.text_io import read_text_auto
from rfauto_contract.engine.cache import ResultCache, hash_file_sha256
from rfauto_contract.io.touchstone import TouchstoneLoadError

_SNP_EXT_RE = re.compile(r"^\.s[1-9]\d*p$", re.IGNORECASE)
_EXTRA_EXTS = frozenset({".ts", ".cti", ".mdf"})
_VALID_EXECUTORS = frozenset({"process", "thread", "auto"})
_VALID_CONCRETE_ORIGINS = frozenset({"em_simulation", "vna_measurement"})
_MANIFEST_HEADER_KEYS = frozenset({"file", "path", "filename", "rel_path"})
_MANIFEST_HEADER_VALS = frozenset({"origin", "artifact_origin"})


def _is_supported_network_file(path: Path) -> bool:
    suf = path.suffix.lower()
    return suf in _EXTRA_EXTS or bool(_SNP_EXT_RE.match(suf))


_EM_HEADER_SIGNATURES: tuple[str, ...] = (
    "ansys",
    "hfss",
    "aedt",
    "cst studio",
    "cst microwave",
    "rfauto-helm",
    "openems",
    "sonnet",
    "momentum",
    "empro",
    "ads simulation",
    "hpeesofsim",
    "comsol",
    "feko",
)
_VNA_HEADER_SIGNATURES: tuple[str, ...] = (
    "rohde & schwarz",
    "rohde&schwarz",
    "zva",
    "znb",
    "zvl",
    "znd",
    "keysight",
    "agilent",
    "hewlett-packard",
    "pna",
    "ena",
    "e5071",
    "e5072",
    "n52",
    "anritsu",
    "shockline",
    "copper mountain",
    "vector network analyzer",
    "vna calibration",
)
_VNA_FILENAME_KEYWORDS: tuple[str, ...] = (
    "vna",
    "e5071",
    "znb",
    "zva",
    "cable",
    "bfu",
    "measured",
    "dut_",
)


def infer_origin_with_reason(path: Path) -> tuple[str, str]:
    """Infer network origin from header comment signatures first, then filename keywords."""
    try:
        with path.open("rb") as fh:
            head = fh.read(2048).decode("utf-8", errors="ignore")
    except OSError:
        head = ""
    if head:
        comment_lines = [
            ln.lower()
            for ln in head.splitlines()
            if ln.lstrip().startswith(("!", "#"))
        ]
        header_text = "\n".join(comment_lines)
        if any(sig in header_text for sig in _EM_HEADER_SIGNATURES):
            return ("em_simulation", "header_em_signature")
        if any(sig in header_text for sig in _VNA_HEADER_SIGNATURES):
            return ("vna_measurement", "header_vna_signature")
    low = path.name.lower()
    if any(k in low for k in _VNA_FILENAME_KEYWORDS):
        return ("vna_measurement", "filename_keyword")
    return ("em_simulation", "default_em_simulation")


_infer_origin_with_reason = infer_origin_with_reason


def _infer_origin(path: Path) -> str:
    return infer_origin_with_reason(path)[0]


def _normalize_manifest_key(raw: Any, *, source: Path) -> str:
    if not isinstance(raw, str):
        raise ValueError(
            f"Origin manifest {source}: expected string file key, got {type(raw).__name__}."
        )
    key = raw.strip().replace("\\", "/")
    while key.startswith("./"):
        key = key[2:]
    if not key:
        raise ValueError(f"Origin manifest {source}: empty file key {raw!r}.")
    return key


def _validate_manifest_origin(raw: Any, *, key: str, source: Path) -> str:
    if not isinstance(raw, str):
        raise ValueError(
            f"Origin manifest {source}: origin for {key!r} must be a string "
            f"('em_simulation' or 'vna_measurement'), got {type(raw).__name__}."
        )
    val = raw.strip()
    if val not in _VALID_CONCRETE_ORIGINS:
        raise ValueError(
            f"Origin manifest {source}: invalid origin {raw!r} for {key!r}; "
            f"expected one of: {', '.join(sorted(_VALID_CONCRETE_ORIGINS))}."
        )
    return val


def _insert_manifest_entry(
    mapping: dict[str, str], key: str, origin: str, *, source: Path
) -> None:
    prev = mapping.get(key)
    if prev is not None and prev != origin:
        raise ValueError(
            f"Origin manifest {source}: conflicting origins for {key!r}: {prev!r} vs {origin!r}."
        )
    mapping[key] = origin


def _load_origin_manifest(manifest_path: str | Path) -> dict[str, str]:
    """Load a JSON dict or 2-column CSV mapping relative POSIX path or filename to origin."""
    path = Path(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(f"Origin manifest not found: {path}")
    try:
        text = read_text_auto(path)
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"Failed to read origin manifest {path}: {exc}") from exc

    stripped = text.strip()
    suffix = path.suffix.lower()
    use_json = suffix == ".json" or (suffix != ".csv" and stripped.startswith("{"))
    mapping: dict[str, str] = {}
    if use_json:
        try:
            raw_obj = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed JSON origin manifest {path}: {exc}") from exc
        if not isinstance(raw_obj, dict):
            raise ValueError(
                f"Malformed JSON origin manifest {path}: expected top-level object "
                f"{{file: origin}}, got {type(raw_obj).__name__}."
            )
        for raw_key, raw_val in raw_obj.items():
            key = _normalize_manifest_key(raw_key, source=path)
            val = _validate_manifest_origin(raw_val, key=key, source=path)
            _insert_manifest_entry(mapping, key, val, source=path)
        return mapping

    # 2-column CSV (file,origin) with optional header row.
    try:
        rows = list(csv.reader(text.splitlines()))
    except csv.Error as exc:
        raise ValueError(f"Malformed CSV origin manifest {path}: {exc}") from exc

    first_seen = False
    for row_idx, row in enumerate(rows, start=1):
        if not row or all(not cell.strip() for cell in row):
            continue
        if len(row) != 2:
            raise ValueError(
                f"Malformed CSV origin manifest {path} line {row_idx}: "
                f"expected exactly 2 columns (file,origin), got {len(row)}."
            )
        if not first_seen:
            first_seen = True
            c0 = row[0].strip().lower()
            c1 = row[1].strip().lower()
            if c0 in _MANIFEST_HEADER_KEYS and c1 in _MANIFEST_HEADER_VALS:
                continue
        key = _normalize_manifest_key(row[0], source=path)
        val = _validate_manifest_origin(row[1], key=key, source=path)
        _insert_manifest_entry(mapping, key, val, source=path)
    return mapping


def discover_touchstone_files(root_dir: str | Path) -> list[Path]:
    """Return sorted list of supported RF network (.s<N>p / .ts / .cti / .mdf) files."""
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"Directory not found: {root}")
    return sorted(
        p for p in root.rglob("*") if p.is_file() and _is_supported_network_file(p)
    )


def _diagnose_one_worker(
    args: tuple[str, str, str] | tuple[str, str, str, bool, str],
) -> dict[str, Any]:
    """Top-level pickleable worker for Windows spawn ProcessPoolExecutor (read-only stateless)."""
    from rfauto_contract.services.diagnosis import diagnose_file

    if len(args) == 5:
        path_str, eff_origin, rel_key, origin_inferred, origin_reason = args
    else:
        path_str, eff_origin, rel_key = args
        origin_inferred, origin_reason = False, "explicit"
    path = Path(path_str)
    try:
        rep = diagnose_file(path, origin=eff_origin, cache=None)
    except TouchstoneLoadError as exc:
        return {
            "file": rel_key,
            "origin": eff_origin,
            "origin_inferred": origin_inferred,
            "origin_inference_reason": origin_reason,
            "status": "PARSE_ERROR",
            "error": str(exc),
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "file": rel_key,
            "origin": eff_origin,
            "origin_inferred": origin_inferred,
            "origin_inference_reason": origin_reason,
            "status": "RUNTIME_ERROR",
            "error": str(exc),
        }
    by_id = {r.rule_id: r.status.value for r in rep.results}
    return {
        "file": rel_key,
        "origin": eff_origin,
        "origin_inferred": origin_inferred,
        "origin_inference_reason": origin_reason,
        "status": rep.overall_status.value,
        "n_ports": rep.metadata.get("n_ports"),
        "n_freqs": rep.metadata.get("n_freqs"),
        "has_noise": rep.metadata.get("has_noise", False),
        "integrity": by_id.get("checks.forensics.integrity"),
        "passivity": by_id.get("checks.forensics.passivity"),
        "reciprocity": by_id.get("checks.forensics.reciprocity"),
        "causality": by_id.get("checks.causality"),
        "undersampling": by_id.get("checks.undersampling"),
        "tdr": by_id.get("checks.tdr"),
    }


def batch_diagnose_dir(
    root_dir: str | Path,
    *,
    origin: str = "auto",
    workers: int = 4,
    use_cache: bool = True,
    cache_dir: str | Path = Path(".rfauto_contract_cache"),
    executor: str = "process",
    origin_manifest: str | Path | None = None,
) -> dict[str, Any]:
    """Run parallel X-Ray diagnosis across all Touchstone files in a directory.

    The parent process owns all ResultCache reads/writes while worker processes perform
    pure stateless read-only diagnosis (eliminating lock contention on Windows spawn).
    """
    exec_mode = executor.strip().lower()
    if exec_mode not in _VALID_EXECUTORS:
        raise ValueError(
            f"Unsupported executor {executor!r}; expected one of: process, thread, auto."
        )
    origin_val = origin.strip()
    if origin_val not in ("auto", "em_simulation", "vna_measurement"):
        raise ValueError(
            f"Unsupported origin {origin!r}; expected one of: auto, em_simulation, vna_measurement."
        )
    origin = origin_val
    manifest_map = _load_origin_manifest(origin_manifest) if origin_manifest is not None else {}

    t0 = time.perf_counter()
    files = discover_touchstone_files(root_dir)
    cache = ResultCache(cache_dir) if use_cache else None

    root_resolved = Path(root_dir).resolve()
    items: list[dict[str, Any]] = []
    uncached_tasks: list[tuple[str, str, str, bool, str, str | None]] = []
    for p in files:
        try:
            rel_key = p.resolve().relative_to(root_resolved).as_posix()
        except ValueError:
            rel_key = p.name
        manifest_hit = manifest_map.get(rel_key)
        if manifest_hit is None:
            manifest_hit = manifest_map.get(p.name)
        if manifest_hit is not None:
            eff_origin, origin_reason = manifest_hit, "manifest"
            origin_inferred = False
        elif origin == "auto":
            eff_origin, origin_reason = infer_origin_with_reason(p)
            origin_inferred = True
        else:
            eff_origin, origin_reason = origin, "explicit"
            origin_inferred = False
        cache_key: str | None = None
        if cache is not None:
            try:
                sha = hash_file_sha256(p)
                cache_key = cache.make_key(
                    sha,
                    {
                        "batch_item": True,
                        "origin": eff_origin,
                        "origin_inferred": origin_inferred,
                        "origin_reason": origin_reason,
                    },
                )
                cached = cache.get(cache_key)
                if cached is not None:
                    entry = dict(cached)
                    entry["file"] = rel_key
                    items.append(entry)
                    continue
            except OSError:
                cache_key = None
        uncached_tasks.append(
            (str(p), eff_origin, rel_key, origin_inferred, origin_reason, cache_key)
        )

    executor_used = "serial"
    fresh_results: list[tuple[str | None, dict[str, Any]]] = []
    if workers <= 1 or len(uncached_tasks) <= 1:
        for path_str, eff_origin, rel_key, oi, oreason, ckey in uncached_tasks:
            fresh_results.append(
                (ckey, _diagnose_one_worker((path_str, eff_origin, rel_key, oi, oreason)))
            )
    elif exec_mode in ("process", "auto"):
        try:
            with ProcessPoolExecutor(max_workers=workers) as proc_pool:
                fut_map = {
                    proc_pool.submit(_diagnose_one_worker, (ps, org, rk, oi, oreason)): ckey
                    for ps, org, rk, oi, oreason, ckey in uncached_tasks
                }
                for fut in as_completed(fut_map):
                    fresh_results.append((fut_map[fut], fut.result()))
            executor_used = "process"
        except (OSError, PermissionError):
            with ThreadPoolExecutor(max_workers=workers) as thr_pool:
                fut_map = {
                    thr_pool.submit(_diagnose_one_worker, (ps, org, rk, oi, oreason)): ckey
                    for ps, org, rk, oi, oreason, ckey in uncached_tasks
                }
                for fut in as_completed(fut_map):
                    fresh_results.append((fut_map[fut], fut.result()))
            executor_used = "thread"
    else:
        with ThreadPoolExecutor(max_workers=workers) as thr_pool:
            fut_map = {
                thr_pool.submit(_diagnose_one_worker, (ps, org, rk, oi, oreason)): ckey
                for ps, org, rk, oi, oreason, ckey in uncached_tasks
            }
            for fut in as_completed(fut_map):
                fresh_results.append((fut_map[fut], fut.result()))
        executor_used = "thread"

    for ckey, res in fresh_results:
        items.append(res)
        if cache is not None and ckey is not None and res.get("status") != "RUNTIME_ERROR":
            cache.put(ckey, res)

    items.sort(key=lambda d: str(d["file"]))
    elapsed = time.perf_counter() - t0
    parsed_ok = sum(1 for d in items if d["status"] not in ("PARSE_ERROR", "RUNTIME_ERROR"))
    origin_counts: dict[str, int] = {"em_simulation": 0, "vna_measurement": 0}
    reason_counts: dict[str, int] = {}
    for d in items:
        item_origin = str(d.get("origin") or "")
        if item_origin in origin_counts:
            origin_counts[item_origin] += 1
        elif item_origin:
            origin_counts[item_origin] = origin_counts.get(item_origin, 0) + 1
        item_reason = str(d.get("origin_inference_reason") or "unknown")
        reason_counts[item_reason] = reason_counts.get(item_reason, 0) + 1
    origin_inference_reason_counts = dict(sorted(reason_counts.items()))
    return {
        "root_dir": str(root_dir),
        "total_files": len(files),
        "parsed_ok": parsed_ok,
        "parse_errors": sum(1 for d in items if d["status"] == "PARSE_ERROR"),
        "runtime_errors": sum(1 for d in items if d["status"] == "RUNTIME_ERROR"),
        "passivity_pass": sum(1 for d in items if d.get("passivity") == "PASS"),
        "reciprocity_pass": sum(1 for d in items if d.get("reciprocity") == "PASS"),
        "causality_pass": sum(1 for d in items if d.get("causality") == "PASS"),
        "causality_warn": sum(1 for d in items if d.get("causality") == "WARN"),
        "causality_oos": sum(1 for d in items if d.get("causality") == "OUT_OF_SCOPE"),
        "causality_fail": sum(1 for d in items if d.get("causality") == "FAIL"),
        "with_noise": sum(1 for d in items if d.get("has_noise")),
        "origin_counts": origin_counts,
        "origin_inference_reason_counts": origin_inference_reason_counts,
        "executor_used": executor_used,
        "elapsed_s": round(elapsed, 3),
        "used_cache": use_cache,
        "items": items,
    }
