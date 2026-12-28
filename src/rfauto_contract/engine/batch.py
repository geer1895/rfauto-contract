"""Parallel content-cached batch diagnosis engine (ProcessPoolExecutor / ThreadPoolExecutor)."""

from __future__ import annotations

import re
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from rfauto_contract.engine.cache import ResultCache, hash_file_sha256
from rfauto_contract.io.touchstone import TouchstoneLoadError

_SNP_EXT_RE = re.compile(r"^\.s[1-9]\d*p$", re.IGNORECASE)
_EXTRA_EXTS = frozenset({".ts", ".cti", ".mdf"})
_VALID_EXECUTORS = frozenset({"process", "thread", "auto"})


def _is_supported_network_file(path: Path) -> bool:
    suf = path.suffix.lower()
    return suf in _EXTRA_EXTS or bool(_SNP_EXT_RE.match(suf))


def _infer_origin(path: Path) -> str:
    low = path.name.lower()
    if any(k in low for k in ("vna", "e5071", "znb", "cable", "bfu", "measured", "dut_")):
        return "vna_measurement"
    return "em_simulation"


def discover_touchstone_files(root_dir: str | Path) -> list[Path]:
    """Return sorted list of supported RF network (.s<N>p / .ts / .cti / .mdf) files."""
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"Directory not found: {root}")
    return sorted(
        p for p in root.rglob("*") if p.is_file() and _is_supported_network_file(p)
    )


def _diagnose_one_worker(args: tuple[str, str, str]) -> dict[str, Any]:
    """Top-level pickleable worker for Windows spawn ProcessPoolExecutor (read-only stateless)."""
    from rfauto_contract.services.diagnosis import diagnose_file

    path_str, eff_origin, rel_key = args
    path = Path(path_str)
    try:
        rep = diagnose_file(path, origin=eff_origin, cache=None)
    except TouchstoneLoadError as exc:
        return {"file": rel_key, "status": "PARSE_ERROR", "error": str(exc)}
    except Exception as exc:  # noqa: BLE001
        return {"file": rel_key, "status": "RUNTIME_ERROR", "error": str(exc)}
    by_id = {r.rule_id: r.status.value for r in rep.results}
    return {
        "file": rel_key,
        "origin": eff_origin,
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

    t0 = time.perf_counter()
    files = discover_touchstone_files(root_dir)
    cache = ResultCache(cache_dir) if use_cache else None

    root_resolved = Path(root_dir).resolve()
    items: list[dict[str, Any]] = []
    uncached_tasks: list[tuple[str, str, str, str | None]] = []
    for p in files:
        try:
            rel_key = p.resolve().relative_to(root_resolved).as_posix()
        except ValueError:
            rel_key = p.name
        eff_origin = _infer_origin(p) if origin == "auto" else origin
        cache_key: str | None = None
        if cache is not None:
            try:
                sha = hash_file_sha256(p)
                cache_key = cache.make_key(sha, {"batch_item": True, "origin": eff_origin})
                cached = cache.get(cache_key)
                if cached is not None:
                    entry = dict(cached)
                    entry["file"] = rel_key
                    items.append(entry)
                    continue
            except OSError:
                cache_key = None
        uncached_tasks.append((str(p), eff_origin, rel_key, cache_key))

    executor_used = "serial"
    fresh_results: list[tuple[str | None, dict[str, Any]]] = []
    if workers <= 1 or len(uncached_tasks) <= 1:
        for path_str, eff_origin, rel_key, ckey in uncached_tasks:
            fresh_results.append((ckey, _diagnose_one_worker((path_str, eff_origin, rel_key))))
    elif exec_mode in ("process", "auto"):
        try:
            with ProcessPoolExecutor(max_workers=workers) as proc_pool:
                fut_map = {
                    proc_pool.submit(_diagnose_one_worker, (ps, org, rk)): ckey
                    for ps, org, rk, ckey in uncached_tasks
                }
                for fut in as_completed(fut_map):
                    fresh_results.append((fut_map[fut], fut.result()))
            executor_used = "process"
        except (OSError, PermissionError):
            with ThreadPoolExecutor(max_workers=workers) as thr_pool:
                fut_map = {
                    thr_pool.submit(_diagnose_one_worker, (ps, org, rk)): ckey
                    for ps, org, rk, ckey in uncached_tasks
                }
                for fut in as_completed(fut_map):
                    fresh_results.append((fut_map[fut], fut.result()))
            executor_used = "thread"
    else:
        with ThreadPoolExecutor(max_workers=workers) as thr_pool:
            fut_map = {
                thr_pool.submit(_diagnose_one_worker, (ps, org, rk)): ckey
                for ps, org, rk, ckey in uncached_tasks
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
        "executor_used": executor_used,
        "elapsed_s": round(elapsed, 3),
        "used_cache": use_cache,
        "items": items,
    }
