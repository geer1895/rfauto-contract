"""Parallel content-cached batch diagnosis engine for large Touchstone directories."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from rfauto_contract.engine.cache import ResultCache
from rfauto_contract.io.touchstone import TouchstoneLoadError

_EXTS = {".s1p", ".s2p", ".s3p", ".s4p", ".s5p", ".s6p", ".s8p", ".s12p", ".s16p", ".ts"}


def _infer_origin(path: Path) -> str:
    low = path.name.lower()
    if any(k in low for k in ("vna", "e5071", "znb", "cable", "bfu", "measured", "dut_")):
        return "vna_measurement"
    return "em_simulation"


def discover_touchstone_files(root_dir: str | Path) -> list[Path]:
    """Return sorted list of Touchstone (.s*p / .ts) files under root_dir."""
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"Directory not found: {root}")
    return sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in _EXTS
    )


def batch_diagnose_dir(
    root_dir: str | Path,
    *,
    origin: str = "auto",
    workers: int = 4,
    use_cache: bool = True,
    cache_dir: str | Path = Path(".rfauto_contract_cache"),
) -> dict[str, Any]:
    """Run parallel X-Ray diagnosis across all Touchstone files in a directory."""
    t0 = time.perf_counter()
    files = discover_touchstone_files(root_dir)
    cache = ResultCache(cache_dir) if use_cache else None

    def _run_one(path: Path) -> dict[str, Any]:
        from rfauto_contract.services.diagnosis import diagnose_file

        eff_origin = _infer_origin(path) if origin == "auto" else origin
        try:
            rep = diagnose_file(path, origin=eff_origin, cache=cache)
        except TouchstoneLoadError as exc:
            return {"file": path.name, "status": "PARSE_ERROR", "error": str(exc)}
        except Exception as exc:  # noqa: BLE001
            return {"file": path.name, "status": "RUNTIME_ERROR", "error": str(exc)}
        by_id = {r.rule_id: r.status.value for r in rep.results}
        return {
            "file": path.name,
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

    items: list[dict[str, Any]] = []
    if workers <= 1:
        for p in files:
            items.append(_run_one(p))
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_run_one, p) for p in files]
            for fut in as_completed(futs):
                items.append(fut.result())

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
        "elapsed_s": round(elapsed, 3),
        "used_cache": use_cache,
        "items": items,
    }
