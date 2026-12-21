"""Mtime-cached, paginated multi-facet dataset explorer over real_world + physics_corpus."""

from __future__ import annotations

import json
import math
import threading
from pathlib import Path
from typing import Any

# Process-level mtime cache keyed by resolved datasets_dir string.
_CACHE: dict[str, tuple[tuple[float, float], dict[str, Any]]] = {}
_CACHE_LOCK = threading.Lock()


def _mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime if path.exists() else 0.0
    except OSError:
        return 0.0


def _merge_counts(dst: dict[str, int], src: dict[str, int]) -> None:
    for k, v in src.items():
        dst[k] = dst.get(k, 0) + int(v)


def _load_merged_index(datasets_dir: Path) -> dict[str, Any]:
    real_manifest = datasets_dir / "MANIFEST.json"
    sibling_corpus_dir = datasets_dir.parent / "physics_corpus"
    corpus_manifest = sibling_corpus_dir / "MANIFEST.json"
    stamp = (_mtime(real_manifest), _mtime(corpus_manifest))
    key = str(datasets_dir.resolve())
    with _CACHE_LOCK:
        cached = _CACHE.get(key)
        if cached is not None and cached[0] == stamp:
            return cached[1]

    files: list[dict[str, Any]] = []
    categories: dict[str, int] = {}
    origins: dict[str, int] = {}
    bands: dict[str, int] = {}
    corner_families: dict[str, list[str]] = {}

    if real_manifest.exists():
        raw = json.loads(real_manifest.read_text(encoding="utf-8"))
        for entry in raw.get("files", []):
            item = dict(entry)
            item.setdefault("source_origin", "real_measured_opensource")
            files.append(item)
            o = str(item.get("source_origin", "real_measured_opensource"))
            origins[o] = origins.get(o, 0) + 1
            b = str(item.get("band_class", ""))
            if b:
                bands[b] = bands.get(b, 0) + 1
            c = str(item.get("category", "other"))
            categories[c] = categories.get(c, 0) + 1

    if corpus_manifest.exists():
        raw_c = json.loads(corpus_manifest.read_text(encoding="utf-8"))
        for entry in raw_c.get("files", []):
            item = dict(entry)
            files.append(item)
            o = str(item.get("source_origin", "verified_physics_corpus"))
            origins[o] = origins.get(o, 0) + 1
            b = str(item.get("band_class", ""))
            if b:
                bands[b] = bands.get(b, 0) + 1
            c = str(item.get("category", "other"))
            categories[c] = categories.get(c, 0) + 1
            cf = item.get("corner_family")
            if cf:
                corner_families.setdefault(str(cf), []).append(str(item["filename"]))

    for fam in corner_families:
        corner_families[fam].sort()

    merged = {
        "total_available": len(files),
        "categories": dict(sorted(categories.items())),
        "origins": dict(sorted(origins.items())),
        "bands": dict(sorted(bands.items())),
        "corner_families": dict(sorted(corner_families.items())),
        "files": files,
    }
    with _CACHE_LOCK:
        _CACHE[key] = (stamp, merged)
    return merged


class DatasetCatalogService:
    """Fast cached explorer over datasets/real_world/ and sibling datasets/physics_corpus/."""

    def __init__(self, datasets_dir: str | Path = Path("datasets/real_world")) -> None:
        self.datasets_dir = Path(datasets_dir)
        self.manifest_path = self.datasets_dir / "MANIFEST.json"
        self.corpus_dir = self.datasets_dir.parent / "physics_corpus"

    def list_datasets(
        self,
        *,
        category: str | None = None,
        n_ports: int | None = None,
        query: str | None = None,
        source_origin: str | None = None,
        band: str | None = None,
        has_noise: bool | None = None,
        corner_family: str | None = None,
        page: int | None = None,
        page_size: int = 50,
        limit: int = 300,
    ) -> dict[str, Any]:
        index = _load_merged_index(self.datasets_dir)
        files = list(index["files"])

        if source_origin:
            files = [f for f in files if str(f.get("source_origin", "")) == source_origin]
        if band:
            files = [f for f in files if str(f.get("band_class", "")) == band]
        if has_noise is True:
            files = [f for f in files if bool(f.get("has_noise", False))]
        if corner_family:
            files = [f for f in files if str(f.get("corner_family", "")) == corner_family]
        if category:
            files = [f for f in files if str(f.get("category", "")) == category]
        if n_ports is not None:
            if n_ports >= 4:
                files = [f for f in files if int(f.get("n_ports", 0) or 0) >= 4]
            else:
                files = [f for f in files if int(f.get("n_ports", 0) or 0) == n_ports]
        if query:
            q = query.strip().lower()
            files = [
                f
                for f in files
                if q in str(f.get("filename", "")).lower()
                or q in str(f.get("description", "")).lower()
                or q in str(f.get("category", "")).lower()
                or q in str(f.get("corner_family", "")).lower()
            ]

        matched = len(files)
        if page is not None:
            ps = max(1, min(300, int(page_size)))
            total_pages = max(1, math.ceil(matched / ps))
            pg = max(1, min(total_pages, int(page)))
            start = (pg - 1) * ps
            sliced = files[start : start + ps]
        else:
            ps = max(1, min(3000, int(limit)))
            total_pages = max(1, math.ceil(matched / ps))
            pg = 1
            sliced = files[:ps]

        return {
            "total_available": index["total_available"],
            "matched": matched,
            "page": pg,
            "page_size": ps,
            "total_pages": total_pages,
            "categories": index["categories"],
            "origins": index["origins"],
            "bands": index["bands"],
            "corner_families": index["corner_families"],
            "files": sliced,
        }

    def resolve_dataset_file(self, filename: str) -> Path:
        """Resolve a safe relative path inside datasets_dir or sibling physics_corpus/."""
        raw = str(filename).strip()
        if not raw or "\\" in raw or ".." in raw or ":" in raw or raw.startswith("/"):
            raise ValueError(f"Invalid dataset filename: {filename!r}")
        if raw.startswith("physics_corpus/"):
            rel = raw.removeprefix("physics_corpus/")
            if not rel or "/" not in rel:
                raise ValueError(f"Invalid physics_corpus path: {filename!r}")
            root = self.corpus_dir.resolve()
            target = (root / rel).resolve()
            if not target.is_relative_to(root):
                raise ValueError(f"Path traversal blocked: {filename!r}")
            if not target.exists() or not target.is_file():
                raise FileNotFoundError(f"Dataset file not found: {filename!r}")
            return target
        if "/" in raw:
            raise ValueError(f"Invalid dataset filename: {filename!r}")
        root = self.datasets_dir.resolve()
        target = (root / raw).resolve()
        if not target.is_relative_to(root):
            raise ValueError(f"Path traversal blocked: {filename!r}")
        if not target.exists() or not target.is_file():
            raise FileNotFoundError(f"Dataset file not found: {filename!r}")
        return target
