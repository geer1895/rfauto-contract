"""Content-addressed result cache (default dir: .rfauto_contract_cache/, never contract/)."""

from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path
from typing import Any


def hash_file_sha256(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file on disk."""
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class ResultCache:
    """Deterministic SHA-256 content-addressed JSON cache for reports & diagnoses."""

    def __init__(self, cache_dir: str | Path = Path(".rfauto_contract_cache")) -> None:
        self.cache_dir = Path(cache_dir)

    def make_key(self, file_sha256: str, options: dict[str, Any]) -> str:
        """Build a stable cache key combining package version, file hash, and options."""
        from rfauto_contract import __version__

        payload = json.dumps(
            {"version": __version__, "file_sha256": file_sha256, "options": options},
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _entry_path(self, key: str) -> Path:
        return self.cache_dir / f"{key[:2]}" / f"{key}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        """Return cached JSON dict if present and readable, else None."""
        path = self._entry_path(key)
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return dict(data) if isinstance(data, dict) else None
        except (OSError, json.JSONDecodeError):
            return None

    def put(self, key: str, value: dict[str, Any]) -> Path:
        """Persist JSON dict atomically under its content-addressed key."""
        path = self._entry_path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            tmp_path.write_text(json.dumps(value, separators=(",", ":")), encoding="utf-8")
            os.replace(tmp_path, path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
        return path

    def clear(self) -> int:
        """Delete all cached JSON entries and return the number removed."""
        if not self.cache_dir.exists():
            return 0
        removed = 0
        for p in self.cache_dir.rglob("*.json"):
            p.unlink(missing_ok=True)
            removed += 1
        return removed
