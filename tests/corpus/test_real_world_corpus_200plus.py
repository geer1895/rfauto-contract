"""Stress tests across 240+ unique real-world Touchstone files & content-addressed cache."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rfauto_contract.engine import ResultCache, batch_diagnose_dir

DATASET_DIR = Path(__file__).resolve().parents[2] / "datasets" / "real_world"
MANIFEST_PATH = DATASET_DIR / "MANIFEST.json"


def test_real_world_corpus_200plus_manifest_and_parallel_batch(tmp_path: Path) -> None:
    if not MANIFEST_PATH.exists():
        pytest.skip("datasets/real_world/MANIFEST.json not present")
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert manifest["valid_count"] >= 220

    cache_dir = tmp_path / ".rfauto_contract_cache"
    cold = batch_diagnose_dir(DATASET_DIR, workers=4, use_cache=True, cache_dir=cache_dir)
    assert cold["total_files"] >= 220
    assert cold["parse_errors"] == 0
    assert cold["runtime_errors"] == 0
    assert cold["parsed_ok"] == cold["total_files"]

    hot = batch_diagnose_dir(DATASET_DIR, workers=4, use_cache=True, cache_dir=cache_dir)
    assert hot["total_files"] == cold["total_files"]
    assert hot["passivity_pass"] == cold["passivity_pass"]
    assert hot["reciprocity_pass"] == cold["reciprocity_pass"]
    assert hot["causality_pass"] == cold["causality_pass"]
    assert hot["elapsed_s"] < 5.0
    assert ResultCache(cache_dir).clear() >= 220
