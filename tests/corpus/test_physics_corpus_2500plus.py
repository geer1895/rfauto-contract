"""Verification of the 2,581-file combined Touchstone corpus & paginated multi-facet API."""

from __future__ import annotations

import json
import time
from pathlib import Path

from rfauto_contract.checks import (
    check_causality,
    check_integrity,
    check_passivity,
    check_reciprocity,
)
from rfauto_contract.core.enums import CheckStatus
from rfauto_contract.io.touchstone import load_touchstone
from rfauto_contract.services.datasets import DatasetCatalogService

REPO_ROOT = Path(__file__).resolve().parents[2]
REAL_DIR = REPO_ROOT / "datasets" / "real_world"
CORPUS_DIR = REPO_ROOT / "datasets" / "physics_corpus"
CORPUS_MANIFEST = CORPUS_DIR / "MANIFEST.json"


def test_combined_catalog_2500plus_and_fast_pagination() -> None:
    svc = DatasetCatalogService(REAL_DIR)
    # Warm cache once
    p1 = svc.list_datasets(page=1, page_size=50)
    assert p1["total_available"] >= 2500
    assert len(p1["files"]) == 50
    assert p1["origins"]["real_measured_opensource"] >= 240
    assert p1["origins"]["verified_physics_corpus"] >= 2200
    assert p1["origins"]["adversarial_control"] >= 120
    assert {"sub6", "mid_mm", "mmwave"}.issubset(set(p1["bands"].keys()))

    # Cached page query must be ultra-fast (< 0.1s)
    t0 = time.perf_counter()
    p2 = svc.list_datasets(source_origin="adversarial_control", page=1, page_size=50)
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.1
    assert p2["matched"] == 120

    noise_ds = svc.list_datasets(has_noise=True, page=1, page_size=20)
    assert noise_ds["matched"] >= 250


def test_physics_corpus_manifest_exists_and_stratified_forensics() -> None:
    manifest = json.loads(CORPUS_MANIFEST.read_text(encoding="utf-8"))
    files = manifest["files"]
    assert len(files) >= 2300

    # Verify every single entry exists on disk with non-zero bytes
    for entry in files:
        rel = str(entry["filename"]).removeprefix("physics_corpus/")
        p = CORPUS_DIR / rel
        assert p.is_file() and p.stat().st_size > 0, str(p)

    # Stratified physics audit across representative passive, active & adversarial families
    svc = DatasetCatalogService(REAL_DIR)
    passive_samples = [
        "physics_corpus/filters/flt_000_butt_lpf_n2_C_q50.s2p",
        "physics_corpus/tlines_causal/tl_000_microstrip_FR4_10mm.s2p",
        "physics_corpus/waveguides/wg_000_WR90_Cu_20mm.s2p",
        "physics_corpus/couplers_dividers/wilk_000_18e8Hz.s3p",
        "physics_corpus/couplers_dividers/blh_000_24e8Hz.s4p",
        "physics_corpus/couplers_dividers/cpl_000_3dB_24e8Hz.s4p",
        "physics_corpus/antennas/ant1p_000_90e7Hz_q4.s1p",
        "physics_corpus/diff_channels_4p/diff_000_FR4_0ps.s4p",
    ]
    for rel in passive_samples:
        net = load_touchstone(svc.resolve_dataset_file(rel))
        assert check_integrity(net).status == CheckStatus.PASS, rel
        assert check_passivity(net, artifact_origin="em_simulation").status == CheckStatus.PASS, rel
        if net.n_ports >= 2:
            assert (
                check_reciprocity(net, artifact_origin="em_simulation").status == CheckStatus.PASS
            ), rel

    # Active noise sample carries valid NoiseData
    lna = load_touchstone(
        svc.resolve_dataset_file("physics_corpus/active_lna_pa/lna_000_g12dB.s2p")
    )
    assert lna.noise is not None and lna.noise.nfmin_db.size >= 10

    # Adversarial controls MUST be caught
    adv_np = load_touchstone(
        svc.resolve_dataset_file("physics_corpus/adversarial_controls/adv_nonpassive_00.s2p")
    )
    assert check_passivity(adv_np).status == CheckStatus.FAIL

    adv_nr = load_touchstone(
        svc.resolve_dataset_file("physics_corpus/adversarial_controls/adv_nonrecip_00.s2p")
    )
    assert check_reciprocity(adv_nr).status == CheckStatus.FAIL

    adv_nc = load_touchstone(
        svc.resolve_dataset_file("physics_corpus/adversarial_controls/adv_noncausal_00.s2p")
    )
    assert check_causality(adv_nc, mode="fail", is_passive=True).status in (
        CheckStatus.FAIL,
        CheckStatus.WARN,
    )
