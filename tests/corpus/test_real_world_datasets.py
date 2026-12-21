"""End-to-end verification on 20 real-world open-source Touchstone (.sNp / .ts) files."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest

from rfauto_contract.bounds import compute_two_port_invariants
from rfauto_contract.checks import (
    check_causality,
    check_integrity,
    check_passivity,
    check_reciprocity,
    check_undersampling,
)
from rfauto_contract.core.enums import CheckStatus
from rfauto_contract.core.renorm import renormalize_s
from rfauto_contract.io import load_touchstone

DATASET_DIR = Path(__file__).resolve().parents[2] / "datasets" / "real_world"
MANIFEST_PATH = DATASET_DIR / "MANIFEST.json"


def _load_manifest() -> list[dict[str, object]]:
    if not MANIFEST_PATH.exists():
        pytest.skip("datasets/real_world/MANIFEST.json not present")
    data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    return list(data["files"])


def test_real_world_manifest_all_20_files_parse_and_audit_fast() -> None:
    """All 20 real-world files (incl. TS 2.0 .ts, 8-port HFSS, 6701-pt sweeps) audit in < 20s."""
    entries = _load_manifest()
    assert len(entries) >= 20

    t0 = time.perf_counter()
    for entry in entries:
        fname = str(entry["filename"])
        cat = str(entry["category"])
        net = load_touchstone(DATASET_DIR / fname)
        assert check_integrity(net).status == CheckStatus.PASS
        origin = (
            "vna_measurement"
            if ("vna" in cat or "microstrip" in cat or "transistor" in cat)
            else "em_simulation"
        )
        is_active = "active" in cat
        if not is_active:
            check_passivity(net, artifact_origin=origin)
        if not is_active and net.n_ports >= 2:
            check_reciprocity(net, artifact_origin=origin)
        check_causality(net, mode="warn", is_passive=not is_active, artifact_origin=origin)
        check_undersampling(net)
    elapsed = time.perf_counter() - t0
    budget_s = max(20.0, len(entries) * 0.30)
    per_file_ms = (elapsed / len(entries)) * 1000.0
    assert elapsed < budget_s, (
        f"Real-world {len(entries)}-file serial audit regressed to "
        f"{elapsed:.2f}s ({per_file_ms:.1f} ms/file; budget {budget_s:.1f}s)"
    )


def test_real_world_known_clean_passive_zero_false_positives() -> None:
    """Real measured/EM passive devices must pass passivity & reciprocity without false FAIL."""
    clean_vna = [
        "ring_slot_measured.s1p",
        "wr2p2_line.s2p",
        "MiniCircuits_ZX10Q-2-19-S+_Plus25degC.s4p",
        "Agilent_E5071B.s4p",
        "RS_ZNB8.s4p",
        "dut_microstrip_3cm.s2p",
        "dut_microstrip_6cm.s2p",
    ]
    for fn in clean_vna:
        net = load_touchstone(DATASET_DIR / fn)
        assert check_passivity(net, artifact_origin="vna_measurement").status == CheckStatus.PASS
        if net.n_ports >= 2:
            assert (
                check_reciprocity(net, artifact_origin="vna_measurement").status
                == CheckStatus.PASS
            )

    clean_em = [
        "designer_bandpass_filter_450_550MHz.s2p",
        "tee.s3p",
        "hfss_oneport.s1p",
        "hfss_twoport.s2p",
        "hfss_18.2.s3p",
        "ansys_terminal_data.s4p",
    ]
    for fn in clean_em:
        net = load_touchstone(DATASET_DIR / fn)
        assert check_passivity(net, artifact_origin="em_simulation").status == CheckStatus.PASS
        if net.n_ports >= 2:
            assert (
                check_reciprocity(net, artifact_origin="em_simulation").status == CheckStatus.PASS
            )


def test_real_world_touchstone_v2_and_bfu520_noise_extraction() -> None:
    """Touchstone 2.0 6-port .ts and BFU520 active transistor NoiseData parse cleanly."""
    cst6 = load_touchstone(DATASET_DIR / "cst_example_6ports_V2.ts")
    assert cst6.n_ports == 6 and cst6.n_freqs == 1001
    helic6 = load_touchstone(DATASET_DIR / "helic_example_6ports_V2.ts")
    assert helic6.n_ports == 6 and helic6.n_freqs == 17

    bfu = load_touchstone(DATASET_DIR / "BFU520_05V0_010mA_NF_SP.s2p")
    assert bfu.n_ports == 2 and bfu.n_freqs == 37
    assert bfu.noise is not None
    assert bfu.noise.nfmin_db.size == 37
    assert float(np.min(bfu.noise.nfmin_db)) > 0.5
    assert float(np.max(bfu.noise.nfmin_db)) < 2.0
    inv = compute_two_port_invariants(bfu.s)
    assert np.all(np.isfinite(inv["mason_u_lin"]))
    assert float(np.max(inv["msg_db"])) > 14.0


def test_vectorized_renorm_matches_skrf_to_machine_precision() -> None:
    """Batched 3D vectorized renormalize_s matches scikit-rf power-wave renorm to < 1e-14."""
    import skrf.network

    rng = np.random.default_rng(7)
    s = 0.25 * (rng.normal(size=(200, 4, 4)) + 1j * rng.normal(size=(200, 4, 4)))
    z0 = np.array([37.0 + 12.0j, 50.0, 75.0 - 8.0j, 100.0 + 5.0j], dtype=np.complex128)
    s_ours = renormalize_s(s, z0, z_ref=50.0)
    s_ref = skrf.network.renormalize_s(
        s, z0, np.full(4, 50.0, dtype=np.complex128), s_def="power"
    )
    np.testing.assert_allclose(s_ours, s_ref, atol=1e-14)
