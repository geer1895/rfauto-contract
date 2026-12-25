"""Parity, zero-skrf cold-start, root-cause, complex-Z0, and statistical corner tests."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import skrf

from rfauto_contract.checks.corners import clopper_pearson_lower_95, evaluate_corners
from rfauto_contract.core.enums import CheckStatus
from rfauto_contract.core.models import ContractSpec, NetworkData
from rfauto_contract.core.renorm import renormalize_network
from rfauto_contract.io.touchstone import from_skrf_network, load_touchstone
from rfauto_contract.io.touchstone_fast import FallbackToSkrf, parse_touchstone_fast
from rfauto_contract.services.diagnosis import diagnose_network

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = REPO_ROOT / "datasets" / "real_world"


def test_fast_touchstone_parity_across_real_corpus_categories() -> None:
    samples = [
        "ring_slot_measured.s1p",
        "wr2p2_line.s2p",
        "BFU520_05V0_010mA_NF_SP.s2p",
        "tee.s3p",
        "MiniCircuits_ZX10Q-2-19-S+_Plus25degC.s4p",
        "Agilent_E5071B.s4p",
        "RS_ZNB8.s4p",
        "cst_example_6ports_V2.ts",
        "helic_example_6ports_V2.ts",
        "ts_ex_2.ts",
        "ts_ex_3.ts",
        "ts_ex_4.ts",
        "ts_ex_5.ts",
        "ts_ex_6.ts",
        "ts_ex_10.ts",
        "ts_ex_12.ts",
        "ts_ex_16.ts",
        "ts_ex_17.ts",
    ]
    checked = 0
    for fn in samples:
        p = DATASET_DIR / fn
        if not p.exists():
            continue
        ref = from_skrf_network(skrf.Network(str(p)), source_path=p)
        try:
            fast = parse_touchstone_fast(p)
        except FallbackToSkrf:
            # Acceptable for exotic keywords like [Mixed-Mode Order] or Y/Z/H/G.
            loaded = load_touchstone(p)
            txt = p.read_text(encoding="utf-8", errors="ignore")
            if "[mixed-mode order]" in txt.lower():
                import re

                from rfauto_contract.io.touchstone21 import build_mixed_mode_transform

                mm_m = re.search(r"\[Mixed-Mode Order\]\s*([^\r\n]+)", txt, re.IGNORECASE)
                assert mm_m is not None
                m_mat = build_mixed_mode_transform(mm_m.group(1).split(), loaded.n_ports)
                s_mm = m_mat[None, :, :] @ loaded.s @ m_mat.conj().T[None, :, :]
                # Verify exact unitary equivalence (eigenvalues & singular values invariant
                # under skrf's internal mixed-mode port reordering).
                sv_mm = np.linalg.svd(s_mm, compute_uv=False)
                sv_ref = np.linalg.svd(ref.s, compute_uv=False)
                assert np.allclose(sv_mm, sv_ref, atol=1e-10, rtol=1e-10)
                eig_mm = np.sort_complex(np.linalg.eigvals(s_mm[0]))
                eig_ref = np.sort_complex(np.linalg.eigvals(ref.s[0]))
                assert np.allclose(eig_mm, eig_ref, atol=1e-10, rtol=1e-10)
            else:
                assert np.allclose(loaded.s, ref.s, atol=1e-10, rtol=1e-10)
            continue
        checked += 1
        assert fast.n_ports == ref.n_ports, fn
        assert np.allclose(fast.freq_hz, ref.freq_hz, rtol=1e-10, atol=1e-6), fn
        assert np.allclose(fast.s, ref.s, rtol=1e-9, atol=1e-9), fn
        if ref.noise is not None:
            assert fast.noise is not None, fn
            assert np.allclose(fast.noise.nfmin_db, ref.noise.nfmin_db, atol=1e-8), fn
            assert np.allclose(fast.noise.gamma_opt, ref.noise.gamma_opt, atol=1e-8), fn
            assert np.allclose(fast.noise.rn_ohm, ref.noise.rn_ohm, atol=1e-6), fn
    assert checked >= 8


def test_load_touchstone_does_not_import_skrf_on_hot_path() -> None:
    script = (
        "import sys; "
        "from rfauto_contract.io.touchstone import load_touchstone; "
        "net = load_touchstone('datasets/real_world/BFU520_05V0_010mA_NF_SP.s2p'); "
        "assert net.n_ports == 2 and net.noise is not None; "
        "assert 'skrf' not in sys.modules, 'skrf leaked into cold-start!'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout


def test_renorm_rejects_non_positive_real_z0() -> None:
    net = NetworkData(
        freq_hz=np.array([1e9, 2e9]),
        s=np.zeros((2, 1, 1), dtype=np.complex128),
        z0=np.array([-50.0 + 0j]),
    )
    with pytest.raises(ValueError, match="Re\\(z0\\) > 0"):
        renormalize_network(net, z_ref=50.0)


def test_root_cause_synthesis_and_corner_cpk_clopper_pearson() -> None:
    # Active 2-port gain on diagnose emits ACTIVE_DEVICE_GAIN_EXPECTED (not mesh defect)
    f = np.linspace(1e9, 3e9, 21)
    s_gain = np.zeros((21, 2, 2), dtype=np.complex128)
    s_gain[:, 1, 0] = 1.5
    net_gain = NetworkData(freq_hz=f, s=s_gain, z0=np.array([50.0, 50.0]))
    rep = diagnose_network(net_gain, origin="em_simulation")
    codes = [c["code"] for c in rep.metadata.get("root_causes", [])]
    assert "ACTIVE_DEVICE_GAIN_EXPECTED" in codes
    assert "PASSIVITY_UNCONVERGED_MESH" not in codes

    # Passive contract on the same network MUST still emit PASSIVITY_UNCONVERGED_MESH & exit 2
    from rfauto_contract.engine.runner import ContractRunner

    pas_spec = ContractSpec.model_validate(
        {
            "schema_version": "0.1",
            "name": "Passive Gain Block",
            "device": {"passive": True, "reciprocal": True, "num_ports": 2},
        }
    )
    pas_rep = ContractRunner().run_in_memory(pas_spec, nominal=net_gain)
    assert pas_rep.exit_code == 2
    pas_codes = [c["code"] for c in pas_rep.metadata.get("root_causes", [])]
    assert "PASSIVITY_UNCONVERGED_MESH" in pas_codes

    # Clopper-Pearson exact edge checks
    assert clopper_pearson_lower_95(0, 10) == 0.0
    assert abs(clopper_pearson_lower_95(10, 10) - (0.05 ** 0.1)) < 1e-12
    assert 0.5 < clopper_pearson_lower_95(9, 10) < 0.9

    # Statistical corners yield + Cpk + 95% LCB
    spec = ContractSpec.model_validate(
        {
            "schema_version": "0.1",
            "name": "Corner Stats",
            "device": {"passive": True, "reciprocal": True, "num_ports": 2},
            "specs": [
                {
                    "id": "il",
                    "metric": "s_db",
                    "port_out": 2,
                    "port_in": 1,
                    "band": ["1 GHz", "3 GHz"],
                    "op": ">=",
                    "limit": "-2.0 dB",
                }
            ],
            "corners": {"min_yield": 0.8},
        }
    )
    corners = []
    for att in (0.95, 0.92, 0.88, 0.85, 0.82):
        s = np.zeros((21, 2, 2), dtype=np.complex128)
        s[:, 1, 0] = att
        s[:, 0, 1] = att
        corners.append(NetworkData(freq_hz=f, s=s, z0=np.array([50.0, 50.0]), name=f"c_{att}"))
    res = evaluate_corners(spec, corners)
    assert res.status == CheckStatus.PASS
    assert res.details["yield_lcb_95"] is not None
    assert res.details["cpk"] is not None and res.details["cpk"] > 0.0
