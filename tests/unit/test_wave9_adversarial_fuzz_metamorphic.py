"""Wave 9.2 (#587): deterministic adversarial fuzzing + metamorphic invariants (seed=20270101).

Covers all 5 attack surfaces with 100% generic synthetic data:
1. 41-rule bounds fuzzing (extreme scales, bool/NaN/Inf/bad units, order DoS cap, allow_nan=False).
2. zero_trust_error_bars_v1 & .rfpack.zip tampering (incl. literal JSON NaN/Infinity rejection).
3. Metamorphic physics invariants (4P cyclic permutation, Z0 renorm, spec-order, grid density,
   unmeasured placeholder perturbation incl. NaN/99.0, strictness monotonicity).
4. filter-audit (20 seeded distorted S2Ps -> 0 false PASS) & cam-signoff IPC-D-356A fuzzing.
"""

from __future__ import annotations

import json
import math
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from rfauto_contract.bounds.packs.passive import prototype_g_sum
from rfauto_contract.checks.cam_signoff import (
    CamSignoffManifest,
    evaluate_cam_signoff,
    parse_ipc356_d356,
)
from rfauto_contract.checks.error_bar_cert import (
    ERROR_BAR_SCHEMA_VERSION,
    parse_error_bars_cert,
)
from rfauto_contract.checks.filter_forensics import audit_filter_network
from rfauto_contract.core.enums import CheckStatus
from rfauto_contract.core.models import ContractSpec, NetworkData
from rfauto_contract.core.ports import permute_network
from rfauto_contract.core.renorm import renormalize_network
from rfauto_contract.dsl import Contract
from rfauto_contract.engine.runner import ContractRunner
from rfauto_contract.io.rfpack import export_rfpack, load_rfpack
from rfauto_contract.io.touchstone import write_touchstone_file
from rfauto_contract.services.feasibility import compute_feasibility_map
from rfauto_contract.services.presets import BOUND_PRESETS

_DATASETS_DIR = Path(__file__).resolve().parents[2] / "datasets" / "real_world"
_SEED = 20270101


def test_w9_bounds_41_rules_fuzz_zero_crash_zero_nan_and_order_dos_guard() -> None:
    runner = ContractRunner()
    ext_vals: list[Any] = [
        1e-12,
        1e5,
        0,
        0.0,
        -1,
        -1e9,
        True,
        False,
        float("nan"),
        float("inf"),
        float("-inf"),
        "",
        "abc",
        "1e999",
        "0 GHz",
        "-5 dB",
    ]
    assert len(BOUND_PRESETS) == 41
    for sk, (dev, base_cfg) in sorted(BOUND_PRESETS.items()):
        for k in base_cfg:
            if isinstance(base_cfg[k], (list, dict)) or k in (
                "load_sparam",
                "transistor_sparam",
            ):
                continue
            for ev in ext_vals:
                cfg = dict(base_cfg)
                cfg[k] = ev
                try:
                    spec = ContractSpec.model_validate(
                        {
                            "schema_version": "0.1",
                            "name": f"w9_{sk}_{k}",
                            "device": dev,
                            "bounds": {sk: cfg},
                        }
                    )
                    rep = runner.run_in_memory(spec, base_dir=_DATASETS_DIR, bounds_only=True)
                except ValueError:
                    continue
                json.dumps(rep.model_dump(mode="json"), allow_nan=False)

    # Bug hunted & killed in Wave 9.2: unbounded order caused range(1, 1e12) DoS hang!
    with pytest.raises(ValueError, match="<= 64"):
        prototype_g_sum(100_000)
    c_dev, c_cfg = BOUND_PRESETS["cohn_filter_loss"]
    dos_spec = ContractSpec.model_validate(
        {
            "schema_version": "0.1",
            "name": "cohn_dos",
            "device": c_dev,
            "bounds": {"cohn_filter_loss": {**c_cfg, "order": 1_000_000_000_000}},
        }
    )
    dos_rep = runner.run_in_memory(dos_spec, base_dir=_DATASETS_DIR, bounds_only=True)
    assert dos_rep.overall_status == CheckStatus.OUT_OF_SCOPE
    assert dos_rep.exit_code == 1


def test_w9_rfpack_and_error_bar_tampering_rejected(tmp_path: Path) -> None:
    freqs = np.linspace(1e9, 5e9, 11)
    s = np.zeros((11, 2, 2), dtype=np.complex128)
    s[:, 0, 0] = s[:, 1, 1] = 0.03
    s[:, 1, 0] = s[:, 0, 1] = 0.90
    s2p = write_touchstone_file(
        NetworkData(freq_hz=freqs, s=s, z0=np.array([50.0, 50.0])),
        tmp_path / "line.s2p",
    )

    # 1) Corrupt zip rejected
    bad_zip = tmp_path / "corrupt.rfpack.zip"
    bad_zip.write_bytes(b"PK\x03\x04truncated")
    with pytest.raises(zipfile.BadZipFile):
        load_rfpack(bad_zip)

    # 2) Bug hunted & killed in Wave 9.2: literal NaN/Infinity in rfpack JSON payloads rejected!
    nan_pack = tmp_path / "nan_payload.rfpack.zip"
    export_rfpack(
        nan_pack,
        s2p,
        accuracy_certificate={"error_bars": {"schema_version": ERROR_BAR_SCHEMA_VERSION}},
    )
    # Rewrite archive with literal NaN inside accuracy_certificate.json
    nan_pack2 = tmp_path / "nan_payload_rewrite.rfpack.zip"
    with zipfile.ZipFile(nan_pack, "r") as zin, zipfile.ZipFile(nan_pack2, "w") as zout:
        for item in zin.infolist():
            data = (
                b'{"error_bars": {"x": NaN}}'
                if item.filename == "accuracy_certificate.json"
                else zin.read(item.filename)
            )
            zout.writestr(item, data)
    with pytest.raises(ValueError, match="SHA-256|Non-finite"):
        load_rfpack(nan_pack2)

    # Also test manifest matching the NaN file's SHA-256 (parse_constant must still reject!)
    nan_file = tmp_path / "nan_cert.json"
    nan_file.write_text('{"error_bars": {"x": Infinity}}', encoding="utf-8")
    nan_pack3 = tmp_path / "nan_matched_sha.rfpack.zip"
    with pytest.raises(ValueError, match="Non-finite JSON constant"):
        export_rfpack(nan_pack3, s2p, accuracy_certificate=nan_file)

    # 3) Tampered error_bars payloads
    for bad_eb in (
        {
            "error_bars": {
                "schema_version": ERROR_BAR_SCHEMA_VERSION,
                "freqs_hz": [1e9, 1e9, 2e9],
                "unestimated_discretization": False,
                "s_param_error_bar_abs": [0.01, 0.01, 0.01],
            }
        },
        {
            "error_bars": {
                "schema_version": ERROR_BAR_SCHEMA_VERSION,
                "freqs_hz": [1e9, 2e9],
                "unestimated_discretization": False,
                "discrete_amr_delta_s": 0.1,
                "s_param_error_bar_abs": [0.001, 0.001],
            }
        },
        {
            "error_bars": {
                "schema_version": ERROR_BAR_SCHEMA_VERSION,
                "freqs_hz": [1e9, 2e9],
                "unestimated_discretization": False,
                "s_param_error_bar_abs": [0.01, True],
            }
        },
    ):
        with pytest.raises(ValueError):
            parse_error_bars_cert(bad_eb)

    # 4) Inverted mesh + CERTIFIED_PASS never yields signoff_eligible=True
    valid_cert = {
        "error_bars": {
            "schema_version": ERROR_BAR_SCHEMA_VERSION,
            "freqs_hz": [float(f) for f in freqs],
            "discrete_amr_delta_s": 0.005,
            "unestimated_discretization": False,
            "solver_residual_bound": 1e-8,
            "mor_roussopoulos_bound": 0.0,
            "s_param_error_bar_abs": [0.006] * freqs.size,
            "partial_error_bar": False,
            "port_mode_diag": {"waveport_n_modes": 1, "higher_order_mode_above_cutoff": False},
            "febi_quadrature_diag": None,
            "validity_domain": {"z0_ref_ohm": 50.0},
        }
    }
    inv_pack = export_rfpack(
        tmp_path / "inv_mesh.rfpack.zip",
        s2p,
        accuracy_certificate=valid_cert,
        mesh_quality={"n_elements": 500, "n_inverted": 3, "min_jacobian": -0.02},
    )
    spec = (
        Contract("inv_test")
        .passive(2)
        .expect_s_db("rl", 1, 1, ("2 GHz", "4 GHz"), "<=", "-20 dB")
        .build()
    )
    rep = ContractRunner().run_rfpack(inv_pack, contract=spec)
    assert rep.exit_code == 2 and rep.overall_status == CheckStatus.FAIL
    assert rep.metadata["credibility_states"]["signoff_eligible"] is False


def test_w9_metamorphic_physics_invariants() -> None:
    rng = np.random.default_rng(_SEED)
    freqs = np.linspace(1e9, 5e9, 21)
    s4 = np.zeros((21, 4, 4), dtype=np.complex128)
    for k in range(21):
        a = 0.25 * (rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4)))
        a = 0.5 * (a + a.T)
        sv = float(np.max(np.linalg.svd(a, compute_uv=False)))
        if sv > 0.9:
            a *= 0.9 / sv
        s4[k] = a
    net4 = NetworkData(freq_hz=freqs, s=s4, z0=np.full(4, 50.0, dtype=np.complex128))

    # 1) 4-port cyclic permutation roundtrip invariance
    net4_perm = permute_network(net4, [3, 1, 4, 2])
    net4_back = permute_network(net4_perm, [2, 4, 1, 3])
    c4 = (
        Contract("m4")
        .passive(4)
        .expect_s_db("s11", 1, 1, ("2 GHz", "4 GHz"), "<=", "-5 dB")
        .build()
    )
    r4a = ContractRunner().run_in_memory(c4, nominal=net4)
    r4b = ContractRunner().run_in_memory(c4, nominal=net4_back)
    assert r4a.exit_code == r4b.exit_code
    assert r4a.worst_spec_margin == pytest.approx(r4b.worst_spec_margin, abs=1e-12)

    # 2) Z0 renormalization roundtrip 50 -> 75 -> 100 -> 50 Ohm
    n_rt = renormalize_network(
        renormalize_network(renormalize_network(net4, z_ref=75.0), z_ref=100.0), z_ref=50.0
    )
    assert float(np.max(np.abs(n_rt.s - net4.s))) < 1e-13

    # 3) Spec-order permutation invariance
    c_ord1 = (
        Contract("ord1")
        .passive(4)
        .expect_s_db("a", 1, 1, ("2 GHz", "4 GHz"), "<=", "-5 dB")
        .expect_s_db("b", 2, 2, ("2 GHz", "4 GHz"), "<=", "-5 dB")
        .build()
    )
    c_ord2 = (
        Contract("ord2")
        .passive(4)
        .expect_s_db("b", 2, 2, ("2 GHz", "4 GHz"), "<=", "-5 dB")
        .expect_s_db("a", 1, 1, ("2 GHz", "4 GHz"), "<=", "-5 dB")
        .build()
    )
    ro1 = ContractRunner().run_in_memory(c_ord1, nominal=net4)
    ro2 = ContractRunner().run_in_memory(c_ord2, nominal=net4)
    assert ro1.exit_code == ro2.exit_code
    assert ro1.worst_spec_margin == pytest.approx(ro2.worst_spec_margin, abs=1e-12)

    # 4) Unmeasured placeholder perturbation invariance (incl. 99.0 and NaN) on 50 & 75 Ohm
    s2 = np.zeros((21, 2, 2), dtype=np.complex128)
    s2[:, 0, 0] = s2[:, 1, 1] = 0.05
    s2[:, 1, 0] = 0.90
    pmask = np.array([[True, False], [True, True]], dtype=bool)
    c2 = (
        Contract("um")
        .passive(2)
        .expect_s_db("s11", 1, 1, ("2 GHz", "4 GHz"), "<=", "-15 dB")
        .build()
    )
    for z0_ohm in (50.0, 75.0):
        baseline_sig = None
        for pv in (0.0, 1e-9, 99.0, float("nan")):
            st = s2.copy()
            st[:, 0, 1] = pv
            rr = ContractRunner().run_in_memory(
                c2,
                nominal=NetworkData(freq_hz=freqs, s=st, z0=np.full(2, z0_ohm)),
                measured_mask=pmask,
            )
            sig = (
                rr.overall_status,
                rr.exit_code,
                rr.worst_spec_margin,
                rr.metadata["credibility_states"]["signoff_eligible"],
            )
            assert rr.overall_status == CheckStatus.OUT_OF_SCOPE
            assert rr.exit_code == 1
            assert rr.metadata["credibility_states"]["signoff_eligible"] is False
            if baseline_sig is None:
                baseline_sig = sig
            else:
                assert sig == baseline_sig

    # 5) Feasibility strictness monotonicity (strict=True is never more permissive than False)
    f_loose = compute_feasibility_map(f_ghz=3.5, bw_frac=0.08, er=3.5, loss_budget_db=2.0)
    f_strict = compute_feasibility_map(
        f_ghz=3.5, bw_frac=0.08, er=3.5, loss_budget_db=2.0, strict=True
    )
    if not f_loose["feasible"]:
        assert not f_strict["feasible"]


def test_w9_filter_and_ipc356_adversarial_injection(tmp_path: Path) -> None:
    rng = np.random.default_rng(_SEED)
    f0 = 2.4e9
    bw = 0.12e9
    freqs = np.linspace(f0 - 4.0 * bw, f0 + 4.0 * bw, 161)

    # 20 seeded random distorted passive/ripple/active/non-reciprocal S2Ps -> 0 false PASS
    for i in range(20):
        s = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
        kind = i % 4
        if kind == 0:
            r = rng.uniform(0.05, 0.35, freqs.size)
            s[:, 0, 0] = r * np.exp(1j * rng.uniform(-math.pi, math.pi, freqs.size))
            s[:, 1, 1] = r * np.exp(1j * rng.uniform(-math.pi, math.pi, freqs.size))
            s[:, 1, 0] = s[:, 0, 1] = rng.uniform(0.3, 0.65, freqs.size) * np.exp(
                1j * rng.uniform(-math.pi, math.pi, freqs.size)
            )
        elif kind == 1:
            ph = 2.0 * math.pi * freqs * rng.uniform(0.2e-9, 1.5e-9) + rng.uniform(
                0.5, 2.0
            ) * np.sin(2.0 * math.pi * freqs / (bw * 0.7))
            m = 0.85 * (0.65 + 0.3 * np.cos(2.0 * math.pi * (freqs - f0) / (bw * 1.3)))
            s[:, 1, 0] = s[:, 0, 1] = m * np.exp(-1j * ph)
            s[:, 0, 0] = s[:, 1, 1] = np.sqrt(np.maximum(0.0, 0.95 - m * m)) * np.exp(
                1j * ph * 0.5
            )
        elif kind == 2:
            s[:, 1, 0] = s[:, 0, 1] = 1.05 + 0.2 * float(rng.random())
        else:
            s[:, 1, 0] = 0.85 * np.exp(-1j * 2.0 * math.pi * freqs * 0.1e-9)
            s[:, 0, 1] = 0.55 * np.exp(-1j * 2.0 * math.pi * freqs * 0.1e-9)
            s[:, 0, 0] = s[:, 1, 1] = 0.1
        res = audit_filter_network(
            NetworkData(freq_hz=freqs, s=s, z0=np.array([50.0, 50.0])),
            f0_hz=f0,
            bw_hz=bw,
        )
        assert res.status != CheckStatus.PASS, f"False PASS on seeded distorted S2P #{i} (k={kind})"

    # Malformed IPC-D-356A inputs fail loudly (ValueError or LVS FAIL, never silent PASS)
    for _nm, line in (
        ("truncated", "317SIG\n"),
        ("blank_net", "317                  P1    -1   PA01X+000000Y+000000\n"),
        ("garbage", "317\x00\xff\xfe\n"),
    ):
        with pytest.raises(ValueError):
            parse_ipc356_d356("C test\nP  UNITS CUST 0\n" + line + "999\n")

    for nm, line in (
        ("nan_coords", "317SIG               P1    -1   PA01X+NaN000Y+000000\n"),
        ("short_coord", "317SIG               P1    -1   PA01X+00\n"),
        (
            "extra_gnd",
            "317SIG               P1    -1   PA01X+000000Y+000000\n"
            "317GND               V1    -1   PA01X+001000Y+000000\n",
        ),
    ):
        p = tmp_path / f"{nm}.d356"
        p.write_text("C test\nP  UNITS CUST 0\n" + line + "999\n", encoding="utf-8")
        man = CamSignoffManifest.model_validate(
            {"design_name": nm, "lvs": {"expected_nets": {"SIG": ["P1.1"]}}}
        )
        rep = evaluate_cam_signoff(man, ipc356_path=p)
        lvs = next(r for r in rep["results"] if r["rule_id"] == "checks.cam.ipc356_lvs")
        assert lvs["status"] == "FAIL", f"{nm} must not silently PASS"
