"""Counterexample-first regression tests for audit-ckb-deep Stage 2 findings (#225)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from rfauto_contract.benchmark.scoring import compute_rlvr_reward, score_runs
from rfauto_contract.bounds.stability_circles import compute_ndf_loop_stability
from rfauto_contract.checks.aaa import sketched_matrix_aaa
from rfauto_contract.checks.filter_forensics import audit_filter_network
from rfauto_contract.checks.fixture_forensics import check_trl_kit, check_vna_12term_error_box
from rfauto_contract.checks.forensics import check_intergrid_passivity
from rfauto_contract.checks.si_pi_channel import SiPiChannelSpec, evaluate_si_pi_channel
from rfauto_contract.checks.undersampling import check_undersampling
from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import (
    CheckResult,
    ContractReport,
    ContractSpec,
    DeviceCapabilities,
    NetworkData,
    SpecRuleConfig,
)
from rfauto_contract.core.renorm import renormalize_network
from rfauto_contract.engine.runner import ContractRunner
from rfauto_contract.integrations.cli import app
from rfauto_contract.io.touchstone import write_touchstone
from rfauto_contract.services.diagnosis import diagnose_network
from rfauto_contract.services.feasibility import compute_feasibility_map

CLI = CliRunner()


def test_p0_1_scoring_allows_intentional_1p_and_active_abstentions() -> None:
    freqs = np.linspace(2.0e9, 4.0e9, 21)
    # 1-port passive matched load
    s1 = np.full((21, 1, 1), 0.1 + 0.0j, dtype=np.complex128)
    spec_1p = ContractSpec(
        name="p0_1_1p",
        device=DeviceCapabilities(passive=True, reciprocal=True, num_ports=1),
        specs=[
            SpecRuleConfig(
                id="rl", metric="s_db", port_out=1, port_in=1,
                band=(2.0e9, 4.0e9), op="<=", limit=-15.0,
            )
        ],
    )
    rep_1p = ContractRunner().run_in_memory(
        spec_1p, nominal=NetworkData(freq_hz=freqs, s=s1, z0=np.array([50.0]))
    )
    assert rep_1p.overall_status == CheckStatus.PASS
    assert rep_1p.metadata["credibility_states"]["physics_verified"] is True
    rew_1p = compute_rlvr_reward(rep_1p)
    assert rew_1p.phys_gate == 1.0
    assert rew_1p.total_reward > 0.5
    board_1p = score_runs([{"model": "m", "task_id": "1p", "report": rep_1p}])
    assert board_1p["leaderboard"][0]["pass_at_k"]["1"] == 1.0
    assert board_1p["leaderboard"][0]["forensics_clean_rate"] == 1.0

    # 2-port active non-reciprocal LNA
    s2 = np.zeros((21, 2, 2), dtype=np.complex128)
    s2[:, 0, 0] = 0.05
    s2[:, 1, 1] = 0.05
    s2[:, 1, 0] = 3.0 * np.exp(-1j * 2.0 * math.pi * freqs * 50e-12)
    s2[:, 0, 1] = 0.02
    spec_lna = ContractSpec(
        name="p0_1_lna",
        device=DeviceCapabilities(passive=False, reciprocal=False, num_ports=2),
        specs=[
            SpecRuleConfig(
                id="gain", metric="s_db", port_out=2, port_in=1,
                band=(2.0e9, 4.0e9), op=">=", limit=8.0,
            )
        ],
    )
    rep_lna = ContractRunner().run_in_memory(
        spec_lna, nominal=NetworkData(freq_hz=freqs, s=s2, z0=np.array([50.0, 50.0]))
    )
    assert rep_lna.overall_status == CheckStatus.PASS
    rew_lna = compute_rlvr_reward(rep_lna)
    assert rew_lna.phys_gate == 1.0
    assert rew_lna.total_reward > 0.5
    board_lna = score_runs([{"model": "m", "task_id": "lna", "report": rep_lna}])
    assert board_lna["leaderboard"][0]["pass_at_k"]["1"] == 1.0


def test_p0_2_scoring_blocks_marginless_spec_fail_and_bound_error() -> None:
    rep_spec_fail = ContractReport(
        contract_name="marginless_fail",
        overall_status=CheckStatus.FAIL,
        exit_code=1,
        forensics_clean=True,
        results=[
            CheckResult(
                rule_id="checks.forensics.passivity",
                category="forensics",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.PASS,
            ),
            CheckResult(
                rule_id="p1_rl",
                category="spec",
                tier=VerdictTier.SPEC_ASSERTION,
                status=CheckStatus.PASS,
                margin=16.02,
            ),
            CheckResult(
                rule_id="p2_vswr",
                category="spec",
                tier=VerdictTier.SPEC_ASSERTION,
                status=CheckStatus.FAIL,
                margin=None,
            ),
        ],
        metadata={"credibility_states": {"physics_verified": True, "execution_success": True}},
    )
    rew_sf = compute_rlvr_reward(rep_spec_fail)
    assert rew_sf.total_reward < 0.40  # No all-specs-pass bonus unlocked

    rep_bound_err = ContractReport(
        contract_name="bound_err",
        overall_status=CheckStatus.FAIL,
        exit_code=1,
        forensics_clean=True,
        results=[
            CheckResult(
                rule_id="bounds.unknown",
                category="bound",
                tier=VerdictTier.CONDITIONAL_BOUND,
                status=CheckStatus.ERROR,
            ),
            CheckResult(
                rule_id="p1_rl",
                category="spec",
                tier=VerdictTier.SPEC_ASSERTION,
                status=CheckStatus.PASS,
                margin=5.0,
            ),
        ],
        metadata={"credibility_states": {"physics_verified": True, "execution_success": False}},
    )
    rew_be = compute_rlvr_reward(rep_bound_err)
    assert rew_be.bounds_valid == 0.0
    assert rew_be.phys_gate == 0.0
    assert rew_be.total_reward <= 0.0


def test_p0_3_runner_partial_and_invalid_mask_fail_closed() -> None:
    freqs = np.linspace(1.0e9, 2.0e9, 21)
    s = np.zeros((21, 2, 2), dtype=np.complex128)
    s[:, 0, 0] = 0.05
    s[:, 1, 0] = 0.8
    s[:, 0, 1] = 0.0  # unmeasured
    net = NetworkData(freq_hz=freqs, s=s, z0=np.array([50.0, 50.0]))
    spec_s11_only = ContractSpec(
        name="p0_3_partial",
        device=DeviceCapabilities(passive=True, reciprocal=True, num_ports=2),
        specs=[
            SpecRuleConfig(
                id="s11", metric="s_db", port_out=1, port_in=1,
                band=(1.0e9, 2.0e9), op="<=", limit=-15.0,
            )
        ],
    )
    mask_partial = np.array([[True, False], [True, True]], dtype=bool)
    rep_part = ContractRunner().run_in_memory(
        spec_s11_only, nominal=net, measured_mask=mask_partial
    )
    assert rep_part.overall_status == CheckStatus.OUT_OF_SCOPE
    assert rep_part.exit_code == 1
    assert rep_part.metadata["credibility_states"]["evidence_complete"] is False

    spec_no_specs = ContractSpec(
        name="p0_3_bad_mask",
        device=DeviceCapabilities(passive=True, reciprocal=True, num_ports=2),
    )
    bad_mask = np.ones((3, 3), dtype=bool)
    rep_bad = ContractRunner().run_in_memory(spec_no_specs, nominal=net, measured_mask=bad_mask)
    assert rep_bad.overall_status == CheckStatus.OUT_OF_SCOPE
    assert rep_bad.exit_code == 1
    assert rep_bad.metadata["credibility_states"]["evidence_complete"] is False


def test_p0_4_undersampling_clean_8p_delay_line_passes() -> None:
    freqs = np.linspace(1.0e9, 20.0e9, 401)
    tau = 1.5e-9
    ph = np.exp(-1j * 2.0 * math.pi * freqs * tau)
    s = np.zeros((freqs.size, 8, 8), dtype=np.complex128)
    for k in range(0, 8, 2):
        s[:, k, k + 1] = 0.9 * ph
        s[:, k + 1, k] = 0.9 * ph
        s[:, k, k] = 0.05
        s[:, k + 1, k + 1] = 0.05
    res = check_undersampling(NetworkData(freq_hz=freqs, s=s, z0=np.full(8, 50.0)))
    assert res.status == CheckStatus.PASS, f"Unexpected {res.status}: {res.message}"


def test_p0_5_sketched_aaa_detects_4p_symmetric_resonance() -> None:
    # Construct a 4P symmetric reciprocal spike inside the SplitMix64 null space.
    freqs = np.linspace(1.0e9, 5.0e9, 101)
    f_norm = (freqs - freqs[0]) / (freqs[-1] - freqs[0])
    # Compute orthogonal complement of the deterministic 8-col SplitMix64 sketch on symmetric 4x4.
    n_ch, n_sk = 16, 8
    c_idx = np.arange(n_ch, dtype=np.uint64)[:, np.newaxis]
    k_idx = np.arange(n_sk, dtype=np.uint64)[np.newaxis, :]
    h = (c_idx * np.uint64(0x9E3779B97F4A7C15)) ^ (
        (k_idx + np.uint64(1)) * np.uint64(0xBF58476D1CE4E5B9)
    )
    h = (h ^ (h >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    h = (h ^ (h >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    h = h ^ (h >> np.uint64(31))
    raw = np.where((h & np.uint64(1)) == 0, 1.0, -1.0).astype(np.float64)
    q_sk, _ = np.linalg.qr(raw, mode="reduced")

    # Basis of 10 symmetric 4x4 matrices
    sym_basis = []
    for i in range(4):
        for j in range(i, 4):
            m = np.zeros((4, 4), dtype=np.float64)
            m[i, j] = 1.0
            m[j, i] = 1.0
            sym_basis.append(m.ravel())
    b_mat = np.stack(sym_basis, axis=1)  # (16, 10)
    _, _, vh = np.linalg.svd(q_sk.T @ b_mat, full_matrices=True)
    null_vec = b_mat @ vh[-1, :]
    null_vec = null_vec / np.max(np.abs(null_vec))
    m_sym = null_vec.reshape(4, 4)

    lorentz = 0.5 / (1.0 + 1j * (f_norm - 0.505) / 0.008)
    s = lorentz[:, None, None] * m_sym[None, :, :]
    zj, fj_sk, _, _ = sketched_matrix_aaa(1j * f_norm, s, tol=2e-3, max_order=12, n_sketches=8)
    assert zj.size >= 2
    assert float(np.max(np.abs(fj_sk))) > 1e-3


def test_p0_6_intergrid_low_energy_edge_20p_and_diagnosis_gate() -> None:
    # (a) 4P: 8 constant 0.45 channels + low-energy S14/S41 inter-grid gain spike
    f_mhz = np.arange(1000.0, 2001.0, 10.0, dtype=np.float64)
    s4 = np.zeros((f_mhz.size, 4, 4), dtype=np.complex128)
    for idx in range(4):
        s4[:, idx, idx] = 0.45
        s4[:, idx, (idx + 1) % 4] = 0.45
    spike = (
        0.9j / (1.0 + 1j * (f_mhz - 1505.0)) - 0.9j / (1.0 + 1j * (f_mhz + 1505.0))
    )
    s4[:, 0, 3] = spike
    s4[:, 3, 0] = spike
    r4 = check_intergrid_passivity(
        NetworkData(freq_hz=f_mhz * 1e6, s=s4, z0=np.full(4, 50.0))
    )
    assert r4.status in (CheckStatus.FAIL, CheckStatus.OUT_OF_SCOPE)

    # (b) 1P: first-interval peak at w=0.0025 (inside [pt0, pt1])
    f1 = np.linspace(1.0e9, 2.0e9, 201)
    f1_mhz = f1 / 1e6
    s11 = 0.8 + 0.55j / (1.0 + 1j * (f1_mhz - 1002.5) / 1.0) - 0.55j / (
        1.0 + 1j * (f1_mhz + 1002.5) / 1.0
    )
    r1 = check_intergrid_passivity(
        NetworkData(freq_hz=f1, s=s11[:, None, None], z0=np.array([50.0]))
    )
    assert r1.status == CheckStatus.FAIL, f"Expected FAIL on edge spike, got {r1}"

    # (c) 20P: ports 19-20 coupled 2x2 spike checked in BOTH check_intergrid & diagnose_network
    s20 = np.zeros((f_mhz.size, 20, 20), dtype=np.complex128)
    for idx in range(18):
        s20[:, idx, idx] = 0.85
    c_spike = 0.70j / (1.0 + 1j * (f_mhz - 1505.0)) - 0.70j / (1.0 + 1j * (f_mhz + 1505.0))
    s20[:, 18, 19] = 0.6 + c_spike
    s20[:, 19, 18] = 0.6 + c_spike
    net20 = NetworkData(freq_hz=f_mhz * 1e6, s=s20, z0=np.full(20, 50.0))
    r20 = check_intergrid_passivity(net20)
    assert r20.status in (CheckStatus.FAIL, CheckStatus.OUT_OF_SCOPE), r20
    rep20 = diagnose_network(net20, origin="em_simulation")
    assert any(r.rule_id == "checks.forensics.intergrid_passivity" for r in rep20.results)


def test_p1_7_cli_strict_escalates_on_well_sampled_warn_and_oos(tmp_path: Path) -> None:
    freqs = np.linspace(1.0e9, 5.0e9, 41)
    s = np.zeros((41, 2, 2), dtype=np.complex128)
    s[:, 0, 0] = 0.05
    s[:, 1, 1] = 0.05
    s[:, 1, 0] = 0.9 * np.exp(-1j * 2.0 * math.pi * freqs * 50e-12)
    s[:, 0, 1] = 0.9 * np.exp(-1j * 2.0 * math.pi * freqs * 50e-12)
    p = write_touchstone(
        NetworkData(freq_hz=freqs, s=s, z0=np.array([50.0, 50.0])),
        tmp_path / "good.s2p",
    )
    # PDN with no target voltage -> OUT_OF_SCOPE
    r_pdn = CLI.invoke(app, ["pdn", str(p), "--strict", "--json"])
    assert r_pdn.exit_code == 1
    assert json.loads(r_pdn.stdout)["exit_code"] == 1
    assert json.loads(r_pdn.stdout)["status"] == "OUT_OF_SCOPE"


def test_p1_8_nan_inf_cli_guards_emit_rc3_json(tmp_path: Path) -> None:
    freqs = np.linspace(1.0e9, 5.0e9, 21)
    s = np.zeros((21, 2, 2), dtype=np.complex128)
    s[:, 1, 0] = 0.9
    s[:, 0, 1] = 0.9
    p = write_touchstone(
        NetworkData(freq_hz=freqs, s=s, z0=np.array([50.0, 50.0])),
        tmp_path / "dut.s2p",
    )
    err_json = tmp_path / "vna.json"
    err_json.write_text(
        json.dumps({"e00": [0.01] * 21, "e11": [0.01] * 21, "e22": [0.01] * 21}),
        encoding="utf-8",
    )
    ndf_json = tmp_path / "ndf.json"
    ndf_json.write_text(
        json.dumps({"freqs_hz": [1.0, 2.0, 3.0], "ndf": [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]}),
        encoding="utf-8",
    )
    bad_cmds = [
        ["vna-12term", str(err_json), "--max-directivity-db", "nan", "--json"],
        ["filter-audit", str(p), "--rl-gate-db", "nan", "--json"],
        ["trl-kit", str(p), str(p), str(p), "--singularity-margin-deg", "nan", "--json"],
        ["si-pi", str(p), "--min-eye-height-mv", "inf", "--json"],
        ["si-pi", str(p), "--min-com-db", "nan", "--json"],
        ["ndf-stability", str(ndf_json), "--min-ndf-dist", "nan", "--json"],
        ["pdn", str(p), "--vdd-v", "inf", "--delta-i-max-a", "inf", "--json"],
    ]
    for argv in bad_cmds:
        res = CLI.invoke(app, argv)
        assert res.exit_code == 3, f"{argv}: rc={res.exit_code} out={res.output}"
        doc = json.loads(res.stdout)
        assert doc["ok"] is False and doc["exit_code"] == 3, argv

    with pytest.raises(ValueError):
        check_vna_12term_error_box(
            {"e00": [0.01], "e11": [0.01], "e22": [0.01]},
            max_directivity_db=float("nan"),
        )
    with pytest.raises(ValueError):
        check_trl_kit(
            NetworkData(freq_hz=freqs, s=s, z0=np.array([50.0, 50.0])),
            NetworkData(freq_hz=freqs, s=s, z0=np.array([50.0, 50.0])),
            NetworkData(freq_hz=freqs, s=s, z0=np.array([50.0, 50.0])),
            singularity_margin_deg=float("nan"),
        )
    with pytest.raises(ValueError):
        audit_filter_network(
            NetworkData(freq_hz=freqs, s=s, z0=np.array([50.0, 50.0])),
            passband_rl_gate_db=float("nan"),
        )
    with pytest.raises(ValueError):
        compute_ndf_loop_stability([1.0, 2.0, 3.0], ndf=[1.0, 1.0, 1.0], min_ndf_dist=float("nan"))


def test_p1_9_p2_11_feasibility_keys_multilist_list_cli_and_relaxation_signs(
    tmp_path: Path,
) -> None:
    # order-only invalid
    for bad_ord in (-1, 0, True, 2.5):
        r = compute_feasibility_map(f_ghz=3.5, bw_frac=0.06, spec_targets={"order": bad_ord})
        assert r["feasible"] is False, bad_ord

    # target bw_frac overrides query bw_frac for Cohn floor
    r_bw = compute_feasibility_map(
        f_ghz=3.5, bw_frac=0.12, er=3.55, spec_targets={"bw_frac": 0.01, "il_db": 1.0}
    )
    assert r_bw["feasible"] is False
    assert any(x["reason_code"] == "IL_BELOW_COHN_FLOOR" for x in r_bw["reasons"])

    # Sibling top-level constraint alongside list key is NOT dropped by break
    r_sib = compute_feasibility_map(
        f_ghz=3.5, bw_frac=0.06, spec_targets={"prior_points": [], "s11_max_db": -240.0}
    )
    assert r_sib["feasible"] is False

    # Negative f_ghz in spec_targets rejected
    r_fg = compute_feasibility_map(f_ghz=3.5, bw_frac=0.06, spec_targets={"f_ghz": -5.0})
    assert r_fg["feasible"] is False

    # CLI accepts JSON list directly
    list_file = tmp_path / "list.json"
    list_file.write_text(json.dumps([{"rl_db": 240.0}]), encoding="utf-8")
    cli_list = CLI.invoke(
        app,
        [
            "feasibility",
            "--f-ghz",
            "3.5",
            "--bw-frac",
            "0.06",
            "--prior-points",
            str(list_file),
        ],
    )
    assert cli_list.exit_code == 1
    assert json.loads(cli_list.stdout)["feasible"] is False

    # Relaxation sign accuracy for s21_min_db and s11_max_db
    r_s21 = compute_feasibility_map(
        f_ghz=3.5, bw_frac=0.06, er=3.55, spec_targets={"s21_min_db": -0.1}
    )
    assert r_s21["feasible"] is False
    s21_hint = r_s21["minimal_relaxations"][0]
    assert s21_hint["changes"]["s21_min_db"]["from"] < 0.0
    assert s21_hint["changes"]["s21_min_db"]["to"] < s21_hint["changes"]["s21_min_db"]["from"]

    r_s11 = compute_feasibility_map(
        f_ghz=3.5, bw_frac=0.06, spec_targets={"s11_max_db": 5.0}
    )
    assert r_s11["feasible"] is False
    s11_hint = r_s11["minimal_relaxations"][0]
    assert s11_hint["changes"]["s11_max_db"]["from"] == pytest.approx(5.0)
    assert s11_hint["changes"]["s11_max_db"]["to"] == pytest.approx(0.0)


def test_p1_10_sipi_2p_z0_invariance_and_out_after_guard(tmp_path: Path) -> None:
    freqs = np.linspace(0.0, 20.0e9, 201)
    s50 = np.zeros((201, 2, 2), dtype=np.complex128)
    s50[:, 0, 0] = 0.05
    s50[:, 1, 1] = 0.05
    h = 0.85 * np.exp(-freqs / 25.0e9) * np.exp(-1j * 2.0 * math.pi * freqs * 100e-12)
    s50[:, 1, 0] = h
    s50[:, 0, 1] = h
    n50 = NetworkData(freq_hz=freqs, s=s50, z0=np.array([50.0, 50.0]))
    n75 = renormalize_network(n50, z_ref=75.0)
    spec = SiPiChannelSpec(bit_rate_gbps=10.0)
    r50 = evaluate_si_pi_channel(n50, spec)
    r75 = evaluate_si_pi_channel(n75, spec)
    assert r50.details["eye_height_mv"] == pytest.approx(r75.details["eye_height_mv"], abs=1e-2)
    assert r50.details["com_db"] == pytest.approx(r75.details["com_db"], abs=1e-2)

    # Undersampled channel with --out writes abstained OUT_OF_SCOPE (not stale PASS)
    f_us = np.linspace(1.0e9, 10.0e9, 19)
    ph = np.exp(-1j * 2.0 * math.pi * f_us * 0.9e-9)
    s_us = np.zeros((19, 2, 2), dtype=np.complex128)
    s_us[:, 1, 0] = 0.9 * ph
    s_us[:, 0, 1] = 0.9 * ph
    p_us = write_touchstone(
        NetworkData(freq_hz=f_us, s=s_us, z0=np.array([50.0, 50.0])),
        tmp_path / "us_ch.s2p",
    )
    out_file = tmp_path / "sipi_out.json"
    res = CLI.invoke(app, ["si-pi", str(p_us), "--out", str(out_file), "--json"])
    stdout_doc = json.loads(res.stdout)
    file_doc = json.loads(out_file.read_text(encoding="utf-8"))
    assert stdout_doc["status"] == "OUT_OF_SCOPE"
    assert file_doc.get("status") == "OUT_OF_SCOPE"


def test_p2_12_diagnose_network_honors_z_ref_ohm_for_tdr() -> None:
    freqs = np.linspace(1.0e9, 10.0e9, 41)
    s50 = np.zeros((41, 2, 2), dtype=np.complex128)
    s50[:, 1, 0] = 0.95 * np.exp(-1j * 2.0 * math.pi * freqs * 100e-12)
    s50[:, 0, 1] = s50[:, 1, 0]
    n50 = NetworkData(freq_hz=freqs, s=s50, z0=np.array([50.0, 50.0]))
    n75 = renormalize_network(n50, z_ref=75.0)
    rep_50 = diagnose_network(n50, z_ref_ohm=50.0)
    rep_75_at_50 = diagnose_network(n75, z_ref_ohm=50.0)
    tdr_50 = next(r for r in rep_50.results if r.rule_id == "checks.tdr")
    tdr_75 = next(r for r in rep_75_at_50.results if r.rule_id == "checks.tdr")
    assert tdr_75.details["per_port_tdr"][0]["z_ref_ohm"] == pytest.approx(50.0)
    assert tdr_75.measured == pytest.approx(tdr_50.measured, abs=1e-4)


def test_w0_feasibility_wideband_target_resets_cohn_floor() -> None:
    # Query bw_frac=0.12 is inside Cohn narrowband scope (<=0.15),
    # but target bw_frac=0.40 is outside Cohn scope -> must NOT falsely apply Cohn floor.
    res_wb = compute_feasibility_map(
        f_ghz=3.5,
        bw_frac=0.12,
        er=3.55,
        spec_targets={"bw_frac": 0.40, "il_db": 0.3},
    )
    assert res_wb["feasible"] is True, res_wb["reasons"]
    assert not any(r["reason_code"] == "IL_BELOW_COHN_FLOOR" for r in res_wb["reasons"])

    # Passive IL >= 0 check must still catch negative IL even when bw_frac > 0.15.
    res_neg = compute_feasibility_map(
        f_ghz=3.5,
        bw_frac=0.12,
        er=3.55,
        spec_targets={"bw_frac": 0.40, "il_db": -0.1},
    )
    assert res_neg["feasible"] is False
    assert any(r["reason_code"] == "IL_NEGATIVE_NON_PASSIVE" for r in res_neg["reasons"])


def test_w0_intergrid_conjugate_pole_window_lumped_filter() -> None:
    # Passive 1-port lumped resonator with real conjugate poles at p = -0.25 +/- j*0.8 GHz
    # on [0, 10] GHz -> normalized p.imag = +/-0.08 (outside old [-0.05, 1.05] window).
    f = np.linspace(0.0, 10.0e9, 201)
    s_jw = 1j * f
    p_pos = -0.25e9 + 1j * 0.8e9
    p_neg = -0.25e9 - 1j * 0.8e9
    s11_pas = 0.25 + 0.15e9 * 1j / (s_jw - p_pos) - 0.15e9 * 1j / (s_jw - p_neg)
    res_pas = check_intergrid_passivity(
        NetworkData(freq_hz=f, s=s11_pas[:, None, None], z0=np.array([50.0]))
    )
    assert res_pas.status == CheckStatus.PASS, f"Expected PASS, got {res_pas}"

    # Passive-on-grid (0.8535), non-passive-between-grid (1.0770) lumped conjugate-pole
    # resonator: p = -0.012 +/- j*0.825 GHz (conjugate pole at -0.0825 in normalized coords).
    p_a = -0.012e9 + 1j * 0.825e9
    p_b = -0.012e9 - 1j * 0.825e9
    s11_bad = 0.52 + 0.010e9 * 1j / (s_jw - p_a) - 0.010e9 * 1j / (s_jw - p_b)
    net_bad = NetworkData(freq_hz=f, s=s11_bad[:, None, None], z0=np.array([50.0]))
    from rfauto_contract.checks.forensics import check_passivity

    assert check_passivity(net_bad).status == CheckStatus.PASS
    res_bad = check_intergrid_passivity(net_bad)
    assert res_bad.status == CheckStatus.FAIL, f"Expected FAIL, got {res_bad}"
    assert res_bad.measured is not None and res_bad.measured > 1.0
    assert res_bad.details["poles_used"] == 2
    assert res_bad.details["mimo_fit_rel_err"] < 1e-6

