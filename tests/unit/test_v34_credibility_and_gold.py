"""Unit, negative-control, and metamorphic tests for v3.4 credibility & Gold 1/2/3/4/6."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from rfauto_contract.bounds.bode_fano import BodeFanoCanonicalRule
from rfauto_contract.bounds.packs.system import MimoCapacitySvdRule
from rfauto_contract.bounds.power_feasibility import MultiportPowerFeasibilityRule
from rfauto_contract.bounds.stability_circles import (
    compute_load_mismatch_mobius_envelope,
    compute_ndf_loop_stability,
    max_load_vswr_for_s11_limit,
)
from rfauto_contract.checks.arbitration import arbitrate_solvers, compute_phase_closure_diff
from rfauto_contract.checks.corners import evaluate_yield_early_stop, plan_yield_budget
from rfauto_contract.checks.forensics import check_intergrid_passivity
from rfauto_contract.checks.pdn_signoff import PdnSignoffSpec, evaluate_pdn_signoff
from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import (
    ContractSpec,
    DeviceCapabilities,
    NetworkData,
    SpecRuleConfig,
)
from rfauto_contract.engine.runner import ContractRunner
from rfauto_contract.io.rfpack import export_contract_mask
from rfauto_contract.plugins.rfauto import RfAutoContractHook
from rfauto_contract.services.budget import (
    compute_load_mismatch_mobius_envelope as budget_mobius,
)
from rfauto_contract.services.budget import (
    max_load_vswr_for_s11_limit as budget_max_vswr,
)


def test_c1_evidence_completeness_and_hook_gate() -> None:
    freqs = np.linspace(1.0e9, 2.0e9, 101)
    s_mat = np.zeros((101, 2, 2), dtype=np.complex128)
    s_mat[:, 1, 0] = 0.8
    s_mat[:, 0, 1] = 0.0  # unmeasured zero placeholder
    net = NetworkData(freq_hz=freqs, s=s_mat, z0=np.array([50.0, 50.0]))
    mask_partial = np.array([[True, False], [True, False]], dtype=bool)
    spec = ContractSpec(
        name="c1_gate",
        device=DeviceCapabilities(passive=True, reciprocal=True, num_ports=2),
        specs=[
            SpecRuleConfig(
                id="s12_iso",
                metric="s_db",
                port_out=1,
                port_in=2,
                band=(1.0e9, 2.0e9),
                op="<=",
                limit=-30.0,
            )
        ],
    )
    runner = ContractRunner()

    # Unmeasured S12 -> OUT_OF_SCOPE, signoff_eligible=False, placeholder value invariant
    rep_a = runner.run_in_memory(spec, nominal=net, measured_mask=mask_partial)
    s_perturbed = s_mat.copy()
    s_perturbed[:, 0, 1] = 999.0 + 123.0j  # unmeasured placeholder perturbation
    net_p = NetworkData(freq_hz=freqs, s=s_perturbed, z0=np.array([50.0, 50.0]))
    rep_b = runner.run_in_memory(spec, nominal=net_p, measured_mask=mask_partial)
    for rep in (rep_a, rep_b):
        cred = rep.metadata["credibility_states"]
        assert rep.overall_status == CheckStatus.OUT_OF_SCOPE
        assert cred["evidence_complete"] is False
        assert cred["eligible_for_ranking"] is False
        assert cred["signoff_eligible"] is False

    # Missing nominal with bounds_only=False -> never PASS / signoff_eligible
    rep_none = runner.run_in_memory(spec, nominal=None, bounds_only=False)
    assert rep_none.overall_status == CheckStatus.OUT_OF_SCOPE
    assert rep_none.metadata["credibility_states"]["evidence_complete"] is False
    assert rep_none.metadata["credibility_states"]["signoff_eligible"] is False

    # Pre-flight bounds_only=True stays clean, signoff_eligible=False
    rep_pre = runner.run_in_memory(spec, nominal=None, bounds_only=True)
    assert rep_pre.exit_code == 0
    assert rep_pre.metadata["credibility_states"]["signoff_eligible"] is False

    # Narrow 1% band coverage -> OUT_OF_SCOPE
    f_nar = np.linspace(1.00e9, 1.01e9, 11)
    s_nar = np.full((11, 2, 2), 10.0 ** (-40.0 / 20.0), dtype=np.complex128)
    rep_nar = runner.run_in_memory(
        spec, nominal=NetworkData(freq_hz=f_nar, s=s_nar, z0=np.array([50.0, 50.0]))
    )
    assert rep_nar.overall_status == CheckStatus.OUT_OF_SCOPE
    assert rep_nar.metadata["credibility_states"]["evidence_complete"] is False

    # Hook post_solve must NOT report passed=True when evidence_complete=False
    yaml_txt = (
        "schema_version: '0.1'\n"
        "name: c1_hook\n"
        "device:\n  passive: true\n  reciprocal: true\n  num_ports: 2\n"
        "specs:\n"
        "  - id: s12_iso\n    metric: s_db\n    port_out: 1\n    port_in: 2\n"
        "    band: ['1 GHz', '2 GHz']\n    op: '<='\n    limit: '-30 dB'\n"
    )
    hook_res = RfAutoContractHook().on_event(
        "post_solve",
        {
            "contract_yaml": yaml_txt,
            "network": NetworkData(freq_hz=f_nar, s=s_nar, z0=np.array([50.0, 50.0])),
        },
    )
    assert hook_res["passed"] is False
    assert hook_res["credibility_states"]["evidence_complete"] is False


def test_c2_intergrid_passivity_spike_and_passive_negative_control() -> None:
    f_mhz = np.arange(1000.0, 2001.0, 10.0, dtype=np.float64)
    s11 = 0.8 + 0.55j / (1.0 + 1j * (f_mhz - 1505.0)) - 0.55j / (1.0 + 1j * (f_mhz + 1505.0))
    net_bad = NetworkData(freq_hz=f_mhz * 1e6, s=s11[:, None, None], z0=np.array([50.0]))
    res_bad = check_intergrid_passivity(net_bad)
    assert res_bad.status == CheckStatus.FAIL
    assert res_bad.measured is not None and res_bad.measured > 1.11

    # Negative control: strictly passive 1-port damped resonator inside [1, 2] GHz must PASS
    s_pas = (
        0.7
        - 0.35 / (1.0 + 1j * (f_mhz - 1500.0) / 35.0)
        - 0.35 / (1.0 + 1j * (f_mhz + 1500.0) / 35.0)
    )
    net_pas = NetworkData(freq_hz=f_mhz * 1e6, s=s_pas[:, None, None], z0=np.array([50.0]))
    res_pas = check_intergrid_passivity(net_pas)
    assert res_pas.status == CheckStatus.PASS


def test_c3_pdn_singular_pole_json_safe() -> None:
    freqs = np.array([50e6, 100e6, 150e6, 200e6], dtype=np.float64)
    s_mat = np.zeros((4, 2, 2), dtype=np.complex128)
    s_mat[:] = np.array([[0.0, 0.99], [0.99, 0.0]], dtype=np.complex128)
    s_mat[1] = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)  # singular I - S
    net = NetworkData(freq_hz=freqs, s=s_mat, z0=np.array([50.0, 50.0]))
    res = evaluate_pdn_signoff(
        net,
        PdnSignoffSpec(
            mode="z11",
            target_profile=[{"f_min_hz": 1e6, "f_max_hz": 1e9, "z_target_ohm": 0.03}],
        ),
    )
    assert res.status == CheckStatus.FAIL
    assert res.worst_freq_hz == pytest.approx(100e6)
    assert res.details["singular_pole_detected"] is True
    json.dumps(res.details, allow_nan=False)

    # 1-port open-circuit S11=1 pole
    s_1p = np.array([[[0.1]], [[1.0]], [[0.2]], [[0.2]]], dtype=np.complex128)
    res_1p = evaluate_pdn_signoff(
        NetworkData(freq_hz=freqs, s=s_1p, z0=np.array([50.0])),
        PdnSignoffSpec(
            mode="z11",
            target_profile=[{"f_min_hz": 1e6, "f_max_hz": 1e9, "z_target_ohm": 1.0}],
        ),
    )
    assert res_1p.status == CheckStatus.FAIL
    assert res_1p.details["singular_pole_detected"] is True
    json.dumps(res_1p.details, allow_nan=False)


def test_c4_ndf_open_contour_abstains_from_hard_violation() -> None:
    freqs = np.linspace(0.0, 10.0e6, 201)
    s_mhz = 1j * (freqs / 1.0e6)
    ndf_vals = ((s_mhz + 100.0) / (s_mhz + 1.0)) ** 2
    res = compute_ndf_loop_stability(freqs, ndf=ndf_vals)
    assert res["open_contour"] is True
    assert res["winding_abstained"] is True
    assert res["status"] == "WARN"
    assert res["exit_code"] == 0
    assert res["rhp_poles_estimated"] == 0

    res_strict = compute_ndf_loop_stability(freqs, ndf=ndf_vals, strict_asymptote=True)
    assert res_strict["status"] == "FAIL"
    assert res_strict["exit_code"] == 1


def test_c5_gum_unified_z0_invariance() -> None:
    freqs = np.linspace(1e9, 2e9, 11)
    s_50 = np.full((11, 1, 1), (55.0 - 50.0) / (55.0 + 50.0), dtype=np.complex128)
    s_75 = np.full((11, 1, 1), (55.0 - 75.0) / (55.0 + 75.0), dtype=np.complex128)
    spec = ContractSpec(
        name="c5_gum_z0",
        device=DeviceCapabilities(passive=True, reciprocal=True, num_ports=1),
        specs=[
            SpecRuleConfig(
                id="s11_r55",
                metric="s_db",
                port_out=1,
                port_in=1,
                band=(1e9, 2e9),
                op="<=",
                limit=-20.0,
            )
        ],
        uncertainty={"u_mag": 0.005, "confidence_level": 0.95},
    )
    runner = ContractRunner()
    r50 = runner.run_in_memory(
        spec, nominal=NetworkData(freq_hz=freqs, s=s_50, z0=np.array([50.0]))
    )
    r75 = runner.run_in_memory(
        spec, nominal=NetworkData(freq_hz=freqs, s=s_75, z0=np.array([75.0]))
    )
    assert r50.overall_status == CheckStatus.PASS and r50.exit_code == 0
    assert r75.overall_status == CheckStatus.PASS and r75.exit_code == 0
    g50 = next(r for r in r50.results if r.rule_id.startswith("checks.uncertainty."))
    g75 = next(r for r in r75.results if r.rule_id.startswith("checks.uncertainty."))
    assert g50.measured == pytest.approx(g75.measured or 0.0, abs=1e-6)
    assert g75.details["renorm_applied"] is True


def test_c6_b2_multiband_underflow_and_b25_rank_guard() -> None:
    # Feasible multi-band
    spec_ok = ContractSpec(
        name="c6_b2_ok",
        device=DeviceCapabilities(passive=True, reciprocal=True, num_ports=1),
        specs=[
            SpecRuleConfig(
                id="b1",
                metric="s_db",
                port_out=1,
                port_in=1,
                band=(1e9, 1.05e9),
                op="<=",
                limit=-25.0,
            ),
            SpecRuleConfig(
                id="b2",
                metric="s_db",
                port_out=1,
                port_in=1,
                band=(2e9, 2.5e9),
                op="<=",
                limit=-3.0,
            ),
        ],
    )
    res_ok = BodeFanoCanonicalRule().evaluate(
        spec_ok,
        {
            "matching_network_lossless": True,
            "load_type": "parallel_rc",
            "r": 50.0,
            "c": 10e-12,
            "f_low": "2 GHz",
            "f_high": "2.5 GHz",
        },
        Path("."),
    )
    assert res_ok.status == CheckStatus.PASS

    # Infeasible multi-band
    spec_bad = ContractSpec(
        name="c6_b2_bad",
        device=DeviceCapabilities(passive=True, reciprocal=True, num_ports=1),
        specs=[
            SpecRuleConfig(
                id="b1",
                metric="s_db",
                port_out=1,
                port_in=1,
                band=(1e9, 1.5e9),
                op="<=",
                limit=-25.0,
            ),
            SpecRuleConfig(
                id="b2",
                metric="s_db",
                port_out=1,
                port_in=1,
                band=(2e9, 2.5e9),
                op="<=",
                limit=-25.0,
            ),
        ],
    )
    res_bad = BodeFanoCanonicalRule().evaluate(
        spec_bad,
        {
            "matching_network_lossless": True,
            "load_type": "parallel_rc",
            "r": 50.0,
            "c": 10e-12,
            "f_low": "2 GHz",
            "f_high": "2.5 GHz",
        },
        Path("."),
    )
    assert res_bad.status == CheckStatus.FAIL

    # Extreme narrowband underflow guard (no math domain error)
    res_uf = BodeFanoCanonicalRule().evaluate(
        spec_ok,
        {
            "matching_network_lossless": True,
            "load_type": "parallel_rc",
            "r": 50.0,
            "c": 1e-12,
            "f_low": "1 GHz",
            "f_high": "1.0001 GHz",
            "target_s11_db": -10.0,
        },
        Path("."),
    )
    assert res_uf.status == CheckStatus.PASS and math.isfinite(float(res_uf.limit or 0.0))

    # B25 MIMO rejects len(sv) > min(n_tx, n_rx)
    res_b25_bad = MimoCapacitySvdRule().evaluate(
        spec_ok,
        {
            "bandwidth": "10 MHz",
            "snr_db": 10.0,
            "n_tx": 1,
            "n_rx": 1,
            "target_rate_bps": 50e6,
            "singular_values": [1.0, 1.0],
        },
        Path("."),
    )
    assert res_b25_bad.status == CheckStatus.OUT_OF_SCOPE

    res_b25_ok = MimoCapacitySvdRule().evaluate(
        spec_ok,
        {
            "bandwidth": "10 MHz",
            "snr_db": 10.0,
            "n_tx": 2,
            "n_rx": 2,
            "target_rate_bps": 50e6,
            "singular_values": [1.0, 1.0],
        },
        Path("."),
    )
    assert res_b25_ok.status == CheckStatus.PASS


def test_x1_contract_mask_v11_export(tmp_path: Path) -> None:
    spec = ContractSpec(
        name="x1_mask",
        device=DeviceCapabilities(passive=True, reciprocal=True, num_ports=2),
        specs=[
            SpecRuleConfig(
                id="s11_db",
                metric="s_db",
                port_out=1,
                port_in=1,
                band=(2e9, 3e9),
                op="<=",
                limit=-15.0,
            ),
            SpecRuleConfig(
                id="s11_lin",
                metric="s_mag",
                port_out=1,
                port_in=1,
                band=(2e9, 3e9),
                op="<=",
                limit=0.1,
            ),
            SpecRuleConfig(
                id="s21_ph",
                metric="s_phase_deg",
                port_out=2,
                port_in=1,
                band=(2e9, 3e9),
                op=">=",
                limit=-90.0,
            ),
        ],
    )
    doc = json.loads(export_contract_mask(spec, tmp_path / "mask.json").read_text(encoding="utf-8"))
    assert doc["schema_version"] == "1.1"
    assert doc["reference_impedance_ohm"] == 50.0
    b_db, b_lin, b_ph = doc["bands"]
    assert b_db["unit"] == "dB" and b_db["limit"] == -15.0 and b_db["limit_db"] == -15.0
    assert b_db["aggregation"] == "max"
    assert b_lin["unit"] == "linear" and b_lin["limit"] == 0.1 and b_lin["limit_db"] is None
    assert b_ph["unit"] == "deg" and b_ph["limit"] == -90.0 and b_ph["limit_db"] is None
    assert b_ph["aggregation"] == "min"


def test_gold1_multiport_power_feasibility_column_row_and_optout() -> None:
    assert MultiportPowerFeasibilityRule.rule_id == "bounds.multiport_power_feasibility"
    runner = ContractRunner()
    # Row-sum violation (combiner into port 1) + spec order invariance
    spec_fwd = ContractSpec(
        name="g1_row",
        device=DeviceCapabilities(passive=True, reciprocal=True, num_ports=3),
        specs=[
            SpecRuleConfig(
                id="s12",
                metric="s_db",
                port_out=1,
                port_in=2,
                band=(2e9, 3e9),
                op=">=",
                limit=-2.8,
            ),
            SpecRuleConfig(
                id="s13",
                metric="s_db",
                port_out=1,
                port_in=3,
                band=(2e9, 3e9),
                op=">=",
                limit=-2.8,
            ),
        ],
    )
    spec_rev = spec_fwd.model_copy(update={"specs": list(reversed(spec_fwd.specs))})
    rep_fwd = runner.run_in_memory(spec_fwd, bounds_only=True)
    rep_rev = runner.run_in_memory(spec_rev, bounds_only=True)
    assert rep_fwd.exit_code == 2 and rep_rev.exit_code == 2
    assert rep_fwd.has_hard_violation is True
    assert rep_fwd.results[0].tier == VerdictTier.HARD_VIOLATION
    assert rep_fwd.results[0].details["minimum_common_relaxation_db"] == pytest.approx(
        0.2103, abs=1e-3
    )
    assert rep_fwd.results[0].details["minimum_required_power"] == pytest.approx(
        rep_rev.results[0].details["minimum_required_power"]
    )

    # Explicit opt-out via bounds
    spec_off = spec_fwd.model_copy(
        update={"bounds": {"multiport_power_feasibility": {"enabled": False}}}
    )
    rep_off = runner.run_in_memory(spec_off, bounds_only=True)
    assert rep_off.exit_code == 0


def test_gold2_partial_svd_witness_and_controls() -> None:
    freqs = np.array([1e9, 2e9], dtype=np.float64)
    mask = np.zeros((4, 4), dtype=bool)
    mask[:, 0:2] = True
    s_bad = np.zeros((2, 4, 4), dtype=np.complex128)
    s_bad[:, 2:4, 0:2] = np.array([[0.6, 0.6], [0.6, 0.6]], dtype=np.complex128)
    spec = ContractSpec(
        name="g2",
        device=DeviceCapabilities(passive=True, reciprocal=True, num_ports=4),
    )
    rep = ContractRunner().run_in_memory(
        spec, nominal=NetworkData(freq_hz=freqs, s=s_bad, z0=np.full(4, 50.0)), measured_mask=mask
    )
    assert rep.exit_code == 2
    pas = next(r for r in rep.results if r.rule_id == "checks.forensics.passivity")
    assert pas.details["evidence"] == "fully_measured_submatrix"
    assert pas.details["excited_ports"] == [1, 2]
    assert pas.details["observed_ports"] == [1, 2, 3, 4]
    assert pas.details["minimum_power_gain"] == pytest.approx(1.44, abs=1e-4)
    assert len(pas.details["incident_wave"]["amplitudes"]) == 2
    assert pas.details["partial_necessary_condition_only"] is True
    assert pas.details["full_passivity_proven"] is False


def test_gold3_yield_budget_and_early_stop() -> None:
    plan = plan_yield_budget(0.99, alpha=0.05)
    assert plan["n_min_zero_fail"] == 299
    assert plan["lcb_at_n_min"] >= 0.99

    r_stop = evaluate_yield_early_stop(300, 1, 1, target_yield=0.99, alpha=0.05)
    assert r_stop["should_stop"] is True
    assert r_stop["best_possible_lcb"] == r_stop["achievable_max_lcb"]
    assert r_stop["best_possible_lcb"] == pytest.approx(0.984285, abs=1e-4)

    r_cont = evaluate_yield_early_stop(500, 1, 1, target_yield=0.99, alpha=0.05)
    assert r_cont["should_stop"] is False

    with pytest.raises(ValueError):
        evaluate_yield_early_stop(100, 5, True)  # type: ignore[arg-type]


def test_gold4_mobius_envelope_and_inverse_vswr() -> None:
    assert budget_mobius is compute_load_mismatch_mobius_envelope
    assert budget_max_vswr is max_load_vswr_for_s11_limit

    s_2p = np.array(
        [[0.08 + 0.04j, 0.85 * np.exp(-0.4j)], [0.85 * np.exp(-0.4j), 0.15 - 0.1j]],
        dtype=np.complex128,
    )
    rho = 0.5
    env = compute_load_mismatch_mobius_envelope(s_2p, rho)
    assert env["unstable"] is False
    thetas = np.linspace(0.0, 2.0 * math.pi, 720, endpoint=False)
    gl = rho * np.exp(1j * thetas)
    gin = s_2p[0, 0] + (s_2p[0, 1] * s_2p[1, 0] * gl) / (1.0 - s_2p[1, 1] * gl)
    assert env["worst_gamma_in_max"] == pytest.approx(float(np.max(np.abs(gin))), abs=1e-4)

    # Inverse VSWR roundtrip
    inv = max_load_vswr_for_s11_limit(s_2p, -10.0)
    assert inv["feasible"] is True
    check = compute_load_mismatch_mobius_envelope(s_2p, inv["max_rho_load"])
    assert check["worst_s11_max_db"] == pytest.approx(-10.0, abs=1e-3)

    # Unstable denominator D <= 0 flagged honestly
    s_act = np.array([[0.2, 0.5], [1.5, 1.5]], dtype=np.complex128)
    env_u = compute_load_mismatch_mobius_envelope(s_act, 0.8)
    assert env_u["unstable"] is True and env_u["worst_gamma_in_max"] is None


def test_gold6_phase_closure_invariance_and_abstention() -> None:
    freqs = np.linspace(2e9, 4e9, 21)
    # 90-deg hybrid coupler-like 4-port matrix
    base_s = np.zeros((21, 4, 4), dtype=np.complex128)
    s_blk = np.array(
        [
            [0.0, 0.0, -0.707j, -0.707],
            [0.0, 0.0, -0.707, -0.707j],
            [-0.707j, -0.707, 0.0, 0.0],
            [-0.707, -0.707j, 0.0, 0.0],
        ],
        dtype=np.complex128,
    )
    base_s[:] = s_blk
    # Apply arbitrary per-port delays + polarity flips
    delays_s = np.array([15e-12, -22e-12, 8e-12, 31e-12])
    pol = np.array([1.0, -1.0, -1.0, 1.0])
    ph = pol[None, :] * np.exp(-1j * 2.0 * math.pi * freqs[:, None] * delays_s[None, :])
    shifted_s = base_s * ph[:, :, None] * ph[:, None, :]

    n_base = NetworkData(freq_hz=freqs, s=base_s, z0=np.full(4, 50.0))
    n_shift = NetworkData(freq_hz=freqs, s=shifted_s, z0=np.full(4, 50.0))
    pc_inv = compute_phase_closure_diff(n_base, n_shift)
    assert pc_inv["status"] == "OK"
    assert pc_inv["max_abs_diff_deg"] < 1e-6

    # Surface inside arbitrate_solvers
    arb = arbitrate_solvers(n_base, n_shift)
    assert "phase_closure" in arb.details
    assert arb.details["phase_closure"]["max_abs_diff_deg"] < 1e-6

    # Genuine internal phase error (10 deg on S31) MUST be detected
    bad_s = shifted_s.copy()
    bad_s[:, 2, 0] *= np.exp(1j * math.radians(10.0))
    pc_bad = compute_phase_closure_diff(
        n_base, NetworkData(freq_hz=freqs, s=bad_s, z0=np.full(4, 50.0))
    )
    assert pc_bad["status"] == "OK"
    assert pc_bad["max_abs_diff_deg"] == pytest.approx(10.0, abs=1e-4)

    # Below transmission floor -> OUT_OF_SCOPE
    tiny_s = base_s * 1e-5
    pc_oos = compute_phase_closure_diff(
        NetworkData(freq_hz=freqs, s=tiny_s, z0=np.full(4, 50.0)),
        NetworkData(freq_hz=freqs, s=tiny_s, z0=np.full(4, 50.0)),
    )
    assert pc_oos["status"] == "OUT_OF_SCOPE"


def test_auditor_regressions_all_8_defects(tmp_path: Path) -> None:
    runner = ContractRunner()

    # 1. P0 C1 band-coverage tautology: [1, 2.5, 4] and [1, 2.50, 2.51, 4] vs [2, 3] GHz
    s_spec = ContractSpec(
        name="aud_cov",
        device=DeviceCapabilities(passive=True, reciprocal=True, num_ports=1),
        specs=[
            SpecRuleConfig(
                id="s11",
                metric="s_db",
                port_out=1,
                port_in=1,
                band=(2.0e9, 3.0e9),
                op="<=",
                limit=-10.0,
            )
        ],
    )
    for bad_f in ([1.0e9, 2.5e9, 4.0e9], [1.0e9, 2.50e9, 2.51e9, 4.0e9]):
        f_arr = np.array(bad_f, dtype=np.float64)
        s_arr = np.full((f_arr.size, 1, 1), 0.1 + 0.0j, dtype=np.complex128)
        rep = runner.run_in_memory(
            s_spec, nominal=NetworkData(freq_hz=f_arr, s=s_arr, z0=np.array([50.0]))
        )
        assert rep.overall_status == CheckStatus.OUT_OF_SCOPE
        assert rep.metadata["credibility_states"]["signoff_eligible"] is False

    # 2. P0 C1 measured_mask bypass on multi-entry metrics (sdd_db, icr_db, phase_balance, b1)
    f4 = np.linspace(1e9, 2e9, 11)
    s4 = np.zeros((11, 4, 4), dtype=np.complex128)
    s4[:, 1, 0] = 0.8
    m4 = np.zeros((4, 4), dtype=bool)
    m4[1, 0] = True  # only S21 measured
    spec_sdd = ContractSpec(
        name="aud_sdd",
        device=DeviceCapabilities(
            passive=True, reciprocal=True, num_ports=4, differential_pairs=[(1, 2), (3, 4)]
        ),
        specs=[
            SpecRuleConfig(
                id="sdd21",
                metric="sdd_db",
                port_out=2,
                port_in=1,
                band=(1e9, 2e9),
                op="<=",
                limit=-10.0,
            )
        ],
    )
    rep_sdd = runner.run_in_memory(
        spec_sdd, nominal=NetworkData(freq_hz=f4, s=s4, z0=np.full(4, 50.0)), measured_mask=m4
    )
    assert rep_sdd.overall_status == CheckStatus.OUT_OF_SCOPE
    assert rep_sdd.metadata["credibility_states"]["evidence_complete"] is False

    spec_icr = ContractSpec(
        name="aud_icr",
        device=DeviceCapabilities(passive=True, reciprocal=True, num_ports=4),
        specs=[
            SpecRuleConfig(
                id="icr",
                metric="icr_db",
                port_out=2,
                port_in=1,
                band=(1e9, 2e9),
                op=">=",
                limit=10.0,
            )
        ],
    )
    rep_icr = runner.run_in_memory(
        spec_icr, nominal=NetworkData(freq_hz=f4, s=s4, z0=np.full(4, 50.0)), measured_mask=m4
    )
    assert rep_icr.overall_status == CheckStatus.OUT_OF_SCOPE

    spec_pb = ContractSpec(
        name="aud_pb",
        device=DeviceCapabilities(passive=True, reciprocal=True, num_ports=4),
        specs=[
            SpecRuleConfig(
                id="pb", metric="phase_balance_deg", band=(1e9, 2e9), op="<=", limit=5.0
            )
        ],
    )
    rep_pb = runner.run_in_memory(
        spec_pb, nominal=NetworkData(freq_hz=f4, s=s4, z0=np.full(4, 50.0)), measured_mask=m4
    )
    assert rep_pb.overall_status == CheckStatus.OUT_OF_SCOPE

    s2 = np.zeros((11, 2, 2), dtype=np.complex128)
    s2[:, 1, 0] = 0.9
    m2 = np.array([[True, False], [True, False]], dtype=bool)
    spec_b1 = ContractSpec(
        name="aud_b1",
        device=DeviceCapabilities(passive=False, reciprocal=False, num_ports=2),
        specs=[
            SpecRuleConfig(id="b1", metric="stability_b1", band=(1e9, 2e9), op=">=", limit=0.0)
        ],
    )
    rep_b1 = runner.run_in_memory(
        spec_b1, nominal=NetworkData(freq_hz=f4, s=s2, z0=np.full(2, 50.0)), measured_mask=m2
    )
    assert rep_b1.overall_status == CheckStatus.OUT_OF_SCOPE

    # 3. P0 C1 physics_verified must be False for missing nominal and partial mask
    rep_no_nom = runner.run_in_memory(s_spec, nominal=None, bounds_only=False)
    assert rep_no_nom.metadata["credibility_states"]["physics_verified"] is False
    rep_part = runner.run_in_memory(
        ContractSpec(
            name="aud_part",
            device=DeviceCapabilities(passive=True, reciprocal=True, num_ports=4),
        ),
        nominal=NetworkData(freq_hz=f4, s=s4, z0=np.full(4, 50.0)),
        measured_mask=m4,
    )
    assert rep_part.metadata["credibility_states"]["physics_verified"] is False

    # 4. P0 C4 closed-contour odd RHP pole NDF(s)=(s-1)/(s+1) -> HARD_VIOLATION/2
    f_ndf = np.logspace(3, 10, 800)
    s_norm = 1j * (f_ndf / 1.0e6)
    ndf_rhp1 = (s_norm - 1.0) / (s_norm + 1.0)
    res_rhp1 = compute_ndf_loop_stability(f_ndf, ndf=ndf_rhp1)
    assert res_rhp1["open_contour"] is False
    assert res_rhp1["status"] == "HARD_VIOLATION"
    assert res_rhp1["exit_code"] == 2
    assert res_rhp1["rhp_poles_estimated"] == 1

    # 5. P0 Gold-2 1-row complex incident_wave witness achieves ||M @ a|| == sigma_lb
    m_1row = np.array(
        [[0.8 * np.exp(1j * math.pi / 4.0), 0.8 * np.exp(-1j * math.pi / 4.0)]],
        dtype=np.complex128,
    )
    s_1r = np.zeros((2, 2, 2), dtype=np.complex128)
    s_1r[:, 0, 0:2] = m_1row
    mask_1r = np.array([[True, True], [False, False]], dtype=bool)
    rep_1r = runner.run_in_memory(
        ContractSpec(
            name="aud_1row",
            device=DeviceCapabilities(passive=True, reciprocal=False, num_ports=2),
        ),
        nominal=NetworkData(freq_hz=np.array([1e9, 2e9]), s=s_1r, z0=np.full(2, 50.0)),
        measured_mask=mask_1r,
    )
    pas_1r = next(r for r in rep_1r.results if r.rule_id == "checks.forensics.passivity")
    assert pas_1r.status == CheckStatus.FAIL
    amps = np.asarray(pas_1r.details["incident_wave"]["amplitudes"], dtype=np.float64)
    phs = np.radians(np.asarray(pas_1r.details["incident_wave"]["phases_deg"], dtype=np.float64))
    a_vec = amps * np.exp(1j * phs)
    assert float(np.linalg.norm(m_1row @ a_vec)) == pytest.approx(
        float(pas_1r.measured or 0.0), abs=1e-4
    )

    # 6. P1 Gold-1 non-degenerate overlap_band_ghz & check_preconditions for lower_bounds preset
    spec_ol = ContractSpec(
        name="aud_ol",
        device=DeviceCapabilities(passive=True, reciprocal=True, num_ports=3),
        specs=[
            SpecRuleConfig(
                id="s21",
                metric="s_db",
                port_out=2,
                port_in=1,
                band=(1e9, 2.5e9),
                op=">=",
                limit=-2.8,
            ),
            SpecRuleConfig(
                id="s31", metric="s_db", port_out=3, port_in=1, band=(2e9, 3e9), op=">=", limit=-2.8
            ),
        ],
    )
    rep_ol = runner.run_in_memory(spec_ol, bounds_only=True)
    assert rep_ol.results[0].details["overlap_band_ghz"] == [2.0, 2.5]

    ok_pre, _, _ = MultiportPowerFeasibilityRule().check_preconditions(
        ContractSpec(
            name="aud_pre",
            device=DeviceCapabilities(passive=True, reciprocal=True, num_ports=3),
        ),
        {"lower_bounds": [{"port_out": 2, "port_in": 1, "limit_db": -3.2}]},
        Path("."),
    )
    assert ok_pre is True

    # 7. P1 X1 unit-string limit export ("2.5 ns", "50 Ohm", "0.2")
    spec_u = ContractSpec(
        name="aud_units",
        device=DeviceCapabilities(passive=True, reciprocal=True, num_ports=2),
        specs=[
            SpecRuleConfig(
                id="gd",
                metric="group_delay_ns",
                port_out=2,
                port_in=1,
                band=(1e9, 2e9),
                op="<=",
                limit="2.5 ns",
            ),
            SpecRuleConfig(
                id="z_load",
                metric="z_ohm",
                port_out=1,
                port_in=1,
                band=(1e9, 2e9),
                op="<=",
                limit="75 Ohm",
            ),
        ],
    )
    doc_u = json.loads(export_contract_mask(spec_u, tmp_path / "mask_u.json").read_text("utf-8"))
    assert doc_u["bands"][0]["unit"] == "ns" and doc_u["bands"][0]["limit"] == pytest.approx(2.5)
    assert doc_u["bands"][0]["limit_db"] is None
    assert doc_u["bands"][1]["unit"] == "Ohm" and doc_u["bands"][1]["limit"] == pytest.approx(75.0)
    assert doc_u["bands"][1]["limit_db"] is None

    # 8. P1 Gold-6 IEEE coupler numbering (1=in, 2=thru, 3=coupled, 4=isolated; S41=S32=0)
    f_c = np.linspace(2e9, 4e9, 11)
    s_cpl = np.zeros((11, 4, 4), dtype=np.complex128)
    s_c_mat = np.array(
        [
            [0.0, -0.707j, -0.707, 0.0],
            [-0.707j, 0.0, 0.0, -0.707],
            [-0.707, 0.0, 0.0, -0.707j],
            [0.0, -0.707, -0.707j, 0.0],
        ],
        dtype=np.complex128,
    )
    s_cpl[:] = s_c_mat
    delays = np.array([2e-12, 3e-12, 6e-12, 4e-12])
    ph_c = np.exp(-1j * 2.0 * math.pi * f_c[:, None] * delays[None, :])
    s_cpl_sh = s_cpl * ph_c[:, :, None] * ph_c[:, None, :]
    n_c0 = NetworkData(freq_hz=f_c, s=s_cpl, z0=np.full(4, 50.0))
    n_c1 = NetworkData(freq_hz=f_c, s=s_cpl_sh, z0=np.full(4, 50.0))
    pc_c = compute_phase_closure_diff(n_c0, n_c1)
    assert pc_c["status"] == "OK"
    assert pc_c["max_abs_diff_deg"] < 1e-6
    assert pc_c["quads"][0]["pairing"] == [[1, 4], [2, 3]]

