"""Wave W11 tests: formal UNSAT-Core prover, SRFT/Brune-Darlington & JCGM 101/102 yield."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np

from rfauto_contract import __version__
from rfauto_contract.checks.uncertainty import (
    UncertaintyBudget,
    UncertaintyComponent,
    build_euramet_cg12_vna_budget,
    build_ota_chamber_budget,
    evaluate_joint_corner_mc_yield,
    propagate_complex_mc_jcgm102,
    propagate_gum_uncertainty,
)
from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import NetworkData
from rfauto_contract.engine.runner import ContractRunner
from rfauto_contract.io import export_rfpack, write_touchstone
from rfauto_contract.services.broadband_synthesis import (
    prove_feasibility_formal,
    synthesize_brune_darlington,
    synthesize_srft_equalizer,
    verify_formal_proof_certificate,
)
from rfauto_contract.services.catalog import RuleCatalogService

REPO_ROOT = Path(__file__).resolve().parents[2]
_WIN_DRIVE_RE = re.compile(r"[A-Za-z]:\\")


def test_w11_formal_unsat_core_and_rfpack_v3(tmp_path: Path) -> None:
    var_bounds = {"fbw": (0.01, 0.5), "rl_db": (5.0, 40.0)}
    # Feasible instance -> witness
    feas = prove_feasibility_formal(
        var_bounds,
        [
            {"id": "min_fbw", "coeffs": {"fbw": 1.0}, "op": ">=", "rhs": 0.05},
            {"id": "bode_fano", "coeffs": {"fbw": 100.0, "rl_db": 1.0}, "op": "<=", "rhs": 35.0},
        ],
    )
    assert feas["schema_version"] == "1.0"
    assert feas["verified"] is True and feas["feasible"] is True
    assert feas["prover"] in ("z3", "sympy")
    assert feas["witness"] is not None
    assert verify_formal_proof_certificate(feas) == (True, "ok")
    json.dumps(feas, allow_nan=False)

    # Infeasible instance -> minimal UNSAT core excludes non-conflicting constraint
    infeas = prove_feasibility_formal(
        var_bounds,
        [
            {"id": "min_fbw", "coeffs": {"fbw": 1.0}, "op": ">=", "rhs": 0.20},
            {"id": "min_rl", "coeffs": {"rl_db": 1.0}, "op": ">=", "rhs": 25.0},
            {"id": "bode_fano", "coeffs": {"fbw": 100.0, "rl_db": 1.0}, "op": "<=", "rhs": 30.0},
            {"id": "unrelated_cap", "coeffs": {"fbw": 1.0}, "op": "<=", "rhs": 0.45},
        ],
    )
    assert infeas["verified"] is True and infeas["feasible"] is False
    assert set(infeas["unsat_core"]) == {"bode_fano", "min_fbw", "min_rl"}
    assert "unrelated_cap" not in infeas["unsat_core"]

    # Tampered seal caught cleanly
    tampered = dict(infeas, feasible=True)
    ok, msg = verify_formal_proof_certificate(tampered)
    assert not ok and "mismatch" in msg

    # End-to-end .rfpack.zip v3 formal_proof verification inside ContractRunner.run_rfpack
    freqs = np.linspace(2.0e9, 4.0e9, 21)
    s_ok = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s_ok[:, 1, 0] = s_ok[:, 0, 1] = 0.9
    ts_p = write_touchstone(
        NetworkData(freq_hz=freqs, s=s_ok, z0=np.array([50.0, 50.0]), name="dut"),
        tmp_path / "dut.s2p",
    )
    z_ok = export_rfpack(tmp_path / "fp_ok.rfpack.zip", ts_p, formal_proof=feas)
    assert ContractRunner().run_rfpack(z_ok).exit_code == 0

    z_infeas = export_rfpack(tmp_path / "fp_infeas.rfpack.zip", ts_p, formal_proof=infeas)
    rep_inf = ContractRunner().run_rfpack(z_infeas)
    assert rep_inf.exit_code == 1
    assert any(
        r.rule_id == "rfpack.formal_proof" and r.status == CheckStatus.FAIL
        for r in rep_inf.results
    )

    z_tamp = export_rfpack(tmp_path / "fp_tamp.rfpack.zip", ts_p, formal_proof=tampered)
    rep_tamp = ContractRunner().run_rfpack(z_tamp)
    assert rep_tamp.exit_code == 2
    assert any(
        r.rule_id == "rfpack.formal_proof" and r.tier == VerdictTier.HARD_VIOLATION
        for r in rep_tamp.results
    )


def test_w11_brune_darlington_and_srft_synthesis() -> None:
    # Positive-real driving point Z(s) = (s + 2) / (s + 1)
    bd = synthesize_brune_darlington([1.0, 2.0], [1.0, 1.0], z0_ohm=50.0)
    assert bd["hurwitz_stable"] is True
    assert bd["positive_real"] is True
    assert bd["passive_energy_ok"] is True
    assert bd["max_energy_sum"] <= 1.0 + 1e-10
    assert bd["elements"]

    # Non-PR / unstable denominator flagged honestly
    bd_bad = synthesize_brune_darlington([1.0, 1.0], [1.0, -1.0])
    assert bd_bad["hurwitz_stable"] is False
    assert bd_bad["positive_real"] is False

    # SRFT matching of capacitive load Z_L = 25 - j*20..40 Ohm
    freqs = np.linspace(1.0e9, 3.0e9, 41)
    z_load = 25.0 - 1j * (1.0 / (2.0 * math.pi * freqs * 2.0e-12))
    srft = synthesize_srft_equalizer(freqs, z_load, z0_ohm=50.0, order=2)
    assert srft["passive_energy_ok"] is True
    assert srft["max_energy_sum"] <= 1.0 + 1e-10
    assert srft["min_transducer_gain"] > 0.0
    json.dumps(srft, allow_nan=False)


def test_w11_jcgm102_complex_mc_euramet_ota_and_joint_yield() -> None:
    cov = [[0.0004, 0.0001], [0.0001, 0.0009]]
    mc = propagate_complex_mc_jcgm102(0.5 + 0.2j, cov, n_samples=8000, seed=7)
    assert abs(mc["mean_re"] - 0.5) < 0.005
    assert abs(mc["mean_im"] - 0.2) < 0.005
    # Verify linear Re/Im covariance agrees with theoretical matrix within < 5%
    assert abs(mc["cov_ri"][0][0] - cov[0][0]) / cov[0][0] < 0.05
    assert abs(mc["cov_ri"][1][1] - cov[1][1]) / cov[1][1] < 0.05
    assert mc["ellipse"]["semi_major"] >= mc["ellipse"]["semi_minor"] > 0.0
    assert mc["mag_interval"][0] < mc["mag_interval"][1]

    # EURAMET cg-12 VNA drift budget (OOS when missing, PASS when complete)
    assert build_euramet_cg12_vna_budget()["status"] == "OUT_OF_SCOPE"
    cg12 = build_euramet_cg12_vna_budget(
        directivity_u=0.01,
        source_match_u=0.015,
        load_match_u=0.012,
        refl_tracking_u=0.008,
        trans_tracking_u=0.008,
        connector_repeat_u=0.005,
    )
    assert cg12["status"] == "PASS"
    assert cg12["gum"]["u_expanded"] > cg12["gum"]["u_c"] > 0.0

    # OTA chamber budget (OOS when missing, PASS when complete)
    assert build_ota_chamber_budget()["status"] == "OUT_OF_SCOPE"
    ota = build_ota_chamber_budget(
        probe_cal_db=0.3, cable_mismatch_db=0.2, quiet_zone_ripple_db=0.4, path_loss_db=0.15
    )
    assert ota["status"] == "PASS"
    assert ota["gum"]["u_expanded"] > 0.5

    # Joint corner + GUM MC yield signoff (PASS, FAIL, and non-finite HARD_VIOLATION exit_code 2)
    unc = UncertaintyBudget(components=[UncertaintyComponent(name="vna", std_uncertainty=0.1)])
    y_ok = evaluate_joint_corner_mc_yield(
        [-18.0, -17.5, -17.0], -15.0, op="<=", uncertainty=unc, n_samples=1500, min_yield=0.95
    )
    assert y_ok["status"] == "PASS" and y_ok["exit_code"] == 0
    assert y_ok["clopper_pearson_lower"] >= 0.95
    y_fail = evaluate_joint_corner_mc_yield(
        [-15.0, -14.8], -15.0, op="<=", uncertainty=unc, n_samples=1500, min_yield=0.90
    )
    assert y_fail["status"] == "FAIL" and y_fail["exit_code"] == 1
    y_bad = evaluate_joint_corner_mc_yield([float("nan"), -16.0], -15.0)
    assert y_bad["status"] == "HARD_VIOLATION" and y_bad["exit_code"] == 2
    assert propagate_gum_uncertainty(unc)["u_c"] == 0.1


def test_w11_version_invariants_and_hygiene() -> None:
    assert __version__ == "3.0.0rc1"
    cat = RuleCatalogService().summary()
    assert cat["bounds_count"] == 62
    assert cat["core_rf_count"] == 52
    assert cat["rf_system_count"] == 10
    assert cat["metrics_count"] == 26

    pyproject_txt = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    deps_block = pyproject_txt.split("[project.optional-dependencies]", 1)[0]
    assert "z3-solver" not in deps_block
    assert 'smt = [' in pyproject_txt

    s1 = (REPO_ROOT / "skills/rfauto-contract/SKILL.md").read_bytes()
    s2 = (REPO_ROOT / ".agents/skills/rfauto-contract/SKILL.md").read_bytes()
    assert s1 == s2

    for rel in (
        "src/rfauto_contract/services/broadband_synthesis.py",
        "src/rfauto_contract/checks/uncertainty.py",
        "tests/unit/test_w11_formal_srft_jcgm102.py",
    ):
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert _WIN_DRIVE_RE.search(txt) is None, f"Windows drive path leaked in {rel}"
