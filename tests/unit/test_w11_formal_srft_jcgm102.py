"""Wave W11 tests: JCGM 101/102 complex Monte Carlo, EURAMET cg-12, OTA & joint yield."""

from __future__ import annotations

import re
from pathlib import Path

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
from rfauto_contract.services.catalog import RuleCatalogService

REPO_ROOT = Path(__file__).resolve().parents[2]
_WIN_DRIVE_RE = re.compile(r"[A-Za-z]:\\")


def test_w11_jcgm102_complex_mc_euramet_ota_and_joint_yield() -> None:
    cov = [[0.0004, 0.0001], [0.0001, 0.0009]]
    mc = propagate_complex_mc_jcgm102(0.5 + 0.2j, cov, n_samples=8000, seed=7)
    assert abs(mc["mean_re"] - 0.5) < 0.005
    assert abs(mc["mean_im"] - 0.2) < 0.005
    assert abs(mc["cov_ri"][0][0] - cov[0][0]) / cov[0][0] < 0.05
    assert abs(mc["cov_ri"][1][1] - cov[1][1]) / cov[1][1] < 0.05
    assert mc["ellipse"]["semi_major"] >= mc["ellipse"]["semi_minor"] > 0.0
    assert mc["mag_interval"][0] < mc["mag_interval"][1]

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

    assert build_ota_chamber_budget()["status"] == "OUT_OF_SCOPE"
    ota = build_ota_chamber_budget(
        probe_cal_db=0.3, cable_mismatch_db=0.2, quiet_zone_ripple_db=0.4, path_loss_db=0.15
    )
    assert ota["status"] == "PASS"
    assert ota["gum"]["u_expanded"] > 0.5

    unc = UncertaintyBudget(components=[UncertaintyComponent(name="vna", std_uncertainty=0.1)])
    # Honest N=3 independent corners: exact 95% Clopper-Pearson LCB for 3/3 is 0.05**(1/3) ~= 0.368.
    y_ok = evaluate_joint_corner_mc_yield(
        [-18.0, -17.5, -17.0], -15.0, op="<=", uncertainty=unc, n_samples=1500, min_yield=0.35
    )
    assert y_ok["status"] == "PASS" and y_ok["exit_code"] == 0
    assert abs(y_ok["clopper_pearson_lower"] - 0.05 ** (1.0 / 3.0)) < 1e-4
    y_fail = evaluate_joint_corner_mc_yield(
        [-15.0, -14.8], -15.0, op="<=", uncertainty=unc, n_samples=1500, min_yield=0.90
    )
    assert y_fail["status"] == "FAIL" and y_fail["exit_code"] == 1
    y_bad = evaluate_joint_corner_mc_yield([float("nan"), -16.0], -15.0)
    assert y_bad["status"] == "HARD_VIOLATION" and y_bad["exit_code"] == 2
    assert propagate_gum_uncertainty(unc)["u_c"] == 0.1


def test_w11_version_invariants_and_hygiene() -> None:
    assert __version__ == "1.4.4"
    cat = RuleCatalogService().summary()
    assert cat["bounds_count"] == 40
    assert cat["core_rf_count"] == 30
    assert cat["rf_system_count"] == 10
    assert cat["metrics_count"] == 29

    s1 = (REPO_ROOT / "skills/rfauto-contract/SKILL.md").read_bytes()
    s2 = (REPO_ROOT / ".agents/skills/rfauto-contract/SKILL.md").read_bytes()
    assert s1 == s2

    for rel in (
        "src/rfauto_contract/checks/uncertainty.py",
        "tests/unit/test_w11_formal_srft_jcgm102.py",
    ):
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert _WIN_DRIVE_RE.search(txt) is None, f"Windows drive path leaked in {rel}"
