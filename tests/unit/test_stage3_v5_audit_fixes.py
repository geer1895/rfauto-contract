"""Stage-3 v5 audit regressions (#536): C-11 Cohn low-Q guard, 8/8 key proofs, N-7a hint."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from rfauto_contract.checks.cam_signoff import CamSignoffManifest, evaluate_cam_signoff
from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import ContractSpec
from rfauto_contract.engine.runner import ContractRunner
from rfauto_contract.integrations.cli import app
from rfauto_contract.services.presets import BOUND_PRESETS
from rfauto_contract.web.i18n_data.rules_i18n import RULE_FORMS

_DATASETS_DIR = Path(__file__).resolve().parents[2] / "datasets" / "real_world"
_CLI = CliRunner()


def _run_bound(
    dev_kw: dict,
    rule_key: str,
    cfg: dict,
    *,
    specs: list[dict] | None = None,
):
    payload: dict = {
        "schema_version": "0.1",
        "name": f"s3_{rule_key}",
        "device": dev_kw,
        "bounds": {rule_key: cfg},
    }
    if specs is not None:
        payload["specs"] = specs
    spec = ContractSpec.model_validate(payload)
    return ContractRunner().run_in_memory(
        spec, base_dir=_DATASETS_DIR, bounds_only=(specs is None)
    )


def test_c11_cohn_filter_loss_low_qu_abstains_honestly(tmp_path: Path) -> None:
    dev, base_cfg = BOUND_PRESETS["cohn_filter_loss"]

    # Stage-3 C-11 (Qu=0.5 -> 1065 dB perturbation blowup), NEG (Qu=10), bool & non-finite Qu
    for bad_qu in (0.5, 10.0, True, float("nan"), float("inf")):
        cfg = {**base_cfg, "estimated_qu": bad_qu}
        rep = _run_bound(dev, "cohn_filter_loss", cfg)
        res = rep.results[0]
        assert res.status == CheckStatus.OUT_OF_SCOPE, f"Qu={bad_qu!r} must not silently PASS"
        if isinstance(bad_qu, (int, float)) and not isinstance(bad_qu, bool) and bad_qu in (
            0.5,
            10.0,
        ):
            assert res.details["reason_code"] == "COHN_LOW_QU_OUT_OF_SCOPE"
            assert rep.overall_status == CheckStatus.OUT_OF_SCOPE
            assert rep.exit_code == 1
        assert rep.overall_status == CheckStatus.OUT_OF_SCOPE
        assert rep.exit_code == 1

    # Real CLI `rfauto-contract bounds` on Qu=0.5 returns rc=1, overall_status=OUT_OF_SCOPE
    cohn_yaml = tmp_path / "cohn_qu05.yaml"
    cohn_yaml.write_text(
        'schema_version: "0.1"\n'
        'name: "cohn_qu05"\n'
        "device:\n"
        "  passive: true\n"
        "  reciprocal: true\n"
        "  num_ports: 2\n"
        "  topology_class: filter\n"
        "bounds:\n"
        "  cohn_filter_loss:\n"
        "    order: 5\n"
        "    prototype: chebyshev\n"
        "    ripple_db: 0.1\n"
        '    f_low: "3.4 GHz"\n'
        '    f_high: "3.6 GHz"\n'
        "    estimated_qu: 0.5\n",
        encoding="utf-8",
    )
    proc = _CLI.invoke(app, ["bounds", str(cohn_yaml), "--json"])
    assert proc.exit_code == 1, proc.stdout
    cli_doc = json.loads(proc.stdout)
    assert cli_doc["overall_status"] == "OUT_OF_SCOPE"
    assert cli_doc["exit_code"] == 1
    assert cli_doc["results"][0]["details"]["reason_code"] == "COHN_LOW_QU_OUT_OF_SCOPE"

    # Multi-rule bounds_only (1 PASS + 1 OOS) stays PASS / rc=0 (only ALL-OOS escalates)
    _, skin_cfg = BOUND_PRESETS["skin_effect_loss"]
    mixed_spec = ContractSpec.model_validate(
        {
            "schema_version": "0.1",
            "name": "mixed_bounds",
            "device": dev,
            "bounds": {
                "cohn_filter_loss": {**base_cfg, "estimated_qu": 0.5},
                "skin_effect_loss": dict(skin_cfg),
            },
        }
    )
    mixed_rep = ContractRunner().run_in_memory(
        mixed_spec, base_dir=_DATASETS_DIR, bounds_only=True
    )
    assert mixed_rep.overall_status == CheckStatus.PASS
    assert mixed_rep.exit_code == 0

    # Valid narrowband high-Q case (Qu=150, FBW*Qu=8.58 > 1.0) remains PASS without target spec
    rep_ok = _run_bound(dev, "cohn_filter_loss", dict(base_cfg))
    assert rep_ok.results[0].status == CheckStatus.PASS
    assert rep_ok.results[0].details["il_est_db"] > 0.0

    # Valid Qu=150 with unrealistically tight S21 >= -0.5 dB spec emits Tier-3 WARN
    rep_warn = _run_bound(
        dev,
        "cohn_filter_loss",
        dict(base_cfg),
        specs=[
            {
                "id": "il_tight",
                "metric": "s_db",
                "port_out": 2,
                "port_in": 1,
                "band": ["3.45 GHz", "3.55 GHz"],
                "op": ">=",
                "limit": "-0.5 dB",
            }
        ],
    )
    assert rep_warn.results[0].status == CheckStatus.WARN
    assert rep_warn.results[0].details["verdict_tag"] == "EXCEEDS_IDEAL_MODEL"


def test_census_eight_keys_are_all_physically_active() -> None:
    # 1) friis_noise.physical_temp_k (active in pre_loss_db + stage1_nf_min_db mode)
    f_dev = {"passive": False, "reciprocal": False, "num_ports": 2}
    f_290 = _run_bound(
        f_dev,
        "friis_noise",
        {
            "pre_loss_db": 3.0,
            "stage1_nf_min_db": 1.0,
            "physical_temp_k": 290.0,
            "target_system_nf_db": 2.5,
        },
    ).results[0]
    f_29 = _run_bound(
        f_dev,
        "friis_noise",
        {
            "pre_loss_db": 3.0,
            "stage1_nf_min_db": 1.0,
            "physical_temp_k": 29.0,
            "target_system_nf_db": 2.5,
        },
    ).results[0]
    assert f_290.status == CheckStatus.FAIL
    assert f_29.status == CheckStatus.PASS
    assert f_29.limit < f_290.limit

    # 2) iip3_sfdr_cascade.noise_floor_dbm (active in preset, dual check, + achievable_sfdr_db)
    s_dev, s_cfg = BOUND_PRESETS["iip3_sfdr_cascade"]
    assert "target_sfdr_db" in s_cfg
    assert any(f["key"] == "target_sfdr_db" for f in RULE_FORMS["iip3_sfdr_cascade"])
    s_preset = _run_bound(s_dev, "iip3_sfdr_cascade", dict(s_cfg)).results[0]
    assert s_preset.status == CheckStatus.PASS
    s_hi = _run_bound(
        s_dev, "iip3_sfdr_cascade", {**s_cfg, "noise_floor_dbm": -10.0}
    ).results[0]
    assert s_hi.status == CheckStatus.FAIL
    # Dual check: failing target_iip3_dbm MUST fail even when target_sfdr_db passes!
    s_iip3_fail = _run_bound(
        s_dev, "iip3_sfdr_cascade", {**s_cfg, "target_iip3_dbm": 0.0}
    ).results[0]
    assert s_iip3_fail.status == CheckStatus.FAIL
    assert s_iip3_fail.units == "dBm"
    s_note = _run_bound(
        s_dev,
        "iip3_sfdr_cascade",
        {
            "stages": s_cfg["stages"],
            "target_iip3_dbm": -7.0,
            "noise_floor_dbm": -100.0,
        },
    ).results[0]
    assert s_note.details["achievable_sfdr_db"] > 60.0
    assert "target_sfdr_db" in str(s_note.details.get("note", ""))

    # 3) mimo_capacity_svd.n_tx (active when n_tx <= n_rx)
    m_dev, m_cfg = BOUND_PRESETS["mimo_capacity_svd"]
    m_4 = _run_bound(m_dev, "mimo_capacity_svd", {**m_cfg, "n_tx": 4, "n_rx": 4}).results[0]
    m_1 = _run_bound(m_dev, "mimo_capacity_svd", {**m_cfg, "n_tx": 1, "n_rx": 4}).results[0]
    assert m_4.limit > m_1.limit * 2.0

    # 4) multiport_power_feasibility.tol (flips PASS/FAIL at conservation boundary)
    p_dev = {"passive": True, "reciprocal": True, "num_ports": 3}
    p_lb = [
        {"id": "s21", "port_out": 2, "port_in": 1, "limit_db": -2.8, "band": [2e9, 3e9]},
        {"id": "s31", "port_out": 3, "port_in": 1, "limit_db": -2.8, "band": [2e9, 3e9]},
    ]
    p_strict = _run_bound(
        p_dev, "multiport_power_feasibility", {"lower_bounds": p_lb, "tol": 0.0}
    ).results[0]
    p_loose = _run_bound(
        p_dev, "multiport_power_feasibility", {"lower_bounds": p_lb, "tol": 0.1}
    ).results[0]
    assert p_strict.status == CheckStatus.FAIL and p_loose.status == CheckStatus.PASS

    # 5) noise_circles_match.rn_ohm (drives nf_50ohm_db & circle_radius)
    n_dev, n_cfg = BOUND_PRESETS["noise_circles_match"]
    n_15 = _run_bound(n_dev, "noise_circles_match", {**n_cfg, "rn_ohm": 15.0}).results[0]
    n_150 = _run_bound(n_dev, "noise_circles_match", {**n_cfg, "rn_ohm": 150.0}).results[0]
    assert n_150.details["nf_50ohm_db"] > n_15.details["nf_50ohm_db"]
    assert n_150.details["circle_radius"] != pytest.approx(n_15.details["circle_radius"])

    # 6) p1db_iip3_cubic_relation.tol_db (drives margin and PASS/FAIL flip)
    c_dev, c_cfg = BOUND_PRESETS["p1db_iip3_cubic_relation"]
    c_ok = _run_bound(
        c_dev,
        "p1db_iip3_cubic_relation",
        {**c_cfg, "ip1db_dbm": 10.0, "iip3_dbm": 19.6, "tol_db": 0.5},
    ).results[0]
    c_bad = _run_bound(
        c_dev,
        "p1db_iip3_cubic_relation",
        {**c_cfg, "ip1db_dbm": 10.0, "iip3_dbm": 19.6, "tol_db": 0.01},
    ).results[0]
    assert c_ok.status == CheckStatus.PASS and c_bad.status == CheckStatus.FAIL
    assert c_ok.margin > 0.0 and c_bad.margin < 0.0

    # 7) stability_circles.require_unconditional (flips WARN -> FAIL on conditionally stable BFU520)
    st_dev, st_cfg = BOUND_PRESETS["stability_circles"]
    st_req = _run_bound(
        st_dev, "stability_circles", {**st_cfg, "require_unconditional": True}
    ).results[0]
    st_opt = _run_bound(
        st_dev, "stability_circles", {**st_cfg, "require_unconditional": False}
    ).results[0]
    assert st_req.status == CheckStatus.FAIL and st_req.tier == VerdictTier.HARD_VIOLATION
    assert st_opt.status == CheckStatus.WARN and st_opt.tier == VerdictTier.CONDITIONAL_BOUND

    # 8) waveguide_cutoff_mode.b (sets fc_01(b) when b > a/2)
    w_dev, w_cfg = BOUND_PRESETS["waveguide_cutoff_mode"]
    w_std = _run_bound(w_dev, "waveguide_cutoff_mode", {**w_cfg, "b": "10.16 mm"}).results[0]
    w_tall = _run_bound(w_dev, "waveguide_cutoff_mode", {**w_cfg, "b": "20.0 mm"}).results[0]
    assert w_tall.limit < w_std.limit
    assert w_std.status == CheckStatus.PASS and w_tall.status == CheckStatus.FAIL


def test_presets_3port_and_stability_are_honest_intentional_fails() -> None:
    d3, c3 = BOUND_PRESETS["lossless_reciprocal_3port"]
    r3 = _run_bound(d3, "lossless_reciprocal_3port", c3)
    assert r3.exit_code == 2 and r3.overall_status == CheckStatus.FAIL

    ds, cs = BOUND_PRESETS["stability_circles"]
    rs = _run_bound(ds, "stability_circles", cs)
    assert rs.exit_code == 2 and rs.overall_status == CheckStatus.FAIL


def test_cam_signoff_extra_nets_keeps_hard_violation_with_clear_hint(tmp_path: Path) -> None:
    ipc_lines = [
        "C  IPC-D-356A extra_nets hint regression",
        "P  UNITS CUST 0",
        "317SIG               P1    -1   PA01X+000000Y+000000",
        "317GND               V1    -1   PA01X+001000Y+000000",
        "999",
    ]
    ipc_path = tmp_path / "board.d356"
    ipc_path.write_text("\n".join(ipc_lines) + "\n", encoding="utf-8")
    manifest = CamSignoffManifest.model_validate(
        {
            "design_name": "extra_nets_hint",
            "lvs": {"expected_nets": {"SIG": ["P1.1"]}},
        }
    )
    rep = evaluate_cam_signoff(manifest, ipc356_path=ipc_path)
    lvs_res = next(r for r in rep["results"] if r["rule_id"] == "checks.cam.ipc356_lvs")
    assert lvs_res["status"] == "FAIL"
    assert lvs_res["tier"] == "HARD_VIOLATION"
    assert lvs_res["details"]["extra_nets"] == ["GND"]
    hint = str(lvs_res["remediation_hint"])
    assert "expected_nets must enumerate all connected named nets" in hint
    assert "GND" in hint
