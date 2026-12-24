"""Unit and CLI/API tests for system-level cascaded RF link budget (v0.7.0)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from rfauto_contract.bounds.adc_enob import compute_adc_enob_ceiling
from rfauto_contract.bounds.friis_noise import (
    compute_friis_nf_db,
    compute_passive_loss_noise_factor,
)
from rfauto_contract.bounds.iip3_sfdr import compute_cascaded_iip3_dbm, compute_sfdr_db
from rfauto_contract.bounds.link_budget import compute_fspl_db, compute_shannon_capacity_bps
from rfauto_contract.bounds.p1db_iip3 import EXACT_CUBIC_IIP3_MINUS_IP1DB_DB
from rfauto_contract.bounds.thermal_mds import compute_mds_sensitivity_dbm
from rfauto_contract.core.enums import CheckStatus
from rfauto_contract.core.models import ContractSpec
from rfauto_contract.core.units import linear_power_to_db
from rfauto_contract.integrations.cli import app
from rfauto_contract.services.budget import (
    DEMO_5P8GHZ_RX_BUDGET,
    LinkBudgetLoadError,
    LinkBudgetSpec,
    emit_stage_contracts,
    evaluate_link_budget,
    load_budget_from_text,
    render_budget_html,
    render_budget_markdown,
)
from rfauto_contract.web.api import handle_api_request
from rfauto_contract.web.ui import build_workbench_html

runner = CliRunner()


def test_demo_rx_budget_matches_sympy_verified_formulas() -> None:
    spec = LinkBudgetSpec.model_validate(DEMO_5P8GHZ_RX_BUDGET)
    res = evaluate_link_budget(spec)

    assert res.exit_code == 0
    assert res.overall_status == CheckStatus.PASS
    assert res.total_gain_db is not None
    assert res.total_nf_db is not None
    assert res.total_iip3_dbm is not None
    assert res.coherent_iip3_dbm is not None
    assert res.coherent_iip3_dbm <= res.total_iip3_dbm
    assert res.nf_bottleneck_stage is not None
    assert res.linearity_bottleneck_stage is not None
    assert res.bottleneck_stage is not None

    # Verify ADC ENOB matches bound helper directly
    _, _, expected_enob = compute_adc_enob_ceiling(14, 200e6, 150e-15)
    assert res.adc_enob == pytest.approx(expected_enob, abs=1e-3)
    assert res.adc_headroom_db is not None

    # Verify noise & distortion fractional attribution sum to ~1.0
    nf_sum = sum(r.noise_contrib_frac or 0.0 for r in res.stages)
    im3_sum = sum(r.distortion_contrib_frac or 0.0 for r in res.stages)
    assert nf_sum == pytest.approx(1.0, abs=1e-4)
    assert im3_sum == pytest.approx(1.0, abs=1e-4)

    # Verify exact Friis cascade against manual tuples (passive antenna directivity excluded).
    tuples = [
        (r.nf_db, min(0.0, r.gain_db) if r.kind == "antenna" else r.gain_db)
        for r in res.stages
        if r.nf_db is not None and r.gain_db is not None
    ]
    assert res.total_nf_db == pytest.approx(compute_friis_nf_db(tuples), abs=2e-3)


def test_passive_loss_cryo_and_honest_abstention() -> None:
    spec = LinkBudgetSpec.model_validate(
        {
            "name": "Cryo Passive + Incomplete Active",
            "bandwidth": "10 MHz",
            "temp_k": 290.0,
            "stages": [
                {"name": "Input Cable", "kind": "attenuator", "loss_db": 3.0, "temp_k": 20.0},
                {"name": "Mystery LNA", "kind": "lna", "gain_db": 18.0},
            ],
            "targets": {
                "max_nf_db": 2.0,
                "min_iip3_dbm": 0.0,
                "min_sfdr_db": 70.0,
                "min_gain_db": 12.0,
            },
        }
    )
    res = evaluate_link_budget(spec)
    assert res.exit_code == 0
    expected_cable_nf = linear_power_to_db(
        compute_passive_loss_noise_factor(3.0, physical_temp_k=20.0)
    )
    assert res.stages[0].nf_db == pytest.approx(expected_cable_nf, abs=1e-3)
    assert any("20.0 K" in a for a in res.assumptions_checked)

    by_id = {c.rule_id: c for c in res.results}
    assert by_id["budget.min_gain_db"].status == CheckStatus.PASS
    assert by_id["budget.max_nf_db"].status == CheckStatus.OUT_OF_SCOPE
    assert by_id["budget.min_iip3_dbm"].status == CheckStatus.OUT_OF_SCOPE
    assert by_id["budget.min_sfdr_db"].status == CheckStatus.OUT_OF_SCOPE


def test_cubic_iip3_opt_in_and_coherent_warning() -> None:
    base = {
        "name": "Cubic Opt-In",
        "stages": [
            {"name": "LNA", "kind": "lna", "gain_db": 15.0, "nf_db": 1.2, "ip1db_dbm": -5.0},
            {
                "name": "Mixer",
                "kind": "mixer",
                "loss_db": 6.0,
                "nf_db": 7.0,
                "iip3_dbm": 15.0,
            },
        ],
        "targets": {"min_iip3_dbm": -1.0},
    }
    res_oos = evaluate_link_budget(LinkBudgetSpec.model_validate(base))
    assert res_oos.results[0].status == CheckStatus.OUT_OF_SCOPE

    base["stages"][0]["memoryless_cubic_compressive"] = True  # type: ignore[index]
    res_ok = evaluate_link_budget(LinkBudgetSpec.model_validate(base))
    expected_lna_iip3 = -5.0 + EXACT_CUBIC_IIP3_MINUS_IP1DB_DB
    assert res_ok.stages[0].iip3_dbm == pytest.approx(expected_lna_iip3, abs=1e-3)
    expected_tot_iip3 = compute_cascaded_iip3_dbm(
        [
            {"gain_db": 15.0, "iip3_dbm": expected_lna_iip3},
            {"gain_db": -6.0, "iip3_dbm": 15.0},
        ]
    )
    assert res_ok.total_iip3_dbm == pytest.approx(expected_tot_iip3, abs=1e-3)
    # Coherent IIP3 warning triggers when power-sum passes (-1 dBm) but coherent falls below
    coh = res_ok.coherent_iip3_dbm
    assert coh is not None and coh < expected_tot_iip3
    base["targets"]["min_iip3_dbm"] = 0.5 * (coh + expected_tot_iip3)  # type: ignore[index]
    res_warn = evaluate_link_budget(LinkBudgetSpec.model_validate(base))
    assert res_warn.exit_code == 0
    assert res_warn.overall_status == CheckStatus.WARN
    assert any(c.rule_id == "budget.coherent_iip3_warning" for c in res_warn.results)


def test_exit_codes_tier1_tier2_and_rf_link_shannon() -> None:
    chain = {
        "name": "Exit Code & Link",
        "bandwidth": "10 MHz",
        "rf_link": {
            "freq": "5.8 GHz",
            "distance": "1 km",
            "tx_power_dbm": "20 dBm",
            "tx_gain_dbi": "6 dBi",
            "rx_gain_dbi": "6 dBi",
            "target_data_rate_bps": 1e6,
        },
        "stages": [
            {"name": "LNA", "kind": "lna", "gain_db": 18.0, "nf_db": 2.0, "iip3_dbm": 0.0},
        ],
        "targets": {"min_gain_db": 25.0},
    }
    res_fail = evaluate_link_budget(LinkBudgetSpec.model_validate(chain))
    assert res_fail.exit_code == 1
    assert res_fail.fspl_db == pytest.approx(compute_fspl_db(5.8e9, 1000.0), abs=1e-2)
    mds_ref = compute_mds_sensitivity_dbm(10e6, 2.0, 0.0, temp_k=290.0)
    assert res_fail.noise_floor_dbm == pytest.approx(mds_ref, abs=1e-2)
    assert res_fail.sfdr_db == pytest.approx(compute_sfdr_db(0.0, mds_ref), abs=1e-2)
    assert res_fail.shannon_capacity_bps == pytest.approx(
        compute_shannon_capacity_bps(10e6, res_fail.snr_db or 0.0), rel=1e-3
    )

    # Impossible Tier-1 MDS target -> exit_code 2
    chain["targets"] = {"max_mds_dbm": -140.0}
    res_hard = evaluate_link_budget(LinkBudgetSpec.model_validate(chain))
    assert res_hard.exit_code == 2
    assert res_hard.has_hard_violation is True

    # Unknown field rejected (extra="forbid")
    with pytest.raises(LinkBudgetLoadError):
        load_budget_from_text("name: bad\nunknown_key: 1\nstages: []\n")


def test_emit_stage_contracts_and_reports_zero_cdn(tmp_path: Path) -> None:
    res = evaluate_link_budget(LinkBudgetSpec.model_validate(DEMO_5P8GHZ_RX_BUDGET))
    stage_files = emit_stage_contracts(res, tmp_path / "stages")
    assert len(stage_files) == len(res.stages)
    for sf in stage_files:
        doc = yaml.safe_load(sf.read_text(encoding="utf-8"))
        assert doc["schema_version"] == "0.1"
        ContractSpec.model_validate(doc)

    md = render_budget_markdown(res)
    assert "## Link Budget:" in md
    assert "Bottlenecks" in md

    html_doc = render_budget_html(res)
    assert "http://" not in html_doc
    assert "https://" not in html_doc
    assert "oscilloscope" not in html_doc
    assert "Bench Dark" in html_doc
    assert "Lab Paper" in html_doc
    assert "#0B0F16" in html_doc
    assert "#F0A868" in html_doc
    assert "<svg" in html_doc


def test_cli_budget_and_web_api_route(tmp_path: Path) -> None:
    yml = tmp_path / "rx.yaml"
    yml.write_text(yaml.safe_dump(DEMO_5P8GHZ_RX_BUDGET, sort_keys=False), encoding="utf-8")
    out_html = tmp_path / "rf_reports" / "budget.html"
    stages_dir = tmp_path / "rf_reports" / "stages"

    r_ok = runner.invoke(
        app,
        [
            "budget",
            str(yml),
            "--json",
            "--html",
            str(out_html),
            "--emit-contracts-dir",
            str(stages_dir),
        ],
    )
    assert r_ok.exit_code == 0, r_ok.output
    parsed = json.loads(r_ok.stdout)
    assert parsed["total_gain_db"] is not None
    assert math.isfinite(parsed["total_nf_db"])
    assert out_html.is_file()
    assert len(list(stages_dir.glob("*.yaml"))) == len(DEMO_5P8GHZ_RX_BUDGET["stages"])

    # Refuse overwrite without --force
    r_refuse = runner.invoke(app, ["budget", str(yml), "--html", str(out_html)])
    assert r_refuse.exit_code == 3

    # Allow overwrite with --force and --markdown
    r_md = runner.invoke(
        app, ["budget", str(yml), "--markdown", "--html", str(out_html), "--force"]
    )
    assert r_md.exit_code == 0
    assert "| # | Stage |" in r_md.stdout

    # Bad YAML -> exit 3
    bad_yml = tmp_path / "bad.yaml"
    bad_yml.write_text("name: [broken", encoding="utf-8")
    r_bad = runner.invoke(app, ["budget", str(bad_yml)])
    assert r_bad.exit_code == 3

    # Web API POST /api/budget
    code, _, body = handle_api_request(
        "POST", "/api/budget", "", json.dumps({"demo": True}).encode()
    )
    assert code == 200
    resp = json.loads(body)
    assert resp["budget"]["overall_status"] == "PASS"
    assert "demo_preset" in resp

    code_yaml, _, body_yaml = handle_api_request(
        "POST",
        "/api/budget",
        "",
        json.dumps({"budget_yaml": yml.read_text(encoding="utf-8")}).encode(),
    )
    assert code_yaml == 200
    assert json.loads(body_yaml)["budget"]["name"] == DEMO_5P8GHZ_RX_BUDGET["name"]

    code_err, _, _ = handle_api_request(
        "POST", "/api/budget", "", json.dumps({"budget_yaml": "name: [bad"}).encode()
    )
    assert code_err == 422

    # Workbench UI includes new panel
    wb = build_workbench_html()
    assert "linkBudgetPanel" in wb
    assert "budgetDemoBtn" in wb
    assert "budgetRunBtn" in wb


def test_margin_elasticity_matches_centered_finite_differences() -> None:
    spec_dict = {
        "name": "Elasticity FD Check",
        "bandwidth": "20 MHz",
        "temp_k": 290.0,
        "stages": [
            {"name": "Ant", "kind": "antenna", "gain_db": 2.0, "nf_db": 0.2, "temp_k": 290.0},
            {"name": "BPF", "kind": "filter", "loss_db": 1.8, "temp_k": 290.0},
            {"name": "LNA", "kind": "lna", "gain_db": 18.0, "nf_db": 1.1, "iip3_dbm": 2.0},
            {"name": "Mixer", "kind": "mixer", "loss_db": 6.5, "nf_db": 7.5, "iip3_dbm": 12.0},
            {"name": "IF", "kind": "lna", "gain_db": 25.0, "nf_db": 3.5, "iip3_dbm": 15.0},
            {"name": "Pad", "kind": "attenuator", "loss_db": 3.0, "temp_k": 290.0},
        ],
    }
    res = evaluate_link_budget(LinkBudgetSpec.model_validate(spec_dict))

    # Build unrounded stage parameter tuples for exact centered finite differences.
    gains = [r.gain_db for r in res.stages]
    nfs = [r.nf_db for r in res.stages]
    iip3s = [r.iip3_dbm for r in res.stages]
    assert all(g is not None for g in gains)
    assert all(n is not None for n in nfs)

    base_noise_gains = [
        (
            -max(0.0, float(nf))
            if (r.kind == "antenna" and float(g) > 0.0 and nf is not None)
            else min(0.0, float(g))
            if r.kind == "antenna"
            else float(g)
        )
        for r, g, nf in zip(res.stages, gains, nfs, strict=True)
        if g is not None
    ]

    def _nf_fn(nf_list: list[float]) -> float:
        return compute_friis_nf_db(list(zip(nf_list, base_noise_gains, strict=True)))

    def _iip3_fn(g_list: list[float], ip_list: list[float | None]) -> float:
        nl_idx = [k for k, ip in enumerate(ip_list) if ip is not None]
        g_lead = sum(g_list[: nl_idx[0]])
        eff: list[dict[str, float]] = []
        for pos, k_idx in enumerate(nl_idx):
            ip_val = ip_list[k_idx]
            assert ip_val is not None
            seg_g = sum(g_list[k_idx : nl_idx[pos + 1]]) if pos + 1 < len(nl_idx) else 0.0
            eff.append({"gain_db": seg_g, "iip3_dbm": ip_val})
        return compute_cascaded_iip3_dbm(eff) - g_lead

    h = 1e-5
    max_rel_err = 0.0
    base_nfs = [float(n) for n in nfs if n is not None]
    base_gains = [float(g) for g in gains if g is not None]

    # 1. dNF_sys / dNF_k (strict centered FD across all stages)
    for k, row in enumerate(res.stages):
        np_plus = list(base_nfs)
        np_minus = list(base_nfs)
        np_plus[k] += h
        np_minus[k] -= h
        fd = (_nf_fn(np_plus) - _nf_fn(np_minus)) / (2.0 * h)
        analytic = row.d_nf_sys_db_per_db_nf
        assert analytic is not None
        rel_err = abs(analytic - fd) / max(abs(fd), 1e-12)
        max_rel_err = max(max_rel_err, rel_err)
        # StageBudgetRow.nf_db rounds to 4 decimals (unrounded f_k used internally).
        assert rel_err < 1e-6, f"Stage {row.name} dNF/dNF_k: analytic={analytic}, fd={fd}"

    # 2. dIIP3_sys / dIIP3_k (sum == 1.0 identity)
    ip_sum = 0.0
    for k, row in enumerate(res.stages):
        analytic = row.d_iip3_sys_db_per_db_iip3
        assert analytic is not None
        ip_sum += analytic
        if iip3s[k] is None:
            assert analytic == 0.0
            continue
        ip_plus = list(iip3s)
        ip_minus = list(iip3s)
        ip_plus[k] = float(iip3s[k]) + h  # type: ignore[arg-type]
        ip_minus[k] = float(iip3s[k]) - h  # type: ignore[arg-type]
        fd = (_iip3_fn(base_gains, ip_plus) - _iip3_fn(base_gains, ip_minus)) / (2.0 * h)
        rel_err = abs(analytic - fd) / max(abs(fd), 1e-12)
        max_rel_err = max(max_rel_err, rel_err)
        assert rel_err < 1e-7, f"Stage {row.name} dIIP3/dIIP3_k: analytic={analytic}, fd={fd}"
    assert ip_sum == pytest.approx(1.0, abs=1e-9)

    # 3. dIIP3_sys / dG_k
    for k, row in enumerate(res.stages):
        g_plus = list(base_gains)
        g_minus = list(base_gains)
        g_plus[k] += h
        g_minus[k] -= h
        fd = (_iip3_fn(g_plus, iip3s) - _iip3_fn(g_minus, iip3s)) / (2.0 * h)
        analytic = row.d_iip3_sys_db_per_db_gain
        assert analytic is not None
        if abs(fd) < 1e-12:
            assert abs(analytic) < 1e-10
        else:
            rel_err = abs(analytic - fd) / abs(fd)
            max_rel_err = max(max_rel_err, rel_err)
            assert rel_err < 1e-7, f"Stage {row.name} dIIP3/dG_k: analytic={analytic}, fd={fd}"

    assert max_rel_err < 1e-6

    # Check Markdown sensitivity table & zero-CDN Tornado SVG in HTML
    md = render_budget_markdown(res)
    assert "### Margin Elasticity & Sensitivity Attribution (dB/dB)" in md
    assert "dNF_sys/dNF_k" in md
    assert "dIIP3_sys/dG_k" in md

    html_doc = render_budget_html(res)
    assert "http://" not in html_doc
    assert "https://" not in html_doc
    assert "oscilloscope" not in html_doc
    assert "t_tornado" in html_doc
    assert "dIIP3_sys / dG_k (dB/dB)" in html_doc
    assert "<title>" in html_doc
    assert "data-theme=\"dark\"" in html_doc

    # Check honest None abstention when NF or IIP3 is missing
    incomplete = evaluate_link_budget(
        LinkBudgetSpec.model_validate(
            {
                "name": "Incomplete",
                "stages": [{"name": "LNA", "kind": "lna", "gain_db": 15.0}],
            }
        )
    )
    assert incomplete.stages[0].d_nf_sys_db_per_db_nf is None
    assert incomplete.stages[0].d_iip3_sys_db_per_db_iip3 is None
    assert incomplete.stages[0].d_iip3_sys_db_per_db_gain is None


def test_margin_elasticity_demo_json_and_ui_tokens() -> None:
    res = evaluate_link_budget(LinkBudgetSpec.model_validate(DEMO_5P8GHZ_RX_BUDGET))
    dumped = json.loads(res.model_dump_json())
    assert "d_nf_sys_db_per_db_nf" in dumped["stages"][0]
    assert "d_iip3_sys_db_per_db_iip3" in dumped["stages"][0]
    assert "d_iip3_sys_db_per_db_gain" in dumped["stages"][0]
    # Antenna & BPF front-end gain push input-referred IIP3 down by -1 dB/dB
    assert res.stages[0].d_iip3_sys_db_per_db_gain == pytest.approx(-1.0, abs=1e-9)
    assert res.stages[-1].d_iip3_sys_db_per_db_gain == 0.0

    wb = build_workbench_html()
    assert "tip_elasticity" in wb
