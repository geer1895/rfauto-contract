"""Round-3 Red-Team regression tests for `rfauto-contract`."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from rfauto_contract.bounds.stability_circles import compute_stability_analysis
from rfauto_contract.core.models import NetworkData
from rfauto_contract.dsl import Contract
from rfauto_contract.integrations import mcp_server
from rfauto_contract.integrations.cli import app
from rfauto_contract.io.rfpack import export_rfpack
from rfauto_contract.io.touchstone import write_touchstone_file
from rfauto_contract.services.budget import evaluate_broadband_for_spec, load_budget_from_text
from rfauto_contract.services.diagnosis import diagnose_network
from rfauto_contract.services.spurious_plan import SpuriousPlanSpec, evaluate_spurious_plan

runner = CliRunner()


def _make_passive_2p(z0: float = 50.0, n_ports: int = 2, n_freqs: int = 21) -> NetworkData:
    freqs = np.linspace(1.0e9, 5.0e9, n_freqs)
    s = np.zeros((n_freqs, n_ports, n_ports), dtype=np.complex128)
    for k in range(n_ports):
        s[:, k, k] = 0.25 + 0.05j
    if n_ports >= 2:
        phase = np.exp(-1j * 2.0 * np.pi * freqs * 100e-12)
        s[:, 1, 0] = 0.7 * phase
        s[:, 0, 1] = 0.7 * phase
    if n_ports >= 4:
        phase = np.exp(-1j * 2.0 * np.pi * freqs * 100e-12)
        s[:, 3, 2] = 0.7 * phase
        s[:, 2, 3] = 0.7 * phase
    z0_arr = np.full((n_freqs, n_ports), z0, dtype=np.complex128)
    return NetworkData(freq_hz=freqs, s=s, z0=z0_arr, name=f"p{n_ports}_{int(z0)}")


def test_p0_2_budget_broadband_rfpack_and_status_sync(tmp_path: Path) -> None:
    # Build a 2-port network that is passive at center (3 GHz) but active at edge (5 GHz)
    freqs = np.linspace(1.0e9, 5.0e9, 5)
    s = np.zeros((5, 2, 2), dtype=np.complex128)
    s[:, 1, 0] = np.array([0.8, 0.8, 0.8, 0.8, 1.35])
    s[:, 0, 1] = np.array([0.8, 0.8, 0.8, 0.8, 0.8])
    net = NetworkData(
        freq_hz=freqs,
        s=s,
        z0=np.full((5, 2), 50.0, dtype=np.complex128),
        name="edge_active",
    )
    ts_path = write_touchstone_file(net, tmp_path / "edge_active.s2p")
    rfpack_path = tmp_path / "stage.rfpack.zip"
    rep = diagnose_network(net, origin="em_simulation")
    export_rfpack(rfpack_path, ts_path, contract_report=rep.model_dump(mode="json"))

    budget_yaml = f"""
schema_version: "0.1"
name: "rfpack_bb_test"
temp_k: 290.0
bandwidth: "10 MHz"
band: ["1.0 GHz", "5.0 GHz"]
input_power_dbm: -40.0
stages:
  - name: "s1"
    kind: "filter"
    rfpack_path: "{rfpack_path.name}"
"""
    spec = load_budget_from_text(budget_yaml, source_name="test.yaml")
    bb = evaluate_broadband_for_spec(spec, base_dir=tmp_path)
    assert bb is not None
    assert bb["exit_code"] == 2

    mcp_res = mcp_server.rf_calc_link_budget(budget_yaml, base_dir=str(tmp_path), broadband=True)
    assert mcp_res["exit_code"] == 2
    assert mcp_res["overall_status"] in ("FAIL", "HARD_VIOLATION")

    budget_file = tmp_path / "budget.yaml"
    budget_file.write_text(budget_yaml, encoding="utf-8")
    r_conflict = runner.invoke(app, ["budget", str(budget_file), "--json", "--markdown"])
    assert r_conflict.exit_code == 3


def test_p0_3_diagnose_forwards_z_ref_and_diff_pairs(tmp_path: Path) -> None:
    net4 = _make_passive_2p(z0=75.0, n_ports=4)
    rep = diagnose_network(
        net4,
        origin="em_simulation",
        include_stability=True,
        differential_pairs=[(1, 3), (2, 4)],
        z_ref_ohm=75.0,
    )
    stab = rep.metadata["stability_analysis"]
    assert stab["differential_pairs"] == [[1, 3], [2, 4]]

    net2 = _make_passive_2p(z0=75.0, n_ports=2)
    direct75 = compute_stability_analysis(net2, z_ref=75.0)
    direct50 = compute_stability_analysis(net2, z_ref=50.0)
    assert direct75["summary"]["min_mu1"] != pytest.approx(direct50["summary"]["min_mu1"], abs=1e-4)

    p2 = write_touchstone_file(net2, tmp_path / "net75.s2p")
    cli = runner.invoke(
        app, ["diagnose", str(p2), "--stability", "--z-ref", "75", "--json"]
    )
    assert cli.exit_code == 0, cli.output
    doc = json.loads(cli.stdout)
    assert doc["metadata"]["stability_analysis"]["summary"]["min_mu1"] == pytest.approx(
        direct75["summary"]["min_mu1"], abs=1e-5
    )


def test_p0_4_spurious_infeasible_lo_fails_cleanly() -> None:
    plan = evaluate_spurious_plan(
        SpuriousPlanSpec(
            f_rf_min_hz=0.1e9,
            f_rf_max_hz=0.2e9,
            f_if_min_hz=0.4e9,
            f_if_max_hz=0.5e9,
            injection="low_side",
        )
    )
    assert plan["status"] == "FAIL"
    assert plan["plans"]["low_side"]["worst_spur_dbc"] is None

    r_text = runner.invoke(
        app,
        [
            "spurious",
            "--f-rf-min-ghz",
            "0.1",
            "--f-rf-max-ghz",
            "0.2",
            "--f-if-min-ghz",
            "0.4",
            "--f-if-max-ghz",
            "0.5",
            "--injection",
            "low_side",
        ],
    )
    assert r_text.exit_code == 1
    assert "KeyError" not in r_text.output


def test_p0_5_stability_honors_z_ref_all_port_counts() -> None:
    # 1-port
    net1 = _make_passive_2p(z0=75.0, n_ports=1)
    s1_75 = compute_stability_analysis(net1, z_ref=75.0)
    s1_50 = compute_stability_analysis(net1, z_ref=50.0)
    assert s1_75["max_sigma_max"] != pytest.approx(s1_50["max_sigma_max"], abs=1e-4)

    # 2-port: max_sigma_max reflects renormalized z_ref
    net2 = _make_passive_2p(z0=75.0, n_ports=2)
    s2_75 = compute_stability_analysis(net2, z_ref=75.0)
    s2_50 = compute_stability_analysis(net2, z_ref=50.0)
    assert s2_75["summary"]["max_sigma_max"] != pytest.approx(
        s2_50["summary"]["max_sigma_max"], abs=1e-4
    )

    # 4-port mixed-mode
    net4 = _make_passive_2p(z0=75.0, n_ports=4)
    s4_75 = compute_stability_analysis(net4, z_ref=75.0)
    s4_50 = compute_stability_analysis(net4, z_ref=50.0)
    assert s4_75["max_sigma_max"] != pytest.approx(s4_50["max_sigma_max"], abs=1e-4)


def test_p1_1_diagnose_strict_writes_escalated_artifacts(tmp_path: Path) -> None:
    # Create an active network that triggers WARN under diagnose (not hard integrity error)
    freqs = np.linspace(1.0e9, 3.0e9, 21)
    s = np.zeros((21, 2, 2), dtype=np.complex128)
    s[:, 1, 0] = 1.2 * np.exp(-1j * 2.0 * np.pi * freqs * 50e-12)
    s[:, 0, 1] = 0.05
    net = NetworkData(
        freq_hz=freqs,
        s=s,
        z0=np.full((21, 2), 50.0, dtype=np.complex128),
        name="warn_net",
    )
    p = write_touchstone_file(net, tmp_path / "warn.s2p")
    html_out = tmp_path / "warn.html"
    rfpack_out = tmp_path / "warn.rfpack.zip"
    r = runner.invoke(
        app,
        [
            "diagnose",
            str(p),
            "--strict",
            "--html",
            str(html_out),
            "--rfpack-out",
            str(rfpack_out),
            "--json",
        ],
    )
    assert r.exit_code == 1
    assert json.loads(r.stdout)["exit_code"] == 1
    with zipfile.ZipFile(rfpack_out) as zf:
        embedded = json.loads(zf.read("contract_report.json").decode("utf-8"))
    assert embedded["exit_code"] == 1
    assert embedded["metadata"].get("strict_escalated") is True
    assert html_out.exists()


def test_p1_2_batch_diagnose_exits_3_on_parse_error(tmp_path: Path) -> None:
    (tmp_path / "corrupt.s2p").write_text("NOT A VALID TOUCHSTONE\n", encoding="utf-8")
    out_json = tmp_path / "batch.json"
    r = runner.invoke(
        app,
        ["batch-diagnose", str(tmp_path), "--workers", "1", "--no-cache", "--out", str(out_json)],
    )
    assert r.exit_code == 3
    doc = json.loads(out_json.read_text(encoding="utf-8"))
    assert doc["exit_code"] == 3


def test_p1_3_feasibility_exit_1_and_prior_specs(tmp_path: Path) -> None:
    prior_file = tmp_path / "specs.json"
    prior_file.write_text(
        json.dumps({"specs": [{"name": "p1", "f_ghz": 3.5, "bw_frac": 0.05, "il_db": 1.0}]}),
        encoding="utf-8",
    )
    r = runner.invoke(
        app,
        [
            "feasibility",
            "--f-ghz",
            "3.5",
            "--bw-frac",
            "0.02",
            "--loss-budget-db",
            "0.1",
            "--prior-points",
            str(prior_file),
        ],
    )
    assert r.exit_code == 1
    doc = json.loads(r.stdout)
    assert doc["exit_code"] == 1
    assert doc["feasible"] is False
    assert len(doc["prior_points"]) == 1


def test_p1_4_diff_arbitrate_oos_and_symmetric_divergence(tmp_path: Path) -> None:
    n1 = _make_passive_2p(z0=50.0, n_ports=2)
    n2_base = _make_passive_2p(z0=50.0, n_ports=2)
    s2 = n2_base.s.copy()
    s2[:, 1, 0] *= 0.5  # strong disagreement
    n2 = NetworkData(freq_hz=n2_base.freq_hz, s=s2, z0=n2_base.z0, name="b")
    p1 = write_touchstone_file(n1, tmp_path / "a.s2p")
    p2 = write_touchstone_file(n2, tmp_path / "b.s2p")
    r_non_arb = runner.invoke(app, ["diff", str(p1), str(p2), "--json"])
    doc = json.loads(r_non_arb.stdout)
    assert "exit_code" in doc

    r_arb = runner.invoke(
        app, ["diff", str(p1), str(p2), "--arbitrate", "--fail-on-divergence", "--json"]
    )
    assert r_arb.exit_code in (0, 1)
    assert "exit_code" in json.loads(r_arb.stdout)


def test_p1_6_array_scan_rejects_zero_step(tmp_path: Path) -> None:
    p = write_touchstone_file(_make_passive_2p(n_ports=2), tmp_path / "arr.s2p")
    res = mcp_server.rf_audit_array_scan(
        str(p),
        element_positions_m=[[0.0, 0.0, 0.0], [0.015, 0.0, 0.0]],
        theta_step_deg=0.0,
    )
    assert res["exit_code"] == 3


def test_p1_7_spurious_bom_table(tmp_path: Path) -> None:
    tbl = tmp_path / "spur_bom.json"
    tbl.write_bytes(b'\xef\xbb\xbf{"1x1": -20.0}')
    r = runner.invoke(
        app,
        [
            "spurious",
            "--f-rf-min-ghz",
            "2.4",
            "--f-rf-max-ghz",
            "2.5",
            "--f-if-min-ghz",
            "0.4",
            "--f-if-max-ghz",
            "0.45",
            "--spur-table-dbc",
            str(tbl),
            "--json",
        ],
    )
    assert r.exit_code in (0, 1), r.output
    assert "JSONDecodeError" not in r.output


def test_p1_8_validate_suite_preserves_exit_3(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "bad_task.yaml"
    bad_yaml.write_text("schema_version: [\nunclosed", encoding="utf-8")
    r = runner.invoke(app, ["validate-suite", str(bad_yaml), "--json"])
    assert r.exit_code == 3


def test_p2_web_invalid_origin_400_and_dsl_unicode(tmp_path: Path) -> None:
    from rfauto_contract.services.datasets import DatasetCatalogService
    from rfauto_contract.web.routes.inspect_routes import handle_post_inspect_route

    net = _make_passive_2p(n_ports=2)
    p = write_touchstone_file(net, tmp_path / "u.s2p")
    ds_svc = DatasetCatalogService(tmp_path)
    out = handle_post_inspect_route(
        "/api/diagnose",
        {"filename": "u.s2p", "content": p.read_text(encoding="utf-8"), "origin": "bogus_origin"},
        ds_svc,
    )
    assert out is not None
    assert out[0] == 400

    c = Contract("滤波器检查").passive(2)
    yaml_text = c.to_yaml()
    assert "滤波器检查" in yaml_text
    assert "\\u" not in yaml_text
