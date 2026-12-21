"""Wave 3 integration tests: Fluent DSL, Smith/TDR HTML, diagnose, diff-reports, mutator & MCP."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import skrf
from typer.testing import CliRunner

from rfauto_contract import CheckStatus, Contract
from rfauto_contract.core.enums import VerdictTier
from rfauto_contract.core.models import CheckResult, ContractReport, NetworkData
from rfauto_contract.integrations.cli import app
from rfauto_contract.integrations.mcp_server import rf_audit_sparam, rf_diff_sparams
from rfauto_contract.io import write_touchstone

runner = CliRunner()
DATASET_DIR = Path(__file__).resolve().parents[2] / "datasets" / "real_world"


def test_python_fluent_dsl_with_skrf_network_and_assert_pass(tmp_path: Path) -> None:
    bfu_skrf = skrf.Network(str(DATASET_DIR / "BFU520_05V0_010mA_NF_SP.s2p"))
    dsl = (
        Contract("BFU520 Quick DSL")
        .active(num_ports=2)
        .expect_metric("nfmin", "nfmin_db", ("600 MHz", "1800 MHz"), "<=", "1.5 dB")
        .expect_metric("msg", "msg_db", ("600 MHz", "1800 MHz"), ">=", "10 dB")
        .with_forensics(check_causality=False)
    )
    rep = dsl.verify(bfu_skrf)
    assert rep.assert_pass().exit_code == 0

    yml_path = dsl.save(tmp_path / "bfu_dsl.yaml")
    assert yml_path.exists()
    assert "nfmin_db" in dsl.to_yaml()

    bad = (
        Contract("Impossible NF")
        .active(num_ports=2)
        .expect_metric("nfmin", "nfmin_db", ("600 MHz", "1800 MHz"), "<=", "0.2 dB")
        .with_forensics(check_causality=False)
        .verify(bfu_skrf)
    )
    with pytest.raises(AssertionError, match="nfmin"):
        bad.assert_pass()


def test_cli_diagnose_real_world_and_interactive_html_dashboard(tmp_path: Path) -> None:
    html_out = tmp_path / "bfu_xray.html"
    res = runner.invoke(
        app,
        [
            "diagnose",
            str(DATASET_DIR / "BFU520_05V0_010mA_NF_SP.s2p"),
            "--origin",
            "vna_measurement",
            "--json",
            "--html",
            str(html_out),
        ],
    )
    assert res.exit_code == 0
    payload = json.loads(res.stdout)
    assert payload["metadata"]["has_noise"] is True
    assert payload["metadata"]["detected_active"] is True
    assert payload["metadata"]["active_summary"]["nfmin_min_db"] > 0.5

    html_text = html_out.read_text(encoding="utf-8")
    assert "Smith Chart" in html_text
    assert "TDR Impedance" in html_text
    assert "filterRows(" in html_text
    assert "http://" not in html_text and "https://" not in html_text

    res_ms = runner.invoke(
        app,
        [
            "diagnose",
            str(DATASET_DIR / "dut_microstrip_3cm.s2p"),
            "--origin",
            "vna_measurement",
        ],
    )
    assert res_ms.exit_code == 0
    assert "TDR" in res_ms.stdout


def test_cli_diff_reports_and_regression_exit_code(tmp_path: Path) -> None:
    r_base = ContractReport(
        contract_name="BPF",
        overall_status=CheckStatus.PASS,
        exit_code=0,
        corner_yield=1.0,
        forensics_clean=True,
        results=[
            CheckResult(
                rule_id="passband_il",
                category="spec",
                tier=VerdictTier.SPEC_ASSERTION,
                status=CheckStatus.PASS,
                margin=1.2,
                worst_freq_hz=3.5e9,
            )
        ],
    )
    r_head = ContractReport(
        contract_name="BPF",
        overall_status=CheckStatus.FAIL,
        exit_code=1,
        corner_yield=0.75,
        forensics_clean=True,
        results=[
            CheckResult(
                rule_id="passband_il",
                category="spec",
                tier=VerdictTier.SPEC_ASSERTION,
                status=CheckStatus.FAIL,
                margin=-0.6,
                worst_freq_hz=3.58e9,
            )
        ],
    )
    bp = tmp_path / "base.json"
    hp = tmp_path / "head.json"
    bp.write_text(r_base.model_dump_json(), encoding="utf-8")
    hp.write_text(r_head.model_dump_json(), encoding="utf-8")

    res = runner.invoke(app, ["diff-reports", str(bp), str(hp), "--markdown"])
    assert res.exit_code == 1
    assert "REGRESSED" in res.stdout
    assert "100.0% -> 75.0%" in res.stdout


def test_cli_mutate_task_all_prototypes_pass_validate_suite(tmp_path: Path) -> None:
    for proto in ("bandpass_filter", "matching_rc", "small_antenna", "lna_stage"):
        out_dir = tmp_path / proto
        res = runner.invoke(
            app,
            ["mutate-task", proto, "--count", "3", "--seed", "77", "--out-dir", str(out_dir)],
        )
        assert res.exit_code == 0, f"{proto}: {res.stdout} {res.stderr}"
        assert len(list(out_dir.glob("*.yaml"))) == 3
        val = runner.invoke(app, ["validate-suite", str(out_dir)])
        assert val.exit_code == 0, f"validate-suite failed on {proto}: {val.stdout}"


def test_mcp_v03_artifact_origin_arbitrate_and_read_only(tmp_path: Path) -> None:
    freqs = np.linspace(2e9, 5e9, 41)
    w = 2.0 * np.pi * freqs
    s1 = np.zeros((41, 2, 2), dtype=np.complex128)
    s1[:, 1, 0] = s1[:, 0, 1] = 0.85 * np.exp(-1j * w * 0.2e-9)
    p1 = write_touchstone(
        NetworkData(freq_hz=freqs, s=s1, z0=np.array([50.0, 50.0], dtype=np.complex128)),
        tmp_path / "pri.s2p",
    )
    # 2 ps port-2 offset + polarity flip
    pol = np.diag([1.0, -1.0])
    s2 = np.empty_like(s1)
    for k in range(freqs.size):
        ph = np.diag([1.0, np.exp(1j * w[k] * 2e-12)])
        s2[k] = ph @ pol @ s1[k] @ pol @ ph
    p2 = write_touchstone(
        NetworkData(freq_hz=freqs, s=s2, z0=np.array([50.0, 50.0], dtype=np.complex128)),
        tmp_path / "sec.s2p",
    )

    before = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(tmp_path.iterdir())
    }
    audit = rf_audit_sparam(str(p1), artifact_origin="vna_measurement")
    assert audit["artifact_origin"] == "vna_measurement"
    assert audit["is_error"] is False
    arb = rf_diff_sparams(str(p1), str(p2), arbitrate=True)
    assert arb["details"]["diagnostic_code"] == "PORT_REFERENCE_OFFSET_OR_FLIP"
    assert arb["is_error"] is True
    after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(tmp_path.iterdir())}
    assert after == before
