"""Comprehensive regression tests for rfauto-contract v1.4.0 (C-120CT-RFEXAM)."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from rfauto_contract import __version__
from rfauto_contract.bounds.stability_circles import (
    compute_b1_factor,
    compute_stability_analysis,
)
from rfauto_contract.checks.causality import check_causality
from rfauto_contract.checks.forensics import check_passivity, check_reciprocity
from rfauto_contract.checks.metrics import create_default_metric_registry
from rfauto_contract.checks.time_domain import (
    check_tdr_profile,
    compute_tdr_profile,
    localize_tdr_fault,
)
from rfauto_contract.checks.uncertainty import propagate_sparam_uncertainty_margin
from rfauto_contract.core.enums import CheckStatus
from rfauto_contract.core.models import ContractSpec, NetworkData
from rfauto_contract.engine.runner import ContractRunner
from rfauto_contract.forensics.fault_injector import (
    SUPPORTED_FAULTS,
    inject_fault,
    inject_fault_file,
    write_touchstone_file,
)
from rfauto_contract.integrations import mcp_server
from rfauto_contract.integrations.cli import app
from rfauto_contract.io.touchstone import load_touchstone
from rfauto_contract.services.batch_verify import verify_network_batch
from rfauto_contract.services.diagnosis import diagnose_network
from rfauto_contract.services.feasibility import compute_feasibility_map

runner = CliRunner()


def _make_clean_2p(n_freqs: int = 81, delay_ps: float = 100.0) -> NetworkData:
    freqs = np.linspace(0.05e9, 10.0e9, n_freqs)
    tau = delay_ps * 1e-12
    s = np.zeros((n_freqs, 2, 2), dtype=np.complex128)
    thru = 0.92 * np.exp(-1j * 2.0 * math.pi * freqs * tau)
    s[:, 1, 0] = thru
    s[:, 0, 1] = thru
    s[:, 0, 0] = 0.05 * np.exp(-1j * 2.0 * math.pi * freqs * 0.5 * tau)
    s[:, 1, 1] = s[:, 0, 0]
    return NetworkData(
        freq_hz=freqs,
        s=s,
        z0=np.array([50.0, 50.0], dtype=np.complex128),
        name="clean_thru_2p",
    )


def _make_clean_4p(n_freqs: int = 41) -> NetworkData:
    freqs = np.linspace(0.1e9, 10.0e9, n_freqs)
    s = np.zeros((n_freqs, 4, 4), dtype=np.complex128)
    thru = 0.9 * np.exp(-1j * 2.0 * math.pi * freqs * 80e-12)
    s[:, 2, 0] = thru
    s[:, 0, 2] = thru
    s[:, 3, 1] = thru
    s[:, 1, 3] = thru
    return NetworkData(
        freq_hz=freqs,
        s=s,
        z0=np.full(4, 50.0, dtype=np.complex128),
        name="clean_diff_4p",
    )


def test_v120_version_and_skill_mirror() -> None:
    assert __version__ == "1.10.0"
    root = Path(__file__).resolve().parents[2]
    s1 = (root / "skills" / "rfauto-contract" / "SKILL.md").read_bytes()
    s2 = (root / ".agents" / "skills" / "rfauto-contract" / "SKILL.md").read_bytes()
    assert hashlib.sha256(s1).hexdigest() == hashlib.sha256(s2).hexdigest()


@pytest.mark.parametrize("fault_type", SUPPORTED_FAULTS)
def test_idea32_fault_injector_all_8_faults_and_manifest(
    tmp_path: Path, fault_type: str
) -> None:
    net = _make_clean_4p() if fault_type == "mixed_mode_ref_mismatch" else _make_clean_2p()
    ext = ".s4p" if net.n_ports == 4 else ".s2p"
    src = write_touchstone_file(net, tmp_path / f"src{ext}")
    src_sha_before = hashlib.sha256(src.read_bytes()).hexdigest()

    out_a = tmp_path / f"fault_a_{fault_type}{ext}"
    man_a = tmp_path / f"manifest_a_{fault_type}.json"
    m_doc = inject_fault_file(src, fault_type, out_a, manifest_path=man_a, seed=123)

    # Source must be completely untouched.
    assert hashlib.sha256(src.read_bytes()).hexdigest() == src_sha_before
    assert out_a.is_file() and man_a.is_file()
    assert m_doc["fault_type"] == fault_type
    assert m_doc["seed"] == 123
    assert m_doc["source_sha256"] == src_sha_before
    assert m_doc["output_sha256"] == hashlib.sha256(out_a.read_bytes()).hexdigest()
    assert isinstance(m_doc["expected_flags"], list) and len(m_doc["expected_flags"]) >= 1
    json.dumps(m_doc, allow_nan=False)

    # Deterministic repeatability for identical seed.
    out_b = tmp_path / f"fault_b_{fault_type}{ext}"
    m_doc_b = inject_fault_file(src, fault_type, out_b, seed=123)
    assert m_doc_b["output_sha256"] == m_doc["output_sha256"]

    # Loaded faulted file triggers expected forensic detector.
    if fault_type == "mixed_mode_ref_mismatch":
        from rfauto_contract.io.touchstone21 import TouchstoneConsistencyWarning

        with pytest.warns(TouchstoneConsistencyWarning):
            loaded = load_touchstone(out_a)
    else:
        loaded = load_touchstone(out_a)
    rep = diagnose_network(loaded, origin="em_simulation")
    by_id = {r.rule_id: r for r in rep.results}
    if fault_type == "non_passive":
        assert by_id["checks.forensics.passivity"].status == CheckStatus.FAIL
        assert rep.metadata["detected_active"] is False
        codes = [c["code"] for c in rep.metadata["root_causes"]]
        assert "PASSIVITY_UNCONVERGED_MESH" in codes
        assert "ACTIVE_DEVICE_GAIN_EXPECTED" not in codes
    elif fault_type == "reciprocity_break":
        assert by_id["checks.forensics.reciprocity"].status == CheckStatus.FAIL
    elif fault_type == "mixed_mode_ref_mismatch":
        assert rep.forensics_clean is False
        assert by_id["checks.forensics.reference_consistency"].status == CheckStatus.FAIL
        codes = [c["code"] for c in rep.metadata["root_causes"]]
        assert "MIXED_MODE_REFERENCE_MISMATCH" in codes
    elif fault_type == "fixture_deembed_error":
        from rfauto_contract.checks.fixture_forensics import check_deembed_quality

        fx_over = check_deembed_quality(loaded)
        assert fx_over.details["classification"] == "FIXTURE_OVER_DEEMBED"
        # Also verify mode="under" via exact Redheffer cascade stays passive & flags launch step.
        under_net = inject_fault(
            _make_clean_2p(), "fixture_deembed_error", params={"mode": "under", "delay_ps": 120.0}
        ).network
        assert check_passivity(under_net).status == CheckStatus.PASS
        fx_under = check_deembed_quality(under_net)
        assert fx_under.details["classification"] == "FIXTURE_UNDER_DEEMBED"
    elif fault_type == "active_device_disguise":
        assert rep.metadata["detected_active"] is True
        codes = [c["code"] for c in rep.metadata["root_causes"]]
        assert "ACTIVE_DEVICE_GAIN_EXPECTED" in codes
        assert "PASSIVITY_UNCONVERGED_MESH" not in codes
    elif fault_type == "invalid_noise_data":
        assert by_id["checks.forensics.noise_integrity"].status == CheckStatus.FAIL
    elif fault_type == "undersampling_aliasing":
        assert by_id["checks.undersampling"].status in (CheckStatus.WARN, CheckStatus.FAIL)
    elif fault_type == "non_causal":
        assert by_id["checks.tdr"].status == CheckStatus.WARN or by_id[
            "checks.causality"
        ].status in (CheckStatus.WARN, CheckStatus.FAIL)


def test_idea34_vna_ripple_distinct_from_active_and_mesh() -> None:
    net = _make_clean_2p()
    vna_net = inject_fault(net, "non_passive", params={"excess": 0.02}).network
    rep_vna = diagnose_network(vna_net, origin="vna_measurement")
    assert rep_vna.metadata["detected_active"] is False
    codes = [c["code"] for c in rep_vna.metadata["root_causes"]]
    assert "PASSIVITY_VNA_RIPPLE" in codes


def test_idea32_fault_injector_refuses_overwrite_and_cli_mcp(tmp_path: Path) -> None:
    net = _make_clean_2p()
    src = write_touchstone_file(net, tmp_path / "src.s2p")
    with pytest.raises(ValueError, match="Refusing to overwrite"):
        inject_fault_file(src, "non_passive", src)

    out = tmp_path / "injected.s2p"
    manifest = tmp_path / "injected.json"
    cli_res = runner.invoke(
        app,
        [
            "inject-fault",
            str(src),
            "--fault",
            "reciprocity_break",
            "--out",
            str(out),
            "--manifest",
            str(manifest),
            "--param",
            "delta=0.12",
            "--json",
        ],
    )
    assert cli_res.exit_code == 0, cli_res.output
    doc = json.loads(cli_res.stdout)
    assert doc["fault_type"] == "reciprocity_break"
    assert doc["params"]["delta"] == 0.12

    out2 = tmp_path / "mcp_injected.s2p"
    mcp_res = mcp_server.rf_inject_fault(str(src), "non_passive", str(out2), seed=7)
    assert mcp_res["is_error"] is False and mcp_res["fault_type"] == "non_passive"


def test_idea87_stability_analysis_cli_mcp_and_metric(tmp_path: Path) -> None:
    net_act = inject_fault(_make_clean_2p(), "active_device_disguise").network
    stab = compute_stability_analysis(net_act)
    assert stab["n_ports"] == 2
    assert stab["unconditionally_stable"] is True
    assert stab["summary"]["min_k"] > 1.0
    assert stab["summary"]["min_b1"] > 0.0
    assert stab["summary"]["min_mu1"] > 1.0
    assert stab["summary"]["min_mu2"] > 1.0
    assert stab["summary"]["max_mag_db"] > 0.0
    assert "source" in stab["worst_stability_circles"]
    assert "load" in stab["worst_stability_circles"]

    # Check stability_b1 metric directly
    b1_vals = compute_b1_factor(net_act.s)
    assert float(np.min(b1_vals)) > 0.0
    m_reg = create_default_metric_registry()
    assert m_reg.get("stability_b1") is not None
    assert len(m_reg.list_metrics()) == 29

    # Multi-port passive sufficiency
    stab_4p = compute_stability_analysis(_make_clean_4p())
    assert stab_4p["n_ports"] == 4
    assert stab_4p["sufficient_passive_stable"] is True

    # CLI & MCP wiring
    p_act = write_touchstone_file(net_act, tmp_path / "lna.s2p")
    cli_res = runner.invoke(app, ["stability", str(p_act), "--json"])
    assert cli_res.exit_code == 0, cli_res.output
    cli_doc = json.loads(cli_res.stdout)
    assert cli_doc["unconditionally_stable"] is True

    mcp_res = mcp_server.rf_analyze_stability(str(p_act), require_unconditional=True)
    assert mcp_res["is_error"] is False and mcp_res["status"] == "PASS"

    diag_res = runner.invoke(app, ["diagnose", str(p_act), "--stability", "--json"])
    assert diag_res.exit_code == 0, diag_res.output
    diag_doc = json.loads(diag_res.stdout)
    assert "stability_analysis" in diag_doc["metadata"]


def test_idea88_tdr_mm_localization_and_cli(tmp_path: Path) -> None:
    # Synthesize a single open reflection after 200 ps one-way delay (400 ps round-trip)
    # on a line with eps_eff = 4.0 -> v_p = c0 / 2 -> d = 0.2e-9 * 1.49896e8 = 29.979 mm.
    freqs = np.linspace(0.05e9, 20.0e9, 401)
    tau_rt = 400e-12
    s = np.zeros((freqs.size, 1, 1), dtype=np.complex128)
    s[:, 0, 0] = 0.90 * np.exp(-1j * 2.0 * math.pi * freqs * tau_rt)
    net = NetworkData(freq_hz=freqs, s=s, z0=np.array([50.0 + 0j]), name="open_line")

    prof = compute_tdr_profile(net, port=1, z_ref=50.0)
    loc = localize_tdr_fault(prof, z_ref=50.0, eps_eff=4.0)
    assert loc["polarity"] == "open"
    dist_mm = float(loc["distance_mm"])  # type: ignore[arg-type]
    assert abs(dist_mm - 29.98) < 2.0

    # Short reflection flips polarity
    s_short = -s
    net_short = NetworkData(freq_hz=freqs, s=s_short, z0=np.array([50.0 + 0j]))
    loc_s = localize_tdr_fault(compute_tdr_profile(net_short, port=1), z_ref=50.0, eps_eff=4.0)
    assert loc_s["polarity"] == "short"

    p_open = write_touchstone_file(net, tmp_path / "open.s1p")
    cli_tdr = runner.invoke(app, ["tdr", str(p_open), "--eps-eff", "4.0", "--json"])
    assert cli_tdr.exit_code == 0, cli_tdr.output
    tdr_doc = json.loads(cli_tdr.stdout)
    assert tdr_doc["details"]["fault_localization"]["distance_mm"] is not None
    assert check_tdr_profile(net, eps_eff=4.0).details["fault_localization"]["polarity"] == "open"


def test_idea89_muc_minimal_relaxations() -> None:
    # Force Cohn insertion-loss conflict against aggressive loss budget.
    feas = compute_feasibility_map(f_ghz=3.5, bw_frac=0.04, er=4.4, loss_budget_db=0.4)
    rel = feas["minimal_relaxations"]
    assert isinstance(rel, list) and len(rel) >= 2
    assert any(r["kind"] == "single" and "loss_budget_db" in r["changes"] for r in rel)
    assert any(r["kind"] == "pair" for r in rel)

    # ContractRunner MUC on failing bound rules.
    spec = ContractSpec.model_validate(
        {
            "schema_version": "0.1",
            "name": "Impossible Bounds",
            "device": {"passive": True, "reciprocal": True, "num_ports": 2},
            "bounds": {
                "lossless_reciprocal_3port": {
                    "lossless_ideal": True,
                    "all_ports_matched": True,
                }
            },
        }
    )
    # 3-port bound requires num_ports=3
    spec3 = spec.model_copy(
        update={"device": spec.device.model_copy(update={"num_ports": 3})}
    )
    rep = ContractRunner().run_in_memory(spec3, bounds_only=True)
    assert rep.exit_code == 2
    assert "minimal_relaxations" in rep.metadata
    assert len(rep.metadata["minimal_relaxations"]) >= 1


def test_idea90_per_port_and_per_mode_blame_attribution() -> None:
    # 4-port differential network with energy violation on ports 1 & 2 (pair 1).
    net_4p = _make_clean_4p()
    s_bad = net_4p.s.copy()
    # Inject passivity gain strictly in differential mode of ports 1-2.
    s_bad[20, 0, 0] = 0.7
    s_bad[20, 1, 1] = 0.7
    s_bad[20, 0, 1] = -0.7
    s_bad[20, 1, 0] = -0.7
    r_pas = check_passivity(NetworkData(freq_hz=net_4p.freq_hz, s=s_bad, z0=net_4p.z0))
    assert r_pas.status == CheckStatus.FAIL
    blame_p = r_pas.details["blame_attribution"]
    assert blame_p["dominant_input_port"] in (1, 2)
    assert blame_p["per_mode"]["DD"]["sigma_max"] > 1.0
    assert blame_p["dominant_mode"] == "DD"

    # Reciprocity break on pair (3, 4)
    s_nr = net_4p.s.copy()
    s_nr[10, 2, 3] = 0.3j
    s_nr[10, 3, 2] = -0.3j
    r_rec = check_reciprocity(NetworkData(freq_hz=net_4p.freq_hz, s=s_nr, z0=net_4p.z0))
    assert r_rec.status == CheckStatus.FAIL
    blame_r = r_rec.details["blame_attribution"]
    assert blame_r["dominant_pair"] == [3, 4]
    assert "DD" in blame_r["per_mode"] and "CC" in blame_r["per_mode"]


def test_idea35_gum_sparam_uncertainty_classification() -> None:
    # |S| = 0.1 (-20.0 dB), limit <= -18.0 dB -> margin = +2.0 dB
    res_pass = propagate_sparam_uncertainty_margin(
        0.1 + 0j, -18.0, op="<=", metric="s_db", u_mag=0.002
    )
    assert res_pass["classification"] == "PASS"

    # Large u_mag makes interval overlap -18 dB -> UNCERTAIN
    res_unc = propagate_sparam_uncertainty_margin(
        0.1 + 0j, -18.0, op="<=", metric="s_db", u_mag=0.02
    )
    assert res_unc["classification"] == "UNCERTAIN"

    # |S| = 0.2 (-13.98 dB) vs -18.0 dB with small u_mag -> FAIL
    res_fail = propagate_sparam_uncertainty_margin(
        0.2 + 0j, -18.0, op="<=", metric="s_db", u_mag=0.001
    )
    assert res_fail["classification"] == "FAIL"

    # Covariance matrix propagation on phase
    res_cov = propagate_sparam_uncertainty_margin(
        0.5 + 0.5j, 45.0, op="<=", metric="s_phase_deg", cov_ri=[[1e-4, 0.0], [0.0, 1e-4]]
    )
    assert res_cov["classification"] == "UNCERTAIN"

    # ContractRunner integration with spec.uncertainty={u_mag: ...}
    net = _make_clean_2p()
    spec = ContractSpec.model_validate(
        {
            "schema_version": "0.1",
            "name": "VNA GUM Test",
            "device": {"passive": True, "reciprocal": True, "num_ports": 2},
            "specs": [
                {
                    "id": "rl_spec",
                    "metric": "s_db",
                    "port_out": 1,
                    "port_in": 1,
                    "band": ["1 GHz", "5 GHz"],
                    "op": "<=",
                    "limit": "-25 dB",
                }
            ],
            "uncertainty": {"u_mag": 0.015, "confidence_level": 0.95},
        }
    )
    rep = ContractRunner().run_in_memory(spec, nominal=net)
    gum_results = [r for r in rep.results if r.rule_id.startswith("checks.uncertainty.sparam.")]
    assert len(gum_results) == 1
    assert gum_results[0].details["gum_classification"] in ("PASS", "UNCERTAIN", "FAIL")


def test_idea36_stateless_batch_verify_api_cli_mcp(tmp_path: Path) -> None:
    clean = _make_clean_2p()
    bad = inject_fault(clean, "reciprocity_break").network
    verdicts = verify_network_batch(
        [clean, bad, {"freq_hz": clean.freq_hz, "s": clean.s}],
        eps_eff=3.5,
        include_stability=True,
    )
    assert len(verdicts) == 3
    assert verdicts[0]["ok"] is True
    assert verdicts[1]["forensics_clean"] is False
    assert verdicts[2]["ok"] is True
    assert "stability" in verdicts[0] and "tdr_localization" in verdicts[0]
    json.dumps(verdicts, allow_nan=False)

    p1 = write_touchstone_file(clean, tmp_path / "clean.s2p")
    p2 = write_touchstone_file(bad, tmp_path / "bad.s2p")
    cli_bv = runner.invoke(app, ["batch-verify", str(p1), str(p2), "--stability", "--json"])
    assert cli_bv.exit_code == 1, cli_bv.output
    bv_doc = json.loads(cli_bv.stdout)
    assert bv_doc["count"] == 2 and bv_doc["passed"] == 1 and bv_doc["failed"] == 1
    assert bv_doc["verdicts"][1]["status"] == "FAIL"
    assert bv_doc["verdicts"][1]["forensics_clean"] is False

    mcp_bv = mcp_server.rf_verify_batch([str(p1), str(p2)], eps_eff=3.5)
    assert mcp_bv["count"] == 2 and mcp_bv["verdicts"][0]["ok"] is True


def test_idea33_band_limited_causality_diagnostics() -> None:
    # Narrow bandpass sweep (28.0 - 28.5 GHz) triggers OUT_OF_SCOPE with rich diagnostics.
    freqs = np.linspace(28.0e9, 28.5e9, 41)
    s = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s[:, 1, 0] = 0.85 * np.exp(-1j * 2.0 * math.pi * freqs * 50e-12)
    s[:, 0, 1] = s[:, 1, 0]
    res = check_causality(NetworkData(freq_hz=freqs, s=s, z0=np.array([50.0, 50.0])))
    assert res.status == CheckStatus.OUT_OF_SCOPE
    assert res.details["reason_code"] == "BANDWIDTH_TOO_NARROW_FOR_CAUSALITY"
    assert 0.0 < res.details["coverage_ratio"] < 1.0
    assert res.details["dc_gap_ratio"] > 0.9
    assert res.details["dominant_truncation_source"] == "low_frequency_dc_gap"
    assert "explanation" in res.details and res.remediation_hint
