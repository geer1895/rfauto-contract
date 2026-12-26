"""Regression tests for rfauto-contract v1.4.1 real-world feedback fixes."""

from __future__ import annotations

import codecs
import json
import math
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from rfauto_contract import __version__
from rfauto_contract.benchmark.scoring import score_runs_dir
from rfauto_contract.bounds.cavity_q import CavityQFactorRule
from rfauto_contract.bounds.power_breakdown import PowerHandlingBreakdownRule
from rfauto_contract.bounds.waveguide_cutoff import WaveguideCutoffRule
from rfauto_contract.checks.cam_signoff import CamSignoffManifest, evaluate_cam_signoff
from rfauto_contract.checks.filter_forensics import audit_filter_network
from rfauto_contract.checks.fixture_forensics import (
    check_deembed_quality,
    check_fixture_1x_reflect,
    check_fixture_2x_thru,
    check_fixture_4n,
    check_trl_kit,
    check_vna_12term_error_box,
)
from rfauto_contract.checks.large_signal_forensics import audit_large_signal_file
from rfauto_contract.checks.si_pi_channel import (
    SiPiChannelSpec,
    evaluate_si_pi_channel,
    parse_spice_subckt_to_network,
)
from rfauto_contract.checks.undersampling import check_undersampling
from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import ContractSpec, DeviceCapabilities, NetworkData
from rfauto_contract.core.text_io import decode_text_bytes, read_text_auto
from rfauto_contract.engine.runner import ContractRunner, diff_networks
from rfauto_contract.integrations.cli import app
from rfauto_contract.integrations.mcp_server import rf_inspect_rfpack
from rfauto_contract.io.citifile import load_citifile
from rfauto_contract.io.contract_loader import ContractLoadError, load_contract
from rfauto_contract.io.mdif import load_mdif
from rfauto_contract.io.rfpack import export_rfpack
from rfauto_contract.io.touchstone import TouchstoneLoadError, load_touchstone, write_touchstone
from rfauto_contract.reporters.markdown_pr import render_diff_markdown
from rfauto_contract.services.budget import load_budget_file

_RUNNER = CliRunner()


def _make_line(
    freqs: np.ndarray,
    *,
    delay_s: float = 100e-12,
    atten: float = 0.95,
    s11: complex | float = 0.0,
    s22: complex | float = 0.0,
) -> NetworkData:
    s = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    t = atten * np.exp(-1j * 2.0 * math.pi * freqs * delay_s)
    s[:, 0, 0] = s11
    s[:, 1, 1] = s22
    s[:, 1, 0] = t
    s[:, 0, 1] = t
    return NetworkData(freq_hz=freqs, s=s, z0=np.full(2, 50.0 + 0j), name="line")


def _encode_utf16_le_bom(text: str) -> bytes:
    return codecs.BOM_UTF16_LE + text.encode("utf-16-le")


def test_version_141() -> None:
    assert __version__ == "1.4.2"


def test_text_io_bom_and_multi_format_utf16_le(tmp_path: Path) -> None:
    sample = "hello αβγ"
    assert decode_text_bytes(codecs.BOM_UTF32_LE + sample.encode("utf-32-le")) == sample
    assert decode_text_bytes(codecs.BOM_UTF32_BE + sample.encode("utf-32-be")) == sample
    assert decode_text_bytes(codecs.BOM_UTF16_LE + sample.encode("utf-16-le")) == sample
    assert decode_text_bytes(codecs.BOM_UTF16_BE + sample.encode("utf-16-be")) == sample
    assert decode_text_bytes(codecs.BOM_UTF8 + sample.encode("utf-8")) == sample
    assert decode_text_bytes(sample.encode("utf-8")) == sample

    p_txt = tmp_path / "sample.txt"
    p_txt.write_bytes(_encode_utf16_le_bom(sample))
    assert read_text_auto(p_txt) == sample

    # YAML contract in UTF-16 LE BOM
    c_path = tmp_path / "utf16.yaml"
    c_path.write_bytes(
        _encode_utf16_le_bom(
            'schema_version: "0.1"\nname: "UTF16 Contract"\n'
            "device:\n  passive: true\n  reciprocal: true\n  num_ports: 2\n"
        )
    )
    loaded = load_contract(c_path)
    assert loaded.spec.name == "UTF16 Contract"

    # Bad UTF-8 bytes in YAML contract raise ContractLoadError cleanly
    c_bad = tmp_path / "bad.yaml"
    c_bad.write_bytes(b"\xff\xfe\x00")
    with pytest.raises(ContractLoadError):
        load_contract(c_bad)

    # Touchstone 1.0 in UTF-16 LE BOM
    s2p = tmp_path / "line16.s2p"
    s2p.write_bytes(
        _encode_utf16_le_bom(
            "! UTF-16 Touchstone\n"
            "# GHz S RI R 50\n"
            "1.0 0.0 0.0 0.9 0.0 0.9 0.0 0.0 0.0\n"
            "2.0 0.0 0.0 0.88 0.0 0.88 0.0 0.0 0.0\n"
        )
    )
    net1 = load_touchstone(s2p)
    assert net1.n_ports == 2 and net1.n_freqs == 2

    # Touchstone 2.1 in UTF-16 LE BOM
    ts21 = tmp_path / "line21.ts"
    ts21.write_bytes(
        _encode_utf16_le_bom(
            "[Version] 2.1\n"
            "# GHz S RI R 50\n"
            "[Number of Ports] 2\n"
            "[Two-Port Data Order] 21_12\n"
            "[Number of Frequencies] 2\n"
            "[Network Data]\n"
            "1.0 0.0 0.0 0.9 0.0 0.9 0.0 0.0 0.0\n"
            "2.0 0.0 0.0 0.85 0.0 0.85 0.0 0.0 0.0\n"
            "[End]\n"
        )
    )
    net21 = load_touchstone(ts21)
    assert net21.n_ports == 2 and net21.n_freqs == 2

    # Bad bytes in TS 2.1 wrap UnicodeDecodeError in TouchstoneLoadError
    ts21_bad = tmp_path / "bad21.ts"
    ts21_bad.write_bytes(b"\x80\x81\x82")
    with pytest.raises(TouchstoneLoadError):
        load_touchstone(ts21_bad)

    # CITIFILE in UTF-16 LE BOM
    cti = tmp_path / "test.cti"
    cti.write_bytes(
        _encode_utf16_le_bom(
            "CITIFILE A.01.00\n"
            "NAME test\n"
            "VAR FREQ MAG 2\n"
            "DATA S[1,1] RI\n"
            "VAR_LIST_BEGIN\n1e9\n2e9\nVAR_LIST_END\n"
            "BEGIN\n0.1,0.0\n0.2,0.0\nEND\n"
        )
    )
    assert load_citifile(cti).n_freqs == 2

    # MDIF in UTF-16 LE BOM
    mdf = tmp_path / "test.mdf"
    mdf.write_bytes(
        _encode_utf16_le_bom(
            "# GHZ S RI R 50\n"
            "VAR x(real) = 1.0\n"
            "BEGIN b0\n"
            "% f S[1,1](complex)\n"
            "1.0 0.1 0.0\n"
            "2.0 0.2 0.0\n"
            "END\n"
        )
    )
    assert len(load_mdif(mdf).blocks) == 1

    # Link budget YAML in UTF-16 LE BOM
    b_path = tmp_path / "budget16.yaml"
    b_path.write_bytes(
        _encode_utf16_le_bom(
            'schema_version: "0.1"\nname: "B16"\n'
            "stages:\n  - name: pad\n    kind: attenuator\n    loss_db: 3.0\n"
        )
    )
    assert load_budget_file(b_path).name == "B16"

    # IPC-D-356A in UTF-16 LE BOM
    d356 = tmp_path / "board16.d356"
    line_rec = "327" + "RF_IN".ljust(14) + "   " + "J1".ljust(6) + " " + "1".ljust(4) + "X0100Y0200"
    d356.write_bytes(_encode_utf16_le_bom(line_rec + "\n999\n"))
    cam_rep = evaluate_cam_signoff(
        CamSignoffManifest.model_validate(
            {
                "design_name": "utf16_cam",
                "lvs": {"expected_nets": {"RF_IN": ["J1.1"]}},
            }
        ),
        ipc356_path=d356,
    )
    assert cam_rep["overall_status"] == "PASS"

    # SPICE .subckt in UTF-16 LE BOM
    sp_path = tmp_path / "rc16.subckt"
    sp_path.write_bytes(
        _encode_utf16_le_bom(
            ".subckt rc16 p1 p2 0\nR1 p1 p2 10\nC1 p2 0 0.1p\n.ends rc16\n"
        )
    )
    sp_net = parse_spice_subckt_to_network(sp_path, freq_hz=np.linspace(1e8, 2e9, 11))
    assert sp_net.n_ports == 2 and sp_net.is_finite

    # Large-signal JSON in UTF-16 LE BOM
    lp_path = tmp_path / "lp16.json"
    lp_path.write_bytes(
        _encode_utf16_le_bom(
            json.dumps(
                {
                    "z0_ohm": 50.0,
                    "states": [
                        {
                            "freq_ghz": 3.5,
                            "gamma_l": [0.2, 0.1],
                            "pin_w": 0.1,
                            "pout_w": 1.0,
                            "pdc_w": 2.0,
                            "drain_eff_pct": 50.0,
                        }
                    ],
                }
            )
        )
    )
    assert audit_large_signal_file(lp_path)["status"] == "PASS"

    # Benchmark scoring JSON in UTF-16 LE BOM
    runs_dir = tmp_path / "runs16"
    runs_dir.mkdir()
    (runs_dir / "r1.json").write_bytes(
        _encode_utf16_le_bom(
            json.dumps(
                {
                    "model": "m",
                    "task_id": "t1",
                    "report": {
                        "contract_name": "c1",
                        "overall_status": "PASS",
                        "exit_code": 0,
                        "forensics_clean": True,
                    },
                }
            )
        )
    )
    assert score_runs_dir(runs_dir)["total_runs"] == 1

    # CLI _load_json_dict & array-scan --positions in UTF-16 LE BOM
    pos_path = tmp_path / "pos16.json"
    pos_path.write_bytes(_encode_utf16_le_bom(json.dumps([[0.0, 0.0], [0.015, 0.0]])))
    arr_s2p = write_touchstone(
        _make_line(np.linspace(2e9, 4e9, 11), atten=0.1, s11=0.05, s22=0.05),
        tmp_path / "arr.s2p",
    )
    cli_arr = _RUNNER.invoke(
        app, ["array-scan", str(arr_s2p), "--positions", str(pos_path), "--json"]
    )
    assert cli_arr.exit_code == 0, cli_arr.output


def test_fixture_2x_thru_short_and_4p_propagation() -> None:
    freqs = np.linspace(0.0, 20e9, 101)
    # Symmetric short 2x-thru must FAIL, never CLEAN/PASS
    short_net = _make_line(freqs, delay_s=0.0, atten=0.0, s11=-0.98, s22=-0.98)
    r_short = check_fixture_2x_thru(short_net)
    assert r_short.status == CheckStatus.FAIL
    assert r_short.tier == VerdictTier.CONDITIONAL_BOUND
    assert r_short.details["classification"] == "FIXTURE_SHORT_OR_OPEN"
    assert "fault_localization_port2" in r_short.details
    assert r_short.details["median_s21_db"] < -10.0

    # Low |S21| only (matched attenuator) -> FIXTURE_THRU_FAULT / FAIL
    low_thru = _make_line(freqs, delay_s=50e-12, atten=0.1, s11=0.0, s22=0.0)
    r_low = check_fixture_2x_thru(low_thru)
    assert r_low.status == CheckStatus.FAIL
    assert r_low.details["classification"] == "FIXTURE_THRU_FAULT"

    # 4-port differential propagation of DD FAIL
    s4 = np.zeros((freqs.size, 4, 4), dtype=np.complex128)
    for k in range(4):
        s4[:, k, k] = -0.95
    net4 = NetworkData(freq_hz=freqs, s=s4, z0=np.full(4, 50.0 + 0j), name="4p_short")
    r4 = check_fixture_2x_thru(net4)
    assert r4.status == CheckStatus.FAIL


def test_fixture_1x_reflect_4n_deembed_trl_and_vna12term() -> None:
    freqs = np.linspace(0.5e9, 20e9, 61)
    # 1x-reflect matched load -> FAIL
    matched = NetworkData(
        freq_hz=freqs,
        s=np.full((freqs.size, 1, 1), 0.05 + 0j, dtype=np.complex128),
        z0=np.array([50.0 + 0j]),
    )
    r_m = check_fixture_1x_reflect(matched)
    assert r_m.status == CheckStatus.FAIL
    assert r_m.details["classification"] == "FIXTURE_LOW_REFLECTIVITY"

    # 1x-reflect phase sign mismatch stays WARN
    short_s11 = -0.9 * np.exp(-1j * 2.0 * math.pi * freqs * 100e-12)
    r_ph = check_fixture_1x_reflect(
        NetworkData(freq_hz=freqs, s=short_s11[:, None, None], z0=np.array([50.0 + 0j])),
        fixture_kind="open",
    )
    assert r_ph.status == CheckStatus.WARN
    assert r_ph.details["classification"] == "FIXTURE_PHASE_SIGN_MISMATCH"

    # 4N open/low SDD21 -> FAIL
    s4_open = np.zeros((freqs.size, 4, 4), dtype=np.complex128)
    for p in range(4):
        s4_open[:, p, p] = 0.95
    r_4n = check_fixture_4n(NetworkData(freq_hz=freqs, s=s4_open, z0=np.full(4, 50.0 + 0j)))
    assert r_4n.status == CheckStatus.FAIL
    assert r_4n.details["classification"] == "FIXTURE_THRU_FAULT"

    # deembed non-passive -> HARD_VIOLATION / FAIL
    np_net = _make_line(freqs, delay_s=100e-12, atten=1.2)
    r_de = check_deembed_quality(np_net)
    assert r_de.status == CheckStatus.FAIL
    assert r_de.tier == VerdictTier.HARD_VIOLATION

    # TRL non-reciprocal -> HARD_VIOLATION / FAIL
    thru_nr = _make_line(freqs, delay_s=0.0, atten=0.95)
    s_nr = thru_nr.s.copy()
    s_nr[:, 0, 1] = 0.1
    thru_nr = NetworkData(freq_hz=freqs, s=s_nr, z0=np.full(2, 50.0 + 0j))
    refl = NetworkData(
        freq_hz=freqs,
        s=np.full((freqs.size, 1, 1), -0.95 + 0j, dtype=np.complex128),
        z0=np.array([50.0 + 0j]),
    )
    line = _make_line(freqs, delay_s=25e-12, atten=0.95)
    r_trl = check_trl_kit(thru_nr, refl, line)
    assert r_trl.status == CheckStatus.FAIL
    assert r_trl.tier == VerdictTier.HARD_VIOLATION

    # TRL non-overlapping spans -> OUT_OF_SCOPE
    line_disjoint = _make_line(np.linspace(30e9, 40e9, 21), delay_s=25e-12, atten=0.95)
    r_trl_oos = check_trl_kit(_make_line(freqs, delay_s=0.0, atten=0.95), refl, line_disjoint)
    assert r_trl_oos.status == CheckStatus.OUT_OF_SCOPE

    # vna-12term NaN in e30 / tracking / trl_line_phase_deg -> HARD_VIOLATION
    base_terms = {"e00": [0.01, 0.01], "e11": [0.05, 0.05], "e22": [0.05, 0.05]}
    for bad_kw in (
        {"error_terms": {**base_terms, "e30": [1e-4, float("nan")]}},
        {"error_terms": {**base_terms, "e10e01": [1.0, float("inf")]}},
        {"error_terms": base_terms, "trl_line_phase_deg": [90.0, float("nan")]},
    ):
        r_eb = check_vna_12term_error_box(**bad_kw)
        assert r_eb.status == CheckStatus.FAIL
        assert r_eb.tier == VerdictTier.HARD_VIOLATION
        assert r_eb.details["classification"] == "ERROR_BOX_NON_FINITE"


def test_diff_statuses_thresholds_and_markdown(tmp_path: Path) -> None:
    freqs = np.linspace(1e9, 5e9, 41)
    base = _make_line(freqs, delay_s=50e-12, atten=0.95)
    cand = _make_line(freqs, delay_s=50e-12, atten=0.50)

    d_no_contract = diff_networks(base, cand)
    assert d_no_contract["has_contract"] is False
    assert d_no_contract["diverged"] is True
    assert d_no_contract["any_regression"] is False
    assert d_no_contract["diff_status"] == "DIVERGED_NO_CONTRACT"
    md = render_diff_markdown(d_no_contract)
    assert "DIVERGED (no contract)" in md
    assert "**Arbitration**" in md
    assert "**Diverged**" in md

    b_s2p = write_touchstone(base, tmp_path / "b.s2p")
    c_s2p = write_touchstone(cand, tmp_path / "c.s2p")

    r_default = _RUNNER.invoke(app, ["diff", str(b_s2p), str(c_s2p), "--json"])
    assert r_default.exit_code == 0

    r_fail_div = _RUNNER.invoke(
        app, ["diff", str(b_s2p), str(c_s2p), "--fail-on-divergence", "--json"]
    )
    assert r_fail_div.exit_code == 1

    r_thresh = _RUNNER.invoke(
        app, ["diff", str(b_s2p), str(c_s2p), "--max-delta-db", "1.0", "--json"]
    )
    assert r_thresh.exit_code == 1
    assert json.loads(r_thresh.stdout)["diff_status"] == "REGRESSED"


def test_rfpack_inspect_live_audit_and_empty_payload_oos(tmp_path: Path) -> None:
    freqs = np.linspace(1e9, 5e9, 41)
    s2p = write_touchstone(_make_line(freqs, atten=0.9), tmp_path / "ok.s2p")
    fake_pass_report = {
        "schema_version": "0.1",
        "contract_name": "stale_pass",
        "overall_status": "PASS",
        "exit_code": 0,
        "has_hard_violation": False,
        "forensics_clean": True,
        "results": [],
    }
    bundle = export_rfpack(
        tmp_path / "bad_mesh.rfpack.zip",
        s2p,
        contract_report=fake_pass_report,
        mesh_quality={"n_inverted": 3},
        farfield={},
        thermal_drift={},
        poynting_audit={},
        hb_receipt={},
        load_pull_receipt={},
    )
    rep = ContractRunner().run_rfpack(bundle)
    assert rep.exit_code == 2
    by_id = {r.rule_id: r for r in rep.results}
    for empty_id in (
        "rfpack.farfield",
        "rfpack.thermal_drift",
        "rfpack.poynting_audit",
        "rfpack.hb_receipt",
        "rfpack.load_pull_receipt",
    ):
        assert by_id[empty_id].status == CheckStatus.OUT_OF_SCOPE

    cli_res = _RUNNER.invoke(app, ["rfpack-inspect", str(bundle), "--json"])
    assert cli_res.exit_code == 2
    obj = json.loads(cli_res.stdout)
    assert obj["embedded_contract_report_status"] == "PASS"
    assert len(obj["failures"]) >= 1
    assert "warnings" in obj and "forensics_clean" in obj

    cli_txt = _RUNNER.invoke(app, ["rfpack-inspect", str(bundle)])
    assert cli_txt.exit_code == 2
    assert "[FAIL] rfpack.mesh_quality" in cli_txt.stdout

    mcp_res = rf_inspect_rfpack(str(bundle))
    assert mcp_res["exit_code"] == 2
    assert mcp_res["is_error"] is True
    assert len(mcp_res["failures"]) >= 1


def test_undersampling_deep_null_mask_vs_minus20db() -> None:
    freqs = np.linspace(1e9, 10e9, 41)
    # Deep stopband (-35 dB) with 180-deg phase flip: detrended phase jump MUST be masked (0 deg)
    s_deep = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s_deep[:, 0, 0] = 0.05
    s_deep[:, 1, 1] = 0.05
    s21 = np.full(freqs.size, 10.0 ** (-35.0 / 20.0), dtype=np.complex128)
    s21[20:] = -s21[20:]
    s_deep[:, 1, 0] = s_deep[:, 0, 1] = s21
    r_deep = check_undersampling(NetworkData(freq_hz=freqs, s=s_deep, z0=np.full(2, 50.0 + 0j)))
    assert r_deep.measured == 0.0
    assert r_deep.details["deep_null_steps_masked"] > 0
    assert r_deep.details["phase_mag_floor_db"] == -20.5

    # Sub-noise-floor deep stopband (-56 dB) with 180-deg phase flip passes cleanly
    s_sub = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s21_sub = np.full(freqs.size, 10.0 ** (-56.0 / 20.0), dtype=np.complex128)
    s21_sub[20:] = -s21_sub[20:]
    s_sub[:, 1, 0] = s_sub[:, 0, 1] = s21_sub
    r_sub = check_undersampling(NetworkData(freq_hz=freqs, s=s_sub, z0=np.full(2, 50.0 + 0j)))
    assert r_sub.status == CheckStatus.PASS
    assert r_sub.measured == 0.0
    assert r_sub.details["deep_null_steps_masked"] > 0

    # Baseline at -20.0 dB (above -20.5 dB floor) with sharp notch still warns
    s_20 = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s_20[:, 1, 0] = s_20[:, 0, 1] = 0.1
    s_20[20, 1, 0] = s_20[20, 0, 1] = 0.005
    r_20 = check_undersampling(NetworkData(freq_hz=freqs, s=s_20, z0=np.full(2, 50.0 + 0j)))
    assert r_20.status == CheckStatus.WARN


def test_bounds_enum_checks_and_b20_below_cutoff(tmp_path: Path) -> None:
    spec = ContractSpec(
        name="bounds_test",
        device=DeviceCapabilities(passive=True, reciprocal=True, num_ports=2),
    )
    wg = WaveguideCutoffRule()
    # WR-90: a=22.86 mm, b=10.16 mm -> TE10 fc ~ 6.557 GHz
    r_ok = wg.evaluate(
        spec,
        {"geometry": "rectangular", "a": "22.86 mm", "b": "10.16 mm",
         "freq_max": "5 GHz", "mode": "shielded_below_cutoff"},
        tmp_path,
    )
    assert r_ok.status == CheckStatus.PASS
    r_fail = wg.evaluate(
        spec,
        {"geometry": "rectangular", "a": "22.86 mm", "b": "10.16 mm",
         "freq": "8 GHz", "mode": "below_cutoff"},
        tmp_path,
    )
    assert r_fail.status == CheckStatus.FAIL
    assert wg.evaluate(
        spec, {"geometry": "hexagonal", "freq": "10 GHz", "a": "10 mm", "b": "5 mm"}, tmp_path
    ).status == CheckStatus.OUT_OF_SCOPE
    assert wg.evaluate(
        spec,
        {"geometry": "rectangular", "freq": "10 GHz", "a": "22.86 mm", "b": "10.16 mm",
         "mode": "unknown_mode"},
        tmp_path,
    ).status == CheckStatus.OUT_OF_SCOPE

    cav = CavityQFactorRule()
    assert cav.evaluate(
        spec, {"geometry": "spherical", "target_qu": 500}, tmp_path
    ).status == CheckStatus.OUT_OF_SCOPE
    pb = PowerHandlingBreakdownRule()
    assert pb.evaluate(
        spec, {"geometry": "microstrip", "target_power_w": 100, "e_max_v_per_m": 1e6}, tmp_path
    ).status == CheckStatus.OUT_OF_SCOPE


def test_sibling_checks_hardening(tmp_path: Path) -> None:
    # large-signal negative power & invalid drain_eff_pct with pae=None
    lp_neg = tmp_path / "lp_neg.json"
    lp_neg.write_text(
        json.dumps(
            {
                "states": [
                    {
                        "gamma_l": [0.1, 0.0],
                        "pin_w": -0.05,
                        "pout_w": 1.0,
                        "pdc_w": -1.0,
                        "drain_eff_pct": 120.0,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    res_ls = audit_large_signal_file(lp_neg)
    assert res_ls["status"] == "HARD_VIOLATION"
    assert res_ls["exit_code"] == 2
    assert any("negative input power" in m for m in res_ls["hard_violations"])
    assert any("negative DC power" in m for m in res_ls["hard_violations"])
    assert any("drain efficiency" in m for m in res_ls["hard_violations"])

    # cam_signoff OVER_ETCH_OPEN + split-only units="splits" + NaN .sNp
    rep_cam = evaluate_cam_signoff(
        CamSignoffManifest.model_validate(
            {
                "design_name": "over_etch",
                "stackup_dfm": {
                    "f_max_hz": 10e9,
                    "eps_eff": 3.5,
                    "etch_sidewall_deg": 30.0,
                    "copper_thickness_um": 35.0,
                    "trace_width_um": 50.0,
                    "ref_plane_splits_crossed": 2,
                },
            }
        )
    )
    by_id = {r["rule_id"]: r for r in rep_cam["results"]}
    assert by_id["checks.cam.dfm.etch_roughness"]["details"]["reason_code"] == "OVER_ETCH_OPEN"
    assert by_id["checks.cam.dfm.etch_roughness"]["status"] == "FAIL"
    assert by_id["checks.cam.dfm.via_fence_and_ref_plane"]["units"] == "splits"

    # cam_signoff non-finite .sNp -> HARD_VIOLATION
    from rfauto_contract.checks.cam_signoff import (
        SnpArbitrationThresholds,
        _check_cad_cam_snp_arbitration,
    )

    f_cam = np.linspace(1e9, 5e9, 11)
    cad_ok = _make_line(f_cam, atten=0.95)
    s_nan = cad_ok.s.copy()
    s_nan[3, 1, 0] = complex(float("nan"), 0.0)
    cam_nan = NetworkData(freq_hz=f_cam, s=s_nan, z0=np.full(2, 50.0 + 0j))
    r_cam_nan = _check_cad_cam_snp_arbitration(cad_ok, cam_nan, SnpArbitrationThresholds())
    assert r_cam_nan.status == CheckStatus.FAIL
    assert r_cam_nan.tier == VerdictTier.HARD_VIOLATION
    assert r_cam_nan.details["reason_code"] == "SNP_NON_FINITE"

    # filter_forensics non-passive -> HARD_VIOLATION
    freqs = np.linspace(2e9, 4e9, 51)
    np_filter = _make_line(freqs, atten=1.25)
    r_filt = audit_filter_network(np_filter)
    assert r_filt.status == CheckStatus.FAIL
    assert r_filt.tier == VerdictTier.HARD_VIOLATION
    assert r_filt.details["reason_code"] == "FILTER_NON_PASSIVE"

    # si_pi passive main channel rejects active/gain S21 > 1
    r_si = evaluate_si_pi_channel(
        _make_line(np.linspace(0.0, 20e9, 101), atten=1.2),
        SiPiChannelSpec(bit_rate_gbps=10.0, passive=True),
    )
    assert r_si.status == CheckStatus.FAIL
    assert r_si.tier == VerdictTier.HARD_VIOLATION
    assert r_si.details["reason_code"] == "CHANNEL_NON_PASSIVE"

    # passive=False allows gain channel
    r_si_act = evaluate_si_pi_channel(
        _make_line(np.linspace(0.0, 20e9, 101), atten=1.2),
        SiPiChannelSpec(bit_rate_gbps=10.0, passive=False),
    )
    assert r_si_act.status != CheckStatus.FAIL or r_si_act.tier != VerdictTier.HARD_VIOLATION

    # Active .subckt with 4-term G/E sources is exempt from passive check
    sub_ge = (
        ".subckt amp_ge p1 p2 0\n"
        "R1 p1 0 50\nG1 n1 0 p1 0 0.02\nR2 n1 0 50\nE1 p2 0 n1 0 2.0\n.ends amp_ge\n"
    )
    r_sub_ge = evaluate_si_pi_channel(
        sub_ge,
        SiPiChannelSpec(bit_rate_gbps=10.0, passive=True, min_eye_height_mv=10.0),
        freqs_hz=np.linspace(0.0, 20e9, 101),
    )
    assert r_sub_ge.tier != VerdictTier.HARD_VIOLATION
