"""Round-3 (v1.8.0) comprehensive regression & parity tests."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from rfauto_contract import __version__
from rfauto_contract.bounds.stability_circles import compute_stability_analysis
from rfauto_contract.checks.aaa import aaa_zeros
from rfauto_contract.checks.cam_signoff import (
    CamSignoffManifest,
    evaluate_cam_signoff,
    parse_ipc356_d356,
)
from rfauto_contract.checks.fixture_forensics import _check_fixture_2x_thru_diff_4p
from rfauto_contract.checks.forensics import (
    check_intergrid_passivity,
    check_passivity,
    check_reciprocity,
)
from rfauto_contract.checks.large_signal_forensics import audit_large_signal_file
from rfauto_contract.checks.metrics import create_default_metric_registry
from rfauto_contract.checks.pdn_signoff import PdnSignoffSpec, evaluate_pdn_signoff
from rfauto_contract.checks.si_pi_channel import SiPiChannelSpec, optimize_channel_equalizer
from rfauto_contract.checks.time_domain import check_tdr_profile, compute_tdr_profile
from rfauto_contract.core.enums import CheckStatus
from rfauto_contract.core.models import NetworkData, NoiseData, SpecRuleConfig
from rfauto_contract.core.units import linear_mag_to_db
from rfauto_contract.engine.batch import batch_diagnose_dir, discover_touchstone_files
from rfauto_contract.integrations import mcp_server
from rfauto_contract.integrations.cli import app
from rfauto_contract.io.citifile import parse_citifile_text
from rfauto_contract.io.rfpack import export_rfpack
from rfauto_contract.io.touchstone import (
    _extract_noise_from_touchstone_file,
    load_touchstone,
    write_touchstone_file,
)
from rfauto_contract.io.touchstone21 import load_touchstone_v21
from rfauto_contract.io.touchstone_fast import parse_touchstone_fast
from rfauto_contract.reporters.html_singlefile import SingleFileHtmlReporter
from rfauto_contract.services.batch_verify import verify_single_network
from rfauto_contract.services.budget import evaluate_broadband_mismatch_budget
from rfauto_contract.services.diagnosis import diagnose_network
from rfauto_contract.services.pareto import PARETO_RULE_KEYS, compute_pareto_curve
from rfauto_contract.services.spurious_plan import SpuriousPlanSpec, evaluate_spurious_plan
from rfauto_contract.web.api import handle_api_request

runner = CliRunner()


def test_v170_spurious_upconvert_algebra_and_cli_flags() -> None:
    assert __version__ == "1.10.0"
    # f_RF = 0.4 GHz, f_IF = 2.4 GHz, high_side f_LO = 2.8 GHz
    # LO leakage (1*LO) must be 2.8 GHz (not 2.0 GHz); 2*LO - RF must be 5.2 GHz (not 4.4 GHz).
    res = evaluate_spurious_plan(
        SpuriousPlanSpec(
            f_rf_min_hz=0.4e9,
            f_rf_max_hz=0.4e9,
            f_if_min_hz=2.4e9,
            f_if_max_hz=2.4e9,
            injection="high_side",
            mode="upconvert",
            max_m=2,
            max_n=2,
            guard_band_hz=3.0e9,
        )
    )
    hs = res["plans"]["high_side"]
    assert hs["f_lo_range_hz"] == [2.8e9, 2.8e9]
    hits = {(h["m"], h["n"], h["sign"]): h["spur_band_hz"] for h in hs["hits"]}
    assert hits[(1, 0, "+")] == [2.8e9, 2.8e9]
    assert hits[(2, 1, "-")] == [5.2e9, 5.2e9]

    cli_r = runner.invoke(
        app,
        [
            "spurious",
            "--f-rf-min-ghz",
            "0.4",
            "--f-rf-max-ghz",
            "0.4",
            "--f-if-min-ghz",
            "2.4",
            "--f-if-max-ghz",
            "2.4",
            "--mode",
            "upconvert",
            "--injection",
            "high_side",
            "--f-lo-min-ghz",
            "2.8",
            "--f-lo-max-ghz",
            "2.8",
            "--guard-band-mhz",
            "500",
            "--spur-table-dbc",
            '{"1x0": -25.0}',
            "--json",
        ],
    )
    assert cli_r.exit_code in (0, 1)
    doc = json.loads(cli_r.stdout)
    assert doc["mode"] == "upconvert"
    assert doc["plans"]["high_side"]["f_lo_range_hz"] == [2.8e9, 2.8e9]


def test_v170_broadband_budget_cli_mcp_and_units(tmp_path: Path) -> None:
    assert linear_mag_to_db(0.1) == pytest.approx(-20.0, abs=1e-12)
    freqs = np.linspace(1e9, 3e9, 21)
    s_pas = np.zeros((21, 2, 2), dtype=np.complex128)
    s_pas[:, 1, 0] = s_pas[:, 0, 1] = 0.89
    s_pas[:, 0, 0] = s_pas[:, 1, 1] = 0.1
    n_pas = NetworkData(freq_hz=freqs, s=s_pas, z0=np.full(2, 50.0 + 0j), name="filt")
    bb_ok = evaluate_broadband_mismatch_budget([n_pas, n_pas])
    assert bb_ok["status"] == "PASS" and bb_ok["exit_code"] == 0

    s_bad = s_pas.copy()
    s_bad[:, 1, 0] = s_bad[:, 0, 1] = 1.25
    n_bad = NetworkData(freq_hz=freqs, s=s_bad, z0=np.full(2, 50.0 + 0j), name="bad_filt")
    bb_bad = evaluate_broadband_mismatch_budget([n_bad])
    assert bb_bad["status"] == "HARD_VIOLATION" and bb_bad["exit_code"] == 2

    p_ok = write_touchstone_file(n_pas, tmp_path / "filt.s2p", force=True)
    p_bad = write_touchstone_file(n_bad, tmp_path / "bad.s2p", force=True)
    y_ok = tmp_path / "b_ok.yaml"
    y_ok.write_text(
        f"""
schema_version: "0.1"
name: "BB OK"
freq: "2 GHz"
bandwidth: "20 MHz"
stages:
  - name: "F1"
    kind: filter
    sparam_path: "{p_ok.name}"
""",
        encoding="utf-8",
    )
    cli_ok = runner.invoke(app, ["budget", str(y_ok), "--broadband", "--json"])
    assert cli_ok.exit_code == 0
    assert json.loads(cli_ok.stdout)["broadband"]["status"] == "PASS"

    y_bad_txt = f"""
schema_version: "0.1"
name: "BB BAD"
freq: "2 GHz"
bandwidth: "20 MHz"
stages:
  - name: "BAD"
    kind: filter
    sparam_path: "{p_bad.name}"
"""
    mcp_bad = mcp_server.rf_calc_link_budget(y_bad_txt, base_dir=str(tmp_path), broadband=True)
    assert mcp_bad["exit_code"] == 2
    assert mcp_bad["broadband"]["status"] == "HARD_VIOLATION"


def test_v170_noise_75ohm_roundtrip_all_3_parsers(tmp_path: Path) -> None:
    freqs = np.array([1e9, 2e9, 3e9])
    s = np.zeros((3, 2, 2), dtype=np.complex128)
    s[:, 1, 0] = 1.5
    s[:, 0, 1] = 0.05
    noise = NoiseData(
        freq_hz=freqs,
        nfmin_db=np.array([1.2, 1.3, 1.4]),
        gamma_opt=np.array([0.2 + 0.1j, 0.25 + 0.15j, 0.3 + 0.2j]),
        rn_ohm=np.array([37.5, 45.0, 52.5]),
        z0_ohm=75.0,
    )
    net = NetworkData(freq_hz=freqs, s=s, z0=np.full(2, 75.0 + 0j), noise=noise)
    p = write_touchstone_file(net, tmp_path / "lna75.s2p", force=True)
    text = p.read_text(encoding="utf-8")
    assert "# GHZ S RI R 75" in text

    n_ts = load_touchstone(p)
    _, n_raw = _extract_noise_from_touchstone_file(p)
    n_fast = parse_touchstone_fast(p)
    n_v21 = load_touchstone_v21(p)
    for parsed_noise in (n_ts.noise, n_raw, n_fast.noise, n_v21.noise):
        assert parsed_noise is not None
        assert parsed_noise.z0_ohm == pytest.approx(75.0, abs=1e-9)
        assert np.allclose(parsed_noise.rn_ohm, noise.rn_ohm, rtol=1e-5)


def test_v170_p1_physics_fixes(tmp_path: Path) -> None:
    # 1. 4P differential IEEE 370 uses 100 Ohm DD and 25 Ohm CC references.
    f4 = np.linspace(0.5e9, 10e9, 41)
    s_thru = np.zeros((41, 4, 4), dtype=np.complex128)
    s_thru[:, 0, 2] = s_thru[:, 2, 0] = 0.96
    s_thru[:, 1, 3] = s_thru[:, 3, 1] = 0.96
    net4 = NetworkData(freq_hz=f4, s=s_thru, z0=np.full(4, 50.0 + 0j))
    r4 = _check_fixture_2x_thru_diff_4p(
        net4,
        passivity_tol=1e-3,
        reciprocity_tol=1e-3,
        symmetry_tol=0.05,
        half_tdr_tol_ohm=5.0,
        min_thru_s21_db=-3.0,
        max_abs_rho=0.35,
        z_min_ohm=10.0,
        z_max_ohm=200.0,
        z_ref_ohm=50.0,
        eps_eff=None,
        differential_pairs=[(1, 2), (3, 4)],
        scd21_limit_db=-20.0,
    )
    assert r4.details["dd_result"]["fault_localization"]["peak_z_ohm"] == pytest.approx(
        100.0, abs=1.0
    )
    assert r4.details["cc_result"]["fault_localization"]["peak_z_ohm"] == pytest.approx(
        25.0, abs=1.0
    )

    # 2. TDR renormalizes when z_ref != net.z0 and rejects causal_deconv_tdr.
    f_t = np.linspace(0.0, 20e9, 201)
    # 75-Ohm line with 300 ps one-way delay renormalized to 50 Ohm:
    # reflection Gamma_0 = (75 - 50) / (75 + 50) = 0.2 -> Z(0 < t < 600 ps) = 75 Ohm!
    tau = 300e-12
    g0 = (75.0 - 50.0) / (75.0 + 50.0)
    e_j = np.exp(-1j * 2.0 * math.pi * f_t * tau)
    denom = 1.0 - (g0**2) * (e_j**2)
    s11_50 = g0 * (1.0 - e_j**2) / denom
    s21_50 = (1.0 - g0**2) * e_j / denom
    s_line50 = np.zeros((201, 2, 2), dtype=np.complex128)
    s_line50[:, 0, 0] = s_line50[:, 1, 1] = s11_50
    s_line50[:, 1, 0] = s_line50[:, 0, 1] = s21_50
    net_line75 = NetworkData(
        freq_hz=f_t,
        s=np.zeros((201, 2, 2), dtype=np.complex128),
        z0=np.full(2, 75.0 + 0j),
    )
    # Directly verify matched 75-Ohm line with delay renormalized from 50 -> 75 Ohm gives Z = 75
    net_50_of_75 = NetworkData(freq_hz=f_t, s=s_line50, z0=np.full(2, 50.0 + 0j))
    p_tdr75 = compute_tdr_profile(net_50_of_75, port=1, z_ref=75.0)
    assert p_tdr75.z_max_ohm == pytest.approx(75.0, abs=1.0)
    with pytest.raises(ValueError, match="Unsupported TDR method"):
        check_tdr_profile(net_line75, method="causal_deconv_tdr")  # type: ignore[arg-type]

    # 3. phase_balance_deg: 0° Wilkinson, 90° hybrid, 180° balun
    reg = create_default_metric_registry()
    fn_pb = reg.get("phase_balance_deg").fn
    f3 = np.array([2e9, 3e9])
    for nom in (0.0, 90.0, 180.0):
        s3 = np.zeros((2, 3, 3), dtype=np.complex128)
        s3[:, 1, 0] = 0.7 * np.exp(1j * math.radians(nom + 2.0))
        s3[:, 2, 0] = 0.7
        net3 = NetworkData(freq_hz=f3, s=s3, z0=np.full(3, 50.0 + 0j))
        rule = SpecRuleConfig(
            id="pb",
            metric="phase_balance_deg",
            port_in=1,
            port_out=2,
            port_out_2=3,
            nominal_phase_diff_deg=nom,
            band=("2 GHz", "3 GHz"),
            op="<=",
            limit="5 deg",
        )
        vals, _, unit = fn_pb(net3, rule, np.array([True, True]), None)
        assert unit == "deg"
        assert np.allclose(vals, 2.0, atol=1e-6)

    # 4. PDN: non-shunt 2P returns OUT_OF_SCOPE; 2P z11 gives true open-circuit Z11.
    f_p = np.linspace(1e6, 1e8, 11)
    s_nonshunt = np.zeros((11, 2, 2), dtype=np.complex128)
    s_nonshunt[:, 0, 0] = 0.5
    s_nonshunt[:, 1, 0] = s_nonshunt[:, 0, 1] = 0.5  # |(1 + 0.5) - 0.5| = 1.0 > 0.15
    r_nonshunt = evaluate_pdn_signoff(
        NetworkData(freq_hz=f_p, s=s_nonshunt, z0=np.full(2, 50.0 + 0j)),
        PdnSignoffSpec(vdd_v=1.0, delta_i_max_a=1.0, mode="auto"),
    )
    assert r_nonshunt.status == CheckStatus.OUT_OF_SCOPE
    assert r_nonshunt.details["shunt_relation_ok"] is False

    # Shunt resistor R=10 Ohm between port1 and gnd, series R=100 Ohm to port2 => Z11_oc = 10 Ohm
    z_oc = np.array([[10.0, 0.0], [0.0, 100.0]], dtype=np.complex128)
    eye2 = np.eye(2, dtype=np.complex128)
    s_oc = np.linalg.solve(z_oc + 50.0 * eye2, z_oc - 50.0 * eye2)
    s_oc_arr = np.repeat(s_oc[None, :, :], 11, axis=0)
    r_z11 = evaluate_pdn_signoff(
        NetworkData(freq_hz=f_p, s=s_oc_arr, z0=np.full(2, 50.0 + 0j)),
        PdnSignoffSpec(vdd_v=1.0, delta_i_max_a=0.1, mode="z11"),
    )
    assert r_z11.details["z_worst_ohm"] == pytest.approx(10.0, abs=1e-4)

    # 5. stability_circles renormalizes 2P net to z_ref
    s_st = np.zeros((5, 2, 2), dtype=np.complex128)
    s_st[:, 1, 0] = 0.5
    s_st[:, 0, 1] = 0.5
    net_st75 = NetworkData(
        freq_hz=np.linspace(1e9, 5e9, 5), s=s_st, z0=np.full(2, 75.0 + 0j)
    )
    st_res = compute_stability_analysis(net_st75, z_ref=50.0)
    assert st_res["status"] == "PASS"

    # 6. cam_signoff: P NNAME alias + consistent OVER_ETCH_OPEN (half_dw < trace_width passes)
    d356 = "\n".join(
        [
            "P  NNAME01 SHORT_RF_NET VERY_LONG_RF_SIGNAL_NET_NAME_1",
            f"{'327':<3}{'SHORT_RF_NET':<14}{'':<3}{'J1':<6} {'1':<4}"
            "A01X+010000Y+020000X0600Y0600R000 S3",
            "999",
        ]
    )
    recs = parse_ipc356_d356(d356)
    assert recs[0].net_name == "VERY_LONG_RF_SIGNAL_NET_NAME_1"
    assert recs[0].x_coord == "X+010000"
    assert recs[0].y_coord == "Y+020000"

    # t_cu=35 um, angle=45 deg => half_dw = 35 um < trace_width = 50 um => NOT OVER_ETCH_OPEN!
    rep_ok = evaluate_cam_signoff(
        CamSignoffManifest.model_validate(
            {
                "design_name": "etch_ok",
                "stackup_dfm": {
                    "f_max_hz": 10e9,
                    "eps_eff": 3.5,
                    "etch_sidewall_deg": 45.0,
                    "copper_thickness_um": 35.0,
                    "trace_width_um": 50.0,
                },
            }
        )
    )
    by_id = {r["rule_id"]: r for r in rep_ok["results"]}
    assert by_id["checks.cam.dfm.etch_roughness"]["details"].get("reason_code") != "OVER_ETCH_OPEN"

    # 7. large_signal: space-separated complex pair in Load-Pull block + .xnp harmonic summary
    lp_path = tmp_path / "lp_blk.lp"
    lp_path.write_text(
        """# GHz RI R 50
BEGIN
freq_ghz = 3.5
gamma_l = 0.25 -0.15
pin_dbm = 10
pout_dbm = 20
pdc_w = 0.3
END
""",
        encoding="utf-8",
    )
    lp_aud = audit_large_signal_file(lp_path)
    assert lp_aud["exit_code"] == 0

    xnp_path = tmp_path / "harm.xnp"
    xnp_path.write_text(
        """! 4-index X-param
# GHz S RI R 50
VAR freq = 3.5
VAR pin_dbm = 5.0
BEGIN XPARAMS
% harm XS[1,1,1,1](complex) XS[2,1,1,1](complex) XS[2,2,1,1](complex)
1 0.1 0.0 1.5 -0.2 0.05 0.01
END
""",
        encoding="utf-8",
    )
    xnp_aud = audit_large_signal_file(xnp_path)
    assert xnp_aud["harmonic_summary"]["term_count"] >= 1
    assert 2 in xnp_aud["harmonic_summary"]["orders"]


def test_v170_p2_and_mcp_25_tools_parity(tmp_path: Path) -> None:
    # Public aaa_zeros
    assert callable(aaa_zeros)

    # Intergrid passivity accepts 8P (not abstained for N > 6)
    f8 = np.linspace(1e9, 3e9, 15)
    s8 = np.zeros((15, 8, 8), dtype=np.complex128)
    for k in range(0, 8, 2):
        s8[:, k, k + 1] = s8[:, k + 1, k] = 0.9
    net8 = NetworkData(freq_hz=f8, s=s8, z0=np.full(8, 50.0 + 0j))
    ig8 = check_intergrid_passivity(net8)
    assert "N <= 6" not in ig8.message

    # differential_pairs in passivity/reciprocity blame
    s4_bad = np.zeros((3, 4, 4), dtype=np.complex128)
    s4_bad[:, 1, 0] = 1.4
    s4_bad[:, 0, 1] = 0.2
    net4_bad = NetworkData(freq_hz=np.linspace(1e9, 3e9, 3), s=s4_bad, z0=np.full(4, 50.0 + 0j))
    rp4 = check_passivity(net4_bad, differential_pairs=[(1, 2), (3, 4)])
    rr4 = check_reciprocity(net4_bad, differential_pairs=[(1, 2), (3, 4)])
    assert "per_mode" in rp4.details["blame_attribution"]
    assert "per_mode" in rr4.details["blame_attribution"]

    # CITIFILE tolerates non-S DATA blocks
    cti_txt = """CITIFILE A.01.01
NAME test_aux
VAR FREQ MAG 2
DATA S[1,1] RI
DATA Z0 RI
VAR_LIST_BEGIN
1e9
2e9
VAR_LIST_END
BEGIN
0.1,0.0
0.2,0.0
END
BEGIN
50.0,0.0
50.0,0.0
END
"""
    net_cti = parse_citifile_text(cti_txt)
    assert net_cti.n_ports == 1 and net_cti.n_freqs == 2

    # batch discovery finds .s10p/.cti/.mdf + relative path keys
    sub = tmp_path / "nested"
    sub.mkdir()
    p_s10 = sub / "demo.s10p"
    p_s10.write_text("# GHz S RI R 50\n", encoding="utf-8")
    p_cti = sub / "notaux.cti"
    p_cti.write_text(cti_txt, encoding="utf-8")
    found = discover_touchstone_files(tmp_path)
    assert p_s10 in found and p_cti in found
    bd = batch_diagnose_dir(tmp_path, workers=1, use_cache=False)
    assert any(it["file"] == "nested/notaux.cti" for it in bd["items"])

    # batch_verify honors eps_eff with contract
    c_yaml = tmp_path / "c.yaml"
    c_yaml.write_text(
        """
schema_version: "0.1"
name: "BV"
device: {passive: true, reciprocal: true, num_ports: 1}
""",
        encoding="utf-8",
    )
    bv = verify_single_network(net_cti, contract=c_yaml, eps_eff=3.5)
    assert "exit_code" in bv

    # All 27 Pareto curves render cleanly
    assert len(PARETO_RULE_KEYS) == 27
    for pk in PARETO_RULE_KEYS:
        assert compute_pareto_curve(pk) is not None, pk

    # .rfpack.zip v2 keys in contract_routes and html_singlefile
    p2 = write_touchstone_file(
        NetworkData(
            freq_hz=np.linspace(1e9, 3e9, 5),
            s=np.repeat((np.array([[0.0, 0.9], [0.9, 0.0]])[None, :, :]), 5, axis=0),
            z0=np.full(2, 50.0 + 0j),
        ),
        tmp_path / "v2.s2p",
        force=True,
    )
    rp_zip = export_rfpack(
        tmp_path / "v2_ext.rfpack.zip",
        p2,
        poynting_audit={"ok": True},
        hb_receipt={"harmonics": 5},
        load_pull_receipt={"states": []},
        layout_ports={"ports": 2},
    )
    code, _, body = handle_api_request(
        "POST", "/api/rfpack", "", rp_zip.read_bytes(), content_type="application/zip"
    )
    assert code == 200
    v2_keys = set(json.loads(body)["summary"]["v2_present_keys"])
    assert {"poynting_audit", "hb_receipt", "load_pull_receipt", "layout_ports"} <= v2_keys
    html_out = SingleFileHtmlReporter().render(
        diagnose_network(load_touchstone(p2)),
        extra_payloads={"poynting_audit": {"ok": True}, "hb_receipt": {"harmonics": 5}},
    )
    assert "pl_poynting_audit" in html_out and "pl_hb_receipt" in html_out

    # SI/PI optimize_channel_equalizer accepts aggressors (recomputes xtalk inside CTLE sweep)
    f_si = np.linspace(0.0, 40e9, 41)
    s_si = np.zeros((41, 2, 2), dtype=np.complex128)
    s_si[:, 1, 0] = s_si[:, 0, 1] = np.exp(-0.02 * (f_si / 1e9))
    net_si = NetworkData(freq_hz=f_si, s=s_si, z0=np.full(2, 50.0 + 0j))
    s_ag = np.zeros((41, 2, 2), dtype=np.complex128)
    s_ag[:, 1, 0] = s_ag[:, 0, 1] = 0.05
    net_ag = NetworkData(freq_hz=f_si, s=s_ag, z0=np.full(2, 50.0 + 0j))
    eq_res = optimize_channel_equalizer(
        net_si,
        SiPiChannelSpec(bit_rate_gbps=28.0, modulation="nrz", optimize_eq=True),
        fext_aggressors=[net_ag],
    )
    assert eq_res["n_candidates_evaluated"] > 0

    # MCP server has exactly 25 tools (24 read-only + rf_inject_fault)
    tool_names = [
        "rf_check_bounds",
        "rf_check_contract",
        "rf_audit_sparam",
        "rf_diff_sparams",
        "rf_calc_link_budget",
        "rf_check_feasibility",
        "rf_inspect_rfpack",
        "rf_batch_diagnose",
        "rf_check_corners",
        "rf_synthesize_l_match",
        "rf_audit_si_pi_channel",
        "rf_audit_pdn_signoff",
        "rf_audit_fixture",
        "rf_inject_fault",
        "rf_analyze_stability",
        "rf_verify_batch",
        "rf_audit_filter",
        "rf_plan_spurious",
        "rf_audit_cam_signoff",
        "rf_analyze_tdr",
        "rf_audit_vna_12term",
        "rf_audit_trl_kit",
        "rf_audit_array_scan",
        "rf_audit_ndf_stability",
        "rf_audit_large_signal",
    ]
    assert len(tool_names) == 25
    for name in tool_names:
        assert callable(getattr(mcp_server, name)), name

    # Verify exit_code on the 6 previously missing tools + new tools
    assert "exit_code" in mcp_server.rf_audit_sparam(str(p2), strict=True, include_stability=True)
    assert "exit_code" in mcp_server.rf_diff_sparams(str(p2), str(p2))
    assert "exit_code" in mcp_server.rf_check_feasibility(3.5, 0.06)
    assert "exit_code" in mcp_server.rf_batch_diagnose(str(tmp_path))
    assert "exit_code" in mcp_server.rf_synthesize_l_match(str(p2), freq_hz=2e9)
    assert "exit_code" in mcp_server.rf_analyze_tdr(str(p2), port=1, eps_eff=3.5)
    assert "exit_code" in mcp_server.rf_audit_vna_12term({"e00": [0.01, 0.01]})
    assert "exit_code" in mcp_server.rf_audit_ndf_stability(
        [1e9, 2e9, 3e9], return_ratios=[[0.1, 0.0], [0.05, 0.0], [0.01, 0.0]]
    )
    assert "exit_code" in mcp_server.rf_audit_large_signal(str(tmp_path / "lp_blk.lp"))
    assert "exit_code" in mcp_server.rf_audit_trl_kit(str(p2), str(p2), str(p2))
    assert "exit_code" in mcp_server.rf_audit_array_scan(
        str(p2), element_positions_m=[[0.0, 0.0], [0.015, 0.0]]
    )
