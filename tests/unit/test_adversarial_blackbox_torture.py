"""Adversarial black-box regression suite for v1.4.2 audit fixes (P0-1..P0-6, P1-1..P1-8, P2)."""

from __future__ import annotations

import json
import math
import re
import zipfile
from pathlib import Path

import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from rfauto_contract import __version__
from rfauto_contract.bounds.aperture_array import ApertureArrayRule
from rfauto_contract.bounds.chu_harrington import ChuHarringtonRule
from rfauto_contract.bounds.doherty_backoff import DohertyBackoffEfficiencyRule
from rfauto_contract.bounds.evm_floor import EvmSnrPhaseNoiseRule
from rfauto_contract.bounds.iip3_sfdr import Iip3SfdrCascadeRule
from rfauto_contract.bounds.link_budget import LinkBudgetShannonRule
from rfauto_contract.bounds.p1db_iip3 import P1dbIip3CubicRule
from rfauto_contract.bounds.pa_efficiency import PaEfficiencyRule
from rfauto_contract.bounds.pa_thermal import PaThermalJunctionRule
from rfauto_contract.bounds.phase_noise_jitter import PhaseNoiseLeesonJitterRule
from rfauto_contract.bounds.radar_range import RadarRangeEquationRule
from rfauto_contract.bounds.thermal_mds import ThermalMdsSensitivityRule
from rfauto_contract.checks.large_signal_forensics import audit_large_signal_file
from rfauto_contract.checks.pdn_signoff import PdnSignoffSpec, evaluate_pdn_signoff
from rfauto_contract.checks.time_domain import check_tdr_profile
from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import ContractSpec, DeviceCapabilities, NetworkData
from rfauto_contract.engine.runner import diff_networks
from rfauto_contract.integrations import mcp_server
from rfauto_contract.integrations.cli import app
from rfauto_contract.io.touchstone import load_touchstone, write_touchstone
from rfauto_contract.services.diagnosis import diagnose_network
from rfauto_contract.services.matching import synthesize_l_match
from rfauto_contract.web.api import handle_api_request

_RUNNER = CliRunner()

_SIMPLE_CONTRACT = (
    'schema_version: "0.1"\n'
    'name: "Torture Batch"\n'
    "device:\n  passive: true\n  reciprocal: true\n  num_ports: 2\n"
    "specs:\n"
    "  - id: s11_check\n"
    "    metric: s_db\n"
    "    port_out: 1\n"
    "    port_in: 1\n"
    '    band: ["1 GHz", "3 GHz"]\n'
    '    op: "<="\n'
    '    limit: "-10 dB"\n'
)


def _make_clean_2p(
    freqs: np.ndarray | None = None, *, z0: tuple[float, float] = (50.0, 50.0)
) -> NetworkData:
    f = freqs if freqs is not None else np.linspace(1e9, 3e9, 21)
    s = np.zeros((f.size, 2, 2), dtype=np.complex128)
    t = 0.9 * np.exp(-1j * 2.0 * math.pi * f * 50e-12)
    s[:, 0, 0] = 0.05
    s[:, 1, 1] = 0.05
    s[:, 1, 0] = t
    s[:, 0, 1] = t
    return NetworkData(
        freq_hz=f,
        s=s,
        z0=np.array([z0[0], z0[1]], dtype=np.complex128),
        name="clean_2p",
    )


def _write_ts1_2p_ri(
    path: Path, freqs_ghz: np.ndarray, s: np.ndarray, *, r_ohm: float = 50.0
) -> Path:
    lines = [f"# GHz S RI R {r_ohm:g}"]
    for i, fg in enumerate(freqs_ghz):
        s11, s21, s12, s22 = s[i, 0, 0], s[i, 1, 0], s[i, 0, 1], s[i, 1, 1]
        lines.append(
            f"{fg:.10g} {s11.real:.6g} {s11.imag:.6g} "
            f"{s21.real:.6g} {s21.imag:.6g} "
            f"{s12.real:.6g} {s12.imag:.6g} "
            f"{s22.real:.6g} {s22.imag:.6g}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _write_nan_2p(path: Path) -> Path:
    f = np.linspace(1.0, 5.0, 11)
    s = np.zeros((11, 2, 2), dtype=np.complex128)
    s[:, 1, 0] = s[:, 0, 1] = 0.9
    s[3, 0, 0] = complex(float("nan"), 0.0)
    return _write_ts1_2p_ri(path, f, s)


# ---------------------------------------------------------------------------
# P0-1: Web /api/batch frozen NetworkData
# ---------------------------------------------------------------------------
def test_p0_1_web_api_batch_upload_does_not_crash(tmp_path: Path) -> None:
    net = _make_clean_2p()
    p = _write_ts1_2p_ri(tmp_path / "c1.s2p", net.freq_hz / 1e9, net.s)
    body = json.dumps(
        {
            "contract_yaml": _SIMPLE_CONTRACT,
            "uploads": [{"filename": "c1.s2p", "content": p.read_text(encoding="utf-8")}],
        }
    ).encode("utf-8")
    code, _, raw = handle_api_request(
        "POST", "/api/batch", "", body, datasets_dir=tmp_path, content_type="application/json"
    )
    assert code == 200
    doc = json.loads(raw.decode("utf-8"))
    assert doc["total_count"] == 1
    assert doc["envelopes"][0]["corner"] == "c1.s2p"


# ---------------------------------------------------------------------------
# P0-2: Touchstone 1.0 descending 2-port sweep vs noise block heuristic
# ---------------------------------------------------------------------------
def test_p0_2_ts1_descending_21pt_not_hallucinated_as_noise(tmp_path: Path) -> None:
    freqs_desc = np.linspace(10.0, 1.0, 21)  # 20 * 9 = 180 tokens (divisible by 5 and 9!)
    s = np.zeros((21, 2, 2), dtype=np.complex128)
    s[:, 0, 0] = s[:, 1, 1] = 0.05
    s[:, 1, 0] = s[:, 0, 1] = 0.85 * np.exp(-1j * 2.0 * math.pi * freqs_desc * 0.05)
    p = _write_ts1_2p_ri(tmp_path / "desc.s2p", freqs_desc, s)

    loaded = load_touchstone(p)
    assert loaded.n_freqs == 21
    assert loaded.noise is None

    rep = diagnose_network(loaded)
    assert rep.metadata["f_min_ghz"] == pytest.approx(1.0)
    assert rep.metadata["f_max_ghz"] == pytest.approx(10.0)
    assert rep.metadata["has_noise"] is False


def test_p0_2_ts1_genuine_noise_block_still_parsed(tmp_path: Path) -> None:
    p = tmp_path / "lna_noise.s2p"
    p.write_text(
        "# GHz S RI R 50\n"
        "1.0 0.1 0.0 2.0 0.0 0.05 0.0 0.1 0.0\n"
        "2.0 0.1 0.0 1.9 0.0 0.05 0.0 0.1 0.0\n"
        "1.0 0.8 0.3 45.0 0.2\n"
        "2.0 0.9 0.35 60.0 0.22\n",
        encoding="utf-8",
    )
    loaded = load_touchstone(p)
    assert loaded.n_freqs == 2
    assert loaded.noise is not None
    assert loaded.noise.nfmin_db.shape[0] == 2


# ---------------------------------------------------------------------------
# P0-3: inspect --init across 5 real edge cases
# ---------------------------------------------------------------------------
def test_p0_3_inspect_init_edge_cases(tmp_path: Path) -> None:
    # 1. Single-frequency .s2p
    s1 = np.zeros((1, 2, 2), dtype=np.complex128)
    s1[0, 0, 0] = 0.05
    s1[0, 1, 0] = s1[0, 0, 1] = 0.9
    p_one = _write_ts1_2p_ri(tmp_path / "one.s2p", np.array([3.5]), s1)
    y_one = tmp_path / "one.yaml"
    assert _RUNNER.invoke(app, ["inspect", str(p_one), "--init", "-o", str(y_one)]).exit_code == 0
    assert _RUNNER.invoke(app, ["check", str(y_one)]).exit_code == 0

    # 2. Narrowband high-Q .s2p (:.4g used to collapse to identical bounds)
    f_nb = np.array([1.234567, 1.234568, 1.234569])
    s_nb = np.zeros((3, 2, 2), dtype=np.complex128)
    s_nb[:, 0, 0] = 0.05
    s_nb[:, 1, 0] = s_nb[:, 0, 1] = 0.9
    p_nb = _write_ts1_2p_ri(tmp_path / "nb.s2p", f_nb, s_nb)
    y_nb = tmp_path / "nb.yaml"
    assert _RUNNER.invoke(app, ["inspect", str(p_nb), "--init", "-o", str(y_nb)]).exit_code == 0
    assert _RUNNER.invoke(app, ["check", str(y_nb)]).exit_code == 0

    # 3. Descending .s2p
    f_desc = np.linspace(10.0, 1.0, 21)
    s_desc = np.zeros((21, 2, 2), dtype=np.complex128)
    s_desc[:, 0, 0] = s_desc[:, 1, 1] = 0.05
    s_desc[:, 1, 0] = s_desc[:, 0, 1] = 0.85 * np.exp(-1j * 2.0 * math.pi * f_desc * 0.05)
    p_desc = _write_ts1_2p_ri(tmp_path / "desc.s2p", f_desc, s_desc)
    y_desc = tmp_path / "desc.yaml"
    assert _RUNNER.invoke(app, ["inspect", str(p_desc), "--init", "-o", str(y_desc)]).exit_code == 0
    res_desc_chk = _RUNNER.invoke(app, ["check", str(y_desc), "--format", "json"])
    assert res_desc_chk.exit_code == 2  # valid YAML; integrity flags non-ascending freqs
    desc_rep = json.loads(res_desc_chk.stdout)
    by_id = {r["rule_id"]: r for r in desc_rep["results"]}
    assert by_id["checks.forensics.integrity"]["status"] == "FAIL"
    assert by_id["port1_match"]["status"] == "PASS"

    # 4. Healthy R 75 .s2p and TS 2.1 [Reference] 50 75
    f_r = np.linspace(1.0, 3.0, 11)
    s_r = np.zeros((11, 2, 2), dtype=np.complex128)
    s_r[:, 0, 0] = s_r[:, 1, 1] = 0.05
    s_r[:, 1, 0] = s_r[:, 0, 1] = 0.9
    p_r75 = _write_ts1_2p_ri(tmp_path / "r75.s2p", f_r, s_r, r_ohm=75.0)
    y_r75 = tmp_path / "r75.yaml"
    assert _RUNNER.invoke(app, ["inspect", str(p_r75), "--init", "-o", str(y_r75)]).exit_code == 0
    assert _RUNNER.invoke(app, ["check", str(y_r75)]).exit_code == 0

    p_ts21 = tmp_path / "ref50_75.ts"
    p_ts21.write_text(
        "[Version] 2.1\n"
        "# GHz S RI R 50\n"
        "[Number of Ports] 2\n"
        "[Two-Port Data Order] 21_12\n"
        "[Number of Frequencies] 2\n"
        "[Reference] 50 75\n"
        "[Network Data]\n"
        "1.0 0.05 0.0 0.9 0.0 0.9 0.0 0.05 0.0\n"
        "2.0 0.05 0.0 0.9 0.0 0.9 0.0 0.05 0.0\n"
        "[End]\n",
        encoding="utf-8",
    )
    y_ts21 = tmp_path / "ref50_75.yaml"
    assert _RUNNER.invoke(app, ["inspect", str(p_ts21), "--init", "-o", str(y_ts21)]).exit_code == 0
    assert _RUNNER.invoke(app, ["check", str(y_ts21)]).exit_code == 0

    # 5. NaN S11: inspect emits strict JSON (null, not NaN); inspect --init exits 3
    p_nan = _write_nan_2p(tmp_path / "nan.s2p")
    res_ins = _RUNNER.invoke(app, ["inspect", str(p_nan)])
    assert res_ins.exit_code == 0
    parsed = json.loads(res_ins.stdout)
    json.dumps(parsed, allow_nan=False)
    res_init_nan = _RUNNER.invoke(
        app, ["inspect", str(p_nan), "--init", "-o", str(tmp_path / "n.yaml")]
    )
    assert res_init_nan.exit_code == 3


# ---------------------------------------------------------------------------
# P0-4: NaN/Inf across CLI diagnose --html --json and Web APIs
# ---------------------------------------------------------------------------
def test_p0_4_nan_touchstone_never_crashes_json_or_web(tmp_path: Path) -> None:
    p_nan = _write_nan_2p(tmp_path / "nan.s2p")
    nan_txt = p_nan.read_text(encoding="utf-8")
    clean_txt = _write_ts1_2p_ri(
        tmp_path / "clean.s2p",
        np.linspace(1.0, 5.0, 11),
        _make_clean_2p(np.linspace(1e9, 5e9, 11)).s,
    ).read_text(encoding="utf-8")

    # CLI diagnose --html --json
    html_out = tmp_path / "nan.html"
    cli_res = _RUNNER.invoke(app, ["diagnose", str(p_nan), "--html", str(html_out), "--json"])
    assert html_out.is_file()
    doc = json.loads(cli_res.stdout)
    json.dumps(doc, allow_nan=False)
    assert doc["overall_status"] == "FAIL"
    assert doc["exit_code"] == 2

    # Web /api/diagnose, /api/diff, /api/export (html), /api/verify, /api/batch
    for path_url, payload in [
        ("/api/diagnose", {"filename": "nan.s2p", "content": nan_txt}),
        (
            "/api/diff",
            {
                "base": {"filename": "clean.s2p", "content": clean_txt},
                "candidate": {"filename": "nan.s2p", "content": nan_txt},
            },
        ),
        ("/api/export", {"filename": "nan.s2p", "content": nan_txt, "format": "html"}),
        (
            "/api/verify",
            {"contract_yaml": _SIMPLE_CONTRACT, "filename": "nan.s2p", "content": nan_txt},
        ),
        (
            "/api/batch",
            {
                "contract_yaml": _SIMPLE_CONTRACT,
                "uploads": [{"filename": "nan.s2p", "content": nan_txt}],
            },
        ),
    ]:
        code, _, raw = handle_api_request(
            "POST",
            path_url,
            "",
            json.dumps(payload).encode("utf-8"),
            datasets_dir=tmp_path,
            content_type="application/json",
        )
        assert code == 200, f"{path_url} returned {code}: {raw[:300]!r}"
        parsed = json.loads(raw.decode("utf-8"))
        json.dumps(parsed, allow_nan=False)


# ---------------------------------------------------------------------------
# P0-5: batch-verify & root_causes honesty
# ---------------------------------------------------------------------------
def test_p0_5_batch_verify_honesty_and_root_causes(tmp_path: Path) -> None:
    p_nan = _write_nan_2p(tmp_path / "nan.s2p")
    f = np.linspace(1.0, 3.0, 11)
    s_gain = np.zeros((11, 2, 2), dtype=np.complex128)
    s_gain[:, 1, 0] = 3.162  # +10 dB gain
    p_gain = _write_ts1_2p_ri(tmp_path / "gain10.s2p", f, s_gain)

    res = _RUNNER.invoke(app, ["batch-verify", str(p_nan), str(p_gain), "--json"])
    assert res.exit_code == 2
    bv = json.loads(res.stdout)
    assert bv["count"] == 2
    assert bv["passed"] == 0
    assert bv["failed"] == 2
    assert bv["verdicts"][0]["ok"] is False
    assert bv["verdicts"][0]["forensics_clean"] is False
    assert "DATA_INTEGRITY_NON_FINITE" in bv["verdicts"][0]["root_causes"]
    assert bv["verdicts"][1]["ok"] is False
    assert bv["verdicts"][1]["forensics_clean"] is False

    # Corrupt noise block -> HARD_VIOLATION FAIL (exit 2) + NOISE_DATA_CORRUPT
    p_noisy = tmp_path / "noisy_bad.s2p"
    p_noisy.write_text(
        "# GHz S RI R 50\n"
        "1.0 0.05 0.0 0.9 0.0 0.9 0.0 0.05 0.0\n"
        "2.0 0.05 0.0 0.9 0.0 0.9 0.0 0.05 0.0\n"
        "1.0 -0.5 0.2 30.0 0.1\n",
        encoding="utf-8",
    )
    rep_noisy = diagnose_network(load_touchstone(p_noisy))
    assert rep_noisy.overall_status == CheckStatus.FAIL
    assert rep_noisy.exit_code == 2
    codes = [c["code"] for c in rep_noisy.metadata["root_causes"]]
    assert "NOISE_DATA_CORRUPT" in codes
    assert "nfmin_min_db" not in (rep_noisy.metadata.get("active_summary") or {})


# ---------------------------------------------------------------------------
# P0-6: array-scan inf / nan guard
# ---------------------------------------------------------------------------
def test_p0_6_array_scan_rejects_inf_and_nan(tmp_path: Path) -> None:
    net = _make_clean_2p()
    p = _write_ts1_2p_ri(tmp_path / "arr.s2p", net.freq_hz / 1e9, net.s)
    pos = json.dumps([[0.0, 0.0], [0.015, 0.0]])

    r_inf = _RUNNER.invoke(
        app, ["array-scan", str(p), "--positions", pos, "--theta-max-deg", "inf", "--json"]
    )
    assert r_inf.exit_code == 3
    r_nan = _RUNNER.invoke(
        app, ["array-scan", str(p), "--positions", pos, "--theta-step-deg", "nan", "--json"]
    )
    assert r_nan.exit_code == 3


# ---------------------------------------------------------------------------
# P1-1 & P1-2: bounds/ unit parsing & illegal physics guards
# ---------------------------------------------------------------------------
def test_p1_1_and_p1_2_bounds_units_and_physics_guards(tmp_path: Path) -> None:
    spec_act = ContractSpec(
        name="act", device=DeviceCapabilities(passive=False, reciprocal=False, num_ports=2)
    )
    spec_pas = ContractSpec(
        name="pas", device=DeviceCapabilities(passive=True, reciprocal=True, num_ports=2)
    )

    # EVM: "5%" and 5 both mean 5.0%
    r_evm_str = EvmSnrPhaseNoiseRule().evaluate(
        spec_act, {"snr_db": 30.0, "target_evm_pct": "5%"}, tmp_path
    )
    r_evm_num = EvmSnrPhaseNoiseRule().evaluate(
        spec_act, {"snr_db": 30.0, "target_evm_pct": 5}, tmp_path
    )
    assert r_evm_str.status == CheckStatus.PASS
    assert r_evm_str.limit == pytest.approx(5.0)
    assert r_evm_num.limit == pytest.approx(5.0)

    # PA efficiency: consistent 70 / "70%" / 0.7; reject 2.0 and 150
    for val in (70, "70%", 0.7):
        r = PaEfficiencyRule().evaluate(
            spec_act,
            {"pa_mode": "class_b", "target_pae": val, "large_signal_gain_db": "20 dB"},
            tmp_path,
        )
        assert r.status == CheckStatus.PASS
    for bad in (1.05, 1.5, 2.0, 150, "150%"):
        assert (
            PaEfficiencyRule()
            .evaluate(
                spec_act,
                {"pa_mode": "class_b", "target_drain_efficiency": bad},
                tmp_path,
            )
            .status
            == CheckStatus.FAIL
        )
        assert (
            DohertyBackoffEfficiencyRule()
            .evaluate(spec_act, {"obo_db": 6.0, "target_drain_efficiency": bad}, tmp_path)
            .status
            == CheckStatus.FAIL
        )
        assert (
            PaThermalJunctionRule()
            .evaluate(
                spec_act,
                {
                    "p_out_dbm": "30 dBm",
                    "pae": bad,
                    "r_th_c_per_w": 5.0,
                    "t_ambient_c": 25.0,
                    "t_j_max_c": 150.0,
                },
                tmp_path,
            )
            .status
            == CheckStatus.FAIL
        )

    # dBm / dBi / dBc/Hz string acceptance
    assert (
        P1dbIip3CubicRule()
        .evaluate(
            spec_act,
            {"memoryless_cubic_compressive": True, "ip1db_dbm": "10 dBm", "iip3_dbm": "19.6 dBm"},
            tmp_path,
        )
        .status
        == CheckStatus.PASS
    )
    assert (
        ThermalMdsSensitivityRule()
        .evaluate(
            spec_act,
            {"bandwidth": "10 MHz", "nf_db": 5.0, "target_sensitivity_dbm": "-90 dBm"},
            tmp_path,
        )
        .status
        == CheckStatus.PASS
    )
    assert (
        ApertureArrayRule()
        .evaluate(
            spec_pas,
            {"aperture_area_m2": 0.01, "freq": "10 GHz", "target_gain_dbi": "15 dBi"},
            tmp_path,
        )
        .status
        == CheckStatus.PASS
    )
    assert (
        PhaseNoiseLeesonJitterRule()
        .evaluate(
            spec_act,
            {
                "f0": "1 GHz",
                "offset_freq": "100 kHz",
                "q_loaded": 50.0,
                "p_sig_dbm": "10 dBm",
                "target_pn_dbc_hz": "-120 dBc/Hz",
            },
            tmp_path,
        )
        .status
        == CheckStatus.PASS
    )
    assert (
        Iip3SfdrCascadeRule()
        .evaluate(
            spec_act,
            {
                "stages": [{"gain_db": "15 dB", "iip3_dbm": "10 dBm"}],
                "target_iip3_dbm": "5 dBm",
            },
            tmp_path,
        )
        .status
        == CheckStatus.PASS
    )
    assert (
        LinkBudgetShannonRule()
        .evaluate(
            spec_act,
            {
                "freq": "2.4 GHz",
                "distance": "100 m",
                "tx_power_dbm": "20 dBm",
                "bandwidth": "1 MHz",
                "target_snr_db": "10 dB",
            },
            tmp_path,
        )
        .status
        == CheckStatus.PASS
    )
    assert (
        RadarRangeEquationRule()
        .evaluate(
            spec_act,
            {
                "freq": "10 GHz",
                "range": "1 km",
                "tx_power_dbm": "40 dBm",
                "tx_gain_dbi": "20 dBi",
                "rcs_m2": 1.0,
                "bandwidth": "1 MHz",
                "target_snr_db": "0 dB",
            },
            tmp_path,
        )
        .status
        == CheckStatus.PASS
    )

    # Illegal physics guards
    r_eff = ApertureArrayRule().evaluate(
        spec_pas,
        {
            "aperture_area_m2": 0.01,
            "freq": "10 GHz",
            "radiation_efficiency": 1.5,
            "target_gain_dbi": 20.0,
        },
        tmp_path,
    )
    assert r_eff.status == CheckStatus.FAIL and r_eff.tier == VerdictTier.HARD_VIOLATION

    r_nf_mds = ThermalMdsSensitivityRule().evaluate(
        spec_act,
        {"bandwidth": "10 MHz", "nf_db": -5.0, "target_sensitivity_dbm": -100.0},
        tmp_path,
    )
    assert r_nf_mds.status == CheckStatus.FAIL and r_nf_mds.tier == VerdictTier.HARD_VIOLATION

    r_nf_pn = PhaseNoiseLeesonJitterRule().evaluate(
        spec_act,
        {
            "f0": "1 GHz",
            "offset_freq": "100 kHz",
            "q_loaded": 50.0,
            "p_sig_dbm": 10.0,
            "nf_db": -5.0,
            "target_pn_dbc_hz": -160.0,
        },
        tmp_path,
    )
    assert r_nf_pn.status == CheckStatus.FAIL and r_nf_pn.tier == VerdictTier.HARD_VIOLATION

    r_chu = ChuHarringtonRule().evaluate(
        spec_pas,
        {
            "ground_plane_mode": "free_space_isolated",
            "min_radiation_efficiency": 0.8,
            "f0": "1 GHz",
            "enclosing_sphere_radius": "10 mm",
            "target_s11_db": -10.0,
            "target_fbw": -0.5,
        },
        tmp_path,
    )
    assert r_chu.status == CheckStatus.OUT_OF_SCOPE

    lp = tmp_path / "lp.json"
    lp.write_text(
        json.dumps(
            {
                "z0_ohm": 50.0,
                "states": [
                    {
                        "freq_ghz": 3.5,
                        "gamma_l": [0.1, 0.0],
                        "pin_w": 0.1,
                        "pout_w": 0.5,
                        "pdc_w": 1.0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="rth_k_per_w"):
        audit_large_signal_file(lp, rth_k_per_w=-5.0)


# ---------------------------------------------------------------------------
# P1-3..P1-8: matching, tdr, diff, pdn, origin, MDIF warning
# ---------------------------------------------------------------------------
def test_p1_3_to_p1_8_physics_services(tmp_path: Path) -> None:
    # P1-3: matching port bounds + Z0 renormalization
    net2 = _make_clean_2p()
    assert synthesize_l_match(net2, port=99)["feasible"] is False
    assert synthesize_l_match(net2, port=0)["feasible"] is False

    r75 = _make_clean_2p(z0=(75.0, 75.0))
    m75 = synthesize_l_match(r75, z0_ohm=50.0, port=1)
    assert m75["feasible"] is True
    assert float(m75["z_load_re_ohm"]) > 70.0  # renormalized ~75 Ohm load, not naive ~55 Ohm

    # P1-4: tdr rejects negative Z0 and uses per-port TS 2.1 [Reference]
    with pytest.raises(ValueError, match="z_ref"):
        check_tdr_profile(net2, z_ref=-50.0)
    ts21_ref = _make_clean_2p(z0=(50.0, 75.0))
    tdr_p2 = check_tdr_profile(ts21_ref, port=2)
    assert tdr_p2.details["z_ref_ohm"] == pytest.approx(75.0)
    diag_ref = diagnose_network(ts21_ref)
    per_port = diag_ref.results[[r.rule_id for r in diag_ref.results].index("checks.tdr")].details[
        "per_port_tdr"
    ]
    assert per_port[0]["z_ref_ohm"] == pytest.approx(50.0)
    assert per_port[1]["z_ref_ohm"] == pytest.approx(75.0)

    # P1-5: diff_networks OUT_OF_SCOPE and consistent Z0 renormalization
    one_f = _make_clean_2p(freqs=np.array([2e9]))
    d_oos = diff_networks(one_f, net2)
    assert d_oos["arbitration_status"] == "OUT_OF_SCOPE"
    assert d_oos["diff_status"] == "OUT_OF_SCOPE"

    d_z0 = diff_networks(net2, r75)
    assert d_z0["overlap_max_mag_diff_db"] is not None
    assert d_z0["overlap_mean_mag_diff_db"] is not None
    assert d_z0["overlap_mean_mag_diff_db"] > 0.5

    # P1-6: pdn explicit shunt_thru_z21 on 1P -> OUT_OF_SCOPE
    s1p = np.full((11, 1, 1), 0.1 + 0j, dtype=np.complex128)
    net1 = NetworkData(freq_hz=np.linspace(1e6, 1e8, 11), s=s1p, z0=np.array([50.0 + 0j]))
    pdn_res = evaluate_pdn_signoff(
        net1, PdnSignoffSpec(vdd_v=1.0, delta_i_max_a=5.0, mode="shunt_thru_z21")
    )
    assert pdn_res.status == CheckStatus.OUT_OF_SCOPE

    # P1-7: invalid origin rejected
    p_clean = _write_ts1_2p_ri(tmp_path / "ok.s2p", net2.freq_hz / 1e9, net2.s)
    assert _RUNNER.invoke(app, ["diagnose", str(p_clean), "--origin", "bogus"]).exit_code == 3
    assert _RUNNER.invoke(app, ["batch-verify", str(p_clean), "--origin", "bogus"]).exit_code == 3

    # P1-8: multi-block MDIF emits warning
    mdf_path = tmp_path / "multi.mdf"
    mdf_path.write_text(
        "VAR corner(int) = 1\n"
        "BEGIN ACDATA\n"
        "% F S11 S12 S21 S22\n"
        "1.0e9 0.0 0.0 0.9 0.0 0.9 0.0 0.0 0.0\n"
        "2.0e9 0.0 0.0 0.9 0.0 0.9 0.0 0.0 0.0\n"
        "END\n"
        "VAR corner(int) = 2\n"
        "BEGIN ACDATA\n"
        "% F S11 S12 S21 S22\n"
        "1.0e9 0.1 0.0 0.8 0.0 0.8 0.0 0.1 0.0\n"
        "2.0e9 0.1 0.0 0.8 0.0 0.8 0.0 0.1 0.0\n"
        "END\n",
        encoding="utf-8",
    )
    with pytest.warns(UserWarning, match="2 sweep blocks"):
        load_touchstone(mdf_path)


# ---------------------------------------------------------------------------
# P2-1..P2-9: crash boundaries, silent flags, web export, formats, drift
# ---------------------------------------------------------------------------
def test_p2_regression_suite(tmp_path: Path) -> None:
    net2 = _make_clean_2p()
    p_clean = _write_ts1_2p_ri(tmp_path / "ok.s2p", net2.freq_hz / 1e9, net2.s)

    # P2-1: vna-12term non-numeric freqs -> exit 3
    bad_eb = tmp_path / "eb_bad.json"
    bad_eb.write_text(json.dumps({"freqs_hz": ["abc"], "error_terms": {}}), encoding="utf-8")
    assert _RUNNER.invoke(app, ["vna-12term", str(bad_eb)]).exit_code == 3

    # P2-2: corrupt rfpack zip -> MCP error dict & CLI exit 3
    bad_zip = tmp_path / "bad.rfpack.zip"
    bad_zip.write_bytes(b"not a zip file")
    m_rp = mcp_server.rf_inspect_rfpack(str(bad_zip))
    assert m_rp["exit_code"] == 3 and m_rp["is_error"] is True
    assert _RUNNER.invoke(app, ["rfpack-inspect", str(bad_zip)]).exit_code == 3

    # P2-2b: valid zip with corrupt embedded Touchstone -> CLI exit 3
    bad_ts_zip = tmp_path / "corrupt_ts.rfpack.zip"
    with zipfile.ZipFile(bad_ts_zip, "w") as zf:
        ts_bytes = b"not valid touchstone data"
        import hashlib

        sha = hashlib.sha256(ts_bytes).hexdigest()
        zf.writestr("dut.s2p", ts_bytes)
        zf.writestr(
            "manifest.json",
            json.dumps(
                {
                    "schema_version": "1.0",
                    "touchstone_name": "dut.s2p",
                    "touchstone_sha256": sha,
                    "payloads": {},
                }
            ),
        )
    assert _RUNNER.invoke(app, ["rfpack-inspect", str(bad_ts_zip)]).exit_code == 3

    # P2-3: MCP rf_audit_fixture negative z_ref -> error dict
    m_fx = mcp_server.rf_audit_fixture(str(p_clean), mode="2x-thru", z_ref_ohm=-50.0)
    assert m_fx["exit_code"] == 3 and m_fx["is_error"] is True

    # P2-4: Web /api/cascade & /api/batch malformed types -> 4xx (not 500)
    c_cas, _, _ = handle_api_request(
        "POST",
        "/api/cascade",
        "",
        json.dumps({"stages": [123]}).encode("utf-8"),
        datasets_dir=tmp_path,
        content_type="application/json",
    )
    assert c_cas == 422
    c_bat, _, _ = handle_api_request(
        "POST",
        "/api/batch",
        "",
        json.dumps({"contract_yaml": _SIMPLE_CONTRACT, "uploads": 123}).encode("utf-8"),
        datasets_dir=tmp_path,
        content_type="application/json",
    )
    assert c_bat == 400

    # P2-5: silent/conflicting CLI flags -> exit 3
    assert _RUNNER.invoke(app, ["stability", str(p_clean), "--band-low", "2 GHz"]).exit_code == 3
    cfg = tmp_path / "c.yaml"
    cfg.write_text(_SIMPLE_CONTRACT, encoding="utf-8")
    assert _RUNNER.invoke(app, ["check", str(cfg), "--format", "cli,json"]).exit_code == 3
    assert (
        _RUNNER.invoke(app, ["diff", str(p_clean), str(p_clean), "--markdown", "--json"]).exit_code
        == 3
    )
    list_json = tmp_path / "list.json"
    list_json.write_text("[]", encoding="utf-8")
    assert _RUNNER.invoke(app, ["diff-reports", str(list_json), str(list_json)]).exit_code == 3
    runs_dir = tmp_path / "bad_runs"
    runs_dir.mkdir()
    (runs_dir / "empty.json").write_text("[]", encoding="utf-8")
    assert _RUNNER.invoke(app, ["score-runs", str(runs_dir)]).exit_code == 3
    assert _RUNNER.invoke(app, ["mutate-task", "bandpass_filter", "--count", "0"]).exit_code == 3

    # P2-6: Web /api/export YAML no double extension
    c_exp, _, raw_exp = handle_api_request(
        "POST",
        "/api/export",
        "",
        json.dumps({"dataset": "__builtin_bpf_3p5ghz.s2p", "format": "yaml"}).encode("utf-8"),
        datasets_dir=tmp_path,
        content_type="application/json",
    )
    assert c_exp == 200
    exp_doc = json.loads(raw_exp.decode("utf-8"))
    assert exp_doc["filename"] == "__builtin_bpf_3p5ghz.rfauto-contract.yaml"
    parsed_yml = yaml.safe_load(exp_doc["content"])
    assert parsed_yml["artifacts"]["nominal"] == "./__builtin_bpf_3p5ghz.s2p"

    # P2-7: version banner uses __version__ (no stale v1.1.0)
    srv_src = Path(__file__).resolve().parents[2] / "src/rfauto_contract/web/server.py"
    assert "v1.1.0" not in srv_src.read_text(encoding="utf-8")
    assert __version__ == "1.4.4"

    # P2-8: TS 2.1 and CITIFILE preserve NaN S-parameters for forensics
    p_ts21_nan = tmp_path / "nan_v21.ts"
    p_ts21_nan.write_text(
        "[Version] 2.1\n"
        "# GHz S RI R 50\n"
        "[Number of Ports] 2\n"
        "[Two-Port Data Order] 21_12\n"
        "[Number of Frequencies] 2\n"
        "[Network Data]\n"
        "1.0 nan 0.0 0.9 0.0 0.9 0.0 0.05 0.0\n"
        "2.0 0.05 0.0 0.9 0.0 0.9 0.0 0.05 0.0\n"
        "[End]\n",
        encoding="utf-8",
    )
    rep_ts21 = diagnose_network(load_touchstone(p_ts21_nan))
    assert rep_ts21.overall_status == CheckStatus.FAIL and rep_ts21.exit_code == 2

    p_cti_nan = tmp_path / "nan.cti"
    p_cti_nan.write_text(
        "CITIFILE A.01.00\n"
        "NAME nan_cti\n"
        "VAR FREQ MAG 2\n"
        "DATA S[1,1] RI\n"
        "VAR_LIST_BEGIN\n1.0e9\n2.0e9\nVAR_LIST_END\n"
        "BEGIN\nnan,0.0\n0.05,0.0\nEND\n",
        encoding="utf-8",
    )
    rep_cti = diagnose_network(load_touchstone(p_cti_nan))
    assert rep_cti.overall_status == CheckStatus.FAIL and rep_cti.exit_code == 2

    # P2-9: CLI / MCP parity
    assert "ctle_boost_db" in mcp_server.rf_audit_si_pi_channel.__code__.co_varnames
    assert "dfe_taps" in mcp_server.rf_audit_si_pi_channel.__code__.co_varnames
    assert "mode" in mcp_server.rf_audit_pdn_signoff.__code__.co_varnames
    assert "eps_eff" in mcp_server.rf_audit_fixture.__code__.co_varnames
    si_help_raw = _RUNNER.invoke(
        app, ["si-pi", "--help"], env={"NO_COLOR": "1", "TERM": "dumb"}
    ).stdout
    si_help = re.sub(r"\x1b\[[0-9;]*m", "", si_help_raw)
    assert "--optimize-eq" in si_help and "--fext" in si_help and "--next" in si_help

    # Write a clean file sanity check via write_touchstone so unused import isn't flagged
    assert write_touchstone(net2, tmp_path / "wt.s2p").is_file()
