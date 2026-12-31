"""Wave W2 tests: IEEE 1597.1 FSV, consensus, IEEE 370 fixture, undersampling, TDR & UI."""

from __future__ import annotations

import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from typer.testing import CliRunner

from rfauto_contract.checks.arbitration import (
    _detect_port_polarity_fast,
    arbitrate_consensus,
    arbitrate_solvers,
    compute_fsv_metrics,
)
from rfauto_contract.checks.fixture_forensics import (
    check_deembed_quality,
    check_fixture_2x_thru,
)
from rfauto_contract.checks.time_domain import compute_tdr_profile
from rfauto_contract.checks.undersampling import check_undersampling
from rfauto_contract.core.enums import CheckStatus
from rfauto_contract.core.models import NetworkData
from rfauto_contract.integrations.cli import app
from rfauto_contract.io.rfpack import export_rfpack
from rfauto_contract.io.touchstone import write_touchstone
from rfauto_contract.services.diagnosis import diagnose_network

runner = CliRunner()


def _make_line(
    freqs: np.ndarray,
    *,
    delay_s: float = 120e-12,
    atten: float = 0.88,
    s11_amp: float = 0.08,
    s22_amp: float = 0.08,
) -> NetworkData:
    s = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s[:, 0, 0] = s11_amp * np.exp(-1j * 2.0 * math.pi * freqs * 15e-12)
    s[:, 1, 1] = s22_amp * np.exp(-1j * 2.0 * math.pi * freqs * 15e-12)
    s[:, 1, 0] = s[:, 0, 1] = atten * np.exp(-1j * 2.0 * math.pi * freqs * delay_s)
    return NetworkData(freq_hz=freqs, s=s, z0=np.full(2, 50.0 + 0j), name="line")


def test_ieee_1597_fsv_grades_and_long_line_mag_phase_resampling() -> None:
    freqs = np.linspace(1e9, 10e9, 161)
    y1 = -1.2 - 0.1 * (freqs / 1e9) - 2.0 * np.exp(-((freqs - 5.5e9) / 0.8e9) ** 2)
    fsv_id = compute_fsv_metrics(freqs, y1, y1)
    assert fsv_id["gdm"] == pytest.approx(0.0, abs=1e-9)
    assert fsv_id["grade"] == "Excellent"

    y_small = y1 + 0.08 * np.sin(2.0 * math.pi * freqs / 3e9)
    fsv_sm = compute_fsv_metrics(freqs, y1, y_small)
    assert fsv_sm["adm"] >= 0.0 and fsv_sm["fdm"] >= 0.0 and fsv_sm["gdm"] > 0.0
    assert fsv_sm["grade"] in {"Excellent", "Very Good", "Good"}

    y_bad = y1 - 8.0 * np.exp(-((freqs - 3.0e9) / 0.4e9) ** 2) + 4.0
    fsv_bd = compute_fsv_metrics(freqs, y1, y_bad)
    assert fsv_bd["gdm"] > fsv_sm["gdm"]
    assert fsv_bd["grade"] in {"Fair", "Poor", "Very Poor"}

    # Electrically long line (phase advances > 360 deg over coarse grid):
    # magnitude + unwrapped-phase resampling must stay near-exact across shifted grids.
    f_a = np.linspace(1e9, 6e9, 41)
    f_b = np.linspace(1e9, 6e9, 53)
    net_a = _make_line(f_a, delay_s=1.2e-9, atten=0.92, s11_amp=0.05, s22_amp=0.05)
    net_b = _make_line(f_b, delay_s=1.2e-9, atten=0.92, s11_amp=0.05, s22_amp=0.05)
    res = arbitrate_solvers(net_a, net_b)
    assert res.status == CheckStatus.PASS
    assert res.details["max_mag_diff_db"] < 0.05
    assert res.details["fsv"]["grade"] == "Excellent"


def test_large_port_polarity_graph_and_k3_consensus() -> None:
    # 8-port network with ports 3, 5, 7 flipped (indices 2, 4, 6)
    freqs = np.linspace(1e9, 4e9, 25)
    rng = np.random.default_rng(17)
    s_pri = 0.05 * (rng.normal(size=(25, 8, 8)) + 1j * rng.normal(size=(25, 8, 8)))
    for i in range(8):
        s_pri[:, i, i] = 0.1
        if i + 1 < 8:
            s_pair = 0.5 * np.exp(-1j * 2 * math.pi * freqs * 1e-11)
            s_pri[:, i, i + 1] = s_pri[:, i + 1, i] = s_pair
    # Build symmetric matrix
    s_pri = 0.5 * (s_pri + np.swapaxes(s_pri, 1, 2))
    true_pol = np.array([1, 1, -1, 1, -1, 1, -1, 1], dtype=np.float64)
    pmat = np.outer(true_pol, true_pol)
    s_sec = s_pri * pmat[None, :, :]
    got_pol = _detect_port_polarity_fast(s_pri, s_sec)
    assert got_pol == [int(x) for x in true_pol]

    # Consensus arbitration: 3 matching solvers + 1 outlier
    n1 = _make_line(freqs, delay_s=100e-12, atten=0.90)
    n2 = _make_line(freqs, delay_s=100e-12, atten=0.895)
    n3 = _make_line(freqs, delay_s=100e-12, atten=0.905)
    n_bad_s = n1.s.copy()
    n_bad_s[:, 1, 0] = n_bad_s[:, 0, 1] = 0.35 * np.exp(-1j * 2 * math.pi * freqs * 100e-12)
    n_bad_s[:, 0, 0] = n_bad_s[:, 1, 1] = 0.65
    n_bad = NetworkData(freq_hz=freqs, s=n_bad_s, z0=np.full(2, 50.0 + 0j), name="outlier")

    cons = arbitrate_consensus({"s1": n1, "s2": n2, "s3": n3, "bad": n_bad})
    assert cons["medoid"] in {"s1", "s2", "s3"}
    assert "bad" in cons["outliers"]
    assert cons["consensus_grade"] in {"Excellent", "Very Good"}
    assert len(cons["gdm_matrix"]) == 4

    with pytest.raises(ValueError, match="at least 3"):
        arbitrate_consensus({"s1": n1, "s2": n2})


def test_ieee_370_fixture_and_deembed_forensics() -> None:
    freqs = np.linspace(0.0, 20e9, 201)
    # 1. Clean 2x-Thru fixture
    clean_net = _make_line(freqs, delay_s=150e-12, atten=0.93, s11_amp=0.03, s22_amp=0.03)
    r_clean = check_fixture_2x_thru(clean_net)
    assert r_clean.details["classification"] == "CLEAN"
    assert r_clean.status == CheckStatus.PASS

    r_de_clean = check_deembed_quality(clean_net)
    assert r_de_clean.details["classification"] == "CLEAN"
    assert r_de_clean.status == CheckStatus.PASS

    # 2. Asymmetric fixture (genuinely passive: atten=0.80)
    asym_net = _make_line(freqs, delay_s=150e-12, atten=0.80, s11_amp=0.04, s22_amp=0.22)
    r_asym = check_fixture_2x_thru(asym_net)
    assert r_asym.details["classification"] == "FIXTURE_ASYMMETRY"

    # 3. Non-passive fixture (no silent clamping)
    np_net = _make_line(freqs, delay_s=150e-12, atten=1.18, s11_amp=0.02, s22_amp=0.02)
    r_np = check_fixture_2x_thru(np_net)
    assert r_np.details["classification"] == "FIXTURE_NON_PASSIVE"
    assert r_np.status == CheckStatus.FAIL

    # 4. Over-de-embedded DUT (negative delay / acausal precursor spike)
    s_over = clean_net.s.copy()
    s_over[:, 0, 0] = 0.35 * np.exp(+1j * 2.0 * math.pi * freqs * 250e-12)
    s_over[:, 1, 1] = 0.35 * np.exp(+1j * 2.0 * math.pi * freqs * 250e-12)
    s_over[:, 1, 0] = s_over[:, 0, 1] = 0.70 * np.exp(-1j * 2.0 * math.pi * freqs * 150e-12)
    r_over = check_deembed_quality(
        NetworkData(freq_hz=freqs, s=s_over, z0=np.full(2, 50.0 + 0j))
    )
    assert r_over.details["classification"] == "FIXTURE_OVER_DEEMBED"

    # 5. Under-de-embedded DUT (large residual launch step at t=0+)
    s_under = clean_net.s.copy()
    s_under[:, 0, 0] = 0.25
    s_under[:, 1, 1] = 0.25
    s_under[:, 1, 0] = s_under[:, 0, 1] = 0.75 * np.exp(-1j * 2.0 * math.pi * freqs * 150e-12)
    r_under = check_deembed_quality(
        NetworkData(freq_hz=freqs, s=s_under, z0=np.full(2, 50.0 + 0j))
    )
    assert r_under.details["classification"] == "FIXTURE_UNDER_DEEMBED"


def test_undersampling_warnings_and_n8_crosstalk_coverage() -> None:
    freqs = np.linspace(1e9, 10e9, 41)
    # 8-port network with weak crosstalk notch hidden on off-diagonal (2, 5)
    s = np.zeros((41, 8, 8), dtype=np.complex128)
    for i in range(8):
        s[:, i, i] = 0.08
    # Put baseline crosstalk at -20 dB on (2,5) with a sharp 1-point notch
    s[:, 2, 5] = s[:, 5, 2] = 0.1
    s[20, 2, 5] = s[20, 5, 2] = 0.005
    net8 = NetworkData(freq_hz=freqs, s=s, z0=np.full(8, 50.0 + 0j))
    res = check_undersampling(net8)
    assert res.details["pairs_checked"] >= 16
    assert res.status == CheckStatus.WARN

    # Forced AAA failure must emit explicit telemetry in details["aaa_warnings"]
    with patch("rfauto_contract.checks.undersampling.aaa_fit", side_effect=RuntimeError("boom")):
        res_warn = check_undersampling(_make_line(freqs))
    assert len(res_warn.details["aaa_warnings"]) >= 1
    assert res_warn.details["aaa_warnings"][0]["error_type"] == "RuntimeError"
    assert len(res_warn.details["aaa_fallback_pairs"]) >= 1


def test_multiport_tdr_hermitian_dc_and_rfproof_ui_polish(tmp_path: Path) -> None:
    # Non-DC sweep with port-2 strong precursor anomaly
    freqs = np.linspace(2e9, 12e9, 81)
    s = np.zeros((81, 2, 2), dtype=np.complex128)
    s[:, 0, 0] = 0.06 * np.exp(-1j * 2.0 * math.pi * freqs * 30e-12)
    s[:, 1, 1] = 0.30 * np.exp(+1j * 2.0 * math.pi * freqs * 220e-12)
    s[:, 1, 0] = s[:, 0, 1] = 0.85 * np.exp(-1j * 2.0 * math.pi * freqs * 100e-12)
    net = NetworkData(freq_hz=freqs, s=s, z0=np.full(2, 50.0 + 0j))

    prof = compute_tdr_profile(net, port=1, taper_frac=0.05)
    assert math.isfinite(prof.z_min_ohm) and math.isfinite(prof.z_max_ohm)

    rep = diagnose_network(net, name="two_port_tdr")
    tdr_res = next(r for r in rep.results if r.rule_id == "checks.tdr")
    assert tdr_res.details["ports_checked"] == 2
    assert len(tdr_res.details["per_port_tdr"]) == 2
    assert tdr_res.details["per_port_tdr"][1]["precursor_energy_ratio"] > (
        tdr_res.details["per_port_tdr"][0]["precursor_energy_ratio"]
    )

    # Verify W1 browser UI polish in rfpack-inspect --html
    s2p = write_touchstone(net, tmp_path / "nom.s2p")
    bundle = export_rfpack(
        tmp_path / "w2_ui.rfpack.zip",
        s2p,
        gradients={"dS11_dL": -0.35},
        corner_manifest={"schema_version": "1.0", "corners": []},
        contract_mask={"schema_version": "1.0", "bands": []},
    )
    html_out = tmp_path / "w2_proof.html"
    r_cli = runner.invoke(app, ["rfpack-inspect", str(bundle), "--html", str(html_out)])
    assert r_cli.exit_code == 1, r_cli.output
    html_doc = html_out.read_text(encoding="utf-8")
    assert "http://" not in html_doc
    assert "https://" not in html_doc
    assert "oscilloscope" not in html_doc
    assert ".canvas-box svg { display: block; max-width: 100%; height: auto;" in html_doc
    assert "td.nowrap { white-space: nowrap; }" in html_doc
    assert 'fill="var(--plot)"' in html_doc
    assert "pl_gradients" in html_doc
    assert "pl_corner_manifest" in html_doc
    assert "pl_contract_mask" in html_doc


def test_fsv_low_loss_near_zero_db_and_consensus_regression() -> None:
    """Regression: 0.035 dB delta near 0 dB must stay Excellent, not trip 0 dB ODM singularity."""
    freqs = np.linspace(5e9, 15e9, 81)
    c1_db = 20.0 * np.log10(0.9995 + 1e-4 * np.sin(2.0 * math.pi * freqs / 3e9))
    c2_db = 20.0 * np.log10(0.9995 * 0.996 + 2e-4 * np.cos(2.0 * math.pi * freqs / 2.7e9))
    fsv_near = compute_fsv_metrics(freqs, c1_db, c2_db)
    assert fsv_near["gdm"] < 0.1
    assert fsv_near["grade"] == "Excellent"

    n1 = _make_line(freqs, delay_s=80e-12, atten=0.9995, s11_amp=0.01, s22_amp=0.01)
    n2 = _make_line(freqs, delay_s=80e-12, atten=0.9995 * 0.996, s11_amp=0.01, s22_amp=0.01)
    n3 = _make_line(freqs, delay_s=80e-12, atten=0.9995 * 0.998, s11_amp=0.01, s22_amp=0.01)
    bad = _make_line(freqs, delay_s=80e-12, atten=0.65, s11_amp=0.35, s22_amp=0.35)

    cons = arbitrate_consensus({"n1": n1, "n2": n2, "n3": n3, "bad": bad})
    assert cons["outliers"] == ["bad"]
    assert cons["medoid"] in {"n1", "n2", "n3"}
    assert cons["consensus_grade"] in {"Excellent", "Very Good"}

