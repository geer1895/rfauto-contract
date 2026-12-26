"""Synthetic regression tests for NDF loop stability and raw .xnp / Load-Pull forensics."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from rfauto_contract.bounds.stability_circles import compute_ndf_loop_stability
from rfauto_contract.checks.large_signal_forensics import (
    audit_large_signal_file,
    parse_load_pull_file,
    parse_xnp_file,
)
from rfauto_contract.integrations.cli import app

runner = CliRunner()


def _write_s2p(path: Path, freqs_hz: np.ndarray, s: np.ndarray, z0: float = 50.0) -> None:
    lines = [f"# HZ S RI R {z0:g}"]
    for i, f in enumerate(freqs_hz):
        s11, s12, s21, s22 = s[i, 0, 0], s[i, 0, 1], s[i, 1, 0], s[i, 1, 1]
        lines.append(
            f"{f:.6e} {s11.real:.9e} {s11.imag:.9e} {s21.real:.9e} {s21.imag:.9e} "
            f"{s12.real:.9e} {s12.imag:.9e} {s22.real:.9e} {s22.imag:.9e}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_ndf_stable_2pole_loop_and_margins() -> None:
    w0 = 1.0
    freqs = np.logspace(-2, 3, 1500)
    s = 1j * freqs
    rr = 10.0 / (1.0 + s / w0) ** 2
    res = compute_ndf_loop_stability(freqs, return_ratios=rr)
    assert res["status"] == "PASS"
    assert res["exit_code"] == 0
    assert res["rhp_poles_estimated"] == 0
    assert res["origin_zero_crossing"] is False
    assert res["open_contour"] is False
    assert res["phase_margin_deg"] is not None
    assert 30.0 < res["phase_margin_deg"] < 45.0  # analytic ~36.8 deg for K=10 2-pole
    json.dumps(res, allow_nan=False)

    # Margin breach -> exit 1
    res_fail = compute_ndf_loop_stability(freqs, return_ratios=rr, min_phase_margin_deg=60.0)
    assert res_fail["status"] == "FAIL"
    assert res_fail["exit_code"] == 1


def test_ndf_unstable_3pole_loop_hard_violation() -> None:
    # RR(s) = 12 / (1 + s)^3 has 2 RHP closed-loop poles.
    freqs = np.logspace(-2, 3, 2000)
    s = 1j * freqs
    rr = 12.0 / (1.0 + s) ** 3
    res = compute_ndf_loop_stability(freqs, return_ratios=rr)
    assert res["status"] == "HARD_VIOLATION"
    assert res["exit_code"] == 2
    assert res["rhp_poles_estimated"] == 2
    assert res["gain_margin_db"] is not None
    assert res["gain_margin_db"] < 0.0
    json.dumps(res, allow_nan=False)


def test_ndf_multistage_platzker_and_loop_matrix() -> None:
    freqs = np.logspace(-2, 3, 1500)
    s = 1j * freqs
    rr1 = 4.0 / (1.0 + s) ** 2
    rr2 = 12.0 / (1.0 + s / 2.0) ** 3
    rr_2d = np.column_stack([rr1, rr2])

    res_ms = compute_ndf_loop_stability(freqs, return_ratios=rr_2d)
    assert res_ms["input_mode"] == "multistage_rr"
    assert res_ms["n_loops"] == 2
    assert res_ms["status"] == "HARD_VIOLATION"
    assert res_ms["exit_code"] == 2
    assert res_ms["rhp_poles_estimated"] == 2

    # Diagonal loop matrix gives identical NDF = det(I + L)
    lm = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    lm[:, 0, 0] = rr1
    lm[:, 1, 1] = rr2
    res_lm = compute_ndf_loop_stability(freqs, loop_matrices=lm)
    assert res_lm["input_mode"] == "loop_matrix"
    assert res_lm["exit_code"] == 2
    assert res_lm["min_ndf_dist"] == pytest.approx(res_ms["min_ndf_dist"], abs=1e-6)


def test_ndf_undersampled_and_cli_exit_codes(tmp_path: Path) -> None:
    # Very coarse frequency grid -> OUT_OF_SCOPE (exit 0)
    freqs_coarse = np.array([1.0, 2.0, 100.0])
    s = 1j * freqs_coarse
    rr_coarse = 12.0 / (1.0 + s) ** 3
    res_oos = compute_ndf_loop_stability(freqs_coarse, return_ratios=rr_coarse)
    assert res_oos["status"] == "OUT_OF_SCOPE"
    assert res_oos["exit_code"] == 0
    assert res_oos["undersampled"] is True

    # CLI exit 0 (stable), exit 1 (strict asymptote breach), exit 2 (unstable), exit 3 (malformed)
    f_ok = np.logspace(-2, 3, 400)
    rr_ok = 5.0 / (1.0 + 1j * f_ok) ** 2
    p_ok = tmp_path / "ndf_ok.json"
    p_ok.write_text(
        json.dumps(
            {
                "freqs_hz": f_ok.tolist(),
                "return_ratios": [[float(v.real), float(v.imag)] for v in rr_ok],
            }
        ),
        encoding="utf-8",
    )
    r0 = runner.invoke(app, ["ndf-stability", str(p_ok), "--json"])
    assert r0.exit_code == 0, r0.output
    assert json.loads(r0.output)["status"] == "PASS"

    # Open contour + --strict-asymptote -> exit 1
    f_open = np.linspace(0.5, 1.5, 100)
    rr_open = 5.0 / (1.0 + 1j * f_open) ** 2
    p_open = tmp_path / "ndf_open.json"
    p_open.write_text(
        json.dumps(
            {
                "freqs_hz": f_open.tolist(),
                "ndf": [[float((1 + v).real), float((1 + v).imag)] for v in rr_open],
            }
        ),
        encoding="utf-8",
    )
    r1 = runner.invoke(
        app, ["ndf-stability", str(p_open), "--strict-asymptote", "--json"]
    )
    assert r1.exit_code == 1

    # Unstable -> exit 2
    rr_bad = 12.0 / (1.0 + 1j * f_ok) ** 3
    p_bad = tmp_path / "ndf_bad.json"
    p_bad.write_text(
        json.dumps(
            {
                "freqs_hz": f_ok.tolist(),
                "return_ratios": [[float(v.real), float(v.imag)] for v in rr_bad],
            }
        ),
        encoding="utf-8",
    )
    r2 = runner.invoke(app, ["ndf-stability", str(p_bad), "--json"])
    assert r2.exit_code == 2

    # Missing freqs_hz -> exit 3
    p_err = tmp_path / "ndf_err.json"
    p_err.write_text(json.dumps({"ndf": [[1.0, 0.0]]}), encoding="utf-8")
    r3 = runner.invoke(app, ["ndf-stability", str(p_err)])
    assert r3.exit_code == 3


def test_xnp_pass_mismatch_and_energy_violation(tmp_path: Path) -> None:
    freqs = np.array([2.0e9, 3.0e9])
    s_ref = np.zeros((2, 2, 2), dtype=np.complex128)
    s_ref[:, 0, 0] = 0.1 + 0.0j
    s_ref[:, 1, 0] = 2.0 + 0.0j
    s_ref[:, 0, 1] = 0.02 + 0.0j
    s_ref[:, 1, 1] = 0.15 + 0.0j
    s2p_path = tmp_path / "small.s2p"
    _write_s2p(s2p_path, freqs, s_ref)

    # Valid text .xnp matching .s2p
    xnp_ok = tmp_path / "ok.xnp"
    xnp_ok.write_text(
        "\n".join(
            [
                "# GHZ R 50",
                "freq pin_dbm xs11_re xs11_im xs21_re xs21_im xs12_re xs12_im xs22_re xs22_im "
                "xt21_re xt21_im pout_dbm pdc_w pae_pct",
                "2.0 -10.0 0.10 0.0 2.00 0.0 0.02 0.0 0.15 0.0 0.02 0.0 -4.0 0.01 3.0",
                "3.0 -10.0 0.11 0.0 1.99 0.0 0.02 0.0 0.14 0.0 0.01 0.0 -4.0 0.01 3.0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    parsed = parse_xnp_file(xnp_ok)
    assert len(parsed["points"]) == 2
    res_ok = audit_large_signal_file(xnp_ok, small_signal_s2p=s2p_path)
    assert res_ok["status"] == "PASS"
    assert res_ok["exit_code"] == 0
    assert res_ok["passivity_enforced_silently"] is False

    # Small-signal mismatch vs .s2p -> Tier-2 FAIL (exit 1)
    s_diff = s_ref.copy()
    s_diff[:, 1, 0] = 3.5 + 0.0j
    s2p_diff = tmp_path / "diff.s2p"
    _write_s2p(s2p_diff, freqs, s_diff)
    res_mis = audit_large_signal_file(xnp_ok, small_signal_s2p=s2p_diff)
    assert res_mis["status"] == "FAIL"
    assert res_mis["exit_code"] == 1

    # Energy violation in JSON .xnp -> HARD_VIOLATION (exit 2)
    xnp_bad = tmp_path / "bad.xnp"
    xnp_bad.write_text(
        json.dumps(
            {
                "z0_ohm": 50.0,
                "points": [
                    {
                        "freq_ghz": 2.0,
                        "pin_dbm": 10.0,
                        "x_s": [[[0.1, 0.0], [0.02, 0.0]], [[2.0, 0.0], [0.1, 0.0]]],
                        "pout_dbm": 35.0,  # 3.16 W > 0.01 W + 1.0 W
                        "pdc_w": 1.0,
                        "pae_pct": 50.0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    res_bad = audit_large_signal_file(xnp_bad)
    assert res_bad["status"] == "HARD_VIOLATION"
    assert res_bad["exit_code"] == 2


def test_load_pull_pass_soa_fail_and_hard_violations(tmp_path: Path) -> None:
    # Valid CSV load-pull (Pin=20 dBm = 0.1 W, Pout=30 dBm = 1.0 W, Pdc=2.0 W -> PAE=45%, DE=50%)
    lp_ok = tmp_path / "lp_ok.csv"
    lp_ok.write_text(
        "freq_ghz,gamma_l_re,gamma_l_im,pin_dbm,pout_dbm,pdc_w,pae_pct,drain_eff_pct,imd3_dbc\n"
        "3.5,0.2,0.1,20.0,30.0,2.0,45.0,50.0,-32.0\n"
        "3.5,-0.3,0.4,20.0,29.0,2.0,34.72,39.72,-35.5\n",
        encoding="utf-8",
    )
    parsed = parse_load_pull_file(lp_ok)
    assert len(parsed["states"]) == 2
    r0 = runner.invoke(app, ["large-signal", str(lp_ok), "--json"])
    assert r0.exit_code == 0, r0.output
    data0 = json.loads(r0.output)
    assert data0["opt_pae"] == pytest.approx(45.0, abs=1e-4)
    assert data0["opt_imd3_dbc"] == pytest.approx(-35.5, abs=1e-4)

    # Thermal SOA breach -> exit 1 (row 2 worst: Pdiss=2.0+0.1-10**(-0.1)=1.3057 W -> 220.85 C)
    r1 = runner.invoke(
        app, ["large-signal", str(lp_ok), "--rth", "150", "--tj-max", "150", "--json"]
    )
    assert r1.exit_code == 1
    assert json.loads(r1.output)["thermal_summary"]["tj_est_c"] == pytest.approx(220.85, abs=0.1)

    # |Gamma_L| > 1 and PAE = 115% -> exit 2
    lp_bad = tmp_path / "lp_bad.lp"
    lp_bad.write_text(
        "gamma_l_re gamma_l_im pin_dbm pout_dbm pdc_w pae_pct\n"
        "1.2 0.1 20.0 30.0 2.0 115.0\n",
        encoding="utf-8",
    )
    r2 = runner.invoke(app, ["large-signal", str(lp_bad), "--json"])
    assert r2.exit_code == 2
    d2 = json.loads(r2.output)
    assert any("Gamma_L" in msg for msg in d2["hard_violations"])
    assert any("PAE=115.00%" in msg for msg in d2["hard_violations"])

    # Malformed file -> exit 3
    lp_err = tmp_path / "bad.csv"
    lp_err.write_text("col_a,col_b\n1,2\n", encoding="utf-8")
    r3 = runner.invoke(app, ["large-signal", str(lp_err)])
    assert r3.exit_code == 3
