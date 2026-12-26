"""Synthetic regression tests for phased-array ARC/scan-blindness and causality warning hygiene."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from rfauto_contract.bounds.mimo_tarc_ecc import (
    MimoTarcEccRule,
    compute_phased_array_active_scan,
)
from rfauto_contract.checks.causality import check_causality
from rfauto_contract.core.enums import CheckStatus
from rfauto_contract.core.models import ContractSpec, DeviceCapabilities, NetworkData
from rfauto_contract.integrations.cli import app

runner = CliRunner()
_C0 = 299_792_458.0


def _write_s2p(path: Path, freqs_hz: np.ndarray, s: np.ndarray, z0: float = 50.0) -> None:
    lines = [f"# HZ S RI R {z0:g}"]
    for i, f in enumerate(freqs_hz):
        s11, s12, s21, s22 = s[i, 0, 0], s[i, 0, 1], s[i, 1, 0], s[i, 1, 1]
        lines.append(
            f"{f:.6e} {s11.real:.9e} {s11.imag:.9e} {s21.real:.9e} {s21.imag:.9e} "
            f"{s12.real:.9e} {s12.imag:.9e} {s22.real:.9e} {s22.imag:.9e}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_uncoupled_array_arc_matches_sii_at_all_angles() -> None:
    freqs = np.linspace(9.0e9, 11.0e9, 5)
    s = np.zeros((5, 4, 4), dtype=np.complex128)
    diag = np.array([0.1, 0.2j, -0.15, 0.05 - 0.05j])
    for i in range(4):
        s[:, i, i] = diag[i]
    net = NetworkData(freq_hz=freqs, s=s, z0=np.full(4, 50.0, dtype=np.complex128))
    lam = _C0 / 10.0e9
    positions = [[k * 0.5 * lam, 0.0] for k in range(4)]

    res = compute_phased_array_active_scan(
        net,
        element_positions_m=positions,
        scan_angles_deg=[(0.0, 0.0), (30.0, 0.0), (60.0, 0.0), (45.0, 90.0)],
    )
    assert res["exit_code"] == 0
    assert res["status"] == "PASS"
    expected_tarc = float(np.linalg.norm(diag) / np.sqrt(4.0))
    assert res["worst_active_gamma"] == pytest.approx(0.2, abs=1e-12)
    assert res["worst_tarc"] == pytest.approx(expected_tarc, abs=1e-12)
    assert res["worst_active_vswr"] == pytest.approx(1.5, abs=1e-12)
    assert res["scan_blindness_detected"] is False
    assert res["reverse_power_hazard_detected"] is False
    assert res["passivity_enforced_silently"] is False


def test_coupled_passive_array_triggers_blindness_and_reverse_power() -> None:
    # Strictly passive symmetric 2-port coupled network (sigma_max == 0.95 < 1.0) where weighted
    # excitation a = [1.0, 0.4] drives port 2 active reflection |Gamma_2| > 1.0 (reverse power).
    freqs = np.array([10.0e9, 10.5e9])
    s_one = np.array(
        [
            [0.35, 0.60],
            [0.60, 0.35],
        ],
        dtype=np.complex128,
    )
    s = np.broadcast_to(s_one, (2, 2, 2)).copy()
    net = NetworkData(freq_hz=freqs, s=s, z0=np.full(2, 50.0, dtype=np.complex128))
    lam = _C0 / 10.0e9
    positions = [[0.0, 0.0], [0.5 * lam, 0.0]]

    # Equal weights at theta=0 -> Gamma_m = 0.35 + 0.60 = 0.95 (blindness >= 0.90)
    res_blind = compute_phased_array_active_scan(
        net,
        element_positions_m=positions,
        scan_angles_deg=[(0.0, 0.0)],
        blindness_gamma=0.90,
    )
    assert res_blind["max_sigma_s"] == pytest.approx(0.95, abs=1e-12)
    assert res_blind["hard_violation"] is False
    assert res_blind["scan_blindness_detected"] is True
    assert res_blind["reverse_power_hazard_detected"] is False
    assert res_blind["exit_code"] == 1

    # Tapered weights [1.0, 0.4] -> Gamma_2 = 0.35 + 0.60 * (1.0 / 0.4) = 1.85 > 1.0!
    res_rev = compute_phased_array_active_scan(
        net,
        element_positions_m=positions,
        scan_angles_deg=[(0.0, 0.0)],
        weights=[1.0, 0.4],
        blindness_gamma=0.90,
    )
    assert res_rev["max_sigma_s"] == pytest.approx(0.95, abs=1e-12)
    assert res_rev["worst_active_gamma"] == pytest.approx(1.85, abs=1e-12)
    assert res_rev["worst_active_vswr"] is None  # JSON-safe: never inf/nan
    assert res_rev["reverse_power_hazard_detected"] is True
    assert res_rev["exit_code"] == 1
    json.dumps(res_rev, allow_nan=False)


def test_b11_and_cli_array_scan_exit_codes(tmp_path: Path) -> None:
    freqs = np.array([10.0e9, 10.5e9])
    lam = _C0 / 10.0e9
    pos = [[0.0, 0.0], [0.5 * lam, 0.0]]
    pos_file = tmp_path / "pos.json"
    pos_file.write_text(json.dumps(pos), encoding="utf-8")

    # 1. Good passive weakly coupled array -> exit 0
    s_good_one = np.array([[0.1, 0.05], [0.05, 0.1]], dtype=np.complex128)
    s_good = np.broadcast_to(s_good_one, (2, 2, 2)).copy()
    p_good = tmp_path / "good.s2p"
    _write_s2p(p_good, freqs, s_good)
    r0 = runner.invoke(
        app,
        [
            "array-scan", str(p_good), "--positions", str(pos_file),
            "--max-active-gamma", "0.3", "--json",
        ],
    )
    assert r0.exit_code == 0, r0.output
    assert json.loads(r0.output)["status"] == "PASS"

    # 2. Active limit exceeded -> exit 1 (both CLI and B11 rule)
    r1 = runner.invoke(
        app,
        [
            "array-scan", str(p_good), "--positions", str(pos_file),
            "--max-active-gamma", "0.1", "--json",
        ],
    )
    assert r1.exit_code == 1
    assert json.loads(r1.output)["worst_active_gamma"] == pytest.approx(0.15, abs=1e-6)

    spec = ContractSpec(
        name="array_b11",
        device=DeviceCapabilities(passive=True, reciprocal=True, num_ports=2),
    )
    b11_cfg = {
        "sparam": str(p_good),
        "element_positions_m": pos,
        "scan_angles_deg": [[0.0, 0.0]],
        "max_active_gamma": 0.1,
    }
    chk = MimoTarcEccRule().evaluate(spec, b11_cfg, tmp_path)
    assert chk.status == CheckStatus.FAIL
    assert "active_scan" in chk.details

    # 3. Non-passive matrix declared passive -> exit 2
    s_bad_one = np.array([[0.8, 0.8], [0.8, 0.8]], dtype=np.complex128)
    s_bad = np.broadcast_to(s_bad_one, (2, 2, 2)).copy()
    p_bad = tmp_path / "non_passive.s2p"
    _write_s2p(p_bad, freqs, s_bad)
    r2 = runner.invoke(app, ["array-scan", str(p_bad), "--positions", str(pos_file), "--json"])
    assert r2.exit_code == 2
    assert json.loads(r2.output)["hard_violation"] is True

    # 4. Bad position shape -> exit 3
    r3 = runner.invoke(app, ["array-scan", str(p_good), "--positions", "[[0,0]]", "--json"])
    assert r3.exit_code == 3


def test_causality_suppresses_upstream_passivity_enforce_warning() -> None:
    freqs = np.linspace(1.0e9, 20.0e9, 121)
    # Sharp bandpass-like causal Lorentzian response that can trigger skrf VF warnings.
    w = 2.0 * np.pi * freqs
    w0 = 2.0 * np.pi * 10.0e9
    gamma = 2.0 * np.pi * 0.25e9
    s21 = (2.0 * gamma * 1j * w) / (w0**2 - w**2 + 2.0 * gamma * 1j * w)
    s11 = 0.05 * np.exp(-1j * w * 50e-12)
    s = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s[:, 0, 0] = s11
    s[:, 1, 1] = s11
    s[:, 1, 0] = s21
    s[:, 0, 1] = s21
    net = NetworkData(freq_hz=freqs, s=s, z0=np.full(2, 50.0, dtype=np.complex128))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        check_causality(net)
    offending = [w_item for w_item in caught if "passivity_enforce" in str(w_item.message)]
    assert offending == []
