"""ADMIT-SYS-01 / ADM-EM-04 counterexample-first tests for inter-grid passivity.

Covers:
- RED-1A: cond(R) = 4.95e10 > 1e10 in _hamiltonian_imag_freqs (extended pencil fallback).
- RED-1B: 41-pt 2-port grid-passive (grid_max < gamma) with +5.1% inter-grid spike.
- RED-1C: 41-pt 2-port mimo_fit_rel_err ~= 0.302 >> 0.015 returning OUT_OF_SCOPE (not PASS).
- RED-1D: negative-margin (eff_measured > gamma) NEVER returning PASS.
- Metamorphic invariance: port permutation, Z0 renormalization, lossless delay invariance.
- Near-imaginary probe forwarding and ill-conditioned abstention.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from rfauto_contract.checks.forensics import (
    _hamiltonian_imag_freqs,
    check_intergrid_passivity,
)
from rfauto_contract.core.enums import CheckStatus
from rfauto_contract.core.models import NetworkData
from rfauto_contract.core.renorm import renormalize_network


def _make_red_1b_network() -> NetworkData:
    """41-pt 2-port network: grid_max=1.0009994 < 1.001, fine_max=1.050999 at w=0.5125."""
    freqs = np.linspace(1.0e9, 2.0e9, 41)
    w = (freqs - freqs[0]) / (freqs[-1] - freqs[0])
    s21 = 1.0009991 + 1.5e-6 / (1j * w - (-3.0e-5 + 0.5125j))
    s = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s[:, 1, 0] = s21
    s[:, 0, 1] = s21
    return NetworkData(freq_hz=freqs, s=s, z0=np.array([50.0, 50.0], dtype=np.complex128))


def _make_red_1c_network() -> NetworkData:
    """41-pt 2-port network where MIMO shared-pole fit fails (rel_err ~= 0.302 >> 0.015)."""
    freqs = np.linspace(1.0e9, 2.0e9, 41)
    w = (freqs - freqs[0]) / (freqs[-1] - freqs[0])
    rng = np.random.default_rng(7)
    s21 = 0.5 + 0.05 / (1j * w - (-0.1 + 0.5j))
    s11 = 0.3 * np.exp(25j * w) + 0.05 * (
        rng.standard_normal(freqs.size) + 1j * rng.standard_normal(freqs.size)
    )
    s = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s[:, 0, 0] = s11
    s[:, 1, 0] = s21
    s[:, 0, 1] = s21
    return NetworkData(freq_hz=freqs, s=s, z0=np.array([50.0, 50.0], dtype=np.complex128))


def test_red_1a_extended_pencil_handles_extreme_cond_r() -> None:
    """RED-1A: cond(R) = 4.95e10 > 1e10 must NOT silently return []."""
    gamma = 1.0005
    d_mat = np.diag([gamma - 1e-11, 0.1]).astype(np.complex128)
    a_mat = np.diag([-0.05 + 0.5j, -0.2 + 0.3j]).astype(np.complex128)
    b_mat = (0.1 * np.eye(2)).astype(np.complex128)
    c_mat = (0.05 * np.eye(2)).astype(np.complex128)
    r_mat = d_mat.conj().T @ d_mat - (gamma * gamma) * np.eye(2)
    assert float(np.linalg.cond(r_mat)) > 1e10

    out = _hamiltonian_imag_freqs(a_mat, b_mat, c_mat, d_mat, gamma)
    assert isinstance(out, tuple) and len(out) == 2
    w_hits, status = out
    assert status == "extended_pencil"
    assert len(w_hits) >= 1
    assert any(abs(w - 5123.918285) / 5123.918285 < 1e-4 for w in w_hits)

    # Independent physics check: sigma_max(G(jw)) == gamma at every returned crossing.
    for w_val in w_hits:
        g_jw = d_mat + c_mat @ np.linalg.solve(1j * w_val * np.eye(2) - a_mat, b_mat)
        sv_max = float(np.max(np.linalg.svd(g_jw, compute_uv=False)))
        assert sv_max == pytest.approx(gamma, abs=1e-9)


def test_red_1b_grid_passive_intergrid_spike_not_pass() -> None:
    """RED-1B: grid_max=1.0009994 < 1.001 with +5.1% inter-grid spike must FAIL (never PASS)."""
    net = _make_red_1b_network()
    grid_max = float(np.max(np.linalg.svd(net.s, compute_uv=False)))
    assert grid_max < 1.001

    res = check_intergrid_passivity(net, tol=1e-3, artifact_origin="em_simulation")
    assert res.status == CheckStatus.FAIL
    assert res.measured is not None and res.measured > 1.04

    # Default em_simulation origin (gamma=1.0005) must also never return PASS.
    res_def = check_intergrid_passivity(net, artifact_origin="em_simulation")
    assert res_def.status == CheckStatus.FAIL


def test_red_1c_mimo_fit_failure_returns_out_of_scope() -> None:
    """RED-1C: coupled 2-port with mimo_fit_rel_err ~= 0.302 >> 0.015 must abstain."""
    net = _make_red_1c_network()
    for tol in (None, 0.2):
        res = check_intergrid_passivity(net, tol=tol, artifact_origin="em_simulation")
        assert res.status == CheckStatus.OUT_OF_SCOPE
        assert res.details.get("evidence_complete") is False
        assert res.details.get("signoff_eligible") is False
        assert res.details.get("mimo_fit_rel_err") is not None
        assert res.details["mimo_fit_rel_err"] > 0.015


def test_red_1d_negative_margin_never_returns_pass() -> None:
    """RED-1D: measured > gamma (negative margin) must NEVER produce CheckStatus.PASS."""
    freqs = np.linspace(1.0e9, 2.0e9, 41)
    w = (freqs - freqs[0]) / (freqs[-1] - freqs[0])
    # Well-fitted coupled 2-port whose discrete max exceeds gamma=1.0005 without sharp spike.
    s21 = 1.003 + 0.002 / (1j * w - (-0.2 + 0.5j))
    s = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s[:, 1, 0] = s21
    s[:, 0, 1] = s21
    net = NetworkData(freq_hz=freqs, s=s, z0=np.array([50.0, 50.0], dtype=np.complex128))
    res = check_intergrid_passivity(net, artifact_origin="em_simulation")
    assert res.status != CheckStatus.PASS
    if res.measured is not None and res.limit is not None:
        assert res.margin is None or res.margin < 0.0 or res.status != CheckStatus.PASS


def test_hamiltonian_well_conditioned_status_and_near_imag_probe() -> None:
    """Well-conditioned system returns status='ok' and captures near-imaginary candidates."""
    gamma = 1.008
    p = 0.5
    a_mat = np.array([[-p]], dtype=np.complex128)
    b_mat = np.array([[1.0]], dtype=np.complex128)
    c_mat = np.array([[1.0]], dtype=np.complex128)
    d_mat = np.array([[0.0]], dtype=np.complex128)
    w_hits, status = _hamiltonian_imag_freqs(a_mat, b_mat, c_mat, d_mat, gamma)
    assert status == "ok"
    w_exact = math.sqrt(1.0 / (gamma * gamma) - p * p)
    assert w_hits == [pytest.approx(w_exact, rel=1e-9, abs=1e-9)]

    # Sub-crossing resonant peak yields near-imaginary eigenvalues (1e-4 < |Re|/s <= 5e-3).
    near_out: list[float] = []
    a_near = np.array([[-0.002 + 0.5j]], dtype=np.complex128)
    b_near = np.array([[0.001]], dtype=np.complex128)
    c_near = np.array([[1.0]], dtype=np.complex128)
    d_near = np.array([[0.0]], dtype=np.complex128)
    hits_near, status_near = _hamiltonian_imag_freqs(
        a_near, b_near, c_near, d_near, 1.001, near_hits_out=near_out
    )
    assert status_near == "ok"
    assert hits_near == []
    assert any(abs(w - 0.5) < 5e-3 for w in near_out)


def test_metamorphic_port_permutation_z0_and_delay_invariance() -> None:
    """RED-1B verdict stays FAIL under port swap, Z0 renorm, and added lossless delay."""
    net = _make_red_1b_network()
    r_base = check_intergrid_passivity(net, tol=1e-3, artifact_origin="em_simulation")
    assert r_base.status == CheckStatus.FAIL

    # 1. Port permutation (swap port 1 <-> port 2)
    perm = np.array([1, 0])
    net_perm = NetworkData(
        freq_hz=net.freq_hz, s=net.s[:, perm, :][:, :, perm], z0=net.z0[perm]
    )
    r_perm = check_intergrid_passivity(net_perm, tol=1e-3, artifact_origin="em_simulation")
    assert r_perm.status == CheckStatus.FAIL

    # 2. Power-wave Z0 renormalization to 75 Ohm and back to 50 Ohm
    net_75 = renormalize_network(net, z_ref=75.0)
    r_75 = check_intergrid_passivity(
        net_75, tol=1e-3, artifact_origin="em_simulation", z_ref_ohm=50.0
    )
    assert r_75.status == CheckStatus.FAIL

    # 3. Lossless unitary delay invariance (adds pure phase to S)
    tau = 0.25e-9
    phase = np.exp(-1j * 2.0 * math.pi * net.freq_hz * tau)
    s_del = net.s * phase[:, None, None]
    net_del = NetworkData(freq_hz=net.freq_hz, s=s_del, z0=net.z0)
    r_del = check_intergrid_passivity(net_del, tol=1e-3, artifact_origin="em_simulation")
    assert r_del.status == CheckStatus.FAIL

    # Passive negative control: lossless delay on strictly passive line must PASS.
    s_pas = np.zeros_like(net.s)
    s_pas[:, 1, 0] = 0.9 * phase
    s_pas[:, 0, 1] = 0.9 * phase
    net_pas = NetworkData(freq_hz=net.freq_hz, s=s_pas, z0=net.z0)
    assert (
        check_intergrid_passivity(net_pas, tol=1e-3, artifact_origin="em_simulation").status
        == CheckStatus.PASS
    )


def test_audit_defect_1_near_unitary_and_siso_extended_pencil() -> None:
    """Defect 1: cond(R) ~ 1 with tiny sigma_min(R) must still trigger extended pencil."""
    gamma = 1.0005
    # 1A: 2x2 near-unitary D = (gamma - 1e-14) * U -> cond(R) ~= 1.003, sigma_min(R) ~= 2e-14.
    theta = 0.7
    u_mat = np.array(
        [
            [math.cos(theta), -math.sin(theta) * np.exp(0.3j)],
            [math.sin(theta) * np.exp(-0.3j), math.cos(theta)],
        ],
        dtype=np.complex128,
    )
    d_mat = (gamma - 1e-14) * u_mat
    a_mat = np.diag([-0.05 + 0.5j, -0.2 + 0.3j]).astype(np.complex128)
    b_mat = (0.1 * np.eye(2)).astype(np.complex128)
    c_mat = 0.05j * u_mat
    w_hits_2, status_2 = _hamiltonian_imag_freqs(a_mat, b_mat, c_mat, d_mat, gamma)
    assert status_2 == "extended_pencil"
    assert any(abs(w - 0.2975012494) < 1e-4 for w in w_hits_2)
    assert any(abs(w - 0.4975012494) < 1e-4 for w in w_hits_2)

    # 1B: 1x1 SISO |d| = gamma - 1e-15 -> cond(R) == 1.0 identically.
    a_1 = np.array([[-0.05 + 0.5j]], dtype=np.complex128)
    b_1 = np.array([[0.1]], dtype=np.complex128)
    c_1 = np.array([[0.05j]], dtype=np.complex128)
    d_1 = np.array([[gamma - 1e-15]], dtype=np.complex128)
    w_hits_1, status_1 = _hamiltonian_imag_freqs(a_1, b_1, c_1, d_1, gamma)
    assert status_1 == "extended_pencil"
    assert any(abs(w - 0.4975012494) < 1e-4 for w in w_hits_1)


def test_audit_defect_2_no_silent_pass_on_1p_or_uncoupled_multiport() -> None:
    """Defect 2: 1-port |d_ch|>=gamma and uncoupled noisy 2-port must abstain, never PASS."""
    freqs = np.linspace(1.0e9, 2.0e9, 41)
    w = (freqs - freqs[0]) / (freqs[-1] - freqs[0])

    # 2A: 1-port with |d_ch|=1.5 >= gamma and grid_max=0.795 < 1 -> OUT_OF_SCOPE (not PASS).
    s11_a = 1.5 - 1.2 / (1j * w - (-0.8 + 0.5j))
    net_2a = NetworkData(
        freq_hz=freqs, s=s11_a[:, None, None], z0=np.array([50.0], dtype=np.complex128)
    )
    res_2a = check_intergrid_passivity(net_2a, artifact_origin="em_simulation")
    assert res_2a.status == CheckStatus.OUT_OF_SCOPE
    assert res_2a.details.get("evidence_complete") is False
    assert res_2a.details.get("signoff_eligible") is False

    # 2B: uncoupled 2-port (S12=S21=0), S11 unfittable noisy, S22 1-pole -> OUT_OF_SCOPE.
    rng = np.random.default_rng(7)
    s11_b = 0.3 * np.exp(25j * w) + 0.05 * (
        rng.standard_normal(freqs.size) + 1j * rng.standard_normal(freqs.size)
    )
    s22_b = 0.5 + 0.05 / (1j * w - (-0.1 + 0.5j))
    s_2b = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s_2b[:, 0, 0] = s11_b
    s_2b[:, 1, 1] = s22_b
    net_2b = NetworkData(
        freq_hz=freqs, s=s_2b, z0=np.array([50.0, 50.0], dtype=np.complex128)
    )
    res_2b = check_intergrid_passivity(net_2b, artifact_origin="em_simulation")
    assert res_2b.status == CheckStatus.OUT_OF_SCOPE
    assert res_2b.details.get("evidence_complete") is False
    assert res_2b.details.get("signoff_eligible") is False
