"""Wave 3 (W3-C1): bounded deterministic TRF local polish for Cameron N+2 filter-audit.

Uses ONLY 100% generic textbook synthetic coupling matrices at 2.4 GHz (4th-order symmetric
CQ with 2 finite TZs and 3rd-order asymmetric CT with 1 finite TZ).
"""

from __future__ import annotations

import inspect
import math
import time

import numpy as np
import pytest

from rfauto_contract.checks.filter_forensics import (
    _polish_cameron_transversal,
    _reconstruct_s_from_cameron,
    audit_filter_network,
)
from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import NetworkData

# Generic textbook 4th-order symmetric CQ folded coupling matrix (2 finite TZs).
_M_CQ4 = np.array(
    [
        [0.0, 1.0286, 0.0, 0.0, 0.0, 0.0],
        [1.0286, 0.0, 0.8698, 0.0, -0.1942, 0.0],
        [0.0, 0.8698, 0.0, 0.7810, 0.0, 0.0],
        [0.0, 0.0, 0.7810, 0.0, 0.8698, 0.0],
        [0.0, -0.1942, 0.0, 0.8698, 0.0, 1.0286],
        [0.0, 0.0, 0.0, 0.0, 1.0286, 0.0],
    ],
    dtype=np.float64,
)

# Generic textbook 3rd-order asymmetric CT coupling matrix (1 finite TZ).
_M_CT3 = np.array(
    [
        [0.0, 1.0837, 0.0, 0.0, 0.0],
        [1.0837, 0.0, 1.0315, 0.18, 0.0],
        [0.0, 1.0315, -0.18, 1.0315, 0.0],
        [0.0, 0.18, 1.0315, 0.0, 1.0837],
        [0.0, 0.0, 0.0, 1.0837, 0.0],
    ],
    dtype=np.float64,
)


def _synth_n2(
    f0_hz: float,
    bw_hz: float,
    freqs_hz: np.ndarray,
    m_full: np.ndarray,
    *,
    qu_vec: list[float] | None = None,
    tau_ps: tuple[float, float] = (0.0, 0.0),
    noise: float = 0.0,
    seed: int = 0,
) -> NetworkData:
    n_tot = m_full.shape[0]
    n_ord = n_tot - 2
    fbw = bw_hz / f0_hz
    omega = (f0_hz / bw_hz) * (freqs_hz / f0_hz - f0_hz / freqs_hz)
    r_mat = np.zeros((n_tot, n_tot), dtype=np.float64)
    r_mat[0, 0] = 1.0
    r_mat[-1, -1] = 1.0
    d_mat = np.zeros((n_tot, n_tot), dtype=np.float64)
    if qu_vec is not None:
        for k, qv in enumerate(qu_vec):
            d_mat[k + 1, k + 1] = 1.0 / (fbw * qv)
    w_mat = np.diag([0.0] + [1.0] * n_ord + [0.0])
    s = np.zeros((freqs_hz.size, 2, 2), dtype=np.complex128)
    for i, w in enumerate(omega):
        ai = np.linalg.inv(r_mat + d_mat + 1j * (float(w) * w_mat - m_full))
        s[i, 0, 0] = 1.0 - 2.0 * ai[0, 0]
        s[i, 1, 1] = 1.0 - 2.0 * ai[-1, -1]
        s[i, 1, 0] = 2.0 * ai[-1, 0]
        s[i, 0, 1] = 2.0 * ai[0, -1]
    if any(tau_ps):
        th = 2.0 * math.pi * freqs_hz[:, None] * np.array(tau_ps)[None, :] * 1e-12
        d_p = np.exp(-1j * th)
        s = s * d_p[:, :, None] * d_p[:, None, :]
    if noise > 0.0:
        rng = np.random.default_rng(seed)
        s = s + noise * (
            rng.standard_normal(s.shape) + 1j * rng.standard_normal(s.shape)
        ) / math.sqrt(2.0)
        s = 0.5 * (s + np.transpose(s, (0, 2, 1)))
    return NetworkData(
        freq_hz=freqs_hz, s=s, z0=np.array([50.0, 50.0], dtype=np.complex128)
    )


def _assert_symmetric_passive_cameron(cam: dict, omega: np.ndarray) -> None:
    m_mat = np.asarray(cam["coupling_matrix"], dtype=np.float64)
    assert np.all(np.isfinite(m_mat))
    assert np.allclose(m_mat, m_mat.T, atol=1e-12)
    s_rec = _reconstruct_s_from_cameron(
        omega,
        m_mat,
        immittance_kind=str(cam["immittance"]),
        delta_loss=float(cam["delta_loss_proto"]),
    )
    assert np.all(np.isfinite(s_rec))
    assert float(np.max(np.linalg.svd(s_rec, compute_uv=False))) <= 1.0 + 1e-6


def test_w3_c1_default_gates_unchanged() -> None:
    sig = inspect.signature(audit_filter_network)
    assert sig.parameters["passband_rl_gate_db"].default == 8.0
    assert sig.parameters["fit_rmse_gate"].default == 0.05


def test_w3_c1_fast_path_lossless_and_counterexample_recovery() -> None:
    f0 = 2.4e9
    bw = 0.12e9
    f_wide = np.linspace(f0 - 4.0 * bw, f0 + 4.0 * bw, 201)
    f_narrow = np.linspace(f0 - 2.0 * bw, f0 + 2.0 * bw, 161)
    om_wide = (f0 / bw) * (f_wide / f0 - f0 / f_wide)
    om_narrow = (f0 / bw) * (f_narrow / f0 - f0 / f_narrow)

    # 1) Lossless fast-path short-circuit: skips polish when algebraic RMSE < 1e-3.
    for m_ref, n_ord in ((_M_CQ4, 4), (_M_CT3, 3)):
        net_ideal = _synth_n2(f0, bw, f_wide, m_ref)
        res = audit_filter_network(net_ideal, f0_hz=f0, bw_hz=bw, n_order=n_ord)
        assert res.status == CheckStatus.PASS, res.message
        cam = res.details["cameron"]
        assert cam["polish_applied"] is False
        assert cam["rmse_before_polish"] < 1e-3
        assert cam["rmse_after_polish"] == cam["rmse_before_polish"]
        assert res.details["prototype_diagnostics"]["optimization_used"] is False
        _assert_symmetric_passive_cameron(cam, om_wide)

    # 2) Mild VNA noise (-66 dB to -50 dB) + loss: previously failed with rmse ~ 0.58-0.74
    #    due to weak noise doublets and algebraic truncation; now recovered cleanly.
    t_start = time.perf_counter()
    for m_ref, n_ord, qu, ns in (
        (_M_CQ4, 4, 500.0, 5e-4),
        (_M_CQ4, 4, 500.0, 1e-3),
        (_M_CQ4, 4, 500.0, 3e-3),
        (_M_CT3, 3, 400.0, 1e-3),
        (_M_CT3, 3, 400.0, 3e-3),
    ):
        net_n = _synth_n2(f0, bw, f_wide, m_ref, qu_vec=[qu] * n_ord, noise=ns)
        res_n = audit_filter_network(net_n, f0_hz=f0, bw_hz=bw, n_order=n_ord)
        assert res_n.status == CheckStatus.PASS, res_n.message
        cam_n = res_n.details["cameron"]
        assert cam_n["polish_applied"] is True
        assert cam_n["rmse_after_polish"] < cam_n["rmse_before_polish"]
        assert cam_n["rmse_after_polish"] <= 0.01
        _assert_symmetric_passive_cameron(cam_n, om_wide)

    # 3) Narrowband asymmetric phase-delay CT3 (insufficient OOB points for phase de-embed):
    #    baseline algebraic RMSE ~ 0.107 > 0.05 gate; bounded polish recovers RMSE ~ 0.031.
    net_ct_tau = _synth_n2(f0, bw, f_narrow, _M_CT3, qu_vec=[400.0] * 3, tau_ps=(35.0, 25.0))
    res_ct_tau = audit_filter_network(net_ct_tau, f0_hz=f0, bw_hz=bw, n_order=3)
    assert res_ct_tau.status == CheckStatus.PASS, res_ct_tau.message
    cam_ct_tau = res_ct_tau.details["cameron"]
    assert cam_ct_tau["polish_applied"] is True
    assert cam_ct_tau["rmse_before_polish"] > 0.05
    assert cam_ct_tau["rmse_after_polish"] < 0.04
    _assert_symmetric_passive_cameron(cam_ct_tau, om_narrow)

    # 4) Unequal resonator Q: monotone RMSE reduction preserved.
    net_cq_uq = _synth_n2(f0, bw, f_wide, _M_CQ4, qu_vec=[300.0, 900.0, 300.0, 900.0])
    res_cq_uq = audit_filter_network(net_cq_uq, f0_hz=f0, bw_hz=bw, n_order=4)
    assert res_cq_uq.status == CheckStatus.PASS
    cam_cq_uq = res_cq_uq.details["cameron"]
    assert cam_cq_uq["polish_applied"] is True
    assert cam_cq_uq["rmse_after_polish"] < cam_cq_uq["rmse_before_polish"]
    assert cam_cq_uq["rmse_after_polish"] <= 0.05

    elapsed_ms = (time.perf_counter() - t_start) * 1e3
    assert elapsed_ms < 5000.0


def test_w3_c1_monotone_guard_never_worsens_fit() -> None:
    f0 = 2.4e9
    bw = 0.12e9
    freqs = np.linspace(f0 - 3.0 * bw, f0 + 3.0 * bw, 121)
    omega = (f0 / bw) * (freqs / f0 - f0 / freqs)
    m_exact = np.array(
        [
            [0.0, 0.85, 0.85, 0.0],
            [0.85, -0.7, 0.0, 0.85],
            [0.85, 0.0, 0.7, -0.85],
            [0.0, 0.85, -0.85, 0.0],
        ],
        dtype=np.float64,
    )
    s_exact = _reconstruct_s_from_cameron(omega, m_exact, immittance_kind="Y", delta_loss=0.02)
    m_out, d_out, rmse_out, applied = _polish_cameron_transversal(
        omega, s_exact, m_exact, 0.02, immittance_kind="Y", rmse_init=0.0
    )
    assert applied is False
    assert rmse_out == 0.0
    assert d_out == pytest.approx(0.02)
    assert np.array_equal(m_out, m_exact)


def test_w3_c1_negative_controls_still_rejected() -> None:
    f0 = 2.4e9
    bw = 0.12e9
    freqs = np.linspace(f0 - 4.0 * bw, f0 + 4.0 * bw, 201)

    # 1) Mismatched RL < 8 dB -> OUT_OF_SCOPE (strict T-10 gate untouched)
    s_mm = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s_mm[:, 0, 0] = s_mm[:, 1, 1] = 0.65
    s_mm[:, 1, 0] = s_mm[:, 0, 1] = 0.25
    r_mm = audit_filter_network(
        NetworkData(freq_hz=freqs, s=s_mm, z0=np.array([50.0, 50.0])),
        f0_hz=f0,
        bw_hz=bw,
    )
    assert r_mm.status == CheckStatus.OUT_OF_SCOPE
    assert r_mm.details["reason_code"] == "FILTER_MISMATCHED_RL_LT_8DB"

    # 2) Transmission line with bandstop notch -> OUT_OF_SCOPE (never overfit into fake PASS)
    s_tl = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    ph = np.exp(-1j * 2.0 * math.pi * freqs * 0.4e-9)
    notch = 1.0 - 0.9 / (1.0 + 1j * ((freqs - f0) / (0.02 * f0)))
    s_tl[:, 1, 0] = s_tl[:, 0, 1] = 0.92 * notch * ph
    s_tl[:, 0, 0] = s_tl[:, 1, 1] = 0.08 * (1.0 - notch) * ph
    r_tl = audit_filter_network(NetworkData(freq_hz=freqs, s=s_tl, z0=np.array([50.0, 50.0])))
    assert r_tl.status == CheckStatus.OUT_OF_SCOPE
    assert r_tl.details["reason_code"] == "CAMERON_FIT_RESIDUAL_EXCEEDED"

    # 3) Random passive reciprocal S-parameters (with matched RL >= 8 dB) -> OUT_OF_SCOPE
    rng = np.random.default_rng(123)
    s_rnd = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s_rnd[:, 0, 0] = 0.15 * np.exp(1j * rng.uniform(-math.pi, math.pi, freqs.size))
    s_rnd[:, 1, 1] = 0.15 * np.exp(1j * rng.uniform(-math.pi, math.pi, freqs.size))
    s_rnd[:, 1, 0] = s_rnd[:, 0, 1] = 0.70 * np.exp(
        1j * rng.uniform(-math.pi, math.pi, freqs.size)
    )
    r_rnd = audit_filter_network(
        NetworkData(freq_hz=freqs, s=s_rnd, z0=np.array([50.0, 50.0])),
        f0_hz=f0,
        bw_hz=bw,
    )
    assert r_rnd.status == CheckStatus.OUT_OF_SCOPE

    # 4) Non-passive gain > 1 -> FAIL HARD_VIOLATION
    s_np = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s_np[:, 1, 0] = s_np[:, 0, 1] = 1.15
    r_np = audit_filter_network(
        NetworkData(freq_hz=freqs, s=s_np, z0=np.array([50.0, 50.0])),
        f0_hz=f0,
        bw_hz=bw,
    )
    assert r_np.status == CheckStatus.FAIL
    assert r_np.tier == VerdictTier.HARD_VIOLATION
    assert r_np.details["reason_code"] == "FILTER_NON_PASSIVE"

    # 5) Non-reciprocal S21 != S12 (passive!) -> OUT_OF_SCOPE
    net_nr = _synth_n2(f0, bw, freqs, _M_CT3, qu_vec=[400.0] * 3)
    s_nr = net_nr.s.copy()
    s_nr[:, 0, 1] *= 0.8
    s_nr[:, 1, 0] *= 0.9
    r_nr = audit_filter_network(
        NetworkData(freq_hz=freqs, s=s_nr, z0=net_nr.z0.copy()),
        f0_hz=f0,
        bw_hz=bw,
        n_order=3,
    )
    assert r_nr.status == CheckStatus.OUT_OF_SCOPE
    assert r_nr.details["reason_code"] == "FILTER_NON_RECIPROCAL"


def test_w3_c1_metamorphic_port_swap_determinism_and_unsorted_guard() -> None:
    f0 = 2.4e9
    bw = 0.12e9
    freqs = np.linspace(f0 - 4.0 * bw, f0 + 4.0 * bw, 201)
    net = _synth_n2(f0, bw, freqs, _M_CT3, qu_vec=[400.0] * 3, tau_ps=(20.0, 5.0))
    net_swap = NetworkData(
        freq_hz=freqs, s=net.s[:, ::-1, ::-1].copy(), z0=net.z0[::-1].copy()
    )

    r1 = audit_filter_network(net, f0_hz=f0, bw_hz=bw, n_order=3)
    r2 = audit_filter_network(net, f0_hz=f0, bw_hz=bw, n_order=3)
    rs = audit_filter_network(net_swap, f0_hz=f0, bw_hz=bw, n_order=3)

    assert r1.status == CheckStatus.PASS
    assert rs.status == CheckStatus.PASS
    # Strict bit-for-bit determinism across repeated calls
    assert r1.details == r2.details
    # Port-swap 1 <-> 2 symmetry invariance
    assert r1.details["cameron"]["order"] == rs.details["cameron"]["order"]
    assert r1.details["cameron"]["fit_rel_rmse"] == pytest.approx(
        rs.details["cameron"]["fit_rel_rmse"], abs=1e-5
    )

    # Non-ascending frequency grid abstains honestly
    net_unsorted = NetworkData(
        freq_hz=freqs[::-1].copy(), s=net.s[::-1].copy(), z0=net.z0.copy()
    )
    r_uns = audit_filter_network(net_unsorted, f0_hz=f0, bw_hz=bw, n_order=3)
    assert r_uns.status == CheckStatus.OUT_OF_SCOPE
