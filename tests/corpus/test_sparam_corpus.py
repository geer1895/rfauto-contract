"""Synthetic S-parameter forensics corpus: legitimate vs poison fixtures."""

from __future__ import annotations

import numpy as np

from rfauto_contract.checks import (
    arbitrate_solvers,
    check_causality,
    check_integrity,
    check_passivity,
    check_reciprocity,
    check_undersampling,
)
from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import NetworkData


def test_poison_passive_gain_detected() -> None:
    freqs = np.linspace(1e9, 5e9, 41)
    s = np.zeros((41, 2, 2), dtype=np.complex128)
    s[:, 1, 0] = 10.0 ** (1.0 / 20.0)  # +1 dB gain in passive device!
    s[:, 0, 1] = s[:, 1, 0]
    net = NetworkData(freq_hz=freqs, s=s, z0=np.array([50.0, 50.0], dtype=np.complex128))
    res = check_passivity(net, tol=1e-3)
    assert res.status == CheckStatus.FAIL
    assert res.tier == VerdictTier.HARD_VIOLATION
    assert res.margin is not None and res.margin < 0.0


def test_poison_non_reciprocal_using_non_conjugate_transpose() -> None:
    """Ideal isolator/circulator must fail S = S^T even if Hermitian symmetry holds."""
    freqs = np.linspace(2e9, 4e9, 21)
    s = np.zeros((21, 2, 2), dtype=np.complex128)
    # Anti-symmetric phase: S21 = 0.7j, S12 = -0.7j => Hermitian (S = -S^H) but S != S^T!
    s[:, 1, 0] = 0.7j
    s[:, 0, 1] = -0.7j
    net = NetworkData(freq_hz=freqs, s=s, z0=np.array([50.0, 50.0], dtype=np.complex128))
    res = check_reciprocity(net, tol=1e-3)
    assert res.status == CheckStatus.FAIL
    assert res.tier == VerdictTier.HARD_VIOLATION


def test_poison_non_causal_data_flagged_by_rational_proxy() -> None:
    """Acausal positive-time exponential ramp exp(+j*2*pi*f*tau) must yield high VF residual."""
    freqs = np.linspace(1e9, 5e9, 101)
    s = np.zeros((101, 2, 2), dtype=np.complex128)
    # Strongly non-causal pure positive-phase advance + acausal amplitude ripple.
    s[:, 1, 0] = 0.6 * np.exp(+1j * 2.0 * np.pi * freqs * 1.5e-9)
    s[:, 0, 1] = s[:, 1, 0]
    net = NetworkData(freq_hz=freqs, s=s, z0=np.array([50.0, 50.0], dtype=np.complex128))
    res = check_causality(net, rmse_tol=0.05, mode="fail")
    assert res.status == CheckStatus.FAIL
    assert res.measured is not None and res.measured > 0.05


def test_poison_undersampled_single_point_notch_detected() -> None:
    freqs = np.linspace(1e9, 5e9, 41)
    s = np.zeros((41, 2, 2), dtype=np.complex128)
    s[:, 1, 0] = 0.9
    s[:, 0, 1] = 0.9
    s[20, 1, 0] = 0.05  # Single-point deep -25 dB notch hiding in coarse sweep
    s[20, 0, 1] = 0.05
    net = NetworkData(freq_hz=freqs, s=s, z0=np.array([50.0, 50.0], dtype=np.complex128))
    res = check_undersampling(net)
    assert res.status == CheckStatus.WARN
    assert len(res.details["sparse_notches"]) >= 1


def test_poison_nan_and_unsorted_frequency_detected() -> None:
    freqs = np.array([1e9, 3e9, 2e9], dtype=np.float64)
    s = np.zeros((3, 1, 1), dtype=np.complex128)
    s[1, 0, 0] = np.nan
    net = NetworkData(freq_hz=freqs, s=s, z0=np.array([50.0], dtype=np.complex128))
    res = check_integrity(net)
    assert res.status == CheckStatus.FAIL
    assert res.tier == VerdictTier.HARD_VIOLATION


def test_poison_dual_solver_z0_mismatch_and_port_flip() -> None:
    freqs = np.linspace(1e9, 3e9, 21)
    s1 = np.zeros((21, 2, 2), dtype=np.complex128)
    s1[:, 0, 0] = 0.1
    s1[:, 1, 1] = 0.5
    s1[:, 1, 0] = 0.8
    s1[:, 0, 1] = 0.8
    s2 = np.zeros((21, 2, 2), dtype=np.complex128)
    s2[:, 0, 0] = 0.5  # Port 1 and 2 flipped
    s2[:, 1, 1] = 0.1
    s2[:, 1, 0] = 0.8
    s2[:, 0, 1] = 0.8
    net1 = NetworkData(freq_hz=freqs, s=s1, z0=np.array([50.0, 50.0], dtype=np.complex128))
    net2 = NetworkData(freq_hz=freqs, s=s2, z0=np.array([75.0, 75.0], dtype=np.complex128))
    res = arbitrate_solvers(net1, net2)
    assert res.status == CheckStatus.FAIL
    assert res.details["z0_mismatch"] is True
