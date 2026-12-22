"""Unit tests and accuracy checks for closed-form vectorized 2x2 sigma_max fast path."""

from __future__ import annotations

import numpy as np
import pytest

from rfauto_contract.checks.forensics import check_passivity, compute_2x2_sigma_max
from rfauto_contract.core.enums import CheckStatus
from rfauto_contract.core.models import NetworkData


def test_compute_2x2_sigma_max_matches_svd_across_matrix_classes() -> None:
    rng = np.random.default_rng(20261222)

    # 1. Random active & passive matrices
    rand_active = rng.normal(size=(400, 2, 2)) + 1j * rng.normal(size=(400, 2, 2))
    rand_passive = 0.35 * rand_active

    # 2. Exact unitary & near-degenerate singular values
    u, _ = np.linalg.qr(rng.normal(size=(200, 2, 2)) + 1j * rng.normal(size=(200, 2, 2)))
    v, _ = np.linalg.qr(rng.normal(size=(200, 2, 2)) + 1j * rng.normal(size=(200, 2, 2)))
    near_deg_1e8 = np.einsum(
        "nij,nj,njk->nik", u, np.stack([np.ones(200), np.full(200, 1.0 - 1e-8)], axis=1), v
    )
    near_deg_1e12 = np.einsum(
        "nij,nj,njk->nik", u, np.stack([np.ones(200), np.full(200, 1.0 - 1e-12)], axis=1), v
    )

    # 3. Rank-1 matrices
    a = rng.normal(size=(200, 2)) + 1j * rng.normal(size=(200, 2))
    b = rng.normal(size=(200, 2)) + 1j * rng.normal(size=(200, 2))
    rank1 = np.einsum("ni,nj->nij", a, b)

    # 4. Zero, diagonal, anti-diagonal matrices
    special = np.array(
        [
            [[0.0, 0.0], [0.0, 0.0]],
            [[1.0, 0.0], [0.0, 1.0]],
            [[0.0, 1.0j], [-1.0j, 0.0]],
            [[0.99, 0.0], [0.0, 0.99]],
            [[0.5, 0.0], [0.0, 0.0]],
        ],
        dtype=np.complex128,
    )

    for label, arr in (
        ("rand_active", rand_active),
        ("rand_passive", rand_passive),
        ("unitary", u),
        ("near_deg_1e8", near_deg_1e8),
        ("near_deg_1e12", near_deg_1e12),
        ("rank1", rank1),
        ("special", special),
    ):
        ref = np.max(np.linalg.svd(arr, compute_uv=False), axis=1)
        got = compute_2x2_sigma_max(arr)
        max_abs_err = float(np.max(np.abs(got - ref)))
        assert max_abs_err < 1e-13, f"{label}: max_abs_err={max_abs_err:.3e}"


def test_compute_2x2_sigma_max_extreme_scale_nonfinite_and_validation() -> None:
    rng = np.random.default_rng(7)
    base = rng.normal(size=(40, 2, 2)) + 1j * rng.normal(size=(40, 2, 2))

    for scale in (1e200, 1e-200):
        arr = base * scale
        ref = np.max(np.linalg.svd(arr, compute_uv=False), axis=1)
        got = compute_2x2_sigma_max(arr)
        max_rel_err = float(np.max(np.abs(got - ref) / np.maximum(ref, 1e-300)))
        assert max_rel_err < 1e-13

    # Non-finite rows propagate NaN / Inf without silent clamping
    nonfinite = np.array(
        [
            [[np.nan, 0.0], [0.0, 1.0]],
            [[np.inf, 0.0], [0.0, 1.0]],
            [[np.inf, np.nan], [0.0, 1.0]],
            [[0.5, 0.0], [0.0, 0.25]],
        ],
        dtype=np.complex128,
    )
    got_nf = compute_2x2_sigma_max(nonfinite)
    assert np.isnan(got_nf[0])
    assert np.isposinf(got_nf[1])
    assert np.isnan(got_nf[2])
    assert got_nf[3] == pytest.approx(0.5, abs=1e-15)

    # Empty batch and invalid shapes
    assert compute_2x2_sigma_max(np.empty((0, 2, 2), dtype=np.complex128)).shape == (0,)
    with pytest.raises(ValueError, match="2, 2"):
        compute_2x2_sigma_max(np.zeros((5, 3, 3), dtype=np.complex128))


def test_check_passivity_uses_2x2_fast_path_identically() -> None:
    n_freqs = 501
    freqs = np.linspace(1e9, 10e9, n_freqs)
    rng = np.random.default_rng(123)
    s = np.zeros((n_freqs, 2, 2), dtype=np.complex128)
    s[:, 0, 1] = 0.7 * np.exp(-1j * 2.0 * np.pi * freqs * 1e-10)
    s[:, 1, 0] = s[:, 0, 1]
    s[:, 0, 0] = 0.05 * (rng.normal(size=n_freqs) + 1j * rng.normal(size=n_freqs))
    s[:, 1, 1] = s[:, 0, 0]
    net = NetworkData(freq_hz=freqs, s=s, z0=np.array([50.0, 50.0], dtype=np.complex128))
    res = check_passivity(net, artifact_origin="em_simulation")
    expected_worst = float(np.max(np.linalg.svd(s, compute_uv=False)))
    assert expected_worst < 1.0
    assert res.status == CheckStatus.PASS
    assert res.measured is not None
    assert abs(res.measured - expected_worst) < 1e-13

    # Also verify active violation matches SVD identically
    s_act = s.copy()
    s_act[250, 0, 1] = 1.15
    net_act = NetworkData(freq_hz=freqs, s=s_act, z0=np.array([50.0, 50.0], dtype=np.complex128))
    res_act = check_passivity(net_act, artifact_origin="em_simulation")
    expected_act = float(np.max(np.linalg.svd(s_act, compute_uv=False)))
    assert res_act.status == CheckStatus.FAIL
    assert res_act.measured is not None
    assert abs(res_act.measured - expected_act) < 1e-13
