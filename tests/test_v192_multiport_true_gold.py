"""Multiport true-gold regression tests for rfauto-contract TG-C1."""

from __future__ import annotations

import numpy as np

from rfauto_contract.checks.aaa import sketched_matrix_aaa
from rfauto_contract.checks.forensics import check_intergrid_passivity
from rfauto_contract.checks.undersampling import check_undersampling
from rfauto_contract.core.enums import CheckStatus
from rfauto_contract.core.models import NetworkData


def _make_32p_blind_network(spike_mag: float = 0.55) -> NetworkData:
    """RF-MULTIPORT-BLIND-32P: 32-port network with narrow spike on weak pair (25, 29)."""
    freqs = np.linspace(1.0e9, 2.0e9, 101)
    n_p = 32
    s = np.zeros((freqs.size, n_p, n_p), dtype=np.complex128)
    for k in range(n_p):
        s[:, k, k] = 0.25 + 0.01 * (k % 5)
    # Hidden narrowband Lorentzian resonance strictly between 1.50 GHz and 1.51 GHz
    f_mhz = freqs / 1.0e6
    spike = spike_mag * 1j / (1.0 + 1j * (f_mhz - 1505.0) / 1.5) - spike_mag * 1j / (
        1.0 + 1j * (f_mhz + 1505.0) / 1.5
    )
    # Base coupling 0.55 + spike reaches > 1.05 strictly between discrete grid points
    s[:, 25, 29] = 0.72 + spike
    s[:, 29, 25] = s[:, 25, 29]
    return NetworkData(freq_hz=freqs, s=s, z0=np.full(n_p, 50.0, dtype=np.complex128))


def test_rf_multiport_blind_32p_detected_in_undersampling_and_passivity() -> None:
    net = _make_32p_blind_network(spike_mag=0.55)
    u_res = check_undersampling(net)
    assert u_res.status in (CheckStatus.WARN, CheckStatus.FAIL)
    assert u_res.details.get("sketched_aaa_ran") is True

    p_res = check_intergrid_passivity(net)
    assert p_res.status == CheckStatus.FAIL
    assert p_res.details.get("evidence_scope") == "subspace_lower_bound_k8"


def test_port_permutation_metamorphic_invariance_32p() -> None:
    net1 = _make_32p_blind_network(spike_mag=0.55)
    perm = np.roll(np.arange(32), 7)
    s_perm = net1.s[:, perm, :][:, :, perm]
    net2 = NetworkData(freq_hz=net1.freq_hz, s=s_perm, z0=net1.z0[perm])

    r1 = check_intergrid_passivity(net1)
    r2 = check_intergrid_passivity(net2)
    assert r1.status == r2.status == CheckStatus.FAIL
    assert r1.details.get("evidence_scope") == r2.details.get("evidence_scope")


def test_sketched_matrix_aaa_deterministic() -> None:
    net = _make_32p_blind_network(spike_mag=0.35)
    z = (net.freq_hz - net.freq_hz[0]) / (net.freq_hz[-1] - net.freq_hz[0])
    zj1, fj1, wj1, _ = sketched_matrix_aaa(z, net.s, max_order=12, n_sketches=8)
    zj2, fj2, wj2, _ = sketched_matrix_aaa(z, net.s, max_order=12, n_sketches=8)
    np.testing.assert_array_equal(zj1, zj2)
    np.testing.assert_array_equal(fj1, fj2)
    np.testing.assert_array_equal(wj1, wj2)


def test_20_passive_negative_controls_no_false_hard_fail() -> None:
    freqs = np.linspace(1.0e9, 2.0e9, 41)
    f_n = (freqs - freqs[0]) / (freqs[-1] - freqs[0])
    for idx in range(20):
        n_p = 18 if idx % 2 == 0 else 4
        s = np.zeros((freqs.size, n_p, n_p), dtype=np.complex128)
        amp = 0.2 + 0.02 * (idx % 10)
        tau_ns = 0.05 * (1 + (idx % 4))
        phase = np.exp(-1j * 2.0 * np.pi * freqs * tau_ns * 1e-9)
        for p in range(n_p):
            s[:, p, p] = amp * (0.9 + 0.05 * np.cos(2.0 * np.pi * f_n)) * phase
        net = NetworkData(freq_hz=freqs, s=s, z0=np.full(n_p, 50.0, dtype=np.complex128))
        res = check_intergrid_passivity(net)
        assert res.status != CheckStatus.FAIL, (
            f"False FAIL on passive control #{idx}: {res.message}"
        )
