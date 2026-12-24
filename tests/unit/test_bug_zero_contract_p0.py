"""Operation Bug-Zero regression tests for P0-39..P0-42 and P1 physics/parser fixes."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from rfauto_contract.bounds.active_two_port import compute_two_port_invariants
from rfauto_contract.bounds.foster_reactance import FosterReactanceRule
from rfauto_contract.bounds.iip3_sfdr import Iip3SfdrCascadeRule
from rfauto_contract.bounds.thermal_mds import compute_mds_sensitivity_dbm
from rfauto_contract.checks.fixture_forensics import check_fixture_2x_thru
from rfauto_contract.checks.forensics import check_passivity, check_reciprocity
from rfauto_contract.checks.pdn_signoff import PdnSignoffSpec, evaluate_pdn_signoff
from rfauto_contract.checks.si_pi_channel import (
    SiPiChannelSpec,
    _extract_channel_transfer,
    evaluate_multi_aggressor_crosstalk,
)
from rfauto_contract.checks.time_domain import compute_tdr_profile
from rfauto_contract.core.enums import CheckStatus
from rfauto_contract.core.models import ContractSpec, DeviceCapabilities, NetworkData
from rfauto_contract.io.mdif import parse_mdif_text
from rfauto_contract.io.touchstone import load_touchstone
from rfauto_contract.io.touchstone21 import parse_touchstone_v21_text
from rfauto_contract.services.budget import (
    LinkBudgetSpec,
    _ieee_noise_factor,
    evaluate_link_budget,
)
from rfauto_contract.services.spurious_plan import SpuriousPlanSpec, evaluate_spurious_plan


def test_p0_39_passive_antenna_directivity_excluded_from_friis() -> None:
    """Lossless 20 dBi passive antenna ahead of 10 dB NF RX MUST yield 10.0 dB NF."""
    spec = LinkBudgetSpec.model_validate(
        {
            "schema_version": "0.1",
            "name": "Antenna Friis Check",
            "stages": [
                {"name": "Dish", "kind": "antenna", "gain_db": 20.0},
                {"name": "RX", "kind": "lna", "gain_db": 15.0, "nf_db": 10.0, "iip3_dbm": 0.0},
            ],
        }
    )
    res = evaluate_link_budget(spec)
    assert res.total_gain_db == pytest.approx(35.0, abs=1e-3)
    assert res.total_nf_db == pytest.approx(10.0, abs=1e-3)

    # Lossy antenna with ohmic nf_db=1.5 contributes 1.5 dB NF while keeping 20 dBi signal gain.
    spec_lossy = LinkBudgetSpec.model_validate(
        {
            "schema_version": "0.1",
            "name": "Lossy Antenna Friis Check",
            "stages": [
                {"name": "Dish", "kind": "antenna", "gain_db": 20.0, "nf_db": 1.5},
                {"name": "RX", "kind": "lna", "gain_db": 15.0, "nf_db": 10.0, "iip3_dbm": 0.0},
            ],
        }
    )
    res_lossy = evaluate_link_budget(spec_lossy)
    assert res_lossy.total_gain_db == pytest.approx(35.0, abs=1e-3)
    assert res_lossy.total_nf_db == pytest.approx(11.5, abs=1e-3)


def test_p0_40_touchstone21_mixed_mode_z0_converted_to_se() -> None:
    """Converting [Mixed-Mode Order] S_mm -> S_se must convert z0 [100,100,25,25] -> [50]*4."""
    ts21_text = (
        "[Version] 2.1\n"
        "# GHz S RI R 50\n"
        "[Number of Ports] 4\n"
        "[Number of Frequencies] 1\n"
        "[Reference] 100 100 25 25\n"
        "[Mixed-Mode Order] D1,2 D3,4 C1,2 C3,4\n"
        "[Network Data]\n"
        "1.0 0 0 0.9 0 0 0 0 0 "
        "0.9 0 0 0 0 0 0 0 "
        "0 0 0 0 0 0 0.8 0 "
        "0 0 0 0 0.8 0 0 0\n"
        "[End]\n"
    )
    net = parse_touchstone_v21_text(ts21_text)
    assert np.allclose(net.z0, [50.0, 50.0, 50.0, 50.0], atol=1e-12)


def test_p0_41_noise_data_z0_propagation_and_50ohm_transform() -> None:
    """Touchstone 2.1 NoiseData must carry z0_ohm, and budget must transform gamma_opt to 50 Ohm."""
    ts21_text = (
        "[Version] 2.1\n"
        "# GHz S RI R 75\n"
        "[Number of Ports] 2\n"
        "[Number of Frequencies] 1\n"
        "[Reference] 75\n"
        "[Network Data]\n"
        "1.0 0 0 0 0 0.9 0 0 0\n"
        "[Noise Data]\n"
        "1.0 1.5 0.0 0.0 0.5\n"
        "[End]\n"
    )
    net = parse_touchstone_v21_text(ts21_text)
    assert net.noise is not None
    assert net.noise.z0_ohm == pytest.approx(75.0)
    assert net.noise.rn_ohm == pytest.approx(37.5)

    # Optimal source is 75 Ohm (gamma_opt_75 = 0 -> gamma_opt_50 = +0.2 in 50 Ohm frame).
    # Evaluated at Gamma_S = +0.2 in 50 Ohm, F(Gamma_S) MUST equal Fmin exactly!
    f_at_opt = _ieee_noise_factor(
        {"nfmin_db": 1.5, "gamma_opt": 0.0 + 0.0j, "rn_ohm": 37.5, "z0_ohm": 75.0},
        gamma_s=0.2 + 0.0j,
        z_ref=50.0,
    )
    assert f_at_opt is not None
    assert 10.0 * math.log10(f_at_opt) == pytest.approx(1.5, abs=1e-9)

    # At matched 50 Ohm (Gamma_S = 0), F must be strictly > Fmin.
    f_at_50 = _ieee_noise_factor(
        {"nfmin_db": 1.5, "gamma_opt": 0.0 + 0.0j, "rn_ohm": 37.5, "z0_ohm": 75.0},
        gamma_s=0.0 + 0.0j,
        z_ref=50.0,
    )
    assert f_at_50 is not None and f_at_50 > f_at_opt


def test_p0_42_sipi_scd21_index_and_crosstalk_psd() -> None:
    """_extract_channel_transfer must report SCD21 (mm[3,0]), NOT SCD11 (mm[2,0])."""
    freqs = np.linspace(1e9, 30e9, 30)
    s = np.zeros((freqs.size, 4, 4), dtype=np.complex128)
    # Build asymmetric skew ONLY on port pair (3, 4) vs (1, 2) so SCD21 != SCD11.
    # For thru: S31 = 0.8, S42 = 0.4 => SCD21 = 0.5*(S31 - S42) = 0.2, while SCD11 = 0.0!
    s[:, 2, 0] = s[:, 0, 2] = 0.8
    s[:, 3, 1] = s[:, 1, 3] = 0.4
    net = NetworkData(freq_hz=freqs, s=s, z0=np.full(4, 50.0 + 0j))
    spec = SiPiChannelSpec(bit_rate_gbps=56.0, modulation="pam4", differential=True)
    _, _, _, scd21_nyq_db, mode = _extract_channel_transfer(net, spec)
    assert mode == "differential_sdd21"
    assert scd21_nyq_db is not None
    # SCD21 = 0.5 * (0.8 - 0.4) = 0.2 => -13.9794 dB (previously SCD11 = -240 dB!)
    assert scd21_nyq_db == pytest.approx(20.0 * math.log10(0.2), abs=1e-4)

    # Crosstalk one-sided PSD includes factor 2 and sinc^2 envelope.
    s_agg = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s_agg[:, 1, 0] = s_agg[:, 0, 1] = 0.05
    agg = NetworkData(freq_hz=freqs, s=s_agg, z0=np.full(2, 50.0 + 0j))
    xt = evaluate_multi_aggressor_crosstalk(
        fext_channels=[agg],
        bit_rate_gbps=56.0,
        modulation="nrz",
        v_swing_v=1.0,
        rise_time_ps=0.0,
    )
    assert xt["icn_fext_mv"] > 0.0


def test_p1_ieee_noise_temp_and_spurious_and_touchstone_wrap(tmp_path: Path) -> None:
    # IEEE noise temp: k * (T_spec + (F - 1)*290) * B
    bw = 1e6
    nf = 10.0  # F = 10
    n_cryo = compute_mds_sensitivity_dbm(bw, nf, 0.0, temp_k=50.0)
    t_eff = 50.0 + (10.0 - 1.0) * 290.0
    assert n_cryo == pytest.approx(10.0 * math.log10(1.380649e-23 * t_eff * bw * 1e3), abs=1e-9)

    r_sfdr = Iip3SfdrCascadeRule().evaluate(
        ContractSpec(
            name="sfdr",
            device=DeviceCapabilities(passive=False, reciprocal=False, num_ports=2),
        ),
        {
            "stages": [{"gain_db": 10.0, "iip3_dbm": 0.0}],
            "bandwidth": "1 MHz",
            "rx_nf_db": 10.0,
            "temp_k": 50.0,
            "target_sfdr_db": 60.0,
        },
        tmp_path,
    )
    assert r_sfdr.details["noise_floor_dbm"] == pytest.approx(n_cryo, abs=1e-9)

    # Low-side spurious with f_rf_lo < f_if_mid marked not applicable (no silent 1 Hz clamp).
    sp = evaluate_spurious_plan(
        SpuriousPlanSpec(
            f_rf_min_hz=0.3e9,
            f_rf_max_hz=0.4e9,
            f_if_min_hz=0.5e9,
            f_if_max_hz=0.55e9,
            injection="auto",
        )
    )
    assert sp["plans"]["low_side"]["applicable"] is False
    assert sp["recommended_injection"] == "high_side"

    # Line-wrapped TS 1.0 .s2p (second line has 5 tokens: freq + 2 pairs) must NOT become noise.
    wrapped = tmp_path / "wrap.s2p"
    wrapped.write_text(
        "# GHz S RI R 50\n"
        "1.0 0.0 0.0 0.9 0.0 0.9 0.0 0.0 0.0\n"
        "2.0 0.0 0.0 0.9 0.0\n"
        "0.9 0.0 0.0 0.0\n",
        encoding="utf-8",
    )
    net_w = load_touchstone(wrapped)
    assert net_w.n_freqs == 2
    assert net_w.noise is None


def test_p1_tdr_fixture_mdif_active_pdn_foster_forensics() -> None:
    # Stopband noise must not corrupt TDR est_delay_s.
    freqs = np.linspace(0.1e9, 10.0e9, 101)
    tau = 200e-12
    s = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s21 = 0.9 * np.exp(-1j * 2.0 * math.pi * freqs * tau)
    # Put deep stopband garbage on upper half of band.
    s21[55:] = 1e-7 * np.exp(1j * np.linspace(0, 50.0, freqs.size - 55))
    s[:, 1, 0] = s[:, 0, 1] = s21
    tdr = compute_tdr_profile(NetworkData(freq_hz=freqs, s=s, z0=np.array([50.0, 50.0])))
    assert tdr.est_delay_s == pytest.approx(tau, rel=0.05)

    # 2x-Thru fixture round-trip midpoint check runs cleanly.
    s_ok = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s_ok[:, 1, 0] = s_ok[:, 0, 1] = 0.9 * np.exp(-1j * 2.0 * math.pi * freqs * 100e-12)
    res_fix = check_fixture_2x_thru(NetworkData(freq_hz=freqs, s=s_ok, z0=np.array([50.0, 50.0])))
    assert res_fix.status == CheckStatus.PASS

    # MDIF with non-S column (Noise/scalar) preserves true column offsets for S[1,1]/S[2,1].
    mdf_txt = (
        "BEGIN ACDATA\n"
        "% F(real) NF(real) S[1,1](complex) S[2,1](complex)\n"
        "1.0e9 2.5 0.1 0.0 0.9 0.0\n"
        "2.0e9 2.6 0.2 0.0 0.8 0.0\n"
        "END\n"
    )
    ds = parse_mdif_text(mdf_txt)
    net_m = ds.blocks[0].network
    assert net_m.s[0, 0, 0] == pytest.approx(0.1 + 0.0j)
    assert net_m.s[0, 1, 0] == pytest.approx(0.9 + 0.0j)

    # Unilateral active 2-port (S12 == 0) computes exact MAG.
    su = np.zeros((1, 2, 2), dtype=np.complex128)
    su[0, 0, 0] = 0.2
    su[0, 1, 0] = 4.0
    su[0, 1, 1] = 0.3
    inv = compute_two_port_invariants(su)
    expected_mag = (16.0) / ((1.0 - 0.04) * (1.0 - 0.09))
    assert inv["mag_db"][0] == pytest.approx(10.0 * math.log10(expected_mag), abs=1e-9)

    # PDN with 2D z0 array works and renormalizes cleanly.
    f_pdn = np.logspace(6, 8, 21)
    s_pdn = np.zeros((f_pdn.size, 2, 2), dtype=np.complex128)
    s_pdn[:, 1, 0] = s_pdn[:, 0, 1] = 0.01
    s_pdn[:, 0, 0] = s_pdn[:, 1, 1] = -0.99
    z0_2d = np.full((f_pdn.size, 2), 75.0 + 0j)
    res_pdn = evaluate_pdn_signoff(
        NetworkData(freq_hz=f_pdn, s=s_pdn, z0=z0_2d),
        PdnSignoffSpec(vdd_v=1.0, delta_i_max_a=0.1, z0_ohm=50.0),
    )
    assert res_pdn.status in (CheckStatus.PASS, CheckStatus.FAIL)

    # Foster reactance rejects non-ascending frequency grid.
    non_asc = Path(__file__).parent / "_tmp_nonasc.s1p"
    non_asc.write_text("# GHz S RI R 50\n2.0 0 1\n1.0 0 1\n3.0 0 1\n", encoding="utf-8")
    try:
        rf = FosterReactanceRule().evaluate(
            ContractSpec(
                name="foster",
                device=DeviceCapabilities(passive=True, reciprocal=True, num_ports=1),
            ),
            {"lossless": True, "passive_lti": True, "load_sparam": str(non_asc)},
            non_asc.parent,
        )
        assert rf.status == CheckStatus.OUT_OF_SCOPE
    finally:
        non_asc.unlink(missing_ok=True)

    # Forensics never emits FAIL when margin >= 0 (even on VNA origin with low PQMi/RQMi).
    s_vna = np.zeros((10, 2, 2), dtype=np.complex128)
    s_vna[:, 1, 0] = 1.004  # within vna_measurement default tol
    s_vna[:, 0, 1] = 0.996
    net_vna = NetworkData(freq_hz=np.linspace(1e9, 2e9, 10), s=s_vna, z0=np.array([50.0, 50.0]))
    rp = check_passivity(net_vna, tol=0.01, artifact_origin="vna_measurement")
    assert rp.margin is not None and rp.margin >= 0.0 and rp.status == CheckStatus.PASS
    rr = check_reciprocity(net_vna, tol=0.01, artifact_origin="vna_measurement")
    assert rr.margin is not None and rr.margin >= 0.0 and rr.status == CheckStatus.PASS
