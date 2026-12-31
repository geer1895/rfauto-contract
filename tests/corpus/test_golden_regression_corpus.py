"""Golden zero-false-positive & poison regression corpus for rf-contract v0.2."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from rfauto_contract.bounds import compute_passive_loss_noise_factor, create_default_bound_registry
from rfauto_contract.checks import (
    arbitrate_solvers,
    check_causality,
    check_passivity,
    check_reciprocity,
    check_undersampling,
    evaluate_spec_rule,
)
from rfauto_contract.core.enums import CheckStatus, ComparisonOp
from rfauto_contract.core.models import ContractSpec, NetworkData, SpecRuleConfig
from rfauto_contract.core.renorm import renormalize_network
from rfauto_contract.engine import ContractRunner
from rfauto_contract.io import write_touchstone


def test_golden_1_wilkinson_absorptive_divider_no_false_conviction(tmp_path: Path) -> None:
    """Wilkinson divider has internal isolation resistor -> must NOT trigger 3-port FAIL."""
    reg = create_default_bound_registry()
    spec = ContractSpec.model_validate(
        {
            "schema_version": "0.1",
            "name": "Wilkinson Power Divider",
            "device": {
                "passive": True,
                "reciprocal": True,
                "num_ports": 3,
                "topology_class": "divider",
            },
            "bounds": {
                "lossless_reciprocal_3port": {
                    "lossless_ideal": True,
                    "internal_absorptive_elements": True,
                    "all_ports_matched": True,
                }
            },
        }
    )
    res = reg.evaluate_all(spec, tmp_path)[0]
    assert res.status == CheckStatus.OUT_OF_SCOPE


def test_golden_2_ferrite_isolator_reciprocity_and_interpretation() -> None:
    """Ferrite isolator: reciprocal=False -> SKIPPED/no false fail; reciprocal=True -> FAIL+note."""
    freqs = np.linspace(8e9, 12e9, 21)
    s_iso = np.zeros((21, 2, 2), dtype=np.complex128)
    s_iso[:, 1, 0] = 0.92  # Forward thru
    s_iso[:, 0, 1] = 0.03  # 30 dB reverse isolation
    net = NetworkData(freq_hz=freqs, s=s_iso, z0=np.array([50.0, 50.0], dtype=np.complex128))

    assert check_passivity(net).status == CheckStatus.PASS
    r_fail = check_reciprocity(net)
    assert r_fail.status == CheckStatus.FAIL
    assert r_fail.interpretation is not None
    assert (
        "isolator" in r_fail.interpretation.lower()
        or "reciprocal" in r_fail.interpretation.lower()
    )

    # Running ContractRunner with reciprocal=False yields clean PASS.
    spec = ContractSpec.model_validate(
        {
            "schema_version": "0.1",
            "name": "Ferrite Isolator",
            "device": {"passive": True, "reciprocal": False, "num_ports": 2},
            "forensics": {
                "check_passivity": True,
                "check_reciprocity": True,
                "check_causality": False,
            },
        }
    )
    rep = ContractRunner().run_in_memory(spec, base_dir=Path("."), nominal=net)
    assert rep.exit_code == 0
    assert rep.forensics_clean is True


def test_golden_3_unequal_50_to_75_ohm_transformer_passes_power_wave_renorm() -> None:
    """Ideal lossless quarter-wave / matched 50 -> 75 ohm transformer stays passive & reciprocal."""
    freqs = np.linspace(1e9, 5e9, 21)
    # In power waves with unequal port Z0=[50, 75], an ideal matched transformer has S21=S12=1.
    s_t = np.zeros((21, 2, 2), dtype=np.complex128)
    s_t[:, 1, 0] = 0.98
    s_t[:, 0, 1] = 0.98
    net = NetworkData(freq_hz=freqs, s=s_t, z0=np.array([50.0, 75.0], dtype=np.complex128))

    # Renormalizing to common 50 ohm real impedance preserves passivity & reciprocity.
    net_50 = renormalize_network(net, 50.0)
    assert check_passivity(net_50).status == CheckStatus.PASS
    assert check_reciprocity(net_50).status == CheckStatus.PASS


def test_golden_4_long_cable_3p2ns_minus60db_noise() -> None:
    """3.2 ns transmission line with -60 dB noise passes both AAA undersampling & Triverio FDR."""
    rng = np.random.default_rng(123)
    freqs = np.arange(2.0e9, 8.05e9, 0.1e9)
    tau = 3.2e-9
    sigma = 10.0 ** (-60.0 / 20.0)
    noise = (
        rng.normal(scale=sigma / math.sqrt(2.0), size=freqs.size)
        + 1j * rng.normal(scale=sigma / math.sqrt(2.0), size=freqs.size)
    )
    s = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s[:, 1, 0] = 0.88 * np.exp(-1j * 2.0 * np.pi * freqs * tau) + noise
    s[:, 0, 1] = s[:, 1, 0]
    net = NetworkData(freq_hz=freqs, s=s, z0=np.array([50.0, 50.0], dtype=np.complex128))

    assert check_undersampling(net, noise_floor=sigma).status == CheckStatus.PASS
    assert check_causality(net, artifact_origin="em_simulation").status in (
        CheckStatus.PASS,
        CheckStatus.OUT_OF_SCOPE,
    )


def test_golden_5_noisy_vna_minus50db_passivity_reciprocity_helton(tmp_path: Path) -> None:
    """-50 dB noisy VNA .s1p/.s2p passes passivity, reciprocity, and Helton bound."""
    rng = np.random.default_rng(7)
    freqs = np.linspace(1.0e9, 5.0e9, 81)
    sigma = 10.0 ** (-50.0 / 20.0)  # ~0.00316

    # Slightly noisy passive reciprocal thru near 0 dB
    n21 = (
        rng.normal(scale=sigma / math.sqrt(2.0), size=freqs.size)
        + 1j * rng.normal(scale=sigma / math.sqrt(2.0), size=freqs.size)
    )
    n12 = (
        rng.normal(scale=sigma / math.sqrt(2.0), size=freqs.size)
        + 1j * rng.normal(scale=sigma / math.sqrt(2.0), size=freqs.size)
    )
    s2 = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s2[:, 1, 0] = 0.996 + n21
    s2[:, 0, 1] = 0.996 + n12
    net2 = NetworkData(freq_hz=freqs, s=s2, z0=np.array([50.0, 50.0], dtype=np.complex128))
    assert check_passivity(net2, artifact_origin="vna_measurement").status == CheckStatus.PASS
    assert check_reciprocity(net2, artifact_origin="vna_measurement").status == CheckStatus.PASS

    # Noisy parallel RC load .s1p -> Helton bound accepts modest achievable RL target (-6 dB)
    r_ohm, c_f = 50.0, 1.5e-12
    z_l = 1.0 / (1.0 / r_ohm + 1j * 2.0 * np.pi * freqs * c_f)
    gamma = (z_l - 50.0) / (z_l + 50.0)
    n1 = (
        rng.normal(scale=sigma / math.sqrt(2.0), size=freqs.size)
        + 1j * rng.normal(scale=sigma / math.sqrt(2.0), size=freqs.size)
    )
    s1 = np.clip(np.abs(gamma + n1), 0.0, 0.999) * np.exp(1j * np.angle(gamma + n1))
    p_s1p = write_touchstone(
        NetworkData(freq_hz=freqs, s=s1[:, None, None], z0=np.array([50.0], dtype=np.complex128)),
        tmp_path / "vna_rc.s1p",
    )
    reg = create_default_bound_registry()
    spec = ContractSpec.model_validate(
        {
            "schema_version": "0.1",
            "name": "Noisy VNA Helton",
            "device": {
                "passive": True,
                "reciprocal": True,
                "num_ports": 1,
                "artifact_origin": "vna_measurement",
            },
            "bounds": {
                "nevanlinna_pick": {
                    "matching_network_lossless": True,
                    "load_sparam": p_s1p.name,
                    "f_low": "2 GHz",
                    "f_high": "4 GHz",
                    "target_s11_db": -6.0,
                    "vna_noise_floor": "-50 dB",
                }
            },
        }
    )
    res = reg.evaluate_all(spec, tmp_path)[0]
    assert res.status in (CheckStatus.PASS, CheckStatus.OUT_OF_SCOPE)


def test_golden_6_dual_mode_externally_matched_small_antenna(tmp_path: Path) -> None:
    """Dual-mode externally matched ESA passes Chu-Bode-Fano bound."""
    reg = create_default_bound_registry()
    spec = ContractSpec.model_validate(
        {
            "schema_version": "0.1",
            "name": "Dual-Mode Matched ESA",
            "device": {
                "passive": True,
                "reciprocal": True,
                "num_ports": 1,
                "topology_class": "antenna",
            },
            "bounds": {
                "chu_harrington": {
                    "f0": "2.4 GHz",
                    "enclosing_sphere_radius": "10 mm",  # ka ~ 0.503
                    "ground_plane_mode": "full_chassis_included",
                    "min_radiation_efficiency": 0.90,
                    "single_mode_linear_pol": False,
                    "matching_stages": "multi_stage",
                    "target_s11_db": -9.54,  # VSWR ~ 2.0
                    "target_fbw": 0.30,  # Exceeds unmatched single-mode, feasible w/ dual+BF
                }
            },
        }
    )
    res = reg.evaluate_all(spec, tmp_path)[0]
    assert res.status == CheckStatus.PASS


def test_golden_7_cryogenic_15k_lna(tmp_path: Path) -> None:
    """15 K passive front-end + LNA passes cryogenic Friis check."""
    assert compute_passive_loss_noise_factor(1.0, physical_temp_k=15.0) < 1.02
    reg = create_default_bound_registry()
    spec = ContractSpec.model_validate(
        {
            "schema_version": "0.1",
            "name": "Cryogenic 15K Front-End",
            "device": {"passive": False, "reciprocal": False, "num_ports": 2},
            "bounds": {
                "friis_noise": {
                    "physical_temp_k": 15.0,
                    "pre_loss_db": 1.0,
                    "stage1_nf_min_db": 0.15,
                    "target_system_nf_db": 0.40,
                }
            },
        }
    )
    assert reg.evaluate_all(spec, tmp_path)[0].status == CheckStatus.PASS


def test_golden_8_four_port_differential_channel() -> None:
    """Symmetric 4-port differential interconnect passes sdd_db and scd_db masks."""
    freqs = np.linspace(1e9, 10e9, 31)
    s = np.zeros((31, 4, 4), dtype=np.complex128)
    s[:, 1, 0] = s[:, 0, 1] = 0.92 * np.exp(-1j * 2 * np.pi * freqs * 0.1e-9)
    s[:, 3, 2] = s[:, 2, 3] = 0.92 * np.exp(-1j * 2 * np.pi * freqs * 0.1e-9)
    net = NetworkData(freq_hz=freqs, s=s, z0=np.full(4, 50.0, dtype=np.complex128))
    pairs = [(1, 3), (2, 4)]

    assert (
        evaluate_spec_rule(
            net,
            SpecRuleConfig(
                id="sdd21",
                metric="sdd_db",
                port_out=2,
                port_in=1,
                band=("1 GHz", "10 GHz"),
                op=ComparisonOp.GE,
                limit="-1.0 dB",
            ),
            differential_pairs=pairs,
        ).status
        == CheckStatus.PASS
    )
    assert (
        evaluate_spec_rule(
            net,
            SpecRuleConfig(
                id="scd21",
                metric="scd_db",
                port_out=2,
                port_in=1,
                band=("1 GHz", "10 GHz"),
                op=ComparisonOp.LE,
                limit="-40 dB",
            ),
            differential_pairs=pairs,
        ).status
        == CheckStatus.PASS
    )


def test_golden_9_dual_solver_0p5ps_offset_and_polarity_flip() -> None:
    """0.5 ps port reference-plane offset + 180-deg polarity flip diagnosed cleanly."""
    freqs = np.linspace(2e9, 6e9, 81)
    w = 2.0 * np.pi * freqs
    s_pri = np.zeros((81, 2, 2), dtype=np.complex128)
    s_pri[:, 0, 0] = 0.3 * np.exp(-1j * w * 0.15e-9)
    s_pri[:, 1, 1] = 0.25 * np.exp(-1j * w * 0.12e-9)
    s_pri[:, 1, 0] = s_pri[:, 0, 1] = 0.85 * np.exp(-1j * w * 0.25e-9)

    tau2 = 0.5e-12  # 0.5 ps port-2 offset
    pol = np.diag([1.0, -1.0])
    s_sec = np.empty_like(s_pri)
    for k in range(freqs.size):
        ph = np.diag([1.0, np.exp(1j * w[k] * tau2)])
        s_sec[k] = ph @ pol @ s_pri[k] @ pol @ ph

    net1 = NetworkData(freq_hz=freqs, s=s_pri, z0=np.array([50.0, 50.0], dtype=np.complex128))
    net2 = NetworkData(freq_hz=freqs, s=s_sec, z0=np.array([50.0, 50.0], dtype=np.complex128))
    res = arbitrate_solvers(
        net1, net2, max_port_delay_s=10e-12, allow_polarity_flip_detect=True
    )
    assert res.status == CheckStatus.FAIL
    assert res.details["diagnostic_code"] == "PORT_REFERENCE_OFFSET_OR_FLIP"
    assert res.details["port_polarity"][1] == -1
