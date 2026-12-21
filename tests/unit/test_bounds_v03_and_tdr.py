"""Wave 2 tests: RF-Bounds B13-B18, TDR forensics, and SI/active/noise spec metrics."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from scipy import signal

from rfauto_contract.bounds import (
    compute_coupler_min_thru_loss_db,
    compute_dielectric_loss_db_per_m,
    compute_fspl_db,
    compute_hammerstad_roughness_factor,
    compute_min_filter_order,
    compute_noise_circle,
    compute_noise_factor_at_gamma,
    compute_shannon_capacity_bps,
    compute_stability_circles,
    create_default_bound_registry,
)
from rfauto_contract.checks import check_tdr_profile, compute_tdr_profile, evaluate_spec_rule
from rfauto_contract.core.enums import CheckStatus, ComparisonOp
from rfauto_contract.core.models import ContractSpec, NetworkData, SpecRuleConfig
from rfauto_contract.io import load_touchstone

DATASET_DIR = Path(__file__).resolve().parents[2] / "datasets" / "real_world"


def test_b13_noise_circles_and_b14_stability_on_real_bfu520() -> None:
    reg = create_default_bound_registry()
    bfu_path = DATASET_DIR / "BFU520_05V0_010mA_NF_SP.s2p"

    # Analytic noise-circle check: points on circle achieve target NF exactly.
    fmin_db, gopt, rn, tgt_db = 0.9, 0.35 + 0.15j, 8.0, 1.5
    c_f, r_f = compute_noise_circle(fmin_db, gopt, rn, tgt_db, z0_ohm=50.0)
    g_on = c_f + r_f * np.exp(1j * 0.7)
    nf_on = 10.0 * math.log10(compute_noise_factor_at_gamma(fmin_db, gopt, rn, g_on))
    assert math.isclose(nf_on, tgt_db, abs_tol=1e-9)

    # B13 on real BFU520: target 0.5 dB < Fmin -> HARD FAIL; target 1.5 dB -> PASS.
    c_fail = ContractSpec.model_validate(
        {
            "schema_version": "0.1",
            "name": "BFU520 impossible NF",
            "device": {"passive": False, "reciprocal": False, "num_ports": 2},
            "bounds": {
                "noise_circles": {
                    "load_sparam": str(bfu_path),
                    "band": ["800 MHz", "1800 MHz"],
                    "target_nf_db": "0.5 dB",
                }
            },
        }
    )
    r_fail = reg.evaluate_all(c_fail, DATASET_DIR)[0]
    assert r_fail.status == CheckStatus.FAIL

    c_pass = ContractSpec.model_validate(
        {
            "schema_version": "0.1",
            "name": "BFU520 feasible NF",
            "device": {"passive": False, "reciprocal": False, "num_ports": 2},
            "bounds": {
                "noise_circles": {
                    "load_sparam": str(bfu_path),
                    "band": ["800 MHz", "1800 MHz"],
                    "target_nf_db": "1.5 dB",
                }
            },
        }
    )
    r_pass = reg.evaluate_all(c_pass, DATASET_DIR)[0]
    assert r_pass.status == CheckStatus.PASS
    assert r_pass.details["nf_50ohm_db"] >= r_pass.limit  # type: ignore[operator]

    # B14 stability circles on real BFU520 (active BJT conditionally stable at low freq).
    bfu = load_touchstone(bfu_path)
    stab = compute_stability_circles(bfu.s)
    assert np.all(np.isfinite(stab["mu"])) and np.all(np.isfinite(stab["mu_prime"]))
    c_stab = ContractSpec.model_validate(
        {
            "schema_version": "0.1",
            "name": "BFU520 stability",
            "device": {"passive": False, "reciprocal": False, "num_ports": 2},
            "bounds": {"stability_circles": {"load_sparam": str(bfu_path)}},
        }
    )
    r_stab = reg.evaluate_all(c_stab, DATASET_DIR)[0]
    assert r_stab.status in (CheckStatus.PASS, CheckStatus.WARN)

    # OUT_OF_SCOPE when missing mandatory preconditions.
    c_oos = ContractSpec.model_validate(
        {
            "schema_version": "0.1",
            "name": "B13/B14 OOS",
            "device": {"passive": False, "reciprocal": False, "num_ports": 2},
            "bounds": {"noise_circles": {}, "stability_circles": {}},
        }
    )
    for res in reg.evaluate_all(c_oos, DATASET_DIR):
        assert res.status == CheckStatus.OUT_OF_SCOPE


def test_b15_skin_loss_b16_filter_order_b17_link_b18_coupler(tmp_path: Path) -> None:
    reg = create_default_bound_registry()

    # B15: Dielectric + Hammerstad roughness factor.
    assert compute_dielectric_loss_db_per_m(10e9, 3.5, 0.02) > 20.0
    assert compute_hammerstad_roughness_factor(10e9, 2e-6) > 1.3
    c15 = ContractSpec.model_validate(
        {
            "schema_version": "0.1",
            "name": "Lossy FR4",
            "device": {"passive": True, "reciprocal": True, "num_ports": 2},
            "bounds": {
                "skin_effect_loss": {
                    "freq": "10 GHz",
                    "length": "100 mm",
                    "er_eff": 3.5,
                    "tan_delta": 0.02,
                    "max_loss_db": "0.5 dB",
                    "trace_width": "0.2 mm",
                    "z0": 50.0,
                    "rms_roughness": "2 um",
                }
            },
        }
    )
    assert reg.evaluate_all(c15, tmp_path)[0].status == CheckStatus.FAIL

    # B16: Cross-check exact filter order against SciPy buttord / cheb1ord / ellipord.
    ws, rp, rs = 1.5, 0.5, 40.0
    assert compute_min_filter_order("butterworth", ws, rp, rs) == signal.buttord(
        1.0, ws, rp, rs, analog=True
    )[0]
    assert compute_min_filter_order("chebyshev", ws, rp, rs) == signal.cheb1ord(
        1.0, ws, rp, rs, analog=True
    )[0]
    assert compute_min_filter_order("elliptic", ws, rp, rs) == signal.ellipord(
        1.0, ws, rp, rs, analog=True
    )[0]
    c16_fail = ContractSpec.model_validate(
        {
            "schema_version": "0.1",
            "name": "Impossible order",
            "device": {"passive": True, "reciprocal": True, "num_ports": 2},
            "bounds": {
                "filter_order": {
                    "prototype": "chebyshev",
                    "declared_order": 3,
                    "ws_ratio": 1.5,
                    "passband_ripple_db": "0.5 dB",
                    "stopband_atten_db": "40 dB",
                }
            },
        }
    )
    assert reg.evaluate_all(c16_fail, tmp_path)[0].status == CheckStatus.FAIL

    # B17: Link budget & Shannon capacity.
    assert math.isclose(compute_fspl_db(2.4e9, 100.0), 80.04, abs_tol=0.1)
    assert compute_shannon_capacity_bps(20e6, 20.0) > 100e6
    c17_fail = ContractSpec.model_validate(
        {
            "schema_version": "0.1",
            "name": "Impossible Shannon",
            "device": {"passive": False, "reciprocal": False, "num_ports": 2},
            "bounds": {
                "link_budget": {
                    "freq": "2.4 GHz",
                    "distance": "1 km",
                    "tx_power_dbm": 0.0,
                    "bandwidth": "1 MHz",
                    "target_data_rate_bps": 1e9,
                }
            },
        }
    )
    assert reg.evaluate_all(c17_fail, tmp_path)[0].status == CheckStatus.FAIL

    # B18: 3 dB coupler requires thru loss >= 3.01 dB.
    assert math.isclose(compute_coupler_min_thru_loss_db(3.0103), 3.0103, abs_tol=1e-3)
    c18_fail = ContractSpec.model_validate(
        {
            "schema_version": "0.1",
            "name": "Coupler violation",
            "device": {"passive": True, "reciprocal": True, "num_ports": 4},
            "bounds": {"coupler_power": {"coupling_db": "3 dB", "max_thru_loss_db": "1.0 dB"}},
        }
    )
    assert reg.evaluate_all(c18_fail, tmp_path)[0].status == CheckStatus.FAIL


def test_tdr_profile_and_real_microstrip() -> None:
    """Constant 75-Ohm load reflection (rho=+0.2) settles TDR impedance near 75 Ohm."""
    freqs = np.linspace(0.0, 20e9, 201)
    s = np.full((201, 1, 1), 0.2 + 0.0j, dtype=np.complex128)
    net_75 = NetworkData(freq_hz=freqs, s=s, z0=np.array([50.0], dtype=np.complex128))
    prof = compute_tdr_profile(net_75, port=1, z_ref=50.0)
    # After t > 0 settles, Z should reach ~75 Ohm.
    mid = prof.z_ohm[prof.time_s > 0.2e-9]
    assert mid.size > 5
    assert 70.0 < float(np.median(mid[: len(mid) // 2])) < 80.0

    res_ms = check_tdr_profile(load_touchstone(DATASET_DIR / "dut_microstrip_3cm.s2p"))
    assert res_ms.status in (CheckStatus.PASS, CheckStatus.WARN)
    assert res_ms.details["z_max_ohm"] > res_ms.details["z_min_ohm"]


def test_new_v03_spec_metrics_on_bfu520_and_line() -> None:
    bfu = load_touchstone(DATASET_DIR / "BFU520_05V0_010mA_NF_SP.s2p")
    for metric, op, limit in [
        ("stability_mu_prime", ComparisonOp.GE, "0.1"),
        ("mason_u_db", ComparisonOp.GE, "10 dB"),
        ("msg_db", ComparisonOp.GE, "10 dB"),
        ("nfmin_db", ComparisonOp.LE, "1.5 dB"),
        ("nf_50ohm_db", ComparisonOp.LE, "3.0 dB"),
    ]:
        r = evaluate_spec_rule(
            bfu,
            SpecRuleConfig(
                id=f"m_{metric}",
                metric=metric,
                band=("600 MHz", "1800 MHz"),
                op=op,
                limit=limit,
            ),
        )
        assert r.status == CheckStatus.PASS, f"{metric}: {r.message}"

    # mag_db on an unconditionally stable 2-port (attenuator / neutralized stage) passes cleanly.
    f2 = np.linspace(1e9, 3e9, 11)
    s_uncond = np.zeros((11, 2, 2), dtype=np.complex128)
    s_uncond[:, 1, 0] = 2.0
    s_uncond[:, 0, 1] = 0.05
    net_uncond = NetworkData(
        freq_hz=f2, s=s_uncond, z0=np.array([50.0, 50.0], dtype=np.complex128)
    )
    r_mag = evaluate_spec_rule(
        net_uncond,
        SpecRuleConfig(
            id="m_mag",
            metric="mag_db",
            band=("1 GHz", "3 GHz"),
            op=ComparisonOp.GE,
            limit="6.0 dB",
        ),
    )
    assert r_mag.status == CheckStatus.PASS

    ms = load_touchstone(DATASET_DIR / "dut_microstrip_3cm.s2p")
    r_ild = evaluate_spec_rule(
        ms,
        SpecRuleConfig(
            id="ild",
            metric="ild_db",
            port_out=2,
            port_in=1,
            band=("1 GHz", "10 GHz"),
            op=ComparisonOp.LE,
            limit="2.0 dB",
        ),
    )
    assert r_ild.status == CheckStatus.PASS
    r_gd = evaluate_spec_rule(
        ms,
        SpecRuleConfig(
            id="gd_rip",
            metric="group_delay_ripple_ps",
            port_out=2,
            port_in=1,
            band=("1 GHz", "10 GHz"),
            op=ComparisonOp.LE,
            limit="500 ps",
        ),
    )
    assert r_gd.status == CheckStatus.PASS
