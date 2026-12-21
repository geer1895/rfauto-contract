"""Defense layer 4: Public physical adjudication corpus (HOLDS / VIOLATED / OUT_OF_SCOPE)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from rfauto_contract.bounds import compute_bode_fano_min_gamma, create_default_bound_registry
from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import ContractSpec, NetworkData
from rfauto_contract.io import write_touchstone


def _make_contract(
    *,
    device: dict[str, Any],
    bounds: dict[str, dict[str, Any]],
    specs: list[dict[str, Any]] | None = None,
) -> ContractSpec:
    return ContractSpec.model_validate(
        {
            "schema_version": "0.1",
            "name": "Corpus Case",
            "device": device,
            "bounds": bounds,
            "specs": specs or [],
        }
    )


def _write_demo_transistor_s2p(path: Path) -> Path:
    """Create a realistic unconditionally stable single-stage transistor .s2p (MAG ~ 12.6 dB)."""
    freqs = np.linspace(8.0e9, 12.0e9, 21)
    s = np.zeros((21, 2, 2), dtype=np.complex128)
    s[:, 0, 0] = 0.45 * np.exp(-1j * 1.2)
    s[:, 0, 1] = 0.08 * np.exp(1j * 0.5)
    s[:, 1, 0] = 2.6 * np.exp(1j * 1.8)
    s[:, 1, 1] = 0.35 * np.exp(-1j * 1.0)
    net = NetworkData(freq_hz=freqs, s=s, z0=np.array([50.0, 50.0], dtype=np.complex128))
    return write_touchstone(net, path)


def _write_parallel_rc_s1p(path: Path, r_ohm: float = 50.0, c_f: float = 2.0e-12) -> Path:
    freqs = np.linspace(0.5e9, 6.0e9, 151)
    y_l = 1.0 / r_ohm + 1j * 2.0 * np.pi * freqs * c_f
    y0 = 1.0 / 50.0
    s = ((y0 - y_l) / (y0 + y_l))[:, np.newaxis, np.newaxis]
    net = NetworkData(freq_hz=freqs, s=s, z0=np.array([50.0], dtype=np.complex128))
    return write_touchstone(net, path)


def test_corpus_holds_zero_false_positives(tmp_path: Path) -> None:
    """HOLDS bucket: physically legitimate devices must yield 0% false-positive convictions."""
    reg = create_default_bound_registry()
    tx_s2p = _write_demo_transistor_s2p(tmp_path / "tx.s2p")
    rc_s1p = _write_parallel_rc_s1p(tmp_path / "rc.s1p")

    # 1. Valid lossy Wilkinson 3-port divider (lossless_ideal=False -> not convicted)
    c_wilk = _make_contract(
        device={"passive": True, "reciprocal": True, "num_ports": 3, "topology_class": "divider"},
        bounds={"lossless_reciprocal_3port": {"lossless_ideal": False, "all_ports_matched": True}},
    )
    res_wilk = reg.evaluate_all(c_wilk, tmp_path)[0]
    assert res_wilk.status in (CheckStatus.PASS, CheckStatus.OUT_OF_SCOPE)

    # 2. Valid Bode-Fano target (relaxed 3 dB above theoretical ceiling)
    gamma_bf = compute_bode_fano_min_gamma(
        "parallel_rc", r_ohm=50.0, c_f=2e-12, f_low_hz=2e9, f_high_hz=4e9
    )
    rl_best_db = 20.0 * math.log10(gamma_bf)
    c_bf = _make_contract(
        device={"passive": True, "reciprocal": True, "num_ports": 1, "topology_class": "matching"},
        bounds={
            "bode_fano_canonical": {
                "matching_network_lossless": True,
                "load_type": "parallel_rc",
                "r": "50 Ohm",
                "c": "2 pF",
                "f_low": "2 GHz",
                "f_high": "4 GHz",
                "target_s11_db": rl_best_db + 3.0,
            }
        },
    )
    assert reg.evaluate_all(c_bf, tmp_path)[0].status == CheckStatus.PASS

    # 3. Valid Nevanlinna-Pick target on .s1p load
    c_pick = _make_contract(
        device={"passive": True, "reciprocal": True, "num_ports": 1, "topology_class": "matching"},
        bounds={
            "nevanlinna_pick": {
                "matching_network_lossless": True,
                "load_sparam": rc_s1p.name,
                "f_low": "2 GHz",
                "f_high": "4 GHz",
                "target_s11_db": rl_best_db + 3.0,
            }
        },
    )
    assert reg.evaluate_all(c_pick, tmp_path)[0].status == CheckStatus.PASS

    # 4. Valid electrically small antenna within Chu-Harrington bound
    c_chu = _make_contract(
        device={"passive": True, "reciprocal": True, "num_ports": 1, "topology_class": "antenna"},
        bounds={
            "chu_harrington": {
                "ground_plane_included_in_radius": True,
                "min_radiation_efficiency": 0.5,
                "f0": "1 GHz",
                "enclosing_sphere_radius": "25 mm",
                "target_s11_db": "-6 dB",
                "target_fbw": 0.05,
            }
        },
    )
    assert reg.evaluate_all(c_chu, tmp_path)[0].status == CheckStatus.PASS

    # 5. Valid single-stage LNA below MAG (demo transistor MAG = 9.88 dB)
    c_lna = _make_contract(
        device={"passive": False, "reciprocal": False, "num_ports": 2, "topology_class": "lna"},
        bounds={
            "active_two_port": {
                "transistor_sparam": tx_s2p.name,
                "single_stage_device": True,
                "external_neutralization": False,
                "target_band": ["9 GHz", "11 GHz"],
                "target_gain_db": 8.5,
            },
            "friis_noise": {
                "ambient_temp_k": 290.0,
                "pre_loss_db": 0.4,
                "stage1_nf_min_db": 0.9,
                "target_system_nf_db": 1.6,
            },
        },
    )
    lna_results = reg.evaluate_all(c_lna, tmp_path)
    assert all(r.status == CheckStatus.PASS for r in lna_results)

    # 6. Tier 3 Cohn benchmark: even when target beats ideal model, status is WARN (never FAIL)
    c_cohn = _make_contract(
        device={"passive": True, "reciprocal": True, "num_ports": 2, "topology_class": "filter"},
        bounds={
            "cohn_filter_loss": {
                "order": 4,
                "prototype": "chebyshev",
                "ripple_db": 0.1,
                "f_low": "3.4 GHz",
                "f_high": "3.6 GHz",
                "estimated_qu": 100.0,
            }
        },
        specs=[
            {
                "id": "il",
                "metric": "s_db",
                "port_out": 2,
                "port_in": 1,
                "band": ["3.4 GHz", "3.6 GHz"],
                "op": ">=",
                "limit": "-0.5 dB",
            }
        ],
    )
    cohn_res = reg.evaluate_all(c_cohn, tmp_path)[0]
    assert cohn_res.tier == VerdictTier.MODEL_BENCHMARK
    assert cohn_res.status == CheckStatus.WARN
    assert cohn_res.details["verdict_tag"] == "EXCEEDS_IDEAL_MODEL"


def test_corpus_violated_100pct_detection(tmp_path: Path) -> None:
    """VIOLATED bucket: physically impossible poison fixtures must be intercepted 100%."""
    reg = create_default_bound_registry()
    tx_s2p = _write_demo_transistor_s2p(tmp_path / "tx.s2p")
    rc_s1p = _write_parallel_rc_s1p(tmp_path / "rc.s1p")

    gamma_bf = compute_bode_fano_min_gamma(
        "parallel_rc", r_ohm=50.0, c_f=2e-12, f_low_hz=2e9, f_high_hz=4e9
    )
    rl_best_db = 20.0 * math.log10(gamma_bf)

    cases: list[tuple[ContractSpec, VerdictTier]] = [
        # B1: lossless reciprocal 3-port matched simultaneously
        (
            _make_contract(
                device={"passive": True, "reciprocal": True, "num_ports": 3},
                bounds={
                    "lossless_reciprocal_3port": {
                        "lossless_ideal": True,
                        "all_ports_matched": True,
                    }
                },
            ),
            VerdictTier.HARD_VIOLATION,
        ),
        # B2: exceed Bode-Fano by 3 dB
        (
            _make_contract(
                device={"passive": True, "reciprocal": True, "num_ports": 1},
                bounds={
                    "bode_fano_canonical": {
                        "matching_network_lossless": True,
                        "load_type": "parallel_rc",
                        "r": "50 Ohm",
                        "c": "2 pF",
                        "f_low": "2 GHz",
                        "f_high": "4 GHz",
                        "target_s11_db": rl_best_db - 3.0,
                    }
                },
            ),
            VerdictTier.CONDITIONAL_BOUND,
        ),
        # B3: exceed Helton direct jw bound on .s1p load by 3 dB
        (
            _make_contract(
                device={"passive": True, "reciprocal": True, "num_ports": 1},
                bounds={
                    "nevanlinna_pick": {
                        "matching_network_lossless": True,
                        "load_sparam": rc_s1p.name,
                        "f_low": "2 GHz",
                        "f_high": "4 GHz",
                        "target_s11_db": rl_best_db - 3.0,
                    }
                },
            ),
            VerdictTier.CONDITIONAL_BOUND,
        ),
        # B4: electrically small antenna asking impossible bandwidth
        (
            _make_contract(
                device={"passive": True, "reciprocal": True, "num_ports": 1},
                bounds={
                    "chu_harrington": {
                        "ground_plane_included_in_radius": True,
                        "min_radiation_efficiency": 0.9,
                        "f0": "1 GHz",
                        "enclosing_sphere_radius": "10 mm",
                        "target_s11_db": "-15 dB",
                        "target_fbw": 0.25,
                    }
                },
            ),
            VerdictTier.CONDITIONAL_BOUND,
        ),
        # B5: single-stage LNA target gain exceeds MAG by > 3 dB
        (
            _make_contract(
                device={"passive": False, "reciprocal": False, "num_ports": 2},
                bounds={
                    "active_two_port": {
                        "transistor_sparam": tx_s2p.name,
                        "single_stage_device": True,
                        "external_neutralization": False,
                        "target_band": ["9 GHz", "11 GHz"],
                        "target_gain_db": 20.0,
                    }
                },
            ),
            VerdictTier.HARD_VIOLATION,
        ),
        # B6: target NF below Friis noise floor
        (
            _make_contract(
                device={"passive": False, "reciprocal": False, "num_ports": 2},
                bounds={
                    "friis_noise": {
                        "ambient_temp_k": 290.0,
                        "pre_loss_db": 0.8,
                        "stage1_nf_min_db": 1.0,
                        "target_system_nf_db": 1.2,
                    }
                },
            ),
            VerdictTier.CONDITIONAL_BOUND,
        ),
    ]

    for contract, expected_tier in cases:
        res = reg.evaluate_all(contract, tmp_path)[0]
        assert res.status == CheckStatus.FAIL, f"Failed to detect violation: {res}"
        assert res.tier == expected_tier
        assert res.margin is not None and res.margin < 0.0
        assert res.remediation_hint is not None


def test_corpus_out_of_scope_100pct_abstention(tmp_path: Path) -> None:
    """OUT_OF_SCOPE bucket: missing/out-of-regime preconditions must abstain honestly."""
    reg = create_default_bound_registry()

    # Create heavily noisy .s1p that cannot pass rational Vector Fitting tolerance.
    rng = np.random.default_rng(123)
    freqs = np.linspace(1e9, 4e9, 61)
    noisy_s = (0.3 + rng.normal(scale=0.15, size=61) + 1j * rng.normal(scale=0.15, size=61))
    noisy_s = noisy_s * np.minimum(1.0, 0.9 / np.maximum(np.abs(noisy_s), 1e-6))
    noisy_s1p = write_touchstone(
        NetworkData(
            freq_hz=freqs,
            s=noisy_s[:, np.newaxis, np.newaxis],
            z0=np.array([50.0], dtype=np.complex128),
        ),
        tmp_path / "noisy.s1p",
    )

    abstention_cases = [
        # Missing ground_plane_included_in_radius
        _make_contract(
            device={"passive": True, "reciprocal": True, "num_ports": 1},
            bounds={
                "chu_harrington": {
                    "min_radiation_efficiency": 0.7,
                    "f0": "2.4 GHz",
                    "enclosing_sphere_radius": "10 mm",
                    "target_s11_db": "-10 dB",
                    "target_fbw": 0.05,
                }
            },
        ),
        # Missing min_radiation_efficiency
        _make_contract(
            device={"passive": True, "reciprocal": True, "num_ports": 1},
            bounds={
                "chu_harrington": {
                    "ground_plane_included_in_radius": True,
                    "f0": "2.4 GHz",
                    "enclosing_sphere_radius": "10 mm",
                    "target_s11_db": "-10 dB",
                    "target_fbw": 0.05,
                }
            },
        ),
        # Electrically large antenna (ka > 1.0)
        _make_contract(
            device={"passive": True, "reciprocal": True, "num_ports": 1},
            bounds={
                "chu_harrington": {
                    "ground_plane_included_in_radius": True,
                    "min_radiation_efficiency": 0.8,
                    "f0": "5 GHz",
                    "enclosing_sphere_radius": "25 mm",
                    "target_s11_db": "-10 dB",
                    "target_fbw": 0.1,
                }
            },
        ),
        # Non-canonical load sent to analytical Bode-Fano
        _make_contract(
            device={"passive": True, "reciprocal": True, "num_ports": 1},
            bounds={
                "bode_fano_canonical": {
                    "matching_network_lossless": True,
                    "load_type": "arbitrary_rlc_5elem",
                    "r": "50 Ohm",
                    "f_low": "2 GHz",
                    "f_high": "3 GHz",
                    "target_s11_db": "-10 dB",
                }
            },
        ),
        # Wideband 40% FBW filter sent to narrowband Cohn loss
        _make_contract(
            device={
                "passive": True,
                "reciprocal": True,
                "num_ports": 2,
                "topology_class": "filter",
            },
            bounds={
                "cohn_filter_loss": {
                    "order": 4,
                    "f_low": "2.0 GHz",
                    "f_high": "3.0 GHz",
                    "estimated_qu": 150.0,
                }
            },
        ),
        # Cryogenic 4 K sent to room-temperature Friis
        _make_contract(
            device={"passive": False, "reciprocal": False, "num_ports": 2},
            bounds={
                "friis_noise": {
                    "ambient_temp_k": 4.0,
                    "pre_loss_db": 0.2,
                    "stage1_nf_min_db": 0.1,
                    "target_system_nf_db": 0.05,
                }
            },
        ),
        # Noisy .s1p that fails rational fit threshold sent to Nevanlinna-Pick
        _make_contract(
            device={"passive": True, "reciprocal": True, "num_ports": 1},
            bounds={
                "nevanlinna_pick": {
                    "matching_network_lossless": True,
                    "load_sparam": noisy_s1p.name,
                    "f_low": "2 GHz",
                    "f_high": "3 GHz",
                    "target_s11_db": "-20 dB",
                }
            },
        ),
    ]

    for contract in abstention_cases:
        res = reg.evaluate_all(contract, tmp_path)[0]
        assert res.status == CheckStatus.OUT_OF_SCOPE, f"Expected OUT_OF_SCOPE, got: {res}"
