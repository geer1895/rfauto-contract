"""Targeted edge-case & guard tests pushing total unbiased coverage >= 90%."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from rfauto_contract import Contract
from rfauto_contract.bounds import (
    compute_bode_fano_min_gamma,
    compute_pa_drain_efficiency_ceiling,
    create_default_bound_registry,
    pick_matrix,
    solve_pick_min_rho,
)
from rfauto_contract.checks import check_tdr_profile, evaluate_spec_rule
from rfauto_contract.core.enums import CheckStatus, ComparisonOp, VerdictTier
from rfauto_contract.core.models import (
    CheckResult,
    ContractReport,
    ContractSpec,
    NetworkData,
    SpecRuleConfig,
)
from rfauto_contract.io import write_touchstone
from rfauto_contract.reporters import SarifReporter


def test_b1_3port_edge_and_spec_inference(tmp_path: Path) -> None:
    reg = create_default_bound_registry()
    for dev, cfg in [
        ({"passive": True, "reciprocal": True, "num_ports": 2}, {"lossless_ideal": True}),
        ({"passive": False, "reciprocal": True, "num_ports": 3}, {"lossless_ideal": True}),
        ({"passive": True, "reciprocal": False, "num_ports": 3}, {"lossless_ideal": True}),
        ({"passive": True, "reciprocal": True, "num_ports": 3}, {}),
        ({"passive": True, "reciprocal": True, "num_ports": 3}, {"lossless_ideal": True}),
    ]:
        spec = ContractSpec.model_validate(
            {
                "schema_version": "0.1",
                "name": "b1",
                "device": dev,
                "bounds": {"lossless_3port": cfg},
            }
        )
        assert reg.evaluate_all(spec, tmp_path)[0].status == CheckStatus.OUT_OF_SCOPE

    spec_ok = ContractSpec.model_validate(
        {
            "schema_version": "0.1",
            "name": "b1 ok",
            "device": {"passive": True, "reciprocal": True, "num_ports": 3},
            "bounds": {"lossless_3port": {"min_eigenmode_sigma": 0.7}},
            "specs": [
                {
                    "id": "r1",
                    "metric": "s_db",
                    "port_out": 1,
                    "port_in": 1,
                    "band": ["2 GHz", "3 GHz"],
                    "op": "<=",
                    "limit": "-10 dB",
                },
                {
                    "id": "r2",
                    "metric": "s_db",
                    "port_out": 2,
                    "port_in": 2,
                    "band": ["2 GHz", "3 GHz"],
                    "op": "<=",
                    "limit": "-10 dB",
                },
                {
                    "id": "r3",
                    "metric": "s_db",
                    "port_out": 3,
                    "port_in": 3,
                    "band": ["2 GHz", "3 GHz"],
                    "op": "<=",
                    "limit": "-10 dB",
                },
            ],
        }
    )
    assert reg.evaluate_all(spec_ok, tmp_path)[0].status == CheckStatus.PASS


def test_b2_bode_fano_all_guard_and_error_branches(tmp_path: Path) -> None:
    reg = create_default_bound_registry()
    with pytest.raises(ValueError):
        compute_bode_fano_min_gamma("bad", r_ohm=50.0, f_low_hz=1e9, f_high_hz=2e9)
    with pytest.raises(ValueError):
        compute_bode_fano_min_gamma(
            "parallel_rc", r_ohm=-1.0, f_low_hz=1e9, f_high_hz=2e9, c_f=1e-12
        )
    with pytest.raises(ValueError):
        compute_bode_fano_min_gamma(
            "parallel_rc", r_ohm=50.0, f_low_hz=2e9, f_high_hz=1e9, c_f=1e-12
        )
    with pytest.raises(ValueError):
        compute_bode_fano_min_gamma(
            "parallel_rc", r_ohm=50.0, f_low_hz=1e9, f_high_hz=2e9, c_f=None
        )
    with pytest.raises(ValueError):
        compute_bode_fano_min_gamma(
            "series_rl", r_ohm=50.0, f_low_hz=1e9, f_high_hz=2e9, l_h=None
        )
    with pytest.raises(ValueError):
        compute_bode_fano_min_gamma(
            "series_rc", r_ohm=50.0, f_low_hz=1e9, f_high_hz=2e9, c_f=None
        )
    with pytest.raises(ValueError):
        compute_bode_fano_min_gamma(
            "parallel_rl", r_ohm=50.0, f_low_hz=1e9, f_high_hz=2e9, l_h=None
        )

    bad_cfgs = [
        (
            {"passive": False, "reciprocal": True, "num_ports": 2},
            {"matching_network_lossless": True},
        ),
        ({"passive": True, "reciprocal": True, "num_ports": 2}, {}),
        (
            {"passive": True, "reciprocal": True, "num_ports": 2},
            {"matching_network_lossless": True, "load_type": "unknown"},
        ),
        (
            {"passive": True, "reciprocal": True, "num_ports": 2},
            {"matching_network_lossless": True, "load_type": "parallel_rc"},
        ),
        (
            {"passive": True, "reciprocal": True, "num_ports": 2},
            {"matching_network_lossless": True, "load_type": "parallel_rc", "r_ohm": -5},
        ),
        (
            {"passive": True, "reciprocal": True, "num_ports": 2},
            {"matching_network_lossless": True, "load_type": "parallel_rc", "r_ohm": 50},
        ),
        (
            {"passive": True, "reciprocal": True, "num_ports": 2},
            {"matching_network_lossless": True, "load_type": "series_rl", "r_ohm": 50},
        ),
        (
            {"passive": True, "reciprocal": True, "num_ports": 2},
            {
                "matching_network_lossless": True,
                "load_type": "parallel_rc",
                "r_ohm": 50,
                "c": "1 pF",
                "f_low": "3 GHz",
                "f_high": "2 GHz",
            },
        ),
    ]
    for dev, cfg in bad_cfgs:
        s = ContractSpec.model_validate(
            {"schema_version": "0.1", "name": "bf", "device": dev, "bounds": {"bode_fano": cfg}}
        )
        assert reg.evaluate_all(s, tmp_path)[0].status == CheckStatus.OUT_OF_SCOPE

    for lt, key, val in [("series_rc", "c", "1 pF"), ("parallel_rl", "l", "2 nH")]:
        s = ContractSpec.model_validate(
            {
                "schema_version": "0.1",
                "name": lt,
                "device": {"passive": True, "reciprocal": True, "num_ports": 2},
                "bounds": {
                    "bode_fano": {
                        "matching_network_lossless": True,
                        "load_type": lt,
                        "r_ohm": 50,
                        key: val,
                        "f_low": "2 GHz",
                        "f_high": "3 GHz",
                    }
                },
                "specs": [
                    {
                        "id": "rl",
                        "metric": "s_db",
                        "port_out": 1,
                        "port_in": 1,
                        "band": ["2 GHz", "3 GHz"],
                        "op": "<=",
                        "limit": "-3 dB",
                    }
                ],
            }
        )
        assert reg.evaluate_all(s, tmp_path)[0].status in (CheckStatus.PASS, CheckStatus.FAIL)


def test_b11_mimo_and_b12_pa_all_branches(tmp_path: Path) -> None:
    reg = create_default_bound_registry()
    for dev, cfg in [
        ({"passive": False, "reciprocal": False, "num_ports": 2}, {"check_s_param_ecc": True}),
        ({"passive": True, "reciprocal": True, "num_ports": 1}, {"check_s_param_ecc": True}),
        ({"passive": True, "reciprocal": True, "num_ports": 2}, {}),
        ({"passive": True, "reciprocal": True, "num_ports": 2}, {"check_s_param_ecc": True}),
        ({"passive": True, "reciprocal": True, "num_ports": 2}, {"sparam": "missing.s2p"}),
    ]:
        s = ContractSpec.model_validate(
            {"schema_version": "0.1", "name": "mimo", "device": dev, "bounds": {"mimo_tarc": cfg}}
        )
        assert reg.evaluate_all(s, tmp_path)[0].status == CheckStatus.OUT_OF_SCOPE

    freqs = np.linspace(2e9, 3e9, 11)
    s_mat = np.zeros((11, 2, 2), dtype=np.complex128)
    s_mat[:, 1, 0] = s_mat[:, 0, 1] = 0.2
    p2 = write_touchstone(
        NetworkData(freq_hz=freqs, s=s_mat, z0=np.array([50.0, 50.0], dtype=np.complex128)),
        tmp_path / "mimo.s2p",
    )
    assert (
        reg.evaluate_all(
            ContractSpec.model_validate(
                {
                    "schema_version": "0.1",
                    "name": "mimo_ok",
                    "device": {"passive": True, "reciprocal": True, "num_ports": 2},
                    "bounds": {
                        "mimo_tarc": {"check_s_param_ecc": True, "radiation_efficiency": 0.95}
                    },
                }
            ),
            tmp_path,
        )[0].status
        == CheckStatus.PASS
    )
    assert (
        reg.evaluate_all(
            ContractSpec.model_validate(
                {
                    "schema_version": "0.1",
                    "name": "tarc_ok",
                    "device": {"passive": True, "reciprocal": True, "num_ports": 2},
                    "bounds": {"mimo_tarc": {"sparam": p2.name}},
                }
            ),
            tmp_path,
        )[0].status
        == CheckStatus.PASS
    )

    assert math.isclose(compute_pa_drain_efficiency_ceiling("class_e"), 1.0)
    assert 0.5 < compute_pa_drain_efficiency_ceiling("ab", conduction_angle_rad=2.0) < 0.8
    assert compute_pa_drain_efficiency_ceiling("c", conduction_angle_rad=1e-4) == 1.0
    with pytest.raises(ValueError):
        compute_pa_drain_efficiency_ceiling("unknown_mode")
    with pytest.raises(ValueError):
        compute_pa_drain_efficiency_ceiling("ab", conduction_angle_rad=5.0)

    for cfg, expected in [
        ({}, CheckStatus.OUT_OF_SCOPE),
        ({"pa_mode": "class_b"}, CheckStatus.OUT_OF_SCOPE),
        ({"pa_mode": "bogus", "target_drain_efficiency": "50%"}, CheckStatus.OUT_OF_SCOPE),
        ({"pa_mode": "class_b", "target_pae": "60%"}, CheckStatus.OUT_OF_SCOPE),
        (
            {"pa_mode": "class_b", "target_pae": "60%", "large_signal_gain_db": "10 dB"},
            CheckStatus.PASS,
        ),
        ({"pa_mode": "class_b", "target_drain_efficiency": "70%"}, CheckStatus.PASS),
    ]:
        s = ContractSpec.model_validate(
            {
                "schema_version": "0.1",
                "name": "pa",
                "device": {"passive": False, "reciprocal": False, "num_ports": 2},
                "bounds": {"pa_eff": cfg},
            }
        )
        assert reg.evaluate_all(s, tmp_path)[0].status == expected


def test_b3_pick_dsl_tdr_sarif_and_mask_edge_cases(tmp_path: Path) -> None:
    p = pick_matrix(np.array([1.0 + 1j, 2.0 - 1j]), np.array([0.2, 0.1]), rho=0.5)
    assert p.shape == (2, 2)
    rho_min = solve_pick_min_rho(np.array([1.0 + 0j, 2.0 + 0j]), np.array([0.3, 0.25]))
    assert 0.2 < rho_min < 1.0

    short_net = NetworkData(
        freq_hz=np.linspace(1e9, 2e9, 4),
        s=np.zeros((4, 1, 1), dtype=np.complex128),
        z0=np.array([50.0], dtype=np.complex128),
    )
    assert check_tdr_profile(short_net).status == CheckStatus.OUT_OF_SCOPE

    rep = ContractReport(
        contract_name="Sarif Edge",
        overall_status=CheckStatus.FAIL,
        exit_code=1,
        results=[
            CheckResult(
                rule_id="r1",
                category="spec",
                tier=VerdictTier.SPEC_ASSERTION,
                status=CheckStatus.FAIL,
                message="bad",
                remediation_hint="fix it",
            ),
            CheckResult(
                rule_id="r2",
                category="spec",
                tier=VerdictTier.SPEC_ASSERTION,
                status=CheckStatus.PASS,
                message="ok",
            ),
        ],
    )
    sarif_txt = SarifReporter().render(rep)
    assert '"fix it"' in sarif_txt
    assert '"2.1.0"' in sarif_txt
    from rfauto_contract import __version__

    assert f'"{__version__}"' in sarif_txt

    freqs = np.linspace(3.0e9, 4.0e9, 21)
    s2 = np.zeros((21, 2, 2), dtype=np.complex128)
    s2[:, 1, 0] = s2[:, 0, 1] = 0.9
    net = NetworkData(freq_hz=freqs, s=s2, z0=np.array([50.0, 50.0], dtype=np.complex128))
    p_s2p = write_touchstone(net, tmp_path / "line.s2p")
    dsl = (
        Contract("Full DSL")
        .passive(2)
        .bound("cohn_loss", enabled=False)
        .expect_s_db("il", 2, 1, ("3.2 GHz", "3.8 GHz"), ">=", "-2 dB")
        .expect_vswr("vswr1", 1, ("3.2 GHz", "3.8 GHz"), 2.0)
        .with_corners(min_yield=1.0)
        .with_arbitration(max_mag_diff_db=2.0)
        .artifacts(nominal=p_s2p.name)
    )
    assert dsl.verify(p_s2p, corners=[net], secondary=net).exit_code == 0

    r_bad = evaluate_spec_rule(
        net,
        SpecRuleConfig(
            id="bad_m",
            metric="nonexistent_metric",
            band=("3.2 GHz", "3.8 GHz"),
            op=ComparisonOp.LE,
            limit="1.0",
        ),
    )
    assert r_bad.status == CheckStatus.ERROR


def test_all_three_runnable_examples_exit_zero() -> None:
    root = Path(__file__).resolve().parents[2] / "examples"
    from rfauto_contract.engine import ContractRunner

    for name in ("passive_filter_3p5ghz", "active_lna_small_signal", "real_world_bfu520_lna"):
        rep = ContractRunner().run_file(root / name / "rf-contract.yaml")
        fails = [r.rule_id for r in rep.results if r.status == CheckStatus.FAIL]
        assert rep.exit_code == 0, f"Example {name} failed: {fails}"
