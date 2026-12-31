"""Wave 1 black-box census across all 41 RF-Bounds rules and sibling fixes (#315)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from rfauto_contract.bounds.packs.antenna import (
    compute_max_aperture_gain_dbi,
    compute_max_grating_free_spacing_m,
)
from rfauto_contract.bounds.registry import _ALLOWED_BOUND_KEYS, create_default_bound_registry
from rfauto_contract.bounds.stability_circles import compute_ndf_loop_stability
from rfauto_contract.checks.cam_signoff import (
    CamSignoffManifest,
    evaluate_cam_signoff,
)
from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import (
    CheckResult,
    ContractReport,
    ContractSpec,
    NetworkData,
)
from rfauto_contract.engine.runner import ContractRunner
from rfauto_contract.integrations.cli import app
from rfauto_contract.services.diagnosis import diagnose_network
from rfauto_contract.services.presets import BOUND_PRESETS
from rfauto_contract.services.root_cause import summarize_root_causes
from rfauto_contract.services.spurious_plan import SpuriousPlanSpec, evaluate_spurious_plan

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DATASET_DIR = _REPO_ROOT / "datasets" / "real_world"
_RUNNER = CliRunner()


def _ipc_line(code: str, net_name: str, refdes: str, pin: str, x_mil: int, y_mil: int) -> str:
    return (
        f"{code:<3}{net_name:<14}{'':<3}{refdes:<6}-{pin:<4}"
        f"A01X{x_mil:+07d}Y{y_mil:+07d}X0000Y0000R000 S3      "
    )


def _make_spec(
    device_kw: dict[str, object], bounds_kw: dict[str, dict[str, object]]
) -> ContractSpec:
    return ContractSpec.model_validate(
        {
            "schema_version": "0.1",
            "name": "census",
            "device": device_kw,
            "bounds": bounds_kw,
        }
    )


def test_all_41_builtin_rules_have_allowed_keys_and_pass_presets() -> None:
    registry = create_default_bound_registry(load_entry_points=False)
    rule_ids = registry.list_rule_ids()
    assert len(rule_ids) == 41
    assert set(rule_ids) == set(_ALLOWED_BOUND_KEYS.keys())
    assert len(BOUND_PRESETS) == 41

    for short_key, (dev_kw, cfg) in BOUND_PRESETS.items():
        full_id = f"bounds.{short_key}"
        assert full_id in _ALLOWED_BOUND_KEYS
        spec = _make_spec(dev_kw, {short_key: dict(cfg)})
        results = registry.evaluate_all(spec, _DATASET_DIR)
        assert len(results) == 1, short_key
        res = results[0]
        assert res.rule_id == full_id, short_key
        if short_key == "lossless_reciprocal_3port":
            assert res.status == CheckStatus.FAIL
            assert res.tier == VerdictTier.HARD_VIOLATION
        elif short_key == "stability_circles":
            # Real BFU520 transistor preset is physically conditionally stable.
            assert res.status == CheckStatus.FAIL
        else:
            assert res.status == CheckStatus.PASS, f"{short_key}: {res.status} - {res.message}"


def test_unknown_bound_config_key_returns_error_and_rc3() -> None:
    registry = create_default_bound_registry(load_entry_points=False)
    dev_kw, cfg = BOUND_PRESETS["friis_noise"]
    bad_cfg = dict(cfg)
    bad_cfg["bogus_typo_key"] = 123
    spec = _make_spec(dev_kw, {"friis_noise": bad_cfg})
    results = registry.evaluate_all(spec, _REPO_ROOT)
    assert len(results) == 1
    assert results[0].status == CheckStatus.ERROR
    assert "bogus_typo_key" in results[0].details.get("unknown_keys", [])

    report = ContractRunner(bound_registry=registry).run_in_memory(spec, base_dir=_REPO_ROOT)
    assert report.overall_status == CheckStatus.ERROR
    assert report.exit_code == 3


def test_bounds_cli_unknown_key_exits_3_with_json(tmp_path: Path) -> None:
    yaml_path = tmp_path / "bad_key.yaml"
    yaml_path.write_text(
        """schema_version: "0.1"
name: "bad key"
device:
  passive: false
  reciprocal: false
  num_ports: 2
bounds:
  link_budget_shannon:
    freq: "2.4 GHz"
    distance: "1 km"
    bandwidth: "20 MHz"
    tx_power_dbm: 20.0
    nf_db: 5.0
""",
        encoding="utf-8",
    )
    proc = _RUNNER.invoke(app, ["bounds", str(yaml_path), "--json"])
    assert proc.exit_code == 3
    doc = json.loads(proc.stdout)
    assert doc["exit_code"] == 3
    assert doc["overall_status"] == "ERROR"


def test_diagnose_passive_fail_exits_1_corrupt_exits_2_active_amp_warns_0() -> None:
    freqs = np.linspace(1e9, 3e9, 11)

    # 1) Passive reciprocity break (sigma_max <= 1, not an amplifier) -> FAIL, exit_code=1
    s_bad_passive = np.zeros((len(freqs), 2, 2), dtype=np.complex128)
    s_bad_passive[:, 1, 0] = 0.8
    s_bad_passive[:, 0, 1] = 0.5
    net_bad = NetworkData(
        freq_hz=freqs,
        s=s_bad_passive,
        z0=np.array([50.0, 50.0], dtype=np.complex128),
    )
    rep_bad = diagnose_network(net_bad, origin="em_simulation", name="bad_passive")
    assert rep_bad.overall_status == CheckStatus.FAIL
    assert rep_bad.exit_code == 1

    # 2) Corrupt NaN integrity -> FAIL, exit_code=2
    s_nan = s_bad_passive.copy()
    s_nan[3, 0, 0] = complex(float("nan"), 0.0)
    net_nan = NetworkData(
        freq_hz=freqs,
        s=s_nan,
        z0=np.array([50.0, 50.0], dtype=np.complex128),
    )
    rep_nan = diagnose_network(net_nan, origin="em_simulation", name="nan_net")
    assert rep_nan.overall_status == CheckStatus.FAIL
    assert rep_nan.exit_code == 2

    # 3) Active amplifier (non-reciprocal forward gain) -> WARN, exit_code=0
    s_amp = np.zeros((len(freqs), 2, 2), dtype=np.complex128)
    s_amp[:, 1, 0] = 5.0
    s_amp[:, 0, 1] = 0.01
    net_amp = NetworkData(
        freq_hz=freqs,
        s=s_amp,
        z0=np.array([50.0, 50.0], dtype=np.complex128),
    )
    rep_amp = diagnose_network(net_amp, origin="em_simulation", name="active_amp")
    assert rep_amp.overall_status == CheckStatus.WARN
    assert rep_amp.exit_code == 0


def test_cam_signoff_lvs_catches_extra_pin_extra_net_and_duplicate_pin(tmp_path: Path) -> None:
    d356 = tmp_path / "board.d356"
    d356.write_text(
        "\n".join(
            [
                "P  UNITS CUST 0",
                _ipc_line("317", "RF_IN", "J1", "1", 10000, 10000),
                _ipc_line("317", "RF_IN", "U1", "1", 20000, 10000),
                _ipc_line("317", "RF_IN", "U1", "1", 20000, 10000),
                _ipc_line("317", "RF_IN", "C9", "1", 30000, 10000),
                _ipc_line("317", "STRAY_NET", "R9", "1", 40000, 10000),
                "999",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    manifest = CamSignoffManifest.model_validate(
        {
            "design_name": "lvs_extra_check",
            "lvs": {"expected_nets": {"RF_IN": ["J1.1", "U1.1"]}},
        }
    )
    report = evaluate_cam_signoff(manifest, ipc356_path=d356)
    assert report["overall_status"] == "HARD_VIOLATION"
    assert report["exit_code"] == 2
    lvs_res = next(r for r in report["results"] if "ipc356" in r["rule_id"])
    assert lvs_res["details"]["extra_pins"] == [{"expected_net": "RF_IN", "extra_pins": ["C9.1"]}]
    assert lvs_res["details"]["extra_nets"] == ["STRAY_NET"]
    assert any("Duplicate endpoint" in c for c in lvs_res["details"]["conflicts"])


def test_p0_domain_guards_mimo_noise_antenna_power_stability() -> None:
    registry = create_default_bound_registry(load_entry_points=False)

    # MIMO radiation_efficiency outside [0, 1] -> HARD_VIOLATION FAIL
    spec_mimo = _make_spec(
        {"passive": True, "reciprocal": True, "num_ports": 2, "topology_class": "antenna"},
        {"mimo_tarc_ecc": {"check_s_param_ecc": True, "radiation_efficiency": 1.25}},
    )
    r_mimo = registry.evaluate_all(spec_mimo, _REPO_ROOT)[0]
    assert r_mimo.status == CheckStatus.FAIL
    assert r_mimo.tier == VerdictTier.HARD_VIOLATION

    # Noise circles invalid |gamma_opt| >= 1, rn <= 0, z0 <= 0
    spec_nc = _make_spec(
        {"passive": False, "reciprocal": False, "num_ports": 2, "topology_class": "lna"},
        {
            "noise_circles_match": {
                "nfmin_db": 0.5,
                "gamma_opt": "1.1+0j",
                "rn_ohm": -5.0,
                "target_nf_db": 1.5,
            }
        },
    )
    r_nc = registry.evaluate_all(spec_nc, _REPO_ROOT)[0]
    assert r_nc.status == CheckStatus.FAIL
    assert r_nc.tier == VerdictTier.HARD_VIOLATION

    spec_nc_z0 = _make_spec(
        {"passive": False, "reciprocal": False, "num_ports": 2, "topology_class": "lna"},
        {
            "noise_circles_match": {
                "nfmin_db": 0.5,
                "gamma_opt": "0.2+0j",
                "rn_ohm": 10.0,
                "z0": -50.0,
                "target_nf_db": 1.5,
            }
        },
    )
    r_nc_z0 = registry.evaluate_all(spec_nc_z0, _REPO_ROOT)[0]
    assert r_nc_z0.status == CheckStatus.ERROR

    # Antenna direct helper guards + rule ERROR
    with pytest.raises(ValueError):
        compute_max_aperture_gain_dbi(0.1, 10e9, efficiency=1.5)
    with pytest.raises(ValueError):
        compute_max_aperture_gain_dbi(0.1, 10e9, scan_angle_deg=95.0)
    with pytest.raises(ValueError):
        compute_max_grating_free_spacing_m(10e9, 45.0, lattice="hexagonal")
    spec_ant = _make_spec(
        {"passive": True, "reciprocal": True, "num_ports": 1, "topology_class": "antenna"},
        {
            "aperture_array": {
                "f_max": "30 GHz",
                "element_spacing": "-5 mm",
                "max_scan_deg": 45.0,
            }
        },
    )
    assert registry.evaluate_all(spec_ant, _REPO_ROOT)[0].status == CheckStatus.ERROR

    # Multiport power feasibility out-of-range port -> ERROR
    spec_pf = _make_spec(
        {"passive": True, "reciprocal": True, "num_ports": 3},
        {
            "multiport_power_feasibility": {
                "lower_bounds": [{"port_out": 5, "port_in": 1, "limit_db": -3.0}]
            }
        },
    )
    assert registry.evaluate_all(spec_pf, _REPO_ROOT)[0].status == CheckStatus.ERROR

    # NDF loop stability: requesting min_gain_margin_db when GM is None -> OUT_OF_SCOPE
    ndf_res = compute_ndf_loop_stability(
        [1e9, 2e9, 3e9, 4e9],
        ndf=[1.5 + 0.1j, 1.6 + 0.2j, 1.7 + 0.1j, 1.8 + 0.0j],
        min_gain_margin_db=6.0,
    )
    assert ndf_res["status"] == "OUT_OF_SCOPE"
    assert ndf_res["exit_code"] == 0


def test_p1_negative_and_truncation_guards() -> None:
    registry = create_default_bound_registry(load_entry_points=False)

    # Filter order rejects float truncation and negative ripple
    spec_flt = _make_spec(
        {"passive": True, "reciprocal": True, "num_ports": 2, "topology_class": "filter"},
        {
            "harmonic_filter_order": {
                "prototype": "chebyshev",
                "ws_ratio": 1.5,
                "passband_ripple_db": 0.1,
                "stopband_atten_db": 40.0,
                "declared_order": 5.9,
            }
        },
    )
    assert registry.evaluate_all(spec_flt, _REPO_ROOT)[0].status == CheckStatus.ERROR

    # Skin effect rejects er_eff < 1 (abstains with explicit domain violation message)
    skin_dev, skin_cfg = BOUND_PRESETS["skin_effect_loss"]
    bad_skin_cfg = dict(skin_cfg)
    bad_skin_cfg["er_eff"] = 0.5
    spec_skin = _make_spec(skin_dev, {"skin_effect_loss": bad_skin_cfg})
    r_skin = registry.evaluate_all(spec_skin, _REPO_ROOT)[0]
    assert r_skin.status in (CheckStatus.ERROR, CheckStatus.OUT_OF_SCOPE)
    assert "er_eff >= 1.0" in r_skin.message

    # Friis rejects negative target NF as HARD_VIOLATION FAIL
    spec_friis = _make_spec(
        {"passive": False, "reciprocal": False, "num_ports": 2},
        {"friis_noise": {"stages": [{"gain_db": 10.0, "nf_db": 1.0}], "target_system_nf_db": -1.0}},
    )
    r_friis = registry.evaluate_all(spec_friis, _REPO_ROOT)[0]
    assert r_friis.status == CheckStatus.FAIL
    assert r_friis.tier == VerdictTier.HARD_VIOLATION

    # PA thermal rejects below absolute zero
    spec_pa = _make_spec(
        {"passive": False, "reciprocal": False, "num_ports": 2, "topology_class": "pa"},
        {
            "pa_thermal_junction": {
                "p_out_w": 10.0,
                "pae": 0.5,
                "r_th_c_per_w": 4.0,
                "t_ambient_c": -300.0,
                "t_j_max_c": 150.0,
            }
        },
    )
    assert registry.evaluate_all(spec_pa, _REPO_ROOT)[0].status == CheckStatus.ERROR

    # ADC ENOB rejects negative target_enob
    adc_dev, adc_cfg = BOUND_PRESETS["thermal_noise_adc_enob"]
    bad_adc_cfg = dict(adc_cfg)
    bad_adc_cfg["target_enob"] = -2.0
    spec_adc = _make_spec(adc_dev, {"thermal_noise_adc_enob": bad_adc_cfg})
    r_adc = registry.evaluate_all(spec_adc, _REPO_ROOT)[0]
    assert r_adc.status in (CheckStatus.ERROR, CheckStatus.OUT_OF_SCOPE)
    assert "target_enob" in r_adc.message

    # Link budget rejects negative misc_loss_db
    lb_dev, lb_cfg = BOUND_PRESETS["link_budget_shannon"]
    bad_lb_cfg = dict(lb_cfg)
    bad_lb_cfg["misc_loss_db"] = -3.0
    spec_lb = _make_spec(lb_dev, {"link_budget_shannon": bad_lb_cfg})
    r_lb = registry.evaluate_all(spec_lb, _REPO_ROOT)[0]
    assert r_lb.status in (CheckStatus.ERROR, CheckStatus.OUT_OF_SCOPE)
    assert "misc_loss_db >= 0" in r_lb.message

    # Spurious plan empty hits returns None (no fake -120 dBc)
    sp_res = evaluate_spurious_plan(
        SpuriousPlanSpec(
            f_rf_min_hz=10.0e9,
            f_rf_max_hz=10.01e9,
            f_if_min_hz=1.0e9,
            f_if_max_hz=1.01e9,
            max_m=1,
            max_n=1,
            injection="high_side",
        )
    )
    plan_hi = sp_res["plans"]["high_side"]
    assert plan_hi["in_band_hit_count"] == 0
    assert plan_hi["worst_spur_dbc"] is None


def test_root_cause_emits_standalone_tdr_bosma_and_fixture() -> None:
    report = ContractReport(
        contract_name="rc_test",
        overall_status=CheckStatus.FAIL,
        exit_code=1,
        results=[
            CheckResult(
                rule_id="checks.tdr",
                category="forensics",
                tier=VerdictTier.CONDITIONAL_BOUND,
                status=CheckStatus.WARN,
                message="Precursor spike at t=0.1 ns",
            ),
            CheckResult(
                rule_id="checks.forensics.bosma_noise",
                category="forensics",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.FAIL,
                message="Bosma mismatch",
            ),
            CheckResult(
                rule_id="checks.fixture.2x_thru",
                category="fixture",
                tier=VerdictTier.CONDITIONAL_BOUND,
                status=CheckStatus.FAIL,
                message="Fixture asymmetry",
            ),
        ],
    )
    codes = {c["code"] for c in summarize_root_causes(report)}
    assert "TDR_PRECURSOR_OR_DISCONTINUITY" in codes
    assert "BOSMA_NOISE_EQUILIBRIUM_MISMATCH" in codes
    assert "FIXTURE_DEEMBED_ANOMALY" in codes


def test_analysis_cli_json_envelope_fields() -> None:
    proc = _RUNNER.invoke(app, ["feasibility", "--f-ghz", "3.5", "--bw-frac", "0.1"])
    assert proc.exit_code == 0
    doc = json.loads(proc.stdout)
    assert doc["exit_code"] == 0
    assert doc["classification"] == "PASS"
    assert "reason_code" in doc

    sp_proc = _RUNNER.invoke(
        app,
        [
            "spurious",
            "--f-rf-min-ghz",
            "10.0",
            "--f-rf-max-ghz",
            "10.1",
            "--f-if-min-ghz",
            "1.0",
            "--f-if-max-ghz",
            "1.1",
            "--json",
        ],
    )
    sp_doc = json.loads(sp_proc.stdout)
    assert sp_doc["exit_code"] == sp_proc.exit_code
    assert sp_doc["classification"] in ("PASS", "WARN", "FAIL", "OUT_OF_SCOPE", "HARD_VIOLATION")
    assert "reason_code" in sp_doc


def test_round2_foreign_cwd_presets_and_strict_int_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1) All 41 BOUND_PRESETS must resolve bundled samples from any arbitrary CWD / base_dir.
    monkeypatch.chdir(tmp_path)
    registry = create_default_bound_registry(load_entry_points=False)
    for short_key, (dev_kw, cfg) in BOUND_PRESETS.items():
        spec = _make_spec(dev_kw, {short_key: dict(cfg)})
        res = registry.evaluate_all(spec, tmp_path)[0]
        if short_key == "lossless_reciprocal_3port":
            assert res.status == CheckStatus.FAIL
            assert res.tier == VerdictTier.HARD_VIOLATION
        elif short_key == "stability_circles":
            assert res.status == CheckStatus.FAIL
        else:
            assert res.status == CheckStatus.PASS, f"{short_key} @ foreign CWD: {res.message}"

    # 2) cohn_filter_loss.order rejects float truncation (3.9) and bool (True).
    cohn_dev, cohn_cfg = BOUND_PRESETS["cohn_filter_loss"]
    for bad_order in (3.9, True):
        bad_cfg = dict(cohn_cfg)
        bad_cfg["order"] = bad_order
        res_cohn = registry.evaluate_all(
            _make_spec(cohn_dev, {"cohn_filter_loss": bad_cfg}), tmp_path
        )[0]
        assert res_cohn.status in (CheckStatus.ERROR, CheckStatus.OUT_OF_SCOPE)
        assert "order=" in res_cohn.message

    # 3) thermal_noise_adc_enob.n_bits rejects fractional (12.7) and bool (True).
    adc_dev, adc_cfg = BOUND_PRESETS["thermal_noise_adc_enob"]
    for bad_bits in (12.7, True):
        bad_cfg = dict(adc_cfg)
        bad_cfg["n_bits"] = bad_bits
        res_adc = registry.evaluate_all(
            _make_spec(adc_dev, {"thermal_noise_adc_enob": bad_cfg}), tmp_path
        )[0]
        assert res_adc.status in (CheckStatus.ERROR, CheckStatus.OUT_OF_SCOPE)
        assert "n_bits=" in res_adc.message
