"""Wave A (A-C1 & A-C2): deep-notch arbitration telemetry and metamorphic/adversarial fuzz."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from rfauto_contract.bounds.mimo_tarc_ecc import compute_phased_array_active_scan
from rfauto_contract.bounds.registry import create_default_bound_registry
from rfauto_contract.bounds.stability_circles import compute_stability_analysis
from rfauto_contract.checks.arbitration import arbitrate_solvers
from rfauto_contract.checks.filter_forensics import audit_filter_network
from rfauto_contract.checks.fixture_forensics import (
    check_deembed_quality,
    check_fixture_1x_reflect,
    check_fixture_2x_thru,
)
from rfauto_contract.checks.metrics import create_default_metric_registry
from rfauto_contract.checks.pdn_signoff import PdnSignoffSpec, evaluate_pdn_signoff
from rfauto_contract.checks.si_pi_channel import SiPiChannelSpec, evaluate_si_pi_channel
from rfauto_contract.checks.time_domain import check_tdr_profile
from rfauto_contract.core.enums import CheckStatus, ComparisonOp
from rfauto_contract.core.models import ContractSpec, NetworkData, SpecRuleConfig
from rfauto_contract.core.ports import permute_network
from rfauto_contract.core.renorm import renormalize_network
from rfauto_contract.integrations import mcp_server
from rfauto_contract.integrations.cli import app
from rfauto_contract.io.touchstone import write_touchstone_file
from rfauto_contract.services.diagnosis import diagnose_network
from rfauto_contract.services.presets import BOUND_PRESETS

_RUNNER = CliRunner()


def _make_deep_notch_pair(*, above_floor_bump: bool = False) -> tuple[NetworkData, NetworkData]:
    """2P line with deep S11 notch (~-34 vs -42 dB, well below -25 dB) and tight S21."""
    freqs = np.linspace(1e9, 5e9, 41)
    ph = np.exp(-1j * 2.0 * math.pi * freqs * 50e-12)
    s1 = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s1[:, 0, 0] = 0.02  # -34.0 dB
    s1[:, 1, 1] = 0.08  # -21.9 dB (above -25 dB floor)
    s1[:, 1, 0] = s1[:, 0, 1] = 0.85 * ph

    s2 = s1.copy()
    s2[:, 0, 0] = 0.008  # -41.9 dB -> 8.0 dB diff inside deep notch; tiny rel err vs ||S||
    if above_floor_bump:
        s2[:, 1, 0] = s2[:, 0, 1] = 0.70 * ph  # -1.69 dB diff above -25 dB floor
    z0 = np.array([50.0, 50.0], dtype=np.complex128)
    return NetworkData(freq_hz=freqs, s=s1, z0=z0), NetworkData(freq_hz=freqs, s=s2, z0=z0)


def test_a_c1_arbitration_deep_notch_diagnostics_and_opt_in_floor(tmp_path: Path) -> None:
    net1, net2 = _make_deep_notch_pair(above_floor_bump=False)

    # Default verdict MUST remain 100% strict (FAIL) while reporting deep-notch diagnostics.
    res_strict = arbitrate_solvers(net1, net2)
    assert res_strict.status == CheckStatus.FAIL
    det = res_strict.details
    assert det["mag_floor_db"] == -25.0
    assert det["mag_floor_db_applied"] is False
    assert det["deep_notch_only_db_divergence"] is True
    assert det["deep_notch_pairs"] == ["S11"]
    assert det["max_mag_diff_db_above_floor"] is not None
    assert det["max_mag_diff_db_above_floor"] < 1.0

    # Explicit opt-in mag_floor_db=-25.0 ignores below-floor dB blowup while keeping rel_err strict.
    res_opt = arbitrate_solvers(net1, net2, mag_floor_db=-25.0)
    assert res_opt.status == CheckStatus.PASS
    assert res_opt.details["mag_floor_db_applied"] is True
    assert res_opt.details["deep_notch_only_db_divergence"] is True

    # Still strictly fails when max_complex_rel_err is violated even with mag_floor_db set.
    res_rel_fail = arbitrate_solvers(net1, net2, mag_floor_db=-25.0, max_complex_rel_err=0.001)
    assert res_rel_fail.status == CheckStatus.FAIL

    # Above-floor dB exceedance is NEVER flagged as deep_notch_only_db_divergence.
    net1b, net2b = _make_deep_notch_pair(above_floor_bump=True)
    res_above = arbitrate_solvers(net1b, net2b, mag_floor_db=-25.0)
    assert res_above.status == CheckStatus.FAIL
    assert res_above.details["deep_notch_only_db_divergence"] is False

    # CLI diff --arbitrate --mag-floor-db and NaN rejection.
    p1 = write_touchstone_file(net1, tmp_path / "p1.s2p")
    p2 = write_touchstone_file(net2, tmp_path / "p2.s2p")
    c_strict = _RUNNER.invoke(app, ["diff", str(p1), str(p2), "--arbitrate", "--json"])
    assert c_strict.exit_code == 1
    d_strict = json.loads(c_strict.stdout)
    assert d_strict["details"]["deep_notch_only_db_divergence"] is True
    assert d_strict["details"]["mag_floor_db_applied"] is False

    c_floor = _RUNNER.invoke(
        app, ["diff", str(p1), str(p2), "--arbitrate", "--mag-floor-db", "-25.0", "--json"]
    )
    assert c_floor.exit_code == 0, c_floor.stdout
    assert json.loads(c_floor.stdout)["details"]["mag_floor_db_applied"] is True

    c_nan = _RUNNER.invoke(
        app, ["diff", str(p1), str(p2), "--arbitrate", "--mag-floor-db", "nan", "--json"]
    )
    assert c_nan.exit_code == 3

    # Round 2 (#368): extreme negative floor compares cleanly in dB (no overflow),
    # positive floor rejected, non-finite thresholds rejected, --mag-floor-db requires --arbitrate.
    res_ext_neg = arbitrate_solvers(net1, net2, mag_floor_db=-10000.0)
    assert res_ext_neg.status == CheckStatus.FAIL
    for bad_kw in (
        {"mag_floor_db": 50.0},
        {"mag_floor_db": 6200.0},
        {"max_mag_diff_db": float("nan")},
        {"max_mag_diff_db": float("inf")},
        {"noise_floor_db": float("nan")},
        {"noise_floor_db": float("inf")},
        {"max_complex_rel_err": float("nan")},
        {"max_port_delay_s": -1.0},
    ):
        with pytest.raises(ValueError):
            arbitrate_solvers(net1, net2, **bad_kw)  # type: ignore[arg-type]

    for bad_cli in (
        ["diff", str(p1), str(p2), "--arbitrate", "--mag-floor-db", "10000", "--json"],
        ["diff", str(p1), str(p2), "--arbitrate", "--mag-floor-db", "50", "--json"],
        ["diff", str(p1), str(p2), "--arbitrate", "--max-delta-db", "nan", "--json"],
        ["diff", str(p1), str(p2), "--arbitrate", "--max-delta-db", "inf", "--json"],
        ["diff", str(p1), str(p2), "--mag-floor-db", "-25.0", "--json"],
        ["diff", str(p1), str(p2), "--max-delta-db", "nan", "--json"],
    ):
        bad_proc = _RUNNER.invoke(app, bad_cli)
        assert bad_proc.exit_code == 3, f"{bad_cli}: rc={bad_proc.exit_code} out={bad_proc.stdout}"
        err_doc = json.loads(bad_proc.stdout)
        assert err_doc["ok"] is False and err_doc["exit_code"] == 3


def test_a_c2_all_41_bounds_adversarial_fuzz_zero_crash_zero_nonfinite() -> None:
    reg = create_default_bound_registry(load_entry_points=False)
    base_dir = Path(__file__).resolve().parents[2] / "datasets" / "real_world"
    skip_keys = {
        "load_sparam",
        "transistor_sparam",
        "prototype",
        "geometry",
        "lattice_type",
        "structure",
        "pa_mode",
        "load_type",
        "ground_plane_mode",
        "matching_stages",
    }
    poisons: list[object] = [
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        False,
        -1.0,
        "",
        "abc",
        "1e300 GHz",
    ]
    for sk, (dev, cfg) in sorted(BOUND_PRESETS.items()):
        for k, v in cfg.items():
            if isinstance(v, (list, dict)) or k in skip_keys:
                continue
            for p in poisons:
                if isinstance(v, bool) and isinstance(p, bool):
                    continue
                bad = dict(cfg)
                bad[k] = p
                spec = ContractSpec.model_validate(
                    {"schema_version": "0.1", "name": "fuzz", "device": dev, "bounds": {sk: bad}}
                )
                res = reg.evaluate_all(spec, base_dir)[0]
                if p in (float("nan"), float("inf"), float("-inf"), "", "abc"):
                    assert res.status != CheckStatus.PASS, f"{sk}.{k}={p!r} falsely PASS"
                for val in (res.measured, res.limit, res.margin, res.worst_freq_hz):
                    if val is not None:
                        assert math.isfinite(val), f"{sk}.{k}={p!r} produced non-finite {val!r}"


@pytest.mark.parametrize(
    ("rule_key", "field", "bad_val"),
    [
        ("cohn_filter_loss", "ripple_db", float("nan")),
        ("diff_skew_mode_conversion", "s21_db", float("-inf")),
        ("harmonic_filter_order", "ws_ratio", float("inf")),
        ("iip3_sfdr_cascade", "noise_floor_dbm", "abc"),
        ("multiport_power_feasibility", "tol", float("inf")),
        ("phase_noise_leeson_jitter", "q_loaded", float("inf")),
    ],
)
def test_a_c2_bound_specific_regressions(rule_key: str, field: str, bad_val: object) -> None:
    reg = create_default_bound_registry(load_entry_points=False)
    dev, cfg = BOUND_PRESETS[rule_key]
    bad = dict(cfg)
    bad[field] = bad_val
    spec = ContractSpec.model_validate(
        {"schema_version": "0.1", "name": "reg", "device": dev, "bounds": {rule_key: bad}}
    )
    res = reg.evaluate_all(spec, Path("."))[0]
    assert res.status in (CheckStatus.ERROR, CheckStatus.OUT_OF_SCOPE)


def test_a_c2_metamorphic_invariances_and_edge_networks(tmp_path: Path) -> None:
    f = np.linspace(1e9, 5e9, 21)
    s = np.zeros((21, 2, 2), dtype=np.complex128)
    s[:, 0, 0] = s[:, 1, 1] = 0.08
    s[:, 1, 0] = s[:, 0, 1] = 0.85 * np.exp(-1j * 2.0 * math.pi * f * 50e-12)
    net = NetworkData(freq_hz=f, s=s, z0=np.array([50.0, 50.0], dtype=np.complex128))

    # Z0 roundtrip 50 -> 75 -> 50 Ohm
    net_rt = renormalize_network(renormalize_network(net, z_ref=75.0), z_ref=50.0)
    assert float(np.max(np.abs(net.s - net_rt.s))) < 1e-13

    # Port permutation involution & diagnose verdict invariance
    net_perm = permute_network(net, [2, 1])
    assert float(np.max(np.abs(net.s - permute_network(net_perm, [2, 1]).s))) == 0.0
    d1 = diagnose_network(net, origin="em_simulation")
    d2 = diagnose_network(net_perm, origin="em_simulation")
    assert d1.overall_status == d2.overall_status
    assert d1.exit_code == d2.exit_code

    # 1pt / 2pt / unsorted / NaN + non-ASCII path across analysis entrypoints
    s1 = np.array([[[0.1 + 0j, 0.9 + 0j], [0.9 + 0j, 0.1 + 0j]]])
    sn = np.repeat(s1, 4, axis=0)
    sn[1, 0, 0] = complex(float("nan"), 0.0)
    edge_cases = [
        ("1pt", NetworkData(freq_hz=np.array([2.4e9]), s=s1, z0=np.array([50.0, 50.0]))),
        (
            "2pt",
            NetworkData(
                freq_hz=np.array([2e9, 3e9]), s=np.repeat(s1, 2, axis=0), z0=np.array([50.0, 50.0])
            ),
        ),
        (
            "unsorted",
            NetworkData(
                freq_hz=np.array([3e9, 1e9, 2e9]),
                s=np.repeat(s1, 3, axis=0),
                z0=np.array([50.0, 50.0]),
            ),
        ),
        (
            "nan",
            NetworkData(
                freq_hz=np.array([1e9, 2e9, 3e9, 4e9]), s=sn, z0=np.array([50.0, 50.0])
            ),
        ),
    ]
    cn_dir = tmp_path / "中文目录"
    cn_dir.mkdir(parents=True, exist_ok=True)
    for cname, cnet in edge_cases:
        p = write_touchstone_file(cnet, cn_dir / f"{cname}_中文.s2p")
        for out in (
            diagnose_network(cnet, origin="em_simulation"),
            check_tdr_profile(cnet),
            audit_filter_network(cnet),
            check_fixture_2x_thru(cnet),
            check_fixture_1x_reflect(cnet),
            check_deembed_quality(cnet),
            evaluate_si_pi_channel(p, SiPiChannelSpec()),
            evaluate_pdn_signoff(p, PdnSignoffSpec()),
        ):
            doc = out.model_dump(mode="json") if hasattr(out, "model_dump") else out
            json.dumps(doc, allow_nan=False)
        if cname != "nan":
            json.dumps(compute_stability_analysis(cnet), allow_nan=False)
            json.dumps(
                compute_phased_array_active_scan(
                    cnet,
                    element_positions_m=[[0.0, 0.0], [0.01, 0.0]],
                    scan_angles_deg=[(0.0, 0.0)],
                ),
                allow_nan=False,
            )
        else:
            with pytest.raises(ValueError, match="non-finite"):
                compute_stability_analysis(cnet)
            with pytest.raises(ValueError, match="non-finite"):
                compute_phased_array_active_scan(
                    cnet,
                    element_positions_m=[[0.0, 0.0], [0.01, 0.0]],
                    scan_angles_deg=[(0.0, 0.0)],
                )

    # All 29 plugin metrics load and evaluate finite values on clean 2P / 4P sweeps
    mreg = create_default_metric_registry(load_entry_points=False)
    metrics = [m.name for m in mreg.list_metrics()]
    assert len(metrics) == 29
    mask = np.ones(f.size, dtype=bool)
    for m in metrics:
        if m.startswith(("sdd", "scc", "scd", "sdc", "icr", "ild", "phase_balance", "nf")):
            continue
        if m in ("mag_db", "mason_u_db"):
            continue
        rule = SpecRuleConfig.model_validate(
            {
                "id": "m",
                "metric": m,
                "op": ComparisonOp.GE,
                "limit": -100.0,
                "band": [float(f[0]), float(f[-1])],
                "port_out": 2,
                "port_in": 1,
            }
        )
        vals, _, _ = mreg.evaluate(net, rule, mask)
        assert vals.size > 0
        assert np.all(np.isfinite(vals)), f"metric {m} produced non-finite values"


def test_a_c2_all_25_mcp_tools_structured_no_crash(tmp_path: Path) -> None:
    cn_dir = tmp_path / "mcp_中文"
    cn_dir.mkdir(parents=True, exist_ok=True)
    f = np.linspace(1e9, 5e9, 21)
    s = np.zeros((21, 2, 2), dtype=np.complex128)
    s[:, 0, 0] = s[:, 1, 1] = 0.08
    s[:, 1, 0] = s[:, 0, 1] = 0.85 * np.exp(-1j * 2.0 * math.pi * f * 50e-12)
    p = write_touchstone_file(
        NetworkData(freq_hz=f, s=s, z0=np.array([50.0, 50.0])), cn_dir / "t.s2p"
    )
    missing = str(cn_dir / "missing.s2p")
    bad_yaml = (
        'schema_version: "0.1"\nname: "x"\ndevice: {passive: true, num_ports: 2}\n'
        'bounds: {skin_effect_loss: {freq: "10 GHz", length: "10 mm", '
        "er_eff: .nan, tan_delta: 0.004, max_loss_db: 3.0}}\n"
    )
    mcp_calls = [
        lambda: mcp_server.rf_audit_sparam(str(p)),
        lambda: mcp_server.rf_audit_sparam(missing),
        lambda: mcp_server.rf_analyze_stability(str(p)),
        lambda: mcp_server.rf_analyze_tdr(str(p)),
        lambda: mcp_server.rf_audit_filter(str(p)),
        lambda: mcp_server.rf_audit_fixture(str(p)),
        lambda: mcp_server.rf_audit_trl_kit(missing, missing, missing),
        lambda: mcp_server.rf_audit_vna_12term(missing),
        lambda: mcp_server.rf_audit_si_pi_channel(str(p)),
        lambda: mcp_server.rf_audit_pdn_signoff(str(p)),
        lambda: mcp_server.rf_audit_cam_signoff(missing),
        lambda: mcp_server.rf_audit_array_scan(str(p), [[0.0, 0.0]]),
        lambda: mcp_server.rf_audit_ndf_stability(missing),
        lambda: mcp_server.rf_audit_large_signal(missing),
        lambda: mcp_server.rf_check_bounds(bad_yaml),
        lambda: mcp_server.rf_check_contract(missing),
        lambda: mcp_server.rf_check_corners(missing, str(cn_dir)),
        lambda: mcp_server.rf_check_feasibility(3.5, 0.1, spec_targets={"rl_db": 240.0}),
        lambda: mcp_server.rf_diff_sparams(str(p), str(p)),
        lambda: mcp_server.rf_calc_link_budget(missing),
        lambda: mcp_server.rf_batch_diagnose(str(cn_dir)),
        lambda: mcp_server.rf_verify_batch([str(p)]),
        lambda: mcp_server.rf_inspect_rfpack(missing),
        lambda: mcp_server.rf_plan_spurious(10.0, 10.1, 1.0, 1.1),
        lambda: mcp_server.rf_synthesize_l_match(str(p), freq_hz=2.4e9),
    ]
    for fn in mcp_calls:
        out = fn()
        assert isinstance(out, dict)
        json.dumps(out, allow_nan=False)


def test_spec_check_result_emits_explicit_band_hz() -> None:
    """v3.4 semantic completeness (#402): spec CheckResult.details always includes band_hz."""
    from rfauto_contract.engine.runner import ContractRunner

    freqs = np.linspace(2e9, 12e9, 51)
    s = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s[:, 0, 0] = s[:, 1, 1] = 0.08
    s[:, 1, 0] = s[:, 0, 1] = 0.85 * np.exp(-1j * 2.0 * math.pi * freqs * 50e-12)
    net = NetworkData(freq_hz=freqs, s=s, z0=np.array([50.0, 50.0], dtype=np.complex128))
    spec = ContractSpec.model_validate(
        {
            "schema_version": "0.1",
            "name": "band_hz_check",
            "device": {"passive": True, "reciprocal": True, "num_ports": 2},
            "specs": [
                {
                    "id": "pb_pass",
                    "metric": "s_db",
                    "port_out": 2,
                    "port_in": 1,
                    "band": ["6.5 GHz", "9.0 GHz"],
                    "op": ">=",
                    "limit": "-3.0 dB",
                },
                {
                    "id": "pb_fail",
                    "metric": "s_db",
                    "port_out": 2,
                    "port_in": 1,
                    "band": ["6.5 GHz", "9.0 GHz"],
                    "op": ">=",
                    "limit": "-0.5 dB",
                },
                {
                    "id": "pb_oos",
                    "metric": "s_db",
                    "port_out": 2,
                    "port_in": 1,
                    "band": ["10.0 GHz", "20.0 GHz"],
                    "op": ">=",
                    "limit": "-3.0 dB",
                },
            ],
        }
    )
    report = ContractRunner().run_in_memory(spec, nominal=net)
    by_id = {r.rule_id: r for r in report.results if r.category == "spec"}
    assert by_id["pb_pass"].status == CheckStatus.PASS
    assert by_id["pb_pass"].details["band_hz"] == [6.5e9, 9.0e9]
    assert by_id["pb_fail"].status == CheckStatus.FAIL
    assert by_id["pb_fail"].details["band_hz"] == [6.5e9, 9.0e9]
    assert by_id["pb_oos"].status == CheckStatus.OUT_OF_SCOPE
    assert by_id["pb_oos"].details["band_hz"] == [10.0e9, 20.0e9]

    # Renormalized path preserves band_hz too (z0=75 Ohm -> 50 Ohm).
    net_75 = NetworkData(freq_hz=freqs, s=s, z0=np.array([75.0, 75.0], dtype=np.complex128))
    rep_75 = ContractRunner().run_in_memory(spec, nominal=net_75)
    by_id_75 = {r.rule_id: r for r in rep_75.results if r.category == "spec"}
    assert by_id_75["pb_pass"].details["renorm_applied"] is True
    assert by_id_75["pb_pass"].details["band_hz"] == [6.5e9, 9.0e9]
