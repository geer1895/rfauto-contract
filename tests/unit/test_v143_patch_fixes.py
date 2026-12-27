"""Regression tests for rfauto-contract v1.4.3 bugfix-only patch release (100% synthetic data)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from rfauto_contract import __version__
from rfauto_contract.bounds.active_two_port import ActiveTwoPortRule
from rfauto_contract.bounds.bondwire_via import BondwireViaInductanceRule
from rfauto_contract.bounds.chu_harrington import ChuHarringtonRule
from rfauto_contract.bounds.stability_circles import StabilityCirclesRule
from rfauto_contract.checks.arbitration import (
    _build_symmetric_overlap_grid,
    arbitrate_solvers,
)
from rfauto_contract.checks.cam_signoff import (
    CamSignoffManifest,
    SnpArbitrationThresholds,
    _check_cad_cam_snp_arbitration,
    _compute_max_tdr_delta_z0,
    evaluate_cam_signoff,
)
from rfauto_contract.checks.fixture_forensics import check_trl_kit
from rfauto_contract.checks.si_pi_channel import evaluate_multi_aggressor_crosstalk
from rfauto_contract.core.enums import CheckStatus
from rfauto_contract.core.models import ContractSpec, DeviceCapabilities, NetworkData
from rfauto_contract.core.units import parse_bool
from rfauto_contract.engine.runner import diff_networks
from rfauto_contract.integrations.cli import app
from rfauto_contract.io.touchstone import load_touchstone, write_touchstone
from rfauto_contract.plugins.rfauto import RfAutoContractOperation
from rfauto_contract.reporters.markdown_pr import render_diff_markdown
from rfauto_contract.services.budget import evaluate_broadband_mismatch_budget
from rfauto_contract.services.datasets import DatasetCatalogService
from rfauto_contract.services.pareto import compute_pareto_curve
from rfauto_contract.web.i18n_data.ui_strings import I18N
from rfauto_contract.web.routes.inspect_routes import (
    _compute_pair_metrics,
    _compute_residual_trace,
    handle_post_inspect_route,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CLI = CliRunner()


def _make_2p(
    freqs_hz: np.ndarray,
    s21: np.ndarray,
    s11: np.ndarray | None = None,
    *,
    z0: float = 50.0,
    name: str = "net",
) -> NetworkData:
    n = freqs_hz.size
    s = np.zeros((n, 2, 2), dtype=np.complex128)
    s11_arr = np.zeros(n, dtype=np.complex128) if s11 is None else np.asarray(s11, dtype=complex)
    s21_arr = np.asarray(s21, dtype=np.complex128)
    s[:, 0, 0] = s11_arr
    s[:, 1, 1] = s11_arr
    s[:, 1, 0] = s21_arr
    s[:, 0, 1] = s21_arr
    return NetworkData(
        freq_hz=np.asarray(freqs_hz, dtype=np.float64),
        s=s,
        z0=np.full(2, z0, dtype=np.complex128),
        name=name,
    )


def _make_basic_spec(
    *, num_ports: int = 2, passive: bool = True, linear_small_signal: bool = True
) -> ContractSpec:
    return ContractSpec(
        name="synthetic_check",
        device=DeviceCapabilities(
            num_ports=num_ports,
            passive=passive,
            linear_small_signal=linear_small_signal,
            reciprocal=True,
        ),
    )


def test_version_143_and_dual_skill_mirrors() -> None:
    assert __version__ == "1.4.4"
    assert I18N["foot_ver"]["en"] == f"v{__version__} · Bench Dark / Lab Paper"
    assert I18N["foot_ver"]["zh"] == f"v{__version__} · Bench Dark / Lab Paper"
    s1 = (REPO_ROOT / "skills" / "rfauto-contract" / "SKILL.md").read_bytes()
    s2 = (REPO_ROOT / ".agents" / "skills" / "rfauto-contract" / "SKILL.md").read_bytes()
    assert hashlib.sha256(s1).hexdigest() == hashlib.sha256(s2).hexdigest()


def test_ct02_symmetric_overlap_grid_and_unified_diff(tmp_path: Path) -> None:
    f_a = np.array([1e9, 2e9, 3e9, 4e9, 5e9])
    f_b = np.array([1e9, 1.5e9, 2e9 + 1e-4, 3.7e9, 5e9])
    g_ab, only_a, only_b = _build_symmetric_overlap_grid(f_a, f_b, 1e9, 5e9)
    g_ba, only_b2, only_a2 = _build_symmetric_overlap_grid(f_b, f_a, 1e9, 5e9)
    assert np.array_equal(g_ab, g_ba)
    assert only_a == only_a2 == 2  # 3 GHz, 4 GHz
    assert only_b == only_b2 == 2  # 1.5 GHz, 3.7 GHz

    # Sparse single-point interior overlap falls back to [f_lo, f_hi].
    g_fb, _, _ = _build_symmetric_overlap_grid(
        np.array([1e9, 10e9]), np.array([2e9, 20e9]), 2e9, 10e9
    )
    assert g_fb.size == 2

    # Candidate-only sharp notch must be detected symmetrically.
    f_base = np.linspace(1e9, 5e9, 9)
    f_cand = np.array([1e9, 1.5e9, 2.0e9, 2.25e9, 2.5e9, 3.0e9, 3.5e9, 4.0e9, 4.5e9, 5.0e9])
    s21_base = np.full(f_base.size, 0.9, dtype=np.complex128)
    s21_cand = np.full(f_cand.size, 0.9, dtype=np.complex128)
    s21_cand[f_cand == 2.25e9] = 0.05
    net_a = _make_2p(f_base, s21_base, name="base")
    net_b = _make_2p(f_cand, s21_cand, name="cand")

    d_ab = diff_networks(net_a, net_b)
    d_ba = diff_networks(net_b, net_a)
    assert d_ab["overlap_max_mag_diff_db"] > 20.0
    assert d_ab["overlap_max_mag_diff_db"] == pytest.approx(d_ba["overlap_max_mag_diff_db"])
    assert d_ab["overlap_mean_mag_diff_db"] == pytest.approx(d_ba["overlap_mean_mag_diff_db"])
    assert d_ab["overlap_max_complex_abs_diff"] == pytest.approx(
        d_ba["overlap_max_complex_abs_diff"]
    )
    assert d_ab["overlap_complex_rel_err"] == pytest.approx(d_ba["overlap_complex_rel_err"])
    assert d_ab["overlap_grid_points"] == d_ba["overlap_grid_points"]
    assert d_ab["only_in_base_count"] == d_ba["only_in_candidate_count"]
    assert d_ab["only_in_candidate_count"] == d_ba["only_in_base_count"]
    assert 0.0 <= d_ab["overlap_mean_mag_diff_db"] <= d_ab["overlap_max_mag_diff_db"]

    # Zero-floor z0_mismatch clamping (no 283.6 dB artifact).
    f_z = np.linspace(1e9, 5e9, 11)
    n50 = _make_2p(f_z, np.full(11, 0.95), np.zeros(11), z0=50.0, name="z50")
    n75 = _make_2p(f_z, np.full(11, 0.95), np.zeros(11), z0=75.0, name="z75")
    arb_z = arbitrate_solvers(n50, n75, noise_floor_db=-45.0)
    assert arb_z.details["z0_mismatch"] is True
    assert arb_z.details["max_mag_diff_db"] < 60.0
    assert arb_z.details["fsv"]["gdm"] < 10.0

    # Multi-port (N > 2) shared center-frequency channel selection.
    f_m = np.linspace(2e9, 6e9, 41)
    s_m1 = np.zeros((f_m.size, 3, 3), dtype=np.complex128)
    s_m2 = np.zeros((f_m.size, 3, 3), dtype=np.complex128)
    s_m1[:, 2, 0] = np.exp(-0.5 * ((f_m - 3.5e9) / 0.3e9) ** 2)
    s_m2[:, 2, 0] = np.exp(-0.5 * ((f_m - 4.0e9) / 0.3e9) ** 2)
    m1 = NetworkData(freq_hz=f_m, s=s_m1, z0=np.full(3, 50.0 + 0j), name="m1")
    m2 = NetworkData(freq_hz=f_m, s=s_m2, z0=np.full(3, 50.0 + 0j), name="m2")
    arb_m12 = arbitrate_solvers(m1, m2)
    arb_m21 = arbitrate_solvers(m2, m1)
    assert arb_m12.details["center_freq_metric_channel"] == "S31"
    assert arb_m21.details["center_freq_metric_channel"] == "S31"
    assert arb_m12.details["center_freq_shift_hz"] == pytest.approx(5e8)
    assert arb_m12.details["center_freq_shift_pct"] == pytest.approx(
        arb_m21.details["center_freq_shift_pct"]
    )
    assert arb_m12.details["center_freq_shift_pct"] == pytest.approx(
        100.0 * 0.5e9 / 3.75e9
    )

    # Single-freq overlap -> OUT_OF_SCOPE, Markdown badge, CLI default exit 0 vs opt-in exit 1.
    f_1 = np.array([3e9])
    n_s1 = _make_2p(f_1, np.array([0.9]))
    n_s2 = _make_2p(f_1, np.array([0.8]))
    d_oos = diff_networks(n_s1, n_s2)
    assert d_oos["diff_status"] == "OUT_OF_SCOPE"
    md_oos = render_diff_markdown(d_oos)
    assert "OUT_OF_SCOPE" in md_oos
    assert "**OK**" not in md_oos

    p1 = tmp_path / "a.s2p"
    p2 = tmp_path / "b.s2p"
    write_touchstone(n_s1, p1)
    write_touchstone(n_s2, p2)
    r0 = CLI.invoke(app, ["diff", str(p1), str(p2)])
    assert r0.exit_code == 0
    r1 = CLI.invoke(app, ["diff", str(p1), str(p2), "--fail-on-out-of-scope"])
    assert r1.exit_code == 1

    # Port-count mismatch with --max-delta-db / --max-rel-err must exit 1.
    n_1p = NetworkData(
        freq_hz=np.array([1e9, 2e9]),
        s=np.full((2, 1, 1), 0.1 + 0j),
        z0=np.array([50.0 + 0j]),
        name="p1",
    )
    d_pm = diff_networks(n_1p, n50, max_mag_diff_db=1.0)
    assert d_pm["any_regression"] is True
    assert d_pm["diff_status"] == "REGRESSED"
    d_pm_rel = diff_networks(n_1p, n50, max_complex_rel_err=0.5)
    assert d_pm_rel["any_regression"] is True
    p1_port = tmp_path / "one.s1p"
    p2_port = tmp_path / "two.s2p"
    write_touchstone(n_1p, p1_port)
    write_touchstone(n50, p2_port)
    rpm = CLI.invoke(app, ["diff", str(p1_port), str(p2_port), "--max-delta-db", "1.0"])
    assert rpm.exit_code == 1


def test_ct03_cam_signoff_short_sweep_renorm_and_tdr_window(tmp_path: Path) -> None:
    thr = SnpArbitrationThresholds(max_delta_s_abs=0.05, max_tdr_delta_z0_ohm=3.0, z_ref_ohm=50.0)

    # Non-ascending frequency -> OUT_OF_SCOPE (never crashes).
    desc_net = _make_2p(np.array([5e9, 4e9, 3e9, 2e9]), np.full(4, 0.9))
    asc_net = _make_2p(np.array([2e9, 3e9, 4e9, 5e9]), np.full(4, 0.9))
    res_desc = _check_cad_cam_snp_arbitration(desc_net, asc_net, thr)
    assert res_desc.status == CheckStatus.OUT_OF_SCOPE

    # Short sweep (< 4 points) & empty CAD interior overlap -> no exit 3 crash!
    cad_short = _make_2p(np.array([1e9, 10e9]), np.array([0.9, 0.9]))
    cam_short = _make_2p(np.array([2e9, 5e9, 8e9]), np.array([0.9, 0.9, 0.9]))
    res_short = _check_cad_cam_snp_arbitration(cad_short, cam_short, thr)
    assert res_short.status == CheckStatus.OUT_OF_SCOPE
    assert res_short.details["max_tdr_delta_z0_ohm"] is None
    assert res_short.details["tdr_status"] == "OUT_OF_SCOPE"
    assert res_short.details["tdr_reason"] == "TDR requires at least 4 frequency samples"

    # Candidate-only notch exceeding threshold with < 4 CAD points -> FAIL (not crash).
    cam_notch = _make_2p(np.array([2e9, 5e9, 8e9]), np.array([0.9, 0.2, 0.9]))
    res_notch = _check_cad_cam_snp_arbitration(cad_short, cam_notch, thr)
    assert res_notch.status == CheckStatus.FAIL
    assert res_notch.details["max_tdr_delta_z0_ohm"] is None

    # End-to-end evaluate_cam_signoff returns exit 0 (OUT_OF_SCOPE), never crash.
    p_cad = tmp_path / "cad.s2p"
    p_cam = tmp_path / "cam.s2p"
    write_touchstone(cad_short, p_cad)
    write_touchstone(cam_short, p_cam)
    rep = evaluate_cam_signoff(
        CamSignoffManifest(design_name="short_check"),
        cad_snp_path=p_cad,
        cam_snp_path=p_cam,
    )
    assert rep["exit_code"] == 0
    assert rep["overall_status"] == "OUT_OF_SCOPE"

    # Renormalization to z_ref_ohm: physically identical 50 Ohm vs 75 Ohm line passes!
    f_l = np.linspace(1e9, 5e9, 21)
    s_50 = _make_2p(f_l, np.full(21, 0.98), np.zeros(21), z0=50.0)
    from rfauto_contract.core.renorm import renormalize_network

    s_75 = renormalize_network(s_50, z_ref=75.0)
    res_ren = _check_cad_cam_snp_arbitration(s_50, s_75, thr)
    assert res_ren.status == CheckStatus.PASS
    assert res_ren.measured == pytest.approx(0.0, abs=1e-6)

    # TDR common causal window comparison stays finite and ignores late tail.
    f_c = np.linspace(0.1e9, 10e9, 64)
    f_m = np.linspace(0.1e9, 15e9, 64)
    n_c = _make_2p(f_c, np.exp(-1j * 2 * np.pi * f_c * 50e-12), np.zeros(64))
    n_m = _make_2p(f_m, np.exp(-1j * 2 * np.pi * f_m * 50e-12), np.zeros(64))
    dz = _compute_max_tdr_delta_z0(n_c, n_m, 50.0)
    assert np.isfinite(dz)
    assert dz < 3.0


def test_analogous_resampling_and_web_symmetry() -> None:
    # TRL kit: line spans wider than thru, only overlap points used.
    f_t = np.linspace(2e9, 4e9, 21)
    f_l = np.linspace(1e9, 5e9, 41)
    thru = _make_2p(f_t, np.ones(f_t.size), np.zeros(f_t.size))
    refl = NetworkData(
        freq_hz=f_t,
        s=np.full((f_t.size, 1, 1), -0.99 + 0j),
        z0=np.array([50.0 + 0j]),
    )
    # 90 deg at 3 GHz, 0/180 deg outside overlap [2, 4] GHz -> still CLEAN on overlap!
    phase_l = (np.pi / 2.0) * np.ones_like(f_l)
    phase_l[f_l < 2e9] = 0.0
    phase_l[f_l > 4e9] = np.pi
    line = _make_2p(f_l, np.exp(-1j * phase_l), np.zeros(f_l.size))
    res_trl = check_trl_kit(thru, refl, line, singularity_margin_deg=20.0)
    assert res_trl.status == CheckStatus.PASS

    # Multi-aggressor crosstalk: aggressor below Nyquist skips Nyquist sample instead of clamping.
    f_agg = np.linspace(0.5e9, 4e9, 20)
    agg = _make_2p(f_agg, np.full(20, 0.01), np.zeros(20))
    xt = evaluate_multi_aggressor_crosstalk([agg], None, bit_rate_gbps=20.0, modulation="nrz")
    assert xt["ps_fext_nyq_db"] is None
    assert xt["ps_xtalk_nyq_db"] is None
    assert xt["warnings"]

    # Broadband mismatch budget: explicit freqs_hz outside stage range returns OUT_OF_SCOPE.
    st = _make_2p(np.linspace(1e9, 5e9, 21), np.full(21, 0.9), np.zeros(21), name="filt")
    bb = evaluate_broadband_mismatch_budget(
        [{"name": "filt", "network": st, "passive": True}],
        freqs_hz=np.linspace(0.5e9, 6e9, 21),
    )
    assert bb["status"] == "OUT_OF_SCOPE"
    assert bb["exit_code"] == 0
    assert bb["out_of_range_stage"] == "filt"

    # Web pair metrics and residual trace are symmetric regardless of base/cand order.
    f_a = np.linspace(1e9, 5e9, 9)
    f_b = np.linspace(1e9, 5e9, 17)
    s_a = _make_2p(f_a, np.full(9, 0.9))
    s21_b = np.full(17, 0.9)
    s21_b[4] = 0.2
    s_b = _make_2p(f_b, s21_b)
    pm_ab = _compute_pair_metrics(s_a, s_b)
    pm_ba = _compute_pair_metrics(s_b, s_a)
    assert pm_ab == pm_ba
    tr_ab = _compute_residual_trace(s_a, s_b)
    tr_ba = _compute_residual_trace(s_b, s_a)
    assert tr_ab is not None and tr_ba is not None
    assert tr_ab["freq_ghz"] == tr_ba["freq_ghz"]
    assert tr_ab["delta_db"] == [-d if d != 0.0 else 0.0 for d in tr_ba["delta_db"]]


def test_parse_bool_and_all_call_sites(tmp_path: Path) -> None:
    for truthy in (True, 1, "true", "TRUE", "1", "yes", "on", " Yes "):
        assert parse_bool(truthy) is True
    for falsy in (False, 0, "false", "FALSE", "0", "no", "off", " No "):
        assert parse_bool(falsy) is False
    for bad in ("maybe", "2", 2, -1, 1.5, [], {}):
        with pytest.raises(ValueError):
            parse_bool(bad)
    assert parse_bool(None, default=False) is False
    with pytest.raises(ValueError):
        parse_bool(None)

    # BondwireViaInductanceRule
    bw = BondwireViaInductanceRule()
    spec2 = _make_basic_spec(num_ports=2)
    r_false = bw.evaluate(
        spec2,
        {
            "length": "1 mm",
            "diameter": "25 um",
            "max_s11_db": -10,
            "rf_skin_limit": "false",
        },
        tmp_path,
    )
    r_bool = bw.evaluate(
        spec2,
        {
            "length": "1 mm",
            "diameter": "25 um",
            "max_s11_db": -10,
            "rf_skin_limit": False,
        },
        tmp_path,
    )
    assert r_false.status != CheckStatus.OUT_OF_SCOPE
    assert r_false.measured == pytest.approx(r_bool.measured)
    with pytest.raises(ValueError):
        bw.evaluate(
            spec2,
            {
                "length": "1 mm",
                "diameter": "25 um",
                "max_s11_db": -10,
                "rf_skin_limit": "maybe",
            },
            tmp_path,
        )

    # ChuHarringtonRule
    chu = ChuHarringtonRule()
    cfg_chu = {
        "f0": "2.4 GHz",
        "enclosing_sphere_radius": "10 mm",
        "min_radiation_efficiency": 0.9,
        "target_s11_db": -10,
        "target_fbw": 0.05,
        "ground_plane_mode": "full_chassis_included",
        "single_mode_linear_pol": "false",
    }
    r_c_str = chu.evaluate(spec2, cfg_chu, tmp_path)
    r_c_bool = chu.evaluate(spec2, {**cfg_chu, "single_mode_linear_pol": False}, tmp_path)
    assert r_c_str.limit == pytest.approx(r_c_bool.limit)
    with pytest.raises(ValueError):
        chu.evaluate(spec2, {**cfg_chu, "dual_mode": "invalid"}, tmp_path)

    # ActiveTwoPortRule (use a bilateral synthetic transistor with S21 != S12)
    sp = tmp_path / "amp.s2p"
    s_amp = np.zeros((5, 2, 2), dtype=np.complex128)
    s_amp[:, 0, 0] = 0.1
    s_amp[:, 1, 1] = 0.1
    s_amp[:, 1, 0] = 2.0
    s_amp[:, 0, 1] = 0.1
    write_touchstone(
        NetworkData(
            freq_hz=np.linspace(1e9, 3e9, 5),
            s=s_amp,
            z0=np.full(2, 50.0 + 0j),
            name="amp",
        ),
        sp,
    )
    act = ActiveTwoPortRule()
    r_a_str = act.evaluate(
        spec2,
        {
            "single_stage_device": True,
            "transistor_sparam": str(sp),
            "target_gain_db": 5.0,
            "external_neutralization": "false",
        },
        tmp_path,
    )
    r_a_bool = act.evaluate(
        spec2,
        {
            "single_stage_device": True,
            "transistor_sparam": str(sp),
            "target_gain_db": 5.0,
            "external_neutralization": False,
        },
        tmp_path,
    )
    assert r_a_str.status == CheckStatus.PASS
    assert r_a_str.limit == pytest.approx(r_a_bool.limit)
    with pytest.raises(ValueError):
        act.evaluate(
            spec2,
            {
                "single_stage_device": True,
                "transistor_sparam": str(sp),
                "target_gain_db": 5.0,
                "external_neutralization": "nope",
            },
            tmp_path,
        )

    # StabilityCirclesRule
    stab = StabilityCirclesRule()
    spec_act = _make_basic_spec(num_ports=2, passive=False)
    r_st = stab.evaluate(
        spec_act,
        {"load_sparam": str(sp), "require_unconditional": "false"},
        tmp_path,
    )
    assert r_st.status == CheckStatus.PASS
    with pytest.raises(ValueError):
        stab.evaluate(
            spec_act,
            {"load_sparam": str(sp), "require_unconditional": "bad"},
            tmp_path,
        )

    # Pareto curve returns None on invalid bool string (caught safely) and respects "false".
    p_false = compute_pareto_curve("chu_harrington", {"single_mode_linear_pol": "false"})
    p_bool = compute_pareto_curve("chu_harrington", {"single_mode_linear_pol": False})
    assert p_false == p_bool
    assert compute_pareto_curve("chu_harrington", {"single_mode_linear_pol": "bad"}) is None

    # Broadband mismatch budget rejects invalid passive string & honors "false".
    with pytest.raises(ValueError):
        evaluate_broadband_mismatch_budget(
            [{"name": "amp", "gain_db": 10.0, "passive": "bad"}],
            freqs_hz=np.linspace(1e9, 2e9, 5),
        )

    # RfAutoContractOperation rejects invalid bounds_only string.
    op = RfAutoContractOperation()
    with pytest.raises(ValueError):
        op.execute(touchstone_path=str(sp), bounds_only="maybe")

    # Web routes validate use_cache / arbitrate as strict booleans -> HTTP 400.
    ds_svc = DatasetCatalogService(tmp_path)
    ts_txt = sp.read_text(encoding="utf-8")
    code1, _, body1 = handle_post_inspect_route(
        "/api/diagnose", {"filename": "a.s2p", "content": ts_txt, "use_cache": "maybe"}, ds_svc
    ) or (0, "", b"")
    assert code1 == 400
    assert "boolean" in json.loads(body1)["error"].lower()

    code2, _, body2 = handle_post_inspect_route(
        "/api/diff",
        {
            "base": {"filename": "a.s2p", "content": ts_txt},
            "candidate": {"filename": "b.s2p", "content": ts_txt},
            "arbitrate": "maybe",
        },
        ds_svc,
    ) or (0, "", b"")
    assert code2 == 400


def test_utf16_skrf_fallback_and_yaml_allow_unicode(tmp_path: Path) -> None:
    # Touchstone file with UTF-16 LE BOM that triggers skrf fallback via unsupported [Noise]
    # or comments -> verify BOM-aware StringIO path loads cleanly.
    ts_body = (
        "! UTF-16 synthetic sample\n"
        "# GHz S RI R 50\n"
        "1.0  0.0 0.0  0.9 0.0  0.9 0.0  0.0 0.0\n"
        "2.0  0.0 0.0  0.85 0.0  0.85 0.0  0.0 0.0\n"
    )
    f_u16 = tmp_path / "utf16_sample.s2p"
    f_u16.write_bytes(b"\xff\xfe" + ts_body.encode("utf-16-le"))
    net = load_touchstone(f_u16)
    assert net.n_ports == 2 and net.n_freqs == 2

    # Force the skrf.Network fallback branch explicitly on UTF-16 LE BOM file.
    from rfauto_contract.io import touchstone as ts_mod
    from rfauto_contract.io.touchstone_fast import FallbackToSkrf

    orig = ts_mod.parse_touchstone_fast

    def _force_fallback(_path: Path) -> NetworkData:
        raise FallbackToSkrf("synthetic fallback test")

    ts_mod.parse_touchstone_fast = _force_fallback  # type: ignore[assignment]
    try:
        net_fb = load_touchstone(f_u16)
        assert net_fb.n_ports == 2 and net_fb.n_freqs == 2
    finally:
        ts_mod.parse_touchstone_fast = orig

    # CLI inspect --init emits raw Unicode (not \uXXXX escaped) in YAML.
    uni_s2p = tmp_path / "滤波器_样本.s2p"
    write_touchstone(_make_2p(np.linspace(1e9, 3e9, 5), np.full(5, 0.9)), uni_s2p)
    out_yaml = tmp_path / "contract_zh.yaml"
    res = CLI.invoke(app, ["inspect", str(uni_s2p), "--init", "-o", str(out_yaml)])
    assert res.exit_code == 0
    raw_yaml = out_yaml.read_text(encoding="utf-8")
    assert "滤波器_样本" in raw_yaml
    assert "\\u" not in raw_yaml
    assert yaml.safe_load(raw_yaml)["name"] == "Contract for 滤波器_样本"

    # Web /api/export format=yaml emits raw Unicode.
    ds_svc = DatasetCatalogService(tmp_path)
    code, _, body = handle_post_inspect_route(
        "/api/export",
        {
            "filename": "测试器件.s2p",
            "content": uni_s2p.read_text(encoding="utf-8"),
            "format": "yaml",
        },
        ds_svc,
    ) or (0, "", b"")
    assert code == 200
    exp_yaml = json.loads(body)["content"]
    assert "测试器件" in exp_yaml
    assert "\\u" not in exp_yaml
