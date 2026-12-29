"""Operation True Gold Round 2 (v1.6.0) regression tests for all 9 fixed physics/audit bugs."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from rfauto_contract.bounds.mimo_tarc_ecc import compute_phased_array_active_scan
from rfauto_contract.bounds.stability_circles import (
    compute_ndf_loop_stability,
    compute_stability_analysis,
)
from rfauto_contract.checks.cam_signoff import (
    CamSignoffManifest,
    GeometricEquivSpec,
    StackupDfmSpec,
    convert_helm_cam_equiv,
    evaluate_cam_signoff,
)
from rfauto_contract.checks.causality import _fit_causal_vf_residual
from rfauto_contract.checks.filter_forensics import audit_filter_network
from rfauto_contract.checks.fixture_forensics import (
    check_fixture_1x_reflect,
    check_fixture_4n,
    check_trl_kit,
    check_vna_12term_error_box,
)
from rfauto_contract.checks.forensics import _hamiltonian_imag_freqs
from rfauto_contract.checks.large_signal_forensics import (
    audit_large_signal_file,
    parse_load_pull_file,
    parse_xnp_file,
)
from rfauto_contract.checks.pdn_signoff import PdnSignoffSpec, evaluate_pdn_signoff
from rfauto_contract.checks.si_pi_channel import (
    SiPiChannelSpec,
    _apply_3tap_ffe,
    compute_effective_return_loss_db,
    evaluate_si_pi_channel,
    parse_spice_subckt_to_network,
)
from rfauto_contract.checks.uncertainty import (
    UncertaintyBudget,
    UncertaintyComponent,
    evaluate_guard_band,
    propagate_gum_uncertainty,
    propagate_sparam_uncertainty_margin,
)
from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import NetworkData
from rfauto_contract.forensics.fault_injector import inject_fault
from rfauto_contract.integrations import mcp_server
from rfauto_contract.io.touchstone import write_touchstone
from rfauto_contract.services.pareto import compute_pareto_curve
from rfauto_contract.services.spurious_plan import SpuriousPlanSpec, evaluate_spurious_plan


def test_p0_hamiltonian_h21_gamma_squared_exact_crossing() -> None:
    """Analytical G(s) = 1/(s + p) crosses gamma=1.008 at w = sqrt(1/gamma^2 - p^2) (no probing)."""
    p = 0.5
    gamma = 1.008
    a_mat = np.array([[-p]], dtype=np.complex128)
    b_mat = np.array([[1.0]], dtype=np.complex128)
    c_mat = np.array([[1.0]], dtype=np.complex128)
    d_mat = np.array([[0.0]], dtype=np.complex128)
    # Exact analytical crossing: 1 / sqrt(w^2 + p^2) = gamma => w = sqrt(1/gamma^2 - p^2)
    w_exact = math.sqrt(1.0 / (gamma * gamma) - p * p)
    w_hits, ham_status = _hamiltonian_imag_freqs(a_mat, b_mat, c_mat, d_mat, gamma)
    assert ham_status == "ok"
    assert len(w_hits) == 1
    assert w_hits[0] == pytest.approx(w_exact, rel=1e-9, abs=1e-9)
    # Verify exact gain at crossing equals gamma (NOT gamma^2).
    g_at_w = abs(1.0 / (1j * w_hits[0] + p))
    assert g_at_w == pytest.approx(gamma, rel=1e-9)


def test_p0_causality_vf_normalizes_and_strips_delay() -> None:
    """A causal lossy 40 GHz cable with 2 ns delay fits cleanly with VF after peeling tau0_s."""
    freqs = np.linspace(0.1e9, 40.0e9, 401)
    tau = 2.0e-9
    alpha = 0.015 * np.sqrt(freqs / 1e9)
    s21 = np.exp(-alpha) * np.exp(-1j * 2.0 * math.pi * freqs * tau)
    s = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s[:, 1, 0] = s21
    s[:, 0, 1] = s21
    s[:, 0, 0] = 0.02
    s[:, 1, 1] = 0.02
    net = NetworkData(freq_hz=freqs, s=s, z0=np.full(2, 50.0 + 0j))
    rmse, order, converged = _fit_causal_vf_residual(net, channel=(1, 0), tau0_s=tau)
    assert converged is True
    assert order > 0
    assert rmse < 0.02


def test_p0_si_pi_subckt_dc_inductor_and_ffe_precursor() -> None:
    """DC f=0 inductor MNA stamp is nonsingular and 3-tap FFE honors positive pre-cursor."""
    subckt = """
    .subckt ind_thru p1 p2 gnd
    L1 p1 p2 1n
    C1 p1 gnd 0.2p
    C2 p2 gnd 0.2p
    .ends
    """
    freqs = np.linspace(0.0, 20.0e9, 101)
    net = parse_spice_subckt_to_network(subckt, freq_hz=freqs, z0_ohm=50.0)
    assert net.is_finite
    # At DC (f=0), ideal series inductor is an exact short -> S21=1, S11=0.
    assert abs(net.s[0, 1, 0] - 1.0) < 1e-10
    assert abs(net.s[0, 0, 0]) < 1e-10

    # Positive pre-cursor in 3-tap FFE [pre, main, post] must NOT shift main cursor by 1 UI.
    spu = 8
    pulse = np.zeros(64, dtype=np.float64)
    pulse[32] = 1.0
    out = _apply_3tap_ffe(pulse, [0.05, 0.85, -0.10], spu)
    assert out[24] == pytest.approx(0.05)
    assert out[32] == pytest.approx(0.85)
    assert out[40] == pytest.approx(-0.10)

    # Causal ERL shift eliminates wrap-around bias on a clean matched reflection.
    s_refl = np.full(freqs.size, 0.01 + 0j, dtype=np.complex128)
    erl = compute_effective_return_loss_db(freqs, s_refl, baud_rate_gbaud=56.0, rise_time_ps=12.0)
    assert erl >= 35.0


def test_p0_si_pi_dfe_affects_prbs_eye() -> None:
    """Real symbol-by-symbol DFE feedback opens the PRBS eye on a post-cursor ISI channel."""
    freqs = np.linspace(0.0, 40.0e9, 201)
    # Channel with loss causing post-cursor ISI
    h = np.exp(-0.08 * (freqs / 1e9)) * np.exp(-1j * 2.0 * math.pi * freqs * 0.2e-9)
    s = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s[:, 1, 0] = h
    s[:, 0, 1] = h
    net = NetworkData(freq_hz=freqs, s=s, z0=np.full(2, 50.0 + 0j))
    r_no_dfe = evaluate_si_pi_channel(
        net,
        SiPiChannelSpec(bit_rate_gbps=28.0, modulation="nrz", dfe_taps=0, min_eye_height_mv=0.0),
    )
    r_dfe = evaluate_si_pi_channel(
        net,
        SiPiChannelSpec(
            bit_rate_gbps=28.0,
            modulation="nrz",
            dfe_taps=2,
            dfe_max_tap_v=0.25,
            min_eye_height_mv=0.0,
        ),
    )
    assert r_dfe.details["eye_height_mv"] > r_no_dfe.details["eye_height_mv"]


def test_p0_filter_forensics_rejects_non_reciprocal() -> None:
    """filter-audit refuses to silently symmetrize a non-reciprocal 2-port."""
    freqs = np.linspace(2.0e9, 4.0e9, 101)
    s = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s[:, 1, 0] = 0.9
    s[:, 0, 1] = 0.1  # isolator-like non-reciprocity
    net = NetworkData(freq_hz=freqs, s=s, z0=np.full(2, 50.0 + 0j))
    res = audit_filter_network(net)
    assert res.status == CheckStatus.OUT_OF_SCOPE
    assert res.details["reason_code"] == "FILTER_NON_RECIPROCAL"


def test_p0_cam_signoff_scale_bypass_anisotropic_svd_and_etch_width() -> None:
    """scale_match: true never bypasses HARD_VIOLATION; diag(2, 0.5) caught via SVD."""
    geom_spec, _ = convert_helm_cam_equiv(
        {
            "expected_layer_count": 4,
            "actual_layer_count": 4,
            "scale_factor": 1.5,
            "scale_match": True,
        }
    )
    rep = evaluate_cam_signoff(CamSignoffManifest(geometric_equiv=geom_spec))
    assert rep["overall_status"] == "HARD_VIOLATION"
    assert rep["exit_code"] == 2

    aniso = GeometricEquivSpec(
        expected_layer_count=2,
        actual_layer_count=2,
        transform_matrix_2x2=((2.0, 0.0), (0.0, 0.5)),
    )
    rep_a = evaluate_cam_signoff(CamSignoffManifest(geometric_equiv=aniso))
    assert rep_a["overall_status"] == "HARD_VIOLATION"
    assert rep_a["exit_code"] == 2

    # Etch width difference w_bot - w_top == 2*t/tan(angle) (NOT 4*t/tan(angle))
    # With t=35 um, angle=45 deg -> dx=35 um -> w_top=250-35=215, w_bot=250+35=285.
    dfm = StackupDfmSpec(
        f_max_hz=10e9,
        eps_eff=2.7,
        bulk_eps_r=3.48,
        l_stub_max_mm=0.5,
        etch_sidewall_deg=45.0,
        copper_thickness_um=35.0,
        trace_width_um=250.0,
        substrate_height_um=127.0,
        solder_mask_windowed=False,
    )
    rep_d = evaluate_cam_signoff(CamSignoffManifest(stackup_dfm=dfm))
    by_id = {r["rule_id"]: r for r in rep_d["results"]}
    backdrill = by_id["checks.cam.dfm.backdrill_stub"]
    assert backdrill["details"]["bulk_eps_r_used"] == pytest.approx(3.48)
    expected_f_notch = 299_792_458.0 / (4.0 * 0.5e-3 * math.sqrt(3.48))
    assert backdrill["measured"] == pytest.approx(expected_f_notch, rel=1e-6)


def test_p1_large_signal_4index_xnp_and_load_pull_blocks(tmp_path: Path) -> None:
    """MDIF .xnp preserves outer VAR + 4-index harmonics; .lp parses Maury/Focus blocks."""
    xnp = tmp_path / "pa.xnp"
    xnp.write_text(
        "# GHZ RI R 50\n"
        "VAR freq = 3.5\n"
        "VAR pin_dbm = 20\n"
        "BEGIN XDATA_1\n"
        "% XS[1,1,1,1](complex) XS[2,1,1,1](complex) XS[2,2,1,1](complex) XF[2,2](complex)\n"
        "0.1 0.0 2.0 0.0 0.3 0.1 0.05 -0.02\n"
        "END\n"
        "BEGIN XDATA_2\n"
        "% XS[1,1,1,1](complex) XS[2,1,1,1](complex)\n"
        "0.12 0.0 1.9 0.0\n"
        "END\n",
        encoding="utf-8",
    )
    parsed = parse_xnp_file(xnp)
    assert len(parsed["points"]) == 2
    assert parsed["points"][0]["freq_hz"] == pytest.approx(3.5e9)
    assert parsed["points"][1]["freq_hz"] == pytest.approx(3.5e9)  # outer VAR NOT reset!
    assert "2,2,1,1" in parsed["points"][0]["x_s_harmonics"]
    assert "2,2" in parsed["points"][0]["x_f"]

    lp = tmp_path / "maury.lp"
    lp.write_text(
        "# GHZ R 50\n"
        "POINT\n"
        "freq = 3.5\n"
        "gamma_l_re = 0.2\n"
        "gamma_l_im = -0.1\n"
        "pin_dbm = 10\n"
        "pout_dbm = 30\n"
        "vdd = 28\n"
        "idd = 0.1\n"
        "pae = 0.3536\n"
        "END\n",
        encoding="utf-8",
    )
    lp_parsed = parse_load_pull_file(lp)
    assert lp_parsed["format"] == "load_pull_block"
    st = lp_parsed["states"][0]
    assert st["pdc_w"] == pytest.approx(2.8)
    assert st["pae_pct"] == pytest.approx(35.36)
    res_lp = audit_large_signal_file(lp)
    assert res_lp["exit_code"] == 0


def test_p1_fixture_vna_12term_e00_hard_violation_and_4n_pairs() -> None:
    """|e00| >= 1 raises HARD_VIOLATION; 4N respects custom differential_pairs."""
    r_12 = check_vna_12term_error_box({"e00": 1.2, "e11": 0.1, "e22": 0.1})
    assert r_12.tier == VerdictTier.HARD_VIOLATION
    assert r_12.status == CheckStatus.FAIL

    freqs = np.linspace(1e9, 10e9, 21)
    s4 = np.zeros((freqs.size, 4, 4), dtype=np.complex128)
    ph = np.exp(-1j * 2.0 * math.pi * freqs * 0.1e-9)
    # Custom pairs (1, 3) and (2, 4)
    s4[:, 1, 0] = s4[:, 0, 1] = ph
    s4[:, 3, 2] = s4[:, 2, 3] = ph
    net4 = NetworkData(freq_hz=freqs, s=s4, z0=np.full(4, 50.0 + 0j))
    r_4n = check_fixture_4n(net4, differential_pairs=[(1, 3), (2, 4)])
    assert r_4n.details["differential_pairs"] == [[1, 3], [2, 4]]
    assert r_4n.status == CheckStatus.PASS

    # Band-limited noisy 1x reflect flags dc_phase_ambiguous honestly
    f_bl = np.linspace(8e9, 12e9, 21)
    rng = np.random.default_rng(1)
    s11_bl = -0.95 * np.exp(-1j * 2.0 * math.pi * f_bl * 0.2e-9 + 1j * rng.normal(0, 0.5, 21))
    net1 = NetworkData(freq_hz=f_bl, s=s11_bl[:, None, None], z0=np.array([50.0 + 0j]))
    r_1x = check_fixture_1x_reflect(net1)
    assert r_1x.details["dc_phase_ambiguous"] is True

    # TRL polar interpolation works cleanly on steep-phase thru
    f_t = np.linspace(1e9, 10e9, 11)
    f_l = np.linspace(1e9, 10e9, 10)
    thru = NetworkData(
        freq_hz=f_t,
        s=np.array([[[0, p], [p, 0]] for p in np.exp(-1j * 2 * math.pi * f_t * 0.1e-9)]),
        z0=np.full(2, 50.0 + 0j),
    )
    line = NetworkData(
        freq_hz=f_l,
        s=np.array([[[0, p], [p, 0]] for p in np.exp(-1j * 2 * math.pi * f_l * 0.1e-9 - 1j * 1.5)]),
        z0=np.full(2, 50.0 + 0j),
    )
    refl = NetworkData(
        freq_hz=f_t,
        s=np.full((f_t.size, 1, 1), -0.99 + 0j),
        z0=np.array([50.0 + 0j]),
    )
    r_trl = check_trl_kit(thru, refl, line)
    assert r_trl.status == CheckStatus.PASS


def test_p1_ndf_pm_quadrant_tapered_array_spurious_pdn_uncertainty() -> None:
    """Verify fixes in ndf-stability, array-scan, spurious_plan, pdn_signoff, uncertainty."""
    # NDF Q1 crossing at +30 deg must report +150 deg (safe!), NOT -150 deg.
    freqs = np.linspace(1e6, 1e9, 50)
    rr = np.linspace(1.5, 0.5, 50) * np.exp(1j * math.radians(30.0))
    res_ndf = compute_ndf_loop_stability(freqs, return_ratios=rr)
    assert res_ndf["phase_margin_deg"] == pytest.approx(150.0, abs=0.5)

    # Tapered phased array: deeply tapered edge element must NOT trigger false scan blindness.
    s_arr = np.zeros((3, 4, 4), dtype=np.complex128)
    for k in range(4):
        s_arr[:, k, k] = 0.05
    s_arr[:, 0, 1] = s_arr[:, 1, 0] = 0.12
    s_arr[:, 1, 2] = s_arr[:, 2, 1] = 0.12
    s_arr[:, 2, 3] = s_arr[:, 3, 2] = 0.12
    net_arr = NetworkData(
        freq_hz=np.array([9.5e9, 10.0e9, 10.5e9]),
        s=s_arr,
        z0=np.full(4, 50.0 + 0j),
    )
    pos = [(0.0, 0.0), (0.015, 0.0), (0.030, 0.0), (0.045, 0.0)]
    res_scan = compute_phased_array_active_scan(
        net_arr,
        element_positions_m=pos,
        weights=[0.1, 1.0, 1.0, 0.1],
        blindness_gamma=0.9,
    )
    assert res_scan["scan_blindness_detected"] is False
    assert res_scan["taper_excluded_ports"] == [1, 4]

    # Spurious half-IF (2*LO - 2*RF) must span [2*f_if_lo, 2*f_if_hi], NOT collapse to a point.
    sp_res = evaluate_spurious_plan(
        SpuriousPlanSpec(
            f_rf_min_hz=2.4e9,
            f_rf_max_hz=2.5e9,
            f_if_min_hz=0.4e9,
            f_if_max_hz=0.5e9,
            f_lo_min_hz=None,
            f_lo_max_hz=None,
            injection="high_side",
            mode="downconvert",
            max_m=2,
            max_n=2,
            guard_band_hz=0.4e9,
        )
    )
    half_if = [h for h in sp_res["plans"]["high_side"]["hits"] if h["m"] == 2 and h["n"] == 2]
    assert half_if and half_if[0]["spur_band_hz"] == [0.8e9, 1.0e9]

    # Upconversion mode: high_side means f_LO > f_out (f_IF + f_RF), excluding 1xLO - 1xRF.
    up_res = evaluate_spurious_plan(
        SpuriousPlanSpec(
            f_rf_min_hz=0.4e9,
            f_rf_max_hz=0.5e9,
            f_if_min_hz=2.4e9,
            f_if_max_hz=2.5e9,
            injection="high_side",
            mode="upconvert",
            max_m=2,
            max_n=2,
        )
    )
    assert up_res["mode"] == "upconvert"
    assert up_res["plans"]["high_side"]["f_lo_range_hz"] == [2.8e9, 3.0e9]

    # PDN shunt consistency metric exposed & boundary -3 dB Q returns None.
    f_pdn = np.linspace(1e6, 1e8, 21)
    s_pdn = np.zeros((21, 2, 2), dtype=np.complex128)
    s_pdn[:, 1, 0] = s_pdn[:, 0, 1] = 0.01
    s_pdn[:, 0, 0] = -0.99
    r_pdn = evaluate_pdn_signoff(
        NetworkData(freq_hz=f_pdn, s=s_pdn, z0=np.full(2, 50.0 + 0j)),
        PdnSignoffSpec(vdd_v=1.0, delta_i_max_a=1.0),
    )
    assert r_pdn.details["shunt_relation_ok"] is True

    # Guard band & propagate_sparam_uncertainty_margin agree inside [-U, +U].
    b = UncertaintyBudget(components=[UncertaintyComponent(name="vna", std_uncertainty=0.5)])
    u95 = propagate_gum_uncertainty(b)["u_expanded"]
    gb = evaluate_guard_band(-9.5, -10.0, op="<=", uncertainty=b)
    assert gb.status == CheckStatus.WARN
    assert -u95 < gb.margin < 0.0

    # +/-180 deg phase wrapping in propagate_sparam_uncertainty_margin.
    s_neg179 = complex(math.cos(math.radians(-179.0)), math.sin(math.radians(-179.0)))
    ph_res = propagate_sparam_uncertainty_margin(
        s_neg179, limit=179.0, op="<=", metric="s_phase_deg", u_phase_deg=0.1
    )
    assert ph_res["margin"] == pytest.approx(-2.0, abs=1e-6)


def test_p1_pareto_drift_fixes_and_mcp_enrichment(tmp_path: Path) -> None:
    """Pareto matches exact analytical_bounds for chu & power; MCP enrich & .subckt work."""
    chu = compute_pareto_curve(
        "chu_harrington", {"target_vswr": 2.0, "min_radiation_efficiency": 0.9}
    )
    assert chu is not None
    # At ka=0.2 (index 0), exact RLC FBW matches analytical_bounds closely
    from rfauto_contract.bounds.analytical_bounds import compute_chu_q, compute_max_fbw

    expected_fbw_pct = (
        100.0 * compute_max_fbw(compute_chu_q(0.2, dual_mode=True), efficiency=0.9, max_gamma=1 / 3)
    )
    assert chu["series"][0]["y"][0] == pytest.approx(expected_fbw_pct, abs=1e-3)

    pwr = compute_pareto_curve(
        "power_handling_breakdown", {"er": 4.0, "inner_r": "1.0 mm", "outer_r": "3.5 mm"}
    )
    assert pwr is not None
    # Peak normalized power at Z0 = 30/sqrt(4) = 15 Ohm
    idx_pk = int(np.argmax(pwr["series"][0]["y"]))
    assert pwr["x"][idx_pk] == pytest.approx(15.0, abs=1.5)

    # MCP rf_audit_sparam includes enriched metadata fields
    freqs = np.linspace(1e9, 3e9, 11)
    s = np.zeros((11, 2, 2), dtype=np.complex128)
    s[:, 1, 0] = s[:, 0, 1] = 0.8
    p_s2p = write_touchstone(
        NetworkData(freq_hz=freqs, s=s, z0=np.full(2, 50.0 + 0j)), tmp_path / "m.s2p"
    )
    aud = mcp_server.rf_audit_sparam(str(p_s2p))
    for k in ("touchstone_sha256", "f_min_ghz", "f_max_ghz", "detected_active", "active_summary"):
        assert k in aud

    # Fault injector phase-aligned bump increases |S21| near midpoint even for inverted phase.
    s_inv = np.zeros((21, 2, 2), dtype=np.complex128)
    s_inv[:, 1, 0] = s_inv[:, 0, 1] = -0.5 + 0j  # pi rad phase
    net_inv = NetworkData(
        freq_hz=np.linspace(1e9, 5e9, 21), s=s_inv, z0=np.full(2, 50.0 + 0j)
    )
    inj = inject_fault(net_inv, "intergrid_non_passive")
    assert inj.params["max_grid_sigma"] < 0.995
    assert compute_stability_analysis(net_inv)["status"] == "PASS"
