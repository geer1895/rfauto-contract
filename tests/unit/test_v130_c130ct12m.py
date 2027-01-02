"""Comprehensive unit & regression tests for rfauto-contract v1.4.0 (C-130CT-12M)."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
from typer.testing import CliRunner

from rfauto_contract import __version__
from rfauto_contract.bounds.stability_circles import compute_stability_analysis
from rfauto_contract.checks.causality import analyze_bode_blaschke_phase, check_causality
from rfauto_contract.checks.filter_forensics import audit_filter_network
from rfauto_contract.checks.fixture_forensics import check_fixture_2x_thru, check_trl_kit
from rfauto_contract.checks.forensics import (
    check_bosma_noise_consistency,
    check_intergrid_passivity,
    check_passivity,
)
from rfauto_contract.checks.mask_assertions import evaluate_spec_rule
from rfauto_contract.checks.metrics import create_default_metric_registry
from rfauto_contract.checks.time_domain import compute_tdr_profile, compute_tdr_profiles_batch
from rfauto_contract.checks.undersampling import check_undersampling
from rfauto_contract.core.enums import CheckStatus
from rfauto_contract.core.models import (
    NetworkData,
    NoiseData,
    SpecRuleConfig,
)
from rfauto_contract.engine.runner import ContractRunner
from rfauto_contract.forensics.fault_injector import (
    SUPPORTED_FAULTS,
    inject_fault,
    write_touchstone_file,
)
from rfauto_contract.integrations import mcp_server
from rfauto_contract.integrations.cli import app
from rfauto_contract.io.rfpack import export_rfpack, load_rfpack
from rfauto_contract.io.touchstone21 import build_mixed_mode_transform
from rfauto_contract.services.diagnosis import diagnose_network

runner = CliRunner()


def _make_clean_2p(n_freqs: int = 81, delay_ps: float = 100.0) -> NetworkData:
    freqs = np.linspace(0.05e9, 10.0e9, n_freqs)
    tau = delay_ps * 1e-12
    s = np.zeros((n_freqs, 2, 2), dtype=np.complex128)
    thru = 0.88 * np.exp(-1j * 2.0 * math.pi * freqs * tau)
    s[:, 1, 0] = thru
    s[:, 0, 1] = thru
    s[:, 0, 0] = 0.05 * np.exp(-1j * 2.0 * math.pi * freqs * 0.5 * tau)
    s[:, 1, 1] = s[:, 0, 0]
    return NetworkData(
        freq_hz=freqs,
        s=s,
        z0=np.full(2, 50.0, dtype=np.complex128),
        name="clean_2p",
    )


def _make_cameron_filter_2p(
    *,
    f0_hz: float = 5.0e9,
    bw_hz: float = 0.5e9,
    n_freqs: int = 161,
    detune_shift: float = 0.0,
    loss_alpha: float = 0.02,
) -> NetworkData:
    """Synthesize an exact 4th-order Cameron N+2 transversal coupled-resonator BPF."""
    freqs = np.linspace(f0_hz - 1.5e9, f0_hz + 1.5e9, n_freqs)
    omega = (f0_hz / bw_hz) * (freqs / f0_hz - f0_hz / freqs)
    # Exact 4th-order 20 dB RL Chebyshev transversal prototype (Pozar Table 8.3).
    lam = np.array([-1.326796, -0.626335, 0.626335, 1.326796]) + detune_shift
    ms = np.array([0.414902, 0.603890, 0.603890, 0.414902])
    ml = np.array([-0.414924, 0.603885, -0.603885, 0.414924])
    m_mat = np.zeros((6, 6), dtype=np.float64)
    m_mat[0, 1:5] = m_mat[1:5, 0] = ms
    m_mat[5, 1:5] = m_mat[1:5, 5] = ml
    for idx_r in range(4):
        m_mat[idx_r + 1, idx_r + 1] = lam[idx_r]
    r_mat = np.zeros((6, 6), dtype=np.float64)
    r_mat[0, 0] = 1.0
    r_mat[5, 5] = 1.0
    w_mat = np.diag([0.0, 1.0, 1.0, 1.0, 1.0, 0.0])
    s = np.zeros((n_freqs, 2, 2), dtype=np.complex128)
    for k, w in enumerate(omega):
        a_inv = np.linalg.inv((1j * w + loss_alpha) * w_mat + 1j * m_mat + r_mat)
        s[k, 0, 0] = 1.0 - 2.0 * a_inv[0, 0]
        s[k, 1, 1] = 1.0 - 2.0 * a_inv[5, 5]
        s[k, 1, 0] = s[k, 0, 1] = -2.0 * a_inv[5, 0]
    return NetworkData(
        freq_hz=freqs,
        s=s,
        z0=np.full(2, 50.0, dtype=np.complex128),
        name="cameron_bpf_4",
    )


def test_v130_version_counts_and_dual_mirror_skill() -> None:
    assert __version__ == "1.10.0"
    assert len(SUPPORTED_FAULTS) == 9
    assert "intergrid_non_passive" in SUPPORTED_FAULTS
    m_reg = create_default_metric_registry()
    assert len(m_reg.list_metrics()) == 29
    assert m_reg.get("group_delay_aaa_ns") is not None
    assert m_reg.get("phase_linearity_deg") is not None
    root = Path(__file__).resolve().parents[2]
    s1 = (root / "skills" / "rfauto-contract" / "SKILL.md").read_bytes()
    s2 = (root / ".agents" / "skills" / "rfauto-contract" / "SKILL.md").read_bytes()
    assert hashlib.sha256(s1).hexdigest() == hashlib.sha256(s2).hexdigest()


def test_intergrid_hamiltonian_passivity_catches_9th_fault() -> None:
    clean = _make_clean_2p()
    assert check_passivity(clean).status == CheckStatus.PASS
    ig_clean = check_intergrid_passivity(clean)
    assert ig_clean.status == CheckStatus.PASS

    bad = inject_fault(clean, "intergrid_non_passive").network
    # Discrete grid check stays PASS — the violation hides strictly between samples!
    assert check_passivity(bad).status == CheckStatus.PASS
    ig_bad = check_intergrid_passivity(bad)
    assert ig_bad.status == CheckStatus.FAIL
    assert ig_bad.measured is not None and ig_bad.measured > 1.0

    # End-to-end diagnose catches it and surfaces HAMILTONIAN_INTERGRID_VIOLATION.
    rep = diagnose_network(bad, origin="em_simulation")
    codes = [c["code"] for c in rep.metadata["root_causes"]]
    assert "HAMILTONIAN_INTERGRID_VIOLATION" in codes


def test_undersampling_no_silent_clipping_above_1p2() -> None:
    clean = _make_clean_2p(n_freqs=61)
    s_mod = clean.s.copy()
    freqs = clean.freq_hz
    k = 30
    f_mid = 0.5 * (float(freqs[k]) + float(freqs[k + 1]))
    df = float(freqs[k + 1] - freqs[k])
    bump = 0.75 / (1.0 + 1j * 2.0 * (freqs - f_mid) / (0.35 * df))
    s_mod[:, 1, 0] = 0.8 * np.exp(-1j * 2.0 * math.pi * freqs * 100e-12) + bump * np.exp(
        -1j * 2.0 * math.pi * freqs * 100e-12
    )
    s_mod[:, 0, 1] = s_mod[:, 1, 0]
    res = check_undersampling(NetworkData(freq_hz=freqs, s=s_mod, z0=clean.z0))
    assert res.status == CheckStatus.WARN
    assert res.details["max_r_fine_mag"] > 1.2
    assert len(res.details["intergrid_blowup_pairs"]) >= 1


def test_noise_rothe_dahlke_psd_and_bosma_consistency() -> None:
    # Unphysical noise block violating Fmin_lin - 1 <= 4 * N (similar to ts_ex_18 row 2).
    bad_noise = NoiseData(
        freq_hz=np.array([18e9], dtype=np.float64),
        nfmin_db=np.array([2.7], dtype=np.float64),
        gamma_opt=np.array([0.46 * np.exp(1j * math.radians(-33.0))], dtype=np.complex128),
        rn_ohm=np.array([20.0], dtype=np.float64),
        z0_ohm=50.0,
    )
    issues = bad_noise.integrity_issues()
    assert any("Pospieszalski/Rothe-Dahlke PSD violation" in msg for msg in issues)

    # Bosma passive-noise theorem on a uniform 6 dB attenuator at T0:
    # MAG = 0.25 (-6.02 dB), so NFmin must be >= 6.02 dB.
    f = np.linspace(1e9, 5e9, 17)
    s = np.zeros((f.size, 2, 2), dtype=np.complex128)
    s[:, 1, 0] = s[:, 0, 1] = 0.5
    good_nf = NoiseData(
        freq_hz=np.array([2e9, 4e9]),
        nfmin_db=np.array([6.0206, 6.0206]),
        gamma_opt=np.array([0.0 + 0j, 0.0 + 0j]),
        rn_ohm=np.array([50.0, 50.0]),
        z0_ohm=50.0,
    )
    net_ok = NetworkData(freq_hz=f, s=s, z0=np.full(2, 50.0 + 0j), noise=good_nf)
    assert check_bosma_noise_consistency(net_ok, is_passive=True).status == CheckStatus.PASS

    too_cool_nf = NoiseData(
        freq_hz=np.array([2e9, 4e9]),
        nfmin_db=np.array([2.0, 2.0]),
        gamma_opt=np.array([0.0 + 0j, 0.0 + 0j]),
        rn_ohm=np.array([50.0, 50.0]),
        z0_ohm=50.0,
    )
    net_bad = NetworkData(freq_hz=f, s=s, z0=np.full(2, 50.0 + 0j), noise=too_cool_nf)
    assert check_bosma_noise_consistency(net_bad, is_passive=True).status == CheckStatus.FAIL


def test_2k_port_differential_mixed_mode_stability() -> None:
    f4 = np.linspace(1e9, 6e9, 31)
    m4 = build_mixed_mode_transform(["D1,2", "D3,4", "C1,2", "C3,4"], 4)
    s_mm = np.zeros((f4.size, 4, 4), dtype=np.complex128)
    # DD: unconditionally stable differential LNA (gain = 12 dB)
    s_mm[:, 0, 0] = 0.15
    s_mm[:, 1, 1] = 0.15
    s_mm[:, 1, 0] = 4.0
    s_mm[:, 0, 1] = 0.04
    # CC: attenuated passive common mode
    s_mm[:, 2, 2] = 0.2
    s_mm[:, 3, 3] = 0.2
    s_mm[:, 3, 2] = 0.3
    s_mm[:, 2, 3] = 0.3
    s_se = m4.conj().T[None, :, :] @ s_mm @ m4[None, :, :]
    net4 = NetworkData(freq_hz=f4, s=s_se, z0=np.full(4, 50.0 + 0j), name="diff_lna_4p")
    res = compute_stability_analysis(net4)
    assert res["method"] == "mixed_mode_2k_stability"
    assert res["mu_dd_min"] > 1.0
    assert res["mu_cc_min"] > 1.0
    assert res["cross_mode"]["decoupled_20db"] is True
    assert "nyquist_check" in res

    # Odd 3-port reports Nyquist diagnostic honestly.
    s3 = np.zeros((11, 3, 3), dtype=np.complex128)
    s3[:, 0, 1] = s3[:, 1, 0] = 0.5
    s3[:, 0, 2] = s3[:, 2, 0] = 0.5
    res3 = compute_stability_analysis(
        NetworkData(freq_hz=np.linspace(1e9, 3e9, 11), s=s3, z0=np.full(3, 50.0 + 0j))
    )
    assert res3["method"] == "multiport_strict_passivity_and_nyquist"
    assert res3["nyquist_check"]["spectral_radius_lt_1"] is True


def test_aaa_group_delay_phase_linearity_and_bode_blaschke() -> None:
    # Large delay (2.5 ns) wraps phase many times per step — AAA peels delay wrapping-free.
    freqs = np.linspace(0.05e9, 10.0e9, 101)
    tau = 2.5e-9
    s = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s[:, 1, 0] = s[:, 0, 1] = 0.9 * np.exp(-1j * 2.0 * math.pi * freqs * tau)
    net = NetworkData(freq_hz=freqs, s=s, z0=np.full(2, 50.0 + 0j))
    mask = np.ones(freqs.size, dtype=bool)
    r_gd = SpecRuleConfig(
        id="gd_aaa",
        metric="group_delay_aaa_ns",
        port_out=2,
        port_in=1,
        band=("0.5 GHz", "9.5 GHz"),
        op="<=",
        limit="3.0 ns",
    )
    out_gd = evaluate_spec_rule(net, r_gd)
    assert out_gd.status == CheckStatus.PASS
    assert out_gd.measured is not None and abs(out_gd.measured - 2.5) < 0.05

    r_pl = SpecRuleConfig(
        id="phase_lin",
        metric="phase_linearity_deg",
        port_out=2,
        port_in=1,
        band=("0.5 GHz", "9.5 GHz"),
        op="<=",
        limit="1.0 deg",
    )
    assert evaluate_spec_rule(net, r_pl).status == CheckStatus.PASS
    assert mask.any()

    # Bode-Blaschke excess-phase diagnostic inside causality check.
    bb = analyze_bode_blaschke_phase(freqs, s[:, 1, 0])
    assert bb["available"] is True
    assert bb["classification"] == "excess_transport_delay"
    assert float(bb["linear_excess_delay_ps"]) > 100.0  # type: ignore[arg-type]

    cau = check_causality(net)
    assert "bode_blaschke" in cau.details


def test_filter_forensics_t10_gate_cli_and_mcp(tmp_path: Path) -> None:
    # Well-matched exact 4th-order 20 dB RL Chebyshev BPF extracts N+2 matrix cleanly.
    bpf_good = _make_cameron_filter_2p(detune_shift=0.0, loss_alpha=0.01)
    res_good = audit_filter_network(bpf_good, f0_hz=5.0e9, bw_hz=0.5e9, n_order=4)
    assert res_good.details["min_passband_rl_db"] >= 18.0
    assert res_good.details["qu_estimate"] is not None
    assert res_good.details["cameron_extracted"] is True
    assert res_good.details["cameron"]["fit_rel_rmse"] < 1e-4
    m_mat = res_good.details["coupling_matrix"]
    assert len(m_mat) == 6 and len(m_mat[0]) == 6  # N+2 = 6x6
    rec_ms = sorted(abs(v) for v in m_mat[0][1:5])
    assert np.allclose(rec_ms, [0.414902, 0.414902, 0.603890, 0.603890], atol=1e-3)

    # Detuned/mismatched filter (RL < 8 dB) MUST abstain with OUT_OF_SCOPE (T-10 rule).
    bpf_bad = _make_cameron_filter_2p(detune_shift=1.2, loss_alpha=0.01)
    res_bad = audit_filter_network(bpf_bad, f0_hz=5.0e9, bw_hz=0.5e9)
    assert res_bad.status == CheckStatus.OUT_OF_SCOPE
    assert res_bad.details["reason_code"] == "FILTER_MISMATCHED_RL_LT_8DB"
    assert res_bad.details["coupling_matrix"] is None

    # CLI & 17th MCP tool
    p_bpf = write_touchstone_file(bpf_good, tmp_path / "bpf.s2p")
    cli_res = runner.invoke(
        app,
        [
            "filter-audit",
            str(p_bpf),
            "--f0-ghz",
            "5.0",
            "--bw-ghz",
            "0.5",
            "--order",
            "4",
            "--json",
        ],
    )
    assert cli_res.exit_code == 0, cli_res.output
    cli_doc = json.loads(cli_res.stdout)
    assert cli_doc["details"]["cameron_extracted"] is True

    mcp_res = mcp_server.rf_audit_filter(str(p_bpf), f0_hz=5.0e9, bw_hz=0.5e9, order=4)
    assert mcp_res["is_error"] is False
    assert mcp_res["details"]["cameron_extracted"] is True


def test_vna_12term_cli_4p_2x_thru_trl_kit_and_batched_tdr(tmp_path: Path) -> None:
    # 1. vna-12term CLI
    err_json = tmp_path / "err12.json"
    err_json.write_text(
        json.dumps(
            {
                "freqs_hz": [1e9, 2e9, 3e9],
                "error_terms": {
                    "e00": [0.01, 0.012, 0.015],
                    "e11": [0.05, 0.04, 0.06],
                    "e22": [0.05, 0.05, 0.04],
                },
                "trl_line_phase_deg": [60.0, 90.0, 120.0],
            }
        ),
        encoding="utf-8",
    )
    r_12 = runner.invoke(app, ["vna-12term", str(err_json), "--json"])
    assert r_12.exit_code == 0, r_12.output
    assert json.loads(r_12.stdout)["status"] == "PASS"

    # 2. 4-port differential 2x-thru (dense causal sweep)
    f4 = np.linspace(0.05e9, 10e9, 121)
    s4 = np.zeros((f4.size, 4, 4), dtype=np.complex128)
    thru = 0.92 * np.exp(-1j * 2.0 * math.pi * f4 * 80e-12)
    s4[:, 2, 0] = s4[:, 0, 2] = thru
    s4[:, 3, 1] = s4[:, 1, 3] = thru
    fx4 = check_fixture_2x_thru(NetworkData(freq_hz=f4, s=s4, z0=np.full(4, 50.0 + 0j)))
    assert fx4.status == CheckStatus.PASS, fx4.message
    assert fx4.details["mode"] == "4p_differential"

    # 3. TRL kit check (quarter-wave clean vs 180 deg singularity)
    f_trl = np.linspace(2.0e9, 4.0e9, 21)
    s_thru = np.zeros((f_trl.size, 2, 2), dtype=np.complex128)
    s_thru[:, 1, 0] = s_thru[:, 0, 1] = 0.99
    s_refl = np.zeros((f_trl.size, 1, 1), dtype=np.complex128)
    s_refl[:, 0, 0] = -0.98
    # 90 deg at 3 GHz => delay = 1/(4*3e9) = 83.33 ps (spans 60..120 deg, clean!)
    s_line_ok = np.zeros((f_trl.size, 2, 2), dtype=np.complex128)
    s_line_ok[:, 1, 0] = s_line_ok[:, 0, 1] = 0.97 * np.exp(-1j * 2 * math.pi * f_trl * 83.33e-12)
    nt = NetworkData(freq_hz=f_trl, s=s_thru, z0=np.full(2, 50.0 + 0j))
    nr = NetworkData(freq_hz=f_trl, s=s_refl, z0=np.array([50.0 + 0j]))
    nl_ok = NetworkData(freq_hz=f_trl, s=s_line_ok, z0=np.full(2, 50.0 + 0j))
    assert check_trl_kit(nt, nr, nl_ok).status == CheckStatus.PASS

    # Singularity at 3 GHz (180 deg => delay = 166.67 ps)
    s_line_bad = np.zeros((f_trl.size, 2, 2), dtype=np.complex128)
    s_line_bad[:, 1, 0] = s_line_bad[:, 0, 1] = 0.97 * np.exp(
        -1j * 2 * math.pi * f_trl * 166.67e-12
    )
    nl_bad = NetworkData(freq_hz=f_trl, s=s_line_bad, z0=np.full(2, 50.0 + 0j))
    r_trl_bad = check_trl_kit(nt, nr, nl_bad)
    assert r_trl_bad.status == CheckStatus.WARN
    assert r_trl_bad.details["classification"] == "TRL_PHASE_SINGULARITY"

    pt = write_touchstone_file(nt, tmp_path / "thru.s2p")
    pr = write_touchstone_file(nr, tmp_path / "refl.s1p")
    pl = write_touchstone_file(nl_ok, tmp_path / "line.s2p")
    cli_trl = runner.invoke(app, ["trl-kit", str(pt), str(pr), str(pl), "--json"])
    assert cli_trl.exit_code == 0, cli_trl.output

    # 4. Batched TDR matches scalar TDR exactly across all ports.
    net4 = NetworkData(freq_hz=f4, s=s4, z0=np.full(4, 50.0 + 0j))
    batched = compute_tdr_profiles_batch(net4, z_ref=50.0)
    assert len(batched) == 4
    for p_idx in range(1, 5):
        scalar = compute_tdr_profile(net4, port=p_idx, z_ref=50.0)
        assert np.allclose(batched[p_idx - 1].z_ohm, scalar.z_ohm, atol=1e-10)


def test_rfpack_full_keys_and_thermodynamic_checks(tmp_path: Path) -> None:
    clean = _make_clean_2p()
    p_ts = write_touchstone_file(clean, tmp_path / "nom.s2p")

    # Good bundle with all 4 new keys + enhanced farfield
    z_ok = export_rfpack(
        tmp_path / "ok.rfpack.zip",
        p_ts,
        poynting_audit={"passed": True, "max_rel_err": 1e-4},
        hb_receipt={
            "pae_pct": 52.0,
            "drain_eff_pct": 64.0,
            "p_dc_w": 10.0,
            "p_in_w": 0.5,
            "p_out_w": 5.7,
            "t_j_c": 110.0,
            "t_j_max_c": 175.0,
        },
        load_pull_receipt={
            "max_pae_pct": 58.0,
            "opt_gamma_mag": 0.65,
            "max_pout_dbm": 37.5,
            "converged": True,
        },
        layout_ports={"ports": [{"id": "P1", "z0_ohm": 50.0}, {"id": "P2", "z0_ohm": 50.0}]},
        farfield={
            "radiation_efficiency": 0.90,
            "total_efficiency": 0.85,
            "front_to_back_db": 18.0,
        },
    )
    loaded = load_rfpack(z_ok)
    assert loaded["manifest"]["schema_version"] == "1.0"
    for k in ("poynting_audit", "hb_receipt", "load_pull_receipt", "layout_ports", "farfield"):
        assert k in loaded["payloads"]
    rep_ok = ContractRunner().run_rfpack(z_ok)
    assert rep_ok.exit_code == 0

    # Bad thermodynamic bundle triggers HARD_VIOLATION (exit_code == 2)
    z_bad = export_rfpack(
        tmp_path / "bad.rfpack.zip",
        p_ts,
        hb_receipt={
            "pae_pct": 112.0,
            "p_dc_w": 5.0,
            "p_in_w": 1.0,
            "p_out_w": 8.0,
            "t_j_c": 220.0,
            "t_j_max_c": 175.0,
        },
        load_pull_receipt={"opt_gamma_mag": 1.08},
        poynting_audit={"passed": False, "max_rel_err": 0.25},
        layout_ports={"ports": [{"id": "P1", "z0_ohm": -50.0}, {"id": "P1", "z0_ohm": 50.0}]},
        farfield={"radiation_efficiency": 0.80, "total_efficiency": 0.95},
    )
    rep_bad = ContractRunner().run_rfpack(z_bad)
    assert rep_bad.exit_code == 2
    by_id = {r.rule_id: r for r in rep_bad.results}
    for rid in (
        "rfpack.hb_receipt",
        "rfpack.load_pull_receipt",
        "rfpack.poynting_audit",
        "rfpack.layout_ports",
        "rfpack.farfield",
    ):
        assert by_id[rid].status == CheckStatus.FAIL


def test_rfpack_canonical_rfauto_helm_nested_receipt_schemas(tmp_path: Path) -> None:
    """Verify real rfauto-helm nested hb/load_pull/poynting receipt schemas are audited."""
    clean = _make_clean_2p()
    p_ts = write_touchstone_file(clean, tmp_path / "nom.s2p")

    # 1. Valid canonical rfauto-helm shapes -> exit_code == 0, all PASS.
    z_ok = export_rfpack(
        tmp_path / "helm_ok.rfpack.zip",
        p_ts,
        poynting_audit={
            "passed": True,
            "max_power_balance_residual": 1.2e-4,
            "max_s_singular_value": 0.998,
            "pml_wall_leakage_ratio": 0.002,
        },
        hb_receipt={
            "converged": True,
            "metrics": {
                "p_in_dbm": 20.0,  # 0.1 W
                "p_out_dbm": 34.77,  # ~3.0 W
                "gain_db": 14.77,
                "pae_pct": 58.0,
                "p_dc_w": 5.0,  # supply = 5.1 W >= 3.0 W
                "t_j_c": 115.0,
                "delta_t_k": 88.0,
                "rth_k_per_w": 25.0,
                "t_amb_c": 27.0,
            },
        },
        load_pull_receipt={
            "gamma_max": 0.85,
            "n_points": 25,
            "n_converged": 25,
            "opt_pae": {
                "gamma_re": 0.5,
                "gamma_im": 0.4,
                "z_re_ohm": 65.0,
                "z_im_ohm": 45.0,
                "pae_pct": 61.5,
                "p_out_dbm": 35.1,
                "gain_db": 15.1,
                "t_j_c": 120.0,
            },
            "opt_pout": {
                "gamma_re": 0.4,
                "gamma_im": 0.3,
                "z_re_ohm": 60.0,
                "z_im_ohm": 32.0,
                "pae_pct": 56.0,
                "p_out_dbm": 36.2,
                "gain_db": 16.2,
                "t_j_c": 135.0,
            },
            "thermal_summary": {"t_j_max_c": 135.0},
        },
    )
    rep_ok = ContractRunner().run_rfpack(z_ok)
    assert rep_ok.exit_code == 0
    by_ok = {r.rule_id: r for r in rep_ok.results}
    for rid in ("rfpack.poynting_audit", "rfpack.hb_receipt", "rfpack.load_pull_receipt"):
        assert by_ok[rid].status == CheckStatus.PASS

    # 2. Unphysical canonical nested shapes -> HARD_VIOLATION (exit_code == 2).
    z_bad = export_rfpack(
        tmp_path / "helm_bad.rfpack.zip",
        p_ts,
        poynting_audit={
            "max_power_balance_residual": 0.12,
            "max_s_singular_value": 1.05,
            "pml_wall_leakage_ratio": 0.40,
        },
        hb_receipt={
            "converged": False,
            "metrics": {
                "p_in_dbm": 20.0,  # 0.1 W
                "p_out_dbm": 40.0,  # 10.0 W > 2.0 + 0.1 W supply!
                "pae_pct": 118.0,
                "p_dc_w": 2.0,
                "t_j_c": -300.0,
            },
        },
        load_pull_receipt={
            "gamma_max": 1.05,
            "n_points": 25,
            "n_converged": 19,
            "opt_pae": {
                "gamma_re": 0.8,
                "gamma_im": 0.7,  # |Gamma| = 1.063 >= 1.0
                "pae_pct": 109.0,
                "p_out_dbm": 34.0,
                "t_j_c": -290.0,
            },
            "opt_pout": {
                "gamma_re": 0.3,
                "gamma_im": 0.2,
                "pae_pct": -5.0,
                "p_out_dbm": 33.0,
                "t_j_c": 215.0,
            },
        },
    )
    rep_bad = ContractRunner().run_rfpack(z_bad)
    assert rep_bad.exit_code == 2
    by_bad = {r.rule_id: r for r in rep_bad.results}
    for rid in ("rfpack.poynting_audit", "rfpack.hb_receipt", "rfpack.load_pull_receipt"):
        assert by_bad[rid].status == CheckStatus.FAIL
