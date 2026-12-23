"""Wave W10 tests: B47-B52 SymPy bounds, nonlinear X-parameter (.xnp) & Load-Pull forensics."""

from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path

import numpy as np
import pytest
import sympy as sp

from rfauto_contract import __version__
from rfauto_contract.bounds.pa_phase_isac import (
    ChireixOutphasingRule,
    HajimiriLeeIsfRule,
    IsacAngleSensingCommRule,
    PaFiniteKneeRule,
    PllIntegratedJitterRule,
    RadarIsacRangeDopplerCrlbRule,
    compute_chireix_efficiency,
    compute_hajimiri_lee_pn_dbc_hz,
    compute_pa_finite_knee_efficiency,
    compute_pll_integrated_jitter_s,
    compute_radar_crlb,
    compute_ula_angle_crlb_rad,
)
from rfauto_contract.checks.xparam_forensics import (
    check_loadpull_dataset,
    check_xparam_dataset,
)
from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import ContractSpec, DeviceCapabilities, NetworkData
from rfauto_contract.engine.runner import ContractRunner
from rfauto_contract.io import (
    XParamLoadError,
    export_rfpack,
    load_loadpull,
    load_xnp,
    write_touchstone,
)
from rfauto_contract.services.catalog import RuleCatalogService

REPO_ROOT = Path(__file__).resolve().parents[2]
_WIN_DRIVE_RE = re.compile(r"[A-Za-z]:\\")


def test_w10_bounds_b47_to_b52_sympy_and_hard_violations() -> None:
    cat = RuleCatalogService().summary()
    assert cat["bounds_count"] == 62
    assert cat["core_rf_count"] == 52
    assert cat["rf_system_count"] == 10
    assert cat["metrics_count"] == 26

    spec = ContractSpec(
        name="b47_b52_test",
        device=DeviceCapabilities(passive=False, reciprocal=False, num_ports=2),
    )
    base = Path.cwd()

    # SymPy exact verification of Class-F N=3 (9*pi/32) & N=5 (75*pi/256)
    vk_s = sp.symbols("vk", real=True)
    eta_f3_sym = float(sp.N(((9 * sp.pi) / 32) * (1 - vk_s)).subs(vk_s, 0.1))
    eta_f5_sym = float(sp.N(((75 * sp.pi) / 256) * (1 - vk_s)).subs(vk_s, 0.0))
    eta_f3_num = compute_pa_finite_knee_efficiency("class_f", vk_over_vdd=0.1, harmonic_order=3)
    eta_f5_num = compute_pa_finite_knee_efficiency("class_f", vk_over_vdd=0.0, harmonic_order=5)
    eta_e_num = compute_pa_finite_knee_efficiency("class_e", vk_over_vdd=0.0, ron_over_rl=0.1)
    assert abs(eta_f3_num - eta_f3_sym) < 1e-13
    assert abs(eta_f5_num - eta_f5_sym) < 1e-13
    assert abs(eta_e_num - 1.0 / 1.1365) < 1e-12

    # B47: OOS, PASS, and > 100% HARD_VIOLATION (exit_code == 2 via ContractRunner)
    assert PaFiniteKneeRule().evaluate(spec, {}, base).status == CheckStatus.OUT_OF_SCOPE
    assert (
        PaFiniteKneeRule()
        .evaluate(
            spec,
            {"pa_class": "class_f", "vk_over_vdd": 0.1, "claimed_efficiency": 0.70},
            base,
        )
        .status
        == CheckStatus.PASS
    )
    spec_bad = ContractSpec(
        name="b47_hard",
        device=DeviceCapabilities(passive=False, reciprocal=False, num_ports=2),
        bounds={"pa_finite_knee_class_f_e_j": {"pa_class": "class_f", "claimed_efficiency": 1.05}},
    )
    rep_bad = ContractRunner().run_in_memory(spec_bad, bounds_only=True)
    assert rep_bad.overall_status == CheckStatus.FAIL and rep_bad.exit_code == 2

    # B48 Chireix outphasing efficiency improves with compensation angle at 6 dB OBO
    assert ChireixOutphasingRule().evaluate(spec, {}, base).status == CheckStatus.OUT_OF_SCOPE
    e_uncomp = compute_chireix_efficiency(6.0, theta_comp_deg=0.0)
    e_comp = compute_chireix_efficiency(6.0, theta_comp_deg=35.0)
    assert e_comp > e_uncomp
    assert (
        ChireixOutphasingRule()
        .evaluate(
            spec,
            {"obo_db": 6.0, "theta_comp_deg": 35.0, "claimed_efficiency": e_comp - 0.05},
            base,
        )
        .status
        == CheckStatus.PASS
    )

    # B49 Hajimiri-Lee ISF phase noise
    assert HajimiriLeeIsfRule().evaluate(spec, {}, base).status == CheckStatus.OUT_OF_SCOPE
    pn_floor, f_1f3 = compute_hajimiri_lee_pn_dbc_hz(
        1e6, 0.5, 1e-12, 1e-22, c0_dc=0.1, f_flicker_hz=1e5
    )
    assert pn_floor < -100.0 and f_1f3 > 0.0
    assert (
        HajimiriLeeIsfRule()
        .evaluate(
            spec,
            {
                "offset": "1 MHz",
                "gamma_rms": 0.5,
                "q_max_c": 1e-12,
                "i_n2_a2_per_hz": 1e-22,
                "target_pn_dbc_hz": pn_floor + 5.0,
            },
            base,
        )
        .status
        == CheckStatus.PASS
    )

    # B50 PLL integrated jitter
    assert PllIntegratedJitterRule().evaluate(spec, {}, base).status == CheckStatus.OUT_OF_SCOPE
    jit_s = compute_pll_integrated_jitter_s(10e9, 1e4, 1e7, -100.0, 5e5, -115.0)
    assert 1e-15 < jit_s < 1e-11
    assert (
        PllIntegratedJitterRule()
        .evaluate(
            spec,
            {
                "f_carrier": "10 GHz",
                "f_low": "10 kHz",
                "f_high": "10 MHz",
                "inband_pn_dbc_hz": -100.0,
                "loop_bw": "500 kHz",
                "vco_pn_1mhz_dbc_hz": -115.0,
                "max_jitter": f"{jit_s * 1e15 * 2.0:.2f} fs",
            },
            base,
        )
        .status
        == CheckStatus.PASS
    )

    # B51 Radar / ISAC range & Doppler CRLB (SymPy cross-check)
    assert (
        RadarIsacRangeDopplerCrlbRule().evaluate(spec, {}, base).status == CheckStatus.OUT_OF_SCOPE
    )
    bw_s, snr_s, c_s = sp.symbols("B snr c", positive=True)
    sig_r_expr = c_s / (2 * (sp.pi * bw_s / sp.sqrt(3)) * sp.sqrt(2 * snr_s))
    sig_r_sym = float(sp.N(sig_r_expr).subs({bw_s: 1e8, snr_s: 100.0, c_s: 299_792_458.0}))
    sig_r, sig_v = compute_radar_crlb(1e8, 1e-3, 77e9, 100.0)
    assert abs(sig_r - sig_r_sym) < 1e-12 and sig_v > 0.0

    # B52 ISAC angle CRLB & comm tradeoff
    assert IsacAngleSensingCommRule().evaluate(spec, {}, base).status == CheckStatus.OUT_OF_SCOPE
    ang_rad = compute_ula_angle_crlb_rad(8, 5e-3, 28e9, 15.0, theta_deg=0.0)
    assert math.degrees(ang_rad) > 0.0
    assert (
        IsacAngleSensingCommRule()
        .evaluate(
            spec,
            {
                "n_ant": 8,
                "element_spacing": "5 mm",
                "freq": "28 GHz",
                "snr_db": 15.0,
                "alpha_comm": 0.5,
                "bandwidth": "100 MHz",
                "target_angle_std_deg": 5.0,
            },
            base,
        )
        .status
        == CheckStatus.PASS
    )


def test_w10_xparam_xnp_loadpull_and_rfpack_v3(tmp_path: Path) -> None:
    # Valid active PA .xnp with P_in=0.1 W, P_DC=2.0 W, P_out=1.2 W
    xnp_ok = """! Demo X-parameter file
# GHz R 50
VAR P_DC = 2.0
BEGIN XParamData
FREQ 3.5e9
A 1 1 0.316227766 0.0
B 2 1 1.095445115 0.0
B 2 2 0.1 0.0
XS 21,11 1.5 0.1
XT 21,11 0.01 0.0
END
"""
    p_xnp = tmp_path / "pa_demo.xnp"
    p_xnp.write_text(xnp_ok, encoding="utf-8")
    sha_before = hashlib.sha256(p_xnp.read_bytes()).hexdigest()
    ds = load_xnp(p_xnp)
    assert hashlib.sha256(p_xnp.read_bytes()).hexdigest() == sha_before
    assert ds.source_sha256 == sha_before
    res_ok = check_xparam_dataset(ds)
    assert res_ok.status == CheckStatus.PASS

    # Non-conservative .xnp (P_out > P_in + P_DC) -> HARD_VIOLATION
    p_xnp_bad = tmp_path / "pa_bad.xnp"
    p_xnp_bad.write_text(
        xnp_ok.replace("B 2 1 1.095445115 0.0", "B 2 1 2.5 0.0"), encoding="utf-8"
    )
    res_bad = check_xparam_dataset(load_xnp(p_xnp_bad))
    assert res_bad.tier == VerdictTier.HARD_VIOLATION and res_bad.status == CheckStatus.FAIL

    with pytest.raises(XParamLoadError):
        load_xnp(tmp_path / "missing.xnp")

    # Load-Pull: valid passive, passive |Gamma_L| > 1 HARD_VIOLATION, active WARN
    lp_csv = """# gamma_re, gamma_im, p_in_w, p_out_w, p_dc_w, p_refl_w
0.20, 0.10, 0.10, 1.10, 2.00, 0.05
0.30, -0.15, 0.10, 1.25, 2.00, 0.02
"""
    p_lp = tmp_path / "lp.lp"
    p_lp.write_text(lp_csv, encoding="utf-8")
    r_lp_ok = check_loadpull_dataset(load_loadpull(p_lp, passive_tuner=True))
    assert r_lp_ok.status == CheckStatus.PASS

    p_lp_bad = tmp_path / "lp_bad.lp"
    p_lp_bad.write_text(
        "1.15, 0.0, 0.10, 1.0, 2.0, 0.0\n", encoding="utf-8"
    )
    r_pas_bad = check_loadpull_dataset(load_loadpull(p_lp_bad, passive_tuner=True))
    assert r_pas_bad.tier == VerdictTier.HARD_VIOLATION and r_pas_bad.status == CheckStatus.FAIL
    r_act_warn = check_loadpull_dataset(load_loadpull(p_lp_bad, passive_tuner=False))
    assert r_act_warn.status == CheckStatus.WARN

    # .rfpack.zip v3 xparam_nonlinear payload -> exit_code == 2 when energy conservation violated
    freqs = np.linspace(2.0e9, 4.0e9, 21)
    s_ok = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s_ok[:, 1, 0] = s_ok[:, 0, 1] = 0.9
    ts_p = write_touchstone(
        NetworkData(freq_hz=freqs, s=s_ok, z0=np.array([50.0, 50.0]), name="dut"),
        tmp_path / "dut.s2p",
    )
    z_ok = export_rfpack(
        tmp_path / "xp_ok.rfpack.zip",
        ts_p,
        xparam_nonlinear={"p_in_w": 0.1, "p_dc_w": 2.0, "p_out_w": 1.2, "p_refl_w": 0.1},
    )
    assert ContractRunner().run_rfpack(z_ok).exit_code == 0

    z_bad = export_rfpack(
        tmp_path / "xp_bad.rfpack.zip",
        ts_p,
        xparam_nonlinear={"p_in_w": 0.1, "p_dc_w": 1.0, "p_out_w": 2.5, "p_refl_w": 0.2},
    )
    rep_xp_bad = ContractRunner().run_rfpack(z_bad)
    assert rep_xp_bad.exit_code == 2
    assert any(
        r.rule_id == "rfpack.xparam_nonlinear" and r.tier == VerdictTier.HARD_VIOLATION
        for r in rep_xp_bad.results
    )


def test_w10_version_skill_mirrors_and_hygiene() -> None:
    assert __version__ == "3.0.0rc1"
    s1 = (REPO_ROOT / "skills/rfauto-contract/SKILL.md").read_bytes()
    s2 = (REPO_ROOT / ".agents/skills/rfauto-contract/SKILL.md").read_bytes()
    assert s1 == s2

    for rel in (
        "src/rfauto_contract/bounds/pa_phase_isac.py",
        "src/rfauto_contract/io/xparam_xnp.py",
        "src/rfauto_contract/checks/xparam_forensics.py",
        "tests/unit/test_w10_b47_b52_xparam.py",
    ):
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert _WIN_DRIVE_RE.search(txt) is None, f"Windows drive path leaked in {rel}"
