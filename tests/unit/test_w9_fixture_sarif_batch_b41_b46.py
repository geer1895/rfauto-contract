"""Wave W9 tests: IEEE 370 1x-Reflect/4N/12-term, SARIF, batch pool, B41-B46 & UI polish."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pytest
import sympy as sp

from rfauto_contract import __version__
from rfauto_contract.bounds.array_mimo_ruze import (
    ArrayScanBlindnessFloquetRule,
    HannanElementGainRule,
    MimoEcc3dPatternRule,
    MimoMegTrpConservationRule,
    RuzeSurfaceErrorLossRule,
    WheelerGratingLobeRule,
    compute_hannan_element_gain_dbi,
    compute_mimo_ecc_from_patterns,
    compute_ruze_gain_loss_db,
    compute_ruze_max_sigma_rms_m,
    compute_wheeler_grating_free_spacing_m,
    solve_tm0_surface_wave_beta_k0,
)
from rfauto_contract.checks.fixture_forensics import (
    check_fixture_1x_reflect,
    check_fixture_4n,
    check_vna_12term_error_box,
)
from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import (
    CheckResult,
    ContractReport,
    ContractSpec,
    DeviceCapabilities,
    NetworkData,
)
from rfauto_contract.engine.batch import batch_diagnose_dir
from rfauto_contract.io.touchstone import write_touchstone
from rfauto_contract.io.touchstone21 import build_mixed_mode_transform
from rfauto_contract.reporters.sarif_reporter import SarifReporter
from rfauto_contract.services.catalog import RuleCatalogService

REPO_ROOT = Path(__file__).resolve().parents[2]
_WIN_DRIVE_RE = re.compile(r"[A-Za-z]:\\")


def test_w9_ieee370_1x_reflect_open_short_and_non_passive() -> None:
    freqs = np.linspace(0.5e9, 20.0e9, 101)
    tau_rt = 120e-12
    loss_lin = 0.90  # ~0.46 dB one-way loss
    s11_open = loss_lin * np.exp(-1j * 2.0 * math.pi * freqs * tau_rt)
    net_open = NetworkData(
        freq_hz=freqs, s=s11_open[:, None, None], z0=np.array([50.0 + 0j]), name="open_1x"
    )
    res_open = check_fixture_1x_reflect(net_open, fixture_kind="open")
    assert res_open.status == CheckStatus.PASS
    assert res_open.details["detected_kind"] == "open"
    assert abs(res_open.details["round_trip_delay_ps"] - 120.0) < 1.0

    # Short fixture with phase sign mismatch checked as "open" must warn honestly.
    net_short = NetworkData(
        freq_hz=freqs, s=(-s11_open)[:, None, None], z0=np.array([50.0 + 0j]), name="short_1x"
    )
    res_short = check_fixture_1x_reflect(net_short, fixture_kind="short")
    assert res_short.status == CheckStatus.PASS
    res_mismatch = check_fixture_1x_reflect(net_short, fixture_kind="open")
    assert res_mismatch.status == CheckStatus.WARN
    assert res_mismatch.details["classification"] == "FIXTURE_PHASE_SIGN_MISMATCH"

    # Non-passive 1x-Reflect triggers HARD_VIOLATION (zero silent clamping).
    net_bad = NetworkData(
        freq_hz=freqs,
        s=(1.15 * s11_open)[:, None, None],
        z0=np.array([50.0 + 0j]),
        name="bad_1x",
    )
    res_bad = check_fixture_1x_reflect(net_bad)
    assert res_bad.tier == VerdictTier.HARD_VIOLATION
    assert res_bad.status == CheckStatus.FAIL


def test_w9_ieee370_4n_and_vna_12term_error_box() -> None:
    freqs = np.linspace(1.0e9, 20.0e9, 61)
    tau = 100e-12
    skew = 25e-12
    s_se = np.zeros((freqs.size, 4, 4), dtype=np.complex128)
    t13 = 0.88 * np.exp(-1j * 2.0 * math.pi * freqs * tau)
    t24_clean = t13
    s_se[:, 2, 0] = s_se[:, 0, 2] = t13
    s_se[:, 3, 1] = s_se[:, 1, 3] = t24_clean
    net_4n_ok = NetworkData(freq_hz=freqs, s=s_se, z0=np.full(4, 50.0 + 0j), name="4n_ok")
    res_ok = check_fixture_4n(net_4n_ok)
    assert res_ok.status == CheckStatus.PASS
    assert res_ok.details["intra_pair_skew_ps"] < 0.1

    # Skewed differential pair triggers mode conversion & intra-pair skew warning.
    s_skew = s_se.copy()
    t24_skew = 0.88 * np.exp(-1j * 2.0 * math.pi * freqs * (tau + skew))
    s_skew[:, 3, 1] = s_skew[:, 1, 3] = t24_skew
    net_4n_skew = NetworkData(freq_hz=freqs, s=s_skew, z0=np.full(4, 50.0 + 0j), name="4n_skew")
    res_skew = check_fixture_4n(net_4n_skew, scd21_limit_db=-20.0, skew_limit_ps=10.0)
    assert res_skew.status == CheckStatus.WARN
    assert abs(res_skew.details["intra_pair_skew_ps"] - 25.0) < 1.0
    # Verify exact unitary mixed-mode orthogonality reused cleanly.
    m_mat = build_mixed_mode_transform(["D1,2", "D3,4", "C1,2", "C3,4"], 4)
    assert float(np.linalg.norm(m_mat.conj().T @ m_mat - np.eye(4), ord="fro")) < 1e-14

    # 12-term VNA error box: clean, TRL singularity warning, non-passive hard violation, OOS.
    assert check_vna_12term_error_box({}).status == CheckStatus.OUT_OF_SCOPE
    clean_terms = {
        "e00": np.full(freqs.size, 0.01),
        "e11": np.full(freqs.size, 0.05),
        "e22": np.full(freqs.size, 0.05),
        "e30": np.full(freqs.size, 1e-4),
        "e10e01": np.full(freqs.size, 0.98),
        "e10e32": np.full(freqs.size, 0.97),
    }
    assert check_vna_12term_error_box(clean_terms, freqs_hz=freqs).status == CheckStatus.PASS
    res_trl = check_vna_12term_error_box(
        clean_terms, freqs_hz=freqs, trl_line_phase_deg=[10.0, 90.0, 175.0]
    )
    assert res_trl.status == CheckStatus.WARN
    assert res_trl.details["classification"] == "TRL_PHASE_SINGULARITY"
    assert res_trl.details["trl_singular_count"] == 2
    bad_terms = dict(clean_terms, e11=np.full(freqs.size, 1.08))
    res_eb_bad = check_vna_12term_error_box(bad_terms, freqs_hz=freqs)
    assert res_eb_bad.tier == VerdictTier.HARD_VIOLATION
    assert res_eb_bad.status == CheckStatus.FAIL


def test_w9_sarif_locations_and_deterministic_fingerprints() -> None:
    sample_artifact = "/".join(["workspace", "runs", "dut_filter.s2p"])
    rep = ContractReport(
        contract_name="sarif_w9_test",
        overall_status=CheckStatus.FAIL,
        exit_code=1,
        metadata={"artifact_path": f"/{sample_artifact}"},
        results=[
            CheckResult(
                rule_id="bounds.ruze_surface_error_loss",
                category="bound",
                tier=VerdictTier.CONDITIONAL_BOUND,
                status=CheckStatus.FAIL,
                measured=1.2,
                limit=0.5,
                margin=-0.7,
                worst_freq_hz=10.0e9,
                message="Ruze loss exceeded budget.",
            )
        ],
    )
    out1 = SarifReporter().render(rep)
    out2 = SarifReporter().render(rep)
    assert out1 == out2
    doc = json.loads(out1)
    r0 = doc["runs"][0]["results"][0]
    uri = r0["locations"][0]["physicalLocation"]["artifactLocation"]["uri"]
    assert not uri.startswith("/")
    assert _WIN_DRIVE_RE.search(uri) is None
    assert "partialFingerprints" in r0
    assert len(r0["partialFingerprints"]["primaryLocationLineHash"]) == 64
    assert len(r0["partialFingerprints"]["rfautoContractRuleHash/v1"]) == 64
    assert r0["locations"][0]["logicalLocations"][0]["kind"] == "rf-rule"


def test_w9_batch_process_pool_matches_serial(tmp_path: Path) -> None:
    freqs = np.linspace(2.0e9, 4.0e9, 31)
    s_ok = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s_ok[:, 1, 0] = s_ok[:, 0, 1] = 0.9 * np.exp(-1j * 2.0 * math.pi * freqs * 100e-12)
    for i in range(4):
        write_touchstone(
            NetworkData(freq_hz=freqs, s=s_ok, z0=np.array([50.0, 50.0]), name=f"dut_{i}"),
            tmp_path / f"dut_{i}.s2p",
        )
    cache_dir = tmp_path / ".rfauto_contract_cache"
    res_serial = batch_diagnose_dir(
        tmp_path, workers=1, use_cache=False, cache_dir=cache_dir, executor="thread"
    )
    res_proc = batch_diagnose_dir(
        tmp_path, workers=2, use_cache=True, cache_dir=cache_dir, executor="process"
    )
    assert res_serial["executor_used"] == "serial"
    assert res_proc["executor_used"] == "process"
    assert res_proc["parsed_ok"] == 4
    assert res_proc["items"] == res_serial["items"]
    # Second pass hits parent-owned cache cleanly.
    res_cached = batch_diagnose_dir(
        tmp_path, workers=2, use_cache=True, cache_dir=cache_dir, executor="process"
    )
    assert res_cached["items"] == res_serial["items"]
    with pytest.raises(ValueError):
        batch_diagnose_dir(tmp_path, executor="invalid_mode")


def test_w9_bounds_b41_to_b46_sympy_and_hard_violations() -> None:
    spec = ContractSpec(
        name="b41_b46_test",
        device=DeviceCapabilities(passive=True, reciprocal=True, num_ports=2),
    )
    base = Path.cwd()
    # Catalog invariants: 46 total = 36 core_rf + 10 rf_system, 26 metrics.
    cat = RuleCatalogService().summary()
    assert cat["bounds_count"] == 62
    assert cat["core_rf_count"] == 52
    assert cat["rf_system_count"] == 10
    assert cat["metrics_count"] == 26

    # SymPy exact verification of Ruze loss constant: -10 / ln(10) * (4*pi)^2 = -685.810357
    sig_s, lam_s = sp.symbols("sigma lam", positive=True)
    ruze_sym = -10 * sp.log(sp.exp((4 * sp.pi * sig_s / lam_s) ** 2), 10)
    ruze_coeff = float(sp.N(ruze_sym.subs({sig_s: 1, lam_s: 1})))
    assert abs(ruze_coeff - (-685.8103567937851)) < 1e-9
    lam_10g = 299_792_458.0 / 10e9
    assert abs(compute_ruze_gain_loss_db(0.01 * lam_10g, 10e9) - ruze_coeff * 1e-4) < 1e-9
    s_max = compute_ruze_max_sigma_rms_m(0.5, 10e9)
    assert abs(abs(compute_ruze_gain_loss_db(s_max, 10e9)) - 0.5) < 1e-12

    # B41 Hannan
    assert HannanElementGainRule().evaluate(spec, {}, base).status == CheckStatus.OUT_OF_SCOPE
    g_max = compute_hannan_element_gain_dbi(2.25e-4, 10e9, scan_angle_deg=0.0)
    assert (
        HannanElementGainRule()
        .evaluate(
            spec,
            {"cell_area_m2": 2.25e-4, "freq": "10 GHz", "claimed_element_gain_dbi": g_max - 1.0},
            base,
        )
        .status
        == CheckStatus.PASS
    )
    assert (
        HannanElementGainRule()
        .evaluate(
            spec,
            {
                "cell_area_m2": 2.25e-4,
                "freq": "10 GHz",
                "claimed_element_gain_dbi": 0.0,
                "element_efficiency": 1.2,
            },
            base,
        )
        .tier
        == VerdictTier.HARD_VIOLATION
    )

    # B42 Wheeler
    assert WheelerGratingLobeRule().evaluate(spec, {}, base).status == CheckStatus.OUT_OF_SCOPE
    d_rect = compute_wheeler_grating_free_spacing_m(10e9, 60.0, lattice="rectangular")
    d_tri = compute_wheeler_grating_free_spacing_m(10e9, 60.0, lattice="triangular")
    assert d_tri > d_rect
    assert (
        WheelerGratingLobeRule()
        .evaluate(
            spec,
            {"element_spacing": "25 mm", "f_max": "10 GHz", "max_scan_deg": 60.0},
            base,
        )
        .status
        == CheckStatus.FAIL
    )

    # B43 Floquet TM0 scan blindness (exact air decay constant w = sqrt(v^2 - u^2))
    assert (
        ArrayScanBlindnessFloquetRule().evaluate(spec, {}, base).status == CheckStatus.OUT_OF_SCOPE
    )
    b_thin = solve_tm0_surface_wave_beta_k0(10e9, 0.1e-3, 10.2)
    b_mid = solve_tm0_surface_wave_beta_k0(10e9, 2.2e-3, 10.2)
    b_thick = solve_tm0_surface_wave_beta_k0(10e9, 10.0e-3, 10.2)
    assert 1.0 < b_thin < 1.01 < b_mid < b_thick < math.sqrt(10.2)
    assert abs(b_mid - 1.451605) < 1e-4

    # Cross-verified against 3D p=2 full-wave Floquet FEM (theta_blind ~ 33.162 deg)
    base_cfg = {
        "freq": "10 GHz",
        "dx": "15 mm",
        "dy": "4 mm",
        "er": 10.2,
        "substrate_thickness": "2.2 mm",
        "phi_deg": 0.0,
        "blindness_tol": 0.05,
    }
    r_safe = ArrayScanBlindnessFloquetRule().evaluate(
        spec, {**base_cfg, "max_scan_deg": 25.0}, base
    )
    assert r_safe.status == CheckStatus.PASS
    r_blind = ArrayScanBlindnessFloquetRule().evaluate(
        spec, {**base_cfg, "max_scan_deg": 45.0}, base
    )
    assert r_blind.status == CheckStatus.FAIL
    assert r_blind.details["predicted_blind_angle_deg"] is not None
    assert abs(r_blind.details["predicted_blind_angle_deg"] - 33.2) <= 1.5

    # B44 MIMO 3D ECC
    assert MimoEcc3dPatternRule().evaluate(spec, {}, base).status == CheckStatus.OUT_OF_SCOPE
    theta = np.linspace(0.05, math.pi - 0.05, 36)[:, None]
    e1t = np.ones((36, 72), dtype=np.complex128)
    e1p = np.zeros_like(e1t)
    e2t = np.zeros_like(e1t)
    e2p = np.ones_like(e1t)
    ecc_orth = compute_mimo_ecc_from_patterns(e1t, e1p, e2t, e2p, theta, math.pi / 36, math.pi / 36)
    assert ecc_orth < 1e-14
    ecc_bad = MimoEcc3dPatternRule().evaluate(spec, {"ecc": 1.25}, base)
    assert ecc_bad.tier == VerdictTier.HARD_VIOLATION and ecc_bad.status == CheckStatus.FAIL

    # B45 MIMO MEG & TRP energy conservation (non-passive HARD_VIOLATION)
    assert MimoMegTrpConservationRule().evaluate(spec, {}, base).status == CheckStatus.OUT_OF_SCOPE
    trp_ok = MimoMegTrpConservationRule().evaluate(
        spec, {"trp_w": 0.85, "p_in_w": 1.0, "meg1_db": -3.0, "meg2_db": -3.5}, base
    )
    assert trp_ok.status == CheckStatus.PASS
    trp_bad = MimoMegTrpConservationRule().evaluate(spec, {"trp_w": 1.25, "p_in_w": 1.0}, base)
    assert trp_bad.tier == VerdictTier.HARD_VIOLATION and trp_bad.status == CheckStatus.FAIL

    # B46 Ruze rule
    assert RuzeSurfaceErrorLossRule().evaluate(spec, {}, base).status == CheckStatus.OUT_OF_SCOPE
    assert (
        RuzeSurfaceErrorLossRule()
        .evaluate(spec, {"sigma_rms": "1.0 mm", "freq": "10 GHz", "max_loss_db": 0.3}, base)
        .status
        == CheckStatus.FAIL
    )


def test_w9_ui_polish_version_and_hygiene() -> None:
    assert __version__ == "3.0.0rc1"
    idx_html = (REPO_ROOT / "src/rfauto_contract/web/static/index.html").read_text(encoding="utf-8")
    assert f"v{__version__}" in idx_html and f'?v={__version__}"' in idx_html
    assert "v2.0.0a1" not in idx_html
    assert 'id="footVer"' in idx_html

    css = (REPO_ROOT / "src/rfauto_contract/web/static/components.css").read_text(encoding="utf-8")
    assert ".is-theme-switching" in css
    assert "transition: none !important" in css

    app_js = (REPO_ROOT / "src/rfauto_contract/web/static/app.js").read_text(encoding="utf-8")
    assert "is-theme-switching" in app_js
    assert '"/api/health"' in app_js

    s1 = (REPO_ROOT / "skills/rfauto-contract/SKILL.md").read_bytes()
    s2 = (REPO_ROOT / ".agents/skills/rfauto-contract/SKILL.md").read_bytes()
    assert s1 == s2

    for rel in (
        "src/rfauto_contract/checks/fixture_forensics.py",
        "src/rfauto_contract/reporters/sarif_reporter.py",
        "src/rfauto_contract/engine/batch.py",
        "src/rfauto_contract/bounds/array_mimo_ruze.py",
        "tests/unit/test_w9_fixture_sarif_batch_b41_b46.py",
    ):
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert _WIN_DRIVE_RE.search(txt) is None, f"Windows drive path leaked in {rel}"
