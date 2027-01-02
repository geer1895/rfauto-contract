"""Wave W9 tests: IEEE 370 1x-Reflect/4N/12-term, SARIF, batch pool & UI polish."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pytest

from rfauto_contract import __version__
from rfauto_contract.checks.fixture_forensics import (
    check_fixture_1x_reflect,
    check_fixture_4n,
    check_vna_12term_error_box,
)
from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractReport, NetworkData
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
    loss_lin = 0.90
    s11_open = loss_lin * np.exp(-1j * 2.0 * math.pi * freqs * tau_rt)
    net_open = NetworkData(
        freq_hz=freqs, s=s11_open[:, None, None], z0=np.array([50.0 + 0j]), name="open_1x"
    )
    res_open = check_fixture_1x_reflect(net_open, fixture_kind="open")
    assert res_open.status == CheckStatus.PASS
    assert res_open.details["detected_kind"] == "open"
    assert abs(res_open.details["round_trip_delay_ps"] - 120.0) < 1.0

    net_short = NetworkData(
        freq_hz=freqs, s=(-s11_open)[:, None, None], z0=np.array([50.0 + 0j]), name="short_1x"
    )
    assert check_fixture_1x_reflect(net_short, fixture_kind="short").status == CheckStatus.PASS
    res_mismatch = check_fixture_1x_reflect(net_short, fixture_kind="open")
    assert res_mismatch.status == CheckStatus.WARN
    assert res_mismatch.details["classification"] == "FIXTURE_PHASE_SIGN_MISMATCH"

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
    s_se[:, 2, 0] = s_se[:, 0, 2] = t13
    s_se[:, 3, 1] = s_se[:, 1, 3] = t13
    net_4n_ok = NetworkData(freq_hz=freqs, s=s_se, z0=np.full(4, 50.0 + 0j), name="4n_ok")
    res_ok = check_fixture_4n(net_4n_ok)
    assert res_ok.status == CheckStatus.PASS
    assert res_ok.details["intra_pair_skew_ps"] < 0.1

    s_skew = s_se.copy()
    t24_skew = 0.88 * np.exp(-1j * 2.0 * math.pi * freqs * (tau + skew))
    s_skew[:, 3, 1] = s_skew[:, 1, 3] = t24_skew
    net_4n_skew = NetworkData(freq_hz=freqs, s=s_skew, z0=np.full(4, 50.0 + 0j), name="4n_skew")
    res_skew = check_fixture_4n(net_4n_skew, scd21_limit_db=-20.0, skew_limit_ps=10.0)
    assert res_skew.status == CheckStatus.WARN
    assert abs(res_skew.details["intra_pair_skew_ps"] - 25.0) < 1.0
    m_mat = build_mixed_mode_transform(["D1,2", "D3,4", "C1,2", "C3,4"], 4)
    assert float(np.linalg.norm(m_mat.conj().T @ m_mat - np.eye(4), ord="fro")) < 1e-14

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
                rule_id="bounds.cohn_filter_loss",
                category="bound",
                tier=VerdictTier.CONDITIONAL_BOUND,
                status=CheckStatus.FAIL,
                measured=1.2,
                limit=0.5,
                margin=-0.7,
                worst_freq_hz=10.0e9,
                message="Cohn loss exceeded budget.",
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
    res_cached = batch_diagnose_dir(
        tmp_path, workers=2, use_cache=True, cache_dir=cache_dir, executor="process"
    )
    assert res_cached["items"] == res_serial["items"]
    with pytest.raises(ValueError):
        batch_diagnose_dir(tmp_path, executor="invalid_mode")


def test_w9_ui_polish_version_and_hygiene() -> None:
    assert __version__ == "1.10.1"
    cat = RuleCatalogService().summary()
    assert cat["bounds_count"] == 41
    assert cat["core_rf_count"] == 31
    assert cat["rf_system_count"] == 10
    assert cat["metrics_count"] == 29

    idx_html = (REPO_ROOT / "src/rfauto_contract/web/static/index.html").read_text(encoding="utf-8")
    assert f"v{__version__}" in idx_html and f'?v={__version__}"' in idx_html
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
        "tests/unit/test_w9_fixture_sarif_batch_b41_b46.py",
    ):
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert _WIN_DRIVE_RE.search(txt) is None, f"Windows drive path leaked in {rel}"
