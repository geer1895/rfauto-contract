"""Wave W19 tests: pre-tapeout final signoff gate, anti-forgery & tapeout-signoff CLI."""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
from typer.testing import CliRunner

from rfauto_contract import __version__
from rfauto_contract.checks.merkle_lineage import compute_rfpack_merkle_root
from rfauto_contract.checks.tapeout_gate import (
    TAPEOUT_PILLARS,
    compute_tapeout_certificate_sha256,
    evaluate_tapeout_signoff_gate,
    verify_tapeout_certificate_payload,
)
from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import NetworkData
from rfauto_contract.engine.runner import ContractRunner
from rfauto_contract.integrations.cli import app
from rfauto_contract.io.rfpack import export_rfpack
from rfauto_contract.io.touchstone import write_touchstone
from rfauto_contract.services.broadband_synthesis import prove_feasibility_formal
from rfauto_contract.services.catalog import RuleCatalogService

REPO_ROOT = Path(__file__).resolve().parents[2]
_WIN_DRIVE_RE = re.compile(r"[A-Za-z]:\\")
_BARE_PYPI_RE = re.compile(r"pip\s+install\s+rfauto-contract(?:\s|$|['\"])")


def _make_clean_net(name: str = "w19_nom", loss_scale: float = 0.96) -> NetworkData:
    freqs = np.linspace(0.0, 20.0e9, 201)
    s = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    phase = np.exp(-1j * 2.0 * math.pi * freqs * 25e-12)
    s[:, 1, 0] = s[:, 0, 1] = loss_scale * phase
    s[:, 0, 0] = s[:, 1, 1] = 0.03 * phase
    return NetworkData(freq_hz=freqs, s=s, z0=np.array([50.0, 50.0]), name=name)


def _export_bundle(
    tmp_path: Path,
    name: str,
    *,
    loss_scale: float = 0.96,
    parent_roots: list[str] | None = None,
    mp_margin_db: float = 8.0,
    mp_status: str = "PASS",
    override_root: str | None = None,
    tapeout_cert: dict[str, object] | None = None,
    fab_drc: dict[str, object] | None = None,
) -> tuple[Path, str]:
    ts_path = tmp_path / f"{name}.s2p"
    out_zip = tmp_path / f"{name}.rfpack.zip"
    write_touchstone(_make_clean_net(name, loss_scale=loss_scale), ts_path)

    fp = prove_feasibility_formal(
        {"fbw": (0.01, 0.5), "rl_db": (5.0, 40.0)},
        [
            {"id": "min_fbw", "coeffs": {"fbw": 1.0}, "op": ">=", "rhs": 0.05},
            {"id": "bode_fano", "coeffs": {"fbw": 100.0, "rl_db": 1.0}, "op": "<=", "rhs": 35.0},
        ],
    )
    common_kwargs: dict[str, object] = {
        "formal_proof": fp,
        "si_pi_com": {"com_db": 5.8, "erl_db": 16.0, "status": "PASS"},
        "pdn_signoff": {"z_max_ohm": 0.030, "ir_drop_max_mv": 11.2, "status": "PASS"},
        "xparam_nonlinear": {"pae_pct": 43.0, "p_out_dbm": 10.5, "status": "PASS"},
        "quantum_epr": {
            "modes_ghz": [5.1, 7.2],
            "epr_matrix": [[0.82, 0.04], [0.05, 0.85]],
            "purcell_t1_us": 135.0,
            "chi_mhz": -0.24,
            "status": "PASS",
        },
        "multiphysics_stress": {
            "t_max_c": 57.0,
            "von_mises_max_mpa": 14.0,
            "surface_rms_um": 2.1,
            "freq_hz": 28.0e9,
            "converged": True,
        },
        "multipactor_margin": {
            "margin_db": mp_margin_db,
            "gap_mm": 0.85,
            "status": mp_status,
        },
        "hil_measurement": {"cal_method": "AFR_2X_THRU", "snr_db": 76.0, "status": "PASS"},
    }
    if fab_drc is not None:
        common_kwargs["corner_manifest"] = {"schema_version": "1.0", "status": "PASS"}
    export_rfpack(out_zip, ts_path, **common_kwargs)  # type: ignore[arg-type]
    root = str(compute_rfpack_merkle_root(out_zip)["merkle_root"])
    lineage_blk = {
        "schema_version": "1.0",
        "node_id": name,
        "stage": "tapeout_signoff",
        "bundle_merkle_root": override_root if override_root is not None else root,
        "parent_roots": list(parent_roots or []),
        "verified": True,
    }
    common_kwargs["merkle_lineage"] = lineage_blk
    if tapeout_cert is not None:
        common_kwargs["tapeout_certificate"] = tapeout_cert
    export_rfpack(out_zip, ts_path, **common_kwargs)  # type: ignore[arg-type]
    return out_zip, root


def test_w19_tapeout_gate_all_8_pillars_pass_reject_and_hard_block(tmp_path: Path) -> None:
    parent_zip, r_parent = _export_bundle(tmp_path, "parent", loss_scale=0.95)
    child_zip, _ = _export_bundle(
        tmp_path, "child", loss_scale=0.93, parent_roots=[r_parent], fab_drc={"ok": True}
    )
    lock_hex = hashlib.sha256(b"contract-lock-v270").hexdigest()

    # 1. All 8 pillars APPROVED (exit_code == 0)
    ok_drc = {
        "status": "PASS",
        "min_trace_um": 75.0,
        "min_space_um": 75.0,
        "annular_ring_um": 40.0,
        "overhang_violations": 0,
    }
    cert_ok = evaluate_tapeout_signoff_gate(
        child_zip,
        topology="interconnect_serdes",
        lineage_paths=[parent_zip],
        lock_sha256=lock_hex,
        expected_lock_sha256=lock_hex,
        fab_drc=ok_drc,
        uncertainty_result={"status": "PASS", "yield_rate": 0.99},
    )
    assert cert_ok["verdict"] == "APPROVED"
    assert cert_ok["exit_code"] == 0
    assert cert_ok["all_checks_signed"] is True
    assert cert_ok["lock_verified"] is True
    assert cert_ok["lock_sha256"] == lock_hex
    assert cert_ok["merkle_verified"] is True
    assert cert_ok["passivity_enforced_silently"] is False
    assert set(cert_ok["pillars"].keys()) == set(TAPEOUT_PILLARS)
    assert cert_ok["certificate_sha256"] == compute_tapeout_certificate_sha256(cert_ok)

    # 2. DRC failure -> REJECTED (exit_code == 1)
    bad_drc = {"min_trace_um": 20.0, "min_space_um": 60.0, "overhang_violations": 2}
    cert_drc = evaluate_tapeout_signoff_gate(
        child_zip,
        topology="phased_array",
        lineage_paths=[parent_zip],
        lock_sha256=lock_hex,
        fab_drc=bad_drc,
    )
    assert cert_drc["verdict"] == "REJECTED" and cert_drc["exit_code"] == 1
    assert cert_drc["all_checks_signed"] is False
    assert "fab_drc_ipc2581_gerber" in cert_drc["failed_pillars"]

    # 3. Missing tamper lock when require_lock=True -> HARD_BLOCKED (exit_code == 2)
    cert_nolock = evaluate_tapeout_signoff_gate(
        child_zip, lineage_paths=[parent_zip], require_lock=True
    )
    assert cert_nolock["verdict"] == "HARD_BLOCKED" and cert_nolock["exit_code"] == 2
    assert "tamper_lock" in cert_nolock["hard_violation_pillars"]

    # 4. Multipactor breakdown -> HARD_BLOCKED (exit_code == 2)
    mp_zip, _ = _export_bundle(
        tmp_path, "mp_bad", parent_roots=[r_parent], mp_margin_db=-1.5, mp_status="HARD_VIOLATION"
    )
    cert_mp = evaluate_tapeout_signoff_gate(
        mp_zip, lineage_paths=[parent_zip], lock_sha256=lock_hex
    )
    assert cert_mp["verdict"] == "HARD_BLOCKED" and cert_mp["exit_code"] == 2
    assert "multipactor_margin" in cert_mp["hard_violation_pillars"]

    # 5. Tampered Merkle root -> HARD_BLOCKED (exit_code == 2)
    tampered_zip, _ = _export_bundle(
        tmp_path, "tampered", parent_roots=[r_parent], override_root="0" * 64
    )
    cert_t = evaluate_tapeout_signoff_gate(
        tampered_zip, lineage_paths=[parent_zip], lock_sha256=lock_hex
    )
    assert cert_t["verdict"] == "HARD_BLOCKED" and cert_t["exit_code"] == 2
    assert "merkle_lineage" in cert_t["hard_violation_pillars"]


def test_w19_anti_forgery_run_rfpack_and_cli(tmp_path: Path) -> None:
    parent_zip, r_parent = _export_bundle(tmp_path, "p2", loss_scale=0.95)
    child_zip, _ = _export_bundle(tmp_path, "c2", loss_scale=0.93, parent_roots=[r_parent])
    lock_hex = hashlib.sha256(b"lock-2").hexdigest()
    cert_ok = evaluate_tapeout_signoff_gate(
        child_zip,
        topology="phased_array",
        lineage_paths=[parent_zip],
        lock_sha256=lock_hex,
    )

    # Forged certificate (all_checks_signed flipped or hash tampered) -> HARD_VIOLATION (exit 2)
    forged_hash = dict(cert_ok, topology="tampered_topology")
    r_hash = verify_tapeout_certificate_payload(forged_hash)
    assert r_hash.tier == VerdictTier.HARD_VIOLATION and r_hash.status == CheckStatus.FAIL

    forged_approve = dict(cert_ok, verdict="APPROVED", all_checks_signed=True, exit_code=2)
    forged_approve["certificate_sha256"] = compute_tapeout_certificate_sha256(forged_approve)
    r_appr = verify_tapeout_certificate_payload(forged_approve)
    assert r_appr.tier == VerdictTier.HARD_VIOLATION and r_appr.status == CheckStatus.FAIL

    # Embedded forged cert inside run_rfpack -> exit_code == 2
    bad_bundle, _ = _export_bundle(
        tmp_path, "forged_bundle", parent_roots=[r_parent], tapeout_cert=forged_hash
    )
    rep_bad = ContractRunner().run_rfpack(bad_bundle)
    assert rep_bad.exit_code == 2

    # Red-team bypass regression (Suite 28 test_t28_14):
    # Hide HARD_VIOLATION inside pillars dict while rewriting top-level summary + recomputing hash.
    nested_hard = json.loads(json.dumps(cert_ok))
    nested_hard["pillars"]["multipactor_margin"] = {"status": "HARD_VIOLATION", "exit_code": 2}
    nested_hard["verdict"] = "APPROVED"
    nested_hard["status"] = "PASS"
    nested_hard["all_checks_signed"] = True
    nested_hard["exit_code"] = 0
    nested_hard["hard_violation_pillars"] = []
    nested_hard["failed_pillars"] = []
    nested_hard["certificate_sha256"] = compute_tapeout_certificate_sha256(nested_hard)
    r_nested_hard = verify_tapeout_certificate_payload(nested_hard)
    assert r_nested_hard.tier == VerdictTier.HARD_VIOLATION
    assert r_nested_hard.status == CheckStatus.FAIL
    assert "multipactor_margin" in r_nested_hard.message or "conflicts" in r_nested_hard.message
    nested_bundle, _ = _export_bundle(
        tmp_path, "nested_forged", parent_roots=[r_parent], tapeout_cert=nested_hard
    )
    rep_nested = ContractRunner().run_rfpack(nested_bundle)
    assert rep_nested.exit_code == 2

    # Nested FAIL pillar paired with forged APPROVED + recomputed hash -> HARD_VIOLATION (exit 2)
    nested_fail = json.loads(json.dumps(cert_ok))
    nested_fail["pillars"]["fab_drc_ipc2581_gerber"] = {"status": "FAIL", "exit_code": 1}
    nested_fail["verdict"] = "APPROVED"
    nested_fail["status"] = "PASS"
    nested_fail["all_checks_signed"] = True
    nested_fail["exit_code"] = 0
    nested_fail["failed_pillars"] = []
    nested_fail["certificate_sha256"] = compute_tapeout_certificate_sha256(nested_fail)
    r_nested_fail = verify_tapeout_certificate_payload(nested_fail)
    assert r_nested_fail.tier == VerdictTier.HARD_VIOLATION
    assert r_nested_fail.status == CheckStatus.FAIL

    # CLI tapeout-signoff end-to-end (valid exit 0 + HTML + JSON)
    drc_path = tmp_path / "fab_drc.json"
    drc_path.write_text(
        json.dumps({"status": "PASS", "min_trace_um": 80.0, "overhang_violations": 0}),
        encoding="utf-8",
    )
    out_cert = tmp_path / "tapeout_certificate.json"
    out_html = tmp_path / "tapeout.rfproof.html"
    cli = CliRunner().invoke(
        app,
        [
            "tapeout-signoff",
            str(child_zip),
            "--topology",
            "phased_array",
            "--lineage",
            str(parent_zip),
            "--lock-sha256",
            lock_hex,
            "--drc-json",
            str(drc_path),
            "--out",
            str(out_cert),
            "--html",
            str(out_html),
            "--json",
        ],
    )
    assert cli.exit_code == 0, cli.output
    parsed = json.loads(cli.output)
    assert parsed["verdict"] == "APPROVED" and parsed["all_checks_signed"] is True
    assert out_cert.is_file() and out_html.is_file()
    html_txt = out_html.read_text(encoding="utf-8")
    assert "http://" not in html_txt and "https://" not in html_txt
    assert "Pre-Tapeout Signoff Certificate" in html_txt
    assert parsed["certificate_sha256"] in html_txt

    # CLI missing required lock -> exit_code == 2
    cli_nolock = CliRunner().invoke(
        app, ["tapeout-signoff", str(child_zip), "--lineage", str(parent_zip)]
    )
    assert cli_nolock.exit_code == 2


def test_w19_v270_invariants_and_hygiene() -> None:
    assert __version__ == "3.0.0rc1"
    cat = RuleCatalogService().summary()
    assert cat["bounds_count"] == 62
    assert cat["core_rf_count"] == 52
    assert cat["rf_system_count"] == 10
    assert cat["metrics_count"] == 26
    assert cat["pareto_count"] == 27

    s1 = (REPO_ROOT / "skills/rfauto-contract/SKILL.md").read_bytes()
    s2 = (REPO_ROOT / ".agents/skills/rfauto-contract/SKILL.md").read_bytes()
    assert s1 == s2
    for rel in (
        "src/rfauto_contract/checks/tapeout_gate.py",
        "src/rfauto_contract/reporters/rfproof_html.py",
        "tests/unit/test_w19_tapeout_signoff_gate.py",
    ):
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert _WIN_DRIVE_RE.search(txt) is None, f"Drive letter leaked in {rel}"
        assert _BARE_PYPI_RE.search(txt) is None, f"Bare PyPI leaked in {rel}"
