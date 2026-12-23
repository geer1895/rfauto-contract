"""Wave W18 tests: dual-signed .rfproof HTML (10 keys), Merkle lineage & waterfall SVG fix."""

from __future__ import annotations

import json
import math
import re
import subprocess
from pathlib import Path

import numpy as np
from typer.testing import CliRunner

from rfauto_contract import __version__
from rfauto_contract.checks.merkle_lineage import (
    audit_merkle_lineage_chain,
    compute_rfpack_merkle_root,
)
from rfauto_contract.core.models import NetworkData
from rfauto_contract.engine.runner import ContractRunner
from rfauto_contract.integrations.cli import app
from rfauto_contract.integrations.mcp_server import rf_inspect_rfpack
from rfauto_contract.io.rfpack import export_rfpack, load_rfpack
from rfauto_contract.io.touchstone import write_touchstone
from rfauto_contract.reporters.rfproof_html import (
    RFPACK_V3_KEYS,
    collect_v3_key_rows,
    compute_dual_proof_hashes,
    render_rfproof_html,
)
from rfauto_contract.services.broadband_synthesis import prove_feasibility_formal
from rfauto_contract.services.catalog import RuleCatalogService

REPO_ROOT = Path(__file__).resolve().parents[2]
_WIN_DRIVE_RE = re.compile(r"[A-Za-z]:\\")
_BARE_PYPI_RE = re.compile(r"pip\s+install\s+rfauto-contract(?:\s|$|['\"])")


def _make_net(loss_scale: float = 0.96, name: str = "demo_v3") -> NetworkData:
    freqs = np.linspace(0.0, 20.0e9, 41)
    s = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    phase = np.exp(-1j * 2.0 * math.pi * freqs * 20e-12)
    s[:, 1, 0] = s[:, 0, 1] = loss_scale * phase
    s[:, 0, 0] = s[:, 1, 1] = 0.04 * phase
    return NetworkData(freq_hz=freqs, s=s, z0=np.array([50.0, 50.0]), name=name)


def _full_v3_payloads(*, bad_mp: bool = False) -> dict[str, dict[str, object]]:
    fp = prove_feasibility_formal(
        {"fbw": (0.01, 0.5), "rl_db": (5.0, 40.0)},
        [
            {"id": "min_fbw", "coeffs": {"fbw": 1.0}, "op": ">=", "rhs": 0.05},
            {"id": "bode_fano", "coeffs": {"fbw": 100.0, "rl_db": 1.0}, "op": "<=", "rhs": 35.0},
        ],
    )
    return {
        "formal_proof": fp,
        "si_pi_com": {"com_db": 5.4, "erl_db": 15.8, "status": "PASS"},
        "pdn_signoff": {"z_max_ohm": 0.032, "ir_drop_max_mv": 12.1, "status": "PASS"},
        "xparam_nonlinear": {"pae_pct": 44.0, "p_out_dbm": 11.0, "status": "PASS"},
        "quantum_epr": {
            "modes_ghz": [5.1, 7.2],
            "epr_matrix": [[0.8, 0.04], [0.05, 0.85]],
            "purcell_t1_us": 120.0,
            "chi_mhz": -0.24,
            "status": "PASS",
        },
        "multiphysics_stress": {
            "t_max_c": 56.0,
            "von_mises_max_mpa": 12.5,
            "surface_rms_um": 2.2,
            "freq_hz": 28.0e9,
            "converged": True,
        },
        "multipactor_margin": {
            "margin_db": -2.0 if bad_mp else 7.8,
            "gap_mm": 0.8,
            "status": "HARD_VIOLATION" if bad_mp else "PASS",
        },
        "hil_measurement": {"cal_method": "AFR_2X_THRU", "snr_db": 74.2, "status": "PASS"},
        "tapeout_certificate": {
            "certificate_id": "W18-CERT-01",
            "all_checks_signed": not bad_mp,
            "status": "FAIL" if bad_mp else "PASS",
        },
    }


def _export_with_lineage(
    out_zip: Path,
    ts_path: Path,
    payloads: dict[str, dict[str, object]],
    *,
    parent_roots: list[str],
    stage: str,
    node_id: str,
    override_root: str | None = None,
) -> str:
    # First write content without merkle_lineage to compute exact content Merkle root
    export_rfpack(
        out_zip,
        ts_path,
        formal_proof=payloads["formal_proof"],
        si_pi_com=payloads["si_pi_com"],
        pdn_signoff=payloads["pdn_signoff"],
        xparam_nonlinear=payloads["xparam_nonlinear"],
        quantum_epr=payloads["quantum_epr"],
        multiphysics_stress=payloads["multiphysics_stress"],
        multipactor_margin=payloads["multipactor_margin"],
        hil_measurement=payloads["hil_measurement"],
        tapeout_certificate=payloads["tapeout_certificate"],
    )
    root = str(compute_rfpack_merkle_root(out_zip)["merkle_root"])
    lineage_blk = {
        "schema_version": "1.0",
        "node_id": node_id,
        "stage": stage,
        "bundle_merkle_root": override_root if override_root is not None else root,
        "parent_roots": parent_roots,
        "verified": True,
    }
    export_rfpack(
        out_zip,
        ts_path,
        formal_proof=payloads["formal_proof"],
        si_pi_com=payloads["si_pi_com"],
        pdn_signoff=payloads["pdn_signoff"],
        xparam_nonlinear=payloads["xparam_nonlinear"],
        quantum_epr=payloads["quantum_epr"],
        multiphysics_stress=payloads["multiphysics_stress"],
        multipactor_margin=payloads["multipactor_margin"],
        hil_measurement=payloads["hil_measurement"],
        merkle_lineage=lineage_blk,
        tapeout_certificate=payloads["tapeout_certificate"],
    )
    return root


def test_w18_merkle_lineage_chain_pass_tamper_broken_and_cycle(tmp_path: Path) -> None:
    ts1 = tmp_path / "p.s2p"
    ts2 = tmp_path / "c.s2p"
    write_touchstone(_make_net(0.95, "parent"), ts1)
    write_touchstone(_make_net(0.92, "child"), ts2)

    parent_zip = tmp_path / "parent.rfpack.zip"
    child_zip = tmp_path / "child.rfpack.zip"

    r_parent = _export_with_lineage(
        parent_zip, ts1, _full_v3_payloads(), parent_roots=[], stage="coarse_sweep", node_id="n1"
    )
    r_child = _export_with_lineage(
        child_zip,
        ts2,
        _full_v3_payloads(),
        parent_roots=[r_parent],
        stage="tapeout_signoff",
        node_id="n2",
    )

    # 1. Valid 2-bundle chain -> PASS (exit_code == 0)
    ok = audit_merkle_lineage_chain([parent_zip, child_zip])
    assert ok["status"] == "PASS" and ok["exit_code"] == 0 and ok["dag_valid"] is True
    assert ok["root_hashes"] == [r_parent, r_child]

    # 2. Tampered declared Merkle root -> HARD_VIOLATION (exit_code == 2)
    tampered_zip = tmp_path / "tampered.rfpack.zip"
    _export_with_lineage(
        tampered_zip,
        ts2,
        _full_v3_payloads(),
        parent_roots=[r_parent],
        stage="tampered",
        node_id="n_bad",
        override_root="0" * 64,
    )
    t_res = audit_merkle_lineage_chain([parent_zip, tampered_zip])
    assert t_res["status"] == "HARD_VIOLATION" and t_res["exit_code"] == 2

    # 3. Broken parent link -> HARD_VIOLATION (exit_code == 2)
    orphan_zip = tmp_path / "orphan.rfpack.zip"
    _export_with_lineage(
        orphan_zip,
        ts2,
        _full_v3_payloads(),
        parent_roots=["f" * 64],
        stage="orphan",
        node_id="n_orphan",
    )
    o_res = audit_merkle_lineage_chain([orphan_zip])
    assert o_res["status"] == "HARD_VIOLATION" and o_res["exit_code"] == 2

    # 4. Self-loop cycle -> HARD_VIOLATION (exit_code == 2)
    cyc_zip = tmp_path / "self_loop.rfpack.zip"
    r_self = _export_with_lineage(
        cyc_zip, ts1, _full_v3_payloads(), parent_roots=[], stage="loop", node_id="n_loop"
    )
    _export_with_lineage(
        cyc_zip,
        ts1,
        _full_v3_payloads(),
        parent_roots=[r_self],
        stage="loop",
        node_id="n_loop",
    )
    c_res = audit_merkle_lineage_chain([cyc_zip])
    assert c_res["status"] == "HARD_VIOLATION" and c_res["exit_code"] == 2

    # 5. MCP rf_inspect_rfpack integration (valid & tampered)
    m_ok = rf_inspect_rfpack(str(child_zip), lineage_paths=[str(parent_zip)])
    assert m_ok["exit_code"] == 0 and m_ok["is_error"] is False
    m_bad = rf_inspect_rfpack(str(tampered_zip), lineage_paths=[str(parent_zip)])
    assert m_bad["exit_code"] == 2 and m_bad["is_error"] is True


def test_w18_rfproof_html_10_keys_dual_signed_and_cli(tmp_path: Path) -> None:
    ts1 = tmp_path / "a.s2p"
    ts2 = tmp_path / "b.s2p"
    write_touchstone(_make_net(0.95, "a"), ts1)
    write_touchstone(_make_net(0.93, "b"), ts2)

    p_zip = tmp_path / "p.rfpack.zip"
    c_zip = tmp_path / "c.rfpack.zip"
    r_p = _export_with_lineage(
        p_zip, ts1, _full_v3_payloads(), parent_roots=[], stage="coarse", node_id="a"
    )
    _export_with_lineage(
        c_zip, ts2, _full_v3_payloads(), parent_roots=[r_p], stage="signoff", node_id="b"
    )

    loaded = load_rfpack(c_zip)
    rep = ContractRunner().run_rfpack(c_zip)
    lineage = audit_merkle_lineage_chain([p_zip, c_zip])
    rows = collect_v3_key_rows(c_zip, loaded, rep, lineage_audit=lineage)
    assert [r["key"] for r in rows] == list(RFPACK_V3_KEYS)
    assert all(r["present"] is True and len(str(r["sha256"])) == 64 for r in rows)

    dual = compute_dual_proof_hashes(
        c_zip, loaded, rep, rows, lineage_audit=lineage, signing_secret="w18-secret"
    )
    assert dual["signature_status"] == "SIGNED_HMAC_SHA256"
    dual_bad = compute_dual_proof_hashes(
        c_zip,
        loaded,
        rep,
        rows,
        lineage_audit=lineage,
        signing_secret="w18-secret",
        expected_signature_hex="0" * 64,
    )
    assert dual_bad["signature_status"] == "SIGNATURE_INVALID"

    html_ok = render_rfproof_html(c_zip, report=rep, loaded=loaded, lineage_audit=lineage)
    assert "http://" not in html_ok and "https://" not in html_ok
    assert "oscilloscope" not in html_ok.lower()
    assert "bundle_manifest_sha256" in html_ok and "proof_envelope_sha256" in html_ok
    assert "toggleTheme()" in html_ok and "toggleLang()" in html_ok
    for key in RFPACK_V3_KEYS:
        assert key in html_ok
    assert 'class="rf-hard-banner"' not in html_ok

    # CLI rfpack-inspect --lineage --html --json (valid -> exit 0)
    out_html = tmp_path / "proof.rfproof.html"
    cli = CliRunner().invoke(
        app,
        ["rfpack-inspect", str(c_zip), "--lineage", str(p_zip), "--html", str(out_html), "--json"],
    )
    assert cli.exit_code == 0, cli.output
    data = json.loads(cli.output[cli.output.index("{") :])
    assert data["v3_keys_present"] == 10
    assert data["overall_status"] in ("PASS", "WARN")
    assert data["merkle_lineage_audit"]["status"] == "PASS"
    assert out_html.is_file()

    # Negative HARD_VIOLATION bundle -> non-collapsible banner & CLI exit_code == 2
    bad_zip = tmp_path / "bad.rfpack.zip"
    _export_with_lineage(
        bad_zip,
        ts2,
        _full_v3_payloads(bad_mp=True),
        parent_roots=[r_p],
        stage="bad",
        node_id="bad",
    )
    bad_html_path = tmp_path / "bad.rfproof.html"
    cli_bad = CliRunner().invoke(
        app,
        [
            "rfpack-inspect",
            str(bad_zip),
            "--lineage",
            str(p_zip),
            "--html",
            str(bad_html_path),
        ],
    )
    assert cli_bad.exit_code == 2
    bad_html = bad_html_path.read_text(encoding="utf-8")
    assert "rf-hard-banner" in bad_html and "HARD_VIOLATION (exit_code = 2)" in bad_html


def test_w18_com_waterfall_svg_x_axis_clearance_fix() -> None:
    viz_path = REPO_ROOT / "src" / "rfauto_contract" / "web" / "static" / "viz.js"
    js_script = (
        f"import {{ renderPulseWaterfallSvg }} from '{viz_path.as_uri()}';"
        "const svg = renderPulseWaterfallSvg({"
        "  time_ui: [-2,-1,0,1,2,3,4,5,6,7,8],"
        "  pulse_no_eq_mv: [0,5,120,60,30,15,8,4,2,1,0],"
        "  pulse_eq_mv: [0,2,180,10,4,1,0,0,0,0,0],"
        "  cursor_indices: [-2,-1,0,1,2,3,4,5,6,7,8],"
        "  pre_cursors_mv: [0,2], main_cursor_mv: 180,"
        "  post_cursors_mv: [10,4,1,0,0,0,0,0],"
        "  pre_cursors_no_eq_mv: [0,5], main_cursor_no_eq_mv: 120,"
        "  post_cursors_no_eq_mv: [60,30,15,8,4,2,1,0],"
        "  com_no_eq_db: -14.18, com_opt_db: -1.25, eq_gain_com_db: 12.93"
        "});"
        "console.log(svg);"
    )
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", js_script],
        capture_output=True,
        text=True,
        check=True,
    )
    svg = proc.stdout
    m_vb = re.search(r'viewBox="0 0 (\d+) (\d+)"', svg)
    assert m_vb is not None and int(m_vb.group(2)) >= 308
    m_tick = re.search(r'<text[^>]*y="([0-9.]+)"[^>]*>\+8</text>', svg)
    m_cap = re.search(
        r'<text[^>]*y="([0-9.]+)"[^>]*text-anchor="middle"[^>]*>Cursor offset \(UI\)</text>',
        svg,
    )
    assert m_tick is not None, f"Missing +8 tick in SVG: {svg[-300:]}"
    assert m_cap is not None, f"Caption not centered in SVG: {svg[-300:]}"
    clearance = float(m_cap.group(1)) - float(m_tick.group(1))
    assert clearance >= 16.0, f"Insufficient vertical clearance {clearance} px (< 16 px)"


def test_w18_v260_invariants_and_hygiene() -> None:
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
        "src/rfauto_contract/checks/merkle_lineage.py",
        "src/rfauto_contract/reporters/rfproof_html.py",
        "src/rfauto_contract/web/static/viz.js",
        "tests/unit/test_w18_rfproof_merkle_and_waterfall_fix.py",
    ):
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert _WIN_DRIVE_RE.search(txt) is None, f"Drive letter leaked in {rel}"
        assert _BARE_PYPI_RE.search(txt) is None, f"Bare PyPI leaked in {rel}"
