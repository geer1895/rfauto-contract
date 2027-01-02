"""Wave W4 verification tests: feasibility polytope, 10-tool MCP server, and Loop Bench v4.0."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from rfauto_contract import __version__
from rfauto_contract.core.models import NetworkData
from rfauto_contract.integrations import mcp_server
from rfauto_contract.io.rfpack import export_rfpack
from rfauto_contract.io.touchstone import write_touchstone
from rfauto_contract.services.feasibility import (
    compute_feasibility_map,
    render_feasibility_html,
)
from rfauto_contract.web.api import handle_api_request
from rfauto_contract.web.i18n_data.ui_strings import I18N
from rfauto_contract.web.ui import build_workbench_html

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_2port_net(z0: float = 50.0, passive: bool = True) -> NetworkData:
    freqs = np.linspace(2e9, 4e9, 41)
    s = np.zeros((41, 2, 2), dtype=np.complex128)
    s[:, 0, 0] = 0.1
    s[:, 1, 1] = 0.1
    s[:, 1, 0] = 0.8 if passive else 1.2
    s[:, 0, 1] = 0.8 if passive else 0.2
    return NetworkData(freq_hz=freqs, s=s, z0=np.array([z0, z0], dtype=np.complex128))


def test_w4_version_and_polytope_zero_false_positives() -> None:
    assert __version__ == "1.10.0"

    targets = {
        "targets": [
            {
                "label": "kb_bpf_ref",
                "f_ghz": 3.5,
                "fbw": 0.08,
                "il_db": 1.3,
                "rl_db": 13.0,
                "ka": 1.2,
                "physics_verified": True,
            }
        ]
    }
    fmap = compute_feasibility_map(
        f_ghz=3.5,
        bw_frac=0.06,
        er=3.55,
        loss_budget_db=2.0,
        spec_targets=targets,
    )
    assert fmap["derived"] is True and fmap["not_a_solver_result"] is True
    assert fmap["mode"] == "per_rule_single_bound"
    assert "polytope" not in fmap
    assert fmap["feasible"] is True
    assert set(fmap["axes"].keys()) == {"bode_fano", "chu_harrington", "cohn_loss", "friis_noise"}
    assert fmap["prior_points"][0]["label"] == "kb_bpf_ref"

    # Physically impossible loss budget returns feasible=False honestly with relaxations.
    impossible = compute_feasibility_map(
        f_ghz=3.5, bw_frac=0.06, er=3.55, loss_budget_db=0.1
    )
    assert impossible["feasible"] is False
    assert impossible["axes"]["cohn_loss"]["status"] == "FAIL"
    assert len(impossible["minimal_relaxations"]) >= 1

    # Wideband abstains from Cohn scope honestly.
    wide = compute_feasibility_map(f_ghz=3.5, bw_frac=0.35)
    assert wide["feasible"] is True
    assert wide["axes"]["cohn_loss"]["status"] == "OUT_OF_SCOPE"

    html_doc = render_feasibility_html(fmap)
    assert "Pre-Flight Feasibility" in html_doc
    urls = re.findall(r"https?://[^\s\"'<>]+", html_doc)
    assert all(u == "http://www.w3.org/2000/svg" for u in urls)
    assert "oscilloscope" not in html_doc.lower()


def test_w4_mcp_10_tools_and_audit_options(tmp_path: Path) -> None:
    expected_tools = (
        "rf_check_bounds",
        "rf_check_contract",
        "rf_audit_sparam",
        "rf_diff_sparams",
        "rf_calc_link_budget",
        "rf_check_feasibility",
        "rf_inspect_rfpack",
        "rf_batch_diagnose",
        "rf_check_corners",
        "rf_synthesize_l_match",
    )
    for name in expected_tools:
        assert callable(getattr(mcp_server, name)), name

    # Audit with measured_mask & z_ref_ohm
    net75 = _make_2port_net(z0=75.0, passive=True)
    p75 = write_touchstone(net75, tmp_path / "dut75.s2p")
    aud = mcp_server.rf_audit_sparam(
        str(p75),
        z_ref_ohm=50.0,
        measured_mask=[[True, False], [True, True]],
    )
    # Wave 4B Finding B: partial measured_mask + core reciprocity OUT_OF_SCOPE is never clean/PASS.
    assert aud["overall_status"] == "OUT_OF_SCOPE"
    assert aud["exit_code"] == 1
    assert aud["is_error"] is True
    assert aud["credibility_states"]["evidence_complete"] is False
    assert aud["credibility_states"]["physics_verified"] is False
    assert aud["credibility_states"]["signoff_eligible"] is False
    assert aud["z_ref_ohm"] == 50.0
    rec = next(r for r in aud["results"] if r["rule_id"] == "checks.forensics.reciprocity")
    assert rec["status"] == "OUT_OF_SCOPE"

    # Bad mask shape returns exit_code 3
    bad_mask = mcp_server.rf_audit_sparam(str(p75), measured_mask=[[True]])
    assert bad_mask["exit_code"] == 3 and bad_mask["is_error"] is True

    # Tool #6: rf_check_feasibility
    feas = mcp_server.rf_check_feasibility(3.5, 0.06, er=3.55, loss_budget_db=2.0)
    assert feas["is_error"] is False
    assert feas["mode"] == "per_rule_single_bound"
    assert "polytope" not in feas
    assert feas["feasible"] is True
    assert set(feas["axes"].keys()) == {
        "bode_fano",
        "chu_harrington",
        "cohn_loss",
        "friis_noise",
    }

    # Tool #7: rf_inspect_rfpack
    p50 = write_touchstone(_make_2port_net(z0=50.0), tmp_path / "nom50.s2p")
    bundle = export_rfpack(
        tmp_path / "test.rfpack.zip",
        p50,
        thermal_drift={"delta_t_c": 45.0, "ppm_per_c": 12.0},
        gradients={"w": -0.02},
    )
    insp = mcp_server.rf_inspect_rfpack(str(bundle))
    assert insp["valid"] is True and insp["sha256_verified"] is True
    assert insp["payloads"]["thermal_drift"]["delta_t_c"] == 45.0
    assert insp["payloads"]["gradients"]["w"] == -0.02

    # Tool #8: rf_batch_diagnose (read-only default use_cache=False)
    bdir = mcp_server.rf_batch_diagnose(str(tmp_path), origin="em_simulation", workers=2)
    assert bdir["parsed_ok"] == 2
    assert bdir["is_error"] is False
    assert not (tmp_path / ".rfauto_contract_cache").exists()

    # Tool #9: rf_check_corners
    cfg = tmp_path / "rf-contract.yaml"
    cfg.write_text(
        """
schema_version: "0.1"
name: "Corner MCP"
device: {passive: true, reciprocal: true, num_ports: 2}
corners: {min_yield: 0.9}
specs:
  - {id: il, metric: s_db, port_out: 2, port_in: 1, band: ["2 GHz", "4 GHz"],
     op: ">=", limit: "-3 dB"}
forensics: {check_causality: false}
""",
        encoding="utf-8",
    )
    chk_c = mcp_server.rf_check_corners(str(cfg), [str(p50)])
    assert chk_c["status"] == "PASS" and chk_c["is_error"] is False

    # Tool #10: rf_synthesize_l_match
    lm = mcp_server.rf_synthesize_l_match(str(p50), freq_hz=3.0e9, z0_ohm=50.0)
    assert lm["feasible"] is True and lm["is_error"] is False
    assert lm["solutions"]

    # Ensure @v1.10.0 PEP 508 syntax and zero bare PyPI reference
    src = (REPO_ROOT / "src/rfauto_contract/integrations/mcp_server.py").read_text(encoding="utf-8")
    expected_ref = "rfauto-contract[mcp] @ git+https://github.com/geer1895/rfauto-contract.git@v1.10.0"
    assert expected_ref in src
    assert "@v0.7.0" not in src


def test_w4_loop_bench_v40_api_and_ui_discipline(tmp_path: Path) -> None:
    # POST /api/feasibility
    code, _, body = handle_api_request(
        "POST",
        "/api/feasibility",
        "",
        json.dumps({"f_ghz": 3.5, "bw_frac": 0.06, "er": 3.55, "loss_budget_db": 2.0, "demo": True})
        .encode("utf-8"),
        content_type="application/json",
    )
    assert code == 200
    f_out = json.loads(body)
    assert f_out["feasible"] is True
    assert f_out["mode"] == "per_rule_single_bound"
    assert "polytope" not in f_out
    assert set(f_out["axes"].keys()) == {
        "bode_fano",
        "chu_harrington",
        "cohn_loss",
        "friis_noise",
    }

    # POST /api/rfpack returns full v2 payloads
    p50 = write_touchstone(_make_2port_net(z0=50.0), tmp_path / "nom.s2p")
    bundle = export_rfpack(
        tmp_path / "v2.rfpack.zip",
        p50,
        thermal_drift={"delta_t_c": 20.0},
        farfield={"peak_gain_dbi": 6.5},
        causal_receipt={"mode": "verified"},
    )
    code, _, body = handle_api_request(
        "POST", "/api/rfpack", "", bundle.read_bytes(), content_type="application/zip"
    )
    assert code == 200
    rp = json.loads(body)
    assert rp["valid"] is True and rp["sha256_verified"] is True
    assert rp["payloads"]["thermal_drift"]["delta_t_c"] == 20.0
    assert rp["payloads"]["farfield"]["peak_gain_dbi"] == 6.5
    assert set(rp["summary"]["v2_present_keys"]) >= {"thermal_drift", "farfield", "causal_receipt"}

    # Workbench HTML & i18n checks: honest 4-axis panel, zero data.polytope refs
    html_txt = build_workbench_html()
    assert "feasibilityPanel" in html_txt
    assert "polytopePanel" not in html_txt
    assert "cntRfpackPanel" in html_txt
    assert "http://" not in html_txt and "https://" not in html_txt
    assert "oscilloscope" not in html_txt.lower()
    vb_js = (REPO_ROOT / "src/rfauto_contract/web/static/view_bounds.js").read_text(
        encoding="utf-8"
    )
    assert "data.polytope" not in vb_js
    assert "_renderPolytopeSliceSvg" not in vb_js
    assert "minimal_relaxations" in vb_js
    assert "prior_points" in vb_js
    assert "/api/feasibility" in vb_js
    for dead_k in ("qs_bfu_d", "qs_ring_d", "qs_vna_d", "tip_polytope", "poly_title"):
        assert dead_k not in I18N, dead_k
    for k, entry in I18N.items():
        assert set(entry.keys()) == {"zh", "en"}, k
        for lang_val in entry.values():
            assert "<" not in lang_val and ">" not in lang_val, k

    # Dual SKILL.md byte-identity
    s1 = (REPO_ROOT / "skills/rfauto-contract/SKILL.md").read_bytes()
    s2 = (REPO_ROOT / ".agents/skills/rfauto-contract/SKILL.md").read_bytes()
    assert s1 == s2
