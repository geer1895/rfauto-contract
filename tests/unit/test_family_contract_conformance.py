"""Family master standard v1.0 conformance tests (zero coupling, neutral interchange, demo)."""

from __future__ import annotations

import ast
import base64
import hashlib
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from rfauto_contract import __version__
from rfauto_contract.checks.arbitration import arbitrate_solvers
from rfauto_contract.core.models import NetworkData
from rfauto_contract.engine.runner import diff_networks
from rfauto_contract.integrations.cli import app
from rfauto_contract.io.rfpack import (
    RFPACK_BUNDLE_TYPE,
    RFPACK_SCHEMA_VERSION,
    build_contract_from_prior,
    export_contract_mask,
    export_rfpack,
    load_corner_manifest,
    load_rfpack,
)
from rfauto_contract.io.touchstone import write_touchstone
from rfauto_contract.services.feasibility import compute_feasibility_map, render_feasibility_html
from rfauto_contract.web.api import handle_api_request
from rfauto_contract.web.routes.contract_routes import MAX_RFPACK_UPLOAD_BYTES

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src" / "rfauto_contract"
runner = CliRunner()


def _make_bpf_net(delay_p2_ps: float = 0.0) -> NetworkData:
    freqs = np.linspace(2.5e9, 4.5e9, 81)
    tau = 120e-12
    s = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s[:, 0, 0] = 0.12 * np.exp(-1j * 2.0 * np.pi * freqs * 20e-12)
    s[:, 1, 1] = 0.12 * np.exp(-1j * 2.0 * np.pi * freqs * 20e-12)
    s[:, 1, 0] = s[:, 0, 1] = 0.88 * np.exp(-1j * 2.0 * np.pi * freqs * tau)
    if delay_p2_ps != 0.0:
        dt = delay_p2_ps * 1e-12
        s[:, 1, 1] *= np.exp(1j * 2.0 * np.pi * freqs * 2.0 * dt)
        s[:, 1, 0] *= np.exp(1j * 2.0 * np.pi * freqs * dt)
        s[:, 0, 1] *= np.exp(1j * 2.0 * np.pi * freqs * dt)
    return NetworkData(freq_hz=freqs, s=s, z0=np.full(2, 50.0 + 0j), name="bpf")


def test_zero_top_level_sibling_imports() -> None:
    forbidden = {"rfauto", "design_kb", "rfauto_helm"}
    violations: list[str] = []
    for py_file in SRC_ROOT.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in forbidden:
                        violations.append(f"{py_file}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                top = node.module.split(".")[0]
                if top in forbidden:
                    violations.append(f"{py_file}:{node.lineno}: from {node.module}")
    assert not violations, f"Forbidden top-level sibling imports: {violations}"


def test_rfpack_roundtrip_and_security(tmp_path: Path) -> None:
    net = _make_bpf_net()
    s2p = write_touchstone(net, tmp_path / "nominal.s2p")
    cert = {"schema_version": "3.0", "solver": "helm", "max_residual": 1e-7}
    bundle = export_rfpack(
        tmp_path / "sample.rfpack.zip",
        s2p,
        accuracy_certificate=cert,
        contract_report={"overall_status": "PASS", "exit_code": 0, "forensics_clean": True},
        kb_provenance={"notes": [{"title": "Ref note", "summary": "OK"}]},
    )
    loaded = load_rfpack(bundle)
    assert loaded["manifest"]["bundle_type"] == RFPACK_BUNDLE_TYPE
    assert loaded["manifest"]["schema_version"] == RFPACK_SCHEMA_VERSION
    assert loaded["sha256_verified"] is True
    assert loaded["touchstone_sha256"] == hashlib.sha256(s2p.read_bytes()).hexdigest()
    assert loaded["payloads"]["accuracy_certificate"]["solver"] == "helm"

    # Reject path traversal member
    bad_zip = tmp_path / "evil.rfpack.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../escape.txt", "boom")
    with pytest.raises(ValueError, match="Unsafe relative"):
        load_rfpack(bad_zip)

    # Reject SHA-256 mismatch
    tampered = tmp_path / "tampered.rfpack.zip"
    with zipfile.ZipFile(bundle, "r") as src, zipfile.ZipFile(tampered, "w") as dst:
        for info in src.infolist():
            data = src.read(info.filename)
            if info.filename == loaded["touchstone_name"]:
                data = data + b"\n! tampered\n"
            dst.writestr(info.filename, data)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_rfpack(tampered)


def test_neutral_mask_corner_manifest_and_prior_bootstrap(tmp_path: Path) -> None:
    net = _make_bpf_net()
    s2p = write_touchstone(net, tmp_path / "nom.s2p")
    c0 = write_touchstone(net, tmp_path / "corners" / "c0.s2p")

    prior_path = tmp_path / "spec_targets.json"
    prior_doc = {
        "schema_version": "1.0",
        "derived": True,
        "not_a_solver_result": True,
        "template": "filter",
        "band_ghz": [3.0, 4.0],
        "s11_max_db_p50": -12.0,
        "s21_min_db_p50": -2.5,
        "prior_points": [
            {
                "label": "ref_a",
                "f_ghz": 3.5,
                "bw_frac": 0.05,
                "il_db": 1.2,
                "rl_db": 18.0,
                "q_loaded": 20.0,
                "physics_verified": True,
            }
        ],
    }
    prior_path.write_text(json.dumps(prior_doc), encoding="utf-8")
    out_yaml = tmp_path / "from_prior.yaml"
    spec_doc = build_contract_from_prior(prior_path, out_yaml=out_yaml)
    assert out_yaml.exists()
    assert spec_doc["device"]["topology_class"] == "filter"
    assert len(spec_doc["specs"]) == 2

    mask_path = export_contract_mask(out_yaml, tmp_path / "contract_mask.json")
    mask = json.loads(mask_path.read_text(encoding="utf-8"))
    assert mask["schema_version"] == "1.0"
    assert mask["source"] == "rfauto-contract"
    assert mask["fsi_window_hz"] is None
    assert len(mask["bands"]) == 2
    assert set(mask["bands"][0].keys()) == {
        "id",
        "f_min_hz",
        "f_max_hz",
        "metric",
        "port_out",
        "port_in",
        "op",
        "limit_db",
        "weight",
    }

    cm_path = tmp_path / "corner_manifest.json"
    cm_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "source": "rfauto-helm",
                "nominal_path": "nom.s2p",
                "corners": [{"id": "c0", "path": "corners/c0.s2p", "params": {"eps_r": 3.55}}],
            }
        ),
        encoding="utf-8",
    )
    loaded_cm = load_corner_manifest(cm_path)
    assert Path(loaded_cm["corners"][0]["resolved_path"]) == c0.resolve()
    assert Path(loaded_cm["resolved_nominal_path"]) == s2p.resolve()


def test_feasibility_and_deembed_guidance() -> None:
    fmap = compute_feasibility_map(
        f_ghz=3.5,
        bw_frac=0.06,
        er=3.55,
        loss_budget_db=2.0,
        prior_points=[{"label": "ref_a", "f_ghz": 3.5, "bw_frac": 0.06, "il_db": 1.1}],
    )
    assert fmap["derived"] is True and fmap["not_a_solver_result"] is True
    assert set(fmap["axes"].keys()) == {"bode_fano", "chu_harrington", "cohn_loss", "friis_noise"}
    html_txt = render_feasibility_html(fmap)
    urls = re.findall(r"https?://[^\s\"'<>]+", html_txt)
    assert all(u == "http://www.w3.org/2000/svg" for u in urls)

    # Wide fractional bandwidth honestly abstains from Cohn narrowband scope.
    wide = compute_feasibility_map(f_ghz=3.5, bw_frac=0.35)
    assert wide["axes"]["cohn_loss"]["status"] == "OUT_OF_SCOPE"

    base = _make_bpf_net()
    shifted = _make_bpf_net(delay_p2_ps=8.0)
    arb = arbitrate_solvers(base, shifted)
    assert arb.details["diagnostic_code"] == "PORT_REFERENCE_OFFSET_OR_FLIP"
    assert arb.details["suggested_deembed_delay_ps"] is not None
    assert abs(float(arb.details["suggested_deembed_delay_ps"])) == pytest.approx(8.0, abs=0.5)
    assert "De-embed" in str(arb.details["deembed_guidance"])

    diff = diff_networks(base, shifted)
    assert diff["suggested_deembed_delay_ps"] == arb.details["suggested_deembed_delay_ps"]
    assert diff["deembed_guidance"]


def test_cli_v060_commands_and_rfpack_api(tmp_path: Path) -> None:
    net = _make_bpf_net()
    shifted = _make_bpf_net(delay_p2_ps=8.0)
    s2p = write_touchstone(net, tmp_path / "nom.s2p")
    s2p_shift = write_touchstone(shifted, tmp_path / "shift.s2p")
    corner_dir = tmp_path / "c"
    write_touchstone(net, corner_dir / "c0.s2p")

    cert_path = tmp_path / "cert.json"
    cert_path.write_text(
        json.dumps({"schema_version": "3.0", "solver": "unit_test", "rel_err": 1e-6}),
        encoding="utf-8",
    )
    prior_path = tmp_path / "spec_targets.json"
    prior_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "template": "filter",
                "band_ghz": [3.0, 4.0],
                "s11_max_db_p50": -10.0,
                "s21_min_db_p50": -3.0,
                "prior_points": [{"label": "p1", "f_ghz": 3.5, "bw_frac": 0.05}],
            }
        ),
        encoding="utf-8",
    )

    # inspect --from-prior
    contract_yaml = tmp_path / "contract.yaml"
    res = runner.invoke(
        app, ["inspect", "--from-prior", str(prior_path), "--init", "-o", str(contract_yaml)]
    )
    assert res.exit_code == 0, res.output
    # inject nominal artifact path for check
    yml_text = contract_yaml.read_text(encoding="utf-8") + "\nartifacts:\n  nominal: nom.s2p\n"
    contract_yaml.write_text(yml_text, encoding="utf-8")

    # corner manifest
    cm_path = tmp_path / "corners.json"
    cm_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "source": "unit",
                "corners": [{"id": "c0", "path": "c/c0.s2p", "params": {"eps_r": 3.5}}],
            }
        ),
        encoding="utf-8",
    )

    # check --corners-manifest --cert --export-mask --rfpack-out
    mask_out = tmp_path / "mask.json"
    bundle_out = tmp_path / "out.rfpack.zip"
    html_dir = tmp_path / "rf_reports"
    res = runner.invoke(
        app,
        [
            "check",
            str(contract_yaml),
            "--corners-manifest",
            str(cm_path),
            "--cert",
            str(cert_path),
            "--export-mask",
            str(mask_out),
            "--rfpack-out",
            str(bundle_out),
            "--format",
            "html,json",
            "--out-dir",
            str(html_dir),
        ],
    )
    assert res.exit_code == 0, res.output
    assert mask_out.exists() and bundle_out.exists()
    html_doc = (html_dir / "report.html").read_text(encoding="utf-8")
    assert __version__ in html_doc
    assert "unit_test" in html_doc
    assert hashlib.sha256(s2p.read_bytes()).hexdigest() in html_doc

    # diagnose --cert --kb-home (absent dir gracefully skips) --rfpack-out
    diag_html = tmp_path / "diag.html"
    diag_zip = tmp_path / "diag.rfpack.zip"
    res = runner.invoke(
        app,
        [
            "diagnose",
            str(s2p),
            "--cert",
            str(cert_path),
            "--kb-home",
            str(tmp_path / "nonexistent_kb"),
            "--html",
            str(diag_html),
            "--rfpack-out",
            str(diag_zip),
            "--json",
        ],
    )
    assert res.exit_code == 0, res.output
    assert diag_html.exists() and diag_zip.exists()

    # rfpack-inspect --json --html
    proof_html = tmp_path / "proof.html"
    res = runner.invoke(
        app, ["rfpack-inspect", str(bundle_out), "--json", "--html", str(proof_html)]
    )
    assert res.exit_code == 0, res.output
    assert proof_html.exists()

    # diff --json
    res = runner.invoke(app, ["diff", str(s2p), str(s2p_shift), "--json"])
    assert res.exit_code == 0, res.output
    diff_obj = json.loads(res.stdout)
    assert diff_obj["suggested_deembed_delay_ps"] is not None

    # feasibility CLI
    feas_json = tmp_path / "feas.json"
    feas_html = tmp_path / "feas.html"
    res = runner.invoke(
        app,
        [
            "feasibility",
            "--f-ghz",
            "3.5",
            "--bw-frac",
            "0.06",
            "--er",
            "3.55",
            "--loss-budget-db",
            "2.0",
            "--prior-points",
            str(prior_path),
            "--out",
            str(feas_json),
            "--html",
            str(feas_html),
        ],
    )
    assert res.exit_code == 0, res.output
    assert feas_json.exists() and feas_html.exists()

    # Web API POST /api/rfpack (raw zip bytes + base64 JSON + invalid + 413)
    zip_bytes = bundle_out.read_bytes()
    code, _, body = handle_api_request(
        "POST", "/api/rfpack", "", zip_bytes, content_type="application/zip"
    )
    assert code == 200
    parsed = json.loads(body)
    assert parsed["valid"] is True and parsed["sha256_verified"] is True
    assert "contract_report" in parsed["payload_keys"]

    b64_payload = json.dumps({"rfpack_base64": base64.b64encode(zip_bytes).decode("ascii")})
    code, _, body = handle_api_request(
        "POST",
        "/api/rfpack",
        "",
        b64_payload.encode("utf-8"),
        content_type="application/json",
    )
    assert code == 200 and json.loads(body)["sha256_verified"] is True

    code, _, _ = handle_api_request("POST", "/api/rfpack", "", b"not-a-zip")
    assert code == 400

    code, _, _ = handle_api_request(
        "POST", "/api/rfpack", "", b"x" * (MAX_RFPACK_UPLOAD_BYTES + 1)
    )
    assert code == 413


def test_web_demo_and_no_bare_pypi_install() -> None:
    demo = REPO_ROOT / "docs" / "web-demo" / "index.html"
    assert demo.is_file()
    txt = demo.read_text(encoding="utf-8")
    urls = re.findall(r"https?://[^\s\"'<>]+", txt)
    assert all(u == "http://www.w3.org/2000/svg" for u in urls), f"External URLs found: {urls}"

    demo_readme = (REPO_ROOT / "docs" / "web-demo" / "README.md").read_text(encoding="utf-8")
    assert "NOT enabled" in demo_readme

    for rel in (
        "README.md",
        "README_zh.md",
        "AGENTS.md",
        "docs/TUTORIAL.md",
        "docs/TUTORIAL_zh.md",
        "docs/ARCHITECTURE.md",
        "src/rfauto_contract/integrations/mcp_server.py",
    ):
        content = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert 'pip install "rfauto-contract[mcp]"' not in content, rel
        assert 'pip install "rf-contract[mcp]"' not in content, rel
        assert "pip install rfauto-contract\n" not in content, rel
