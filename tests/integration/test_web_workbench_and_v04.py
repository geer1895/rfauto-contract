"""Wave 4 tests: Web Workbench API & live HTTP server, HTML Dashboard v2, CLI rules/batch."""

from __future__ import annotations

import json
import threading
import urllib.request
from pathlib import Path

from typer.testing import CliRunner

from rfauto_contract.integrations.cli import app
from rfauto_contract.web import create_workbench_server, handle_api_request

runner = CliRunner()
DATASET_DIR = Path(__file__).resolve().parents[2] / "datasets" / "real_world"


def test_web_api_all_endpoints_and_security() -> None:
    code, _, body = handle_api_request("GET", "/api/health", "", b"", DATASET_DIR)
    assert code == 200
    assert json.loads(body)["version"] == "1.10.0"

    code, _, body = handle_api_request("GET", "/api/catalog", "", b"", DATASET_DIR)
    cat = json.loads(body)
    assert code == 200
    assert cat["bounds_count"] == 41
    assert cat["pareto_count"] == 27
    assert cat["metrics_count"] >= 26

    code, _, body = handle_api_request(
        "GET", "/api/datasets", "q=bfu520&page=1&page_size=20", b"", DATASET_DIR
    )
    ds = json.loads(body)
    assert code == 200
    assert ds["total_available"] >= 2500
    assert ds["matched"] >= 1
    assert "origins" in ds and "bands" in ds

    # Path traversal blocked strictly with 400.
    code, _, _ = handle_api_request(
        "POST",
        "/api/diagnose",
        "",
        json.dumps({"dataset": "../../pyproject.toml"}).encode("utf-8"),
        DATASET_DIR,
    )
    assert code == 400

    # Diagnose real BFU520 dataset + interactive chart payload.
    code, _, body = handle_api_request(
        "POST",
        "/api/diagnose",
        "",
        json.dumps({"dataset": "BFU520_05V0_010mA_NF_SP.s2p", "origin": "vna_measurement"}).encode(
            "utf-8"
        ),
        DATASET_DIR,
    )
    assert code == 200
    diag = json.loads(body)
    assert diag["report"]["metadata"]["has_noise"] is True
    assert len(diag["charts"]["freq_ghz"]) == 37

    # Diagnose uploaded inline .s1p content.
    s1p_text = (
        "# GHz S RI R 50\n"
        "1.0 0.1 0.0\n2.0 0.12 -0.05\n3.0 0.15 -0.1\n4.0 0.18 -0.12\n"
        "5.0 0.2 -0.15\n6.0 0.22 -0.18\n7.0 0.24 -0.2\n8.0 0.25 -0.22\n"
    )
    code, _, body = handle_api_request(
        "POST",
        "/api/diagnose",
        "",
        json.dumps({"filename": "inline.s1p", "content": s1p_text}).encode("utf-8"),
        DATASET_DIR,
    )
    assert code == 200
    assert json.loads(body)["charts"]["n_ports"] == 1

    # Live bounds evaluation on B19 balun_cmrr.
    code, _, body = handle_api_request(
        "POST",
        "/api/bounds",
        "",
        json.dumps(
            {
                "rule_key": "balun_cmrr",
                "config": {
                    "amp_imbalance_db": 0.5,
                    "phase_imbalance_deg": 5.0,
                    "target_cmrr_db": 40.0,
                },
            }
        ).encode("utf-8"),
        DATASET_DIR,
    )
    assert code == 200
    assert json.loads(body)["report"]["exit_code"] == 2

    # Live YAML verify against real BFU520 dataset.
    yml = (
        'schema_version: "0.1"\n'
        'name: "API Verify"\n'
        "device:\n  passive: false\n  reciprocal: false\n  num_ports: 2\n"
        "specs:\n"
        '  - id: nf\n    metric: nfmin_db\n    band: ["600 MHz", "1800 MHz"]\n'
        '    op: "<="\n    limit: "1.5 dB"\n'
        "forensics:\n  check_passivity: false\n  check_reciprocity: false\n"
        "  check_causality: false\n"
    )
    payload = {"contract_yaml": yml, "dataset": "BFU520_05V0_010mA_NF_SP.s2p"}
    code, _, body = handle_api_request(
        "POST",
        "/api/verify",
        "",
        json.dumps(payload).encode("utf-8"),
        DATASET_DIR,
    )
    assert code == 200
    assert json.loads(body)["report"]["exit_code"] == 0


def test_live_workbench_http_server_ephemeral_port() -> None:
    srv = create_workbench_server("127.0.0.1", 0, DATASET_DIR)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as resp:
            html = resp.read().decode("utf-8")
            assert resp.status == 200
            assert "rfauto · Contract — 射频物理契约检验台" in html
            assert "/static/app.js" in html
            assert resp.headers.get("X-Content-Type-Options") == "nosniff"
            assert "default-src 'self'" in (resp.headers.get("Content-Security-Policy") or "")
            assert "http://" not in html and "https://" not in html

        # Verify modular static assets & /api/i18n serve cleanly with zero external URLs
        for asset in (
            "/static/tokens.css",
            "/static/components.css",
            "/static/layout.css",
            "/static/state.js",
            "/static/api.js",
            "/static/viz.js",
            "/static/bench_tools.js",
            "/static/guide.js",
            "/static/view_home.js",
            "/static/view_inspect.js",
            "/static/view_bounds.js",
            "/static/view_compare.js",
            "/static/view_contract.js",
            "/static/app.js",
            "/api/i18n",
            "/api/showcase",
        ):
            with urllib.request.urlopen(f"http://127.0.0.1:{port}{asset}", timeout=5) as resp:
                txt = resp.read().decode("utf-8")
                assert resp.status == 200
                assert "http://" not in txt and "https://" not in txt
                if asset == "/api/showcase":
                    items = json.loads(txt)["items"]
                    assert len(items) == 3
                    for it in items:
                        assert len(it["freq_ghz"]) == len(it["s11_db"])
                        assert len(it["freq_ghz"]) >= 20
                        assert "min_s11_db" in it["metrics"]

        # Verify path traversal on /static/ is blocked
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/static/../api.py", timeout=5)
            raise AssertionError("Expected 404 for static path traversal")
        except urllib.error.HTTPError as exc:
            assert exc.code in (403, 404)

        # Test /api/pareto (coax 30 Ohm optimum)
        p_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/pareto",
            data=json.dumps({"rule_key": "power_handling_breakdown", "config": {}}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(p_req, timeout=5) as resp:
            p_data = json.loads(resp.read().decode("utf-8"))
            assert p_data["curve"] is not None
            assert "30.0" in p_data["curve"]["annotation"]
            assert "Ω" in p_data["curve"]["annotation"]

        # Test /api/diff with 4-port dataset (mixed_mode + pairs)
        d_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/diff",
            data=json.dumps(
                {
                    "base": {"dataset": "Agilent_E5071B.s4p"},
                    "candidate": {"dataset": "RS_ZNB8.s4p"},
                    "arbitrate": True,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(d_req, timeout=10) as resp:
            d_data = json.loads(resp.read().decode("utf-8"))
            assert "mixed_mode" in d_data["base_charts"]
            assert d_data["arbitration"] is not None
            assert isinstance(d_data.get("pair_metrics"), list)

        # Test /api/lmatch exact synthesis
        lm_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/lmatch",
            data=json.dumps(
                {"dataset": "BFU520_05V0_010mA_NF_SP.s2p", "freq_ghz": 1.0, "z0_ohm": 50.0}
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(lm_req, timeout=5) as resp:
            lm_data = json.loads(resp.read().decode("utf-8"))
            assert lm_data["feasible"] is True
            assert lm_data["solutions"][0]["s11_after_db_at_f0"] <= -60.0

        # Test /api/batch multi-corner yield & envelope cloud
        batch_yaml = (
            'schema_version: "0.1"\nname: "Batch MLine"\n'
            "device: {passive: true, reciprocal: true, num_ports: 2}\n"
            "corners: {min_yield: 0.5}\n"
            "specs:\n"
            '  - {id: s21_il, metric: s_db, port_out: 2, port_in: 1, '
            'band: ["1 GHz", "18 GHz"], op: ">=", limit: "-2.0 dB"}\n'
            "forensics: {check_passivity: true, check_reciprocity: true, check_causality: false}\n"
        )
        b_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/batch",
            data=json.dumps(
                {
                    "contract_yaml": batch_yaml,
                    "datasets": [
                        "qucs_prj_mline_hammerstad_hammerstad.s2p",
                        "qucs_prj_mline_hammerstad_kirschning.s2p",
                        "qucs_prj_mline_hammerstad_kobayashi.s2p",
                        "qucs_prj_mline_hammerstad_yamashita.s2p",
                        "qucs_prj_mline_schneider_schneider.s2p",
                        "qucs_prj_mline_wheeler_schneider.s2p",
                    ],
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(b_req, timeout=10) as resp:
            b_data = json.loads(resp.read().decode("utf-8"))
            assert b_data["total_count"] == 6
            assert b_data["passed_count"] == 6
            assert b_data["worst_margin"] is not None
            assert len(b_data["envelopes"]) == 6
            assert b_data["yield_lcb_95"] is not None

        # Test /api/export (html & yaml)
        e_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/export",
            data=json.dumps(
                {"dataset": "BFU520_05V0_010mA_NF_SP.s2p", "format": "yaml"}
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(e_req, timeout=5) as resp:
            e_data = json.loads(resp.read().decode("utf-8"))
            assert e_data["format"] == "yaml" and "schema_version" in e_data["content"]

        # Test /api/export (html v3) and 413 oversized payload guard
        eh_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/export",
            data=json.dumps(
                {"dataset": "BFU520_05V0_010mA_NF_SP.s2p", "format": "html"}
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(eh_req, timeout=5) as resp:
            eh_data = json.loads(resp.read().decode("utf-8"))
            assert eh_data["format"] == "html"
            assert "http://" not in eh_data["content"] and "https://" not in eh_data["content"]

        code_400, _, _ = handle_api_request("POST", "/api/diagnose", "", b"{bad", DATASET_DIR)
        assert code_400 == 400
        code_404, _, _ = handle_api_request("GET", "/api/nope", "", b"", DATASET_DIR)
        assert code_404 == 404
        code_miss, _, _ = handle_api_request("POST", "/api/pareto", "", b"{}", DATASET_DIR)
        assert code_miss == 400
        code_diff, _, _ = handle_api_request("POST", "/api/diff", "", b"{}", DATASET_DIR)
        assert code_diff == 400

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=5) as resp:
            assert json.loads(resp.read().decode("utf-8"))["status"] == "ok"

        # Test /api/self-test (6 calibrated controls)
        st_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/self-test",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(st_req, timeout=10) as resp:
            st_data = json.loads(resp.read().decode("utf-8"))
            assert st_data["passed"] is True and st_data["total_count"] == 6

        # Test /api/cascade waterfall endpoint
        cas_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/cascade",
            data=json.dumps(
                {
                    "stages": [
                        {"name": "LNA", "gain_db": 18, "nf_db": 1.1, "iip3_dbm": 4},
                        {"name": "Mixer", "gain_db": -6, "nf_db": 7.5, "iip3_dbm": 12},
                    ]
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(cas_req, timeout=5) as resp:
            cas_data = json.loads(resp.read().decode("utf-8"))
            assert len(cas_data["stages"]) == 2
            assert cas_data["total_gain_db"] == 12.0

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/bounds",
            data=json.dumps(
                {
                    "rule_key": "waveguide_cutoff",
                    "config": {
                        "geometry": "rectangular",
                        "a": "22.86 mm",
                        "b": "10.16 mm",
                        "freq": "10 GHz",
                    },
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            assert json.loads(resp.read().decode("utf-8"))["report"]["exit_code"] == 0
    finally:
        srv.shutdown()
        srv.server_close()


def test_cli_rules_batch_diagnose_and_html_v2_offline(tmp_path: Path) -> None:
    r_rules = runner.invoke(app, ["rules", "--json"])
    assert r_rules.exit_code == 0
    cat = json.loads(r_rules.stdout)
    assert cat["bounds_count"] == 41
    assert cat["metrics_count"] >= 26

    ex_dir = Path(__file__).resolve().parents[2] / "examples" / "active_lna_small_signal" / "data"
    out_json = tmp_path / "batch.json"
    r_batch = runner.invoke(
        app,
        ["batch-diagnose", str(ex_dir), "--no-cache", "--workers", "2", "--out", str(out_json)],
    )
    assert r_batch.exit_code == 0
    assert json.loads(out_json.read_text(encoding="utf-8"))["parsed_ok"] == 2

    html_out = tmp_path / "dash_v2.html"
    r_diag = runner.invoke(
        app,
        [
            "diagnose",
            str(DATASET_DIR / "BFU520_05V0_010mA_NF_SP.s2p"),
            "--origin",
            "vna_measurement",
            "--html",
            str(html_out),
        ],
    )
    assert r_diag.exit_code == 0
    html_text = html_out.read_text(encoding="utf-8")
    assert "cvBode" in html_text and "cvSmith" in html_text and "cvTdr" in html_text
    assert "toggleTheme()" in html_text
    assert "http://" not in html_text and "https://" not in html_text


def test_web_api_unknown_bound_key_422_and_ui_qa_fixes() -> None:
    """P1 regressions (#510/#511): HTTP 422 on unknown bound keys, valid CSS vars, 41 counts."""
    # 1) POST /api/bounds with unknown rule key -> HTTP 422 + exit_code=3
    code, _, body = handle_api_request(
        "POST",
        "/api/bounds",
        "",
        json.dumps({"rule_key": "no_such_rule_xyz", "config": {}}).encode("utf-8"),
        DATASET_DIR,
    )
    assert code == 422
    b_doc = json.loads(body)
    assert b_doc["exit_code"] == 3
    assert b_doc["report"]["exit_code"] == 3
    assert b_doc["report"]["overall_status"] == "ERROR"

    # 2) POST /api/bounds with known rule + unknown config key -> HTTP 422 + exit_code=3
    code, _, body = handle_api_request(
        "POST",
        "/api/bounds",
        "",
        json.dumps(
            {"rule_key": "balun_cmrr", "config": {"bogus_key_abc": 1.0}}
        ).encode("utf-8"),
        DATASET_DIR,
    )
    assert code == 422
    assert json.loads(body)["exit_code"] == 3

    # 3) POST /api/verify with unknown rule key -> HTTP 422 + exit_code=3
    yml_bad_rule = (
        'schema_version: "0.1"\n'
        'name: "Bad Rule Key"\n'
        "device:\n  passive: true\n  reciprocal: true\n  num_ports: 2\n"
        "bounds:\n  no_such_rule_xyz: {}\n"
    )
    code, _, body = handle_api_request(
        "POST",
        "/api/verify",
        "",
        json.dumps({"contract_yaml": yml_bad_rule}).encode("utf-8"),
        DATASET_DIR,
    )
    assert code == 422
    v_doc = json.loads(body)
    assert v_doc["exit_code"] == 3
    assert v_doc["report"]["overall_status"] == "ERROR"

    # 4) CSS token fix & zero stale "40" built-in bound counts in live UI strings/HTML/JS
    web_root = Path(__file__).resolve().parents[2] / "src" / "rfauto_contract" / "web"
    vb_text = (web_root / "static" / "view_bounds.js").read_text(encoding="utf-8")
    assert "var(--ok)" not in vb_text
    assert "var(--err)" not in vb_text
    assert "var(--warn)" not in vb_text
    assert "var(--pass)" in vb_text and "var(--fail)" in vb_text and "var(--partial)" in vb_text

    html_text = (web_root / "static" / "index.html").read_text(encoding="utf-8")
    assert 'id="kpiHomeBounds">41<' in html_text
    assert 'id="bKpiTotal">41<' in html_text
    assert 'id="bKpiCore">31<' in html_text

    code, _, body = handle_api_request("GET", "/api/i18n", "", b"", DATASET_DIR)
    assert code == 200
    i18n_doc = json.loads(body)
    strings_blob = json.dumps(i18n_doc.get("i18n", {}), ensure_ascii=False)
    assert "40 条" not in strings_blob
    assert "40 rules" not in strings_blob
    assert "40 pre-solve" not in strings_blob
    assert "40 SymPy" not in strings_blob
    assert "40 physics bounds" not in strings_blob
    assert "40 Bounds" not in strings_blob
    assert "41" in strings_blob
