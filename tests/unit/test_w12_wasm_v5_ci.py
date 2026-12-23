"""Wave W12 tests: offline WASM 1.0 bundle, Loop Bench v5.0 APIs, enterprise CI & v2.0.0."""

from __future__ import annotations

import json
import re
from pathlib import Path

from rfauto_contract import __version__
from rfauto_contract.services.catalog import RuleCatalogService
from rfauto_contract.web.api import handle_api_request

REPO_ROOT = Path(__file__).resolve().parents[2]
_WIN_DRIVE_RE = re.compile(r"[A-Za-z]:\\")
_BARE_PYPI_RE = re.compile(r"pip\s+install\s+rfauto-contract(?:\s|$|['\"])")


def _post(path: str, payload: dict[str, object]) -> tuple[int, dict[str, object]]:
    code, _, body = handle_api_request(
        "POST",
        path,
        "",
        json.dumps(payload).encode("utf-8"),
        content_type="application/json",
    )
    return code, json.loads(body.decode("utf-8"))


def test_w12_loop_bench_v5_all_five_routes() -> None:
    # 1. SI/PI PAM4
    st, d_si = _post("/api/sipi", {"bit_rate_gbps": 112.0, "modulation": "pam4"})
    assert st == 200 and d_si["derived"] is True
    assert d_si["status"] in ("PASS", "FAIL", "WARN", "OUT_OF_SCOPE")

    # 2. PDN
    st, d_pdn = _post("/api/pdn", {"vdd_v": 1.0, "delta_i_max_a": 10.0, "ripple_pct": 5.0})
    assert st == 200 and d_pdn["derived"] is True
    assert d_pdn["rule_id"] == "checks.pdn.signoff"

    # 3. X-Param / Load-Pull (valid + HARD_VIOLATION exit_code == 2)
    st, d_xp_ok = _post("/api/xparam", {"mode": "valid"})
    assert st == 200 and d_xp_ok["status"] == "PASS" and d_xp_ok["exit_code"] == 0
    st, d_xp_bad = _post("/api/xparam", {"mode": "violation"})
    assert st == 200 and d_xp_bad["tier"] == "HARD_VIOLATION" and d_xp_bad["exit_code"] == 2

    # 4. Fleet joint corner + GUM MC yield
    st, d_fl = _post("/api/fleet", {"min_yield": 0.9, "u_std": 0.25})
    assert st == 200 and d_fl["status"] == "PASS"
    assert float(str(d_fl["clopper_pearson_lower"])) >= 0.9

    # 5. formal_proof (feasible, infeasible minimal UNSAT core, seal verify)
    st, d_fp_ok = _post("/api/formal-proof", {"mode": "feasible"})
    assert st == 200 and d_fp_ok["feasible"] is True and d_fp_ok["verified"] is True
    st, d_fp_bad = _post("/api/formal-proof", {"mode": "infeasible"})
    assert st == 200 and d_fp_bad["feasible"] is False
    assert d_fp_bad["unsat_core"] == ["bode_fano", "min_fbw", "min_rl"]
    st, d_ver = _post("/api/formal-proof", {"verify_proof": dict(d_fp_ok, feasible=False)})
    assert st == 200 and d_ver["seal_valid"] is False


def test_w12_offline_wasm_bundle_and_enterprise_ci_templates() -> None:
    demo_dir = REPO_ROOT / "docs" / "web-demo"
    wasm = (demo_dir / "rfcontract_core.wasm").read_bytes()
    assert wasm[:8] == b"\x00asm\x01\x00\x00\x00"
    total_bytes = sum(p.stat().st_size for p in demo_dir.iterdir() if p.is_file())
    assert total_bytes < 3 * 1024 * 1024
    demo_html = (demo_dir / "index.html").read_text(encoding="utf-8")
    assert "http://" not in demo_html and "https://" not in demo_html
    assert "oscilloscope" not in demo_html.lower()

    ci_files = (
        "ci/gitlab/.gitlab-ci.yml",
        "ci/jenkins/Jenkinsfile",
        "ci/bazel/rules_rfcontract/MODULE.bazel",
        "ci/bazel/rules_rfcontract/defs.bzl",
        "ci/bazel/rules_rfcontract/BUILD.bazel",
        "ci/bazel/rules_rfcontract/README.md",
    )
    for rel in ci_files:
        p = REPO_ROOT / rel
        assert p.is_file(), f"Missing CI template {rel}"
        txt = p.read_text(encoding="utf-8")
        assert _BARE_PYPI_RE.search(txt) is None, f"Bare PyPI install leaked in {rel}"
        assert _WIN_DRIVE_RE.search(txt) is None, f"Windows drive path leaked in {rel}"


def test_w12_v200_invariants_and_hygiene() -> None:
    assert __version__ == "3.0.0rc1"
    cat = RuleCatalogService().summary()
    assert cat["bounds_count"] == 62
    assert cat["core_rf_count"] == 52
    assert cat["rf_system_count"] == 10
    assert cat["metrics_count"] == 26

    s1 = (REPO_ROOT / "skills/rfauto-contract/SKILL.md").read_bytes()
    s2 = (REPO_ROOT / ".agents/skills/rfauto-contract/SKILL.md").read_bytes()
    assert s1 == s2

    for rel in (
        "scripts/build_offline_wasm_demo.py",
        "src/rfauto_contract/web/routes/v5_routes.py",
        "tests/unit/test_w12_wasm_v5_ci.py",
    ):
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert _WIN_DRIVE_RE.search(txt) is None, f"Windows drive path leaked in {rel}"
