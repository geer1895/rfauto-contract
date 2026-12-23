"""Wave W17 tests: Loop Bench v5.x multiphysics slice, COM waterfall, RFPack v3 10-key inspector."""

from __future__ import annotations

import base64
import json
import re
from pathlib import Path

from rfauto_contract import __version__
from rfauto_contract.services.catalog import RuleCatalogService
from rfauto_contract.web.api import handle_api_request
from rfauto_contract.web.i18n import GLOSSARY, I18N
from rfauto_contract.web.routes.v5_routes import RFPACK_V3_KEYS, _build_demo_rfpack_v3_bytes
from rfauto_contract.web.ui import build_workbench_html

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


def test_w17_multiphysics_slice_three_verdicts_and_nan_guard() -> None:
    st, ok = _post("/api/multiphysics-slice", {"mode": "valid", "field": "temperature_c"})
    assert st == 200
    assert ok["status"] == "PASS"
    assert ok["exit_code"] == 0
    assert ok["derived"] is True
    assert ok["grid_nx"] == 12 and ok["grid_ny"] == 10
    assert len(ok["slice_values"]) == 10 and len(ok["slice_values"][0]) == 12
    assert ok["ruze_loss_db"] is not None and float(str(ok["ruze_loss_db"])) >= 0.0
    assert set(ok["fields"].keys()) == {
        "temperature_c",
        "von_mises_mpa",
        "surface_rms_um",
        "multipactor_margin_db",
    }

    st, fail = _post("/api/multiphysics-slice", {"mode": "fail", "field": "von_mises_mpa"})
    assert st == 200
    assert fail["status"] == "FAIL"
    assert fail["exit_code"] == 1

    st, bad = _post(
        "/api/multiphysics-slice",
        {"mode": "violation", "field": "multipactor_margin_db"},
    )
    assert st == 200
    assert bad["status"] == "HARD_VIOLATION"
    assert bad["exit_code"] == 2

    # Non-physical temperature below absolute zero -> HARD_VIOLATION (exit_code == 2)
    st, cold = _post("/api/multiphysics-slice", {"t_max_c": -300.0})
    assert st == 200
    assert cold["exit_code"] == 2 and cold["status"] == "HARD_VIOLATION"

    # Non-finite string value -> HARD_VIOLATION (exit_code == 2), JSON strictly finite
    st, nan_res = _post("/api/multiphysics-slice", {"von_mises_max_mpa": "nan"})
    assert st == 200
    assert nan_res["exit_code"] == 2 and nan_res["status"] == "HARD_VIOLATION"
    assert nan_res["von_mises_mpa"] is None

    # Unsupported field -> 400
    st, err = _post("/api/multiphysics-slice", {"field": "unknown_field"})
    assert st == 400 and "error" in err


def test_w17_sipi_pulse_response_waterfall_and_eq_gain() -> None:
    st, data = _post(
        "/api/sipi",
        {
            "bit_rate_gbps": 112.0,
            "modulation": "pam4",
            "channel_profile": "lossy",
            "optimize_eq": True,
        },
    )
    assert st == 200
    assert data["derived"] is True
    wf = data["pulse_response_waterfall"]
    assert isinstance(wf, dict)
    assert len(wf["time_ui"]) == len(wf["pulse_no_eq_mv"]) == len(wf["pulse_eq_mv"])
    assert len(wf["time_ui"]) >= 20
    assert wf["cursor_indices"] == list(range(-2, 9))
    assert len(wf["pre_cursors_mv"]) == 2
    assert len(wf["post_cursors_mv"]) == 8
    assert float(wf["com_opt_db"]) > float(wf["com_no_eq_db"]) + 10.0
    assert float(wf["eq_gain_com_db"]) > 10.0
    assert sum(abs(float(x)) for x in wf["optimal_ffe_taps"]) <= 1.0 + 1e-6


def test_w17_rfpack_v3_ten_key_inspector_valid_upload_and_violation() -> None:
    assert len(RFPACK_V3_KEYS) == 10

    # 1. Built-in 10-key demo
    st, demo = _post("/api/rfpack-v3-inspect", {"mode": "demo"})
    assert st == 200
    assert demo["valid"] is True
    assert demo["keys_present_count"] == 10
    assert demo["keys_total_count"] == 10
    assert demo["all_10_present"] is True
    assert demo["sha256_verified"] is True
    assert demo["overall_exit_code"] == 0
    assert [row["key"] for row in demo["keys"]] == list(RFPACK_V3_KEYS)
    for row in demo["keys"]:
        assert row["present"] is True
        assert isinstance(row["sha256"], str) and len(row["sha256"]) == 64

    # 2. Tampered formal_proof + multipactor breakdown -> HARD_VIOLATION exit_code == 2
    st, bad = _post("/api/rfpack-v3-inspect", {"mode": "violation"})
    assert st == 200
    assert bad["overall_exit_code"] == 2
    assert bad["overall_status"] == "HARD_VIOLATION"
    assert bad["v3_keys"]["multipactor_margin"]["exit_code"] == 2
    assert bad["v3_keys"]["formal_proof"]["exit_code"] == 2

    # 3. Real raw .rfpack.zip upload bytes
    raw_zip = _build_demo_rfpack_v3_bytes(violation=False)
    st, _, body = handle_api_request(
        "POST",
        "/api/rfpack-v3-inspect",
        "",
        raw_zip,
        content_type="application/zip",
    )
    assert st == 200
    up = json.loads(body.decode("utf-8"))
    assert up["all_10_present"] is True and up["overall_exit_code"] == 0

    # 4. Base64 JSON upload
    b64 = base64.b64encode(raw_zip).decode("ascii")
    st, up_b64 = _post("/api/rfpack-v3-inspect", {"rfpack_base64": b64})
    assert st == 200 and up_b64["keys_present_count"] == 10


def test_w17_frontend_zero_cdn_bilingual_and_v250_invariants() -> None:
    assert __version__ == "3.0.0rc1"
    cat = RuleCatalogService().summary()
    assert cat["bounds_count"] == 62
    assert cat["core_rf_count"] == 52
    assert cat["rf_system_count"] == 10
    assert cat["metrics_count"] == 26

    wb_html = build_workbench_html()
    for token in (
        "v5Panel-multiphysics",
        "v5Panel-rfpackv3",
        "v5SipiWaterfallHost",
        "v5MpSliceHost",
        "v5RpV3Keys",
        "v5RpV3Drop",
        "?v=3.0.0rc1",
    ):
        assert token in wb_html, f"Missing UI token {token}"
    assert "http://" not in wb_html and "https://" not in wb_html
    assert "oscilloscope" not in wb_html.lower()

    for key in ("v5_tab_mp", "v5_tab_rpv3", "tip_com_waterfall", "tip_mp_slice", "tip_rfpack_v3"):
        assert key in I18N and set(I18N[key].keys()) == {"zh", "en"}
    assert len(GLOSSARY) >= 22

    # Overflow guard CSS remains intact
    static_dir = REPO_ROOT / "src" / "rfauto_contract" / "web" / "static"
    layout_css = (static_dir / "layout.css").read_text(encoding="utf-8")
    comp_css = (static_dir / "components.css").read_text(encoding="utf-8")
    assert ".nx-stack > * { min-width: 0; }" in layout_css
    assert ".v5-svg-host" in comp_css and ".v5-key-grid" in comp_css
    assert "http://" not in (static_dir / "view_v5.js").read_text(encoding="utf-8")
    assert "https://" not in (static_dir / "view_v5.js").read_text(encoding="utf-8")

    # Hygiene checks
    s1 = (REPO_ROOT / "skills/rfauto-contract/SKILL.md").read_bytes()
    s2 = (REPO_ROOT / ".agents/skills/rfauto-contract/SKILL.md").read_bytes()
    assert s1 == s2
    for rel in (
        "src/rfauto_contract/web/routes/v5_routes.py",
        "src/rfauto_contract/web/static/view_v5.js",
        "src/rfauto_contract/web/static/viz.js",
        "tests/unit/test_w17_loopbench_v5x_views.py",
        "action.yml",
        "ci/gitlab/.gitlab-ci.yml",
    ):
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert _WIN_DRIVE_RE.search(txt) is None, f"Drive letter leaked in {rel}"
        assert _BARE_PYPI_RE.search(txt) is None, f"Bare PyPI leaked in {rel}"
