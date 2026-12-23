"""Unit tests for the 2-theme rfauto family UI design system, i18n, and 28 live bounds."""

from __future__ import annotations

import json
from pathlib import Path

from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractReport
from rfauto_contract.reporters.design_tokens import CHART_PALETTES, FAMILY_THEMES
from rfauto_contract.reporters.html_singlefile import SingleFileHtmlReporter
from rfauto_contract.services.catalog import RuleCatalogService
from rfauto_contract.web.api import handle_api_request
from rfauto_contract.web.i18n import (
    CHECK_LABELS,
    GLOSSARY,
    I18N,
    RCA_LABELS,
    RULE_FORMS,
    RULE_LABELS,
)
from rfauto_contract.web.ui import build_workbench_html

DATASET_DIR = Path(__file__).resolve().parents[2] / "datasets" / "real_world"


def test_i18n_keys_are_symmetrical_and_html_free() -> None:
    assert len(I18N) >= 80
    for step_idx in range(1, 7):
        assert f"guide_s{step_idx}_t" in I18N
        assert f"guide_s{step_idx}_d" in I18N
    assert "guide_kbd_hint" in I18N
    for key, val in I18N.items():
        assert set(val.keys()) == {"zh", "en"}, f"Asymmetric langs for {key}"
        for lang, text in val.items():
            assert isinstance(text, str) and text.strip(), f"Empty {lang} for {key}"
            assert "<" not in text and ">" not in text, f"Unexpected HTML tag in {key}.{lang}"
    for key, val in CHECK_LABELS.items():
        assert set(val.keys()) == {"zh", "en"}, f"Asymmetric check label for {key}"
        assert val["zh"].strip() and val["en"].strip()
    expected_rca = {
        "PASSIVITY_VNA_RIPPLE",
        "PASSIVITY_UNCONVERGED_MESH",
        "BANDWIDTH_TOO_NARROW_CAUSALITY",
        "NON_CAUSAL_TDR_PRECURSOR",
        "UNDERSAMPLED_HIDDEN_RESONANCE",
        "HARD_PHYSICS_BOUND_VIOLATION",
        "DUAL_SOLVER_PORT_DELAY_OR_FLIP",
    }
    assert expected_rca.issubset(set(RCA_LABELS.keys()))
    for code, entry in RCA_LABELS.items():
        assert entry["summary_zh"].strip() and entry["summary_en"].strip(), f"Empty RCA {code}"
        assert entry["actions_zh"] and entry["actions_en"], f"Empty RCA actions {code}"


def test_glossary_and_rule_labels_cover_all_28_bounds() -> None:
    assert len(GLOSSARY) >= 8
    for entry in GLOSSARY:
        for field in ("term_zh", "term_en", "desc_zh", "desc_en"):
            assert entry[field].strip()

    bounds = RuleCatalogService().list_bounds()
    assert len(bounds) == 62
    short_keys = {b["short_key"] for b in bounds}
    assert set(RULE_LABELS.keys()) == short_keys
    for key in short_keys:
        assert RULE_LABELS[key]["zh"].strip()
        assert RULE_LABELS[key]["en"].strip()

    for form_key, fields in RULE_FORMS.items():
        assert form_key in short_keys
        assert len(fields) >= 2


def test_family_themes_strictly_two_canonical_styles() -> None:
    assert set(FAMILY_THEMES.keys()) == {"dark", "paper"}
    assert set(CHART_PALETTES.keys()) == {"dark", "paper"}

    dark = FAMILY_THEMES["dark"]
    assert dark["canvas"] == "#0B0F16"
    assert dark["copper"] == "#F0A868"
    assert dark["int"] == "#4D9DFF"
    assert dark["pass"] == "#3DD68C"
    assert dark["fail"] == "#FF6B7A"
    assert dark["undec"] == "#A99CFA"


def test_all_40_bounds_presets_evaluate_live_without_accidental_oos() -> None:
    bounds = RuleCatalogService().list_bounds()
    assert len(bounds) == 62
    for b in bounds:
        key = b["short_key"]
        code, _, body = handle_api_request(
            "POST",
            "/api/bounds",
            "",
            json.dumps(
                {
                    "rule_key": key,
                    "device": b["preset_device"],
                    "config": b["preset_config"],
                }
            ).encode("utf-8"),
            DATASET_DIR,
        )
        assert code == 200, f"HTTP {code} for {key}: {body!r}"
        res = json.loads(body)["report"]["results"][0]
        assert res["status"] != "OUT_OF_SCOPE", f"{key} preset returned OOS: {res['message']}"


def test_workbench_and_html_report_are_bilingual_and_zero_cdn() -> None:
    wb_html = build_workbench_html()
    for token in (
        "langBtn",
        "guideCard",
        "glossaryDrawer",
        "themePill",
        "rfauto · Contract",
        "data-theme",
        "is-insp-collapsed",
        "nxPalette",
        "homeDemoPreview",
        "splitSeg",
        "btab-stab",
        "btab-lmatch",
        "cntBatchPanel",
        "cmpPairMatrix",
        "btab-smatrix",
        "pinMemBtn",
        "smithProbeBox",
        "cascadeBuilder",
        "dsOriginRow",
        "dsBandRow",
        "dsNoiseOnly",
        "dsPager",
        "selfTestBtn",
        "guideProgressFill",
        "guideKbdHint",
        "?v=3.0.0rc1",
    ):
        assert token in wb_html
    assert "oscilloscope" not in wb_html
    assert "http://" not in wb_html
    assert "https://" not in wb_html

    report = ContractReport(
        contract_name="ui_smoke_test",
        overall_status=CheckStatus.PASS,
        exit_code=0,
        results=[
            CheckResult(
                rule_id="forensics.passivity",
                category="forensics",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.PASS,
                measured=0.98,
                limit=1.0,
                margin=0.02,
                units="",
                message="Passive network verified.",
            )
        ],
    )
    rep_html = SingleFileHtmlReporter().render(report)
    for token in ("langBtn", "rfauto · Contract", "toggleTheme", "#0B0F16", "#F0A868"):
        assert token in rep_html
    assert "oscilloscope" not in rep_html
    assert "http://" not in rep_html
    assert "https://" not in rep_html


def test_w14_signoff_css_prevents_horizontal_overflow() -> None:
    static_dir = Path(__file__).resolve().parents[2] / "src" / "rfauto_contract" / "web" / "static"
    layout_css = (static_dir / "layout.css").read_text(encoding="utf-8")
    comp_css = (static_dir / "components.css").read_text(encoding="utf-8")
    assert ".nx-stack > * { min-width: 0; }" in layout_css
    pre_block = comp_css.split(".rf-code-pre {", 1)[1].split("}", 1)[0]
    for prop in (
        "max-width: 100%;",
        "min-width: 0;",
        "box-sizing: border-box;",
        "overflow-x: auto;",
        "white-space: pre-wrap;",
        "overflow-wrap: anywhere;",
    ):
        assert prop in pre_block, f"Missing {prop!r} in .rf-code-pre"
