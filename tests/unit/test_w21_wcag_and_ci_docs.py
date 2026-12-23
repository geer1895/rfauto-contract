"""Wave W21 tests: WCAG 2.1 AA contrast & a11y audit, full-stack CI templates, WASM & v3.0.0rc1."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import yaml

from rfauto_contract import __version__
from rfauto_contract.integrations import mcp_server
from rfauto_contract.services.catalog import RuleCatalogService
from rfauto_contract.web.i18n import I18N

REPO_ROOT = Path(__file__).resolve().parents[2]
STATIC_DIR = REPO_ROOT / "src" / "rfauto_contract" / "web" / "static"
_WIN_DRIVE_RE = re.compile(r"[A-Za-z]:\\")
_BARE_PYPI_RE = re.compile(r"pip\s+install\s+rfauto-contract(?:\s|$|['\"])")


def _rel_luminance(hex_color: str) -> float:
    h = hex_color.lstrip("#")
    rgb = [int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
    lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def _contrast_ratio(fg: str, bg: str) -> float:
    l1, l2 = sorted([_rel_luminance(fg), _rel_luminance(bg)], reverse=True)
    return (l1 + 0.05) / (l2 + 0.05)


def _parse_theme_vars(css: str) -> tuple[dict[str, str], dict[str, str]]:
    dark_blk, rest = css.split('[data-theme="light"]', 1)
    light_blk = rest.split(":root {", 1)[0]
    pat = re.compile(r"(--[a-z0-9-]+):\s*(#[0-9A-Fa-f]{6})")
    return dict(pat.findall(dark_blk)), dict(pat.findall(light_blk))


def test_w21_wcag_aa_dual_theme_contrast_and_copper_dim_guard() -> None:
    tokens_css = (STATIC_DIR / "tokens.css").read_text(encoding="utf-8")
    comp_css = (STATIC_DIR / "components.css").read_text(encoding="utf-8")
    layout_css = (STATIC_DIR / "layout.css").read_text(encoding="utf-8")

    # Zero stale v0.9.0 CSS headers
    assert "v0.9.0" not in tokens_css
    assert "v0.9.0" not in comp_css
    assert "v3.0.0rc1" in tokens_css and "v3.0.0rc1" in comp_css

    dark_vars, light_vars = _parse_theme_vars(tokens_css)
    fg_tokens = (
        "--t1",
        "--t2",
        "--t3",
        "--copper",
        "--int",
        "--pass",
        "--fail",
        "--partial",
        "--undec",
    )
    bg_tokens = ("--canvas", "--surface", "--raised", "--overlay", "--plot")

    for theme_name, tv in (("Bench Dark", dark_vars), ("Lab Paper", light_vars)):
        for fg in fg_tokens:
            for bg in bg_tokens:
                ratio = _contrast_ratio(tv[fg], tv[bg])
                assert ratio >= 4.5, (
                    f"{theme_name} WCAG AA fail: {fg} ({tv[fg]}) on {bg} ({tv[bg]}) = {ratio:.2f}:1"
                )
        ink_ratio = _contrast_ratio(tv["--int-ink"], tv["--int"])
        assert ink_ratio >= 4.5, f"{theme_name} --int-ink on --int = {ink_ratio:.2f}:1"
        for bg in ("--canvas", "--surface", "--raised"):
            focus_ratio = _contrast_ratio(tv["--int"], tv[bg])
            assert focus_ratio >= 3.0, f"{theme_name} focus ring on {bg} = {focus_ratio:.2f}:1"

    # Never use low-contrast --copper-dim as foreground text color
    for name, css in (
        ("tokens.css", tokens_css),
        ("components.css", comp_css),
        ("layout.css", layout_css),
    ):
        assert re.search(r"(?<![-\w])color\s*:\s*var\(--copper-dim\)", css) is None, (
            f"Foreground text color uses --copper-dim in {name}"
        )

    # High-contrast ::selection uses --int / --int-ink
    assert "::selection { background: var(--int); color: var(--int-ink); }" in layout_css


def test_w21_html_a11y_skip_link_aria_and_focus_visible() -> None:
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    comp_css = (STATIC_DIR / "components.css").read_text(encoding="utf-8")

    # Skip link & main landmark
    assert 'class="rf-skip-link" href="#main-content"' in html
    assert 'id="main-content" tabindex="-1"' in html
    assert "skip_main" in I18N and set(I18N["skip_main"].keys()) == {"zh", "en"}
    assert "<" not in I18N["skip_main"]["zh"] and ">" not in I18N["skip_main"]["zh"]
    assert "<" not in I18N["skip_main"]["en"] and ">" not in I18N["skip_main"]["en"]

    # Live status region, tablist/tabpanel roles, and icon-button label
    assert 'role="status" aria-live="polite"' in html
    assert 'id="v5Tabs" role="tablist" aria-label=' in html
    assert html.count('role="tabpanel"') >= 7
    assert 'id="glossaryClose" aria-label="Close glossary"' in html

    # Global focus-visible styling & skip-link styles
    assert ".rf-skip-link:focus-visible" in comp_css
    assert "[tabindex]:focus-visible" in comp_css

    # Zero external CDN & zero banned term
    assert "http://" not in html and "https://" not in html
    assert "oscilloscope" not in html.lower()
    assert "?v=3.0.0rc1" in html


def test_w21_fullstack_ci_templates_wasm_and_invariants() -> None:
    # 1. YAML syntax & version sync on GitHub Actions & GitLab CI
    root_action = yaml.safe_load((REPO_ROOT / "action.yml").read_text(encoding="utf-8"))
    assert root_action["inputs"]["version"]["default"] == "v3.0.0rc1"
    gate_action = yaml.safe_load(
        (REPO_ROOT / ".github/actions/rfauto-contract-gate/action.yml").read_text(encoding="utf-8")
    )
    assert gate_action["runs"]["using"] == "composite"
    gitlab_ci = yaml.safe_load((REPO_ROOT / "ci/gitlab/.gitlab-ci.yml").read_text(encoding="utf-8"))
    assert gitlab_ci["variables"]["RFCONTRACT_REF"] == "v3.0.0rc1"

    # 2. Jenkinsfile & Bazel MODULE.bazel version sync
    jenkins = (REPO_ROOT / "ci/jenkins/Jenkinsfile").read_text(encoding="utf-8")
    assert "RFCONTRACT_REF = 'v3.0.0rc1'" in jenkins
    bazel_mod = (REPO_ROOT / "ci/bazel/rules_rfcontract/MODULE.bazel").read_text(encoding="utf-8")
    assert 'version = "3.0.0-rc.1"' in bazel_mod

    # 3. Full-stack docs & zero PyPI / zero Windows drive letters
    gh_doc = (REPO_ROOT / "docs/GITHUB_ACTION.md").read_text(encoding="utf-8")
    for token in ("GitLab CI", "Jenkins", "Bazel", "Offline WASM Demo", "v3.0.0rc1"):
        assert token in gh_doc, f"Missing {token} section in docs/GITHUB_ACTION.md"

    for rel in (
        "action.yml",
        ".github/actions/rfauto-contract-gate/action.yml",
        "ci/gitlab/.gitlab-ci.yml",
        "ci/jenkins/Jenkinsfile",
        "ci/bazel/rules_rfcontract/MODULE.bazel",
        "ci/bazel/rules_rfcontract/BUILD.bazel",
        "docs/GITHUB_ACTION.md",
        "src/rfauto_contract/web/static/tokens.css",
        "src/rfauto_contract/web/static/components.css",
        "src/rfauto_contract/web/static/layout.css",
        "src/rfauto_contract/web/static/index.html",
        "tests/unit/test_w21_wcag_and_ci_docs.py",
    ):
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert _WIN_DRIVE_RE.search(txt) is None, f"Drive letter leaked in {rel}"
        assert _BARE_PYPI_RE.search(txt) is None, f"Bare PyPI command leaked in {rel}"

    # 4. Offline WASM bundle check (< 3 MB)
    demo_dir = REPO_ROOT / "docs" / "web-demo"
    total_bytes = sum(p.stat().st_size for p in demo_dir.rglob("*") if p.is_file())
    assert total_bytes < 3 * 1024 * 1024, f"WASM demo exceeds 3 MB: {total_bytes}"
    proc = subprocess.run(
        ["node", "--test", str(REPO_ROOT / "tests/js/test_offline_wasm_demo.mjs")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr

    # 5. Version & catalog invariants
    assert __version__ == "3.0.0rc1"
    cat = RuleCatalogService().summary()
    assert cat["bounds_count"] == 62
    assert cat["core_rf_count"] == 52
    assert cat["rf_system_count"] == 10
    assert cat["metrics_count"] == 26
    assert cat["pareto_count"] == 27
    tool_fns = [
        n
        for n, o in vars(mcp_server).items()
        if n.startswith("rf_") and not n.startswith("rf_resource_") and callable(o)
    ]
    res_fns = [
        n for n, o in vars(mcp_server).items() if n.startswith("rf_resource_") and callable(o)
    ]
    assert len(tool_fns) == 12
    assert len(res_fns) == 2

    s1 = (REPO_ROOT / "skills/rfauto-contract/SKILL.md").read_bytes()
    s2 = (REPO_ROOT / ".agents/skills/rfauto-contract/SKILL.md").read_bytes()
    assert s1 == s2
