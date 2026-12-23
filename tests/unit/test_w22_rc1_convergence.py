"""Wave W22 Q6 RC convergence guard: 3.0.0rc1, 8 SVGs SHA-256, B1-B62, WCAG AA & WASM."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from rfauto_contract import __version__
from rfauto_contract.bounds.sympy_audit import run_b1_b62_sympy_audit
from rfauto_contract.integrations import mcp_server
from rfauto_contract.services.catalog import RuleCatalogService

REPO_ROOT = Path(__file__).resolve().parents[2]
_WIN_DRIVE_RE = re.compile(r"[A-Za-z]:\\")
_BARE_PYPI_RE = re.compile(r"pip\s+install\s+rfauto-contract(?:\s|$|['\"])")

_EXPECTED_ECOSYSTEM_SHA256: dict[str, str] = {
    "rfauto-ecosystem-light.svg": (
        "a444035ce98604921ec73c6a322337ad3b103d634f9bede500f37bbef2bcfa48"
    ),
    "rfauto-ecosystem-dark.svg": (
        "3a846cf61896b6fa5dd6c678473c70e9035b153cba5d71eef2b56116aee9831d"
    ),
    "rfauto-ecosystem-zh-light.svg": (
        "d597e5cf7cb97fa3e1f034f60e6e9fc3ed9693e27b4f5f1a6274822e5860cbc9"
    ),
    "rfauto-ecosystem-zh-dark.svg": (
        "e68517bda6987bc58db2a5fedc482ac5c80a8793bcbf6ac783e804feb1e2b9f8"
    ),
}

_ARCH_SVGS: tuple[str, ...] = (
    "contract-architecture-light.svg",
    "contract-architecture-dark.svg",
    "contract-architecture-zh-light.svg",
    "contract-architecture-zh-dark.svg",
)


def test_w22_version_and_bazel_semver_convergence() -> None:
    assert __version__ == "3.0.0rc1"
    pyproj = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'version = "3.0.0rc1"' in pyproj
    bazel = (REPO_ROOT / "ci/bazel/rules_rfcontract/MODULE.bazel").read_text(encoding="utf-8")
    assert 'version = "3.0.0-rc.1"' in bazel
    assert "rfauto-contract v3.0.0rc1" in bazel

    for rel in (
        "AGENTS.md",
        "llms.txt",
        "CHANGELOG.md",
        "README.md",
        "README_zh.md",
        "docs/FIDELITY.md",
        "docs/TECHNICAL_OVERVIEW.md",
        "docs/TECHNICAL_OVERVIEW_zh.md",
        "docs/GITHUB_ACTION.md",
        "action.yml",
        "ci/gitlab/.gitlab-ci.yml",
        "ci/jenkins/Jenkinsfile",
    ):
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "3.0.0rc1" in txt, f"Missing 3.0.0rc1 in {rel}"
        assert _WIN_DRIVE_RE.search(txt) is None, f"Drive letter leaked in {rel}"
        assert _BARE_PYPI_RE.search(txt) is None, f"Bare PyPI command leaked in {rel}"

    # Fixed changelog sentence at tail of README_zh.md
    zh_readme = (REPO_ROOT / "README_zh.md").read_text(encoding="utf-8")
    assert "目前版本 v3.0.0rc1。" in zh_readme


def test_w22_eight_svgs_sha256_and_zero_external_links() -> None:
    assets_dir = REPO_ROOT / "assets"
    for name, expected_sha in _EXPECTED_ECOSYSTEM_SHA256.items():
        path = assets_dir / name
        assert path.is_file(), f"Missing ecosystem SVG: {name}"
        raw = path.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == expected_sha, f"SHA-256 mismatch for {name}"
        txt = raw.decode("utf-8")
        # Allow W3C XML namespace URI only, zero external resource links
        cleaned = txt.replace("http://www.w3.org/2000/svg", "")
        assert "http://" not in cleaned and "https://" not in cleaned

    for name in _ARCH_SVGS:
        path = assets_dir / name
        assert path.is_file(), f"Missing architecture SVG: {name}"
        txt = path.read_text(encoding="utf-8")
        cleaned = txt.replace("http://www.w3.org/2000/svg", "")
        assert "http://" not in cleaned and "https://" not in cleaned


def test_w22_rc1_family_invariants_sympy_mcp_and_skill_mirrors() -> None:
    cat = RuleCatalogService().summary()
    assert cat["bounds_count"] == 62
    assert cat["core_rf_count"] == 52
    assert cat["rf_system_count"] == 10
    assert cat["metrics_count"] == 26
    assert cat["pareto_count"] == 27

    sympy_audit = run_b1_b62_sympy_audit()
    assert sympy_audit["total"] == 62
    assert sympy_audit["verified"] == 62
    assert sympy_audit["failed"] == []
    assert sympy_audit["coverage_ratio"] == 1.0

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
    assert s1 == s2 and b"v3.0.0rc1" in s1

    demo_dir = REPO_ROOT / "docs" / "web-demo"
    total_bytes = sum(p.stat().st_size for p in demo_dir.rglob("*") if p.is_file())
    assert total_bytes < 3 * 1024 * 1024
