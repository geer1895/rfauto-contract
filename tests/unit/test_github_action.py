"""Conformance tests for root composite action.yml, docs, skills mirror, and rfpack."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import yaml

from rfauto_contract import __version__
from rfauto_contract.core.models import NetworkData
from rfauto_contract.io.rfpack import export_rfpack, load_rfpack
from rfauto_contract.io.touchstone import write_touchstone

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_root_composite_action_yml_valid_and_no_pypi() -> None:
    action_path = REPO_ROOT / "action.yml"
    assert action_path.is_file()
    raw = action_path.read_text(encoding="utf-8")
    doc = yaml.safe_load(raw)

    assert doc["runs"]["using"] == "composite"
    for mode in ("check", "diagnose", "diff", "budget"):
        assert mode in raw
    assert "GITHUB_STEP_SUMMARY" in raw
    assert "sarif-file" in doc["outputs"]
    assert "git+https://github.com/geer1895/rfauto-contract.git@" in raw
    assert "pip install rfauto-contract\n" not in raw
    assert 'pip install "rfauto-contract' not in raw
    assert doc["inputs"]["version"]["default"] == f"v{__version__}"


def test_github_action_doc_and_skill_mirror_byte_identical() -> None:
    doc_path = REPO_ROOT / "docs" / "GITHUB_ACTION.md"
    assert doc_path.is_file()
    doc_txt = doc_path.read_text(encoding="utf-8")
    for mode in ("check", "diagnose", "diff", "budget"):
        assert f"`{mode}`" in doc_txt
    assert "pip install rfauto-contract\n" not in doc_txt
    assert 'pip install "rfauto-contract' not in doc_txt

    skill_a = (REPO_ROOT / "skills" / "rfauto-contract" / "SKILL.md").read_bytes()
    skill_b = (REPO_ROOT / ".agents" / "skills" / "rfauto-contract" / "SKILL.md").read_bytes()
    assert skill_a == skill_b


def test_load_rfpack_preserves_valid_relative_json_keys(tmp_path: Path) -> None:
    """Contract C-110-1: valid relative-path JSON entries pass through cleanly."""
    freqs = np.linspace(2e9, 4e9, 11)
    s = np.zeros((11, 2, 2), dtype=np.complex128)
    s[:, 1, 0] = s[:, 0, 1] = 0.9
    s2p = write_touchstone(
        NetworkData(freq_hz=freqs, s=s, z0=np.full(2, 50.0 + 0j)), tmp_path / "nom.s2p"
    )
    bundle = export_rfpack(tmp_path / "extra.rfpack.zip", s2p)
    repacked = tmp_path / "extra_repacked.rfpack.zip"
    with zipfile.ZipFile(bundle, "r") as src, zipfile.ZipFile(repacked, "w") as dst:
        for info in src.infolist():
            data = src.read(info.filename)
            if info.filename == "manifest.json":
                manifest = json.loads(data.decode("utf-8"))
                manifest["files"]["meta/custom_info"] = "meta/custom_info.json"
                data = json.dumps(manifest).encode("utf-8")
            dst.writestr(info.filename, data)
        dst.writestr("meta/custom_info.json", json.dumps({"ok": True, "stage": "rx"}))
    loaded = load_rfpack(repacked)
    assert loaded["sha256_verified"] is True
    assert loaded["payloads"]["meta/custom_info"] == {"ok": True, "stage": "rx"}
