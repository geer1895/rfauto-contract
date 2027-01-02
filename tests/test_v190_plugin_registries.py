"""Wave 4.1 tests: v1.9.0 4-registry entry_points plugin refactor & modularization."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner

import rfauto_contract
from rfauto_contract.bounds import analytical_bounds
from rfauto_contract.bounds.packs import active, antenna, passive, system
from rfauto_contract.bounds.registry import (
    ENTRY_POINT_GROUP as BOUNDS_EP_GROUP,
)
from rfauto_contract.bounds.registry import (
    create_default_bound_registry,
)
from rfauto_contract.checks.metrics import (
    ENTRY_POINT_GROUP as METRICS_EP_GROUP,
)
from rfauto_contract.checks.metrics import (
    MetricDefinition,
    create_default_metric_registry,
)
from rfauto_contract.checks.registry import (
    ENTRY_POINT_GROUP as CHECKS_EP_GROUP,
)
from rfauto_contract.checks.registry import (
    create_default_check_registry,
)
from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractSpec, NetworkData
from rfauto_contract.integrations.cli import app
from rfauto_contract.io.registry import (
    ENTRY_POINT_GROUP as FORMATS_EP_GROUP,
)
from rfauto_contract.io.registry import (
    FormatReaderSpec,
    create_default_format_registry,
)
from rfauto_contract.io.touchstone import write_touchstone

REPO_ROOT = Path(__file__).resolve().parents[1]
runner = CliRunner()


class _FakeEntryPoint:
    def __init__(self, name: str, group: str, value: str, obj: Any) -> None:
        self.name = name
        self.group = group
        self.value = value
        self._obj = obj

    def load(self) -> Any:
        return self._obj


class _DummyBoundRule:
    rule_id = "bounds.custom_plugin_test"
    provenance = "unit-test"

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        return True, ["test"], ""

    def evaluate(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> CheckResult:
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.PASS,
            message="ok",
        )


class _DummyCheckRule:
    rule_id = "checks.custom_plugin_test"

    def evaluate(
        self,
        spec: ContractSpec,
        nominal: NetworkData | None,
        *,
        secondary: NetworkData | None = None,
        corners: list[NetworkData] | None = None,
    ) -> list[CheckResult]:
        return []


def test_version_and_pyproject_entry_points_declared() -> None:
    assert rfauto_contract.__version__ == "1.10.1"
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert data["project"]["version"] == "1.10.1"
    eps = data["project"]["entry-points"]
    for group in (BOUNDS_EP_GROUP, METRICS_EP_GROUP, CHECKS_EP_GROUP, FORMATS_EP_GROUP):
        assert group in eps, f"Missing entry-point group {group!r} in pyproject.toml"


def test_docs_fidelity_and_skill_mirror_sync() -> None:
    fidelity = (REPO_ROOT / "docs" / "FIDELITY.md").read_text(encoding="utf-8")
    assert "linprog 求解最大内接 Chebyshev 球" not in fidelity
    assert "v1.10.1" in fidelity
    s1 = (REPO_ROOT / "skills" / "rfauto-contract" / "SKILL.md").read_bytes()
    s2 = (REPO_ROOT / ".agents" / "skills" / "rfauto-contract" / "SKILL.md").read_bytes()
    assert hashlib.sha256(s1).hexdigest() == hashlib.sha256(s2).hexdigest()


def test_bound_registry_lazy_in_fresh_subprocess() -> None:
    code = (
        "import sys; "
        "from rfauto_contract.bounds.registry import create_default_bound_registry; "
        "reg = create_default_bound_registry(load_entry_points=False); "
        "ids = reg.list_rule_ids(); "
        "assert len(ids) == 41, len(ids); "
        "assert reg.loaded_rule_ids() == []; "
        "loaded_packs = [m for m in sys.modules if m.startswith('rfauto_contract.bounds.packs.')]; "
        "assert loaded_packs == [], loaded_packs; "
        "r = reg.get('chu'); "
        "assert r is not None and r.rule_id == 'bounds.chu_harrington'; "
        "assert reg.loaded_rule_ids() == ['bounds.chu_harrington']; "
        "print('LAZY_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "LAZY_OK" in proc.stdout


def test_analytical_bounds_facade_matches_domain_packs() -> None:
    pack_rules = (
        passive.get_rules() + active.get_rules() + antenna.get_rules() + system.get_rules()
    )
    assert len(passive.get_rules()) == 14
    assert len(active.get_rules()) == 4
    assert len(antenna.get_rules()) == 4
    assert len(system.get_rules()) == 10
    assert len(pack_rules) == 32
    for rule_obj, _aliases in pack_rules:
        cls_name = type(rule_obj).__name__
        assert getattr(analytical_bounds, cls_name) is type(rule_obj)
        assert getattr(rfauto_contract.bounds, cls_name) is type(rule_obj)
    assert analytical_bounds._DB_PER_NEPER == passive._DB_PER_NEPER
    assert analytical_bounds._ALPHA_D_DB_COEFF == passive._ALPHA_D_DB_COEFF
    assert (
        analytical_bounds.EXACT_CUBIC_IIP3_MINUS_IP1DB_DB
        == system.EXACT_CUBIC_IIP3_MINUS_IP1DB_DB
    )


def test_all_four_registries_entry_point_discovery(monkeypatch: pytest.MonkeyPatch) -> None:
    def _dummy_metric(
        net: NetworkData,
        rule: Any,
        mask: Any,
        pairs: Any,
    ) -> tuple[Any, float, str]:
        return np.zeros(int(np.sum(mask)), dtype=np.float64), 0.0, "dB"

    ep_map: dict[str, list[_FakeEntryPoint]] = {
        BOUNDS_EP_GROUP: [
            _FakeEntryPoint(
                "custom_bound", BOUNDS_EP_GROUP, "fake.mod:custom_bound", _DummyBoundRule
            ),
            # Duplicate of built-in rule must be safely skipped/deduplicated
            _FakeEntryPoint(
                "dup_chu",
                BOUNDS_EP_GROUP,
                "fake.mod:dup_chu",
                antenna.ChuHarringtonRule,
            ),
        ],
        METRICS_EP_GROUP: [
            _FakeEntryPoint(
                "custom_metric",
                METRICS_EP_GROUP,
                "fake.mod:custom_metric",
                MetricDefinition(
                    name="custom_test_metric_db",
                    category="custom",
                    units="dB",
                    description="Plugin test metric",
                    fn=_dummy_metric,
                ),
            ),
        ],
        CHECKS_EP_GROUP: [
            _FakeEntryPoint(
                "custom_check", CHECKS_EP_GROUP, "fake.mod:custom_check", _DummyCheckRule
            ),
        ],
        FORMATS_EP_GROUP: [
            _FakeEntryPoint(
                "custom_fmt",
                FORMATS_EP_GROUP,
                "fake.mod:custom_fmt",
                FormatReaderSpec(
                    format_id="dummy_rf",
                    extensions=(".drf",),
                    pattern=None,
                    module_name="fake.mod",
                    loader_name="read_drf",
                    description="Dummy test format",
                    reader=lambda path: {"ok": True, "path": str(path)},
                ),
            ),
        ],
    }

    def _fake_entry_points(*, group: str = "") -> list[_FakeEntryPoint]:
        return ep_map.get(group, [])

    monkeypatch.setattr(importlib.metadata, "entry_points", _fake_entry_points)

    breg = create_default_bound_registry()
    assert len(breg.list_rule_ids()) == 42
    assert breg.get("bounds.custom_plugin_test") is not None
    assert any(p.status == "loaded" and p.name == "custom_bound" for p in breg.discovered_plugins())

    mreg = create_default_metric_registry()
    assert len(mreg.list_metrics()) == 30
    assert mreg.get("custom_test_metric_db") is not None

    creg = create_default_check_registry()
    assert "checks.custom_plugin_test" in creg.list_check_ids()
    assert creg.get("checks.custom_plugin_test") is not None

    freg = create_default_format_registry()
    assert "dummy_rf" in freg.list_format_ids()
    assert freg.read("sample.drf") == {"ok": True, "path": "sample.drf"}


def test_check_registry_lookup_and_standalone_entrypoints() -> None:
    creg = create_default_check_registry(load_entry_points=False)
    pipeline_ids = creg.list_check_ids(kind="pipeline")
    assert pipeline_ids == [
        "checks.forensics",
        "checks.causality",
        "checks.undersampling",
        "checks.mask_assertions",
        "checks.corners",
        "checks.arbitration",
    ]
    assert len(creg.list_rules()) == 6

    standalone_ids = set(creg.list_check_ids(kind="standalone"))
    expected = {
        "checks.tdr",
        "checks.stability",
        "checks.fixture_forensics",
        "checks.filter_forensics",
        "checks.si_pi_channel",
        "checks.pdn_signoff",
        "checks.cam_signoff",
        "checks.large_signal_forensics",
        "checks.array_scan",
        "checks.ndf_stability",
    }
    assert expected.issubset(standalone_ids)
    for cid in expected:
        fn = creg.resolve_entrypoint(cid)
        assert callable(fn), f"{cid} entrypoint is not callable"


def test_format_registry_dispatch_real_temp_files(tmp_path: Path) -> None:
    freg = create_default_format_registry(load_entry_points=False)

    # .s2p
    freqs = np.linspace(1e9, 3e9, 5)
    s = np.zeros((5, 2, 2), dtype=np.complex128)
    s[:, 1, 0] = s[:, 0, 1] = 0.9
    net = NetworkData(freq_hz=freqs, s=s, z0=np.full(2, 50.0, dtype=np.complex128), name="t")
    s2p = tmp_path / "sample.s2p"
    write_touchstone(net, s2p)
    loaded_s2p = freg.read(s2p)
    assert isinstance(loaded_s2p, NetworkData)
    assert loaded_s2p.n_ports == 2
    assert loaded_s2p.n_freqs == 5

    # .cti
    cti = tmp_path / "sample.cti"
    cti.write_text(
        "\n".join(
            [
                "CITIFILE A.01.01",
                "VAR FREQ MAG 2",
                "DATA S[1,1] RI",
                "DATA S[1,2] RI",
                "DATA S[2,1] RI",
                "DATA S[2,2] RI",
                "VAR_LIST_BEGIN",
                "1.0e9",
                "2.0e9",
                "VAR_LIST_END",
                "BEGIN",
                "0.0,0.0",
                "0.0,0.0",
                "END",
                "BEGIN",
                "0.9,0.0",
                "0.9,0.0",
                "END",
                "BEGIN",
                "0.9,0.0",
                "0.9,0.0",
                "END",
                "BEGIN",
                "0.0,0.0",
                "0.0,0.0",
                "END",
            ]
        ),
        encoding="utf-8",
    )
    loaded_cti = freg.read(cti)
    assert isinstance(loaded_cti, NetworkData)
    assert loaded_cti.n_freqs == 2

    # .mdf
    mdf = tmp_path / "sample.mdf"
    mdf.write_text(
        "\n".join(
            [
                "VAR Vbias(real) = 1.0",
                "BEGIN ACDATA",
                "# GHz S RI R 50",
                "% freq(real) S[1,1](complex) S[2,1](complex) S[1,2](complex) S[2,2](complex)",
                "1.0 0.0 0.0 0.9 0.0 0.9 0.0 0.0 0.0",
                "2.0 0.0 0.0 0.8 0.0 0.8 0.0 0.0 0.0",
                "END",
            ]
        ),
        encoding="utf-8",
    )
    loaded_mdf = freg.read(mdf)
    assert len(loaded_mdf.blocks) == 1
    assert loaded_mdf.blocks[0].network.n_freqs == 2

    # Unknown extension raises ValueError
    unknown = tmp_path / "bad.unknown_ext"
    unknown.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="No registered format reader"):
        freg.read(unknown)

    # Compound .rfpack.zip resolves to rfpack (not generic zip)
    rfp_spec = freg.get_for_path(tmp_path / "bundle.rfpack.zip")
    assert rfp_spec is not None and rfp_spec.format_id == "rfpack"


def test_cli_plugins_json_and_facade_commands() -> None:
    res = runner.invoke(app, ["plugins", "--json"])
    assert res.exit_code == 0, res.stdout
    payload = json.loads(res.stdout)
    assert payload["bounds"]["count"] == 41
    assert payload["bounds"]["loaded_count"] == 0
    assert payload["bounds"]["entry_point_group"] == BOUNDS_EP_GROUP
    assert payload["metrics"]["count"] == 29
    assert payload["metrics"]["entry_point_group"] == METRICS_EP_GROUP
    assert payload["checks"]["count"] == 16
    assert len(payload["checks"]["pipeline_ids"]) == 6
    assert len(payload["checks"]["standalone_ids"]) == 10
    assert payload["formats"]["count"] == 8
    assert "touchstone" in payload["formats"]["format_ids"]

    res_help = runner.invoke(app, ["--help"])
    assert res_help.exit_code == 0
    for cmd in ("check", "bounds", "diagnose", "diff", "plugins", "rules", "cam-signoff"):
        assert cmd in res_help.stdout
