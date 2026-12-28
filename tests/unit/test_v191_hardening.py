"""Regression tests for v1.9.1 bounds guards, plugin safety, and strict JSON."""

from __future__ import annotations

import importlib.metadata
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner

from rfauto_contract.bounds.packs import active, antenna, passive, system
from rfauto_contract.bounds.registry import ENTRY_POINT_GROUP as BOUNDS_EP_GROUP
from rfauto_contract.bounds.registry import BoundRegistry, create_default_bound_registry
from rfauto_contract.checks.metrics import ENTRY_POINT_GROUP as METRICS_EP_GROUP
from rfauto_contract.checks.metrics import MetricDefinition, MetricRegistry
from rfauto_contract.checks.registry import ENTRY_POINT_GROUP as CHECKS_EP_GROUP
from rfauto_contract.checks.registry import CheckRegistry, create_default_check_registry
from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractSpec, NetworkData
from rfauto_contract.integrations.cli import app
from rfauto_contract.integrations.mcp_server import rf_audit_ndf_stability
from rfauto_contract.io.registry import ENTRY_POINT_GROUP as FORMATS_EP_GROUP
from rfauto_contract.io.registry import FormatReaderRegistry, FormatReaderSpec

REPO_ROOT = Path(__file__).resolve().parents[2]
runner = CliRunner()


class _FakeEP:
    def __init__(self, name: str, group: str, value: str, obj: Any) -> None:
        self.name = name
        self.group = group
        self.value = value
        self._obj = obj

    def load(self) -> Any:
        return self._obj


class _ClassBoundRule:
    rule_id = "bounds.v191_class_bound"
    provenance = "unit-test"

    def check_preconditions(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> tuple[bool, list[str], str]:
        return True, [], ""

    def evaluate(
        self, spec: ContractSpec, config: dict[str, Any], base_dir: Path
    ) -> CheckResult:
        return CheckResult(
            rule_id=self.rule_id,
            category="bound",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.PASS,
            message="class rule ok",
        )


class _HijackAliasBoundRule(_ClassBoundRule):
    rule_id = "bounds.v191_alias_hijack"


class _ClassCheckRule:
    rule_id = "checks.v191_class_check"

    def evaluate(
        self,
        spec: ContractSpec,
        nominal: NetworkData | None,
        *,
        secondary: NetworkData | None = None,
        corners: list[NetworkData] | None = None,
    ) -> list[CheckResult]:
        return [
            CheckResult(
                rule_id=self.rule_id,
                category="check",
                tier=VerdictTier.CONDITIONAL_BOUND,
                status=CheckStatus.PASS,
                message="class check ok",
            )
        ]


@pytest.mark.parametrize(
    ("rule", "config"),
    [
        (
            antenna.ApertureArrayRule(),
            {"aperture_area_m2": float("nan"), "freq": "10 GHz", "target_gain_dbi": 20},
        ),
        (
            antenna.RozanovAbsorberRule(),
            {
                "metal_backed": True,
                "normal_incidence": True,
                "mu_static": -1.0,
                "f_low": "1 GHz",
                "f_high": "2 GHz",
                "thickness": "1 cm",
                "target_reflection_db": -10,
            },
        ),
        (
            antenna.AntennaFarFieldDistanceRule(),
            {"freq": "10 GHz", "aperture_d": "-0.1 m", "chamber_distance": "1 m"},
        ),
        (
            active.DohertyBackoffEfficiencyRule(),
            {
                "obo_db": 6,
                "doherty_peak_obo_db": float("nan"),
                "target_drain_efficiency": 0.5,
            },
        ),
        (
            active.FriisNoiseRule(),
            {"target_system_nf_db": 5, "stages": [{"nf_db": -1, "gain_db": 10}]},
        ),
        (
            active.PaEfficiencyRule(),
            {
                "pa_mode": "class_ab",
                "half_conduction_angle_deg": "bad",
                "target_drain_efficiency": 0.5,
            },
        ),
        (
            passive.SkinEffectLossRule(),
            {
                "freq": "1 GHz",
                "length": "10 cm",
                "er_eff": 3.5,
                "tan_delta": -0.02,
                "max_loss_db": 1.0,
            },
        ),
        (
            passive.SkinEffectLossRule(),
            {
                "freq": "1 GHz",
                "length": "10 cm",
                "er_eff": 3.5,
                "tan_delta": 0.01,
                "max_loss_db": 1.0,
                "trace_width": "0.2 mm",
                "z0": 0.0,
            },
        ),
        (
            passive.PowerHandlingBreakdownRule(),
            {
                "geometry": "coax",
                "inner_r": "0.5 mm",
                "outer_r": "2 mm",
                "e_max_v_per_m": -100,
                "target_power_w": 100,
            },
        ),
        (
            passive.PowerHandlingBreakdownRule(),
            {
                "geometry": "waveguide",
                "a": "22.86 mm",
                "b": "0 mm",
                "freq": "10 GHz",
                "e_max_v_per_m": 3e6,
                "target_power_w": 100,
            },
        ),
        (
            passive.WaveguideWallLossRule(),
            {
                "a": "22.86 mm",
                "b": "10.16 mm",
                "freq": "10 GHz",
                "length": "1 m",
                "sigma_s_per_m": 0,
                "max_loss_db": 1,
            },
        ),
        (
            passive.WaveguideWallLossRule(),
            {
                "a": "bad_dim",
                "b": "10.16 mm",
                "freq": "10 GHz",
                "length": "1 m",
                "max_loss_db": 1,
            },
        ),
        (
            passive.WaveguideCutoffRule(),
            {
                "geometry": "rectangular",
                "a": "22.86 mm",
                "b": "10.16 mm",
                "freq": "10 GHz",
                "er": 0,
            },
        ),
        (
            passive.CavityQFactorRule(),
            {
                "geometry": "rectangular",
                "a": "20 mm",
                "b": "10 mm",
                "d": "20 mm",
                "target_qu": 100,
                "sigma_s_per_m": 0,
            },
        ),
        (
            system.RadarRangeEquationRule(),
            {
                "freq": "10 GHz",
                "range": "1 km",
                "tx_power_dbm": 30,
                "rcs_m2": -1,
                "bandwidth": "1 MHz",
                "target_snr_db": 10,
            },
        ),
        (
            system.RadarRangeEquationRule(),
            {
                "freq": "10 GHz",
                "range": "1 km",
                "tx_power_dbm": 30,
                "rcs_m2": 1,
                "bandwidth": "1 MHz",
                "target_snr_db": 10,
                "temp_k": -10,
            },
        ),
        (
            system.AdcEnobJitterRule(),
            {"n_bits": -4, "f_in": "0 Hz", "jitter": "1 ps", "target_enob": 1},
        ),
        (
            system.MimoCapacitySvdRule(),
            {"bandwidth": "1 MHz", "snr_db": 10, "n_tx": 0, "n_rx": 2, "target_rate_bps": 1e6},
        ),
        (
            system.MimoCapacitySvdRule(),
            {
                "bandwidth": "1 MHz",
                "snr_db": 10,
                "n_tx": 2,
                "n_rx": 2,
                "frob_norm_sq": -10,
                "target_rate_bps": 1e6,
            },
        ),
        (
            system.LinkBudgetShannonRule(),
            {
                "freq": "2.4 GHz",
                "distance": "0 m",
                "tx_power_dbm": 10,
                "bandwidth": "1 MHz",
                "target_snr_db": 0,
            },
        ),
        (
            system.Iip3SfdrCascadeRule(),
            {
                "stages": [{"gain_db": 10, "iip3_dbm": 20}],
                "bandwidth": "1 MHz",
                "rx_nf_db": 0,
                "temp_k": -10,
                "target_sfdr_db": 50,
            },
        ),
    ],
)
def test_bounds_packs_abstain_cleanly_on_invalid_inputs(
    rule: Any, config: dict[str, Any]
) -> None:
    spec = ContractSpec(name="t", device={"num_ports": 2, "passive": True, "reciprocal": True})
    res = rule.evaluate(spec, config, Path("."))
    assert res.status == CheckStatus.OUT_OF_SCOPE
    assert res.measured is None or np.isfinite(res.measured)
    assert res.limit is None or np.isfinite(res.limit)


def test_class_entry_points_instantiated_and_alias_protected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    eps_bounds = [
        _FakeEP("cls_bound", BOUNDS_EP_GROUP, "fake:cls_bound", _ClassBoundRule),
        _FakeEP("dup_ext", BOUNDS_EP_GROUP, "fake:dup_ext", _ClassBoundRule),
        _FakeEP(
            "hijack",
            BOUNDS_EP_GROUP,
            "fake:hijack",
            (_HijackAliasBoundRule, ("bode_fano", "safe_new_alias")),
        ),
        _FakeEP("dup_builtin", BOUNDS_EP_GROUP, "fake:dup_builtin", antenna.ChuHarringtonRule),
    ]
    monkeypatch.setattr(
        importlib.metadata,
        "entry_points",
        lambda *, group="": eps_bounds if group == BOUNDS_EP_GROUP else [],
    )
    breg = create_default_bound_registry()
    inst = breg.get("bounds.v191_class_bound")
    assert inst is not None and not isinstance(inst, type)
    spec = ContractSpec(name="t", device={"num_ports": 2, "passive": True, "reciprocal": True})
    assert inst.evaluate(spec, {}, Path(".")).status == CheckStatus.PASS

    # Alias 'bode_fano' stays bound to built-in rule; new alias works.
    assert breg._aliases["bode_fano"] == "bounds.bode_fano_canonical"
    assert breg._aliases["safe_new_alias"] == "bounds.v191_alias_hijack"

    statuses = {d.name: d.status for d in breg.discovered_plugins()}
    assert statuses["cls_bound"] == "loaded"
    assert statuses["dup_ext"] == "duplicate_ignored"
    assert statuses["dup_builtin"] == "builtin_shadowed"

    # Calling discover_entry_points again is idempotent.
    n_before = len(breg.discovered_plugins())
    breg.discover_entry_points()
    assert len(breg.discovered_plugins()) == n_before

    # CheckRegistry class entry point + duplicate distinction + idempotency
    eps_checks = [
        _FakeEP("cls_check", CHECKS_EP_GROUP, "fake:cls_check", _ClassCheckRule),
        _FakeEP("dup_ext_check", CHECKS_EP_GROUP, "fake:dup_ext_check", _ClassCheckRule),
    ]
    monkeypatch.setattr(
        importlib.metadata,
        "entry_points",
        lambda *, group="": eps_checks if group == CHECKS_EP_GROUP else [],
    )
    creg = create_default_check_registry()
    cinst = creg.get("checks.v191_class_check")
    assert cinst is not None and not isinstance(cinst, type)
    assert cinst.evaluate(spec, None)[0].status == CheckStatus.PASS
    c_statuses = {d.name: d.status for d in creg.discovered_plugins()}
    assert c_statuses["dup_ext_check"] == "duplicate_ignored"
    nc_before = len(creg.discovered_plugins())
    creg.discover_entry_points()
    assert len(creg.discovered_plugins()) == nc_before


def test_metrics_and_formats_reject_mixed_or_empty_iterables(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _m_fn(net: NetworkData, rule: Any, mask: Any, pairs: Any) -> tuple[Any, float, str]:
        return np.zeros(1), 0.0, "dB"

    valid_m = MetricDefinition("ext_ok_metric", "custom", "dB", "ok", _m_fn)
    eps_m = [
        _FakeEP("mixed_m", METRICS_EP_GROUP, "fake:mixed", [valid_m, "bad"]),
        _FakeEP("empty_m", METRICS_EP_GROUP, "fake:empty", []),
        _FakeEP("bad_only_m", METRICS_EP_GROUP, "fake:bad_only", ["not_a_metric"]),
    ]
    monkeypatch.setattr(
        importlib.metadata,
        "entry_points",
        lambda *, group="": eps_m if group == METRICS_EP_GROUP else [],
    )
    mreg = MetricRegistry()
    mreg.discover_entry_points()
    assert mreg.get("ext_ok_metric") is None
    assert all(d.status == "error" for d in mreg.discovered_plugins())

    valid_f = FormatReaderSpec("ext_fmt", (".efmt",), None, "m", "f", "d")
    eps_f = [
        _FakeEP("mixed_f", FORMATS_EP_GROUP, "fake:mixed", [valid_f, "bad"]),
        _FakeEP("empty_f", FORMATS_EP_GROUP, "fake:empty", []),
        _FakeEP("bad_only_f", FORMATS_EP_GROUP, "fake:bad_only", ["not_a_spec"]),
    ]
    monkeypatch.setattr(
        importlib.metadata,
        "entry_points",
        lambda *, group="": eps_f if group == FORMATS_EP_GROUP else [],
    )
    freg = FormatReaderRegistry()
    freg.discover_entry_points()
    assert freg.get("ext_fmt") is None
    assert all(d.status == "error" for d in freg.discovered_plugins())

    # BoundRegistry empty iterable also yields error
    breg = BoundRegistry()
    monkeypatch.setattr(
        importlib.metadata,
        "entry_points",
        lambda *, group="": [_FakeEP("empty_b", BOUNDS_EP_GROUP, "fake:empty", [])],
    )
    breg.discover_entry_points()
    assert breg.discovered_plugins()[0].status == "error"

    # CheckRegistry empty iterable also yields error
    creg = CheckRegistry()
    monkeypatch.setattr(
        importlib.metadata,
        "entry_points",
        lambda *, group="": [_FakeEP("empty_c", CHECKS_EP_GROUP, "fake:empty", [])],
    )
    creg.discover_entry_points()
    assert creg.discovered_plugins()[0].status == "error"


def test_ndf_stability_rejects_booleans_and_json_dumps_strict(tmp_path: Path) -> None:
    mcp_res = rf_audit_ndf_stability(
        [1e9, 2e9],
        ndf=[[True, 0.0], [1.0, 0.0]],
    )
    assert mcp_res["exit_code"] == 3
    assert mcp_res["is_error"] is True

    mcp_res_dict = rf_audit_ndf_stability(
        [1e9, 2e9],
        ndf=[{"re": False, "im": 0.0}, {"re": 1.0, "im": 0.0}],
    )
    assert mcp_res_dict["exit_code"] == 3

    payload_file = tmp_path / "ndf_bool.json"
    payload_file.write_text(
        json.dumps({"freqs_hz": [1e9, 2e9], "ndf": [[True, 0.0], [1.0, 0.0]]}),
        encoding="utf-8",
    )
    cli_res = runner.invoke(app, ["ndf-stability", str(payload_file), "--json"])
    assert cli_res.exit_code == 3

    # Verify zero json.dumps calls omit allow_nan=False in CLI commands & MCP server.
    for path in sorted((REPO_ROOT / "src" / "rfauto_contract" / "integrations").rglob("*.py")):
        if path.name not in (
            "bench_cmds.py",
            "contract_cmds.py",
            "inspect_cmds.py",
            "analysis_cmds.py",
            "mcp_server.py",
        ):
            continue
        lines = path.read_text(encoding="utf-8").splitlines()
        for idx, line in enumerate(lines, 1):
            if "json.dumps(" in line:
                window = "\n".join(lines[idx - 1 : idx + 12])
                assert "allow_nan=False" in window, f"Missing allow_nan=False at {path}:{idx}"
