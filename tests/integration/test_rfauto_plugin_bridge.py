"""Integration tests for zero-coupling rfauto SPI plugin bridge & entry points."""

from __future__ import annotations

from dataclasses import dataclass
from importlib.metadata import entry_points
from pathlib import Path
from typing import Any

import numpy as np

from rfauto_contract.checks.forensics import check_reciprocity
from rfauto_contract.core.enums import CheckStatus
from rfauto_contract.dsl import Contract
from rfauto_contract.plugins import (
    RfAutoBoundCalculator,
    RfAutoContractCandidateGate,
    RfAutoContractExporter,
    RfAutoContractHook,
    RfAutoContractOperation,
    network_from_rfauto,
)


@dataclass(frozen=True)
class _FakeEngineIdentity:
    name: str = "fake_em"
    version: str = "1.0"
    engine: str = "unit"
    backends: tuple[str, ...] = ()


@dataclass(frozen=True)
class _FakeSParamData:
    freqs_hz: np.ndarray
    s_matrix: np.ndarray
    port_z: np.ndarray
    source: str


@dataclass(frozen=True)
class _FakeSolveReceipt:
    engine_identity: _FakeEngineIdentity
    ir_hash: str
    s_params: _FakeSParamData
    measured_mask: np.ndarray | None
    convergence: dict[str, Any]
    artifacts: dict[str, str]
    warnings: list[str]


def _make_receipt(
    *, reciprocal: bool = True, measured_mask: np.ndarray | None = None
) -> _FakeSolveReceipt:
    freqs = np.linspace(1e9, 3e9, 21)
    s = np.zeros((21, 2, 2), dtype=np.complex128)
    s[:, 0, 0] = 0.05
    s[:, 1, 1] = 0.05
    s[:, 1, 0] = 0.9 * np.exp(-1j * 2 * np.pi * freqs * 0.2e-9)
    s[:, 0, 1] = s[:, 1, 0] if reciprocal else 0.1 * np.exp(-1j * 2 * np.pi * freqs * 0.2e-9)
    sp = _FakeSParamData(
        freqs_hz=freqs,
        s_matrix=s,
        port_z=np.array([50.0, 50.0]),
        source="fake_em:1.0:run1",
    )
    return _FakeSolveReceipt(
        engine_identity=_FakeEngineIdentity(),
        ir_hash="abc123",
        s_params=sp,
        measured_mask=measured_mask,
        convergence={},
        artifacts={},
        warnings=[],
    )


def test_entry_points_registered_for_rfauto_host(tmp_path: Path) -> None:
    hooks = {ep.name: ep for ep in entry_points(group="rfauto.hooks")}
    exporters = {ep.name: ep for ep in entry_points(group="rfauto.exporters")}
    gates = {ep.name: ep for ep in entry_points(group="rfauto.candidate_gates")}

    assert "contract" in hooks
    assert "contract-report" in exporters
    assert "rfauto_contract" in gates

    hook = hooks["contract"].load()
    exporter = exporters["contract-report"].load()
    gate = gates["rfauto_contract"].load()
    assert isinstance(hook, RfAutoContractHook)
    assert isinstance(exporter, RfAutoContractExporter)
    assert isinstance(gate, RfAutoContractCandidateGate)

    receipt = _make_receipt(reciprocal=True)
    # Direct invocation without calling obj(), matching rfauto.core.spi_plugins behavior.
    assert hook.on_event("post_solve", {"receipt": receipt})["forensics_clean"] is True
    out = tmp_path / "ep_report.html"
    assert exporter.export(receipt, out, format="html")["format"] == "html"
    assert out.exists()
    assert gate.check({"receipt": receipt})["rfauto_contract_passivity"] is True


def test_measured_mask_314_reciprocity_discipline() -> None:
    # Non-reciprocal S matrix where only S21 was measured (S12 is filled / unmeasured).
    only_s21 = np.array([[True, False], [True, True]], dtype=bool)
    receipt = _make_receipt(reciprocal=False, measured_mask=only_s21)
    net, mask = network_from_rfauto(receipt)
    res_masked = check_reciprocity(net, measured_mask=mask)
    assert res_masked.status == CheckStatus.OUT_OF_SCOPE
    assert res_masked.details.get("measured_mask_applied") is True

    # Without mask, reciprocity catches the asymmetry cleanly.
    res_full = check_reciprocity(net)
    assert res_full.status == CheckStatus.FAIL

    # With both directions measured, reciprocity catches the asymmetry and records pairs.
    both = np.ones((2, 2), dtype=bool)
    res_both = check_reciprocity(net, measured_mask=both)
    assert res_both.status == CheckStatus.FAIL
    assert res_both.details.get("measured_pairs") == [(1, 2)]


def test_hook_exporter_gate_operation_and_calculator(tmp_path: Path) -> None:
    receipt = _make_receipt(reciprocal=True)
    hook = RfAutoContractHook()

    bad_yaml = (
        'schema_version: "0.1"\n'
        'name: "Impossible 3P"\n'
        "device:\n  passive: true\n  reciprocal: true\n  num_ports: 3\n"
        "bounds:\n  lossless_reciprocal_3port:\n"
        "    lossless_ideal: true\n    all_ports_matched: true\n"
    )
    pre = hook.on_event("pre_solve", {"contract_yaml": bad_yaml})
    assert pre["ok"] is False and pre["exit_code"] == 2

    post = hook.on_event("post_solve", {"receipt": receipt})
    assert post["event"] == "post_solve"
    assert post["forensics_clean"] is True
    assert hook.on_event("unknown_event", {})["skipped"] is True

    arb = hook.on_event("arbitrate", {"primary": receipt, "secondary": receipt})
    assert arb["ok"] is True

    exporter = RfAutoContractExporter()
    html_out = tmp_path / "rfauto_report.html"
    exp_res = exporter.export(receipt, html_out, format="html")
    assert html_out.exists()
    html_txt = html_out.read_text(encoding="utf-8")
    assert "http://" not in html_txt and "https://" not in html_txt
    assert exp_res["format"] == "html"

    gate = RfAutoContractCandidateGate()
    assert gate.name == "rfauto_contract"
    assert gate.check({}) == {"rfauto_contract_applicable": True}
    verdict = gate.check({"receipt": receipt})
    assert all(type(v) is bool for v in verdict.values())
    assert verdict["rfauto_contract_passivity"] is True

    # DSL accepts SolveReceipt directly
    rep = Contract("DSL Receipt").passive(2).verify(receipt)
    assert rep.exit_code == 0

    # Structural Operation & Calculator adapters
    op = RfAutoContractOperation()
    assert op.describe()["side_effect"] == "read"
    assert op.execute(receipt=receipt)["forensics_clean"] is True

    calc = RfAutoBoundCalculator("balun_phase_amp_balance")
    assert "rfauto_contract" in calc.meta()["name"]
    calc_out = calc.evaluate(amp_imbalance_db=0.5, phase_imbalance_deg=5.0, target_cmrr_db=20.0)
    assert calc_out["exit_code"] == 0


def test_measured_mask_propagates_in_contract_mode() -> None:
    """Contract-mode hook/gate/op must honor SolveReceipt.measured_mask (#314 discipline)."""
    only_s21 = np.array([[True, False], [True, True]], dtype=bool)
    receipt = _make_receipt(reciprocal=False, measured_mask=only_s21)
    contract_yaml = (
        'schema_version: "0.1"\n'
        'name: "Reciprocity Masked Check"\n'
        "device:\n  passive: true\n  reciprocal: true\n  num_ports: 2\n"
        "forensics:\n  check_passivity: true\n  check_reciprocity: true\n  check_causality: false\n"
    )

    hook = RfAutoContractHook()
    post = hook.on_event("post_solve", {"receipt": receipt, "contract_yaml": contract_yaml})
    by_id = {r["rule_id"]: r for r in post["report"]["results"]}
    assert by_id["checks.forensics.reciprocity"]["status"] == "OUT_OF_SCOPE"
    assert by_id["checks.forensics.reciprocity"]["details"]["measured_mask_applied"] is True
    assert post["forensics_clean"] is True
    assert post["exit_code"] == 0

    gate = RfAutoContractCandidateGate()
    g_out = gate.check({"receipt": receipt, "contract_yaml": contract_yaml})
    assert g_out == {"rfauto_contract_pass": True, "rfauto_contract_forensics_clean": True}

    op = RfAutoContractOperation()
    op_out = op.execute(receipt=receipt, contract_yaml=contract_yaml)
    op_by_id = {r["rule_id"]: r for r in op_out["report"]["results"]}
    assert op_by_id["checks.forensics.reciprocity"]["status"] == "OUT_OF_SCOPE"
    assert op_by_id["checks.forensics.reciprocity"]["details"]["measured_mask_applied"] is True
    assert op_out["exit_code"] == 0


def test_network_from_rfauto_legacy_type_error_hint() -> None:
    @dataclass(frozen=True)
    class _LegacyResult:
        freq_ghz: np.ndarray
        s_params: np.ndarray

    legacy = _LegacyResult(
        freq_ghz=np.linspace(1.0, 2.0, 5),
        s_params=np.zeros((5, 2, 2), dtype=np.complex128),
    )
    try:
        network_from_rfauto(legacy)
    except TypeError as exc:
        msg = str(exc)
        assert "SParamData" in msg and "freqs_hz" in msg
    else:
        raise AssertionError("Expected TypeError for legacy freq_ghz / ndarray s_params object")
