"""Cross-repo SPI bridge regressions (#554/#555): accuracy_certificate forwarding."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from rfauto_contract.checks.error_bar_cert import (
    CERT_AMBIGUOUS,
    CERT_FAIL,
    CERT_PASS,
    CERT_UNESTIMATED,
    ERROR_BAR_SCHEMA_VERSION,
)
from rfauto_contract.plugins.rfauto import (
    RfAutoContractCandidateGate,
    RfAutoContractHook,
    RfAutoContractOperation,
)


@dataclass
class _FakeSParam:
    freqs_hz: np.ndarray
    s_matrix: np.ndarray
    port_z: np.ndarray
    source: str = "fake_em"


@dataclass
class _FakeReceipt:
    s_params: _FakeSParam
    measured_mask: np.ndarray | None = None
    convergence: dict[str, Any] | None = None
    artifacts: dict[str, Any] | None = None


def _make_receipt(
    freqs: np.ndarray,
    *,
    cert: dict[str, Any] | str | Path | None = None,
    location: str = "convergence",
) -> _FakeReceipt:
    s = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    ph = np.exp(-1j * 2.0 * math.pi * freqs * 30e-12)
    s[:, 0, 0] = s[:, 1, 1] = 0.03  # -30.46 dB
    s[:, 1, 0] = s[:, 0, 1] = 0.90 * ph
    sp = _FakeSParam(
        freqs_hz=freqs,
        s_matrix=s,
        port_z=np.array([50.0, 50.0], dtype=np.complex128),
    )
    if cert is None:
        return _FakeReceipt(s_params=sp)
    if location == "convergence":
        return _FakeReceipt(s_params=sp, convergence={"accuracy_certificate": cert})
    return _FakeReceipt(s_params=sp, artifacts={"accuracy_certificate": cert})


def _make_cert(
    freqs: np.ndarray, bar_abs: float | None, *, unestimated: bool = False
) -> dict[str, Any]:
    return {
        "error_bars": {
            "schema_version": ERROR_BAR_SCHEMA_VERSION,
            "freqs_hz": [float(f) for f in freqs],
            "discrete_amr_delta_s": None if unestimated else 0.005,
            "unestimated_discretization": unestimated,
            "solver_residual_bound": 1e-8,
            "mor_roussopoulos_bound": 1e-6,
            "s_param_error_bar_abs": None if bar_abs is None else [bar_abs] * freqs.size,
            "partial_error_bar": False,
            "port_mode_diag": {
                "waveport_n_modes": 1,
                "higher_order_mode_above_cutoff": False,
            },
            "febi_quadrature_diag": None,
            "validity_domain": {"z0_ref_ohm": 50.0},
        }
    }


def _contract_yaml(limit_db: str) -> str:
    return (
        'schema_version: "0.1"\n'
        'name: "spi_eb_test"\n'
        "device:\n"
        "  passive: true\n"
        "  reciprocal: true\n"
        "  num_ports: 2\n"
        "specs:\n"
        "  - id: rl\n"
        "    metric: s_db\n"
        "    port_out: 1\n"
        "    port_in: 1\n"
        '    band: ["2 GHz", "4 GHz"]\n'
        '    op: "<="\n'
        f'    limit: "{limit_db}"\n'
    )


@pytest.mark.parametrize("location", ["convergence", "artifacts"])
def test_spi_forwards_accuracy_cert_from_receipt_all_states(location: str) -> None:
    freqs = np.linspace(1e9, 5e9, 21)
    hook = RfAutoContractHook()
    gate = RfAutoContractCandidateGate()
    op = RfAutoContractOperation()

    # 1) AMBIGUOUS_WITHIN_ERROR_BAR (-30.46 dB nominal <= -28 dB, upper -26.02 dB > -28 dB)
    rec_amb = _make_receipt(freqs, cert=_make_cert(freqs, 0.02), location=location)
    p_amb = {"contract_yaml": _contract_yaml("-28 dB"), "receipt": rec_amb}
    h_amb = hook.on_event("post_solve", p_amb)
    assert h_amb["ok"] is False and h_amb["passed"] is False and h_amb["blocked"] is True
    assert h_amb["exit_code"] == 1
    assert h_amb["error_bar_status"] == CERT_AMBIGUOUS
    assert h_amb["signoff_eligible"] is False
    assert h_amb["report"]["metadata"]["error_bar_certification"]["overall_status"] == (
        CERT_AMBIGUOUS
    )
    g_amb = gate.check(p_amb)
    assert g_amb == {
        "rfauto_contract_pass": False,
        "rfauto_contract_forensics_clean": True,
    }
    assert all(isinstance(v, bool) for v in g_amb.values())

    # 2) UNESTIMATED_ERROR_BAR
    rec_un = _make_receipt(
        freqs, cert=_make_cert(freqs, None, unestimated=True), location=location
    )
    p_un = {"contract_yaml": _contract_yaml("-20 dB"), "receipt": rec_un}
    h_un = hook.on_event("post_solve", p_un)
    assert h_un["ok"] is False and h_un["blocked"] is True and h_un["exit_code"] == 1
    assert h_un["error_bar_status"] == CERT_UNESTIMATED
    assert h_un["signoff_eligible"] is False
    assert gate.check(p_un)["rfauto_contract_pass"] is False

    # 3) CERTIFIED_FAIL
    p_fail = {"contract_yaml": _contract_yaml("-45 dB"), "receipt": rec_amb}
    o_fail = op.execute(**p_fail)
    assert o_fail["ok"] is False and o_fail["blocked"] is True and o_fail["exit_code"] == 1
    assert o_fail["error_bar_status"] == CERT_FAIL
    assert o_fail["signoff_eligible"] is False

    # 4) CERTIFIED_PASS positive control
    p_pass = {"contract_yaml": _contract_yaml("-20 dB"), "receipt": rec_amb}
    h_pass = hook.on_event("post_solve", p_pass)
    assert h_pass["ok"] is True and h_pass["passed"] is True and h_pass["blocked"] is False
    assert h_pass["exit_code"] == 0
    assert h_pass["error_bar_status"] == CERT_PASS
    assert h_pass["signoff_eligible"] is True
    g_pass = gate.check(p_pass)
    assert g_pass == {
        "rfauto_contract_pass": True,
        "rfauto_contract_forensics_clean": True,
    }


def test_spi_top_level_accuracy_cert_path_supported(tmp_path: Path) -> None:
    freqs = np.linspace(1e9, 5e9, 21)
    cert_path = tmp_path / "cert_amb.json"
    cert_path.write_text(json.dumps(_make_cert(freqs, 0.02)), encoding="utf-8")
    rec = _make_receipt(freqs, cert=None)
    res = RfAutoContractHook().on_event(
        "post_solve",
        {
            "contract_yaml": _contract_yaml("-28 dB"),
            "solve_receipt": rec,
            "accuracy_cert": cert_path,
        },
    )
    assert res["ok"] is False and res["error_bar_status"] == CERT_AMBIGUOUS
    assert res["signoff_eligible"] is False


def test_spi_no_contract_diagnose_bounds_only_and_empty_cert_string() -> None:
    freqs = np.linspace(1e9, 5e9, 21)
    hook = RfAutoContractHook()
    gate = RfAutoContractCandidateGate()
    op = RfAutoContractOperation()

    # 1) Clean no-contract diagnose (signoff_eligible=False by design) must stay ok/passed=True
    rec_clean = _make_receipt(freqs, cert=None)
    h_diag = hook.on_event("post_solve", {"receipt": rec_clean})
    assert h_diag["exit_code"] == 0
    assert h_diag["signoff_eligible"] is False
    assert h_diag["ok"] is True and h_diag["passed"] is True and h_diag["blocked"] is False

    o_diag = op.execute(receipt=rec_clean)
    assert o_diag["exit_code"] == 0
    assert o_diag["ok"] is True and o_diag["passed"] is True and o_diag["blocked"] is False

    # 2) Passing bounds_only preflight (no nominal -> signoff_eligible=False) must stay PASS
    yml_bounds = (
        'schema_version: "0.1"\n'
        'name: "bounds_preflight"\n'
        "device:\n  passive: true\n  reciprocal: true\n  num_ports: 2\n"
        "bounds:\n"
        "  balun_phase_amp_balance:\n"
        "    amp_imbalance_db: 0.2\n"
        "    phase_imbalance_deg: 2.0\n"
        "    target_cmrr_db: 20.0\n"
    )
    g_b = gate.check({"contract_yaml": yml_bounds})
    assert g_b == {"rfauto_contract_pass": True, "rfauto_contract_forensics_clean": True}
    o_b = op.execute(contract_yaml=yml_bounds, bounds_only=True)
    assert o_b["exit_code"] == 0
    assert o_b["ok"] is True and o_b["passed"] is True and o_b["blocked"] is False

    # 3) Empty/whitespace accuracy_certificate string must be ignored (no PermissionError on '.')
    rec_empty = _make_receipt(freqs, cert="")
    h_empty = hook.on_event(
        "post_solve", {"contract_yaml": _contract_yaml("-20 dB"), "receipt": rec_empty}
    )
    assert h_empty["exit_code"] == 0
    assert h_empty["ok"] is True and h_empty["passed"] is True
    assert h_empty["error_bar_status"] is None
