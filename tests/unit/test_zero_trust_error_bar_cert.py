"""Wave 2 (W2-C1): zero-trust numerical error-bar certification layer tests."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner

from rfauto_contract.checks.error_bar_cert import (
    CERT_AMBIGUOUS,
    CERT_FAIL,
    CERT_PASS,
    CERT_UNESTIMATED,
    ERROR_BAR_SCHEMA_VERSION,
    load_error_bars_cert_doc,
    parse_error_bars_cert,
)
from rfauto_contract.core.enums import CheckStatus
from rfauto_contract.core.models import NetworkData
from rfauto_contract.dsl import Contract
from rfauto_contract.engine.runner import ContractRunner
from rfauto_contract.integrations.cli import app
from rfauto_contract.io.rfpack import export_rfpack
from rfauto_contract.io.touchstone import write_touchstone_file

_RUNNER = CliRunner()


def _make_line(
    freqs: np.ndarray, *, s11_mag: float = 0.03, s21_mag: float = 0.90
) -> NetworkData:
    s = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    ph = np.exp(-1j * 2.0 * math.pi * freqs * 30e-12)
    s[:, 0, 0] = s[:, 1, 1] = s11_mag
    s[:, 1, 0] = s[:, 0, 1] = s21_mag * ph
    return NetworkData(freq_hz=freqs, s=s, z0=np.array([50.0, 50.0], dtype=np.complex128))


def _make_cert(
    freqs: np.ndarray,
    bar_abs: float | list[float] | None,
    *,
    unestimated: bool = False,
    partial: bool = False,
    higher_order: bool = False,
    n_modes: int | str = 1,
) -> dict[str, Any]:
    bars: list[float] | None
    if bar_abs is None:
        bars = None
    elif isinstance(bar_abs, list):
        bars = bar_abs
    else:
        bars = [float(bar_abs)] * int(freqs.size)
    return {
        "error_bars": {
            "schema_version": ERROR_BAR_SCHEMA_VERSION,
            "freqs_hz": [float(f) for f in freqs],
            "discrete_amr_delta_s": None if unestimated else 0.005,
            "unestimated_discretization": unestimated,
            "solver_residual_bound": 1e-8,
            "mor_roussopoulos_bound": 1e-6,
            "s_param_error_bar_abs": bars,
            "partial_error_bar": partial,
            "port_mode_diag": {
                "waveport_n_modes": n_modes,
                "higher_order_mode_above_cutoff": higher_order,
                "mode1_cutoff_ghz": 12.0 if higher_order else 25.0,
                "warning": "higher-order mode above cutoff" if higher_order else None,
            },
            "febi_quadrature_diag": None,
            "validity_domain": {
                "f_min_hz": float(freqs[0]),
                "f_max_hz": float(freqs[-1]),
                "solver_kind": "3d_fem_nvb",
                "order_mode": "2",
                "boundary_kind": "abc",
                "port_kind": "waveport",
                "z0_ref_ohm": 50.0,
            },
        }
    }


def test_w2_c1_four_certification_states_and_deep_notch_nonlinear_envelope() -> None:
    freqs = np.linspace(1e9, 5e9, 21)
    # Deep S11 notch: |S11| = 0.03 (-30.46 dB).
    # With delta_s = 0.02, exact upper bound = 0.05 (-26.02 dB), exact lower = 0.01 (-40.0 dB).
    net = _make_line(freqs, s11_mag=0.03, s21_mag=0.90)

    # 1) CERTIFIED_PASS: limit -20 dB stays strictly above exact upper bound -26.02 dB.
    c_pass = (
        Contract("deep_notch_pass")
        .passive(2)
        .expect_s_db("rl", 1, 1, ("2 GHz", "4 GHz"), "<=", "-20 dB")
    )
    rep_pass = c_pass.verify(net, accuracy_cert=_make_cert(freqs, 0.02))
    assert rep_pass.exit_code == 0
    assert rep_pass.overall_status in (CheckStatus.PASS, CheckStatus.WARN)
    eb_pass = rep_pass.metadata["error_bar_certification"]
    assert eb_pass["overall_status"] == CERT_PASS
    assert eb_pass["rules"][0]["envelope_max"] == pytest.approx(20.0 * math.log10(0.05), abs=1e-4)
    assert eb_pass["rules"][0]["envelope_min"] == pytest.approx(20.0 * math.log10(0.01), abs=1e-4)
    assert rep_pass.metadata["credibility_states"]["signoff_eligible"] is True

    # 2) AMBIGUOUS_WITHIN_ERROR_BAR (nominal PASS at -30.46 dB, limit -28 dB crossed by -26.02 dB).
    c_amb_p = (
        Contract("deep_notch_amb_pass")
        .passive(2)
        .expect_s_db("rl", 1, 1, ("2 GHz", "4 GHz"), "<=", "-28 dB")
    )
    rep_amb_p = c_amb_p.verify(net, accuracy_cert=_make_cert(freqs, 0.02))
    assert rep_amb_p.exit_code == 1
    assert rep_amb_p.metadata["error_bar_certification"]["overall_status"] == CERT_AMBIGUOUS
    assert rep_amb_p.metadata["credibility_states"]["signoff_eligible"] is False

    # 3) AMBIGUOUS_WITHIN_ERROR_BAR (nominal FAIL at -30.46 dB vs -32 dB, rescued by -40 dB lower).
    c_amb_f = (
        Contract("deep_notch_amb_fail")
        .passive(2)
        .expect_s_db("rl", 1, 1, ("2 GHz", "4 GHz"), "<=", "-32 dB")
    )
    rep_amb_f = c_amb_f.verify(net, accuracy_cert=_make_cert(freqs, 0.02))
    assert rep_amb_f.exit_code == 1
    assert rep_amb_f.metadata["error_bar_certification"]["overall_status"] == CERT_AMBIGUOUS
    assert rep_amb_f.metadata["credibility_states"]["signoff_eligible"] is False

    # 4) CERTIFIED_FAIL: even exact lower bound -40 dB fails limit -45 dB.
    c_fail = (
        Contract("deep_notch_fail")
        .passive(2)
        .expect_s_db("rl", 1, 1, ("2 GHz", "4 GHz"), "<=", "-45 dB")
    )
    rep_fail = c_fail.verify(net, accuracy_cert=_make_cert(freqs, 0.02))
    assert rep_fail.exit_code == 1
    assert rep_fail.overall_status == CheckStatus.FAIL
    assert rep_fail.metadata["error_bar_certification"]["overall_status"] == CERT_FAIL
    assert rep_fail.metadata["credibility_states"]["signoff_eligible"] is False

    # 5) Exact lower-bound floor clamp when delta_s >= |S| (no log(0) / linear blowup!).
    rep_huge = c_pass.verify(net, accuracy_cert=_make_cert(freqs, 0.05))
    eb_huge = rep_huge.metadata["error_bar_certification"]["rules"][0]
    assert eb_huge["envelope_min"] == pytest.approx(20.0 * math.log10(1e-12), abs=1e-4)
    assert eb_huge["envelope_max"] == pytest.approx(20.0 * math.log10(0.08), abs=1e-4)


def test_w2_c1_unestimated_uncovered_and_higher_order_mode_block() -> None:
    freqs = np.linspace(1e9, 5e9, 21)
    net = _make_line(freqs, s11_mag=0.02, s21_mag=0.90)
    contract = (
        Contract("unest_test")
        .passive(2)
        .expect_s_db("rl", 1, 1, ("2 GHz", "4 GHz"), "<=", "-15 dB")
    )

    # unestimated_discretization=True / s_param_error_bar_abs=None -> UNESTIMATED_ERROR_BAR, rc=1
    rep_unest = contract.verify(net, accuracy_cert=_make_cert(freqs, None, unestimated=True))
    assert rep_unest.exit_code == 1
    assert rep_unest.metadata["error_bar_certification"]["overall_status"] == CERT_UNESTIMATED
    assert rep_unest.metadata["credibility_states"]["signoff_eligible"] is False

    # Uncovered band -> UNESTIMATED_ERROR_BAR, rc=1
    short_freqs = np.linspace(1e9, 3e9, 11)
    rep_uncov = contract.verify(net, accuracy_cert=_make_cert(short_freqs, 0.005))
    assert rep_uncov.exit_code == 1
    assert rep_uncov.metadata["error_bar_certification"]["rules"][0]["reason"] == (
        "error_bar_band_uncovered"
    )

    # higher_order_mode_above_cutoff=True with waveport_n_modes=1 blocks certification!
    rep_hom = contract.verify(
        net, accuracy_cert=_make_cert(freqs, 0.005, higher_order=True, n_modes=1)
    )
    assert rep_hom.exit_code == 1
    assert rep_hom.metadata["error_bar_certification"]["higher_order_mode_blocked"] is True
    assert rep_hom.metadata["error_bar_certification"]["overall_status"] == CERT_UNESTIMATED

    # With waveport_n_modes=2, higher-order mode is absorbed -> CERTIFIED_PASS!
    rep_m2 = contract.verify(
        net, accuracy_cert=_make_cert(freqs, 0.005, higher_order=True, n_modes=2)
    )
    assert rep_m2.exit_code == 0
    assert rep_m2.metadata["error_bar_certification"]["overall_status"] == CERT_PASS

    # Backward compatibility: without accuracy_cert, behavior is completely unchanged.
    rep_plain = contract.verify(net)
    assert rep_plain.exit_code == 0
    assert "error_bar_certification" not in rep_plain.metadata


@pytest.mark.parametrize(
    "mutator",
    [
        lambda d: d["error_bars"].update({"schema_version": "wrong_v0"}),
        lambda d: d["error_bars"].update({"unestimated_discretization": "false"}),
        lambda d: d["error_bars"].update({"s_param_error_bar_abs": [0.01]}),
        lambda d: d["error_bars"].update({"s_param_error_bar_abs": [-0.01] * 5}),
        lambda d: d["error_bars"].update({"s_param_error_bar_abs": [float("nan")] * 5}),
        lambda d: d["error_bars"].update({"s_param_error_bar_abs": [True] * 5}),
        lambda d: d["error_bars"].update({"discrete_amr_delta_s": float("inf")}),
        lambda d: d["error_bars"].update({"freqs_hz": [3e9, 2e9, 1e9, 4e9, 5e9]}),
    ],
)
def test_w2_c1_invalid_cert_rejected(mutator: Any) -> None:
    freqs = np.linspace(1e9, 5e9, 5)
    doc = _make_cert(freqs, 0.01)
    mutator(doc)
    with pytest.raises(ValueError):
        parse_error_bars_cert(doc)


def test_w2_c1_cli_accuracy_cert_and_rfpack_autodetect(tmp_path: Path) -> None:
    freqs = np.linspace(1e9, 5e9, 21)
    net = _make_line(freqs, s11_mag=0.03, s21_mag=0.90)
    s2p = write_touchstone_file(net, tmp_path / "line.s2p")

    c_path = tmp_path / "contract.yaml"
    c_spec = (
        Contract("cli_cert")
        .passive(2)
        .artifacts(nominal="line.s2p")
        .expect_s_db("rl", 1, 1, ("2 GHz", "4 GHz"), "<=", "-28 dB")
    )
    c_spec.save(c_path)

    cert_amb = tmp_path / "cert_amb.json"
    cert_amb.write_text(json.dumps(_make_cert(freqs, 0.02)), encoding="utf-8")
    out_dir = tmp_path / "rf_reports"
    proc = _RUNNER.invoke(
        app,
        [
            "check",
            str(c_path),
            "--accuracy-cert",
            str(cert_amb),
            "--format",
            "json,markdown",
            "--out-dir",
            str(out_dir),
        ],
    )
    assert proc.exit_code == 1
    rep_doc = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    assert rep_doc["metadata"]["error_bar_certification"]["overall_status"] == CERT_AMBIGUOUS
    assert "AMBIGUOUS_WITHIN_ERROR_BAR" in (out_dir / "report.md").read_text(encoding="utf-8")

    # Corrupt cert -> rc=3 structured JSON
    cert_bad = tmp_path / "cert_bad.json"
    cert_bad.write_text('{"error_bars": {"schema_version": "bad"}}', encoding="utf-8")
    p_bad = _RUNNER.invoke(
        app, ["check", str(c_path), "--accuracy-cert", str(cert_bad), "--format", "json"]
    )
    assert p_bad.exit_code == 3
    err_doc = json.loads(p_bad.stdout)
    assert err_doc["ok"] is False and err_doc["error_code"] == "INVALID_ERROR_BAR_CERT"

    # .rfpack.zip auto-detects embedded accuracy_certificate.json error_bars
    bundle = export_rfpack(
        tmp_path / "eb.rfpack.zip",
        s2p,
        accuracy_certificate=_make_cert(freqs, 0.02),
    )
    p_insp = _RUNNER.invoke(app, ["rfpack-inspect", str(bundle), "--json"])
    assert p_insp.exit_code == 0, p_insp.stdout
    insp_doc = json.loads(p_insp.stdout)
    assert insp_doc["error_bars"]["schema_version"] == ERROR_BAR_SCHEMA_VERSION

    rep_rfp = ContractRunner().run_rfpack(bundle, contract=c_spec.build())
    assert rep_rfp.exit_code == 1
    assert rep_rfp.metadata["error_bar_certification"]["overall_status"] == CERT_AMBIGUOUS


def test_w2_c1_r2_partial_measured_mask_blocks_renorm_and_unmeasured_pair() -> None:
    freqs = np.linspace(1e9, 5e9, 21)
    partial_mask = np.array([[True, False], [True, True]], dtype=bool)
    cert_ok = _make_cert(freqs, 0.005)

    # [P0-1] 75-ohm network with partial measured_mask: varying unmeasured S12 must NOT
    # affect certification or leak into renormalized S11.
    def _make_75(s12_val: float) -> NetworkData:
        s = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
        s[:, 0, 0] = s[:, 1, 1] = 0.02
        s[:, 1, 0] = 0.90
        s[:, 0, 1] = s12_val
        return NetworkData(
            freq_hz=freqs, s=s, z0=np.array([75.0, 75.0], dtype=np.complex128)
        )

    c_s11 = (
        Contract("partial_mask_75")
        .passive(2)
        .expect_s_db("s11", 1, 1, ("2 GHz", "4 GHz"), "<=", "-10 dB")
    )
    runner = ContractRunner()
    rep_0 = runner.run_in_memory(
        c_s11.build(),
        nominal=_make_75(0.0),
        measured_mask=partial_mask,
        accuracy_cert=cert_ok,
    )
    rep_99 = runner.run_in_memory(
        c_s11.build(),
        nominal=_make_75(0.99),
        measured_mask=partial_mask,
        accuracy_cert=cert_ok,
    )
    for rep in (rep_0, rep_99):
        assert rep.exit_code == 1
        assert rep.metadata["credibility_states"]["signoff_eligible"] is False
        eb = rep.metadata["error_bar_certification"]
        assert eb["overall_status"] == CERT_UNESTIMATED
        assert eb["signoff_eligible_under_error_bar"] is False
        assert eb["rules"][0]["reason"] == "partial_measured_mask_renorm_blocked"
    assert (
        rep_0.metadata["error_bar_certification"]["rules"][0]
        == rep_99.metadata["error_bar_certification"]["rules"][0]
    )

    # 50-ohm network with partial measured_mask checking unmeasured S12 -> unmeasured_port_pair
    net50 = _make_line(freqs, s11_mag=0.02, s21_mag=0.90)
    c_s12 = (
        Contract("partial_mask_50_s12")
        .passive(2)
        .expect_s_db("s12", 1, 2, ("2 GHz", "4 GHz"), ">=", "-3 dB")
    )
    rep_s12 = runner.run_in_memory(
        c_s12.build(),
        nominal=net50,
        measured_mask=partial_mask,
        accuracy_cert=cert_ok,
    )
    assert rep_s12.exit_code == 1
    assert rep_s12.metadata["credibility_states"]["signoff_eligible"] is False
    eb_s12 = rep_s12.metadata["error_bar_certification"]
    assert eb_s12["overall_status"] == CERT_UNESTIMATED
    assert eb_s12["rules"][0]["reason"] == "unmeasured_port_pair"


def test_w2_c1_r2_partial_error_bar_and_empty_spec_no_nominal_blocked() -> None:
    freqs = np.linspace(1e9, 5e9, 21)
    net = _make_line(freqs, s11_mag=0.02, s21_mag=0.90)
    contract = (
        Contract("partial_eb_test")
        .passive(2)
        .expect_s_db("rl", 1, 1, ("2 GHz", "4 GHz"), "<=", "-15 dB")
    )

    # [P0-2] partial_error_bar=True with unestimated_discretization=False & non-null bars
    rep_partial = contract.verify(
        net, accuracy_cert=_make_cert(freqs, 0.005, unestimated=False, partial=True)
    )
    assert rep_partial.exit_code == 1
    assert rep_partial.metadata["credibility_states"]["signoff_eligible"] is False
    eb_partial = rep_partial.metadata["error_bar_certification"]
    assert eb_partial["overall_status"] == CERT_UNESTIMATED
    assert eb_partial["signoff_eligible_under_error_bar"] is False
    assert eb_partial["rules"][0]["reason"] == "partial_error_bar"

    # [P1-4] Empty spec.specs=[] with nominal=None, bounds_only=True, valid cert -> UNESTIMATED
    c_empty = Contract("empty_bounds_only").passive(2).build()
    rep_empty = ContractRunner().run_in_memory(
        c_empty,
        nominal=None,
        bounds_only=True,
        accuracy_cert=_make_cert(freqs, 0.005),
    )
    assert rep_empty.exit_code == 1
    assert rep_empty.metadata["credibility_states"]["signoff_eligible"] is False
    eb_empty = rep_empty.metadata["error_bar_certification"]
    assert eb_empty["overall_status"] == CERT_UNESTIMATED
    assert eb_empty["signoff_eligible_under_error_bar"] is False


def test_w2_c1_r2_component_floor_nested_nonfinite_and_run_file(tmp_path: Path) -> None:
    freqs = np.linspace(1e9, 5e9, 21)

    # [P1-3] s_param_error_bar_abs smaller than discrete_amr_delta_s -> ValueError / CLI rc=3
    forged = _make_cert(freqs, 0.0001)
    forged["error_bars"]["discrete_amr_delta_s"] = 0.25
    with pytest.raises(ValueError, match="smaller than declared component bound"):
        parse_error_bars_cert(forged)

    forged_res = _make_cert(freqs, 1e-6)
    forged_res["error_bars"]["discrete_amr_delta_s"] = 0.0
    forged_res["error_bars"]["solver_residual_bound"] = 0.01
    with pytest.raises(ValueError, match="smaller than declared component bound"):
        parse_error_bars_cert(forged_res)

    # [P1-5] Nested NaN/Inf in diag dicts rejected in memory and in JSON file
    for field, key, bad_val in [
        ("port_mode_diag", "mode1_cutoff_ghz", float("nan")),
        ("febi_quadrature_diag", "quadrature_err", float("inf")),
        ("validity_domain", "f_max_hz", float("-inf")),
    ]:
        doc = _make_cert(freqs, 0.01)
        if doc["error_bars"][field] is None:
            doc["error_bars"][field] = {}
        doc["error_bars"][field][key] = bad_val
        with pytest.raises(ValueError, match="non-finite"):
            parse_error_bars_cert(doc)

    bad_json = tmp_path / "bad_nan.json"
    bad_json.write_text('{"error_bars": {"extra": NaN}}', encoding="utf-8")
    with pytest.raises(ValueError, match="Non-finite JSON constant"):
        load_error_bars_cert_doc(bad_json)

    # [P1-5] ContractRunner.run_file(..., accuracy_cert=...) forwards to run_loaded
    net = _make_line(freqs, s11_mag=0.03, s21_mag=0.90)
    write_touchstone_file(net, tmp_path / "line.s2p")
    c_path = tmp_path / "contract_rf.yaml"
    (
        Contract("run_file_cert")
        .passive(2)
        .artifacts(nominal="line.s2p")
        .expect_s_db("rl", 1, 1, ("2 GHz", "4 GHz"), "<=", "-28 dB")
    ).save(c_path)
    cert_amb = tmp_path / "cert_amb_rf.json"
    cert_amb.write_text(json.dumps(_make_cert(freqs, 0.02)), encoding="utf-8")
    rep_rf = ContractRunner().run_file(c_path, accuracy_cert=cert_amb)
    assert rep_rf.exit_code == 1
    assert rep_rf.metadata["error_bar_certification"]["overall_status"] == CERT_AMBIGUOUS

    # CLI rc=3 on forged component bound
    forged_path = tmp_path / "forged.json"
    forged_path.write_text(json.dumps(forged), encoding="utf-8")
    p_forged = _RUNNER.invoke(
        app, ["check", str(c_path), "--accuracy-cert", str(forged_path), "--format", "json"]
    )
    assert p_forged.exit_code == 3
    err_doc = json.loads(p_forged.stdout)
    assert err_doc["ok"] is False and err_doc["error_code"] == "INVALID_ERROR_BAR_CERT"


def test_w2_c1_run_rfpack_preserves_error_bar_verdict_with_payload_checks(
    tmp_path: Path,
) -> None:
    """P0 regression (#508): mesh_quality/poynting_audit MUST NOT clobber error_bar verdict."""
    freqs = np.linspace(1e9, 5e9, 21)
    net = _make_line(freqs, s11_mag=0.03, s21_mag=0.90)
    s2p = write_touchstone_file(net, tmp_path / "line_pc.s2p")

    mesh_q = {"n_elements": 1200, "n_inverted": 0, "min_jacobian": 0.18}
    poynting = {"max_power_balance_residual": 1e-4, "max_energy_leak": 1e-4}

    cases = [
        (
            "unest",
            "-20 dB",
            _make_cert(freqs, None, unestimated=True),
            CERT_UNESTIMATED,
            CheckStatus.OUT_OF_SCOPE,
            1,
            False,
        ),
        (
            "ho1_blocked",
            "-20 dB",
            _make_cert(freqs, 0.005, higher_order=True, n_modes=1),
            CERT_UNESTIMATED,
            CheckStatus.OUT_OF_SCOPE,
            1,
            False,
        ),
        (
            "amb",
            "-28 dB",
            _make_cert(freqs, 0.02),
            CERT_AMBIGUOUS,
            CheckStatus.OUT_OF_SCOPE,
            1,
            False,
        ),
        (
            "fail",
            "-45 dB",
            _make_cert(freqs, 0.02),
            CERT_FAIL,
            CheckStatus.FAIL,
            1,
            False,
        ),
        (
            "pass",
            "-20 dB",
            _make_cert(freqs, 0.02),
            CERT_PASS,
            CheckStatus.PASS,
            0,
            True,
        ),
    ]
    runner = ContractRunner()
    for tag, lim, cert_doc, exp_eb, exp_status, exp_ec, exp_signoff in cases:
        bundle = export_rfpack(
            tmp_path / f"pc_{tag}.rfpack.zip",
            s2p,
            accuracy_certificate=cert_doc,
            mesh_quality=mesh_q,
            poynting_audit=poynting,
        )
        c_spec = (
            Contract(f"pc_{tag}")
            .passive(2)
            .expect_s_db("rl", 1, 1, ("2 GHz", "4 GHz"), "<=", lim)
            .build()
        )
        rep = runner.run_rfpack(bundle, contract=c_spec)
        assert "mesh_quality" in rep.metadata["rfpack_payload_keys"]
        assert "poynting_audit" in rep.metadata["rfpack_payload_keys"]
        eb = rep.metadata["error_bar_certification"]
        cred = rep.metadata["credibility_states"]
        assert eb["overall_status"] == exp_eb, tag
        assert cred["error_bar_status"] == exp_eb, tag
        assert cred["signoff_eligible"] is exp_signoff, tag
        assert rep.exit_code == exp_ec, tag
        if exp_eb == CERT_PASS:
            assert rep.overall_status in (CheckStatus.PASS, CheckStatus.WARN), tag
        else:
            assert rep.overall_status == exp_status, tag


def test_w2_c1_run_rfpack_credibility_states_and_flat_cert_regressions(
    tmp_path: Path,
) -> None:
    """P0/P1 regressions (#517): fresh credibility_states + flat zero_trust_error_bars_v1."""
    freqs = np.linspace(1e9, 5e9, 21)
    net = _make_line(freqs, s11_mag=0.03, s21_mag=0.90)
    s2p = write_touchstone_file(net, tmp_path / "line_cred.s2p")

    good_mesh = {"n_elements": 1200, "n_inverted": 0, "min_jacobian": 0.18}
    bad_mesh = {"n_elements": 1200, "n_inverted": 5, "min_jacobian": -0.05}
    bad_ports = {
        "ports": [
            {"id": "P1", "z0_ohm": -50.0},
            {"id": "P1", "z0_ohm": 50.0},
        ]
    }
    cert_pass = _make_cert(freqs, 0.02)
    cert_unest = _make_cert(freqs, None, unestimated=True)
    c_spec = (
        Contract("cred_rfpack")
        .passive(2)
        .expect_s_db("rl", 1, 1, ("2 GHz", "4 GHz"), "<=", "-20 dB")
        .build()
    )
    runner = ContractRunner()

    # 1) CERTIFIED_PASS + bad_mesh + bad_ports -> signoff/ranking/physics ALL False
    b_pass_bad = export_rfpack(
        tmp_path / "pass_bad.rfpack.zip",
        s2p,
        accuracy_certificate=cert_pass,
        mesh_quality=bad_mesh,
        layout_ports=bad_ports,
    )
    r_pb = runner.run_rfpack(b_pass_bad, contract=c_spec)
    assert r_pb.overall_status == CheckStatus.FAIL and r_pb.exit_code == 2
    cred_pb = r_pb.metadata["credibility_states"]
    assert cred_pb["signoff_eligible"] is False
    assert cred_pb["eligible_for_ranking"] is False
    assert cred_pb["physics_verified"] is False
    assert "hard_violation" in cred_pb["blocking_reasons"]

    # 2) no_cert + bad_mesh -> signoff/ranking/physics ALL False
    b_nocert_bad = export_rfpack(
        tmp_path / "nocert_bad.rfpack.zip", s2p, mesh_quality=bad_mesh
    )
    r_nb = runner.run_rfpack(b_nocert_bad, contract=c_spec)
    assert r_nb.overall_status == CheckStatus.FAIL and r_nb.exit_code == 2
    cred_nb = r_nb.metadata["credibility_states"]
    assert cred_nb["signoff_eligible"] is False
    assert cred_nb["eligible_for_ranking"] is False
    assert cred_nb["physics_verified"] is False
    assert "hard_violation" in cred_nb["blocking_reasons"]

    # 3) contract=None + good_mesh -> preserves spec_satisfied=None & signoff_eligible=False
    b_diag_good = export_rfpack(
        tmp_path / "diag_good.rfpack.zip", s2p, mesh_quality=good_mesh
    )
    r_dg = runner.run_rfpack(b_diag_good, contract=None)
    cred_dg = r_dg.metadata["credibility_states"]
    assert cred_dg["spec_satisfied"] is None
    assert cred_dg["signoff_eligible"] is False

    # 4) contract=None + bad_mesh -> FAIL/2, spec_satisfied=None, signoff/ranking/physics False
    r_db = runner.run_rfpack(b_nocert_bad, contract=None)
    assert r_db.overall_status == CheckStatus.FAIL and r_db.exit_code == 2
    cred_db = r_db.metadata["credibility_states"]
    assert cred_db["spec_satisfied"] is None
    assert cred_db["signoff_eligible"] is False
    assert cred_db["eligible_for_ranking"] is False
    assert cred_db["physics_verified"] is False
    assert "hard_violation" in cred_db["blocking_reasons"]

    # 5) UNESTIMATED + bad_mesh -> preserves BOTH hard_violation & error_bar blocking reason
    b_unest_bad = export_rfpack(
        tmp_path / "unest_bad.rfpack.zip",
        s2p,
        accuracy_certificate=cert_unest,
        mesh_quality=bad_mesh,
    )
    r_ub = runner.run_rfpack(b_unest_bad, contract=c_spec)
    assert r_ub.overall_status == CheckStatus.FAIL and r_ub.exit_code == 2
    cred_ub = r_ub.metadata["credibility_states"]
    assert cred_ub["signoff_eligible"] is False
    assert cred_ub["eligible_for_ranking"] is False
    assert cred_ub["physics_verified"] is False
    assert "hard_violation" in cred_ub["blocking_reasons"]
    assert "error_bar:unestimated_error_bar" in cred_ub["blocking_reasons"]

    # 6) Flat zero_trust_error_bars_v1 cert (unestimated & malformed) must NOT be bypassed
    flat_unest = dict(cert_unest["error_bars"])
    b_flat_unest = export_rfpack(
        tmp_path / "flat_unest.rfpack.zip",
        s2p,
        accuracy_certificate=flat_unest,
    )
    r_fu = runner.run_rfpack(b_flat_unest, contract=c_spec)
    assert r_fu.overall_status == CheckStatus.OUT_OF_SCOPE
    assert r_fu.exit_code == 1
    assert r_fu.metadata["error_bar_certification"]["overall_status"] == CERT_UNESTIMATED
    assert r_fu.metadata["credibility_states"]["signoff_eligible"] is False

    flat_bad = {"schema_version": ERROR_BAR_SCHEMA_VERSION, "bogus": 1}
    b_flat_bad = export_rfpack(
        tmp_path / "flat_bad.rfpack.zip",
        s2p,
        accuracy_certificate=flat_bad,
    )
    with pytest.raises(ValueError):
        runner.run_rfpack(b_flat_bad, contract=c_spec)
