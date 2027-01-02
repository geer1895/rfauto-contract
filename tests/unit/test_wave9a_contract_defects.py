"""Counterexample-first regression tests for Wave 9+A RFContract fixes.

Covers:
1. D-01 (A1): all-zero / all-null error-bar certificates & direct cert_doc=None ->
   UNESTIMATED_ERROR_BAR, exit_code != 0, signoff_eligible=False.
2. D-02 (A4): compute_fsv_metrics with n < 4 -> grade="INSUFFICIENT_SAMPLES", gdm=None,
   explicit fsv_convention field.
3. D-03 (A2): Touchstone fast loader warns on NaN/Inf/1e400; CLI diff rejects non-finite
   base/candidate with INPUT_LOAD_ERROR (rc=3, matching JSON exit_code).
4. D-04 (A5): arbitrate_solvers rejects noise_floor_db >= 0 (ValueError; CLI rc=3).
5. X-11 (A20): check --format json --out-dir emits valid JSON on bad YAML/missing file;
   bounds and batch-verify unify reason_code on OUT_OF_SCOPE.
6. X-16 (A26): producer numerically_converged propagates from accuracy cert to
   credibility_states.numerically_converged (and False blocks ranking/signoff).
7. X-21: feasibility flags/warns unverified prior_points (physics_verified is not True).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner

from rfauto_contract.checks.arbitration import arbitrate_solvers, compute_fsv_metrics
from rfauto_contract.checks.error_bar_cert import (
    CERT_AMBIGUOUS,
    CERT_UNESTIMATED,
    ERROR_BAR_SCHEMA_VERSION,
    evaluate_error_bar_certification,
)
from rfauto_contract.core.enums import CheckStatus
from rfauto_contract.core.models import NetworkData
from rfauto_contract.dsl import Contract
from rfauto_contract.integrations.cli import app
from rfauto_contract.io.touchstone import load_touchstone
from rfauto_contract.services.batch_verify import verify_single_network
from rfauto_contract.services.feasibility import compute_feasibility_map

runner = CliRunner()


def _line(freqs: np.ndarray, s11: float = 0.03, s21: float = 0.90) -> NetworkData:
    s = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s[:, 0, 0] = s[:, 1, 1] = s11
    s[:, 1, 0] = s[:, 0, 1] = s21
    return NetworkData(freq_hz=freqs, s=s, z0=np.array([50.0, 50.0], dtype=np.complex128))


def _make_cert(
    freqs: np.ndarray,
    bars: list[float] | None,
    amr: float | None,
    res: float | None,
    mor: float | None,
    *,
    num_conv: bool | None = None,
) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "error_bars": {
            "schema_version": ERROR_BAR_SCHEMA_VERSION,
            "freqs_hz": [float(x) for x in freqs],
            "discrete_amr_delta_s": amr,
            "unestimated_discretization": False,
            "solver_residual_bound": res,
            "mor_roussopoulos_bound": mor,
            "s_param_error_bar_abs": bars,
            "partial_error_bar": False,
            "port_mode_diag": None,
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
    if num_conv is not None:
        doc["numerically_converged"] = num_conv
    return doc


def test_d01_zero_null_and_missing_error_bars_fail_closed() -> None:
    f = np.linspace(1e9, 5e9, 21)
    net = _line(f, 0.03, 0.90)
    spec = Contract("d01").passive(2).expect_s_db("rl", 1, 1, ("2 GHz", "4 GHz"), "<=", "-28 dB")

    rep_honest = spec.verify(net, accuracy_cert=_make_cert(f, [0.02] * 21, 0.005, 1e-8, 1e-6))
    assert rep_honest.metadata["error_bar_certification"]["overall_status"] == CERT_AMBIGUOUS
    assert rep_honest.exit_code == 1
    assert rep_honest.metadata["credibility_states"]["signoff_eligible"] is False

    for bad_cert in (
        _make_cert(f, [0.0] * 21, 0.0, 0.0, 0.0),
        _make_cert(f, [0.0] * 21, None, None, None),
        _make_cert(f, [0.02] * 21, None, None, None),
        _make_cert(f, [0.02] * 21, 0.0, 0.0, 0.0),
        # Bypass A: missing/zero discrete_amr_delta_s with tiny solver_residual_bound
        _make_cert(f, [1e-13] * 21, None, 1e-13, None),
        _make_cert(f, [1e-13] * 21, 0.0, 1e-13, 0.0),
        # Bypass A2: missing/zero solver_residual_bound with positive discrete_amr_delta_s
        _make_cert(f, [0.02] * 21, 0.005, None, None),
        _make_cert(f, [0.02] * 21, 0.005, 0.0, 0.0),
        # Bypass B: out-of-band positive bar + in-band 0.0 bars (small components pass floor)
        _make_cert(f, [0.02] + [0.0] * 20, 1e-13, 1e-13, 0.0),
    ):
        rep = spec.verify(net, accuracy_cert=bad_cert)
        eb = rep.metadata["error_bar_certification"]
        assert eb["overall_status"] == CERT_UNESTIMATED
        assert eb["signoff_eligible_under_error_bar"] is False
        assert rep.exit_code != 0
        assert rep.metadata["credibility_states"]["signoff_eligible"] is False

    # Direct bypass B check on exact in-band zero reason:
    rep_b = spec.verify(net, accuracy_cert=_make_cert(f, [0.02] + [0.0] * 20, 1e-13, 1e-13, 0.0))
    assert rep_b.metadata["error_bar_certification"]["rules"][0]["reason"] == (
        "zero_error_bar_in_band"
    )

    # Positive control: mor_roussopoulos_bound may be None/0.0 when AMR and residual are > 0.
    rep_ok = spec.verify(net, accuracy_cert=_make_cert(f, [0.005] * 21, 0.002, 1e-8, None))
    assert rep_ok.metadata["error_bar_certification"]["overall_status"] == CERT_AMBIGUOUS or (
        rep_ok.exit_code == 0
    )
    assert rep_ok.metadata["error_bar_certification"]["rules"][0]["status"] != CERT_UNESTIMATED

    # Direct evaluate_error_bar_certification with cert_doc=None must abstain fail-closed.
    plain_rep = spec.verify(net)
    direct = evaluate_error_bar_certification(spec.build(), net, plain_rep, None)
    assert direct["overall_status"] == CERT_UNESTIMATED
    assert direct["signoff_eligible_under_error_bar"] is False
    assert direct["rules"][0]["reason"] == "missing_accuracy_certificate"


@pytest.mark.parametrize("n", [1, 2, 3])
def test_d02_fsv_insufficient_samples_and_convention(n: int) -> None:
    f = np.linspace(1e9, 5e9, n)
    a = np.full(n, 0.05)
    b = np.linspace(0.0, 1.0, n) if n > 1 else np.zeros(n)
    m = compute_fsv_metrics(f, a, b)
    assert m["grade"] == "INSUFFICIENT_SAMPLES"
    assert m["gdm"] is None
    assert m["adm"] is None
    assert m["fdm"] is None
    assert "fsv_convention" in m and m["fsv_convention"]

    # Well-sampled curve also exposes fsv_convention.
    f2 = np.linspace(1e9, 5e9, 21)
    m2 = compute_fsv_metrics(f2, np.full(21, -1.0), np.full(21, -1.0))
    assert m2["grade"] == "Excellent"
    assert m2["fsv_convention"] == m["fsv_convention"]


def test_d03_touchstone_nonfinite_warning_and_diff_rc3(tmp_path: Path) -> None:
    def _rows(bad_tok: str | None = None) -> str:
        out = []
        for i in range(11):
            fg = 1.0 + 0.4 * i
            tok = bad_tok if (bad_tok is not None and i == 5) else "0.9"
            out.append(f"{fg:.6g} 0.03 0 {tok} 0 {tok} 0 0.03 0")
        return "# GHz S MA R 50\n" + "\n".join(out) + "\n"

    good = tmp_path / "good.s2p"
    good.write_text(_rows(), encoding="utf-8")

    for tag, tok in (("nan", "nan"), ("inf", "inf"), ("big", "1e400")):
        bad = tmp_path / f"{tag}.s2p"
        bad.write_text(_rows(tok), encoding="utf-8")
        net = load_touchstone(bad)
        assert not net.is_finite
        assert any("NON_FINITE" in w for w in net.header_warnings)

        for extra in ([], ["--max-delta-db", "1.0"], ["--arbitrate"]):
            res = runner.invoke(app, ["diff", str(good), str(bad), "--json"] + extra)
            assert res.exit_code == 3, f"{tag} {extra}: {res.stdout}"
            payload = json.loads(res.stdout)
            assert payload["exit_code"] == 3
            assert payload["error_code"] == "INPUT_LOAD_ERROR"

    # Non-finite Python API arbitrate_solvers carries explicit reason_code.
    arb = arbitrate_solvers(load_touchstone(good), load_touchstone(tmp_path / "nan.s2p"))
    assert arb.status == CheckStatus.OUT_OF_SCOPE
    assert arb.details.get("reason_code") == "NON_FINITE_INPUT"


@pytest.mark.parametrize("bad_floor", [0.0, 10.0, 300.0, 1e300])
def test_d04_noise_floor_db_rejects_nonnegative(bad_floor: float) -> None:
    f = np.linspace(1e9, 5e9, 21)
    a, b = _line(f, 0.03, 0.90), _line(f, 0.03, 0.50)
    with pytest.raises(ValueError, match="noise_floor_db"):
        arbitrate_solvers(a, b, noise_floor_db=bad_floor)


def test_x11_check_json_error_and_unified_reason_code(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("schema_version: [invalid\n", encoding="utf-8")
    out_dir = tmp_path / "rf_reports"

    res_bad = runner.invoke(
        app, ["check", str(bad_yaml), "--format", "json", "--out-dir", str(out_dir)]
    )
    assert res_bad.exit_code == 3
    payload_bad = json.loads(res_bad.stdout)
    assert payload_bad["ok"] is False
    assert payload_bad["exit_code"] == 3
    assert payload_bad["error_code"] == "CONTRACT_LOAD_ERROR"

    missing = tmp_path / "missing.yaml"
    res_miss = runner.invoke(
        app, ["check", str(missing), "--format", "json", "--out-dir", str(out_dir)]
    )
    assert res_miss.exit_code == 3
    payload_miss = json.loads(res_miss.stdout)
    assert payload_miss["ok"] is False
    assert payload_miss["exit_code"] == 3

    # bounds --json includes reason_code on OUT_OF_SCOPE results.
    oos_yaml = tmp_path / "oos_bounds.yaml"
    oos_yaml.write_text(
        'schema_version: "0.1"\n'
        'name: "oos_test"\n'
        "device:\n  passive: true\n  reciprocal: true\n  num_ports: 2\n"
        "bounds:\n  cohn_filter_loss:\n    qu: 0.5\n    order: 3\n"
        '    f_low: "3.4 GHz"\n    f_high: "3.6 GHz"\n',
        encoding="utf-8",
    )
    res_b = runner.invoke(app, ["bounds", str(oos_yaml), "--json"])
    assert res_b.exit_code == 1
    b_doc = json.loads(res_b.stdout)
    oos_rules = [r for r in b_doc["results"] if r["status"] == "OUT_OF_SCOPE"]
    assert oos_rules
    assert all(r["details"].get("reason_code") for r in oos_rules)

    # batch-verify includes reason_code on OUT_OF_SCOPE verdicts.
    f = np.linspace(1e9, 1.01e9, 5)  # narrow band -> causality OUT_OF_SCOPE or WARN
    bv = verify_single_network(_line(f))
    assert "reason_code" in bv


def test_x16_numerically_converged_propagates_from_cert(tmp_path: Path) -> None:
    f = np.linspace(1e9, 5e9, 21)
    net = _line(f, 0.02, 0.90)
    spec = Contract("x16").passive(2).expect_s_db("rl", 1, 1, ("2 GHz", "4 GHz"), "<=", "-20 dB")

    rep_true = spec.verify(
        net, accuracy_cert=_make_cert(f, [0.005] * 21, 0.002, 1e-8, 1e-6, num_conv=True)
    )
    assert rep_true.exit_code == 0
    assert rep_true.metadata["credibility_states"]["numerically_converged"] is True
    assert rep_true.metadata["credibility_states"]["signoff_eligible"] is True

    rep_false = spec.verify(
        net, accuracy_cert=_make_cert(f, [0.005] * 21, 0.002, 1e-8, 1e-6, num_conv=False)
    )
    assert rep_false.exit_code != 0
    assert rep_false.metadata["credibility_states"]["numerically_converged"] is False
    assert rep_false.metadata["credibility_states"]["eligible_for_ranking"] is False
    assert rep_false.metadata["credibility_states"]["signoff_eligible"] is False

    # Bypass C: diagnose --cert with numerically_converged=False must exit >= 1 (OUT_OF_SCOPE)
    s2p = tmp_path / "clean.s2p"
    rows = [
        f"{(1.0 + 0.2 * i):.3f} 0.02 0.0 0.90 0.0 0.90 0.0 0.02 0.0"
        for i in range(21)
    ]
    s2p.write_text("# GHz S RI R 50\n" + "\n".join(rows) + "\n", encoding="utf-8")
    cert_path = tmp_path / "unconv.json"
    cert_path.write_text(json.dumps({"numerically_converged": False}), encoding="utf-8")
    res_d = runner.invoke(
        app, ["diagnose", str(s2p), "--cert", str(cert_path), "--strict", "--json"]
    )
    doc_d = json.loads(res_d.stdout)
    assert res_d.exit_code == doc_d["exit_code"] >= 1
    assert doc_d["overall_status"] == "OUT_OF_SCOPE"
    assert doc_d["metadata"]["credibility_states"]["numerically_converged"] is False
    assert doc_d["metadata"]["credibility_states"]["eligible_for_ranking"] is False
    assert doc_d["metadata"]["credibility_states"]["signoff_eligible"] is False


def test_x21_feasibility_warns_unverified_prior_points() -> None:
    res = compute_feasibility_map(
        f_ghz=3.0,
        bw_frac=0.1,
        er=4.4,
        loss_budget_db=3.0,
        prior_points=[
            {"label": "null_pt", "il_db": 2.0, "rl_db": 10.0, "physics_verified": None},
            {"label": "false_pt", "il_db": 2.0, "rl_db": 10.0, "physics_verified": False},
            {"label": "ok_pt", "il_db": 2.0, "rl_db": 10.0, "physics_verified": True},
        ],
    )
    assert res["unverified_prior_count"] == 2
    assert len(res["warnings"]) == 2
    assert any("null_pt" in w for w in res["warnings"])
    assert any("false_pt" in w for w in res["warnings"])
