"""Unit tests for M2 checks, mask assertions, corners, arbitration, and ContractRunner."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from rfauto_contract.checks import (
    arbitrate_solvers,
    check_causality,
    check_integrity,
    check_passivity,
    check_reciprocity,
    check_undersampling,
    evaluate_corners,
    evaluate_spec_rule,
)
from rfauto_contract.core.enums import CheckStatus, ComparisonOp, VerdictTier
from rfauto_contract.core.models import ContractSpec, NetworkData, SpecRuleConfig
from rfauto_contract.engine import ContractRunner, diff_networks
from rfauto_contract.io import write_touchstone


def _make_causal_bandpass(
    freqs: np.ndarray,
    *,
    f0: float = 3.5e9,
    bw: float = 0.25e9,
    loss_db: float = 1.0,
    z0: float = 50.0,
) -> NetworkData:
    """Synthesize a physically realizable 2nd-order passive reciprocal bandpass filter."""
    s_jw = 1j * 2.0 * np.pi * freqs
    w0 = 2.0 * np.pi * f0
    dw = 2.0 * np.pi * bw
    loss = 10.0 ** (-loss_db / 20.0)
    # Standard 2-pole Butterworth-like passive bandpass transfer function.
    q = w0 / dw
    norm_s = q * (s_jw / w0 + w0 / s_jw)
    h = loss / (1.0 + math.sqrt(2.0) * norm_s + norm_s**2)
    r = np.sqrt(np.maximum(0.0, 1.0 - np.abs(h) ** 2))
    # Construct causal symmetric passive reflection using minimum-phase shift approximation.
    phase_r = np.angle(h) + np.pi / 2.0
    s11 = 0.95 * r * np.exp(1j * phase_r)
    s = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s[:, 0, 0] = s11
    s[:, 1, 1] = s11
    s[:, 1, 0] = h
    s[:, 0, 1] = h
    return NetworkData(
        freq_hz=freqs, s=s, z0=np.array([z0, z0], dtype=np.complex128), name="bpf_nominal"
    )


def test_mask_assertions_metrics_and_signed_margins() -> None:
    freqs = np.linspace(3.0e9, 4.0e9, 101)
    net = _make_causal_bandpass(freqs, f0=3.5e9, bw=0.4e9, loss_db=1.0)

    r_pass = SpecRuleConfig(
        id="pb_il",
        metric="s_db",
        port_out=2,
        port_in=1,
        band=("3.45 GHz", "3.55 GHz"),
        op=ComparisonOp.GE,
        limit="-1.5 dB",
    )
    res_p = evaluate_spec_rule(net, r_pass)
    assert res_p.status == CheckStatus.PASS
    assert res_p.margin is not None and res_p.margin > 0.0
    assert res_p.worst_freq_hz is not None

    r_fail = SpecRuleConfig(
        id="pb_il_tight",
        metric="s_db",
        port_out=2,
        port_in=1,
        band=("3.45 GHz", "3.55 GHz"),
        op=ComparisonOp.GE,
        limit="-0.5 dB",
    )
    res_f = evaluate_spec_rule(net, r_fail)
    assert res_f.status == CheckStatus.FAIL
    assert res_f.margin is not None and res_f.margin < 0.0

    # VSWR & group delay & passband ripple
    assert evaluate_spec_rule(
        net,
        SpecRuleConfig(
            id="pb_vswr", metric="vswr", port_out=1, port_in=1,
            band=("3.48 GHz", "3.52 GHz"), op=ComparisonOp.LE, limit="3.0",
        ),
    ).status == CheckStatus.PASS
    assert evaluate_spec_rule(
        net,
        SpecRuleConfig(
            id="pb_gd", metric="group_delay_ns", port_out=2, port_in=1,
            band=("3.48 GHz", "3.52 GHz"), op=ComparisonOp.LE, limit="10 ns",
        ),
    ).status == CheckStatus.PASS
    assert evaluate_spec_rule(
        net,
        SpecRuleConfig(
            id="pb_rip", metric="passband_ripple_db", port_out=2, port_in=1,
            band=("3.45 GHz", "3.55 GHz"), op=ComparisonOp.LE, limit="1.0 dB",
        ),
    ).status == CheckStatus.PASS

    # Out-of-sweep band fails cleanly.
    res_empty = evaluate_spec_rule(
        net,
        SpecRuleConfig(
            id="oom", metric="s_db", port_out=2, port_in=1,
            band=("8 GHz", "9 GHz"), op=ComparisonOp.LE, limit="-20 dB",
        ),
    )
    assert res_empty.status == CheckStatus.FAIL


def test_forensics_causality_and_undersampling() -> None:
    freqs = np.linspace(2.0e9, 5.0e9, 151)
    # Clean causal low-pass/bandpass response
    s_jw = 1j * 2.0 * np.pi * freqs
    w0 = 2.0 * np.pi * 3.5e9
    h = 0.85 / (1.0 + s_jw / w0)
    s_ok = np.zeros((151, 2, 2), dtype=np.complex128)
    s_ok[:, 1, 0] = h
    s_ok[:, 0, 1] = h
    s_ok[:, 0, 0] = 0.2 * (s_jw / w0) / (1.0 + s_jw / w0)
    s_ok[:, 1, 1] = s_ok[:, 0, 0]
    net_ok = NetworkData(freq_hz=freqs, s=s_ok, z0=np.array([50.0, 50.0], dtype=np.complex128))

    assert check_integrity(net_ok).status == CheckStatus.PASS
    assert check_passivity(net_ok).status == CheckStatus.PASS
    assert check_reciprocity(net_ok).status == CheckStatus.PASS
    c_res = check_causality(net_ok, rmse_tol=0.05, mode="fail")
    assert c_res.status == CheckStatus.PASS
    assert c_res.details["method"] == "triverio_fdr_two_stage"
    assert check_undersampling(net_ok).status == CheckStatus.PASS

    # Long uniform transmission line must NOT trigger false undersampling alarm.
    tau = 2.0e-9  # 2 ns -> huge phase wrap across 3 GHz, yet perfectly linear
    s_line = np.zeros((151, 2, 2), dtype=np.complex128)
    s_line[:, 1, 0] = np.exp(-1j * 2.0 * np.pi * freqs * tau)
    s_line[:, 0, 1] = s_line[:, 1, 0]
    net_line = NetworkData(freq_hz=freqs, s=s_line, z0=np.array([50.0, 50.0], dtype=np.complex128))
    assert check_undersampling(net_line).status == CheckStatus.PASS


def test_corners_arbitration_and_contract_runner(tmp_path: Path) -> None:
    freqs = np.linspace(3.0e9, 4.0e9, 101)
    nom = _make_causal_bandpass(freqs, f0=3.5e9, bw=0.4e9, loss_db=1.0)
    sec_ok = _make_causal_bandpass(freqs, f0=3.505e9, bw=0.4e9, loss_db=1.05)
    sec_bad = _make_causal_bandpass(freqs, f0=3.65e9, bw=0.4e9, loss_db=1.0)

    assert arbitrate_solvers(nom, sec_ok, max_mag_diff_db=1.0).status == CheckStatus.PASS
    bad_arb = arbitrate_solvers(
        nom, sec_bad, max_mag_diff_db=1.0, max_center_freq_shift_hz=30e6
    )
    assert bad_arb.status == CheckStatus.FAIL

    # Process corners: 3 pass, 1 shifted corner fails -> yield = 0.75
    spec = ContractSpec.model_validate(
        {
            "schema_version": "0.1",
            "name": "Runner E2E Filter",
            "device": {
                "passive": True,
                "reciprocal": True,
                "num_ports": 2,
                "topology_class": "filter",
            },
            "specs": [
                {
                    "id": "pb_il",
                    "metric": "s_db",
                    "port_out": 2,
                    "port_in": 1,
                    "band": ["3.45 GHz", "3.55 GHz"],
                    "op": ">=",
                    "limit": "-2.0 dB",
                }
            ],
            "forensics": {"check_causality": False},
            "corners": {"min_yield": 0.75},
            "arbitration": {
                "enabled": True,
                "max_mag_diff_db": 1.0,
                "max_center_freq_shift": "35 MHz",
            },
        }
    )
    c_list = [
        _make_causal_bandpass(freqs, f0=3.49e9, bw=0.4e9, loss_db=1.1),
        _make_causal_bandpass(freqs, f0=3.50e9, bw=0.4e9, loss_db=1.0),
        _make_causal_bandpass(freqs, f0=3.51e9, bw=0.4e9, loss_db=1.1),
        _make_causal_bandpass(freqs, f0=3.90e9, bw=0.2e9, loss_db=1.0),
    ]
    c_res = evaluate_corners(spec, c_list)
    assert c_res.status == CheckStatus.PASS
    assert c_res.measured == 0.75

    # End-to-end ContractRunner with files on disk
    nom_p = write_touchstone(nom, tmp_path / "nom.s2p")
    sec_p = write_touchstone(sec_ok, tmp_path / "sec.s2p")
    yaml_path = tmp_path / "rf-contract.yaml"
    yaml_path.write_text(
        f"""
schema_version: "0.1"
name: "Disk Filter"
device:
  passive: true
  reciprocal: true
  num_ports: 2
  topology_class: filter
artifacts:
  nominal: "./{nom_p.name}"
  secondary_solver: "./{sec_p.name}"
specs:
  - id: pb_il
    metric: s_db
    port_out: 2
    port_in: 1
    band: ["3.45 GHz", "3.55 GHz"]
    op: ">="
    limit: "-2.0 dB"
forensics:
  check_causality: false
arbitration:
  enabled: true
  max_mag_diff_db: 1.0
  max_center_freq_shift: "35 MHz"
""",
        encoding="utf-8",
    )
    report = ContractRunner().run_file(yaml_path)
    assert report.overall_status == CheckStatus.PASS
    assert report.exit_code == 0
    assert report.forensics_clean is True
    assert report.has_hard_violation is False

    # Semantic diff detects regression between nominal and shifted design.
    diff = diff_networks(nom, sec_bad, spec)
    assert diff["any_regression"] is True
    assert diff["center_freq_shift_hz"] > 100e6
    assert VerdictTier.SPEC_ASSERTION in {r.tier for r in report.results}
