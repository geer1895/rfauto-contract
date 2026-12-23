"""Wave W1 contract tests: mixed .sNp/.rfpack budget, 50 Ohm mask renorm, run_rfpack, v2 HTML."""

from __future__ import annotations

import json
import math
import zipfile
from pathlib import Path

import numpy as np
import pytest
import yaml
from pydantic import ValidationError
from typer.testing import CliRunner

from rfauto_contract import __version__
from rfauto_contract.checks.arbitration import arbitrate_solvers
from rfauto_contract.checks.forensics import check_passivity
from rfauto_contract.checks.mask_assertions import evaluate_spec_rule
from rfauto_contract.core.enums import CheckStatus, ComparisonOp
from rfauto_contract.core.models import ContractSpec, NetworkData, SpecRuleConfig
from rfauto_contract.core.renorm import renormalize_network
from rfauto_contract.core.units import db_to_linear_power, linear_power_to_db
from rfauto_contract.engine.runner import ContractRunner
from rfauto_contract.integrations.cli import app
from rfauto_contract.io.rfpack import RFPACK_SCHEMA_VERSION, export_rfpack, load_rfpack
from rfauto_contract.io.touchstone import write_touchstone
from rfauto_contract.services.budget import (
    LinkBudgetLoadError,
    LinkBudgetSpec,
    evaluate_link_budget,
)

runner = CliRunner()


def test_version_160() -> None:
    assert __version__ == "3.0.0rc1"


def test_mask_assertions_renormalizes_non_50_ohm_consistently() -> None:
    # A matched 75 Ohm 6 dB attenuator has S11=0 in 75 Ohm, but nonzero reflection in 50 Ohm.
    freqs = np.linspace(1e9, 3e9, 21)
    s = np.zeros((21, 2, 2), dtype=np.complex128)
    s[:, 1, 0] = s[:, 0, 1] = 0.5
    net_75 = NetworkData(
        freq_hz=freqs,
        s=s,
        z0=np.array([75.0 + 0j, 75.0 + 0j], dtype=np.complex128),
        name="att_75ohm",
    )
    ref_50 = renormalize_network(net_75, z_ref=50.0)
    expected_s11_db = 20.0 * math.log10(abs(ref_50.s[0, 0, 0]))
    assert expected_s11_db > -20.0

    rule = SpecRuleConfig(
        id="rl_50ohm",
        metric="s_db",
        port_out=1,
        port_in=1,
        band=("1 GHz", "3 GHz"),
        op=ComparisonOp.LE,
        limit="-20 dB",
    )
    res_mask = evaluate_spec_rule(net_75, rule)
    assert res_mask.status == CheckStatus.FAIL
    assert res_mask.measured is not None
    assert res_mask.measured == pytest.approx(expected_s11_db, abs=1e-9)
    assert res_mask.details["renorm_applied"] is True
    assert res_mask.details["renorm_z_ref_ohm"] == 50.0

    # Confirm forensics and arbitration use the identical 50 Ohm power-wave renorm
    # (arbitrate_solvers still flags z0_mismatch honestly while numerical err == 0.0).
    res_pass = check_passivity(net_75)
    assert res_pass.status == CheckStatus.PASS
    res_arb = arbitrate_solvers(net_75, ref_50)
    assert res_arb.details["z0_mismatch"] is True
    assert res_arb.details["max_mag_diff_db"] == pytest.approx(0.0, abs=1e-12)
    assert res_arb.details["max_complex_rel_err"] == pytest.approx(0.0, abs=1e-12)


def test_budget_mixed_snp_rfpack_noise_data_and_honest_gates(tmp_path: Path) -> None:
    freqs = np.linspace(2.0e9, 4.0e9, 21)

    # 1. Passive filter (.s2p) with nonzero reflection & loss
    s_flt = np.zeros((21, 2, 2), dtype=np.complex128)
    s_flt[:, 0, 0] = 0.2 + 0.05j
    s_flt[:, 1, 1] = 0.15 - 0.05j
    s_flt[:, 1, 0] = s_flt[:, 0, 1] = 0.8 * np.exp(-1j * 0.2)
    flt_path = write_touchstone(
        NetworkData(freq_hz=freqs, s=s_flt, z0=np.full(2, 50.0 + 0j)), tmp_path / "bpf.s2p"
    )

    # 2. Active LNA (.rfpack.zip) with standard Touchstone v1 IEEE NoiseData block
    s_lna = np.zeros((21, 2, 2), dtype=np.complex128)
    s_lna[:, 0, 0] = 0.1 - 0.05j
    s_lna[:, 1, 1] = 0.12 + 0.02j
    s_lna[:, 1, 0] = 5.0 * np.exp(-1j * 0.5)
    s_lna[:, 0, 1] = 0.01
    g_opt = complex(0.25 + 0.1j)
    g_opt_mag = abs(g_opt)
    g_opt_deg = math.degrees(math.atan2(g_opt.imag, g_opt.real))
    rn_norm = 15.0 / 50.0
    lna_s2p = tmp_path / "lna.s2p"
    lines = ["# GHz S RI R 50"]
    for idx_f, f_hz in enumerate(freqs):
        m = s_lna[idx_f]
        lines.append(
            f"{f_hz / 1e9:.6f} "
            f"{m[0, 0].real:.6f} {m[0, 0].imag:.6f} "
            f"{m[1, 0].real:.6f} {m[1, 0].imag:.6f} "
            f"{m[0, 1].real:.6f} {m[0, 1].imag:.6f} "
            f"{m[1, 1].real:.6f} {m[1, 1].imag:.6f}"
        )
    lines.append("! Noise parameters: f_GHz NFmin_dB |Gamma_opt| ang_deg rn_norm")
    for f_hz in freqs:
        lines.append(f"{f_hz / 1e9:.6f} 1.200000 {g_opt_mag:.8f} {g_opt_deg:.8f} {rn_norm:.6f}")
    lna_s2p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    lna_pack = export_rfpack(tmp_path / "lna.rfpack.zip", lna_s2p)

    # 3. Verify exact IEEE NoiseData formula against cascaded Gamma_S from bpf
    spec = LinkBudgetSpec.model_validate(
        {
            "name": "Mixed Measured RX",
            "freq": "3 GHz",
            "bandwidth": "10 MHz",
            "stages": [
                {"name": "BPF", "kind": "filter", "sparam_path": "bpf.s2p"},
                {"name": "LNA", "kind": "lna", "rfpack_path": "lna.rfpack.zip", "iip3_dbm": 5.0},
            ],
            "targets": {"max_nf_db": 5.0, "min_gain_db": 10.0},
        }
    )
    res = evaluate_link_budget(spec, base_dir=tmp_path)
    assert res.exit_code == 0
    r_bpf, r_lna = res.stages
    assert r_bpf.source_kind == "touchstone"
    assert r_bpf.source_sha256 is not None and len(r_bpf.source_sha256) == 64
    assert r_bpf.noise_model == "passive_thermal"
    assert r_bpf.vswr_in is not None and r_bpf.vswr_in > 1.0
    assert r_bpf.mismatch_loss_db is not None and r_bpf.mismatch_loss_db > 0.0
    assert r_bpf.available_gain_db is not None and r_bpf.available_gain_db < 0.0

    assert r_lna.source_kind == "rfpack"
    assert r_lna.noise_model == "ieee_noise_data"
    # Manual IEEE F(Gamma_S) verification at Gamma_S = s22_bpf (since Gamma_S1 = 0)
    g_s = complex(s_flt[10, 1, 1])
    g_opt = complex(0.25 + 0.1j)
    f_min = db_to_linear_power(1.2)
    f_exp = f_min + 4.0 * (15.0 / 50.0) * (abs(g_s - g_opt) ** 2) / (
        (1.0 - abs(g_s) ** 2) * (abs(1.0 + g_opt) ** 2)
    )
    assert r_lna.nf_db == pytest.approx(linear_power_to_db(f_exp), abs=1e-3)

    # 4. Active measured stage WITHOUT NoiseData or scalar nf_db -> honest OUT_OF_SCOPE
    lna_nonoise_s2p = write_touchstone(
        NetworkData(freq_hz=freqs, s=s_lna, z0=np.full(2, 50.0 + 0j)),
        tmp_path / "lna_nonoise.s2p",
    )
    res_oos = evaluate_link_budget(
        LinkBudgetSpec.model_validate(
            {
                "name": "No NoiseData Active",
                "freq": "3 GHz",
                "stages": [{"name": "LNA", "kind": "lna", "sparam_path": str(lna_nonoise_s2p)}],
                "targets": {"max_nf_db": 3.0},
            }
        )
    )
    assert res_oos.stages[0].noise_model == "out_of_scope"
    assert res_oos.results[0].status == CheckStatus.OUT_OF_SCOPE

    # 5. Non-passive measured passive stage -> HARD_VIOLATION (exit_code == 2), no clamping
    s_bad = np.zeros((21, 2, 2), dtype=np.complex128)
    s_bad[:, 1, 0] = s_bad[:, 0, 1] = 1.25
    bad_s2p = write_touchstone(
        NetworkData(freq_hz=freqs, s=s_bad, z0=np.full(2, 50.0 + 0j)),
        tmp_path / "bad_passive.s2p",
    )
    res_hard = evaluate_link_budget(
        LinkBudgetSpec.model_validate(
            {
                "name": "Non-Passive Filter",
                "freq": "3 GHz",
                "stages": [{"name": "BadFlt", "kind": "filter", "sparam_path": str(bad_s2p)}],
            }
        )
    )
    assert res_hard.exit_code == 2
    assert res_hard.has_hard_violation is True
    assert res_hard.stages[0].available_gain_db is not None
    assert res_hard.stages[0].available_gain_db > 1.5

    # 6. Out-of-band eval_freq rejected (no extrapolation)
    with pytest.raises(LinkBudgetLoadError, match="outside sweep"):
        evaluate_link_budget(
            LinkBudgetSpec.model_validate(
                {
                    "name": "OOB Freq",
                    "stages": [
                        {
                            "name": "BPF",
                            "kind": "filter",
                            "sparam_path": str(flt_path),
                            "eval_freq": "9 GHz",
                        }
                    ],
                }
            )
        )

    # 7. Mutually exclusive path fields & identical ports rejected
    with pytest.raises(ValidationError):
        LinkBudgetSpec.model_validate(
            {
                "name": "Both Paths",
                "stages": [
                    {
                        "name": "X",
                        "kind": "filter",
                        "sparam_path": str(flt_path),
                        "rfpack_path": str(lna_pack),
                    }
                ],
            }
        )
    with pytest.raises(ValidationError):
        LinkBudgetSpec.model_validate(
            {
                "name": "Same Port",
                "stages": [
                    {
                        "name": "X",
                        "kind": "filter",
                        "sparam_path": str(flt_path),
                        "in_port": 1,
                        "out_port": 1,
                    }
                ],
            }
        )

    # 8. CLI resolves relative paths against YAML parent directory
    yml_path = tmp_path / "rx.yaml"
    yml_path.write_text(yaml.safe_dump(spec.model_dump(mode="json", exclude_none=True)), "utf-8")
    r_cli = runner.invoke(app, ["budget", str(yml_path), "--markdown"])
    assert r_cli.exit_code == 0, r_cli.output
    assert "### Measured 2-Port Stages" in r_cli.stdout


def test_run_rfpack_v2_payloads_and_full_html(tmp_path: Path) -> None:
    freqs = np.linspace(2e9, 4e9, 21)
    s = np.zeros((21, 2, 2), dtype=np.complex128)
    s[:, 0, 0] = 0.08
    s[:, 1, 1] = 0.08
    s[:, 1, 0] = s[:, 0, 1] = 0.92 * np.exp(-1j * 2.0 * np.pi * freqs * 5e-11)
    s2p = write_touchstone(
        NetworkData(freq_hz=freqs, s=s, z0=np.full(2, 50.0 + 0j)), tmp_path / "nom.s2p"
    )
    bundle = export_rfpack(
        tmp_path / "full_v2.rfpack.zip",
        s2p,
        accuracy_certificate={"schema_version": "3.0", "solver": "helm", "max_residual": 1e-8},
        kb_provenance={"notes": [{"title": "Ref", "summary": "Verified."}]},
        mesh_quality={"n_tets": 1200, "n_inverted": 0},
        geometry_spec={"archetype": "patch_antenna", "freq_ghz": 3.0},
        gradients={"dS11_dL": -0.42},
        corner_manifest={"schema_version": "1.0", "corners": []},
        contract_mask={"schema_version": "1.0", "bands": []},
        solver_hints={"preconditioner": "ilu"},
        farfield={"schema_version": "1.0", "max_directivity_dbi": 7.16},
        budget_context={"schema_version": "1.0", "stage_name": "BPF"},
        thermal_drift={"schema_version": "1.0", "delta_f0_hz": -1.2e6},
        calibration_profile={"schema_version": "1.0", "substrate_name": "RO4350B"},
        causal_receipt={"schema_version": "1.0", "symptom_code": "S11_SHIFT"},
    )
    loaded = load_rfpack(bundle)
    assert loaded["manifest"]["schema_version"] == RFPACK_SCHEMA_VERSION

    # ContractRunner.run_rfpack without contract (diagnosis mode)
    rep_diag = ContractRunner().run_rfpack(bundle)
    assert rep_diag.metadata["rfpack_verified"] is True
    assert rep_diag.metadata["touchstone_sha256"] == loaded["touchstone_sha256"]
    assert "farfield" in rep_diag.metadata["rfpack_payload_keys"]
    assert "mesh_quality" in rep_diag.metadata["rfpack_payloads"]

    # ContractRunner.run_rfpack with ContractSpec
    cspec = ContractSpec.model_validate(
        {
            "schema_version": "0.1",
            "name": "RFPack Contract",
            "device": {"passive": True, "reciprocal": True, "num_ports": 2},
            "specs": [
                {
                    "id": "s21_ok",
                    "metric": "s_db",
                    "port_out": 2,
                    "port_in": 1,
                    "band": ["2.2 GHz", "3.8 GHz"],
                    "op": ">=",
                    "limit": "-2 dB",
                }
            ],
        }
    )
    rep_ct = ContractRunner().run_rfpack(bundle, contract=cspec)
    assert rep_ct.exit_code == 0
    assert rep_ct.metadata["rfpack_verified"] is True

    # CLI rfpack-inspect --html renders ALL payloads with zero CDN
    html_out = tmp_path / "proof.html"
    r_insp = runner.invoke(app, ["rfpack-inspect", str(bundle), "--json", "--html", str(html_out)])
    assert r_insp.exit_code == 0, r_insp.output
    parsed = json.loads(r_insp.stdout)
    assert "farfield" in parsed["payload_keys"]
    html_doc = html_out.read_text(encoding="utf-8")
    assert "http://" not in html_doc
    assert "https://" not in html_doc
    assert "oscilloscope" not in html_doc
    for token in (
        "pl_mesh_quality",
        "pl_geometry_spec",
        "pl_gradients",
        "pl_corner_manifest",
        "pl_contract_mask",
        "pl_solver_hints",
        "pl_farfield",
        "pl_budget_context",
        "pl_thermal_drift",
        "pl_calibration_profile",
        "pl_causal_receipt",
        "RO4350B",
        "S11_SHIFT",
        "7.16",
    ):
        assert token in html_doc, f"Missing payload section {token} in proof.html"

    # Tampered bundle fails closed
    bad_zip = tmp_path / "tampered.rfpack.zip"
    with zipfile.ZipFile(bundle, "r") as src, zipfile.ZipFile(bad_zip, "w") as dst:
        for info in src.infolist():
            data = src.read(info.filename)
            if info.filename == loaded["touchstone_name"]:
                data += b"\n! tamper\n"
            dst.writestr(info.filename, data)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        ContractRunner().run_rfpack(bad_zip)
