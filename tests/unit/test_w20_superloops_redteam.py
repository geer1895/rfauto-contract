"""Wave W20 red-team penetration suite across all 10 super-loops (non-bypassable exit=2)."""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from rfauto_contract import __version__
from rfauto_contract.bounds.cryo_quantum import QuantumCavesNoiseLimitRule
from rfauto_contract.bounds.foster_reactance import FosterReactanceRule
from rfauto_contract.checks.merkle_lineage import (
    audit_merkle_lineage_chain,
    compute_rfpack_merkle_root,
)
from rfauto_contract.checks.pdn_signoff import PdnSignoffSpec, evaluate_pdn_signoff
from rfauto_contract.checks.si_pi_channel import SiPiChannelSpec, evaluate_si_pi_channel
from rfauto_contract.checks.tapeout_gate import (
    compute_tapeout_certificate_sha256,
    evaluate_tapeout_signoff_gate,
)
from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import ContractSpec, DeviceCapabilities, NetworkData
from rfauto_contract.engine.runner import ContractRunner
from rfauto_contract.integrations import mcp_server
from rfauto_contract.io.rfpack import export_rfpack
from rfauto_contract.io.touchstone import write_touchstone
from rfauto_contract.services.broadband_synthesis import (
    _canonical_proof_sha256,
    prove_feasibility_formal,
)
from rfauto_contract.services.catalog import RuleCatalogService

REPO_ROOT = Path(__file__).resolve().parents[2]
_WIN_DRIVE_RE = re.compile(r"[A-Za-z]:\\")
_BARE_PYPI_RE = re.compile(r"pip\s+install\s+rfauto-contract(?:\s|$|['\"])")


def _clean_net(name: str = "w20_nom", loss_scale: float = 0.96) -> NetworkData:
    freqs = np.linspace(0.0, 40.0e9, 201)
    s = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    phase = np.exp(-1j * 2.0 * math.pi * freqs * 25e-12)
    s[:, 1, 0] = s[:, 0, 1] = loss_scale * phase
    s[:, 0, 0] = s[:, 1, 1] = 0.03 * phase
    return NetworkData(freq_hz=freqs, s=s, z0=np.array([50.0, 50.0]), name=name)


def _base_v3_payloads() -> dict[str, dict[str, Any]]:
    fp = prove_feasibility_formal(
        {"fbw": (0.01, 0.5), "rl_db": (5.0, 40.0)},
        [
            {"id": "min_fbw", "coeffs": {"fbw": 1.0}, "op": ">=", "rhs": 0.05},
            {"id": "bode_fano", "coeffs": {"fbw": 100.0, "rl_db": 1.0}, "op": "<=", "rhs": 35.0},
        ],
    )
    return {
        "formal_proof": fp,
        "si_pi_com": {"com_db": 5.8, "erl_db": 16.0, "status": "PASS"},
        "pdn_signoff": {"z_max_ohm": 0.030, "ir_drop_max_mv": 11.2, "status": "PASS"},
        "xparam_nonlinear": {"p_in_w": 0.1, "p_dc_w": 0.5, "p_out_w": 0.35, "status": "PASS"},
        "quantum_epr": {
            "modes_ghz": [5.1, 7.2],
            "epr_matrix": [[0.82, 0.04], [0.05, 0.85]],
            "purcell_t1_us": 135.0,
            "chi_mhz": -0.24,
            "status": "PASS",
        },
        "multiphysics_stress": {
            "t_max_c": 57.0,
            "von_mises_max_mpa": 14.0,
            "surface_rms_um": 2.1,
            "freq_hz": 28.0e9,
            "converged": True,
        },
        "multipactor_margin": {"margin_db": 8.2, "gap_mm": 0.85, "status": "PASS"},
        "hil_measurement": {"cal_method": "AFR_2X_THRU", "snr_db": 76.0, "status": "PASS"},
    }


def _pack_v3(
    tmp_path: Path,
    name: str,
    payloads: dict[str, dict[str, Any]],
    *,
    loss_scale: float = 0.96,
    parent_roots: list[str] | None = None,
    merkle_override: dict[str, Any] | None = None,
    include_lineage: bool = True,
) -> tuple[Path, str]:
    ts_path = tmp_path / f"{name}.s2p"
    out_zip = tmp_path / f"{name}.rfpack.zip"
    write_touchstone(_clean_net(name, loss_scale=loss_scale), ts_path)
    base_kw: dict[str, Any] = {k: v for k, v in payloads.items() if k != "merkle_lineage"}
    export_rfpack(out_zip, ts_path, **base_kw)
    root = str(compute_rfpack_merkle_root(out_zip)["merkle_root"])
    if include_lineage:
        lineage_blk = (
            dict(merkle_override)
            if merkle_override is not None
            else {
                "schema_version": "1.0",
                "node_id": name,
                "stage": "redteam",
                "bundle_merkle_root": root,
                "merkle_root": root,
                "parent_roots": list(parent_roots or []),
                "verified": True,
            }
        )
        base_kw["merkle_lineage"] = lineage_blk
        export_rfpack(out_zip, ts_path, **base_kw)
    return out_zip, root


def _assert_hard_violation(bundle_path: Path, rule_id: str | None = None) -> None:
    report = ContractRunner().run_rfpack(bundle_path)
    assert report.exit_code == 2, f"Expected exit_code=2, got {report.exit_code}: {report.results}"
    assert report.overall_status == CheckStatus.FAIL
    hv_rules = [
        r
        for r in report.results
        if r.tier == VerdictTier.HARD_VIOLATION and r.status == CheckStatus.FAIL
    ]
    assert hv_rules, f"No HARD_VIOLATION CheckResult found in {report.results}"
    if rule_id is not None:
        assert any(r.rule_id == rule_id for r in hv_rules), (
            f"Expected {rule_id} in HARD_VIOLATION rules {[r.rule_id for r in hv_rules]}"
        )


def test_w20_clean_baseline_rfpack_v3_passes(tmp_path: Path) -> None:
    z, _ = _pack_v3(tmp_path, "clean_base", _base_v3_payloads())
    rep = ContractRunner().run_rfpack(z)
    assert rep.exit_code == 0, f"Unexpected non-zero exit: {rep.results}"
    assert rep.overall_status in (CheckStatus.PASS, CheckStatus.WARN)


def test_w20_loop1_formal_proof_tamper_and_contradiction(tmp_path: Path) -> None:
    # (a) Tampered digest
    p_sha = _base_v3_payloads()
    p_sha["formal_proof"] = dict(p_sha["formal_proof"], certificate_sha256="a" * 64)
    z_sha, _ = _pack_v3(tmp_path, "fp_bad_sha", p_sha)
    _assert_hard_violation(z_sha, "rfpack.formal_proof")

    # (b) Tampered formula field without resealing
    p_fld = _base_v3_payloads()
    p_fld["formal_proof"] = dict(p_fld["formal_proof"], feasible=False, unsat_core=["bode_fano"])
    z_fld, _ = _pack_v3(tmp_path, "fp_bad_fld", p_fld)
    _assert_hard_violation(z_fld, "rfpack.formal_proof")

    # (c) Logically contradictory proof (feasible=True with non-empty unsat_core, resealed)
    p_contra = _base_v3_payloads()
    bad_fp = dict(p_contra["formal_proof"], verified=True, feasible=True, unsat_core=["min_fbw"])
    bad_fp["certificate_sha256"] = _canonical_proof_sha256(bad_fp)
    p_contra["formal_proof"] = bad_fp
    z_contra, _ = _pack_v3(tmp_path, "fp_contra", p_contra)
    _assert_hard_violation(z_contra, "rfpack.formal_proof")


def test_w20_loop2_merkle_lineage_single_and_dag_attacks(tmp_path: Path) -> None:
    base = _base_v3_payloads()

    # (a) Single-bundle forged merkle_root via run_rfpack
    z_forged, _ = _pack_v3(
        tmp_path,
        "ml_forged",
        base,
        merkle_override={"schema_version": "1.0", "merkle_root": "0" * 64, "parent_roots": []},
    )
    _assert_hard_violation(z_forged, "rfpack.merkle_lineage")

    # (b) Single-bundle self-loop via run_rfpack
    z_tmp, r_self = _pack_v3(tmp_path, "ml_self_seed", base, include_lineage=False)
    _ = z_tmp
    z_self, _ = _pack_v3(
        tmp_path,
        "ml_self_seed",
        base,
        merkle_override={
            "schema_version": "1.0",
            "merkle_root": r_self,
            "parent_roots": [r_self],
        },
    )
    _assert_hard_violation(z_self, "rfpack.merkle_lineage")

    # (c) Cross-bundle broken parent hash -> exit_code == 2
    z_orphan, _ = _pack_v3(tmp_path, "ml_orphan", base, parent_roots=["e" * 64])
    orphan_audit = audit_merkle_lineage_chain([z_orphan])
    assert orphan_audit["exit_code"] == 2 and orphan_audit["status"] == "HARD_VIOLATION"

    # (d) Cross-bundle 2-node DAG cycle (A -> B -> A) -> exit_code == 2
    _, r_a = _pack_v3(tmp_path, "cyc_a", base, loss_scale=0.95, include_lineage=False)
    _, r_b = _pack_v3(tmp_path, "cyc_b", base, loss_scale=0.92, include_lineage=False)
    z_a, _ = _pack_v3(tmp_path, "cyc_a", base, loss_scale=0.95, parent_roots=[r_b])
    z_b, _ = _pack_v3(tmp_path, "cyc_b", base, loss_scale=0.92, parent_roots=[r_a])
    cyc_audit = audit_merkle_lineage_chain([z_a, z_b])
    assert cyc_audit["exit_code"] == 2 and cyc_audit["dag_valid"] is False


def test_w20_loop3_multipactor_and_corona_negative_margin(tmp_path: Path) -> None:
    p_mp = _base_v3_payloads()
    p_mp["multipactor_margin"] = {"margin_db": -2.5, "gap_mm": 0.4, "status": "PASS"}
    z_mp, _ = _pack_v3(tmp_path, "mp_neg", p_mp)
    _assert_hard_violation(z_mp, "rfpack.multipactor_margin")

    p_cor = _base_v3_payloads()
    p_cor["multipactor_margin"] = {
        "margin_db": 9.0,
        "corona_margin_db": -1.2,
        "gap_mm": 0.8,
        "status": "PASS",
    }
    z_cor, _ = _pack_v3(tmp_path, "corona_neg", p_cor)
    _assert_hard_violation(z_cor, "rfpack.multipactor_margin")


def test_w20_loop4_tapeout_certificate_forgery_vectors(tmp_path: Path) -> None:
    base = _base_v3_payloads()
    z_ref, _ = _pack_v3(tmp_path, "tc_ref", base, loss_scale=0.95)
    lock_hex = hashlib.sha256(b"w20-lock").hexdigest()
    cert_ok = evaluate_tapeout_signoff_gate(
        z_ref, topology="phased_array", lock_sha256=lock_hex, expected_lock_sha256=lock_hex
    )

    # (a) Tampered digest
    p_dig = dict(base, tapeout_certificate=dict(cert_ok, topology="evil_override"))
    z_dig, _ = _pack_v3(tmp_path, "tc_bad_dig", p_dig)
    _assert_hard_violation(z_dig, "rfpack.tapeout_certificate")

    # (b) Forged APPROVED hiding nested HARD_VIOLATION pillar (recomputed digest)
    hidden_hv = json.loads(json.dumps(cert_ok))
    hidden_hv["pillars"]["multipactor_margin"] = {"status": "HARD_VIOLATION", "exit_code": 2}
    hidden_hv["verdict"] = "APPROVED"
    hidden_hv["status"] = "PASS"
    hidden_hv["all_checks_signed"] = True
    hidden_hv["exit_code"] = 0
    hidden_hv["hard_violation_pillars"] = []
    hidden_hv["failed_pillars"] = []
    hidden_hv["certificate_sha256"] = compute_tapeout_certificate_sha256(hidden_hv)
    z_hv, _ = _pack_v3(tmp_path, "tc_hidden_hv", dict(base, tapeout_certificate=hidden_hv))
    _assert_hard_violation(z_hv, "rfpack.tapeout_certificate")

    # (c) Forged APPROVED hiding nested FAIL pillar (recomputed digest)
    hidden_fail = json.loads(json.dumps(cert_ok))
    hidden_fail["pillars"]["fab_drc_ipc2581_gerber"] = {"status": "FAIL", "exit_code": 1}
    hidden_fail["verdict"] = "APPROVED"
    hidden_fail["status"] = "PASS"
    hidden_fail["all_checks_signed"] = True
    hidden_fail["exit_code"] = 0
    hidden_fail["failed_pillars"] = []
    hidden_fail["certificate_sha256"] = compute_tapeout_certificate_sha256(hidden_fail)
    z_fail, _ = _pack_v3(tmp_path, "tc_hidden_fail", dict(base, tapeout_certificate=hidden_fail))
    _assert_hard_violation(z_fail, "rfpack.tapeout_certificate")

    # (d) Silent passivity enforcement flag in certificate (recomputed digest)
    silent = json.loads(json.dumps(cert_ok))
    silent["passivity_enforced_silently"] = True
    silent["certificate_sha256"] = compute_tapeout_certificate_sha256(silent)
    z_sil, _ = _pack_v3(tmp_path, "tc_silent", dict(base, tapeout_certificate=silent))
    _assert_hard_violation(z_sil, "rfpack.tapeout_certificate")


@pytest.mark.parametrize(
    "case_name,si_payload",
    [
        ("aggressor_passive_false", {"com_db": 6.0, "aggressor_passive": False, "status": "PASS"}),
        (
            "aggressor_sv_gt_1",
            {"com_db": 6.0, "aggressor_max_singular_value": 1.25, "status": "PASS"},
        ),
        (
            "silent_clamp",
            {"com_db": 6.0, "passivity_enforced_silently": True, "status": "PASS"},
        ),
        ("nan_metric", {"com_db": "nan", "erl_db": 15.0, "status": "PASS"}),
    ],
)
def test_w20_loop5_si_pi_com_rfpack_and_direct_nonpassive_aggressor(
    tmp_path: Path, case_name: str, si_payload: dict[str, Any]
) -> None:
    p = _base_v3_payloads()
    p["si_pi_com"] = si_payload
    z, _ = _pack_v3(tmp_path, f"sipi_{case_name}", p)
    _assert_hard_violation(z, "rfpack.si_pi_com")

    # Direct API non-passive aggressor check
    thru = _clean_net("thru")
    freqs = thru.freq_hz
    s_bad = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s_bad[:, 1, 0] = s_bad[:, 0, 1] = 1.4
    agg_bad = NetworkData(freq_hz=freqs, s=s_bad, z0=np.array([50.0, 50.0]), name="bad_agg")
    res = evaluate_si_pi_channel(
        thru,
        SiPiChannelSpec(bit_rate_gbps=112.0, modulation="pam4"),
        fext_aggressors=[agg_bad],
    )
    assert res.tier == VerdictTier.HARD_VIOLATION and res.status == CheckStatus.FAIL


def test_w20_loop6_pdn_negative_impedance_nan_and_nonpassive(tmp_path: Path) -> None:
    p_neg = _base_v3_payloads()
    p_neg["pdn_signoff"] = {"z_target_ohm": 0.05, "worst_z_ohm": -0.02, "status": "PASS"}
    z_neg, _ = _pack_v3(tmp_path, "pdn_neg", p_neg)
    _assert_hard_violation(z_neg, "rfpack.pdn_signoff")

    p_nan = _base_v3_payloads()
    p_nan["pdn_signoff"] = {"ir_drop_max_mv": "nan", "status": "PASS"}
    z_nan, _ = _pack_v3(tmp_path, "pdn_nan", p_nan)
    _assert_hard_violation(z_nan, "rfpack.pdn_signoff")

    freqs = np.geomspace(1e5, 1e8, 41)
    s_active = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s_active[:, 1, 0] = s_active[:, 0, 1] = 1.35
    net_bad = NetworkData(freq_hz=freqs, s=s_active, z0=np.array([50.0, 50.0]), name="bad_pdn")
    res = evaluate_pdn_signoff(net_bad, PdnSignoffSpec(vdd_v=1.0, delta_i_max_a=10.0))
    assert res.tier == VerdictTier.HARD_VIOLATION and res.status == CheckStatus.FAIL


def test_w20_loop7_xparam_energy_conservation_violation(tmp_path: Path) -> None:
    p = _base_v3_payloads()
    p["xparam_nonlinear"] = {
        "p_in_w": 0.1,
        "p_dc_w": 0.4,
        "p_out_w": 0.9,
        "p_refl_w": 0.1,
        "status": "PASS",
    }
    z, _ = _pack_v3(tmp_path, "xp_energy", p)
    _assert_hard_violation(z, "rfpack.xparam_nonlinear")


def test_w20_loop8_quantum_epr_foster_and_caves(tmp_path: Path) -> None:
    # (a) RFPack EPR / Foster sum rule violation
    p = _base_v3_payloads()
    p["quantum_epr"] = {
        "modes_ghz": [5.1, 7.2],
        "epr_matrix": [[0.7, 0.4], [0.6, 0.5]],
        "purcell_t1_us": 120.0,
        "status": "PASS",
    }
    z, _ = _pack_v3(tmp_path, "qe_foster", p)
    _assert_hard_violation(z, "rfpack.quantum_epr")

    # (b) B8 Foster reactance negative slope on lossless passive 1-port
    freqs = np.linspace(1.0e9, 5.0e9, 25)
    # Decreasing reactance X(w) = -100 * (w/w0) yields dX/dw < 0 (non-Foster)
    x_neg = -100.0 * (freqs / 1.0e9)
    z_in = 1j * x_neg
    s11 = (z_in - 50.0) / (z_in + 50.0)
    net_nf = NetworkData(
        freq_hz=freqs,
        s=s11[:, None, None].astype(np.complex128),
        z0=np.array([50.0]),
        name="non_foster",
    )
    nf_path = tmp_path / "non_foster.s1p"
    write_touchstone(net_nf, nf_path)
    spec_1p = ContractSpec(
        name="foster_redteam",
        device=DeviceCapabilities(passive=True, reciprocal=True, num_ports=1),
    )
    r_foster = FosterReactanceRule().evaluate(
        spec_1p, {"lossless": True, "load_sparam": nf_path.name}, tmp_path
    )
    assert r_foster.tier == VerdictTier.HARD_VIOLATION and r_foster.status == CheckStatus.FAIL

    # (c) B61 Caves quantum noise floor violation
    spec_amp = ContractSpec(
        name="caves_redteam",
        device=DeviceCapabilities(passive=False, reciprocal=False, num_ports=2),
    )
    r_caves = QuantumCavesNoiseLimitRule().evaluate(
        spec_amp, {"freq": "6.5 GHz", "gain_db": "20 dB", "claimed_noise_temp_k": 0.05}, tmp_path
    )
    assert r_caves.tier == VerdictTier.HARD_VIOLATION and r_caves.status == CheckStatus.FAIL


def test_w20_loop9_multiphysics_sub_abs_zero_and_nan(tmp_path: Path) -> None:
    p_cold = _base_v3_payloads()
    p_cold["multiphysics_stress"] = {
        "t_max_c": -300.0,
        "von_mises_max_mpa": 10.0,
        "converged": True,
    }
    z_cold, _ = _pack_v3(tmp_path, "mp_cold", p_cold)
    _assert_hard_violation(z_cold, "rfpack.multiphysics_stress")

    p_nan = _base_v3_payloads()
    p_nan["multiphysics_stress"] = {
        "t_max_c": 50.0,
        "von_mises_max_mpa": "nan",
        "converged": True,
    }
    z_nan, _ = _pack_v3(tmp_path, "mp_nan", p_nan)
    _assert_hard_violation(z_nan, "rfpack.multiphysics_stress")


@pytest.mark.parametrize(
    "case_name,hil_payload",
    [
        (
            "silent_clamp",
            {"cal_method": "AFR_2X_THRU", "passivity_enforced_silently": True, "status": "PASS"},
        ),
        (
            "non_passive_sv",
            {"cal_method": "AFR_2X_THRU", "max_singular_value": 1.18, "status": "PASS"},
        ),
        (
            "afr_passive_false",
            {"cal_method": "AFR_2X_THRU", "afr_passive_ok": False, "status": "PASS"},
        ),
        (
            "inf_snr",
            {"cal_method": "AFR_2X_THRU", "snr_db": "inf", "status": "PASS"},
        ),
    ],
)
def test_w20_loop10_hil_measurement_redteam(
    tmp_path: Path, case_name: str, hil_payload: dict[str, Any]
) -> None:
    p = _base_v3_payloads()
    p["hil_measurement"] = hil_payload
    z, _ = _pack_v3(tmp_path, f"hil_{case_name}", p)
    _assert_hard_violation(z, "rfpack.hil_measurement")


def test_w20_v280_invariants_and_hygiene() -> None:
    assert __version__ == "3.0.0rc1"
    cat = RuleCatalogService().summary()
    assert cat["bounds_count"] == 62
    assert cat["core_rf_count"] == 52
    assert cat["rf_system_count"] == 10
    assert cat["metrics_count"] == 26
    assert cat["pareto_count"] == 27
    tool_fns = [
        name
        for name, obj in vars(mcp_server).items()
        if name.startswith("rf_") and not name.startswith("rf_resource_") and callable(obj)
    ]
    res_fns = [
        name
        for name, obj in vars(mcp_server).items()
        if name.startswith("rf_resource_") and callable(obj)
    ]
    assert len(tool_fns) == 12
    assert len(res_fns) == 2

    s1 = (REPO_ROOT / "skills/rfauto-contract/SKILL.md").read_bytes()
    s2 = (REPO_ROOT / ".agents/skills/rfauto-contract/SKILL.md").read_bytes()
    assert s1 == s2
    for rel in (
        "src/rfauto_contract/engine/runner.py",
        "src/rfauto_contract/checks/merkle_lineage.py",
        "src/rfauto_contract/services/broadband_synthesis.py",
        "src/rfauto_contract/web/routes/v5_routes.py",
        "tests/unit/test_w20_superloops_redteam.py",
    ):
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert _WIN_DRIVE_RE.search(txt) is None, f"Drive letter leaked in {rel}"
        assert _BARE_PYPI_RE.search(txt) is None, f"Bare PyPI leaked in {rel}"
