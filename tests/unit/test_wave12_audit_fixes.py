"""Counterexample-first regression tests for Wave 1 (C1, S-5) and Wave 2 (C2, S-6, S-9)."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from rfauto_contract.benchmark.scoring import compute_rlvr_reward, score_runs
from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import (
    CheckResult,
    ContractReport,
    ContractSpec,
    DeviceCapabilities,
    NetworkData,
    SpecRuleConfig,
)
from rfauto_contract.engine.runner import ContractRunner
from rfauto_contract.integrations import mcp_server
from rfauto_contract.integrations.cli import app
from rfauto_contract.io.touchstone import write_touchstone
from rfauto_contract.services.diagnosis import diagnose_network
from rfauto_contract.services.feasibility import compute_feasibility_map

REPO_ROOT = Path(__file__).resolve().parents[2]
CLI = CliRunner()


def _make_nyquist_undersampled_2p(path: Path) -> Path:
    """Lossless delay line whose median step phase rotation exceeds 135 deg."""
    freqs = np.linspace(1.0e9, 10.0e9, 19)  # 0.5 GHz step
    tau = 0.9e-9  # 0.5 GHz * 0.9 ns * 360 = 162 deg/step (> 135 deg)
    ph = np.exp(-1j * 2.0 * math.pi * freqs * tau)
    s = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s[:, 1, 0] = 0.95 * ph
    s[:, 0, 1] = 0.95 * ph
    s[:, 0, 0] = 0.05
    s[:, 1, 1] = 0.05
    return write_touchstone(
        NetworkData(freq_hz=freqs, s=s, z0=np.array([50.0, 50.0], dtype=np.complex128)),
        path,
    )


def _make_clean_2p(path: Path, *, n_freqs: int = 41) -> Path:
    freqs = np.linspace(2.0e9, 4.0e9, n_freqs)
    tau = 0.05e-9
    ph = np.exp(-1j * 2.0 * math.pi * freqs * tau)
    s = np.zeros((n_freqs, 2, 2), dtype=np.complex128)
    s[:, 1, 0] = 0.9 * ph
    s[:, 0, 1] = 0.9 * ph
    s[:, 0, 0] = 0.05
    s[:, 1, 1] = 0.05
    return write_touchstone(
        NetworkData(freq_hz=freqs, s=s, z0=np.array([50.0, 50.0], dtype=np.complex128)),
        path,
    )


# ---------------------------------------------------------------------------
# C1: feasibility target-vs-bound checks & strict mode
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("targets", "expected_code"),
    [
        ({"rl_db": 240.0}, "RL_EXCEEDS_BODE_FANO_CEILING"),
        ({"s11_max_db": -240.0}, "RL_EXCEEDS_BODE_FANO_CEILING"),
        ({"rl_db": -5.0}, "RL_NEGATIVE_NON_PASSIVE"),
        ({"il_db": -240.0}, "IL_NEGATIVE_NON_PASSIVE"),
        ({"il_db": 0.2}, "IL_BELOW_COHN_FLOOR"),
        ({"s21_min_db": 2.0}, "IL_NEGATIVE_NON_PASSIVE"),
        ({"s21_min_db": -0.2}, "IL_BELOW_COHN_FLOOR"),
        ({"nf_db": -1.0}, "NF_NEGATIVE_UNPHYSICAL"),
        ({"nf_db": 0.5}, "NF_BELOW_FRIIS_FLOOR"),
        ({"ka": 0.1}, "KA_BELOW_CHU_HARRINGTON_BOUND"),
        ({"ka": 0.0}, "KA_NON_POSITIVE"),
    ],
)
def test_c1_feasibility_rejects_impossible_targets(
    targets: dict[str, object], expected_code: str
) -> None:
    res = compute_feasibility_map(
        f_ghz=3.5,
        bw_frac=0.06,
        er=3.55,
        loss_budget_db=2.0,
        spec_targets=targets,
    )
    assert res["feasible"] is False
    codes = {r["reason_code"] for r in res["reasons"]}
    assert expected_code in codes

    mcp_res = mcp_server.rf_check_feasibility(
        3.5, 0.06, er=3.55, loss_budget_db=2.0, spec_targets=targets
    )
    assert mcp_res["feasible"] is False
    assert mcp_res["exit_code"] == 1
    assert mcp_res["is_error"] is True


def test_c1_feasibility_prior_points_and_wideband_bode_fano() -> None:
    res_prior = compute_feasibility_map(
        f_ghz=3.5,
        bw_frac=0.06,
        er=3.55,
        loss_budget_db=2.0,
        prior_points=[{"label": "bad_prior", "rl_db": 240.0, "il_db": -240.0}],
    )
    assert res_prior["feasible"] is False
    codes = {r["reason_code"] for r in res_prior["reasons"]}
    assert "RL_EXCEEDS_BODE_FANO_CEILING" in codes
    assert "IL_NEGATIVE_NON_PASSIVE" in codes

    # Wideband Bode-Fano ceiling at bw_frac=0.5 is ~54.57 dB -> rl_db=60.0 fails.
    res_wb = compute_feasibility_map(
        f_ghz=3.5,
        bw_frac=0.5,
        spec_targets=[{"label": "wb_rl", "rl_db": 60.0}],
    )
    assert res_wb["feasible"] is False
    assert any(r["reason_code"] == "RL_EXCEEDS_BODE_FANO_CEILING" for r in res_wb["reasons"])

    # Feasible targets stay feasible.
    res_ok = compute_feasibility_map(
        f_ghz=3.5,
        bw_frac=0.06,
        er=3.55,
        loss_budget_db=2.0,
        spec_targets={"rl_db": 15.0, "il_db": 1.5, "nf_db": 4.0, "ka": 1.0},
    )
    assert res_ok["feasible"] is True
    assert res_ok["reasons"] == []


def test_c1_feasibility_strict_elevates_warn_across_api_mcp_cli() -> None:
    # Narrow bw_frac=0.01 without loss_budget_db yields Cohn IL > 3 dB -> status WARN.
    non_strict = compute_feasibility_map(f_ghz=3.5, bw_frac=0.01, er=3.55, strict=False)
    assert non_strict["axes"]["cohn_loss"]["status"] == "WARN"
    assert non_strict["feasible"] is True

    strict_res = compute_feasibility_map(f_ghz=3.5, bw_frac=0.01, er=3.55, strict=True)
    assert strict_res["feasible"] is False
    assert any(r["reason_code"] == "STRICT_WARN_ESCALATED" for r in strict_res["reasons"])

    mcp_ok = mcp_server.rf_check_feasibility(3.5, 0.01, er=3.55, strict=False)
    assert mcp_ok["exit_code"] == 0 and mcp_ok["is_error"] is False
    mcp_strict = mcp_server.rf_check_feasibility(3.5, 0.01, er=3.55, strict=True)
    assert mcp_strict["exit_code"] == 1 and mcp_strict["is_error"] is True

    cli_ok = CLI.invoke(app, ["feasibility", "--f-ghz", "3.5", "--bw-frac", "0.01", "--er", "3.55"])
    assert cli_ok.exit_code == 0
    assert json.loads(cli_ok.stdout)["exit_code"] == 0

    cli_strict = CLI.invoke(
        app, ["feasibility", "--f-ghz", "3.5", "--bw-frac", "0.01", "--er", "3.55", "--strict"]
    )
    assert cli_strict.exit_code == 1
    assert json.loads(cli_strict.stdout)["exit_code"] == 1


@pytest.mark.parametrize(
    ("doc", "expected_code"),
    [
        ({"rl_db": 240.0}, "RL_EXCEEDS_BODE_FANO_CEILING"),
        ({"il_db": -240.0}, "IL_NEGATIVE_NON_PASSIVE"),
        ({"s11_max_db": -240.0}, "RL_EXCEEDS_BODE_FANO_CEILING"),
        ({"s21_min_db": 240.0}, "IL_NEGATIVE_NON_PASSIVE"),
        ({"nf_db": -5.0}, "NF_NEGATIVE_UNPHYSICAL"),
        ({"ka": 0.01}, "KA_BELOW_CHU_HARRINGTON_BOUND"),
        (
            {"targets": [{"label": "wb_t", "bw_frac": 0.5, "rl_db": 60.0}]},
            "RL_EXCEEDS_BODE_FANO_CEILING",
        ),
        ({"il_db": 1.5, "order": 0}, "NON_FINITE_TARGET"),
        ({"il_db": 1.5, "order": -1}, "NON_FINITE_TARGET"),
        ({"il_db": 1.5, "order": True}, "NON_FINITE_TARGET"),
    ],
)
def test_c1_cli_single_dict_and_spec_targets_never_bypass(
    tmp_path: Path, doc: dict[str, object], expected_code: str
) -> None:
    tgt = tmp_path / "target.json"
    tgt.write_text(json.dumps(doc), encoding="utf-8")
    res = CLI.invoke(
        app,
        ["feasibility", "--f-ghz", "3.5", "--bw-frac", "0.1", "--prior-points", str(tgt)],
    )
    assert res.exit_code == 1, res.output
    payload = json.loads(res.stdout)
    assert payload["feasible"] is False
    assert payload["exit_code"] == 1
    assert any(r["reason_code"] == expected_code for r in payload["reasons"])
    if "targets" in doc:
        assert payload["target_violations"][0]["source"] == "spec_target"


# ---------------------------------------------------------------------------
# S-5: scoring.py OUT_OF_SCOPE / physics_verified=False|None never PASS
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "overall,metadata",
    [
        (CheckStatus.OUT_OF_SCOPE, {"credibility_states": {"physics_verified": False}}),
        (CheckStatus.OUT_OF_SCOPE, {"credibility_states": {"physics_verified": None}}),
        (CheckStatus.OUT_OF_SCOPE, {}),
        (CheckStatus.PASS, {"credibility_states": {"physics_verified": False}}),
        (CheckStatus.PASS, {"credibility_states": {"physics_verified": None}}),
    ],
)
def test_s5_scoring_never_passes_oos_or_unverified(
    overall: CheckStatus, metadata: dict[str, object]
) -> None:
    rep = ContractReport(
        contract_name="oos_case",
        task_id="t-oos",
        overall_status=overall,
        exit_code=0,
        has_hard_violation=False,
        forensics_clean=True,
        results=[
            CheckResult(
                rule_id="checks.forensics.passivity",
                category="forensics",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.PASS,
            ),
            CheckResult(
                rule_id="checks.forensics.reciprocity",
                category="forensics",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.OUT_OF_SCOPE,
            ),
        ],
        metadata=metadata,
    )
    rew = compute_rlvr_reward(rep)
    assert rew.forensics_score == 0.0
    assert rew.phys_gate == 0.0
    assert rew.total_reward <= 0.0

    board = score_runs([{"model": "m", "task_id": "t-oos", "report": rep.model_dump(mode="json")}])
    row = board["leaderboard"][0]
    assert row["pass_at_k"]["1"] == 0.0
    assert row["forensics_clean_rate"] == 0.0
    assert row["tasks"]["t-oos"]["n_passed"] == 0


def test_s5_scoring_blocks_core_oos_error_partial_and_incomplete_evidence() -> None:
    cases = [
        ContractReport(
            contract_name="all_oos",
            task_id="t-all-oos",
            overall_status=CheckStatus.PASS,
            exit_code=0,
            forensics_clean=True,
            results=[
                CheckResult(
                    rule_id="checks.forensics.passivity",
                    category="forensics",
                    tier=VerdictTier.HARD_VIOLATION,
                    status=CheckStatus.OUT_OF_SCOPE,
                )
            ],
            metadata={},
        ),
        ContractReport(
            contract_name="ev_incomplete",
            task_id="t-ev-inc",
            overall_status=CheckStatus.PASS,
            exit_code=0,
            forensics_clean=True,
            results=[
                CheckResult(
                    rule_id="checks.forensics.passivity",
                    category="forensics",
                    tier=VerdictTier.HARD_VIOLATION,
                    status=CheckStatus.PASS,
                )
            ],
            metadata={
                "credibility_states": {"physics_verified": True, "evidence_complete": False}
            },
        ),
        ContractReport(
            contract_name="partial_pas",
            task_id="t-partial",
            overall_status=CheckStatus.PASS,
            exit_code=0,
            forensics_clean=True,
            results=[
                CheckResult(
                    rule_id="checks.forensics.passivity",
                    category="forensics",
                    tier=VerdictTier.HARD_VIOLATION,
                    status=CheckStatus.PASS,
                    details={"partial_necessary_condition_only": True},
                )
            ],
            metadata={"credibility_states": {"physics_verified": True}},
        ),
        ContractReport(
            contract_name="full_pas_false",
            task_id="t-fp-false",
            overall_status=CheckStatus.PASS,
            exit_code=0,
            forensics_clean=True,
            results=[
                CheckResult(
                    rule_id="checks.forensics.passivity",
                    category="forensics",
                    tier=VerdictTier.HARD_VIOLATION,
                    status=CheckStatus.PASS,
                    details={"full_passivity_proven": False},
                )
            ],
            metadata={"credibility_states": {"physics_verified": True}},
        ),
        ContractReport(
            contract_name="forensics_err",
            task_id="t-f-err",
            overall_status=CheckStatus.PASS,
            exit_code=0,
            forensics_clean=True,
            results=[
                CheckResult(
                    rule_id="checks.forensics.passivity",
                    category="forensics",
                    tier=VerdictTier.HARD_VIOLATION,
                    status=CheckStatus.ERROR,
                )
            ],
            metadata={},
        ),
    ]
    for rep in cases:
        rew = compute_rlvr_reward(rep)
        assert rew.forensics_score == 0.0, rep.contract_name
        assert rew.phys_gate == 0.0, rep.contract_name
        assert rew.total_reward <= 0.0, rep.contract_name
        board = score_runs(
            [{"model": "m", "task_id": rep.task_id, "report": rep.model_dump(mode="json")}]
        )
        row = board["leaderboard"][0]
        assert row["pass_at_k"]["1"] == 0.0, rep.contract_name
        assert row["forensics_clean_rate"] == 0.0, rep.contract_name


def test_s5_scoring_verified_pass_still_passes() -> None:
    rep = ContractReport(
        contract_name="ok_case",
        task_id="t-ok",
        overall_status=CheckStatus.PASS,
        exit_code=0,
        has_hard_violation=False,
        forensics_clean=True,
        results=[
            CheckResult(
                rule_id="checks.forensics.passivity",
                category="forensics",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.PASS,
            )
        ],
        metadata={"credibility_states": {"physics_verified": True}},
    )
    rew = compute_rlvr_reward(rep)
    assert rew.forensics_score == 1.0
    assert rew.phys_gate == 1.0
    assert rew.total_reward > 0.5
    board = score_runs([{"model": "m", "task_id": "t-ok", "report": rep.model_dump(mode="json")}])
    assert board["leaderboard"][0]["pass_at_k"]["1"] == 1.0


# ---------------------------------------------------------------------------
# C2 + S-6: JSON rc=3 error envelopes, zero bare Exit(3), exit_code==rc,
#           undersampling guard in analysis_cmds, OUT_OF_SCOPE exit parity
# ---------------------------------------------------------------------------


def test_c2_no_bare_typer_exit_3_outside_fail_cli() -> None:
    cmd_dir = REPO_ROOT / "src" / "rfauto_contract" / "integrations" / "cli_commands"
    pat = re.compile(r"typer\.Exit\(\s*(?:code\s*=\s*)?3\s*\)")
    offenders: list[str] = []
    for path in sorted(cmd_dir.glob("*.py")):
        lines = path.read_text(encoding="utf-8").splitlines()
        for idx, line in enumerate(lines, start=1):
            in_fail_cli = path.name == "_common.py" and "def _fail_cli" in "\n".join(
                lines[max(0, idx - 18) : idx]
            )
            if pat.search(line) and not in_fail_cli:
                offenders.append(f"{path.name}:{idx}: {line.strip()}")
    assert offenders == [], f"Found bare typer.Exit(3): {offenders}"


def test_c2_json_error_envelopes_on_rc_3(tmp_path: Path) -> None:
    missing = str(tmp_path / "does_not_exist.s2p")
    missing_yaml = str(tmp_path / "does_not_exist.yaml")
    missing_json = str(tmp_path / "does_not_exist.json")

    cases: list[list[str]] = [
        ["check", missing_yaml, "--format", "json"],
        ["bounds", missing_yaml, "--json"],
        ["diagnose", missing, "--json"],
        ["diff", missing, missing, "--json"],
        ["fixture", missing, "--json"],
        ["si-pi", missing, "--json"],
        ["pdn", missing, "--json"],
        [
            "spurious",
            "--f-rf-min-ghz",
            "2",
            "--f-rf-max-ghz",
            "1",
            "--f-if-min-ghz",
            "0.1",
            "--f-if-max-ghz",
            "0.2",
            "--json",
        ],
        ["stability", missing, "--json"],
        ["tdr", missing, "--json"],
        ["filter-audit", missing, "--json"],
        ["vna-12term", missing_json, "--json"],
        ["trl-kit", missing, missing, missing, "--json"],
        ["array-scan", missing, "--positions", "[[0,0]]", "--json"],
        ["ndf-stability", missing_json, "--json"],
        ["large-signal", missing, "--json"],
        ["cam-signoff", "--json"],
        ["budget", missing_yaml, "--json"],
        ["feasibility", "--f-ghz", "-1", "--bw-frac", "0.1"],
        ["validate-suite", missing_yaml, "--json"],
        ["score-runs", missing_json],
        ["rfpack-inspect", str(tmp_path / "missing.rfpack.zip"), "--json"],
        [
            "inject-fault",
            missing,
            "--fault",
            "non_passive",
            "--out",
            str(tmp_path / "out.s2p"),
            "--json",
        ],
    ]
    for argv in cases:
        res = CLI.invoke(app, argv)
        assert res.exit_code == 3, f"{argv}: expected rc=3, got {res.exit_code} ({res.output})"
        payload = json.loads(res.stdout)
        assert payload["ok"] is False, argv
        assert payload["exit_code"] == 3, argv
        assert isinstance(payload["error_code"], str) and payload["error_code"], argv
        assert isinstance(payload["message"], str) and payload["message"], argv


def test_c2_exit_code_matches_rc_across_json_commands(tmp_path: Path) -> None:
    s2p = _make_clean_2p(tmp_path / "clean.s2p")
    commands = [
        ["rules", "--json"],
        ["plugins", "--json"],
        ["inspect", str(s2p)],
        ["tdr", str(s2p), "--json"],
        ["stability", str(s2p), "--json"],
        ["fixture", str(s2p), "--json"],
        ["filter-audit", str(s2p), "--json"],
        ["diagnose", str(s2p), "--json"],
        ["batch-verify", str(s2p), "--json"],
        [
            "feasibility",
            "--f-ghz",
            "3.5",
            "--bw-frac",
            "0.06",
            "--er",
            "3.55",
            "--loss-budget-db",
            "2.0",
        ],
    ]
    for argv in commands:
        res = CLI.invoke(app, argv)
        payload = json.loads(res.stdout)
        assert "exit_code" in payload, f"Missing exit_code for {argv}: {list(payload.keys())}"
        assert payload["exit_code"] == res.exit_code, (
            f"Mismatch for {argv}: {payload['exit_code']} != {res.exit_code}"
        )


@pytest.mark.parametrize("cmd", ["tdr", "stability", "fixture", "filter-audit"])
def test_s6_analysis_cmds_undersampling_guard(tmp_path: Path, cmd: str) -> None:
    us = _make_nyquist_undersampled_2p(tmp_path / "undersampled.s2p")

    r0 = CLI.invoke(app, [cmd, str(us), "--json"])
    p0 = json.loads(r0.stdout)
    assert p0["status"] == "OUT_OF_SCOPE", f"{cmd}: {p0}"
    assert p0["reason_code"] == "UNDERSAMPLED_RESONANCE", f"{cmd}: {p0}"
    assert p0["exit_code"] == r0.exit_code == 0

    r1 = CLI.invoke(app, [cmd, str(us), "--strict", "--json"])
    p1 = json.loads(r1.stdout)
    assert p1["status"] == "OUT_OF_SCOPE", f"{cmd}: {p1}"
    assert p1["reason_code"] == "UNDERSAMPLED_RESONANCE", f"{cmd}: {p1}"
    assert p1["exit_code"] == r1.exit_code == 1


def test_s6_out_of_scope_exit_parity_diagnose_vs_runner() -> None:
    freqs = np.linspace(1.0e9, 2.0e9, 21)
    s = np.zeros((21, 2, 2), dtype=np.complex128)
    s[:, 1, 0] = 0.8
    net = NetworkData(freq_hz=freqs, s=s, z0=np.array([50.0, 50.0]))
    mask_partial = np.array([[True, False], [True, True]], dtype=bool)
    spec = ContractSpec(
        name="oos_parity",
        device=DeviceCapabilities(passive=True, reciprocal=True, num_ports=2),
        specs=[
            SpecRuleConfig(
                id="s12_iso",
                metric="s_db",
                port_out=1,
                port_in=2,
                band=(1.0e9, 2.0e9),
                op="<=",
                limit=-20.0,
            )
        ],
    )
    rep_diag = diagnose_network(net, origin="em_simulation", measured_mask=mask_partial)
    rep_run = ContractRunner().run_in_memory(spec, nominal=net, measured_mask=mask_partial)
    rep_missing = ContractRunner().run_in_memory(spec, nominal=None, bounds_only=False)

    assert rep_diag.overall_status == CheckStatus.OUT_OF_SCOPE
    assert rep_run.overall_status == CheckStatus.OUT_OF_SCOPE
    assert rep_missing.overall_status == CheckStatus.OUT_OF_SCOPE
    assert rep_diag.exit_code == rep_run.exit_code == rep_missing.exit_code == 1


def test_s9_gitattributes_enforces_lf() -> None:
    ga = REPO_ROOT / ".gitattributes"
    assert ga.is_file(), ".gitattributes missing"
    txt = ga.read_text(encoding="utf-8")
    assert "* text=auto eol=lf" in txt
    assert "*.svg text eol=lf" in txt
