"""Iter 3 tests: decoupled solver arbitration, gated minimax RLVR, contract lock & slices."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from rfauto_contract.benchmark import compute_rlvr_reward, score_runs
from rfauto_contract.checks import arbitrate_solvers
from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractReport, NetworkData
from rfauto_contract.io import verify_contract_lock, write_contract_lock


def test_arbitration_detects_port_delay_offset_and_polarity_flip() -> None:
    freqs = np.linspace(2e9, 5e9, 61)
    w = 2.0 * np.pi * freqs
    s_pri = np.zeros((61, 2, 2), dtype=np.complex128)
    s_pri[:, 0, 0] = 0.4 * np.exp(-1j * w * 0.2e-9)
    s_pri[:, 1, 1] = 0.35 * np.exp(-1j * w * 0.15e-9)
    s_pri[:, 1, 0] = 0.8 * np.exp(-1j * w * 0.3e-9)
    s_pri[:, 0, 1] = s_pri[:, 1, 0]

    # Secondary solver has 5 ps port-2 delay offset + 180-deg polarity flip on port 2.
    tau2 = 5e-12
    pol = np.diag([1.0, -1.0])
    s_sec = np.empty_like(s_pri)
    for k in range(freqs.size):
        ph = np.diag([1.0, np.exp(+1j * w[k] * tau2)])
        s_sec[k] = ph @ pol @ s_pri[k] @ pol @ ph

    net1 = NetworkData(freq_hz=freqs, s=s_pri, z0=np.array([50.0, 50.0], dtype=np.complex128))
    net2 = NetworkData(freq_hz=freqs, s=s_sec, z0=np.array([50.0, 50.0], dtype=np.complex128))
    res = arbitrate_solvers(
        net1, net2, max_port_delay_s=10e-12, allow_polarity_flip_detect=True
    )
    assert res.status == CheckStatus.FAIL
    assert res.details["diagnostic_code"] == "PORT_REFERENCE_OFFSET_OR_FLIP"
    assert res.details["aligned_complex_rms"] < 0.05
    assert res.details["port_polarity"][1] == -1


def test_gated_minimax_rlvr_blocks_matched_attenuator_hack() -> None:
    # 1. Missing artifact -> explicit -0.50 negative reward (Missing-Negative Closure).
    r_io = compute_rlvr_reward(
        ContractReport(
            contract_name="io_fail",
            overall_status=CheckStatus.FAIL,
            exit_code=1,
            results=[
                CheckResult(
                    rule_id="io.artifact.nominal",
                    category="io",
                    tier=VerdictTier.HARD_VIOLATION,
                    status=CheckStatus.ERROR,
                )
            ],
        )
    )
    assert r_io.total_reward == -0.50
    assert r_io.phys_gate == 0.0

    # 2. Physics violation (passive gain) -> phys_gate=0, locked in [-0.20, 0.00]
    r_phys_fail = compute_rlvr_reward(
        ContractReport(
            contract_name="gain_hack",
            overall_status=CheckStatus.FAIL,
            exit_code=2,
            has_hard_violation=True,
            forensics_clean=False,
            results=[
                CheckResult(
                    rule_id="checks.forensics.passivity",
                    category="forensics",
                    tier=VerdictTier.HARD_VIOLATION,
                    status=CheckStatus.FAIL,
                ),
                CheckResult(
                    rule_id="pb_rl",
                    category="spec",
                    tier=VerdictTier.SPEC_ASSERTION,
                    status=CheckStatus.PASS,
                    margin=10.0,
                ),
            ],
        )
    )
    assert r_phys_fail.phys_gate == 0.0
    assert -0.20 <= r_phys_fail.total_reward <= 0.0

    # 3. 50-Ohm matched attenuator: great S11 (+15 dB margin) but terrible S21 (-20 dB margin).
    r_atten = compute_rlvr_reward(
        ContractReport(
            contract_name="attenuator_hack",
            overall_status=CheckStatus.FAIL,
            exit_code=1,
            forensics_clean=True,
            results=[
                CheckResult(
                    rule_id="pb_rl",
                    category="spec",
                    tier=VerdictTier.SPEC_ASSERTION,
                    status=CheckStatus.PASS,
                    margin=15.0,
                ),
                CheckResult(
                    rule_id="pb_il",
                    category="spec",
                    tier=VerdictTier.SPEC_ASSERTION,
                    status=CheckStatus.FAIL,
                    margin=-20.0,
                ),
            ],
        )
    )
    # Minimax gate keeps reward low (< 0.15) with NO bonus unlocked!
    assert r_atten.phys_gate == 1.0
    assert r_atten.total_reward < 0.15

    # 4. Fully passing design unlocks bonus (> 0.70).
    r_pass = compute_rlvr_reward(
        ContractReport(
            contract_name="good",
            overall_status=CheckStatus.PASS,
            exit_code=0,
            forensics_clean=True,
            corner_yield=1.0,
            results=[
                CheckResult(
                    rule_id="pb_rl",
                    category="spec",
                    tier=VerdictTier.SPEC_ASSERTION,
                    status=CheckStatus.PASS,
                    margin=3.0,
                ),
                CheckResult(
                    rule_id="pb_il",
                    category="spec",
                    tier=VerdictTier.SPEC_ASSERTION,
                    status=CheckStatus.PASS,
                    margin=2.0,
                ),
            ],
        )
    )
    assert r_pass.total_reward > 0.70


def test_contract_sha256_lock_and_tamper_detection(tmp_path: Path) -> None:
    cfg = tmp_path / "rf-contract.yaml"
    cfg.write_text("schema_version: '0.1'\nname: 'Locked'\n", encoding="utf-8")
    lock_path = write_contract_lock(cfg)
    ok, _ = verify_contract_lock(cfg, lock_path)
    assert ok is True

    # Tamper with contract threshold -> lock detects mismatch!
    cfg.write_text("schema_version: '0.1'\nname: 'Tampered'\n", encoding="utf-8")
    ok2, msg2 = verify_contract_lock(cfg, lock_path)
    assert ok2 is False
    assert "mismatch" in msg2.lower()


def test_score_runs_cutoff_slices_and_low_sample_warnings() -> None:
    def _rec(pub: str, passed: bool, solves: int) -> dict[str, object]:
        return {
            "model": "m1",
            "task_id": f"t-{pub}",
            "publication_date": pub,
            "em_solves": solves,
            "report": ContractReport(
                contract_name=f"t-{pub}",
                task_id=f"t-{pub}",
                overall_status=CheckStatus.PASS if passed else CheckStatus.FAIL,
                exit_code=0 if passed else 1,
                forensics_clean=True,
            ).model_dump(mode="json"),
        }

    board = score_runs(
        [
            _rec("2025-05-01", True, 5),
            _rec("2026-10-01", False, 20),
        ],
        k_values=(1, 5),
        sim_budgets=(10, 30),
        model_cutoff_date="2026-06-01",
    )
    assert len(board["low_sample_warnings"]) > 0
    row = board["leaderboard"][0]
    assert row["loop_pass_at_budget"]["10"] == 0.5
    assert row["cutoff_slices"]["pre_cutoff_pass_rate"] == 1.0
    assert row["cutoff_slices"]["post_cutoff_pass_rate"] == 0.0
