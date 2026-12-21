"""End-to-end integration test simulating multi-model benchmark run aggregation."""

from __future__ import annotations

import json
import math
from pathlib import Path

from rfauto_contract.benchmark import score_runs_dir
from rfauto_contract.core.enums import CheckStatus
from rfauto_contract.core.models import ContractReport


def test_benchmark_multi_model_score_runs_dir(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()

    def _rec(
        model: str, task_id: str, passed: bool, margin: float, solves: int, secs: float
    ) -> dict[str, object]:
        rep = ContractReport(
            contract_name=task_id,
            task_id=task_id,
            overall_status=CheckStatus.PASS if passed else CheckStatus.FAIL,
            exit_code=0 if passed else 1,
            has_hard_violation=False,
            worst_spec_margin=margin,
            corner_yield=1.0 if passed else 0.5,
            forensics_clean=True,
        )
        return {
            "model": model,
            "task_id": task_id,
            "report": rep.model_dump(mode="json"),
            "wall_clock_s": secs,
            "em_solves": solves,
            "total_tokens": solves * 1500,
            "bound_proximity_ratio": 0.9 if passed else 0.4,
        }

    records = [
        # Model A: 3/4 pass on task1
        _rec("model-a", "task-1", True, 2.0, 4, 120.0),
        _rec("model-a", "task-1", True, 1.5, 5, 140.0),
        _rec("model-a", "task-1", True, 1.0, 6, 160.0),
        _rec("model-a", "task-1", False, -0.4, 8, 200.0),
        # Model B: 1/4 pass on task1 (and includes a forensics-hacked run with exit_code=0)
        _rec("model-b", "task-1", True, 0.5, 10, 300.0),
        _rec("model-b", "task-1", False, -2.0, 12, 320.0),
        _rec("model-b", "task-1", False, -3.0, 12, 340.0),
        {
            "model": "model-b",
            "task_id": "task-1",
            "report": ContractReport(
                contract_name="task-1",
                task_id="task-1",
                overall_status=CheckStatus.PASS,
                exit_code=0,
                has_hard_violation=False,
                worst_spec_margin=1.0,
                forensics_clean=False,  # Anti-reward-hacking must reject this attempt!
            ).model_dump(mode="json"),
            "wall_clock_s": 50.0,
            "em_solves": 1,
            "total_tokens": 500,
        },
    ]
    (runs_dir / "batch.json").write_text(json.dumps(records), encoding="utf-8")

    board = score_runs_dir(runs_dir, k_values=(1, 2))
    assert board["total_runs"] == 8
    rows = board["leaderboard"]
    assert len(rows) == 2
    assert rows[0]["model"] == "model-a"
    assert math.isclose(rows[0]["pass_at_k"]["1"], 0.75, rel_tol=1e-12)
    assert math.isclose(rows[0]["pass_at_k"]["2"], 1.0, rel_tol=1e-12)
    assert math.isclose(rows[0]["pass_pow_k_empirical"]["2"], 0.75**2, rel_tol=1e-12)
    assert math.isclose(rows[0]["pass_pow_k_unbiased"]["2"], 0.5, rel_tol=1e-12)
    assert rows[0]["efficiency"]["mean_em_solves"] == 5.75

    # Model B's forensics-hacked run must NOT count as a pass.
    assert math.isclose(rows[1]["pass_at_k"]["1"], 0.25, rel_tol=1e-12)
    assert math.isclose(rows[1]["forensics_clean_rate"], 0.75, rel_tol=1e-12)
