"""Unit tests for Pass@k, Pass^k, RLVR reward decomposition, and SuiteValidator."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from rfauto_contract.benchmark import (
    compute_rlvr_reward,
    pass_at_k,
    pass_pow_k,
    validate_suite,
)
from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractReport


def test_pass_at_k_and_pass_pow_k_exact_math() -> None:
    assert pass_at_k(10, 0, 1) == 0.0
    assert pass_at_k(10, 10, 5) == 1.0
    assert math.isclose(pass_at_k(5, 2, 1), 0.4, rel_tol=1e-12)
    # 1 - C(3, 2)/C(5, 2) = 1 - 3/10 = 0.7
    assert math.isclose(pass_at_k(5, 2, 2), 0.7, rel_tol=1e-12)
    assert pass_at_k(3, 1, 5) == 1.0

    # Pass^k empirical vs unbiased combinatorial
    assert math.isclose(pass_pow_k(4, 2, 2, unbiased=False), 0.25, rel_tol=1e-12)
    # C(2, 2) / C(4, 2) = 1 / 6
    assert math.isclose(pass_pow_k(4, 2, 2, unbiased=True), 1.0 / 6.0, rel_tol=1e-12)
    assert pass_pow_k(4, 1, 2, unbiased=True) == 0.0

    with pytest.raises(ValueError):
        pass_at_k(0, 0, 1)
    with pytest.raises(ValueError):
        pass_pow_k(5, 6, 1)


def test_rlvr_reward_decomposition() -> None:
    good = ContractReport(
        contract_name="demo",
        task_id="t1",
        overall_status=CheckStatus.PASS,
        exit_code=0,
        has_hard_violation=False,
        worst_spec_margin=2.5,
        corner_yield=1.0,
        forensics_clean=True,
        results=[
            CheckResult(
                rule_id="bounds.bode_fano_canonical",
                category="bound",
                tier=VerdictTier.CONDITIONAL_BOUND,
                status=CheckStatus.PASS,
            ),
            CheckResult(
                rule_id="checks.forensics.passivity",
                category="forensics",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.PASS,
            ),
            CheckResult(
                rule_id="pb_il",
                category="spec",
                tier=VerdictTier.SPEC_ASSERTION,
                status=CheckStatus.PASS,
                margin=2.5,
            ),
            CheckResult(
                rule_id="checks.arbitration",
                category="arbitration",
                tier=VerdictTier.SPEC_ASSERTION,
                status=CheckStatus.PASS,
                margin=0.6,
            ),
        ],
    )
    r_good = compute_rlvr_reward(good)
    assert r_good.bounds_valid == 1.0
    assert r_good.forensics_score == 1.0
    assert r_good.spec_progress_score > 0.5
    assert r_good.robustness_score == 1.0
    assert r_good.arbitration_score == 1.0

    bad = ContractReport(
        contract_name="demo",
        task_id="t1",
        overall_status=CheckStatus.FAIL,
        exit_code=2,
        has_hard_violation=True,
        worst_spec_margin=-4.0,
        corner_yield=0.25,
        forensics_clean=False,
        results=[
            CheckResult(
                rule_id="bounds.lossless_reciprocal_3port",
                category="bound",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.FAIL,
            ),
            CheckResult(
                rule_id="checks.forensics.passivity",
                category="forensics",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.FAIL,
            ),
            CheckResult(
                rule_id="pb_il",
                category="spec",
                tier=VerdictTier.SPEC_ASSERTION,
                status=CheckStatus.FAIL,
                margin=-4.0,
            ),
        ],
    )
    r_bad = compute_rlvr_reward(bad)
    assert r_bad.bounds_valid == 0.0
    assert r_bad.forensics_score == 0.0
    assert r_bad.spec_progress_score < -0.5
    assert r_bad.robustness_score == 0.25


def test_suite_validator_catches_impossible_task_card(tmp_path: Path) -> None:
    good_card = tmp_path / "l2_good.yaml"
    good_card.write_text(
        """
schema_version: "0.1"
name: "Valid L2 Filter"
benchmark:
  task_id: "rf-l2-001"
  tier: "L2"
device:
  passive: true
  reciprocal: true
  num_ports: 2
  topology_class: filter
""",
        encoding="utf-8",
    )
    bad_card = tmp_path / "l1_impossible.yaml"
    bad_card.write_text(
        """
schema_version: "0.1"
name: "Impossible 3-port"
benchmark:
  task_id: "rf-l1-bad"
  tier: "L1"
  mutation_seed: 123
device:
  passive: true
  reciprocal: true
  num_ports: 3
bounds:
  lossless_reciprocal_3port:
    lossless_ideal: true
    all_ports_matched: true
""",
        encoding="utf-8",
    )
    l3_warn = tmp_path / "l3_incomplete.yaml"
    l3_warn.write_text(
        """
schema_version: "0.1"
name: "L3 missing paper_id"
benchmark:
  task_id: "rf-l3-001"
  tier: "L3"
device:
  passive: true
  reciprocal: true
  num_ports: 2
""",
        encoding="utf-8",
    )

    rep = validate_suite(tmp_path, strict=False)
    assert rep.total == 3
    assert rep.passed == 1
    assert rep.failed == 1
    assert rep.warnings == 1
    assert rep.ok is False

    by_id = {it.task_id: it for it in rep.items}
    assert by_id["rf-l2-001"].status == CheckStatus.PASS
    assert by_id["rf-l1-bad"].status == CheckStatus.FAIL
    assert by_id["rf-l1-bad"].exit_code == 2
    assert by_id["rf-l3-001"].status == CheckStatus.WARN
