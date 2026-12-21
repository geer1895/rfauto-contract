"""Suite physical pre-flight validator and Pass@k / Pass^k / RLVR scoring."""

from rfauto_contract.benchmark.mutator import mutate_l1_tasks
from rfauto_contract.benchmark.scoring import (
    compute_rlvr_reward,
    pass_at_k,
    pass_pow_k,
    score_runs,
    score_runs_dir,
)
from rfauto_contract.benchmark.validator import (
    SuiteItemResult,
    SuiteValidationReport,
    SuiteValidator,
    validate_suite,
)

__all__ = [
    "SuiteItemResult",
    "SuiteValidationReport",
    "SuiteValidator",
    "compute_rlvr_reward",
    "mutate_l1_tasks",
    "pass_at_k",
    "pass_pow_k",
    "score_runs",
    "score_runs_dir",
    "validate_suite",
]
