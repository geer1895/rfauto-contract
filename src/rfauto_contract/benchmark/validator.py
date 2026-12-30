"""Pre-release benchmark suite validator: schema, L1/L2/L3 metadata, and RF-Bounds feasibility."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rfauto_contract.core.enums import BenchmarkTier, CheckStatus
from rfauto_contract.engine.runner import ContractRunner
from rfauto_contract.io.contract_loader import ContractLoadError, load_contract


@dataclass(frozen=True, slots=True)
class SuiteItemResult:
    """Validation outcome for a single contract / benchmark task card YAML."""

    path: Path
    task_id: str | None
    tier: str | None
    status: CheckStatus
    issues: list[str] = field(default_factory=list)
    exit_code: int = 0


@dataclass(frozen=True, slots=True)
class SuiteValidationReport:
    """Aggregated validation report across a suite directory."""

    root: Path
    strict: bool
    items: list[SuiteItemResult] = field(default_factory=list)

    @property
    def total(self) -> int:
        return len(self.items)

    @property
    def passed(self) -> int:
        return sum(1 for item in self.items if item.status == CheckStatus.PASS)

    @property
    def failed(self) -> int:
        return sum(1 for item in self.items if item.status == CheckStatus.FAIL)

    @property
    def warnings(self) -> int:
        return sum(1 for item in self.items if item.status == CheckStatus.WARN)

    @property
    def ok(self) -> bool:
        if self.failed > 0:
            return False
        return not (self.strict and self.warnings > 0)

    def to_dict(self) -> dict[str, Any]:
        if self.ok:
            ec = 0
        elif any(it.exit_code == 2 for it in self.items):
            ec = 2
        elif any(it.exit_code == 3 for it in self.items):
            ec = 3
        else:
            ec = 1
        return {
            "root": str(self.root),
            "strict": self.strict,
            "total": self.total,
            "passed": self.passed,
            "warnings": self.warnings,
            "failed": self.failed,
            "ok": self.ok,
            "exit_code": ec,
            "items": [
                {
                    "path": str(it.path),
                    "task_id": it.task_id,
                    "tier": it.tier,
                    "status": it.status.value,
                    "exit_code": it.exit_code,
                    "issues": it.issues,
                }
                for it in self.items
            ],
        }


class SuiteValidator:
    """Batch-validates YAML task cards to block physically impossible or malformed problems."""

    def __init__(self, runner: ContractRunner | None = None) -> None:
        self.runner = runner or ContractRunner()

    def validate_suite(
        self, root: str | Path, *, strict: bool = False
    ) -> SuiteValidationReport:
        suite_root = Path(root).resolve()
        if not suite_root.exists():
            raise FileNotFoundError(f"Suite path not found: {suite_root}")

        if suite_root.is_file():
            yaml_files = [suite_root]
        else:
            found = set(suite_root.rglob("rf-contract.yaml")) | set(suite_root.rglob("*.yaml"))
            yaml_files = sorted(
                p.resolve() for p in found if not p.name.lower().startswith("link_budget")
            )

        items: list[SuiteItemResult] = []
        for path in yaml_files:
            issues: list[str] = []
            try:
                loaded = load_contract(path)
            except ContractLoadError as exc:
                items.append(
                    SuiteItemResult(
                        path=path,
                        task_id=None,
                        tier=None,
                        status=CheckStatus.FAIL,
                        issues=[str(exc)],
                        exit_code=3,
                    )
                )
                continue

            spec = loaded.spec
            bm = spec.benchmark
            task_id = bm.task_id if bm is not None else None
            tier_str = bm.tier.value if bm is not None else None

            # Benchmark-tier anti-contamination metadata checks.
            warn_issues: list[str] = []
            if bm is not None:
                if bm.tier == BenchmarkTier.L1 and bm.mutation_seed is None:
                    warn_issues.append("L1 task card missing mutation_seed.")
                if bm.tier == BenchmarkTier.L3 and not bm.paper_id:
                    warn_issues.append("L3 task card missing paper_id.")
                if bm.tier == BenchmarkTier.L3 and not bm.published_date:
                    warn_issues.append("L3 task card missing published_date.")
            else:
                warn_issues.append("Missing optional 'benchmark' metadata section.")

            report = self.runner.run_loaded(loaded, bounds_only=True)
            fail_issues = [
                f"{r.rule_id} [{r.tier.value}]: {r.message}"
                for r in report.results
                if r.status in (CheckStatus.FAIL, CheckStatus.ERROR)
            ]
            tier3_warns = [
                f"{r.rule_id} [WARN]: {r.message}"
                for r in report.results
                if r.status == CheckStatus.WARN
            ]

            if fail_issues:
                status = CheckStatus.FAIL
                issues = fail_issues + warn_issues + tier3_warns
                exit_code = report.exit_code or 1
            elif warn_issues or tier3_warns:
                status = CheckStatus.WARN
                issues = warn_issues + tier3_warns
                exit_code = 0
            else:
                status = CheckStatus.PASS
                exit_code = 0

            items.append(
                SuiteItemResult(
                    path=path,
                    task_id=task_id,
                    tier=tier_str,
                    status=status,
                    issues=issues,
                    exit_code=exit_code,
                )
            )

        return SuiteValidationReport(root=suite_root, strict=strict, items=items)


def validate_suite(root: str | Path, *, strict: bool = False) -> SuiteValidationReport:
    """Convenience wrapper around SuiteValidator().validate_suite()."""
    return SuiteValidator().validate_suite(root, strict=strict)
