"""VerificationService coordinating ContractRunner, ResultCache, and report diffs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from rfauto_contract.core.models import ContractReport
from rfauto_contract.engine.cache import ResultCache, hash_file_sha256
from rfauto_contract.engine.runner import ContractRunner
from rfauto_contract.reporters.markdown_pr import diff_reports


class VerificationService:
    """High-level application service for cached contract verification & PR diffs."""

    def __init__(self, cache_dir: str | Path | None = Path(".rfauto_contract_cache")) -> None:
        self.runner = ContractRunner()
        self.cache = ResultCache(cache_dir) if cache_dir is not None else None

    def verify_file(
        self,
        contract_path: str | Path,
        *,
        bounds_only: bool = False,
        use_cache: bool = False,
    ) -> ContractReport:
        target = Path(contract_path).resolve()
        cache_key: str | None = None
        if use_cache and self.cache is not None and target.exists():
            f_sha = hash_file_sha256(target)
            cache_key = self.cache.make_key(f_sha, {"op": "verify", "bounds_only": bounds_only})
            hit = self.cache.get(cache_key)
            if hit is not None:
                return ContractReport.model_validate(hit)
        report = self.runner.run_file(target, bounds_only=bounds_only)
        if use_cache and self.cache is not None and cache_key is not None:
            self.cache.put(cache_key, report.model_dump(mode="json"))
        return report

    def compare_reports(
        self, base: ContractReport | dict[str, Any], head: ContractReport | dict[str, Any]
    ) -> dict[str, Any]:
        return diff_reports(base, head)
