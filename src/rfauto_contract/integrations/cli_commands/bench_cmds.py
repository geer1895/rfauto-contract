"""Self-test and benchmark suite validation/scoring/mutation CLI commands."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from rfauto_contract.benchmark.mutator import mutate_l1_tasks
from rfauto_contract.benchmark.scoring import score_runs_dir
from rfauto_contract.benchmark.validator import validate_suite as run_validate_suite
from rfauto_contract.integrations.cli_commands._common import _fail_cli


def self_test() -> None:
    """Run built-in positive/negative control checks proving the judge is calibrated."""
    from rfauto_contract.services.self_test import run_referee_self_test

    res = run_referee_self_test()
    ok = bool(res["passed"])
    cnt = int(res["passed_count"])
    tot = int(res["total_count"])
    typer.echo(f"rf-contract self-test: {'PASS' if ok else 'FAIL'} ({cnt}/{tot} controls)")
    if not ok:
        raise typer.Exit(code=2)


def validate_suite_cmd(
    suite_path: Annotated[
        Path, typer.Argument(help="Directory of task card YAMLs or single YAML.")
    ],
    strict: Annotated[
        bool, typer.Option("--strict", help="Treat metadata/Tier-3 warnings as fail.")
    ] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Batch-validate benchmark task card YAMLs and block physically impossible problems."""
    try:
        rep = run_validate_suite(suite_path, strict=strict)
    except FileNotFoundError as exc:
        _fail_cli(str(exc), code=3, error_code="FILE_NOT_FOUND", as_json=as_json, exc=exc)

    if as_json:
        typer.echo(json.dumps(rep.to_dict(), indent=2, allow_nan=False))
    else:
        typer.echo(
            f"Suite validation: {rep.passed}/{rep.total} PASS, "
            f"{rep.warnings} WARN, {rep.failed} FAIL (strict={rep.strict})"
        )
        for item in rep.items:
            tag = item.status.value
            tid = item.task_id or item.path.name
            typer.echo(f"  [{tag}] {tid} ({item.path})")
            for issue in item.issues:
                typer.echo(f"      - {issue}")

    if not rep.ok:
        if any(i.exit_code == 2 for i in rep.items):
            raise typer.Exit(code=2)
        if any(i.exit_code == 3 for i in rep.items):
            _fail_cli("", code=3, error_code="SUITE_VALIDATION_ERROR", as_json=as_json, emit=False)
        raise typer.Exit(code=1)


def score_runs_cmd(
    runs_dir: Annotated[
        Path, typer.Argument(help="Directory containing benchmark run JSON files.")
    ],
    k: Annotated[
        str, typer.Option("--k", help="Comma-separated k values for Pass@k / Pass^k.")
    ] = "1,5",
    cutoff: Annotated[
        str | None, typer.Option("--cutoff", help="Optional model cutoff YYYY-MM-DD.")
    ] = None,
    out: Annotated[
        Path | None, typer.Option("--out", help="Write leaderboard JSON to this path.")
    ] = None,
) -> None:
    """Aggregate multi-attempt benchmark run JSONs into Pass@k / Pass^k leaderboard."""
    try:
        k_values = [int(x.strip()) for x in k.split(",") if x.strip()]
        if not k_values or any(v <= 0 for v in k_values):
            raise ValueError("k values must be positive integers.")
        board = score_runs_dir(runs_dir, k_values=k_values, model_cutoff_date=cutoff)
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        _fail_cli(
            f"Scoring error: {exc}",
            code=3,
            error_code="SCORING_INPUT_ERROR",
            as_json=(out is None),
            exc=exc,
        )

    board["exit_code"] = 0
    payload = json.dumps(board, indent=2, allow_nan=False)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(payload, encoding="utf-8")
        typer.echo(f"Wrote leaderboard to {out}", err=True)
    else:
        typer.echo(payload)


def mutate_task_cmd(
    prototype: Annotated[
        str,
        typer.Argument(help="bandpass_filter | matching_rc | small_antenna | lna_stage"),
    ],
    count: Annotated[int, typer.Option("--count", help="Number of task cards to generate.")] = 5,
    seed: Annotated[int, typer.Option("--seed", help="Deterministic RNG seed.")] = 42,
    out_dir: Annotated[
        Path, typer.Option("--out-dir", help="Directory to write generated YAML task cards.")
    ] = Path("rf_reports/mutated_tasks"),
) -> None:
    """Generate anti-contamination L1 RF task cards pre-screened by RF-Bounds."""
    try:
        items = mutate_l1_tasks(prototype, count=count, seed=seed, out_dir=out_dir)
    except ValueError as exc:
        _fail_cli(str(exc), code=3, error_code="MUTATE_INPUT_ERROR", as_json=False, exc=exc)
    typer.echo(f"Generated {len(items)} feasible L1 task cards in {out_dir}")


def register(app: typer.Typer) -> None:
    """Register this submodule's commands onto the Typer app."""
    app.command("self-test")(self_test)
    app.command("validate-suite")(validate_suite_cmd)
    app.command("score-runs")(score_runs_cmd)
    app.command("mutate-task")(mutate_task_cmd)
