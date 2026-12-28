"""Modular Typer CLI command submodules for rfauto-contract."""

from __future__ import annotations

import typer

from rfauto_contract.integrations.cli_commands import (
    analysis_cmds,
    bench_cmds,
    contract_cmds,
    inspect_cmds,
)


def register_all(app: typer.Typer) -> None:
    """Register all built-in CLI commands across domain submodules."""
    contract_cmds.register(app)
    bench_cmds.register(app)
    inspect_cmds.register(app)
    analysis_cmds.register(app)
