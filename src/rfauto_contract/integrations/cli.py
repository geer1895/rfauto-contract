"""Typer CLI facade dispatching to modular ``cli_commands`` domain submodules."""

from __future__ import annotations

from typing import Annotated

import typer

from rfauto_contract.integrations.cli_commands import register_all
from rfauto_contract.integrations.cli_commands._common import (
    _configure_console_encoding as _configure_console_encoding,
)
from rfauto_contract.integrations.cli_commands._common import _version_callback

app = typer.Typer(
    name="rfauto-contract",
    help="Standalone RF physical contract verifier & bounds oracle for the rfauto family.",
    no_args_is_help=True,
)


@app.callback()
def _main_callback(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            "-V",
            callback=_version_callback,
            is_eager=True,
            help="Show rfauto-contract version and exit.",
        ),
    ] = False,
) -> None:
    """Global CLI options (also ensures UTF-8-safe console output on Windows)."""
    del version
    _configure_console_encoding()


register_all(app)


if __name__ == "__main__":
    app()
