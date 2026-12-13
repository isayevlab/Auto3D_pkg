"""Main Typer application for the Auto3D 4.0 CLI."""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Any

import typer
from rich.markup import escape as escape_markup
from typer.core import TyperCommand

import Auto3D
from Auto3D.cli.commands.config import (
    config_init_command,
    config_show_command,
    config_validate_command,
)
from Auto3D.cli.commands.models import (
    models_info_command,
    models_list_command,
    models_test_command,
)
from Auto3D.cli.commands.properties import (
    energy_command,
    optimize_command,
    tautomers_command,
    thermo_command,
)
from Auto3D.cli.commands.run import run_command
from Auto3D.cli.commands.validate import validate_command
from Auto3D.cli.output import console, reserve_stdout

if TYPE_CHECKING:
    import click


class _ReservedStdoutCommand(TyperCommand):
    """Run every command body with stdout reserved for Auto3D output.

    Wrapping ``Command.invoke`` keeps Click's eager ``--help`` and usage output on
    normal stdout while redirecting third-party import banners (such as
    ``aimnet``/``warp``) to stderr before command code executes.
    """

    def invoke(self, ctx: click.Context) -> Any:
        with reserve_stdout():
            return super().invoke(ctx)


class _Auto3DTyper(typer.Typer):
    """Typer application whose commands default to :class:`_ReservedStdoutCommand`."""

    def command(self, *args: Any, **kwargs: Any) -> Any:
        kwargs.setdefault("cls", _ReservedStdoutCommand)
        return super().command(*args, **kwargs)


app = _Auto3DTyper(
    name="auto3d",
    help="Generate low-energy 3D molecular conformers from SMILES/SDF files.",
    no_args_is_help=True,
    rich_markup_mode="rich",
)
models_app = _Auto3DTyper(
    name="models",
    help="Inspect and test neural network potentials.",
    no_args_is_help=True,
)
config_app = _Auto3DTyper(
    name="config",
    help="Create, display, and validate YAML configuration files.",
    no_args_is_help=True,
)


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"Auto3D {escape_markup(str(Auto3D.__version__))}")
        raise typer.Exit()


@app.callback()
def _main_callback(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            "-V",
            callback=_version_callback,
            is_eager=True,
            help="Show Auto3D version and exit.",
        ),
    ] = False,
) -> None:
    """Auto3D: Generate low-energy 3D molecular conformers."""


# Top-level commands
app.command("run")(run_command)
app.command("energy")(energy_command)
app.command("optimize")(optimize_command)
app.command("thermo")(thermo_command)
app.command("tautomers")(tautomers_command)
app.command("validate")(validate_command)

# Subcommand groups
models_app.command("list")(models_list_command)
models_app.command("info")(models_info_command)
models_app.command("test")(models_test_command)
app.add_typer(models_app, name="models")

config_app.command("init")(config_init_command)
config_app.command("show")(config_show_command)
config_app.command("validate")(config_validate_command)
app.add_typer(config_app, name="config")


def main() -> None:
    """Entry point for the ``auto3d`` console script."""
    app()


if __name__ == "__main__":
    main()
