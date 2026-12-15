"""Main Typer application for the Auto3D 4.0 CLI."""

from __future__ import annotations

import errno
import sys
from collections.abc import Sequence
from typing import Annotated, Any

import click
import typer
from rich.markup import escape as escape_markup
from typer.core import TyperCommand, TyperGroup

import Auto3D
from Auto3D.cli.commands.config import (
    config_init_command,
    config_schema_command,
    config_show_command,
    config_validate_command,
)
from Auto3D.cli.commands.doctor import doctor_command
from Auto3D.cli.commands.inspect import inspect_command
from Auto3D.cli.commands.plugins import PluginKind, plugins_list_command
from Auto3D.cli.commands.potentials import (
    potentials_fetch_command,
    potentials_info_command,
    potentials_list_command,
    potentials_test_command,
)
from Auto3D.cli.commands.properties import (
    energy_command,
    optimize_command,
    thermo_command,
)
from Auto3D.cli.commands.run import run_command
from Auto3D.cli.commands.tautomers import (
    tautomers_enumerate_command,
    tautomers_generate_command,
    tautomers_select_command,
)
from Auto3D.cli.commands.tui import tui_command
from Auto3D.cli.commands.validate import validate_command
from Auto3D.cli.options import JsonOption, QuietOption, VerboseOption
from Auto3D.cli.output import console, emit_json, reserve_stdout


def _has_json_flag(argv: Sequence[str]) -> bool:
    for arg in argv:
        if arg == "--":
            return False
        if arg == "--json":
            return True
    return False


def _collect_click_types(attr: str) -> tuple[type[BaseException], ...]:
    """Return Click exception classes from ``click`` and any Click vendored by Typer."""
    import importlib

    types: list[type[BaseException]] = []
    candidate_mods: list[Any] = [click]
    for base in TyperGroup.__mro__:
        mod_name = getattr(base, "__module__", "")
        if not mod_name or mod_name == "builtins":
            continue
        pkg_name = mod_name.rsplit(".", 1)[0]
        for name in (mod_name, pkg_name, f"{pkg_name}.exceptions"):
            mod = sys.modules.get(name)
            if mod is not None and mod not in candidate_mods:
                candidate_mods.append(mod)
    for mod_name in ("typer._click", "typer._click.exceptions"):
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        if mod not in candidate_mods:
            candidate_mods.append(mod)
    for mod in candidate_mods:
        cls = getattr(mod, attr, None)
        if isinstance(cls, type) and issubclass(cls, BaseException) and cls not in types:
            types.append(cls)
    return tuple(types)


_CLICK_EXCEPTION_TYPES: tuple[type[BaseException], ...] = _collect_click_types("ClickException")
_CLICK_ABORT_TYPES: tuple[type[BaseException], ...] = _collect_click_types("Abort")


def _infer_click_command(exc: BaseException | None) -> str | None:
    ctx = getattr(exc, "ctx", None) if exc is not None else None
    if ctx is None:
        return None
    parts = str(getattr(ctx, "command_path", "")).strip().split()
    if len(parts) > 1:
        return " ".join(parts[1:])
    return None


class _Auto3DTyperGroup(TyperGroup):
    """TyperGroup emitting RFC-8259 JSON error envelopes on Click parse errors under ``--json``."""

    def main(
        self,
        args: Sequence[str] | None = None,
        prog_name: str | None = None,
        complete_var: str | None = None,
        standalone_mode: bool = True,
        windows_expand_args: bool = True,
        **extra: Any,
    ) -> Any:
        raw_args = list(sys.argv[1:]) if args is None else list(args)
        if not standalone_mode or not _has_json_flag(raw_args):
            return super().main(
                args=args,
                prog_name=prog_name,
                complete_var=complete_var,
                standalone_mode=standalone_mode,
                windows_expand_args=windows_expand_args,
                **extra,
            )

        try:
            rv = super().main(
                args=args,
                prog_name=prog_name,
                complete_var=complete_var,
                standalone_mode=False,
                windows_expand_args=windows_expand_args,
                **extra,
            )
        except _CLICK_EXCEPTION_TYPES as exc:
            cmd_name = _infer_click_command(exc)
            hint = (
                f"Run 'auto3d {cmd_name} --help' to check valid options."
                if cmd_name
                else "Run 'auto3d --help' to check valid options."
            )
            exit_code = int(getattr(exc, "exit_code", 2))
            format_message = getattr(exc, "format_message", None)
            err_msg = str(format_message()) if callable(format_message) else str(exc)
            emit_json(
                {
                    "command": cmd_name,
                    "success": False,
                    "exit_code": exit_code,
                    "error_type": type(exc).__name__,
                    "error": err_msg,
                    "hint": hint,
                }
            )
            sys.exit(exit_code)
        except _CLICK_ABORT_TYPES:
            emit_json(
                {
                    "command": None,
                    "success": False,
                    "exit_code": 1,
                    "error_type": "Abort",
                    "error": "Aborted.",
                    "hint": None,
                }
            )
            sys.exit(1)
        except OSError as exc:
            if exc.errno == errno.EPIPE:
                sys.exit(1)
            raise

        if isinstance(rv, int) and rv != 0:
            sys.exit(rv)
        return rv


class _ReservedStdoutCommand(TyperCommand):
    """Run every command body with stdout reserved for Auto3D output.

    Wrapping Command.invoke keeps Click's eager --help and usage output on
    normal stdout while redirecting third-party import banners (such as
    aimnet/warp) to stderr before command code executes.
    """

    def invoke(self, ctx: click.Context) -> Any:
        with reserve_stdout():
            return super().invoke(ctx)


class _Auto3DTyper(typer.Typer):
    """Typer application using _Auto3DTyperGroup and _ReservedStdoutCommand by default."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault("cls", _Auto3DTyperGroup)
        super().__init__(*args, **kwargs)

    def command(self, *args: Any, **kwargs: Any) -> Any:
        kwargs.setdefault("cls", _ReservedStdoutCommand)
        return super().command(*args, **kwargs)


app = _Auto3DTyper(
    name="auto3d",
    help="Generate low-energy 3D molecular conformers, energies, and thermochemistry.",
    no_args_is_help=True,
    rich_markup_mode="rich",
)

tautomers_app = _Auto3DTyper(
    name="tautomers",
    help="Enumerate, generate 3D conformers for, and select lowest-energy tautomers.",
    no_args_is_help=True,
    rich_markup_mode="rich",
)

potentials_app = _Auto3DTyper(
    name="potentials",
    help="List, inspect, fetch weights for, and smoke-test neural network potentials.",
    no_args_is_help=True,
    rich_markup_mode="rich",
)

plugins_app = _Auto3DTyper(
    name="plugins",
    help="Inspect built-in backends and installed entry-point plugins across all 5 registries.",
    rich_markup_mode="rich",
)

config_app = _Auto3DTyper(
    name="config",
    help="Create, display, validate, and export JSON Schema for Auto3D configurations.",
    no_args_is_help=True,
    rich_markup_mode="rich",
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
    """Auto3D 4.0: Automatic generation of low-energy 3D molecular conformers."""


@plugins_app.callback(invoke_without_command=True)
def _plugins_default_callback(
    ctx: typer.Context,
    kind: Annotated[
        PluginKind,
        typer.Option(
            "--kind",
            case_sensitive=False,
            help="Filter by plugin category: all, potentials, optimizers, isomers, tautomers, or thermo.",
        ),
    ] = PluginKind.ALL,
    json_output: JsonOption = False,
    quiet: QuietOption = False,
    verbose: VerboseOption = False,
) -> None:
    """List built-in backends and installed entry-point plugins."""
    ctx.obj = {
        "kind": kind,
        "json_output": json_output,
        "quiet": quiet,
        "verbose": verbose,
    }
    if ctx.invoked_subcommand is None:
        with reserve_stdout():
            plugins_list_command(
                ctx=ctx,
                kind=kind,
                json_output=json_output,
                quiet=quiet,
                verbose=verbose,
            )


# Core Workflows
app.command("run", rich_help_panel="Core Workflows")(run_command)
app.command("energy", rich_help_panel="Core Workflows")(energy_command)
app.command("optimize", rich_help_panel="Core Workflows")(optimize_command)
app.command("thermo", rich_help_panel="Core Workflows")(thermo_command)

tautomers_app.command("generate")(tautomers_generate_command)
tautomers_app.command("select")(tautomers_select_command)
tautomers_app.command("enumerate")(tautomers_enumerate_command)
app.add_typer(tautomers_app, name="tautomers", rich_help_panel="Core Workflows")

# Inspection, TUI & Diagnostics
app.command("inspect", rich_help_panel="Inspection, TUI & Diagnostics")(inspect_command)
app.command("validate", rich_help_panel="Inspection, TUI & Diagnostics")(validate_command)
app.command("tui", rich_help_panel="Inspection, TUI & Diagnostics")(tui_command)
app.command("doctor", rich_help_panel="Inspection, TUI & Diagnostics")(doctor_command)

# Potentials, Plugins & Config
potentials_app.command("list")(potentials_list_command)
potentials_app.command("info")(potentials_info_command)
potentials_app.command("fetch")(potentials_fetch_command)
potentials_app.command("test")(potentials_test_command)
app.add_typer(potentials_app, name="potentials", rich_help_panel="Potentials, Plugins & Config")

plugins_app.command("list")(plugins_list_command)
app.add_typer(plugins_app, name="plugins", rich_help_panel="Potentials, Plugins & Config")

config_app.command("init")(config_init_command)
config_app.command("show")(config_show_command)
config_app.command("validate")(config_validate_command)
config_app.command("schema")(config_schema_command)
app.add_typer(config_app, name="config", rich_help_panel="Potentials, Plugins & Config")


if __name__ == "__main__":
    app()
