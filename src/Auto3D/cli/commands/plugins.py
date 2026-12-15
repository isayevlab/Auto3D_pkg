"""Plugin and backend discovery command across all 5 Auto3D entry-point groups (zero torch/RDKit)."""

from __future__ import annotations

import importlib.metadata
from enum import StrEnum
from typing import Annotated, Any, Final

import typer
from rich.markup import escape as escape_markup
from rich.table import Table

from Auto3D.cli._runtime import run_cli_command
from Auto3D.cli.options import JsonOption, QuietOption, VerboseOption
from Auto3D.cli.output import console, emit_json

ENTRY_POINT_GROUPS: Final[dict[str, str]] = {
    "potentials": "auto3d.potentials",
    "optimizers": "auto3d.optimizers",
    "isomers": "auto3d.isomers",
    "tautomers": "auto3d.tautomers",
    "thermo": "auto3d.thermo",
}


class PluginKind(StrEnum):
    """Filterable plugin registry categories."""

    ALL = "all"
    POTENTIALS = "potentials"
    OPTIMIZERS = "optimizers"
    ISOMERS = "isomers"
    TAUTOMERS = "tautomers"
    THERMO = "thermo"


def _entry_point_names(group: str) -> dict[str, str]:
    """Return ``{ep_name_lower: dist_name}`` for installed entry points in ``group``."""
    found: dict[str, str] = {}
    for ep in importlib.metadata.entry_points(group=group):
        dist = getattr(ep, "dist", None)
        dist_name = getattr(dist, "name", None) or ep.value
        found[ep.name.casefold()] = str(dist_name)
    return found


def collect_plugin_inventory(kind: PluginKind = PluginKind.ALL) -> list[dict[str, Any]]:
    """Collect registered entries across selected registries without loading torch or RDKit."""
    selected_kinds = list(ENTRY_POINT_GROUPS.keys()) if kind is PluginKind.ALL else [kind.value]
    rows: list[dict[str, Any]] = []

    if "potentials" in selected_kinds:
        from Auto3D.engines.potentials.registry import list_potentials

        ep_map = _entry_point_names(ENTRY_POINT_GROUPS["potentials"])
        for spec in list_potentials():
            source = ep_map.get(spec.name.casefold(), "built-in")
            rows.append(
                {
                    "kind": "potentials",
                    "group": ENTRY_POINT_GROUPS["potentials"],
                    "name": spec.name,
                    "aliases": list(spec.aliases),
                    "source": source,
                    "description": spec.display.description,
                }
            )

    if "optimizers" in selected_kinds:
        from Auto3D.engines.batch_opt.steppers import STEPPER_REGISTRY

        ep_map = _entry_point_names(ENTRY_POINT_GROUPS["optimizers"])
        for opt_entry in STEPPER_REGISTRY.entries():
            source = ep_map.get(opt_entry.name.casefold(), "built-in")
            rows.append(
                {
                    "kind": "optimizers",
                    "group": ENTRY_POINT_GROUPS["optimizers"],
                    "name": opt_entry.name,
                    "aliases": list(opt_entry.aliases),
                    "source": source,
                    "description": str(opt_entry.meta or ""),
                }
            )

    if "isomers" in selected_kinds:
        from Auto3D.engines.isomers.registry import ISOMER_BACKENDS

        ep_map = _entry_point_names(ENTRY_POINT_GROUPS["isomers"])
        for iso_entry in ISOMER_BACKENDS.entries():
            source = ep_map.get(iso_entry.name.casefold(), "built-in")
            rows.append(
                {
                    "kind": "isomers",
                    "group": ENTRY_POINT_GROUPS["isomers"],
                    "name": iso_entry.name,
                    "aliases": list(iso_entry.aliases),
                    "source": source,
                    "description": str(iso_entry.meta or ""),
                }
            )

    if "tautomers" in selected_kinds:
        from Auto3D.engines.isomers.registry import TAUTOMER_BACKENDS

        ep_map = _entry_point_names(ENTRY_POINT_GROUPS["tautomers"])
        for taut_entry in TAUTOMER_BACKENDS.entries():
            source = ep_map.get(taut_entry.name.casefold(), "built-in")
            rows.append(
                {
                    "kind": "tautomers",
                    "group": ENTRY_POINT_GROUPS["tautomers"],
                    "name": taut_entry.name,
                    "aliases": list(taut_entry.aliases),
                    "source": source,
                    "description": str(taut_entry.meta or ""),
                }
            )

    if "thermo" in selected_kinds:
        from Auto3D.engines.thermo.rrho import THERMO_MODELS

        ep_map = _entry_point_names(ENTRY_POINT_GROUPS["thermo"])
        for thermo_entry in THERMO_MODELS.entries():
            source = ep_map.get(thermo_entry.name.casefold(), "built-in")
            rows.append(
                {
                    "kind": "thermo",
                    "group": ENTRY_POINT_GROUPS["thermo"],
                    "name": thermo_entry.name,
                    "aliases": list(thermo_entry.aliases),
                    "source": source,
                    "description": str(thermo_entry.meta or ""),
                }
            )

    return rows


def plugins_list_command(
    ctx: typer.Context,
    kind: Annotated[
        PluginKind | None,
        typer.Option(
            "--kind",
            case_sensitive=False,
            show_default="all",
            help="Filter by plugin category: all, potentials, optimizers, isomers, tautomers, or thermo.",
        ),
    ] = None,
    json_output: JsonOption = False,
    quiet: QuietOption = False,
    verbose: VerboseOption = False,
) -> None:
    """List built-in backends and installed entry-point plugins across all 5 registries."""
    parent_opts = ctx.obj if isinstance(ctx.obj, dict) else {}
    raw_kind = kind if kind is not None else parent_opts.get("kind", PluginKind.ALL)
    effective_kind = raw_kind if isinstance(raw_kind, PluginKind) else PluginKind.ALL
    effective_json = json_output or bool(parent_opts.get("json_output", False))
    effective_quiet = quiet or bool(parent_opts.get("quiet", False))
    effective_verbose = verbose or bool(parent_opts.get("verbose", False))

    with run_cli_command(
        "plugins",
        verbose=effective_verbose,
        quiet=effective_quiet,
        json_output=effective_json,
    ) as cmd_ctx:
        rows = collect_plugin_inventory(effective_kind)
        groups = (
            dict(ENTRY_POINT_GROUPS)
            if effective_kind is PluginKind.ALL
            else {effective_kind.value: ENTRY_POINT_GROUPS[effective_kind.value]}
        )

        if effective_json:
            emit_json(
                {
                    "command": "plugins",
                    "success": True,
                    "kind": effective_kind.value,
                    "entry_point_groups": groups,
                    "plugins": rows,
                }
            )
            cmd_ctx.json_emitted = True
            return

        if effective_quiet:
            return

        table = Table(title="Auto3D Registered Backends & Plugins", show_header=True)
        table.add_column("Kind", style="bold")
        table.add_column("Entry-Point Group", style="dim")
        table.add_column("Name", style="cyan")
        table.add_column("Source")
        table.add_column("Description")

        for row in rows:
            src_str = str(row["source"])
            src_cell = (
                f"[dim]{escape_markup(src_str)}[/dim]"
                if src_str == "built-in"
                else f"[green]{escape_markup(src_str)}[/green]"
            )
            table.add_row(
                escape_markup(str(row["kind"])),
                escape_markup(str(row["group"])),
                escape_markup(str(row["name"])),
                src_cell,
                escape_markup(str(row["description"])),
            )

        console.print(table)
