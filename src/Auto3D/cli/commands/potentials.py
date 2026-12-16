"""Potential discovery, metadata, cache fetching, and smoke-test commands (auto3d potentials)."""

from __future__ import annotations

import contextlib
import importlib.metadata
from enum import StrEnum
from typing import TYPE_CHECKING, Annotated, Any

import typer
from rich.console import Group, RenderableType
from rich.markup import escape as escape_markup
from rich.padding import Padding
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from Auto3D.cli._runtime import exit_code_for_workflow, run_cli_command
from Auto3D.cli.errors import EXIT_CONFIG, EXIT_DEPENDENCY, EXIT_MODEL
from Auto3D.cli.options import (
    CompileOption,
    DeviceOption,
    JsonOption,
    OfflineOption,
    QuietOption,
    VerboseOption,
    potential_autocomplete,
    resolve_offline_flag,
)
from Auto3D.cli.output import (
    console,
    emit_json,
    error_console,
    format_duration,
    print_success,
    print_warning,
)
from Auto3D.cli.periodic_table import format_element_summary, render_periodic_table
from Auto3D.foundation.exceptions import (
    ConfigurationError,
    DependencyError,
    InputValidationError,
)

if TYPE_CHECKING:
    from Auto3D.engines.potentials.spec import CacheStatus, PotentialSpec


class DtypeChoice(StrEnum):
    """Floating-point precision choice for potential smoke testing."""

    FLOAT32 = "float32"
    FLOAT64 = "float64"


def _dependency_status(spec: PotentialSpec) -> tuple[bool, str]:
    dep = spec.dependency
    if dep is None:
        return True, "Built-in"
    if not dep.is_available():
        return False, f"Missing ({dep.install_hint})"
    try:
        ver = importlib.metadata.version(dep.package)
        return True, f"v{ver}"
    except importlib.metadata.PackageNotFoundError:
        return True, "Available"


def _cache_badge(cache: CacheStatus) -> str:
    if cache.cached is True:
        label = "bundled" if "bundled" in cache.detail.lower() else "cached"
        return f"[green]{label}[/green]"
    if cache.cached is False:
        return "[yellow]not cached[/yellow]"
    return f"[dim]{escape_markup(cache.detail or 'unknown')}[/dim]"


def _compact_elements(spec: PotentialSpec) -> str:
    from Auto3D.engines.potentials.spec import format_elements

    elems = spec.capabilities.elements
    if elems is None:
        return "Model-defined"
    if len(elems) <= 8:
        return format_elements(elems)
    return f"{len(elems)} ({format_elements(sorted(elems)[:6])}, ...)"


def _spec_to_dict(spec: PotentialSpec) -> dict[str, Any]:
    from Auto3D.engines.potentials.spec import format_elements

    available, dep_status = _dependency_status(spec)
    cache = spec.cache_status()
    elems = spec.capabilities.elements
    return {
        "name": spec.name,
        "title": spec.display.title,
        "aliases": list(spec.aliases),
        "description": spec.display.description,
        "networks_per_step": spec.display.networks_per_step,
        "accuracy": spec.display.accuracy,
        "reference": spec.display.reference,
        "notes": list(spec.display.notes),
        "elements": format_elements(elems) if elems is not None else "Model-defined",
        "atomic_numbers": sorted(elems) if elems is not None else None,
        "supports_charge": spec.capabilities.supports_charge,
        "supports_spin": spec.capabilities.supports_spin,
        "supports_fp64": spec.capabilities.supports_fp64,
        "has_analytic_hessian": spec.capabilities.has_analytic_hessian,
        "available": available,
        "status": dep_status,
        "cache": cache.to_dict(),
    }


def _collect_all_specs(*, include_all_registry: bool) -> list[PotentialSpec]:
    from Auto3D.api.potentials import get_potential_info, list_potentials

    specs = list(list_potentials(include_unavailable=True))
    if not include_all_registry:
        return specs

    seen = {spec.name.casefold() for spec in specs}
    try:
        from Auto3D.engines.potentials.backends.aimnet2 import _load_aimnet_registry

        registry = _load_aimnet_registry()
        if registry is not None:
            for model_name in sorted(registry.get("models", {})):
                if model_name.casefold() in seen:
                    continue
                try:
                    spec = get_potential_info(model_name)
                    specs.append(spec)
                    seen.add(spec.name.casefold())
                except Exception:
                    continue
    except Exception:
        pass
    return specs


def potentials_list_command(
    show_all: Annotated[
        bool,
        typer.Option(
            "--all",
            help="Include all AIMNet2 registry variants in addition to featured potentials.",
        ),
    ] = False,
    json_output: JsonOption = False,
    quiet: QuietOption = False,
    verbose: VerboseOption = False,
) -> None:
    """List featured and registered neural network potentials without loading PyTorch."""
    with run_cli_command(
        "potentials list",
        verbose=verbose,
        quiet=quiet,
        json_output=json_output,
    ) as ctx:
        specs = _collect_all_specs(include_all_registry=show_all)

        if json_output:
            emit_json(
                {
                    "command": "potentials list",
                    "success": True,
                    "potentials": [_spec_to_dict(spec) for spec in specs],
                }
            )
            ctx.json_emitted = True
            return

        if quiet:
            return

        table = Table(title="Available Neural Network Potentials", show_header=True)
        table.add_column("Potential", style="cyan", no_wrap=True)
        table.add_column("Elements")
        table.add_column("Charge", justify="center")
        table.add_column("Spin", justify="center")
        table.add_column("FP64", justify="center")
        table.add_column("Hessian", justify="center")
        table.add_column("Status")
        table.add_column("Cache")

        for spec in specs:
            available, status = _dependency_status(spec)
            cache = spec.cache_status()
            status_cell = (
                f"[green]{escape_markup(status)}[/green]"
                if available
                else f"[yellow]{escape_markup(status)}[/yellow]"
            )
            table.add_row(
                escape_markup(spec.name),
                escape_markup(_compact_elements(spec)),
                "yes" if spec.capabilities.supports_charge else "[dim]no[/dim]",
                "yes" if spec.capabilities.supports_spin else "[dim]no[/dim]",
                "yes" if spec.capabilities.supports_fp64 else "[dim]no[/dim]",
                "analytic" if spec.capabilities.has_analytic_hessian else "autograd",
                status_cell,
                _cache_badge(cache),
            )

        console.print(table)
        console.print(
            "\n[dim]Run 'auto3d potentials info <name> --periodic-table' for capabilities, "
            "'auto3d potentials fetch <name>' to cache weights, or "
            "'auto3d potentials test <name>' for a smoke check.[/dim]"
        )


def potentials_info_command(
    name: Annotated[
        str,
        typer.Argument(
            autocompletion=potential_autocomplete,
            help="Potential name, registry identifier, or custom PyTorch model file path.",
        ),
    ],
    periodic_table: Annotated[
        bool,
        typer.Option(
            "--periodic-table",
            help="Display an 18-column Periodic Table showing element coverage.",
        ),
    ] = False,
    json_output: JsonOption = False,
    quiet: QuietOption = False,
    verbose: VerboseOption = False,
) -> None:
    """Display capabilities, cache status, and metadata for a potential without loading PyTorch."""
    with run_cli_command(
        "potentials info",
        verbose=verbose,
        quiet=quiet,
        json_output=json_output,
    ) as ctx:
        from Auto3D.api.potentials import get_potential_info

        spec = get_potential_info(name)
        info_dict = _spec_to_dict(spec)

        if json_output:
            emit_json({"command": "potentials info", "success": True, "potential": info_dict})
            ctx.json_emitted = True
            return

        if quiet:
            return

        available, dep_status = _dependency_status(spec)
        cache = spec.cache_status()
        elem_summary = format_element_summary(spec.capabilities.elements)

        lines = [
            f"[bold]{escape_markup(spec.display.title)}[/bold]",
            "",
            escape_markup(spec.display.description),
            "",
            f"[bold]Elements:[/bold] {escape_markup(elem_summary)}",
            f"[bold]Networks/step:[/bold] {escape_markup(spec.display.networks_per_step)}",
            (
                f"[bold]Charge:[/bold] {'yes' if spec.capabilities.supports_charge else 'no'}  "
                f"[bold]Spin:[/bold] {'yes' if spec.capabilities.supports_spin else 'no'}  "
                f"[bold]FP64:[/bold] {'yes' if spec.capabilities.supports_fp64 else 'no'}  "
                f"[bold]Hessian:[/bold] "
                f"{'analytic' if spec.capabilities.has_analytic_hessian else 'autograd'}"
            ),
            f"[bold]Dependency:[/bold] "
            f"{'[green]' if available else '[yellow]'}{escape_markup(dep_status)}"
            f"{'[/green]' if available else '[/yellow]'}",
            f"[bold]Cache:[/bold] {_cache_badge(cache)} [dim]({escape_markup(cache.detail)})[/dim]",
        ]
        if cache.path is not None:
            lines.append(f"[bold]Cache Path:[/bold] [dim]{escape_markup(str(cache.path))}[/dim]")
        if spec.aliases:
            lines.append(f"[bold]Aliases:[/bold] {escape_markup(', '.join(spec.aliases))}")
        if spec.display.accuracy:
            lines.append(f"[bold]Accuracy:[/bold] {escape_markup(spec.display.accuracy)}")
        if spec.display.reference:
            lines.append(f"[bold]Reference:[/bold] {escape_markup(spec.display.reference)}")

        body_parts: list[RenderableType] = [Text.from_markup("\n".join(lines))]
        if spec.display.notes:
            body_parts.append(Text.from_markup("\n[bold]Notes:[/bold]"))
            body_parts.extend(
                Padding(Text(f"- {note}"), (0, 0, 0, 2)) for note in spec.display.notes
            )

        console.print(
            Panel(
                Group(*body_parts),
                title=f"[cyan]{escape_markup(spec.name)}[/cyan]",
                border_style="blue",
                padding=(0, 1),
            )
        )

        if periodic_table:
            if spec.capabilities.elements is not None:
                console.print(
                    render_periodic_table(
                        spec.capabilities.elements,
                        title=f"{spec.name} Element Coverage",
                    )
                )
            else:
                console.print(
                    "[dim]Element coverage is model-defined for this custom potential.[/dim]"
                )


def potentials_fetch_command(
    names: Annotated[
        list[str] | None,
        typer.Argument(
            autocompletion=potential_autocomplete,
            help="One or more potential names to download and SHA-256 verify.",
        ),
    ] = None,
    all_featured: Annotated[
        bool,
        typer.Option(
            "--all-featured",
            help="Fetch weights for all available featured potentials.",
        ),
    ] = False,
    json_output: JsonOption = False,
    quiet: QuietOption = False,
    verbose: VerboseOption = False,
) -> None:
    """Download and verify potential weights (warm AIMNet2 caches verify SHA-256 without PyTorch)."""
    with run_cli_command(
        "potentials fetch",
        verbose=verbose,
        quiet=quiet,
        json_output=json_output,
    ) as ctx:
        from Auto3D.api.potentials import fetch_potential, list_potentials

        targets: list[str] = list(names or ())
        if all_featured:
            for spec in list_potentials(include_unavailable=False):
                if spec.name not in targets:
                    targets.append(spec.name)

        if not targets:
            if all_featured:
                raise DependencyError(
                    "No featured potentials have their required dependencies installed.",
                    package="aimnet",
                    install_hint="Install 'aimnet' (Python <3.15) or 'Auto3D[ani]'.",
                )
            raise ConfigurationError("Specify one or more potential names or pass --all-featured.")

        # Single target: let domain exceptions surface directly with exact exit code.
        if len(targets) == 1:
            target = targets[0]
            spinner = (
                contextlib.nullcontext()
                if (json_output or quiet)
                else error_console.status(f"[bold]Fetching weights for {escape_markup(target)}...")
            )
            with spinner:
                status = fetch_potential(target)
            is_cached = status.cached is not False
            exit_code = 0 if is_cached else EXIT_MODEL
            if json_output:
                emit_json(
                    {
                        "command": "potentials fetch",
                        "success": is_cached,
                        "exit_code": exit_code,
                        "results": [
                            {"potential": target, "success": is_cached, **status.to_dict()}
                        ],
                    }
                )
                ctx.json_emitted = True
            elif not quiet:
                path_suffix = f" ({status.path})" if status.path is not None else ""
                if is_cached:
                    print_success(f"{target}: {status.detail}{path_suffix}")
                else:
                    print_warning(
                        f"{target}: weights are not locally cached ({status.detail}){path_suffix}"
                    )
            if exit_code != 0:
                raise SystemExit(exit_code)
            return

        results: list[dict[str, Any]] = []
        n_ok = 0
        n_fail = 0
        failure_excs: list[Exception] = []
        for target in targets:
            spinner = (
                contextlib.nullcontext()
                if (json_output or quiet)
                else error_console.status(f"[bold]Fetching weights for {escape_markup(target)}...")
            )
            try:
                with spinner:
                    status = fetch_potential(target)
                if status.cached is False:
                    n_fail += 1
                    results.append(
                        {
                            "potential": target,
                            "success": False,
                            "uncached": True,
                            **status.to_dict(),
                        }
                    )
                else:
                    n_ok += 1
                    results.append({"potential": target, "success": True, **status.to_dict()})
            except Exception as exc:
                n_fail += 1
                failure_excs.append(exc)
                results.append(
                    {
                        "potential": target,
                        "success": False,
                        "cached": False,
                        "path": None,
                        "detail": str(exc),
                        "error_type": type(exc).__name__,
                    }
                )

        total_failure_code = EXIT_MODEL
        if n_ok == 0 and failure_excs and len(failure_excs) == n_fail:
            if all(isinstance(exc, DependencyError) for exc in failure_excs):
                total_failure_code = EXIT_DEPENDENCY
            elif all(
                isinstance(exc, (ConfigurationError, InputValidationError)) for exc in failure_excs
            ):
                total_failure_code = EXIT_CONFIG

        exit_code = exit_code_for_workflow(n_ok, n_fail, total_failure_code=total_failure_code)

        if json_output:
            emit_json(
                {
                    "command": "potentials fetch",
                    "success": exit_code == 0,
                    "exit_code": exit_code,
                    "results": results,
                }
            )
            ctx.json_emitted = True
        elif not quiet:
            table = Table(title="Potential Weight Fetch Results", show_header=True)
            table.add_column("Potential", style="cyan")
            table.add_column("Status")
            table.add_column("Detail")
            table.add_column("Path", style="dim")
            for row in results:
                if row["success"]:
                    st = "[green]ready[/green]"
                elif row.get("uncached"):
                    st = "[yellow]not cached[/yellow]"
                else:
                    st = "[red]failed[/red]"
                table.add_row(
                    escape_markup(str(row["potential"])),
                    st,
                    escape_markup(str(row["detail"])),
                    escape_markup(str(row["path"] or "-")),
                )
            console.print(table)

        if exit_code != 0:
            raise SystemExit(exit_code)


def potentials_test_command(
    name: Annotated[
        str,
        typer.Argument(
            autocompletion=potential_autocomplete,
            help="Potential name, registry identifier, or custom PyTorch model file path.",
        ),
    ],
    device: DeviceOption = "auto",
    dtype: Annotated[
        DtypeChoice | None,
        typer.Option(
            "--dtype",
            case_sensitive=False,
            help="Floating-point precision: float32 or float64.",
            rich_help_panel="Potential & Compute",
        ),
    ] = None,
    compile_model: CompileOption = False,
    offline: OfflineOption = False,
    json_output: JsonOption = False,
    quiet: QuietOption = False,
    verbose: VerboseOption = False,
) -> None:
    """Preflight, load, and run a single-methane energy/force smoke test on a potential."""
    with run_cli_command(
        "potentials test",
        verbose=verbose,
        quiet=quiet,
        json_output=json_output,
    ) as ctx:
        effective_offline = resolve_offline_flag(offline)
        from Auto3D.api.potentials import test_potential

        spinner = (
            contextlib.nullcontext()
            if (json_output or quiet)
            else error_console.status(
                f"[bold]Testing {escape_markup(name)} on {escape_markup(device)}..."
            )
        )
        with spinner:
            report = test_potential(
                name,
                device=device,
                dtype=dtype.value if dtype is not None else None,
                compile_model=compile_model,
                offline=effective_offline,
            )

        if json_output:
            emit_json({"command": "potentials test", "success": True, **report})
            ctx.json_emitted = True
            return

        if quiet:
            return

        grid = Table.grid(padding=(0, 2))
        grid.add_column(style="bold")
        grid.add_column()
        grid.add_row("Potential:", f"[cyan]{escape_markup(str(report['canonical_name']))}[/cyan]")
        grid.add_row("Device:", escape_markup(str(report["device"])))
        grid.add_row("Precision:", escape_markup(str(report["dtype"])))
        grid.add_row(
            "Methane E:",
            f"{report['energy_hartree']:.6f} Ha  ({report['energy_ev']:.4f} eV)",
        )
        grid.add_row("Max Force:", f"{report['max_force_ev_a']:.4f} eV/A")
        grid.add_row("Time:", f"{format_duration(float(report['elapsed_seconds']))} (incl. load)")

        console.print(
            Panel(
                grid,
                title="[bold green]Potential Smoke Test Passed[/bold green]",
                border_style="green",
                padding=(0, 1),
            )
        )
