"""Registry-driven ``auto3d models`` subcommands (``list``, ``info``, ``test``)."""

from __future__ import annotations

import contextlib
import importlib.metadata
import time
from typing import TYPE_CHECKING, Annotated

import typer
from rich.console import Group, RenderableType
from rich.markup import escape as escape_markup
from rich.padding import Padding
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from Auto3D.cli.errors import handle_error
from Auto3D.cli.options import (
    DeviceOption,
    JsonOption,
    OfflineOption,
    VerboseOption,
    engine_autocomplete,
    offline_mode,
)
from Auto3D.cli.output import console, emit_json, error_console, print_success
from Auto3D.foundation.exceptions import NumericalError

if TYPE_CHECKING:
    from Auto3D.engines.potentials.spec import BackendSpec


def _dependency_status(spec: BackendSpec) -> tuple[bool, str]:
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


def _elements_label(spec: BackendSpec) -> str:
    from Auto3D.engines.potentials.spec import format_elements

    if spec.capabilities.elements is None:
        return "Model-defined"
    return format_elements(spec.capabilities.elements)


def models_list_command(
    json_output: JsonOption = False,
    verbose: VerboseOption = False,
) -> None:
    """List featured and registered neural network potentials."""
    try:
        from Auto3D.api.models import list_models

        specs = list_models()
        if json_output:
            rows = []
            for spec in specs:
                available, status = _dependency_status(spec)
                rows.append(
                    {
                        "name": spec.name,
                        "title": spec.display.title,
                        "aliases": list(spec.aliases),
                        "description": spec.display.description,
                        "networks_per_step": spec.display.networks_per_step,
                        "accuracy": spec.display.accuracy,
                        "elements": _elements_label(spec),
                        "supports_charge": spec.capabilities.supports_charge,
                        "supports_spin": spec.capabilities.supports_spin,
                        "has_analytic_hessian": spec.capabilities.has_analytic_hessian,
                        "available": available,
                        "status": status,
                    }
                )
            emit_json({"success": True, "models": rows})
            return

        table = Table(title="Available Neural Network Potentials", show_header=True)
        table.add_column("Engine", style="cyan")
        table.add_column("Networks/step", justify="center")
        table.add_column("Charge", justify="center")
        table.add_column("Spin", justify="center")
        table.add_column("Status")
        table.add_column("Description")

        for spec in specs:
            available, status = _dependency_status(spec)
            status_cell = (
                f"[green]{escape_markup(status)}[/green]"
                if available
                else f"[yellow]{escape_markup(status)}[/yellow]"
            )
            table.add_row(
                escape_markup(spec.name),
                escape_markup(spec.display.networks_per_step),
                "yes" if spec.capabilities.supports_charge else "no",
                "yes" if spec.capabilities.supports_spin else "no",
                status_cell,
                escape_markup(spec.display.description),
            )

        console.print(table)
        console.print(
            "\n[dim]Run 'auto3d models info <engine>' for details or "
            "'auto3d models test <engine>' to run a quick check.[/dim]"
        )
    except Exception as exc:
        handle_error(exc, verbose=verbose, json_output=json_output)


def models_info_command(
    engine: Annotated[
        str,
        typer.Argument(
            autocompletion=engine_autocomplete,
            help="Potential name, registry identifier, or custom model path.",
        ),
    ],
    json_output: JsonOption = False,
    verbose: VerboseOption = False,
) -> None:
    """Display capabilities and metadata for a registered potential."""
    try:
        from Auto3D.api.models import get_model_info

        spec = get_model_info(engine)
        available, status = _dependency_status(spec)
        elements = _elements_label(spec)

        if json_output:
            emit_json(
                {
                    "success": True,
                    "model": {
                        "name": spec.name,
                        "title": spec.display.title,
                        "aliases": list(spec.aliases),
                        "description": spec.display.description,
                        "networks_per_step": spec.display.networks_per_step,
                        "accuracy": spec.display.accuracy,
                        "reference": spec.display.reference,
                        "notes": list(spec.display.notes),
                        "elements": elements,
                        "supports_charge": spec.capabilities.supports_charge,
                        "supports_spin": spec.capabilities.supports_spin,
                        "supports_fp64": spec.capabilities.supports_fp64,
                        "has_analytic_hessian": spec.capabilities.has_analytic_hessian,
                        "available": available,
                        "status": status,
                    },
                }
            )
            return

        lines = [
            f"[bold]{escape_markup(spec.display.title)}[/bold]",
            "",
            escape_markup(spec.display.description),
            "",
            f"[bold]Elements:[/bold] {escape_markup(elements)}",
            f"[bold]Networks/step:[/bold] {escape_markup(spec.display.networks_per_step)}",
            f"[bold]Charge:[/bold] {'yes' if spec.capabilities.supports_charge else 'no'}  "
            f"[bold]Spin:[/bold] {'yes' if spec.capabilities.supports_spin else 'no'}  "
            f"[bold]Analytic Hessian:[/bold] "
            f"{'yes' if spec.capabilities.has_analytic_hessian else 'no'}",
            f"[bold]Status:[/bold] {escape_markup(status)}",
        ]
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
            )
        )
    except Exception as exc:
        handle_error(exc, verbose=verbose, json_output=json_output)


def models_test_command(
    engine: Annotated[
        str,
        typer.Argument(
            autocompletion=engine_autocomplete,
            help="Potential name, registry identifier, or custom model file path to test.",
        ),
    ],
    device: DeviceOption = "auto",
    offline: OfflineOption = False,
    json_output: JsonOption = False,
    verbose: VerboseOption = False,
) -> None:
    """Preflight, load, and run a single-methane energy/force check on a potential."""
    with offline_mode(offline):
        try:
            from Auto3D.api.models import load_model
            from Auto3D.engines.potentials.batch import MolecularBatch
            from Auto3D.engines.potentials.registry import preflight_potential
            from Auto3D.engines.torch_config import resolve_single_device

            resolved = preflight_potential(engine, offline=offline)
            torch_device = resolve_single_device(device)

            spinner = (
                contextlib.nullcontext()
                if json_output
                else error_console.status(
                    f"[bold]Testing {escape_markup(resolved.canonical)} on "
                    f"{escape_markup(str(torch_device))}..."
                )
            )
            with spinner:
                import torch

                started = time.monotonic()
                potential = load_model(
                    resolved.canonical,
                    device=torch_device,
                    use_cache=False,
                )
                coords = torch.tensor(
                    [
                        [
                            [0.0, 0.0, 0.0],
                            [0.63, 0.63, 0.63],
                            [-0.63, -0.63, 0.63],
                            [0.63, -0.63, -0.63],
                            [-0.63, 0.63, -0.63],
                        ]
                    ],
                    dtype=potential.dtype,
                    device=torch_device,
                )
                encoded = potential.encode_species([6, 1, 1, 1, 1])
                species = torch.tensor([encoded], dtype=torch.long, device=torch_device)
                charges = torch.tensor([0.0], dtype=potential.dtype, device=torch_device)
                batch = MolecularBatch.unpadded(coords, species, charges)
                energy, forces = potential.energy_and_forces(batch)
                elapsed = time.monotonic() - started

            if not (bool(torch.isfinite(energy).all()) and bool(torch.isfinite(forces).all())):
                raise NumericalError(
                    f"{resolved.canonical} produced non-finite energy or forces on methane."
                )

            e_ev = float(energy.detach().reshape(-1)[0])
            if json_output:
                emit_json(
                    {
                        "success": True,
                        "engine": resolved.canonical,
                        "device": str(torch_device),
                        "methane_energy_ev": e_ev,
                        "elapsed_seconds": elapsed,
                    }
                )
            else:
                print_success(
                    f"{resolved.canonical} is working on {torch_device} "
                    f"(methane E = {e_ev:.4f} eV, {elapsed:.2f}s incl. load)."
                )
        except Exception as exc:
            handle_error(exc, verbose=verbose, json_output=json_output)
