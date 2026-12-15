"""SDF analysis, Boltzmann inspection, 2D structure preview, and export command (auto3d inspect)."""

from __future__ import annotations

import importlib.util
import json
import math
from dataclasses import replace
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Final

import typer
from rich.console import Group, RenderableType
from rich.markup import escape as escape_markup
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from Auto3D.cli._runtime import run_cli_command
from Auto3D.cli.options import (
    ForceOption,
    JsonOption,
    QuietOption,
    SdfInputFile,
    VerboseOption,
    is_stdio_path,
    read_stdin_input,
)
from Auto3D.cli.output import (
    console,
    emit_json,
    print_success,
    print_warning,
    restore_stdout,
)
from Auto3D.foundation.exceptions import (
    ConfigurationError,
    DependencyError,
    FileFormatError,
    InputValidationError,
)
from Auto3D.foundation.fs import (
    atomic_write_path,
    check_output_not_input,
    check_output_overwrite,
)
from Auto3D.foundation.properties import EnergyBasis

if TYPE_CHECKING:
    from Auto3D.domain.analysis import ConformerRecord, MoleculeGroup, SdfDataset

_BAR_BLOCKS: Final[str] = " ▏▎▍▌▋▊▉█"


class InspectBasis(StrEnum):
    """Energy basis choice for SDF inspection."""

    AUTO = "auto"
    ELECTRONIC = "electronic"
    GIBBS = "gibbs"


class InspectSort(StrEnum):
    """Sort key within each molecule group."""

    ENERGY = "energy"
    BOLTZMANN = "boltzmann"
    FMAX = "fmax"
    INDEX = "index"


def _boltzmann_bar(weight: float | None, width: int = 10) -> str:
    if weight is None or not math.isfinite(weight) or weight <= 0.0:
        return ""
    clamped = min(1.0, max(0.0, weight))
    eighths = round(clamped * width * 8)
    full = eighths // 8
    rem = eighths % 8
    bar = "█" * full
    if rem > 0 and full < width:
        bar += _BAR_BLOCKS[rem]
    return bar


def _sort_records(
    records: tuple[ConformerRecord, ...],
    *,
    basis: EnergyBasis,
    sort_by: InspectSort,
) -> tuple[ConformerRecord, ...]:
    if sort_by is InspectSort.ENERGY:
        return records
    if sort_by is InspectSort.INDEX:
        return tuple(sorted(records, key=lambda r: r.index))
    if sort_by is InspectSort.BOLTZMANN:
        return tuple(
            sorted(
                records,
                key=lambda r: (
                    0 if r.boltzmann_weight is not None else 1,
                    -(r.boltzmann_weight if r.boltzmann_weight is not None else 0.0),
                    r.index,
                ),
            )
        )
    if sort_by is InspectSort.FMAX:
        return tuple(
            sorted(
                records,
                key=lambda r: (
                    0 if r.fmax_ev_a is not None else 1,
                    r.fmax_ev_a if r.fmax_ev_a is not None else 0.0,
                    r.index,
                ),
            )
        )
    del basis
    return records


def _sort_dataset(dataset: SdfDataset, sort_by: InspectSort) -> SdfDataset:
    if sort_by is InspectSort.ENERGY:
        return dataset
    sorted_groups = tuple(
        replace(group, records=_sort_records(group.records, basis=group.basis, sort_by=sort_by))
        for group in dataset.groups
    )
    return replace(dataset, groups=sorted_groups)


def _record_status_badge(rec: ConformerRecord) -> str:
    tags: list[str] = []
    if rec.opt_failed:
        tags.append(f"[red]opt:{escape_markup(rec.opt_failed)}[/red]")
    elif rec.converged is False:
        tags.append("[red]not conv[/red]")
    if rec.thermo_failed == "transition_state" or rec.is_transition_state is True:
        tags.append("[yellow]TS[/yellow]")
    elif rec.thermo_failed:
        tags.append(f"[red]thermo:{escape_markup(rec.thermo_failed)}[/red]")
    if rec.stereo_changed is True:
        tags.append("[yellow]stereo[/yellow]")
    if rec.oscillating is True:
        tags.append("[yellow]osc[/yellow]")
    if not tags:
        return "[green]✓[/green]" if rec.converged is not False else "[dim]-[/dim]"
    return " ".join(tags)


def _export_dataset(dataset: SdfDataset, target: Path, *, overwrite: bool) -> Path:
    from Auto3D.domain.analysis import export_dataset_csv, export_dataset_sdf

    suffix = target.suffix.casefold()
    if suffix == ".sdf":
        return export_dataset_sdf(dataset, target, overwrite=overwrite)
    if suffix == ".csv":
        return export_dataset_csv(dataset, target, overwrite=overwrite, delimiter=",")
    if suffix == ".tsv":
        return export_dataset_csv(dataset, target, overwrite=overwrite, delimiter="\t")
    if suffix == ".json":
        if isinstance(dataset.source, Path):
            check_output_not_input(dataset.source, target)
        check_output_overwrite(target, overwrite=overwrite)
        content = json.dumps(dataset.to_dict(), indent=2, allow_nan=False) + "\n"
        with atomic_write_path(target, suffix=".json") as tmp_path:
            tmp_path.write_text(content, encoding="utf-8")
        return target
    raise FileFormatError(
        f"Unsupported export format {target.suffix!r} for {target}; expected .sdf, .csv, .tsv, or .json."
    )


def _is_eligible_record(rec: ConformerRecord, basis: EnergyBasis) -> bool:
    energy = rec.energy_hartree(basis)
    if energy is None or not math.isfinite(energy):
        return False
    if rec.converged is False or rec.opt_failed is not None or rec.stereo_changed is True:
        return False
    if basis is EnergyBasis.GIBBS and (
        rec.thermo_failed is not None or rec.is_transition_state is True
    ):
        return False
    return True


def _best_record_for_group(group: MoleculeGroup) -> ConformerRecord:
    """Select the lowest-energy eligible conformer under ``group.basis``."""
    eligible = [
        (energy, rec.index, rec)
        for rec in group.records
        if _is_eligible_record(rec, group.basis)
        and (energy := rec.energy_hartree(group.basis)) is not None
    ]
    if eligible:
        return min(eligible, key=lambda item: (item[0], item[1]))[2]
    with_finite = [
        (energy, rec.index, rec)
        for rec in group.records
        if (energy := rec.energy_hartree(group.basis)) is not None and math.isfinite(energy)
    ]
    if with_finite:
        return min(with_finite, key=lambda item: (item[0], item[1]))[2]
    return group.records[0]


def _render_single_group(group: MoleculeGroup, *, show_structure: bool) -> None:
    from Auto3D.cli.mol_render import render_2d_braille
    from Auto3D.domain.analysis import compute_group_rmsds

    rmsds = compute_group_rmsds(group)
    group_with_rmsd = replace(
        group,
        records=tuple(
            replace(rec, rmsd_to_best=rmsd) for rec, rmsd in zip(group.records, rmsds, strict=True)
        ),
    )

    best = _best_record_for_group(group_with_rmsd)
    basis_label = "Gibbs (G)" if group.basis is EnergyBasis.GIBBS else "Electronic (E)"

    meta = Table.grid(padding=(0, 2))
    meta.add_column(style="bold")
    meta.add_column()
    meta.add_row("Molecule:", f"[cyan]{escape_markup(group.mol_id)}[/cyan]")
    meta.add_row("Formula:", f"{escape_markup(group.formula)}  (MW {best.mol_weight:.2f})")
    if group.smiles:
        smi_display = group.smiles if len(group.smiles) <= 64 else group.smiles[:61] + "..."
        meta.add_row("SMILES:", f"[dim]{escape_markup(smi_display)}[/dim]")
    meta.add_row(
        "Charge / Spin:",
        f"{group.formal_charge:+d} / mult={group.multiplicity}  "
        f"({best.n_atoms} atoms, {best.n_heavy_atoms} heavy, {best.n_rotatable_bonds} rot)",
    )
    meta.add_row("Basis / T:", f"{basis_label} at {group.temperature_k:g} K")
    meta.add_row("Conformers:", str(len(group_with_rmsd.records)))
    if group.n_eff is not None:
        meta.add_row("N_eff:", f"{group.n_eff:.2f}")
    if group.energy_span_kcal_mol is not None:
        meta.add_row("Energy Span:", f"{group.energy_span_kcal_mol:.3f} kcal/mol")

    if show_structure:
        diagram = render_2d_braille(best.mol, width=40, height=14)
        top_grid = Table.grid(expand=True, padding=(0, 2))
        top_grid.add_column(ratio=3)
        top_grid.add_column(ratio=2)
        top_grid.add_row(meta, Panel(diagram, title="[dim]2D Structure[/dim]", border_style="dim"))
        header_renderable: RenderableType = top_grid
    else:
        header_renderable = meta

    console.print(
        Panel(
            header_renderable,
            title=f"[bold cyan]{escape_markup(group.mol_id)}[/bold cyan]",
            border_style="blue",
            padding=(0, 1),
        )
    )

    is_gibbs = group.basis is EnergyBasis.GIBBS
    e_col = "G (Ha)" if is_gibbs else "E (Ha)"
    rel_col = "dG (kcal/mol)" if is_gibbs else "dE (kcal/mol)"

    table = Table(show_header=True, header_style="bold")
    table.add_column("#", justify="right", style="dim")
    table.add_column("Name", style="cyan")
    table.add_column(e_col, justify="right")
    table.add_column(rel_col, justify="right")
    table.add_column("Boltz %", justify="right")
    table.add_column("Pop", style="green", no_wrap=True)
    table.add_column("RMSD (A)", justify="right")
    table.add_column("Fmax", justify="right")
    table.add_column("Status")

    for rank, rec in enumerate(group_with_rmsd.records, start=1):
        e_val = rec.energy_hartree(group.basis)
        rel_val = rec.rel_energy_kcal_mol(group.basis)
        boltz_pct = (
            f"{rec.boltzmann_weight * 100.0:.1f}%" if rec.boltzmann_weight is not None else "-"
        )
        bar = _boltzmann_bar(rec.boltzmann_weight, width=10)
        rmsd_str = f"{rec.rmsd_to_best:.3f}" if rec.rmsd_to_best is not None else "-"
        fmax_str = f"{rec.fmax_ev_a:.2e}" if rec.fmax_ev_a is not None else "-"
        table.add_row(
            str(rank),
            escape_markup(rec.name),
            f"{e_val:.6f}" if e_val is not None else "-",
            f"{rel_val:.3f}" if rel_val is not None else "-",
            boltz_pct,
            bar,
            rmsd_str,
            fmax_str,
            _record_status_badge(rec),
        )
    console.print(table)

    # Thermochemistry breakdown panel for lowest conformer when thermo terms are present
    if any(v is not None for v in (best.g_hartree, best.h_hartree, best.zpe_hartree)):
        t_grid = Table.grid(padding=(0, 2))
        t_grid.add_column(style="bold")
        t_grid.add_column()
        if best.e_hartree is not None:
            t_grid.add_row("E (Ha):", f"{best.e_hartree:.6f}")
        if best.zpe_hartree is not None:
            t_grid.add_row("ZPE (Ha):", f"{best.zpe_hartree:.6f}")
        if best.h_hartree is not None:
            t_grid.add_row("H (Ha):", f"{best.h_hartree:.6f}")
        if best.s_hartree_per_k is not None:
            t_grid.add_row("S (Ha/K):", f"{best.s_hartree_per_k:.6e}")
        if best.g_hartree is not None:
            t_grid.add_row("G (Ha):", f"{best.g_hartree:.6f}")
        if best.thermo_model:
            t_grid.add_row("Model:", escape_markup(best.thermo_model))
        if best.n_imaginary_modes is not None:
            imag_txt = str(best.n_imaginary_modes)
            if best.max_imaginary_cm is not None and best.n_imaginary_modes > 0:
                imag_txt += f" (max {best.max_imaginary_cm:.1f} cm^-1)"
            t_grid.add_row("Imag Modes:", imag_txt)
        console.print(
            Panel(
                t_grid,
                title=f"[bold]Thermochemistry ({escape_markup(best.name)})[/bold]",
                border_style="cyan",
                padding=(0, 1),
            )
        )


def _render_overview(dataset: SdfDataset) -> None:
    basis_label = "Gibbs (G)" if dataset.basis is EnergyBasis.GIBBS else "Electronic (E)"
    summary = (
        f"[bold]Source:[/bold] [cyan]{escape_markup(str(dataset.source))}[/cyan]   "
        f"[bold]Molecules:[/bold] {dataset.n_molecules}   "
        f"[bold]Conformers:[/bold] {dataset.n_conformers}   "
        f"[bold]Basis:[/bold] {basis_label} @ {dataset.temperature_k:g} K"
    )
    console.print(
        Panel(
            summary, title="[bold]SDF Ensemble Overview[/bold]", border_style="blue", padding=(0, 1)
        )
    )

    e_col = "Min G (Ha)" if dataset.basis is EnergyBasis.GIBBS else "Min E (Ha)"
    table = Table(show_header=True, header_style="bold")
    table.add_column("Molecule", style="cyan")
    table.add_column("Formula")
    table.add_column("Confs", justify="right")
    table.add_column(e_col, justify="right")
    table.add_column("Span (kcal/mol)", justify="right")
    table.add_column("N_eff", justify="right")
    table.add_column("Issues", justify="right")

    for group in dataset.groups:
        n_issues = sum(1 for rec in group.records if rec.is_failed())
        issue_cell = f"[yellow]{n_issues}[/yellow]" if n_issues > 0 else "[dim]0[/dim]"
        table.add_row(
            escape_markup(group.mol_id),
            escape_markup(group.formula),
            str(len(group.records)),
            f"{group.min_energy_hartree:.6f}" if group.min_energy_hartree is not None else "-",
            f"{group.energy_span_kcal_mol:.3f}" if group.energy_span_kcal_mol is not None else "-",
            f"{group.n_eff:.2f}" if group.n_eff is not None else "-",
            issue_cell,
        )

    console.print(table)
    tip = Text.assemble(
        ("Tip: ", "bold dim"),
        ("pass ", "dim"),
        ("--mol <id>", "cyan"),
        (" for conformer Boltzmann breakdown & 2D diagram, or ", "dim"),
        ("-i", "cyan"),
        (" for the interactive TUI.", "dim"),
    )
    console.print(Group(Text(""), tip))


def inspect_command(
    sdf_file: SdfInputFile,
    mol: Annotated[
        str | None,
        typer.Option(
            "--mol",
            metavar="PATTERN",
            help="Filter molecule IDs by exact name or glob pattern (e.g. 'mol_*').",
            rich_help_panel="Filtering & Sorting",
        ),
    ] = None,
    basis: Annotated[
        InspectBasis,
        typer.Option(
            "--basis",
            case_sensitive=False,
            help="Energy basis: auto (Gibbs if complete else electronic), electronic, or gibbs.",
            rich_help_panel="Analysis",
        ),
    ] = InspectBasis.AUTO,
    sort: Annotated[
        InspectSort,
        typer.Option(
            "--sort",
            case_sensitive=False,
            help="Sort conformers within each molecule by: energy, boltzmann, fmax, or index.",
            rich_help_panel="Filtering & Sorting",
        ),
    ] = InspectSort.ENERGY,
    temperature: Annotated[
        float | None,
        typer.Option(
            "-T",
            "--temperature",
            help="Temperature in Kelvin for Boltzmann weights (default: dataset T or 298.15 K).",
            rich_help_panel="Analysis",
        ),
    ] = None,
    top: Annotated[
        int | None,
        typer.Option(
            "--top",
            metavar="N",
            help="Keep at most the top N conformers per molecule.",
            rich_help_panel="Filtering & Sorting",
        ),
    ] = None,
    window: Annotated[
        float | None,
        typer.Option(
            "--window",
            metavar="KCAL",
            help="Keep conformers within this relative energy window (kcal/mol).",
            rich_help_panel="Filtering & Sorting",
        ),
    ] = None,
    boltzmann_cutoff: Annotated[
        float | None,
        typer.Option(
            "--boltzmann-cutoff",
            metavar="P",
            help="Keep lowest-energy conformers until cumulative Boltzmann weight >= P in (0, 1].",
            rich_help_panel="Filtering & Sorting",
        ),
    ] = None,
    converged_only: Annotated[
        bool,
        typer.Option(
            "--converged-only",
            help="Include only geometry-converged conformers.",
            rich_help_panel="Filtering & Sorting",
        ),
    ] = False,
    exclude_ts: Annotated[
        bool,
        typer.Option(
            "--exclude-ts",
            help="Exclude saddle points / transition states.",
            rich_help_panel="Filtering & Sorting",
        ),
    ] = False,
    exclude_stereo_changed: Annotated[
        bool,
        typer.Option(
            "--exclude-stereo-changed",
            help="Exclude conformers whose stereochemistry inverted during optimization.",
            rich_help_panel="Filtering & Sorting",
        ),
    ] = False,
    failed_only: Annotated[
        bool,
        typer.Option(
            "--failed-only",
            help="Show only records with failure, non-convergence, TS, or stereo-change flags.",
            rich_help_panel="Filtering & Sorting",
        ),
    ] = False,
    structure: Annotated[
        bool,
        typer.Option(
            "--structure/--no-structure",
            help="Render a 2D Unicode Braille structure diagram in single-molecule view.",
            rich_help_panel="Display & Export",
        ),
    ] = True,
    export: Annotated[
        Path | None,
        typer.Option(
            "--export",
            metavar="PATH",
            help="Export filtered records to .sdf, .csv, .tsv, or .json.",
            rich_help_panel="Display & Export",
        ),
    ] = None,
    force: ForceOption = False,
    interactive: Annotated[
        bool,
        typer.Option(
            "-i",
            "--interactive",
            help="Open the SDF file in the interactive Textual TUI.",
            rich_help_panel="Display & Export",
        ),
    ] = False,
    json_output: JsonOption = False,
    quiet: QuietOption = False,
    verbose: VerboseOption = False,
) -> None:
    """Inspect SDF conformer ensembles, Boltzmann populations, thermochemistry, and exports."""
    with run_cli_command(
        "inspect",
        verbose=verbose,
        quiet=quiet,
        json_output=json_output,
    ) as ctx:
        if interactive:
            if importlib.util.find_spec("textual") is None:
                raise DependencyError(
                    "The interactive TUI requires 'textual', which is not installed.",
                    package="textual",
                    install_hint="Install: pip install 'Auto3D[tui]'",
                )
            if json_output:
                raise ConfigurationError("Cannot combine '-i/--interactive' with '--json'.")
            if export is not None:
                raise ConfigurationError("Cannot combine '-i/--interactive' with '--export'.")
            if is_stdio_path(sdf_file):
                raise ConfigurationError(
                    "Cannot combine '-i/--interactive' with stdin ('-'); provide an .sdf file path."
                )
            if not sdf_file.exists():
                raise InputValidationError(f"SDF file does not exist: {sdf_file}")
            if not sdf_file.is_file():
                raise InputValidationError(f"SDF path is not a file: {sdf_file}")
            from Auto3D.cli.tui.app import launch_tui

            with restore_stdout():
                launch_tui(sdf_file)
            return

        from Auto3D.domain.analysis import filter_dataset, load_sdf_dataset

        source: Any = read_stdin_input("sdf") if is_stdio_path(sdf_file) else sdf_file

        try:
            dataset = load_sdf_dataset(
                source,
                basis=basis.value,
                temperature_k=temperature,
                compute_rmsd=False,
            )
            filtered = filter_dataset(
                dataset,
                mol_pattern=mol,
                converged_only=converged_only,
                exclude_ts=exclude_ts,
                exclude_stereo_changed=exclude_stereo_changed,
                failed_only=failed_only,
                top_k=top,
                window_kcal_mol=window,
                boltzmann_cutoff=boltzmann_cutoff,
            )
        except ValueError as exc:
            raise ConfigurationError(str(exc)) from exc

        filtered = _sort_dataset(filtered, sort)

        exported_path: Path | None = None
        if export is not None:
            exported_path = _export_dataset(filtered, export, overwrite=force)

        if json_output:
            emit_json(
                {
                    "command": "inspect",
                    "success": True,
                    **filtered.to_dict(),
                    "exported": str(exported_path) if exported_path is not None else None,
                }
            )
            ctx.json_emitted = True
            return

        if quiet:
            return

        for warning_msg in filtered.warnings:
            print_warning(warning_msg)

        if filtered.n_molecules == 0:
            console.print(
                Panel(
                    "[yellow]No conformers matched the specified filters.[/yellow]",
                    title="Inspect",
                    border_style="yellow",
                    padding=(0, 1),
                )
            )
        elif filtered.n_molecules == 1:
            _render_single_group(filtered.groups[0], show_structure=structure)
        else:
            _render_overview(filtered)

        if exported_path is not None:
            print_success(f"Exported {filtered.n_conformers} conformer(s) to {exported_path}")
