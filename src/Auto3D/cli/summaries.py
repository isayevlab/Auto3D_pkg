"""Crisp Rich summary cards for all 5 Auto3D workflow results."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from rich.console import Group, RenderableType
from rich.markup import escape as escape_markup
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from Auto3D.cli.output import console, format_duration
from Auto3D.foundation.constants import HARTREE_TO_KCAL_PER_MOL

if TYPE_CHECKING:
    from Auto3D.io.results import (
        ConformerResult,
        EnergyResult,
        FailedRecord,
        OptimizeResult,
        TautomerResult,
        ThermoResult,
    )

_COMPACT_FAILURE_LIMIT = 5
_VERBOSE_FAILURE_LIMIT = 50


def _format_rate(count: int, elapsed_seconds: float, unit: str) -> str:
    if count <= 0 or elapsed_seconds <= 1e-6:
        return ""
    rate = count / elapsed_seconds
    if rate >= 1.0:
        return f" ({rate:.1f} {unit}/s)"
    return f" ({elapsed_seconds / count:.2f} s/{unit})"


def _energy_stats_text(values_ha: Sequence[float | None]) -> str | None:
    finite = [float(v) for v in values_ha if v is not None and math.isfinite(float(v))]
    if not finite:
        return None
    low = min(finite)
    high = max(finite)
    if len(finite) == 1:
        return f"{low:.6f} Ha"
    spread_kcal = (high - low) * HARTREE_TO_KCAL_PER_MOL
    return f"min {low:.6f} Ha  |  max {high:.6f} Ha  (spread {spread_kcal:.2f} kcal/mol)"


def _inspect_tip(output_path: Path | None) -> Text | None:
    if output_path is None:
        return None
    return Text.assemble(
        ("Tip: ", "bold dim"),
        ("run '", "dim"),
        (f"auto3d inspect {output_path}", "cyan"),
        ("' to explore conformers & Boltzmann weights (add ", "dim"),
        ("-i", "cyan"),
        (" for TUI).", "dim"),
    )


def _failure_table(failures: Sequence[FailedRecord], *, verbose: bool) -> RenderableType | None:
    if not failures:
        return None
    limit = _VERBOSE_FAILURE_LIMIT if verbose else _COMPACT_FAILURE_LIMIT
    table = Table(show_header=True, header_style="bold yellow", box=None, pad_edge=False)
    table.add_column("Record", style="cyan")
    table.add_column("Stage", style="dim")
    table.add_column("Reason")
    for item in failures[:limit]:
        table.add_row(
            escape_markup(item.id),
            escape_markup(item.stage),
            escape_markup(item.reason),
        )
    parts: list[RenderableType] = [table]
    if len(failures) > limit:
        remaining = len(failures) - limit
        hint = " (pass -v/--verbose to show more)" if not verbose else ""
        parts.append(Text(f"... and {remaining} more failed record(s){hint}.", style="dim"))
    return Group(*parts)


def _append_job_rows(stats: Table, job_dir: Path | None, *, has_failures: bool) -> None:
    if job_dir is None:
        return
    if has_failures or job_dir.exists():
        stats.add_row("Job Dir:", f"[dim]{escape_markup(str(job_dir))}[/dim]")
        log_path = job_dir / "Auto3D.log"
        if log_path.is_file():
            stats.add_row("Run Log:", f"[dim]{escape_markup(str(log_path))}[/dim]")


def _render_card(
    *,
    title: str,
    stats: Table,
    ok: bool,
    output_path: Path | None,
    failures: Sequence[FailedRecord],
    verbose: bool,
) -> None:
    border = "green" if ok else "yellow"
    title_style = "bold green" if ok else "bold yellow"
    body_parts: list[RenderableType] = [stats]

    fail_block = _failure_table(failures, verbose=verbose)
    if fail_block is not None:
        body_parts.append(Text(""))
        body_parts.append(Text(f"Failures ({len(failures)}):", style="bold yellow"))
        body_parts.append(fail_block)

    tip = _inspect_tip(output_path)
    if tip is not None:
        body_parts.append(Text(""))
        body_parts.append(tip)

    console.print(
        Panel(
            Group(*body_parts),
            title=f"[{title_style}]{escape_markup(title)}[/{title_style}]",
            border_style=border,
            padding=(0, 1),
        )
    )


def print_conformer_summary(result: ConformerResult, *, verbose: bool = False) -> None:
    """Render a summary card for a :class:`ConformerResult`."""
    n_fail = len(result.failures)
    stats = Table.grid(padding=(0, 2))
    stats.add_column(style="bold")
    stats.add_column()

    mol_text = f"[green]{result.n_molecules}[/green] succeeded"
    if n_fail > 0:
        mol_text += f"  |  [red]{n_fail}[/red] failed"
    stats.add_row("Molecules:", mol_text)
    stats.add_row("Conformers:", f"{result.n_conformers} selected")
    if result.potential:
        stats.add_row("Potential:", escape_markup(result.potential))
    if result.molecules is not None and result.molecules:
        e_text = _energy_stats_text(result.energies())
        if e_text is not None:
            stats.add_row("E (Ha):", e_text)
    output_label = str(result.output_path) if result.output_path is not None else "in-memory"
    stats.add_row("Output:", f"[cyan]{escape_markup(output_label)}[/cyan]")
    rate = _format_rate(result.n_molecules, result.elapsed_seconds, "mol")
    stats.add_row("Time:", f"{format_duration(result.elapsed_seconds)}{rate}")
    _append_job_rows(stats, result.job_dir, has_failures=n_fail > 0)

    _render_card(
        title="Conformer Generation Results",
        stats=stats,
        ok=(n_fail == 0 and result.n_molecules > 0),
        output_path=result.output_path,
        failures=result.failures,
        verbose=verbose,
    )


def print_energy_summary(result: EnergyResult, *, verbose: bool = False) -> None:
    """Render a summary card for an :class:`EnergyResult`."""
    n_ok = len(result.molecules)
    n_fail = len(result.failures)
    stats = Table.grid(padding=(0, 2))
    stats.add_column(style="bold")
    stats.add_column()

    count_text = f"[green]{n_ok}[/green] evaluated"
    if n_fail > 0:
        count_text += f"  |  [yellow]{n_fail}[/yellow] skipped"
    stats.add_row("Structures:", count_text)
    if result.potential:
        stats.add_row("Potential:", escape_markup(result.potential))
    e_text = _energy_stats_text(result.energies_hartree)
    if e_text is not None:
        stats.add_row("E (Ha):", e_text)
    output_label = str(result.output_path) if result.output_path is not None else "in-memory"
    stats.add_row("Output:", f"[cyan]{escape_markup(output_label)}[/cyan]")
    rate = _format_rate(n_ok, result.elapsed_seconds, "struct")
    stats.add_row("Time:", f"{format_duration(result.elapsed_seconds)}{rate}")

    _render_card(
        title="Single-Point Energy Results",
        stats=stats,
        ok=(n_fail == 0 and n_ok > 0),
        output_path=result.output_path,
        failures=result.failures,
        verbose=verbose,
    )


def print_optimize_summary(result: OptimizeResult, *, verbose: bool = False) -> None:
    """Render a summary card for an :class:`OptimizeResult`."""
    n_total = len(result.molecules)
    n_fail = len(result.failures)
    stats = Table.grid(padding=(0, 2))
    stats.add_column(style="bold")
    stats.add_column()

    status_text = f"[green]{result.n_converged}[/green]/{n_total} conv."
    if result.n_failed > 0:
        status_text += f"  |  [red]{result.n_failed}[/red] not conv."
    n_skipped = max(0, n_fail - result.n_failed)
    if n_skipped > 0:
        status_text += f"  |  [yellow]{n_skipped}[/yellow] skipped"
    stats.add_row("Optimization:", status_text)
    if result.potential:
        stats.add_row("Potential:", escape_markup(result.potential))
    if result.molecules:
        e_text = _energy_stats_text(result.energies_hartree)
        if e_text is not None:
            stats.add_row("E (Ha):", e_text)
        finite_fmax = [f for f in result.fmax_ev_a if f is not None and math.isfinite(f)]
        if finite_fmax:
            stats.add_row(
                "Final Fmax:",
                f"min {min(finite_fmax):.4e}  |  max {max(finite_fmax):.4e} eV/A",
            )
    output_label = str(result.output_path) if result.output_path is not None else "in-memory"
    stats.add_row("Output:", f"[cyan]{escape_markup(output_label)}[/cyan]")
    rate = _format_rate(n_total, result.elapsed_seconds, "struct")
    stats.add_row("Time:", f"{format_duration(result.elapsed_seconds)}{rate}")

    _render_card(
        title="Geometry Optimization Results",
        stats=stats,
        ok=(n_fail == 0 and result.n_converged > 0),
        output_path=result.output_path,
        failures=result.failures,
        verbose=verbose,
    )


def print_thermo_summary(result: ThermoResult, *, verbose: bool = False) -> None:
    """Render a summary card for a :class:`ThermoResult`."""
    n_fail = len(result.failures)
    stats = Table.grid(padding=(0, 2))
    stats.add_column(style="bold")
    stats.add_column()

    status_parts = [f"[green]{result.n_succeeded}[/green] succeeded"]
    if result.n_transition_states > 0:
        status_parts.append(f"[yellow]{result.n_transition_states}[/yellow] transition state(s)")
    non_ts_failed = max(0, result.n_failed - result.n_transition_states)
    if non_ts_failed > 0:
        status_parts.append(f"[red]{non_ts_failed}[/red] failed")
    n_skipped = max(0, n_fail - result.n_failed)
    if n_skipped > 0:
        status_parts.append(f"[yellow]{n_skipped}[/yellow] skipped")
    stats.add_row("Thermochemistry:", "  |  ".join(status_parts))
    temp_str = (
        f"at {result.temperature_k:g} K"
        if result.temperature_k is not None and math.isfinite(result.temperature_k)
        else "(per-molecule T)"
    )
    stats.add_row(
        "Model:",
        f"{escape_markup(result.model)} {temp_str}",
    )
    if result.potential:
        stats.add_row("Potential:", escape_markup(result.potential))
    if result.molecules or result.records:
        g_text = _energy_stats_text(result.gibbs_hartree)
        if g_text is not None:
            stats.add_row("G (Ha):", g_text)
    output_label = str(result.output_path) if result.output_path is not None else "in-memory"
    stats.add_row("Output:", f"[cyan]{escape_markup(output_label)}[/cyan]")
    rate = _format_rate(len(result.molecules), result.elapsed_seconds, "struct")
    stats.add_row("Time:", f"{format_duration(result.elapsed_seconds)}{rate}")

    _render_card(
        title="Thermochemistry Results",
        stats=stats,
        ok=(n_fail == 0 and result.n_succeeded > 0),
        output_path=result.output_path,
        failures=result.failures,
        verbose=verbose,
    )


def print_tautomer_summary(result: TautomerResult, *, verbose: bool = False) -> None:
    """Render a summary card for a :class:`TautomerResult`."""
    n_fail = len(result.failures)
    stats = Table.grid(padding=(0, 2))
    stats.add_column(style="bold")
    stats.add_column()

    mol_text = f"[green]{result.n_molecules}[/green] succeeded"
    if n_fail > 0:
        mol_text += f"  |  [red]{n_fail}[/red] failed"
    stats.add_row("Molecules:", mol_text)
    stats.add_row("Tautomers:", f"{result.n_tautomers} selected")
    if result.potential:
        stats.add_row("Potential:", escape_markup(result.potential))
    if result.molecules:
        e_text = _energy_stats_text(result.energies())
        if e_text is not None:
            stats.add_row("E (Ha):", e_text)
    output_label = str(result.output_path) if result.output_path is not None else "in-memory"
    stats.add_row("Output:", f"[cyan]{escape_markup(output_label)}[/cyan]")
    rate = _format_rate(result.n_molecules, result.elapsed_seconds, "mol")
    stats.add_row("Time:", f"{format_duration(result.elapsed_seconds)}{rate}")
    _append_job_rows(stats, result.job_dir, has_failures=n_fail > 0)

    _render_card(
        title="Tautomer Results",
        stats=stats,
        ok=(n_fail == 0 and result.n_molecules > 0),
        output_path=result.output_path,
        failures=result.failures,
        verbose=verbose,
    )


__all__ = [
    "print_conformer_summary",
    "print_energy_summary",
    "print_optimize_summary",
    "print_tautomer_summary",
    "print_thermo_summary",
]
