"""Honest no-percentage live optimization status display rendered on ``error_console``."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

from rich.panel import Panel
from rich.table import Table

if TYPE_CHECKING:
    from Auto3D.io.results import ProgressEvent


class OptimizationDisplay:
    """Live summary of the optimizer batch(es) currently in flight.

    Deliberately renders no progress bar or percentage because total conformer
    count is unknown while isomer enumeration streams chunks concurrently.
    Completed chunks (``active == 0``) are evicted as newer chunks report so
    high step counts from finished chunks never pin ``step``.
    """

    def __init__(self, total_structures: int = 0) -> None:
        self.total: int = total_structures
        self.converged: int = 0
        self.active: int = total_structures
        self.dropped: int = 0
        self.step: int = 0
        self._jobs: dict[int, ProgressEvent] = {}

    def update(self, event: ProgressEvent) -> None:
        """Record ``event``, evicting any previously completed chunks before aggregating."""
        finished = [jid for jid, ev in self._jobs.items() if ev.active == 0 and jid != event.job]
        for jid in finished:
            del self._jobs[jid]
        self._jobs[event.job] = event
        self.update_from_jobs(self._jobs)

    def update_from_jobs(self, jobs: Mapping[int, ProgressEvent]) -> None:
        """Aggregate in-flight worker snapshots (preferring chunks with ``active > 0``)."""
        if not jobs:
            return
        active_jobs = [ev for ev in jobs.values() if ev.active > 0]
        in_flight = active_jobs if active_jobs else list(jobs.values())
        self.total = sum(ev.total for ev in in_flight)
        self.converged = sum(ev.converged for ev in in_flight)
        self.dropped = sum(ev.dropped for ev in in_flight)
        self.active = sum(ev.active for ev in in_flight)
        self.step = max((ev.step for ev in in_flight), default=0)

    def as_stats(self) -> dict[str, int]:
        """Return the current batch counters as a JSON-serializable dict."""
        return {
            "total": self.total,
            "converged": self.converged,
            "active": self.active,
            "dropped": self.dropped,
            "step": self.step,
        }

    def make_panel(self) -> Panel:
        """Build a Rich panel displaying converged, active, dropped, and current step."""
        stats = Table.grid(padding=(0, 3))
        stats.add_row(
            "[green]Converged[/green]",
            f"[green]{self.converged}[/green]",
            "[yellow]Active[/yellow]",
            f"[yellow]{self.active}[/yellow]",
            "[red]Dropped[/red]",
            f"[red]{self.dropped}[/red]",
        )

        content = Table.grid()
        content.add_row(stats)
        content.add_row(f"\n[dim]{self.total} structures in this batch, step {self.step}[/dim]")

        return Panel(
            content,
            title="[bold]Optimizing (current batch)[/bold]",
            border_style="blue",
        )
