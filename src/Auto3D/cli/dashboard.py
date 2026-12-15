"""Rich Live responsive run dashboard and plain throttled progress reporter."""

from __future__ import annotations

import contextlib
import threading
import time
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, Final

from rich.console import Console, ConsoleOptions, Group, RenderableType, RenderResult
from rich.markup import escape as escape_markup
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from Auto3D.cli.output import error_console, format_duration
from Auto3D.cli.ui_mode import UiMode, capture_logs_for_dashboard
from Auto3D.foundation.events import (
    AdvisoryEvent,
    EventSink,
    ItemProgressEvent,
    ProgressEvent,
    RunEvent,
    RunStartedEvent,
    StageEvent,
    StageId,
    StageStatus,
    WorkerStatusEvent,
)

_SPINNER_FRAMES: Final[tuple[str, ...]] = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")
_RESPONSIVE_SPLIT_WIDTH: Final[int] = 88
_MAX_ADVISORIES: Final[int] = 5

_STAGE_LABELS: Final[dict[StageId, str]] = {
    StageId.PREFLIGHT: "Preflight",
    StageId.PLAN: "Plan",
    StageId.TAUTOMERS: "Tautomers",
    StageId.ISOMERS: "Isomers",
    StageId.MODEL_LOAD: "Load Potential",
    StageId.OPTIMIZE: "Optimize",
    StageId.ENERGY: "Energy",
    StageId.THERMO: "Thermo",
    StageId.RANK: "Rank & Dedup",
    StageId.FINALIZE: "Finalize",
}


def _stage_label(stage: StageId) -> str:
    return _STAGE_LABELS.get(stage, stage.value.replace("_", " ").title())


def _auto3d_version() -> str:
    import Auto3D

    return str(Auto3D.__version__)


@dataclass
class _StageState:
    stage: StageId
    status: StageStatus = StageStatus.PENDING
    started_at: float | None = None
    elapsed_seconds: float | None = None
    completed: int = 0
    total: int | None = None
    detail: str = ""
    running_jobs: set[int] = field(default_factory=set)
    completed_jobs: set[int] = field(default_factory=set)
    failed_jobs: set[int] = field(default_factory=set)


class RunDashboard:
    """Responsive Rich Live telemetry dashboard consuming typed :data:`RunEvent`s."""

    def __init__(
        self,
        *,
        command: str = "run",
        input_label: str = "",
        potential: str = "",
    ) -> None:
        self._lock = threading.Lock()
        self._started = time.monotonic()
        self._command = command
        self._input_label = input_label
        self._potential = potential
        self._devices: tuple[str, ...] = ()
        self._memory_gb: int | None = None
        self._memory_source: str = ""
        self._n_inputs: int | None = None
        self._n_chunks: int | None = None
        self._batch_atoms: int | None = None
        self._selection: str = ""

        self._stages: dict[StageId, _StageState] = {}
        self._progress_jobs: dict[int, ProgressEvent] = {}
        self._job_step_origin: dict[int, tuple[float, int]] = {}
        self._workers: dict[str, WorkerStatusEvent] = {}
        self._item_progress: ItemProgressEvent | None = None
        self._item_started_at: float | None = None
        self._advisories: deque[AdvisoryEvent] = deque(maxlen=_MAX_ADVISORIES)
        self._total_advisories: int = 0

    def _ensure_stage(self, stage: StageId) -> _StageState:
        state = self._stages.get(stage)
        if state is None:
            state = _StageState(stage=stage)
            self._stages[stage] = state
        return state

    def on_event(self, event: RunEvent) -> None:
        """Ingest any :data:`RunEvent` in a thread-safe manner."""
        now = time.monotonic()
        with self._lock:
            if isinstance(event, RunStartedEvent):
                self._handle_run_started(event)
            elif isinstance(event, StageEvent):
                self._handle_stage(event, now)
            elif isinstance(event, ProgressEvent):
                self._handle_progress(event, now)
            elif isinstance(event, ItemProgressEvent):
                self._handle_item_progress(event, now)
            elif isinstance(event, WorkerStatusEvent):
                self._workers[event.worker_id] = event
            elif isinstance(event, AdvisoryEvent):
                self._advisories.append(event)
                self._total_advisories += 1

    def _handle_run_started(self, event: RunStartedEvent) -> None:
        if event.command:
            self._command = event.command
        if event.input_label:
            self._input_label = event.input_label
        if event.potential:
            self._potential = event.potential
        if event.devices:
            self._devices = event.devices
        if event.memory_gb is not None:
            self._memory_gb = event.memory_gb
        if event.memory_source:
            self._memory_source = event.memory_source
        if event.n_inputs is not None:
            self._n_inputs = event.n_inputs
        if event.n_chunks is not None:
            self._n_chunks = event.n_chunks
        if event.batch_atoms is not None:
            self._batch_atoms = event.batch_atoms
        if event.selection:
            self._selection = event.selection

        if event.stages:
            ordered: dict[StageId, _StageState] = {}
            for stage in event.stages:
                ordered[stage] = self._stages.get(stage, _StageState(stage=stage))
            for stage, state in self._stages.items():
                if stage not in ordered:
                    ordered[stage] = state
            self._stages = ordered

    def _handle_stage(self, event: StageEvent, now: float) -> None:
        state = self._ensure_stage(event.stage)
        chunked = event.job > 0 and self._n_chunks is not None and self._n_chunks > 1

        if chunked:
            assert self._n_chunks is not None
            state.total = self._n_chunks
            if event.status is StageStatus.RUNNING:
                state.running_jobs.add(event.job)
                if state.started_at is None:
                    state.started_at = now
                state.status = StageStatus.RUNNING
            elif event.status is StageStatus.COMPLETED:
                state.running_jobs.discard(event.job)
                state.failed_jobs.discard(event.job)
                state.completed_jobs.add(event.job)
                n_done = len(state.completed_jobs | state.failed_jobs)
                state.completed = n_done
                if n_done >= self._n_chunks and not state.running_jobs:
                    state.status = (
                        StageStatus.FAILED if state.failed_jobs else StageStatus.COMPLETED
                    )
                    if state.started_at is not None:
                        state.elapsed_seconds = now - state.started_at
                else:
                    state.status = StageStatus.RUNNING
            elif event.status is StageStatus.FAILED:
                state.running_jobs.discard(event.job)
                state.completed_jobs.discard(event.job)
                state.failed_jobs.add(event.job)
                n_done = len(state.completed_jobs | state.failed_jobs)
                state.completed = n_done
                if n_done >= self._n_chunks and not state.running_jobs:
                    state.status = StageStatus.FAILED
                    if state.started_at is not None:
                        state.elapsed_seconds = now - state.started_at
                else:
                    state.status = StageStatus.RUNNING
            elif event.status is StageStatus.SKIPPED:
                state.running_jobs.discard(event.job)
                state.failed_jobs.discard(event.job)
                state.completed_jobs.add(event.job)
                n_done = len(state.completed_jobs | state.failed_jobs)
                state.completed = n_done
                if n_done >= self._n_chunks and not state.running_jobs:
                    state.status = StageStatus.FAILED if state.failed_jobs else StageStatus.SKIPPED
                    if state.started_at is not None:
                        state.elapsed_seconds = now - state.started_at
                else:
                    state.status = StageStatus.RUNNING
            if event.detail:
                state.detail = event.detail
            return

        if event.status is StageStatus.RUNNING:
            state.status = StageStatus.RUNNING
            if state.started_at is None:
                state.started_at = now
        else:
            state.status = event.status
            if event.elapsed_seconds is not None:
                state.elapsed_seconds = event.elapsed_seconds
            elif state.started_at is not None and event.status in (
                StageStatus.COMPLETED,
                StageStatus.FAILED,
            ):
                state.elapsed_seconds = now - state.started_at

        if event.completed:
            state.completed = event.completed
        if event.total is not None:
            state.total = event.total
        if event.detail:
            state.detail = event.detail

    def _handle_progress(self, event: ProgressEvent, now: float) -> None:
        finished = [
            jid for jid, ev in self._progress_jobs.items() if ev.active == 0 and jid != event.job
        ]
        for jid in finished:
            del self._progress_jobs[jid]
            self._job_step_origin.pop(jid, None)

        prev = self._progress_jobs.get(event.job)
        if prev is None or event.step < prev.step or event.bucket != prev.bucket:
            self._job_step_origin[event.job] = (now, event.step)
        self._progress_jobs[event.job] = event

        if event.stage == StageId.OPTIMIZE.value:
            opt_state = self._ensure_stage(StageId.OPTIMIZE)
            if opt_state.status is StageStatus.PENDING:
                opt_state.status = StageStatus.RUNNING
                opt_state.started_at = now

    def _handle_item_progress(self, event: ItemProgressEvent, now: float) -> None:
        if self._item_progress is None or self._item_progress.stage != event.stage:
            self._item_started_at = now
        self._item_progress = event

        state = self._ensure_stage(event.stage)
        if state.status is StageStatus.PENDING:
            state.status = StageStatus.RUNNING
            state.started_at = now
        state.completed = event.completed
        state.total = event.total
        if event.detail:
            state.detail = event.detail

    def as_stats(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot of active telemetry for interrupt/signal reports."""
        with self._lock:
            if self._progress_jobs:
                active_jobs = [ev for ev in self._progress_jobs.values() if ev.active > 0]
                in_flight = active_jobs if active_jobs else list(self._progress_jobs.values())
                return {
                    "total": sum(ev.total for ev in in_flight),
                    "converged": sum(ev.converged for ev in in_flight),
                    "active": sum(ev.active for ev in in_flight),
                    "dropped": sum(ev.dropped for ev in in_flight),
                    "non_finite": sum(ev.non_finite for ev in in_flight),
                    "step": max((ev.step for ev in in_flight), default=0),
                }
            if self._item_progress is not None:
                ev = self._item_progress
                return {
                    "stage": ev.stage.value,
                    "completed": ev.completed,
                    "total": ev.total,
                    "succeeded": ev.succeeded,
                    "failed": ev.failed,
                    "skipped": ev.skipped,
                    "n_transition_states": ev.n_transition_states,
                }
            return {}

    def _render_header(self, now: float) -> Panel:
        elapsed = format_duration(now - self._started)
        title_parts = [f"[bold cyan]Auto3D {escape_markup(_auto3d_version())}[/bold cyan]"]
        if self._command:
            title_parts.append(f"[bold]{escape_markup(self._command)}[/bold]")
        if self._input_label:
            title_parts.append(f"[cyan]{escape_markup(self._input_label)}[/cyan]")

        meta_parts: list[str] = []
        if self._potential:
            meta_parts.append(f"[bold]Potential:[/bold] {escape_markup(self._potential)}")
        if self._devices:
            dev_text = ", ".join(self._devices)
            if self._memory_gb is not None:
                dev_text += f" ({self._memory_gb} GB)"
            meta_parts.append(f"[bold]Devices:[/bold] {escape_markup(dev_text)}")
        if self._selection:
            meta_parts.append(f"[bold]Selection:[/bold] {escape_markup(self._selection)}")
        if self._n_inputs is not None:
            inp_text = f"{self._n_inputs} mol"
            if self._n_chunks is not None and self._n_chunks > 1:
                inp_text += f" / {self._n_chunks} chunks"
            meta_parts.append(f"[bold]Inputs:[/bold] {escape_markup(inp_text)}")
        meta_parts.append(f"[bold]Elapsed:[/bold] [cyan]{elapsed}[/cyan]")

        body = Table.grid(expand=True)
        body.add_row(" · ".join(title_parts))
        body.add_row("  |  ".join(meta_parts))
        return Panel(body, border_style="blue", padding=(0, 1))

    def _render_stages_panel(self, now: float) -> Panel:
        spinner = _SPINNER_FRAMES[int((now - self._started) * 10) % len(_SPINNER_FRAMES)]
        table = Table.grid(expand=True, padding=(0, 1))
        table.add_column(width=2, no_wrap=True)
        table.add_column(ratio=2)
        table.add_column(ratio=3)
        table.add_column(justify="right", style="dim", no_wrap=True)

        if not self._stages:
            table.add_row(f"[cyan]{spinner}[/cyan]", "Starting", "[dim]initializing...[/dim]", "")
        else:
            for state in self._stages.values():
                if state.status is StageStatus.COMPLETED:
                    glyph = "[green]✓[/green]"
                    name_style = "green"
                elif state.status is StageStatus.RUNNING:
                    glyph = f"[cyan]{spinner}[/cyan]"
                    name_style = "bold cyan"
                elif state.status is StageStatus.FAILED:
                    glyph = "[red]✗[/red]"
                    name_style = "bold red"
                elif state.status is StageStatus.SKIPPED:
                    glyph = "[dim]–[/dim]"
                    name_style = "dim"
                else:
                    glyph = "[dim]·[/dim]"
                    name_style = "dim"

                progress_text = self._format_stage_progress(state, now)
                dur_text = self._format_stage_elapsed(state, now)
                table.add_row(
                    glyph,
                    f"[{name_style}]{escape_markup(_stage_label(state.stage))}[/{name_style}]",
                    progress_text,
                    dur_text,
                )

        return Panel(
            table, title="[bold]Pipeline Stages[/bold]", border_style="cyan", padding=(0, 1)
        )

    def _format_stage_progress(self, state: _StageState, now: float) -> str:
        # Honest progress: chunk count for chunked stages, item count + ETA for item stages.
        if (
            self._item_progress is not None
            and self._item_progress.stage is state.stage
            and self._item_progress.total > 0
        ):
            ev = self._item_progress
            text = f"{ev.completed}/{ev.total} items"
            if (
                state.status is StageStatus.RUNNING
                and ev.completed > 0
                and ev.completed < ev.total
                and self._item_started_at is not None
            ):
                elapsed = now - self._item_started_at
                if elapsed > 0.25:
                    rate = ev.completed / elapsed
                    if rate > 0.0:
                        eta = (ev.total - ev.completed) / rate
                        text += f" · ETA {format_duration(eta)}"
            return f"[dim]{escape_markup(text)}[/dim]"

        if state.completed_jobs or state.failed_jobs or state.running_jobs:
            total_chunks = state.total or self._n_chunks or 0
            if total_chunks > 0:
                n_done = len(state.completed_jobs | state.failed_jobs)
                if state.failed_jobs:
                    return f"[dim]{n_done}/{total_chunks} chunks ({len(state.failed_jobs)} failed)[/dim]"
                return f"[dim]{n_done}/{total_chunks} chunks[/dim]"

        if state.detail:
            return f"[dim]{escape_markup(state.detail[:44])}[/dim]"
        if state.status is StageStatus.RUNNING:
            return "[dim]running...[/dim]"
        return ""

    def _format_stage_elapsed(self, state: _StageState, now: float) -> str:
        if state.elapsed_seconds is not None:
            return format_duration(state.elapsed_seconds)
        if state.status is StageStatus.RUNNING and state.started_at is not None:
            return format_duration(now - state.started_at)
        return ""

    def _render_telemetry_panel(self, now: float) -> Panel:
        if self._progress_jobs:
            return self._render_optimization_panel(now)
        if self._item_progress is not None:
            return self._render_item_panel(now)
        if self._workers:
            return self._render_workers_panel()
        return Panel(
            Text("Waiting for worker telemetry...", style="dim"),
            title="[bold]Active Telemetry[/bold]",
            border_style="blue",
            padding=(0, 1),
        )

    def _render_optimization_panel(self, now: float) -> Panel:
        table = Table(show_header=True, header_style="bold", box=None, expand=True, pad_edge=False)
        table.add_column("Dev", style="cyan", no_wrap=True)
        table.add_column("Bkt", justify="right", no_wrap=True)
        table.add_column("Step", justify="right", no_wrap=True)
        table.add_column("Conv", justify="right", style="green", no_wrap=True)
        table.add_column("Act", justify="right", style="yellow", no_wrap=True)
        table.add_column("Drop", justify="right", style="red", no_wrap=True)
        table.add_column("NaN", justify="right", no_wrap=True)
        table.add_column("Med Fmax", justify="right", no_wrap=True)

        total_rate = 0.0
        for jid in sorted(self._progress_jobs):
            ev = self._progress_jobs[jid]
            dev_label = ev.device or (f"job{ev.job}" if ev.job > 0 else "local")
            bkt_label = f"{ev.bucket}/{ev.n_buckets}" if ev.n_buckets > 0 else "-"
            step_label = f"{ev.step}/{ev.max_steps}" if ev.max_steps > 0 else str(ev.step)
            nf_cell = f"[red]{ev.non_finite}[/red]" if ev.non_finite > 0 else "[dim]0[/dim]"
            fmax_cell = f"{ev.median_fmax:.4f}" if ev.median_fmax is not None else "-"
            table.add_row(
                escape_markup(dev_label),
                bkt_label,
                step_label,
                str(ev.converged),
                str(ev.active),
                str(ev.dropped),
                nf_cell,
                fmax_cell,
            )
            origin = self._job_step_origin.get(jid)
            if origin is not None:
                dt = now - origin[0]
                dsteps = ev.step - origin[1]
                if dt > 0.25 and dsteps > 0:
                    total_rate += dsteps / dt

        footer_parts: list[str] = []
        if total_rate > 0.0:
            footer_parts.append(f"{total_rate:.1f} steps/s")
        footer_parts.append("Fmax in eV/A")
        if self._batch_atoms is not None:
            footer_parts.append(f"batch={self._batch_atoms} atoms")

        body = Group(table, Text(" · ".join(footer_parts), style="dim"))
        return Panel(
            body,
            title="[bold]Batch Optimization (in flight)[/bold]",
            border_style="blue",
            padding=(0, 1),
        )

    def _render_item_panel(self, now: float) -> Panel:
        assert self._item_progress is not None
        ev = self._item_progress
        grid = Table.grid(padding=(0, 2))
        grid.add_column(style="bold")
        grid.add_column()

        if ev.current_id:
            grid.add_row("Item:", f"[cyan]{escape_markup(ev.current_id)}[/cyan]")
        if ev.detail:
            grid.add_row("Sub-stage:", escape_markup(ev.detail))
        grid.add_row("Progress:", f"{ev.completed}/{ev.total}")

        counts = [
            f"[green]{ev.succeeded} ok[/green]",
            f"[red]{ev.failed} fail[/red]" if ev.failed > 0 else "[dim]0 fail[/dim]",
        ]
        if ev.n_transition_states > 0:
            counts.append(f"[yellow]{ev.n_transition_states} TS[/yellow]")
        if ev.skipped > 0:
            counts.append(f"[dim]{ev.skipped} skip[/dim]")
        grid.add_row("Counts:", "  ".join(counts))

        if self._item_started_at is not None and ev.completed > 0:
            elapsed = now - self._item_started_at
            if elapsed > 0.1:
                rate = ev.completed / elapsed
                rate_str = (
                    f"{rate:.2f} items/s" if rate >= 1.0 else f"{elapsed / ev.completed:.2f} s/item"
                )
                if ev.completed < ev.total and rate > 0.0:
                    eta = (ev.total - ev.completed) / rate
                    rate_str += f" · ETA {format_duration(eta)}"
                grid.add_row("Throughput:", f"[dim]{rate_str}[/dim]")

        title = f"[bold]{escape_markup(_stage_label(ev.stage))} Telemetry[/bold]"
        return Panel(grid, title=title, border_style="blue", padding=(0, 1))

    def _render_workers_panel(self) -> Panel:
        table = Table(show_header=True, header_style="bold", box=None, expand=True, pad_edge=False)
        table.add_column("Worker", style="cyan")
        table.add_column("Device")
        table.add_column("State")
        table.add_column("Detail", style="dim")
        for wid in sorted(self._workers):
            w = self._workers[wid]
            table.add_row(
                escape_markup(w.worker_id),
                escape_markup(w.device),
                escape_markup(w.state),
                escape_markup(w.detail[:32]),
            )
        return Panel(
            table, title="[bold]Active Workers[/bold]", border_style="blue", padding=(0, 1)
        )

    def _render_advisories_panel(self) -> Panel | None:
        if not self._advisories:
            return None
        lines: list[str] = []
        for adv in self._advisories:
            lvl = adv.level.upper()
            style = (
                "red"
                if lvl in ("ERROR", "CRITICAL")
                else ("yellow" if lvl == "WARNING" else "cyan")
            )
            lines.append(f"[{style}]{escape_markup(lvl)}[/{style}] {escape_markup(adv.message)}")
        badge = (
            f"showing last {len(self._advisories)} of {self._total_advisories}"
            if self._total_advisories > len(self._advisories)
            else str(self._total_advisories)
        )
        return Panel(
            "\n".join(lines),
            title=f"[yellow]Advisories ({badge})[/yellow]",
            border_style="yellow",
            padding=(0, 1),
        )

    def render(self, *, width: int | None = None) -> RenderableType:
        """Build the responsive dashboard renderable for ``width`` columns."""
        now = time.monotonic()
        effective_width = error_console.size.width if width is None else width
        with self._lock:
            header = self._render_header(now)
            left = self._render_stages_panel(now)
            right = self._render_telemetry_panel(now)
            advisories = self._render_advisories_panel()

        parts: list[RenderableType] = [header]
        if effective_width >= _RESPONSIVE_SPLIT_WIDTH:
            grid = Table.grid(expand=True, padding=(0, 1))
            grid.add_column(ratio=2)
            grid.add_column(ratio=3)
            grid.add_row(left, right)
            parts.append(grid)
        else:
            parts.append(left)
            parts.append(right)

        if advisories is not None:
            parts.append(advisories)
        return Group(*parts)

    def __rich__(self) -> RenderableType:
        return self.render(width=error_console.size.width)

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        del console
        yield self.render(width=options.max_width)


class PlainProgressReporter:
    """Single-line throttled progress reporter for non-TTY / CI / SLURM / ``--progress off``."""

    def __init__(self, *, min_interval_s: float = 5.0) -> None:
        self._lock = threading.Lock()
        self._min_interval_s = max(0.0, float(min_interval_s))
        self._last_progress_ts: float = float("-inf")
        self._last_item_ts: float = float("-inf")

    def on_event(self, event: RunEvent) -> None:
        """Emit concise, un-animated status milestones to ``error_console``."""
        now = time.monotonic()
        with self._lock:
            if isinstance(event, RunStartedEvent):
                devs = ", ".join(event.devices) if event.devices else "auto"
                parts = [
                    f"Auto3D {_auto3d_version()}",
                    event.command,
                    f"input={event.input_label}",
                    f"potential={event.potential}",
                    f"devices={devs}",
                ]
                if event.selection:
                    parts.append(f"selection={event.selection}")
                error_console.print(Text(" | ".join(parts)))
                return

            if isinstance(event, StageEvent):
                label = _stage_label(event.stage)
                job_tag = f" [job {event.job}]" if event.job > 0 else ""
                detail = f" ({event.detail})" if event.detail else ""
                dur = (
                    f" in {format_duration(event.elapsed_seconds)}"
                    if event.elapsed_seconds is not None
                    else ""
                )
                error_console.print(
                    Text(f"[{event.status.value.upper()}] {label}{job_tag}{detail}{dur}")
                )
                return

            if isinstance(event, ProgressEvent):
                done = event.active == 0
                if not done and (now - self._last_progress_ts) < self._min_interval_s:
                    return
                self._last_progress_ts = now
                dev = f" [{event.device}]" if event.device else ""
                bkt = f" bucket {event.bucket}/{event.n_buckets}" if event.n_buckets > 0 else ""
                fmax = (
                    f" med_fmax={event.median_fmax:.4f} eV/A"
                    if event.median_fmax is not None
                    else ""
                )
                error_console.print(
                    Text(
                        f"Optimize{dev}{bkt}: step {event.step} | "
                        f"conv={event.converged} active={event.active} "
                        f"drop={event.dropped} nan={event.non_finite}{fmax}"
                    )
                )
                return

            if isinstance(event, ItemProgressEvent):
                done = event.total > 0 and event.completed >= event.total
                if not done and (now - self._last_item_ts) < self._min_interval_s:
                    return
                self._last_item_ts = now
                label = _stage_label(event.stage)
                extra = f" ts={event.n_transition_states}" if event.n_transition_states > 0 else ""
                detail = f" ({event.detail})" if event.detail else ""
                error_console.print(
                    Text(
                        f"{label}: {event.completed}/{event.total} "
                        f"(ok={event.succeeded} fail={event.failed}{extra}){detail}"
                    )
                )
                return

            if isinstance(event, AdvisoryEvent):
                lvl = event.level.upper()
                style = "red" if lvl in ("ERROR", "CRITICAL") else "yellow"
                error_console.print(Text.assemble((lvl, style), " ", event.message))


@contextlib.contextmanager
def live_run_session(
    mode: UiMode,
    *,
    command: str,
    input_label: str = "",
    potential: str = "",
    verbose: bool = False,
) -> Iterator[tuple[EventSink | None, RunDashboard | None, bool]]:
    """Manage a CLI telemetry session, yielding ``(on_event, dashboard, mirror_stderr)``.

    - ``UiMode.LIVE``: mounts a transient Rich ``Live`` dashboard on ``error_console``
      with parent stderr logs captured as advisories and returns ``mirror_stderr=False``.
    - ``UiMode.PLAIN``: uses :class:`PlainProgressReporter` with ``mirror_stderr=True``.
    - ``UiMode.QUIET`` / ``UiMode.JSON``: disables progress UI with ``mirror_stderr=True``.
    """
    if mode is UiMode.LIVE:
        from rich.live import Live

        dashboard = RunDashboard(command=command, input_label=input_label, potential=potential)
        with (
            capture_logs_for_dashboard(dashboard.on_event, verbose=verbose),
            Live(
                dashboard,
                console=error_console,
                refresh_per_second=8,
                transient=True,
                redirect_stdout=False,
                redirect_stderr=True,
            ),
        ):
            yield dashboard.on_event, dashboard, False
        return

    if mode is UiMode.PLAIN:
        reporter = PlainProgressReporter()
        yield reporter.on_event, None, True
        return

    yield None, None, True


__all__ = [
    "PlainProgressReporter",
    "RunDashboard",
    "live_run_session",
]
