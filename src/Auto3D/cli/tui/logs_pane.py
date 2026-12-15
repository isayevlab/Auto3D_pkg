"""Live run advisories, stage milestones, and Auto3D.log file diagnostics pane.

Pure stdlib + Rich + Textual + ``Auto3D.foundation.events`` (zero torch/RDKit/ASE).
"""

from __future__ import annotations

import datetime as dt
import re
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal, TextIO

from rich.markup import escape as escape_markup
from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.containers import Container, Horizontal
from textual.widgets import Button, Input, Label, RichLog, Select, Static

from Auto3D.cli.output import format_duration
from Auto3D.foundation.events import (
    AdvisoryEvent,
    RunEvent,
    RunStartedEvent,
    StageEvent,
    StageStatus,
    WorkerStatusEvent,
)

LevelFilter = Literal["ALL", "WARNING", "ERROR"]

_MAX_FILE_LINES: Final[int] = 5000
_MAX_BUFFER_ENTRIES: Final[int] = 10000
_SELECT_NULL: Final[Any] = getattr(Select, "NULL", getattr(Select, "BLANK", None))

_LEVEL_RANK: Final[dict[str, int]] = {
    "DEBUG": 10,
    "INFO": 20,
    "WARNING": 30,
    "WARN": 30,
    "ERROR": 40,
    "CRITICAL": 50,
}

_LOG_LEVEL_RE: Final[re.Pattern[str]] = re.compile(r"\b(CRITICAL|ERROR|WARNING|WARN|INFO|DEBUG)\b")


@dataclass(frozen=True, slots=True)
class LogEntry:
    """One structured diagnostic entry displayed in :class:`LogsDiagnosticsPane`."""

    timestamp: str
    level: str
    source: str
    message: str


def _normalize_level(level: str) -> str:
    upper = level.strip().upper()
    if upper == "WARN":
        return "WARNING"
    if upper in _LEVEL_RANK:
        return upper
    return "INFO"


def _level_passes_filter(level: str, level_filter: LevelFilter) -> bool:
    if level_filter == "ALL":
        return True
    rank = _LEVEL_RANK.get(_normalize_level(level), 20)
    if level_filter == "WARNING":
        return rank >= 30
    return rank >= 40


def _level_style(level: str) -> str:
    norm = _normalize_level(level)
    if norm in ("ERROR", "CRITICAL"):
        return "bold red"
    if norm == "WARNING":
        return "bold yellow"
    if norm == "DEBUG":
        return "dim"
    return "cyan"


def _format_entry(entry: LogEntry) -> Text:
    """Format a :class:`LogEntry` as a markup-safe Rich :class:`Text` line."""
    line = Text()
    if entry.timestamp:
        line.append(f"{entry.timestamp} ", style="dim")
    norm = _normalize_level(entry.level)
    line.append(f"{norm:<7} ", style=_level_style(norm))
    if entry.source:
        line.append(f"[{entry.source}] ", style="dim cyan")
    line.append(entry.message)
    return line


def _detect_line_level(line: str) -> str:
    match = _LOG_LEVEL_RE.search(line)
    if match is None:
        return "INFO"
    return _normalize_level(match.group(1))


class LogsDiagnosticsPane(Container):
    """Filterable live event log and ``Auto3D.log`` file viewer."""

    def __init__(
        self,
        initial_path: Path | None = None,
        *,
        id: str | None = None,
    ) -> None:
        super().__init__(id=id)
        self._initial_path: Path | None = initial_path
        self._entries: list[LogEntry] = []
        self._level_filter: LevelFilter = "ALL"
        self._loaded_file: Path | None = None

    @property
    def entries(self) -> tuple[LogEntry, ...]:
        """Return all buffered :class:`LogEntry` items."""
        return tuple(self._entries)

    @property
    def visible_entries(self) -> tuple[LogEntry, ...]:
        """Return entries matching the active severity filter."""
        return tuple(e for e in self._entries if _level_passes_filter(e.level, self._level_filter))

    @property
    def level_filter(self) -> LevelFilter:
        """Return the active severity filter (``ALL``, ``WARNING``, or ``ERROR``)."""
        return self._level_filter

    def compose(self) -> ComposeResult:
        with Horizontal(id="logs-toolbar"):
            yield Label("Level:", classes="inline-label")
            yield Select[str](
                [
                    ("ALL", "ALL"),
                    ("WARNING+", "WARNING"),
                    ("ERROR", "ERROR"),
                ],
                value="ALL",
                allow_blank=False,
                id="logs-level-select",
            )
            yield Input(
                value=str(self._initial_path) if self._initial_path is not None else "",
                placeholder="Path to Auto3D.log or job directory...",
                id="logs-file-input",
            )
            yield Button("Open Log", variant="primary", id="logs-open-btn")
            yield Button("Clear", id="logs-clear-btn")

        yield Static(
            "[dim]Live run advisories and stage milestones appear here automatically.[/dim]",
            id="logs-status",
            classes="status-bar",
        )
        yield RichLog(
            id="logs-viewer",
            highlight=False,
            markup=False,
            wrap=True,
            max_lines=_MAX_BUFFER_ENTRIES,
        )

    def on_mount(self) -> None:
        if self._initial_path is not None:
            self.load_log_file(self._initial_path)
        else:
            self._update_status()

    def set_level_filter(self, level: LevelFilter) -> None:
        """Set the severity filter (``ALL``, ``WARNING``, or ``ERROR``) and re-render."""
        self._level_filter = level
        sel = self.query_one("#logs-level-select", Select)
        if sel.value != level:
            sel.value = level
        self._rerender_viewer()

    def clear_logs(self) -> None:
        """Clear all buffered log entries and reset the viewer."""
        self._entries.clear()
        self._loaded_file = None
        self.query_one("#logs-viewer", RichLog).clear()
        self._update_status()

    def _now_ts(self) -> str:
        return dt.datetime.now().strftime("%H:%M:%S")

    def _append_entry(self, entry: LogEntry) -> None:
        if len(self._entries) >= _MAX_BUFFER_ENTRIES:
            del self._entries[: _MAX_BUFFER_ENTRIES // 10]
        self._entries.append(entry)
        if _level_passes_filter(entry.level, self._level_filter):
            self.query_one("#logs-viewer", RichLog).write(_format_entry(entry))
        self._update_status()

    def append_advisory(self, event: AdvisoryEvent) -> None:
        """Append a structured :class:`AdvisoryEvent` to the diagnostics stream."""
        source = event.source or (f"job:{event.job}" if event.job > 0 else "Auto3D")
        self._append_entry(
            LogEntry(
                timestamp=self._now_ts(),
                level=_normalize_level(event.level),
                source=source,
                message=event.message,
            )
        )

    def append_event(self, event: RunEvent) -> None:
        """Ingest any :data:`RunEvent`, logging advisories and stage/run milestones."""
        if isinstance(event, AdvisoryEvent):
            self.append_advisory(event)
            return

        if isinstance(event, RunStartedEvent):
            devs = ", ".join(event.devices) if event.devices else "auto"
            msg = (
                f"Run started: {event.command} | input={event.input_label} | "
                f"potential={event.potential} | devices={devs}"
            )
            self._append_entry(
                LogEntry(timestamp=self._now_ts(), level="INFO", source="run", message=msg)
            )
            return

        if isinstance(event, StageEvent):
            level = "ERROR" if event.status is StageStatus.FAILED else "INFO"
            job_tag = f" [job {event.job}]" if event.job > 0 else ""
            detail = f" — {event.detail}" if event.detail else ""
            dur = (
                f" ({format_duration(event.elapsed_seconds)})"
                if event.elapsed_seconds is not None
                else ""
            )
            msg = f"Stage {event.stage.value}{job_tag}: {event.status.value.upper()}{dur}{detail}"
            self._append_entry(
                LogEntry(timestamp=self._now_ts(), level=level, source="stage", message=msg)
            )
            return

        if isinstance(event, WorkerStatusEvent):
            msg = f"{event.worker_id} ({event.device}): {event.state}"
            if event.detail:
                msg += f" — {event.detail}"
            self._append_entry(
                LogEntry(timestamp=self._now_ts(), level="INFO", source="worker", message=msg)
            )

    def load_log_file(self, path: Path | str) -> bool:
        """Open an ``Auto3D.log`` file (or job directory containing one) into the log viewer."""
        target = Path(path).expanduser()
        if target.is_dir():
            candidate = target / "Auto3D.log"
            if candidate.is_file():
                target = candidate

        self.query_one("#logs-file-input", Input).value = str(target)
        status = self.query_one("#logs-status", Static)

        if not target.is_file():
            status.update(f"[red]✗ Log file not found: {escape_markup(str(target))}[/red]")
            return False

        try:
            total_lines = 0

            def _iter_stripped_lines(fh: TextIO) -> Iterator[str]:
                nonlocal total_lines
                for raw_line in fh:
                    total_lines += 1
                    yield raw_line.rstrip("\r\n")

            with target.open(encoding="utf-8", errors="replace") as fh:
                raw_lines = deque(_iter_stripped_lines(fh), maxlen=_MAX_FILE_LINES)
        except OSError as exc:
            status.update(
                f"[red]✗ Unable to read {escape_markup(str(target))}: {escape_markup(str(exc))}[/red]"
            )
            return False

        truncated = max(0, total_lines - _MAX_FILE_LINES)

        self._entries.clear()
        if truncated > 0:
            self._entries.append(
                LogEntry(
                    timestamp="",
                    level="WARNING",
                    source="log-file",
                    message=f"Showing last {_MAX_FILE_LINES} lines ({truncated} earlier lines omitted).",
                )
            )
        for line in raw_lines:
            self._entries.append(
                LogEntry(
                    timestamp="",
                    level=_detect_line_level(line),
                    source="",
                    message=line,
                )
            )
        self._loaded_file = target
        self._rerender_viewer()
        return True

    def _rerender_viewer(self) -> None:
        viewer = self.query_one("#logs-viewer", RichLog)
        viewer.clear()
        for entry in self._entries:
            if _level_passes_filter(entry.level, self._level_filter):
                viewer.write(_format_entry(entry))
        self._update_status()

    def _update_status(self) -> None:
        total = len(self._entries)
        visible = sum(1 for e in self._entries if _level_passes_filter(e.level, self._level_filter))
        n_warn = sum(1 for e in self._entries if _normalize_level(e.level) == "WARNING")
        n_err = sum(1 for e in self._entries if _normalize_level(e.level) in ("ERROR", "CRITICAL"))
        src = (
            f"[cyan]{escape_markup(str(self._loaded_file))}[/cyan]"
            if self._loaded_file is not None
            else "[dim]live session[/dim]"
        )
        self.query_one("#logs-status", Static).update(
            f"Source: {src}  ·  Filter: [bold]{self._level_filter}[/bold]  ·  "
            f"Showing {visible}/{total} entries  "
            f"([yellow]{n_warn} warn[/yellow], [red]{n_err} err[/red])"
        )

    # ======================== Event Handlers ========================

    @on(Select.Changed, "#logs-level-select")
    def _on_level_changed(self, event: Select.Changed) -> None:
        if event.value == _SELECT_NULL:
            return
        val = str(event.value)
        if val == "WARNING":
            self._level_filter = "WARNING"
        elif val == "ERROR":
            self._level_filter = "ERROR"
        else:
            self._level_filter = "ALL"
        self._rerender_viewer()

    @on(Button.Pressed, "#logs-open-btn")
    def _on_open_clicked(self) -> None:
        raw = self.query_one("#logs-file-input", Input).value.strip()
        if raw:
            self.load_log_file(raw)

    @on(Input.Submitted, "#logs-file-input")
    def _on_file_submitted(self, event: Input.Submitted) -> None:
        raw = event.value.strip()
        if raw:
            self.load_log_file(raw)

    @on(Button.Pressed, "#logs-clear-btn")
    def _on_clear_clicked(self) -> None:
        self.clear_logs()


__all__ = [
    "LogEntry",
    "LogsDiagnosticsPane",
]
