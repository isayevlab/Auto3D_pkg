"""Typed run telemetry events and thread-safe event bus (stdlib-only, pickle-safe)."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import TypeAlias

_logger = logging.getLogger("Auto3D.foundation.events")


class StageId(StrEnum):
    """Canonical lifecycle stages for Auto3D runs."""

    PREFLIGHT = "preflight"
    PLAN = "plan"
    TAUTOMERS = "tautomers"
    ISOMERS = "isomers"
    MODEL_LOAD = "model_load"
    OPTIMIZE = "optimize"
    ENERGY = "energy"
    THERMO = "thermo"
    RANK = "rank"
    FINALIZE = "finalize"


class StageStatus(StrEnum):
    """Execution status of a pipeline stage."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    SKIPPED = "skipped"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class ProgressEvent:
    """Per-step optimization progress snapshot emitted during geometry relaxation."""

    job: int
    step: int
    total: int
    converged: int
    dropped: int
    active: int
    non_finite: int = 0
    device: str = ""
    bucket: int = 0
    n_buckets: int = 0
    max_steps: int = 0
    median_fmax: float | None = None
    stage: str = "optimize"


@dataclass(frozen=True, slots=True)
class RunStartedEvent:
    """Run metadata snapshot emitted when a workflow starts."""

    command: str
    input_label: str
    potential: str
    devices: tuple[str, ...] = ()
    memory_gb: int | None = None
    memory_source: str = ""
    n_inputs: int | None = None
    n_chunks: int | None = None
    batch_atoms: int | None = None
    selection: str = ""
    stages: tuple[StageId, ...] = ()


@dataclass(frozen=True, slots=True)
class StageEvent:
    """Lifecycle transition or aggregate update for a single pipeline stage."""

    stage: StageId
    status: StageStatus
    job: int = 0
    device: str = ""
    completed: int = 0
    total: int | None = None
    detail: str = ""
    elapsed_seconds: float | None = None


@dataclass(frozen=True, slots=True)
class WorkerStatusEvent:
    """Worker state update for multi-device or multi-process execution."""

    worker_id: str
    role: str
    device: str
    state: str
    job: int = 0
    detail: str = ""


@dataclass(frozen=True, slots=True)
class ItemProgressEvent:
    """Item-level progress update for per-molecule stages (isomers, energy, thermo)."""

    stage: StageId
    completed: int
    total: int
    succeeded: int = 0
    failed: int = 0
    skipped: int = 0
    n_transition_states: int = 0
    current_id: str = ""
    detail: str = ""


@dataclass(frozen=True, slots=True)
class AdvisoryEvent:
    """Structured user-facing advisory or diagnostic message."""

    level: str
    message: str
    source: str = ""
    job: int = 0


RunEvent: TypeAlias = (
    ProgressEvent
    | RunStartedEvent
    | StageEvent
    | WorkerStatusEvent
    | ItemProgressEvent
    | AdvisoryEvent
)

EventSink: TypeAlias = Callable[[RunEvent], None]


class EventBus:
    """Thread-safe publish/subscribe bus isolating sink errors from compute execution."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._sinks: list[EventSink] = []

    def subscribe(self, sink: EventSink) -> None:
        """Register ``sink`` if not already subscribed."""
        with self._lock:
            if sink not in self._sinks:
                self._sinks.append(sink)

    def unsubscribe(self, sink: EventSink) -> None:
        """Remove ``sink`` if currently subscribed (no-op otherwise)."""
        with self._lock:
            try:
                self._sinks.remove(sink)
            except ValueError:
                pass

    def emit(self, event: RunEvent) -> None:
        """Deliver ``event`` to all current sinks, isolating any sink exceptions."""
        with self._lock:
            sinks = tuple(self._sinks)
        for sink in sinks:
            try:
                sink(event)
            except Exception:
                _logger.debug(
                    "Event sink %r raised while handling %s; ignoring.",
                    sink,
                    type(event).__name__,
                    exc_info=True,
                )


__all__ = [
    "AdvisoryEvent",
    "EventBus",
    "EventSink",
    "ItemProgressEvent",
    "ProgressEvent",
    "RunEvent",
    "RunStartedEvent",
    "StageEvent",
    "StageId",
    "StageStatus",
    "WorkerStatusEvent",
]
