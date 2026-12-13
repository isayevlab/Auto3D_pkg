"""Tests for Auto3D.foundation.utils.logging_config."""

from __future__ import annotations

import logging
import os
import queue
import sys

import pytest

from Auto3D.foundation.utils.logging_config import configure_logging, get_logger


def test_configure_logging_uses_stderr_not_stdout():
    """The Auto3D logger must write to stderr so --json stdout stays clean.

    Workflow INFO lines (e.g. "Output path: ...") propagate to the root
    "Auto3D" logger; if its handler targeted stdout they would corrupt the
    JSON document emitted by `auto3d run --json`.
    """
    auto3d_logger = logging.getLogger("Auto3D")
    saved = auto3d_logger.handlers[:]
    auto3d_logger.handlers = []
    try:
        configure_logging(verbose=False)
        streams = [h.stream for h in auto3d_logger.handlers if isinstance(h, logging.StreamHandler)]
        assert streams, "configure_logging attached no StreamHandler"
        assert all(s is sys.stderr for s in streams)
        assert sys.stdout not in streams
    finally:
        auto3d_logger.handlers = saved


def test_get_logger_warning_reaches_worker_style_handler():
    """A warning issued through get_logger(__name__) must reach a handler
    attached the way Auto3D.orchestration.workflow_workers attaches its own -- that is the
    actual mechanism the run log (Auto3D.log) is built from.

    get_logger(__name__) produces loggers named "Auto3D.*" (matching each
    module's real __name__). Before the fix, Auto3D.orchestration.workflow_workers attached
    its QueueHandler only to a logger named "auto3d" -- a different,
    case-distinct tree with no ancestor relationship to "Auto3D.*" -- so a
    warning issued through get_logger never reached it. This exercises the
    real worker helper (not a hand copy of its logic) so it can't drift from
    production behavior.
    """
    from Auto3D.orchestration.workflow_workers import _attach_run_log_handlers

    q: queue.Queue = queue.Queue()
    added = _attach_run_log_handlers(q)
    try:
        mod_logger = get_logger("Auto3D.test_logging_config_worker_reach")
        mod_logger.setLevel(logging.INFO)
        mod_logger.warning("module warning for the run log")
        assert not q.empty(), (
            "a warning issued through get_logger never reached a handler "
            "attached the way the worker attaches its own"
        )
        record = q.get_nowait()
        assert record.getMessage() == "module warning for the run log"
    finally:
        for logger_name, handler in added:
            logging.getLogger(logger_name).removeHandler(handler)


def test_attach_run_log_handlers_is_idempotent_per_queue():
    """A second call with the same queue must not double-attach.

    Production always calls `_attach_run_log_handlers` once per fresh worker
    process with a fresh queue, so this never mattered there. But tests that
    call worker functions (`isomer_wrapper`/`optim_rank_wrapper`) directly,
    in-process, can call it more than once with the same queue -- and before
    this fix, each call unconditionally added another `QueueHandler`, so a
    single logged message was enqueued once per call. Reproduced directly
    against the real function (not a hand copy of its logic).
    """
    from Auto3D.orchestration.workflow_workers import _attach_run_log_handlers

    q: queue.Queue = queue.Queue()
    first = _attach_run_log_handlers(q)
    second = _attach_run_log_handlers(q)
    try:
        assert first, "first call should attach at least one handler"
        assert second == [], "a second call with the same queue must attach nothing new"

        mod_logger = get_logger("Auto3D.test_logging_config_idempotent")
        mod_logger.setLevel(logging.INFO)
        mod_logger.warning("only once, even after a repeat attach call")

        queued = []
        while not q.empty():
            queued.append(q.get_nowait())
        assert len(queued) == 1, f"expected exactly one queued record, got {len(queued)}"
    finally:
        for logger_name, handler in first:
            logging.getLogger(logger_name).removeHandler(handler)
        for logger_name, handler in second:
            logging.getLogger(logger_name).removeHandler(handler)


def test_run_log_handlers_do_not_duplicate_records():
    """A single warning must be delivered exactly once through the run-log
    queue, and exactly once via root propagation.

    Auto3D.orchestration.workflow_workers._attach_run_log_handlers attaches a QueueHandler
    to both the "auto3d" and "Auto3D" trees. If those trees were not the
    disjoint siblings they're assumed to be (e.g. one accidentally an
    ancestor of the other, or the same tree handled twice), a single
    get_logger warning would show up more than once here.
    """
    from Auto3D.orchestration.workflow_workers import _attach_run_log_handlers

    q: queue.Queue = queue.Queue()
    added = _attach_run_log_handlers(q)

    root_records: list[logging.LogRecord] = []
    root_handler = logging.Handler()
    root_handler.emit = root_records.append  # type: ignore[method-assign]
    root_logger = logging.getLogger()
    root_logger.addHandler(root_handler)
    try:
        mod_logger = get_logger("Auto3D.test_logging_config_dedup")
        mod_logger.setLevel(logging.INFO)
        mod_logger.warning("only once")

        queued = []
        while not q.empty():
            queued.append(q.get_nowait())
        assert len(queued) == 1, f"expected exactly one queued record, got {len(queued)}"
        assert len(root_records) == 1, (
            f"expected exactly one record via root propagation, got {len(root_records)}"
        )
    finally:
        root_logger.removeHandler(root_handler)
        for logger_name, handler in added:
            logging.getLogger(logger_name).removeHandler(handler)


def test_symmetry_number_default_warning_reaches_run_log():
    """End-to-end proof for one of the Phase 3 diagnostics this defect
    swallowed: the sigma=1 default warning in Auto3D.entry.ASE.thermo.

    Attaches a handler the way Auto3D.orchestration.workflow_workers attaches its own and
    confirms the warning actually arrives once _symmetry_number is exercised
    directly -- no NNP and no ASE optimizer needed, just an RDKit mol with no
    'symmetry_number' property.
    """
    from rdkit import Chem

    import Auto3D.entry.ASE.thermo.properties as thermo
    from Auto3D.orchestration.workflow_workers import _attach_run_log_handlers

    q: queue.Queue = queue.Queue()
    added = _attach_run_log_handlers(q)
    saved_warned_flag = thermo._symmetry_default_warned
    thermo._symmetry_default_warned = False
    try:
        mol = Chem.MolFromSmiles("O")
        assert mol is not None
        sigma = thermo._symmetry_number(mol)
        assert sigma == 1

        queued = []
        while not q.empty():
            queued.append(q.get_nowait())
        assert len(queued) == 1, f"expected exactly one queued record, got {len(queued)}"
        assert "symmetry_number" in queued[0].getMessage()
    finally:
        thermo._symmetry_default_warned = saved_warned_flag
        for logger_name, handler in added:
            logging.getLogger(logger_name).removeHandler(handler)


def test_worker_handler_drops_a_record_when_the_queue_is_full(capsys):
    """A full run-log queue must drop the record quietly, the same
    way the parent's own run-log handler already does, instead of
    spamming the worker's shared stderr with a traceback about it.

    A full queue does not propagate ``queue.Full`` out of the logging call
    either way: the stock ``QueueHandler.emit`` catches it and hands it to
    ``logging.Handler.handleError``, which prints the traceback to stderr
    and returns -- so the queue's size is the same before and after the fix,
    and only the absence of that printed traceback discriminates
    ``_DropOnFullQueueHandler`` from the stock handler
    ``_attach_run_log_handlers`` used to construct.
    """
    from Auto3D.orchestration.workflow_workers import _attach_run_log_handlers

    q: queue.Queue = queue.Queue(maxsize=1)
    q.put("occupied")
    added = _attach_run_log_handlers(q)
    try:
        logging.getLogger("auto3d.worker_test").warning("one more")
    finally:
        for logger_name, handler in added:
            logging.getLogger(logger_name).removeHandler(handler)

    assert q.qsize() == 1
    err = capsys.readouterr().err
    assert "Full" not in err, err


def test_worker_progress_bars_off_sets_and_restores_the_switch(monkeypatch):
    """While the CLI draws its own progress panel, a spawned worker's own
    ``tqdm`` bar must not interleave with it.

    ``AUTO3D_PROGRESS=off`` is set for the duration of the block (spawned
    processes inherit the parent's environment at ``start()``) and restored
    to whatever it was before on exit, so a later in-process run is not
    affected -- including when the previous value was unset, and including
    on the exception path.
    """
    from Auto3D.foundation.utils.logging_config import (
        should_disable_progress_bars,
        worker_progress_bars_off,
    )

    monkeypatch.delenv("AUTO3D_PROGRESS", raising=False)
    with worker_progress_bars_off(enabled=True):
        assert os.environ["AUTO3D_PROGRESS"] == "off"
        assert should_disable_progress_bars()
    assert "AUTO3D_PROGRESS" not in os.environ

    monkeypatch.setenv("AUTO3D_PROGRESS", "on")
    with worker_progress_bars_off(enabled=True):
        assert os.environ["AUTO3D_PROGRESS"] == "off"
    assert os.environ["AUTO3D_PROGRESS"] == "on"

    with worker_progress_bars_off(enabled=False):
        assert os.environ["AUTO3D_PROGRESS"] == "on"


def test_worker_progress_bars_off_restores_on_exception(monkeypatch):
    """The previous value is restored even when the block raises."""
    from Auto3D.foundation.utils.logging_config import worker_progress_bars_off

    monkeypatch.delenv("AUTO3D_PROGRESS", raising=False)
    with pytest.raises(ValueError, match="boom"):
        with worker_progress_bars_off(enabled=True):
            assert os.environ["AUTO3D_PROGRESS"] == "off"
            raise ValueError("boom")
    assert "AUTO3D_PROGRESS" not in os.environ


def test_attach_run_log_handlers_propagates_debug_level():
    from Auto3D.orchestration.workflow_workers import _attach_run_log_handlers

    q: queue.Queue = queue.Queue()
    auto3d_lo = logging.getLogger("auto3d")
    auto3d_hi = logging.getLogger("Auto3D")
    saved_levels = (auto3d_lo.level, auto3d_hi.level)
    added = _attach_run_log_handlers(q, level=logging.DEBUG)
    try:
        assert auto3d_lo.level == logging.DEBUG
        assert auto3d_hi.level == logging.DEBUG
        logging.getLogger("Auto3D.test_debug_propagation").debug("debug trace")
        assert not q.empty()
        assert q.get_nowait().getMessage() == "debug trace"
    finally:
        for logger_name, handler in added:
            logging.getLogger(logger_name).removeHandler(handler)
        auto3d_lo.setLevel(saved_levels[0])
        auto3d_hi.setLevel(saved_levels[1])


def test_logger_process_respects_debug_level_closes_file_handler_and_skips_file_only_stderr(
    tmp_path, capfd
):
    from Auto3D.orchestration.workflow_workers import logger_process

    log_path = tmp_path / "Auto3D.log"
    q: queue.Queue = queue.Queue()

    debug_rec = logging.LogRecord(
        name="Auto3D.test",
        level=logging.DEBUG,
        pathname=__file__,
        lineno=1,
        msg="debug line for run log",
        args=(),
        exc_info=None,
    )
    parent_warn = logging.LogRecord(
        name="Auto3D.reconciliation",
        level=logging.WARNING,
        pathname=__file__,
        lineno=1,
        msg="parent warning file only",
        args=(),
        exc_info=None,
    )
    parent_warn._auto3d_file_only = True
    worker_warn = logging.LogRecord(
        name="auto3d",
        level=logging.WARNING,
        pathname=__file__,
        lineno=1,
        msg="worker warning reaches stderr",
        args=(),
        exc_info=None,
    )

    q.put(debug_rec)
    q.put(parent_warn)
    q.put(worker_warn)
    q.put(None)

    auto3d_lo = logging.getLogger("auto3d")
    before_handlers = list(auto3d_lo.handlers)
    before_level = auto3d_lo.level
    try:
        logger_process(q, str(log_path), level=logging.DEBUG)
    finally:
        auto3d_lo.setLevel(before_level)

    # Handlers attached inside logger_process must have been removed & closed in finally.
    assert list(auto3d_lo.handlers) == before_handlers

    err = capfd.readouterr().err
    log_text = log_path.read_text()

    assert "debug line for run log" in log_text
    assert "parent warning file only" in log_text
    assert "worker warning reaches stderr" in log_text

    assert "debug line for run log" not in err
    assert "parent warning file only" not in err
    assert "worker warning reaches stderr" in err
