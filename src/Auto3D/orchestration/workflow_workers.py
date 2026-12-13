"""Pipeline worker functions for the Auto3D conformer generation pipeline.

These functions run in separate processes spawned by ``WorkflowOrchestrator``
(see ``Auto3D.orchestration.workflow``). They were moved out of ``Auto3D.entry.auto3D`` to break the
auto3D<->workflow import cycle, so the dependency direction is now one-way:
``auto3D`` (API) -> ``workflow`` -> ``workflow_workers``.
"""

from __future__ import annotations

import contextlib
import logging
import os
import shutil
import sys
import tarfile
from logging.handlers import QueueHandler
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict, cast

from Auto3D.domain.ranking import ConformerRanker
from Auto3D.engines.batch_opt.batchopt import Optimizer
from Auto3D.engines.isomers import IsomerEngineFactory
from Auto3D.engines.model_factory import create_model, get_device
from Auto3D.engines.models.contract import duplicate_energy_tol_of
from Auto3D.engines.models.policy import check_gpu_requested
from Auto3D.engines.torch_config import TorchConfig, configure_torch
from Auto3D.foundation.exceptions import (
    ConfigurationError,
    DependencyError,
    FileFormatError,
    GPUError,
)
from Auto3D.foundation.process_lifecycle import _exit_when_parent_dies
from Auto3D.orchestration.job_layout import (
    cleanup_intermediates,
    create_chunk_meta_names,
    housekeeping,
    optimizer_worker_indices,
)
from Auto3D.orchestration.processors import TautomerProcessor
from Auto3D.orchestration.run_logging import _DropOnFullQueueHandler

if TYPE_CHECKING:
    from logging import LogRecord
    from multiprocessing import Queue

    from Auto3D.foundation.config import Auto3DOptions, OptimizationConfig

# Both logger trees a module warning must reach the run log through.
#
# Auto3D.foundation.utils.logging_config.get_logger(__name__) produces loggers named
# "Auto3D.*" (matching each module's real __name__, e.g. "Auto3D.entry.ASE.thermo").
# Several call sites instead log through logging.getLogger("auto3d")
# directly -- lowercase -- to work around the fact that "Auto3D.*" is a
# different, case-distinct tree with no ancestor relationship to "auto3d"
# (Auto3D.orchestration.workflow's self.logger, Auto3D.domain.clash_relief's module logger, the
# stereochemistry-change warning in Auto3D.engines.batch_opt.batchopt). Attaching a
# QueueHandler onto BOTH trees here -- writing to the very same queue -- lets
# get_logger(__name__) warnings reach the run log too, without touching any
# of the call sites above that already rely on "auto3d" working: "auto3d" and
# "Auto3D" are unrelated siblings under the root logger (dotted-name lookup
# is exact-prefix and case-sensitive), so a single log call is only ever
# routed through one of them and nothing is ever delivered twice.
_RUN_LOG_LOGGER_NAMES = ("auto3d", "Auto3D")


class ProgressEvent(TypedDict):
    """Schema of one live-progress event for the ``auto3d run`` display.

    Emitted (without ``job``) by ``batch_opt.optimization_engine._emit_progress``
    every 10 optimizer steps and once at the end; enriched with ``job`` right
    here, in the closure built in ``optim_rank_wrapper``, before being put on
    the cross-process progress queue that ``WorkflowOrchestrator`` drains
    (``supervisor.py``'s ``_supervise_with_progress``/``_emit_progress``) and
    hands to the caller's ``progress_callback``.

    This schema is declared once, here; ``optimization_engine.py``'s own
    dict literal is out of this module's ownership and still untyped at the
    point it is constructed, but
    every consumer downstream of this module (``supervisor.py``, and this
    module's own queue) is typed against it.
    """

    job: int
    step: int
    total: int
    converged: int
    dropped: int
    active: int


def _worker_stdout_to_stderr() -> contextlib.AbstractContextManager[object]:
    """Keep a worker process off the run's stdout.

    These workers are *spawned* (``auto3D.main`` forces the spawn start
    method), so each one is a fresh interpreter with its own ``sys.stdout``
    on the inherited fd 1 -- the parent's ``Auto3D.presentation.cli.console.reserve_stdout``
    redirection is a Python-level object swap and does not follow them. The
    first thing an optimizer worker does with a model is build it, which
    imports ``aimnet`` -> ``warp`` and prints a device banner to stdout: one
    per worker, straight into the middle of the ``--json`` document the parent
    is writing on the very same fd.

    Nothing here is meant for stdout in the first place -- every worker
    message goes through the logging queue to the run log and the parent's
    stderr handler -- so anything that does write to stdout is by definition
    third-party, and stderr is where it belongs. Redirected rather than
    discarded, so a library's genuine failure message is still readable.
    """
    return contextlib.redirect_stdout(sys.stderr)


def _attach_run_log_handlers(
    logging_queue: Queue[LogRecord | None],
    level: int = logging.INFO,
) -> list[tuple[str, logging.Handler]]:
    """Attach a run-log QueueHandler onto every tree it must reach.

    Idempotent per ``logging_queue``: if a tree already has a ``QueueHandler``
    targeting this exact queue (e.g. a second in-process call to
    ``isomer_wrapper``/``optim_rank_wrapper`` with the same queue, as tests --
    not production -- sometimes do), that tree is left untouched instead of
    growing a second handler that would deliver every subsequent record
    twice. Production is unaffected: each run spawns a fresh worker process
    with a fresh queue, so this only ever attaches once there.

    The handler is ``_DropOnFullQueueHandler``, not a stock
    ``QueueHandler``: the queue this worker shares with every other worker
    and the parent is bounded, and a burst that fills it must be dropped
    quietly -- the same way the parent's own run-log handler already does --
    instead of printing a traceback about the drop to the worker's shared
    stderr. ``isinstance(h, QueueHandler)`` below still matches it, since
    it is a subclass.

    Args:
        logging_queue: Queue shared with ``logger_process``.
        level: Minimum log level for the attached trees (``logging.DEBUG``
            when ``verbose=True``, ``logging.INFO`` otherwise).

    Returns:
        The ``(logger_name, handler)`` pairs newly added (never the ones
        already present), so a caller (chiefly tests) can remove them again;
        production callers can ignore the return value since these handlers
        live for the worker process's lifetime.
    """
    added: list[tuple[str, logging.Handler]] = []
    for logger_name in _RUN_LOG_LOGGER_NAMES:
        tree_logger = logging.getLogger(logger_name)
        already_attached = any(
            isinstance(h, QueueHandler) and h.queue is logging_queue for h in tree_logger.handlers
        )
        if already_attached:
            tree_logger.setLevel(level)
            continue
        handler = _DropOnFullQueueHandler(logging_queue)
        tree_logger.addHandler(handler)
        tree_logger.setLevel(level)
        added.append((logger_name, handler))
    return added


def isomer_engine_kwargs(options: Auto3DOptions) -> dict:
    """Build the isomer-engine keyword arguments ``options`` alone determines.

    Shared by every call site that constructs an isomer engine through
    ``IsomerEngineFactory.create``, so the nine keywords below are
    marshaled in exactly one place instead of once per call site.

    Deliberately excludes the per-chunk arguments (``engine_type``,
    ``input_path``, ``output_path``, ``job_dir``, and the three
    ``smiles_*`` paths): those vary per chunk and are not derived from
    ``options`` alone, so each caller still passes them itself.

    ``mode`` is always ``options.mode_oe`` here, with no ``engine_type``
    conditional: ``IsomerEngineFactory.create`` only reads ``mode`` in its
    ``omega`` branch, so the value is simply unused -- not wrong -- for
    every other engine.
    """
    return {
        "input_format": options.input_format,
        "max_confs": options.max_confs,
        "threshold": options.threshold,
        "n_threads": options.isomer_threads,
        "enumerate_isomers": options.enumerate_isomers,
        "mode": options.mode_oe,
        "use_parallel_embedding": options.use_parallel_embedding,
        "parallel_workers": options.parallel_workers,
        "parallel_embedding_threshold": options.parallel_embedding_threshold,
    }


def isomer_wrapper(
    chunk_info: list[tuple[str, str]],
    args: Auto3DOptions,
    queue: Queue[tuple[str, str, str, int] | str],
    logging_queue: Queue[LogRecord | None],
) -> None:
    """Generate isomers for chunks and put results in queue.

    Args:
        chunk_info: List of (path, dir) tuples for each chunk.
        args: Auto3D configuration options.
        queue: Queue for passing enumerated SDF paths to optimizer.
        logging_queue: Queue for centralized logging.
    """
    with _worker_stdout_to_stderr():
        # First, before anything else: never outlive the parent.
        _exit_when_parent_dies()

        # prepare logging
        log_level = logging.DEBUG if args.verbose else logging.INFO
        logger = logging.getLogger("auto3d")
        _attach_run_log_handlers(logging_queue, level=log_level)

        tautomer_processor = TautomerProcessor(args)

        # Number of optimizer processes that will consume from the queue.
        # Each optimizer blocks on queue.get() until it receives a "Done" sentinel,
        # so we must emit exactly one sentinel per optimizer in a `finally` block to
        # avoid deadlocking the optimizers when isomer generation fails partway.
        # Use the same rule as the spawn site (a CPU run with a list of gpu_idx runs
        # a single optimizer, not one per index) so the counts cannot drift.
        n_optimizers = len(optimizer_worker_indices(args.use_gpu, args.gpu_idx))

        try:
            for i, path_dir in enumerate(chunk_info):
                # Isolate each chunk (matching optim_rank_wrapper): a single
                # bad chunk must not abort isomer generation for all remaining
                # chunks, while systematic configuration-class errors still
                # stop the worker immediately.
                try:
                    logger.info(f"\n\nIsomer generation for job{i + 1}")
                    path, dir = path_dir
                    meta = create_chunk_meta_names(path, dir)

                    # Tautomer enumeration (if enabled)
                    path = tautomer_processor.process(path, meta["output_taut"])

                    smiles_enumerated = meta["smiles_enumerated"]
                    smiles_reduced = meta["smiles_reduced"]
                    smiles_hashed = meta["smiles_hashed"]
                    enumerated_sdf = meta["enumerated_sdf"]
                    isomer_program = args.isomer_engine
                    # Isomer enumeration step using factory
                    engine = IsomerEngineFactory.create(
                        engine_type=isomer_program,
                        input_path=path,
                        output_path=enumerated_sdf,
                        smiles_enumerated=smiles_enumerated,
                        smiles_reduced=smiles_reduced,
                        smiles_hashed=smiles_hashed,
                        job_dir=dir,
                        **isomer_engine_kwargs(args),
                    )
                    engine.run()
                except (ConfigurationError, DependencyError, GPUError, FileFormatError):
                    logger.exception(
                        f"job{i + 1} failed during isomer generation with a "
                        "configuration-class error; it would fail the same way "
                        "on every chunk, so this worker stops."
                    )
                    raise
                except Exception:
                    logger.exception(
                        f"job{i + 1} failed during isomer generation; "
                        "skipping this chunk and continuing with the rest."
                    )
                    continue
                else:
                    queue.put((enumerated_sdf, path, dir, i + 1))
        except KeyboardInterrupt:
            # Ctrl-C reached this worker directly (process-group SIGINT). Exit
            # quietly with the conventional code instead of printing a
            # traceback per worker. The `finally` below still runs, so
            # every optimizer is still woken.
            raise SystemExit(130)
        finally:
            # Always wake every optimizer, even on failure, so none blocks forever.
            #
            # Suppressed, not guarded: a sentinel is only worth anything while
            # something is still waiting for it. On a process-group Ctrl-C the
            # Manager server that owns this queue may already be gone, and the
            # put then raises from inside a `finally` -- turning a quiet
            # SystemExit(130) into a BrokenPipeError traceback on the shared
            # stderr, which is the exact noise the `except KeyboardInterrupt`
            # above exists to avoid. (Belt-and-braces in practice: since
            # bpo-36368 the Manager server ignores SIGINT, so it normally
            # survives the group interrupt that reaches these workers.)
            with contextlib.suppress(OSError, EOFError, BrokenPipeError):
                for _ in range(n_optimizers):
                    queue.put("Done")


def optim_rank_wrapper(
    args: Auto3DOptions,
    opt_config: OptimizationConfig,
    queue: Queue[tuple[str, str, str, int] | str],
    logging_queue: Queue[LogRecord | None],
    gpu_idx: int,
    progress_queue: Queue[ProgressEvent] | None = None,
) -> None:
    """Optimize and rank every chunk this worker takes off ``queue``.

    Two configuration objects, because they carry different things across the
    spawn boundary. ``args`` is the run's ``Auto3DOptions`` -- ``allow_tf32``,
    ``use_gpu``, ``optimizing_engine`` and the rest. ``opt_config`` is the
    optimizer's own settings, including the **absolute** ``batchsize_atoms``
    the parent computed from the memory it measured. Only the parent measures
    memory; this process optimizes with what it was handed, never rebuilding
    or rescaling it from ``args.batchsize_atoms`` (a per-gigabyte figure).
    """
    with _worker_stdout_to_stderr():
        # First, before anything else: never outlive the parent.
        _exit_when_parent_dies()
        # torch.backends.* is process-global and this is a fresh spawned
        # interpreter: the parent's configure_torch never reached here.
        configure_torch(TorchConfig(allow_tf32=args.allow_tf32))
        # The fatal-not-fallback GPU policy was enforced only in the parent;
        # get_device below would silently return CPU if CUDA failed to
        # initialize in this process.
        check_gpu_requested(args.use_gpu)

        # prepare logging
        log_level = logging.DEBUG if args.verbose else logging.INFO
        logger = logging.getLogger("auto3d")
        _attach_run_log_handlers(logging_queue, level=log_level)

        try:
            # Built ONCE per worker, before the first chunk is taken off the
            # queue, and deliberately OUTSIDE the per-chunk `except Exception:
            # continue` below. A model that cannot be built is never
            # chunk-specific: inside the loop, a NumericalError from the
            # compile probe (or a bad checksum, or a missing weight file)
            # downgraded to "chunk skipped" for EVERY chunk in turn, and the
            # run ended with an empty or partial SDF reported as a
            # convergence failure instead of naming the real cause. This
            # `raise` kills the worker, which is what the parent's
            # reconciliation is there to notice.
            #
            # HARD CONSTRAINT: the adapter is built HERE, inside the spawned
            # worker, and must stay here. Building it in this function rather
            # than inside `Optimizer` itself keeps it in the same process
            # either way, but hoisting it any further -- to `workflow.py`,
            # which drives the pool, where these duplicated `create_model` calls
            # would look like an obvious cleanup -- pushes a device-resident
            # nn.Module, and for AIMNET a live AIMNet2Calculator, across the
            # `spawn` boundary. That is either an unpicklable-object failure or
            # CUDA re-initialization in the parent, and nothing in the signature
            # says so.
            #
            # `device` is resolved through model_factory.get_device -- the single
            # owner of gpu_idx -> torch.device (see entry/auto3D.py's smiles2mols
            # for the same rationale) -- rather than rebuilding the
            # `cuda:{idx}` string by hand, which would bypass get_device's own
            # out-of-range GPUError entirely. `gpu_idx` here is already a single
            # resolved index (this worker's own assignment from
            # optimizer_worker_indices, see the spawn loop in workflow.py), so no
            # int-or-list branch is needed the way smiles2mols' single-process
            # caller needs one.
            optimizing_engine = args.optimizing_engine
            try:
                device = get_device(gpu_idx, use_gpu=args.use_gpu)
                adapter = create_model(optimizing_engine, device)
            except Exception:
                logger.exception("Model construction failed; this worker cannot optimize.")
                raise

            while True:
                sdf_path_dir_job = queue.get()
                if sdf_path_dir_job == "Done":
                    break
                enumerated_sdf, path, dir, job = sdf_path_dir_job
                # Isolate each chunk: a single failing chunk (a molecule the optimizer
                # chokes on, a CUDA OOM, an isomer step that produced nothing, an mkdir
                # collision) must not kill this worker and silently drop every chunk
                # still queued behind it. Log it and move on to the next chunk.
                try:
                    logger.info(f"\n\nOptimizing on job{job}")
                    meta = create_chunk_meta_names(path, dir)

                    # Optimizing step
                    optimized_og = meta["optimized_og"]
                    # When a progress queue is supplied (interactive `auto3d run`), tag
                    # each event with this chunk's job id and forward it to the main
                    # process for the live display. Guarded so a full/closed queue can
                    # never break the optimization.
                    progress_cb = None
                    if progress_queue is not None:

                        def progress_cb(event, _q=progress_queue, _job=job):
                            try:
                                _q.put(cast(ProgressEvent, {**event, "job": _job}))
                            except Exception:
                                pass

                    optimizer = Optimizer(
                        enumerated_sdf,
                        optimized_og,
                        adapter=adapter,
                        device=device,
                        config=opt_config,
                        progress_cb=progress_cb,
                    )
                    optimizer.run()

                    # Optimizer.run() returns early without writing optimized_og when
                    # the isomer step yielded an empty/missing SDF for this chunk. Skip
                    # ranking rather than letting RDKit raise on a nonexistent path; the
                    # chunk simply contributes no conformers.
                    if not os.path.exists(optimized_og):
                        logger.warning(
                            f"job{job}: no optimized structures were produced; "
                            "skipping ranking for this chunk."
                        )
                        continue

                    # Ranking step
                    output = meta["output"]
                    duplicate_threshold = args.threshold
                    k = args.k
                    window = args.window
                    # The duplicate-energy tolerance comes from the adapter
                    # this worker optimized with: how far two optimizations of
                    # one minimum land apart is a property of the engine, and
                    # the filter is a lower layer that cannot ask which engine
                    # ran. Every bundled adapter carries the shipped constant,
                    # so this is the 3.2.1 value unless an adapter sets its
                    # own. Through the accessor, not the attribute:
                    # `create_model` returns the ModelAdapter Protocol, which
                    # does not require the member (see
                    # `duplicate_energy_tol_of`).
                    rank_engine = ConformerRanker(
                        optimized_og,
                        output,
                        duplicate_threshold,
                        k=k,
                        window=window,
                        duplicate_energy_tol=duplicate_energy_tol_of(adapter),
                    )
                    # The ranked mols are written to `output` by `run()`; they are
                    # deliberately not accumulated. Every call site in this
                    # repository runs this as an `mp.Process` target
                    # (workflow.py:448), so anything returned is discarded --
                    # collecting them held every chunk's molecules in worker memory
                    # for the whole run and nothing ever read them. The function is
                    # re-exported from `Auto3D.entry.auto3D`, so an out-of-tree in-process
                    # caller now gets None where it got a list; the structures were
                    # already on disk either way.
                    rank_engine.run()

                    # Housekeeping
                    if args.verbose:
                        housekeeping_folder = meta["housekeeping_folder"]
                        os.mkdir(housekeeping_folder)
                        housekeeping(dir, housekeeping_folder, output)
                        # Compress verbose folder
                        housekeeping_folder_gz = housekeeping_folder + ".tar.gz"
                        with tarfile.open(housekeeping_folder_gz, "w:gz") as tar:
                            tar.add(housekeeping_folder, arcname=Path(housekeeping_folder).name)
                        shutil.rmtree(housekeeping_folder)
                    else:
                        cleanup_intermediates(dir, output)
                except (ConfigurationError, DependencyError, GPUError, FileFormatError):
                    # A configuration-class error (wrong engine/option,
                    # missing dependency, GPU, input format) would fail
                    # identically on every remaining chunk, so retrying it
                    # per chunk looks like a batch of difficult molecules
                    # instead of naming the one systematic cause. This stops
                    # the worker instead of continuing the loop; the run's
                    # exit code is still decided by the output reconciliation,
                    # as for any worker crash. An `OptimizationError` (e.g. an
                    # out-of-memory in the FIRE step) stays per-chunk below:
                    # it depends on the chunk's molecules and the device's
                    # state, not on configuration.
                    logger.exception(
                        f"job{job} failed during optimization/ranking with a "
                        "configuration-class error; it would fail the same way "
                        "on every chunk, so this worker stops."
                    )
                    raise
                except Exception:
                    logger.exception(
                        f"job{job} failed during optimization/ranking; "
                        "skipping this chunk and continuing with the rest."
                    )
                    continue
        except KeyboardInterrupt:
            # Ctrl-C reached this worker directly (process-group SIGINT). Exit
            # quietly with the conventional code instead of printing a
            # traceback per worker.
            raise SystemExit(130)


class _SkipFileOnlyFilter(logging.Filter):
    """Filter out parent-originated records already written to parent stderr."""

    def filter(self, record: logging.LogRecord) -> bool:
        return not getattr(record, "_auto3d_file_only", False)


def logger_process(
    queue: Queue[LogRecord | None],
    logging_path: str,
    level: int = logging.INFO,
) -> None:
    """A child process for logging all information from other processes.

    Everything the workers log arrives here, and this is the only place that
    decides where it goes. WARNING and above from workers additionally go to
    stderr (records marked ``_auto3d_file_only`` by the parent process's
    run-log handler are written only to the file so parent stderr lines are
    never duplicated); INFO and DEBUG stay in the run log, which is where the
    step-by-step narrative belongs.

    Why the stderr handler exists: a worker's ``logger`` reaches this process
    through a ``QueueHandler`` and nothing else, so with a file as the only
    handler here, a chunk that failed wrote its traceback to
    ``<job_dir>/Auto3D.log`` and told the user nothing. The loss itself was
    visible -- reconciliation names the missing molecules and the run exits 6 --
    but the *cause* was not, so a systematic bug that failed every chunk
    identically was indistinguishable from a batch of hard molecules, and read
    as "N molecules produced no conformer". The same silence covered the "no
    optimized structures were produced" warning and every other worker warning,
    which is why this is fixed at the collector rather than at one call site.

    Stderr, not stdout: ``--json`` promises stdout carries only the document.
    Interactive runs render a live panel on stderr too, so a warning mid-run can
    tear that panel -- an acceptable trade for a diagnosis, and the reason INFO
    is kept out of it.
    """
    # The third spawned worker in this file, and it blocks on queue.get() for
    # the whole run: without this it survives a SIGKILLed parent forever,
    # waiting on an orphaned logging queue.
    _exit_when_parent_dies()
    logger = logging.getLogger("auto3d")
    file_handler = logging.FileHandler(logging_path)
    file_handler.setLevel(level)
    logger.addHandler(file_handler)
    stderr_handler = logging.StreamHandler(sys.stderr)
    stderr_handler.setLevel(logging.WARNING)
    stderr_handler.addFilter(_SkipFileOnlyFilter())
    logger.addHandler(stderr_handler)
    logger.setLevel(level)
    try:
        while True:
            message = queue.get()
            if message is None:
                break
            logger.handle(message)
    except KeyboardInterrupt:
        # Ctrl-C reached this worker directly (process-group SIGINT). The two
        # pipeline workers already convert it into a clean exit code; without
        # the same clause here, the one process whose whole job is to keep the
        # run's diagnostics readable was itself printing
        # "Process SpawnProcess-N: Traceback ..." across them.
        raise SystemExit(130)
    finally:
        logger.removeHandler(file_handler)
        file_handler.close()
        logger.removeHandler(stderr_handler)
        stderr_handler.close()
