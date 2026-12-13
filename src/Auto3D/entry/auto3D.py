#!/usr/bin/env python
"""
Generating low-energy conformers from SMILES.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

from rdkit import Chem

if TYPE_CHECKING:
    from collections.abc import Callable

    from Auto3D.foundation.results import WorkflowResult
    from Auto3D.orchestration.workflow_workers import ProgressEvent

from Auto3D.domain.ranking import ConformerRanker
from Auto3D.engines.batch_opt.batchopt import Optimizer
from Auto3D.engines.isomers import IsomerEngineFactory
from Auto3D.engines.model_factory import create_model, get_device
from Auto3D.engines.models.contract import duplicate_energy_tol_of
from Auto3D.engines.models.preflight import preflight_model
from Auto3D.foundation.config import Auto3DOptions, require_selector
from Auto3D.foundation.exceptions import ConfigurationError, OptimizationError
from Auto3D.foundation.utils.logging_config import configure_logging, get_logger
from Auto3D.foundation.utils.reconciliation import find_smiles_not_in_sdf
from Auto3D.foundation.utils.sdf_io import reorder_sdf
from Auto3D.foundation.utils.smi_io import smiles2smi
from Auto3D.orchestration.chunk_manager import ChunkManager, scaled_batchsize_atoms
from Auto3D.orchestration.job_layout import create_chunk_meta_names
from Auto3D.orchestration.pipeline.input_checks import check_input, check_valid_configuration
from Auto3D.orchestration.workflow import WorkflowOrchestrator

# Pipeline workers live in workflow_workers to break the auto3D<->workflow import
# cycle. Re-exported here for backward compatibility with code/tests that import
# them from Auto3D.entry.auto3D.
from Auto3D.orchestration.workflow_workers import (  # noqa: F401
    isomer_engine_kwargs,
    isomer_wrapper,
    logger_process,
    optim_rank_wrapper,
)

logger = get_logger(__name__)

# Note: TF32 settings are now configured via Auto3D.engines.torch_config.configure_torch()
# and the allow_tf32 option in Auto3DOptions. Configuration is applied at pipeline start.


def main(
    args: Auto3DOptions,
    progress_callback: Callable[[ProgressEvent], None] | None = None,
) -> WorkflowResult:
    """Run the Auto3D conformer generation pipeline.

    Args:
        args: Configuration options as an ``Auto3DOptions`` instance.
        progress_callback: Optional callable invoked with per-step optimizer
            progress events (dicts with ``job``/``step``/``total``/``converged``/
            ``dropped``/``active``) for a live display. Defaults to None, which
            leaves the pipeline behavior unchanged.

    Returns:
        A :class:`Auto3D.foundation.results.WorkflowResult` -- a ``str`` subclass holding
        the output SDF path (so it works anywhere the path string did) plus the
        run's ``n_molecules`` / ``n_conformers`` counts and its ``failures``
        list (input molecule IDs reconciled away as missing from the output,
        see ``WorkflowOrchestrator._finalize_output``).

    Raises:
        ConfigurationError: If path is None, k/window not specified, or the
            configuration (including the optimizing engine name) is
            otherwise invalid.
        FileFormatError: If the input file format is not supported.
        OptimizationError: If no structure converged.
        ModelLoadError: If the optimizing model could not be obtained or
            loaded.
        DependencyError: If a required optional dependency is missing.

        None of the above is a ``SystemExit``: ``main()`` itself catches
        nothing and lets ``WorkflowOrchestrator.run()``'s exceptions (see
        ``WorkflowOrchestrator._validate_input``/``_finalize_output``)
        propagate as-is. Only the CLI layer (``cli/errors.handle_error``)
        converts them to a process exit code; a direct Python-API caller
        gets the exception object.
    """
    # Configure logging based on verbose setting
    configure_logging(verbose=args.verbose)

    # Left deferred (unlike WorkflowOrchestrator below, hoisted to module
    # level): out of scope for that cleanup, which targeted WorkflowOrchestrator
    # specifically. foundation/results.py is not this module's file to
    # restructure.
    from Auto3D.foundation.results import WorkflowResult

    # No start-method call here, deliberately: a library should not globally
    # mutate multiprocessing's start method on behalf of a caller who never
    # asked for it, changing the default for every other pool in the host
    # program.
    #
    # The requirement is real -- the workers run PyTorch, and forking a
    # process that has already initialized a CUDA context yields a broken
    # context in the child, so the run produces no output (surfacing as
    # "no 3D structure converged"). It is met by starting those processes
    # from an explicit spawn context (WorkflowOrchestrator.mp_context) rather
    # than by reconfiguring the interpreter: a default-context pool that has
    # already locked the global method to 'fork' cannot affect us, because we
    # never read the global method.

    orchestrator = WorkflowOrchestrator(args, progress_callback=progress_callback)
    output_path = orchestrator.run()
    # getattr, not a direct attribute access: mirrors the defensive read the
    # CLI already does for n_molecules/n_conformers (cli/commands/run.py), so
    # a test/mock that swaps in a bare stand-in for the orchestrator (e.g.
    # test_mp_start_method.py) still gets a valid WorkflowResult instead of an
    # AttributeError. output_counts, when present, are the eager
    # (n_molecules, n_conformers) FinalizeMixin._finalize_output already
    # computed from the run's own record list; its absence (the same stand-in
    # case) falls back to WorkflowResult's lazy, computed-from-disk count.
    n_molecules, n_conformers = getattr(orchestrator, "output_counts", (None, None))
    return WorkflowResult(
        output_path,
        failures=getattr(orchestrator, "failures", None),
        n_molecules=n_molecules,
        n_conformers=n_conformers,
    )


def smiles2mols(
    smiles: list[str], args: Auto3DOptions, *, parallel_embedding: bool = False
) -> list[Chem.Mol]:
    """Find low-energy conformers for a list of SMILES.

    A convenient single-process function for small batches. For larger batches
    (>150 SMILES), use the ``main()`` function for better performance.

    Single-process is a contract, not an accident: this function runs in the
    caller's own process, so parallel embedding here is governed by the
    ``parallel_embedding`` keyword below and **not** by
    ``Auto3DOptions.use_parallel_embedding``, which this function ignores (that
    field governs ``main()``). Parallel embedding starts worker processes under
    the ``spawn`` context, which re-imports the calling script in every child --
    so it requires that script to be importable without side effects, i.e. to
    keep its work behind an ``if __name__ == "__main__":`` guard. ``main()`` has
    always required that guard and every documented ``main()`` example has one;
    ``smiles2mols`` examples deliberately do not, because the function is the
    convenience API.

    The opt-in is a keyword at the call site rather than something read off the
    config, because the obligation it carries is the *script's*: a config object
    cannot distinguish a field the caller chose from one it is merely carrying
    -- ``replace()`` and every YAML-built config mark all their fields as
    explicitly set -- while a keyword is written by someone who is looking at
    the entry point they have to guard.

    Args:
        smiles: List of SMILES strings to generate conformers for.
        args: Configuration options as an ``Auto3DOptions`` instance.
        parallel_embedding: Embed conformers in parallel worker processes.
            Defaults to False, and is the only switch that turns the pool on
            for this function; ``args.use_parallel_embedding`` is ignored here.
            Pass True only from a script whose work is behind an
            ``if __name__ == "__main__":`` guard, since every worker process
            re-imports that script.

    Returns:
        List of RDKit Mol objects representing low-energy conformers.

    Raises:
        ConfigurationError: If neither k nor window is specified, the
            optimizing engine name is not recognized, the configuration is
            otherwise invalid (e.g. an out-of-range ``gpu_idx``), or an
            option this function cannot honor is requested --
            ``enumerate_tautomer=True`` (no tautomer-enumeration step) or a
            non-``'rdkit'`` ``isomer_engine`` (the RDKit engine is
            hardcoded, so ``mode_oe`` has no effect either). Use ``main()``
            for either of those.
        ModelLoadError: If the optimizing model could not be obtained or
            loaded.
        DependencyError: If a required optional dependency is missing.
        OptimizationError: If no input SMILES embedded a usable 3D conformer,
            so nothing reached the optimizer.
    """
    # Configure logging based on verbose setting (matching main())
    configure_logging(verbose=args.verbose)

    if args.use_parallel_embedding and not parallel_embedding:
        # One line, and only in this direction: the question a debug log has to
        # answer is why a run whose config asked for parallel embedding embedded
        # serially anyway. See the docstring and
        # `Auto3DOptions.use_parallel_embedding` for why the field is not the
        # switch here.
        logger.debug(
            "smiles2mols embeds serially unless parallel_embedding=True is passed at the "
            "call; args.use_parallel_embedding=True governs main(), not this function."
        )

    # Copy the caller's config up front: smiles2mols must not mutate the
    # object it was given. Every assignment below (path, input_format)
    # lands on this private copy; `args` names the private copy, not the
    # caller's object, for the rest of this function.
    args = args.replace()

    # smiles2mols has no tautomer-enumeration step and hardcodes the RDKit
    # isomer engine below (mode_oe only ever affects the omega engine, so it
    # has no effect here regardless) -- silently ignoring these three options
    # would let the caller believe they took effect. Raise instead.
    if args.enumerate_tautomer:
        raise ConfigurationError(
            "smiles2mols does not support enumerate_tautomer=True: it has no "
            "tautomer-enumeration step. Use main() for tautomer enumeration."
        )
    if args.isomer_engine.lower() != "rdkit":
        raise ConfigurationError(
            f"smiles2mols only supports isomer_engine='rdkit', got "
            f"{args.isomer_engine!r}. The RDKit engine is hardcoded here "
            "(mode_oe has no effect either way). Use main() for a "
            "non-RDKit isomer engine."
        )

    # Configure PyTorch settings (TF32, cuDNN benchmark)
    from Auto3D.engines.torch_config import TorchConfig, configure_torch

    torch_config = TorchConfig(allow_tf32=args.allow_tf32)
    configure_torch(torch_config)

    with tempfile.TemporaryDirectory() as tmpdirname:
        path0 = str(Path(tmpdirname) / "smiles.smi")
        smiles2smi(smiles, path0)  # save all SMILES into a smi file
        args.path = path0
        k = args.k
        window = args.window
        require_selector(k, window)
        args.input_format = "smi"

        # Fail fast on an invalid configuration (notably an out-of-range
        # gpu_idx) the same way main() does via WorkflowOrchestrator --
        # check_input alone does not catch this, so without it the error
        # would only surface opaquely deep inside optimization.
        config_errors = check_valid_configuration(args)
        if config_errors:
            raise ConfigurationError("Invalid configuration:\n  - " + "\n  - ".join(config_errors))

        check_input(args)

        # Resolve the engine name and verify the model is obtainable HERE,
        # before the `Optimizer` step below constructs its own copy
        # for real work. A cold cache with no network, a corrupted cached
        # file, or an unwritable cache directory would otherwise surface only
        # deep inside ranking/optimization as an opaque failure.
        preflight_model(args.optimizing_engine)

        # smi to sdf
        meta = create_chunk_meta_names(path0, tmpdirname)
        isomer_kwargs = isomer_engine_kwargs(args)
        # The call's own keyword, never `args.use_parallel_embedding`: the
        # spawn pool would re-import an unguarded caller script in every
        # child, which is why this one entry point takes its opt-in at the
        # call site instead of inheriting the field's default.
        isomer_kwargs["use_parallel_embedding"] = parallel_embedding
        isomer_engine = IsomerEngineFactory.create(
            engine_type="rdkit",
            input_path=path0,
            output_path=meta["enumerated_sdf"],
            smiles_enumerated=meta["smiles_enumerated"],
            smiles_reduced=meta["smiles_reduced"],
            smiles_hashed=meta["smiles_hashed"],
            job_dir=tmpdirname,
            **isomer_kwargs,
        )
        isomer_engine.run()

        # optimize conformers. gpu_idx may be a single int or a list (one
        # entry per GPU, for main()'s multi-process path); smiles2mols is
        # single-process, so only the first index is ever used. Resolved
        # through model_factory.get_device -- the single owner of gpu_idx ->
        # torch.device -- rather than re-building the `cuda:{idx}` string
        # here, which would bypass get_device's own out-of-range GPUError
        # entirely (defense in depth: check_valid_configuration above already
        # range-checks gpu_idx for this entry point, but get_device is where
        # every other caller, incl. calc_spe/opt_geometry/calc_thermo, gets
        # that check).
        if isinstance(args.gpu_idx, int):
            idx = args.gpu_idx
        elif isinstance(args.gpu_idx, list):
            if not args.gpu_idx:
                if args.use_gpu:
                    raise ConfigurationError("gpu_idx must not be empty when use_gpu=True.")
                idx = 0
            else:
                idx = args.gpu_idx[0]
        else:
            raise ConfigurationError(
                f"gpu_idx must be an integer or list of integers, got {args.gpu_idx!r}."
            )
        device = get_device(idx, use_gpu=args.use_gpu)
        # `batchsize_atoms` on the config is a per-gigabyte figure, so this
        # entry point measures memory and scales it exactly as main() does --
        # through the same ChunkManager measurement and the same rule. There
        # is no chunking to do (one process, one input file), so
        # only the memory figure is taken from the manager.
        memory_gb, _, _ = ChunkManager(
            args, Path(path0), "smi", Path(tmpdirname)
        ).calculate_memory_and_chunks()
        batchsize_atoms = scaled_batchsize_atoms(args.batchsize_atoms, memory_gb)
        logger.info(
            f"The available memory is {memory_gb} GB; optimizing in batches of "
            f"{batchsize_atoms} atoms."
        )
        opt_config = args.to_optimization_config(batchsize_atoms=batchsize_atoms)
        # Built in this process, which is also the one that runs the
        # optimization -- `smiles2mols` is single-process, so there is no spawn
        # boundary here, but see `Auto3D.orchestration.workflow_workers.optim_rank_wrapper`
        # for why construction must never be hoisted past the frame that works.
        adapter = create_model(args.optimizing_engine, device)
        opt_engine = Optimizer(
            meta["enumerated_sdf"],
            meta["optimized_og"],
            adapter=adapter,
            device=device,
            config=opt_config,
        )
        wrote_output = opt_engine.run()

        # Optimizer.run() returns False (and does not write
        # meta["optimized_og"]) when meta["enumerated_sdf"] is missing, empty,
        # or contains no parseable record -- which happens here when every
        # input SMILES failed to embed a 3D conformer. Unguarded, ConformerRanker()
        # below would then read a nonexistent path (inside a TemporaryDirectory
        # that is still open at this point, but gone by the time the resulting
        # OSError is seen by a caller working with the returned path) and the
        # failure would surface as an opaque OSError with no indication of the
        # actual cause.
        if not wrote_output:
            raise OptimizationError(
                f"No optimized structures were produced from {meta['enumerated_sdf']!r}: "
                "isomer/embedding produced no usable 3D conformer for any input "
                "SMILES (embedding likely failed for all of them)."
            )

        # Ranking step. The duplicate-energy tolerance comes from the adapter
        # these energies were produced with: how far two optimizations of one
        # minimum land apart is a property of the engine, and the filter is a
        # lower layer that cannot ask which engine ran. Every bundled adapter
        # carries the shipped constant, so this is the 3.2.1 value unless an
        # adapter sets its own. Through the accessor, not the attribute:
        # `create_model` returns the ModelAdapter Protocol, which does not
        # require the member (see `duplicate_energy_tol_of`).
        rank_engine = ConformerRanker(
            meta["optimized_og"],
            meta["output"],
            args.threshold,
            k=k,
            window=window,
            duplicate_energy_tol=duplicate_energy_tol_of(adapter),
        )
        _ = rank_engine.run()
        conformers = reorder_sdf(meta["output"], path0)

        # Reconcile inputs against outputs: smiles2mols never runs
        # encode_ids/decode_ids -- path0 already holds the same (InChIKey-based)
        # ids that ranking/reorder_sdf wrote to meta["output"] -- so this is
        # already the right pair to compare, no decoding needed. This call's
        # own logging is the report; smiles2mols keeps its `list[Chem.Mol]`
        # return type (unlike main(), nothing here reads a `.failures` carrier
        # today) so a missing input surfaces in the log rather than silently
        # nowhere, closing the "zero production callers" gap for this path too.
        find_smiles_not_in_sdf(path0, meta["output"])

        logger.info("Energy unit: Hartree if implicit.")
    return conformers
