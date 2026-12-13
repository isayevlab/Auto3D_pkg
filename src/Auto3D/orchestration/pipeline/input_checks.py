"""Input and configuration checks that run before a pipeline starts.

Everything here inspects what the *caller* supplied -- the input file, its
format, the option object -- and runs in the process that parses the
configuration, before any worker is forked. It was in ``utils/validation.py``,
from where it reached up into ``Auto3D.engines.models`` through two function-scope
imports that existed solely to avoid an import cycle. Those are module-scope
imports now: this package sits above the model layer, so it may simply say so.

Named ``input_checks`` rather than ``preflight`` deliberately. ``models/
preflight.py`` already exists and resolves a model *name* in the parent process
before forking; a second ``preflight`` module checking input files would be one
of the near-identical name pairs this codebase has been burned by.
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from rdkit import Chem

from Auto3D.domain.stereochemistry import count_unspecified_stereo
from Auto3D.engines.models.loading import load_custom_nnp
from Auto3D.engines.models.policy import (
    check_gpu_requested,
    has_dummy_atoms,
    requires_aimnet,
)
from Auto3D.engines.models.preflight import classify_engine, resolve_engine_name
from Auto3D.foundation.config import require_selector
from Auto3D.foundation.exceptions import (
    ConfigurationError,
    DependencyError,
    FileFormatError,
    GPUError,
    InputValidationError,
    ModelLoadError,
)
from Auto3D.foundation.utils.logging_config import get_logger
from Auto3D.foundation.utils.sdf_io import classify_records, skip_message
from Auto3D.foundation.utils.smi_io import iter_smi_records

if TYPE_CHECKING:
    from Auto3D.foundation.config import Auto3DOptions

logger = get_logger(__name__)


def check_input(args: Any) -> None:
    """Check the input file and give recommendations.

    This function validates the input arguments and the input file format,
    checking for compatibility with the selected isomer and optimizing engines.

    Args:
        args: Arguments object containing Auto3D configuration options.
            Expected attributes:
            - use_gpu: Whether to use GPU acceleration
            - isomer_engine: Engine for isomer enumeration ('rdkit' or 'omega')
            - optimizing_engine: Engine for geometry optimization ('ANI2x', 'ANI2xt', 'AIMNET', or path)
            - input_format: Input file format ('smi' or 'sdf')
            - path: Path to input file
            - enumerate_isomers: Whether to enumerate stereoisomers

            ``opt_steps`` is no longer read here: its minimum lives in
            ``Auto3D.foundation.config.FIELD_BOUNDS`` and is enforced when the
            configuration is constructed, not when it is used.

    Returns:
        None. The function prints recommendations.

    Raises:
        GPUError: If GPU is requested but not available.
        DependencyError: If required dependency not available (OpenEye, TorchANI).
        ConfigurationError: If the optimizing engine cannot represent the input
            molecules (charged, or outside the ANI element set).
        ModelLoadError: If custom NNP cannot be loaded.
    """
    logger.info("Checking input file...")

    # Check --use_gpu. Delegates to check_gpu_requested so this and
    # check_valid_configuration can never drift onto different wording or a
    # different exception type again.
    check_gpu_requested(args.use_gpu)

    isomer_engine = args.isomer_engine
    if ("OE_LICENSE" not in os.environ) and (isomer_engine == "omega"):
        raise DependencyError(
            "Omega is used as the isomer engine, but OE_LICENSE is not detected. Please use rdkit.",
            dependency_name="openeye",
        )

    # Check the installation for open toolkits, torchani
    if args.isomer_engine == "omega":
        try:
            from openeye import oechem  # noqa: F401
        except ImportError:
            raise DependencyError(
                "Omega is used as isomer engine, but openeye toolkits are not installed.",
                dependency_name="openeye",
            )

    enumerate_tautomer = bool(getattr(args, "enumerate_tautomer", False))
    tauto_engine = getattr(args, "tauto_engine", None)
    if enumerate_tautomer and isinstance(tauto_engine, str) and tauto_engine.lower() == "oechem":
        try:
            from openeye import oechem  # noqa: F401
        except ImportError:
            raise DependencyError(
                "OEChem is used as tautomer engine, but openeye toolkits are not installed.",
                dependency_name="openeye",
            )
        if "OE_LICENSE" not in os.environ:
            raise DependencyError(
                "OEChem is used as the tautomer engine, but OE_LICENSE is not detected. "
                "Please use rdkit.",
                dependency_name="openeye",
            )

    engine_spec = classify_engine(args.optimizing_engine)

    if engine_spec.kind == "ani":
        # ANI2xt needs torchani too -- its AEV computer is built from
        # torchani.AEVComputer (engines/models/ani2xt.py), it just does not
        # need torchani's pretrained ensemble weights the way ANI2x does.
        # Caught here, in the parent, rather than left for a worker to hit:
        # inside a worker the missing import surfaces at model construction
        # (create_model raises DependencyError), which stops that worker,
        # and the run's exit code is then decided by output reconciliation
        # -- so it ends as a convergence failure (OptimizationError, exit 7)
        # rather than a dependency error (exit 3).
        try:
            import torchani  # noqa: F401
        except ImportError:
            raise DependencyError(
                f"{engine_spec.canonical} is used as optimizing engine, "
                "but TorchANI is not installed.",
                dependency_name="torchani",
            )

    if engine_spec.kind == "custom_path":
        # Validate that a custom NNP path loads (TorchScript archive or eager
        # nn.Module); shared load contract -- see Auto3D.engines.models.loading.
        # Reached only when classify_engine determined the engine really is a
        # custom local model path, so CWD files named AIMNET, ANI2x, ANI2xt, or
        # aimnet2-* never trigger load_custom_nnp.
        try:
            load_custom_nnp(args.optimizing_engine, torch.device("cpu"))
        except ModelLoadError as e:
            raise ModelLoadError(
                "A path to a user NNP is used as optimizing engine, but it cannot be loaded. "
                f"{e} See this link for information about saving and loading models: "
                "https://pytorch.org/tutorials/beginner/saving_loading_models.html#save-load-entire-model"
            ) from e

    # No opt_steps check here any more. It hand-wrote `< 10` while
    # Auto3D.foundation.config.FIELD_BOUNDS declared ("ge", 1) -- two minimums for one
    # option (see that table's comment). FIELD_BOUNDS now declares 10 and is
    # enforced by Auto3DOptions._normalize_and_validate's call to check_field_bounds,
    # so every entry point rejects opt_steps=5 at construction, before this
    # function is reached and before any banner prints.

    # Check the input format
    if args.input_format == "smi":
        ANI, only_aimnet_smiles = check_smi_format(args)
    elif args.input_format == "sdf":
        ANI, only_aimnet_smiles = check_sdf_format(args)
    else:
        raise FileFormatError(
            f"Input file type is not supported. Only .smi and .sdf are supported, "
            f"but input_format is {args.input_format!r}."
        )

    logger.info("Suggestions for choosing isomer_engine and optimizing_engine: ")
    if ANI:
        logger.info("\tIsomer engine options: RDKit and Omega.")
        logger.info(
            "\tOptimizing engine options: AIMNET (or an aimnet registry name like "
            "aimnet2-2025), ANI2x, ANI2xt, or your own NNP."
        )
    else:
        logger.info("\tIsomer engine options: RDKit and Omega.")
        logger.info(
            "\tOptimizing engine options: AIMNET (or an aimnet registry name like "
            "aimnet2-2025), or your own NNP."
        )
        if engine_spec.kind == "ani":
            raise ConfigurationError(
                f"{engine_spec.canonical} does not cover: {only_aimnet_smiles}. A "
                "molecule requires AIMNET or your own NNP if it has an element "
                "outside the ANI training set, a nonzero net charge, or "
                "unpaired (radical) electrons.",
                hint_key="aimnet_rejected_input",
            )


#: How many dummy-atom record IDs the up-front warning names before it stops.
#: An R-group-only input file would otherwise put every one of its IDs on a
#: single log line; five is enough to recognize the problem, and the per-record
#: warnings downstream name the rest as they are reached.
_MAX_DUMMY_IDS_REPORTED = 5


def _warn_about_dummy_atom_records(ids: list[str]) -> None:
    """Announce, once per input check, the records a dummy atom will cost.

    Deliberately a warning and not an exception: every seam that consumes a
    record skips a dummy-atom record on its own, so the rest of the file still
    runs, and reconciliation names the missing IDs at the end. What this adds is
    *when* the user hears about it -- at submission time, before a long run,
    rather than scattered through its log.

    Shared by :func:`check_smi_format` and :func:`check_sdf_format` so the two
    formats cannot drift into reporting the same defect differently
    (which is also why ``has_dummy_atoms`` itself has one definition).

    Args:
        ids: Input IDs of the records carrying a dummy atom. Empty means
            nothing is logged.
    """
    if not ids:
        return
    shown = ids[:_MAX_DUMMY_IDS_REPORTED]
    listed = ", ".join(shown)
    if len(ids) > len(shown):
        listed += f", ... ({len(ids) - len(shown)} more)"
    logger.warning("%d record(s) contain dummy atoms and will be skipped: %s", len(ids), listed)


def _warn_about_unspecified_stereo_records(records: list[tuple[str, str, int]]) -> None:
    """One ``UserWarning`` per input check for every record left with
    unspecified stereo under ``enumerate_isomers=False``, instead of
    one warning per record.

    For exactly one record the wording is the pre-existing single-record
    message, unchanged: four tests in ``tests/test_smiles_stereo_warning.py``
    pin that text verbatim, and it already names the one record precisely.
    For more than one, the message aggregates in the same shape
    :func:`_warn_about_dummy_atom_records` uses for the up-front dummy-atom
    warning, including the same ``_MAX_DUMMY_IDS_REPORTED`` cap on how many
    ids it lists.

    Args:
        records: ``(smiles, mol_id, unspecified_stereo_count)`` for every
            record left with open stereo. Empty means nothing is warned.
    """
    if not records:
        return
    if len(records) == 1:
        smiles, _mol_id, count = records[0]
        msg = (
            f"{smiles} contains {count} unspecified stereo element(s) "
            "(atomic stereo centers and/or double-bond geometry), but "
            "enumerate_isomers=False, so its conformers will be a mixture "
            "of configurations -- or one arbitrary configuration. "
            "Please use enumerate_isomers=True so that Auto3D can enumerate "
            "the unspecified stereo elements."
        )
        warnings.warn(msg, UserWarning)
        return
    shown = records[:_MAX_DUMMY_IDS_REPORTED]
    listed = ", ".join(mol_id for _smiles, mol_id, _count in shown)
    if len(records) > len(shown):
        listed += f", ... ({len(records) - len(shown)} more)"
    warnings.warn(
        f"{len(records)} record(s) have unspecified stereo elements (atomic "
        "stereo centers and/or double-bond geometry), but "
        "enumerate_isomers=False, so their conformers will each be a mixture "
        "of configurations -- or one arbitrary configuration: "
        f"{listed}. Please use enumerate_isomers=True so that Auto3D can "
        "enumerate the unspecified stereo elements.",
        UserWarning,
    )


def check_smi_format(args: Any) -> tuple[bool, list[str]]:
    """Check the SMILES input file format and validate molecules.

    Args:
        args: Arguments object containing Auto3D configuration options.
            Expected attributes:
            - path: Path to the input SMILES file
            - enumerate_isomers: Whether to enumerate stereoisomers

    Returns:
        A tuple containing:
            - ANI: Boolean indicating if all molecules are compatible with ANI models
            - only_aimnet_smiles: List of SMILES that require AIMNET (contain non-ANI elements or charged)

    Raises:
        InputValidationError: If a non-blank line lacks a SMILES and an ID.
    """
    ANI = True

    # iter_smi_records is the single parser for this format: it already
    # skips blank lines and '#'-prefixed comments the same way
    # cli.commands.validate.validate_smiles_file does, and its on_malformed
    # ("raise") gives the same InputValidationError for a line missing an ID,
    # so `auto3d validate` and this check cannot silently disagree about
    # what a well-formed line looks like. The parser also tolerates ragged
    # rows (extra whitespace columns beyond SMILES+ID), matching the chunk
    # loader's usecols=[0, 1].
    # Kept as (SMILES, ID) pairs, read once: the dummy-atom warning below has to
    # name the records the way the user wrote them, and a second pass over the
    # file to recover the IDs could disagree with this one.
    smi_records = [
        (smiles, mol_id)
        for _line_no, smiles, mol_id in iter_smi_records(args.path, on_malformed="raise")
    ]
    logger.info(f"\tThere are {len(smi_records)} SMILES in the input file {args.path}.")

    # One pass, one parse per record: the open-stereo warning and the
    # engine/dummy-atom classification both read off this same loop, so there
    # is one place to come to a conclusion about a given record, not two
    # that could disagree.
    #
    # The stereo half warns about every stereo element the input leaves open --
    # tetrahedral centers AND double-bond geometry: checking only ATOM centers
    # (via CalcNumUnspecifiedAtomStereoCenters) would let an
    # unspecified C=C pass silently. With enumerate_isomers=False,
    # "OC(=O)C=CC(=O)O" embeds as fumaric AND maleic acid (~5 kcal/mol apart)
    # under one species id, and "CC=CC" embeds as a mixture of both geometries
    # under one species id -- in both cases the user gets a molecule they did
    # not submit. count_unspecified_stereo is the same
    # predicate RDKitSdfIsomer uses, so the SMILES and SDF paths agree.
    only_aimnet_smiles = []
    dummy_atom_ids: list[str] = []
    unspecified_stereo_records: list[tuple[str, str, int]] = []
    for smiles, mol_id in smi_records:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            if not args.enumerate_isomers:
                warnings.warn(f"Failed to parse SMILES: {smiles}", UserWarning)
            logger.warning(f"Skipping invalid SMILES: {smiles}")
            continue

        if has_dummy_atoms(mol):
            # Collected, then skipped -- before BOTH remaining checks.
            #
            # Not folded into the engine question: atomic number 0 is outside
            # ANI_ELEMENTS, so counting this record would make check_input raise
            # "ANI2xt does not cover: [...]" for an ANI run, the opposite of
            # the dummy-atom contract (warned about and skipped, never fatal), and it
            # must not decide anything on behalf of the records that stay.
            #
            # And not warned about for open stereo either: "set
            # enumerate_isomers=True so Auto3D can enumerate the unspecified
            # stereo elements" is advice about a record that will be skipped at
            # every seam downstream -- it tells the user to change a setting
            # that cannot affect this molecule's absence from the output.
            dummy_atom_ids.append(mol_id)
            continue

        if not args.enumerate_isomers:
            c = count_unspecified_stereo(mol)
            if c > 0:
                unspecified_stereo_records.append((smiles, mol_id, c))

        if requires_aimnet(mol):
            ANI = False
            only_aimnet_smiles.append(smiles)
    _warn_about_dummy_atom_records(dummy_atom_ids)
    _warn_about_unspecified_stereo_records(unspecified_stereo_records)
    # Logged here, after the dummy-atom warning rather than beside the record
    # count above: "All SMILES and IDs are valid." immediately followed by "N
    # record(s) contain dummy atoms and will be skipped" reads as a
    # reassurance the next line contradicts. `check_sdf_format` already warns
    # before its own "All conformers and IDs are valid." line, so the two
    # formats now sequence the same two lines the same way. The claim itself is
    # unchanged -- it is about the file's shape (every non-blank line carries a
    # SMILES and an ID), which `iter_smi_records(on_malformed="raise")` above
    # has already established.
    logger.info("\tAll SMILES and IDs are valid.")
    return ANI, only_aimnet_smiles


def check_sdf_format(args: Any) -> tuple[bool, list[str]]:
    """Check the SDF input file format and validate molecules.

    This function validates the format of the input SDF file, checking the properties
    for each molecule in the input file.

    Reads through :func:`Auto3D.foundation.utils.sdf_io.classify_records`, the
    one record policy, but reports a deliberate *subset* of what it finds: an
    unparseable record is named (in the shared wording) and a dummy-atom
    record is announced, while a record with implicit hydrogens is counted and
    passed over in silence, because ``main()``'s SDF isomer engine adds
    hydrogens and re-embeds every record it keeps. That divergence is pinned
    in ``tests/test_record_policy_agreement.py``, in
    ``test_check_sdf_format_reads_through_the_record_policy``.

    Args:
        args: Arguments object containing Auto3D configuration options.
            Expected attributes:
            - path: Path to the input SDF file
            - enumerate_isomers: Whether to enumerate stereoisomers

    Returns:
        A tuple containing:
            - ANI: Boolean indicating if all molecules are compatible with ANI models
            - only_aimnet_ids: List of molecule IDs that require AIMNET

    Raises:
        InputValidationError: If molecule ID is empty (_Name property is empty).
    """
    # `classify_records` (Auto3D.foundation.utils.sdf_io) owns the one read and
    # the one partition, so this check and every per-record reader judge a
    # record by the same predicate instead of each hand-rolling a None
    # test of its own.
    classified = classify_records(args.path)

    # Only the unparseable records are reported here, deliberately -- NOT
    # `classified.log_skipped()`, which would also warn about a record with
    # implicit hydrogens. For `main()`'s SDF route that record is legitimate
    # input: the isomer engine calls AddHs and re-embeds every record it
    # keeps, so a heavy-atom skeleton reaches the optimizer H-complete.
    # Warning "skipping" about a record that is in fact processed would be
    # false. A dummy-atom record IS skipped there (adding hydrogens cannot
    # turn an R-group placeholder into a species), and is announced once below
    # through the shared `_warn_about_dummy_atom_records`.
    for position in classified.unparseable:
        logger.warning(skip_message("unparseable"), position)

    for mol in classified.parsed:
        if len(mol.GetProp("_Name")) == 0:
            # Same defect as check_smi_format's missing-ID check above --
            # both must raise the same Auto3DError subclass so the CLI shows
            # the same hint and exit code regardless of input format.
            raise InputValidationError("Empty molecule ID (empty _Name property)")

    dummy_atom_ids: list[str] = []
    only_aimnet_ids: list[str] = []
    ANI = True
    for mol in classified.parsed:
        mol_id = mol.GetProp("_Name")
        if has_dummy_atoms(mol):
            # Same reasoning as check_smi_format's branch: collected for the
            # one up-front warning, excluded from the engine question.
            #
            # Asked of the record, NOT read off `classified.skipped` filtered
            # to "dummy_atoms". `record_skip_reason` checks implicit hydrogens
            # first, so a flat `*CCO` -- the ordinary shape of a fragment
            # exported from a drawing program, and the input most likely to be
            # an R-group file -- is classified "implicit_hydrogens" even though
            # it also carries a dummy atom. Keying the announcement off the
            # classification would leave exactly that file unannounced.
            dummy_atom_ids.append(mol_id)
            continue

        if requires_aimnet(mol):
            ANI = False
            only_aimnet_ids.append(mol_id)

    _warn_about_dummy_atom_records(dummy_atom_ids)

    # `parsed`, not `kept`: this count is of the *input* file, and a record
    # that is in the file has to be counted whether or not it will survive the
    # pipeline.
    logger.info(f"\tThere are {len(classified.parsed)} conformers in the input file {args.path}.")
    logger.info("\tAll conformers and IDs are valid.")

    if args.enumerate_isomers:
        msg = (
            "Enumerating stereocenters of an SDF file could change the conformers of the input file. "
            "Please use enumerate_isomers=False."
        )
        warnings.warn(msg, UserWarning)
    return ANI, only_aimnet_ids


def check_valid_configuration(options: Auto3DOptions) -> list[str]:
    """Validate an ``Auto3DOptions`` for things its own construction cannot check.

    Takes the configuration **object**, not a copy of its field names, so
    there is nothing here that can disagree with ``Auto3DOptions`` about
    what an unspecified option means, and nothing here that fails to see
    every other field. Both call sites (``auto3D.py``'s ``smiles2mols`` and
    ``workflow.py``'s ``WorkflowOrchestrator._validate_input``) read every
    value straight off an ``Auto3DOptions`` they already have.

    ``Auto3DOptions`` is the authoritative schema, so what belongs here is only
    what a dataclass cannot decide for itself: whether the input file exists,
    whether a selector was chosen, whether the requested GPU index exists on
    *this* machine, whether the engine name resolves in the model registry, and
    whether the OpenEye license the chosen engines need is present in the
    environment. Everything checkable from the values alone -- numeric bounds
    (``FIELD_BOUNDS``, including ``opt_steps >= 10``), the isomer/tautomer
    engine whitelists (``ENGINE_CHOICES``), and selector mutual exclusion --
    has already run in ``Auto3DOptions._normalize_and_validate``, so
    re-checking it here would be the duplicate this change removes.

    Args:
        options: The configuration to check. Any object exposing
            ``Auto3DOptions``'s attributes works, matching ``check_input``.

    Returns:
        List of error messages. Empty list if configuration is valid.

    Raises:
        GPUError: `use_gpu` is True and no CUDA device is visible, or
            `use_gpu` is True and `gpu_idx` names a device that does not
            exist. Both are raised immediately (not folded into the
            returned `errors` list) so every caller of this function --
            main() via WorkflowOrchestrator._validate_input, and
            smiles2mols -- gets the same fatal GPUError that check_input
            (the no-CUDA case) and get_device (the out-of-range case)
            already raise for the identical condition. See
            check_gpu_requested for the no-CUDA rationale.
    """
    path = options.path
    use_gpu = options.use_gpu
    gpu_idx = options.gpu_idx
    isomer_engine = options.isomer_engine

    errors: list[str] = []

    # Check path
    if path is None:
        errors.append("Input path must be provided.")
    elif not Path(path).exists():
        errors.append(f"Input path does not exist: {path}")

    # Check k and window
    try:
        require_selector(options.k, options.window)
    except ConfigurationError as exc:
        errors.append(str(exc))

    # Check GPU configuration. Raises immediately rather than appending to
    # `errors`: every caller wraps a non-empty `errors` list into a single
    # ConfigurationError, which would show the CLI's "config init" hint --
    # unrelated to a GPU problem. Also means the gpu_idx range check below
    # only runs once CUDA is confirmed available, so an unavailable-CUDA box
    # never sees a confusing second "0 available GPUs" message.
    check_gpu_requested(use_gpu)

    # Checked the same way as the GPU-availability guard just above --
    # raised immediately, not folded into `errors` -- so an invalid or
    # out-of-range --gpu-idx exits 4 (GPUError) on every entry point instead of
    # 2 (ConfigurationError) on this one. Wording copies get_device's own
    # GPUError (model_factory.py) for the same `0 <= idx < device_count` check
    # (and also rejects empty lists / booleans / non-integers, matching
    # config.py), sharing hint_key="gpu_index_out_of_range" so
    # cli.errors.get_error_hint's table is the single source for the flag hint.
    if use_gpu:
        device_count = torch.cuda.device_count()
        if isinstance(gpu_idx, bool):
            raise GPUError(
                f"GPU index {gpu_idx!r} is invalid: expected a non-negative integer.",
                hint_key="gpu_index_out_of_range",
            )
        if isinstance(gpu_idx, int):
            if not 0 <= gpu_idx < device_count:
                raise GPUError(
                    f"GPU index {gpu_idx} is invalid: {device_count} CUDA "
                    f"device(s) visible, so valid indices are "
                    f"0-{device_count - 1}.",
                    hint_key="gpu_index_out_of_range",
                )
        elif isinstance(gpu_idx, list):
            if not gpu_idx:
                raise GPUError(
                    "GPU index list must not be empty when use_gpu=True.",
                    hint_key="gpu_index_out_of_range",
                )
            for idx in gpu_idx:
                if isinstance(idx, bool) or not isinstance(idx, int) or not 0 <= idx < device_count:
                    raise GPUError(
                        f"GPU index {idx} is invalid: {device_count} CUDA "
                        f"device(s) visible, so valid indices are "
                        f"0-{device_count - 1}.",
                        hint_key="gpu_index_out_of_range",
                    )
        else:
            raise GPUError(
                f"GPU index {gpu_idx!r} is invalid: expected a non-negative integer "
                "or list of integers.",
                hint_key="gpu_index_out_of_range",
            )
    else:
        if isinstance(gpu_idx, list):
            if not gpu_idx:
                errors.append("gpu_idx list must not be empty.")
            elif any(
                isinstance(idx, bool) or not isinstance(idx, int) or idx < 0 for idx in gpu_idx
            ):
                errors.append(f"gpu_idx must contain non-negative integers, got {gpu_idx!r}.")
        elif isinstance(gpu_idx, bool) or not isinstance(gpu_idx, int) or gpu_idx < 0:
            errors.append(f"gpu_idx must be a non-negative integer, got {gpu_idx!r}.")

    # Resolve rather than prefix-match: `aimnet2-2025x` starts with "aimnet2",
    # so a prefix-match here would wrongly pass an unregistered name through,
    # only to fail inside a worker where optim_rank_wrapper's per-chunk
    # handler swallows it. The registry lookup is a pure offline dict read
    # against a bundled YAML, so validating costs nothing.
    try:
        resolve_engine_name(options.optimizing_engine)
    except ConfigurationError as exc:
        errors.append(str(exc))

    # Both isomer_engine and tauto_engine are validated against
    # Auto3D.foundation.config.ENGINE_CHOICES and enforced by
    # Auto3DOptions._normalize_and_validate, so an unrecognized value cannot reach this
    # function; no separate whitelist is needed here.
    #
    # The license checks below stay: they are about the *environment*, not about
    # the value, so no amount of construction-time validation can answer them.

    # Check OpenEye license for omega
    if isomer_engine.lower() == "omega" and "OE_LICENSE" not in os.environ:
        errors.append("OpenEye license (OE_LICENSE) not found but omega isomer_engine is selected.")

    if (
        options.enumerate_tautomer
        and options.tauto_engine.lower() == "oechem"
        and "OE_LICENSE" not in os.environ
    ):
        errors.append("OpenEye license (OE_LICENSE) not found but oechem tauto_engine is selected.")

    return errors
