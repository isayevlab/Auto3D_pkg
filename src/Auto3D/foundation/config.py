"""
Configuration classes for Auto3D.

``Auto3DOptions`` is a pydantic model; the smaller helper configs below are
still plain dataclasses. It is the single declaration of these 28 fields:
``cli/config_schema.py`` builds options through it rather than declaring its
own copy, so nothing needs a parity test to keep two declarations in step.

``extra="forbid"`` means an unknown key is an error rather than a silently
ignored typo -- the behavior the CLI already had, now on every entry point
including the Python API.
"""

import math
import operator
import warnings
from dataclasses import dataclass
from pathlib import PurePath
from typing import Any

from pydantic import BaseModel, ConfigDict, field_validator, model_validator
from pydantic import ValidationError as PydanticValidationError

from Auto3D.foundation.constants import (
    DEFAULT_BATCHSIZE_ATOMS,
    DEFAULT_CAPACITY,
    DEFAULT_CONVERGENCE_THRESHOLD,
    DEFAULT_OPT_STEPS,
    DEFAULT_PATIENCE,
    DEFAULT_RMSD_THRESHOLD,
    FIRE_CONSTANT_SETS,
)
from Auto3D.foundation.exceptions import ConfigurationError

# Single source of truth for the numeric bounds every entry point must
# enforce. Both of them reach it through the same validator
# (Auto3DOptions._normalize_and_validate below), since the CLI builds this very
# model via cli/config_schema.build_cli_config rather than a schema of its own.
# Keeping one table -- rather than a hand-maintained bound list in each place --
# is the point of this phase: a bound added/changed here takes effect on every
# path with no second edit.
#
# name -> (comparison, limit). A field's value must satisfy
# ``value <comparison> limit``; see _BOUND_OPS for the supported set.
FIELD_BOUNDS: dict[str, tuple[str, float]] = {
    "k": ("ge", 1),
    "window": ("gt", 0),
    "isomer_threads": ("ge", 1),
    # 10, not 1. This table declared ("ge", 1) while utils/validation.py
    # hand-wrote `< 10` twice -- in check_input and again in
    # check_valid_configuration -- so one option had two different minimums and
    # opt_steps=5 was accepted by the config model on both entry points, printed
    # a banner, and only then failed at run start. 10 is the surviving number
    # because it is
    # the one the optimizer is actually built around, not merely the incumbent:
    # batch_opt/optimization_engine.py's n_steps checks "have all structures
    # converged?" only on `istep % 10 == 0`, emits progress events on the same
    # cadence, and guards its stats print with an explicit `n >= 10` to avoid
    # `n // 10 == 0`. Below 10 steps none of those fire, so the loop has no
    # early exit, no progress, and no reporting -- a regime its own code
    # special-cases. Physically, a FIRE run needs several steps just to build
    # up velocity and timestep, so fewer than 10 cannot converge a real
    # geometry and would hand back an unconverged structure labeled as
    # optimized. Loosening to 1 would have accepted exactly that; the two local
    # checks are deleted instead and this is now the sole declaration.
    "opt_steps": ("ge", 10),
    "convergence_threshold": ("gt", 0),
    "patience": ("ge", 1),
    "threshold": ("gt", 0),
    "batchsize_atoms": ("ge", 1),
    "parallel_workers": ("ge", 1),
    "parallel_embedding_threshold": ("ge", 1),
    "memory": ("ge", 1),
    "capacity": ("ge", 1),
    "max_confs": ("ge", 1),
}

# The subset of FIELD_BOUNDS where None/False mean "not specified" (dynamic/
# default behavior) rather than an actual value to bounds-check -- k/window
# are alternative selection strategies that default to "unset", and memory/
# max_confs/parallel_workers each have a documented "None means auto-detect/
# dynamic" meaning (see their Auto3DOptions docstrings and the ``int | None``
# typing that goes with them).
#
# The other eight FIELD_BOUNDS entries (isomer_threads, opt_steps,
# convergence_threshold, patience, threshold, batchsize_atoms,
# parallel_embedding_threshold, capacity) have no such "unset" meaning -- they
# always have a concrete default already, so there is nothing for None/False to
# opt out of -- and they are typed as plain `int`/`float` (not `| None`), so
# pydantic already rejects None there on construction. Before this constant
# existed, the loop below skipped None/False for *every* field in the table, so
# passing e.g. ``threshold=None`` straight to Auto3DOptions (a dataclass with no
# type-coercion step) was silently accepted while the CLI's schema rejected it
# -- the same entry-point-dependent divergence this phase closed for k/window/
# memory/max_confs, just left open for the rest. Scoping the skip to exactly
# this set, rather than every key in FIELD_BOUNDS, is what closes it: an
# explicit None/False on any of the other eight now falls through to the same
# comparison (and the same ConfigurationError) on both entry points instead of
# being silently waved through on the Auto3DOptions side only.
SENTINEL_FIELDS: frozenset[str] = frozenset(
    {"k", "window", "memory", "max_confs", "parallel_workers"}
)

# Mutually-exclusive conformer-selection strategies (see
# check_selectors_mutually_exclusive below). Exposed as a shared tuple --
# rather than left implicit in that function's body -- so other call sites
# that need to know which fields are alternative selectors, not just whether
# a given combination is invalid, use the same list instead of hardcoding
# "k"/"window" a second time. cli/config_schema.py's merge_configs is exactly
# such a site: an explicit CLI override of one selector must clear every
# *other* selector from the base config (so an override substitutes for the
# file's selector instead of accumulating alongside it), which requires
# knowing the full set of selector field names, not just how to reject an
# invalid combination of them. Adding a third selector needs only one edit,
# here, to take effect on both the rejection (below) and the substitution
# (merge_configs).
SELECTOR_FIELDS: tuple[str, ...] = ("k", "window")

# The permitted values for the two enumerable engine fields, in one table, for
# the same reason FIELD_BOUNDS holds the numeric bounds: the alternative is the
# same whitelist hand-written once per validator, drifting silently.
# This table is the one copy: ``Auto3DOptions._normalize_and_validate`` checks
# every enumerable field against it (via ``check_engine_choices``), and no
# other site carries a whitelist -- ``check_valid_configuration``
# (``orchestration/pipeline/input_checks.py``) relies on that instead of its
# own.
#
# Checked by Auto3DOptions._normalize_and_validate below, which already
# lowercases both fields, so both entry points get the check rather than only
# the ones that reach some downstream validator.
#
# ``mode_oe`` is deliberately absent: its documented values are omega modes
# nothing validates today, and adding a constraint here would be a new
# restriction rather than the consolidation of an existing one.
ENGINE_CHOICES: dict[str, tuple[str, ...]] = {
    "isomer_engine": ("rdkit", "omega"),
    "tauto_engine": ("rdkit", "oechem"),
}

# Built-in engine names mapped to the exact spelling the model factory compares
# against, so `--engine ani2x` and `--engine ANI2X` both store "ANI2x".
# Applied by ``Auto3DOptions._normalize_and_validate``, so it is a
# normalization both entry points get, like the two engine fields'
# lowercasing.
# A pure case table, so it carries no dependency on the model layer -- registry
# names and custom paths are absent and pass through verbatim.
ENGINE_CANONICAL_CASE: dict[str, str] = {
    "ANI2X": "ANI2x",
    "ANI2XT": "ANI2xt",
    "AIMNET": "AIMNET",
}

_BOUND_OPS: dict[str, tuple[object, str]] = {
    "ge": (operator.ge, ">="),
    "gt": (operator.gt, ">"),
}


def _format_validation_error(exc: PydanticValidationError) -> str:
    """Pydantic's error report as one line per offending field.

    Kept close to pydantic's own wording -- it names the field and the value it
    received, which is the useful part -- but flattened, because the default
    multi-line rendering inside a CLI error panel is unreadable.
    """
    parts = []
    for err in exc.errors():
        field = ".".join(str(p) for p in err["loc"]) or "<config>"
        parts.append(f"{field}: {err['msg']}")
    return "; ".join(parts)


def check_field_bounds(values: dict) -> None:
    """Validate ``values`` (field name -> value) against ``FIELD_BOUNDS``.

    Called from ``Auto3DOptions``'s ``_normalize_and_validate`` model
    validator, so every entry point -- the Python API, ``auto3d run``, a ``-c``
    config file and the legacy YAML form -- rejects the same out-of-range values
    with the same message, on every path instead of just one.

    A value of ``None`` or ``False`` means "not specified" (dynamic/default
    behavior) only for the fields in ``SENTINEL_FIELDS`` (k, window,
    max_confs, memory, parallel_workers) and is skipped there, matching those
    fields' documented sentinel conventions. Every other bounded field has no
    "unset" meaning and must reject ``None``/``False`` just like any other
    out-of-range value (see
    ``SENTINEL_FIELDS``'s docstring). Fields missing from ``values`` are
    skipped too, so callers may pass a partial mapping.

    Raises:
        ConfigurationError: naming the field and the received value.
    """
    for name, (kind, limit) in FIELD_BOUNDS.items():
        if name not in values:
            continue
        value = values[name]
        if name in SENTINEL_FIELDS and (value is None or value is False):
            continue
        # `k=True` would pass every gate and mean k=1 if not rejected here:
        # bool is a subclass of int, so operator.ge(True, 1) is True, and
        # `top_k`'s `if k == 1` would then match. Harmless in effect, but
        # `k: int | bool = False` advertises a
        # bool where only `False` was ever meant as a sentinel, so `True` is a
        # value the type says is legal and nothing gives a meaning to. Rejected
        # rather than silently reinterpreted -- a caller who wrote it meant
        # something, and it was not "one conformer".
        if value is True:
            raise ConfigurationError(
                f"{name} must be a number, got True. Only False is a sentinel "
                f"here (meaning 'not specified'); write {name}=1 for one."
            )
        cmp, symbol = _BOUND_OPS[kind]
        try:
            in_bounds = cmp(value, limit)
        except TypeError as exc:
            # A non-numeric value (e.g. threshold="0.3", a str) makes the
            # comparison itself raise -- a bare TypeError here is exactly
            # the kind of untyped raise this phase is closing everywhere
            # else (see the mutual-exclusion and range checks below/above),
            # so it must be a ConfigurationError too, not a fall-through
            # exception the CLI's `handle_error` treats as an "Unexpected
            # Error" (exit code 1, no hint) instead of a configuration
            # problem (exit code 2, "run auto3d config init").
            raise ConfigurationError(f"{name} must be a number, got {value!r}") from exc
        if not in_bounds:
            raise ConfigurationError(f"{name} must be {symbol} {limit}, got {value!r}")
    check_selectors_mutually_exclusive(values)


def check_selectors_mutually_exclusive(values: dict) -> None:
    """Reject more than one of ``SELECTOR_FIELDS`` (currently ``k``/
    ``window``) being specified at once.

    They are alternative conformer-selection strategies -- top-k vs. an
    energy window -- and ``ConformerRanker.run`` (ranking.py) only consults
    one of them, so specifying both means one is silently inert.

    Called from inside ``check_field_bounds`` (rather than as a second call
    each caller must remember to make) so every entry point inherits it
    automatically through ``Auto3DOptions._normalize_and_validate`` -- no call
    site needed a code change to pick this up.

    ``select_tautomers`` (Auto3D/tautomer.py) already rejects the equivalent
    combination for tautomer selection, but with a bare ``ValueError`` (one
    of several un-typed raises in the codebase) -- not an ``Auto3DError`` subclass.
    This raises ``ConfigurationError`` instead, matching this module's own
    convention (every other bound above does the same) and its docstring's
    "incompatible parameter combinations" case, so it can be caught the same
    way as any other configuration-shape violation. The message deliberately
    echoes select_tautomers's wording ("Only k OR window needs to be
    specified") rather than inventing new phrasing.

    ``None``/``False`` mean "not specified", the same convention used above:
    by the time this runs, an out-of-range k/window (e.g. ``k=0``) has
    already raised in the loop above, so a value reaching here is either
    unset or a valid, deliberately-specified one.
    """
    provided = {f: values.get(f) for f in SELECTOR_FIELDS if values.get(f)}
    if len(provided) > 1:
        got = ", ".join(f"{name}={value!r}" for name, value in provided.items())
        raise ConfigurationError(
            f"Only one of {' or '.join(SELECTOR_FIELDS)} may be specified, got {got}"
        )


def require_selector(k: int | bool | None, window: float | bool | None) -> None:
    """Raise unless exactly one of ``k``/``window`` is set.

    The one place the "neither selector" error is worded; every entry point
    (CLI, YAML validation, Python API, the ranker's own guard) calls this
    instead of spelling the message itself.
    """
    check_selectors_mutually_exclusive({"k": k, "window": window})
    if not k and not window:
        raise ConfigurationError(
            "Either k or window needs to be specified.",
            hint="Setting k=1 keeps the lowest-energy conformer per molecule.",
            # The hint above stays flag-free for a direct reader of
            # `exc.hint`. `cli.errors.get_error_hint`'s hint-key table has
            # its own, CLI-flag-bearing sentence ("Append --k=1 ...") for
            # this key, and checks that table before the `hint` above, so
            # the CLI still shows the flag-bearing version.
            hint_key="k_one_for_single_conformer",
        )


def check_engine_choices(values: dict) -> None:
    """Validate ``values`` (field name -> value) against ``ENGINE_CHOICES``.

    Fields missing from ``values`` are skipped, so callers may pass a partial
    mapping (the same convention ``check_field_bounds`` uses). Values are
    compared case-insensitively; ``Auto3DOptions._normalize_and_validate`` has
    already lowercased both fields by the time it calls this, so the fold only
    matters for a direct caller.

    Unconditional, so both entry points reject a bad ``tauto_engine`` the
    same way regardless of ``enumerate_tautomer``: ``Auto3DOptions(tauto_engine=
    "bogus")`` is refused whether it reaches here from Python or from the CLI.

    Raises:
        ConfigurationError: naming the field, the received value, and the
            permitted set.
    """
    for name, choices in ENGINE_CHOICES.items():
        if name not in values:
            continue
        value = values[name]
        if isinstance(value, str) and value.lower() in choices:
            continue
        raise ConfigurationError(f"{name} must be one of {', '.join(choices)}, got {value!r}")


def _warn_dict_access(method: str, replacement: str) -> None:
    """Warn that ``Auto3DOptions``'s dict-compat shim is deprecated.

    One ``warnings.warn`` call shared by all five shim methods rather than a
    copy of the same message inlined in each, so the wording cannot drift
    between them. ``replacement`` names the actual non-deprecated spelling for
    ``method`` -- ``options.<field>`` for ``__getitem__``/``get``,
    ``options.<field> = value`` for ``__setitem__``, and ``options.field_items()``
    for ``keys``/``items``, since there is no single field name to write for
    those two.

    This helper is called directly from the shim method's body -- one frame
    below it, which is itself one frame below the caller that indexed or
    iterated the config like a dict. ``stacklevel=3`` therefore skips this
    helper's own frame and the shim method's frame, attributing the warning
    to that caller's line -- the line that can actually change -- rather than
    to a line inside this module. This assumes every shim method calls this
    helper directly, as an ordinary one-frame call (true for all five today);
    a future shim method calling it indirectly, or not as its own first
    statement, would need a different stacklevel.

    The message starts with the literal substring ``"Auto3DOptions is not a
    dict"`` -- both the existing test asserting on it and this repo's
    message-based ``pyproject.toml`` warning filter key on that exact prefix.
    """
    warnings.warn(
        f"Auto3DOptions is not a dict; {method} is deprecated and is removed "
        f"in 4.0; use {replacement} instead",
        DeprecationWarning,
        stacklevel=3,
    )


#: One name per concept, old spellings kept for one release as
#: deprecated aliases that warn and rename. Consulted at the top of
#: ``Auto3DOptions.__init__``, BEFORE ``extra="forbid"`` ever sees the raw
#: kwargs, so a caller still passing ``mpi_np=`` or ``enumerate_isomer=``
#: gets a ``DeprecationWarning`` naming the replacement field instead of a
#: ``ConfigurationError`` for an "unrecognized" key that used to be the real
#: one. Module-level, not a class attribute: pydantic v2 treats a
#: leading-underscore class attribute as a private model attribute, backed
#: by ``__pydantic_private__``, which does not exist yet this early in
#: construction.
_DEPRECATED_OPTION_ALIASES: dict[str, str] = {
    "mpi_np": "isomer_threads",
    "enumerate_isomer": "enumerate_isomers",
}


def _parse_single_gpu_idx(item: Any) -> int:
    """Parse and validate a single non-negative integer GPU index."""
    if isinstance(item, bool):
        raise ValueError(f"gpu_idx must be a non-negative integer, got {item!r}")
    if isinstance(item, int):
        idx = item
    elif isinstance(item, str):
        text = item.strip()
        if not text:
            raise ValueError(f"gpu_idx must be a non-negative integer, got {item!r}")
        try:
            idx = int(text)
        except ValueError as exc:
            raise ValueError(f"gpu_idx must be a non-negative integer, got {item!r}") from exc
    else:
        raise ValueError(f"gpu_idx must be a non-negative integer, got {item!r}")
    if idx < 0:
        raise ValueError(f"gpu_idx must be >= 0, got {idx}")
    return idx


class Auto3DOptions(BaseModel):
    """Configuration options for Auto3D conformer generation.

    The single configuration object: the CLI, a YAML file and the Python API all
    build this one class, so a value is accepted or refused identically whichever
    way it arrives.

    Example:
        >>> from Auto3D import Auto3DOptions, main
        >>> config = Auto3DOptions(path="input.smi", k=5)
        >>> result = main(config)
    """

    #: ``extra="forbid"``: an unrecognized key is an error, not a typo that
    #: silently does nothing. ``validate_assignment`` stays off deliberately --
    #: the orchestrator writes ``job_name`` and ``input_format`` onto the config
    #: after construction, and re-running the whole validator on each assignment
    #: would re-check unrelated fields on a half-populated object.
    model_config = ConfigDict(extra="forbid", validate_assignment=False)

    def __init__(self, /, **data: Any) -> None:
        """Construct, reporting a bad value as ``ConfigurationError``.

        Pydantic's own type checking runs *before* the model validator below, so
        without this a wrong type raises ``pydantic.ValidationError`` while a
        wrong *value* raises ``ConfigurationError`` -- two exception types for
        one kind of mistake, from one constructor. That distinction is invisible
        to a caller and load-bearing for the CLI, whose ``handle_error`` maps
        ``ConfigurationError`` to exit 2 with a "run auto3d config init" hint and
        anything else to exit 1 as an unexpected error.

        So every construction failure is a ``ConfigurationError``, on the Python
        API as much as the CLI, and pydantic's message is kept as the text rather
        than replaced -- it names the field and what it received.
        """
        for old_name, new_name in _DEPRECATED_OPTION_ALIASES.items():
            if old_name in data:
                warnings.warn(
                    f"Option name {old_name} is deprecated; use {new_name} (removed in 4.0)",
                    DeprecationWarning,
                    stacklevel=2,
                )
                old_value = data.pop(old_name)
                # The warning fires regardless, but the explicit new-name
                # value wins if a caller somehow passes both -- matching the
                # CLI's "new flag wins" rule for the same ambiguity
                # (`commands/run.py`'s `--mpi-np`/`--isomer-threads`
                # reconciliation), rather than the old value silently
                # overwriting a value the caller named directly.
                if new_name not in data:
                    data[new_name] = old_value
        try:
            super().__init__(**data)
        except PydanticValidationError as exc:
            raise ConfigurationError(_format_validation_error(exc)) from exc

    # Input/Output
    path: str | None = None
    """Path to input .smi or .sdf file containing SMILES/molecules."""

    k: int | None = None
    """Output top-k structures for each SMILES. ``None`` means not specified.

    Was ``int | bool = False``. ``False`` as "unset" was a sentinel only this
    class used -- ``memory`` and ``max_confs`` already meant it with ``None``,
    and the CLI schema meant it with ``None`` on all four, so a translation
    layer existed purely to convert between them. One sentinel, and the type no
    longer advertises a ``True`` that nothing gives a meaning to.
    """

    window: float | None = None
    """Output structures within x kcal/mol of lowest energy. ``None`` if unset."""

    verbose: bool = False
    """When True, save all metadata while running."""

    job_name: str = ""
    """Folder name to save all metadata."""

    # Tautomer settings
    enumerate_tautomer: bool = False
    """When True, enumerate tautomers for the input."""

    tauto_engine: str = "rdkit"
    """Program to enumerate tautomers: 'rdkit' or 'oechem'."""

    pKaNorm: bool = True
    """Normalize ionization state to pH ~7.4 (only with tauto_engine='oechem')."""

    # Isomer settings
    isomer_engine: str = "rdkit"
    """Program for generating 3D isomers: 'rdkit' or 'omega'."""

    enumerate_isomers: bool = True
    """When True, enumerate cis/trans and R/S isomers."""

    mode_oe: str = "classic"
    """Omega mode: 'classic', 'macrocycle', 'dense', 'pose', 'rocs', or 'fast_rocs'."""

    isomer_threads: int = 4
    """Number of CPU threads for isomer generation."""

    max_confs: int | None = None
    """Maximum conformers per SMILES.

    ``None`` derives the count per molecule via
    :func:`Auto3D.domain.conformer_budget.calculate_conformer_count`:
    ``min(max(1, 16 if num_heavy >= 2 else 1, num_heavy, 2 * 8.481 * num_rotatable ** 1.642), 1000)``,
    with ``num_rotatable`` counted on the heavy-atom graph. The coefficient and
    exponent are Chan, Morris and Hutchison's fitted constants for how many
    low-energy conformers a molecule has (checked against that work's deposited
    data); the factor of 2, the minimum of 16 and the heavy-atom term are
    Auto3D's. The rotatable-bond term dominates for anything flexible: glycerol
    gets **52**; a rotor-free ring gets 16.
    """

    # GPU settings
    use_gpu: bool = True
    """Use GPU when available."""

    gpu_idx: int | list[int] = 0
    """GPU device index or list of indices."""

    capacity: int = DEFAULT_CAPACITY
    """Number of SMILES handled per 1GB memory."""

    # Optimization settings
    optimizing_engine: str = "AIMNET"
    """Engine: 'AIMNET' (=aimnet2), any aimnet registry name (aimnet2-2025, aimnet2-nse, ...), 'ANI2x', 'ANI2xt', or a path to a custom model."""

    patience: int = DEFAULT_PATIENCE
    """Drop conformer from optimization if force doesn't decrease for this many steps."""

    opt_steps: int = DEFAULT_OPT_STEPS
    """Maximum optimization steps per structure."""

    convergence_threshold: float = DEFAULT_CONVERGENCE_THRESHOLD
    """Optimization converges when max force is below this (eV/Å)."""

    threshold: float = DEFAULT_RMSD_THRESHOLD
    """RMSD threshold for duplicate removal (Å)."""

    memory: int | None = None
    """RAM size assigned to Auto3D in GB. None for automatic detection."""

    use_parallel_embedding: bool = True
    """Embed conformers in parallel worker processes instead of serially.

    On by default; the serial path stays for inputs below
    ``parallel_embedding_threshold`` and for ``--no-parallel-embedding``.

    This field governs ``main()`` and ``auto3d run``. It does **not** reach
    ``smiles2mols``, which ignores it and takes its own ``parallel_embedding``
    keyword instead (``smiles2mols(smiles, args, parallel_embedding=True)``).
    The pool is started under the ``spawn`` context, which re-imports the
    calling script in every worker, so it is only safe when that script keeps
    its work behind an ``if __name__ == "__main__":`` guard -- a requirement
    ``main()`` already carries and the single-process convenience API
    deliberately does not. A config object cannot tell a field the caller chose
    from one it is merely carrying, since ``replace()`` and every YAML-built
    config mark all their fields as explicitly set, so that one entry point
    asks for the opt-in at the call site.

    Until 3.0.0 this existed only as a constructor argument on the isomer engine
    with no route from here, so no ``main()``/``smiles2mols`` run could reach it
    and the code behind it was reachable only from tests.
    """

    parallel_workers: int | None = None
    """Worker processes used when ``use_parallel_embedding`` is on.

    ``None`` resolves to ``min(cores // threads per worker, species, 32)`` at
    embedding time (see ``Auto3D.domain.embedding.resolve_embedding_workers``),
    because the useful count depends on the machine, on how many species the run
    enumerated, and on ``isomer_threads`` -- the threads each worker gives RDKit, which
    the cores have to be shared out between. None of the three is known here. An
    explicit value is used as given.
    """

    parallel_embedding_threshold: int = 10
    """Fewest species worth embedding in parallel.

    Counted *after* stereoisomer enumeration **and enantiomer removal**, not on
    the input file: the gate reads the reduced, hashed enumerated set, which is
    what ``RDKitSmiIsomer`` measures. So one input SMILES with three
    unspecified stereocenters can cross a threshold of 10 on its own, while an
    input whose enumeration is mostly enantiomeric pairs reaches the gate with
    half the species the raw enumeration suggests. This docstring is the
    canonical statement of what is counted; ``cli.rst``, ``usage.rst``, the
    shipped ``parameters.yaml`` and the changelog repeat the phrase.

    Below this count a run stays serial even with ``use_parallel_embedding`` on,
    since spawning processes for a handful of species costs more than it saves.
    """

    batchsize_atoms: int = DEFAULT_BATCHSIZE_ATOMS
    """Atoms per optimization batch, **per gigabyte** of available memory.

    Both entry points that take an ``Auto3DOptions`` -- ``main()`` and
    ``smiles2mols`` -- apply the same rule to it: the value is multiplied by
    ``memory`` when you set it, otherwise by the *free* GPU memory (or available
    RAM clamped by cgroup limit on CPU), and the product is clamped at 16,384. So the default 1024 means
    1024 atoms per batch on a 1 GB card and 16,384 from 16 GB upward -- an 80 GB
    card gets the same 16,384 as a 16 GB one. Both entry points read this
    field the same way, as a per-gigabyte multiplier, rather than one
    reading it as an absolute count.

    The scaled product is absolute and it lives on a different class --
    ``OptimizationConfig.batchsize_atoms``, built by the caller that measured
    the memory. This field keeps its per-gigabyte meaning everywhere, including
    inside the optimizer workers.

    ``ASE.geometry.opt_geometry`` takes the same parameter name **absolutely** --
    1024 means 1024 there whatever the card. It takes no ``Auto3DOptions`` and
    measures no memory, so there is nothing for it to scale by; its docstring
    says which it is rather than pointing at this one.
    """

    # Performance options
    allow_tf32: bool = False
    """Enable TF32 for faster matmul on Ampere+ GPUs (less precise). Default False."""

    # Derived/internal
    input_format: str | None = None
    """Input file format ('smi' or 'sdf'), inferred from the input suffix during
    setup. Declared as a real field (rather than a dynamic attribute) so it
    survives dataclasses.replace()/pickling and stays in the dict-like API."""

    @field_validator("path", mode="before")
    @classmethod
    def _path_to_str(cls, v: Any) -> Any:
        """Accept a ``pathlib.Path`` and store it as a string.

        The CLI naturally holds a ``Path`` (typer hands one over) while the
        pipeline stores and pickles a ``str``. The conversion happens here, at
        the edge both entry points cross, and ``str(None)`` cannot leak the
        literal ``"None"`` as a path that names nothing.
        """
        return str(v) if isinstance(v, PurePath) else v

    @field_validator("job_name")
    @classmethod
    def _validate_job_name(cls, v: str) -> str:
        """Validate ``job_name`` is empty or a safe single path component.

        ``""`` is the default meaning an auto-timestamped directory name. Path
        separators (``/``, ``\\``), ``..`` traversal components, and NUL or
        control characters are forbidden so ``job_name`` cannot escape the
        input directory or create malformed paths.
        """
        if v == "":
            return v
        if any(ord(ch) < 32 or ord(ch) == 127 for ch in v):
            raise ValueError(f"job_name must not contain NUL or control characters, got {v!r}")
        if any(part == ".." for part in v.replace("\\", "/").split("/")):
            raise ValueError(f"job_name must not contain '..' path traversal components, got {v!r}")
        if "/" in v or "\\" in v:
            raise ValueError(
                f"job_name must not contain path separators ('/' or '\\\\'), got {v!r}"
            )
        return v

    @field_validator("gpu_idx", mode="before")
    @classmethod
    def _parse_gpu_idx(cls, v: Any) -> Any:
        """Accept ``0``, ``"0"``, ``"0,1"`` or ``[0, 1]`` (all non-negative).

        A YAML scalar and a ``--gpu-idx``
        argument both arrive as text, and the comma form is the documented way
        to name several devices, so the parsing has to live on the class both
        entry points build. Rejects booleans, empty lists, non-integer values,
        and negative device indices.
        """
        if isinstance(v, bool):
            raise ValueError(f"gpu_idx must be a non-negative integer, got {v!r}")
        if isinstance(v, str):
            if "," in v:
                return [_parse_single_gpu_idx(x) for x in v.split(",")]
            return _parse_single_gpu_idx(v)
        if isinstance(v, list):
            if not v:
                raise ValueError("gpu_idx list must not be empty")
            return [_parse_single_gpu_idx(x) for x in v]
        return _parse_single_gpu_idx(v)

    @field_validator(*sorted(SENTINEL_FIELDS), mode="before")
    @classmethod
    def _no_bool_sentinels(cls, v: Any) -> Any:
        """Refuse ``True``/``False`` on the fields where ``None`` means unset.

        ``bool`` is a subclass of ``int``, so pydantic coerces ``False`` to ``0``
        and ``True`` to ``1`` before any bound is checked. Left alone that turns
        two distinct mistakes into confusing outcomes: ``k=False`` -- which used
        to mean "not specified" -- becomes ``k must be >= 1, got 0``, naming a
        value the caller never wrote, and ``k=True`` silently becomes "one
        conformer", which is a meaning nobody assigned it.

        ``mode="before"`` is what makes this reachable: it runs ahead of the
        coercion, while the ``mode="after"`` validator below only ever sees the
        integer.
        """
        if isinstance(v, bool):
            raise ValueError(
                f"got {v}, which is not a number. Since 3.0.0 the 'not specified' "
                f"sentinel is None, not False -- omit the option, or pass None."
            )
        return v

    @model_validator(mode="after")
    def _normalize_and_validate(self) -> "Auto3DOptions":
        """Lowercase the enumerable engine fields, then validate choices and ranges.

        Was ``__post_init__``. It runs the same two shared checkers, on the same
        two tables, so the rules did not move when the class did -- which is the
        property ``tests/test_config.py`` pins by refusing a second hand-written
        copy of any bound.

        Assigning inside a ``mode="after"`` validator does not re-enter it,
        because ``validate_assignment`` is off.
        """
        self.tauto_engine = self.tauto_engine.lower()
        self.isomer_engine = self.isomer_engine.lower()
        self.mode_oe = self.mode_oe.lower()
        self.optimizing_engine = ENGINE_CANONICAL_CASE.get(
            self.optimizing_engine.upper(), self.optimizing_engine
        )
        check_engine_choices({name: getattr(self, name) for name in ENGINE_CHOICES})
        check_field_bounds({name: getattr(self, name) for name in FIELD_BOUNDS})
        return self

    def __getitem__(self, key: str) -> Any:
        """Dict-like access, kept for one release behind a deprecation warning."""
        _warn_dict_access("__getitem__", "options.<field>")
        return getattr(self, key)

    def __setitem__(self, key: str, value: Any) -> None:
        """Dict-like assignment, kept for one release behind a deprecation warning."""
        _warn_dict_access("__setitem__", "options.<field> = value")
        setattr(self, key, value)

    def get(self, key: str, default: Any = None) -> Any:
        """Dict-like ``get``, kept for one release behind a deprecation warning."""
        _warn_dict_access("get", "options.<field>")
        return getattr(self, key, default)

    def keys(self) -> list[str]:
        """Field names, kept for one release behind a deprecation warning."""
        _warn_dict_access("keys", "options.field_items()")
        return [k for k, _ in self.field_items()]

    def items(self):
        """Field name-value pairs, kept for one release behind a deprecation warning."""
        _warn_dict_access("items", "options.field_items()")
        return self.field_items()

    def field_items(self) -> list[tuple[str, Any]]:
        """The supported way to iterate an options object.

        Returns every declared field as an ``(name, value)`` pair, in
        declaration order -- the order ``type(self).model_fields`` iterates
        in. This is the non-deprecated replacement the dict-like
        ``keys()``/``items()`` shim methods point to (there is no single
        field name to write in their place, unlike ``__getitem__``/``get``/
        ``__setitem__``, which point callers at plain attribute access
        instead). Emits no warning.
        """
        return [(k, getattr(self, k)) for k in type(self).model_fields]

    def replace(self, /, **changes: Any) -> "Auto3DOptions":
        """A **validated** copy of this config with ``changes`` applied.

        The replacement for ``dataclasses.replace(config, ...)``, and not a
        synonym for ``model_copy(update=...)``: ``model_copy`` skips validators
        entirely, so swapping one for the other would have quietly turned every
        copy into an unchecked one. Here the values go back through the same
        constructor as any other config, so a bad ``batchsize_atoms`` is refused
        on a copy exactly as it is on an original.
        """
        return type(self)(**{**self.model_dump(), **changes})

    def to_optimization_config(self, *, batchsize_atoms: int) -> "OptimizationConfig":
        """Create an OptimizationConfig from these options.

        Args:
            batchsize_atoms: The **absolute** number of atoms per optimization
                batch. Required, and deliberately not defaulted to
                ``self.batchsize_atoms``: this class's field is a *per gigabyte*
                figure (see its docstring), so copying it across would mean
                optimizing one gigabyte's worth of atoms on any machine. Both
                entry points that build one of these -- ``main()`` and
                ``smiles2mols`` -- measure the available memory first and pass
                the product, by the one shared rule the field's docstring
                describes; a caller building an ``OptimizationConfig`` for
                itself reproduces ``main()``'s sizing by doing the same.
                Forgetting to scale is now a TypeError rather than a quiet
                16x-small batch.

        Returns:
            OptimizationConfig with the optimizer settings from this
            Auto3DOptions instance and the absolute ``batchsize_atoms`` given
            here.

        Raises:
            ConfigurationError: if ``batchsize_atoms`` is not a whole number of
                atoms, or is below the bound this class's own field is held to.
                ``OptimizationConfig`` is a plain dataclass and validates
                nothing, so this method is the only gate the absolute value
                passes through -- and on ``main()``'s path it passes through
                here *before* a spawn boundary, which is the difference between
                naming the bad number at the call that chose it and discovering
                it inside a worker. The same check the options object applies to
                the per-gigabyte field, so both readings of ``batchsize_atoms``
                are refused on the same terms with the same exception.
        """
        if not isinstance(batchsize_atoms, int):
            raise ConfigurationError(
                f"batchsize_atoms must be a whole number of atoms, got {batchsize_atoms!r}"
            )
        # `check_field_bounds` rather than an inline `< 1`: one declaration of
        # the bound (FIELD_BOUNDS) for the field and for the argument, and it
        # also rejects `True`, which `isinstance(True, int)` lets past above.
        check_field_bounds({"batchsize_atoms": batchsize_atoms})
        return OptimizationConfig(
            opt_steps=self.opt_steps,
            convergence_threshold=self.convergence_threshold,
            patience=self.patience,
            batchsize_atoms=batchsize_atoms,
        )


@dataclass
class OptimizationConfig:
    """Configuration for geometry optimization.

    This dataclass encapsulates all parameters related to the FIRE optimizer
    and convergence criteria, replacing the previous untyped dict approach.

    ``__post_init__`` validates ``opt_steps >= 1``, finite
    ``convergence_threshold > 0``, ``patience >= 1``, ``batchsize_atoms >= 1``
    (rejecting ``bool`` for all numeric fields), and ``fire_constants`` against
    :data:`~Auto3D.foundation.constants.FIRE_CONSTANT_SETS`, raising
    :class:`~Auto3D.foundation.exceptions.ConfigurationError` on violation.

    Example:
        >>> config = OptimizationConfig(opt_steps=1000, convergence_threshold=0.005)
        >>> optimizer = Optimizer(in_f, out_f, adapter=adapter, device=device, config=config)
    """

    opt_steps: int = DEFAULT_OPT_STEPS
    """Maximum number of optimization steps per structure."""

    convergence_threshold: float = DEFAULT_CONVERGENCE_THRESHOLD
    """Force convergence threshold in eV/Angstrom. Structure converges when
    maximum force falls below this value."""

    patience: int = DEFAULT_PATIENCE
    """Number of steps without force decrease before dropping a conformer
    as oscillating."""

    batchsize_atoms: int = DEFAULT_BATCHSIZE_ATOMS
    """**Absolute** number of atoms per optimization batch.

    Not per gigabyte, unlike the same-named field on ``Auto3DOptions``: the
    process that measures the memory scales that field by it and builds this
    object with the product (``Auto3DOptions.to_optimization_config``). Whoever
    receives this object -- an optimizer worker in another process, or
    ``Optimizer`` in this one -- batches on the number as given and measures
    nothing itself. Larger values use more GPU memory but may be faster.
    """

    fire_constants: str = "auto3d"
    """Name of the FIRE constant set (``FIRE_CONSTANT_SETS`` in
    ``Auto3D.foundation.constants``); the default is the set every release has
    run."""

    # No energy_tol/energy_patience field exists: either would reach an
    # optimizer criterion that can never fire, i.e. a knob that changes
    # nothing.

    def __post_init__(self) -> None:
        """Validate numeric optimization bounds, types, and ``fire_constants``.

        ``opt_steps`` keeps a floor of ``>= 1`` here (rather than the CLI/API
        ``Auto3DOptions`` floor of 10) because direct callers and single-step
        convergence checks legitimately construct ``OptimizationConfig(opt_steps=1)``.
        """
        for field_name in ("opt_steps", "patience", "batchsize_atoms"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ConfigurationError(f"{field_name} must be an integer >= 1, got {value!r}")
            if value < 1:
                raise ConfigurationError(f"{field_name} must be >= 1, got {value!r}")
        if isinstance(self.convergence_threshold, bool) or not isinstance(
            self.convergence_threshold, (int, float)
        ):
            raise ConfigurationError(
                "convergence_threshold must be a finite number > 0, "
                f"got {self.convergence_threshold!r}"
            )
        if not math.isfinite(self.convergence_threshold) or self.convergence_threshold <= 0:
            raise ConfigurationError(
                "convergence_threshold must be a finite number > 0, "
                f"got {self.convergence_threshold!r}"
            )
        # Checked here rather than at the `FIRE_CONSTANT_SETS[name]` lookup in
        # `n_steps`: an unknown name would otherwise surface as a KeyError
        # inside an optimizer worker, after the spawn boundary, naming no
        # field.
        if self.fire_constants not in FIRE_CONSTANT_SETS:
            raise ConfigurationError(
                f"fire_constants must be one of {sorted(FIRE_CONSTANT_SETS)}, "
                f"got {self.fire_constants!r}"
            )

    def to_dict(self) -> dict:
        """Convert to dict for backward compatibility with existing code.

        Returns:
            Dictionary with optimization parameters, each key its own field
            name.
        """
        return {
            "opt_steps": self.opt_steps,
            "convergence_threshold": self.convergence_threshold,
            "patience": self.patience,
            "batchsize_atoms": self.batchsize_atoms,
            "fire_constants": self.fire_constants,
        }
