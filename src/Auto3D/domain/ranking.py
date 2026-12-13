#!/usr/bin/env python
"""Finding 3D structures that satisfy the input requirement."""

from __future__ import annotations

import math
import re
import warnings
from collections.abc import Iterator
from typing import NamedTuple

import pandas as pd
from rdkit import Chem

from Auto3D.domain.convergence import (
    converged_or_unfiltered,
    has_convergence_flag,
    thermo_succeeded_or_unfiltered,
)
from Auto3D.domain.energy import (
    E_REL_KCAL_PROP,
    E_TOT_HARTREE_PROP,
    E_TOT_PROP,
    G_HARTREE_PROP,
    G_REL_KCAL_PROP,
    T_K_PROP,
    e_tot_hartree,
    gibbs_hartree,
)
from Auto3D.domain.filtering import FilterResult, filter_conformers, validity_drop_reason
from Auto3D.foundation.config import (
    SELECTOR_FIELDS,
    check_selectors_mutually_exclusive,
    require_selector,
)
from Auto3D.foundation.constants import (
    DEFAULT_DUPLICATE_ENERGY_TOL,
    DEFAULT_ENERGY_CLUSTER_WINDOW,
    EV_TO_KCAL_PER_MOL,
    HARTREE_TO_EV,
    HARTREE_TO_KCAL_PER_MOL,
)
from Auto3D.foundation.exceptions import ConfigurationError, InputValidationError
from Auto3D.foundation.utils.atomic_io import atomic_write_path
from Auto3D.foundation.utils.logging_config import get_logger
from Auto3D.foundation.utils.output_guard import check_output_not_input, check_output_overwrite

logger = get_logger(__name__)

#: Select on the electronic energy -- the default, and the only basis available
#: for an optimizer output. The literal value is E_TOT_PROP's -- "E_tot" -- so
#: this is defined FROM it rather than restating the string, per PR 17's
#: single-source rule (each literal is defined once in src/).
RANK_BY_ELECTRONIC = E_TOT_PROP
#: Select on the Gibbs free energy. Only a ``calc_thermo`` output carries one,
#: and producing it costs a Hessian per conformer, so this is never a default.
#: A population goes as ``exp(-dG/RT)``, and the lowest-G conformer need not be
#: the lowest-E one, so this is the better basis once the cost is already paid.
#: The literal value is G_HARTREE_PROP's -- "G_hartree" -- for the same reason.
RANK_BY_GIBBS = G_HARTREE_PROP

#: Basis -> (reader returning Hartree, source property, published relative property).
#: Both bases are stored in Hartree; the readers raise ValueError on a garbled
#: value so `_read_input` can refuse the record instead of carrying None.
_RANK_BASES: dict[str, tuple] = {
    RANK_BY_ELECTRONIC: (e_tot_hartree, E_TOT_PROP, E_REL_KCAL_PROP),
    RANK_BY_GIBBS: (gibbs_hartree, G_HARTREE_PROP, G_REL_KCAL_PROP),
}


def species_id(name: str) -> str:
    """Recover the species id from a conformer's ``_Name``.

    Conformer names are ``<species_id>_<isomer>_<conformer>``: two trailing
    integer components appended after the id by every producer, in every
    mode. The SDF input path (RDKitSdfIsomer) names "uniformly, including
    when there is only one isomer" per its docstring; the SMILES path
    (RDKitIsomer) takes the isomer index from ``write_enumerated_smi`` when
    ``enumerate_isomers`` is on and from ``write_single_isomer_smi`` (always
    0 -- one "isomer", the molecule as written) when it is off. The
    conformer index comes from ``embed_conformer`` either way.

    Stripping on the FIRST underscore is wrong whenever ``species_id`` itself
    contains an underscore -- notably ``smiles2smi``'s InChIKey-collision
    disambiguation (``utils/smi_io.py``), which renames a duplicate input's
    id to ``f"{inchikey}_{count}"`` (e.g. ``KEY_2``) specifically so it is not
    dropped. An unconditional ``rsplit(..., 2)`` is also wrong, the other
    way: it shortens ANY name with two or more underscores, trailing isomer
    and conformer indices or not, so ``"aspirin_analog_3"`` -- one
    underscore-bearing input name, no suffix ever appended to it -- would
    come back as ``"aspirin"``. The strip is applied only when the
    name actually ends in two integer groups (``re.search(r"_\\d+_\\d+$",
    name)``); anything else is returned unchanged, intact underscores and
    all, so conformers of one species still group together, a disambiguated
    id like ``KEY_2`` stays distinct from ``KEY``, and a name nothing ever
    suffixed is not shortened at all.

    That disambiguation is only recoverable because every producer appends
    the same NUMBER of components. Until 3.0.0 the SMILES path with
    ``enumerate_isomers=False`` appended only the conformer index, which made
    ``KEY_2_0`` mean either species "KEY_2" conformer 0 or species "KEY"
    isomer 2 conformer 0 -- indistinguishable here, so an InChIKey collision
    in that mode merged two DIFFERENT input molecules into one ranking group
    and ``k=1`` returned one conformer for the pair. The cure is the naming
    (``RDKitIsomer.write_single_isomer_smi``), not a cleverer parse: a parser
    that has to infer how many components were appended is the defect.
    Pinned by ``tests/test_ranking.py`` and
    ``tests/test_isomer_engine_hardening.py``.
    """
    stripped = name.strip()
    if re.search(r"_\d+_\d+$", stripped):
        return stripped.rsplit("_", 2)[0].strip()
    return stripped


#: Selector field (from :data:`Auto3D.foundation.config.SELECTOR_FIELDS`) -> the
#: ``ConformerRanker`` method that implements it.
#:
#: A hand-written ``if self.k: ... elif self.window: ...`` dispatch in
#: ``run`` would let a third selector added to ``SELECTOR_FIELDS`` be
#: accepted by ``Auto3DOptions`` and by ``check_selectors_mutually_exclusive``,
#: then silently ignored here, falling through to the "Either k or window
#: needs to be specified" error
#: even though the user had specified one. The registry plus the import-time
#: equality check below turns that into an ImportError at the moment the field
#: list and this table disagree.
_SELECTORS: dict[str, str] = {"k": "top_k", "window": "top_window"}


def _verify_selector_registry(registry: dict[str, str], fields: tuple[str, ...], cls: type) -> None:
    """Raise unless ``registry`` covers ``fields`` with methods that exist.

    Called at import time, and a plain function rather than inline module code
    so the failure it guards against can be tested by calling it with a bad
    registry -- instead of reloading the module and hoping the reload's own
    machinery does not mask the error.

    Args:
        registry: The selector-field -> method-name table (:data:`_SELECTORS`).
        fields: The authoritative field list (``config.SELECTOR_FIELDS``).
        cls: The class expected to implement each mapped method.

    Raises:
        ImportError: The registry's field set differs from ``fields``, or a
            mapped method is missing from ``cls``.
    """
    if set(registry) != set(fields):
        raise ImportError(
            "Auto3D.domain.ranking._SELECTORS is out of step with "
            f"Auto3D.foundation.config.SELECTOR_FIELDS: registry has {sorted(registry)}, "
            f"config declares {sorted(fields)}. config.py owns the field list; "
            "add the missing selector here and give ConformerRanker a method "
            "that implements it (a selector nothing dispatches on is accepted "
            "by every config class and then silently ignored)."
        )
    for field, method in registry.items():
        # Checked as well as the names, because a typo in a method name passes
        # the set comparison above and then raises AttributeError from inside
        # `run` -- after the whole input has been read and grouped.
        if not callable(getattr(cls, method, None)):
            raise ImportError(
                f"Auto3D.domain.ranking._SELECTORS maps selector {field!r} to "
                f"{method!r}, which is not a method of {cls.__name__}."
            )


class InputCounts(NamedTuple):
    """Per-run record counts ``run``'s "selected 0" warning needs."""

    n_records: int
    n_unparsed: int
    n_unconverged: int
    n_thermo_failed: int = 0


class ConformerRanker:
    """Select conformers that satisfy user-defined energy criteria.

    Filters and ranks optimized conformers based on either top-k selection
    or an energy window from the lowest-energy structure.

    Args:
        input_path: Path to SDF file containing optimized isomers.
        out_path: Path for output SDF file with selected structures.
        threshold: RMSD threshold for duplicate removal (Angstrom). Must be > 0.
        k: Select top-k structures per SMILES (>= 1). None to disable.
        window: Select structures within window kcal/mol of minimum (>= 0.0).
            None to disable.
        energy_cluster_window: Energy width in eV below which molecules are
            RMSD-compared to each other. A performance knob only -- see
            ``Auto3D.domain.filtering.filter_conformers``, which is Auto3D's
            one conformer filter. Defaults to
            ``Auto3D.foundation.constants.DEFAULT_ENERGY_CLUSTER_WINDOW``.
        overwrite: Allow writing over an existing `out_path`. Defaults to
            True, matching what every caller already assumes
            -- including Auto3D's own pipeline, which always writes
            into a job directory it just created. A direct caller pointing
            `out_path` at a file worth keeping can pass False.
        rank_by: Energy property to select on (``RANK_BY_ELECTRONIC`` or
            ``RANK_BY_GIBBS``).
        duplicate_energy_tol: Energy tolerance in eV for the duplicate test --
            how far two optimizations of one minimum can land apart on the
            engine that produced these energies, which is a property of that
            engine and so lives on its adapter (``duplicate_energy_tol``;
            Auto3D's own pipeline passes it in, and every adapter it ships
            carries the constant below). ``None`` for a caller with no engine
            to ask, which means
            ``Auto3D.foundation.constants.DEFAULT_DUPLICATE_ENERGY_TOL``.
        strip_suffixes: Strip trailing ``_<isomer>_<conformer>`` suffixes from
            ``_Name`` when grouping and writing output (via :func:`species_id`).
            Defaults to True (for Auto3D optimizer outputs). Pass False when
            re-ranking already-decoded or ``calc_thermo`` outputs so distinct
            molecules whose titles happen to end in ``_<int>_<int>`` (e.g.
            ``mol_1_2`` and ``mol_1_3``) are not merged.
    """

    def __init__(
        self,
        input_path: str,
        out_path: str,
        threshold: float,
        k: int | None = None,
        window: float | None = None,
        energy_cluster_window: float = DEFAULT_ENERGY_CLUSTER_WINDOW,
        overwrite: bool = True,
        rank_by: str = RANK_BY_ELECTRONIC,
        duplicate_energy_tol: float | None = None,
        strip_suffixes: bool = True,
    ) -> None:
        # Same guard the three API entry points run. ConformerRanker is a
        # documented public writer that reads `input_path` and, in `run()`,
        # eventually replaces `self.out_path` (via `_write_results` ->
        # `atomic_write_path` -> `os.replace`), so the same-file case
        # replaces the user's input with the selected subset -- top-1 of it,
        # under `k=1`. Checked at construction so it fails before any work.
        check_output_not_input(input_path, out_path)
        # ... and the same overwrite gate the three API entry points run, for
        # the same reason: `os.replace` on a clean exit still swaps in this
        # run's selection with no warning, so an existing file at `out_path`
        # is still replaced. The target is touched only on that clean exit --
        # a failure before or during the write leaves it alone -- but a
        # *successful* run destroys it exactly as before, which is why
        # nothing ever surfaced a problem. Both guards run; neither subsumes
        # the other (a same-file out_path is refused even with
        # overwrite=True).
        check_output_overwrite(out_path, overwrite)
        self.input_path = input_path
        self.out_path = out_path
        self.threshold = threshold
        self.k = k
        self.window = window
        self.energy_cluster_window = energy_cluster_window
        self.strip_suffixes = strip_suffixes
        # `None` is "no engine told me", not "no tolerance": the shipped
        # constant then stands in, which is what every caller that does not
        # pass one already got.
        self.duplicate_energy_tol = (
            DEFAULT_DUPLICATE_ENERGY_TOL if duplicate_energy_tol is None else duplicate_energy_tol
        )
        if rank_by not in _RANK_BASES:
            raise ConfigurationError(
                f"rank_by must be one of {sorted(_RANK_BASES)}, got {rank_by!r}", hint=""
            )
        #: Which energy selection compares. Electronic by default: a Gibbs
        #: energy exists only after a thermochemistry run, so defaulting to it
        #: would make the cheap path depend on the expensive one. Passed down
        #: to ``filter_conformers`` as ``energy_prop`` so duplicate removal
        #: keeps the lowest-energy representative on the active ranking basis
        #: (preserving ``k=1`` vs ``k>1`` prefix consistency).
        self.rank_by = rank_by
        self._read_energy_hartree, self._energy_prop, self._rel_prop = _RANK_BASES[rank_by]
        #: Run-level drop tally, keyed by ``Auto3D.domain.filtering.DROP_REASONS``.
        #: ``top_k``/``top_window`` add their per-species counts here (see
        #: ``_account``) so ``run``'s "selected 0 structures" warning can state
        #: the actual reasons instead of listing the ones it might have been.
        #: Reset at the top of ``run``; harmless (and still accurate) for a
        #: caller who invokes ``top_k``/``top_window`` directly.
        self._drop_totals: dict[str, int] = {}

    def _group_name_for(self, raw_name: str) -> str:
        """Map a record's ``_Name`` to its ranking group key."""
        return species_id(raw_name) if self.strip_suffixes else raw_name.strip()

    def _validate_configuration(self) -> None:
        """Validate selector bounds, types, and mutual exclusivity up front.

        Runs at the top of ``run()`` before reading any input records, using
        ``is not None`` (never truthiness) so ``window=0.0`` is accepted,
        ``k=0`` / ``k=-1`` / ``window=-1.0`` / ``threshold<=0`` / ``bool``
        arguments are rejected with ``ConfigurationError``, and an empty input
        without a selector fails cleanly instead of writing a 0-byte SDF.
        """
        if isinstance(self.threshold, bool) or not isinstance(self.threshold, (int, float)):
            raise ConfigurationError(
                f"threshold must be a positive finite number, got {self.threshold!r}", hint=""
            )
        if not math.isfinite(self.threshold) or self.threshold <= 0:
            raise ConfigurationError(f"threshold must be > 0, got {self.threshold!r}", hint="")

        if self.k is not None:
            if isinstance(self.k, bool) or not isinstance(self.k, int):
                raise ConfigurationError(f"k must be an integer >= 1, got {self.k!r}", hint="")
            if self.k < 1:
                raise ConfigurationError(f"k must be >= 1, got {self.k!r}", hint="")

        if self.window is not None:
            if isinstance(self.window, bool) or not isinstance(self.window, (int, float)):
                raise ConfigurationError(
                    f"window must be a finite number >= 0, got {self.window!r}", hint=""
                )
            if not math.isfinite(self.window) or self.window < 0:
                raise ConfigurationError(
                    f"window must be non-negative, got: {self.window} kcal/mol", hint=""
                )

        # Mutual exclusivity & presence check across SELECTOR_FIELDS. Uses
        # `is not None` so `window=0.0` counts as provided (and conflicts with
        # `k=1` rather than being silently ignored), while delegating to
        # `config.check_selectors_mutually_exclusive` / `config.require_selector`
        # so error wording and hint keys stay single-sourced.
        selector_values = {name: getattr(self, name, None) for name in SELECTOR_FIELDS}
        provided = {name: value for name, value in selector_values.items() if value is not None}
        if len(provided) > 1:
            check_selectors_mutually_exclusive(selector_values)
            got = ", ".join(f"{name}={value!r}" for name, value in provided.items())
            raise ConfigurationError(
                f"Only one of {' or '.join(SELECTOR_FIELDS)} may be specified, got {got}"
            )
        if not provided:
            require_selector(self.k, self.window)

    def _check_gibbs_temperature_uniformity(self, name: str, mols: list[Chem.Mol]) -> None:
        """Raise ``InputValidationError`` if a Gibbs-ranked group spans multiple ``T_K``."""
        if self.rank_by != RANK_BY_GIBBS:
            return
        seen_numeric: set[float] = set()
        seen_raw: set[str] = set()
        display: set[str] = set()
        for mol in mols:
            if not mol.HasProp(T_K_PROP):
                continue
            raw = mol.GetProp(T_K_PROP).strip()
            if not raw:
                continue
            display.add(raw)
            try:
                value = float(raw)
            except ValueError:
                seen_raw.add(raw)
            else:
                if math.isfinite(value):
                    seen_numeric.add(value)
                else:
                    seen_raw.add(raw)
        if len(seen_numeric) + len(seen_raw) > 1:
            raise InputValidationError(
                f"Records for {name!r} span multiple temperatures "
                f"({', '.join(sorted(display))}); ranking by {G_HARTREE_PROP!r} "
                "requires a uniform temperature per group because G(T) carries a -T*S term.",
                hint="Split records by temperature or recompute thermochemistry at one T.",
            )

    def _account(self, result: FilterResult) -> FilterResult:
        """Add ``result``'s drop counts to this run's tally, and return it."""
        for reason, count in result.dropped.items():
            if count:
                self._drop_totals[reason] = self._drop_totals.get(reason, 0) + count
        return result

    def _filter_mols(self, mols: list[Chem.Mol]) -> FilterResult:
        """Filter molecules to remove duplicates based on RMSD and active energy basis.

        Args:
            mols: List of RDKit Mol objects to filter.

        Returns:
            A ``FilterResult``: unique molecules sorted by ``self._energy_prop``
            (lowest first) so duplicate removal retains the lowest-energy
            representative on the active ranking basis (ensuring ``top_k(k=1)``
            and ``top_k(k>1)[0]`` agree even when a duplicate pair swaps
            electronic vs. Gibbs order). Callers still re-sort on
            ``self._read_energy_hartree`` to preserve exact Hartree-precision
            ordering.
        """
        return filter_conformers(
            mols,
            rmsd_threshold=self.threshold,
            energy_cluster_window=self.energy_cluster_window,
            energy_tol=self.duplicate_energy_tol,
            energy_prop=self._energy_prop,
        )

    def _log_nothing_selected(self, name: str, result: FilterResult) -> None:
        """Say WHY a species contributed no structure to the output.

        An unconditional "No structure converged for X." would mislead a
        reader when every conformer of X was dropped for *stereochemistry*
        (an optimization that inverted a center, so the geometry no longer
        matches the title) or for *connectivity* (a structure that fell
        apart): both point at the input or the chemistry, not at an
        optimizer convergence problem, so that wording would send the
        reader to ``--opt-steps`` and ``--convergence-threshold`` for
        something neither could fix.

        The literal wording survives for the one case where it was true --
        convergence being the sole reason -- because it is the message users
        and their log-scraping scripts have matched on since Auto3D 1.x. When
        the sole reason is convergence there is nothing to add; when it is not,
        the reasons are named.
        """
        if set(result.dropped) <= {"unconverged"}:
            logger.info(f"No structure converged for {name}.")
        else:
            logger.info("No structure selected for %s: %s.", name, result.summary())

    def _check_name_uniformity(self, names: list[str]) -> str:
        """Raise unless every element of ``names`` is identical; return it.

        ``top_k`` and ``top_window`` are each called once per
        ``df.groupby("names")`` group, so every row's name should already be
        the one species id for that group -- this guards the invariant
        rather than enforcing it.
        """
        if len(set(names)) != 1:
            raise ConfigurationError(
                f"All molecules must have the same name, got: {set(names)}", hint=""
            )
        return names[0]

    def _sort_by_energy(self, df_group: pd.DataFrame) -> pd.DataFrame:
        """Sort ``df_group`` by the ``energies`` column, ascending and stably.

        ``kind="stable"``: the default (quicksort) is not stable, so
        two exactly-tied conformers -- the same energy to the precision it is
        stored at -- could come out in either order, nondeterministic with
        respect to input order even though nothing about the input changed.
        A stable sort keeps the tie order equal to the input order, which is
        the only order with no information added by the sort itself.
        """
        return df_group.sort_values(by=["energies"], kind="stable")

    def _stamp_e_rel(self, mol: Chem.Mol, rel_hartree: float) -> None:
        """Write ``rel_hartree`` (Hartree) onto ``mol`` as ``E_rel(eV)``.

        The argument is a difference of two stored Hartree values, exact in
        floating point; the eV conversion here and the eV -> kcal/mol
        conversion in ``_write_results`` (called by ``run``) are the only
        roundings; the published kcal/mol value agrees with a direct
        Hartree -> kcal/mol conversion to within 1e-15 kcal/mol because
        ``HARTREE_TO_KCAL_PER_MOL`` is defined as the product of the two
        factors.

        Takes the relative energy rather than computing it, so a caller that
        must inspect ``rel_hartree`` BEFORE deciding whether to stamp it at
        all can do so -- ``top_window`` must not stamp the molecule that
        breaks its loop, and computing-then-maybe-stamping is the only
        way to keep that decision in the caller.

        The reference this is relative to (``ref_energy`` in the two callers
        below) is the group's single minimum, where the group is everything
        sharing one ``species_id`` -- every enumerated stereoisomer of one
        input, not just one identity. That is a DIFFERENT convention
        from ``domain.energy._comparable_groups``/``set_relative_energies``/
        ``set_relative_gibbs_energies``, which reference each
        ``(species_key, charge)`` identity to its own minimum. Both
        writers publish the same property name under these two different
        references, by design: unifying them would change this ranker's
        reference structure, which is a larger change than either finding
        on its own. This applies to EITHER basis this ranker selects on:
        with ``rank_by=RANK_BY_ELECTRONIC`` the shared property is
        ``E_rel(kcal/mol)``; with ``rank_by=RANK_BY_GIBBS`` it is
        ``G_rel(kcal/mol)`` -- the one a Boltzmann population actually
        divides by RT, so the cross-stereoisomer reference matters most for
        exactly that property, not the electronic one.
        """
        mol.SetProp("E_rel(eV)", str(rel_hartree * HARTREE_TO_EV))

    def top_k(self, df_group: pd.DataFrame, k: int = 1) -> list[Chem.Mol]:
        """Select top-k lowest-energy structures from a group.

        Args:
            df_group: DataFrame group with 'names', 'energies', 'mols' columns.
                Mols marked 'Stereo_changed' are excluded.
            k: Number of top structures to return.

        Returns:
            List of RDKit Mol objects for top-k structures.
        """
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ConfigurationError(f"k must be an integer >= 1, got {k!r}", hint="")
        name = self._check_name_uniformity(list(df_group["names"]))

        df2 = self._sort_by_energy(df_group)
        self._check_gibbs_temperature_uniformity(name, list(df2["mols"]))

        # Optimization: when k=1, skip the expensive RMSD dedup but still
        # apply the validity checks. Return the lowest-energy conformer that
        # passes them; if none pass, return an empty list.
        #
        # The predicates and the drop-reason names are deliberately the same
        # ones `filter_conformers` uses, so the diagnostic a user gets for an
        # empty selection does not depend on which k they asked for. (Dedup is
        # the only thing skipped -- it cannot empty a non-empty set anyway.)
        # The loop stops at the first survivor, so the counts are partial when
        # something IS selected and complete in exactly the case that produces
        # a message.
        if k == 1:
            out_mols = []
            dropped: dict[str, int] = {}
            for mol in df2["mols"]:
                reason = validity_drop_reason(mol)
                if reason is None:
                    out_mols = [mol]
                    break
                dropped[reason] = dropped.get(reason, 0) + 1
            result = self._account(FilterResult(kept=out_mols, dropped=dropped))
        else:
            result = self._account(self._filter_mols(list(df2["mols"])))
            # `filter_conformers` sorts `result.kept` on the ELECTRONIC energy
            # unconditionally (`_energy_sort_key` -> `try_e_tot_ev`), because
            # duplicate detection is a geometry question and always compares
            # electronic energies -- see filtering.py. That order equals the
            # ranking order only when `self.rank_by` is RANK_BY_ELECTRONIC; on
            # the Gibbs basis `result.kept` is sorted on the wrong quantity, so
            # `[:k]` below would truncate on E_tot and drop the true G-minimum.
            # Re-sorting on `self._read_energy_hartree` fixes both bases at once: for
            # the electronic basis `result.kept` is already in that order (this
            # sort is then a no-op, `sorted` being stable), so the default path
            # is unchanged.
            ranked = sorted(result.kept, key=self._read_energy_hartree)
            # Truncation to k is selection, not a filter drop: those conformers
            # are valid and unique, they just lost the ranking, so they are not
            # counted among `dropped` (nothing is "missing" to explain).
            out_mols = ranked[:k] if k < len(ranked) else ranked

        if len(out_mols) == 0:
            # name is already the group's species id (see species_id()
            # above) -- no further splitting here, or a disambiguated id
            # like "KEY_2" would misreport as "KEY" in this message.
            self._log_nothing_selected(name.strip(), result)
        else:
            # Adding relative energies
            # Both sides are Hartree: the readers return the source property's
            # own unit (E_tot and G_hartree are both stored in Hartree), so
            # the difference is formed before any unit conversion.
            ref_energy = self._read_energy_hartree(out_mols[0])
            for mol in out_mols:
                self._stamp_e_rel(mol, self._read_energy_hartree(mol) - ref_energy)
        return out_mols

    def top_window(self, df_group: pd.DataFrame, window: float = 1.0) -> list[Chem.Mol]:
        """Select structures within energy window of the minimum.

        Args:
            df_group: DataFrame group with 'names', 'energies', 'mols' columns.
            window: Energy window in kcal/mol from lowest energy.

        Returns:
            List of RDKit Mol objects within the energy window.
        """
        if isinstance(window, bool) or not isinstance(window, (int, float)):
            raise ConfigurationError(
                f"window must be a finite number >= 0, got {window!r}", hint=""
            )
        if not math.isfinite(window) or window < 0:
            raise ConfigurationError(
                f"window must be non-negative, got: {window} kcal/mol", hint=""
            )
        names = list(df_group["names"])
        name = self._check_name_uniformity(names)

        df2 = self._sort_by_energy(df_group)
        self._check_gibbs_temperature_uniformity(name, list(df2["mols"]))
        result = self._account(self._filter_mols(list(df2["mols"])))
        out_mols = []

        if len(result.kept) == 0:
            # name is already the group's species id -- see the note in
            # top_k above.
            self._log_nothing_selected(name.strip(), result)
        else:
            # `window` is kcal/mol, the unit it is documented in; E_tot and
            # G_hartree are both stored in Hartree, so the comparison below
            # forms the difference in Hartree and converts to kcal/mol once.
            #
            # `result.kept` is sorted on the ELECTRONIC energy unconditionally
            # (`filter_conformers` always sorts by `try_e_tot_ev`, since
            # duplicate detection is a geometry question -- see filtering.py).
            # That coincides with the ranking order only when `self.rank_by`
            # is RANK_BY_ELECTRONIC; on the Gibbs basis it does not, so reading
            # `result.kept[0]` as the reference and breaking out of `kept`'s
            # order picked the lowest-E conformer as the zero of a G_rel window
            # and could stop before every in-window conformer had been seen.
            # Re-sorting on `self._read_energy_hartree` fixes both: for the
            # electronic basis `result.kept` is already in that order (a
            # no-op, `sorted` being stable), so the default path is unchanged.
            ranked = sorted(result.kept, key=self._read_energy_hartree)
            ref_energy = self._read_energy_hartree(ranked[0])
            # The difference is formed in Hartree (exact for two stored values
            # within a factor of two of each other) and converted once. The
            # tolerance is two ulps of the reference energy, converted: one
            # ulp is the resolution of the stored values (the reference is
            # the minimum, so every other stored energy carries at most that
            # much representation error), the second is headroom for the
            # rounding of the final multiply. Both are far below any physical
            # energy difference, 2.9e-10 kcal/mol at -2000 Ha. At a reference
            # of exactly 0 Ha the tolerance degenerates to zero; no molecule
            # has that energy. Converting each absolute energy to eV before
            # subtracting canceled about ten digits and put a conformer
            # exactly `window` above the reference 2e-15 to 5e-12 eV outside
            # an inclusive window.
            boundary_tol = 2.0 * math.ulp(abs(ref_energy)) * HARTREE_TO_KCAL_PER_MOL
            for mol in ranked:
                rel_hartree = self._read_energy_hartree(mol) - ref_energy
                if rel_hartree * HARTREE_TO_KCAL_PER_MOL <= window + boundary_tol:
                    self._stamp_e_rel(mol, rel_hartree)
                    out_mols.append(mol)
                else:
                    break
            # The window is the one drop reason this method owns, and it is
            # merged into the same tally as the filter's own counts rather than
            # reported separately, so `run`'s summary is one accounting of the
            # whole selection. `break` above is safe because `ranked` ascends
            # on the SELECTED basis (`self.rank_by`) -- not necessarily on
            # E_tot -- so every remaining conformer is outside the window too.
            n_outside = len(ranked) - len(out_mols)
            if n_outside:
                self._account(FilterResult(kept=out_mols, dropped={"energy_window": n_outside}))
        return out_mols

    def _read_input(self) -> tuple[pd.DataFrame, InputCounts]:
        """Read ``self.input_path`` into a (names, energies, mols) DataFrame.

        Also returns the three record counts ``run``'s "selected 0" warning
        needs, for records that never reach a group (and so never reach
        ``top_k``/``top_window``'s own ``_drop_totals`` accounting). Returned
        rather than stashed on ``self``, so the counts live only as long as
        the caller keeps them -- the same lifetime they had as locals in
        ``run`` before this method existed.
        """
        mols, names, energies = [], [], []
        n_records = 0
        n_unparsed = 0
        n_unconverged = 0
        n_thermo_failed = 0
        n_unflagged = 0
        # Context-managed so the SDF file handle is released promptly rather than
        # left to GC. The mols are materialized into `mols` inside the block.
        with Chem.SDMolSupplier(self.input_path, removeHs=False) as supplier:
            for position, mol in enumerate(supplier):
                if mol is None:
                    n_unparsed += 1
                    logger.warning(
                        "Skipping record %d of %s: RDKit could not parse it.",
                        position,
                        self.input_path,
                    )
                    continue
                n_records += 1
                # Only an EXPLICIT Converged=false is a failed optimization.
                # A record with no such property never claimed to be an
                # optimizer output at all -- ConformerRanker is public, and
                # any SDF batchopt did not write (opt_geometry output, an
                # ORCA/Gaussian export, a hand-built conformer set) carries
                # none -- and dropping those returned [], wrote a 0-byte file
                # and exited 0. See Auto3D.domain.convergence.
                if not converged_or_unfiltered(mol):
                    n_unconverged += 1
                    continue
                # Skip thermo-failed records (e.g. not_converged, transition_state,
                # errored calc_thermo records) BEFORE requiring the ranking energy
                # property, because failed thermo records legitimately omit G_hartree.
                if not thermo_succeeded_or_unfiltered(mol):
                    n_thermo_failed += 1
                    continue
                if not has_convergence_flag(mol):
                    n_unflagged += 1
                raw_name = mol.GetProp("_Name") if mol.HasProp("_Name") else ""
                name = raw_name.strip()
                if not mol.HasProp(self._energy_prop):
                    hint = (
                        f"Add {E_TOT_PROP!r} (Hartree) to every record, or "
                        "rank a file produced by Auto3D's optimizer."
                        if self.rank_by == RANK_BY_ELECTRONIC
                        else "A Gibbs energy comes from a thermochemistry run: "
                        "produce the file with `calc_thermo` (or `auto3d "
                        "thermo`) before ranking on it, or rank on the "
                        f"electronic energy with rank_by={RANK_BY_ELECTRONIC!r}."
                    )
                    raise InputValidationError(
                        f"Record {position} "
                        f"{'(' + name + ') ' if name else ''}of "
                        f"{self.input_path} has no {self._energy_prop!r} "
                        "property. ConformerRanker selects by energy, so every "
                        "record needs one.",
                        hint=hint,
                    )
                mols.append(mol)
                names.append(self._group_name_for(raw_name))
                energies.append(self._energy_or_refuse(mol, position, name))
        if n_unflagged:
            logger.info(
                "%d of %d record(s) in %s carry no 'Converged' property; they "
                "are not filtered on convergence.",
                n_unflagged,
                n_records,
                self.input_path,
            )

        df = pd.DataFrame({"names": names, "energies": energies, "mols": mols})
        counts = InputCounts(
            n_records=n_records,
            n_unparsed=n_unparsed,
            n_unconverged=n_unconverged,
            n_thermo_failed=n_thermo_failed,
        )
        return df, counts

    def _energy_or_refuse(self, mol: Chem.Mol, position: int, name: str) -> float:
        """The ranking-basis energy in Hartree, or an InputValidationError.

        A present but unreadable value (a Fortran overflow field such as
        ``*********`` is the realistic form) used to parse to None on the Gibbs
        basis, sort last, and then fail inside the selection with a bare
        TypeError for k>1 and window while k=1 silently returned another
        record. The electronic basis already refused early; both do now.
        """
        raw = mol.GetProp(self._energy_prop)
        try:
            value = self._read_energy_hartree(mol)
        except ValueError:
            value = math.nan
        if not math.isfinite(value):
            raise InputValidationError(
                f"Record {position} {'(' + name + ') ' if name else ''}of "
                f"{self.input_path} has an unreadable {self._energy_prop!r} "
                f"value {raw!r}. ConformerRanker selects by energy, so every "
                "record needs a finite numeric one.",
                hint="Fix or remove the record before ranking the file.",
            )
        return value

    def _iterate_groups(self, df: pd.DataFrame) -> Iterator[tuple[str, pd.DataFrame]]:
        """Yield ``(group_name, df_group)`` for each distinct species in ``df``."""
        groups = df.groupby("names")
        for group_name in groups.indices:
            yield group_name, groups.get_group(group_name)

    def _select_for_group(self, df_group: pd.DataFrame) -> list[Chem.Mol]:  # type: ignore[return]
        """Run this ranker's configured selector on one group.

        Dispatch through the registry rather than a hand-written if/elif
        chain on the field names, so the set of selectors this method
        honors is the set `Auto3D.foundation.config` declares -- checked for
        equality at import (see _SELECTORS). Iterating SELECTOR_FIELDS
        rather than the dict also means config.py owns the PRECEDENCE, not
        this module's dict-literal order; `run`'s mutual-exclusivity check
        has already refused more than one anyway.
        """
        for field in SELECTOR_FIELDS:
            value = getattr(self, field, None)
            if value is not None:
                return getattr(self, _SELECTORS[field])(df_group, value)
        # No field in SELECTOR_FIELDS was set, so this always raises.
        require_selector(self.k, self.window)

    def _write_results(self, results: list[Chem.Mol]) -> None:
        """Write ``results`` to ``self.out_path``, atomically.

        Staged through a temporary sibling and renamed into place on clean
        exit (:func:`Auto3D.foundation.utils.atomic_io.atomic_write_path`),
        so a failure partway through the write (a full disk, a killed
        worker) leaves ``self.out_path`` exactly as it was rather than a
        half-written file.
        """
        other_rel_prop = E_REL_KCAL_PROP if self._rel_prop == G_REL_KCAL_PROP else G_REL_KCAL_PROP
        with (
            atomic_write_path(self.out_path, suffix=".sdf") as tmp_path,
            Chem.SDWriter(tmp_path) as f,
        ):
            for mol in results:
                # E_tot arrives in Hartree and leaves in Hartree: every Auto3D
                # writer stores this property in Hartree (see
                # Auto3D.domain.energy). Guarded because Gibbs-only inputs
                # (e.g. external QM exports) may carry G_hartree without E_tot.
                if mol.HasProp(E_TOT_PROP):
                    mol.SetProp(E_TOT_HARTREE_PROP, mol.GetProp(E_TOT_PROP))
                # Named for the basis it was measured on: publishing a Gibbs
                # ranking as `E_rel(kcal/mol)` would label a dG with the
                # electronic property's name. Clear the non-selected relative
                # energy so stale values from an upstream run cannot coexist
                # with fresh ones.
                mol.SetProp(
                    self._rel_prop,
                    str(float(mol.GetProp("E_rel(eV)")) * EV_TO_KCAL_PER_MOL),
                )
                if mol.HasProp(other_rel_prop):
                    mol.ClearProp(other_rel_prop)
                mol.ClearProp("E_rel(eV)")
                # Strip the trailing <isomer>_<conformer> suffix when enabled,
                # keeping the species id intact (see species_id()) so a
                # disambiguated "KEY_2" is not re-collapsed onto "KEY".
                if self.strip_suffixes and mol.HasProp("_Name"):
                    t = mol.GetProp("_Name")
                    mol.SetProp("_Name", species_id(t))
                f.write(mol)

    def run(self) -> list[Chem.Mol]:
        """Execute ranking and write selected conformers to output file.

        Returns:
            List of selected RDKit Mol objects.

        Raises:
            ConfigurationError: If neither k nor window is specified, or if
                both are (top-k and energy-window selection are alternatives,
                not composable -- only one is ever consulted below, so
                setting both would silently make one of them inert; callers
                reaching here through Auto3DOptions already had
                this caught earlier, at construction time, with
                ConfigurationError -- this is the same guard, raising the
                same exception type, for callers that construct
                ConformerRanker directly).
            InputValidationError: If a record carries no ``E_tot`` property,
                or carries a ranking-basis energy (``E_tot`` or
                ``G_hartree``) that is present but not a finite number.
                Ranking is selection by energy; a record with no energy
                cannot be ranked, and refusing the file beats emitting a
                bare ``KeyError('E_tot')`` from inside RDKit.
        """
        logger.info("Begin to select structures that satisfy the requirements...")
        self._validate_configuration()
        results = []
        # Fresh tally per run, so a ranker reused for a second file does not
        # report the first file's drops (see _account).
        self._drop_totals = {}

        df, counts = self._read_input()
        for _, df_group in self._iterate_groups(df):
            results += self._select_for_group(df_group)

        if counts.n_records and not results:
            # A non-empty input that selects nothing writes a 0-byte SDF and
            # returns []. WARNING, not INFO: `logging.lastResort` puts WARNING
            # and above on stderr even for a caller who never ran
            # configure_logging, which is every direct API caller.
            #
            # The reasons are the ones that actually fired, not a
            # hand-maintained list of everything it MIGHT have been, which
            # would leave the reader to work out which, and which would have
            # to be edited by hand every time a filter was added. `_drop_totals` is the tally
            # `top_k`/`top_window` fed as they ran; the counts below are
            # the drops `run` itself made, before grouping, which never reach a
            # filter and so are not double-counted.
            totals = dict(self._drop_totals)
            for reason, count in (
                ("unparsed", counts.n_unparsed),
                ("unconverged", counts.n_unconverged),
                ("thermo_failed", counts.n_thermo_failed),
            ):
                if count:
                    totals[reason] = totals.get(reason, 0) + count
            summary = FilterResult(kept=[], dropped=totals).summary()
            logger.warning(
                "Selected 0 structures from %d record(s) in %s, so %s is empty: %s.",
                counts.n_records,
                self.input_path,
                self.out_path,
                summary or "no filter reported a reason",
            )

        self._write_results(results)
        return results


# Runs at import: a selector declared in config.py with nothing wired to it
# here, or wired to a method that does not exist, fails the import rather than
# being discovered by a user whose `--k=1` was silently ignored.
_verify_selector_registry(_SELECTORS, SELECTOR_FIELDS, ConformerRanker)


_LEGACY_NAMES = {"ranking": "ConformerRanker"}


def __getattr__(name: str):
    if name in _LEGACY_NAMES:
        new = _LEGACY_NAMES[name]
        warnings.warn(
            f"Legacy name {__name__}.{name} is deprecated; use {__name__}.{new} (removed in 4.0)",
            DeprecationWarning,
            stacklevel=2,
        )
        return globals()[new]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
