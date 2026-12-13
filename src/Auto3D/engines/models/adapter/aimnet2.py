"""AIMNet2: the one in-tree adapter whose forces come from the backend, not autograd.

Cut from this package's single-file predecessor.
"""

from __future__ import annotations

import torch

from Auto3D.engines.models.adapter.base import BaseModelAdapter
from Auto3D.engines.models.adapter.validation import _validate_outputs
from Auto3D.engines.models.availability import require_aimnet
from Auto3D.foundation.exceptions import ConfigurationError
from Auto3D.foundation.utils.logging_config import get_logger

logger = get_logger(__name__)

#: The two refusals ``AIMNet2Calculator._validate_species_and_charge`` raises as
#: a plain ``ValueError``, each identified by the one phrase that states the
#: refusal rather than the advice wrapped around it. Element coverage
#: (``implemented_species``) and net charge (``supports_charged_systems``) go
#: through that single validator, which ``eval`` runs before it branches on
#: ``hessian``, so these two phrases cover both of this adapter's calculator
#: call sites. See :meth:`AIMNet2Adapter._run_calculator`.
_CALCULATOR_REJECTIONS = (
    "are not in this model's implemented_species",
    "does not support net-charged systems",
)


class AIMNet2Adapter(BaseModelAdapter):
    """Adapter for AIMNet2 models served by the `aimnet` package.

    Models are resolved by registry name/alias (e.g. 'aimnet2',
    'aimnet2-2025', 'aimnet2-nse') and auto-downloaded + sha256-validated
    into ~/.cache/aimnet on first use. Supports charged molecules and the
    full AIMNet2 element set.

    The optimizer feeds a padded (B, N, 3) batch. AIMNet2 does not tolerate
    padding atoms (species 0 at the origin yields NaN), so this adapter
    flattens real atoms and uses the calculator's ragged `mol_idx` batching,
    then scatters forces back into the padded (B, N, 3) layout (padded slots
    receive zero force).

    Defines no ``energy`` override: ``_energy_graph`` calls the calculator with
    ``forces=False`` and returns float64 energies -- skipping the wasted
    backward pass on single-point energies when ``coords.requires_grad`` is
    False, while keeping the full energy (including external D3/Coulomb)
    connected to ``coords`` in the autograd graph when ``coords.requires_grad``
    is True.
    """

    # No `duplicate_energy_tol` here: :class:`BaseModelAdapter` carries the
    # attribute so that an adapter CAN deduplicate its conformers with its own
    # number, and this one deliberately does not set it, so AIMNet2 runs use
    # the shared ``DEFAULT_DUPLICATE_ENERGY_TOL``. The 2026-10-16 measurement
    # put this engine's largest spread between two optimizations of the same
    # starting structure at 9.9e-03 eV (0.23 kcal/mol), just under that
    # constant. That row is salbutamol: its arrangements agree to 0.0647 A
    # heavy-atom RMSD, the duplicate filter's own criterion, but the molecule
    # carries hydroxyl and amine hydrogens whose alternative orientations are
    # distinct minima that can be close in energy -- this engine's smallest
    # measured gap between two conformers the heavy-atom criterion cannot
    # separate is 0.0073 eV, below that row -- so an O-H rotamer or N-H
    # invertomer pair is not excluded (the next case, 4.0e-03 eV, has no such
    # rotor). The spread was also 1.4x above its own reading an hour earlier,
    # so a value built on it would be built on a draw rather than a bound --
    # and five times it, 0.050 eV (1.15 kcal/mol, 1.9 kT at 298 K), would
    # merge 6 of the 12 distinct pairs measured for this engine on 2026-10-19,
    # in every one of three repeats, against the 1 this constant merges; those
    # 12 span 0.17 to 5.5 kcal/mol with a median of 1.3, and all 12 come from
    # salbutamol and diethanolamine. That matters here
    # because this class serves ``aimnet2``, ``aimnet2-2025``, ``aimnet2-nse``
    # and ``aimnet2-pd`` while only the default model was measured. See
    # ``benchmarks/results-notes/2026-10-16-batch-noise.md`` and
    # ``benchmarks/results-notes/2026-10-19-rotamer-splittings.md``.

    def __init__(
        self,
        model_name: str = "aimnet2",
        device: torch.device | None = None,
        compile_model: bool = False,
    ) -> None:
        """Initialize the AIMNet2 adapter.

        Args:
            model_name: aimnet registry name/alias.
            device: Target device.
            compile_model: Forwarded to AIMNet2Calculator (torch.compile).

        Raises:
            DependencyError: The ``aimnet`` package is not installed.
        """
        require_aimnet()
        from aimnet.calculators import AIMNet2Calculator

        if device is None:
            device = torch.device("cpu")
        self.model_name = model_name
        calc = AIMNet2Calculator(model_name, device=device, compile_model=compile_model)
        super().__init__(calc.model, device, coord_pad=0.0, species_pad=0, compile_model=False)
        self._calc = calc
        # One warning per adapter instance when an open-shell molecule reaches a
        # one-channel model; see _with_spin.
        self._warned_open_shell = False

    def _with_spin(self, data: dict, mults: torch.Tensor | None) -> dict:
        """Add aimnet's ``mult`` input for an NSE model; warn once if a one-channel model is asked for an open shell.

        An NSE model (two charge channels) requires ``mult`` and raises without
        it, so a batch of singlets is filled with ones. A one-channel model never
        reads ``mult``, so it is not sent; a multiplicity above 1 there means the
        molecule is evaluated as a closed shell, which the warning says once.
        ``mult`` takes the dtype and device of the ``charge`` entry already in
        ``data``, whatever the caller built it from.

        aimnet's ``mult`` is the multiplicity itself, 2S+1 -- the same
        convention :func:`Auto3D.domain.multiplicity.resolve_multiplicity`
        returns, so the value is passed through unscaled; the calculator
        derives the number of unpaired electrons from it internally.
        """
        charge = data["charge"]
        # Checked here, on the host, because the alternative diagnosis is an
        # aimnet-internal broadcast or index error several frames down: this
        # tensor must carry one multiplicity per molecule, exactly as `charge`
        # does, and both are built per batch by the padder or by one of the
        # single-molecule callers.
        if mults is not None and mults.shape != charge.shape:
            raise ValueError(
                f"mults has shape {tuple(mults.shape)}, expected {tuple(charge.shape)}"
            )
        if self._calc.is_nse:
            mult = (
                torch.ones_like(charge)
                if mults is None
                else mults.to(device=charge.device, dtype=charge.dtype)
            )
            data["mult"] = mult
        elif mults is not None and not self._warned_open_shell and bool((mults > 1.0).any()):
            self._warned_open_shell = True
            logger.warning(
                "%s has one charge channel and evaluates an open-shell molecule as a closed shell; "
                "select aimnet2-nse to use the spin multiplicity.",
                self.model_name,
            )
        return data

    def _run_calculator(self, data: dict, **kwargs: bool) -> dict:
        """Call the calculator, typing its species/charge refusal on the way out.

        ``AIMNet2Calculator`` refuses an atomic number outside the model's
        ``implemented_species``, and a net charge on a model whose family
        declares ``supports_charged_systems`` false, with a plain
        ``builtins.ValueError``. That is not an ``Auto3DError``, so it escaped
        Auto3D's error taxonomy and its exit codes entirely: an unhandled
        traceback out of the very engine Auto3D's own routing had sent the user
        to, since ``models.policy``'s ANI refusal for such a molecule names
        AIMNET. Raising :class:`~Auto3D.foundation.exceptions.ConfigurationError`
        gives it exit code 2 -- the code that ANI refusal already carries -- so
        the two engines finally refuse the same input the same way on the
        entry points that let it reach the caller (``auto3d energy``,
        ``auto3d optimize``, ``smiles2mols``). Two others deliberately do not:
        ``auto3d thermo``'s driver keeps and marks a failed record instead of
        aborting, so it stays at exit 0 and the gain is a classified error in
        its per-record warning; ``auto3d run`` and ``main`` optimize in a
        child process and report their own ``OptimizationError`` for a chunk
        that produced nothing, so there the gain is the typed error in that
        chunk's log. The CHANGELOG entry states all three.

        Upstream's message is preserved WHOLE rather than paraphrased: it names
        the offending atomic numbers and the model's full supported set, and
        that set is per registry model (``aimnet2-pd`` covers palladium, the
        default does not), so no fixed text on this side could state it. The
        sentence added in front names the model and says nothing about the
        cause, because the element and the charge refusal share this validator
        and would not share one diagnosis.

        Any other ``ValueError`` is re-raised untouched -- a bare ``raise``, so
        the same object with its traceback intact. The discrimination is by
        message shape because that is all upstream offers: the validator raises
        the built-in type and defines no exception class of its own. Matching
        narrowly is the safe direction. An upstream rewording stops the
        conversion and restores the untyped traceback, which is merely the old
        behavior; a loose match would retype an unrelated ``ValueError`` as a
        configuration error and misdiagnose it, which is worse than the defect.

        Neither guard this class raises of its own is inside the converted
        region. ``forward``'s ``atom_mask`` refusal runs well before this
        method is reached, and ``_with_spin``'s ``mults`` shape check runs
        while this call's arguments are still being built -- ``_with_spin`` is
        an argument expression at both call sites, evaluated before the ``try``
        below is entered.

        Args:
            data: The calculator input, already through :meth:`_with_spin`.
            **kwargs: ``forces=True`` or ``hessian=True``, as each call site
                sends; passed through unchanged.

        Returns:
            The calculator's output dict, exactly as returned.

        Raises:
            ConfigurationError: The calculator refused this input's elements or
                its net charge. ``__cause__`` is upstream's ``ValueError``.
        """
        try:
            # Annotated, not returned directly: `aimnet` ships no type
            # information, so `self._calc` is `Any` and a bare return of its
            # result would be a `no-any-return` error here rather than at the
            # two call sites that unpack it.
            result: dict = self._calc(data, **kwargs)
        except ValueError as exc:
            if not any(phrase in str(exc) for phrase in _CALCULATOR_REJECTIONS):
                raise
            raise ConfigurationError(
                f"{self.model_name} cannot evaluate this input. {exc}",
                hint_key="aimnet_rejected_input",
            ) from exc
        return result

    def analytic_hessian(
        self,
        coords: torch.Tensor,
        species: torch.Tensor,
        charges: torch.Tensor,
        *,
        mults: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """AIMNet2's native analytic Hessian, through the FULL energy pipeline.

        The external D3 dispersion and Coulomb modules are part of that
        pipeline. Differentiating this adapter's ``.model`` instead silently
        drops them (D3 is attractive at bonding range), stiffening every bond
        and shifting C-H stretches up by ~4%, ~130 cm-1, with nothing in the
        output signalling it -- which is why this override exists rather than
        letting the base class's ``None`` send AIMNet2 down the autograd path.

        This method exists so ``Auto3D.entry.ASE.thermo._load_hessian_model`` can
        get AIMNet2's analytic Hessian without a caller ever dispatching on
        ``isinstance(model, AIMNet2Calculator)``: the capability lives on the
        contract, so the third-party type no longer appears in Auto3D's control
        flow and ``_load_hessian_model`` has one return type instead of two.

        Args:
            coords: (1, n_atoms, 3). fp32 in practice -- whole-graph fp64
                through AIMNet2 would be false precision, so unlike the ANI /
                custom autograd path this one is not upcast.
            species: atomic numbers, (1, n_atoms). Identity-mapped by
                :meth:`BaseModelAdapter.to_species`.
            charges: molecular charge, (1,). Passed to the calculator exactly as
                received (no dtype coercion): the calculator prepares its own
                input tensors, and casting here would change the numbers this
                path has always produced.
            mults: spin multiplicity, (1,), or None when the molecule is a
                singlet. A spin-aware model builds its Hessian at this
                multiplicity, so the vibrational frequencies of an open-shell
                record belong to the same spin state as its energy.

        Returns:
            Hessian in eV/A^2, shape ``(n_atoms, 3, n_atoms, 3)`` as aimnet
            returns it.
        """
        result = self._run_calculator(
            self._with_spin({"coord": coords, "numbers": species, "charge": charges}, mults),
            hessian=True,
        )
        return result["hessian"]

    def to_double(self) -> None:
        """Refuse: AIMNet2 has no meaningful whole-graph fp64 form.

        Two independent reasons, either sufficient. Whole-graph fp64 through
        AIMNet2 is false precision -- the network is trained and evaluated in
        fp32 -- and this adapter never needs the upcast anyway, because
        :meth:`analytic_hessian` above means it is never differentiated by
        autograd. ``Auto3D.entry.ASE.thermo._load_hessian_model`` accordingly upcasts
        the ANI and custom-model branches and not this one.

        The mechanism would also be wrong, not merely unnecessary: ``self.model``
        is ``self._calc.model``, the same object, so upcasting it here mutates the
        module underneath an ``AIMNet2Calculator`` that prepares its own fp32
        input tensors.

        Inheriting :meth:`BaseModelAdapter.to_double` would make all of that a
        silent, working-looking call. This raise is the same judgment
        :meth:`analytic_hessian` documents for ``None``: a member that cannot
        honestly do what it says must say so rather than appear to comply.
        """
        raise NotImplementedError(
            "AIMNet2 has no fp64 form: it is trained and evaluated in float32, "
            "and its Hessian is analytic, so it is never differentiated by "
            "autograd and never needs the upcast. Use analytic_hessian instead."
        )

    def _prepare_batch(
        self,
        coords: torch.Tensor,
        species: torch.Tensor,
        charges: torch.Tensor,
        atom_mask: torch.Tensor | None,
        mults: torch.Tensor | None,
    ) -> tuple[dict, torch.Tensor, int, int]:
        """Validate ``atom_mask``, flatten real atoms, and attach spin multiplicity."""
        if atom_mask is None and species.shape[0] > 1 and bool((species == self.species_pad).any()):
            raise ValueError(
                "AIMNet2Adapter needs atom_mask for a padded batch: a slot equal "
                "to species_pad (0) is either padding or a dummy atom, and this "
                "adapter cannot tell which without the mask pad_from_mols "
                "returns. An unpadded batch may omit it."
            )
        b, n = species.shape[0], species.shape[1]
        if atom_mask is None:
            mask = torch.ones((b, n), dtype=torch.bool, device=species.device)
        else:
            mask = atom_mask.to(device=species.device, dtype=torch.bool)
        coord_flat = coords[mask]  # (M, 3)
        numbers_flat = species[mask]  # (M,)
        mol_idx = torch.arange(b, device=species.device).unsqueeze(1).expand(b, n)[mask]  # (M,)
        data = self._with_spin(
            {
                "coord": coord_flat,
                "numbers": numbers_flat,
                "charge": charges.to(coord_flat.dtype),
                "mol_idx": mol_idx,
            },
            mults,
        )
        return data, mask, b, n

    def forward(
        self,
        coords: torch.Tensor,
        species: torch.Tensor,
        charges: torch.Tensor,
        atom_mask: torch.Tensor | None = None,
        *,
        mults: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute energies (eV) and forces (eV/A) for a padded batch.

        Args:
            coords: (batch, n_atoms, 3); padded slots at coord_pad.
            species: atomic numbers (batch, n_atoms); padded slots at
                species_pad. The VALUE is never inspected here -- see below.
            charges: molecular charges (batch,).
            atom_mask: Boolean (batch, n_atoms), True for real atoms, as
                returned by :func:`Auto3D.engines.batch_opt.padding.pad_from_mols`.
                Required for a padded batch, and now ENFORCED rather than merely
                documented -- see ``Raises`` below. ``None`` means every slot is
                a real atom, which is what the unpadded single-molecule callers
                (``ASE/thermo.py``'s ASE Calculator, ``auto3d models test``)
                want.
            mults: spin multiplicity per molecule, (batch,), or ``None`` when
                every molecule is a singlet. A spin-aware model (two charge
                channels) receives this value, filled with ones when it is
                ``None``, because it requires one; a one-channel model receives
                nothing and evaluates the molecule as a closed shell. See
                :meth:`_with_spin`.

        Returns:
            (energy[batch], forces[batch, n_atoms, 3]) in eV and eV/A. Padded
            atom slots have zero force.

        Raises:
            ValueError: ``atom_mask`` is ``None`` on a batch of two or more
                molecules that contains a slot equal to ``species_pad`` (0).
                Such a slot is either padding or a dummy atom and this adapter
                cannot tell which, so both readings are refused instead of one
                being guessed: treating it as padding deletes a real atom,
                and treating it as an atom feeds AIMNet2 a ghost
                at the origin, which returns NaN. A caller with a padded batch
                has the mask -- the padder returned it alongside the other three
                tensors. This is the one place the sentinel VALUE is read, and it
                is read only to refuse; the mask that drives the arithmetic below
                is still never derived from it.

                "Two or more molecules" is a deliberate concession, not an
                oversight, and dropping the ``> 1`` clause would break working
                callers. A SINGLE molecule may legitimately contain a species-0
                dummy ``*`` atom -- that is the whole R-group case this check is
                about -- and whether such a molecule is scored at all is the
                engine policy's decision (``models.policy._requires_aimnet``
                routes it here on purpose), not this method's. Four production
                paths hand exactly that over unmasked at B == 1
                (``ASE/thermo/calculator.py``, ``ASE/thermo/driver.py``,
                ``ASE/thermo/vibrations.py``, ``cli/commands/models.py``), and
                their coverage is slow-marked, so the fast tier would not report
                the breakage.

                The check is also value-based, so it is narrower than "a padded
                batch without a mask is refused" and must not be read as that.
                It cannot see a hand-built batch padded with any value other than
                ``species_pad``, nor a padded batch exactly one molecule wide
                (which ``pad_from_mols`` cannot produce -- it pads to the widest
                molecule -- but ``PaddedBatch.sub(slice(i, i + 1))`` with the mask
                dropped by hand can). Nothing stronger is available from the
                tensors alone without putting a sentinel comparison back into the
                arithmetic, which this check forbids.

        The real-atom mask is the caller's explicit ``atom_mask``, NEVER
        ``species != self.species_pad``. This adapter's ``species_pad`` is 0
        and it consumes raw atomic numbers, so the sentinel comparison deleted
        atomic number 0 -- an R-group/dummy ``*`` atom, which
        ``models.policy._requires_aimnet`` routes to precisely this engine.
        For ``*CCO`` the padder reported 9 real atoms and this adapter scored
        8: the energy belonged to a different species, and the dummy atom got
        exactly zero force and stayed frozen for the whole optimization. That
        is the collision class ``padding.pad_from_mols`` documents.
        """
        data, mask, b, n = self._prepare_batch(coords, species, charges, atom_mask, mults)
        result = self._run_calculator(data, forces=True)
        energy = result["energy"].reshape(-1).to(torch.double)  # (B,)
        forces_flat = result["forces"].reshape(-1, 3)  # (M, 3)

        forces = torch.zeros(b, n, 3, dtype=forces_flat.dtype, device=forces_flat.device)
        forces[mask] = forces_flat
        _validate_outputs(energy, forces)
        return energy, forces

    def _energy_graph(
        self,
        coords: torch.Tensor,
        species: torch.Tensor,
        charges: torch.Tensor,
        atom_mask: torch.Tensor | None = None,
        mults: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute energies only via ``_run_calculator(..., forces=False)``.

        Shares ``_prepare_batch`` with :meth:`forward` (same ``atom_mask``
        validation, real-atom flattening, and spin handling), but asks the
        calculator for ``forces=False`` so:

        * single-point energy calls (``calc_spe`` / ``energy_batched``, where
          ``coords.requires_grad`` is False) skip the wasted backward pass;
        * differentiable callers passing ``coords.requires_grad=True`` receive
          an energy tensor connected to ``coords`` in the autograd graph
          (including external D3 and Coulomb contributions), unlike
          ``forces=True`` whose internal ``autograd.grad(..., create_graph=False)``
          consumed and freed the graph.
        """
        data, _mask, _b, _n = self._prepare_batch(coords, species, charges, atom_mask, mults)
        result = self._run_calculator(data, forces=False)
        energy: torch.Tensor = result["energy"].reshape(-1).to(torch.double)  # (B,)
        return energy
