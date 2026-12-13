"""The two torchani-family adapters: ANI2xt (indexed species) and ANI2x (periodic table).

Cut from this package's single-file predecessor.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch
import torch.nn as nn

from Auto3D.engines.models.adapter.base import BaseModelAdapter
from Auto3D.engines.models.adapter.compiling import _try_compile
from Auto3D.engines.models.ani2xt import ANI2xt, element_indices, self_atomic_energies
from Auto3D.engines.models.species import to_ani2xt_species
from Auto3D.foundation.constants import HARTREE_TO_EV
from Auto3D.foundation.utils.logging_config import get_logger

logger = get_logger(__name__)

#: Row-count quantum for the compiled per-element loop's index tensors. Every
#: such tensor is padded up to a positive multiple of this, so Dynamo never
#: sees one sized 0 or 1 and cannot 0/1-specialize the compiled frame on it.
#: 8 and 32 are the two values the recipe names; 8 is the smaller, and the
#: padding is pure overhead, so it is the one measured.
_PAD_QUANTUM = 8

#: Whether :meth:`ANI2xtAdapter._compile` installs that padding. Read at
#: compile-install time, so one process can build an adapter under each
#: setting and measure both; it reaches nothing outside
#: ``compile_model=True``, which is off by default.
#: See ``benchmarks/measure_mark_dynamic.py``.
_PAD_INDEX_TO_QUANTUM = True


def _pad_index_to_quantum(idx: torch.Tensor, scratch_start: int) -> torch.Tensor:
    """``idx`` extended to a positive multiple of :data:`_PAD_QUANTUM`.

    The padding rows are ``scratch_start``, ``scratch_start + 1``, ... --
    consecutive and therefore distinct, so the ``index_copy`` they feed has no
    duplicate target and stays deterministic under
    ``torch.use_deterministic_algorithms``, which Auto3D lets a caller request
    (``Auto3D.engines.torch_config``). The caller gives each element a block of
    :data:`_PAD_QUANTUM` scratch rows of its own, which is the most any one
    element can need.

    The target is ``max(q, ceil(n / q) * q)``, not the bare ``ceil``: an
    element absent from the batch has ``n == 0``, whose next multiple of ``q``
    is 0, and a 0-sized tensor is exactly the thing this is here to prevent --
    the common case, not an edge one, since most batches carry three or four
    of the seven elements.
    """
    n = int(idx.shape[0])
    quanta = max(1, -(-n // _PAD_QUANTUM))
    target = quanta * _PAD_QUANTUM
    if target == n:
        return idx
    pad = torch.arange(target - n, dtype=idx.dtype, device=idx.device) + scratch_start
    return torch.cat([idx, pad])


def _quantize_index_shapes(
    atom_energies_fn: Callable[..., torch.Tensor],
) -> Callable[..., torch.Tensor]:
    """Wrap the compiled per-element loop so no index tensor it sees is 0/1-sized.

    Each distinct element-presence pattern across a run 0/1-specializes
    ``element_indices``'s seven per-element row-index tensors, so past
    ``torch._dynamo.config.recompile_limit`` of those patterns the compiled
    frame silently falls back to eager. Rounding every index tensor up to a
    positive multiple of :data:`_PAD_QUANTUM` leaves Dynamo no 0 or 1 to
    specialize on, and ``mark_dynamic`` on the padded dimension then asks for
    one graph covering the rest.

    The padding runs **outside** the compiled callable, which is why this
    wraps the result of ``_try_compile`` rather than the other way round:
    :func:`_pad_index_to_quantum` reads ``idx.shape[0]`` as a Python integer
    and branches on it, and inside a graph that branch would be a guard --
    another specialization, in place of the one being removed. Reading the
    shape costs nothing here: ``element_indices`` already took its one host
    readback, so these tensors have concrete sizes and no synchronization is
    added.

    The cost, paid on every forward: one copy of ``aev_flat``, and up to
    ``_PAD_QUANTUM`` extra MLP rows per element (56 at ``_PAD_QUANTUM`` 8)
    whose energies are computed and discarded. Scratch rows carry a zero AEV,
    which every network maps to a finite number, and they land in scratch
    slots of the output that the slice below drops. The ``torch.cat``
    duplicates the whole AEV block and autograd keeps it for the backward
    pass, which measured as 57.5 MiB (14.3%) of extra peak allocation on the
    32-pattern sweep, identical in every pass of both samples.

    The rows that survive the slice are *not* bit-identical to the unpadded
    result, which is the thing this docstring would otherwise imply. Each
    network now runs over a few more rows, and a float32 matrix multiply over
    a different row count is free to reduce in a different order: one to two
    float32 ULP, measured at 1.47e-06 eV against eager over the pattern set
    -- between the two readings of the unpadded compile it replaces, and 680x
    under the tolerance ``create_model``'s construction probe applies.
    Reordered arithmetic, not an error term that grows.
    """

    def padded(
        networks: nn.ModuleList | Sequence[nn.Module],
        aev_flat: torch.Tensor,
        elem_index: list[torch.Tensor],
        n_rows: int,
    ) -> torch.Tensor:
        num_elements = len(elem_index)
        scratch_rows = num_elements * _PAD_QUANTUM
        aev_ext = torch.cat([aev_flat, aev_flat.new_zeros((scratch_rows, aev_flat.shape[-1]))])
        torch._dynamo.mark_dynamic(aev_ext, 0)
        padded_index = []
        for position, idx in enumerate(elem_index):
            padded_idx = _pad_index_to_quantum(idx, n_rows + position * _PAD_QUANTUM)
            torch._dynamo.mark_dynamic(padded_idx, 0)
            padded_index.append(padded_idx)
        out = atom_energies_fn(networks, aev_ext, padded_index, n_rows + scratch_rows)
        return out[:n_rows]

    return padded


class ANI2xtAdapter(BaseModelAdapter):
    """Adapter for ANI2xt model.

    ANI2xt is a retrained version of ANI with improved performance.
    Uses indexed species (H=0, C=1, N=2, O=3, F=4, S=5, Cl=6).

    ``compile_model=True`` compiles the per-element network evaluation only; the
    AEV computer stays eager because compiling it would corrupt the energies:
    torchani's AEV computer compiles *successfully* under ``torch.compile``,
    but returns energies off by hundreds of eV with no error raised. Only
    ``_atom_energies_fn`` -- the per-element loop, free of a data-dependent
    branch that would otherwise make it uncompilable on its own -- is
    compiled (``tests/test_ani2xt_atom_energies.py``), with its index tensors
    padded by :func:`_quantize_index_shapes` so the frame is not
    0/1-specialized out of existence.

    What that buys, measured on one L40S over 32 element-presence patterns in
    two sessions (``benchmarks/results-notes/2026-10-19-mark-dynamic.md``):
    the compiled frame stops falling back to eager (two compiles for the whole
    pattern set instead of nine, one of which was suppressed); at 64
    conformers per batch it is 1.07x and 1.21x eager in the two sessions, and
    at 256 conformers 1.18x and 1.24x; at 1 and 8 conformers it is within
    noise of eager. The two sessions are quoted as a range rather than
    summarized, because two is too few to put an interval on and they differ
    by more than the within-session spread. Those are per-forward figures on
    one card, not a whole-run speedup -- the cold compile is paid once per
    process and is not in them.
    """

    # No `duplicate_energy_tol` here: :class:`BaseModelAdapter` carries the
    # attribute so that an adapter CAN deduplicate its conformers with its own
    # number, and this one deliberately does not set it, so ANI2xt runs use
    # the shared ``DEFAULT_DUPLICATE_ENERGY_TOL``. The 2026-10-16 measurement
    # put this engine's spread between two optimizations of one minimum at
    # 2.10e-03 eV (0.048 kcal/mol), a fifth of that constant and the steadiest
    # of the three engines -- its two readings that day agree to 3% -- and
    # five times it rounds to 0.011 eV, within rounding of the constant, so a
    # per-engine value here would change nothing. See
    # ``benchmarks/results-notes/2026-10-16-batch-noise.md``.

    def __init__(self, device: torch.device, compile_model: bool = False) -> None:
        """Initialize ANI2xt adapter.

        Args:
            device: Target device for computations.
            compile_model: Whether to apply torch.compile() for optimization.
        """
        model = ANI2xt(device)
        num_elements = len(model.networks)
        energy_shifts = model.energy_shifts
        super().__init__(model, device, coord_pad=0.0, species_pad=-1, compile_model=compile_model)
        # Precompute-and-pass plumbing for ANI2xt.forward. Both helpers are pure
        # functions of `species`, and both have to be called from *outside*
        # ANI2xt.forward for it to be compilable at all: element_indices has a
        # data-dependent output shape, and a graph break inside forward's
        # per-element loop makes Dynamo skip the whole frame rather than split
        # it, which is why compile_model=True would otherwise produce zero
        # subgraphs for this model. Bound as instance attributes here (both
        # are already imported at module scope, above) so `_call_model`'s `getattr(self,
        # "_element_indices", None)` can tell a real ANI2xt apart from the toy
        # models several tests substitute by bypassing __init__ -- see
        # `_call_model`'s docstring.
        self._element_indices = element_indices
        self._self_atomic_energies = self_atomic_energies
        self._num_elements = num_elements
        self._energy_shifts = energy_shifts

    def _compile(self, model: nn.Module) -> nn.Module:
        # Compile only the per-element MLP evaluation. Compiling the whole
        # module (which includes torchani's AEVComputer) gives energies off by
        # hundreds of eV with no error raised. The AEV stays eager.
        #
        # Each distinct element-presence pattern across a run 0/1-specializes
        # `element_indices`'s seven per-element row-index tensors, so past
        # `torch._dynamo.config.recompile_limit` of those patterns the frame
        # silently falls back to eager. `_quantize_index_shapes` removes the 0
        # and the 1 from those sizes before Dynamo sees them, so there is
        # nothing left for that specialization to fire on; see its docstring
        # for the cost, and
        # `benchmarks/results-notes/2026-10-19-mark-dynamic.md` for what it
        # buys.
        #
        # Why the padding and not one of the direct knobs, which is the first
        # question this raises: `torch._dynamo.mark_dynamic` alone does not
        # fix it on torch 2.9.1+cu128 -- with seven simultaneously varying,
        # frequently 0/1-sized dims, Dynamo's own 0/1 specialization
        # recompiles anyway ("to avoid specialization try
        # torch._dynamo.mark_unbacked"); `mark_unbacked` instead raises
        # `GuardOnDataDependentSymNode: Eq(u7, 0) | Eq(u7, 1)` inside
        # Inductor's constant-folding pass; and stacking
        # `torch.fx.experimental._config.backed_size_oblivious = True` with
        # `use_duck_shape = False` and
        # `torch._inductor.config.joint_graph_constant_folding = False` only
        # trades that failure for a broadcast-lowering guard on the same
        # size-1 question. Every one of those asks Dynamo to stop caring about
        # the 0 and the 1; the padding removes them instead, which is the only
        # form of the request this torch honors.
        compiled = _try_compile(model._atom_energies_fn)
        if _PAD_INDEX_TO_QUANTUM:
            compiled = _quantize_index_shapes(compiled)
        model._atom_energies_fn = compiled
        return model

    def to_species(self, atomic_numbers: Sequence[int]) -> list[int]:
        """Remap atomic numbers to ANI2xt's 0-based network indices.

        ANI2xt's species mapping is fixed to atomic-number order with no
        periodic-table option, so its ``forward`` expects H=0, C=1, N=2, O=3,
        F=4, S=5, Cl=6 -- not atomic numbers. The remap lives on the adapter
        (rather than in a name-keyed free function the caller had to
        remember to invoke) so it cannot be omitted at one call site and
        applied at another, where thermo and the CLI health check could
        then silently score a different molecule than the one submitted.

        Raises:
            ValueError: An atomic number outside ANI2xt's element set.
        """
        return to_ani2xt_species(atomic_numbers)

    def _model_inputs(self, coords, charges):
        if self._dtype == torch.float64:
            return coords.to(self._dtype), charges.to(self._dtype)
        return coords, charges

    def _energy_graph(self, coords, species, charges, atom_mask=None, mults=None):
        """ANI2xt's float64 totals; ``charges``, ``atom_mask`` and ``mults`` are unused
        (its padding index is -1, and it has no spin input)."""
        return self._call_model(species, coords)

    def _call_model(self, species: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        """Invoke ``ANI2xt.forward`` with the species-only terms precomputed.

        ``element_indices`` collapses seven ``nonzero`` calls -- seven
        host-device synchronizations per forward on CUDA -- into a single host
        readback of a fixed-size count vector, and ``self_atomic_energies``
        removes a seven-iteration Python loop that recomputed a constant. Doing
        both out here rather than inside ``forward`` is also what leaves
        ``forward`` free of data-dependent ops, so ``compile_model=True`` has a
        frame it can actually compile.

        Not cached across calls: the optimization loop gathers a fresh
        ``species`` tensor for the still-active subset on every step, so there is
        no object whose identity could key a cache, and a content-keyed cache
        would cost the comparison it saves.

        Falls back to the plain two-argument call when the helpers are absent,
        which happens whenever ``self.model`` is not a real ``ANI2xt`` -- several
        tests bypass ``__init__`` and substitute a toy quadratic model so they
        can exercise the *real* ``forward``/``energy`` without loading weights or
        importing torchani. The precompute is an optimization, not part of the
        model contract, so it degrades rather than breaking.
        """
        helper = getattr(self, "_element_indices", None)
        if helper is None:
            return self.model(species, coords)
        elem_index = helper(species, self._num_elements)
        self_energies = self._self_atomic_energies(species, self._energy_shifts, self._num_elements)
        return self.model(species, coords, elem_index=elem_index, self_energies=self_energies)


class ANI2xAdapter(BaseModelAdapter):
    """Adapter for ANI2x model from TorchANI.

    ANI2x uses periodic table indexing for species.
    Requires torchani to be installed.

    ``compile_model=True`` is ignored with a warning: torch.compile of
    torchani's AEV path corrupts energies.
    """

    # No `duplicate_energy_tol` here: :class:`BaseModelAdapter` carries the
    # attribute so that an adapter CAN deduplicate its conformers with its own
    # number, and this one deliberately does not set it, so ANI2x runs use the
    # shared ``DEFAULT_DUPLICATE_ENERGY_TOL``. This engine is the one where
    # that has a known cost: its total energy is itself a float32 quantity,
    # quantized at 3.91e-03 eV near |E| ~ 3.9e4 eV, and the 2026-10-16
    # measurement saw two optimizations of one minimum land five of those
    # steps apart (1.95e-02 eV, 0.45 kcal/mol; its arrangements agree to at
    # most 0.1023 A heavy-atom RMSD, and that molecule's only hydrogen-only
    # rotors cost several kcal/mol, so it is one basin), so such a pair
    # survives deduplication as two near-degenerate copies -- visible in the
    # output and correctable, unlike a merged rotamer, and preferred to a
    # window of 0.098 eV (3.8 kT at 298 K) that five times this floor would
    # ask for: of the 13 distinct pairs this engine's heavy-atom criterion
    # cannot separate, measured on 2026-10-19 over three repeats, 4 or 5 sit
    # below that window -- 3 or 4 of the 12 whose polar hydrogens moved to
    # another rotor well -- against the 2 (1 on that cut) this constant
    # merges. Both counts take two values because one pair, salbutamol 64/80,
    # sits at 0.296 A against the 0.300 A RMSD threshold and crosses it on the
    # optimizer's own noise. The step doubles with each doubling of |E|. See
    # ``benchmarks/results-notes/2026-10-16-batch-noise.md`` and
    # ``benchmarks/results-notes/2026-10-19-rotamer-splittings.md``.

    def __init__(self, device: torch.device, compile_model: bool = False) -> None:
        """Initialize ANI2x adapter.

        Args:
            device: Target device for computations.
            compile_model: Whether to apply torch.compile() for optimization.
        """
        import torchani

        model = torchani.models.ANI2x(periodic_table_index=True).to(device)
        super().__init__(model, device, coord_pad=0.0, species_pad=-1, compile_model=compile_model)

    def _compile(self, model: nn.Module) -> nn.Module:
        # torchani's ANI2x has no separable network module at the top level
        # (children: neighborlist, energy_shifter, species_converter,
        # potentials), and compiling the whole model corrupts energies by
        # thousands of eV. Refuse rather than risk it.
        logger.warning(
            "compile_model=True is not supported for ANI2x; running eager. "
            "torch.compile of torchani's AEV path produces wrong energies."
        )
        self._compiled = False
        return model

    def _model_inputs(self, coords, charges):
        # Match the wrapped module's active weight dtype (float32 by default,
        # float64 after to_double()); energy() bypasses this hook so an fp64
        # caller never gets silently downcast (issue #5).
        return coords.to(self._dtype), charges.to(self._dtype)

    def _energy_graph(self, coords, species, charges, atom_mask=None, mults=None):
        """torchani's energies in eV at the dtype it produces: its float32 self-energy
        buffer, so a total above |E| ~ 2e4 eV is quantized at 2-4e-3 eV (torchani 2.8.4).

        ``charges``, ``atom_mask`` and ``mults`` are unused: ANI2x has no charge
        and no spin input, and its padding index is -1."""
        return self.model((species, coords)).energies * HARTREE_TO_EV
