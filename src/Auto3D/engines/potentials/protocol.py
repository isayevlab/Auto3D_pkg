"""Potential protocol, numerical output validation, autograd base, and compile verification."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, Final, Protocol, runtime_checkable

import torch
import torch.nn as nn

from Auto3D.engines.potentials.batch import MolecularBatch
from Auto3D.engines.potentials.spec import PotentialSpec
from Auto3D.foundation.exceptions import ConfigurationError, NumericalError
from Auto3D.foundation.logging import get_logger

logger = get_logger(__name__)

COMPILE_PROBE_TOLERANCE_EV: Final[float] = 1e-3
_PROBE_SEED: Final[int] = 42


@runtime_checkable
class Potential(Protocol):
    """Unified interface implemented by all neural network potential backends."""

    @property
    def spec(self) -> PotentialSpec: ...

    @property
    def device(self) -> torch.device: ...

    @property
    def dtype(self) -> torch.dtype: ...

    def encode_species(self, atomic_numbers: Sequence[int]) -> list[int]: ...

    def energy_and_forces(self, batch: MolecularBatch) -> tuple[torch.Tensor, torch.Tensor]: ...

    def energy(self, batch: MolecularBatch) -> torch.Tensor: ...

    def analytic_hessian(self, batch: MolecularBatch) -> torch.Tensor | None: ...

    def to_double(self) -> None: ...


def _raise_for_energy(energies: torch.Tensor) -> None:
    if bool(torch.isnan(energies).any()):
        nan_count = int(torch.isnan(energies).sum().item())
        raise NumericalError(
            f"NaN detected in {nan_count} energy value(s); check molecular geometries."
        )
    if bool(torch.isinf(energies).any()):
        inf_count = int(torch.isinf(energies).sum().item())
        raise NumericalError(
            f"Inf detected in {inf_count} energy value(s); check for atomic clashes or overflow."
        )


def _coords_finite(coords: torch.Tensor, atom_mask: torch.Tensor | None) -> torch.Tensor:
    finite = torch.isfinite(coords)
    if atom_mask is not None:
        mask = atom_mask.to(device=coords.device, dtype=torch.bool).unsqueeze(-1)
        finite = finite | ~mask
    return finite.all()


def _raise_for_coords(coords: torch.Tensor, atom_mask: torch.Tensor | None) -> None:
    if atom_mask is not None:
        real = coords[atom_mask.to(device=coords.device, dtype=torch.bool)]
    else:
        real = coords
    if bool(torch.isnan(real).any()):
        raise NumericalError("NaN detected in atomic coordinates.")
    if bool(torch.isinf(real).any()):
        raise NumericalError("Inf detected in atomic coordinates.")


def validate_energies(
    energies: torch.Tensor,
    *,
    coords: torch.Tensor | None = None,
    atom_mask: torch.Tensor | None = None,
) -> None:
    """Raise :class:`NumericalError` if ``energies`` (or real ``coords``) contain NaN or Inf."""
    ok = torch.isfinite(energies).all()
    if coords is not None:
        ok = ok & _coords_finite(coords, atom_mask)
    if bool(ok):
        return
    _raise_for_energy(energies)
    if coords is not None:
        _raise_for_coords(coords, atom_mask)


def validate_outputs(
    energies: torch.Tensor,
    forces: torch.Tensor,
    *,
    coords: torch.Tensor | None = None,
    atom_mask: torch.Tensor | None = None,
) -> None:
    """Raise :class:`NumericalError` if ``energies``, ``forces``, or real ``coords`` are non-finite."""
    ok = torch.isfinite(energies).all() & torch.isfinite(forces).all()
    if coords is not None:
        ok = ok & _coords_finite(coords, atom_mask)
    if bool(ok):
        return
    _raise_for_energy(energies)
    if bool(torch.isnan(forces).any()):
        nan_count = int(torch.isnan(forces).sum().item())
        raise NumericalError(
            f"NaN detected in {nan_count} force component(s); check molecular geometries."
        )
    if bool(torch.isinf(forces).any()):
        inf_count = int(torch.isinf(forces).sum().item())
        raise NumericalError(
            f"Inf detected in {inf_count} force component(s); check for atomic clashes or overflow."
        )
    if coords is not None:
        _raise_for_coords(coords, atom_mask)


def compile_callable(target: Callable[..., Any] | nn.Module, *, mode: str = "default") -> Any:
    """Compile a module or callable with dynamic shapes without mutating global Dynamo config."""
    return torch.compile(target, mode=mode, fullgraph=False, dynamic=True)


def _dynamo_frame_counts() -> dict[str, int]:
    frames: Mapping[str, int] = torch._dynamo.utils.counters.get("frames", {})
    return {str(k): int(v) for k, v in frames.items()}


class BaseAutogradPotential:
    """Composition-based base class for potentials whose forces come from ``torch.autograd``.

    Wraps an ``nn.Module`` without inheriting from ``nn.Module``, freezes parameters in
    eval mode, tracks active weight dtype, masks padded force slots prior to finiteness
    validation, and scopes Dynamo ``suppress_errors`` strictly to compiled calls.
    """

    def __init__(
        self,
        spec: PotentialSpec,
        model: nn.Module,
        device: torch.device,
        *,
        compile_model: bool = False,
    ) -> None:
        self._spec = spec
        self._device = device
        self._dtype: torch.dtype = torch.float32
        self._compiled: bool = False
        self._compile_frames_before: dict[str, int] = {}
        self._compile_suppressed_seen: int = 0

        for param in model.parameters():
            param.requires_grad_(False)
        model.eval()

        if compile_model:
            self._compiled = True
            model = self._compile(model)
            if self._compiled:
                self._compile_frames_before = _dynamo_frame_counts()

        self._model: nn.Module = model

    @property
    def spec(self) -> PotentialSpec:
        return self._spec

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def dtype(self) -> torch.dtype:
        return self._dtype

    @property
    def is_compiled(self) -> bool:
        """True if ``torch.compile`` is active on this potential."""
        return self._compiled

    def _compile(self, model: nn.Module) -> nn.Module:
        compiled: nn.Module = compile_callable(model)
        return compiled

    def rebaseline_compile_counters(self) -> None:
        """Reset Dynamo fallback delta baseline after construction-time compile verification."""
        if self._compiled:
            self._compile_frames_before = _dynamo_frame_counts()
            self._compile_suppressed_seen = 0

    def _warn_if_compile_fell_back(self) -> None:
        if not self._compiled:
            return
        after = _dynamo_frame_counts()
        total = after.get("total", 0) - self._compile_frames_before.get("total", 0)
        ok = after.get("ok", 0) - self._compile_frames_before.get("ok", 0)
        suppressed = total - ok
        if suppressed > self._compile_suppressed_seen:
            self._compile_suppressed_seen = suppressed
            logger.warning(
                "torch.compile suppressed %d of %d frame compilation(s) for %s and fell back to eager.",
                suppressed,
                total,
                self._spec.name,
            )

    def encode_species(self, atomic_numbers: Sequence[int]) -> list[int]:
        """Map atomic numbers to this backend's species convention (identity by default)."""
        return [int(z) for z in atomic_numbers]

    def _energy_graph(self, batch: MolecularBatch) -> torch.Tensor:
        raise NotImplementedError(f"{type(self).__name__} must implement _energy_graph.")

    def _eval_energy_graph(self, batch: MolecularBatch) -> torch.Tensor:
        if self._compiled:
            with torch._dynamo.config.patch(suppress_errors=True):
                return self._energy_graph(batch)
        return self._energy_graph(batch)

    def energy(self, batch: MolecularBatch) -> torch.Tensor:
        """Compute energies (eV), casting inputs to active weight dtype while preserving autograd."""
        eval_batch = batch
        if (
            batch.coords.dtype != self._dtype
            or batch.charges.dtype != self._dtype
            or (batch.mults is not None and batch.mults.dtype != self._dtype)
        ):
            eval_batch = MolecularBatch(
                coords=batch.coords.to(self._dtype),
                species=batch.species,
                charges=batch.charges.to(self._dtype),
                atom_mask=batch.atom_mask,
                mults=None if batch.mults is None else batch.mults.to(self._dtype),
            )
        energies = self._eval_energy_graph(eval_batch)
        validate_energies(energies, coords=eval_batch.coords, atom_mask=eval_batch.atom_mask)
        return energies

    def energy_and_forces(self, batch: MolecularBatch) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute energies (eV) and autograd forces (eV/A), zeroing padded force slots."""
        input_dtype = batch.coords.dtype
        with torch.enable_grad():
            coords_in = batch.coords.to(self._dtype)
            if not coords_in.requires_grad:
                coords_in = coords_in.detach().requires_grad_(True)
            charges_in = batch.charges.to(self._dtype)
            mults_in = None if batch.mults is None else batch.mults.to(self._dtype)
            eval_batch = MolecularBatch(
                coords=coords_in,
                species=batch.species,
                charges=charges_in,
                atom_mask=batch.atom_mask,
                mults=mults_in,
            )
            energies = self._eval_energy_graph(eval_batch)
            grad = torch.autograd.grad((energies.sum(),), (coords_in,), create_graph=False)[0]
        forces = -grad.detach()
        mask = batch.atom_mask.to(device=forces.device, dtype=torch.bool)
        forces = forces.masked_fill(~mask.unsqueeze(-1), 0.0)
        validate_outputs(energies, forces, coords=coords_in, atom_mask=mask)
        self._warn_if_compile_fell_back()
        return energies.detach(), forces.to(input_dtype)

    def analytic_hessian(self, batch: MolecularBatch) -> torch.Tensor | None:
        """No native analytic Hessian; differentiate :meth:`energy` via autograd instead."""
        return None

    def to_double(self) -> None:
        """Promote wrapped module weights to float64 in place."""
        if not self._spec.capabilities.supports_fp64:
            raise ConfigurationError(
                f"Potential {self._spec.name!r} does not support float64 (fp64) precision."
            )
        self._model.double()
        self._dtype = torch.float64


def verify_compiled_potential(
    compiled: Potential,
    eager: Potential,
    device: torch.device,
) -> None:
    """Verify compiled vs eager agreement on a probe batch within ``COMPILE_PROBE_TOLERANCE_EV``.

    Scoped so global ``torch._dynamo.config.suppress_errors`` is never permanently modified.
    """
    from rdkit import Chem
    from rdkit.Chem import rdDistGeom

    mols: list[Chem.Mol] = []
    for smiles in ("O", "CCO"):
        base = Chem.MolFromSmiles(smiles)
        assert base is not None
        mol = Chem.AddHs(base)
        rdDistGeom.EmbedMolecule(mol, randomSeed=_PROBE_SEED)
        mols.append(mol)

    batch = MolecularBatch.from_mols(mols, eager, device)
    if eager.dtype != batch.coords.dtype:
        batch = MolecularBatch(
            coords=batch.coords.to(eager.dtype),
            species=batch.species,
            charges=batch.charges.to(eager.dtype),
            atom_mask=batch.atom_mask,
            mults=batch.mults,
        )

    e_eager, f_eager = eager.energy_and_forces(batch.with_coords(batch.coords.clone()))
    with torch._dynamo.config.patch(suppress_errors=True):
        e_comp, f_comp = compiled.energy_and_forces(batch.with_coords(batch.coords.clone()))

    de = float((e_comp.detach() - e_eager.detach()).abs().max())
    df = float((f_comp.detach() - f_eager.detach()).abs().max())
    if de > COMPILE_PROBE_TOLERANCE_EV or df > 10.0 * COMPILE_PROBE_TOLERANCE_EV:
        raise NumericalError(
            f"Compiled potential {compiled.spec.name!r} disagrees with eager on probe batch "
            f"(max|dE|={de:.3e} eV, max|dF|={df:.3e} eV/A). Disable compile_model."
        )
    if isinstance(compiled, BaseAutogradPotential):
        compiled.rebaseline_compile_counters()
