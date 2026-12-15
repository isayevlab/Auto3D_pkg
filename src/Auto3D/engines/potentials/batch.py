"""Padded and ragged PyTorch molecular batch representations."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import torch

from Auto3D.engines.potentials.spec import PotentialSpec

if TYPE_CHECKING:
    from rdkit import Chem


class _BatchPotential(Protocol):
    @property
    def spec(self) -> PotentialSpec: ...

    @property
    def dtype(self) -> torch.dtype: ...

    def encode_species(self, atomic_numbers: Sequence[int]) -> list[int]: ...


@dataclass(frozen=True, slots=True)
class RaggedBatch:
    """Flattened real-atom representation for potentials without padding support."""

    coords: torch.Tensor
    species: torch.Tensor
    charges: torch.Tensor
    mults: torch.Tensor | None
    mol_idx: torch.Tensor
    batch_size: int
    max_atoms: int
    atom_mask: torch.Tensor
    flat_indices: torch.Tensor | None = None

    def scatter_forces(self, forces_flat: torch.Tensor) -> torch.Tensor:
        """Scatter ``(M, 3)`` real-atom forces back into ``(B, N, 3)`` with zeroed padding."""
        out = forces_flat.new_zeros((self.batch_size * self.max_atoms, 3))
        if self.flat_indices is not None:
            idx = self.flat_indices.to(device=forces_flat.device, dtype=torch.long)
        else:
            idx = torch.nonzero(
                self.atom_mask.to(device=forces_flat.device, dtype=torch.bool).reshape(-1),
                as_tuple=False,
            ).squeeze(-1)
        out.index_copy_(0, idx, forces_flat.reshape(-1, 3))
        return out.reshape(self.batch_size, self.max_atoms, 3)


@dataclass(frozen=True, slots=True)
class MolecularBatch:
    """Padded batch of molecular geometries, species, charges, atom mask, and optional spin.

    ``coords`` has shape ``(B, N, 3)``, ``species`` and ``atom_mask`` have shape ``(B, N)``,
    and ``charges`` (and optional ``mults``) have shape ``(B,)``. ``mults`` is ``None`` when
    every molecule in the batch is a closed-shell singlet.
    """

    coords: torch.Tensor
    species: torch.Tensor
    charges: torch.Tensor
    atom_mask: torch.Tensor
    mults: torch.Tensor | None = None

    @property
    def batch_size(self) -> int:
        """Number of molecules ``B`` in this batch."""
        return int(self.coords.shape[0])

    @property
    def max_atoms(self) -> int:
        """Padded atom dimension ``N`` in this batch."""
        return int(self.coords.shape[1])

    @classmethod
    def from_mols(
        cls,
        mols: Sequence[Chem.Mol],
        potential: _BatchPotential,
        device: torch.device,
    ) -> MolecularBatch:
        """Construct a padded batch from RDKit molecules using ``potential``'s conventions.

        Builds all tensors host-side with ``requires_grad=False`` and performs a single
        H2D transfer per tensor. Collapses all-singlet multiplicities to ``None`` on host.
        """
        if not mols:
            raise ValueError("mols must not be empty.")

        from rdkit.Chem import rdmolops

        from Auto3D.domain.multiplicity import resolve_multiplicity

        caps = potential.spec.capabilities
        raw_dtype = getattr(potential, "dtype", torch.float32)
        float_dtype = raw_dtype if isinstance(raw_dtype, torch.dtype) else torch.float32
        batch_size = len(mols)
        max_atoms = max(mol.GetNumAtoms() for mol in mols)

        coords_cpu = torch.full(
            (batch_size, max_atoms, 3),
            float(caps.coord_pad),
            dtype=float_dtype,
        )
        species_cpu = torch.full(
            (batch_size, max_atoms),
            int(caps.species_pad),
            dtype=torch.long,
        )
        atom_mask_cpu = torch.zeros((batch_size, max_atoms), dtype=torch.bool)
        charges_list: list[float] = []
        mults_list: list[float] = []

        for i, mol in enumerate(mols):
            n = mol.GetNumAtoms()
            conf = mol.GetConformer()
            coords_cpu[i, :n] = torch.as_tensor(conf.GetPositions(), dtype=float_dtype)

            encoded = potential.encode_species([int(a.GetAtomicNum()) for a in mol.GetAtoms()])
            species_cpu[i, :n] = torch.tensor(encoded, dtype=torch.long)
            atom_mask_cpu[i, :n] = True

            charges_list.append(float(rdmolops.GetFormalCharge(mol)))
            mults_list.append(float(resolve_multiplicity(mol, warn_open_shell=False)))

        charges_cpu = torch.tensor(charges_list, dtype=float_dtype)
        mults_tensor: torch.Tensor | None = (
            None
            if all(m == 1.0 for m in mults_list)
            else torch.tensor(mults_list, dtype=float_dtype).to(device)
        )

        return cls(
            coords=coords_cpu.to(device),
            species=species_cpu.to(device),
            charges=charges_cpu.to(device),
            atom_mask=atom_mask_cpu.to(device),
            mults=mults_tensor,
        )

    @classmethod
    def unpadded(
        cls,
        coords: torch.Tensor,
        species: torch.Tensor,
        charges: torch.Tensor,
        *,
        mults: torch.Tensor | None = None,
    ) -> MolecularBatch:
        """Wrap dense unpadded tensors with an all-True ``atom_mask``."""
        if coords.ndim != 3 or coords.shape[2] != 3:
            raise ValueError(f"coords must have shape (B, N, 3), got {tuple(coords.shape)}.")
        if species.shape != coords.shape[:2]:
            raise ValueError(
                f"species shape {tuple(species.shape)} does not match coords {tuple(coords.shape[:2])}."
            )
        if charges.shape != (coords.shape[0],):
            raise ValueError(
                f"charges shape {tuple(charges.shape)} does not match batch size {coords.shape[0]}."
            )
        if mults is not None and mults.shape != charges.shape:
            raise ValueError(
                f"mults shape {tuple(mults.shape)} does not match charges {tuple(charges.shape)}."
            )
        atom_mask = torch.ones(species.shape, dtype=torch.bool, device=species.device)
        return cls(
            coords=coords,
            species=species,
            charges=charges,
            atom_mask=atom_mask,
            mults=mults,
        )

    def select(self, idx: torch.Tensor) -> MolecularBatch:
        """Return a sub-batch indexed along the molecule axis via sync-free ``index_select``."""
        if idx.ndim != 1:
            raise ValueError(f"idx must be 1-D, got shape {tuple(idx.shape)}.")
        if idx.dtype == torch.bool or idx.is_floating_point() or idx.is_complex():
            raise ValueError(
                f"MolecularBatch.select expects an integer index tensor, got dtype={idx.dtype}."
            )
        idx_long = idx.to(device=self.coords.device, dtype=torch.long)
        return MolecularBatch(
            coords=self.coords.index_select(0, idx_long),
            species=self.species.index_select(0, idx_long),
            charges=self.charges.index_select(0, idx_long),
            atom_mask=self.atom_mask.index_select(0, idx_long),
            mults=None if self.mults is None else self.mults.index_select(0, idx_long),
        )

    def with_coords(self, coords: torch.Tensor) -> MolecularBatch:
        """Return a batch sharing metadata with replacement coordinates ``coords``."""
        if coords.shape != self.coords.shape:
            raise ValueError(
                f"Replacement coords shape {tuple(coords.shape)} does not match "
                f"{tuple(self.coords.shape)}."
            )
        return MolecularBatch(
            coords=coords,
            species=self.species,
            charges=self.charges,
            atom_mask=self.atom_mask,
            mults=self.mults,
        )

    def to_ragged(self) -> RaggedBatch:
        """Flatten real atoms into a :class:`RaggedBatch` with a single ``torch.nonzero``."""
        b, n = self.batch_size, self.max_atoms
        mask_bool = self.atom_mask.to(device=self.coords.device, dtype=torch.bool)
        flat_idx = torch.nonzero(mask_bool.reshape(-1), as_tuple=False).squeeze(-1)
        coords_flat = self.coords.reshape(b * n, 3).index_select(0, flat_idx)
        species_flat = self.species.reshape(b * n).index_select(0, flat_idx)
        mol_idx = torch.div(flat_idx, n, rounding_mode="floor") if n > 0 else flat_idx
        return RaggedBatch(
            coords=coords_flat,
            species=species_flat,
            charges=self.charges,
            mults=self.mults,
            mol_idx=mol_idx,
            batch_size=b,
            max_atoms=n,
            atom_mask=mask_bool,
            flat_indices=flat_idx,
        )

    def scatter_forces(
        self,
        forces_flat: torch.Tensor,
        *,
        flat_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Scatter ``(M, 3)`` real-atom forces into ``(B, N, 3)`` with zeroed padding slots."""
        b, n = self.batch_size, self.max_atoms
        out = forces_flat.new_zeros((b * n, 3))
        if flat_indices is None:
            idx = torch.nonzero(
                self.atom_mask.to(device=forces_flat.device, dtype=torch.bool).reshape(-1),
                as_tuple=False,
            ).squeeze(-1)
        else:
            idx = flat_indices.to(device=forces_flat.device, dtype=torch.long)
        out.index_copy_(0, idx, forces_flat.reshape(-1, 3))
        return out.reshape(b, n, 3)
