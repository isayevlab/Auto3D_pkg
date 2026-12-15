"""Shared test doubles, custom PyTorch modules, and RDKit molecule/file builders."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from numpy.typing import NDArray
from rdkit import Chem
from rdkit.Chem import rdDistGeom
from rdkit.Geometry import Point3D

from Auto3D.engines.potentials.batch import MolecularBatch
from Auto3D.engines.potentials.spec import (
    CacheStatus,
    Capabilities,
    DependencySpec,
    PotentialDisplay,
    PotentialSpec,
)

# ---------------------------------------------------------------------------
# Custom PyTorch modules (top-level so torch.save and torch.jit.script work)
# ---------------------------------------------------------------------------


class LinearCustomModule(nn.Module):
    """Valid Auto3D 4.0 CustomModule implementing ``(coords, species, charges) -> energies``.

    Computes ``E = scale * sum_real(||r_i||^2) + charge_weight * charges`` in eV,
    giving exact quadratic forces ``F_i = -2 * scale * r_i`` and Hessian ``2 * scale * I``.
    """

    __constants__ = ["coord_pad", "species_pad"]

    def __init__(
        self,
        scale: float = 0.5,
        charge_weight: float = 0.25,
        coord_pad: float = 0.0,
        species_pad: int = -1,
    ) -> None:
        super().__init__()
        self.coord_pad = float(coord_pad)
        self.species_pad = int(species_pad)
        self.scale = nn.Parameter(torch.tensor(float(scale), dtype=torch.float32))
        self.charge_weight = nn.Parameter(torch.tensor(float(charge_weight), dtype=torch.float32))

    def forward(
        self,
        coords: torch.Tensor,
        species: torch.Tensor,
        charges: torch.Tensor,
    ) -> torch.Tensor:
        mask = (species != self.species_pad).to(coords.dtype).unsqueeze(-1)
        real_coords = coords * mask
        return self.scale * real_coords.pow(2).sum(dim=(1, 2)) + self.charge_weight * charges


class PaddedPoisonCustomModule(nn.Module):
    """Auto3D 4.0 CustomModule whose padded (0,0,0) slots yield finite E but NaN raw grad.

    Tests that :class:`BaseAutogradPotential` masks padded forces to zero BEFORE
    running finiteness validation.
    """

    __constants__ = ["coord_pad", "species_pad"]

    def __init__(self, coord_pad: float = 0.0, species_pad: int = -1) -> None:
        super().__init__()
        self.coord_pad = float(coord_pad)
        self.species_pad = int(species_pad)
        self.scale = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))

    def forward(
        self,
        coords: torch.Tensor,
        species: torch.Tensor,
        charges: torch.Tensor,
    ) -> torch.Tensor:
        real_mask = (species != self.species_pad).unsqueeze(-1)
        # Keep real atoms at 1.0 on the masked branch so their backward stays finite, while
        # padded (0,0,0) slots pass 0.0 into sqrt -> finite energy (0.0) and NaN raw gradient.
        safe_for_sqrt = torch.where(real_mask, torch.ones_like(coords), coords.pow(2))
        per_coord = torch.where(real_mask, coords.pow(2), torch.sqrt(safe_for_sqrt))
        return self.scale * per_coord.sum(dim=(1, 2)) + 0.0 * charges


class LegacyTransposedModule(nn.Module):
    """Legacy Auto3D 3.x ``(species, coords, charges)`` module that 4.0 must reject."""

    __constants__ = ["coord_pad", "species_pad"]

    def __init__(self) -> None:
        super().__init__()
        self.coord_pad = 0.0
        self.species_pad = -1

    def forward(
        self,
        species: torch.Tensor,
        coords: torch.Tensor,
        charges: torch.Tensor,
    ) -> torch.Tensor:
        return coords.sum(dim=(1, 2)) + 0.0 * species.to(coords.dtype).sum(dim=1) + 0.0 * charges


class MissingPadAttrsModule(nn.Module):
    """Module missing ``coord_pad`` and ``species_pad`` attributes."""

    def forward(
        self,
        coords: torch.Tensor,
        species: torch.Tensor,
        charges: torch.Tensor,
    ) -> torch.Tensor:
        return coords.sum(dim=(1, 2)) + 0.0 * charges


class WrongArityModule(nn.Module):
    """Module whose ``forward`` cannot accept three positional arguments."""

    coord_pad: float = 0.0
    species_pad: int = -1

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        return coords.sum(dim=(1, 2))


# ---------------------------------------------------------------------------
# DummyPotential implementing the Potential protocol
# ---------------------------------------------------------------------------


def make_dummy_spec(
    name: str = "dummy",
    *,
    elements: frozenset[int] | None = None,
    supports_charge: bool = True,
    supports_spin: bool = True,
    reject_open_shell: bool = False,
    supports_fp64: bool = True,
    has_analytic_hessian: bool = False,
    coord_pad: float = 0.0,
    species_pad: int = -1,
    aliases: tuple[str, ...] = (),
    dependency: DependencySpec | None = None,
    preflight: Callable[[str, bool], None] | None = None,
    cache_checker: Callable[[str], CacheStatus] | None = None,
) -> PotentialSpec:
    """Construct a :class:`PotentialSpec` for :class:`DummyPotential`."""

    def _loader(
        name: str,
        device: torch.device,
        *,
        compile_model: bool = False,
    ) -> DummyPotential:
        del compile_model
        return DummyPotential(device=device, name=name)

    return PotentialSpec(
        name=name,
        loader=_loader,
        capabilities=Capabilities(
            elements=elements,
            supports_charge=supports_charge,
            supports_spin=supports_spin,
            reject_open_shell=reject_open_shell,
            supports_fp64=supports_fp64,
            has_analytic_hessian=has_analytic_hessian,
            coord_pad=coord_pad,
            species_pad=species_pad,
        ),
        display=PotentialDisplay(
            title=name,
            description="Deterministic harmonic test double potential.",
            networks_per_step="1",
        ),
        aliases=aliases,
        dependency=dependency,
        preflight=preflight,
        cache_checker=cache_checker,
    )


class DummyPotential:
    """Fast, deterministic test potential satisfying :class:`Potential`.

    By default evaluates a harmonic spring potential around ``target_coords``
    (or the origin if ``target_coords is None``) with exact analytic energy,
    forces, and optional analytic Hessian:

        E(r, q, m) = base_energy + 0.5 * k * sum_real ||r_i - r0_i||^2
                     + charge_coeff * q + mult_coeff * (m - 1)

    Optional hooks allow injecting OOM, NumericalError, or custom energy/force
    responses for unit-testing evaluators, optimizers, and thermo runners.
    """

    def __init__(
        self,
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
        name: str = "dummy",
        spring_k: float = 2.0,
        base_energy_ev: float = -10.0,
        charge_coeff: float = 1.5,
        mult_coeff: float = 0.75,
        target_coords: torch.Tensor | NDArray[np.float64] | None = None,
        provide_analytic_hessian: bool = False,
        energy_and_forces_hook: (
            Callable[[MolecularBatch], tuple[torch.Tensor, torch.Tensor]] | None
        ) = None,
        energy_hook: Callable[[MolecularBatch], torch.Tensor] | None = None,
        spec: PotentialSpec | None = None,
    ) -> None:
        self._device = torch.device(device)
        self._dtype = dtype
        self._spring_k = float(spring_k)
        self._base_energy_ev = float(base_energy_ev)
        self._charge_coeff = float(charge_coeff)
        self._mult_coeff = float(mult_coeff)
        self._target_coords: torch.Tensor | None = (
            None
            if target_coords is None
            else torch.as_tensor(target_coords, dtype=torch.float64, device=self._device)
        )
        self._provide_analytic_hessian = provide_analytic_hessian
        self._ef_hook = energy_and_forces_hook
        self._e_hook = energy_hook
        self._spec = (
            spec
            if spec is not None
            else make_dummy_spec(name=name, has_analytic_hessian=provide_analytic_hessian)
        )
        self.energy_calls: int = 0
        self.energy_and_forces_calls: int = 0
        self.hessian_calls: int = 0

    @property
    def spec(self) -> PotentialSpec:
        return self._spec

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def dtype(self) -> torch.dtype:
        return self._dtype

    def encode_species(self, atomic_numbers: Sequence[int]) -> list[int]:
        return [int(z) for z in atomic_numbers]

    def _displacement(self, batch: MolecularBatch) -> torch.Tensor:
        if self._target_coords is None:
            return batch.coords
        target = self._target_coords.to(device=batch.coords.device, dtype=batch.coords.dtype)
        if target.ndim == 2:
            target = target.unsqueeze(0)
        return batch.coords - target

    def _harmonic_energy(self, batch: MolecularBatch) -> torch.Tensor:
        mask = batch.atom_mask.to(device=batch.coords.device, dtype=batch.coords.dtype).unsqueeze(
            -1
        )
        disp = self._displacement(batch) * mask
        e = self._base_energy_ev + 0.5 * self._spring_k * disp.pow(2).sum(dim=(1, 2))
        e = e + self._charge_coeff * batch.charges.to(dtype=batch.coords.dtype)
        if batch.mults is not None:
            e = e + self._mult_coeff * (batch.mults.to(dtype=batch.coords.dtype) - 1.0)
        return e

    def energy(self, batch: MolecularBatch) -> torch.Tensor:
        self.energy_calls += 1
        if self._e_hook is not None:
            return self._e_hook(batch)
        return self._harmonic_energy(batch).to(dtype=torch.float64)

    def energy_and_forces(self, batch: MolecularBatch) -> tuple[torch.Tensor, torch.Tensor]:
        self.energy_and_forces_calls += 1
        if self._ef_hook is not None:
            return self._ef_hook(batch)
        mask = batch.atom_mask.to(device=batch.coords.device, dtype=batch.coords.dtype).unsqueeze(
            -1
        )
        disp = self._displacement(batch) * mask
        energies = self._harmonic_energy(batch).detach().to(dtype=torch.float64)
        forces = (-self._spring_k * disp).detach().to(dtype=batch.coords.dtype)
        return energies, forces

    def analytic_hessian(self, batch: MolecularBatch) -> torch.Tensor | None:
        self.hessian_calls += 1
        if not self._provide_analytic_hessian:
            return None
        n_atoms = int(batch.atom_mask[0].sum().item())
        ndof = 3 * n_atoms
        return self._spring_k * torch.eye(ndof, dtype=torch.float64, device=batch.coords.device)

    def to_double(self) -> None:
        self._dtype = torch.float64


# ---------------------------------------------------------------------------
# RDKit molecule and file builders
# ---------------------------------------------------------------------------


def make_mol(
    smiles: str,
    name: str = "mol",
    *,
    add_hs: bool = False,
    props: Mapping[str, str] | None = None,
) -> Chem.Mol:
    """Build a 2D RDKit ``Mol`` from SMILES with optional ``_Name`` and SD properties."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid test SMILES: {smiles!r}")
    if add_hs:
        mol = Chem.AddHs(mol)
    if name:
        mol.SetProp("_Name", name)
    if props:
        for key, value in props.items():
            mol.SetProp(key, str(value))
    return mol


def make_3d_mol(
    smiles: str,
    name: str = "mol",
    *,
    add_hs: bool = True,
    seed: int = 42,
    props: Mapping[str, str] | None = None,
) -> Chem.Mol:
    """Build a deterministic 3D RDKit ``Mol`` from SMILES via ETKDGv3."""
    mol = make_mol(smiles, name=name, add_hs=add_hs, props=props)
    params: Any = rdDistGeom.ETKDGv3()
    params.randomSeed = seed
    cid = rdDistGeom.EmbedMolecule(mol, params)
    if cid < 0:
        params.useRandomCoords = True
        cid = rdDistGeom.EmbedMolecule(mol, params)
    if cid < 0:
        raise RuntimeError(f"Failed to embed test SMILES {smiles!r}")
    return mol


def make_mol_with_coords(
    smiles: str,
    coords: Sequence[Sequence[float]] | NDArray[np.float64],
    name: str = "mol",
    *,
    add_hs: bool = True,
    props: Mapping[str, str] | None = None,
) -> Chem.Mol:
    """Build an RDKit ``Mol`` with exact user-specified 3D coordinates."""
    mol = make_mol(smiles, name=name, add_hs=add_hs, props=props)
    arr = np.asarray(coords, dtype=np.float64)
    if arr.shape != (mol.GetNumAtoms(), 3):
        raise ValueError(
            f"coords shape {arr.shape} does not match atom count {mol.GetNumAtoms()} for {smiles!r}"
        )
    conf = Chem.Conformer(mol.GetNumAtoms())
    conf.Set3D(True)
    for idx, xyz in enumerate(arr):
        conf.SetAtomPosition(idx, Point3D(float(xyz[0]), float(xyz[1]), float(xyz[2])))
    mol.AddConformer(conf, assignId=True)
    return mol


def write_sdf(path: Path, mols: Sequence[Chem.Mol]) -> Path:
    """Write RDKit molecules to ``path``."""
    with Chem.SDWriter(str(path)) as writer:
        for mol in mols:
            writer.write(mol)
    return path


def read_sdf(path: Path, *, remove_hs: bool = False) -> list[Chem.Mol]:
    """Read all non-None RDKit molecules from ``path``."""
    with Chem.SDMolSupplier(str(path), removeHs=remove_hs) as supplier:
        mols = [mol for mol in supplier if mol is not None]
    return mols


def write_smi(path: Path, rows: Sequence[tuple[str, str] | str]) -> Path:
    """Write SMILES lines or ``(smiles, name)`` pairs to ``path``."""
    lines: list[str] = []
    for row in rows:
        if isinstance(row, str):
            lines.append(row if row.endswith("\n") else f"{row}\n")
        else:
            lines.append(f"{row[0]} {row[1]}\n")
    path.write_text("".join(lines), encoding="utf-8")
    return path
