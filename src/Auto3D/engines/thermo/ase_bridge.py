"""Optional ASE interoperability bridge (requires ``Auto3D[ase]``)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

import numpy as np
import torch
from numpy.typing import NDArray
from rdkit import Chem

from Auto3D.engines.potentials.batch import MolecularBatch
from Auto3D.engines.potentials.protocol import Potential
from Auto3D.engines.potentials.spec import DependencySpec
from Auto3D.engines.thermo.properties import masses_from_mol
from Auto3D.engines.thermo.relaxer import (
    DEFAULT_BFGS_ALPHA,
    DEFAULT_BFGS_MAXSTEP,
    RelaxResult,
    _validate_positive_float,
    _validate_relax_inputs,
)
from Auto3D.foundation.exceptions import NumericalError
from Auto3D.io.records import record_name

_ASE_DEPENDENCY: Final[DependencySpec] = DependencySpec(
    package="ase",
    install_hint="pip install 'Auto3D[ase]'",
)

if TYPE_CHECKING:
    import ase
    from ase.calculators.calculator import Calculator as _ASECalculatorBase
else:
    _ASECalculatorBase = object

__all__ = [
    "ASEBFGSRelaxer",
    "Auto3DCalculator",
    "mol_to_atoms",
]


def _require_ase() -> None:
    _ASE_DEPENDENCY.require()


def mol_to_atoms(
    mol: Chem.Mol,
    *,
    positions: NDArray[np.float64] | None = None,
) -> ase.Atoms:
    """Convert an RDKit ``Mol`` to an ``ase.Atoms`` carrying Auto3D's isotope masses."""
    _require_ase()
    import ase

    if positions is None:
        if mol.GetNumConformers() == 0:
            raise ValueError(f"Molecule {record_name(mol, fallback='molecule')} has no conformer.")
        coords = np.asarray(mol.GetConformer().GetPositions(), dtype=np.float64)
    else:
        coords = np.asarray(positions, dtype=np.float64)

    atomic_numbers = [int(atom.GetAtomicNum()) for atom in mol.GetAtoms()]
    masses, _ = masses_from_mol(mol)
    atoms = ase.Atoms(numbers=atomic_numbers, positions=coords)
    atoms.set_masses(masses)
    return atoms


class _Auto3DCalculatorImpl(_ASECalculatorBase):
    """Implementation base for :class:`Auto3DCalculator` (zero top-level ``ase`` import)."""

    implemented_properties = ["energy", "forces"]
    discard_results_on_any_change = True
    default_parameters: dict[str, Any] = {"charge": 0, "multiplicity": 1}

    def __init__(
        self,
        potential: Potential,
        *,
        charge: int = 0,
        multiplicity: int = 1,
    ) -> None:
        _require_ase()
        if not isinstance(potential, Potential):
            raise TypeError(
                f"Auto3DCalculator requires a Potential instance, got {type(potential).__name__}."
            )
        super().__init__()
        self._potential: Potential = potential
        self.set_charge(charge)
        self.set_multiplicity(multiplicity)

    @property
    def potential(self) -> Potential:
        """Wrapped Auto3D neural network potential."""
        return self._potential

    @property
    def charge(self) -> int:
        """Molecular formal charge tracked in ASE calculator parameters."""
        return int(self.parameters["charge"])

    @charge.setter
    def charge(self, value: int) -> None:
        self.set_charge(value)

    def set_charge(self, charge: int) -> None:
        """Update molecular charge, invalidating cached results on change."""
        if isinstance(charge, bool) or not isinstance(charge, int):
            raise ValueError(f"charge must be an integer, got {charge!r}.")
        self.set(charge=int(charge))

    @property
    def multiplicity(self) -> int:
        """Spin multiplicity (2S + 1) tracked in ASE calculator parameters."""
        return int(self.parameters["multiplicity"])

    @multiplicity.setter
    def multiplicity(self, value: int) -> None:
        self.set_multiplicity(value)

    def set_multiplicity(self, multiplicity: int) -> None:
        """Update spin multiplicity, invalidating cached results on change."""
        if isinstance(multiplicity, bool) or not isinstance(multiplicity, int) or multiplicity < 1:
            raise ValueError(f"multiplicity must be an integer >= 1, got {multiplicity!r}.")
        self.set(multiplicity=int(multiplicity))

    def calculate(
        self,
        atoms: ase.Atoms | None = None,
        properties: list[str] | None = None,
        system_changes: list[str] | None = None,
    ) -> None:
        """Evaluate energy (eV) and forces (eV/A) and store detached NumPy arrays."""
        from ase.calculators.calculator import all_changes

        req_props = ["energy"] if properties is None else properties
        changes = all_changes if system_changes is None else system_changes
        super().calculate(atoms, req_props, changes)
        assert self.atoms is not None

        device = self._potential.device
        dtype = self._potential.dtype
        atomic_numbers = [int(z) for z in self.atoms.get_atomic_numbers().tolist()]
        coords_t = torch.as_tensor(
            np.asarray(self.atoms.get_positions(), dtype=np.float64),
            dtype=dtype,
            device=device,
        ).unsqueeze(0)
        species_t = torch.tensor(
            [self._potential.encode_species(atomic_numbers)],
            dtype=torch.long,
            device=device,
        )
        charge_val = int(self.parameters["charge"])
        mult_val = int(self.parameters["multiplicity"])
        charges_t = torch.tensor([float(charge_val)], dtype=dtype, device=device)
        mults_t: torch.Tensor | None = (
            None if mult_val == 1 else torch.tensor([float(mult_val)], dtype=dtype, device=device)
        )
        batch = MolecularBatch.unpadded(coords_t, species_t, charges_t, mults=mults_t)

        n_atoms = len(self.atoms)
        if n_atoms == 1 or "forces" not in req_props:
            with torch.no_grad():
                energies = self._potential.energy(batch)
            energy_val = float(energies.reshape(-1)[0].item())
            if not math.isfinite(energy_val):
                raise NumericalError(f"Non-finite energy returned by potential: {energy_val!r}.")
            self.results["energy"] = energy_val
            if n_atoms == 1:
                self.results["forces"] = np.zeros((1, 3), dtype=np.float64)
            return

        with torch.enable_grad():
            energies, forces = self._potential.energy_and_forces(batch)

        energy_val = float(energies.reshape(-1)[0].item())
        forces_arr = np.array(
            forces.squeeze(0).detach().cpu().numpy(),
            dtype=np.float64,
            copy=True,
        )
        if not math.isfinite(energy_val) or not np.all(np.isfinite(forces_arr)):
            raise NumericalError("Non-finite energy or forces returned by potential.")
        self.results["energy"] = energy_val
        self.results["forces"] = forces_arr


if TYPE_CHECKING:

    class Auto3DCalculator(_Auto3DCalculatorImpl):
        """ASE ``Calculator`` wrapping any Auto3D :class:`~Auto3D.plugins.Potential`.

        Stores ``charge`` and ``multiplicity`` inside ASE's ``self.parameters`` with
        ``discard_results_on_any_change = True`` so cached energies and forces always
        invalidate when charge or spin state changes.
        """

    def _get_auto3d_calculator_class() -> type[Auto3DCalculator]: ...
else:
    _AUTO3D_CALCULATOR_CLS: type[Any] | None = None

    def _get_auto3d_calculator_class() -> type[Any]:
        global _AUTO3D_CALCULATOR_CLS
        if _AUTO3D_CALCULATOR_CLS is not None:
            return _AUTO3D_CALCULATOR_CLS
        try:
            from ase.calculators.calculator import Calculator

            base_cls: type[Any] = Calculator
        except ModuleNotFoundError as exc:
            if (exc.name or "").split(".")[0] != "ase":
                raise
            base_cls = object

        class Auto3DCalculator(_Auto3DCalculatorImpl, base_cls):
            """ASE ``Calculator`` wrapping any Auto3D :class:`~Auto3D.plugins.Potential`.

            Stores ``charge`` and ``multiplicity`` inside ASE's ``self.parameters`` with
            ``discard_results_on_any_change = True`` so cached energies and forces always
            invalidate when charge or spin state changes.
            """

        Auto3DCalculator.__module__ = __name__
        Auto3DCalculator.__qualname__ = "Auto3DCalculator"
        _AUTO3D_CALCULATOR_CLS = Auto3DCalculator
        return Auto3DCalculator

    def __getattr__(name: str) -> Any:
        if name == "Auto3DCalculator":
            return _get_auto3d_calculator_class()
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(__all__) | {n for n in globals() if not n.startswith("_")})


@dataclass(frozen=True, slots=True)
class ASEBFGSRelaxer:
    """Single-molecule relaxer delegating to ``ase.optimize.BFGS``."""

    alpha: float = DEFAULT_BFGS_ALPHA
    maxstep: float = DEFAULT_BFGS_MAXSTEP

    def __post_init__(self) -> None:
        _validate_positive_float(self.alpha, "alpha")
        _validate_positive_float(self.maxstep, "maxstep")

    def relax(
        self,
        coords: NDArray[np.float64],
        atomic_numbers: Sequence[int],
        charge: int,
        multiplicity: int,
        potential: Potential,
        *,
        force_tol: float,
        max_steps: int,
    ) -> RelaxResult:
        """Relax ``coords`` via ``ase.optimize.BFGS`` until ``fmax <= force_tol``."""
        _require_ase()
        import ase
        from ase.optimize import BFGS

        pos, tol, limit = _validate_relax_inputs(
            coords, atomic_numbers, multiplicity, force_tol, max_steps
        )
        n_atoms = int(pos.shape[0])
        atoms = ase.Atoms(numbers=[int(z) for z in atomic_numbers], positions=pos)
        atoms.calc = _get_auto3d_calculator_class()(
            potential, charge=charge, multiplicity=multiplicity
        )

        if n_atoms == 1:
            energy_ev = float(atoms.get_potential_energy())
            if not math.isfinite(energy_ev):
                raise NumericalError(f"Non-finite single-atom energy: {energy_ev!r}.")
            return RelaxResult(
                coords=pos,
                energy_ev=energy_ev,
                fmax=0.0,
                steps=0,
                converged=True,
            )

        initial_forces = np.asarray(atoms.get_forces(), dtype=np.float64)
        initial_energy = float(atoms.get_potential_energy())
        if not math.isfinite(initial_energy) or not np.all(np.isfinite(initial_forces)):
            raise NumericalError("Non-finite energy or forces during ASE BFGS relaxation.")
        initial_fmax = float(np.max(np.linalg.norm(initial_forces, axis=1)))
        if initial_fmax <= tol or limit == 0:
            return RelaxResult(
                coords=np.array(atoms.get_positions(), dtype=np.float64, copy=True),
                energy_ev=initial_energy,
                fmax=initial_fmax,
                steps=0,
                converged=True,
            )

        optimizer = BFGS(atoms, alpha=self.alpha, maxstep=self.maxstep, logfile=None)
        converged = bool(optimizer.run(fmax=tol, steps=limit))
        final_forces = np.asarray(atoms.get_forces(), dtype=np.float64)
        final_energy = float(atoms.get_potential_energy())
        final_pos = np.array(atoms.get_positions(), dtype=np.float64, copy=True)
        if (
            not math.isfinite(final_energy)
            or not np.all(np.isfinite(final_forces))
            or not np.all(np.isfinite(final_pos))
        ):
            raise NumericalError(
                "Non-finite energy, forces, or coordinates during ASE BFGS relaxation."
            )
        final_fmax = float(np.max(np.linalg.norm(final_forces, axis=1)))
        return RelaxResult(
            coords=final_pos,
            energy_ev=final_energy,
            fmax=final_fmax,
            steps=int(optimizer.nsteps),
            converged=converged,
        )
