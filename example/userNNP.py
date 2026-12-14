"""Standalone Auto3D 4.0 custom neural network potential (``CustomModule``) example.

Defines a pure-PyTorch pairwise potential satisfying Auto3D 4.0's canonical
``forward(self, coords, species, charges) -> energies`` contract, exports it to
TorchScript, and verifies it with :func:`Auto3D.test_potential`,
:func:`Auto3D.load_potential`, and :func:`Auto3D.generate_conformers`.

Run directly::

    python example/userNNP.py
"""

import tempfile
from pathlib import Path

import torch
import torch.nn as nn

from Auto3D import PropertyKey, generate_conformers, load_potential, test_potential


class CustomPairPotential(nn.Module):
    """Pure-PyTorch potential satisfying Auto3D 4.0's ``CustomModule`` contract.

    Contract requirements:
      - Attributes ``coord_pad: float`` and ``species_pad: int`` (listed in
        ``__constants__`` so TorchScript preserves them).
      - ``forward(self, coords, species, charges) -> energies``:
          * ``coords``:  ``(B, N, 3)`` atomic positions in Angstrom.
          * ``species``: ``(B, N)`` atomic numbers (padded slots equal ``species_pad``).
          * ``charges``: ``(B,)`` net molecular formal charges.
          * returns:     ``(B,)`` total molecular energies in eV.
    """

    __constants__ = ["coord_pad", "species_pad"]

    def __init__(self) -> None:
        super().__init__()
        self.coord_pad: float = 0.0
        self.species_pad: int = 0

        # Covalent radii (Angstrom) indexed by atomic number Z (0..118).
        radii = torch.full((119,), 0.77, dtype=torch.float32)
        radii[0] = 0.0
        radii[1] = 0.31  # H
        radii[6] = 0.76  # C
        radii[7] = 0.71  # N
        radii[8] = 0.66  # O
        radii[9] = 0.57  # F
        radii[15] = 1.07  # P
        radii[16] = 1.05  # S
        radii[17] = 1.02  # Cl
        self.register_buffer("cov_radii", radii)

        # Reference atomic energies (eV) indexed by atomic number Z (0..118).
        ref = torch.zeros((119,), dtype=torch.float32)
        ref[1] = -13.6
        ref[6] = -1029.0
        ref[7] = -1484.0
        ref[8] = -2042.0
        ref[9] = -2713.0
        ref[15] = -9285.0
        ref[16] = -10832.0
        ref[17] = -12520.0
        self.register_buffer("atomic_ref_energies", ref)

    def forward(
        self,
        coords: torch.Tensor,
        species: torch.Tensor,
        charges: torch.Tensor,
    ) -> torch.Tensor:
        """Compute total molecular energies ``(B,)`` in eV."""
        dtype = coords.dtype
        device = coords.device
        n_atoms = species.shape[1]

        valid = species != self.species_pad
        clamped_z = species.clamp(min=0, max=118)

        atom_ref = self.atomic_ref_energies.to(dtype=dtype)[clamped_z]
        atom_energy = torch.where(valid, atom_ref, torch.zeros_like(atom_ref)).sum(dim=1)

        # Mask self-pairs and padded slots BEFORE sqrt so autograd never sees sqrt(0).
        eye = torch.eye(n_atoms, dtype=torch.bool, device=device).unsqueeze(0)
        pair_mask = valid.unsqueeze(2) & valid.unsqueeze(1) & (~eye)
        diff = coords.unsqueeze(2) - coords.unsqueeze(1)
        dist_sq = (diff * diff).sum(dim=-1)
        safe_dist_sq = torch.where(pair_mask, dist_sq + 1e-8, torch.ones_like(dist_sq))
        dist = torch.sqrt(safe_dist_sq)

        r_cov = self.cov_radii.to(dtype=dtype)[clamped_z]
        r_eq = r_cov.unsqueeze(2) + r_cov.unsqueeze(1)

        # Smooth short-range Morse well for 1,2 covalent bonds + soft nonbonded steric floor.
        alpha = 1.8
        d_e = 1.0
        exp_term = torch.exp(-alpha * (dist - r_eq))
        morse = d_e * ((1.0 - exp_term) ** 2 - 1.0)

        r_on = 1.15 * r_eq
        r_off = 1.35 * r_eq
        t = ((dist - r_on) / (r_off - r_on).clamp(min=1e-4)).clamp(min=0.0, max=1.0)
        switch = 0.5 * (1.0 + torch.cos(3.141592653589793 * t))

        r_steric = 1.35 * r_eq + 0.25
        overlap = (r_steric - dist).clamp(min=0.0)
        steric = 0.2 * (1.0 - switch) * (overlap * overlap)

        pair_energy = torch.where(pair_mask, switch * morse + steric, torch.zeros_like(dist))
        charge_term = 0.01 * (charges.to(dtype=dtype) ** 2)
        return atom_energy + 0.5 * pair_energy.sum(dim=(1, 2)) + charge_term


def export_custom_potential(output_path: Path) -> Path:
    """Compile :class:`CustomPairPotential` with TorchScript and save it to ``output_path``."""
    model = CustomPairPotential().eval()
    scripted = torch.jit.script(model)
    scripted.save(str(output_path))
    return output_path


def run_example() -> None:
    """Export the custom potential to a temporary directory and verify it end-to-end."""
    with tempfile.TemporaryDirectory() as tmpdir:
        model_path = export_custom_potential(Path(tmpdir) / "custom_pair_potential.pt")
        print(f"Saved TorchScript model: {model_path}")

        report = test_potential(str(model_path), device="cpu")
        print(
            f"Smoke test passed on {report['device']}: "
            f"methane E = {report['energy_hartree']:.6f} Ha, "
            f"max|F| = {report['max_force_ev_a']:.4f} eV/A"
        )

        potential = load_potential(str(model_path), device="cpu")
        print(
            f"Loaded Potential: name={potential.spec.name!r}, "
            f"coord_pad={potential.spec.capabilities.coord_pad}, "
            f"species_pad={potential.spec.capabilities.species_pad}"
        )

        result = generate_conformers(
            {"ethanol": "CCO", "propane": "CCC"},
            potential=potential,
            top_k=1,
            device="cpu",
        )
        print(result.summary())
        for mol in result:
            mol_id = mol.GetProp(PropertyKey.ID)
            e_ha = float(mol.GetProp(PropertyKey.E_HARTREE))
            print(f"  {mol_id:12s}  E = {e_ha:.6f} Ha")


if __name__ == "__main__":
    run_example()
