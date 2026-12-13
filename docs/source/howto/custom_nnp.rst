Custom Neural Network Potentials
=================================

Auto3D 4.0 supports custom neural network potentials in two ways:

1. **Direct PyTorch file (``.pt``)**: pass any TorchScript archive or eager
   ``nn.Module`` implementing :class:`~Auto3D.engines.potentials.backends.custom.CustomModule`
   directly to ``--engine`` or ``engine=``.
2. **Typed plugin registration**: register a :class:`~Auto3D.engines.potentials.spec.BackendSpec`
   or :class:`~Auto3D.engines.potentials.spec.BackendFamily` via
   :func:`~Auto3D.api.models.register_potential`,
   :func:`~Auto3D.api.models.register_family`, or the ``auto3d.potentials``
   ``importlib.metadata`` entry-point group.

CLI Quick Reference
-------------------

.. code:: console

   # Smoke-test a custom model file on methane
   auto3d models test ./models/my_custom_nnp.pt --device cpu

   # Run conformer generation with a custom model file
   auto3d run molecules.smi --k 1 --engine /path/to/my_custom_nnp.pt

   # Use in a 4.0 YAML configuration file
   cat > custom_model.yaml << EOF
   engine: /path/to/my_custom_nnp.pt
   selection:
     k: 1
   optimization:
     max_steps: 2000
     force_tol: 0.01
   compute:
     device: auto
   EOF
   auto3d run molecules.smi -c custom_model.yaml

Python API
----------

.. code:: python

   from Auto3D import generate_conformers

   result = generate_conformers(
       "molecules.smi",
       k=1,
       engine="/path/to/my_custom_nnp.pt",
       device="auto",
   )
   print(result.output_path, result.n_conformers)

The ``CustomModule`` Contract (4.0)
-----------------------------------

In Auto3D 4.0, user-supplied PyTorch models implement
:class:`~Auto3D.engines.potentials.backends.custom.CustomModule`, which aligns
its parameter order with :class:`~Auto3D.engines.potentials.protocol.Potential`:

1. Subclass ``torch.nn.Module``.
2. Define **instance attributes** ``self.coord_pad`` (float) and
   ``self.species_pad`` (int) in ``__init__`` (or list them in
   ``__constants__`` for TorchScript). Choose ``self.species_pad = -1`` so it
   never collides with atomic numbers or 0-based indices.
3. Implement ``forward(self, coords, species, charges) -> torch.Tensor``
   returning molecular energies of shape ``(batch_size,)`` in **eV**.

.. important::

   **Breaking change from Auto3D 3.x**: ``coords`` now comes **first** —
   ``forward(self, coords, species, charges)``. Auto3D derives forces by
   differentiating the returned energy tensor with respect to ``coords`` via
   ``torch.autograd.grad``. Models still using the 3.x ``(species, coords,
   charges)`` signature are detected and rejected at load time with
   :class:`~Auto3D.foundation.exceptions.ModelLoadError`.

Tensor Shapes and Types
~~~~~~~~~~~~~~~~~~~~~~~

- ``coords``: shape ``(batch_size, max_atoms, 3)``, float tensor in Angstroms; padded slots contain ``self.coord_pad``.
- ``species``: shape ``(batch_size, max_atoms)``, integer atomic numbers (H=1, C=6, N=7, O=8, ...); padded slots contain ``self.species_pad``.
- ``charges``: shape ``(batch_size,)``, floating-point total molecular charge (``0.0`` for neutral).
- Return value: shape ``(batch_size,)``, energies in **eV**, connected to ``coords`` on the autograd graph.

Minimal Example (Lennard-Jones Test Model)
------------------------------------------

.. code:: python

   import torch
   import torch.nn as nn


   class SimpleLJModel(nn.Module):
       """Minimal Auto3D 4.0 CustomModule example (coords first)."""

       def __init__(self) -> None:
           super().__init__()
           self.coord_pad = 0.0
           self.species_pad = -1

       def forward(
           self,
           coords: torch.Tensor,
           species: torch.Tensor,
           charges: torch.Tensor,
       ) -> torch.Tensor:
           batch_size = coords.shape[0]
           energies = []
           for b in range(batch_size):
               mask = species[b] != self.species_pad
               xyz = coords[b][mask]
               n_atoms = xyz.shape[0]
               energy = xyz.new_zeros(())
               for i in range(n_atoms):
                   for j in range(i + 1, n_atoms):
                       r = torch.linalg.vector_norm(xyz[i] - xyz[j]).clamp(min=0.5)
                       sig_r = 3.0 / r
                       energy = energy + 0.04 * (sig_r**12 - sig_r**6)
               energies.append(energy)
           return torch.stack(energies)


   model = SimpleLJModel()
   torch.jit.save(torch.jit.script(model), "lj_model.pt")
   # Or save an eager module (trusted checkpoints only; emits a UserWarning on load):
   # torch.save(model, "lj_model.pt")

Validating Your Custom Model
----------------------------

Use Auto3D's own loader and CLI smoke test rather than re-implementing checks:

.. code:: console

   auto3d models test ./lj_model.pt --device cpu

Or from Python using :func:`~Auto3D.api.models.load_model` and
:class:`~Auto3D.engines.potentials.batch.MolecularBatch`:

.. code:: python

   import torch
   from Auto3D import ModelLoadError, load_model
   from Auto3D.engines.potentials.batch import MolecularBatch

   try:
       potential = load_model("./lj_model.pt", device="cpu", use_cache=False)
   except ModelLoadError as exc:
       raise SystemExit(f"Invalid custom model: {exc}") from exc

   coords = torch.tensor(
       [[[0.0, 0.0, 0.0], [1.09, 0.0, 0.0], [-0.36, 1.03, 0.0],
         [-0.36, -0.51, 0.89], [-0.36, -0.51, -0.89]]],
       dtype=torch.float32,
   )
   species = torch.tensor([[6, 1, 1, 1, 1]], dtype=torch.long)
   charges = torch.tensor([0.0], dtype=torch.float32)

   batch = MolecularBatch.unpadded(coords, species, charges)
   energies, forces = potential.energy_and_forces(batch)
   assert energies.shape == (1,) and torch.isfinite(energies).all()
   assert forces.shape == coords.shape and torch.isfinite(forces).all()
   print(f"Energy: {energies.item():.6f} eV, max force: {forces.abs().max().item():.6f} eV/A")

Registering a Potential Plugin
------------------------------

For reusable external backends (e.g., MACE, SchNetPack, NequIP, or an internal
force field) with custom capabilities (element sets, analytic Hessians,
dependency checks), implement :class:`~Auto3D.engines.potentials.protocol.Potential`
(or subclass ``BaseAutogradPotential``) and register a
:class:`~Auto3D.engines.potentials.spec.BackendSpec`:

.. code:: python

   import torch
   from Auto3D import (
       BackendDisplay,
       BackendSpec,
       Capabilities,
       generate_conformers,
       register_potential,
   )
   from Auto3D.engines.potentials.batch import MolecularBatch
   from Auto3D.engines.potentials.protocol import BaseAutogradPotential


   class MyPluginPotential(BaseAutogradPotential):
       def _energy_graph(self, batch: MolecularBatch) -> torch.Tensor:
           return self._model(batch.coords, batch.species, batch.charges)


   def _load_my_plugin(name: str, device: torch.device, *, compile_model: bool = False):
       module = build_my_module().to(device)
       return MyPluginPotential(MY_SPEC, module, device, compile_model=compile_model)


   MY_SPEC = BackendSpec(
       name="my-plugin",
       loader=_load_my_plugin,
       capabilities=Capabilities(
           elements=frozenset({1, 6, 7, 8}),
           supports_charge=False,
           supports_spin=False,
           coord_pad=0.0,
           species_pad=-1,
       ),
       display=BackendDisplay(
           title="My Plugin NNP",
           description="Custom NNP plugin for CHNO molecules.",
           networks_per_step="1",
       ),
   )

   register_potential(MY_SPEC)
   res = generate_conformers(["CCO"], k=1, engine="my-plugin", device="cpu")

To expose the plugin automatically across all CLI commands (``auto3d models list``,
``auto3d run --engine my-plugin``), publish an entry point in your plugin's
``pyproject.toml``:

.. code:: toml

   [project.entry-points."auto3d.potentials"]
   my_plugin = "my_package.plugin:MY_SPEC"

Common Pitfalls
---------------

- **Detaching from the autograd graph**: never wrap an intermediate energy
  accumulator in ``torch.tensor(...)`` or call ``.item()`` / ``.numpy()``
  before returning; initialize accumulators with ``coords.new_zeros(())``.
- **Shape mismatches**: return shape ``(batch_size,)``, not ``(batch_size, 1)``
  or scalar ``()``.
- **Class attributes under TorchScript**: ``torch.jit.save`` drops plain class
  attributes; always assign ``self.coord_pad`` and ``self.species_pad`` in
  ``__init__`` (or list them in ``__constants__``).
- **Division by zero in pairwise distances**: clamp interatomic distances
  (``r.clamp(min=1e-6)``) and mask out padded atoms with
  ``species != self.species_pad``.
