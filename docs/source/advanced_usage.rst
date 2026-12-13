Advanced Usage
==============

This guide covers multi-GPU execution, performance tuning, thermochemistry
models, plugin registries, custom neural network potentials, and optional ASE
interoperability in Auto3D 4.0.

Multi-GPU Processing
--------------------

Pass a comma-separated device list on the CLI or a tuple of ``"cuda:N"``
strings in ``ComputeConfig`` to distribute chunks across multiple GPUs:

.. code:: console

   auto3d run large_dataset.smi --k 1 --device cuda:0,cuda:1,cuda:2,cuda:3
   CUDA_VISIBLE_DEVICES=2,3 auto3d run large_dataset.smi --k 1 --device cuda:0,cuda:1

.. code:: python

   from Auto3D import Auto3DConfig, ComputeConfig, SelectionConfig, generate_conformers

   if __name__ == "__main__":
       config = Auto3DConfig(
           engine="aimnet2",
           selection=SelectionConfig(k=1),
           compute=ComputeConfig(device=("cuda:0", "cuda:1", "cuda:2", "cuda:3")),
       )
       result = generate_conformers("large_dataset.smi", config=config)

In-Process vs. Multiprocess Execution
-------------------------------------

``generate_conformers`` supports ``mode="auto"`` (default), ``"inprocess"``,
and ``"multiprocess"`` (or ``compute.execution`` / ``--execution``):

- ``"inprocess"`` runs all stages sequentially inside the current process with
  zero subprocess spawn overhead (useful in notebooks, custom Python scripts,
  debugging, or when passing a pre-loaded ``potential``).
- ``"multiprocess"`` runs producer/consumer worker processes for chunked
  file-based throughput and multi-GPU scaling.

.. code:: python

   from Auto3D import generate_conformers, load_model

   potential = load_model("aimnet2", device="cuda:0")
   result = generate_conformers(
       "batch.smi",
       k=3,
       mode="inprocess",
       potential=potential,
   )

Performance Tuning
------------------

Configuration Presets
~~~~~~~~~~~~~~~~~~~~~

.. code:: console

   auto3d config init -p quick -o quick.yaml
   auto3d config init -p balanced -o balanced.yaml
   auto3d config init -p thorough -o thorough.yaml
   auto3d run input.smi -c quick.yaml

.. code:: python

   from Auto3D import Auto3DConfig, generate_conformers

   cfg = Auto3DConfig.preset("quick").with_overrides(engine="ANI2xt")
   result = generate_conformers("input.smi", config=cfg)

TF32 Acceleration
~~~~~~~~~~~~~~~~~

Enable TensorFloat-32 matmul on Ampere+ GPUs (RTX 30xx/40xx, A100, H100):

.. code:: console

   auto3d run input.smi --k 1 --allow-tf32

.. code:: python

   from Auto3D import Auto3DConfig, ComputeConfig, SelectionConfig

   config = Auto3DConfig(
       selection=SelectionConfig(k=1),
       compute=ComputeConfig(device="cuda:0", allow_tf32=True),
   )

.. note::
   TF32 uses 10 mantissa bits vs. 23 for IEEE FP32. It is typically fine for
   conformer generation, while tight energy rankings or thermochemistry benefit
   from keeping ``allow_tf32=False`` (the default).

``torch.compile()`` Optimization
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Model compilation is off by default. Enable it via ``AUTO3D_COMPILE_MODEL=1``,
``ComputeConfig(compile_model=True)``, or ``load_model(..., compile_model=True)``:

.. code:: console

   AUTO3D_COMPILE_MODEL=1 auto3d run input.smi --k 1 --engine ANI2xt

.. code:: python

   from Auto3D import load_model

   potential = load_model("ANI2xt", device="cuda:0", compile_model=True)

- ``aimnet2`` forwards ``compile_model`` to ``aimnet``'s calculator.
- ``ANI2xt`` compiles its per-element MLPs with quantized index shapes while
  keeping TorchANI's AEV computer eager.
- ``ANI2x`` ignores ``compile_model=True`` with a warning because compiling
  TorchANI's AEV path corrupts energies.
- Eager custom ``nn.Module`` potentials are compiled and probed against eager
  output at load time (raising ``NumericalError`` on disagreement); TorchScript
  archives are already compiled and emit a warning if ``compile_model=True``.

Compilation pays a one-time cold compile cost per process plus per new padded
batch shape, so it only benefits long runs. Measure on your own hardware using
``benchmarks/run_perf_ab.sh``.

Batch Size and Memory Scaling
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

On file-based conformer generation, ``compute.batch_atoms_per_gb`` (default
``1024``) is multiplied by available memory (or ``compute.memory_gb``) and
clamped at **16,384 atoms** (``MAX_SCALED_BATCH_ATOMS``). To set an explicit
absolute atom cap independent of memory size, pass ``optimization.batch_atoms``
(``--batch-atoms``):

.. code:: console

   # Explicit absolute batch cap of 4,096 atoms
   auto3d run input.smi --k 1 --batch-atoms 4096

   # Large dataset memory budgeting
   auto3d run huge.smi --k 1 --memory-gb 64 --device cuda:0,cuda:1,cuda:2,cuda:3

Optimizer Presets (FIRE)
~~~~~~~~~~~~~~~~~~~~~~~~

The built-in symplectic-Euler FIRE stepper supports two presets via
``OptimizationConfig.fire_preset``:

- ``"auto3d"`` (default): conservative step size and adaptation tuned for NNP conformer search.
- ``"bitzek2006"``: classical Bitzek et al. (PRL 2006) parameters.

Native Thermochemistry Models
-----------------------------

``compute_thermo`` and ``auto3d thermo`` run completely natively without ASE,
using CODATA 2018 constants, ``NativeBFGSRelaxer``, analytic (AIMNet2) or
autograd Hessians, and Eckart/Sayvetz projection:

.. code:: python

   from Auto3D import ThermoConfig, compute_thermo

   # Grimme (2012) damped free-rotor qRRHO
   res = compute_thermo(
       "conformers.sdf",
       engine="aimnet2",
       thermo=ThermoConfig(
           temperature=298.15,
           thermo_model="grimme",
           low_freq_cutoff_cm=100.0,
           relative_gibbs=True,
       ),
   )

   # Plain unfloored harmonic RRHO (for comparison with Gaussian/ORCA without qRRHO)
   res_rrho = compute_thermo("conformers.sdf", engine="aimnet2", thermo_model="rrho")

Direct Potential Loading and Evaluation
---------------------------------------

Use :func:`~Auto3D.api.models.load_model`, :func:`~Auto3D.api.models.list_models`,
:func:`~Auto3D.api.models.get_model_info`, and
:func:`~Auto3D.api.models.clear_model_cache` for direct tensor-level workflows:

.. code:: python

   import torch
   from rdkit import Chem
   from rdkit.Chem import rdDistGeom
   from Auto3D import clear_model_cache, list_models, load_model
   from Auto3D.engines.potentials.batch import MolecularBatch

   print([spec.name for spec in list_models()])

   potential = load_model("aimnet2", device="auto")

   mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
   rdDistGeom.EmbedMolecule(mol, randomSeed=42)
   batch = MolecularBatch.from_mols([mol], potential, potential.device)

   energies_ev, forces_ev_per_a = potential.energy_and_forces(batch)
   print("Energy (eV):", energies_ev.item())

   clear_model_cache()

Plugin Extensibility
--------------------

Auto3D 4.0 provides five typed registries backed by ``importlib.metadata``
entry points so third-party packages can extend Auto3D cleanly without
modifying its source tree:

.. list-table::
   :widths: 22 28 50
   :header-rows: 1

   * - Extension Point
     - Entry-Point Group
     - Protocol & Programmatic API
   * - Potentials
     - ``auto3d.potentials``
     - ``Potential``, ``BackendSpec``, ``BackendFamily``; ``register_potential``, ``register_family``
   * - Step optimizers
     - ``auto3d.optimizers``
     - ``StepOptimizer``; ``Auto3D.engines.batch_opt.steppers.register_stepper``
   * - Isomer backends
     - ``auto3d.isomers``
     - ``IsomerBackend``; ``Auto3D.engines.isomers.registry.register_isomer_backend``
   * - Tautomer backends
     - ``auto3d.tautomers``
     - ``TautomerBackend``; ``Auto3D.engines.isomers.registry.register_tautomer_backend``
   * - Thermochemistry
     - ``auto3d.thermo``
     - ``ThermoModel``; ``Auto3D.engines.thermo.rrho.THERMO_MODELS.register``

Declare an entry point in your plugin's ``pyproject.toml``:

.. code:: toml

   [project.entry-points."auto3d.potentials"]
   my_nnp = "my_package.auto3d_plugin:register"

Or register a potential programmatically at runtime:

.. code:: python

   from Auto3D import BackendDisplay, BackendSpec, Capabilities, register_potential

   register_potential(
       BackendSpec(
           name="my-nnp",
           loader=my_loader_fn,
           capabilities=Capabilities(elements=frozenset({1, 6, 7, 8}), supports_charge=False),
           display=BackendDisplay(
               title="My NNP",
               description="Custom registered potential",
               networks_per_step="1",
           ),
       )
   )

Custom PyTorch Models (``.pt`` Files)
-------------------------------------

You can also pass any local PyTorch model file directly to ``--engine`` or
``engine=`` without writing a plugin package. In Auto3D 4.0, custom models
implement :class:`~Auto3D.engines.potentials.backends.custom.CustomModule`
with **``coords`` first** (``forward(self, coords, species, charges) -> energies``)
and instance attributes ``self.coord_pad`` and ``self.species_pad``. See
:doc:`howto/custom_nnp` for complete examples and validation helpers.

Optional ASE Interoperability
-----------------------------

Install ``Auto3D[ase]`` to wrap any Auto3D :class:`~Auto3D.engines.potentials.protocol.Potential`
as an ASE ``Calculator`` or use ``ASEBFGSRelaxer``:

.. code:: python

   from Auto3D import compute_thermo, load_model
   from Auto3D.engines.thermo.ase_bridge import ASEBFGSRelaxer, Auto3DCalculator, mol_to_atoms

   potential = load_model("aimnet2", device="cpu")
   calc = Auto3DCalculator(potential, charge=0, multiplicity=1)

   # Or inject ASE's BFGS relaxer into compute_thermo:
   res = compute_thermo("conformers.sdf", engine="aimnet2", relaxer=ASEBFGSRelaxer())
