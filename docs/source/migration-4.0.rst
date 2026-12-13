Migrating to Auto3D 4.0
=======================

Auto3D 4.0 is a clean-slate release. All 2.x and 3.x compatibility shims,
deprecation aliases, and the positional YAML CLI runner have been removed in
favor of one cohesive API, immutable structured configuration, typed results,
native ASE-free thermochemistry, and entry-point plugin registries.

Summary of Breaking Changes
---------------------------

.. list-table::
   :widths: 32 34 34
   :header-rows: 1

   * - Area
     - Auto3D 3.x
     - Auto3D 4.0
   * - Conformer generation
     - ``main(Auto3DOptions(...))`` / ``smiles2mols(smiles, opts)``
     - ``generate_conformers(inputs, k=..., config=...) -> ConformerResult``
   * - Single-point energy
     - ``calc_spe(sdf, model_name, ...)``
     - ``compute_energy(inputs, engine=..., device=...) -> EnergyResult``
   * - Geometry optimization
     - ``opt_geometry(sdf, model_name, opt_tol=..., ...)``
     - ``optimize_geometry(inputs, engine=..., force_tol=..., ...) -> OptimizeResult``
   * - Thermochemistry
     - ``calc_thermo(sdf, model_name, ...)`` (required ``ase``)
     - ``compute_thermo(inputs, engine=..., thermo_model="truhlar"|"grimme"|"rrho", ...) -> ThermoResult`` (native, ASE-free)
   * - Tautomers
     - ``get_stable_tautomers(opts, tauto_k=...)``
     - ``generate_tautomers(inputs, k=..., window=...) -> TautomerResult``
   * - Configuration
     - ``Auto3DOptions(path=..., k=..., use_gpu=..., gpu_idx=...)``
     - ``Auto3DConfig(engine="aimnet2", selection=SelectionConfig(k=...), compute=ComputeConfig(device="auto"))``
   * - Device selection
     - ``use_gpu=True``, ``gpu_idx=0`` (fatal if no GPU)
     - ``device="auto"`` (default: ``cuda:0`` else ``cpu``), ``"cpu"``, ``"cuda"``, ``"cuda:N"``, or ``("cuda:0", "cuda:1")``
   * - Model factory
     - ``create_model``, ``ModelFactory``, ``get_device``
     - ``load_model``, ``list_models``, ``get_model_info``, ``clear_model_cache``, ``register_potential``, ``register_family``
   * - Custom NNP contract
     - ``CustomNNP.forward(self, species, coords, charges)``
     - ``CustomModule.forward(self, coords, species, charges)`` (**coords first**)
   * - CLI entry / YAML mode
     - ``auto3d parameters.yaml`` (deprecated) & ``--gpu/--no-gpu``
     - ``auto3d run input.smi -c config.yaml`` & ``--device auto|cpu|cuda|cuda:N``
   * - Core dependencies
     - 13 packages (included ``pandas``, ``requests``, ``tqdm``, ``psutil``, ``Send2Trash``)
     - 8 packages (``numpy``, ``rdkit``, ``torch``, ``aimnet``, ``pyyaml``, ``pydantic``, ``typer``, ``rich``)

Python API Migration
--------------------

Conformer Generation
~~~~~~~~~~~~~~~~~~~~

``generate_conformers`` replaces both ``main()`` and ``smiles2mols()``. Bare
``str`` and ``Path`` values are always treated as file paths (``.smi`` or
``.sdf``); ``Chem.Mol``, sequences of SMILES or ``Chem.Mol``, and
``{id: smiles}`` mappings execute in memory without creating a job directory
unless ``output`` is explicitly provided.

**Before (3.x):**

.. code:: python

   from Auto3D import Auto3DOptions, main, smiles2mols

   out_path = main(Auto3DOptions(path="molecules.smi", k=1, use_gpu=False))
   mols = smiles2mols(["CCO", "c1ccccc1"], Auto3DOptions(k=1, use_gpu=False))

**After (4.0):**

.. code:: python

   from Auto3D import generate_conformers

   res = generate_conformers("molecules.smi", k=1, device="cpu")
   print(res.output_path, res.n_conformers)

   mem_res = generate_conformers(["CCO", "c1ccccc1"], k=1, device="cpu")
   mols = mem_res.to_mols()

Configuration (``Auto3DConfig``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``Auto3DOptions`` is replaced by ``Auto3DConfig``, a frozen Pydantic v2 model
with ``extra="forbid"`` and nested sub-configs: ``SelectionConfig``,
``IsomerConfig``, ``TautomerConfig``, ``OptimizationConfig``, and
``ComputeConfig`` (plus standalone ``ThermoConfig``). Input paths are passed to
the API function rather than embedded in the config object.

**Before (3.x):**

.. code:: python

   from Auto3D import Auto3DOptions

   cfg = Auto3DOptions(
       path="molecules.smi",
       k=5,
       optimizing_engine="AIMNET",
       use_gpu=True,
       gpu_idx=[0, 1],
       opt_steps=2000,
       convergence_threshold=0.01,
       threshold=0.3,
       enumerate_tautomer=True,
       tauto_engine="rdkit",
   )

**After (4.0):**

.. code:: python

   from Auto3D import (
       Auto3DConfig,
       ComputeConfig,
       OptimizationConfig,
       SelectionConfig,
       TautomerConfig,
   )

   cfg = Auto3DConfig(
       engine="aimnet2",
       selection=SelectionConfig(k=5, rmsd_tol=0.3),
       tautomers=TautomerConfig(enumerate=True, engine="rdkit"),
       optimization=OptimizationConfig(max_steps=2000, force_tol=0.01),
       compute=ComputeConfig(device=("cuda:0", "cuda:1")),
   )

   # Or start from a named preset and apply nested overrides:
   cfg = Auto3DConfig.preset("balanced").with_overrides(
       engine="aimnet2",
       compute={"device": ("cuda:0", "cuda:1")},
   )

Single-Point Energy, Optimization, Thermochemistry, and Tautomers
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

All property functions accept file paths or in-memory molecules and return
frozen result dataclasses carrying ``output_path``, ``molecules``, counts,
``skipped``/``failures``, and ``elapsed_seconds``:

.. code:: python

   from Auto3D import (
       compute_energy,
       compute_thermo,
       generate_tautomers,
       optimize_geometry,
       select_tautomers,
   )

   e_res = compute_energy("conformers.sdf", engine="aimnet2", device="auto")
   opt_res = optimize_geometry("conformers.sdf", engine="aimnet2", force_tol=0.002)

   # Native ASE-free thermochemistry (Truhlar default, Grimme 2012, or plain RRHO)
   thermo_res = compute_thermo(
       "conformers.sdf",
       engine="aimnet2",
       temperature=298.15,
       thermo_model="grimme",
       low_freq_cutoff_cm=100.0,
       relative_gibbs=True,
   )

   # Per-molecule custom temperature replaces 3.x mol_info_func:
   thermo_res = compute_thermo(
       "conformers.sdf",
       engine="aimnet2",
       temperature=lambda mol: 273.15,
   )

   taut_res = generate_tautomers("molecules.smi", k=3, engine="ANI2xt")
   # Or select directly from an existing conformer SDF / ConformerResult:
   sel_res = select_tautomers("tautomers_out.sdf", window=2.0)

Native ASE-Free Thermochemistry
-------------------------------

In Auto3D 4.0, ``compute_thermo`` and ``auto3d thermo`` no longer depend on
ASE. Relaxation uses ``NativeBFGSRelaxer``, external modes are removed by
Eckart/Sayvetz projection, and ideal-gas statistical mechanics uses exact
CODATA 2018 constants with three built-in ``ThermoModel`` choices:

- ``truhlar`` (default): Truhlar entropy-only raising below ``low_freq_cutoff_cm`` (100 cm\ :sup:`-1`) with unfloored ZPE and vibrational enthalpy.
- ``grimme``: Grimme (2012) damped free-rotor entropy interpolation with unfloored ZPE and vibrational enthalpy.
- ``rrho``: Plain unfloored harmonic rigid-rotor ideal-gas RRHO.

If you need ASE interoperability (``Auto3DCalculator``, ``ASEBFGSRelaxer``, or
``mol_to_atoms``), install the optional ``[ase]`` extra
(``pip install "Auto3D[ase]>=4.0"``) and import from
``Auto3D.engines.thermo.ase_bridge``.

Custom Neural Network Potentials (``CustomModule``)
---------------------------------------------------

Auto3D 4.0 unifies the custom model argument order with the internal
``Potential`` interface: **``coords`` now comes first**.

**Before (3.x):**

.. code:: python

   def forward(self, species, coords, charges) -> torch.Tensor:
       ...

**After (4.0):**

.. code:: python

   class MyNNP(torch.nn.Module):
       def __init__(self):
           super().__init__()
           self.coord_pad = 0.0
           self.species_pad = -1

       def forward(self, coords, species, charges) -> torch.Tensor:
           ...  # return energies of shape (batch,) in eV

If you load a 3.x custom model whose signature starts with ``(species, coords, ...)``,
Auto3D 4.0 immediately detects it and raises ``ModelLoadError`` telling you to
swap the parameter order. See :doc:`howto/custom_nnp` for full examples and
entry-point plugin registration via ``register_potential``.

CLI Changes
-----------

- **Positional YAML mode removed**: replace ``auto3d parameters.yaml`` with
  ``auto3d run input.smi -c config.yaml``. Regenerate configs with
  ``auto3d config init`` to use the nested 4.0 YAML schema.
- **Unified ``--device`` option**: replaces ``--gpu/--no-gpu`` and ``--gpu-idx``.
  Default is ``--device auto``. Use ``--device cpu``, ``--device cuda``,
  ``--device cuda:0``, or ``--device cuda:0,cuda:1``.
- **Aligned option names**:
  - ``--opt-tol`` -> ``--force-tol``
  - ``--opt-steps`` -> ``--max-steps``
  - ``--threshold`` -> ``--rmsd-tol``
  - ``--memory`` -> ``--memory-gb``
  - ``--batchsize-atoms`` -> ``--batch-atoms-per-gb`` (on ``run``) and ``--batch-atoms`` (absolute cap on ``run``, ``energy``, ``optimize``)
  - ``--tf32/--no-tf32`` -> ``--allow-tf32/--no-allow-tf32``
  - ``--enumerate-tautomer`` -> ``--enumerate-tautomers``
  - ``--tauto-engine`` -> ``--tautomer-engine``
  - ``--save-intermediate`` -> ``--keep-intermediates``
  - ``auto3d tautomers``: ``--tauto-k`` -> ``--k``, ``--tauto-window`` -> ``--window``, plus ``--conformer-k``
  - New ``--offline`` flag on run/property/models-test commands, ``--execution`` on ``run``, and ``--thermo-model truhlar|grimme|rrho`` on ``thermo``.

Module Layout Changes
---------------------

Auto3D 4.0 uses a strict 7-layer acyclic DAG:

- ``L0`` ``Auto3D.foundation`` (config, constants, exceptions, fs, host_memory, logging, process, registry)
- ``L1`` ``Auto3D.io`` (records, results, sdf, smi)
- ``L2`` ``Auto3D.domain`` (embedding, energy, filtering, geometry, multiplicity, properties, ranking, stereo, tautomer_stereo, validation)
- ``L3`` ``Auto3D.engines`` (torch_config, potentials, batch_opt, isomers, thermo)
- ``L4`` ``Auto3D.orchestration`` (workspace, resources, preflight, logging_runtime, stages, workers, supervisor, finalizer, runner)
- ``L5`` ``Auto3D.api`` (conformers, energy, optimize, thermo, tautomers, models)
- ``L6`` ``Auto3D.cli`` + ``Auto3D.__init__``

Prefer importing public symbols directly from ``Auto3D`` (see :doc:`api`).

Migration Checklist
-------------------

1. Upgrade to Python >= 3.11 and ``pip install "Auto3D>=4.0"``.
2. Replace ``Auto3DOptions`` / ``main`` / ``smiles2mols`` with ``Auto3DConfig`` and ``generate_conformers``.
3. Replace ``calc_spe`` / ``opt_geometry`` / ``calc_thermo`` / ``get_stable_tautomers`` with ``compute_energy`` / ``optimize_geometry`` / ``compute_thermo`` / ``generate_tautomers``.
4. Update CLI scripts from ``--gpu/--no-gpu --gpu-idx`` to ``--device`` and regenerate YAML configs with ``auto3d config init``.
5. Swap ``forward(self, species, coords, charges)`` to ``forward(self, coords, species, charges)`` in any custom PyTorch NNP module.
6. Remove ``ase`` from your requirements if you only used it for ``compute_thermo`` (keep ``Auto3D[ase]`` only for ``Auto3DCalculator`` / ``ASEBFGSRelaxer``).
