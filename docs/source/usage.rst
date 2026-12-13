Usage
=====

Auto3D generates low-energy 3D molecular conformers from SMILES strings, SDF
files, or in-memory RDKit molecules. Both the **CLI** (``auto3d``) and the
**Python API** (``import Auto3D``) are first-class interfaces built on the same
configuration and result types.

Command Line Interface
----------------------

Basic Usage
~~~~~~~~~~~

.. code:: console

   # Lowest-energy conformer per molecule (uses cuda:0 if available, else cpu)
   auto3d run molecules.smi --k 1

   # Top-5 conformers per molecule
   auto3d run molecules.smi --k 5

   # All conformers within 3.0 kcal/mol of the lowest-energy conformer
   auto3d run molecules.smi --window 3.0

Device Selection
~~~~~~~~~~~~~~~~

``--device`` defaults to ``auto``, which selects ``cuda:0`` when CUDA is
available and falls back to ``cpu`` otherwise. Explicitly specifying ``cuda``
or ``cuda:N`` requires CUDA and exits 4 if unavailable or out of range:

.. code:: console

   auto3d run molecules.smi --k 1 --device cpu
   auto3d run molecules.smi --k 1 --device cuda:1
   auto3d run molecules.smi --k 1 --device cuda:0,cuda:1,cuda:2,cuda:3

Model Selection
~~~~~~~~~~~~~~~

.. list-table::
   :widths: 18 16 10 10 46
   :header-rows: 1

   * - Engine
     - Networks/step
     - Charge
     - Spin
     - Supported Elements
   * - ``aimnet2`` (``AIMNET``, default)
     - 1
     - yes
     - no
     - H, B, C, N, O, F, Si, P, S, Cl, As, Se, Br, I
   * - ``aimnet2-2025``
     - 1
     - yes
     - no
     - H, B, C, N, O, F, Si, P, S, Cl, As, Se, Br, I
   * - ``aimnet2-nse``
     - 1
     - yes
     - yes
     - H, B, C, N, O, F, Si, P, S, Cl, As, Se, Br, I
   * - ``aimnet2-pd``
     - 1
     - yes
     - no
     - H, B, C, N, O, F, Si, P, S, Cl, Se, Br, Pd, I
   * - ``ANI2x`` (``Auto3D[ani]``)
     - 8 (ensemble)
     - no
     - no
     - H, C, N, O, F, S, Cl
   * - ``ANI2xt`` (``Auto3D[ani]``)
     - 1
     - no
     - no
     - H, C, N, O, F, S, Cl

.. note::

   No engine speed benchmark is maintained in this repository, so the table
   reports how many networks each engine evaluates per step rather than an
   unmeasured speed ratio. ``ANI2x`` evaluates TorchANI's 8-model ensemble per
   step, while ``aimnet2`` and ``ANI2xt`` evaluate a single network. Time your
   own workload before choosing.

   The bundled ``ANI2xt`` checkpoint (``ani2xt_no_repulsion.pt``) and stock
   ``ANI2x`` do not carry a standalone analytic short-range repulsion term, so
   severely clashing starting geometries can relax into short contacts.

.. code:: console

   auto3d run molecules.smi --k 1 --engine aimnet2
   auto3d run molecules.smi --k 1 --engine aimnet2-2025
   auto3d run molecules.smi --k 1 --engine aimnet2-nse
   auto3d run molecules.smi --k 1 --engine ANI2xt

Isomer and Tautomer Enumeration
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

By default, Auto3D enumerates unspecified tetrahedral stereocenters and
unspecified double-bond geometries:

.. code:: console

   # Preserve input stereochemistry without enumeration
   auto3d run molecules.smi --k 1 --no-enumerate-isomers

   # Enumerate tautomers before conformer generation
   auto3d run molecules.smi --k 1 --enumerate-tautomers

   # Dedicated tautomer enumeration and ranking workflow
   auto3d tautomers molecules.smi --k 3

   # Use OpenEye Omega (requires license)
   auto3d run molecules.smi --k 1 --isomer-engine omega

Configuration Files
~~~~~~~~~~~~~~~~~~~

.. code:: console

   auto3d config init -p balanced -o auto3d.yaml
   auto3d config validate auto3d.yaml
   auto3d run molecules.smi -c auto3d.yaml

See :doc:`cli` for the complete YAML schema and all CLI subcommands.

Python API
----------

Conformer Generation: ``generate_conformers``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:func:`~Auto3D.api.conformers.generate_conformers` accepts either a ``.smi`` /
``.sdf`` file path or in-memory molecules (a single ``Chem.Mol``, a sequence of
SMILES strings or ``Chem.Mol``, or a ``{id: smiles}`` dict) and returns a
frozen :class:`~Auto3D.io.results.ConformerResult`:

.. code:: python

   from Auto3D import Auto3DConfig, generate_conformers

   # File-based workflow (writes <stem>_<timestamp>/<stem>_out.sdf)
   result = generate_conformers("molecules.smi", k=1, device="auto")
   print(f"Wrote {result.n_conformers} conformer(s) to {result.output_path}")

   # In-memory workflow (no job directory created unless output=... is passed)
   mem = generate_conformers(["CCO", "c1ccccc1", "CC(=O)O"], k=1, device="cpu")
   for mol in mem.to_mols():
       name = mol.GetProp("_Name")
       energy = float(mol.GetProp("E_tot"))  # Hartree
       print(f"{name}: {energy:.6f} Hartree")

   # Named mapping preserves caller-supplied molecule IDs
   named = generate_conformers(
       {"ethanol": "CCO", "benzene": "c1ccccc1"},
       window=3.0,
       engine="aimnet2",
   )

Structured Configuration: ``Auto3DConfig``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use :class:`~Auto3D.foundation.config.Auto3DConfig` (or presets / YAML) for
full control over selection, isomers, tautomers, optimization, and compute
resources:

.. code:: python

   from Auto3D import (
       Auto3DConfig,
       ComputeConfig,
       IsomerConfig,
       OptimizationConfig,
       SelectionConfig,
       TautomerConfig,
       generate_conformers,
   )

   config = Auto3DConfig(
       engine="aimnet2",
       selection=SelectionConfig(k=5, rmsd_tol=0.3),
       isomers=IsomerConfig(engine="rdkit", enumerate=True, threads=4),
       tautomers=TautomerConfig(enumerate=False, engine="rdkit"),
       optimization=OptimizationConfig(max_steps=2000, force_tol=0.01, patience=250),
       compute=ComputeConfig(device="auto", allow_tf32=False),
       job_name="my_run",
   )
   result = generate_conformers("molecules.smi", config=config)

   # Or start from a preset and override selected fields:
   quick_cfg = Auto3DConfig.preset("quick").with_overrides(
       engine="ANI2xt",
       compute={"device": "cpu"},
   )

Single-Point Energy, Optimization, Thermochemistry, and Tautomers
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code:: python

   from Auto3D import (
       compute_energy,
       compute_thermo,
       generate_tautomers,
       optimize_geometry,
       select_tautomers,
       validate_input,
   )

   # Validate input file before running
   validation = validate_input("molecules.smi")
   assert validation.valid, validation.issues

   # Single-point energy (energy-only forward pass, zero backward)
   e_res = compute_energy("conformers.sdf", engine="aimnet2")
   print(e_res.energies_hartree)

   # Standalone geometry optimization
   opt_res = optimize_geometry("conformers.sdf", engine="aimnet2", force_tol=0.002)
   print(opt_res.n_converged, opt_res.output_path)

   # Native ASE-free thermochemistry (Truhlar, Grimme, or RRHO)
   thermo_res = compute_thermo(
       "conformers.sdf",
       engine="aimnet2",
       temperature=298.15,
       thermo_model="truhlar",       # or "grimme" or "rrho"
       low_freq_cutoff_cm=100.0,
       relative_gibbs=True,
   )

   # End-to-end tautomer enumeration and ranking
   taut_res = generate_tautomers("molecules.smi", k=3, engine="aimnet2")

   # Or rank distinct tautomers from an existing SDF or ConformerResult
   sel_res = select_tautomers("tautomers_out.sdf", window=2.0)

Conformer Embedding
~~~~~~~~~~~~~~~~~~~

Initial 3D conformers are embedded with RDKit ETKDGv3. For SMILES file runs
with the ``rdkit`` isomer backend, ``isomers.parallel="auto"`` enables
multi-worker embedding once the number of stereoisomers meets
``isomers.parallel_threshold`` (default ``10``), using
``isomers.parallel_workers`` (auto-sized from available CPU cores and
``isomers.threads``). Set ``isomers.parallel=False`` (or
``--no-parallel-embedding``) for serial embedding. For in-memory
``generate_conformers(...)`` calls, opt in explicitly with
``parallel_embedding=True`` inside an ``if __name__ == "__main__":`` guard.

Each species embedding is capped at 60 seconds so geometrically impossible
stereoisomers are reported and skipped instead of hanging a run.

Configuration Reference
-----------------------

.. list-table::
   :widths: 26 14 60
   :header-rows: 1

   * - Field
     - Default
     - Description
   * - ``engine``
     - ``"aimnet2"``
     - Potential name, AIMNet2 registry model, plugin name, or path to custom ``.pt`` file
   * - ``selection.k``
     - ``None``
     - Top-k conformers per molecule (mutually exclusive with ``selection.window``)
   * - ``selection.window``
     - ``None``
     - Energy window in kcal/mol (mutually exclusive with ``selection.k``)
   * - ``selection.rmsd_tol``
     - ``0.3``
     - Heavy-atom RMSD threshold for duplicate removal (Angstrom)
   * - ``isomers.engine``
     - ``"rdkit"``
     - 3D isomer backend: ``"rdkit"`` or ``"omega"``
   * - ``isomers.enumerate``
     - ``True``
     - Enumerate unspecified stereocenters and double bonds
   * - ``isomers.max_confs``
     - ``None``
     - Maximum initial conformers per isomer (auto-scaled when ``None``)
   * - ``isomers.threads``
     - ``4``
     - CPU threads per RDKit embedding worker
   * - ``isomers.parallel``
     - ``"auto"``
     - Parallel embedding mode (``"auto"``, ``True``, or ``False``)
   * - ``tautomers.enumerate``
     - ``False``
     - Enumerate tautomers before conformer generation
   * - ``tautomers.engine``
     - ``"rdkit"``
     - Tautomer backend: ``"rdkit"`` or ``"oechem"``
   * - ``tautomers.pka_norm``
     - ``True``
     - OpenEye pKa normalization (used by ``oechem``)
   * - ``optimization.max_steps``
     - ``2000``
     - Maximum optimization steps per structure
   * - ``optimization.force_tol``
     - ``0.01``
     - Force convergence threshold (eV/A)
   * - ``optimization.patience``
     - ``250``
     - Non-improving steps before dropping an oscillating structure
   * - ``optimization.batch_atoms``
     - ``None``
     - Absolute atom batch cap (overrides memory-scaled ``compute.batch_atoms_per_gb``)
   * - ``optimization.optimizer``
     - ``"fire"``
     - Registered step optimizer name (``"fire"`` or plugin)
   * - ``optimization.fire_preset``
     - ``"auto3d"``
     - FIRE hyperparameter preset: ``"auto3d"`` or ``"bitzek2006"``
   * - ``compute.device``
     - ``"auto"``
     - ``"auto"``, ``"cpu"``, ``"cuda"``, ``"cuda:N"``, or tuple of ``"cuda:N"``
   * - ``compute.memory_gb``
     - ``None``
     - Memory budget in GB (auto-detected via stdlib RAM/cgroup or VRAM probes when ``None``)
   * - ``compute.capacity_per_gb``
     - ``42``
     - Molecules per chunk per GB of memory
   * - ``compute.batch_atoms_per_gb``
     - ``1024``
     - Atoms per optimization batch per GB of memory (clamped at 16,384)
   * - ``compute.allow_tf32``
     - ``False``
     - Enable TF32 matmul on Ampere+ GPUs
   * - ``compute.compile_model``
     - ``None``
     - ``torch.compile`` toggle (``None`` defers to ``AUTO3D_COMPILE_MODEL``)
   * - ``compute.execution``
     - ``"auto"``
     - Execution mode: ``"auto"``, ``"inprocess"``, or ``"multiprocess"``
   * - ``job_name``
     - ``""``
     - Optional suffix for the job directory (timestamp used when empty)
   * - ``keep_intermediates``
     - ``False``
     - Archive intermediate chunk files as ``verbose.tar.gz``

Output Files and SD Properties
------------------------------

A file run creates a timestamped job directory next to the input (unless
``output`` is given explicitly):

.. code:: text

   molecules_20261213-120000-123456/
   ├── molecules_out.sdf      # Final optimized and ranked conformers
   └── Auto3D.log             # Processing log

Always read 3D SDF outputs with ``removeHs=False`` so explicit hydrogens are
preserved:

.. code:: python

   from rdkit import Chem

   mols = list(Chem.SDMolSupplier("molecules_out.sdf", removeHs=False))

Standard conformer properties:

- **E_tot**: Total electronic energy in Hartree
- **E_rel(kcal/mol)**: Relative electronic energy within each molecule's conformer group
- **_Name** / **ID**: Molecule identifier and stable conformer identifier (input SMILES is not written; join on ``_Name``/``ID``)
- **fmax** / **Converged** / **Dropped_Oscillating**: Optimizer diagnostics
- **Stereo_changed**: Whether stereochemistry changed during optimization

Thermochemistry properties (``compute_thermo`` / ``auto3d thermo``):

- **E_tot** / **E_hartree**: Electronic energy at the tightly relaxed stationary point (Hartree)
- **ZPE_hartree**: Unfloored harmonic zero-point vibrational energy (Hartree; already included inside *H* and *G*)
- **H_hartree**, **S_hartree_per_K**, **G_hartree**, **T_K**: Ideal-gas enthalpy, entropy, Gibbs free energy, and temperature
- **G_rel(kcal/mol)**: Relative Gibbs energy within each molecule (written when ``relative_gibbs=True`` / ``--relative-gibbs``)
- **Thermo_convention**: Prescription string including model, cutoff, standard state, and mass convention (e.g. ``qRRHO-Truhlar(100cm-1); 1 atm; most-abundant-isotope masses`` or ``qRRHO-Grimme(100cm-1); 1 atm; most-abundant-isotope masses``)
- **Thermo_standard_state**, **Symmetry_number**, **Thermo_linearity**, **Thermo_vib_modes**, **N_imaginary_modes**, **N_inverted_imaginary_modes**, **Max_imaginary_mode_cm-1**, **N_raised_modes**, **Is_transition_state**
- **Thermo_failed**: ``""`` on success; otherwise ``"not_converged"``, ``"transition_state"``, ``"stereo_changed"``, ``"connectivity"``, ``"implicit_hydrogens"``, ``"no_conformer"``, ``"dummy_atoms"``, or the exception type name. Always filter on ``mol.GetProp("Thermo_failed") == ""`` before reading ``G_hartree``.

**Symmetry number**: Auto3D uses ``sigma = 1`` unless the input molecule carries
an integer ``symmetry_number`` SD property (1–60).

**Spin multiplicity**: Auto3D resolves spin multiplicity (``2S + 1``) from an
explicit ``multiplicity`` SD property or RDKit radical electrons. Closed-shell
models include ``R ln(2S+1)`` in electronic entropy during thermochemistry;
open-shell ``aimnet2-nse`` additionally consumes spin multiplicity in its energy,
forces, and Hessian evaluations.

Ranking on Gibbs Free Energy
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

After running ``compute_thermo``, you can re-rank conformers by ``G_hartree``
using :func:`~Auto3D.domain.ranking.rank_sdf`:

.. code:: python

   from Auto3D.domain.properties import EnergyBasis
   from Auto3D.domain.ranking import TopK, rank_sdf

   rank_sdf(
       "molecules_aimnet2_G.sdf",
       "selected_gibbs.sdf",
       TopK(1),
       basis=EnergyBasis.GIBBS,
       rmsd_tol=0.3,
   )

Use ``G_rel(kcal/mol)`` rather than ``E_rel(kcal/mol)`` when computing
Boltzmann populations at finite temperature, since ZPE and vibrational entropy
differences between conformers are comparable to ``RT`` (0.59 kcal/mol at
298.15 K).
