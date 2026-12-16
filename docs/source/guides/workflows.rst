Workflows and Configuration
===========================

Auto3D 4.0 provides one consistent workflow model across Python and the CLI:
typed input dispatch, immutable Pydantic configurations, zero-disk in-memory
execution, isolated file workspaces, structured telemetry events, and pure
electronic or Gibbs conformer ranking.

Unified Input Dispatch
----------------------

:func:`~Auto3D.generate_conformers`, :func:`~Auto3D.generate_tautomers`,
:func:`~Auto3D.enumerate_tautomers`, and :func:`~Auto3D.validate_input` accept
every common molecular input type with unambiguous dispatch:

.. list-table::
   :header-rows: 1
   :widths: 28 24 48

   * - Input type
     - Execution path
     - Behavior
   * - ``Path("mols.smi")`` / ``Path("mols.sdf")``
     - File pipeline
     - Runs through ``ConformerPipeline.run_file`` with an isolated job
       directory, chunked execution, ``Auto3D.log``, and atomic output SDF.
   * - Bare ``str`` (e.g. ``"CCO"``)
     - In-memory (zero disk)
     - Always parsed as a single SMILES string, never as a filesystem path.
       If a string looks like ``"mols.smi"``, validation hints to wrap it in
       ``Path("mols.smi")``.
   * - ``Chem.Mol``
     - In-memory (zero disk)
     - Single RDKit molecule (2D or 3D, with or without explicit hydrogens).
   * - ``Sequence[str]`` or ``Sequence[Chem.Mol]``
     - In-memory (zero disk)
     - Batch of SMILES strings or RDKit molecules processed without temporary
       files.
   * - ``Mapping[str, str]`` (``{id: smiles}``)
     - In-memory (zero disk)
     - Named SMILES mapping preserving custom molecule IDs.

.. note::

   File-based tautomer generation (``generate_tautomers(Path(...))`` or
   ``generate_conformers(Path(...), config=Auto3DConfig(tautomers=TautomerConfig(enabled=True)))``)
   requires a ``.smi`` file; passing an ``.sdf`` path raises
   :class:`~Auto3D.ConfigurationError` (in-memory ``Chem.Mol`` inputs work
   regardless).

3D structure workflows (:func:`~Auto3D.compute_energy`,
:func:`~Auto3D.optimize_geometry`, :func:`~Auto3D.compute_thermo`) accept
``Path`` (``.sdf``), a single 3D ``Chem.Mol``, or ``Sequence[Chem.Mol]`` with
explicit hydrogens. Post-hoc selection workflows also accept workflow result
objects directly: :func:`~Auto3D.select_tautomers` accepts
:class:`~Auto3D.ConformerResult` or :class:`~Auto3D.ThermoResult`, and
:func:`~Auto3D.rank_conformers` accepts :class:`~Auto3D.ConformerResult`,
:class:`~Auto3D.OptimizeResult`, or :class:`~Auto3D.ThermoResult`.

.. code-block:: python

   from pathlib import Path
   from Auto3D import compute_energy, optimize_geometry

   # Single-point re-scoring (no forces/backward pass) and batched 3D optimization
   energies = compute_energy(Path("conformers.sdf"), potential="aimnet2-2025")
   optimized = optimize_geometry(Path("initial_3d.sdf"), potential="aimnet2", force_tol=0.005)

Every workflow reads and writes canonical :class:`~Auto3D.PropertyKey` SDF tags;
see :doc:`../reference/configuration` for the full SDF property schema.

In-Memory vs. File Execution
----------------------------

**In-memory runs (zero disk)**

When given bare SMILES, RDKit molecules, or a ``{id: smiles}`` dictionary,
Auto3D runs completely in memory without creating a job directory or writing
temporary files unless ``output=...`` is explicitly requested:

.. code-block:: python

   from Auto3D import generate_conformers

   molecules = {
       "aspirin": "CC(=O)Oc1ccccc1C(=O)O",
       "ibuprofen": "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
   }
   result = generate_conformers(molecules, top_k=5)

   assert result.output_path is None
   assert result.job_dir is None
   for mol_id, confs in result.by_molecule().items():
       print(mol_id, len(confs))

   # Write atomically only when needed
   result.to_sdf("selected.sdf", overwrite=True)

**File runs and isolated job workspaces**

Passing a :class:`pathlib.Path` runs the chunked file pipeline and creates a
provably fresh job directory beside the input file:

.. code-block:: text

   input_dir/
   ├── library.smi
   └── library_20261214-120000-123456/   # or library_<job_name>/
       ├── Auto3D.log                    # full run log
       ├── job1/
       │   ├── ranked.sdf
       │   └── intermediates.tar.gz      # only when keep_intermediates=True
       └── library_out.sdf               # default output (unless output=... is set)

.. code-block:: python

   from pathlib import Path
   from Auto3D import Auto3DConfig, generate_conformers

   cfg = Auto3DConfig.preset(
       "balanced",
       job_name="screen_v1",
       keep_intermediates=False,
   )
   result = generate_conformers(
       Path("library.smi"),
       config=cfg,
       output=Path("library_3d.sdf"),
       overwrite=True,
   )
   print("Output:", result.output_path)
   print("Job dir:", result.job_dir)

Auto3D never silently overwrites an existing output file (raising
:class:`~Auto3D.OutputExistsError` unless ``overwrite=True`` / ``--force`` is
passed) and refuses to overwrite its own input file.

Configuration, Presets, and Serialization
-----------------------------------------

:class:`~Auto3D.Auto3DConfig` and its six section models
(:class:`~Auto3D.SelectionConfig`, :class:`~Auto3D.IsomerConfig`,
:class:`~Auto3D.TautomerConfig`, :class:`~Auto3D.OptimizationConfig`,
:class:`~Auto3D.ThermoConfig`, :class:`~Auto3D.ComputeConfig`) are frozen,
extra-forbidding Pydantic v2 models that convert schema violations into
:class:`~Auto3D.ConfigurationError`.

**Presets and immutable overrides**

.. list-table::
   :header-rows: 1
   :widths: 16 28 56

   * - Preset
     - Selection
     - Optimization settings
   * - ``quick``
     - ``top_k=1``
     - ``max_steps=1000``, ``force_tol=0.02`` eV/Å
   * - ``balanced``
     - ``top_k=5``
     - ``max_steps=2000``, ``force_tol=0.01`` eV/Å (defaults)
   * - ``thorough``
     - ``window_kcal_mol=5.0``
     - ``max_steps=5000``, ``force_tol=0.005`` eV/Å

Use :meth:`~Auto3D.Auto3DConfig.with_overrides` to derive modified copies
recursively. On :class:`~Auto3D.SelectionConfig`, setting ``window_kcal_mol``
automatically clears ``top_k`` (and vice versa) because the two selectors are
mutually exclusive:

.. code-block:: python

   from Auto3D import Auto3DConfig

   base = Auto3DConfig.preset("balanced")
   tight = base.with_overrides(
       potential="aimnet2-2025",
       selection={"window_kcal_mol": 3.0, "rmsd_tol": 0.25},
       optimization={"force_tol": 0.005},
       compute={"device": "cuda:0", "allow_tf32": False},
   )

**YAML, JSON, and TOML files**

Load configurations from ``.yaml``, ``.yml``, ``.json``, or ``.toml`` via
:meth:`~Auto3D.Auto3DConfig.from_file` (or format-specific ``from_yaml``,
``from_json``, ``from_toml``) and export via ``to_file`` / ``to_yaml`` /
``to_json`` (``to_file`` writes ``.yaml``, ``.yml``, or ``.json`` only; TOML
is read-only):

.. tab-set::

   .. tab-item:: Python

      .. code-block:: python

         from Auto3D import Auto3DConfig

         cfg = Auto3DConfig.preset("thorough")
         cfg.to_file("run_config.yaml", overwrite=True)

         loaded = Auto3DConfig.from_file("run_config.yaml")
         schema = Auto3DConfig.json_schema()

   .. tab-item:: CLI

      .. code-block:: console

         auto3d config init --preset thorough -o run_config.yaml
         auto3d config validate run_config.yaml
         auto3d run library.smi -c run_config.yaml --set selection.rmsd_tol=0.25

Execution Modes (``auto``, ``inprocess``, ``multiprocess``)
-----------------------------------------------------------

File runs support three execution modes via ``ComputeConfig(execution=...)``,
``generate_conformers(..., execution=...)``, or ``--execution`` on the CLI:

- ``"auto"`` (default): uses spawned multiprocess producer/consumer workers for
  file runs (enabling multi-GPU parallelism and process isolation), and
  automatically switches to ``"inprocess"`` when a non-picklable Python object
  is injected (such as a live ``Potential`` instance, custom
  ``conformer_filter``, or closure ``stepper_factory``) or when called inside a
  daemonic process.
- ``"inprocess"``: executes all chunks sequentially inside the current process
  on the first resolved device. Useful for interactive debugging, notebooks,
  small batches, or injected Python objects.
- ``"multiprocess"``: forces spawned producer/consumer workers across chunks
  and GPUs. Raises :class:`~Auto3D.ConfigurationError` if a non-picklable
  object is injected or if invoked inside a daemonic process.

.. note::

   In-memory inputs always execute in-process on a single device. To exploit
   multiple GPUs, pass a ``Path`` input file with ``device=("cuda:0", "cuda:1")``
   and ``execution="auto"`` or ``"multiprocess"``.

Result Objects and Analysis Helpers
-----------------------------------

Every workflow returns a frozen dataclass
(:class:`~Auto3D.ConformerResult`, :class:`~Auto3D.EnergyResult`,
:class:`~Auto3D.OptimizeResult`, :class:`~Auto3D.ThermoResult`, or
:class:`~Auto3D.TautomerResult`) sharing a consistent collection and analysis
interface:

.. code-block:: python

   from Auto3D import EnergyBasis, generate_conformers

   res = generate_conformers({"ethanol": "CCO", "propanol": "CCCO"}, top_k=5)

   # Sequence & status checks
   print(len(res), res.ok, res.summary())
   res.raise_for_failures()

   # Energies, Boltzmann weights, and grouping
   e_kcal = res.energies(basis=EnergyBasis.ELECTRONIC, unit="kcal/mol")
   rel = res.relative_energies(unit="kcal/mol")
   pops = res.boltzmann_weights(temperature_k=298.15)
   best_ethanol = res.lowest_energy("ethanol")

   # Flat JSON-safe property records (canonical PropertyKey columns)
   rows = res.to_records()
   metadata_json = res.to_json()

Structured Telemetry: ``EventBus`` and Callbacks
------------------------------------------------

Workflows emit typed, pickle-safe events (:class:`~Auto3D.RunStartedEvent`,
:class:`~Auto3D.StageEvent`, :class:`~Auto3D.ProgressEvent`,
:class:`~Auto3D.ItemProgressEvent`, :class:`~Auto3D.WorkerStatusEvent`,
:class:`~Auto3D.AdvisoryEvent`). You can pass either a simple ``progress=``
callback for optimizer steps or an ``on_event=`` sink (including
:meth:`~Auto3D.EventBus.emit`) for full pipeline observability:

.. code-block:: python

   from Auto3D import (
       AdvisoryEvent,
       EventBus,
       ProgressEvent,
       StageEvent,
       generate_conformers,
   )

   bus = EventBus()

   def log_stages(event):
       if isinstance(event, StageEvent):
           print(f"[{event.stage.value}] {event.status.value} {event.detail}")
       elif isinstance(event, ProgressEvent) and event.step % 50 == 0:
           print(f"  step={event.step} converged={event.converged}/{event.total}")
       elif isinstance(event, AdvisoryEvent):
           print(f"  ADVISORY ({event.level}): {event.message}")

   bus.subscribe(log_stages)
   res = generate_conformers("CCCCCC", top_k=3, on_event=bus.emit, mirror_stderr=False)

Sink exceptions are isolated inside :class:`~Auto3D.EventBus` so faulty UI or
logging callbacks never abort a compute run.

Validating Inputs Before Running
--------------------------------

:func:`~Auto3D.validate_input` inspects SMILES files, SDF files, or in-memory
collections without importing PyTorch. Pass ``potential=`` to check element
coverage, formal charge support, and open-shell compatibility against the
potential's :class:`~Auto3D.plugins.Capabilities`:

.. code-block:: python

   from pathlib import Path
   from Auto3D import validate_input

   report = validate_input(Path("library.smi"), potential="ani2xt")
   if not report.valid:
       for issue in report.issues:
           print(f"Line {issue.line} ({issue.id}): {issue.reason}")
   report.raise_if_invalid()

For 3D workflows (``compute_energy``, ``optimize_geometry``,
``compute_thermo``), pass ``require_3d=True`` to verify 3D conformers and
explicit hydrogens on every record.

Standalone Conformer Ranking
----------------------------

:func:`~Auto3D.rank_conformers` performs validity gating (convergence,
thermochemistry success, stereochemistry preservation, bond connectivity),
energy-partitioned heavy-atom RMSD deduplication, and ``top_k`` or
``window_kcal_mol`` selection without importing PyTorch:

.. code-block:: python

   from pathlib import Path
   from Auto3D import EnergyBasis, compute_thermo, generate_conformers, rank_conformers

   # 1. Generate a broad electronic conformer ensemble
   confs = generate_conformers(Path("ligands.smi"), window_kcal_mol=6.0)

   # 2. Compute Gibbs free energies at 298.15 K
   assert confs.output_path is not None
   thermo = compute_thermo(confs.output_path, model="truhlar", relative_gibbs=True)

   # 3. Re-rank and deduplicate strictly on Gibbs free energy (g_hartree)
   gibbs_top = rank_conformers(
       thermo,
       window_kcal_mol=3.0,
       basis=EnergyBasis.GIBBS,
       rmsd_tol=0.3,
       output=Path("ligands_gibbs_top.sdf"),
       overwrite=True,
   )

When ranking with ``basis=EnergyBasis.GIBBS``, Auto3D enforces a uniform
``temperature_k`` within each molecule group (because :math:`G(T) = H(T) - T S(T)`
cannot be compared across mixed temperatures) and stamps canonical
``g_rel_kcal_mol`` values computed from exact Hartree differences.
