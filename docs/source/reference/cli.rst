CLI Reference
=============

Invoke Auto3D from the command line as ``auto3d`` or via Python's module entry
point ``python -m Auto3D``. Every metadata, configuration, plugin, and
diagnostic command runs without importing PyTorch or RDKit. For the live Rich
run dashboard, ``auto3d inspect`` walkthrough, and the optional 4-tab Textual
workbench, see :doc:`tui`.

.. code-block:: console

   auto3d --version    # or auto3d -V
   auto3d --help
   python -m Auto3D --help

Command Overview
----------------

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Command
     - Description
   * - ``auto3d run``
     - Generate low-energy 3D conformers from ``.smi``/``.sdf``, stdin (``-``),
       or ``-s/--smiles``.
   * - ``auto3d energy``
     - Compute single-point electronic energies (Hartree) for 3D SDF structures.
   * - ``auto3d optimize``
     - Geometry-optimize 3D SDF structures without conformer enumeration.
   * - ``auto3d thermo``
     - Compute ideal-gas RRHO/qRRHO thermochemistry (ZPE, H, S, G) for 3D SDF
       structures.
   * - ``auto3d tautomers generate``
     - Enumerate tautomers, generate 3D conformers, and select top tautomers.
   * - ``auto3d tautomers select``
     - Select lowest-energy distinct tautomers from an existing 3D SDF
       (``electronic`` or ``gibbs``).
   * - ``auto3d tautomers enumerate``
     - Enumerate 2D tautomers (zero PyTorch) to table, ``.smi``, stdout, or JSON.
   * - ``auto3d inspect``
     - Analyze conformer ensembles, Boltzmann weights, :math:`N_{\text{eff}}`,
       2D structures, and exports.
   * - ``auto3d validate``
     - Validate ``.smi``/``.sdf`` (or stdin ``-``) with optional potential and
       3D checks.
   * - ``auto3d tui``
     - Launch the optional 4-tab interactive Textual TUI (requires ``Auto3D[tui]``).
   * - ``auto3d doctor``
     - Inspect Python, hardware, packages, potential caches, plugins, and env
       vars (zero torch/RDKit).
   * - ``auto3d potentials list``
     - List featured (or ``--all``) potentials, capabilities, dependencies, and
       cache readiness.
   * - ``auto3d potentials info``
     - Show detailed capabilities, cache path, notes, and ``--periodic-table``
       coverage.
   * - ``auto3d potentials fetch``
     - Verify cached weights (zero PyTorch/CUDA on warm caches) and download
       missing artifacts via ``aimnet`` / ``torchani``.
   * - ``auto3d potentials test``
     - Run a single-methane energy and force smoke test on a potential or custom
       model path.
   * - ``auto3d plugins [list]``
     - List built-in backends and installed plugins across all 5 entry-point
       groups.
   * - ``auto3d config init``
     - Write a schema-valid YAML or JSON configuration from a preset.
   * - ``auto3d config show``
     - Syntax-highlight a config file, preset, or ``--resolved`` defaults.
   * - ``auto3d config validate``
     - Validate a YAML/JSON/TOML config file and registered backends (zero
       torch/RDKit).
   * - ``auto3d config schema``
     - Emit the full JSON Schema for :class:`~Auto3D.Auto3DConfig`.

Standard Streams (``-`` / ``-o -``) and ``--set`` Overrides
-----------------------------------------------------------

**Standard-stream piping**

- Pass ``-`` as ``INPUT_FILE`` on ``run``, ``energy``, ``optimize``,
  ``thermo``, ``tautomers {generate,select,enumerate}``, ``inspect``, and
  ``validate`` to read from ``stdin`` (auto-detecting SDF vs. SMILES where
  applicable).
- Pass ``-o -`` / ``--output -`` on workflow commands to write SDF (or SMILES
  for ``tautomers enumerate``) directly to ``stdout``. Third-party import
  banners are quarantined to ``stderr`` so piped streams stay clean.
- ``-o -`` and ``--json`` are mutually exclusive (both target ``stdout``).

**Dotted configuration overrides (``--set``)**

On ``auto3d run`` and ``auto3d tautomers generate``, pass repeatable
``--set section.key=value`` options to override any field in
:class:`~Auto3D.Auto3DConfig`. Values are parsed with a strict YAML loader that
keeps ``on``/``off``/``yes``/``no`` and date-like strings as strings (only
``true``/``false`` parse as booleans). Precedence is
``defaults / --preset / --config < --set (in order) < explicit CLI flags``:

.. code-block:: console

   auto3d run library.smi \
       --preset balanced \
       --set optimization.options.preset=bitzek2006 \
       --set isomers.embed_timeout_s=120 \
       --set compute.deterministic=true

Core Workflow Commands
----------------------

``auto3d run``
~~~~~~~~~~~~~~

Generate low-energy 3D conformers from ``INPUT_FILE`` (``.smi``, ``.sdf``, or
``-``) or repeatable ``-s/--smiles``.

.. list-table::
   :header-rows: 1
   :widths: 34 18 48

   * - Option
     - Default
     - Description
   * - ``INPUT_FILE``
     - *optional*
     - Input ``.smi``/``.sdf`` file or ``-`` for stdin (omit if using ``-s``).
   * - ``-s``, ``--smiles TEXT``
     - *none*
     - Inline SMILES string (repeatable; mutually exclusive with ``INPUT_FILE``).
   * - ``-c``, ``--config PATH``
     - *none*
     - Config file (``.yaml``, ``.yml``, ``.json``, or ``.toml``).
   * - ``--preset quick|balanced|thorough``
     - *none*
     - Named preset (mutually exclusive with ``--config``).
   * - ``--set KEY=VAL``
     - *none*
     - Dotted YAML override on ``Auto3DConfig`` (repeatable).
   * - ``-o``, ``--output PATH``
     - *derived*
     - Output SDF path, or ``-`` for stdout SDF.
   * - ``-f``, ``--force``
     - ``False``
     - Overwrite an existing output file.
   * - ``--job-name TEXT``
     - *timestamp*
     - Custom suffix for the isolated job directory.
   * - ``--keep-intermediates / --no-keep-intermediates``
     - ``False``
     - Archive chunk intermediates to ``intermediates.tar.gz``.
   * - ``-k``, ``--top-k INT``
     - ``1``
     - Keep top-*k* lowest-energy conformers per molecule.
   * - ``-w``, ``--window FLOAT``
     - *none*
     - Energy window in kcal/mol (mutually exclusive with ``--top-k``).
   * - ``--rmsd-tol FLOAT``
     - ``0.3``
     - Heavy-atom RMSD deduplication threshold (Å).
   * - ``-p``, ``--potential TEXT``
     - ``aimnet2``
     - Potential name or custom PyTorch model file path.
   * - ``-d``, ``--device TEXT``
     - ``auto``
     - ``auto``, ``cpu``, ``cuda``, ``cuda:N``, or comma-separated ``cuda:0,cuda:1``.
   * - ``--memory-gb INT``
     - *auto*
     - Explicit memory budget in GB.
   * - ``--batch-atoms INT``
     - *auto*
     - Absolute maximum atoms per optimization batch.
   * - ``--batch-atoms-per-gb INT``
     - ``1024``
     - Atom batch scaling factor per GB of memory.
   * - ``--execution auto|inprocess|multiprocess``
     - ``auto``
     - Pipeline execution mode.
   * - ``--compile / --no-compile``
     - ``False``
     - Enable ``torch.compile`` where supported.
   * - ``--allow-tf32 / --no-allow-tf32``
     - ``False``
     - Allow TF32 matrix math on Ampere+ GPUs.
   * - ``--multiplicity INT``
     - *auto*
     - Override spin multiplicity (:math:`2S + 1 \ge 1`) for all inputs.
   * - ``--offline``
     - ``False`` (or ``AUTO3D_OFFLINE``)
     - Disable network downloads; require verified local cache (enabled by
       default when ``AUTO3D_OFFLINE=1``).
   * - ``--isomer-backend TEXT``
     - ``rdkit``
     - 3D isomer/conformer backend (``rdkit``, ``omega``, or plugin).
   * - ``--enumerate-stereo / --no-enumerate-stereo``
     - ``True``
     - Enumerate unspecified R/S and E/Z stereocenters.
   * - ``--max-conformers INT``
     - *auto*
     - Maximum initial conformers per stereoisomer.
   * - ``--isomer-threads INT``
     - ``4``
     - CPU threads for conformer embedding.
   * - ``--parallel-embedding auto|on|off``
     - ``auto``
     - Parallel conformer embedding policy.
   * - ``--enumerate-tautomers / --no-enumerate-tautomers``
     - ``False``
     - Enumerate tautomers before conformer generation.
   * - ``--tautomer-backend TEXT``
     - ``rdkit``
     - Tautomer backend (``rdkit``, ``oechem``, or plugin).
   * - ``--optimizer TEXT``
     - ``fire``
     - Registered geometry step optimizer.
   * - ``--force-tol FLOAT``
     - ``0.01``
     - Max-force convergence threshold (eV/Å).
   * - ``--max-steps INT``
     - ``2000``
     - Maximum optimization steps per conformer.
   * - ``--patience N|off``
     - ``250``
     - Drop oscillating conformers after *N* non-improving steps, or ``off``/``0``.
   * - ``--progress auto|on|off``
     - ``auto``
     - Progress display mode.
   * - ``--json`` / ``-v`` / ``-q``
     - ``False``
     - Emit strict JSON / verbose logs & tracebacks / quiet mode.

``auto3d energy``
~~~~~~~~~~~~~~~~~

Compute single-point electronic energies (Hartree, energy-only forward pass)
for a 3D ``.sdf`` file or ``-`` stdin.

.. list-table::
   :header-rows: 1
   :widths: 34 18 48

   * - Option
     - Default
     - Description
   * - ``INPUT_FILE``
     - *required*
     - Input 3D ``.sdf`` file or ``-`` for stdin.
   * - ``-o``, ``--output PATH``
     - ``<stem>_<pot>_E.sdf``
     - Output SDF path or ``-`` for stdout SDF.
   * - ``-f``, ``--force``
     - ``False``
     - Overwrite existing output file.
   * - ``-p``, ``--potential TEXT``
     - ``aimnet2``
     - Potential name or custom model path.
   * - ``-d``, ``--device TEXT``
     - ``auto``
     - ``auto``, ``cpu``, ``cuda``, or ``cuda:N``.
   * - ``--batch-atoms INT``
     - ``1024``
     - Maximum atoms per evaluation batch.
   * - ``--multiplicity INT``
     - *auto*
     - Override spin multiplicity for all structures.
   * - ``--compile / --no-compile``
     - ``False``
     - Enable ``torch.compile`` where supported.
   * - ``--allow-tf32 / --no-allow-tf32``
     - ``False``
     - Allow TF32 math on Ampere+ GPUs.
   * - ``--offline``
     - ``False`` (or ``AUTO3D_OFFLINE``)
     - Require verified local cache (enabled by default when
       ``AUTO3D_OFFLINE=1``).
   * - ``--progress`` / ``--json`` / ``-v`` / ``-q``
     - ``auto`` / ``False``
     - Display and diagnostics options.

``auto3d optimize``
~~~~~~~~~~~~~~~~~~~

Batched geometry optimization for 3D ``.sdf`` structures without conformer
enumeration. Accepts the same I/O, potential, device, and diagnostic flags as
``auto3d energy`` (default output ``<stem>_<pot>_opt.sdf``) plus:

.. list-table::
   :header-rows: 1
   :widths: 34 18 48

   * - Option
     - Default
     - Description
   * - ``--optimizer TEXT``
     - ``fire``
     - Registered geometry step optimizer.
   * - ``--force-tol FLOAT``
     - ``0.01``
     - Max-force convergence threshold (eV/Å).
   * - ``--max-steps INT``
     - ``2000``
     - Maximum optimization steps per structure.
   * - ``--patience N|off``
     - ``250``
     - Oscillation-drop patience or ``off``/``0`` to disable.

``auto3d thermo``
~~~~~~~~~~~~~~~~~

Compute ideal-gas RRHO/qRRHO thermochemistry (ZPE, H, S, G) for 3D ``.sdf``
structures (default output ``<stem>_<pot>_G.sdf``).

.. list-table::
   :header-rows: 1
   :widths: 34 18 48

   * - Option
     - Default
     - Description
   * - ``INPUT_FILE``
     - *required*
     - Input 3D ``.sdf`` file or ``-`` for stdin.
   * - ``-o``, ``--output PATH`` / ``-f``, ``--force``
     - *derived* / ``False``
     - Output SDF path (or ``-``) and overwrite flag.
   * - ``-p``, ``--potential TEXT`` / ``-d``, ``--device TEXT``
     - ``aimnet2`` / ``auto``
     - Potential and compute device.
   * - ``--model MODEL``
     - ``truhlar``
     - Registered thermo model (``truhlar``, ``grimme``, ``rrho``, or plugin).
   * - ``-T``, ``--temperature FLOAT``
     - ``298.15``
     - Temperature in Kelvin (> 0).
   * - ``-P``, ``--pressure FLOAT``
     - ``101325.0``
     - Pressure in Pascal (> 0; 101325 Pa = 1 atm).
   * - ``--low-freq-cutoff-cm FLOAT``
     - ``100.0``
     - qRRHO low-frequency cutoff (:math:`\text{cm}^{-1}`); ``0`` for plain RRHO.
   * - ``--imag-cutoff-cm FLOAT``
     - ``50.0``
     - Imaginary-mode saddle-point threshold (:math:`\text{cm}^{-1}`).
   * - ``--force-tol FLOAT``
     - ``2e-4``
     - Stationary-point relaxation force threshold (eV/Å).
   * - ``--max-steps INT``
     - ``2000``
     - Maximum stationary-point relaxation steps per structure.
   * - ``--no-relax``
     - ``False``
     - Skip relaxation (``NoOpRelaxer``) and compute Hessian at input coordinates.
   * - ``--relaxer native|ase``
     - ``native``
     - Single-molecule BFGS relaxer (``native`` is ASE-free; ``ase`` requires ``Auto3D[ase]``).
   * - ``--relative-gibbs / --no-relative-gibbs``
     - ``False``
     - Stamp ``g_rel_kcal_mol`` per molecule group.
   * - ``--multiplicity`` / ``--allow-tf32 / --no-allow-tf32`` / ``--offline``
     - *auto* / ``False``
     - Spin override, TF32 toggle, and offline mode.
   * - ``--progress`` / ``--json`` / ``-v`` / ``-q``
     - ``auto`` / ``False``
     - Display and diagnostics options.

``auto3d tautomers``
~~~~~~~~~~~~~~~~~~~~

- ``auto3d tautomers generate [INPUT_FILE] [-s SMILES]``: enumerates tautomers,
  generates 3D conformers, and selects the top distinct tautomers. Supports all
  ``run`` options *except* ``--enumerate-tautomers / --no-enumerate-tautomers``
  (tautomer enumeration is always enabled), plus ``--conformer-k`` to control
  conformers retained per tautomer prior to tautomer ranking (where
  ``-k/--top-k`` and ``-w/--window`` select the final tautomers).
- ``auto3d tautomers select INPUT_FILE``: selects distinct tautomers from an
  existing 3D SDF (or ``-``) with ``-k/--top-k``, ``-w/--window``,
  ``--basis electronic|gibbs``, ``-o/--output``, ``-f/--force``, ``--json``.
- ``auto3d tautomers enumerate [INPUT_FILE] [-s SMILES]``: fast 2D tautomer
  enumeration (zero PyTorch) with ``--tautomer-backend``, ``-o/--output``
  (``.smi`` path or ``-`` for stdout ``SMILES NAME`` lines), ``-f/--force``,
  ``--json``.

Inspection, Validation, TUI, and Diagnostics
--------------------------------------------

``auto3d inspect``
~~~~~~~~~~~~~~~~~~

Inspect SDF conformer ensembles, Boltzmann weights, :math:`N_{\text{eff}}`, 2D
Unicode Braille structures, and exports (see :doc:`tui` for full walkthrough):

.. list-table::
   :header-rows: 1
   :widths: 34 18 48

   * - Option
     - Default
     - Description
   * - ``SDF_FILE``
     - *required*
     - Input 3D ``.sdf`` file or ``-`` for stdin.
   * - ``--mol PATTERN``
     - *all*
     - Exact molecule ID or glob pattern (e.g. ``'mol_*'``).
   * - ``--basis auto|electronic|gibbs``
     - ``auto``
     - Energy basis (``auto`` uses Gibbs when complete at uniform T).
   * - ``--sort energy|boltzmann|fmax|index``
     - ``energy``
     - Conformer ordering within each molecule group.
   * - ``-T``, ``--temperature FLOAT``
     - *dataset / 298.15*
     - Boltzmann temperature in Kelvin.
   * - ``--top N`` / ``--window KCAL`` / ``--boltzmann-cutoff P``
     - *none*
     - Keep top *N*, within *KCAL* kcal/mol, or cumulative Boltzmann weight ≥ *P*.
   * - ``--converged-only`` / ``--exclude-ts`` / ``--exclude-stereo-changed`` / ``--failed-only``
     - ``False``
     - Record status filters.
   * - ``--structure / --no-structure``
     - ``True``
     - Toggle 2D Unicode Braille structure preview in single-molecule view.
   * - ``--export PATH`` / ``-f``, ``--force``
     - *none* / ``False``
     - Atomic export to ``.sdf``, ``.csv``, ``.tsv``, or ``.json``.
   * - ``-i``, ``--interactive``
     - ``False``
     - Open the SDF in the interactive Textual TUI (requires ``Auto3D[tui]``).
   * - ``--json`` / ``-q`` / ``-v``
     - ``False``
     - JSON output and verbosity flags.

``auto3d validate``
~~~~~~~~~~~~~~~~~~~

.. code-block:: console

   auto3d validate INPUT_FILE [-p POTENTIAL] [--require-3d] [--json] [-v] [-q]

Exits ``0`` when valid and ``2`` when validation errors are found.

``auto3d tui`` and ``auto3d doctor``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- ``auto3d tui [PATH] [-v]``: launch the optional 4-tab Textual workbench
  (requires ``Auto3D[tui]``). When ``PATH`` is provided, routes ``.sdf`` files
  to **Inspector** (loading the file directly), ``.smi``/``.smiles`` and
  ``.yaml``/``.yml``/``.json``/``.toml`` files to **Run Builder**,
  ``.log``/``.txt`` files to **Logs**, and job directories to **Logs** (when
  ``Auto3D.log`` is present) or to **Inspector** ready for a file path when
  ``Auto3D.log`` is absent.
- ``auto3d doctor [--json] [-q] [-v]``: zero-torch, zero-RDKit environment,
  GPU, package, weight-cache, plugin, and environment-variable report.

Potentials, Plugins, and Config Commands
----------------------------------------

``auto3d potentials``
~~~~~~~~~~~~~~~~~~~~~

- ``auto3d potentials list [--all] [--json]``: list featured potentials (or all
  AIMNet2 registry variants with ``--all``), capabilities, and cache badges.
- ``auto3d potentials info NAME [--periodic-table] [--json]``: inspect
  capabilities, cache path, notes, and optional 18-column Periodic Table.
- ``auto3d potentials fetch [NAMES...] [--all-featured] [--json]``: verify
  cached weights and download missing artifacts. Warm-cache checks and SHA-256
  verification run with zero PyTorch/CUDA imports; cold AIMNet2 downloads
  invoke ``aimnet`` (which imports PyTorch) and ``ani2x`` downloads via
  ``torchani``.
- ``auto3d potentials test NAME [-d DEVICE] [--dtype float32|float64] [--compile / --no-compile] [--offline] [--json]``:
  run a single-methane energy and force smoke check.

``auto3d plugins``
~~~~~~~~~~~~~~~~~~

.. code-block:: console

   auto3d plugins [--kind all|potentials|optimizers|isomers|tautomers|thermo] [--json]
   auto3d plugins list --kind thermo

``auto3d config``
~~~~~~~~~~~~~~~~~

- ``auto3d config init [PATH] [-o PATH] [-p|--preset quick|balanced|thorough] [--format yaml|json] [-f] [--json]``
  (default preset: ``balanced``)
- ``auto3d config show [PATH] [--preset quick|balanced|thorough] [--resolved] [--json]``
- ``auto3d config validate CONFIG_FILE [--partial | --template] [--json]``
- ``auto3d config schema [-o PATH|-] [-f]`` (writes to ``stdout`` when ``-o``
  is omitted or ``-o -`` is passed)

.. note::

   All CLI subcommands accept ``-q/--quiet`` and ``-v/--verbose`` diagnostic
   flags (except ``auto3d tui``, which accepts ``-v/--verbose``).

RFC-8259 ``--json`` Output Envelopes
------------------------------------

Every ``--json`` command emits strict RFC-8259 JSON (``allow_nan=False``) to
``stdout`` with ``command`` and ``success`` fields, while quarantining foreign
library stdout prints to ``stderr``. ``exit_code`` is always included on error
envelopes as well as workflow, fetch, and validation commands (metadata
commands omit ``exit_code`` on success):

.. code-block:: json

   {
     "command": "run",
     "success": true,
     "exit_code": 0,
     "output_path": "mols_out.sdf",
     "n_molecules": 3,
     "n_conformers": 12,
     "failures": [],
     "elapsed_seconds": 4.21,
     "job_dir": "/path/to/mols_20261214-120000-000000",
     "potential": "aimnet2"
   }

On any error (or ``SIGINT``/``SIGTERM``), ``--json`` emits a structured error
envelope to ``stdout`` with the exact exit code:

.. code-block:: json

   {
     "command": "run",
     "success": false,
     "exit_code": 5,
     "error_type": "PotentialLoadError",
     "error": "Offline mode is active and no verified cached artifact exists for 'aimnet2'...",
     "hint": "Check network connectivity, run 'auto3d potentials fetch aimnet2', ..."
   }

Environment Variables
---------------------

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Variable
     - Effect
   * - ``CUDA_VISIBLE_DEVICES``
     - Restricts visible NVIDIA GPUs; respected by ``nvidia-smi`` VRAM probing
       and PyTorch device ordinals.
   * - ``AIMNET_CACHE_DIR``
     - Overrides the AIMNet2 weight cache directory (default ``~/.cache/aimnet``).
   * - ``TORCHANI_DATA_DIR``
     - Overrides the TorchANI data/weights directory (default
       ``~/.local/share/Torchani``).
   * - ``AUTO3D_PROGRESS``
     - Forces progress display ``on|1|true|yes`` or ``off|0|false|no`` when
       ``--progress auto`` is active.
   * - ``AUTO3D_OFFLINE``
     - Read-only toggle: when set to ``1``, ``true``, ``yes``, or ``on``
       (case-insensitive), enables CLI ``--offline`` by default across
       commands.
   * - ``OE_LICENSE``
     - Path to OpenEye license file required by ``omega`` and ``oechem`` backends.
   * - ``NO_COLOR`` / ``FORCE_COLOR``
     - Disables or forces ANSI color output on Rich consoles.
   * - ``CI`` / ``TERM``
     - ``CI=true|1|yes`` or ``TERM=dumb`` automatically degrades progress to
       ``PLAIN`` mode.

Exit Codes
----------

.. list-table::
   :header-rows: 1
   :widths: 12 28 60

   * - Code
     - Constant
     - Meaning
   * - ``0``
     - ``EXIT_SUCCESS``
     - Completed cleanly with zero failures.
   * - ``1``
     - ``EXIT_ERROR``
     - Unexpected / unhandled internal error.
   * - ``2``
     - ``EXIT_CONFIG``
     - Invalid config, input validation failure, existing output without
       ``--force``, or unsupported file format.
   * - ``3``
     - ``EXIT_DEPENDENCY``
     - Missing required/optional dependency (or unsupported Python version for
       ``aimnet``).
   * - ``4``
     - ``EXIT_GPU``
     - Requested CUDA device unavailable or index out of range.
   * - ``5``
     - ``EXIT_MODEL``
     - Potential load/download/checksum failure or non-finite numerical output.
   * - ``6``
     - ``EXIT_PARTIAL``
     - Partial failure across workflow and ``potentials fetch`` commands
       (some targets succeeded and some failed/skipped), as well as total
       failure in ``auto3d energy``.
   * - ``7``
     - ``EXIT_OPTIMIZATION``
     - ``OptimizationError`` (including CUDA out-of-memory during batch
       optimization) and total workflow failure (0 molecules succeeded) in
       ``run``, ``optimize``, ``thermo``, and ``tautomers generate/select``.
   * - ``130``
     - ``EXIT_INTERRUPTED``
     - Interrupted by ``SIGINT`` (Ctrl-C).
   * - ``143``
     - ``EXIT_TERMINATED``
     - Terminated cleanly by ``SIGTERM`` (e.g. SLURM preemption).
