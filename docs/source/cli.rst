CLI Reference
=============

Auto3D 4.0 provides a Typer + Rich command-line interface (entry point
``Auto3D.cli.app:app``) aligned 1:1 with :class:`~Auto3D.foundation.config.Auto3DConfig`.

Quick Start
-----------

.. code:: console

   # Generate top-5 conformers per molecule (uses cuda:0 if available, else cpu)
   auto3d run molecules.smi --k 5

   # Force CPU or target specific GPU(s)
   auto3d run molecules.smi --k 5 --device cpu
   auto3d run molecules.smi --k 5 --device cuda:0,cuda:1

   # Use a YAML configuration file
   auto3d config init -p balanced -o auto3d.yaml
   auto3d run molecules.smi -c auto3d.yaml

Global Options
--------------

.. code:: console

   auto3d [OPTIONS] COMMAND [ARGS]...

.. list-table::
   :widths: 25 75
   :header-rows: 1

   * - Option
     - Description
   * - ``--version``, ``-V``
     - Show Auto3D version and exit
   * - ``--install-completion``
     - Install shell completion for the current shell (takes no argument)
   * - ``--show-completion``
     - Show completion script for the current shell
   * - ``--help``
     - Show help message and exit

Commands
--------

auto3d run
~~~~~~~~~~

Generate low-energy 3D conformers from a ``.smi`` or ``.sdf`` file.

**Usage:**

.. code:: console

   auto3d run [OPTIONS] INPUT_FILE

**Options:**

.. list-table::
   :widths: 28 16 56
   :header-rows: 1

   * - Option
     - Default
     - Description
   * - ``-c``, ``--config``
     - None
     - YAML configuration file (validated against ``Auto3DConfig``)
   * - ``-o``, ``--output``
     - derived
     - Output SDF path (default: ``<stem>_<job>/`` + ``<stem>_out.sdf``)
   * - ``--k``
     - None
     - Keep top-k conformers per molecule (**exactly one** of ``--k`` or ``--window`` is required)
   * - ``--window``
     - None
     - Energy window in kcal/mol (mutually exclusive with ``--k``)
   * - ``--rmsd-tol``
     - ``0.3``
     - Heavy-atom RMSD duplicate threshold (Angstrom)
   * - ``--engine``
     - ``aimnet2``
     - Registered potential name (``aimnet2``/``AIMNET``, ``aimnet2-2025``, ``aimnet2-nse``, ``aimnet2-pd``, ``ANI2x``, ``ANI2xt``, plugin) or custom ``.pt`` file path
   * - ``--device``
     - ``auto``
     - Compute device: ``auto`` (``cuda:0`` if available else ``cpu``), ``cpu``, ``cuda``, ``cuda:N``, or comma-separated ``cuda:0,cuda:1`` list. Explicit CUDA requests fail with exit 4 if unavailable.
   * - ``--memory-gb``
     - auto-detect
     - Available memory budget in GB (overrides host/VRAM detection)
   * - ``--batch-atoms-per-gb``
     - ``1024``
     - Atoms per optimization batch per GB of memory (clamped at 16,384)
   * - ``--batch-atoms``
     - None
     - Explicit absolute maximum atoms per optimization batch
   * - ``--allow-tf32`` / ``--no-allow-tf32``
     - ``False``
     - Allow TF32 matmul on Ampere+ GPUs
   * - ``--execution``
     - ``auto``
     - Execution mode: ``auto``, ``inprocess``, or ``multiprocess``
   * - ``--isomer-engine``
     - ``rdkit``
     - 3D isomer backend: ``rdkit`` or ``omega`` (requires OpenEye)
   * - ``--enumerate-isomers`` / ``--no-enumerate-isomers``
     - ``True``
     - Enumerate unspecified cis/trans and R/S stereocenters
   * - ``--max-confs``
     - auto
     - Maximum initial conformers per isomer
   * - ``--isomer-threads``
     - ``4``
     - CPU threads for isomer embedding
   * - ``--parallel-embedding`` / ``--no-parallel-embedding``
     - ``auto``
     - Enable or disable parallel conformer embedding
   * - ``--enumerate-tautomers`` / ``--no-enumerate-tautomers``
     - ``False``
     - Enumerate tautomers before generating conformers
   * - ``--tautomer-engine``
     - ``rdkit``
     - Tautomer backend: ``rdkit`` or ``oechem``
   * - ``--force-tol``
     - ``0.01``
     - Max-force convergence threshold (eV/A)
   * - ``--max-steps``
     - ``2000``
     - Maximum optimization steps per structure
   * - ``--patience``
     - ``250``
     - Drop a conformer after this many non-improving steps
   * - ``--job-name``
     - timestamp
     - Name suffix for the isolated job directory ``<stem>_<job_name>``
   * - ``--keep-intermediates`` / ``--no-keep-intermediates``
     - ``False``
     - Archive intermediate chunk files as ``verbose.tar.gz`` inside the job directory
   * - ``-f``, ``--force``
     - ``False``
     - Overwrite an existing output file (without it, existing outputs exit 2)
   * - ``--offline``
     - ``False``
     - Disable network downloads; require verified cached weights (sets ``AUTO3D_OFFLINE=1``)
   * - ``-v``, ``--verbose``
     - ``False``
     - Enable verbose logging and print tracebacks on error
   * - ``-q``, ``--quiet``
     - ``False``
     - Suppress non-error output
   * - ``--json``
     - ``False``
     - Emit structured JSON output to stdout

**Examples:**

.. code:: console

   auto3d run molecules.smi --k 3
   auto3d run molecules.smi --window 5.0 --engine aimnet2-2025
   auto3d run molecules.smi --k 1 --device cuda:0,cuda:1
   auto3d run molecules.smi --k 1 --engine ANI2xt --device cpu
   auto3d run molecules.smi --k 1 --json > results.json
   auto3d run molecules.smi -c auto3d.yaml --k 5

auto3d energy
~~~~~~~~~~~~~

Compute single-point electronic energies (Hartree) for 3D structures in an SDF
without evaluating forces (writes ``E_hartree`` and ``E_tot``).

.. code:: console

   auto3d energy INPUT_FILE [--engine aimnet2] [--device auto] [--batch-atoms N] \
       [--allow-tf32/--no-allow-tf32] [-o OUTPUT] [-f/--force] [--offline] [--json] [-v] [-q]

auto3d optimize
~~~~~~~~~~~~~~~

Geometry-optimize 3D structures in an SDF in size-homogeneous batches without
conformer enumeration.

.. code:: console

   auto3d optimize INPUT_FILE [--engine aimnet2] [--device auto] \
       [--force-tol 0.01] [--max-steps 2000] [--patience 250] [--batch-atoms N] \
       [--allow-tf32/--no-allow-tf32] [-o OUTPUT] [-f/--force] [--offline] [--json] [-v] [-q]

auto3d thermo
~~~~~~~~~~~~~

Relax structures to stationary points, compute analytic or autograd Hessians,
remove translational/rotational modes via Eckart/Sayvetz projection, and
evaluate native ASE-free ideal-gas RRHO/qRRHO thermochemistry (``ZPE_hartree``,
``H_hartree``, ``S_hartree_per_K``, ``G_hartree``, ``T_K``,
``Thermo_convention``, ``Thermo_failed``, and optional ``G_rel(kcal/mol)``).

.. code:: console

   auto3d thermo INPUT_FILE [--engine aimnet2] [--device auto] \
       [-T/--temperature 298.15] [--thermo-model truhlar|grimme|rrho] \
       [--low-freq-cutoff 100.0] [--relative-gibbs/--no-relative-gibbs] \
       [--force-tol 2e-4] [--max-steps 2000] [--allow-tf32/--no-allow-tf32] \
       [-o OUTPUT] [-f/--force] [--offline] [--json] [-v] [-q]

auto3d tautomers
~~~~~~~~~~~~~~~~

Enumerate tautomers, generate 3D conformers, and select the most stable
distinct tautomers per input molecule (defaults to ``--k 1`` if neither
``--k`` nor ``--window`` is given).

.. code:: console

   auto3d tautomers INPUT_FILE [--engine aimnet2] [--device auto] \
       [--k K | --window W] [--conformer-k 1] \
       [-o OUTPUT] [-f/--force] [--offline] [--json] [-v] [-q]

auto3d validate
~~~~~~~~~~~~~~~

Validate a ``.smi`` or ``.sdf`` input file without running optimization.

.. code:: console

   auto3d validate INPUT_FILE [--json] [-v/--verbose]

Checks file format (``.smi``/``.sdf``), non-emptiness, RDKit parseability,
missing/blank molecule IDs, and duplicate molecule IDs. Exits ``0`` when valid
and ``2`` when issues are found. The ``--json`` payload reports ``success``,
``command``, ``path``, ``file_format``, ``valid``, ``n_records``, and
``issues`` (list of ``{location, content, message}``).

auto3d models
~~~~~~~~~~~~~

Inspect and smoke-test registered neural network potentials (including
third-party ``auto3d.potentials`` entry-point plugins).

- ``auto3d models list [--json] [-v]`` — displays a table with columns
  **Engine**, **Networks/step**, **Charge**, **Spin**, **Status**, and
  **Description**. ``Networks/step`` is a structural count (``ANI2x`` evaluates
  an 8-model ensemble; ``aimnet2`` and ``ANI2xt`` evaluate a single model), not
  a speed benchmark.
- ``auto3d models info ENGINE [--json] [-v]`` — displays capabilities, elements,
  charge/spin/analytic-Hessian support, aliases, references, and notes.
- ``auto3d models test ENGINE [--device auto] [--offline] [--json] [-v]`` —
  preflights, loads ``ENGINE``, and runs a single-methane energy/force check.

.. code:: console

   auto3d models list
   auto3d models info aimnet2-nse
   auto3d models test aimnet2 --device cpu
   auto3d models test ./my_custom_model.pt --device cpu

auto3d config
~~~~~~~~~~~~~

Create, inspect, and validate nested 4.0 YAML configuration files.

- ``auto3d config init [-o auto3d.yaml] [-p quick|balanced|thorough] [-f/--force] [-v]``
  writes a schema-valid YAML config atomically. Presets:
  - ``quick``: ``selection.k=1``, ``optimization.max_steps=500``, ``optimization.patience=100``
  - ``balanced`` (default): ``selection.k=5``, ``optimization.max_steps=2000``
  - ``thorough``: ``selection.k=10``, ``optimization.max_steps=5000``
- ``auto3d config show [CONFIG_FILE] [-v]`` prints ``CONFIG_FILE`` (default
  ``auto3d.yaml``) with YAML syntax highlighting.
- ``auto3d config validate CONFIG_FILE [--partial | --template] [--json] [-v]``
  validates ``CONFIG_FILE`` against ``Auto3DConfig``. Pass ``--partial`` (or
  ``--template``) for reusable templates that omit ``selection.k``/``window``
  or leave the default engine unresolved.

Exit Codes
----------

Every ``auto3d`` command shares one exit-code mapping (defined in
``Auto3D.cli.errors``):

.. list-table::
   :widths: 8 36 56
   :header-rows: 1

   * - Code
     - Meaning
     - Trigger / Example
   * - ``0``
     - Success
     - Command completed with zero failed molecules
   * - ``1``
     - Generic / unexpected internal error
     - Unhandled exception outside ``Auto3DError``
   * - ``2``
     - Configuration, input, format, overwrite, or CLI usage error
     - ``ConfigurationError``, ``InputValidationError``, ``OutputExistsError``, ``FileFormatError``, or Click usage error
   * - ``3``
     - Missing optional dependency
     - ``DependencyError`` (e.g. ``ANI2x`` without ``Auto3D[ani]``, ``aimnet2`` without ``aimnet``)
   * - ``4``
     - GPU / CUDA error
     - ``GPUError`` (e.g. ``--device cuda:99`` or ``--device cuda`` with no visible GPU)
   * - ``5``
     - Model or numerical error
     - ``ModelError``, ``ModelLoadError``, ``NumericalError`` (corrupt weights, ``--offline`` cache miss, NaN/Inf)
   * - ``6``
     - Partial success
     - ``auto3d run`` or ``auto3d tautomers`` finished, but one or more input molecules produced no output (summary/JSON is emitted first)
   * - ``7``
     - Optimization error
     - ``OptimizationError`` (no structure converged for any molecule)
   * - ``130``
     - Interrupted by user (128 + ``SIGINT``)
     - Ctrl-C during execution (prints diagnostics / JSON before exiting)
   * - ``143``
     - Terminated (128 + ``SIGTERM``)
     - Process received ``SIGTERM``

Configuration File Format
-------------------------

Auto3D 4.0 YAML configs mirror ``Auto3DConfig`` directly (unknown keys are
rejected with exit 2):

.. code:: yaml

   engine: aimnet2
   selection:
     k: 5
     window: null
     rmsd_tol: 0.3
   isomers:
     engine: rdkit
     enumerate: true
     max_confs: null
     threads: 4
     omega_mode: classic
     parallel: auto
     parallel_workers: null
     parallel_threshold: 10
   tautomers:
     enumerate: false
     engine: rdkit
     pka_norm: true
   optimization:
     max_steps: 2000
     force_tol: 0.01
     patience: 250
     batch_atoms: null
     optimizer: fire
     fire_preset: auto3d
   compute:
     device: auto
     memory_gb: null
     capacity_per_gb: 42
     batch_atoms_per_gb: 1024
     allow_tf32: false
     compile_model: null
     execution: auto
   job_name: ""
   keep_intermediates: false

Shell Completion
----------------

.. code:: console

   auto3d --install-completion
   source ~/.bashrc   # or ~/.zshrc

Environment Variables
---------------------

.. list-table::
   :widths: 30 70
   :header-rows: 1

   * - Variable
     - Description
   * - ``AIMNET_CACHE_DIR``
     - Override the AIMNet2 weight download cache (default: ``~/.cache/aimnet``)
   * - ``AUTO3D_OFFLINE``
     - Set to ``1`` (or ``true``/``yes``) to forbid AIMNet2 downloads and fail with exit 5 on cache miss
   * - ``AUTO3D_PROGRESS``
     - Set to ``off`` to suppress the CLI live progress panel
   * - ``AUTO3D_COMPILE_MODEL``
     - Set to ``1`` to enable ``torch.compile()`` for supported backends (default off)
   * - ``OE_LICENSE``
     - Path to OpenEye license file for ``omega`` / ``oechem`` backends
   * - ``CUDA_VISIBLE_DEVICES``
     - Restrict visible CUDA devices
