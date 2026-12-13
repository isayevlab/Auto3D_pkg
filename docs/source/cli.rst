CLI Reference
=============

Auto3D provides a modern command-line interface built with `Typer <https://typer.tiangolo.com/>`_
and `Rich <https://rich.readthedocs.io/>`_ for beautiful terminal output.

Quick Start
-----------

.. code:: console

   # Generate top-5 conformers for each molecule
   auto3d run molecules.smi --k=5

   # Force CPU (GPU is used by default, and a missing GPU is a fatal error)
   auto3d run molecules.smi --k=5 --no-gpu

   # Use a configuration file
   auto3d run molecules.smi -c config.yaml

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
     - Show version and exit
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

Run conformer generation on input molecules.

**Usage:**

.. code:: console

   auto3d run [OPTIONS] INPUT_FILE

**Arguments:**

.. list-table::
   :widths: 20 80
   :header-rows: 1

   * - Argument
     - Description
   * - ``INPUT_FILE``
     - Path to input ``.smi`` or ``.sdf`` file containing molecules (required)

**Options:**

.. list-table::
   :widths: 25 15 60
   :header-rows: 1

   * - Option
     - Default
     - Description
   * - ``--config``, ``-c``
     - None
     - YAML configuration file path
   * - ``--k``
     - None
     - Output top-k conformers per molecule. **Exactly one of**
       ``--k`` **or** ``--window`` **is required** -- giving neither, or
       both, exits 2.
   * - ``--window``
     - None
     - Energy window in kcal/mol (alternative to ``--k``; see above)
   * - ``--engine``
     - AIMNET
     - Optimization engine: ``AIMNET`` (alias for ``aimnet2``), any aimnet
       registry name (``aimnet2``, ``aimnet2-2025``, ``aimnet2-nse``,
       ``aimnet2-pd``, ...), ``ANI2x``, ``ANI2xt``, or a path to a custom model
   * - ``--gpu`` / ``--no-gpu``
     - ``--gpu``
     - Enable/disable GPU acceleration. GPU is on by default, and requesting
       it with no visible CUDA device is **fatal, not a silent fallback**
       (exit 4) -- pass ``--no-gpu`` on a CPU-only machine.
   * - ``--gpu-idx``
     - 0
     - GPU index(es), e.g., ``0`` or ``0,1,2``
   * - ``--verbose``, ``-v``
     - 0
     - Increase verbosity level
   * - ``--quiet``, ``-q``
     - False
     - Suppress non-error output
   * - ``--json``
     - False
     - Output results as JSON on stdout (nothing else is written there)
   * - ``--job-name``
     - timestamp
     - Name for the output folder. The job directory is
       ``<input_stem>_<job-name>``, so the default gives
       ``molecules_20260102-143052-123456/``.
   * - ``--enumerate-tautomer`` / ``--no-``
     - ``--no-enumerate-tautomer``
     - Enumerate tautomers before generating conformers
   * - ``--tauto-engine``
     - ``rdkit``
     - Tautomer enumeration engine: ``rdkit`` or ``oechem``
   * - ``--isomer-engine``
     - ``rdkit``
     - 3D isomer engine: ``rdkit`` or ``omega`` (needs OpenEye)
   * - ``--enumerate-isomers`` / ``--no-``
     - ``--enumerate-isomers``
     - Enumerate cis/trans and R/S isomers
   * - ``--max-confs``
     - auto
     - Max conformers per molecule. The default is
       ``min(max(1, 16 if num_heavy >= 2 else 1, num_heavy, 2*8.481*n_rot**1.642), 1000)``:
       the fitted rotatable-bond term of Chan, Morris and Hutchison (2021),
       Auto3D's factor of 2, and a minimum of 16 for any molecule with two or
       more heavy atoms.
   * - ``--threshold``
     - 0.3
     - RMSD threshold for duplicate removal (Angstrom)
   * - ``--isomer-threads``
     - 4
     - CPU threads used for isomer generation
   * - ``--opt-steps``
     - 2000
     - Max optimization steps per structure
   * - ``--opt-tol``
     - 0.01
     - Max-force convergence threshold (eV/A). This is the CLI spelling of the
       ``convergence_threshold`` config key.
   * - ``--patience``
     - 250
     - Drop a conformer after this many non-improving steps
   * - ``--batchsize-atoms``
     - 1024
     - Atoms per optimization batch, **per GB** of available memory (scaled by
       ``ChunkManager``, clamped at 16,384) -- not an absolute count
   * - ``--memory``
     - auto-detect
     - Memory budget in GB (GPU free memory, or RAM on CPU); also pins the
       batch composition between reruns (usage: *Reproducibility across
       reruns*)
   * - ``--tf32`` / ``--no-tf32``
     - ``--no-tf32``
     - Allow TF32 matmul on Ampere+ GPUs (faster, less precise)
   * - ``--parallel-embedding`` / ``--no-``
     - ``--parallel-embedding``
     - Embed conformers in parallel worker processes (workers scale to cores,
       per RDKit thread). The worker count comes from the ``parallel_workers``
       config-file / Python-API option -- there is no CLI flag for it -- which
       unset resolves to ``min(cores // threads per worker, species, 32)``,
       where threads per worker is ``--isomer-threads``. Runs with fewer species than
       ``parallel_embedding_threshold`` -- counted after stereoisomer
       enumeration and enantiomer removal, not on the input file -- stay serial
       either way.
   * - ``--save-intermediate``
     - False
     - Keep all intermediate metadata files. Sets ``Auto3DOptions.verbose``
       -- note this is a *different* knob from ``-v/--verbose``, which
       controls logging.

**Examples:**

.. code:: console

   # Basic usage with top-3 conformers
   auto3d run molecules.smi --k=3

   # Use energy window instead of k
   auto3d run molecules.smi --window=5.0

   # Enable GPU with specific device
   auto3d run molecules.smi --k=1 --gpu --gpu-idx=0

   # Use multiple GPUs
   auto3d run molecules.smi --k=1 --gpu --gpu-idx="0,1,2"

   # Use ANI2x engine
   auto3d run molecules.smi --k=1 --engine=ANI2x

   # JSON output for scripting
   auto3d run molecules.smi --k=1 --json

   # With configuration file
   auto3d run molecules.smi -c config.yaml --k=5

auto3d validate
~~~~~~~~~~~~~~~

Validate input SMILES/SDF file without running optimization.

**Usage:**

.. code:: console

   auto3d validate INPUT_FILE [--json]

**Arguments:**

.. list-table::
   :widths: 20 80
   :header-rows: 1

   * - Argument
     - Description
   * - ``INPUT_FILE``
     - Path to input file to validate (required)
   * - ``--json``
     - Emit the result as a JSON document instead of a table

**Examples:**

.. code:: console

   # Validate a SMILES file
   auto3d validate molecules.smi

   # Validate an SDF file
   auto3d validate conformers.sdf

   # Machine-readable result (exit 0 clean, 2 with findings)
   auto3d validate molecules.smi --json

This command checks:

- File format is ``.smi`` or ``.sdf``
- Each SMILES/SDF record parses successfully with RDKit

The ``--json`` document reports ``success``, ``format``, ``molecules``,
``valid_molecules`` and an ``errors`` list of ``{line, content, error}``. The
table shown to a human lists the first ten problems; the JSON lists all of
them.

Property commands
~~~~~~~~~~~~~~~~~

These wrap the corresponding Python API functions so single-point energy,
geometry optimization, thermochemistry, and tautomer ranking are first-class CLI
operations (not Python-only). Each takes an input file (validated for existence),
shares ``--engine``, ``--gpu/--no-gpu``, ``--gpu-idx``, ``-o/--output``,
``-f/--force``, ``-v/--verbose``, and ``--json``, writes an SDF, and prints
its path. Three asymmetries are worth knowing: ``--tf32/--no-tf32`` exists
on ``energy``/``optimize``/``thermo`` but not ``tautomers``; ``--gpu-idx``
takes a single ``int`` on those three but a string like ``"0,1"`` on
``tautomers`` (as on ``run``); and ``optimize`` additionally accepts
``--patience`` and ``--batchsize-atoms``, while ``thermo``'s
``--temperature`` has a ``-T`` short form and also accepts
``--low-freq-cutoff`` (quasi-harmonic entropy floor in cm\ :sup:`-1`, default
``100.0``; pass ``0`` for plain RRHO, leaving ``ZPE_hartree`` and vibrational
enthalpy unfloored) and ``--relative-gibbs`` (write ``G_rel(kcal/mol)``
relative to each molecule's lowest-*G* conformer). The
``--json`` document is ``{"success": true, "command": ..., "output_file":
...}``; on failure every ``--json`` command instead emits ``{"success":
false, "error", "error_type", "hint", "exit_code"}`` on stdout, with the
human-readable panel still on stderr.

All four refuse to write over a file that already exists and exit 2, telling
you to pass ``-f/--force``. For ``energy``, ``optimize`` and ``thermo`` the
check is on the *resolved* output path, so the derived default name counts,
not only an explicit ``-o``; ``tautomers`` checks only an explicit ``-o``,
because it derives its own name inside the freshly created job directory,
where nothing of yours can be. ``--force`` does not lift the separate
refusal to write the output over the input file. ``auto3d config init``
refuses an existing file with the same message and the same exit code.

.. code:: console

   # Single-point energy -> writes <input>_<engine>_E.sdf (adds E_hartree)
   auto3d energy molecules.sdf --engine AIMNET

   # Geometry-only optimization of an existing SDF
   auto3d optimize molecules.sdf --opt-tol 0.01 --opt-steps 2000

   # Thermochemistry (enthalpy/entropy/Gibbs) at a temperature; needs the ase extra
   auto3d thermo molecules.sdf --temperature 298.15 --low-freq-cutoff 100.0 --relative-gibbs

   # Enumerate tautomers and keep the most stable ones
   auto3d tautomers molecules.smi --tauto-k 3      # or --tauto-window 2.0

``--engine`` accepts ``AIMNET``, ``ANI2x``, ``ANI2xt``, an aimnet registry name,
or a path to a custom model; known names are offered via shell completion.

Exit codes
~~~~~~~~~~

Every ``auto3d`` command uses the same scheme, and every command reports the
same code for the same condition. In particular the pre-flight commands
(``auto3d validate``, ``auto3d config validate``) return the code the run they
predict would return, so ``auto3d config validate cfg.yaml || exit $?`` is a
faithful gate.

.. list-table::
   :widths: 8 42 50
   :header-rows: 1

   * - Code
     - Meaning
     - Example that produces it
   * - ``0``
     - Success
     - ``auto3d validate molecules.smi`` on a file with no problems
   * - ``1``
     - Generic / unexpected internal error
     - ``auto3d validate broken.smi`` where ``broken.smi`` is not valid UTF-8
   * - ``2``
     - Configuration or input error -- including Click usage errors, which
       Click itself reports as 2
     - ``auto3d config validate cfg.yaml`` for a ``cfg.yaml`` with ``k: 0``;
       ``auto3d config init -o existing.yaml`` without ``--force``;
       ``auto3d validate mols.smi`` with unparseable SMILES in it;
       ``auto3d models info BOGUS``;
       ``auto3d models test ./missing_model.pt`` (non-existent custom model path)
   * - ``3``
     - Missing optional dependency
     - ``auto3d models test ANI2x`` without ``torchani`` installed;
       ``auto3d thermo mols.sdf`` without ``ase`` installed
   * - ``4``
     - GPU/CUDA error
     - ``auto3d models test AIMNET --gpu-idx 99`` on a machine with fewer
       than 100 CUDA devices; any GPU command on a machine with none
   * - ``5``
     - Model error -- failed to load, offline cache miss, or numerically
       unusable (missing local custom model paths exit ``2`` via preflight)
     - ``auto3d models test ./corrupt_model.pt`` (a file that exists but is
       not a loadable model); ``AUTO3D_OFFLINE=1 auto3d models test AIMNET``
       with a cold cache
   * - ``6``
     - Partial success: the run completed, but some input molecules produced
       no output
     - ``auto3d run mols.smi --k 1`` where a molecule yields no conformer
   * - ``7``
     - Optimization error -- no 3D structure converged for any molecule
     - ``auto3d run mols.smi --k 1`` where every chunk fails to produce a
       converged structure (e.g. every input molecule fails geometry
       optimization, or the energy window/top-k filtering removes all
       conformers)
   * - ``130``
     - Interrupted by the user (128 + ``SIGINT``)
     - Ctrl-C during ``auto3d run mols.smi --k 1`` or ``auto3d params.yaml``

Code ``6`` is specific to ``auto3d run`` and to the deprecated
``auto3d <config.yaml>`` form, which report it for the same condition on the
same data. The results summary -- and, with ``--json``, the results document --
is printed *before* the process exits with it, so a caller always learns which
molecules were missing.

Code ``7`` is distinct from ``6``: it fires when ``main()`` raises
``OptimizationError`` instead of returning at all -- no chunk produced any
output file, or none of the chunks that did contains a converged structure --
so no results summary or ``--json`` document exists to print first. It behaves
like any other exception in the ``1``-``5`` range (a panel on stderr, or a JSON
failure document with ``--json``); it simply has its own code instead of
falling into the generic ``1``.

Code ``130`` follows the shell convention for a process terminated by
``SIGINT``. Before exiting, both run entry points print what is known about the
interrupted run -- elapsed time, the counts for the optimizer batch that was in
flight, and the job directory where any partial output was written -- to stderr.
With ``--json``, ``auto3d run`` also emits a structured JSON interruption
document (``{"success": false, "interrupted": true, "exit_code": 130, ...}``)
on stdout so JSON callers still receive parseable output. See
:doc:`migration-3.0` for what changed in 3.0.

auto3d config
~~~~~~~~~~~~~

Configuration file management commands.

auto3d config init
^^^^^^^^^^^^^^^^^^

Generate a configuration file with sensible defaults.

**Usage:**

.. code:: console

   auto3d config init [OPTIONS]

**Options:**

.. list-table::
   :widths: 25 20 55
   :header-rows: 1

   * - Option
     - Default
     - Description
   * - ``--output``, ``-o``
     - auto3d.yaml
     - Output file path
   * - ``--preset``, ``-p``
     - None
     - Configuration preset: ``quick``, ``balanced``, ``thorough``
   * - ``--force``, ``-f``
     - False
     - Overwrite an existing output file. Without it, an existing file is
       refused with exit 2.
   * - ``--verbose``, ``-v``
     - 0
     - Increase logging verbosity

**Presets:**

.. list-table::
   :widths: 15 85
   :header-rows: 1

   * - Preset
     - Description
   * - ``quick``
     - Screening budget: ``k=1``, ``opt_steps=500``, ``patience=100``
   * - ``balanced``
     - Default budget: ``k=5``, ``opt_steps=2000``
   * - ``thorough``
     - Generous budget: ``k=10``, ``opt_steps=5000``

**Examples:**

.. code:: console

   # Generate default config
   auto3d config init

   # Generate config with custom name
   auto3d config init -o my_config.yaml

   # Generate quick preset config
   auto3d config init -p quick -o quick_config.yaml

auto3d config show
^^^^^^^^^^^^^^^^^^

Display configuration with syntax highlighting.

**Usage:**

.. code:: console

   auto3d config show [CONFIG_FILE]

``CONFIG_FILE`` is optional and defaults to ``auto3d.yaml`` in the working
directory.

**Examples:**

.. code:: console

   auto3d config show config.yaml
   auto3d config show               # reads ./auto3d.yaml

auto3d config validate
^^^^^^^^^^^^^^^^^^^^^^

Validate a configuration file without running.

**Usage:**

.. code:: console

   auto3d config validate CONFIG_FILE [--partial | --template]

Use ``--partial`` (or ``--template``) to validate a reusable settings-only YAML
template that omits ``k``/``window`` or leaves ``optimizing_engine`` unset
without triggering default ``AIMNET`` resolution.

**Examples:**

.. code:: console

   auto3d config validate config.yaml
   auto3d config validate settings_template.yaml --partial

auto3d models
~~~~~~~~~~~~~

Neural network model information commands.

auto3d models list
^^^^^^^^^^^^^^^^^^

Show available optimization engines.

**Usage:**

.. code:: console

   auto3d models list

**Output:**

Displays a table with one row per engine and these columns:

- **Engine** -- the name you pass to ``--engine``
- **Networks/step** -- how many networks the engine evaluates per
  optimization step (``ANI2x`` is an 8-model ensemble; everything else is a
  single model). This is a structural count, not a benchmark: no engine
  speed measurement is maintained in this repository.
- **Accuracy** -- what the model is best suited to
- **Status** -- whether the model is available in this install

Supported elements and charge support are *not* columns here; run
``auto3d models info <engine>`` for those.

auto3d models info
^^^^^^^^^^^^^^^^^^

Show detailed information about a specific engine.

**Usage:**

.. code:: console

   auto3d models info ENGINE

**Examples:**

.. code:: console

   # Get AIMNET details
   auto3d models info AIMNET

   # Get ANI2x details
   auto3d models info ANI2x

auto3d models test
^^^^^^^^^^^^^^^^^^

Load an engine and run a single tiny forward pass to confirm it works in the
current environment -- catching a missing ``torchani``, a failed aimnet registry
download, or a broken custom model file up front rather than mid-run.

**Usage:**

.. code:: console

   auto3d models test ENGINE [--gpu/--no-gpu] [--gpu-idx N]

**Examples:**

.. code:: console

   auto3d models test AIMNET            # verify the default engine on GPU
   auto3d models test ANI2x --no-gpu    # verify ANI2x loads/runs on CPU
   auto3d models test ./my_model.pt     # verify a custom NNP file

Exits 0 on success; 2 if the engine name is unrecognized or a custom model path
does not exist, 3 if a dependency is missing (``auto3d models test ANI2x``
without ``torchani``), 4 if ``--gpu-idx`` names a device that does not exist,
and 5 if the model cannot be loaded, fails offline cache preflight, or produces
non-finite output.

Shell Completion
----------------

Enable tab completion for faster command entry.

Installation
~~~~~~~~~~~~

.. code:: console

   # Installs for the shell you are currently running -- it takes no
   # shell argument, and passing one is an error.
   auto3d --install-completion

   # Then reload the rc file for your shell, e.g.
   source ~/.bashrc   # bash
   source ~/.zshrc    # zsh

Usage
~~~~~

After installation, press ``Tab`` to complete:

- Command names (``run``, ``config``, ``models``, ``validate``, ``energy``,
  ``optimize``, ``thermo``, ``tautomers``)
- Option names (``--k``, ``--engine``, ``--gpu``)
- File paths

Configuration File Format
-------------------------

Auto3D accepts YAML configuration files. Example:

.. code:: yaml

   # auto3d.yaml
   k: 5                          # Top-k conformers
   optimizing_engine: AIMNET     # NNP model
   use_gpu: true                 # Enable GPU
   gpu_idx: 0                    # GPU device index

   # Optimization settings
   opt_steps: 2000
   convergence_threshold: 0.01
   patience: 250

   # Isomer settings
   enumerate_isomers: true
   enumerate_tautomer: false
   isomer_engine: rdkit

   # Duplicate removal
   threshold: 0.3                # RMSD threshold (Angstrom)

See :doc:`usage` for a complete list of parameters.

Legacy Mode
-----------

For backwards compatibility, the old YAML-only invocation still works, but
it is **deprecated**: it emits a ``DeprecationWarning`` and a visible
warning panel, and will be removed in a future release. The root
``parameters.yaml`` in this repository is the example config for this
deprecated form -- it is the only shape that needs the ``path:`` key.
Prefer ``auto3d run INPUT -c config.yaml``.


.. code:: console

   auto3d parameters.yaml

Where ``parameters.yaml`` contains both the input path and all options:

.. code:: yaml

   path: molecules.smi
   k: 5
   optimizing_engine: AIMNET
   use_gpu: true

Environment Variables
---------------------

.. list-table::
   :widths: 35 65
   :header-rows: 1

   * - Variable
     - Description
   * - ``AUTO3D_COMPILE_MODEL``
     - Set to ``1`` to enable torch.compile() for ANI2xt and eager custom
       NNPs (ignored with a warning for ANI2x)
   * - ``AUTO3D_OFFLINE``
     - Set to ``1`` (or ``true`` / ``yes``) to disable downloading AIMNet2
       weights; fails with exit 5 (``ModelLoadError``) if the requested model
       is not already cached with a valid SHA-256 checksum
   * - ``AUTO3D_PROGRESS``
     - Set to ``off`` to disable worker ``tqdm`` progress bars and the CLI
       live progress panel (live progress is also automatically disabled when
       stderr is not a TTY)
   * - ``AIMNET_CACHE_DIR``
     - Override the AIMNet2 model download cache (default: ``~/.cache/aimnet``)
   * - ``OE_LICENSE``
     - Path to OpenEye license file (for Omega isomer engine)
   * - ``CUDA_VISIBLE_DEVICES``
     - Control which GPUs are visible to Auto3D

Examples
--------

Batch Processing
~~~~~~~~~~~~~~~~

.. code:: console

   # Process multiple files
   for f in *.smi; do
       auto3d run "$f" --k=1 --gpu
   done

   # Parallel processing with GNU parallel
   parallel auto3d run {} --k=1 --gpu ::: *.smi

HPC Job Script
~~~~~~~~~~~~~~

Example SLURM script:

.. code:: bash

   #!/bin/bash
   #SBATCH --job-name=auto3d
   #SBATCH --gpus=1
   #SBATCH --time=04:00:00
   #SBATCH --mem=32G

   module load cuda/12.8
   conda activate auto3d

   auto3d run molecules.smi --k=5 --gpu --engine=AIMNET

Pipeline Integration
~~~~~~~~~~~~~~~~~~~~

.. code:: console

   # Validate before processing
   auto3d validate input.smi && auto3d run input.smi --k=5 --gpu

   # JSON output for downstream processing
   auto3d run input.smi --k=1 --json > results.json

   # ... or straight into a parser: stdout carries the document and nothing
   # else, on success and on failure. Third-party libraries that print to
   # stdout (the aimnet/warp device banner, for instance) are routed to
   # stderr, and diagnostics stay there too.
   auto3d run input.smi --k=1 --json | jq -e .success
