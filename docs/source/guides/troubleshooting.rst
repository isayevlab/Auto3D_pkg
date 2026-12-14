Troubleshooting
===============

Start every diagnostic check with ``auto3d doctor``—it inspects Python,
hardware, installed packages, potential weight caches, registered plugins, and
environment variables without importing PyTorch or initializing CUDA:

.. code-block:: console

   auto3d doctor

CLI Exit Codes
--------------

Auto3D exits with differentiated status codes so scripts and workflow managers
can distinguish configuration errors, missing extras, GPU errors, model-load
failures, partial batches, and signals:

.. list-table::
   :header-rows: 1
   :widths: 10 26 64

   * - Code
     - Category
     - Cause & Action
   * - ``0``
     - Success
     - Command completed with zero failures.
   * - ``1``
     - Unexpected error
     - Unhandled internal error; rerun with ``-v/--verbose`` for a full
       traceback.
   * - ``2``
     - Configuration / Input / Format
     - :class:`~Auto3D.ConfigurationError`, :class:`~Auto3D.InputValidationError`,
       :class:`~Auto3D.OutputExistsError`, or :class:`~Auto3D.FileFormatError`.
       Run ``auto3d validate <file>``, ``auto3d config validate <cfg>``, or pass
       ``-f/--force`` when overwriting an existing output file.
   * - ``3``
     - Missing dependency
     - :class:`~Auto3D.DependencyError` (for example ``aimnet``, ``torchani``,
       ``ase``, ``textual``, or ``openeye`` not installed, or Python >= 3.15
       with ``aimnet``). Follow the printed install hint.
   * - ``4``
     - GPU / CUDA error
     - :class:`~Auto3D.GPUError` (no CUDA device available, or requested
       ``cuda:N`` index out of range). Pass ``--device cpu`` or verify
       ``CUDA_VISIBLE_DEVICES`` with ``auto3d doctor``.
   * - ``5``
     - Potential / Numerical error
     - :class:`~Auto3D.PotentialError`, :class:`~Auto3D.PotentialLoadError`, or
       :class:`~Auto3D.NumericalError` (offline cache miss, checksum mismatch,
       custom model contract error, or NaN/Inf energies/forces).
   * - ``6``
     - Partial completion
     - Some molecules succeeded and some failed or were skipped. Inspect
       ``failures`` in ``--json`` output or run ``auto3d inspect <out.sdf>
       --failed-only``.
   * - ``7``
     - Optimization failure
     - All molecules failed to converge or produce valid structures
       (:class:`~Auto3D.OptimizationError`).
   * - ``130``
     - Interrupted (``SIGINT``)
     - Stopped via Ctrl-C.
   * - ``143``
     - Terminated (``SIGTERM``)
     - Stopped cleanly by scheduler preemption (e.g. SLURM ``--signal``).

Out-of-Memory (OOM) Tuning
--------------------------

**CUDA out of memory**

Reduce the atom batch size or explicit memory budget:

.. code-block:: console

   # Cap absolute atoms per forward/backward pass
   auto3d run molecules.smi -k 3 --batch-atoms 2048

   # Or lower the per-GB scaling factor / explicit memory budget
   auto3d run molecules.smi -k 3 --batch-atoms-per-gb 512 --memory-gb 8

**Host / cgroup RAM exhaustion**

On container or cluster nodes with tight CPU RAM limits, check what Auto3D
detects with ``auto3d doctor``, and reduce ``compute.molecules_per_gb`` (default
``42``) or ``isomers.max_conformers`` if needed:

.. code-block:: console

   auto3d run library.smi -k 1 --set compute.molecules_per_gb=20 --max-conformers 50

Offline Cache Misses and Checksum Errors
----------------------------------------

If ``--offline`` exits with code ``5`` (:class:`~Auto3D.PotentialLoadError`):

1. Check cache readiness without touching the network:

   .. code-block:: console

      auto3d potentials info aimnet2
      auto3d doctor

2. Verify ``AIMNET_CACHE_DIR`` (default ``~/.cache/aimnet``) or
   ``TORCHANI_DATA_DIR`` points to the directory populated on your login node.
3. On a connected node, download and SHA-256 verify weights:

   .. code-block:: console

      auto3d potentials fetch aimnet2
      # or prefetch every available featured potential:
      auto3d potentials fetch --all-featured

4. If a cached file was partially written and fails SHA-256 verification, remove
   the corrupted file in ``AIMNET_CACHE_DIR`` and rerun ``auto3d potentials
   fetch <name>``.

Custom Potential Validation Errors
----------------------------------

Run ``auto3d potentials test ./my_model.pt --device cpu`` first. Common causes
of :class:`~Auto3D.PotentialLoadError`:

- **Missing ``coord_pad`` / ``species_pad``**: set both attributes in
  ``__init__`` and include ``__constants__ = ["coord_pad", "species_pad"]``
  when scripting with ``torch.jit.script``.
- **Swapped ``forward`` argument order**: Auto3D calls
  ``forward(coords, species, charges)`` (coordinates first, species second,
  charges third).
- **Wrong output shape**: ``forward`` must return a 1-D tensor of shape
  ``(batch_size,)`` in eV.
- **Directory or shadowing path**: pass an explicit file path such as
  ``./my_model.pt`` (never a directory).

RDKit Stereochemistry and Embedding Issues
------------------------------------------

**Input molecules fail validation or drop during ranking**

- Run ``auto3d validate input.smi -p <potential>`` to identify invalid SMILES,
  duplicate IDs, dummy atoms (``*``), unsupported elements, or unsupported
  charges/radicals before running.
- For 3D workflows (``energy``, ``optimize``, ``thermo``), run
  ``auto3d validate input.sdf -p <potential> --require-3d`` to catch missing 3D
  conformers or implicit hydrogens.

**Stereochemistry changed during optimization (``stereo_changed=true``)**

- Strained rings, crowded chiral centers, or poorly embedded initial geometries
  can invert during optimization. Auto3D flags these conformers with
  ``stereo_changed=true`` and drops them during ranking.
- Increase conformational sampling (``--max-conformers``), tighten
  ``--force-tol``, or inspect flagged conformers with
  ``auto3d inspect out.sdf --failed-only``.

**Slow or timing-out ETKDG embedding on macrocycles**

- Raise ``isomers.embed_timeout_s`` (default ``60`` seconds) or cap
  ``isomers.max_conformers`` via ``--set isomers.embed_timeout_s=180``.
- If OpenEye Toolkits are available, ``--isomer-backend omega --set
  isomers.options.omega_mode=macrocycle`` provides dedicated macrocycle
  sampling.

**``auto3d thermo`` reports imaginary modes or non-convergence**

- If structures stopped near the default conformer tolerance (``0.01`` eV/Å)
  and struggle to reach the stationary-point threshold (``2e-4`` eV/Å),
  increase ``--max-steps`` (for example ``--max-steps 5000``).
- Soft numerical imaginary modes below ``--imag-cutoff-cm`` (default ``50.0``
  :math:`\text{cm}^{-1}`) are automatically inverted to :math:`|\nu|`. Modes
  with :math:`|\nu| \ge \text{imag\_cutoff\_cm}` indicate a genuine saddle
  point (``is_transition_state=true``); perturb along the imaginary mode or
  re-optimize from a tighter geometry if you expected a local minimum.
