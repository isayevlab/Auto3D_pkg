Architecture Overview
=====================

Auto3D 4.0 is structured as a strict, acyclic 7-layer dependency graph
(``L0``–``L6``) designed for fast startup, static type safety, pluggable
scientific backends, and deterministic multiprocessing.

Seven-Layer Acyclic DAG
-----------------------

Dependencies flow strictly downward from ``L6`` to ``L0``—no lower layer ever
imports a higher layer:

.. code-block:: text

   L6  Auto3D.cli             Typer CLI, Rich Live dashboard, inspect, optional Textual TUI
         │
   L5  Auto3D.api             Public Python workflows + Auto3D / Auto3D.plugins / Auto3D.ase
         │
   L4  Auto3D.orchestration   ChunkPlanner, InProcessExecutor, MultiprocessExecutor, WorkerSupervisor
         │
   L3  Auto3D.engines         Potentials, Batch FIRE opt, Isomers/Tautomers, Native Thermo
         │
   L2  Auto3D.domain          RDKit stereo, connectivity, filtering, ranking, validation, analysis
         │
   L1  Auto3D.io              MolRecord, typed *Result dataclasses, atomic SDF/SMILES I/O
         │
   L0  Auto3D.foundation      Pydantic configs, CODATA constants, PropertyKey, EventBus, Registry

.. list-table::
   :header-rows: 1
   :widths: 10 24 66

   * - Layer
     - Package
     - Responsibilities & Import Guarantees
   * - ``L0``
     - ``Auto3D.foundation``
     - Immutable Pydantic v2 configs, CODATA 2018 constants, ``PropertyKey`` /
       ``EnergyBasis``, typed ``EventBus`` & events, domain exceptions,
       atomic filesystem primitives, stdlib cgroup/host memory probes,
       process lifecycle guards, generic ``Registry``. **Zero RDKit, zero
       PyTorch.**
   * - ``L1``
     - ``Auto3D.io``
     - ``MolRecord``, ID encoding/decoding, frozen ``*Result`` dataclasses with
       Boltzmann/export/Rich/HTML helpers, atomic SDF & SMILES I/O. **Zero
       PyTorch.**
   * - ``L2``
     - ``Auto3D.domain``
     - RDKit chemistry logic: 3D/2D stereochemistry (including P(III)/As(III)),
       tautomer stereo policy, spin multiplicity parity, bond connectivity,
       ETKDGv3 embedding, RMSD deduplication, electronic/Gibbs ranking,
       input validation, and SDF ensemble analysis. **Zero PyTorch.**
   * - ``L3``
     - ``Auto3D.engines``
     - Pluggable compute engines: neural network potentials (AIMNet2 family,
       ANI2x/ANI2xt, custom PyTorch), batched FIRE steppers, RDKit/Omega
       isomer & RDKit/OEChem tautomer backends, and native ASE-free
       thermochemistry (BFGS relaxer, analytic/autograd Hessians, Eckart/Sayvetz
       projection, RRHO/Truhlar/Grimme stat mech) plus optional ASE bridge.
   * - ``L4``
     - ``Auto3D.orchestration``
     - Preflight environment/capability validation, zero-CUDA memory/GPU
       budgeting, isolated chunk planning, in-process & spawned multiprocess
       executors, worker supervision, and atomic output finalization.
   * - ``L5``
     - ``Auto3D.api``
     - Unified user-facing functions (``generate_conformers``,
       ``optimize_geometry``, ``compute_energy``, ``compute_thermo``,
       ``generate_tautomers``, ``select_tautomers``, ``enumerate_tautomers``,
       ``rank_conformers``, ``validate_input``, potential management) exposed
       through lazy facades ``Auto3D``, ``Auto3D.plugins``, and ``Auto3D.ase``.
   * - ``L6``
     - ``Auto3D.cli``
     - Typer commands, stdout reservation (quarantining foreign stdout to
       stderr), ``UiMode`` auto-degradation, Rich Live ``RunDashboard``,
       Unicode Braille molecular renderers, Periodic Table view, and optional
       Textual TUI.

Lazy PEP 562 & Static PEP 561 Boundaries
----------------------------------------

- **Pure-stdlib top-level imports**: importing ``Auto3D``, ``Auto3D.plugins``,
  or ``Auto3D.ase`` executes only standard-library code. Public symbols resolve
  lazily on first attribute access via PEP 562 ``__getattr__`` and cache into
  module globals.
- **Full static typing**: the package ships a PEP 561 ``py.typed`` marker and
  ``if TYPE_CHECKING:`` re-exports in every lazy facade so ``mypy``,
  ``pyright``, and IDE language servers see exact signatures and types without
  runtime import cost.

Zero-Torch & Zero-RDKit Metadata Path
-------------------------------------

Metadata, configuration, plugin discovery, cache status, and CLI shell
tab-completion paths are strictly separated from compute kernels:

- ``auto3d --help``, ``auto3d --version``, ``auto3d doctor``,
  ``auto3d potentials list``, ``auto3d potentials info``,
  ``auto3d plugins``, and all ``auto3d config`` subcommands run **without
  importing PyTorch or RDKit** and without initializing CUDA.
- ``auto3d potentials fetch`` performs warm-cache checks and SHA-256
  verification in pure Python (reading ``model_registry.yaml`` directly) with
  zero PyTorch/CUDA imports; cold AIMNet2 downloads invoke ``aimnet`` (which
  imports PyTorch) and ``ani2x`` downloads via ``torchani``.

``EventBus`` and Telemetry Isolation
------------------------------------

All long-running pipeline stages emit frozen, ``slots=True``, pickle-safe event
dataclasses (:class:`~Auto3D.RunStartedEvent`, :class:`~Auto3D.StageEvent`,
:class:`~Auto3D.ProgressEvent`, :class:`~Auto3D.ItemProgressEvent`,
:class:`~Auto3D.WorkerStatusEvent`, :class:`~Auto3D.AdvisoryEvent`). In
multiprocess runs, worker events stream back over a multiprocessing manager
queue (alongside a bounded worker log queue) to the parent's ``on_event`` sink
(e.g. :meth:`~Auto3D.EventBus.emit` on an :class:`~Auto3D.EventBus`). Every
sink invocation is wrapped in exception isolation so downstream UI/logging
failures can never disrupt scientific computation.

Process Lifecycle and Filesystem Safety
---------------------------------------

- **Zero CUDA initialization in parent**: GPU availability and free VRAM are
  probed via ``nvidia-smi`` before spawning workers so ``spawn`` child
  processes start with clean CUDA contexts on their assigned devices.
- **No orphaned workers**: every spawned child worker calls
  ``exit_when_parent_dies()``, arming Linux ``prctl(PR_SET_PDEATHSIG, SIGTERM)``
  alongside a cross-platform parent-process watchdog thread.
- **Graceful ``SIGTERM`` shutdown**: ``sigterm_raises()`` installs a ``SIGTERM``
  handler on the main thread when ``SIGTERM`` is at its default disposition
  (``signal.SIG_DFL``), translating ``SIGTERM`` into ``SystemExit(143)`` so
  ``finally`` cleanup blocks and worker teardown execute cleanly under
  SLURM/PBS preemption.
- **Atomic writes & isolated workspaces**: every SDF, config, CSV, archive, and
  schema output is written via temporary files in the target directory and
  atomically renamed; file pipelines claim a provably fresh ``job_dir`` via
  exclusive ``mkdir()`` and never modify paths outside it.
