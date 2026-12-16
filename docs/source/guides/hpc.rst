HPC and Large-Scale Execution
=============================

This guide covers multi-GPU execution, cgroup-aware memory planning, air-gapped
compute nodes, SLURM/PBS job templates with ``SIGTERM`` handling, and hardware
tuning for large compound libraries.

Multi-GPU Parallelism
---------------------

For file-based runs (``Path`` inputs in Python or a ``.smi``/``.sdf`` file on
the CLI), pass a comma-separated list of CUDA devices to ``--device`` or a
tuple of ``"cuda:N"`` strings to :class:`~Auto3D.ComputeConfig`:

.. tab-set::

   .. tab-item:: CLI

      .. code-block:: console

         auto3d run library.smi -k 1 --device cuda:0,cuda:1,cuda:2,cuda:3

         # Restrict physical GPUs via CUDA_VISIBLE_DEVICES, then address logical indices:
         CUDA_VISIBLE_DEVICES=2,3 auto3d run library.smi -k 1 --device cuda:0,cuda:1

   .. tab-item:: Python

      .. code-block:: python

         from pathlib import Path
         from Auto3D import Auto3DConfig, ComputeConfig, SelectionConfig, generate_conformers

         if __name__ == "__main__":
             config = Auto3DConfig(
                 potential="aimnet2",
                 selection=SelectionConfig(top_k=1),
                 compute=ComputeConfig(
                     device=("cuda:0", "cuda:1", "cuda:2", "cuda:3"),
                     execution="multiprocess",
                 ),
             )
             result = generate_conformers(Path("library.smi"), config=config)

Auto3D partitions the input round-robin into memory-sized chunks, spawns one
producer worker for conformer embedding and one consumer worker per GPU, and
merges the ranked outputs atomically once all workers finish.

.. note::

   Always guard Python multiprocessing scripts with ``if __name__ == "__main__":``.
   Multi-GPU execution requires file inputs with ``execution="auto"`` or
   ``execution="multiprocess"``; in-memory runs execute on a single device.

Memory Planning and Batch Sizing
--------------------------------

Before spawning workers (and without initializing CUDA in the parent process),
Auto3D probes available memory automatically:

- **Host & container RAM**: reads Linux ``/proc/meminfo``, macOS ``vm_stat``,
  or Windows ``GlobalMemoryStatusEx`` and takes the minimum against Linux
  cgroup v2 (``memory.max`` / ``memory.current``) or cgroup v1
  (``memory.limit_in_bytes``) headroom. This ensures SLURM and container RAM
  limits are respected automatically.
- **GPU VRAM**: queries free memory on each requested GPU via ``nvidia-smi``
  (respecting ``CUDA_VISIBLE_DEVICES``) and uses the minimum across devices
  (falling back to ``1`` GB if ``nvidia-smi`` is unavailable on a GPU run).
- **Chunk & atom batch scaling**:

  - Chunk size defaults to ``chunk_memory_gb * compute.molecules_per_gb``
    (default ``42`` molecules/GB). For auto-detected GPU budgets,
    ``chunk_memory_gb`` is capped by available host/cgroup RAM; an explicit
    ``compute.memory_gb`` overrides this budget directly.
  - Atom batch size scales as
    ``max(batch_atoms_per_gb, min(batch_atoms_per_gb * memory_gb, 16384))``
    (default ``batch_atoms_per_gb=1024`` atoms/GB, capped at ``16384`` atoms /
    ``MAX_SCALED_BATCH_ATOMS``).

Override auto-detected budgets explicitly when tuning for shared nodes or
unusually large molecules:

.. code-block:: python

   from Auto3D import Auto3DConfig, ComputeConfig, OptimizationConfig, SelectionConfig

   # Explicit cluster budget
   cluster_cfg = Auto3DConfig(
       selection=SelectionConfig(top_k=1),
       compute=ComputeConfig(
           device=("cuda:0", "cuda:1", "cuda:2", "cuda:3"),
           memory_gb=64,
           molecules_per_gb=42,
           batch_atoms_per_gb=1024,
       ),
   )

   # Pin an absolute atom batch cap on smaller GPUs
   capped_cfg = Auto3DConfig(
       selection=SelectionConfig(top_k=1),
       optimization=OptimizationConfig(batch_atoms=4096),
       compute=ComputeConfig(device="cuda:0"),
   )

Air-Gapped Compute Nodes (Prefetch & Offline Mode)
--------------------------------------------------

HPC compute nodes typically block outbound internet traffic. Prefetch potential
weights once on a login node onto shared storage, then run compute jobs strictly
offline. ``auto3d potentials fetch`` SHA-256 verifies AIMNet2 weight files,
delegates ``ani2x`` downloads to TorchANI, and uses bundled weights for
``ani2xt``:

.. tab-set::

   .. tab-item:: CLI

      .. code-block:: console

         # 1. Login node (network available, shared filesystem)
         export AIMNET_CACHE_DIR=/shared/cache/aimnet
         auto3d potentials fetch --all-featured
         # Or fetch specific potentials only:
         # auto3d potentials fetch aimnet2 aimnet2-nse aimnet2-pd

         # 2. Compute node (air-gapped)
         export AIMNET_CACHE_DIR=/shared/cache/aimnet
         auto3d run library.smi -k 1 --offline
         # Or enforce offline mode for all CLI commands via environment variable:
         # export AUTO3D_OFFLINE=1

   .. tab-item:: Python

      .. code-block:: python

         from pathlib import Path
         from Auto3D import Auto3DConfig, ComputeConfig, fetch_potential, generate_conformers

         # On login node:
         fetch_potential("aimnet2")

         # On compute node:
         cfg = Auto3DConfig(compute=ComputeConfig(offline=True))
         result = generate_conformers(Path("library.smi"), config=cfg)

Default cache locations are ``~/.cache/aimnet`` (override with
``AIMNET_CACHE_DIR``) and ``~/.local/share/Torchani`` (override with
``TORCHANI_DATA_DIR`` when using ``ani2x`` offline). Note that
``AUTO3D_OFFLINE=1`` is a CLI-only convenience variable; in Python workflows,
pass ``ComputeConfig(offline=True)`` (or ``offline=True``).

SLURM and PBS Job Scripts with ``SIGTERM`` Handling
---------------------------------------------------

Auto3D installs a ``SIGTERM`` handler on the main thread when ``SIGTERM`` is at
its default disposition (``signal.SIG_DFL``), converting it to exit code
``143`` so cleanup blocks run and child workers terminate cleanly without
orphaning GPU processes (via Linux ``prctl(PR_SET_PDEATHSIG, SIGTERM)`` and a
parent-exit watchdog thread). On SLURM, request an early ``SIGTERM`` before
walltime using ``--signal=B:TERM@60``.

Single-GPU SLURM Script
~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   #!/bin/bash
   #SBATCH --job-name=auto3d
   #SBATCH --partition=gpu
   #SBATCH --nodes=1
   #SBATCH --gpus=1
   #SBATCH --cpus-per-task=4
   #SBATCH --mem=32G
   #SBATCH --time=04:00:00
   #SBATCH --signal=B:TERM@60
   #SBATCH --output=auto3d_%j.out
   #SBATCH --error=auto3d_%j.err

   module load cuda/12.8
   conda activate auto3d
   export AIMNET_CACHE_DIR=/shared/cache/aimnet

   auto3d run molecules.smi -k 5 -p aimnet2 --device cuda:0 --offline

Multi-GPU SLURM Script
~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   #!/bin/bash
   #SBATCH --job-name=auto3d_multi
   #SBATCH --partition=gpu
   #SBATCH --nodes=1
   #SBATCH --gpus=4
   #SBATCH --cpus-per-task=16
   #SBATCH --mem=128G
   #SBATCH --time=12:00:00
   #SBATCH --signal=B:TERM@60
   #SBATCH --output=auto3d_%j.out

   module load cuda/12.8
   conda activate auto3d
   export AIMNET_CACHE_DIR=/shared/cache/aimnet

   auto3d run large_library.smi -k 1 -p aimnet2 \
       --device cuda:0,cuda:1,cuda:2,cuda:3 --offline

SLURM Array Job Across Shards
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   #!/bin/bash
   #SBATCH --job-name=auto3d_array
   #SBATCH --partition=gpu
   #SBATCH --array=1-10
   #SBATCH --gpus=1
   #SBATCH --cpus-per-task=4
   #SBATCH --mem=32G
   #SBATCH --time=02:00:00
   #SBATCH --signal=B:TERM@60

   module load cuda/12.8
   conda activate auto3d
   export AIMNET_CACHE_DIR=/shared/cache/aimnet

   INPUT_FILE="batch_${SLURM_ARRAY_TASK_ID}.smi"
   auto3d run "$INPUT_FILE" -k 1 --device cuda:0 --offline \
       -o "batch_${SLURM_ARRAY_TASK_ID}_out.sdf"

PBS / Torque Script
~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   #!/bin/bash
   #PBS -N auto3d
   #PBS -l nodes=1:ppn=4:gpus=1
   #PBS -l mem=32gb
   #PBS -l walltime=04:00:00
   #PBS -q gpu

   cd "$PBS_O_WORKDIR"
   module load cuda/12.8
   conda activate auto3d
   export AIMNET_CACHE_DIR=/shared/cache/aimnet

   auto3d run molecules.smi -k 5 -p aimnet2 --device cuda:0 --offline

Hardware Tuning Options
-----------------------

- **TF32 on Ampere+ GPUs**: opt in with ``--allow-tf32`` or
  ``ComputeConfig(allow_tf32=True)`` when reduced FP32 mantissa precision is
  acceptable for screening workloads. Default is ``False`` (strict IEEE FP32).
- **``torch.compile``**: opt in with ``--compile`` or
  ``ComputeConfig(compile_model=True)`` on long runs where the once-per-process
  compile overhead amortizes. On :class:`~Auto3D.plugins.BaseAutogradPotential`
  backends (``ani2xt``, eager custom ``nn.Module`` checkpoints, and autograd
  plugins), Auto3D runs ``verify_compiled_potential`` on a probe batch against
  eager evaluation before accepting the compiled graph; ``AIMNet2Potential``
  delegates ``compile_model`` directly to ``AIMNet2Calculator``; ``ani2x`` and
  TorchScript custom models skip compilation with a warning.
- **Potential selection**: ``ani2x`` evaluates an 8-network ensemble per step,
  whereas ``aimnet2``, ``aimnet2-2025``, ``aimnet2-nse``, ``aimnet2-pd``, and
  ``ani2xt`` evaluate a single network per step. Benchmark on your own hardware
  and target chemical space before locking in production settings.
- **Non-TTY progress logs**: on batch schedulers (non-TTY stderr), Auto3D
  automatically degrades from the live Rich dashboard to compact, throttled
  plain-text progress updates. Passing ``--progress off`` (or setting
  ``AUTO3D_PROGRESS=off``, ``CI=true``, or ``TERM=dumb``) forces compact
  plain-text progress even on a TTY; to suppress progress output completely,
  pass ``-q`` / ``--quiet`` (or ``--json``).

Monitoring GPU Memory Externally
--------------------------------

Because multiprocess runs allocate VRAM inside child consumer processes, record
peak GPU memory externally via ``nvidia-smi``:

.. code-block:: bash

   nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total,utilization.gpu \
       --format=csv -l 1 > gpu_mem.csv &
   SMI_PID=$!

   auto3d run molecules.smi -k 1 --device cuda:0
   kill "$SMI_PID"
