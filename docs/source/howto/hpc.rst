High-Performance Computing Guide
================================

This guide covers running Auto3D 4.0 on HPC clusters, multi-GPU nodes, and
large compound libraries.

Multi-GPU Configuration
-----------------------

Pass a comma-separated list of CUDA devices to ``--device`` on the CLI or a
tuple of ``"cuda:N"`` strings to ``ComputeConfig(device=...)`` in Python:

.. code:: console

   auto3d run dataset.smi --k 1 --device cuda:0,cuda:1,cuda:2,cuda:3

   # Restrict visible devices via CUDA_VISIBLE_DEVICES, then address logical indices:
   CUDA_VISIBLE_DEVICES=2,3 auto3d run dataset.smi --k 1 --device cuda:0,cuda:1

.. code:: python

   from Auto3D import Auto3DConfig, ComputeConfig, SelectionConfig, generate_conformers

   if __name__ == "__main__":
       config = Auto3DConfig(
           engine="aimnet2",
           selection=SelectionConfig(k=1),
           compute=ComputeConfig(device=("cuda:0", "cuda:1", "cuda:2", "cuda:3")),
       )
       result = generate_conformers("large_dataset.smi", config=config)

Auto3D partitions large input files into memory-sized chunks, assigns chunks to
GPU consumer workers, and merges the ranked SDF outputs atomically.

Memory Management and Batch Sizing
----------------------------------

Auto3D auto-detects host/cgroup RAM (via stdlib probes, no ``psutil`` required)
and free GPU memory, scaling ``compute.batch_atoms_per_gb`` (default ``1024``)
up to **16,384 atoms** (``MAX_SCALED_BATCH_ATOMS``).

To control memory budgets explicitly:

.. code:: python

   from Auto3D import (
       Auto3DConfig,
       ComputeConfig,
       OptimizationConfig,
       SelectionConfig,
       generate_conformers,
   )

   # Large dataset chunking budget
   config = Auto3DConfig(
       selection=SelectionConfig(k=1),
       compute=ComputeConfig(
           device=("cuda:0", "cuda:1", "cuda:2", "cuda:3"),
           memory_gb=64,
           capacity_per_gb=50,
           batch_atoms_per_gb=1024,
       ),
   )

   # Or pin an explicit absolute atom batch cap on memory-constrained GPUs:
   low_mem = Auto3DConfig(
       selection=SelectionConfig(k=1),
       optimization=OptimizationConfig(batch_atoms=4096),
       compute=ComputeConfig(device="cuda:0"),
   )

Offline Compute Nodes
---------------------

HPC compute nodes often lack outbound internet access. Pre-populate the AIMNet2
cache on a login node (using ``AIMNET_CACHE_DIR`` on shared storage), then run
compute jobs with ``--offline`` (or ``AUTO3D_OFFLINE=1``):

.. code:: console

   # On login node (with network access):
   export AIMNET_CACHE_DIR=/shared/cache/aimnet
   auto3d models test aimnet2 --device cpu

   # On compute node (air-gapped):
   export AIMNET_CACHE_DIR=/shared/cache/aimnet
   auto3d run dataset.smi --k 1 --offline

SLURM Job Scripts
-----------------

Single-GPU SLURM Script
~~~~~~~~~~~~~~~~~~~~~~~

.. code:: bash

   #!/bin/bash
   #SBATCH --job-name=auto3d
   #SBATCH --partition=gpu
   #SBATCH --nodes=1
   #SBATCH --gpus=1
   #SBATCH --cpus-per-task=4
   #SBATCH --mem=32G
   #SBATCH --time=04:00:00
   #SBATCH --output=auto3d_%j.out
   #SBATCH --error=auto3d_%j.err

   module load cuda/12.8
   conda activate auto3D

   auto3d run molecules.smi --k 5 --device cuda:0 --engine aimnet2

Multi-GPU SLURM Script
~~~~~~~~~~~~~~~~~~~~~~

.. code:: bash

   #!/bin/bash
   #SBATCH --job-name=auto3d_multi
   #SBATCH --partition=gpu
   #SBATCH --nodes=1
   #SBATCH --gpus=4
   #SBATCH --cpus-per-task=16
   #SBATCH --mem=128G
   #SBATCH --time=12:00:00
   #SBATCH --output=auto3d_%j.out

   module load cuda/12.8
   conda activate auto3D

   auto3d run large_dataset.smi --k 1 --device cuda:0,cuda:1,cuda:2,cuda:3

SLURM Array Job
~~~~~~~~~~~~~~~

.. code:: bash

   #!/bin/bash
   #SBATCH --job-name=auto3d_array
   #SBATCH --partition=gpu
   #SBATCH --array=1-10
   #SBATCH --gpus=1
   #SBATCH --cpus-per-task=4
   #SBATCH --mem=32G
   #SBATCH --time=02:00:00

   module load cuda/12.8
   conda activate auto3D

   INPUT_FILE="batch_${SLURM_ARRAY_TASK_ID}.smi"
   auto3d run "$INPUT_FILE" --k 1 --device cuda:0 -o "batch_${SLURM_ARRAY_TASK_ID}_out.sdf"

PBS/Torque Script
~~~~~~~~~~~~~~~~~

.. code:: bash

   #!/bin/bash
   #PBS -N auto3d
   #PBS -l nodes=1:ppn=4:gpus=1
   #PBS -l mem=32gb
   #PBS -l walltime=04:00:00
   #PBS -q gpu

   cd "$PBS_O_WORKDIR"
   module load cuda/12.8
   conda activate auto3D

   auto3d run molecules.smi --k 5 --device cuda:0

Performance Tuning
------------------

- **TF32 on Ampere+ GPUs**: pass ``--allow-tf32`` or
  ``ComputeConfig(allow_tf32=True)`` if slight FP32 precision reduction is
  acceptable for screening workloads.
- **``torch.compile``**: opt in via ``AUTO3D_COMPILE_MODEL=1`` or
  ``ComputeConfig(compile_model=True)`` on long runs where the once-per-process
  cold compile amortizes (measure on your own hardware with
  ``benchmarks/run_perf_ab.sh``). ``ANI2x`` ignores compilation with a warning.
- **Engine selection**: ``ANI2x`` evaluates TorchANI's 8-model ensemble per
  step, while ``aimnet2`` and ``ANI2xt`` evaluate a single network per step. No
  speed ratio between single-model engines is claimed here; time your own
  workload before choosing.

Merging Chunk Outputs Across Nodes
----------------------------------

.. code:: python

   from pathlib import Path
   from rdkit import Chem

   output_files = sorted(Path(".").glob("batch_*_out.sdf"))
   with Chem.SDWriter("merged_output.sdf") as writer:
       for sdf_file in output_files:
           for mol in Chem.SDMolSupplier(str(sdf_file), removeHs=False):
               if mol is not None:
                   writer.write(mol)

   print(f"Merged {len(output_files)} files")

Monitoring GPU Usage
--------------------

Because multiprocess runs allocate GPU memory inside child worker processes,
profile peak VRAM externally with ``nvidia-smi``:

.. code:: bash

   nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total,utilization.gpu \
       --format=csv -l 1 > gpu_mem.csv &
   SMI_PID=$!

   auto3d run molecules.smi --k 1 --device cuda:0
   kill "$SMI_PID"
