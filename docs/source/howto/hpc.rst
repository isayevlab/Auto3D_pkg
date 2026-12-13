High-Performance Computing Guide
=================================

This guide covers running Auto3D on HPC clusters, multi-GPU systems,
and optimizing performance for large-scale workflows.

Multi-GPU Configuration
-----------------------

Basic Multi-GPU Usage
~~~~~~~~~~~~~~~~~~~~~

Specify multiple GPUs with ``gpu_idx``:

.. code:: python

   from Auto3D import Auto3DOptions, main

   config = Auto3DOptions(
       path="large_dataset.smi",
       k=1,
       use_gpu=True,
       gpu_idx=[0, 1, 2, 3],  # Use 4 GPUs
   )
   output = main(config)

Via CLI:

.. code:: console

   auto3d run dataset.smi --k=1 --gpu --gpu-idx="0,1,2,3"

How Multi-GPU Works
~~~~~~~~~~~~~~~~~~~

Auto3D distributes molecules across GPUs:

1. Dataset is chunked based on available memory
2. Each GPU processes its assigned chunk
3. Results are merged into a single output file

For N GPUs, you get approximately N× throughput.

Selecting Specific GPUs
~~~~~~~~~~~~~~~~~~~~~~~

On shared systems, select available GPUs:

.. code:: python

   # Use only GPUs 2 and 3 (avoiding 0 and 1)
   config = Auto3DOptions(
       path="input.smi",
       k=1,
       use_gpu=True,
       gpu_idx=[2, 3],
   )

Or use environment variables (pass ``--gpu-idx`` for the remapped logical IDs
``0,1``, since Auto3D defaults to ``--gpu-idx=0``):

.. code:: console

   export CUDA_VISIBLE_DEVICES=2,3
   auto3d run input.smi --k=1 --gpu --gpu-idx="0,1"

Memory Management
-----------------

Controlling Memory Usage
~~~~~~~~~~~~~~~~~~~~~~~~

For large datasets, control memory allocation:

.. code:: python

   config = Auto3DOptions(
       path="huge_dataset.smi",   # 100K+ molecules
       k=1,
       memory=64,                  # Assign 64GB RAM
       capacity=50,                # Molecules per GB
       batchsize_atoms=1024,       # Atoms per batch per GB
   )

Reducing GPU Memory
~~~~~~~~~~~~~~~~~~~

For limited GPU memory:

.. code:: python

   config = Auto3DOptions(
       path="input.smi",
       k=1,
       batchsize_atoms=512,        # Smaller batches
       use_gpu=True,
   )

Or try a lighter model. ``ANI2xt`` is a single small network over 7 elements,
so it is a reasonable thing to try under memory pressure -- though per-engine
memory is not benchmarked here:

.. code:: console

   auto3d run input.smi --k=1 --gpu --engine=ANI2xt

Chunked Processing
~~~~~~~~~~~~~~~~~~

Auto3D automatically chunks large datasets:

.. code:: python

   config = Auto3DOptions(
       path="million_molecules.smi",
       k=1,
       memory=128,      # Available RAM in GB
       capacity=42,     # Default: 42 molecules per GB
   )

Each chunk is processed independently and results are merged.

SLURM Job Scripts
-----------------

Basic SLURM Script
~~~~~~~~~~~~~~~~~~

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

   # Load modules
   module load cuda/12.8
   module load anaconda3

   # Activate environment
   conda activate auto3d

   # Run Auto3D
   auto3d run molecules.smi --k=5 --gpu --engine=AIMNET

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
   module load anaconda3
   conda activate auto3d

   # Use all 4 GPUs
   auto3d run large_dataset.smi --k=1 --gpu --gpu-idx="0,1,2,3"

Array Jobs for Multiple Files
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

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
   conda activate auto3d

   # Process different input files
   INPUT_FILE="batch_${SLURM_ARRAY_TASK_ID}.smi"
   auto3d run "$INPUT_FILE" --k=1 --gpu

PBS/Torque Script
~~~~~~~~~~~~~~~~~

.. code:: bash

   #!/bin/bash
   #PBS -N auto3d
   #PBS -l nodes=1:ppn=4:gpus=1
   #PBS -l mem=32gb
   #PBS -l walltime=04:00:00
   #PBS -q gpu

   cd $PBS_O_WORKDIR
   module load cuda/12.8
   source activate auto3d

   auto3d run molecules.smi --k=5 --gpu

Performance Optimization
------------------------

TF32 Acceleration
~~~~~~~~~~~~~~~~~

Enable TensorFloat-32 on Ampere+ GPUs:

.. code:: python

   config = Auto3DOptions(
       path="input.smi",
       k=1,
       allow_tf32=True,  # Enable TF32 matmul on Ampere+ GPUs
       use_gpu=True,
   )

torch.compile Optimization
~~~~~~~~~~~~~~~~~~~~~~~~~~

For PyTorch 2.0+, enable compilation:

.. code:: console

   export AUTO3D_COMPILE_MODEL=1
   auto3d run input.smi --k=1 --gpu --engine=ANI2xt

Off by default. ``ANI2xt`` is the engine this compiles; ``ANI2x`` ignores the
flag with a warning, because compiling torchani's AEV path corrupts its
energies.

The "~1.25x" these docs used to quote was unsubstantiated, and for ANI2xt it
could not have originated in the model: its per-element loop used to
graph-break in a way that made Dynamo skip the whole frame, compiling zero
subgraphs. What has since been measured, on one L40S over 32
element-presence patterns in two sessions, is in *What compiling ANI2xt buys*
in :doc:`../advanced_usage`: the compiled frame no longer falls back to eager
part-way through a run, the forward with forces is 1.07x and 1.21x eager at
64 conformers per batch in the two sessions and 1.18x and 1.24x at 256, and
at 1 and 8 conformers it is within noise of eager. Peak allocation rises
57.5 MiB (a 14.3% rise). Those are per-forward figures and exclude the cold
compile, which is paid once per process, so whether compiling pays still
depends on how long your run is. To measure it on your own hardware, run
``benchmarks/run_perf_ab.sh``, which times ANI2xt eager against ANI2xt
compiled.

Engine Selection for Speed
~~~~~~~~~~~~~~~~~~~~~~~~~~

``ANI2x`` is the slow one: it evaluates torchani's full 8-model ensemble at
every step. ``AIMNET`` and ``ANI2xt`` are both single models and are the fast
options; which of the two wins on your hardware and molecules is not measured
in this repository, so time both if it matters.

- **AIMNet2** (default): most versatile, handles charged species, and covers
  14 elements; pick a specific registry model (``aimnet2-2025``,
  ``aimnet2-nse``, ``aimnet2-pd``) for specialized chemistry
- **ANI2xt**: single ANI model, neutral organics only
- **ANI2x**: 8-model ensemble, well-validated, slowest

.. code:: console

   # Single-model ANI, neutral organics only
   auto3d run input.smi --k=1 --gpu --engine=ANI2xt

   # Most versatile (default)
   auto3d run input.smi --k=1 --gpu --engine=AIMNET

Optimal Batch Sizes
~~~~~~~~~~~~~~~~~~~

On ``main()`` / ``auto3d run``, ``batchsize_atoms`` is a **per-GB multiplier**:
Auto3D scales it by available memory (or ``memory``) and clamps the result at
**16,384 atoms** (``_MAX_SCALED_BATCHSIZE_ATOMS``). The default ``1024`` already
reaches the 16,384-atom cap on any GPU with 16 GB or more of free VRAM. Lower
``batchsize_atoms`` (below ``16384 / free_GB``, or pair with a smaller
``memory``) if you hit OOM on large molecules.

.. list-table::
   :widths: 20 25 25 30
   :header-rows: 1

   * - Free GPU VRAM
     - ``batchsize_atoms``
     - Effective batch (atoms)
     - Notes
   * - 8 GB
     - 512–1024
     - 4,096–8,192
     - RTX 3070, etc.
   * - 16 GB
     - 1024 (default)
     - 16,384 (cap)
     - RTX 3080, V100
   * - 24 GB
     - 1024 (default)
     - 16,384 (cap)
     - RTX 3090, A5000
   * - 40–80 GB
     - 1024 (default)
     - 16,384 (cap)
     - A100, H100

Benchmarking
------------

Measuring Throughput
~~~~~~~~~~~~~~~~~~~~

.. code:: python

   import time
   from Auto3D import Auto3DOptions, main

   # Prepare test dataset
   start = time.time()

   config = Auto3DOptions(
       path="benchmark_1000.smi",
       k=1,
       use_gpu=True,
       verbose=False,
   )
   output = main(config)

   elapsed = time.time() - start
   molecules_per_second = 1000 / elapsed
   print(f"Throughput: {molecules_per_second:.1f} molecules/second")

Comparing Configurations
~~~~~~~~~~~~~~~~~~~~~~~~

.. code:: python

   import time
   from Auto3D import Auto3DOptions, main

   configs = [
       ("ANI2xt-single", {"optimizing_engine": "ANI2xt"}),
       ("AIMNET-single", {"optimizing_engine": "AIMNET"}),
       ("ANI2x-compile", {"optimizing_engine": "ANI2x"}),
   ]

   for name, kwargs in configs:
       start = time.time()
       config = Auto3DOptions(
           path="benchmark.smi",
           k=1,
           use_gpu=True,
           **kwargs
       )
       main(config)
       elapsed = time.time() - start
       print(f"{name}: {elapsed:.1f}s")

Distributed Computing
---------------------

Processing Across Nodes
~~~~~~~~~~~~~~~~~~~~~~~

For truly massive datasets, split across nodes:

.. code:: bash

   #!/bin/bash
   # split_and_run.sh

   # Split input into chunks
   split -l 10000 huge_dataset.smi chunk_

   # Submit job for each chunk
   for chunk in chunk_*; do
       sbatch --export=INPUT="$chunk" single_node.slurm
   done

With ``single_node.slurm``:

.. code:: bash

   #!/bin/bash
   #SBATCH --gpus=4
   #SBATCH --mem=128G

   auto3d run "$INPUT" --k=1 --gpu --gpu-idx="0,1,2,3"

Merging Results
~~~~~~~~~~~~~~~

After parallel processing, merge outputs:

.. code:: python

   from rdkit import Chem
   from pathlib import Path

   # Find all output files. Each chunk run creates its own job directory,
   # so the SDF is one level down, not in the working directory.
   output_files = sorted(Path(".").glob("chunk_*/chunk_*_out.sdf"))

   # Merge
   writer = Chem.SDWriter("merged_output.sdf")
   for sdf_file in sorted(output_files):
       for mol in Chem.SDMolSupplier(str(sdf_file), removeHs=False):
           if mol is not None:
               writer.write(mol)
   writer.close()

   print(f"Merged {len(output_files)} files")

Troubleshooting
---------------

CUDA Out of Memory
~~~~~~~~~~~~~~~~~~

1. Reduce the effective batch size below the 16,384-atom cap (on a 40–80 GB
   card, ``batchsize_atoms=256`` still multiplies by free VRAM, so set both
   ``batchsize_atoms`` and ``memory`` if needed):

   .. code:: python

      config = Auto3DOptions(path="molecules.smi", k=1, memory=8, batchsize_atoms=256)

2. Use fewer GPUs with more memory each
3. Process in smaller chunks

Job Timeout
~~~~~~~~~~~

1. Increase time limit
2. Try a lighter engine (``ANI2xt``), or ``AIMNET`` if you are on ``ANI2x``,
   whose 8-model ensemble is the slow one
3. Reduce ``k`` or use ``window``
4. Split into array jobs

Slow I/O
~~~~~~~~

On shared filesystems:

1. Copy input to local scratch:

   .. code:: bash

      cp $SLURM_SUBMIT_DIR/input.smi $TMPDIR/
      cd $TMPDIR
      auto3d run input.smi --k=1 --gpu
      cp input_*/input_out.sdf $SLURM_SUBMIT_DIR/   # the SDF is inside the job dir

2. Use SSD scratch if available

Node Failures
~~~~~~~~~~~~~

Make jobs resumable:

.. code:: bash

   #!/bin/bash
   #SBATCH --requeue

   # Check if output exists (the job directory is created next to the input)
   if compgen -G "input_*/input_out.sdf" > /dev/null; then
       echo "Output exists, skipping"
       exit 0
   fi

   auto3d run input.smi --k=1 --gpu

Monitoring
----------

Track GPU Usage
~~~~~~~~~~~~~~~

.. code:: bash

   # In a separate terminal
   watch -n 1 nvidia-smi

   # Or log to file
   nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 5 > gpu_log.csv &

Memory Profiling
~~~~~~~~~~~~~~~~

Because ``main()`` runs GPU optimization inside spawned worker processes,
``torch.cuda.max_memory_allocated()`` in the parent process only measures the
parent (typically 0 MB) and will not capture worker VRAM usage. Profile peak
GPU memory externally with ``nvidia-smi`` instead:

.. code:: bash

   # Sample GPU memory usage every second while Auto3D runs
   nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total,utilization.gpu \
       --format=csv -l 1 > gpu_mem.csv &
   SMI_PID=$!

   auto3d run molecules.smi --k=1 --gpu
   kill "$SMI_PID"

   # Inspect peak memory across samples
   awk -F',' 'NR>1 {print $3}' gpu_mem.csv | sort -n | tail -n 5

Best Practices
--------------

1. **Test locally first**: Validate on small dataset before HPC submission
2. **Request appropriate resources**: Don't over-request GPUs/memory
3. **Use scratch storage**: Avoid slow shared filesystems for I/O
4. **Enable checkpointing**: For long jobs, process in resumable chunks
5. **Monitor GPU utilization**: Aim for >80% GPU usage
6. **Log everything**: Capture stdout/stderr for debugging
7. **Clean up**: Remove temporary files after successful runs
