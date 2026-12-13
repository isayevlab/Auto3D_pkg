Advanced Usage
==============

This guide covers advanced features of Auto3D: multi-GPU workflows, performance
optimization, custom neural network potentials, and fine-tuning parameters.

Multi-GPU Processing
--------------------

Auto3D supports multi-GPU processing for large datasets, automatically distributing
molecules across GPUs.

CLI Usage
~~~~~~~~~

.. code:: console

   # Use multiple GPUs (recommended for large datasets)
   auto3d run large_dataset.smi --k=1 --gpu --gpu-idx="0,1,2,3"

   # Use specific GPUs on shared systems
   auto3d run large_dataset.smi --k=1 --gpu --gpu-idx="2,3"

   # Use CUDA_VISIBLE_DEVICES to restrict visible devices, plus --gpu-idx to use all of them
   CUDA_VISIBLE_DEVICES=0,1,2,3 auto3d run large_dataset.smi --k=1 --gpu --gpu-idx="0,1,2,3"

Python API
~~~~~~~~~~

.. code:: python

   from Auto3D import Auto3DOptions, main

   if __name__ == "__main__":
       config = Auto3DOptions(
           path="large_dataset.smi",
           k=1,
           use_gpu=True,
           gpu_idx=[0, 1, 2, 3],  # Use GPUs 0, 1, 2, and 3
       )
       output = main(config)

Performance Optimization
------------------------

Quick Settings Reference
~~~~~~~~~~~~~~~~~~~~~~~~

.. code:: console

   # Single-model ANI over 7 elements (neutral organics)
   auto3d run input.smi --k=1 --engine=ANI2xt --gpu

   # Balanced (default)
   auto3d run input.smi --k=1 --engine=AIMNET --gpu

   # A specific registry model (e.g. the 2025 refresh; see: auto3d models list)
   auto3d run input.smi --k=1 --engine=aimnet2-2025 --gpu

Configuration Presets
~~~~~~~~~~~~~~~~~~~~~

Auto3D provides presets for common use cases:

.. code:: console

   # Generate preset configurations
   auto3d config init -p quick -o quick.yaml      # Fast screening
   auto3d config init -p balanced -o balanced.yaml  # Balanced
   auto3d config init -p thorough -o thorough.yaml  # High accuracy

   # Use a preset
   auto3d run input.smi -c quick.yaml

TF32 Acceleration
~~~~~~~~~~~~~~~~~

Enable TensorFloat-32 (TF32) matrix multiplication on Ampere+ GPUs (RTX 30xx, A100, H100):

.. code:: console

   # Create config with TF32 enabled
   cat > performance.yaml << EOF
   allow_tf32: true
   use_gpu: true
   EOF

   auto3d run input.smi --k=1 -c performance.yaml

Python API:

.. code:: python

   config = Auto3DOptions(
       path="input.smi",
       k=1,
       use_gpu=True,
       allow_tf32=True,  # Enable TF32 matmul on Ampere+ GPUs
   )

.. note::
   TF32 reduces precision slightly (10 mantissa bits (19 total bits) vs 23
   mantissa bits for FP32). This is acceptable for conformer generation but
   may affect very tight energy comparisons.

torch.compile() Optimization
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Enable PyTorch 2.0 compilation for ANI2xt, the engine Auto3D actually
compiles (off by default):

.. code:: console

   # Enable via environment variable
   AUTO3D_COMPILE_MODEL=1 auto3d run input.smi --k=1 --engine=ANI2xt --gpu

``--engine=ANI2x`` ignores this option with a warning and runs eager instead:
compiling torchani's AEV path corrupts energies.

Python API:

.. code:: python

   import os
   os.environ["AUTO3D_COMPILE_MODEL"] = "1"

   # Or via create_model for custom workflows
   from Auto3D import create_model
   model = create_model("ANI2xt", device=device, compile_model=True)

.. note::
   ``AIMNET`` forwards this flag to aimnet's own compilation. ``ANI2xt``
   compiles its per-element networks through Auto3D's wrapper (the AEV
   computer stays eager); ``ANI2x`` **ignores the option with a warning**,
   because compiling torchani's AEV path corrupts energies. A **custom NNP**
   loaded eagerly is compiled as a whole module and probed against eager at
   construction (``create_model`` raises ``NumericalError`` if they
   disagree); a TorchScript archive is already a compiled graph and is not
   recompiled.

   Earlier versions of these docs quoted "~1.25x" for ``ANI2xt`` with no
   measurement behind it, and for ANI2xt that number could not have come from
   the model at all -- ``ANI2xt.forward`` used to contain a data-dependent
   branch inside its per-element loop, which made Dynamo skip the entire
   frame and compile **zero** subgraphs. That loop is now compilable, and
   measured: see *What compiling ANI2xt buys* below. Run
   ``benchmarks/run_perf_ab.sh`` to get a number for your own hardware -- it
   reports eager and compiled ANI2xt side by side.

Measured, on one box
^^^^^^^^^^^^^^^^^^^^

Whether compiling pays depends on how long the optimization runs, because the
compile is paid once per process and once more per new padded-batch shape.
Measured for AIMNet2 on an NVIDIA L40S (sm_89, driver 595.71.05, torch
2.9.1+cu128), 200 fixed-work optimizer steps, median per step:

- 64 molecules: 16.7 ms eager, 12.1 ms compiled;
- 256 molecules: 18.7 ms eager, 15.5 ms compiled;
- cold compile 21.8 s, plus about 2.8 s for each new bucket shape;
- break-even near 100 s of optimization in one process.

The review did not record the molecule size; the 2026-10-09 run's 38-atom
group below reproduces these figures within 0.6 ms.

A second run on 2026-10-09 (an L40S on the same box, idle, CPU load about 19 of
128 cores for the per-step rows and 20 to 30 for the cold-compile timings, torch
2.9.1+cu128) gave, for the bench's 38-atom molecule group, 16.1 ms eager and
11.7 ms compiled per step at 64 molecules and 18.2 and 15.1 ms at 256; its
53-atom group, the upper end, gave 16.2 and 11.8 ms at 64 and 27.7 and 22.0 ms
at 256. The cold cost, measured once per arm as model construction plus the
first forward pass with the inductor caches disabled, was 34.0 s compiled
against 17.2 s eager, the compiled first forward taking about 18.7 s longer than
the eager one (``benchmarks/results-notes/2026-10-09-bucket-policy.md``).

Below the break-even the compile costs more than it saves; above it the saving
grows with the run. The flag therefore stays off by default. ``ANI2x`` ignores
it entirely.

What compiling ANI2xt buys
^^^^^^^^^^^^^^^^^^^^^^^^^^

``ANI2xt`` compiles only its per-element networks, and until the index-padding
fix a long run got nothing for it: each distinct combination of which elements
are present specialized the compiled frame, and past Dynamo's recompile limit
the frame ran eager for the rest of the process with no error and no warning.

Measured on an NVIDIA L40S (sm_89, driver 595.71.05, torch 2.9.1+cu128) over
32 element-presence patterns, two sessions, forward pass with forces
(``benchmarks/results-notes/2026-10-19-mark-dynamic.md``):

- the whole pattern set now compiles **twice**, with nothing suppressed,
  against nine attempts of which one was suppressed and run eager before;
- at 64 conformers per batch, 1.07x and 1.21x eager in the two sessions; at
  256 conformers, 1.18x and 1.24x;
- at 1 and 8 conformers per batch, within noise of eager;
- peak allocation rises 57.5 MiB (14.3%) on that sweep, from the copy of the
  AEV block the padding makes and autograd keeps for the backward pass.

The two sessions are quoted as a range rather than averaged into one figure
with an interval around it: two sessions are too few to estimate
between-session spread, and they differ by more than the repeats within either
of them. Those are per-forward figures on one card. The cold compile is not in
them and is still paid once per process, so the break-even argument above
applies unchanged, and the flag stays off by default.

Batch Size Tuning
~~~~~~~~~~~~~~~~~

In ``main()`` and ``auto3d run``, ``batchsize_atoms`` is a **per-GB multiplier**:
Auto3D multiplies it by ``memory`` (or auto-detected free GPU VRAM / available
RAM) and clamps the scaled product at **16,384 atoms**
(``_MAX_SCALED_BATCHSIZE_ATOMS``). With the default ``batchsize_atoms=1024``,
any GPU with 16 GB or more of free memory already hits the 16,384-atom cap.
Raise ``batchsize_atoms`` only on cards with less than 16 GB free memory if you
have headroom, or lower it (and/or lower ``memory``) to reduce peak VRAM on
smaller GPUs or very large molecules. (Note: ``opt_geometry`` takes
``batchsize_atoms`` as an absolute atom count without memory scaling.)

.. code:: console

   # Create config with reduced batch size for memory-constrained GPUs
   cat > gpu_tuning.yaml << EOF
   batchsize_atoms: 512    # 512 atoms/GB (clamped at 16,384 total atoms)
   use_gpu: true
   EOF

   auto3d run input.smi --k=1 -c gpu_tuning.yaml

**Batch size scaling (with the 16,384-atom cap):**

.. list-table::
   :widths: 35 20 20 25
   :header-rows: 1

   * - GPU
     - Free VRAM
     - ``batchsize_atoms``
     - Effective batch (atoms)
   * - RTX 3070, RTX 4070
     - 8 GB
     - 512–1024
     - 4,096–8,192
   * - RTX 3080, V100
     - 16 GB
     - 1024 (default)
     - 16,384 (cap)
   * - RTX 3090, A5000, RTX 4090
     - 24 GB
     - 1024 (default)
     - 16,384 (cap)
   * - A100, H100
     - 40–80 GB
     - 1024 (default)
     - 16,384 (cap)

Python API:

.. code:: python

   config = Auto3DOptions(
       path="input.smi",
       k=1,
       batchsize_atoms=512,  # Lower per-GB budget if hitting OOM (cap: 16,384)
   )

Large Dataset Memory Management
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For very large datasets (100k+ molecules), configure memory allocation:

.. code:: console

   # Create config for large-scale processing
   cat > large_scale.yaml << EOF
   memory: 64       # Assign 64GB RAM
   capacity: 50     # Molecules per GB
   use_gpu: true
   gpu_idx: [0, 1, 2, 3]
   EOF

   auto3d run huge_dataset.smi --k=1 -c large_scale.yaml

Python API:

.. code:: python

   config = Auto3DOptions(
       path="huge_dataset.smi",
       k=1,
       memory=64,        # Assign 64GB RAM
       capacity=50,      # Molecules per GB
       use_gpu=True,
       gpu_idx=[0, 1, 2, 3],
   )

Environment Variables
~~~~~~~~~~~~~~~~~~~~~

Control Auto3D behavior via environment variables:

.. code:: console

   # Enable torch.compile for ANI2xt and eager custom NNPs (ignored with a
   # warning for ANI2x)
   export AUTO3D_COMPILE_MODEL=1

   # Override the AIMNet2 model download cache (default: ~/.cache/aimnet)
   export AIMNET_CACHE_DIR=/path/to/aimnet/cache

   # Set OpenEye license path
   export OE_LICENSE=/path/to/oe_license.txt

   # Run with environment settings
   auto3d run input.smi --k=1 --gpu

.. list-table::
   :widths: 35 15 50
   :header-rows: 1

   * - Variable
     - Default
     - Description
   * - ``AUTO3D_COMPILE_MODEL``
     - ``0``
     - Enable torch.compile() for ANI2xt and eager custom NNPs (ignored with
       a warning for ANI2x)
   * - ``AIMNET_CACHE_DIR``
     - ``~/.cache/aimnet``
     - Override the AIMNet2 model download cache location
   * - ``OE_LICENSE``
     - (none)
     - OpenEye license for Omega isomer engine

Optimization Parameters
-----------------------

Fine-tune geometry optimization via CLI configuration files or Python API.

Quick vs Accurate Settings
~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code:: console

   # Quick screening (fast, slightly looser convergence)
   cat > quick.yaml << EOF
   optimizing_engine: ANI2xt
   convergence_threshold: 0.02
   patience: 100
   opt_steps: 1000
   max_confs: 50
   EOF

   # Accurate (tight convergence for production)
   cat > accurate.yaml << EOF
   optimizing_engine: AIMNET
   convergence_threshold: 0.003
   patience: 500
   opt_steps: 5000
   EOF

   # Run with settings
   auto3d run input.smi --k=1 -c quick.yaml --gpu
   auto3d run input.smi --k=1 -c accurate.yaml --gpu

Python API:

.. code:: python

   # Quick screening
   config = Auto3DOptions(
       path="input.smi",
       k=1,
       optimizing_engine="ANI2xt",
       convergence_threshold=0.02,
       patience=100,
       opt_steps=1000,
       max_confs=50,
   )

   # Accurate
   config = Auto3DOptions(
       path="input.smi",
       k=1,
       optimizing_engine="AIMNET",
       convergence_threshold=0.003,
       patience=500,
       opt_steps=5000,
   )

Parameter Reference
~~~~~~~~~~~~~~~~~~~

.. list-table::
   :widths: 25 15 60
   :header-rows: 1

   * - Parameter
     - Default
     - Description
   * - ``opt_steps``
     - 2000
     - Maximum optimization steps per structure
   * - ``convergence_threshold``
     - 0.01
     - Force convergence threshold in eV/A
   * - ``patience``
     - 250
     - Steps before dropping oscillating structures
   * - ``batchsize_atoms``
     - 1024
     - Atoms per optimization batch per GB memory
   * - ``max_confs``
     - (auto)
     - Maximum initial conformers per molecule

Custom Neural Network Potentials
--------------------------------

Auto3D supports custom PyTorch NNP models for specialized applications.

CLI Usage
~~~~~~~~~

.. code:: console

   # Use custom model by path
   auto3d run input.smi --k=1 --engine=/path/to/my_model.pt --gpu

   # With configuration file
   cat > custom.yaml << EOF
   optimizing_engine: /path/to/my_model.pt
   use_gpu: true
   EOF

   auto3d run input.smi --k=1 -c custom.yaml

Python API
~~~~~~~~~~

.. code:: python

   from Auto3D import Auto3DOptions, main

   if __name__ == "__main__":
       config = Auto3DOptions(
           path="input.smi",
           k=1,
           optimizing_engine="/path/to/my_model.pt",
           use_gpu=True,
       )
       output = main(config)

CustomNNP Protocol
~~~~~~~~~~~~~~~~~~

Your custom model must implement this interface. It is checked when the model
file is loaded, so a mismatch is reported immediately rather than surfacing as
an autograd failure mid-optimization. Note that ``species`` comes **first** and
that the model returns energies only -- Auto3D derives forces from them:

.. code:: python

   import torch

   class MyNNP(torch.nn.Module):
       def __init__(self):
           super().__init__()
           # Required attributes; set on the instance so they survive
           # torch.jit.save, which drops plain class attributes.
           self.coord_pad = 0.0     # Fill value for unused coordinate slots
           self.species_pad = -1    # Fill value for unused species slots

       def forward(
           self,
           species: torch.Tensor,    # Shape: (batch_size, max_atoms)
           coords: torch.Tensor,     # Shape: (batch_size, max_atoms, 3)
           charges: torch.Tensor,    # Shape: (batch_size,)
       ) -> torch.Tensor:
           """
           Calculate energies for a batch of molecules.

           Args:
               species: Atomic numbers, padded with species_pad
               coords: Atomic coordinates in Angstroms
               charges: Total molecular charges

           Returns:
               Energies tensor of shape (batch_size,) in eV
           """
           energies = self.calculate_energies(species, coords, charges)
           return energies

Example Custom Model Wrapper
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code:: python

   import torch
   import torch.nn as nn

   class CustomNNPWrapper(nn.Module):
       """Wrapper to make an external NNP compatible with Auto3D."""

       def __init__(self, underlying_model):
           super().__init__()
           self.model = underlying_model
           self.coord_pad = 0.0
           self.species_pad = -1

       def forward(self, species, coords, charges):
           batch_size = species.shape[0]
           energies = []

           for i in range(batch_size):
               mask = species[i] != self.species_pad
               valid_species = species[i][mask]
               valid_coords = coords[i][mask]
               charge = charges[i]

               energy = self.model.predict(valid_species, valid_coords, charge)
               energies.append(energy)

           return torch.stack(energies)

   # Save for use with Auto3D
   model = CustomNNPWrapper(your_model)
   torch.save(model, "my_model.pt")

Tautomer Enumeration
--------------------

Enable tautomer enumeration for drug-like molecules with multiple possible forms.

CLI Usage
~~~~~~~~~

.. code:: console

   # Enable tautomer enumeration
   auto3d run input.smi --k=1 --enumerate-tautomer --gpu

   # With ANI2xt (recommended for tautomers)
   auto3d run input.smi --k=1 --enumerate-tautomer --engine=ANI2xt --gpu

   # Advanced configuration
   cat > tautomer.yaml << EOF
   enumerate_tautomer: true
   tauto_engine: rdkit
   optimizing_engine: ANI2xt
   max_confs: 10
   patience: 200
   EOF

   auto3d run input.smi --k=1 -c tautomer.yaml --gpu

Python API
~~~~~~~~~~

.. code:: python

   from Auto3D import Auto3DOptions
   from Auto3D.entry.tautomer import get_stable_tautomers

   config = Auto3DOptions(
       path="input.smi",
       k=1,
       enumerate_tautomer=True,
       tauto_engine="rdkit",      # or "oechem" with license
       optimizing_engine="ANI2xt", # Recommended for tautomers
       max_confs=10,
       patience=200,
   )

   # Get stable tautomers with top-3 per input
   output = get_stable_tautomers(config, tauto_k=3)

Available Models
----------------

.. list-table::
   :widths: 15 40 20 25
   :header-rows: 1

   * - Model
     - Supported Elements
     - Charges
     - Speed
   * - ``AIMNET``
     - H, B, C, N, O, F, Si, P, S, Cl, As, Se, Br, I
     - Neutral + charged
     - Fast, single model (default)
   * - ``ANI2x``
     - H, C, N, O, F, S, Cl
     - Neutral only
     - Slowest, 8-model ensemble
   * - ``ANI2xt``
     - H, C, N, O, F, S, Cl
     - Neutral only
     - Fast, single model

.. note::

   The speed column is qualitative. The one structural fact behind it: the
   ``ANI2x`` engine loads torchani's full **8-model ensemble**, so it evaluates
   eight networks per step, while ``AIMNET`` and ``ANI2xt`` are single models.
   No benchmark for these engines is maintained in this repository, so no
   speed ratio between them is quoted anywhere -- treat the ordering as
   unmeasured and time your own workload before choosing.

Choosing an AIMNet2 Registry Model
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Auto3D always uses a single AIMNet2 model rather than an ensemble: one model is
accurate enough for conformer generation and ranking, and evaluating one
network per step rather than several is cheaper. Choose a specific registry
model when you need different chemistry coverage:

.. code:: console

   # Default AIMNet2 model
   auto3d run input.smi --k=1 --gpu

   # A specific registry model (auto-downloaded on first use)
   auto3d run input.smi --k=1 --engine=aimnet2-2025 --gpu

Run ``auto3d models list`` to see the available registry models
(``aimnet2``, ``aimnet2-2025``, ``aimnet2-nse``, ``aimnet2-pd``, ...).

Model Factory API (Python)
~~~~~~~~~~~~~~~~~~~~~~~~~~

For custom workflows, create models directly:

.. code:: python

   import torch
   from Auto3D import create_model
   from Auto3D.engines.model_factory import ModelFactory

   device = torch.device("cuda:0")

   # Create model
   model = create_model("AIMNET", device=device)

   # Use for calculations. ``create_model`` returns a ModelAdapter, whose
   # contract is forward(coords, species, charges, atom_mask=None) ->
   # (energies, forces): coords first, and a 2-tuple out. This is the
   # reverse of the custom-NNP contract -- see :doc:`howto/custom_nnp`.
   # atom_mask=None is correct only for an unpadded batch (as below, a
   # single molecule); a padded batch of two or more molecules must pass
   # the mask that Auto3D.engines.batch_opt.padding.pad_from_mols returns --
   # AIMNet2Adapter refuses a padded batch without one.
   energies, forces = model(coords, species, charges)

   # List available models
   print(ModelFactory.available_models())

   # Clear cache to free GPU memory
   ModelFactory.clear_cache()

Troubleshooting
---------------

GPU Memory Issues
~~~~~~~~~~~~~~~~~

If you encounter CUDA out-of-memory errors:

.. code:: console

   # 1. Reduce batch size
   cat > low_memory.yaml << EOF
   batchsize_atoms: 512
   EOF
   auto3d run input.smi --k=1 -c low_memory.yaml --gpu

   # 2. Try a lighter model (ANI2xt is a single small network over 7 elements)
   auto3d run input.smi --k=1 --engine=ANI2xt --gpu

   # 3. Use CPU as fallback
   auto3d run input.smi --k=1 --no-gpu

Python solutions:

.. code:: python

   # Reduce batch size
   config = Auto3DOptions(path="input.smi", k=1, batchsize_atoms=512)

   # Clear model cache
   from Auto3D.engines.model_factory import ModelFactory
   ModelFactory.clear_cache()

Slow Processing
~~~~~~~~~~~~~~~

If optimization is slower than expected:

.. code:: console

   # 1. Try a single-model engine (AIMNET or ANI2xt for neutral organics)
   auto3d run input.smi --k=1 --engine=ANI2xt --gpu

   # 2. Use quick preset
   auto3d config init -p quick -o quick.yaml
   auto3d run input.smi --k=1 -c quick.yaml --gpu

   # 3. Enable TF32 on Ampere+ GPUs
   cat > fast.yaml << EOF
   optimizing_engine: ANI2xt
   allow_tf32: true
   convergence_threshold: 0.02
   patience: 150
   EOF
   auto3d run input.smi --k=1 -c fast.yaml --gpu
