Troubleshooting Guide
=====================

Common issues and solutions when installing or running Auto3D 4.0.

Installation Issues
-------------------

"No module named 'Auto3D'"
~~~~~~~~~~~~~~~~~~~~~~~~~~

1. Verify installation in the active Python environment:

   .. code:: console

      pip show Auto3D
      which python

2. Reinstall with the 4.0 floor:

   .. code:: console

      pip install --force-reinstall "Auto3D>=4.0"

PyTorch / CUDA Mismatch
~~~~~~~~~~~~~~~~~~~~~~~

Auto3D 4.0 requires **PyTorch >= 2.8**. Install a matching CUDA build from
PyTorch's wheel index:

.. code:: console

   pip install torch --index-url https://download.pytorch.org/whl/cu128

Verify CUDA visibility:

.. code:: python

   import torch

   print("PyTorch:", torch.__version__)
   print("CUDA available:", torch.cuda.is_available())
   print("Device count:", torch.cuda.device_count())

Missing Optional Engines (Exit 3)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- ``ANI2x`` / ``ANI2xt`` require TorchANI: ``pip install "Auto3D[ani]>=4.0"``
- ``aimnet2`` inside a conda-forge install requires: ``pip install aimnet``
- ``Auto3DCalculator`` / ``ASEBFGSRelaxer`` require ASE: ``pip install "Auto3D[ase]>=4.0"``
  (native ``compute_thermo`` / ``auto3d thermo`` does **not** require ASE)

GPU Issues
----------

GPUError (Exit 4)
~~~~~~~~~~~~~~~~~

``--device auto`` (the default) uses ``cuda:0`` if CUDA is available and falls
back to ``cpu`` otherwise. Explicitly passing ``--device cuda`` or
``--device cuda:N`` when no GPU is visible or ``N`` is out of range raises
``GPUError`` (exit 4) instead of silently falling back:

.. code:: console

   # Run explicitly on CPU
   auto3d run input.smi --k 1 --device cpu

   # Or let Auto3D pick automatically
   auto3d run input.smi --k 1 --device auto

CUDA Out of Memory
~~~~~~~~~~~~~~~~~~

1. Set an explicit absolute batch cap below the 16,384-atom ceiling:

   .. code:: console

      auto3d run input.smi --k 1 --batch-atoms 4096

   .. code:: python

      from Auto3D import Auto3DConfig, OptimizationConfig, SelectionConfig, generate_conformers

      cfg = Auto3DConfig(
          selection=SelectionConfig(k=1),
          optimization=OptimizationConfig(batch_atoms=4096),
      )
      res = generate_conformers("input.smi", config=cfg)

2. Clear cached potentials between distinct models in long-lived Python processes:

   .. code:: python

      from Auto3D import clear_model_cache

      clear_model_cache()

3. Switch to CPU with ``--device cpu`` if needed.

Input, Output, and Config Issues
--------------------------------

OutputExistsError (Exit 2)
~~~~~~~~~~~~~~~~~~~~~~~~~~

Auto3D refuses to overwrite an existing output file by default. Pass
``-f``/``--force`` on the CLI or ``overwrite=True`` in Python, or pick a new
``-o``/``output`` path. Overwriting the input file itself is always refused.

Invalid SMILES or Missing/Duplicate Molecule IDs (Exit 2)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Validate your input file before running:

.. code:: console

   auto3d validate input.smi
   auto3d validate input.smi --json

Configuration Validation Errors (Exit 2)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``Auto3DConfig`` uses ``extra="forbid"`` and rejects unknown keys or legacy
3.x flat keys (such as ``optimizing_engine`` or ``use_gpu``). Generate a fresh
4.0 YAML file and validate it:

.. code:: console

   auto3d config init -p balanced -o auto3d.yaml
   auto3d config validate auto3d.yaml

Model and Optimization Issues
-----------------------------

Offline Cache Miss (Exit 5)
~~~~~~~~~~~~~~~~~~~~~~~~~~~

AIMNet2 weights download to ``~/.cache/aimnet`` (override with
``AIMNET_CACHE_DIR``). With ``--offline`` or ``AUTO3D_OFFLINE=1``, Auto3D
refuses network downloads and exits 5 if the requested weights are missing or
fail SHA-256 verification. Warm the cache on a connected host with
``auto3d models test aimnet2 --device cpu``.

Custom Model Rejected at Load (``ModelLoadError``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Auto3D 4.0 unified the custom NNP contract to ``forward(self, coords, species,
charges)`` (**coords first**) and requires instance attributes
``self.coord_pad`` and ``self.species_pad``. If your model uses the 3.x
``(species, coords, charges)`` order, swap the first two parameters and re-save
(see :doc:`custom_nnp`).

Optimization Not Converging or ``OptimizationError`` (Exit 7)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

1. Increase ``--max-steps`` (e.g. ``5000``) or relax ``--force-tol`` (e.g. ``0.02``).
2. Run with ``-v/--verbose`` to inspect per-chunk logs and full tracebacks.
3. Verify all elements are supported by your chosen engine (``auto3d models info <engine>``).

CLI Command Not Found
~~~~~~~~~~~~~~~~~~~~~

Run Auto3D as a module if the scripts directory is not on ``PATH``:

.. code:: console

   python -m Auto3D.cli.app run input.smi --k 1

Collecting Debug Information
----------------------------

.. code:: python

   import sys
   import torch
   import Auto3D

   print("Python:", sys.version)
   print("Auto3D:", Auto3D.__version__)
   print("PyTorch:", torch.__version__)
   print("CUDA available:", torch.cuda.is_available())
   if torch.cuda.is_available():
       print("CUDA version:", torch.version.cuda)
       print("GPU 0:", torch.cuda.get_device_name(0))
