Quick Start Guide
=================

Get up and running with Auto3D in 5 minutes.

Installation
------------

**Option 1: pip (simplest)**

.. code:: console

   pip install "Auto3D>=3.0"

**Option 2: uv (fastest)**

.. code:: console

   uv pip install "Auto3D>=3.0"

**Option 3: conda environment (Auto3D itself still installed by pip)**

.. code:: console

   # from a clone of the repository (creates a ready-to-use environment)
   conda env create -f installation.yml

Verify installation:

.. code:: console

   auto3d --version

Your First Conformer
--------------------

Create a file ``molecules.smi`` with SMILES strings:

.. code:: text

   CCO ethanol
   c1ccccc1 benzene
   CC(=O)O acetic_acid

Generate conformers:

.. code:: console

   auto3d run molecules.smi --k=1

This generates the lowest-energy conformer for each molecule.

Understanding the Output
------------------------

Auto3D creates a timestamped folder with results:

.. code:: text

   molecules_20260102-143052-123456/
   ├── molecules_out.sdf      # Final optimized conformers
   └── Auto3D.log             # Processing log

The output SDF file contains:

- Optimized 3D coordinates
- Energy in Hartree (``E_tot`` / ``E_tot(Hartree)`` property)
- Relative energy in kcal/mol (``E_rel(kcal/mol)`` property)
- The molecule name (``_Name``) and a stable ``ID`` -- but **not** the
  input SMILES, which is not written to the output

View in Python:

.. code:: python

   from rdkit import Chem

   mols = list(Chem.SDMolSupplier("molecules_out.sdf", removeHs=False))
   for mol in mols:
       name = mol.GetProp("_Name")
       energy = float(mol.GetProp("E_tot"))
       print(f"{name}: {energy:.6f} Hartree")

Common Use Cases
----------------

Generate Multiple Conformers
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Get top-5 lowest-energy conformers per molecule:

.. code:: console

   auto3d run molecules.smi --k=5

Energy Window Selection
~~~~~~~~~~~~~~~~~~~~~~~

Keep all conformers within 3 kcal/mol of the minimum:

.. code:: console

   auto3d run molecules.smi --window=3.0

Enable GPU Acceleration
~~~~~~~~~~~~~~~~~~~~~~~

For faster processing:

.. code:: console

   auto3d run molecules.smi --k=1 --gpu

Python API
----------

For programmatic access:

.. code:: python

   from Auto3D import Auto3DOptions, main

   if __name__ == "__main__":
       config = Auto3DOptions(
           path="molecules.smi",
           k=1,
           use_gpu=True,
       )
       output_path = main(config)
       print(f"Results saved to: {output_path}")

For small batches (< 150 molecules), use ``smiles2mols``:

.. code:: python

   from Auto3D import Auto3DOptions, smiles2mols

   smiles = ["CCO", "c1ccccc1", "CC(=O)O"]
   config = Auto3DOptions(k=1, use_gpu=False)
   mols = smiles2mols(smiles, config)

   for mol in mols:
       print(f"{mol.GetProp('_Name')}: {mol.GetProp('E_tot')} Hartree")

Choosing a Model
----------------

Auto3D supports three neural network potentials:

.. list-table::
   :widths: 15 30 20 35
   :header-rows: 1

   * - Model
     - Best For
     - Speed
     - Elements
   * - ``AIMNET``
     - General use, charged molecules
     - Fast (single model)
     - H, B, C, N, O, F, Si, P, S, Cl, As, Se, Br, I
   * - ``ANI2x``
     - Organic molecules
     - Slowest (8-model ensemble)
     - H, C, N, O, F, S, Cl
   * - ``ANI2xt``
     - Tautomers, screening
     - Fast (single model)
     - H, C, N, O, F, S, Cl

.. note::

   The speed column is qualitative. The one structural fact behind it: the
   ``ANI2x`` engine loads torchani's full **8-model ensemble**, so it evaluates
   eight networks per step, while ``AIMNET`` and ``ANI2xt`` are single models.
   No benchmark for these engines is maintained in this repository, so no
   speed ratio between them is quoted anywhere -- treat the ordering as
   unmeasured and time your own workload before choosing.

Specify with ``--engine``:

.. code:: console

   auto3d run molecules.smi --k=1 --engine=ANI2x

.. note::

   ``ANI2x`` / ``ANI2xt`` require the optional ani extra
   (``pip install "Auto3D[ani]"``). The ``AIMNET`` engine also accepts specific
   registry models (``aimnet2-2025``, ``aimnet2-nse``, ``aimnet2-pd``, ...) that
   download on first use to ``~/.cache/aimnet``; run ``auto3d models list`` to
   see them.

Configuration Files
-------------------

For reproducible workflows, use a YAML config:

.. code:: console

   # Generate template
   auto3d config init -o config.yaml

   # Edit config.yaml, then run
   auto3d run molecules.smi -c config.yaml

Example ``config.yaml``:

.. code:: yaml

   k: 5
   optimizing_engine: AIMNET
   use_gpu: true
   enumerate_isomers: true
   threshold: 0.3

Troubleshooting
---------------

"No module named 'Auto3D'"
~~~~~~~~~~~~~~~~~~~~~~~~~~

Ensure Auto3D is installed in your active environment:

.. code:: console

   pip show Auto3D

CUDA out of memory
~~~~~~~~~~~~~~~~~~

Reduce batch size or use CPU:

.. code:: console

   # Use CPU
   auto3d run molecules.smi --k=1 --no-gpu

   # Or reduce batch size in Python (per GB, clamped at 16,384; pair with memory on large GPUs)
   config = Auto3DOptions(path="molecules.smi", k=1, memory=8, batchsize_atoms=512)

Slow processing
~~~~~~~~~~~~~~~

1. Enable GPU: ``--gpu``
2. Use faster model: ``--engine=ANI2xt``
3. Reduce k: ``--k=1`` for screening

Next Steps
----------

- :doc:`../usage` - Complete parameter reference
- :doc:`../cli` - Full CLI documentation
- :doc:`../advanced_usage` - Custom models, multi-GPU, performance tuning
- :doc:`../example/tutorial` - Jupyter notebook tutorial
