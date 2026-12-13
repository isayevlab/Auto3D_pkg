Quick Start Guide
=================

Get up and running with Auto3D 4.0 in 5 minutes.

Installation
------------

**Option 1: pip**

.. code:: console

   pip install "Auto3D>=4.0"

**Option 2: uv**

.. code:: console

   uv pip install "Auto3D>=4.0"

**Option 3: conda environment**

.. code:: console

   # From conda-forge (+ pip install aimnet for AIMNet2):
   conda install -c conda-forge auto3d
   pip install aimnet

   # Or from a clone of the repository:
   conda env create -f installation.yml

Verify installation:

.. code:: console

   auto3d --version
   auto3d models list

Your First Conformer
--------------------

Create a file ``molecules.smi`` with SMILES strings and molecule IDs:

.. code:: text

   CCO ethanol
   c1ccccc1 benzene
   CC(=O)O acetic_acid

Generate conformers:

.. code:: console

   auto3d run molecules.smi --k 1

Auto3D uses ``--device auto`` by default (``cuda:0`` when CUDA is available,
otherwise ``cpu``) and generates the lowest-energy conformer for each molecule.

Understanding the Output
------------------------

Auto3D creates a timestamped folder next to the input:

.. code:: text

   molecules_20261213-120000-123456/
   ├── molecules_out.sdf      # Final optimized conformers
   └── Auto3D.log             # Processing log

Each conformer in the output SDF carries:

- Optimized 3D coordinates (with explicit hydrogens)
- Total electronic energy in Hartree (``E_tot``)
- Relative energy in kcal/mol (``E_rel(kcal/mol)``)
- Molecule name (``_Name``) and stable conformer identifier (``ID``) — the
  input SMILES is not written to the output

Inspect in Python (always pass ``removeHs=False``):

.. code:: python

   from rdkit import Chem

   mols = list(Chem.SDMolSupplier("molecules_out.sdf", removeHs=False))
   for mol in mols:
       name = mol.GetProp("_Name")
       energy = float(mol.GetProp("E_tot"))
       print(f"{name}: {energy:.6f} Hartree")

Common Use Cases
----------------

.. code:: console

   # Top-5 lowest-energy conformers per molecule
   auto3d run molecules.smi --k 5

   # All conformers within 3.0 kcal/mol of the minimum
   auto3d run molecules.smi --window 3.0

   # Force CPU or target specific GPUs
   auto3d run molecules.smi --k 1 --device cpu
   auto3d run molecules.smi --k 1 --device cuda:0,cuda:1

   # Native ASE-free thermochemistry (Truhlar or Grimme qRRHO)
   auto3d thermo molecules_out.sdf --thermo-model grimme --relative-gibbs

Python API
----------

``generate_conformers`` handles both file paths and in-memory SMILES/RDKit
molecules:

.. code:: python

   from Auto3D import generate_conformers

   # File-based run
   res = generate_conformers("molecules.smi", k=1, device="auto")
   print(f"Wrote {res.n_conformers} conformers to {res.output_path}")

   # In-memory run (no job directory created)
   mem = generate_conformers(["CCO", "c1ccccc1", "CC(=O)O"], k=1, device="cpu")
   for mol in mem.to_mols():
       print(f"{mol.GetProp('_Name')}: {mol.GetProp('E_tot')} Hartree")

Choosing a Model
----------------

.. list-table::
   :widths: 18 32 16 34
   :header-rows: 1

   * - Engine
     - Best For
     - Networks/step
     - Elements
   * - ``aimnet2`` (``AIMNET``)
     - General use, charged molecules (default)
     - 1
     - H, B, C, N, O, F, Si, P, S, Cl, As, Se, Br, I
   * - ``aimnet2-2025``
     - Non-covalent interactions (B97-3c)
     - 1
     - H, B, C, N, O, F, Si, P, S, Cl, As, Se, Br, I
   * - ``aimnet2-nse``
     - Open-shell radicals / triplets
     - 1
     - H, B, C, N, O, F, Si, P, S, Cl, As, Se, Br, I
   * - ``aimnet2-pd``
     - Palladium organometallics
     - 1
     - H, B, C, N, O, F, Si, P, S, Cl, Se, Br, Pd, I
   * - ``ANI2x``
     - Neutral organic molecules (``Auto3D[ani]``)
     - 8 (ensemble)
     - H, C, N, O, F, S, Cl
   * - ``ANI2xt``
     - Neutral organic screening (``Auto3D[ani]``)
     - 1
     - H, C, N, O, F, S, Cl

No engine speed benchmark is maintained in this repository; the table reports
the number of neural networks evaluated per step. Time your own workload when
choosing an engine.

.. code:: console

   auto3d run molecules.smi --k 1 --engine ANI2xt

Configuration Files
-------------------

.. code:: console

   auto3d config init -p balanced -o auto3d.yaml
   auto3d run molecules.smi -c auto3d.yaml

Example ``auto3d.yaml``:

.. code:: yaml

   engine: aimnet2
   selection:
     k: 5
     rmsd_tol: 0.3
   isomers:
     enumerate: true
   compute:
     device: auto

Troubleshooting
---------------

- **No module named 'Auto3D'**: verify ``pip show Auto3D`` in your active environment.
- **CUDA out of memory**: lower the batch size with ``--batch-atoms 4096`` or switch to ``--device cpu``.
- **Missing optional ANI engines**: install ``pip install "Auto3D[ani]>=4.0"``.

Next Steps
----------

- :doc:`../usage` — Complete Python and CLI usage guide
- :doc:`../cli` — Full CLI reference and exit codes
- :doc:`../advanced_usage` — Multi-GPU, plugins, thermochemistry, and tuning
- :doc:`../migration-4.0` — Upgrading from Auto3D 3.x
- :doc:`../example/tutorial` — Jupyter notebook tutorial
