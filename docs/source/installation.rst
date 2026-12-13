Installation
============

Minimum Dependencies
--------------------

Auto3D 4.0 has a lean 8-package core runtime footprint:

1. **Python >= 3.11**
2. `NumPy <https://numpy.org/>`__ >= 1.21.0
3. `RDKit <https://www.rdkit.org/docs/Install.html>`__ >= 2022.9.5 (isomer generation and SDF I/O)
4. `PyTorch <https://pytorch.org/get-started/locally/>`__ >= 2.8 (neural network optimization and Hessians)
5. ``aimnet`` >= 0.2 (installed automatically on Python 3.11–3.14; serves AIMNet2 models and downloads weights on first use to ``~/.cache/aimnet``, overridable via ``AIMNET_CACHE_DIR``)
6. ``pyyaml`` >= 6.0, ``pydantic`` >= 2.0, ``typer`` >= 0.12.0, ``rich`` >= 13.0.0

Native ideal-gas RRHO/qRRHO thermochemistry (Truhlar, Grimme, and RRHO) is
built in and requires **no ASE installation**.

.. note::

   **On Python 3.15, pip installs Auto3D without AIMNet2.** ``aimnet``'s
   dependency ``nvalchemi-toolkit-ops`` requires Python < 3.15, so the
   requirement carries ``python_version < "3.15"``, and requesting an AIMNet
   engine on 3.15 explains this and exits 3. For the full engine set, use
   Python 3.11–3.14.

Installing with pip or uv
-------------------------

.. code:: console

   # Using pip (core: AIMNet2 engines + native thermochemistry)
   pip install "Auto3D>=4.0"

   # Using uv
   uv pip install "Auto3D>=4.0"

Keep the ``>=4.0`` floor so pip reports any environment incompatibility loudly
rather than silently resolving an older pre-3.0 release that declared no
PyTorch or RDKit dependency.

For GPU acceleration, install a CUDA-enabled PyTorch build matching your driver
first (for example ``pip install torch --index-url https://download.pytorch.org/whl/cu128``).

Installing with conda
---------------------

**Option 1: conda-forge package**

.. code:: console

   conda install -c conda-forge auto3d
   pip install aimnet   # optional: adds the AIMNet2 engines

.. note::

   **The conda-forge package omits ``aimnet`` by design.** ``aimnet`` depends
   on ``nvalchemi-toolkit-ops``, which is pip-only. The conda package ships
   with ``torchani`` (ANI2x and ANI2xt) and native ASE-free thermochemistry
   working out of the box; adding ``pip install aimnet`` inside the same
   environment enables AIMNet2. For packaging details, see
   :doc:`howto/conda_build`.

**Option 2: pip inside a conda environment (``installation.yml``)**

To create a fresh Python 3.11–3.14 environment with ``Auto3D[ani,ase]>=4.0``
installed via pip:

.. code:: console

   git clone https://github.com/isayevlab/Auto3D_pkg.git
   cd Auto3D_pkg
   conda env create --file installation.yml --name auto3D
   conda activate auto3D

Optional Extras
---------------

**ANI2x and ANI2xt (``[ani]``)**

Install `TorchANI <https://github.com/aiqm/torchani>`__ >= 2.8 for the ANI2x
8-model ensemble and bundled ANI2xt potential:

.. code:: console

   pip install "Auto3D[ani]>=4.0"
   # or with conda:
   conda install -c conda-forge "torchani>=2.8"

**ASE interoperability (``[ase]``)**

Native ``compute_thermo`` and ``auto3d thermo`` do **not** need ASE. Install
the ``[ase]`` extra only if you want ``Auto3DCalculator``, ``ASEBFGSRelaxer``,
or ``mol_to_atoms`` from ``Auto3D.engines.thermo.ase_bridge``:

.. code:: console

   pip install "Auto3D[ase]>=4.0"
   # or with conda:
   conda install -c conda-forge "ase>=3.23.0"

**OpenEye Toolkits (commercial)**

For the optional ``omega`` isomer backend and ``oechem`` tautomer backend:

.. code:: console

   conda install -c openeye openeye-toolkits
   export OE_LICENSE=/path/to/oe_license.txt

Verify Installation
-------------------

.. code:: console

   auto3d --version
   auto3d models list
   auto3d models test aimnet2 --device cpu
