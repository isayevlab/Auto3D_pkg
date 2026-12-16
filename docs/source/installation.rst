Installation
============

Core Requirements
-----------------

Auto3D 4.0 has a compact core dependency footprint:

- **Python** >= 3.11 (3.11–3.14 recommended for full potential support including ``aimnet``)
- **NumPy** >= 1.21.0
- **RDKit** >= 2022.9.5 (stereoisomer/tautomer handling, ETKDGv3 embedding, SDF I/O)
- **PyTorch** >= 2.8 (batched optimization, single-point energies, and Hessians)
- **aimnet** >= 0.2 (installed automatically on Python < 3.15; downloads verified
  AIMNet2 weights on first use to ``~/.cache/aimnet``, overridable via
  ``AIMNET_CACHE_DIR``)
- **pydantic** >= 2.0, **pyyaml** >= 6.0, **typer** >= 0.12.4, **rich** >= 13.0.0

Native ideal-gas RRHO and quasi-harmonic qRRHO thermochemistry (Truhlar, Grimme,
and RRHO) is built in and requires **no ASE installation**.

.. note::

   **Python 3.11–3.14 recommended.** ``aimnet`` depends on
   ``nvalchemi-toolkit-ops``, which requires ``python_version < "3.15"``.
   On Python 3.15+, Auto3D installs without ``aimnet``; requesting an AIMNet2
   potential reports that Python constraint and exits with code ``3``. For the
   full potential catalog, use Python 3.11–3.14.

Installing with pip or uv
-------------------------

.. tab-set::

   .. tab-item:: pip

      .. code-block:: console

         pip install "Auto3D>=4.0"

   .. tab-item:: uv

      .. code-block:: console

         uv pip install "Auto3D>=4.0"

For NVIDIA GPU acceleration, install a CUDA-enabled PyTorch build matching your
driver before or alongside Auto3D (for example,
``pip install torch --index-url https://download.pytorch.org/whl/cu128``).

Installing with conda-forge
---------------------------

.. code-block:: console

   conda install -c conda-forge auto3d
   pip install aimnet   # adds the AIMNet2 potential family

.. note::

   **The conda-forge package omits ``aimnet`` by design.** Because
   ``nvalchemi-toolkit-ops`` is pip-only, the conda-forge build ships with
   ``torchani`` (``ani2x`` and ``ani2xt``) and native ASE-free thermochemistry
   working out of the box. Running ``pip install aimnet`` inside the same conda
   environment enables AIMNet2. For packagers, see :doc:`guides/conda_build`.

To create a dedicated conda environment from the repository's environment file
(which pins ``python>=3.11,<3.15`` and installs ``Auto3D[ani,ase]>=4.0``; the
default environment name is ``auto3D`` if ``--name`` is omitted):

.. code-block:: console

   git clone https://github.com/isayevlab/Auto3D_pkg.git
   cd Auto3D_pkg
   conda env create --file installation.yml --name auto3D
   conda activate auto3D

Optional Extras
---------------

Install optional extras with standard bracket syntax:

.. list-table::
   :header-rows: 1
   :widths: 14 40 46

   * - Extra
     - Command
     - Purpose
   * - ``[ani]``
     - ``pip install "Auto3D[ani]>=4.0"``
     - TorchANI (``torchani>=2.8``) ``ani2x`` (8-model ensemble) and bundled
       ``ani2xt`` potentials.
   * - ``[ase]``
     - ``pip install "Auto3D[ase]>=4.0"``
     - Optional ASE interoperability (``ase>=3.23.0``) via :mod:`Auto3D.ase`
       (``Auto3DCalculator``, ``ASEBFGSRelaxer``, ``mol_to_atoms``). Native
       thermochemistry does **not** require ASE.
   * - ``[tui]``
     - ``pip install "Auto3D[tui]>=4.0"``
     - Optional interactive 4-tab Textual terminal workbench
       (``textual>=8.0.0``; ``auto3d tui`` / ``auto3d inspect -i``).
   * - ``[dev]``
     - ``pip install -e ".[dev]"``
     - Testing, typing, and linting tools (``pytest>=7.0``,
       ``pytest-cov>=4.0``, ``pytest-timeout>=2.3``, ``mypy>=1.0``,
       ``ruff==0.15.9``, ``pre-commit>=3.0``, ``nbmake>=1.5``).
   * - ``[docs]``
     - ``pip install -e ".[docs]"``
     - Sphinx documentation build stack (``sphinx>=7.1.0``, ``furo>=2024.8``,
       ``sphinx-copybutton>=0.5``, ``sphinx-design>=0.6``,
       ``sphinx-autodoc-typehints>=2.0``, ``nbsphinx>=0.9.0``).
   * - ``[all]``
     - ``pip install "Auto3D[all]>=4.0"`` or ``pip install -e ".[all]"``
     - Convenience meta-extra installing all optional extras together
       (``ani``, ``ase``, ``tui``, ``dev``, ``docs``).

Commercial OpenEye Toolkits
~~~~~~~~~~~~~~~~~~~~~~~~~~~

To enable the optional ``omega`` isomer backend and ``oechem`` tautomer backend:

.. code-block:: console

   conda install -c openeye openeye-toolkits
   export OE_LICENSE=/path/to/oe_license.txt

Verify Installation
-------------------

Run ``auto3d doctor`` to inspect Python, CPU/RAM, detected GPUs, installed
core/optional packages, potential weight caches, and registered plugin groups
without initializing PyTorch or CUDA:

.. code-block:: console

   auto3d --version
   auto3d doctor
   auto3d potentials list
   auto3d potentials test aimnet2 --device cpu

On air-gapped systems, prefetch weights once on a connected machine before
running with ``--offline`` (see :doc:`guides/hpc`):

.. code-block:: console

   auto3d potentials fetch --all-featured
