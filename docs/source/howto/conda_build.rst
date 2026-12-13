Building the conda package
==========================

This page is for packagers. If you want to install Auto3D, see
:doc:`../installation`.

.. important::

   **The recipe deliberately excludes ``aimnet``.** conda-forge requires every
   runtime dependency to exist as a conda package, and ``aimnet``'s dependency
   ``nvalchemi-toolkit-ops`` is pip-only. To keep a plain ``conda install``
   immediately usable, ``requirements.run`` mirrors ``pyproject.toml``'s 8 core
   dependencies minus ``aimnet`` and adds ``torchani`` (ANI2x/ANI2xt). Native
   thermochemistry in Auto3D 4.0 is ASE-free, so ``ase`` is no longer a
   mandatory conda run dependency (users who need ASE interop can install
   ``ase >=3.23.0`` separately). AIMNet2 is added inside the same environment
   with ``pip install aimnet``.

The Recipe
----------

``conda-recipe/meta.yaml`` lives next to ``pyproject.toml`` so dependency
changes stay synchronized. conda-forge builds from a separate feedstock
repository (``conda-forge/auto3d-feedstock``); the in-tree recipe is the
reference copy updated on each release.

The feedstock copy differs in two expected ways: it expresses the Python floor
via conda-forge's ``python_min`` variable (`CFEP-25
<https://github.com/conda-forge/cfep/blob/main/cfep-25.md>`_), and it maintains
the feedstock's ``recipe-maintainers`` list.

Building Locally
----------------

.. code:: console

   conda install -n base conda-build
   conda build conda-recipe/ -c conda-forge

The build's test phase runs completely offline: it imports ``Auto3D`` (pure
stdlib at import time) and executes ``auto3d --help`` and ``auto3d models
list``. It deliberately omits ``pip check`` because the pip metadata declares
``aimnet`` while the conda package intentionally excludes it.

To test against your working tree instead of a published sdist, temporarily
replace ``source:`` with ``path: ..`` and remove ``sha256``.

Updating the Recipe for a Release
---------------------------------

1. Bump ``version`` in ``conda-recipe/meta.yaml``.
2. Replace ``sha256`` using the PyPI JSON API (never hash a locally built
   sdist):

   .. code:: console

      curl -s https://pypi.org/pypi/Auto3D/json \
        | python -c "import json,sys; d=json.load(sys.stdin); \
          print(next(f['digests']['sha256'] for f in d['releases'][d['info']['version']] \
          if f['filename'].endswith('.tar.gz')))"

3. Verify ``requirements.run`` matches ``pyproject.toml`` (only one package
   name differs between PyPI and conda-forge: ``torch`` -> ``pytorch``):

   .. code:: console

      python - <<'PY'
      import re, tomllib, pathlib, yaml
      raw = pathlib.Path("conda-recipe/meta.yaml").read_text()
      r = re.sub(r"{%.*?%}", "", raw)
      for a, b in (("{{ name|lower }}", "auto3d"), ("{{ version }}", "4.0.0"),
                   ("{{ name[0] }}", "a"), ("{{ name }}", "auto3d"),
                   ("{{ PYTHON }}", "python")):
          r = r.replace(a, b)
      run = {x.split()[0] for x in yaml.safe_load(r)["requirements"]["run"]} - {"python"}
      pypi = {re.split(r"[><=! ;]", x)[0].strip().lower()
              for x in tomllib.load(open("pyproject.toml", "rb"))["project"]["dependencies"]}
      mapped = {x.replace("pytorch", "torch") for x in run}
      print("in pyproject but not the recipe:", sorted(pypi - mapped) or "none")
      print("in the recipe but not pyproject:", sorted(mapped - pypi) or "none")
      PY

   Expect ``['aimnet']`` in the first line and ``['torchani']`` in the second.
4. Open the feedstock PR **from a fork** of ``conda-forge/auto3d-feedstock``,
   never from a branch pushed directly to the feedstock repository (direct
   pushes trigger channel uploads before review).
