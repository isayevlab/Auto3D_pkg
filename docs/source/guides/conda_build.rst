Building the Conda Package
==========================

This page is for packagers maintaining the conda-forge package. To install
Auto3D as a user, see :doc:`../installation`.

.. important::

   **The conda-forge recipe deliberately excludes ``aimnet``.** conda-forge
   requires every runtime dependency to exist as a conda package, and
   ``aimnet``'s dependency ``nvalchemi-toolkit-ops`` is pip-only. To keep a
   plain ``conda install`` immediately usable, ``requirements.run`` mirrors
   ``pyproject.toml``'s core dependencies minus ``aimnet`` and adds
   ``torchani`` (``ani2x``/``ani2xt``). Native thermochemistry in Auto3D 4.0
   is ASE-free, so ``ase`` is not a mandatory conda runtime dependency (users
   who need ASE interop can install ``ase >=3.23.0`` separately). Users add
   AIMNet2 inside the same conda environment with ``pip install aimnet``
   (requires Python 3.11–3.14; ``aimnet``'s dependency
   ``nvalchemi-toolkit-ops`` does not yet support Python 3.15+). A fully
   conda-native AIMNet2 install requires conda-forge feedstocks for
   ``nvalchemi-toolkit-ops`` and ``aimnet``.

The Recipe
----------

``conda-recipe/meta.yaml`` lives alongside ``pyproject.toml`` so dependency
changes stay synchronized. conda-forge builds from a separate feedstock
repository (``conda-forge/auto3d-feedstock``); the in-tree recipe is the
reference copy updated on each release.

The feedstock copy differs in two expected ways: it expresses the Python floor
via conda-forge's ``python_min`` variable (`CFEP-25
<https://github.com/conda-forge/cfep/blob/main/cfep-25.md>`_), and it maintains
the feedstock's ``recipe-maintainers`` list.

Building Locally
----------------

.. code-block:: console

   conda install -n base conda-build
   conda build conda-recipe/ -c conda-forge

The build's test phase runs completely offline: it imports ``Auto3D`` (pure
stdlib at import time) and executes four offline CLI smoke checks
(``auto3d --version``, ``auto3d --help``, ``auto3d potentials list``, and
``auto3d doctor``). It deliberately omits ``pip check`` because the PyPI
metadata declares ``aimnet`` while the conda package intentionally omits it.

To test against your local working tree instead of a published sdist,
temporarily replace the ``url`` and ``sha256`` keys under ``source:`` with
``path: ..``.

Updating the Recipe for a Release
---------------------------------

1. Bump ``version`` in ``conda-recipe/meta.yaml``.
2. Replace ``sha256`` using the PyPI JSON API (never hash a locally built
   sdist):

   .. code-block:: console

      curl -s https://pypi.org/pypi/Auto3D/json \
        | python -c "import json,sys; d=json.load(sys.stdin); \
          print(next(f['digests']['sha256'] for f in d['releases'][d['info']['version']] \
          if f['filename'].endswith('.tar.gz')))"

3. Verify ``requirements.run`` matches ``pyproject.toml`` (the only package
   name difference between PyPI and conda-forge is ``torch`` -> ``pytorch``):

   .. code-block:: console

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

   Expect ``['aimnet']`` on the first line and ``['torchani']`` on the second.
   Note that this snippet compares package names only—compare minimum version
   specifiers between ``pyproject.toml`` and ``conda-recipe/meta.yaml``
   manually.
4. Open the feedstock PR **from a fork** of ``conda-forge/auto3d-feedstock``,
   never from a branch pushed directly to the feedstock repository (direct
   pushes trigger channel uploads before review).
