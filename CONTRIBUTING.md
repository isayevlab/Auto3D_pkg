# Contributing to Auto3D

Thank you for your interest in contributing to Auto3D! This guide covers the
development setup, quality gates, architecture boundaries, and plugin extension
patterns for Auto3D 4.0.

## Table of Contents

- [Code of Conduct](#code-of-conduct)
- [Getting Started](#getting-started)
- [Development Setup](#development-setup)
- [Quality Gates & Testing](#quality-gates--testing)
- [Architecture & Layer Boundaries](#architecture--layer-boundaries)
- [Extending Auto3D via Plugins](#extending-auto3d-via-plugins)
- [Benchmarking](#benchmarking)
- [Documentation](#documentation)
- [Submitting Changes](#submitting-changes)
- [Style Guide](#style-guide)

## Code of Conduct

Please be respectful and constructive in all interactions. We welcome
contributors of all experience levels.

## Getting Started

We welcome:

- **Bug reports**: Open an issue with a minimal reproducible example
- **Feature requests**: Open a discussion or issue to align on design first
- **Bug fixes & enhancements**: Submit a focused PR with tests and docs
- **Plugins & backends**: External packages can integrate via entry points
  without patching Auto3D core

Before starting large work, check
[existing issues](https://github.com/isayevlab/Auto3D_pkg/issues) and open a
brief proposal so we can review the approach early.

## Development Setup

### Prerequisites

- Python **3.11** or later (3.11–3.14 for `aimnet`)
- Git
- `pip` / `uv` or `conda`

### Setting Up Your Environment

1. **Fork and clone the repository**:

   ```bash
   git clone https://github.com/YOUR_USERNAME/Auto3D_pkg.git
   cd Auto3D_pkg
   ```

2. **Create and activate a virtual environment**:

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```

3. **Install in editable mode with developer and optional extras**:

   ```bash
   pip install -e ".[all]"    # equivalent to .[ani,ase,tui,dev,docs]
   ```

   For a minimal fast-test environment without `torchani` or docs tools,
   `pip install -e ".[dev]"` is sufficient.

4. **Install pre-commit hooks** (recommended):

   ```bash
   pre-commit install
   ```

5. **Configure `git blame` to ignore bulk formatting commits**:

   ```bash
   git config blame.ignoreRevsFile .git-blame-ignore-revs
   ```

### Verifying Your Setup

```bash
auto3d --version
auto3d doctor
pytest tests/
```

## Quality Gates & Testing

Every pull request must pass all blocking CI checks:

```bash
# 1. Lint and format check (ruff is pinned at 0.15.9 across pyproject.toml, pre-commit, and CI)
ruff check src/Auto3D/ tests/
ruff format --check src/ tests/

# 2. Strict static type checking (blocking with 0 errors across src/Auto3D/)
mypy --no-incremental src/Auto3D/

# 3. Fast unit, contract, CLI, and architecture-boundary suite (default addopts: -m 'not slow')
pytest tests/

# 4. Real-NNP / GPU / multi-second integration suite
pytest -m slow tests/

# 5. Full suite (fast + slow)
pytest -m "" tests/

# 6. Sphinx documentation build (warnings are fatal, matching Read the Docs and CI)
sphinx-build -b html -W --keep-going docs/source docs/build/html
```

### CI Checks Overview

The required checks on `main` are:

- **`ruff`**: `ruff check src/Auto3D/ tests/` and `ruff format --check src/ tests/`.
- **`pytest (py3.11, ani=false)`** and **`pytest (py3.12, ani=true)`**: the fast
  unit and contract suite (`pytest tests/ -m "not slow"`), plus blocking
  `mypy --no-incremental src/Auto3D/` on the `ani=true` leg where optional
  dependency types (`torch`, `rdkit`, `numpy`, `ase`, `torchani`, `textual`) are installed.
- **`no-aimnet (conda package environment)`**: uninstalls `aimnet` and verifies
  bare import, test collection, potential registry/CLI/boundary tests, exit 3 on
  `aimnet2`, and bundled-weight `ani2xt` execution.
- **`slow tests (NNP integration)`**: partitions `@pytest.mark.slow` tests
  across parallel shards (`tests/test_orchestration_api.py`,
  `tests/test_potentials_security.py`, and the `rest` catch-all covering
  `tests/test_thermo.py`), verifies exact sharding via
  `.github/scripts/assert_slow_shards_partition.py`, and executes
  `example/single_point_energy.ipynb` with `nbmake`.

Additionally, `.github/workflows/docs.yml` runs **`Build Documentation`** with
warnings treated as errors on documentation/source PRs, and `tests.yml` runs
`uv pin change detection` / `uv pin resolution` whenever `UV_VERSION` changes
(keep `UV_VERSION` synchronized between `.github/workflows/tests.yml` and
`.github/workflows/docs.yml`).

### Running Targeted Tests

```bash
# Run one test module
pytest tests/test_foundation_io.py

# Run one test function or class
pytest tests/test_foundation_io.py::TestAuto3DConfig::test_selection_exclusivity_presets_and_validated_overrides

# Run a single @pytest.mark.slow test (clear default addopts filter with -m "")
pytest -m "" tests/test_orchestration_api.py::TestRealNNPEndToEnd

# Run with coverage
pytest --cov=Auto3D tests/
```

### Writing Tests

- Mark tests that load real neural network potentials, touch GPUs, or take
  multiple seconds with `@pytest.mark.slow`. All other unit, contract, CLI, and
  boundary tests run in the default fast suite.
- **Never use dotted-string `patch("Auto3D....")`**: import the target module
  and use `unittest.mock.patch.object(mod, "name", ...)` or
  `monkeypatch.setattr(mod, "name", ...)`. This is enforced by
  `tests/test_architecture_boundaries.py`.
- **Always pass `removeHs=False`** to `Chem.SDMolSupplier(path, removeHs=False)`
  when reading 3D conformers.
- Construct test inputs programmatically using `tmp_path` and helpers in
  `tests/helpers.py`.

Example:

```python
import pytest

from Auto3D import Auto3DConfig, ConfigurationError, SelectionConfig


def test_selection_config_validation() -> None:
    """SelectionConfig defaults to top_k=1 and rejects conflicting selectors."""
    cfg = Auto3DConfig()
    assert cfg.potential == "aimnet2"
    assert cfg.selection.top_k == 1

    with pytest.raises(ConfigurationError):
        SelectionConfig(top_k=1, window_kcal_mol=5.0)
```

## Architecture & Layer Boundaries

Auto3D enforces a strict **7-layer acyclic DAG** verified by AST inspection in
`tests/test_architecture_boundaries.py`. Imports must only point downward (even
inside function bodies — zero upward imports and zero module cycles):

```text
L6 cli/ + Auto3D/__main__.py
  -> L5 api/ + Auto3D/__init__.py + Auto3D/plugins.py + Auto3D/ase.py
    -> L4 orchestration/
      -> L3 engines/          (L0-L2 + PyTorch; ASE optional ONLY in engines/thermo/ase_bridge.py)
        -> L2 domain/         (L0-L1 + RDKit + NumPy ONLY)
          -> L1 io/           (L0 + RDKit ONLY)
            -> L0 foundation/ (pure stdlib + pydantic ONLY)
```

Key invariants:

- `L0 foundation/` never imports `rdkit`, `torch`, `numpy`, or `ase`.
- `L1 io/` never imports `numpy`, `torch`, `ase`, or `textual`; `L2 domain/` never imports `torch`, `ase`, `rich`, or `textual`.
- Optional runtime extras stay strictly isolated: `ase` is allowed only in `engines/thermo/ase_bridge.py`, and `textual` is allowed only under `cli/tui/`.
- `Auto3D`, `Auto3D.plugins`, and `Auto3D.ase` stay pure stdlib at import time
  via PEP 562 lazy `__getattr__`.
- Core runtime dependencies stay at 8 packages (`numpy`, `rdkit`, `torch`,
  `aimnet`, `pyyaml`, `pydantic`, `typer`, `rich`). Do not reintroduce `pandas`,
  `requests`, `tqdm`, `psutil`, or `Send2Trash`.

## Extending Auto3D via Plugins

Auto3D exposes typed protocols, base classes, and registrars in `Auto3D.plugins`
backed by `importlib.metadata` entry points across five extension groups:

| Entry-point group | Protocol / base | Registrar (`Auto3D.plugins`) |
|---|---|---|
| `auto3d.potentials` | `Potential`, `BaseAutogradPotential`, `PotentialSpec`, `PotentialFamily` | `register_potential`, `register_potential_family` |
| `auto3d.optimizers` | `StepOptimizer` | `register_optimizer` |
| `auto3d.isomers` | `IsomerBackend` | `register_isomer_backend` |
| `auto3d.tautomers` | `TautomerBackend` | `register_tautomer_backend` |
| `auto3d.thermo` | `ThermoModel` | `register_thermo_model` |

External packages can declare entry points in their own `pyproject.toml`:

```toml
[project.entry-points."auto3d.potentials"]
my-nnp = "my_package.auto3d_plugin:SPEC"
```

Verify discovery with `auto3d plugins` (zero-torch inspection). For the other
four entry-point groups (`optimizers`, `isomers`, `tautomers`, `thermo`), expose
an `Auto3D.plugins.Entry(...)` or a registrar function — see
[docs/source/guides/plugins.rst](docs/source/guides/plugins.rst) for complete
examples.

## Benchmarking

`scripts/bench_optimizer.py` is an opt-in micro-benchmark for the batched
geometry-optimization hot loop (`load_potential`, `optimize_mols`,
`OptimizationConfig`). It lives outside `tests/`, so it never runs in the test
suite or gates CI:

```bash
python scripts/bench_optimizer.py --potential aimnet2 --n 200 --steps 200
python scripts/bench_optimizer.py --potential ani2xt --n 50 --device cuda:0
```

It embeds a fixed seed of drug-like conformers with RDKit ETKDGv3 and reports
wall time, conformers/s, upper-bound conformer-steps/s, and peak memory.
Compare two runs of the same command on the same machine — do not commit
unmeasured cross-potential speed claims or rankings into docs or code.

## Documentation

Build the Furo-themed Sphinx documentation locally with warnings treated as
errors (matching CI and Read the Docs):

```bash
pip install -e ".[ase,ani,docs]"
sphinx-build -b html -W --keep-going docs/source docs/build/html
```

- Install `ase` and `ani` alongside `docs` so `autodoc` can import every
  optional module cleanly.
- Use Google-style docstrings for public functions and classes.
- Every `Chem.SDMolSupplier(...)` example in docs, `README.md`, and `example/` must pass `removeHs=False`.

## Submitting Changes

### Branching & Commits

1. Branch from `main`:

   ```bash
   git checkout -b feature/your-feature-name
   # or: git checkout -b fix/issue-description
   ```

2. Keep commits focused with clear messages (`feat:`, `fix:`, `docs:`, `test:`,
   `refactor:`, `chore:`).
3. Rebase onto the latest `origin/main` before opening or updating a PR.

### PR Checklist

- [ ] `ruff check src/Auto3D/ tests/` and `ruff format --check src/ tests/` pass
- [ ] `mypy --no-incremental src/Auto3D/` passes with 0 errors
- [ ] `pytest tests/` passes (and `pytest -m slow tests/` when touching NNP/pipeline/thermo paths)
- [ ] `sphinx-build -b html -W --keep-going docs/source docs/build/html` passes when touching public APIs or docs
- [ ] New behavior is covered by tests and documented

## Style Guide

- **Line length**: 100 characters max (`ruff format`)
- **Imports**: Standard library, third-party, then `Auto3D` (enforced by Ruff `I`)
- **Typing**: Strict PEP 484 / PEP 604 type hints (`X | Y`, `from __future__ import annotations`); `mypy --no-incremental src/Auto3D/` must pass with 0 errors
- **Naming**: `snake_case` for functions/modules/variables and canonical potential/property identifiers, `PascalCase` for classes, `UPPER_CASE` for constants

## Getting Help

- **Questions**: [GitHub Discussions](https://github.com/isayevlab/Auto3D_pkg/discussions)
- **Bugs**: [GitHub Issues](https://github.com/isayevlab/Auto3D_pkg/issues)
- **Security**: See [SECURITY.md](SECURITY.md)

Thank you for contributing to Auto3D!
