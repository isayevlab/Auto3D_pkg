# **Auto3D**

[![PyPI](https://img.shields.io/pypi/v/Auto3D)](https://pypi.org/project/Auto3D/)
[![PyPI - Downloads](https://img.shields.io/pypi/dm/Auto3D)](https://pypi.org/project/Auto3D/)
[![Docs](https://img.shields.io/readthedocs/auto3d)](https://auto3d.readthedocs.io/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![PyPI - License](https://img.shields.io/pypi/l/Auto3D)](https://github.com/isayevlab/Auto3D_pkg/blob/main/LICENSE)

![auto3d-white](https://github.com/user-attachments/assets/3184d31b-fb21-42d5-a1e0-611ccbf66ad2)

**SMILES in, low-energy 3D conformers out.** Auto3D 4.0 enumerates tautomers
and stereoisomers, embeds and optimizes conformers with neural network
potentials (`aimnet2`, `ani2x`, `ani2xt`, or custom plugins), removes
duplicates, computes native ASE-free ideal-gas RRHO/qRRHO thermochemistry,
and ranks ensembles by electronic or Gibbs free energy — in one command or one
function call.

```bash
pip install "Auto3D>=4.0"
auto3d run molecules.smi -k 3
```

---

## Installation

```bash
pip install "Auto3D>=4.0"                  # core: aimnet2 family + native thermochemistry + Rich CLI
pip install "Auto3D[ani]>=4.0"             # + torchani (ani2x / ani2xt)
pip install "Auto3D[ase]>=4.0"             # + optional Auto3D.ase Calculator / BFGS bridge
pip install "Auto3D[tui]>=4.0"             # + interactive Textual TUI workbench
pip install "Auto3D[ani,ase,tui]>=4.0"     # all optional runtime extras
```

Requires **Python ≥ 3.11** and **PyTorch ≥ 2.8** with a lean 8-package core
footprint (`numpy`, `rdkit`, `torch`, `aimnet`, `pyyaml`, `pydantic`, `typer`,
`rich`). For GPU acceleration, install a CUDA-enabled PyTorch build first.
AIMNet2 weights download and SHA-256 verify into `~/.cache/aimnet` on first use
(override with `AIMNET_CACHE_DIR`, or pre-fetch with `auto3d potentials fetch`).

<details>
<summary><b>Using conda?</b> Install from conda-forge, then add AIMNet2 with pip.</summary>

The conda-forge package omits `aimnet` because its dependency
`nvalchemi-toolkit-ops` is pip-only. It ships with `ani2x`/`ani2xt`
(`torchani`) and native ASE-free thermochemistry working out of the box; add
AIMNet2 inside the same environment with one pip command:

```bash
conda install -c conda-forge auto3d
pip install aimnet                         # adds the aimnet2 family
```

To install with pip inside a conda environment instead, `installation.yml`
sets up Python 3.11–3.14 with `Auto3D[ani,ase]>=4.0`:

```bash
conda env create --file installation.yml --name auto3D
conda activate auto3D
```

</details>

---

## Quick start

### Python

`generate_conformers` accepts a single SMILES string, sequences of SMILES or
`Chem.Mol`, `{id: smiles}` mappings (all running in memory with zero disk I/O),
or a `Path` to a `.smi`/`.sdf` file:

```python
from pathlib import Path
from Auto3D import Auto3DConfig, compute_thermo, generate_conformers

# Single SMILES in memory (zero disk I/O; default potential="aimnet2", top_k=1)
res = generate_conformers("CCO")
best = res.lowest_energy()

# File run with explicit top-k selection, Boltzmann analysis, and SDF export
res = generate_conformers(Path("mols.smi"), potential="aimnet2", top_k=3)
weights = res.boltzmann_weights(temperature_k=298.15)
res.to_sdf("conformers.sdf", overwrite=True)

# Native ASE-free qRRHO thermochemistry (preserves full MolThermoResult on .records)
thermo = compute_thermo(res.to_mols(), potential="aimnet2", model="grimme", temperature_k=298.15)
for rec in thermo.records:
    print(rec.mol.GetProp("_Name"), rec.terms.gibbs_hartree if rec.terms else rec.failed_reason)

# Structured immutable configuration (valid by default; supports presets and YAML/JSON/TOML)
cfg = Auto3DConfig.preset("balanced").with_overrides(
    potential="aimnet2-2025",
    compute={"device": "auto"},
)
res = generate_conformers(Path("mols.smi"), config=cfg)
```

Every workflow returns a frozen, Pythonic result object (`ConformerResult`,
`EnergyResult`, `OptimizeResult`, `ThermoResult`, `TautomerResult`) supporting
`len(res)`, iteration, indexing, `.ok`, `.raise_for_failures()`,
`.by_molecule()`, `.energies()`, `.relative_energies()`, `.boltzmann_weights()`,
`.lowest_energy()`, `.lowest_by_molecule()`, `.to_records()`, `.to_mols()`,
`.to_sdf()`, `.to_json()`, Rich rendering, and Jupyter HTML tables.

### Command line

```bash
# Generate top-3 conformers from a file (default potential: aimnet2, default top-k: 1)
auto3d run molecules.smi -k 3

# Inline SMILES piped directly into native Grimme qRRHO thermochemistry over stdio
auto3d run -s "CCO" -k 3 -o - | auto3d thermo - --model grimme

# Inspect conformer ensembles, Boltzmann populations, and 2D Braille structures
auto3d inspect conformers.sdf --mol aspirin

# Discover potentials, plugins, and environment/GPU readiness (zero PyTorch startup)
auto3d potentials list
auto3d potentials info aimnet2-nse --periodic-table
auto3d plugins
auto3d doctor

# Launch the optional interactive Textual workbench (requires Auto3D[tui])
auto3d tui conformers.sdf
```

`--device` defaults to `auto` (`cuda:0` when CUDA is available, otherwise
`cpu`). Multi-GPU runs accept comma-separated indices (`--device cuda:0,cuda:1`).
Explicitly requesting `--device cuda` or `--device cuda:N` when CUDA is
unavailable or out of range is a **fatal error (exit 4)**, never a silent
fallback.

---

## Two-tier Terminal UX

Auto3D provides two complementary terminal interfaces without bloating core
dependencies:

1. **Rich Live Dashboard (built into core)**: `auto3d run`, `energy`, `optimize`,
   `thermo`, and `tautomers generate` render a live stage-and-convergence
   dashboard on interactive TTYs and automatically degrade to clean plain output
   when piped, running under CI, or when `AUTO3D_PROGRESS=off` / `--progress off`
   is set. Every command also supports `--json` (machine-readable output with
   stdout isolated from third-party import noise) and `-q/--quiet`.
2. **Interactive Textual Workbench (`Auto3D[tui]`)**: installing the optional
   `textual>=8.0.0` extra enables `auto3d tui [PATH]` and
   `auto3d inspect <file.sdf> -i` for full-screen interactive exploration of
   conformer ensembles, Boltzmann distributions, thermochemistry diagnostics,
   and runs.

---

## Commands & Python API

Every core workflow is exposed both as a CLI command and as a lazily loaded
top-level symbol in `Auto3D` (with 12 self-contained notebooks in
[`example/`](example/)):

| CLI command | Purpose | Python API |
|---|---|---|
| `auto3d run` | Generate conformers from `.smi`/`.sdf`, `-s/--smiles`, or stdin (`-`) | `generate_conformers` |
| `auto3d energy` | Single-point electronic energies (no backward pass) | `compute_energy` |
| `auto3d optimize` | Batched geometry optimization of existing 3D structures | `optimize_geometry` |
| `auto3d thermo` | Native ASE-free RRHO / Truhlar & Grimme qRRHO thermochemistry | `compute_thermo` |
| `auto3d tautomers generate\|select\|enumerate` | Enumerate 2D tautomers, generate 3D conformers, and rank tautomers | `generate_tautomers`, `select_tautomers`, `enumerate_tautomers` |
| `auto3d inspect` | Ensemble Boltzmann summary, 2D structure preview, `.sdf`/`.csv`/`.tsv`/`.json` export | `result.boltzmann_weights()`, `result.to_records()` |
| `auto3d validate` | Validate `.smi`/`.sdf` inputs and optional potential compatibility | `validate_input` |
| `auto3d potentials list\|info\|fetch\|test` | List, inspect, download/verify weights, and smoke-test potentials | `list_potentials`, `get_potential_info`, `fetch_potential`, `test_potential`, `load_potential` |
| `auto3d plugins` | Inspect built-in backends and installed entry-point plugins | `Auto3D.plugins` |
| `auto3d config init\|show\|validate\|schema` | Create, display, validate, and export JSON Schema for configs | `Auto3DConfig` |
| `auto3d doctor` | Zero-torch environment, cache, plugin, and GPU diagnostics | — |
| `auto3d tui` | Interactive Textual workbench (`Auto3D[tui]`) | — |

Standalone ranking/deduplication is also available in Python via
`rank_conformers(...)`.

### CLI exit codes

| Code | Meaning |
|---|---|
| `0` | Success |
| `1` | Unexpected internal error |
| `2` | Configuration, input validation, file format, or output-exists error |
| `3` | Missing optional dependency (`aimnet`, `torchani`, `ase`, `openeye`, `textual`) |
| `4` | Requested GPU unavailable or index out of range |
| `5` | Potential load, offline cache miss, or numerical error |
| `6` | Partial success (some molecules failed) |
| `7` | Geometry optimization error |
| `130` | Interrupted (`SIGINT` / Ctrl-C) |
| `143` | Terminated (`SIGTERM`) |

---

## Output files & SDF schema

- **File runs** (`auto3d run molecules.smi` or `generate_conformers(Path("molecules.smi"))`)
  create an isolated `<stem>_<timestamp>/` (or `<stem>_<job_name>/`) job
  directory next to the input containing `Auto3D.log` and `<stem>_out.sdf`. The
  job directory is created for chunk workspace and logs even when `-o/--output`
  writes the final SDF to a different path.
- **In-memory runs** (`generate_conformers("CCO")`, sequences/mappings of
  SMILES or `Chem.Mol`, `auto3d run -s ...`, or stdin `-`) write **zero files
  to disk** unless `output` / `-o` is explicitly provided.

All SDF properties follow the canonical lowercase `PropertyKey` (`StrEnum`)
schema:

| Property key (`PropertyKey`) | Meaning |
|---|---|
| `id` | Molecule / conformer identifier (alongside RDKit `_Name`) |
| `e_hartree`, `e_rel_kcal_mol` | Total and relative electronic energy (Hartree, kcal/mol) |
| `fmax_ev_a`, `converged`, `oscillating`, `opt_failed` | Optimizer force norm (eV/Å) and convergence diagnostics |
| `stereo_changed` | Whether stereochemistry changed during optimization |
| `zpe_hartree`, `h_hartree`, `s_hartree_per_k`, `g_hartree`, `g_rel_kcal_mol` | Ideal-gas RRHO/qRRHO thermodynamic state functions |
| `temperature_k`, `pressure_pa`, `thermo_model`, `thermo_convention` | Thermochemistry conditions and model metadata |
| `n_imaginary_modes`, `is_transition_state`, `thermo_failed` | Vibrational stationary-point diagnostics |
| `tautomer_rel_kcal_mol` | Relative energy among distinct tautomers (kcal/mol) |

`compute_thermo` / `auto3d thermo` runs natively without ASE using
`NativeBFGSRelaxer`, analytic or autograd Hessians, Eckart/Sayvetz
translation-rotation projection, and CODATA 2018 statistical mechanics under
`truhlar` (default entropy-only qRRHO), `grimme` (Grimme 2012 damped
free-rotor qRRHO), or `rrho` (harmonic RRHO). Optional ASE interoperability
(`Auto3DCalculator`, `ASEBFGSRelaxer`, `mol_to_atoms`) is exposed cleanly from
`Auto3D.ase` when `Auto3D[ase]` is installed.

---

## Neural network potentials

| Potential | Networks/step | Charge | Spin | Elements |
|---|---|---|---|---|
| **`aimnet2`** (default) | 1 | yes | no | H, B, C, N, O, F, Si, P, S, Cl, As, Se, Br, I |
| **`aimnet2-2025`** | 1 | yes | no | H, B, C, N, O, F, Si, P, S, Cl, As, Se, Br, I |
| **`aimnet2-nse`** | 1 | yes | yes | H, B, C, N, O, F, Si, P, S, Cl, As, Se, Br, I |
| **`aimnet2-pd`** | 1 | yes | no | H, B, C, N, O, F, Si, P, S, Cl, Se, Br, Pd, I |
| **`ani2x`** (`Auto3D[ani]`) | 8 (ensemble) | no | no | H, C, N, O, F, S, Cl |
| **`ani2xt`** (`Auto3D[ani]`) | 1 | no | no | H, C, N, O, F, S, Cl |

Select with `--potential` / `-p` on the CLI or `potential=...` in Python.
AIMNet2 models are served by [`aimnet`](https://github.com/isayevlab/aimnetcentral)
and SHA-256 verified on download; `auto3d potentials list --all` displays all
registered potentials. Because no cross-potential speed benchmark is maintained
in this repository, the table reports networks evaluated per step rather than an
unmeasured speed ranking.

---

## Plugin architecture

`Auto3D.plugins` provides a dedicated, lazily loaded plugin SDK backed by
`importlib.metadata` entry points so external packages can extend every stage
without patching Auto3D (`auto3d plugins` inspects all five registries):

| Entry-point group | Protocol / base | Built-ins |
|---|---|---|
| `auto3d.potentials` | `Potential`, `BaseAutogradPotential`, `PotentialSpec`, `PotentialFamily`, `CustomModule` | `aimnet2` family, `ani2x`, `ani2xt` |
| `auto3d.optimizers` | `StepOptimizer`, `FIRE` | `fire` (`auto3d` and `bitzek2006` presets) |
| `auto3d.isomers` | `IsomerBackend` | `rdkit`, `omega` |
| `auto3d.tautomers` | `TautomerBackend` | `rdkit`, `oechem` |
| `auto3d.thermo` | `ThermoModel` | `truhlar`, `grimme`, `rrho` |

You can also pass a local PyTorch model file directly via
`potential="/path/to/model.pt"` implementing `CustomModule`
(`forward(self, coords, species, charges) -> energies` in eV, with `coord_pad`
and `species_pad` attributes), or register custom components programmatically
via `Auto3D.plugins.register_potential`, `register_potential_family`,
`register_optimizer`, `register_isomer_backend`, `register_tautomer_backend`,
and `register_thermo_model`.

---

## Configuration

`Auto3DConfig()` is valid out of the box and groups settings into immutable
Pydantic v2 sub-configs (load/save `.yaml`, `.yml`, `.json`, or read `.toml` via
`from_file()` / `to_file()`):

| Section | Key fields (defaults) |
|---|---|
| Top-level | `potential="aimnet2"`, `job_name=None`, `keep_intermediates=False` |
| `selection` | `top_k=1`, `window_kcal_mol=None` (mutually exclusive), `rmsd_tol=0.3` |
| `isomers` | `backend="rdkit"`, `enumerate_stereo=True`, `max_conformers=None`, `threads=4`, `parallel="auto"`, `random_seed=42`, `embed_timeout_s=60` |
| `tautomers` | `enabled=False`, `backend="rdkit"` |
| `optimization` | `optimizer="fire"`, `max_steps=2000`, `force_tol=0.01`, `patience=250`, `batch_atoms=None` |
| `thermo` | `model="truhlar"`, `temperature_k=298.15`, `pressure_pa=101325.0`, `low_freq_cutoff_cm=100.0`, `imag_cutoff_cm=50.0`, `force_tol=2e-4`, `max_steps=2000`, `relative_gibbs=False` |
| `compute` | `device="auto"`, `memory_gb=None`, `molecules_per_gb=42`, `batch_atoms_per_gb=1024`, `execution="auto"`, `allow_tf32=False`, `compile_model=False`, `offline=False` |

Generate a starter configuration file with `auto3d config init -p balanced` or
export its JSON Schema with `auto3d config schema`.

---

## Documentation

[**auto3d.readthedocs.io**](https://auto3d.readthedocs.io/) ·
[Notebooks](example/) ·
[Issues](https://github.com/isayevlab/Auto3D_pkg/issues) ·
[Discussions](https://github.com/isayevlab/Auto3D_pkg/discussions) ·
[CONTRIBUTING.md](CONTRIBUTING.md) ·
[SECURITY.md](SECURITY.md)

## Citation

```bibtex
@article{liu2022auto3d,
    title={Auto3D: Automatic generation of the low-energy 3D structures with ANI neural network potentials},
    author={Liu, Zhen and Zubatiuk, Tetiana and Roitberg, Adrian and Isayev, Olexandr},
    journal={Journal of Chemical Information and Modeling},
    volume={62},
    number={22},
    pages={5373--5382},
    year={2022},
    publisher={ACS Publications},
    doi={10.1021/acs.jcim.2c00817}
}
```

## License

MIT — see [LICENSE](LICENSE).
