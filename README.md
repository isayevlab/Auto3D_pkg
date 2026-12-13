# **Auto3D**

[![PyPI](https://img.shields.io/pypi/v/Auto3D)](https://pypi.org/project/Auto3D/)
[![PyPI - Downloads](https://img.shields.io/pypi/dm/Auto3D)](https://pypi.org/project/Auto3D/)
[![Docs](https://img.shields.io/readthedocs/auto3d)](https://auto3d.readthedocs.io/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![PyPI - License](https://img.shields.io/pypi/l/Auto3D)](https://github.com/isayevlab/Auto3D_pkg/blob/main/LICENSE)

![auto3d-white](https://github.com/user-attachments/assets/3184d31b-fb21-42d5-a1e0-611ccbf66ad2)

**SMILES in, low-energy 3D conformers out.** Auto3D 4.0 enumerates tautomers
and stereoisomers, embeds and optimizes conformers with neural network
potentials (AIMNet2, ANI2x, ANI2xt, or custom plugins), removes duplicates,
computes native ASE-free ideal-gas RRHO/qRRHO thermochemistry, and ranks
results by energy — in one command or one function call.

```bash
pip install "Auto3D>=4.0"
auto3d run molecules.smi --k 1
```

That writes `molecules_<timestamp>/molecules_out.sdf`: the lowest-energy
conformer per input molecule, each carrying its energy and convergence metadata.

---

## Installation

```bash
pip install "Auto3D>=4.0"              # core: AIMNet2 engines + native thermochemistry
pip install "Auto3D[ani]>=4.0"         # + torchani (ANI2x / ANI2xt)
pip install "Auto3D[ase]>=4.0"         # + optional ASE Calculator / BFGS bridge
pip install "Auto3D[ani,ase]>=4.0"     # all optional chemistry extras
```

Requires **Python ≥ 3.11** and **PyTorch ≥ 2.8** with a lean 8-package core
footprint (`numpy`, `rdkit`, `torch`, `aimnet`, `pyyaml`, `pydantic`, `typer`,
`rich`). For GPU acceleration, install a CUDA-enabled PyTorch build first.
AIMNet2 weights download to `~/.cache/aimnet` on first use (override with
`AIMNET_CACHE_DIR`).

<details>
<summary><b>Using conda?</b> Install from conda-forge, then add AIMNet2 with pip.</summary>

The conda-forge package omits `aimnet` because its dependency
`nvalchemi-toolkit-ops` is pip-only. It ships with ANI2x/ANI2xt (`torchani`)
and native ASE-free thermochemistry working out of the box; add AIMNet2 inside
the same environment with one pip command:

```bash
conda install -c conda-forge auto3d
pip install aimnet                    # adds the AIMNet2 engines
```

To install with pip inside a conda environment instead, `installation.yml`
sets up Python 3.11–3.14 with `Auto3D[ani,ase]>=4.0`:

```bash
conda env create --file installation.yml --name auto3D
conda activate auto3D
```

Details: [Building the conda package](https://auto3d.readthedocs.io/en/latest/howto/conda_build.html).

</details>

## Quick start

**Command line**

```bash
auto3d run molecules.smi --k 5                  # top-5 conformers per molecule
auto3d run molecules.smi --window 3.0           # or everything within 3 kcal/mol
auto3d run molecules.smi --k 5 --device cpu     # force CPU
auto3d run molecules.smi --k 5 --device cuda:0,cuda:1  # multi-GPU
```

Exactly one of `--k` or `--window` is required. `--device` defaults to `auto`
(`cuda:0` when CUDA is available, otherwise `cpu`). Explicitly requesting
`--device cuda` or `--device cuda:N` when CUDA is unavailable or out of range
is a **fatal error (exit 4)**, never a silent fallback.

**Python**

`generate_conformers` handles both file paths and in-memory inputs (`Chem.Mol`,
sequences of SMILES or `Chem.Mol`, and `{id: smiles}` mappings):

```python
from Auto3D import Auto3DConfig, generate_conformers

# From a .smi or .sdf file
result = generate_conformers("molecules.smi", k=1)
print(result.output_path, result.n_conformers)

# Directly in memory from SMILES
result = generate_conformers(["CCO", "CCCO", "c1ccccc1"], k=1)
for mol in result.to_mols():
    print(mol.GetProp("_Name"), mol.GetProp("E_tot"), "Hartree")

# Full structured configuration (or preset / YAML)
config = Auto3DConfig.preset("balanced").with_overrides(
    engine="aimnet2",
    compute={"device": "auto"},
)
result = generate_conformers("molecules.smi", config=config)
```

`generate_conformers` returns a frozen `ConformerResult` carrying
`output_path`, `molecules`, `n_molecules`, `n_conformers`, `failures`,
`elapsed_seconds`, `job_dir`, and `.to_mols()`.

## Beyond conformer generation

Every core operation is available both as a CLI command and as a top-level
Python function (with matching notebooks in [`example/`](example/)):

| Command | Does | Python API |
|---|---|---|
| `auto3d run` | Generate conformers from SMILES/SDF | `generate_conformers` |
| `auto3d energy` | Single-point electronic energy (`E_hartree`, `E_tot`) | `compute_energy` |
| `auto3d optimize` | Geometry-optimize an existing SDF | `optimize_geometry` |
| `auto3d thermo` | Native RRHO / Truhlar & Grimme qRRHO thermochemistry | `compute_thermo` |
| `auto3d tautomers` | Enumerate and rank stable tautomers | `generate_tautomers`, `select_tautomers` |
| `auto3d validate` | Validate a `.smi`/`.sdf` input file | `validate_input` |
| `auto3d config init\|show\|validate` | Create, view, and validate YAML configs | `Auto3DConfig` |
| `auto3d models list\|info\|test` | Inspect and smoke-test potentials | `list_models`, `get_model_info`, `load_model` |

```python
from Auto3D import compute_energy, optimize_geometry, compute_thermo, generate_tautomers

e_res = compute_energy("conformers.sdf", engine="aimnet2")
opt_res = optimize_geometry("conformers.sdf", force_tol=0.002)
thermo_res = compute_thermo("conformers.sdf", thermo_model="grimme", temperature=298.15)
taut_res = generate_tautomers("molecules.smi", k=3)
```

`--json` is supported on `run`, `energy`, `optimize`, `thermo`, `tautomers`,
`validate`, `models list|info|test`, and `config validate`. Exit codes: `0`
success, `1` internal error, `2` config/input/output-exists error, `3` missing
optional dependency, `4` GPU error, `5` model/numerical error, `6` partial
success, `7` optimization error, `130` interrupted (`SIGINT`).

## What you get

A file run creates `<stem>_<timestamp>/` next to the input containing
`<stem>_out.sdf` and `Auto3D.log` (or writes directly to `-o/--output`). Each
conformer in the SDF carries:

| Property | Meaning |
|---|---|
| `E_tot` | Total electronic energy (Hartree) |
| `E_rel(kcal/mol)` | Relative electronic energy (kcal/mol) |
| `_Name`, `ID` | Molecule name and stable conformer identifier |
| `fmax`, `Converged`, `Dropped_Oscillating` | Optimizer diagnostics |
| `Stereo_changed` | Whether stereochemistry changed during optimization |

`compute_thermo` / `auto3d thermo` runs completely natively without ASE,
supporting `truhlar` (default entropy-only qRRHO), `grimme` (Grimme 2012 damped
free-rotor qRRHO), and `rrho` (harmonic RRHO), and stamps `ZPE_hartree`,
`H_hartree`, `S_hartree_per_K`, `G_hartree`, `T_K`, `Thermo_convention`,
`Thermo_failed`, and optional `G_rel(kcal/mol)`.

## Engines

| Engine | Networks/step | Charge | Spin | Elements |
|---|---|---|---|---|
| **aimnet2** (`AIMNET`, default) | 1 | yes | no | H, B, C, N, O, F, Si, P, S, Cl, As, Se, Br, I |
| **aimnet2-2025** | 1 | yes | no | H, B, C, N, O, F, Si, P, S, Cl, As, Se, Br, I |
| **aimnet2-nse** | 1 | yes | yes | H, B, C, N, O, F, Si, P, S, Cl, As, Se, Br, I |
| **aimnet2-pd** | 1 | yes | no | H, B, C, N, O, F, Si, P, S, Cl, Se, Br, Pd, I |
| **ANI2x** (`Auto3D[ani]`) | 8 (ensemble) | no | no | H, C, N, O, F, S, Cl |
| **ANI2xt** (`Auto3D[ani]`) | 1 | no | no | H, C, N, O, F, S, Cl |

Select with `--engine` or `engine=...`. AIMNet2 models are served by
[`aimnet`](https://github.com/isayevlab/aimnetcentral) and SHA-256 validated on
download; `auto3d models list` shows all registered potentials. No engine speed
benchmark is maintained in this repository, so the table reports networks
evaluated per step rather than an unmeasured speed ranking.

## Plugin extensibility

Auto3D 4.0 exposes typed plugin registries backed by `importlib.metadata` entry
points so external packages can extend every stage without patching Auto3D:

- `auto3d.potentials` — custom neural network potentials (`register_potential`, `register_family`, or pass a `.pt` file implementing `CustomModule`: `forward(self, coords, species, charges) -> energies`)
- `auto3d.optimizers` — custom batched `StepOptimizer` steppers (built-in: `fire` with `auto3d` / `bitzek2006` presets)
- `auto3d.isomers` — custom `IsomerBackend` implementations (built-in: `rdkit`, `omega`)
- `auto3d.tautomers` — custom `TautomerBackend` implementations (built-in: `rdkit`, `oechem`)
- `auto3d.thermo` — custom `ThermoModel` implementations (built-in: `truhlar`, `grimme`, `rrho`)

## Configuration

`Auto3DConfig` groups settings into immutable Pydantic v2 sub-configs:

| Section | Key fields (defaults) |
|---|---|
| Top-level | `engine="aimnet2"`, `job_name=""`, `keep_intermediates=False` |
| `selection` | `k=None`, `window=None` (exactly one required), `rmsd_tol=0.3` |
| `isomers` | `engine="rdkit"`, `enumerate=True`, `max_confs=None`, `threads=4`, `parallel="auto"` |
| `tautomers` | `enumerate=False`, `engine="rdkit"`, `pka_norm=True` |
| `optimization` | `max_steps=2000`, `force_tol=0.01`, `patience=250`, `batch_atoms=None`, `optimizer="fire"`, `fire_preset="auto3d"` |
| `compute` | `device="auto"`, `memory_gb=None`, `capacity_per_gb=42`, `batch_atoms_per_gb=1024`, `allow_tf32=False`, `compile_model=None`, `execution="auto"` |

Generate a starter YAML config with `auto3d config init -p balanced`.

## Upgrading from 3.x

Auto3D 4.0 is a clean-slate breaking release: `Auto3DOptions`, `main()`,
`smiles2mols()`, `calc_spe()`, `opt_geometry()`, `calc_thermo()`,
`get_stable_tautomers()`, and the legacy `auto3d parameters.yaml` invocation
are replaced by `Auto3DConfig`, `generate_conformers`, `compute_energy`,
`optimize_geometry`, `compute_thermo`, `generate_tautomers`, and `auto3d run`.
Custom NNP modules now take `(coords, species, charges)` (`coords` first). See
the [4.0 migration guide](https://auto3d.readthedocs.io/en/latest/migration-4.0.html).

## Documentation

[**auto3d.readthedocs.io**](https://auto3d.readthedocs.io/) ·
[Installation](https://auto3d.readthedocs.io/en/latest/installation.html) ·
[Quickstart](https://auto3d.readthedocs.io/en/latest/howto/quickstart.html) ·
[CLI](https://auto3d.readthedocs.io/en/latest/cli.html) ·
[API](https://auto3d.readthedocs.io/en/latest/api.html) ·
[Migration to 4.0](https://auto3d.readthedocs.io/en/latest/migration-4.0.html) ·
[Custom NNPs](https://auto3d.readthedocs.io/en/latest/howto/custom_nnp.html) ·
[Troubleshooting](https://auto3d.readthedocs.io/en/latest/howto/troubleshooting.html) ·
[Notebooks](example/)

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

## Contributing

[Issues](https://github.com/isayevlab/Auto3D_pkg/issues) ·
[Discussions](https://github.com/isayevlab/Auto3D_pkg/discussions) ·
[CONTRIBUTING.md](CONTRIBUTING.md)

## License

MIT — see [LICENSE](LICENSE).
