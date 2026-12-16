<div align="center">

# Auto3D

[![PyPI](https://img.shields.io/pypi/v/Auto3D?color=blue)](https://pypi.org/project/Auto3D/)
[![Downloads](https://img.shields.io/pypi/dm/Auto3D)](https://pypi.org/project/Auto3D/)
[![Docs](https://img.shields.io/readthedocs/auto3d)](https://auto3d.readthedocs.io/)
[![Tests](https://github.com/isayevlab/Auto3D_pkg/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/isayevlab/Auto3D_pkg/actions/workflows/tests.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776ab.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/pypi/l/Auto3D)](https://github.com/isayevlab/Auto3D_pkg/blob/main/LICENSE)

![Auto3D](https://github.com/user-attachments/assets/3184d31b-fb21-42d5-a1e0-611ccbf66ad2)

**Turn 2D SMILES into low-energy 3D conformers, tautomers, and Gibbs free energies — in one command or three lines of Python.**

*Built for medicinal chemists, CADD researchers, computational chemists, and students.*

[Why Auto3D?](#why-auto3d) ·
[Install](#installation) ·
[Quick Examples](#quick-examples--applications) ·
[Choose a Potential](#which-potential-should-i-choose) ·
[Notebooks](#learn-by-example-12-jupyter-notebooks) ·
[CLI & Python Guide](#cli--python-cheat-sheet) ·
[Docs](https://auto3d.readthedocs.io/) ·
[Citation](#citation)

</div>

---

Most 3D structure generators rely on classical force fields (MMFF94, UFF) that often distort non-covalent interactions, strained rings, or charged drug-like molecules — while running DFT conformer searches on hundreds of ligands can take days.

**Auto3D 4.0** bridges that gap. Give it a SMILES string, an RDKit molecule, or a `.smi`/`.sdf` library, and Auto3D automatically:
1. **Enumerates** unspecified stereoisomers (including P(III)/As(III) centers) and, optionally, tautomers
2. **Generates & optimizes** 3D conformers in batches using DFT-trained neural network potentials (`aimnet2`, `ani2x`, `ani2xt`, or your own model)
3. **Checks chemistry** after optimization — catching broken bonds, stereochemistry inversions, and saddle points
4. **Deduplicates & ranks** conformers by RMSD and electronic energy or ideal-gas **Gibbs free energy** (ΔG)
5. **Exports** ready-to-use 3D SDFs (for PyMOL, ChimeraX, Maestro, MOE, AutoDock Vina, ORCA, Gaussian, or Psi4), CSV tables, or interactive views in Jupyter and your terminal

```bash
pip install "Auto3D>=4.0"
auto3d run molecules.smi -k 3
```

---

## Why Auto3D?

- **Friendly for both beginners and large-scale CADD**: Run a single drug molecule in memory with zero scratch files (`generate_conformers("CC(=O)Oc1ccccc1C(=O)O")`), or stream thousands of ligands across multiple GPUs from a `.smi` file.
- **Covers real medicinal & organometallic chemistry**: Built-in `aimnet2` handles **14 elements** (H, B, C, N, O, F, Si, P, S, Cl, As, Se, Br, I) and **charged species** (protonated amines, carboxylates, ions); `aimnet2-nse` handles **radicals & open-shell spin states**; `aimnet2-pd` handles **palladium complexes & catalytic intermediates**.
- **Gibbs free energies out of the box**: Compute ZPE, enthalpy (*H*), entropy (*S*), and Gibbs free energy (*G*) with Truhlar or Grimme qRRHO thermochemistry directly inside Auto3D — no ASE or external QM wrapper required.
- **Interactive molecule exploration in your terminal & notebooks**: Inspect Boltzmann populations, relative energies, and 2D/3D molecular structures right in your terminal (`auto3d inspect`, `auto3d tui`) or as rich HTML tables in Jupyter.
- **Drop-in ready for docking, MD & QM workflows**: Standard explicit-H 3D SDF output with clean lowercase property tags (`e_hartree`, `e_rel_kcal_mol`, `g_hartree`, `g_rel_kcal_mol`, `fmax_ev_a`, `converged`, `is_transition_state`).

---

## Installation

Auto3D requires **Python 3.11–3.14** (for `aimnet`; Python ≥ 3.11 for core) and **PyTorch ≥ 2.8**. If you have an NVIDIA GPU, install a CUDA-enabled PyTorch build first.

```bash
# Core install — includes AIMNet2 potentials, native thermochemistry, and Rich CLI
pip install "Auto3D>=4.0"

# Optional add-ons (pick what you need — works with `pip` or `uv pip`)
pip install "Auto3D[tui]>=4.0"             # + interactive terminal workbench (`auto3d tui`)
pip install "Auto3D[ani]>=4.0"             # + TorchANI potentials (`ani2x`, `ani2xt`)
pip install "Auto3D[ase]>=4.0"             # + ASE Calculator & BFGS bridge (`Auto3D.ase`)
pip install "Auto3D[ani,ase,tui]>=4.0"     # everything
```

Check your environment, GPUs, and cached models at any time (starts instantly without loading PyTorch):

```bash
auto3d doctor
```

Model weights for `aimnet2` download automatically and verify via SHA-256 into `~/.cache/aimnet` on first use. On air-gapped HPC clusters, pre-download weights on a login node with `auto3d potentials fetch aimnet2` (or `--all-featured`) and run compute jobs with `--offline`.

<details>
<summary><b>Using Conda / Mamba?</b> Install from conda-forge or use <code>installation.yml</code>.</summary>

The conda-forge package ships with `ani2x`/`ani2xt` (`torchani`) and native thermochemistry ready to go. Because `aimnet`'s dependency `nvalchemi-toolkit-ops` is pip-only, add AIMNet2 inside the same Python 3.11–3.14 environment with one pip command:

```bash
conda install -c conda-forge auto3d
pip install aimnet                         # adds the aimnet2 family (Python 3.11–3.14)
```

Or create a ready-made conda environment with `Auto3D[ani,ase]>=4.0`:

```bash
conda env create --file installation.yml --name auto3D
conda activate auto3D
```

</details>

---

## Quick Examples & Applications

### 1. Your First 3D Conformers & Boltzmann Populations (Python)

Generate the 3 lowest-energy 3D conformers of **aspirin** directly from SMILES — no temporary files created — inspect room-temperature Boltzmann weights, and save a 3D SDF ready for PyMOL, ChimeraX, or Maestro:

```python
from Auto3D import generate_conformers

# Generate top-3 low-energy 3D conformers of aspirin in memory
res = generate_conformers("CC(=O)Oc1ccccc1C(=O)O", top_k=3)

# Inspect relative energies (kcal/mol) and 298.15 K Boltzmann weights
print(res.relative_energies(unit="kcal/mol"))
print(res.boltzmann_weights(temperature_k=298.15))

# Save all conformers (with explicit hydrogens) to a standard 3D SDF file
res.to_sdf("aspirin_3d.sdf", overwrite=True)

# Grab the global-minimum RDKit Mol directly
best_mol = res.lowest_energy()
```

Passing a SMILES with unspecified stereochemistry (such as 2,3-butanediol, `"CC(O)C(O)C"`, or an unspecified *E*/*Z* alkene) automatically enumerates distinct diastereomers and *E*/*Z* isomers while deduplicating isoenergetic mirror-image enantiomers.

---

### 2. Virtual Screening & Ligand Prep for Docking (CADD / CLI)

Prepare a `.smi` file (`SMILES  ID` per line) for molecular docking or pharmacophore modeling — keep up to 5 diverse conformers per ligand (`0.5 Å` RMSD filter), inspect the ensemble in your terminal, and export a summary CSV:

```bash
# Generate up to 5 conformers per ligand (uses GPU automatically when available)
auto3d run ligands.smi -k 5 --rmsd-tol 0.5

# Explore Boltzmann populations and 2D structures right in your terminal
auto3d inspect ligands_out.sdf --mol ibuprofen --export ligand_summary.csv

# Or open the full interactive 2D + rotatable 3D terminal explorer (requires Auto3D[tui])
auto3d tui ligands_out.sdf
```

Want preset speed/accuracy trade-offs without tuning individual flags? Pick a built-in preset (`quick`, `balanced`, or `thorough`):

```bash
auto3d run ligands.smi --preset quick      # top-1 conformer, faster screening settings
auto3d run ligands.smi --preset balanced   # top-5 conformers, default optimization
auto3d run ligands.smi --preset thorough   # all conformers within 5.0 kcal/mol, tighter forces
```

---

### 3. Finding the Dominant Tautomer in 3D (Medicinal Chemistry)

2D rule-based tools often misrank tautomers because they miss intramolecular hydrogen bonds and 3D steric strain. Auto3D enumerates 2D tautomers, generates and optimizes 3D conformers for each, and ranks the tautomers by 3D energy (here for the textbook **2-hydroxypyridine / 2-pyridone** pair):

```python
from rdkit import Chem
from Auto3D import PropertyKey, generate_tautomers

tauts = generate_tautomers("Oc1ccccn1", potential="aimnet2", top_k=2)
for mol in tauts:
    smiles = Chem.MolToSmiles(Chem.RemoveHs(mol))
    dE = float(mol.GetProp(PropertyKey.TAUTOMER_REL_KCAL_MOL))
    print(f"{smiles:20s}  ΔE = {dE:.2f} kcal/mol")
```

CLI equivalent:

```bash
auto3d tautomers generate -s "Oc1ccccn1" -k 2 -o pyridone_tautomers.sdf
```

---

### 4. Gibbs Free Energies & Conformational Thermochemistry (ΔH, ΔG)

Electronic energy alone ignores zero-point energy and entropy — which can invert the stability order of flexible molecules or reactions. Auto3D computes **ideal-gas RRHO and Truhlar/Grimme qRRHO thermochemistry** natively (checking for imaginary frequencies and transition states automatically):

```python
from Auto3D import compute_thermo, generate_conformers, rank_conformers

# 1. Generate low-energy conformers of aspirin
confs = generate_conformers("CC(=O)Oc1ccccc1C(=O)O", top_k=5)

# 2. Relax to tight stationary points and compute Grimme qRRHO Gibbs free energies at 298.15 K
thermo = compute_thermo(
    confs.to_mols(),
    potential="aimnet2",
    model="grimme",
    temperature_k=298.15,
    relative_gibbs=True,
)

# 3. Re-rank conformers by Gibbs free energy (G) instead of electronic energy (E)
ranked_by_G = rank_conformers(thermo, basis="gibbs", top_k=3)
print(ranked_by_G.boltzmann_weights(basis="gibbs", temperature_k=298.15))
```

Or pipe conformer generation straight into thermochemistry in one shell line:

```bash
auto3d run -s "CC(=O)Oc1ccccc1C(=O)O" -k 5 -o - | auto3d thermo - --model grimme -o aspirin_G.sdf
```

---

### 5. Charged Drugs, Radicals & Palladium Catalysis

Need chemistry beyond neutral C/H/N/O molecules? Switch potentials with `-p` / `potential=`:

```python
from Auto3D import generate_conformers

# Charged drug-like cation: acetylcholine (formal charges handled automatically by aimnet2)
ach = generate_conformers("CC(=O)OCC[N+](C)(C)C", potential="aimnet2")

# Open-shell radical: TEMPO (doublet multiplicity auto-perceived from radical electron)
tempo = generate_conformers("CC1(C)CCCC(C)(C)N1[O]", potential="aimnet2-nse")

# Palladium organometallic complex: cis-[PdCl2(NH3)2]
pd_complex = generate_conformers("Cl[Pd@SP1](Cl)(<-N)<-N", potential="aimnet2-pd")
```

For closed-shell-drawn triplets such as O₂ (`O=O`), pass `--multiplicity 3` on the CLI or set `mol.SetIntProp("multiplicity", 3)` in Python. You can also preview exact element coverage for any potential directly in your terminal:

```bash
auto3d potentials info aimnet2-pd --periodic-table
```

---

### 6. Single-Point Energies & Refining Existing 3D Geometries

Already have 3D conformers from docking, crystal structures, or MD snapshots? Score or refine them directly without re-embedding:

```bash
auto3d energy docked_poses.sdf -p aimnet2 -o scored.sdf
auto3d optimize docked_poses.sdf -p aimnet2 --force-tol 0.005 -o refined.sdf
```

---

## Which Potential Should I Choose?

| Use case | Recommended potential | Networks / step | Charges | Spin / Radicals | Supported elements |
|---|---|---:|:---:|:---:|---|
| **General organic & medicinal chemistry** *(default)* | **`aimnet2`** | 1 | yes | no | H, B, C, N, O, F, Si, P, S, Cl, As, Se, Br, I |
| **Updated 2025 B97-3c-trained variant** | **`aimnet2-2025`** | 1 | yes | no | H, B, C, N, O, F, Si, P, S, Cl, As, Se, Br, I |
| **Radicals, spin states & redox chemistry** | **`aimnet2-nse`** | 1 | yes | **yes** | H, B, C, N, O, F, Si, P, S, Cl, As, Se, Br, I |
| **Palladium catalysts & cross-coupling** | **`aimnet2-pd`** | 1 | yes | no | H, B, C, N, O, F, Si, P, S, Cl, Se, Br, **Pd**, I |
| **Neutral organic molecules (TorchANI ensemble)** | **`ani2x`** *(needs `[ani]`)* | 8 *(ensemble)* | no | no | H, C, N, O, F, S, Cl |
| **Neutral organic molecules (single TorchANI net)** | **`ani2xt`** *(needs `[ani]`)* | 1 | no | no | H, C, N, O, F, S, Cl |

Run `auto3d potentials list --all` to see all registered potentials and additional AIMNet2 registry variants. *(Because this repository does not maintain cross-potential speed benchmarks, the table reports networks evaluated per step rather than unmeasured speed claims.)*

---

## Learn by Example: 12 Jupyter Notebooks

Every major chemistry workflow has a self-contained tutorial notebook in [`example/`](https://github.com/isayevlab/Auto3D_pkg/tree/main/example):

| Topic | Notebooks |
|---|---|
| **Getting started** | [Quick Start](https://github.com/isayevlab/Auto3D_pkg/blob/main/example/quickstart.ipynb) · [Single-Point Energies](https://github.com/isayevlab/Auto3D_pkg/blob/main/example/single_point_energy.ipynb) · [Geometry Optimization](https://github.com/isayevlab/Auto3D_pkg/blob/main/example/geometry_optimization.ipynb) |
| **Medicinal chemistry & CADD** | [Drug Discovery & 3D Descriptors](https://github.com/isayevlab/Auto3D_pkg/blob/main/example/drug_discovery_and_descriptors.ipynb) · [Tautomer Analysis](https://github.com/isayevlab/Auto3D_pkg/blob/main/example/tautomer_analysis.ipynb) · [Stereochemistry & Strain](https://github.com/isayevlab/Auto3D_pkg/blob/main/example/stereochemistry_and_strain.ipynb) |
| **Physical organic & thermo** | [Boltzmann Populations](https://github.com/isayevlab/Auto3D_pkg/blob/main/example/boltzmann_populations.ipynb) · [Thermodynamic Calculations](https://github.com/isayevlab/Auto3D_pkg/blob/main/example/thermodynamic_calculation.ipynb) · [Reaction Thermodynamics (ΔH, ΔG)](https://github.com/isayevlab/Auto3D_pkg/blob/main/example/reaction_thermodynamics.ipynb) |
| **Specialty chemistry & scaling** | [Open-Shell & Pd Organometallics](https://github.com/isayevlab/Auto3D_pkg/blob/main/example/open_shell_and_organometallics.ipynb) · [HPC Scaling & Docking/QM/MD Integrations](https://github.com/isayevlab/Auto3D_pkg/blob/main/example/performance_and_integrations.ipynb) · [Custom Potentials & Plugins](https://github.com/isayevlab/Auto3D_pkg/blob/main/example/custom_potentials_and_plugins.ipynb) |

---

## CLI & Python Cheat Sheet

Every workflow works identically from the terminal (`auto3d` / `python -m Auto3D`) and from Python (`import Auto3D`):

| Task | CLI command | Python function |
|---|---|---|
| Generate & rank 3D conformers | `auto3d run input.smi -k 3` | `generate_conformers(...)` |
| Single-point electronic energies | `auto3d energy poses.sdf` | `compute_energy(...)` |
| Optimize existing 3D structures | `auto3d optimize poses.sdf` | `optimize_geometry(...)` |
| RRHO / qRRHO thermochemistry | `auto3d thermo confs.sdf --model grimme` | `compute_thermo(...)` |
| Enumerate, build & rank tautomers | `auto3d tautomers generate\|select\|enumerate` | `generate_tautomers`, `select_tautomers`, `enumerate_tautomers` |
| Filter / deduplicate & re-rank conformers | `auto3d inspect confs.sdf --top 3 --export top.sdf` *(filter/re-rank)* | `rank_conformers(...)` *(with RMSD dedup)* |
| Inspect energies, Boltzmann weights & CSV export | `auto3d inspect confs.sdf --export out.csv` | `res.boltzmann_weights()`, `res.to_records()` |
| Interactive 2D/3D terminal workbench | `auto3d tui confs.sdf` *(needs `[tui]`)* | — |
| Check inputs before a long HPC run | `auto3d validate library.smi -p aimnet2` | `validate_input(...)` |
| List, inspect, fetch & test potentials | `auto3d potentials list\|info\|fetch\|test` | `list_potentials`, `get_potential_info`, `fetch_potential`, `test_potential`, `load_potential`, `clear_potential_cache` |
| Check GPUs, caches & installed plugins | `auto3d doctor` · `auto3d plugins` | `Auto3D.plugins` |
| Generate, inspect & validate config files | `auto3d config init\|show\|validate\|schema` | `Auto3DConfig` |

**Terminal experience tips:**
- On interactive terminals, Auto3D displays a live progress dashboard; in SLURM/HPC logs or shell pipes, it automatically switches to clean plain-text updates. Add `--json` for machine-readable output or `-q` for quiet runs.
- `--device` defaults to `auto` (uses `cuda:0` if available, otherwise `cpu`) and supports multi-GPU runs (`--device cuda:0,cuda:1`). Asking explicitly for `--device cuda` when no GPU is present fails cleanly (exit code 4) instead of silently running slowly on CPU.

---

## Reference & Power-User Details

<details>
<summary><b>Output files & SDF property names (for PyMOL, Maestro, RDKit & scripts)</b></summary>

- **File runs** (`auto3d run molecules.smi` or `generate_conformers(Path("molecules.smi"))`) create a timestamped `<stem>_<timestamp>/` folder next to your input containing `Auto3D.log` and `<stem>_out.sdf`.
- **In-memory runs** (`generate_conformers("CCO")`, `-s/--smiles`, or stdin `-`) write **zero files to disk** unless you pass `output=` / `-o`.
- **Reading SDFs in RDKit**: always keep explicit hydrogens with `Chem.SDMolSupplier("out.sdf", removeHs=False)`.

All output properties use clean lowercase keys (`PropertyKey`; booleans are written as `True`/`False` in SDF tags and `true`/`false` in JSON):

| SDF Property | Meaning |
|---|---|
| `id` | Molecule / conformer ID (alongside RDKit `_Name`) |
| `e_hartree`, `e_rel_kcal_mol` | Electronic energy (Hartree) and relative energy (kcal/mol) |
| `fmax_ev_a`, `converged`, `oscillating`, `opt_failed` | Max atomic force norm (eV/Å) and convergence status |
| `stereo_changed` | Whether 3D stereochemistry changed during optimization |
| `zpe_hartree`, `h_hartree`, `s_hartree_per_k`, `g_hartree`, `g_rel_kcal_mol` | ZPE, enthalpy, entropy, Gibbs free energy, and relative ΔG |
| `temperature_k`, `pressure_pa`, `thermo_model`, `thermo_convention` | Thermochemistry conditions and qRRHO convention string |
| `n_imaginary_modes`, `is_transition_state`, `thermo_failed` | Vibrational stationary-point diagnostics |
| `tautomer_rel_kcal_mol` | Relative energy among ranked tautomers (kcal/mol) |
| `multiplicity`, `symmetry_number` | Optional user-supplied spin multiplicity & rotational symmetry number |

See the [full 29-key SDF schema](https://auto3d.readthedocs.io/en/latest/reference/configuration.html#sdf-property-schema).

</details>

<details>
<summary><b>Configuration files (<code>Auto3DConfig</code>) & presets</b></summary>

Configure reproducible runs in Python, YAML, JSON, or TOML (`Auto3DConfig.from_file()` reads `.yaml`/`.yml`/`.json`/`.toml`; `to_file()` writes `.yaml`/`.yml`/`.json`):

```python
from pathlib import Path
from Auto3D import Auto3DConfig, generate_conformers

cfg = Auto3DConfig.preset("balanced").with_overrides(
    potential="aimnet2-2025",
    compute={"device": "auto"},
)
res = generate_conformers(Path("ligands.smi"), config=cfg)
```

| Section | Key defaults |
|---|---|
| Top-level | `potential="aimnet2"`, `job_name=None`, `keep_intermediates=False` |
| `selection` | `top_k=1`, `window_kcal_mol=None`, `rmsd_tol=0.3` |
| `isomers` | `backend="rdkit"`, `enumerate_stereo=True`, `max_conformers=None`, `threads=4`, `parallel="auto"`, `random_seed=42`, `embed_timeout_s=60` |
| `tautomers` | `enabled=False`, `backend="rdkit"` |
| `optimization` | `optimizer="fire"`, `max_steps=2000`, `force_tol=0.01`, `patience=250`, `batch_atoms=None` |
| `thermo` | `model="truhlar"`, `temperature_k=298.15`, `pressure_pa=101325.0`, `low_freq_cutoff_cm=100.0`, `imag_cutoff_cm=50.0`, `force_tol=2e-4`, `max_steps=2000`, `relative_gibbs=False` |
| `compute` | `device="auto"`, `memory_gb=None`, `molecules_per_gb=42`, `batch_atoms_per_gb=1024`, `execution="auto"`, `allow_tf32=False`, `compile_model=False`, `deterministic=None`, `random_seed=None`, `offline=False` |

Create a starter YAML config anytime with `auto3d config init --preset balanced`.

</details>

<details>
<summary><b>Custom PyTorch models, ASE bridge &amp; plugin SDK (for method developers)</b></summary>

- **Use your own PyTorch NNP**: Export a **TorchScript** `.pt` module implementing `forward(self, coords, species, charges) -> energies` (in eV, with `coord_pad` and `species_pad` attributes) and pass `potential="./my_model.pt"` (see [`example/userNNP.py`](https://github.com/isayevlab/Auto3D_pkg/blob/main/example/userNNP.py) and the [Custom Potentials Guide](https://auto3d.readthedocs.io/en/latest/guides/custom_potentials.html)).
- **ASE interoperability**: Install `Auto3D[ase]` to use `Auto3DCalculator`, `ASEBFGSRelaxer`, and `mol_to_atoms` from `Auto3D.ase`.
- **Entry-point plugins (`Auto3D.plugins`)**: External packages can plug into all five stages via `importlib.metadata` entry points (`auto3d.potentials`, `auto3d.optimizers`, `auto3d.isomers`, `auto3d.tautomers`, `auto3d.thermo`) — see the [Plugin Guide](https://auto3d.readthedocs.io/en/latest/guides/plugins.html).

</details>

<details>
<summary><b>CLI exit codes (for HPC / workflow managers like Snakemake &amp; Nextflow)</b></summary>

| Code | Meaning |
|---:|---|
| `0` | Success |
| `1` | Unexpected internal error |
| `2` | Configuration, input validation, file format, or output-exists error |
| `3` | Missing optional dependency (`aimnet`, `torchani`, `ase`, `openeye`, `textual`) |
| `4` | Requested GPU unavailable or index out of range |
| `5` | Potential load, offline cache miss, or numerical error |
| `6` | Partial success (some molecules failed/skipped) or total failure in `auto3d energy` |
| `7` | Optimization error (including GPU OOM) or total workflow failure (`run`, `optimize`, `thermo`, `tautomers`) |
| `130` | Interrupted (`SIGINT` / Ctrl-C) |
| `143` | Terminated (`SIGTERM`) |

</details>

---

## Documentation & Community

[**Full Documentation**](https://auto3d.readthedocs.io/) ·
[**12 Example Notebooks**](https://github.com/isayevlab/Auto3D_pkg/tree/main/example) ·
[**Changelog**](https://github.com/isayevlab/Auto3D_pkg/blob/main/CHANGELOG.md) ·
[**Contributing**](https://github.com/isayevlab/Auto3D_pkg/blob/main/CONTRIBUTING.md) ·
[**Security**](https://github.com/isayevlab/Auto3D_pkg/blob/main/SECURITY.md) ·
[**Report a Bug**](https://github.com/isayevlab/Auto3D_pkg/issues) ·
[**Ask a Question**](https://github.com/isayevlab/Auto3D_pkg/discussions)

## Citation

If Auto3D helps your research, please cite:

```bibtex
@article{liu2022auto3d,
    title={{Auto3D}: Automatic generation of the low-energy {3D} structures with {ANI} neural network potentials},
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

Citations for AIMNet2, AIMNet2-NSE, AIMNet2-Pd, ANI-2x/2xt, and Truhlar/Grimme qRRHO thermochemistry are collected in the [Citation Reference](https://auto3d.readthedocs.io/en/latest/reference/citation.html).

## License

MIT — see [LICENSE](https://github.com/isayevlab/Auto3D_pkg/blob/main/LICENSE).
