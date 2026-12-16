# Auto3D 4.0 Examples

Self-contained, runnable notebooks and scripts covering the Auto3D 4.0 Python API, CLI, and plugin SDK. Each notebook runs cleanly from either the repository root or `example/`, reads inputs from [`files/`](files/) or creates temporary workspaces via `tempfile.TemporaryDirectory()`, and requires no `pandas` dependency.

## Prerequisites & Optional Extras

- **Base installation (`pip install "Auto3D>=4.0"`)**: includes PyTorch, RDKit, `aimnet` on Python 3.11–3.14 (`aimnet2`, `aimnet2-2025`, `aimnet2-nse`, `aimnet2-pd`), native CODATA 2018 thermochemistry (`compute_thermo`), Pydantic v2 configuration (`Auto3DConfig`), Rich CLI (`auto3d`), and the plugin SDK (`Auto3D.plugins`).
  - The first call to an AIMNet2 potential downloads SHA-256-verified weights into `~/.cache/aimnet` (pre-fetch with `auto3d potentials fetch aimnet2` for offline environments).
  - By default (`device="auto"`), Auto3D selects CUDA when available and CPU otherwise. Pass `device="cpu"` or `device="cuda:0"` to pin hardware explicitly.
- **Optional extras**:
  - `pip install "Auto3D[ani]>=4.0"` — TorchANI potentials (`ani2x`, `ani2xt`).
  - `pip install "Auto3D[ase]>=4.0"` — Optional ASE interoperability (`Auto3D.ase`: `Auto3DCalculator`, `ASEBFGSRelaxer`, `mol_to_atoms`). Native thermochemistry (`compute_thermo`) is completely ASE-free.
  - `pip install "Auto3D[tui]>=4.0"` — Interactive Textual terminal UI (`auto3d tui`, `auto3d inspect <file.sdf> -i`).

## Notebooks

### Core Workflows

| # | Notebook | Key Python API | Matching CLI |
|---|---|---|---|
| 1 | [quickstart.ipynb](quickstart.ipynb) | `generate_conformers`, `Auto3DConfig.preset`, `ConformerResult` | `auto3d run`, `auto3d inspect` |
| 2 | [single_point_energy.ipynb](single_point_energy.ipynb) | `compute_energy`, `EnergyResult`, `PropertyKey.E_HARTREE` | `auto3d energy` |
| 3 | [geometry_optimization.ipynb](geometry_optimization.ipynb) | `optimize_geometry`, `OptimizationConfig`, `ProgressEvent` | `auto3d optimize` |
| 4 | [thermodynamic_calculation.ipynb](thermodynamic_calculation.ipynb) | `compute_thermo`, `ThermoConfig`, `MolThermoResult`, `rank_conformers` | `auto3d thermo` |
| 5 | [tautomer_analysis.ipynb](tautomer_analysis.ipynb) | `enumerate_tautomers`, `generate_tautomers`, `select_tautomers` | `auto3d tautomers` |

### Specialized Chemistry & Extensibility

| # | Notebook | What It Covers | Optional Extras |
|---|---|---|---|
| 6 | [open_shell_and_organometallics.ipynb](open_shell_and_organometallics.ipynb) | Radicals & triplet O₂ (`PropertyKey.MULTIPLICITY`) with `aimnet2-nse`, Pd complexes with `aimnet2-pd`, `validate_input`, and `Auto3D.ase` | `Auto3D[ase]` (optional section) |
| 7 | [custom_potentials_and_plugins.ipynb](custom_potentials_and_plugins.ipynb) | Pure-PyTorch `CustomModule` + TorchScript + `test_potential`, and `Auto3D.plugins` (`register_potential`, `ConformerFilter`, `ThermoModel`, entry points) | None |

### Computational Chemistry & Drug Discovery

| # | Notebook | What It Covers |
|---|---|---|
| 8 | [boltzmann_populations.ipynb](boltzmann_populations.ipynb) | CODATA 2018 Boltzmann weights (`result.boltzmann_weights`), `Auto3D.domain.analysis.load_sdf_dataset`, $N_{\text{eff}}$, Gibbs vs. electronic ranking, and temperature sweeps |
| 9 | [reaction_thermodynamics.ipynb](reaction_thermodynamics.ipynb) | Reaction $\Delta H$ and $\Delta G$ (ester hydrolysis, keto–enol tautomerization, *cis*–*trans* isomerization) using `aimnet2`, `PropertyKey.ID`, and `HARTREE_TO_KCAL_PER_MOL` |
| 10 | [stereochemistry_and_strain.ipynb](stereochemistry_and_strain.ipynb) | Enantiomers, diastereomers, *E*/*Z* alkenes, `IsomerConfig(enumerate_stereo=True)`, `PropertyKey.STEREO_CHANGED`, and ring/conformational strain energy |
| 11 | [drug_discovery_and_descriptors.ipynb](drug_discovery_and_descriptors.ipynb) | Virtual screening (`validate_input`, `load_sdf_dataset`, `filter_dataset`, `export_dataset_csv`), 3D descriptors + `rdFingerprintGenerator.GetMorganGenerator`, and docking export |
| 12 | [performance_and_integrations.ipynb](performance_and_integrations.ipynb) | Presets, `inprocess` vs `multiprocess`, `batch_atoms_per_gb`, `allow_tf32`, `compile_model`, multi-GPU, offline `fetch_potential`, OpenFF MD setup, and ORCA/Gaussian input export |

## Standalone Custom Potential Script (`CustomModule`)

[`userNNP.py`](userNNP.py) is a self-contained pure-PyTorch example you can run directly with `python example/userNNP.py`.

Every user-supplied custom model file passed to `potential=str(model_path)` must satisfy the `Auto3D.plugins.CustomModule` contract:

- Expose `coord_pad: float` and `species_pad: int` attributes (listed in `__constants__` when exporting with `torch.jit.script`).
- Implement `forward(self, coords: torch.Tensor, species: torch.Tensor, charges: torch.Tensor) -> torch.Tensor` with `coords` `(B, N, 3)` in Angstrom first, `species` `(B, N)` atomic numbers second, and `charges` `(B,)` net formal charges third, returning total molecular energies of shape `(B,)` in **eV**.
- Verify any saved model file with `test_potential(str(model_path))` (or `auto3d potentials test ./my_model.pt`) before production runs.
