"""Universal physical constants (CODATA 2018 / 2019 SI) and core Auto3D defaults."""

from __future__ import annotations

from typing import Final

# Fundamental SI / CODATA 2018 constants
AVOGADRO: Final[float] = 6.02214076e23  # mol^-1 (exact, 2019 SI)
PLANCK_H: Final[float] = 6.62607015e-34  # J*s (exact, 2019 SI)
BOLTZMANN_K: Final[float] = 1.380649e-23  # J/K (exact, 2019 SI)
SPEED_OF_LIGHT_CM: Final[float] = 2.99792458e10  # cm/s (exact)
AMU_KG: Final[float] = 1.66053906660e-27  # kg per unified atomic mass unit (CODATA 2018)
ANGSTROM_M: Final[float] = 1e-10  # m per Angstrom (exact)
ELECTRON_CHARGE_C: Final[float] = 1.602176634e-19  # C = J/eV (exact, 2019 SI)

# Derived energy and thermal conversion factors
HARTREE_TO_EV: Final[float] = 27.211386245988  # eV per Hartree (CODATA 2018)
EV_TO_HARTREE: Final[float] = 1.0 / HARTREE_TO_EV
EV_TO_KCAL_PER_MOL: Final[float] = 23.060547830619026  # e * N_A / 4184 (thermochemical kcal/mol)
HARTREE_TO_KCAL_PER_MOL: Final[float] = HARTREE_TO_EV * EV_TO_KCAL_PER_MOL
KCAL_PER_MOL_TO_EV: Final[float] = 1.0 / EV_TO_KCAL_PER_MOL
EV_PER_WAVENUMBER: Final[float] = (
    PLANCK_H * SPEED_OF_LIGHT_CM / ELECTRON_CHARGE_C
)  # eV per cm^-1 (exact, 2019 SI)
HARTREE_TO_JOULE: Final[float] = HARTREE_TO_EV * ELECTRON_CHARGE_C
HARTREE_TO_KJ_PER_MOL: Final[float] = HARTREE_TO_JOULE * AVOGADRO / 1000.0  # kJ/mol per Hartree
GAS_CONSTANT_EV_PER_K: Final[float] = BOLTZMANN_K / ELECTRON_CHARGE_C  # k_B in eV/K
R_KCAL_PER_MOL_K: Final[float] = AVOGADRO * BOLTZMANN_K / 4184.0  # kcal/(mol*K), CODATA 2018

# Thermodynamic standard state
STANDARD_PRESSURE_PA: Final[float] = 101325.0  # Pa (1 atm)
STANDARD_TEMPERATURE_K: Final[float] = 298.15  # K
STANDARD_STATE_LABEL: Final[str] = "1 atm"

# Core optimization, thermochemistry, embedding, deduplication, and process defaults
DEFAULT_RMSD_TOL: Final[float] = 0.3  # Angstrom, heavy-atom duplicate threshold
DEFAULT_FORCE_TOL: Final[float] = 0.01  # eV/Angstrom, conformer optimization gate
DEFAULT_THERMO_FORCE_TOL: Final[float] = 2e-4  # eV/Angstrom, stationary-point gate for Hessian
DEFAULT_LOW_FREQ_CUTOFF_CM: Final[float] = 100.0  # cm^-1, qRRHO low-frequency cutoff
DEFAULT_IMAG_CUTOFF_CM: Final[float] = 50.0  # cm^-1, imaginary-mode saddle-point threshold
DEFAULT_MAX_STEPS: Final[int] = 2000  # maximum optimization steps per structure
DEFAULT_PATIENCE: Final[int] = 250  # steps without force decrease before dropping
DEFAULT_BATCH_ATOMS: Final[int] = 1024  # default atoms per optimization batch (per GB)
DEFAULT_RANDOM_SEED: Final[int] = 42  # default RNG seed for conformer embedding
DEFAULT_EMBED_TIMEOUT_S: Final[int] = 60  # seconds, per-molecule RDKit ETKDG timeout
DEFAULT_DUPLICATE_ENERGY_TOL_EV: Final[float] = 0.01  # eV, energy gate for RMSD dedup
DEFAULT_ENERGY_CLUSTER_WINDOW_EV: Final[float] = 0.1  # eV, pre-clustering energy window
MAX_SCALED_BATCH_ATOMS: Final[int] = 16384  # ceiling on memory-scaled atom batch size
EXIT_TERMINATED: Final[int] = 143  # 128 + SIGTERM (POSIX shell convention)
