"""Tests for L3 thermochemistry engine: properties, vibrations, RRHO/qRRHO, relaxer, runner, ASE bridge, and live NNPs."""

from __future__ import annotations

import logging
import math
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import ase
import ase.units as ase_units
import numpy as np
import pytest
import torch
from ase.thermochemistry import IdealGasThermo
from helpers import DummyPotential, make_3d_mol, make_mol, make_mol_with_coords, read_sdf, write_sdf
from numpy.typing import NDArray
from rdkit import Chem

from Auto3D.engines.potentials.protocol import Potential
from Auto3D.engines.thermo import rrho as rrho_mod
from Auto3D.engines.thermo.ase_bridge import ASEBFGSRelaxer, Auto3DCalculator, mol_to_atoms
from Auto3D.engines.thermo.hessian import compute_hessian, load_hessian_potential
from Auto3D.engines.thermo.properties import (
    CALLER_SUPPLIED_MASSES,
    ISOTOPE_LABELED_MASSES,
    MOST_ABUNDANT_MASSES,
    STANDARD_ATOMIC_WEIGHTS,
    GeometryClass,
    MolecularGeometry,
    SymmetryWarningState,
    classify_geometry,
    classify_mass_convention,
    inertia_tensor_and_moments,
    masses_from_mol,
    symmetry_number_from_mol,
)
from Auto3D.engines.thermo.relaxer import NativeBFGSRelaxer, NoOpRelaxer, RelaxResult
from Auto3D.engines.thermo.rrho import (
    _WAVENUMBER_TO_EV,
    DEFAULT_GRIMME_B_AV_KG_M2,
    GrimmeQRRHOModel,
    RRHOModel,
    ThermoModel,
    ThermoTerms,
    TruhlarQRRHOModel,
    _grimme_mode_entropy,
    create_thermo_model,
    list_thermo_models,
    register_thermo_model,
    unregister_thermo_model,
)
from Auto3D.engines.thermo.runner import compute_mol_thermo, compute_thermo_mols
from Auto3D.engines.thermo.vibrations import (
    BENT_QUASILINEAR,
    BENT_RECLASSIFIED,
    CLASSICAL_ROTOR_FLOOR_AMU_A2_K,
    Projection,
    VibrationSpectrum,
    _external_mode_basis,
    analyze_spectrum,
    project_hessian,
)
from Auto3D.foundation.config import ThermoConfig
from Auto3D.foundation.constants import (
    BOLTZMANN_K,
    EV_TO_HARTREE,
    GAS_CONSTANT_EV_PER_K,
    PLANCK_H,
    STANDARD_PRESSURE_PA,
    STANDARD_TEMPERATURE_K,
)
from Auto3D.foundation.events import ItemProgressEvent, RunEvent, StageId
from Auto3D.foundation.exceptions import ConfigurationError, NumericalError
from Auto3D.foundation.properties import PropertyKey
from Auto3D.foundation.registry import Registry
from Auto3D.io.results import ThermoRecordProtocol

# ---------------------------------------------------------------------------
# Helpers for constructing exact translation/rotation-invariant Hessians
# ---------------------------------------------------------------------------


def _spring_hessian(
    coords: NDArray[np.float64],
    pairs: Sequence[tuple[int, int, float]],
) -> NDArray[np.float64]:
    """Exact translation/rotation-invariant Hessian for pairwise harmonic springs at equilibrium."""
    n = coords.shape[0]
    hess = np.zeros((3 * n, 3 * n), dtype=np.float64)
    for i, j, k in pairs:
        diff = coords[j] - coords[i]
        dist = float(np.linalg.norm(diff))
        u = diff / dist
        block = k * np.outer(u, u)
        si = slice(3 * i, 3 * i + 3)
        sj = slice(3 * j, 3 * j + 3)
        hess[si, si] += block
        hess[sj, sj] += block
        hess[si, sj] -= block
        hess[sj, si] -= block
    return hess


def _apply_codata_2018_to_ase(monkeypatch: pytest.MonkeyPatch) -> None:
    """Patch ase.units with CODATA 2018 constants so IdealGasThermo matches Auto3D's constants."""
    u2018 = ase_units.create_units("2018")
    for key in ("_hplanck", "_k", "_e", "_amu", "kB", "Hartree", "m", "_c"):
        if hasattr(ase_units, key) and key in u2018:
            monkeypatch.setattr(ase_units, key, u2018[key])


# ===========================================================================
# 1. Molecular properties, isotope masses, and SymmetryWarningState
# ===========================================================================


class TestThermoProperties:
    def test_most_abundant_and_isotope_labeled_masses_and_classification(self) -> None:
        # Unlabeled chloroform: Cl uses most-abundant 35Cl (~34.96885), NOT standard 35.45.
        chcl3 = make_mol("ClC(Cl)Cl", add_hs=True)
        masses, conv = masses_from_mol(chcl3)
        assert conv == MOST_ABUNDANT_MASSES
        assert classify_mass_convention(chcl3, masses) == MOST_ABUNDANT_MASSES
        cl_idx = next(a.GetIdx() for a in chcl3.GetAtoms() if a.GetAtomicNum() == 17)
        assert math.isclose(masses[cl_idx], 34.96885268, abs_tol=1e-4)

        # Standard atomic weights vs caller-supplied masses are classified distinctly.
        pt = Chem.GetPeriodicTable()
        std_weights = np.array([pt.GetAtomicWeight(a.GetAtomicNum()) for a in chcl3.GetAtoms()])
        assert classify_mass_convention(chcl3, std_weights) == STANDARD_ATOMIC_WEIGHTS
        assert classify_mass_convention(chcl3, masses + 0.5) == CALLER_SUPPLIED_MASSES

        # Isotope-labeled [13C] ethanol reports ISOTOPE_LABELED_MASSES.
        eth13 = make_mol("[13CH3]CO", add_hs=True)
        m13, conv13 = masses_from_mol(eth13)
        assert conv13 == ISOTOPE_LABELED_MASSES
        assert classify_mass_convention(eth13, m13) == ISOTOPE_LABELED_MASSES
        assert math.isclose(m13[0], 13.003354835, abs_tol=1e-4)

    def test_symmetry_warning_state_is_run_scoped(self, caplog: pytest.LogCaptureFixture) -> None:
        state = SymmetryWarningState()
        m1 = make_mol("O", name="w1")
        m2 = make_mol("C", name="m2")
        m_sym = make_mol("C", name="ch4", props={PropertyKey.SYMMETRY_NUMBER: "12"})
        m_bad = make_mol("C", name="bad", props={PropertyKey.SYMMETRY_NUMBER: "999"})

        with caplog.at_level(logging.WARNING, logger="Auto3D.engines.thermo.properties"):
            assert symmetry_number_from_mol(m1, warning_state=state) == 1
            assert symmetry_number_from_mol(m2, warning_state=state) == 1
            assert symmetry_number_from_mol(m_sym, warning_state=state) == 12
        # Default sigma=1 warning fired ONCE across both m1 and m2.
        default_warns = [r for r in caplog.records if "No 'symmetry_number' property" in r.message]
        assert len(default_warns) == 1

        # Fresh run state emits the warning once again.
        fresh = SymmetryWarningState()
        with caplog.at_level(logging.WARNING, logger="Auto3D.engines.thermo.properties"):
            assert symmetry_number_from_mol(m2, warning_state=fresh) == 1
            assert symmetry_number_from_mol(m_bad, warning_state=fresh) == 1
        default_warns_after = [
            r for r in caplog.records if "No 'symmetry_number' property" in r.message
        ]
        assert len(default_warns_after) == 2
        assert any("invalid 'symmetry_number'" in r.message for r in caplog.records)

        # Geometry classification.
        assert classify_geometry(np.array([[0.0, 0.0, 0.0]]), np.array([39.96])) == "monatomic"
        assert (
            classify_geometry(np.array([[0.0, 0.0, 0.0], [1.2, 0.0, 0.0]]), np.array([16.0, 16.0]))
            == "linear"
        )
        h2o_xyz = np.array([[0.0, 0.0, 0.1173], [0.0, 0.7572, -0.4692], [0.0, -0.7572, -0.4692]])
        assert classify_geometry(h2o_xyz, np.array([16.0, 1.0, 1.0])) == "nonlinear"


# ===========================================================================
# 2. Vibrational projection, bent/quasilinear crossover, and saddle analysis
# ===========================================================================


class TestVibrations:
    def test_eckart_sayvetz_projection_monatomic_linear_and_nonlinear(self) -> None:
        # Monatomic Ar -> 0 modes.
        proj_ar = project_hessian(None, np.array([[0.0, 0.0, 0.0]]), np.array([39.9624]))
        assert proj_ar.wavenumbers_cm == ()
        assert proj_ar.mode_geometry == "monatomic"
        assert proj_ar.projection_warning is False

        # Linear O2 with exact harmonic stretch k=70 eV/A^2 -> 1 mode, zero discarded residual.
        o2_xyz = np.array([[0.0, 0.0, 0.0], [1.21, 0.0, 0.0]], dtype=np.float64)
        o2_m = np.array([15.99491461957, 15.99491461957], dtype=np.float64)
        h_o2 = _spring_hessian(o2_xyz, [(0, 1, 70.0)])
        proj_o2 = project_hessian(h_o2, o2_xyz, o2_m, name="O2")
        assert len(proj_o2.wavenumbers_cm) == 1
        assert proj_o2.mode_geometry == "linear"
        assert proj_o2.projection_warning is False
        assert proj_o2.max_discarded_cm < 1e-5
        assert proj_o2.wavenumbers_cm[0] > 1400.0

        # Nonlinear H2O with 3 pairwise springs -> 3 positive internal modes, 6 zero external modes.
        h2o_xyz = np.array(
            [[0.0, 0.0, 0.1173], [0.0, 0.7572, -0.4692], [0.0, -0.7572, -0.4692]],
            dtype=np.float64,
        )
        h2o_m = np.array([15.99491461957, 1.00782503223, 1.00782503223], dtype=np.float64)
        h_h2o = _spring_hessian(h2o_xyz, [(0, 1, 45.0), (0, 2, 45.0), (1, 2, 10.0)])
        proj_h2o = project_hessian(h_h2o, h2o_xyz, h2o_m, name="H2O")
        assert len(proj_h2o.wavenumbers_cm) == 3
        assert proj_h2o.mode_geometry == "nonlinear"
        assert proj_h2o.projection_warning is False
        assert proj_h2o.max_discarded_cm < 1e-3

        # Non-invariant Hessian H = 10*I_9 triggers projection_warning=True on nonlinear H2O,
        # and _external_mode_basis keeps the 3 translations and 3 rotations cleanly orthonormal.
        basis, rot_sv = _external_mode_basis(h2o_xyz, h2o_m)
        assert basis.shape == (9, 6)
        np.testing.assert_allclose(basis.T @ basis, np.eye(6), atol=1e-12)
        assert np.all(rot_sv > 0.0)
        proj_noninv = project_hessian(
            10.0 * np.eye(9, dtype=np.float64), h2o_xyz, h2o_m, name="noninv"
        )
        assert proj_noninv.projection_warning is True
        assert proj_noninv.max_discarded_cm > 100.0

    def test_bent_reclassification_and_quasilinear_rotor_floor_g_continuity(self) -> None:
        masses = np.array([12.0, 15.99491461957, 15.99491461957], dtype=np.float64)
        temp = STANDARD_TEMPERATURE_K
        floor = CLASSICAL_ROTOR_FLOOR_AMU_A2_K / temp

        # 1. Bent inside 0.25 A window with I_min > floor -> BENT_RECLASSIFIED (3N-6, nonlinear rotor).
        bent_xyz = np.array([[0.0, 0.12, 0.0], [-1.16, 0.0, 0.0], [1.16, 0.0, 0.0]])
        assert classify_geometry(bent_xyz, masses) == "linear"
        moments_bent, _ = inertia_tensor_and_moments(bent_xyz, masses)
        assert float(moments_bent[0]) > floor
        h_bent = _spring_hessian(bent_xyz, [(0, 1, 80.0), (0, 2, 80.0), (1, 2, 15.0)])
        proj_bent = project_hessian(h_bent, bent_xyz, masses, temperature_k=temp, name="bent")
        assert proj_bent.linearity_verdict == BENT_RECLASSIFIED
        assert proj_bent.mode_geometry == "nonlinear"
        assert proj_bent.rotor_geometry == "nonlinear"
        assert len(proj_bent.wavenumbers_cm) == 3

        # 2. Quasilinear tiny bend with I_min < floor -> BENT_QUASILINEAR (3N-6, linear rotor).
        quasi_xyz = np.array([[0.0, 0.01, 0.0], [-1.16, 0.0, 0.0], [1.16, 0.0, 0.0]])
        assert classify_geometry(quasi_xyz, masses) == "linear"
        moments_q, _ = inertia_tensor_and_moments(quasi_xyz, masses)
        assert 0.0 < float(moments_q[0]) < floor
        h_quasi = _spring_hessian(quasi_xyz, [(0, 1, 80.0), (0, 2, 80.0), (1, 2, 15.0)])
        proj_q = project_hessian(h_quasi, quasi_xyz, masses, temperature_k=temp, name="quasi")
        assert proj_q.linearity_verdict == BENT_QUASILINEAR
        assert proj_q.mode_geometry == "nonlinear"
        assert proj_q.rotor_geometry == "linear"
        assert len(proj_q.wavenumbers_cm) == 3

        # 3. Verify exact Gibbs free energy continuity right at the quantum-rotor crossover:
        # At I_0 = floor = h^2 / (8 pi^3 k_B T), choosing an equilateral bend where I_1 ~= I_2,
        # G_nonlinear - G_linear vanishes continuously (quantum-rotor crossover condition).
        m_c, m_o = masses[0], masses[1]
        m_tot = m_c + 2.0 * m_o
        dy_cross = math.sqrt(floor * m_tot / (m_c * 2.0 * m_o))
        cross_xyz = np.array([[0.0, dy_cross, 0.0], [-5.0, 0.0, 0.0], [5.0, 0.0, 0.0]])
        geom_cross = MolecularGeometry(cross_xyz, (6, 8, 8), masses, 0, 1, 2, MOST_ABUNDANT_MASSES)
        spec_cross = VibrationSpectrum(
            (500.0, 1200.0, 2300.0), (500.0, 1200.0, 2300.0), 0, 0, 0, 0.0, False, False
        )
        rrho = RRHOModel()
        g_lin = rrho.evaluate(
            geometry=geom_cross,
            spectrum=spec_cross,
            rotor_geometry="linear",
            electronic_energy_ev=-100.0,
            temperature_k=temp,
        ).gibbs_ev
        g_nonlin = rrho.evaluate(
            geometry=geom_cross,
            spectrum=spec_cross,
            rotor_geometry="nonlinear",
            electronic_energy_ev=-100.0,
            temperature_k=temp,
        ).gibbs_ev
        assert abs(g_nonlin - g_lin) < 1e-5

    def test_analyze_spectrum_soft_inversion_ts_and_higher_order_saddle(self) -> None:
        # Soft imaginary mode (< 50 cm^-1) inverted to |nu|.
        proj_soft = Projection(
            (-22.5, 110.0, 500.0), "nonlinear", "nonlinear", "nonlinear", 0.0, 22.5, False
        )
        sp_soft = analyze_spectrum(proj_soft, imag_cutoff_cm=50.0)
        assert sp_soft.n_imaginary == 1
        assert sp_soft.n_inverted == 1
        assert sp_soft.n_removed == 0
        assert sp_soft.max_imag_cm == pytest.approx(22.5)
        assert sp_soft.real_wavenumbers_cm == (22.5, 110.0, 500.0)
        assert sp_soft.is_transition_state is False
        assert sp_soft.is_higher_order_saddle is False

        # True first-order TS (1 mode >= 50 cm^-1).
        proj_ts = Projection(
            (-280.0, -15.0, 400.0), "nonlinear", "nonlinear", "nonlinear", 0.0, 15.0, False
        )
        sp_ts = analyze_spectrum(proj_ts, imag_cutoff_cm=50.0)
        assert sp_ts.n_imaginary == 2
        assert sp_ts.n_inverted == 1
        assert sp_ts.n_removed == 1
        assert sp_ts.max_imag_cm == pytest.approx(280.0)
        assert sp_ts.is_transition_state is True
        assert sp_ts.is_higher_order_saddle is False
        assert sp_ts.real_wavenumbers_cm == (15.0, 400.0)

        # Higher-order saddle (n_removed >= 2).
        proj_ho = Projection(
            (-350.0, -120.0, 400.0), "nonlinear", "nonlinear", "nonlinear", 0.0, 120.0, False
        )
        sp_ho = analyze_spectrum(proj_ho, imag_cutoff_cm=50.0)
        assert sp_ho.n_removed == 2
        assert sp_ho.is_transition_state is True
        assert sp_ho.is_higher_order_saddle is True

    def test_rrho_subnormal_wavenumber_and_nan_rejection(self) -> None:
        h2o_xyz = np.array(
            [[0.0, 0.0, 0.1173], [0.0, 0.7572, -0.4692], [0.0, -0.7572, -0.4692]],
            dtype=np.float64,
        )
        h2o_m = np.array([15.99491461957, 1.00782503223, 1.00782503223], dtype=np.float64)
        geom = MolecularGeometry(h2o_xyz, (8, 1, 1), h2o_m, 0, 1, 2, MOST_ABUNDANT_MASSES)

        # Subnormal positive wavenumber nu = 1e-320 must not raise ZeroDivisionError.
        spec_subnormal = VibrationSpectrum(
            raw_wavenumbers_cm=(1e-320, 1594.7, 3657.1),
            real_wavenumbers_cm=(1e-320, 1594.7, 3657.1),
            n_imaginary=0,
            n_inverted=0,
            n_removed=0,
            max_imag_cm=0.0,
            is_transition_state=False,
            is_higher_order_saddle=False,
        )
        for model in (RRHOModel(), TruhlarQRRHOModel(), GrimmeQRRHOModel()):
            terms = model.evaluate(
                geometry=geom,
                spectrum=spec_subnormal,
                rotor_geometry="nonlinear",
                electronic_energy_ev=-100.0,
                temperature_k=298.15,
            )
            assert math.isfinite(terms.gibbs_ev)
            assert math.isfinite(terms.enthalpy_ev)
            assert math.isfinite(terms.entropy_ev_per_k)
            assert math.isfinite(terms.zpe_ev)

        # NaN wavenumber rejected with NumericalError.
        spec_nan = VibrationSpectrum(
            raw_wavenumbers_cm=(float("nan"), 1594.7, 3657.1),
            real_wavenumbers_cm=(float("nan"), 1594.7, 3657.1),
            n_imaginary=0,
            n_inverted=0,
            n_removed=0,
            max_imag_cm=0.0,
            is_transition_state=False,
            is_higher_order_saddle=False,
        )
        for model in (RRHOModel(), TruhlarQRRHOModel(), GrimmeQRRHOModel()):
            with pytest.raises(NumericalError, match="finite real numbers"):
                model.evaluate(
                    geometry=geom,
                    spectrum=spec_nan,
                    rotor_geometry="nonlinear",
                    electronic_energy_ev=-100.0,
                    temperature_k=298.15,
                )


# ===========================================================================
# 3. RRHO cross-verification (< 1e-10 Ha vs ASE CODATA 2018), Truhlar, Grimme, plugin
# ===========================================================================


class TestRRHOAndQRRHO:
    def test_cross_verify_rrho_against_ase_codata2018_under_1e10_hartree(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _apply_codata_2018_to_ase(monkeypatch)
        rrho = RRHOModel()
        temp = 298.15
        pres = STANDARD_PRESSURE_PA

        # Build representative geometries across all 8 chemical/physical regimes.
        eth_mol = make_3d_mol("CCO", name="eth", seed=42)
        eth_xyz = np.asarray(eth_mol.GetConformer().GetPositions(), dtype=np.float64)
        eth_z = tuple(int(a.GetAtomicNum()) for a in eth_mol.GetAtoms())
        eth_m, _ = masses_from_mol(eth_mol)

        eth13_mol = make_3d_mol("[13CH3]CO", name="eth13", seed=42)
        eth13_xyz = np.asarray(eth13_mol.GetConformer().GetPositions(), dtype=np.float64)
        eth13_z = tuple(int(a.GetAtomicNum()) for a in eth13_mol.GetAtoms())
        eth13_m, _ = masses_from_mol(eth13_mol)

        ch4_mol = make_3d_mol("C", name="ch4", seed=42)
        ch4_xyz = np.asarray(ch4_mol.GetConformer().GetPositions(), dtype=np.float64)
        ch4_z = tuple(int(a.GetAtomicNum()) for a in ch4_mol.GetAtoms())
        ch4_m, _ = masses_from_mol(ch4_mol)

        cases: list[
            tuple[
                str,
                NDArray[np.float64],
                tuple[int, ...],
                NDArray[np.float64],
                GeometryClass,
                int,
                int,
                tuple[float, ...],
                bool,
            ]
        ] = [
            (
                "monatomic_Ar",
                np.array([[0.0, 0.0, 0.0]]),
                (18,),
                np.array([39.9623831237]),
                "monatomic",
                1,
                1,
                (),
                False,
            ),
            (
                "linear_triplet_O2",
                np.array([[0.0, 0.0, 0.0], [1.2075, 0.0, 0.0]]),
                (8, 8),
                np.array([15.99491461957, 15.99491461957]),
                "linear",
                2,
                3,
                (1580.19,),
                False,
            ),
            (
                "nonlinear_H2O",
                np.array([[0.0, 0.0, 0.1173], [0.0, 0.7572, -0.4692], [0.0, -0.7572, -0.4692]]),
                (8, 1, 1),
                np.array([15.99491461957, 1.00782503223, 1.00782503223]),
                "nonlinear",
                2,
                1,
                (1594.7, 3657.1, 3755.9),
                False,
            ),
            (
                "nonlinear_CH4_sigma12",
                ch4_xyz,
                ch4_z,
                ch4_m,
                "nonlinear",
                12,
                1,
                (1306.0, 1306.0, 1306.0, 1534.0, 1534.0, 2917.0, 3019.0, 3019.0, 3019.0),
                False,
            ),
            (
                "nonlinear_ethanol",
                eth_xyz,
                eth_z,
                eth_m,
                "nonlinear",
                1,
                1,
                tuple(200.0 + 150.0 * i for i in range(21)),
                False,
            ),
            (
                "nonlinear_13C_ethanol",
                eth13_xyz,
                eth13_z,
                eth13_m,
                "nonlinear",
                1,
                1,
                tuple(195.0 + 148.0 * i for i in range(21)),
                False,
            ),
            (
                "linear_CO2",
                np.array([[0.0, 0.0, 0.0], [-1.16, 0.0, 0.0], [1.16, 0.0, 0.0]]),
                (6, 8, 8),
                np.array([12.0, 15.99491461957, 15.99491461957]),
                "linear",
                2,
                1,
                (667.0, 667.0, 1333.0, 2349.0),
                False,
            ),
            (
                "transition_state_H2O",
                np.array([[0.0, 0.0, 0.1173], [0.0, 0.7572, -0.4692], [0.0, -0.7572, -0.4692]]),
                (8, 1, 1),
                np.array([15.99491461957, 1.00782503223, 1.00782503223]),
                "nonlinear",
                2,
                1,
                (-350.0, 1600.0, 3700.0),
                True,
            ),
        ]

        for label, xyz, zs, masses, rotor_geom, sigma, mult, raw_freqs, is_ts in cases:
            e_elec = -1234.5678
            real_freqs = tuple(f for f in raw_freqs if f > 0.0)
            spec = VibrationSpectrum(
                raw_wavenumbers_cm=raw_freqs,
                real_wavenumbers_cm=real_freqs,
                n_imaginary=1 if is_ts else 0,
                n_inverted=0,
                n_removed=1 if is_ts else 0,
                max_imag_cm=350.0 if is_ts else 0.0,
                is_transition_state=is_ts,
                is_higher_order_saddle=False,
            )
            geom = MolecularGeometry(xyz, zs, masses, 0, mult, sigma, MOST_ABUNDANT_MASSES)
            terms = rrho.evaluate(
                geometry=geom,
                spectrum=spec,
                rotor_geometry=rotor_geom,
                electronic_energy_ev=e_elec,
                temperature_k=temp,
                pressure_pa=pres,
            )

            atoms = ase.Atoms(numbers=list(zs), positions=xyz)
            atoms.set_masses(masses)
            vib_e: list[complex | float] = [
                (complex(0.0, abs(nu) * _WAVENUMBER_TO_EV) if nu < 0.0 else nu * _WAVENUMBER_TO_EV)
                for nu in raw_freqs
            ]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                ase_thermo = IdealGasThermo(
                    vib_energies=vib_e,
                    potentialenergy=e_elec,
                    atoms=atoms,
                    geometry=rotor_geom,
                    symmetrynumber=sigma,
                    spin=(mult - 1) / 2.0,
                    ignore_imag_modes=is_ts,
                )
            zpe_ase = float(ase_thermo.get_ZPE_correction()) * EV_TO_HARTREE
            h_ase = float(ase_thermo.get_enthalpy(temp, verbose=False)) * EV_TO_HARTREE
            s_ase = float(ase_thermo.get_entropy(temp, pres, verbose=False)) * EV_TO_HARTREE
            g_ase = float(ase_thermo.get_gibbs_energy(temp, pres, verbose=False)) * EV_TO_HARTREE

            assert abs(terms.zpe_hartree - zpe_ase) < 1e-10, f"{label} ZPE mismatch"
            assert abs(terms.enthalpy_hartree - h_ase) < 1e-10, f"{label} H mismatch"
            assert abs(terms.entropy_hartree_per_k - s_ase) < 1e-10, f"{label} S mismatch"
            assert abs(terms.gibbs_hartree - g_ase) < 1e-10, f"{label} G mismatch"

    def test_truhlar_grimme_options_and_custom_thermo_model_plugin(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        xyz = np.array([[0.0, 0.0, 0.1173], [0.0, 0.7572, -0.4692], [0.0, -0.7572, -0.4692]])
        masses = np.array([15.99491461957, 1.00782503223, 1.00782503223])
        geom = MolecularGeometry(xyz, (8, 1, 1), masses, 0, 1, 2, MOST_ABUNDANT_MASSES)
        freqs = (15.0, 60.0, 1500.0)
        spec = VibrationSpectrum(freqs, freqs, 0, 0, 0, 0.0, False, False)
        temp = 298.15

        t_rrho = RRHOModel().evaluate(
            geometry=geom,
            spectrum=spec,
            rotor_geometry="nonlinear",
            electronic_energy_ev=-100.0,
            temperature_k=temp,
        )
        t_truhlar = TruhlarQRRHOModel(cutoff_cm=100.0).evaluate(
            geometry=geom,
            spectrum=spec,
            rotor_geometry="nonlinear",
            electronic_energy_ev=-100.0,
            temperature_k=temp,
        )
        t_grimme = GrimmeQRRHOModel(cutoff_cm=100.0).evaluate(
            geometry=geom,
            spectrum=spec,
            rotor_geometry="nonlinear",
            electronic_energy_ev=-100.0,
            temperature_k=temp,
        )

        # Truhlar & Grimme keep ZPE and H strictly unfloored (identical to RRHO).
        assert t_truhlar.zpe_ev == pytest.approx(t_rrho.zpe_ev, abs=1e-14)
        assert t_truhlar.enthalpy_ev == pytest.approx(t_rrho.enthalpy_ev, abs=1e-14)
        assert t_grimme.zpe_ev == pytest.approx(t_rrho.zpe_ev, abs=1e-14)
        assert t_grimme.enthalpy_ev == pytest.approx(t_rrho.enthalpy_ev, abs=1e-14)

        # Truhlar floors 2 modes (< 100 cm^-1), lowering entropy vs RRHO, with exact G = H - T*S.
        assert t_truhlar.n_raised_modes == 2
        assert t_truhlar.entropy_ev_per_k < t_rrho.entropy_ev_per_k
        assert math.isclose(
            t_truhlar.gibbs_ev,
            t_truhlar.enthalpy_ev - temp * t_truhlar.entropy_ev_per_k,
            rel_tol=0.0,
            abs_tol=1e-13,
        )

        # Grimme damped free-rotor entropy approaches a finite ceiling as nu -> 0 monotonically.
        nu_grid = [1000.0, 300.0, 100.0, 50.0, 20.0, 5.0, 1.0, 1e-3, 1e-9, 0.0]
        entropies = [
            _grimme_mode_entropy(
                nu,
                temp,
                cutoff_cm=100.0,
                alpha=4.0,
                b_av_kg_m2=DEFAULT_GRIMME_B_AV_KG_M2,
            )
            for nu in nu_grid
        ]
        assert all(math.isfinite(s) for s in entropies)
        for a, b in zip(entropies, entropies[1:], strict=False):
            assert b >= a - 1e-15
        expected_ceiling = GAS_CONSTANT_EV_PER_K * (
            0.5
            + 0.5
            * math.log(
                8.0
                * math.pi**3
                * DEFAULT_GRIMME_B_AV_KG_M2
                * BOLTZMANN_K
                * temp
                / (PLANCK_H * PLANCK_H)
            )
        )
        assert entropies[-1] == pytest.approx(expected_ceiling, rel=1e-12)
        assert entropies[-2] == pytest.approx(expected_ceiling, rel=1e-7)

        # create_thermo_model forwards Grimme (alpha, b_av_kg_m2) and rejects unknown options.
        assert {"grimme", "rrho", "truhlar"} <= set(list_thermo_models())
        grimme_tuned = create_thermo_model(
            "grimme",
            low_freq_cutoff_cm=80.0,
            alpha=3.0,
            b_av_kg_m2=2.5e-44,
        )
        assert isinstance(grimme_tuned, GrimmeQRRHOModel)
        assert grimme_tuned.cutoff_cm == pytest.approx(80.0)
        assert grimme_tuned.alpha == pytest.approx(3.0)
        assert grimme_tuned.b_av_kg_m2 == pytest.approx(2.5e-44)
        with pytest.raises(ConfigurationError, match="unknown model_options"):
            create_thermo_model("grimme", bogus_param=1.0)
        with pytest.raises(ConfigurationError, match="does not accept model_options"):
            create_thermo_model("truhlar", alpha=4.0)

        # Custom ThermoModel plugin registration (register, replace, unregister) on isolated registry.
        class _ConstantOffsetModel:
            def __init__(self, offset: float = 0.5) -> None:
                self._offset = offset

            @property
            def name(self) -> str:
                return "offset_test"

            def evaluate(
                self,
                *,
                geometry: MolecularGeometry,
                spectrum: VibrationSpectrum,
                rotor_geometry: GeometryClass,
                electronic_energy_ev: float,
                temperature_k: float,
                pressure_pa: float = STANDARD_PRESSURE_PA,
            ) -> ThermoTerms:
                base = RRHOModel().evaluate(
                    geometry=geometry,
                    spectrum=spectrum,
                    rotor_geometry=rotor_geometry,
                    electronic_energy_ev=electronic_energy_ev,
                    temperature_k=temperature_k,
                    pressure_pa=pressure_pa,
                )
                return ThermoTerms(
                    electronic_energy_ev=base.electronic_energy_ev,
                    zpe_ev=base.zpe_ev,
                    enthalpy_ev=base.enthalpy_ev,
                    entropy_ev_per_k=base.entropy_ev_per_k,
                    gibbs_ev=base.gibbs_ev + self._offset,
                    temperature_k=base.temperature_k,
                    pressure_pa=base.pressure_pa,
                    n_raised_modes=0,
                    convention="OffsetTest",
                )

        isolated: Registry[Any, str] = Registry(kind="thermo model", case_insensitive=True)
        monkeypatch.setattr(rrho_mod, "THERMO_MODELS", isolated)
        register_thermo_model(
            "offset_test",
            lambda *, low_freq_cutoff_cm=100.0, offset=0.5: _ConstantOffsetModel(offset=offset),
            aliases=("ot",),
            meta="custom",
        )
        assert list_thermo_models() == ("offset_test",)

        custom: ThermoModel = create_thermo_model("OT", offset=0.75)
        t_custom = custom.evaluate(
            geometry=geom,
            spectrum=spec,
            rotor_geometry="nonlinear",
            electronic_energy_ev=-100.0,
            temperature_k=temp,
        )
        assert t_custom.convention == "OffsetTest"
        assert t_custom.gibbs_ev == pytest.approx(t_rrho.gibbs_ev + 0.75)

        register_thermo_model(
            "offset_test",
            lambda *, low_freq_cutoff_cm=100.0: _ConstantOffsetModel(offset=1.0),
            aliases=("ot2",),
            replace=True,
        )
        assert unregister_thermo_model("ot2") is True
        assert unregister_thermo_model("offset_test") is False


# ===========================================================================
# 4. Relaxer (BFGS & NoOp), symmetry round-trip, runner, & ItemProgressEvent
# ===========================================================================


class _FixedOutcomeRelaxer:
    """Test double relaxer returning caller-supplied coords and convergence status."""

    def __init__(
        self, coords: NDArray[np.float64], *, converged: bool = True, fmax: float = 0.0
    ) -> None:
        self._coords = coords
        self._converged = converged
        self._fmax = fmax

    def relax(
        self,
        coords: NDArray[np.float64],
        atomic_numbers: Sequence[int],
        charge: int,
        multiplicity: int,
        potential: Potential,
        *,
        force_tol: float,
        max_steps: int,
    ) -> RelaxResult:
        del coords, atomic_numbers, charge, multiplicity, potential, force_tol, max_steps
        return RelaxResult(
            coords=self._coords.copy(),
            energy_ev=-50.0,
            fmax=self._fmax,
            steps=3,
            converged=self._converged,
        )


class TestRelaxerAndRunner:
    def test_native_bfgs_and_noop_relaxer_and_max_steps_zero(self, tmp_path: Path) -> None:
        eq = np.array([[0.0, 0.0, 0.12], [0.0, 0.76, -0.47], [0.0, -0.76, -0.47]], dtype=np.float64)
        pot = DummyPotential(
            spring_k=10.0,
            target_coords=eq,
            provide_analytic_hessian=True,
            dtype=torch.float64,
        )
        start = eq + np.array([[0.15, -0.05, 0.08], [-0.1, 0.05, 0.0], [0.05, 0.1, -0.04]])

        relaxer = NativeBFGSRelaxer()
        res = relaxer.relax(start, (8, 1, 1), 0, 1, pot, force_tol=1e-6, max_steps=50)
        assert res.converged is True
        assert res.fmax <= 1e-6
        np.testing.assert_allclose(res.coords, eq, atol=1e-6)

        # Monatomic returns immediately with 0 steps.
        res_mono = relaxer.relax(
            np.array([[1.0, 2.0, 3.0]]), (18,), 0, 1, pot, force_tol=1e-4, max_steps=10
        )
        assert res_mono.converged is True and res_mono.steps == 0 and res_mono.fmax == 0.0

        # Tiny max_steps returns converged=False.
        res_unconv = relaxer.relax(start, (8, 1, 1), 0, 1, pot, force_tol=1e-9, max_steps=1)
        assert res_unconv.converged is False

        # NoOpRelaxer evaluates single-point energy/forces without moving coords.
        noop_res = NoOpRelaxer().relax(start, (8, 1, 1), 0, 1, pot, force_tol=1e-6, max_steps=100)
        assert noop_res.converged is True
        assert noop_res.steps == 0
        assert noop_res.fmax > 0.0
        np.testing.assert_array_equal(noop_res.coords, start)

        # NativeBFGSRelaxer converges a soft harmonic mode (k=0.01 eV/A^2, fmax=5e-4) in <= 10 steps.
        soft_eq = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
        soft_start = soft_eq + np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float64)
        pot_soft = DummyPotential(spring_k=0.01, target_coords=soft_eq, dtype=torch.float64)
        soft_res = NativeBFGSRelaxer().relax(
            soft_start, (6, 6), 0, 1, pot_soft, force_tol=5e-4, max_steps=100
        )
        assert soft_res.converged is True
        assert soft_res.steps <= 10
        assert soft_res.fmax <= 5e-4

        # ThermoConfig(max_steps=0) selects NoOpRelaxer automatically, preserves coordinates,
        # satisfies ThermoRecordProtocol, and round-trips symmetry_number through SDF.
        h2_xyz = np.array([[0.0, 0.0, 0.0], [0.76, 0.0, 0.0]], dtype=np.float64)
        pot_h2 = DummyPotential(
            spring_k=40.0,
            target_coords=np.array([[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]], dtype=np.float64),
            provide_analytic_hessian=True,
            dtype=torch.float64,
        )
        h2_s2 = make_mol_with_coords(
            "[H][H]",
            h2_xyz,
            name="h2_s2",
            add_hs=False,
            props={PropertyKey.SYMMETRY_NUMBER: "2"},
        )
        cfg_norelax = ThermoConfig(
            model="grimme",
            model_options={"alpha": 3.5, "b_av_kg_m2": 1.5e-44},
            temperature_k=298.15,
            max_steps=0,
        )
        res_nr = compute_mol_thermo(h2_s2, pot_h2, cfg_norelax)
        assert isinstance(res_nr, ThermoRecordProtocol)
        assert res_nr.failed_reason is None
        assert res_nr.converged is True
        np.testing.assert_allclose(res_nr.mol.GetConformer().GetPositions(), h2_xyz, atol=1e-12)
        assert res_nr.mol.GetProp(PropertyKey.SYMMETRY_NUMBER) == "2"
        assert res_nr.mol.GetProp(PropertyKey.THERMO_MODEL) == "grimme"

        # Round-trip through SDF preserves symmetry_number and reproduces exact Gibbs energy.
        sdf_rt = write_sdf(tmp_path / "sym_rt.sdf", [res_nr.mol])
        loaded_h2 = read_sdf(sdf_rt)[0]
        assert loaded_h2.GetProp(PropertyKey.SYMMETRY_NUMBER) == "2"
        res_rt = compute_mol_thermo(loaded_h2, pot_h2, cfg_norelax)
        assert res_rt.terms is not None and res_nr.terms is not None
        assert res_rt.terms.gibbs_hartree == pytest.approx(res_nr.terms.gibbs_hartree, abs=1e-12)

    def test_post_relaxation_failures_keep_pristine_input_coords(self) -> None:
        cfg = ThermoConfig(temperature_k=298.15)
        pot = DummyPotential(spring_k=10.0, provide_analytic_hessian=True, dtype=torch.float64)

        # 1. Relaxation not converged -> converged=False, thermo_failed=not_converged, pristine coords.
        chiral = make_3d_mol(
            "C[C@H](F)Cl",
            name="chiral",
            props={
                PropertyKey.G_HARTREE: "-999.0",
                PropertyKey.G_REL_KCAL_MOL: "1.0",
                PropertyKey.SYMMETRY_NUMBER: "1",
            },
        )
        pristine = np.asarray(chiral.GetConformer().GetPositions(), dtype=np.float64).copy()
        res_unconv = compute_mol_thermo(
            chiral,
            pot,
            cfg,
            relaxer=_FixedOutcomeRelaxer(pristine + 0.5, converged=False, fmax=0.2),
        )
        assert res_unconv.failed_reason == "not_converged"
        assert res_unconv.mol.GetProp(PropertyKey.CONVERGED) == "False"
        assert res_unconv.mol.GetProp(PropertyKey.THERMO_FAILED) == "not_converged"
        assert not res_unconv.mol.HasProp(PropertyKey.G_HARTREE)
        np.testing.assert_allclose(
            res_unconv.mol.GetConformer().GetPositions(), pristine, atol=1e-12
        )

        # 2. Stereo inversion during relaxation -> stereo_changed=True, thermo_failed=stereo_changed, pristine coords.
        mirrored = pristine.copy()
        mirrored[:, 0] *= -1.0
        res_stereo = compute_mol_thermo(
            chiral,
            pot,
            cfg,
            relaxer=_FixedOutcomeRelaxer(mirrored, converged=True),
        )
        assert res_stereo.failed_reason == "stereo_changed"
        assert res_stereo.mol.GetProp(PropertyKey.STEREO_CHANGED) == "True"
        assert res_stereo.mol.GetProp(PropertyKey.THERMO_FAILED) == "stereo_changed"
        np.testing.assert_allclose(
            res_stereo.mol.GetConformer().GetPositions(), pristine, atol=1e-12
        )

        # 3. Connectivity broken during relaxation -> thermo_failed=connectivity, pristine coords.
        h2 = make_mol_with_coords(
            "[H][H]",
            [[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]],
            name="h2",
            add_hs=False,
            props={PropertyKey.SYMMETRY_NUMBER: "2"},
        )
        h2_pristine = np.asarray(h2.GetConformer().GetPositions(), dtype=np.float64).copy()
        stretched = np.array([[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]], dtype=np.float64)
        res_conn = compute_mol_thermo(
            h2, pot, cfg, relaxer=_FixedOutcomeRelaxer(stretched, converged=True)
        )
        assert res_conn.failed_reason == "connectivity"
        assert res_conn.mol.GetProp(PropertyKey.THERMO_FAILED) == "connectivity"
        np.testing.assert_allclose(
            res_conn.mol.GetConformer().GetPositions(), h2_pristine, atol=1e-12
        )

    def test_temperature_rejection_exception_isolation_input_order_and_item_progress_events(
        self,
    ) -> None:
        cfg = ThermoConfig(temperature_k=298.15, relative_gibbs=True)
        h2_a = make_mol_with_coords(
            "[H][H]",
            [[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]],
            name="h2",
            add_hs=False,
            props={PropertyKey.SYMMETRY_NUMBER: "2"},
        )
        pot_ok = DummyPotential(
            spring_k=40.0,
            target_coords=np.array([[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]]),
            provide_analytic_hessian=True,
            dtype=torch.float64,
        )

        # Non-finite / non-positive temperatures rejected immediately.
        bad_temps: tuple[Any, ...] = (float("inf"), float("-inf"), float("nan"), 0.0, -50.0, True)
        for bad_t in bad_temps:
            with pytest.raises(ConfigurationError):
                compute_mol_thermo(h2_a, pot_ok, cfg, temperature=bad_t)
            with pytest.raises(ConfigurationError):
                compute_thermo_mols([h2_a], pot_ok, cfg, temperature=bad_t)

        # Batch exception isolation + exact input-order preservation + ItemProgressEvent telemetry:
        #   [0] valid h2 ("first"),
        #   [1] defective no-conformer mol ("no_conf"),
        #   [2] mol whose temperature callable raises ("bad_temp_cb"),
        #   [3] valid h2 ("last").
        m0 = make_mol_with_coords(
            "[H][H]",
            [[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]],
            name="first",
            add_hs=False,
            props={PropertyKey.SYMMETRY_NUMBER: "2"},
        )
        m1 = make_mol("O", name="no_conf", add_hs=True)
        m2 = make_mol_with_coords(
            "[H][H]",
            [[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]],
            name="bad_temp_cb",
            add_hs=False,
            props={PropertyKey.SYMMETRY_NUMBER: "2"},
        )
        m3 = make_mol_with_coords(
            "[H][H]",
            [[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]],
            name="last",
            add_hs=False,
            props={PropertyKey.SYMMETRY_NUMBER: "2"},
        )

        def _per_mol_temp(mol: Chem.Mol) -> float:
            if mol.GetProp("_Name") == "bad_temp_cb":
                raise ValueError("corrupt mol_info temperature")
            return 298.15

        events: list[RunEvent] = []
        results = compute_thermo_mols(
            [m0, m1, m2, m3],
            pot_ok,
            cfg,
            temperature=_per_mol_temp,
            on_event=events.append,
        )
        assert [r.mol.GetProp("_Name") for r in results] == [
            "first",
            "no_conf",
            "bad_temp_cb",
            "last",
        ]
        assert all(isinstance(r, ThermoRecordProtocol) for r in results)

        assert results[0].failed_reason is None
        assert results[0].mol.HasProp(PropertyKey.G_HARTREE)
        assert results[0].mol.HasProp(PropertyKey.E_REL_KCAL_MOL)
        assert results[0].mol.HasProp(PropertyKey.G_REL_KCAL_MOL)

        assert results[1].failed_reason == "no_conformer"
        assert results[1].mol.GetProp(PropertyKey.THERMO_FAILED) == "no_conformer"

        assert results[2].failed_reason == "ValueError"
        assert results[2].mol.GetProp(PropertyKey.THERMO_FAILED) == "ValueError"

        assert results[3].failed_reason is None
        assert results[3].mol.HasProp(PropertyKey.G_HARTREE)

        # ItemProgressEvent covers phases ("relax", "hessian", "rrho", "done") & final counts.
        item_evs = [ev for ev in events if isinstance(ev, ItemProgressEvent)]
        assert item_evs
        assert all(ev.stage is StageId.THERMO for ev in item_evs)
        details = {ev.detail for ev in item_evs}
        assert {"relax", "hessian", "rrho", "done"} <= details
        assert item_evs[-1].completed == 4
        assert item_evs[-1].total == 4
        assert item_evs[-1].succeeded == 2
        assert item_evs[-1].failed == 2
        assert item_evs[-1].skipped == 1

    def test_runner_none_temp_callable_stale_key_cleanup_opt_failed_and_stereo_flag(self) -> None:
        cfg = ThermoConfig(temperature_k=298.15, max_steps=0)
        h2_eq = np.array([[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]], dtype=np.float64)
        pot = DummyPotential(
            spring_k=40.0,
            target_coords=h2_eq,
            provide_analytic_hessian=True,
            dtype=torch.float64,
        )

        # 1. Temperature callable returning None is isolated as ConfigurationError failure.
        h2_none = make_mol_with_coords(
            "[H][H]", h2_eq, name="h2_none", add_hs=False, props={PropertyKey.SYMMETRY_NUMBER: "2"}
        )

        def _return_none(_m: Chem.Mol) -> Any:
            return None

        none_res = compute_thermo_mols([h2_none], pot, cfg, temperature=_return_none)
        assert none_res[0].failed_reason == "ConfigurationError"
        assert none_res[0].mol.GetProp(PropertyKey.THERMO_FAILED) == "ConfigurationError"

        # 2. Failure clears ALL stale thermo keys (G, H, S, ZPE, TS, n_imag, temp, model, etc.).
        stale_keys = (
            PropertyKey.G_HARTREE,
            PropertyKey.H_HARTREE,
            PropertyKey.S_HARTREE_PER_K,
            PropertyKey.ZPE_HARTREE,
            PropertyKey.IS_TRANSITION_STATE,
            PropertyKey.N_IMAGINARY_MODES,
            PropertyKey.N_INVERTED_IMAGINARY_MODES,
            PropertyKey.MAX_IMAGINARY_CM,
            PropertyKey.N_RAISED_MODES,
            PropertyKey.TEMPERATURE_K,
            PropertyKey.PRESSURE_PA,
            PropertyKey.THERMO_MODEL,
            PropertyKey.THERMO_CONVENTION,
            PropertyKey.THERMO_STANDARD_STATE,
            PropertyKey.THERMO_LINEARITY,
            PropertyKey.THERMO_VIB_MODES,
            PropertyKey.G_REL_KCAL_MOL,
            PropertyKey.E_REL_KCAL_MOL,
        )
        stale_mol = make_mol_with_coords(
            "[H][H]",
            h2_eq,
            name="stale",
            add_hs=False,
            props=dict.fromkeys(stale_keys, "1") | {PropertyKey.SYMMETRY_NUMBER: "2"},
        )
        fail_res = compute_mol_thermo(
            stale_mol,
            pot,
            ThermoConfig(temperature_k=298.15),
            relaxer=_FixedOutcomeRelaxer(h2_eq, converged=False, fmax=0.5),
        )
        assert fail_res.failed_reason == "not_converged"
        for k in stale_keys:
            assert not fail_res.mol.HasProp(k), f"Stale key {k} was not cleared on failure"

        # 3. Convergence clears stale opt_failed and preserves pre-existing stereo_changed=True.
        flagged_mol = make_mol_with_coords(
            "[H][H]",
            h2_eq,
            name="flagged",
            add_hs=False,
            props={
                PropertyKey.SYMMETRY_NUMBER: "2",
                PropertyKey.OPT_FAILED: "non_finite_energy",
                PropertyKey.STEREO_CHANGED: "True",
            },
        )
        ok_res = compute_mol_thermo(flagged_mol, pot, cfg)
        assert ok_res.failed_reason is None
        assert not ok_res.mol.HasProp(PropertyKey.OPT_FAILED)
        assert ok_res.mol.GetProp(PropertyKey.STEREO_CHANGED) == "True"


# ===========================================================================
# 5. ASE interoperability bridge: Auto3DCalculator cache invalidation & ASEBFGSRelaxer
# ===========================================================================


class TestASEBridge:
    def test_calculator_charge_and_spin_cache_invalidation_and_ase_relaxer(self) -> None:
        pot = DummyPotential(
            spring_k=5.0,
            base_energy_ev=-10.0,
            charge_coeff=2.0,
            mult_coeff=1.25,
            dtype=torch.float64,
        )
        eth13 = make_3d_mol("[13CH3]CO", name="eth13")
        atoms = mol_to_atoms(eth13)
        assert math.isclose(float(atoms.get_masses()[0]), 13.003354835, abs_tol=1e-4)

        calc = Auto3DCalculator(pot, charge=0, multiplicity=1)
        atoms.calc = calc

        e_q0_m1 = float(atoms.get_potential_energy())
        assert pot.energy_calls == 1
        assert pot.energy_and_forces_calls == 0
        # Repeated energy-only call on identical state hits ASE cache (0 new potential calls).
        assert float(atoms.get_potential_energy()) == pytest.approx(e_q0_m1)
        assert pot.energy_calls == 1
        assert pot.energy_and_forces_calls == 0

        # Changing charge invalidates cache and triggers energy-only recomputation (+2.0 eV).
        calc.set_charge(1)
        e_q1_m1 = float(atoms.get_potential_energy())
        assert pot.energy_calls == 2
        assert pot.energy_and_forces_calls == 0
        assert e_q1_m1 == pytest.approx(e_q0_m1 + 2.0)

        # Changing spin multiplicity invalidates cache and triggers energy-only recomputation (+2 * 1.25 eV).
        calc.multiplicity = 3
        e_q1_m3 = float(atoms.get_potential_energy())
        assert pot.energy_calls == 3
        assert pot.energy_and_forces_calls == 0
        assert e_q1_m3 == pytest.approx(e_q1_m1 + 2.5)

        # Requesting forces delegates to energy_and_forces() (incrementing energy_and_forces_calls).
        forces = np.asarray(atoms.get_forces(), dtype=np.float64)
        assert forces.shape == (len(atoms), 3)
        assert pot.energy_and_forces_calls == 1

        with pytest.raises(ValueError):
            calc.set_charge(True)
        with pytest.raises(ValueError):
            calc.set_multiplicity(0)

        # ASEBFGSRelaxer converges to the same minimum as NativeBFGSRelaxer.
        eq = np.array([[0.0, 0.0, 0.12], [0.0, 0.76, -0.47], [0.0, -0.76, -0.47]], dtype=np.float64)
        pot_h = DummyPotential(spring_k=10.0, target_coords=eq, dtype=torch.float64)
        start = eq + np.array([[0.12, -0.04, 0.06], [-0.08, 0.03, 0.0], [0.04, 0.07, -0.03]])
        res_ase = ASEBFGSRelaxer().relax(
            start, (8, 1, 1), 0, 1, pot_h, force_tol=1e-6, max_steps=50
        )
        res_nat = NativeBFGSRelaxer().relax(
            start, (8, 1, 1), 0, 1, pot_h, force_tol=1e-6, max_steps=50
        )
        assert res_ase.converged is True and res_nat.converged is True
        np.testing.assert_allclose(res_ase.coords, eq, atol=1e-6)
        np.testing.assert_allclose(res_ase.coords, res_nat.coords, atol=1e-5)

    def test_ase_relaxer_single_atom_max_steps_zero_unconverged_and_non_finite(self) -> None:
        # 1. Single-atom (n_atoms == 1) uses energy() only, converges at step 0 with zero fmax.
        pot_ar = DummyPotential(spring_k=5.0, base_energy_ev=-3.5, dtype=torch.float64)
        ar_xyz = np.array([[0.2, -0.1, 0.3]], dtype=np.float64)
        res_ar = ASEBFGSRelaxer().relax(ar_xyz, (18,), 0, 1, pot_ar, force_tol=1e-6, max_steps=50)
        assert res_ar.converged is True
        assert res_ar.steps == 0
        assert res_ar.fmax == 0.0
        assert pot_ar.energy_calls == 1
        assert pot_ar.energy_and_forces_calls == 0
        np.testing.assert_allclose(res_ar.coords, ar_xyz)

        # 2. max_steps == 0 performs single-point evaluation without moving coordinates.
        eq = np.array([[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]], dtype=np.float64)
        start = eq + np.array([[0.0, 0.0, 0.0], [0.25, 0.0, 0.0]], dtype=np.float64)
        pot_h2 = DummyPotential(spring_k=10.0, target_coords=eq, dtype=torch.float64)
        res_zero = ASEBFGSRelaxer().relax(start, (1, 1), 0, 1, pot_h2, force_tol=1e-6, max_steps=0)
        assert res_zero.converged is True
        assert res_zero.steps == 0
        assert res_zero.fmax > 0.0
        np.testing.assert_allclose(res_zero.coords, start)

        # 3. Unconverged run (max_steps=1, tight force_tol) returns converged=False.
        res_unconv = ASEBFGSRelaxer().relax(
            start, (1, 1), 0, 1, pot_h2, force_tol=1e-12, max_steps=1
        )
        assert res_unconv.converged is False
        assert res_unconv.steps == 1

        # 4. NaN or Inf energy/forces raise NumericalError cleanly.
        pot_nan = DummyPotential(
            energy_and_forces_hook=lambda b: (
                torch.full((b.batch_size,), float("nan"), dtype=torch.float64),
                torch.zeros_like(b.coords),
            ),
            dtype=torch.float64,
        )
        with pytest.raises(NumericalError, match="Non-finite"):
            ASEBFGSRelaxer().relax(start, (1, 1), 0, 1, pot_nan, force_tol=1e-4, max_steps=5)

        pot_inf = DummyPotential(
            energy_and_forces_hook=lambda b: (
                torch.full((b.batch_size,), -1.0, dtype=torch.float64),
                torch.full_like(b.coords, float("inf")),
            ),
            dtype=torch.float64,
        )
        with pytest.raises(NumericalError, match="Non-finite"):
            ASEBFGSRelaxer().relax(start, (1, 1), 0, 1, pot_inf, force_tol=1e-4, max_steps=5)


# ===========================================================================
# 6. Live real-NNP thermochemistry tests (@pytest.mark.slow)
# ===========================================================================


@pytest.mark.slow
class TestLiveNNPThermo:
    def test_aimnet2_analytic_hessian_and_symmetric_ch4_sigma12(self) -> None:
        pot = load_hessian_potential("aimnet2", "cpu")
        assert pot.spec.capabilities.has_analytic_hessian is True

        water = make_3d_mol("O", name="water", seed=42, props={PropertyKey.SYMMETRY_NUMBER: "2"})
        ch4_s1 = make_3d_mol("C", name="ch4_s1", seed=42, props={PropertyKey.SYMMETRY_NUMBER: "1"})
        ch4_s12 = make_3d_mol(
            "C", name="ch4_s12", seed=42, props={PropertyKey.SYMMETRY_NUMBER: "12"}
        )
        cfg = ThermoConfig(temperature_k=298.15, force_tol=1e-3, max_steps=300)

        results = compute_thermo_mols([water, ch4_s1, ch4_s12], pot, cfg)
        for res in results:
            assert res.failed_reason is None
            assert res.terms is not None
            assert res.spectrum is not None
            assert res.spectrum.n_removed == 0
            assert res.mol.GetProp(PropertyKey.THERMO_FAILED) == ""

        # Exact symmetry correction: G(sigma=12) - G(sigma=1) == k_B * T * ln(12).
        assert results[1].mol.GetProp(PropertyKey.SYMMETRY_NUMBER) == "1"
        assert results[2].mol.GetProp(PropertyKey.SYMMETRY_NUMBER) == "12"
        g_s1 = float(results[1].mol.GetProp(PropertyKey.G_HARTREE))
        g_s12 = float(results[2].mol.GetProp(PropertyKey.G_HARTREE))
        expected_dg = GAS_CONSTANT_EV_PER_K * 298.15 * math.log(12.0) * EV_TO_HARTREE
        assert abs((g_s12 - g_s1) - expected_dg) < 1e-10

    def test_ani2xt_fp64_consistent_pes_and_grimme_vs_truhlar(self) -> None:
        pot_ani = load_hessian_potential("ani2xt", "cpu")
        assert pot_ani.dtype == torch.float64
        assert pot_ani.spec.capabilities.has_analytic_hessian is False

        # Verify fp64 autograd Hessian + single consistent fp64 PES on water.
        water = make_3d_mol("O", name="water", seed=42, props={PropertyKey.SYMMETRY_NUMBER: "2"})
        cfg_truhlar = ThermoConfig(
            temperature_k=298.15, force_tol=1e-3, max_steps=300, model="truhlar"
        )
        res_w = compute_mol_thermo(water, pot_ani, cfg_truhlar)
        assert res_w.failed_reason is None
        assert res_w.terms is not None
        assert math.isfinite(float(res_w.mol.GetProp(PropertyKey.E_HARTREE)))
        assert math.isfinite(float(res_w.mol.GetProp(PropertyKey.G_HARTREE)))
        relaxed_xyz = np.asarray(res_w.mol.GetConformer().GetPositions(), dtype=np.float64)
        hess = compute_hessian(relaxed_xyz, (8, 1, 1), 0, 1, pot_ani)
        assert hess.shape == (9, 9) and np.all(np.isfinite(hess))

        # Compare Grimme vs Truhlar on ethanol with AIMNet2 analytic Hessian.
        pot_aimnet = load_hessian_potential("aimnet2", "cpu")
        ethanol = make_3d_mol(
            "CCO", name="ethanol", seed=42, props={PropertyKey.SYMMETRY_NUMBER: "1"}
        )
        cfg_grimme = cfg_truhlar.with_overrides(model="grimme")
        res_truhlar = compute_mol_thermo(ethanol, pot_aimnet, cfg_truhlar)
        res_grimme = compute_mol_thermo(ethanol, pot_aimnet, cfg_grimme)
        assert res_truhlar.failed_reason is None and res_grimme.failed_reason is None
        assert res_truhlar.terms is not None and res_grimme.terms is not None
        # Both share identical unfloored ZPE and H, but distinct qRRHO entropy & Gibbs energy.
        assert res_truhlar.terms.zpe_hartree == pytest.approx(
            res_grimme.terms.zpe_hartree, abs=1e-9
        )
        assert res_truhlar.terms.enthalpy_hartree == pytest.approx(
            res_grimme.terms.enthalpy_hartree, abs=1e-9
        )
        assert res_truhlar.terms.entropy_hartree_per_k != res_grimme.terms.entropy_hartree_per_k
        assert "qRRHO-Truhlar" in res_truhlar.mol.GetProp(PropertyKey.THERMO_CONVENTION)
        assert "qRRHO-Grimme" in res_grimme.mol.GetProp(PropertyKey.THERMO_CONVENTION)
