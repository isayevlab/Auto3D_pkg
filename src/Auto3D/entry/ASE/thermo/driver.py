"""The thermochemistry run itself: per-molecule and over a file.

``calc_thermo`` is the public entry point; ``Auto3D.entry.ASE.thermo`` re-exports it,
which is the path ``docs/source/api.rst`` documents. Everything else here is the
per-record sequence it drives.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import NamedTuple

import ase
import ase.calculators.calculator
import numpy as np
import torch
from ase.optimize import BFGS
from ase.thermochemistry import IdealGasThermo
from rdkit import Chem
from rdkit.Chem import rdmolops
from tqdm import tqdm

from Auto3D.domain.connectivity import check_connectivity
from Auto3D.domain.convergence import THERMO_FAILED_PROP, set_converged
from Auto3D.domain.energy import (
    E_REL_KCAL_PROP,
    G_HARTREE_PROP,
    T_K_PROP,
    clear_relative_energies,
    set_e_hartree_from_ev,
    set_e_tot_from_ev,
    set_relative_energies,
    set_relative_gibbs_energies,
)
from Auto3D.domain.multiplicity import resolve_multiplicity
from Auto3D.domain.stereo_check import STEREO_CHANGED_PROP, apply_optimized_coords
from Auto3D.engines.model_factory import create_model
from Auto3D.engines.models.contract import ModelAdapter, missing_adapter_members
from Auto3D.engines.models.preflight import classify_engine
from Auto3D.entry._run_setup import prepare_single_file_run
from Auto3D.entry.ASE.thermo import properties as _properties

# `mol2aimnet_input` is imported for RE-EXPORT, not called here: callers
# (including the Hessian-path contract tests) reach it as
# `Auto3D.entry.ASE.thermo.driver.mol2aimnet_input`. The fmax pre-check used to
# be its one in-module caller and now goes through the ASE calculator instead,
# which carries the record's charge and multiplicity.
from Auto3D.entry.ASE.thermo.calculator import (
    Calculator,
    model_name2model_calculator,
    mol2aimnet_input,  # noqa: F401
    mol2atoms,
)
from Auto3D.entry.ASE.thermo.properties import (
    _detect_geometry,
    _symmetry_number,
    mass_convention,
)
from Auto3D.entry.ASE.thermo.vibrations import (
    _verbatim_mode_kwargs,
    analyze_vibrations,
    n_vibrational_modes,
    project_vibrations,
    vib_hessian,
)
from Auto3D.foundation.constants import (
    DEFAULT_OPT_STEPS,
    DEFAULT_THERMO_CONVERGENCE_THRESHOLD,
    EV_TO_HARTREE,
    LOW_FREQUENCY_CUTOFF_CM,
    STANDARD_PRESSURE,
    STANDARD_STATE_LABEL,
    STANDARD_TEMPERATURE_K,
)
from Auto3D.foundation.exceptions import ConfigurationError
from Auto3D.foundation.utils.atomic_io import atomic_write_path
from Auto3D.foundation.utils.logging_config import get_logger, should_disable_progress_bars
from Auto3D.foundation.utils.molprops import record_name
from Auto3D.foundation.utils.sdf_io import record_skip_reason

logger = get_logger(__name__)


# THERMO_FAILED_PROP is imported from Auto3D.domain.convergence, its
# single declared owner (used by the three ranking/filtering readers as well
# as every write site in this module) -- it must not be redefined here.
TRANSITION_STATE_FAILURE = "transition_state"

# Thermo-specific phrasing for the reasons calc_thermo marks Thermo_failed
# rather than drops (sdf_io's wording says "Skipping", which is not what
# happens here). Looked up with [reason] on purpose: a new reason that is
# missing here fails loud instead of being logged under the wrong label.
_THERMO_SKIP_MESSAGES = {
    "no_conformer": "%s: no conformer; no thermochemistry computed.",
    "implicit_hydrogens": "%s: implicit hydrogens; no thermochemistry computed.",
    "dummy_atoms": "%s: contains a dummy atom (atomic number 0); no thermochemistry computed.",
}


class _GibbsTerms(NamedTuple):
    """What ``_gibbs_terms`` returns: the three energies in Hartree (``S`` in
    Hartree/K), the zero-point energy in Hartree, and the number of vibrational
    modes ``IdealGasThermo`` actually used -- the count the record reports,
    which can be short by the number of exactly-zero modes in the list Auto3D
    handed it, dropped by ASE's own cleaning. This only happens under plain
    RRHO (``low_freq_cutoff_cm=0.0``): with the default quasi-harmonic floor a
    zero mode is raised to the floor and counted in ``N_raised_modes``
    instead, so ASE never sees it to drop."""

    H: float
    S: float
    G: float
    zpe: float
    n_modes_used: int


def _warn_imaginary_modes(analysis, name, vib_e) -> None:
    """Log the saddle-point diagnostics a vibrational analysis surfaces, if any apply."""
    if analysis.n_inverted > 0:
        logger.warning(
            "%d imaginary vibrational mode(s) for %s, largest %.0f cm-1; "
            "%d below the %.0f cm-1 saddle-point threshold are kept at |nu| "
            "rather than deleted, following the GoodVibes --invert option "
            "and the xtb program's practice (Gaussian and ORCA instead "
            "exclude such modes from the thermochemistry), so the partition "
            "function keeps all %d vibrational modes. Deleting one instead "
            "removes that mode's entire contribution to G -- dominated by "
            "-T*S_vib, which diverges as 1/nu -- and the resulting "
            "mode-count mismatch does not cancel between two species with "
            "different artifact counts.",
            analysis.n_imag,
            name,
            analysis.max_imag_cm,
            analysis.n_inverted,
            analysis.imag_cutoff_cm,
            # The list that was projected, not `n_expected`: the two differ in
            # the quasilinear case, where 3N-6 modes are paired with the linear
            # rotor, and the sentence is about the modes actually kept.
            len(vib_e),
        )
    elif analysis.n_imag > 0:
        logger.warning(
            "%d imaginary vibrational mode(s) for %s, largest %.0f cm-1; "
            "they are at or above the %.0f cm-1 saddle-point threshold, so "
            "they are removed from the thermochemistry rather than inverted.",
            analysis.n_imag,
            name,
            analysis.max_imag_cm,
            analysis.imag_cutoff_cm,
        )
    if analysis.is_transition_state:
        # Well above the numerical-artifact scale: this is a reaction
        # coordinate, and a "free energy" computed here is a saddle point's,
        # not a minimum's -- the rigid-rotor/harmonic partition function
        # assumes a minimum. The numbers are still written (a deliberate TS
        # calculation wants them), but the record is marked as failed below so
        # it cannot pass the documented `Thermo_failed == ""` success filter.
        logger.warning(
            "%s has an imaginary mode of %.0f cm-1, above the %.0f cm-1 "
            "artifact threshold: this geometry is a saddle point, not a "
            "minimum. Its thermochemistry is reported but marked "
            "%s=%r, so it does not pass the success filter.",
            name,
            analysis.max_imag_cm,
            analysis.imag_cutoff_cm,
            THERMO_FAILED_PROP,
            TRANSITION_STATE_FAILURE,
        )


def _stamp_vibration_props(mol: Chem.Mol, analysis, symmetry, atoms: ase.Atoms) -> None:
    """Write the vibrational-analysis SD properties, including the verdict, onto ``mol``."""
    mol.SetProp("N_imaginary_modes", str(analysis.n_imag))
    mol.SetProp("N_inverted_imaginary_modes", str(analysis.n_inverted))
    mol.SetProp("Max_imaginary_mode_cm-1", f"{analysis.max_imag_cm:.1f}")
    mol.SetProp("Is_transition_state", str(analysis.is_transition_state))
    # Name every convention in the file itself: the quasi-harmonic floor, the
    # standard state and the mass convention are modeling choices that do not
    # cancel between species, and sigma is the one input the user can set.
    # Symmetry_number (capital S) is the value USED; symmetry_number is the
    # request, which may have been rejected (see _symmetry_number).
    mol.SetProp("N_raised_modes", str(analysis.n_raised))
    mol.SetProp(
        "Thermo_convention",
        f"{analysis.convention}; {STANDARD_STATE_LABEL}; {mass_convention(mol, atoms)}",
    )
    mol.SetProp("Thermo_linearity", analysis.linearity)
    mol.SetProp("Symmetry_number", str(symmetry))
    mol.SetProp("Thermo_standard_state", STANDARD_STATE_LABEL)
    # A saddle point is not a minimum, so it must not read as a success. Set
    # here, at the one place that knows, rather than left to the caller: the
    # writer preserves a non-empty marker, so this verdict survives however
    # the record is routed.
    mol.SetProp(
        THERMO_FAILED_PROP,
        TRANSITION_STATE_FAILURE if analysis.is_transition_state else "",
    )


def _is_valid_temperature(T) -> bool:
    """True when ``T`` is a finite positive real number (rejecting ``bool``)."""
    return not isinstance(T, bool) and isinstance(T, (int, float)) and math.isfinite(T) and T > 0


def _validate_relaxed_geometry(mol: Chem.Mol, coord) -> str | None:
    """Validate that ``coord`` preserves ``mol``'s stereochemistry and connectivity.

    Runs on a copy of ``mol`` so a failure leaves the caller's input conformer
    untouched (preserving ``TestFailedRecordKeepsInputGeometry``). Returns
    ``None`` when valid, or the ``Thermo_failed`` tag (``"stereo_changed"`` or
    ``"connectivity"``) when the post-relaxation geometry is chemically invalid.
    """
    probe = Chem.Mol(mol)
    if not apply_optimized_coords(probe, coord):
        mol.SetProp(STEREO_CHANGED_PROP, "True")
        return "stereo_changed"
    if not check_connectivity(probe):
        return "connectivity"
    return None


def _gibbs_terms(
    atoms, analysis, e, *, geometry, symmetry, spin, n_expected, name, T
) -> _GibbsTerms:
    """Build ``IdealGasThermo`` from the analyzed spectrum; return a ``_GibbsTerms``
    of ``H``, ``S``, ``G`` (hartree, ``S`` in hartree/K), the zero-point energy
    (hartree) and the number of vibrational modes ``IdealGasThermo`` actually used.

    When ``analysis.n_raised == 0`` (no modes below ``low_freq_cutoff_cm``, or
    ``low_freq_cutoff_cm == 0.0``), ``unfloored_energies`` and
    ``corrected_energies`` are identical, so one ``IdealGasThermo`` is
    constructed.

    When ``analysis.n_raised > 0`` (Truhlar's entropy-only quasi-harmonic
    treatment), ``ZPE_hartree`` and ``H_hartree`` are computed from
    ``analysis.unfloored_energies`` (so soft modes do not inflate ZPE or
    distort low-T enthalpy), ``S_hartree_per_K`` is computed from
    ``analysis.corrected_energies`` (raising real modes below
    ``low_freq_cutoff_cm`` to the floor), and ``G = H - T * S`` is formed
    directly so the fundamental identity holds to machine precision.
    """
    # The list handed to ASE is final: 3N-6 (or 3N-5) modes for a minimum,
    # 3N-7 for a confirmed saddle point whose reaction coordinate Auto3D
    # removed itself. _verbatim_mode_kwargs stops ASE re-selecting on top of
    # it, which is what made G depend on the installed ASE version.
    # ignore_imag_modes stays on as a backstop only: after inversion, removal
    # and the quasi-harmonic floor there is nothing left for it to drop, and
    # the check below says so if that ever stops being true.
    vib_s = analysis.corrected_energies
    if analysis.n_raised == 0:
        thermo = IdealGasThermo(
            vib_energies=vib_s,
            potentialenergy=e,
            atoms=atoms,
            geometry=geometry,
            symmetrynumber=symmetry,
            spin=spin,
            ignore_imag_modes=True,
            **_verbatim_mode_kwargs(len(vib_s), n_expected),
        )
        n_used = len(thermo.vib_energies)
        if n_used != len(vib_s):
            logger.warning(
                "%s: ASE kept %d of the %d vibrational modes it was given. Auto3D "
                "builds that list to be consumed verbatim, so G is missing %d "
                "mode(s) it was meant to include.",
                name,
                n_used,
                len(vib_s),
                len(vib_s) - n_used,
            )
        H = thermo.get_enthalpy(temperature=T, verbose=False) * EV_TO_HARTREE
        # ASE's get_entropy returns entropy in eV/K, so this value is Hartree/K, not
        # Hartree. Standard state is 1 atm (STANDARD_PRESSURE = 101325 Pa).
        S = (
            thermo.get_entropy(temperature=T, pressure=STANDARD_PRESSURE, verbose=False)
            * EV_TO_HARTREE
        )
        G = (
            thermo.get_gibbs_energy(temperature=T, pressure=STANDARD_PRESSURE, verbose=False)
            * EV_TO_HARTREE
        )
        return _GibbsTerms(H, S, G, thermo.get_ZPE_correction() * EV_TO_HARTREE, n_used)

    vib_h = analysis.unfloored_energies
    thermo_h = IdealGasThermo(
        vib_energies=vib_h,
        potentialenergy=e,
        atoms=atoms,
        geometry=geometry,
        symmetrynumber=symmetry,
        spin=spin,
        ignore_imag_modes=True,
        **_verbatim_mode_kwargs(len(vib_h), n_expected),
    )
    thermo_s = IdealGasThermo(
        vib_energies=vib_s,
        potentialenergy=e,
        atoms=atoms,
        geometry=geometry,
        symmetrynumber=symmetry,
        spin=spin,
        ignore_imag_modes=True,
        **_verbatim_mode_kwargs(len(vib_s), n_expected),
    )
    n_used_h = len(thermo_h.vib_energies)
    n_used_s = len(thermo_s.vib_energies)
    if n_used_s != len(vib_s) or n_used_h != len(vib_h):
        logger.warning(
            "%s: ASE kept %d/%d (enthalpy) and %d/%d (entropy) of the vibrational "
            "modes it was given. Auto3D builds those lists to be consumed verbatim.",
            name,
            n_used_h,
            len(vib_h),
            n_used_s,
            len(vib_s),
        )
    zpe_ev = thermo_h.get_ZPE_correction()
    H_ev = thermo_h.get_enthalpy(temperature=T, verbose=False)
    S_ev_per_K = thermo_s.get_entropy(temperature=T, pressure=STANDARD_PRESSURE, verbose=False)
    G_ev = H_ev - T * S_ev_per_K
    return _GibbsTerms(
        H_ev * EV_TO_HARTREE,
        S_ev_per_K * EV_TO_HARTREE,
        G_ev * EV_TO_HARTREE,
        zpe_ev * EV_TO_HARTREE,
        n_used_s,
    )


def do_mol_thermo(
    mol: Chem.Mol,
    atoms: ase.Atoms,
    adapter: ModelAdapter,
    device=torch.device("cpu"),
    T=STANDARD_TEMPERATURE_K,
    *,
    low_freq_cutoff_cm: float = LOW_FREQUENCY_CUTOFF_CM,
    multiplicity: int | None = None,
):
    """For a RDKit mol object, calculate its thermochemistry properties.

    Args:
        atoms: The relaxed geometry. Its masses are what the mass-weighted
            Hessian, the moments of inertia, the translational term AND the
            mass token in ``Thermo_convention`` are built from and read off --
            the token describes whatever ``atoms`` actually carries, not
            ``mol``'s isotope labels. ``calc_thermo`` passes the
            ``mol2atoms(mol)`` object, so its records report the default
            convention; any other ``Atoms`` -- ASE's own per-element defaults,
            say, or one built with standard atomic weights -- is reported as
            what it is.
        adapter: The Hessian model, satisfying
            :class:`Auto3D.engines.models.contract.ModelAdapter`. Passed straight to
            ``vib_hessian``, which asks it for the species convention and for
            either a native or an autograd Hessian. The adapter answers both
            questions, so no separate engine-name argument is needed
            alongside it.
        T: Temperature in kelvin. Must be positive: it is a denominator in
            the classical-rotor floor ``project_vibrations`` applies, where a
            non-positive value is a ``ZeroDivisionError`` or a silently wrong
            (negative) floor rather than a clear refusal.
        low_freq_cutoff_cm: Quasi-harmonic floor in cm^-1 (see
            ``analyze_vibrations``). 0.0 disables it and gives plain RRHO.
            Whichever value is used is recorded in the record's
            ``Thermo_convention`` property.
        multiplicity: Spin multiplicity of this record, for the energy, the
            Hessian and the electronic-entropy term. ``None`` here means
            "resolve it from the molecule" (``_thermo_one_record`` instead
            passes the value it already resolved, so the resolver and any
            warning it emits run once per record), while ``vib_hessian``'s own
            default of ``multiplicity=1`` means a singlet -- the two defaults
            differ because only this function holds the molecule the value can
            be read from.

    Raises:
        ConfigurationError: if ``T`` is not positive.
    """
    if not _is_valid_temperature(T):
        raise ConfigurationError(
            f"temperature must be finite and positive, got T={T!r} K for record "
            f"{mol.GetProp('_Name') if mol.HasProp('_Name') else '?'}"
        )
    # atoms already holds the relaxed (post-BFGS) geometry; everything below --
    # the Hessian, the energy, the geometry classification and the moments of
    # inertia -- is computed from these coordinates directly (vib_hessian takes
    # them via the explicit `positions=` argument, not from mol's conformer),
    # so nothing here depends on mol's conformer being in sync yet.
    coord = atoms.get_positions()
    name = record_name(mol)
    # Validate stereochemistry and connectivity of the relaxed geometry BEFORE
    # paying for the Hessian or publishing G_hartree. Checked on a copy so a
    # rejected geometry leaves `mol`'s input conformer untouched.
    geom_failure = _validate_relaxed_geometry(mol, coord)
    if geom_failure is not None:
        logger.warning(
            "%s: post-relaxation geometry failed %s validation; no thermochemistry computed.",
            name,
            geom_failure,
        )
        mol.SetProp(THERMO_FAILED_PROP, geom_failure)
        if mol.HasProp(G_HARTREE_PROP):
            mol.ClearProp(G_HARTREE_PROP)
        if mol.HasProp(E_REL_KCAL_PROP):
            mol.ClearProp(E_REL_KCAL_PROP)
        return mol

    # Resolved BEFORE the Hessian: a spin-aware model needs the multiplicity to
    # build it, so the frequencies and the electronic-entropy term below are
    # the same spin state rather than two.
    if multiplicity is None:
        multiplicity = resolve_multiplicity(mol)
    # The energy below comes from the attached calculator and the Hessian from
    # `adapter`, so the calculator is told the formal charge and multiplicity
    # here: otherwise a caller-built calculator could hold stale state and this
    # record's frequencies and energy would belong to two different states.
    # `hasattr` because `atoms.calc` is the caller's -- `calc_thermo` passes
    # Auto3D's own Calculator, but a caller may attach any ASE calculator.
    if hasattr(atoms.calc, "set_charge"):
        atoms.calc.set_charge(int(Chem.GetFormalCharge(mol)))
    if hasattr(atoms.calc, "set_mult"):
        atoms.calc.set_mult(multiplicity)

    geometry = _detect_geometry(atoms)
    e = atoms.get_potential_energy()
    symmetry = _symmetry_number(mol)

    spin = (multiplicity - 1) / 2.0

    # Project translation and rotation out of the Hessian instead of taking
    # VibrationsData.get_energies()'s raw 3N spectrum and letting
    # IdealGasThermo guess which entries are vibrations. Monatomic species have
    # zero vibrational degrees of freedom (3N - 3 = 0), so skip vib_hessian
    # entirely rather than requesting a 3x3 Hessian from the adapter.
    if geometry == "monatomic":
        projection = project_vibrations(atoms, None, geometry, name=name, temperature_k=T)
    else:
        vib = vib_hessian(
            mol, atoms.calc, adapter, device, positions=coord, multiplicity=multiplicity
        )
        projection = project_vibrations(
            atoms, vib.get_hessian_2d(), geometry, name=name, temperature_k=T
        )
    # The projection may overrule the geometry (a bent stationary point inside
    # the linearity window), and it reports the answer as TWO geometries
    # because they can differ. `mode_geometry` is what the mode count is
    # 3N - external of, so it is what `analyze_vibrations` checks against;
    # `geometry` is the rotor handed to IdealGasThermo. They split in the
    # quasilinear case: below the classical-rotor floor the phantom near-axis
    # mode is dropped (3N-6 modes) but the linear rotor is kept, because for
    # Theta_A >> T only K = 0 is populated and ASE's classical nonlinear form
    # would put q_A below the quantum ground state. `T` goes in because that
    # floor is h^2/(8 pi^3 k T) -- a fixed 298 K constant would switch rotors at
    # the wrong geometry at any other temperature.
    geometry = projection.geometry
    vib_e = projection.energies
    # Against the ROTOR geometry on purpose: when the two disagree the count is
    # deliberately mismatched, and `_verbatim_mode_kwargs` must then disable
    # ASE's own selection exactly as it does for a 3N-7 saddle point.
    n_expected = n_vibrational_modes(len(atoms), geometry)
    analysis = analyze_vibrations(
        vib_e,
        n_atoms=len(atoms),
        geometry=projection.mode_geometry,
        low_freq_cutoff_cm=low_freq_cutoff_cm,
        linearity=projection.linearity,
    )
    _warn_imaginary_modes(analysis, name, vib_e)
    _stamp_vibration_props(mol, analysis, symmetry, atoms)
    terms = _gibbs_terms(
        atoms,
        analysis,
        e,
        geometry=geometry,
        symmetry=symmetry,
        spin=spin,
        n_expected=n_expected,
        name=name,
        T=T,
    )

    mol.SetProp("Thermo_vib_modes", str(terms.n_modes_used))
    mol.SetProp("ZPE_hartree", str(terms.zpe))
    mol.SetProp("H_hartree", str(terms.H))
    mol.SetProp("S_hartree_per_K", str(terms.S))
    mol.SetProp(T_K_PROP, str(T))
    mol.SetProp(G_HARTREE_PROP, str(terms.G))
    set_e_hartree_from_ev(mol, e)
    # `E_tot` too, through its owner. calc_thermo relaxes to a threshold 50x
    # tighter than the one the conformer pipeline used, so `atoms` is almost
    # never the geometry the input SDF was written for -- and the conformer
    # sync below is about to replace mol's coordinates with the relaxed ones.
    # Leaving the incoming `E_tot` in place produced one record carrying two
    # disagreeing electronic energies for the same coordinates, and it is the
    # stale one that ConformerRanker and select_tautomers read.
    set_e_tot_from_ev(mol, e)
    # And drop the relative energy derived from the value just replaced.
    # `ranking.run` computes `E_rel(kcal/mol)` against the best conformer of a
    # molecule, from the pre-relaxation `E_tot`; leaving it here would recreate
    # the same defect one property over -- a fresh absolute energy beside a
    # stale relative one that no longer derives from it.
    #
    # Cleared *here* rather than recomputed because this function sees one
    # molecule and the quantity is defined across a conformer group. That is a
    # statement about this frame, not a policy for the module: `calc_thermo`
    # recomputes it over the full set once the loop is done.
    if mol.HasProp(E_REL_KCAL_PROP):
        mol.ClearProp(E_REL_KCAL_PROP)

    # Only now, with every thermo property computed and set, overwrite mol's
    # conformer with the relaxed geometry and stamp Stereo_changed=False.
    # Deliberately deferred from the top of this function so an exception
    # inside vib_hessian or IdealGasThermo leaves a failed record with its
    # pristine input geometry.
    apply_optimized_coords(mol, coord)

    return mol


def _load_hessian_model(model_name: str, device) -> ModelAdapter:
    """Return the Hessian model for ``vib_hessian``, as an adapter.

    ONE return type: the analytic-Hessian capability is on the contract
    (``ModelAdapter.analytic_hessian``), so the caller needs no
    type test and no engine name, and a third-party calculator type no longer
    appears in Auto3D's control flow.

    ``ModelFactory`` remains the single owner of name -> adapter dispatch,
    including alias resolution ("AIMNET" -> the registry default), so the name is
    passed through unchanged.

    One thing the branch below still decides, and it is about dtype, not about
    how the model is called: ANI2xt / ANI2x / custom models are differentiated
    by ``torch.autograd.functional.hessian``, on the fp64 geometry
    ``vib_hessian`` builds, so this requests the adapter at ``double=True``.
    AIMNet2 does not: whole-graph fp64 through it is false precision, and its
    Hessian is analytic anyway.

    ``double`` is part of ``ModelFactory``'s cache key, so this never
    returns -- and never upcasts in place -- the fp32 adapter
    ``model_name2model_calculator`` builds for the optimization half of the
    SAME ``calc_thermo`` call: the two calls key to two different cache
    entries and this one's fp64 instance is cached and reused on its own,
    rather than rebuilt (and reloaded from disk) on every call, the way the
    pre-``double`` workaround's ``use_cache=False`` required.
    """
    # Classify through `preflight.classify_engine` (single source of truth for
    # engine-name resolution) rather than raw `Path(model_name).exists()`, so a
    # same-named file in the current working directory (e.g. a file named
    # `AIMNET`) can never misclassify AIMNet2 as a custom path and pass
    # `double=True` to it.
    spec = classify_engine(model_name)
    if spec.kind != "aimnet":
        # compile_model=False: torch.compile guards on dtype, and nothing in
        # this autograd-Hessian path benefits from it anyway. double=True asks
        # the factory for the fp64 form through the contract rather than
        # reaching past it to `adapter.model.double()`.
        return create_model(model_name, device, compile_model=False, double=True)
    # AIMNET or any aimnet registry alias: ModelFactory resolves the "AIMNET"
    # legacy alias to the registry default internally, so model_name is passed
    # through unchanged.
    return create_model(model_name, device, compile_model=False)


def relax_to_stationary_point(atoms, *, fmax: float, steps: int, name: str) -> bool:
    """Relax ``atoms`` and report whether it reached a stationary point.

    ``BFGS.run`` returns True when it converged. Without checking it, a
    structure that exhausted its step budget would receive a Hessian and
    a Gibbs energy indistinguishable from a converged one -- but the harmonic
    approximation is only defined at a stationary point, so those numbers
    would not be thermochemistry.

    Args:
        atoms: ASE atoms with a calculator attached. Relaxed in place.
        fmax: Force convergence criterion, in eV/Angstrom.
        steps: Maximum optimizer steps.
        name: Molecule identifier, for the log message.

    Returns:
        True if the optimizer converged within ``steps``.
    """
    optimizer = BFGS(atoms, logfile=None)
    converged = bool(optimizer.run(fmax=fmax, steps=steps))
    if not converged:
        logger.warning(
            "%s did not reach fmax=%.1e within %d steps; the harmonic "
            "approximation is only valid at a stationary point, so its "
            "thermochemistry is not reported.",
            name,
            fmax,
            steps,
        )
    return converged


def _write_thermo_output(
    outpath: str | Path,
    out_mols: list[Chem.Mol],
    mols_failed: list[Chem.Mol],
    *,
    ordered_mols: list[Chem.Mol] | None = None,
) -> None:
    """Write successes and failures to one SDF atomically, both carrying ``Thermo_failed``.

    Staged through :func:`Auto3D.foundation.utils.atomic_io.atomic_write_path`
    so a failure mid-write cannot leave a truncated or partially written SDF on
    disk. When ``ordered_mols`` is supplied (as ``calc_thermo`` does), records
    are written in their original input order rather than grouping failures at
    the end; direct callers passing only ``out_mols`` and ``mols_failed`` keep
    the historical concatenation order.

    A marker already present is never overwritten: ``do_mol_thermo`` sets
    ``""`` for a minimum and ``"transition_state"`` for a saddle point, while
    failure paths set ``"not_converged"``, ``"stereo_changed"``,
    ``"connectivity"``, or an exception class name.
    """
    records = ordered_mols if ordered_mols is not None else [*out_mols, *mols_failed]
    with (
        atomic_write_path(outpath, suffix=".sdf") as tmp_path,
        Chem.SDWriter(tmp_path) as w,
    ):
        for mol in records:
            if not mol.HasProp(THERMO_FAILED_PROP):
                mol.SetProp(THERMO_FAILED_PROP, "")
            w.write(mol)


def _thermo_one_record(
    mol: Chem.Mol,
    *,
    hessian_adapter: ModelAdapter,
    calculator,
    device,
    mol_info_func,
    opt_tol,
    opt_steps,
    low_freq_cutoff_cm: float,
) -> Chem.Mol:
    """Relax, Hessian and thermo one record; return the same, mutated ``mol``.

    Every return path sets ``THERMO_FAILED_PROP`` first (the stationary-point
    gate, the T guard, post-relaxation stereo/connectivity validation, and both
    exception handlers set it; ``do_mol_thermo`` sets it to ``""`` for a
    minimum or ``"transition_state"`` for a confirmed saddle point), so
    ``calc_thermo``'s loop routes the returned ``mol`` to ``out_mols`` or
    ``mols_failed`` by reading that single property.
    """
    idx = record_name(mol)
    try:
        # Routed through mol2atoms (rather than a bare Atoms(species, coord))
        # so isotope masses are applied consistently with vib_hessian's Atoms
        # object -- otherwise the optimization and the Hessian/thermo stages
        # would silently disagree on atomic mass for isotopically labeled input.
        charge = rdmolops.GetFormalCharge(mol)
        # Resolved once here and threaded into do_mol_thermo, so a record whose
        # 'multiplicity' property is defective is reported once rather than twice.
        multiplicity = resolve_multiplicity(mol)
        atoms = mol2atoms(mol)

        calculator.set_charge(charge)
        calculator.set_mult(multiplicity)
        # atoms.set_calculator() is deprecated since ase 3.22.1; use `.calc`.
        atoms.calc = calculator

        if mol_info_func is None:
            idx = mol.GetProp("_Name").strip() if mol.HasProp("_Name") else idx
            T = STANDARD_TEMPERATURE_K
        else:
            idx, T = mol_info_func(mol)

        if not _is_valid_temperature(T):
            # Checked here, before the forward pass and the (up to opt_steps)
            # relaxation below are spent on a record that do_mol_thermo would
            # refuse anyway: mol_info_func is caller-supplied, so an invalid
            # T is the caller's bug, not something this run should pay a full
            # relaxation to discover.
            logger.warning(
                "%s: mol_info_func returned an invalid temperature T=%r K; "
                "no thermochemistry computed (a bad mol_info_func is the "
                "caller's bug).",
                idx,
                T,
            )
            mol.SetProp(THERMO_FAILED_PROP, "ConfigurationError")
            return mol

        # The pre-check goes through the ATTACHED CALCULATOR rather than the
        # bare adapter: the calculator carries this record's charge and spin
        # multiplicity (both set above), so the gate is evaluated at the same
        # spin state as the relaxation and the Hessian. ASE caches energy and
        # forces together, so BFGS below starts from exactly these forces
        # instead of recomputing them.
        fmax = float(np.linalg.norm(atoms.get_forces(), axis=1).max())

        # Gate on the documented threshold, not a hardcoded 0.01.
        converged = fmax <= opt_tol
        if not converged:
            logger.info(
                "Relaxing %s to fmax=%.1e before the Hessian (input fmax=%.2e).",
                idx,
                opt_tol,
                fmax,
            )
            converged = relax_to_stationary_point(
                atoms,
                fmax=opt_tol,
                steps=opt_steps,
                name=idx,
            )

        if not converged:
            # Synchronize Converged alongside Thermo_failed so downstream
            # readers never see Converged=True paired with not_converged.
            set_converged(mol, False)
            mol.SetProp(THERMO_FAILED_PROP, "not_converged")
            return mol

        set_converged(mol, True)
        mol = do_mol_thermo(
            mol,
            atoms,
            hessian_adapter,
            device,
            T,
            low_freq_cutoff_cm=low_freq_cutoff_cm,
            multiplicity=multiplicity,
        )
        return mol
    except (
        RuntimeError,
        torch.cuda.OutOfMemoryError,
        ValueError,
        np.linalg.LinAlgError,
        ZeroDivisionError,
        ConfigurationError,
    ) as e:
        logger.warning(f"Thermo calculation failed for {idx}: {type(e).__name__}: {e}")
        logger.warning(f"Failed: {idx}")
        mol.SetProp(THERMO_FAILED_PROP, type(e).__name__)
        return mol
    except Exception as e:
        # Catch-all for truly unexpected errors - prevents batch failure
        # Log at ERROR level for debugging while allowing pipeline to continue
        logger.error(f"Unexpected error for {idx}: {type(e).__name__}: {e}")
        logger.warning(f"Failed (unexpected): {idx}")
        mol.SetProp(THERMO_FAILED_PROP, type(e).__name__)
        return mol


def _finalize_thermo_records(out_mols, mols_failed, relative_gibbs) -> None:
    """Log the run's counts and stamp relative energies over the finished sets."""
    logger.info(f"Number of failed thermo calculations: {len(mols_failed)}")
    logger.info(f"Number of successful thermo calculations: {len(out_mols)}")

    # `do_mol_thermo` cleared each record's inherited `E_rel(kcal/mol)` because
    # the relaxation replaced the `E_tot` it was computed from. It could not
    # recompute one: it sees a single molecule and the quantity is defined
    # against a conformer group. Here the whole set is in hand, so restore the
    # documented property against the relaxed energies.
    #
    # Successes only. A saddle point's thermochemistry is not a minimum's, and a
    # record that failed the stationary-point gate never reached `do_mol_thermo`
    # -- so it still carries the *input* `E_tot`, from whatever engine wrote the
    # file. Letting either into the group would either pollute the comparison or,
    # as the reference, shift every other conformer in it. Excluding them is also
    # what makes the mixed-level-of-theory caveat in CHANGELOG a property of the
    # file rather than something the reader has to remember.
    set_relative_energies(out_mols)
    # The Gibbs one only on request. Computing it here is free -- every record
    # already has `G_hartree` -- but it is the entry point to a workflow that is
    # not: obtaining a dG at all costs a Hessian per conformer, and a default
    # that quietly depends on one turns the cheap path expensive. So the
    # electronic quantity is what a run produces unless the caller asks.
    #
    # It picks its own reference: the lowest-G conformer need not be the
    # lowest-E one once ZPE and S_vib enter.
    if relative_gibbs:
        set_relative_gibbs_energies(out_mols)
    # And the failures keep no relative energy at all: theirs derives from an
    # `E_tot` this run did not recompute, and leaving it would mean the property
    # survives on exactly the records a user must discard.
    clear_relative_energies(mols_failed)


def calc_thermo(
    path: str,
    model_name: str,
    mol_info_func=None,
    gpu_idx=0,
    opt_tol=DEFAULT_THERMO_CONVERGENCE_THRESHOLD,
    opt_steps=DEFAULT_OPT_STEPS,
    use_gpu: bool = True,
    allow_tf32: bool = False,
    out_path: str | None = None,
    overwrite: bool = True,
    low_freq_cutoff_cm: float = LOW_FREQUENCY_CUTOFF_CM,
    relative_gibbs: bool = False,
):
    """ASE interface for calculating thermo properties using ANI2x, ANI2xt or AIMNET.

    Args:
        path: Input sdf file.
        model_name: ANI2x, ANI2xt, AIMNET, any aimnet registry name
            (aimnet2, aimnet2-2025, aimnet2-nse, aimnet2-pd, ...), or a path
            to a userNNP model file.
        mol_info_func: A function that returns the name and temperature (idx, T)
            from a rdkit mol object. If not provided, the thermodynamic properties
            will be calculated at 298.15 K. ``T`` must be positive; a
            ``mol_info_func`` that returns a non-positive temperature is a bug
            in the caller, and the affected record is marked
            ``Thermo_failed="ConfigurationError"`` (checked before the
            relaxation is spent, not raised) rather than stopping the run.
        gpu_idx: GPU cuda index. Defaults to 0.
        opt_tol: Convergence threshold for geometry optimization. Defaults to 0.0002.
        opt_steps: Maximum geometry optimization steps. Defaults to 2000.
        use_gpu: Use the GPU when available. Defaults to True.
        allow_tf32: Enable TF32 matmul precision on Ampere+ GPUs. Defaults to False.
        out_path: Output SDF path. Defaults to ``<input_stem>_<model>_G.sdf`` next
            to the input file.
        overwrite: Allow writing over an existing output file. Defaults to
            True, which is the historical behavior every Python-API caller
            was written against. ``auto3d thermo`` passes False unless
            ``--force`` is given, so the CLI refuses to clobber.
        low_freq_cutoff_cm: Quasi-harmonic floor in cm^-1. Every real
            vibrational mode below it is evaluated at it instead (Truhlar
            raising), which removes G's sensitivity to soft modes an NNP
            Hessian cannot resolve. Defaults to 100 cm^-1; pass 0.0 for plain
            RRHO. Whichever value is used is recorded in each record's
            ``Thermo_convention`` property.
        relative_gibbs: Also write ``G_rel(kcal/mol)`` -- the Gibbs energy
            relative to the lowest-*G* conformer of the same molecule, which is
            what a Boltzmann population should be built from. Off by default:
            the number itself is free here, but it is the entry point to a
            workflow that is not, since obtaining a dG at all costs a Hessian
            per conformer. Conformer *selection* stays on the electronic energy
            regardless -- see ``Auto3D.domain.ranking``. Withheld for any molecule
            whose conformers span more than one temperature, because *G(T)*
            carries a ``-T*S`` term.

    Notes:
        Every record that reaches the thermochemistry carries its conventions:
        ``Thermo_convention`` (vibrational treatment; standard state; mass
        convention, e.g. ``"RRHO+quasiharmonic(100cm-1); 1 atm;
        most-abundant-isotope masses"``), ``Thermo_standard_state``
        (``"1 atm"``, the ideal-gas 1 atm standard state of Gaussian and ORCA;
        it applies to S and G, H being pressure independent),
        ``Symmetry_number`` (the sigma used: the per-mol ``symmetry_number``
        property when valid, else 1) and ``Thermo_linearity`` (``monatomic`` /
        ``linear`` / ``nonlinear`` / ``bent_reclassified_nonlinear`` /
        ``bent_quasilinear_linear_rotor``). Records marked ``Thermo_failed``
        for a reason other than ``transition_state`` never reach this step,
        which is what writes the four; a record that fails inside it, and a
        record re-read from an earlier Auto3D output, carry them without a
        matching ``G_hartree``, so filter on ``Thermo_failed == ""`` rather
        than on their presence.

        A record that reaches ``G_hartree`` also carries ``ZPE_hartree``, the
        zero-point energy that entered *H* and *G*, and ``Thermo_vib_modes``,
        the number of modes that entered them, written alongside them; a
        record that fails inside ``IdealGasThermo`` carries none of the
        three. The mass convention named in ``Thermo_convention`` is one of
        four tokens (``most-abundant-isotope masses``, ``isotope-labeled
        masses``, ``standard atomic weights`` or ``caller-supplied masses``),
        read from the masses the thermochemistry actually used rather than
        inferred from ``mol``'s isotope labels alone. Through this function
        the ``Atoms`` always comes from ``mol2atoms``, so the token is one of
        the first two; ``do_mol_thermo`` accepts a caller-built ``Atoms`` and
        reports its masses as what they are (standard weights from RDKit's or
        ASE's table, or caller-supplied).

        ``RRHO+quasiharmonic(100cm-1)`` is Truhlar's entropy-only raising
        (Ribeiro, Marenich, Cramer and Truhlar, *J. Phys. Chem. B* 2011, 115,
        14556): every real mode below the floor is raised to the floor for the
        vibrational entropy ``S_vib``, while ``ZPE_hartree`` and ``H_hartree``
        keep the unfloored frequencies (and ``G = H - T*S`` holds to machine
        precision). It is NOT Grimme's interpolating quasi-RRHO, which ORCA
        applies by default with the same 100 cm-1 reference frequency. ``RRHO``
        is unscaled harmonic frequencies with no floor.

        sigma=1 biases G low by RT ln sigma (0.41 kcal/mol for water, 1.47 for
        benzene at 298 K). The bias cancels between conformers that share a
        rotational symmetry number (nearly all conformers of a flexible
        molecule are C1, sigma 1), but not between conformers of different
        symmetry (cyclohexane chair, sigma 6, against twist-boat, sigma 4:
        0.24 kcal/mol), between diastereomers, tautomers or reaction partners,
        nor against Gaussian or ORCA, which infer sigma from the point group.
        Enantiomers always share sigma. Set ``symmetry_number`` per record when
        comparing those.

        The vibrational spectrum comes from an Eckart/Sayvetz-projected
        Hessian (``project_vibrations``), so exactly 3N-6 / 3N-5 modes reach
        ``IdealGasThermo`` and ASE's own mode selection is disabled: passing
        the full 3N list and letting ASE choose would make the same input
        give different Gibbs energies on different ASE versions, since that
        selection rule changed in ASE 3.28.0.

    Raises:
        InputValidationError: if no record of ``path`` could be parsed at all. A
            record that parses but is defective (conformerless, implicit
            hydrogens, dummy atoms) is kept and written marked
            ``Thermo_failed`` instead; see the warnings logged for each record.
    """
    # Every guard, the output name and the record read, in one call shared with
    # calc_spe and opt_geometry -- see Auto3D.entry._run_setup for the step
    # list, the order, and why each step sits where it does. All of it happens
    # before _load_hessian_model/model_name2model_calculator construct anything.
    #
    # `skip_messages` is this function's one divergence from the other two: the
    # shared wording says "Skipping ...", which is not what happens here. A
    # defect in the INPUT is not a computation that failed, and a caller
    # filtering on `Thermo_failed` needs to see the record marked rather than
    # silently missing -- so the three reasons below are reported as "no
    # thermochemistry computed" and the records are kept. The table is partial
    # on purpose: an unparseable record has no `Mol` to mark, so it is dropped
    # and reported in sdf_io's own words, like everywhere else.
    setup = prepare_single_file_run(
        path,
        model_name,
        gpu_idx=gpu_idx,
        use_gpu=use_gpu,
        allow_tf32=allow_tf32,
        out_path=out_path,
        overwrite=overwrite,
        tag="G",
        skip_messages=_THERMO_SKIP_MESSAGES,
    )
    # `require_any`, not `require_records` (the other two entry points' check):
    # a file of nothing but defective records still has output to produce here,
    # since each of those records is written carrying its reason. Only a file
    # that yielded no `Mol` at all leaves this function with nothing to write.
    setup.require_any(path)
    outpath = Path(setup.out_path)
    device = setup.device
    # `survivors` (file order preserved) is what the per-record loop below
    # iterates; the defective records skip it and go straight to the output,
    # each marked with the reason the prologue classified it under.
    survivors = setup.records
    out_mols: list[Chem.Mol] = []
    mols_failed: list[Chem.Mol] = []
    skipped_mols: list[Chem.Mol] = []
    for mol, reason in setup.skipped:
        mol.SetProp(THERMO_FAILED_PROP, reason)
        mols_failed.append(mol)
        skipped_mols.append(mol)

    # Surface the symmetry-number caveat once per run (not per molecule) so it is
    # visible without spamming the log.
    logger.info(
        "Thermochemistry uses symmetry number sigma=1 unless a 'symmetry_number' "
        "molecule property is set; set it for symmetric species to avoid "
        "over-counting rotational entropy."
    )
    # Reset _symmetry_number's own per-run de-dup flag for its defaulting
    # WARNING, using the same "once per run, not per molecule" mechanism as
    # the INFO log just above (module state reset once per run, before the
    # per-record loop that reads it).
    #
    # Assigned through the module object, NOT with `global`. The flag lives in
    # `properties` now, and `global _symmetry_default_warned` here would bind a
    # name in *this* module that `_symmetry_number` never reads -- so the reset
    # would silently stop working and the warning would fire once per process
    # instead of once per run. That failure is invisible: the run still succeeds
    # and the only symptom is a missing warning on the second call.
    _properties._symmetry_default_warned = False

    ordered_survivors: list[Chem.Mol] = []
    if survivors:
        # For ANI2x/ANI2xt/custom models, reuse the already-loaded fp64
        # `hessian_adapter` for ASE `Calculator` as well: one consistent fp64
        # PES across relaxation, energy, and autograd Hessian, eliminating
        # ANI2x fp32 quantization noise and halving model memory footprint.
        # For AIMNet2 (or a non-adapter test stub), build the calculator via
        # `model_name2model_calculator`.
        hessian_adapter = _load_hessian_model(model_name, device)
        if classify_engine(model_name).kind != "aimnet" and not missing_adapter_members(
            hessian_adapter
        ):
            calculator = Calculator(hessian_adapter, device=device)
        else:
            _opt_adapter, calculator = model_name2model_calculator(model_name, device)

        for mol in tqdm(survivors, disable=should_disable_progress_bars()):
            mol = _thermo_one_record(
                mol,
                hessian_adapter=hessian_adapter,
                calculator=calculator,
                device=device,
                mol_info_func=mol_info_func,
                opt_tol=opt_tol,
                opt_steps=opt_steps,
                low_freq_cutoff_cm=low_freq_cutoff_cm,
            )
            ordered_survivors.append(mol)
            if mol.GetProp(THERMO_FAILED_PROP):
                mols_failed.append(mol)
            else:
                out_mols.append(mol)

    if skipped_mols and ordered_survivors:
        # Interleave processed records and input-skipped records in their
        # original input file order rather than dumping all failures at the end.
        surv_iter = iter(ordered_survivors)
        skip_iter = iter(skipped_mols)
        ordered_mols: list[Chem.Mol] = []
        with Chem.SDMolSupplier(path, removeHs=False) as supp:
            for raw_mol in supp:
                skip_reason = record_skip_reason(raw_mol)
                if skip_reason == "unparseable":
                    continue
                if skip_reason is None:
                    ordered_mols.append(next(surv_iter))
                else:
                    ordered_mols.append(next(skip_iter))
        ordered_mols.extend(surv_iter)
        ordered_mols.extend(skip_iter)
    elif ordered_survivors:
        ordered_mols = ordered_survivors
    else:
        ordered_mols = skipped_mols

    _finalize_thermo_records(out_mols, mols_failed, relative_gibbs)

    _write_thermo_output(outpath, out_mols, mols_failed, ordered_mols=ordered_mols)
    return str(outpath)
