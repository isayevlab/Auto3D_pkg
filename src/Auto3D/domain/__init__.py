"""Domain layer (L2): pure in-memory cheminformatics primitives, ranking, validation, and analysis.

Uses PEP 562 lazy attribute loading so importing ``Auto3D.domain`` never eagerly pulls
in heavier RDKit/NumPy submodules until accessed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

__all__ = [
    # Analysis
    "ConformerRecord",
    "MoleculeGroup",
    "SdfDataset",
    "boltzmann_weights_from_energies",
    "compute_group_rmsds",
    "effective_conformer_count",
    "export_dataset_csv",
    "export_dataset_sdf",
    "filter_dataset",
    "load_sdf_dataset",
    # Embedding
    "CONFORMER_RANDOM_SEED",
    "EMBED_BATCH_SIZE",
    "EMBED_TIMEOUT_S",
    "MAX_CONFORMERS_CAP",
    "SpeciesSkipped",
    "available_cpu_count",
    "calculate_conformer_count",
    "embed_molecules",
    "embed_params",
    "embed_with_retry",
    "resolve_embedding_workers",
    # Energy
    "annotate_relative_energies",
    "clear_relative_energies",
    "distinct_temperatures",
    # Filtering
    "ConformerFilter",
    "DropReason",
    "FilterResult",
    "RMSDConformerFilter",
    "filter_conformers",
    "validity_drop_reason",
    # Geometry
    "MIN_ATOM_DISTANCE",
    "UFF_BOND_RADII",
    "check_connectivity",
    "min_pairwise_distance",
    "relieve_clash",
    "reset_connectivity_warnings",
    # Multiplicity
    "drawn_closed_shell_but_open_shell",
    "electron_count",
    "is_open_shell",
    "peek_multiplicity",
    "resolve_multiplicity",
    # Properties
    "ENERGY_BASIS_SPECS",
    "EnergyBasis",
    "EnergyBasisSpec",
    "EnergyUnit",
    "PropertyKey",
    "clear_prop",
    "converged_or_unfiltered",
    "convert_energy",
    "get_energy",
    "get_energy_basis_spec",
    "get_enthalpy",
    "get_entropy",
    "get_fmax",
    "get_gibbs",
    "get_max_imaginary_cm",
    "get_mol_id",
    "get_multiplicity_prop",
    "get_n_imaginary_modes",
    "get_n_inverted_imaginary_modes",
    "get_n_raised_modes",
    "get_opt_failed",
    "get_pressure_pa",
    "get_relative_energy",
    "get_symmetry_number",
    "get_tautomer_rel",
    "get_temperature_k",
    "get_thermo_convention",
    "get_thermo_failed",
    "get_thermo_linearity",
    "get_thermo_model",
    "get_thermo_standard_state",
    "get_thermo_vib_modes",
    "get_zpe",
    "has_convergence_flag",
    "is_converged",
    "is_opt_failed",
    "is_oscillating",
    "is_stereo_changed",
    "is_thermo_failed",
    "is_transition_state",
    "opt_succeeded_or_unfiltered",
    "read_bool_prop",
    "read_energy_hartree",
    "read_float_prop",
    "read_int_prop",
    "read_str_prop",
    "resolve_energy_basis",
    "set_converged",
    "set_energy",
    "set_energy_from_ev",
    "set_enthalpy",
    "set_entropy",
    "set_fmax",
    "set_gibbs",
    "set_is_transition_state",
    "set_max_imaginary_cm",
    "set_mol_id",
    "set_multiplicity_prop",
    "set_n_imaginary_modes",
    "set_n_inverted_imaginary_modes",
    "set_n_raised_modes",
    "set_opt_failed",
    "set_oscillating",
    "set_pressure_pa",
    "set_prop",
    "set_relative_energy",
    "set_stereo_changed",
    "set_symmetry_number",
    "set_tautomer_rel",
    "set_temperature_k",
    "set_thermo_convention",
    "set_thermo_failed",
    "set_thermo_linearity",
    "set_thermo_model",
    "set_thermo_standard_state",
    "set_thermo_vib_modes",
    "set_zpe",
    "thermo_succeeded_or_unfiltered",
    "try_energy_ev",
    "try_energy_hartree",
    # Ranking
    "EnergyWindow",
    "RankingResult",
    "Selector",
    "TopK",
    "rank_conformers",
    "rank_sdf",
    "select_tautomers_mols",
    "selector_from_config",
    # Stereo & tautomer stereo
    "MAX_STEREOISOMERS",
    "StereoDescriptors",
    "apply_optimized_coords",
    "apply_tautomer_stereo_policy",
    "assign_pnictogen_tags",
    "count_unspecified_stereo",
    "deduplicate_enantiomers",
    "enantiomer_key",
    "enumerate_stereoisomers",
    "formula_key",
    "set_conformer_positions",
    "species_key",
    "stereo_descriptors_from_3d",
    "stereo_preserved",
    # Validation
    "ValidationInput",
    "validate_input",
    "validate_sdf_file",
    "validate_smiles_file",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # Analysis
    "ConformerRecord": ("Auto3D.domain.analysis", "ConformerRecord"),
    "MoleculeGroup": ("Auto3D.domain.analysis", "MoleculeGroup"),
    "SdfDataset": ("Auto3D.domain.analysis", "SdfDataset"),
    "boltzmann_weights_from_energies": (
        "Auto3D.domain.analysis",
        "boltzmann_weights_from_energies",
    ),
    "compute_group_rmsds": ("Auto3D.domain.analysis", "compute_group_rmsds"),
    "effective_conformer_count": ("Auto3D.domain.analysis", "effective_conformer_count"),
    "export_dataset_csv": ("Auto3D.domain.analysis", "export_dataset_csv"),
    "export_dataset_sdf": ("Auto3D.domain.analysis", "export_dataset_sdf"),
    "filter_dataset": ("Auto3D.domain.analysis", "filter_dataset"),
    "load_sdf_dataset": ("Auto3D.domain.analysis", "load_sdf_dataset"),
    # Embedding
    "CONFORMER_RANDOM_SEED": ("Auto3D.domain.embedding", "CONFORMER_RANDOM_SEED"),
    "EMBED_BATCH_SIZE": ("Auto3D.domain.embedding", "EMBED_BATCH_SIZE"),
    "EMBED_TIMEOUT_S": ("Auto3D.domain.embedding", "EMBED_TIMEOUT_S"),
    "MAX_CONFORMERS_CAP": ("Auto3D.domain.embedding", "MAX_CONFORMERS_CAP"),
    "SpeciesSkipped": ("Auto3D.domain.embedding", "SpeciesSkipped"),
    "available_cpu_count": ("Auto3D.domain.embedding", "available_cpu_count"),
    "calculate_conformer_count": ("Auto3D.domain.embedding", "calculate_conformer_count"),
    "embed_molecules": ("Auto3D.domain.embedding", "embed_molecules"),
    "embed_params": ("Auto3D.domain.embedding", "embed_params"),
    "embed_with_retry": ("Auto3D.domain.embedding", "embed_with_retry"),
    "resolve_embedding_workers": ("Auto3D.domain.embedding", "resolve_embedding_workers"),
    # Energy
    "annotate_relative_energies": ("Auto3D.domain.energy", "annotate_relative_energies"),
    "clear_relative_energies": ("Auto3D.domain.energy", "clear_relative_energies"),
    "distinct_temperatures": ("Auto3D.domain.energy", "distinct_temperatures"),
    # Filtering
    "ConformerFilter": ("Auto3D.domain.filtering", "ConformerFilter"),
    "DropReason": ("Auto3D.domain.filtering", "DropReason"),
    "FilterResult": ("Auto3D.domain.filtering", "FilterResult"),
    "RMSDConformerFilter": ("Auto3D.domain.filtering", "RMSDConformerFilter"),
    "filter_conformers": ("Auto3D.domain.filtering", "filter_conformers"),
    "validity_drop_reason": ("Auto3D.domain.filtering", "validity_drop_reason"),
    # Geometry
    "MIN_ATOM_DISTANCE": ("Auto3D.domain.geometry", "MIN_ATOM_DISTANCE"),
    "UFF_BOND_RADII": ("Auto3D.domain.geometry", "UFF_BOND_RADII"),
    "check_connectivity": ("Auto3D.domain.geometry", "check_connectivity"),
    "min_pairwise_distance": ("Auto3D.domain.geometry", "min_pairwise_distance"),
    "relieve_clash": ("Auto3D.domain.geometry", "relieve_clash"),
    "reset_connectivity_warnings": ("Auto3D.domain.geometry", "reset_connectivity_warnings"),
    # Multiplicity
    "drawn_closed_shell_but_open_shell": (
        "Auto3D.domain.multiplicity",
        "drawn_closed_shell_but_open_shell",
    ),
    "electron_count": ("Auto3D.domain.multiplicity", "electron_count"),
    "is_open_shell": ("Auto3D.domain.multiplicity", "is_open_shell"),
    "peek_multiplicity": ("Auto3D.domain.multiplicity", "peek_multiplicity"),
    "resolve_multiplicity": ("Auto3D.domain.multiplicity", "resolve_multiplicity"),
    # Properties
    "ENERGY_BASIS_SPECS": ("Auto3D.domain.properties", "ENERGY_BASIS_SPECS"),
    "EnergyBasis": ("Auto3D.domain.properties", "EnergyBasis"),
    "EnergyBasisSpec": ("Auto3D.domain.properties", "EnergyBasisSpec"),
    "EnergyUnit": ("Auto3D.domain.properties", "EnergyUnit"),
    "PropertyKey": ("Auto3D.domain.properties", "PropertyKey"),
    "clear_prop": ("Auto3D.domain.properties", "clear_prop"),
    "converged_or_unfiltered": ("Auto3D.domain.properties", "converged_or_unfiltered"),
    "convert_energy": ("Auto3D.domain.properties", "convert_energy"),
    "get_energy": ("Auto3D.domain.properties", "get_energy"),
    "get_energy_basis_spec": ("Auto3D.domain.properties", "get_energy_basis_spec"),
    "get_enthalpy": ("Auto3D.domain.properties", "get_enthalpy"),
    "get_entropy": ("Auto3D.domain.properties", "get_entropy"),
    "get_fmax": ("Auto3D.domain.properties", "get_fmax"),
    "get_gibbs": ("Auto3D.domain.properties", "get_gibbs"),
    "get_max_imaginary_cm": ("Auto3D.domain.properties", "get_max_imaginary_cm"),
    "get_mol_id": ("Auto3D.domain.properties", "get_mol_id"),
    "get_multiplicity_prop": ("Auto3D.domain.properties", "get_multiplicity_prop"),
    "get_n_imaginary_modes": ("Auto3D.domain.properties", "get_n_imaginary_modes"),
    "get_n_inverted_imaginary_modes": (
        "Auto3D.domain.properties",
        "get_n_inverted_imaginary_modes",
    ),
    "get_n_raised_modes": ("Auto3D.domain.properties", "get_n_raised_modes"),
    "get_opt_failed": ("Auto3D.domain.properties", "get_opt_failed"),
    "get_pressure_pa": ("Auto3D.domain.properties", "get_pressure_pa"),
    "get_relative_energy": ("Auto3D.domain.properties", "get_relative_energy"),
    "get_symmetry_number": ("Auto3D.domain.properties", "get_symmetry_number"),
    "get_tautomer_rel": ("Auto3D.domain.properties", "get_tautomer_rel"),
    "get_temperature_k": ("Auto3D.domain.properties", "get_temperature_k"),
    "get_thermo_convention": ("Auto3D.domain.properties", "get_thermo_convention"),
    "get_thermo_failed": ("Auto3D.domain.properties", "get_thermo_failed"),
    "get_thermo_linearity": ("Auto3D.domain.properties", "get_thermo_linearity"),
    "get_thermo_model": ("Auto3D.domain.properties", "get_thermo_model"),
    "get_thermo_standard_state": ("Auto3D.domain.properties", "get_thermo_standard_state"),
    "get_thermo_vib_modes": ("Auto3D.domain.properties", "get_thermo_vib_modes"),
    "get_zpe": ("Auto3D.domain.properties", "get_zpe"),
    "has_convergence_flag": ("Auto3D.domain.properties", "has_convergence_flag"),
    "is_converged": ("Auto3D.domain.properties", "is_converged"),
    "is_opt_failed": ("Auto3D.domain.properties", "is_opt_failed"),
    "is_oscillating": ("Auto3D.domain.properties", "is_oscillating"),
    "is_stereo_changed": ("Auto3D.domain.properties", "is_stereo_changed"),
    "is_thermo_failed": ("Auto3D.domain.properties", "is_thermo_failed"),
    "is_transition_state": ("Auto3D.domain.properties", "is_transition_state"),
    "opt_succeeded_or_unfiltered": ("Auto3D.domain.properties", "opt_succeeded_or_unfiltered"),
    "read_bool_prop": ("Auto3D.domain.properties", "read_bool_prop"),
    "read_energy_hartree": ("Auto3D.domain.properties", "read_energy_hartree"),
    "read_float_prop": ("Auto3D.domain.properties", "read_float_prop"),
    "read_int_prop": ("Auto3D.domain.properties", "read_int_prop"),
    "read_str_prop": ("Auto3D.domain.properties", "read_str_prop"),
    "resolve_energy_basis": ("Auto3D.domain.properties", "resolve_energy_basis"),
    "set_converged": ("Auto3D.domain.properties", "set_converged"),
    "set_energy": ("Auto3D.domain.properties", "set_energy"),
    "set_energy_from_ev": ("Auto3D.domain.properties", "set_energy_from_ev"),
    "set_enthalpy": ("Auto3D.domain.properties", "set_enthalpy"),
    "set_entropy": ("Auto3D.domain.properties", "set_entropy"),
    "set_fmax": ("Auto3D.domain.properties", "set_fmax"),
    "set_gibbs": ("Auto3D.domain.properties", "set_gibbs"),
    "set_is_transition_state": ("Auto3D.domain.properties", "set_is_transition_state"),
    "set_max_imaginary_cm": ("Auto3D.domain.properties", "set_max_imaginary_cm"),
    "set_mol_id": ("Auto3D.domain.properties", "set_mol_id"),
    "set_multiplicity_prop": ("Auto3D.domain.properties", "set_multiplicity_prop"),
    "set_n_imaginary_modes": ("Auto3D.domain.properties", "set_n_imaginary_modes"),
    "set_n_inverted_imaginary_modes": (
        "Auto3D.domain.properties",
        "set_n_inverted_imaginary_modes",
    ),
    "set_n_raised_modes": ("Auto3D.domain.properties", "set_n_raised_modes"),
    "set_opt_failed": ("Auto3D.domain.properties", "set_opt_failed"),
    "set_oscillating": ("Auto3D.domain.properties", "set_oscillating"),
    "set_pressure_pa": ("Auto3D.domain.properties", "set_pressure_pa"),
    "set_prop": ("Auto3D.domain.properties", "set_prop"),
    "set_relative_energy": ("Auto3D.domain.properties", "set_relative_energy"),
    "set_stereo_changed": ("Auto3D.domain.properties", "set_stereo_changed"),
    "set_symmetry_number": ("Auto3D.domain.properties", "set_symmetry_number"),
    "set_tautomer_rel": ("Auto3D.domain.properties", "set_tautomer_rel"),
    "set_temperature_k": ("Auto3D.domain.properties", "set_temperature_k"),
    "set_thermo_convention": ("Auto3D.domain.properties", "set_thermo_convention"),
    "set_thermo_failed": ("Auto3D.domain.properties", "set_thermo_failed"),
    "set_thermo_linearity": ("Auto3D.domain.properties", "set_thermo_linearity"),
    "set_thermo_model": ("Auto3D.domain.properties", "set_thermo_model"),
    "set_thermo_standard_state": ("Auto3D.domain.properties", "set_thermo_standard_state"),
    "set_thermo_vib_modes": ("Auto3D.domain.properties", "set_thermo_vib_modes"),
    "set_zpe": ("Auto3D.domain.properties", "set_zpe"),
    "thermo_succeeded_or_unfiltered": (
        "Auto3D.domain.properties",
        "thermo_succeeded_or_unfiltered",
    ),
    "try_energy_ev": ("Auto3D.domain.properties", "try_energy_ev"),
    "try_energy_hartree": ("Auto3D.domain.properties", "try_energy_hartree"),
    # Ranking
    "EnergyWindow": ("Auto3D.domain.ranking", "EnergyWindow"),
    "RankingResult": ("Auto3D.domain.ranking", "RankingResult"),
    "Selector": ("Auto3D.domain.ranking", "Selector"),
    "TopK": ("Auto3D.domain.ranking", "TopK"),
    "rank_conformers": ("Auto3D.domain.ranking", "rank_conformers"),
    "rank_sdf": ("Auto3D.domain.ranking", "rank_sdf"),
    "select_tautomers_mols": ("Auto3D.domain.ranking", "select_tautomers_mols"),
    "selector_from_config": ("Auto3D.domain.ranking", "selector_from_config"),
    # Stereo & tautomer stereo
    "MAX_STEREOISOMERS": ("Auto3D.domain.stereo", "MAX_STEREOISOMERS"),
    "StereoDescriptors": ("Auto3D.domain.stereo", "StereoDescriptors"),
    "apply_optimized_coords": ("Auto3D.domain.stereo", "apply_optimized_coords"),
    "apply_tautomer_stereo_policy": (
        "Auto3D.domain.tautomer_stereo",
        "apply_tautomer_stereo_policy",
    ),
    "assign_pnictogen_tags": ("Auto3D.domain.stereo", "assign_pnictogen_tags"),
    "count_unspecified_stereo": ("Auto3D.domain.stereo", "count_unspecified_stereo"),
    "deduplicate_enantiomers": ("Auto3D.domain.stereo", "deduplicate_enantiomers"),
    "enantiomer_key": ("Auto3D.domain.stereo", "enantiomer_key"),
    "enumerate_stereoisomers": ("Auto3D.domain.stereo", "enumerate_stereoisomers"),
    "formula_key": ("Auto3D.domain.stereo", "formula_key"),
    "set_conformer_positions": ("Auto3D.domain.stereo", "set_conformer_positions"),
    "species_key": ("Auto3D.domain.stereo", "species_key"),
    "stereo_descriptors_from_3d": ("Auto3D.domain.stereo", "stereo_descriptors_from_3d"),
    "stereo_preserved": ("Auto3D.domain.stereo", "stereo_preserved"),
    # Validation
    "ValidationInput": ("Auto3D.domain.validation", "ValidationInput"),
    "validate_input": ("Auto3D.domain.validation", "validate_input"),
    "validate_sdf_file": ("Auto3D.domain.validation", "validate_sdf_file"),
    "validate_smiles_file": ("Auto3D.domain.validation", "validate_smiles_file"),
}

if TYPE_CHECKING:
    from Auto3D.domain.analysis import (
        ConformerRecord as ConformerRecord,
    )
    from Auto3D.domain.analysis import (
        MoleculeGroup as MoleculeGroup,
    )
    from Auto3D.domain.analysis import (
        SdfDataset as SdfDataset,
    )
    from Auto3D.domain.analysis import (
        boltzmann_weights_from_energies as boltzmann_weights_from_energies,
    )
    from Auto3D.domain.analysis import (
        compute_group_rmsds as compute_group_rmsds,
    )
    from Auto3D.domain.analysis import (
        effective_conformer_count as effective_conformer_count,
    )
    from Auto3D.domain.analysis import (
        export_dataset_csv as export_dataset_csv,
    )
    from Auto3D.domain.analysis import (
        export_dataset_sdf as export_dataset_sdf,
    )
    from Auto3D.domain.analysis import (
        filter_dataset as filter_dataset,
    )
    from Auto3D.domain.analysis import (
        load_sdf_dataset as load_sdf_dataset,
    )
    from Auto3D.domain.embedding import (
        CONFORMER_RANDOM_SEED as CONFORMER_RANDOM_SEED,
    )
    from Auto3D.domain.embedding import (
        EMBED_BATCH_SIZE as EMBED_BATCH_SIZE,
    )
    from Auto3D.domain.embedding import (
        EMBED_TIMEOUT_S as EMBED_TIMEOUT_S,
    )
    from Auto3D.domain.embedding import (
        MAX_CONFORMERS_CAP as MAX_CONFORMERS_CAP,
    )
    from Auto3D.domain.embedding import (
        SpeciesSkipped as SpeciesSkipped,
    )
    from Auto3D.domain.embedding import (
        available_cpu_count as available_cpu_count,
    )
    from Auto3D.domain.embedding import (
        calculate_conformer_count as calculate_conformer_count,
    )
    from Auto3D.domain.embedding import (
        embed_molecules as embed_molecules,
    )
    from Auto3D.domain.embedding import (
        embed_params as embed_params,
    )
    from Auto3D.domain.embedding import (
        embed_with_retry as embed_with_retry,
    )
    from Auto3D.domain.embedding import (
        resolve_embedding_workers as resolve_embedding_workers,
    )
    from Auto3D.domain.energy import (
        annotate_relative_energies as annotate_relative_energies,
    )
    from Auto3D.domain.energy import (
        clear_relative_energies as clear_relative_energies,
    )
    from Auto3D.domain.energy import (
        distinct_temperatures as distinct_temperatures,
    )
    from Auto3D.domain.filtering import (
        ConformerFilter as ConformerFilter,
    )
    from Auto3D.domain.filtering import (
        DropReason as DropReason,
    )
    from Auto3D.domain.filtering import (
        FilterResult as FilterResult,
    )
    from Auto3D.domain.filtering import (
        RMSDConformerFilter as RMSDConformerFilter,
    )
    from Auto3D.domain.filtering import (
        filter_conformers as filter_conformers,
    )
    from Auto3D.domain.filtering import (
        validity_drop_reason as validity_drop_reason,
    )
    from Auto3D.domain.geometry import (
        MIN_ATOM_DISTANCE as MIN_ATOM_DISTANCE,
    )
    from Auto3D.domain.geometry import (
        UFF_BOND_RADII as UFF_BOND_RADII,
    )
    from Auto3D.domain.geometry import (
        check_connectivity as check_connectivity,
    )
    from Auto3D.domain.geometry import (
        min_pairwise_distance as min_pairwise_distance,
    )
    from Auto3D.domain.geometry import (
        relieve_clash as relieve_clash,
    )
    from Auto3D.domain.geometry import (
        reset_connectivity_warnings as reset_connectivity_warnings,
    )
    from Auto3D.domain.multiplicity import (
        drawn_closed_shell_but_open_shell as drawn_closed_shell_but_open_shell,
    )
    from Auto3D.domain.multiplicity import (
        electron_count as electron_count,
    )
    from Auto3D.domain.multiplicity import (
        is_open_shell as is_open_shell,
    )
    from Auto3D.domain.multiplicity import (
        peek_multiplicity as peek_multiplicity,
    )
    from Auto3D.domain.multiplicity import (
        resolve_multiplicity as resolve_multiplicity,
    )
    from Auto3D.domain.properties import (
        ENERGY_BASIS_SPECS as ENERGY_BASIS_SPECS,
    )
    from Auto3D.domain.properties import (
        EnergyBasis as EnergyBasis,
    )
    from Auto3D.domain.properties import (
        EnergyBasisSpec as EnergyBasisSpec,
    )
    from Auto3D.domain.properties import (
        EnergyUnit as EnergyUnit,
    )
    from Auto3D.domain.properties import (
        PropertyKey as PropertyKey,
    )
    from Auto3D.domain.properties import (
        clear_prop as clear_prop,
    )
    from Auto3D.domain.properties import (
        converged_or_unfiltered as converged_or_unfiltered,
    )
    from Auto3D.domain.properties import (
        convert_energy as convert_energy,
    )
    from Auto3D.domain.properties import (
        get_energy as get_energy,
    )
    from Auto3D.domain.properties import (
        get_energy_basis_spec as get_energy_basis_spec,
    )
    from Auto3D.domain.properties import (
        get_enthalpy as get_enthalpy,
    )
    from Auto3D.domain.properties import (
        get_entropy as get_entropy,
    )
    from Auto3D.domain.properties import (
        get_fmax as get_fmax,
    )
    from Auto3D.domain.properties import (
        get_gibbs as get_gibbs,
    )
    from Auto3D.domain.properties import (
        get_max_imaginary_cm as get_max_imaginary_cm,
    )
    from Auto3D.domain.properties import (
        get_mol_id as get_mol_id,
    )
    from Auto3D.domain.properties import (
        get_multiplicity_prop as get_multiplicity_prop,
    )
    from Auto3D.domain.properties import (
        get_n_imaginary_modes as get_n_imaginary_modes,
    )
    from Auto3D.domain.properties import (
        get_n_inverted_imaginary_modes as get_n_inverted_imaginary_modes,
    )
    from Auto3D.domain.properties import (
        get_n_raised_modes as get_n_raised_modes,
    )
    from Auto3D.domain.properties import (
        get_opt_failed as get_opt_failed,
    )
    from Auto3D.domain.properties import (
        get_pressure_pa as get_pressure_pa,
    )
    from Auto3D.domain.properties import (
        get_relative_energy as get_relative_energy,
    )
    from Auto3D.domain.properties import (
        get_symmetry_number as get_symmetry_number,
    )
    from Auto3D.domain.properties import (
        get_tautomer_rel as get_tautomer_rel,
    )
    from Auto3D.domain.properties import (
        get_temperature_k as get_temperature_k,
    )
    from Auto3D.domain.properties import (
        get_thermo_convention as get_thermo_convention,
    )
    from Auto3D.domain.properties import (
        get_thermo_failed as get_thermo_failed,
    )
    from Auto3D.domain.properties import (
        get_thermo_linearity as get_thermo_linearity,
    )
    from Auto3D.domain.properties import (
        get_thermo_model as get_thermo_model,
    )
    from Auto3D.domain.properties import (
        get_thermo_standard_state as get_thermo_standard_state,
    )
    from Auto3D.domain.properties import (
        get_thermo_vib_modes as get_thermo_vib_modes,
    )
    from Auto3D.domain.properties import (
        get_zpe as get_zpe,
    )
    from Auto3D.domain.properties import (
        has_convergence_flag as has_convergence_flag,
    )
    from Auto3D.domain.properties import (
        is_converged as is_converged,
    )
    from Auto3D.domain.properties import (
        is_opt_failed as is_opt_failed,
    )
    from Auto3D.domain.properties import (
        is_oscillating as is_oscillating,
    )
    from Auto3D.domain.properties import (
        is_stereo_changed as is_stereo_changed,
    )
    from Auto3D.domain.properties import (
        is_thermo_failed as is_thermo_failed,
    )
    from Auto3D.domain.properties import (
        is_transition_state as is_transition_state,
    )
    from Auto3D.domain.properties import (
        opt_succeeded_or_unfiltered as opt_succeeded_or_unfiltered,
    )
    from Auto3D.domain.properties import (
        read_bool_prop as read_bool_prop,
    )
    from Auto3D.domain.properties import (
        read_energy_hartree as read_energy_hartree,
    )
    from Auto3D.domain.properties import (
        read_float_prop as read_float_prop,
    )
    from Auto3D.domain.properties import (
        read_int_prop as read_int_prop,
    )
    from Auto3D.domain.properties import (
        read_str_prop as read_str_prop,
    )
    from Auto3D.domain.properties import (
        resolve_energy_basis as resolve_energy_basis,
    )
    from Auto3D.domain.properties import (
        set_converged as set_converged,
    )
    from Auto3D.domain.properties import (
        set_energy as set_energy,
    )
    from Auto3D.domain.properties import (
        set_energy_from_ev as set_energy_from_ev,
    )
    from Auto3D.domain.properties import (
        set_enthalpy as set_enthalpy,
    )
    from Auto3D.domain.properties import (
        set_entropy as set_entropy,
    )
    from Auto3D.domain.properties import (
        set_fmax as set_fmax,
    )
    from Auto3D.domain.properties import (
        set_gibbs as set_gibbs,
    )
    from Auto3D.domain.properties import (
        set_is_transition_state as set_is_transition_state,
    )
    from Auto3D.domain.properties import (
        set_max_imaginary_cm as set_max_imaginary_cm,
    )
    from Auto3D.domain.properties import (
        set_mol_id as set_mol_id,
    )
    from Auto3D.domain.properties import (
        set_multiplicity_prop as set_multiplicity_prop,
    )
    from Auto3D.domain.properties import (
        set_n_imaginary_modes as set_n_imaginary_modes,
    )
    from Auto3D.domain.properties import (
        set_n_inverted_imaginary_modes as set_n_inverted_imaginary_modes,
    )
    from Auto3D.domain.properties import (
        set_n_raised_modes as set_n_raised_modes,
    )
    from Auto3D.domain.properties import (
        set_opt_failed as set_opt_failed,
    )
    from Auto3D.domain.properties import (
        set_oscillating as set_oscillating,
    )
    from Auto3D.domain.properties import (
        set_pressure_pa as set_pressure_pa,
    )
    from Auto3D.domain.properties import (
        set_prop as set_prop,
    )
    from Auto3D.domain.properties import (
        set_relative_energy as set_relative_energy,
    )
    from Auto3D.domain.properties import (
        set_stereo_changed as set_stereo_changed,
    )
    from Auto3D.domain.properties import (
        set_symmetry_number as set_symmetry_number,
    )
    from Auto3D.domain.properties import (
        set_tautomer_rel as set_tautomer_rel,
    )
    from Auto3D.domain.properties import (
        set_temperature_k as set_temperature_k,
    )
    from Auto3D.domain.properties import (
        set_thermo_convention as set_thermo_convention,
    )
    from Auto3D.domain.properties import (
        set_thermo_failed as set_thermo_failed,
    )
    from Auto3D.domain.properties import (
        set_thermo_linearity as set_thermo_linearity,
    )
    from Auto3D.domain.properties import (
        set_thermo_model as set_thermo_model,
    )
    from Auto3D.domain.properties import (
        set_thermo_standard_state as set_thermo_standard_state,
    )
    from Auto3D.domain.properties import (
        set_thermo_vib_modes as set_thermo_vib_modes,
    )
    from Auto3D.domain.properties import (
        set_zpe as set_zpe,
    )
    from Auto3D.domain.properties import (
        thermo_succeeded_or_unfiltered as thermo_succeeded_or_unfiltered,
    )
    from Auto3D.domain.properties import (
        try_energy_ev as try_energy_ev,
    )
    from Auto3D.domain.properties import (
        try_energy_hartree as try_energy_hartree,
    )
    from Auto3D.domain.ranking import (
        EnergyWindow as EnergyWindow,
    )
    from Auto3D.domain.ranking import (
        RankingResult as RankingResult,
    )
    from Auto3D.domain.ranking import (
        Selector as Selector,
    )
    from Auto3D.domain.ranking import (
        TopK as TopK,
    )
    from Auto3D.domain.ranking import (
        rank_conformers as rank_conformers,
    )
    from Auto3D.domain.ranking import (
        rank_sdf as rank_sdf,
    )
    from Auto3D.domain.ranking import (
        select_tautomers_mols as select_tautomers_mols,
    )
    from Auto3D.domain.ranking import (
        selector_from_config as selector_from_config,
    )
    from Auto3D.domain.stereo import (
        MAX_STEREOISOMERS as MAX_STEREOISOMERS,
    )
    from Auto3D.domain.stereo import (
        StereoDescriptors as StereoDescriptors,
    )
    from Auto3D.domain.stereo import (
        apply_optimized_coords as apply_optimized_coords,
    )
    from Auto3D.domain.stereo import (
        assign_pnictogen_tags as assign_pnictogen_tags,
    )
    from Auto3D.domain.stereo import (
        count_unspecified_stereo as count_unspecified_stereo,
    )
    from Auto3D.domain.stereo import (
        deduplicate_enantiomers as deduplicate_enantiomers,
    )
    from Auto3D.domain.stereo import (
        enantiomer_key as enantiomer_key,
    )
    from Auto3D.domain.stereo import (
        enumerate_stereoisomers as enumerate_stereoisomers,
    )
    from Auto3D.domain.stereo import (
        formula_key as formula_key,
    )
    from Auto3D.domain.stereo import (
        set_conformer_positions as set_conformer_positions,
    )
    from Auto3D.domain.stereo import (
        species_key as species_key,
    )
    from Auto3D.domain.stereo import (
        stereo_descriptors_from_3d as stereo_descriptors_from_3d,
    )
    from Auto3D.domain.stereo import (
        stereo_preserved as stereo_preserved,
    )
    from Auto3D.domain.tautomer_stereo import (
        apply_tautomer_stereo_policy as apply_tautomer_stereo_policy,
    )
    from Auto3D.domain.validation import (
        ValidationInput as ValidationInput,
    )
    from Auto3D.domain.validation import (
        validate_input as validate_input,
    )
    from Auto3D.domain.validation import (
        validate_sdf_file as validate_sdf_file,
    )
    from Auto3D.domain.validation import (
        validate_smiles_file as validate_smiles_file,
    )
else:

    def __getattr__(name: str) -> Any:
        target = _LAZY_EXPORTS.get(name)
        if target is not None:
            import importlib

            module_name, attr = target
            return getattr(importlib.import_module(module_name), attr)
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    import types

    submodules = {
        name
        for name, obj in globals().items()
        if not name.startswith("_") and isinstance(obj, types.ModuleType)
    }
    return sorted(set(__all__) | submodules)
