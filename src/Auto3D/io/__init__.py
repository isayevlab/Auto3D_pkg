"""I/O layer (L1): RDKit-backed SMILES/SDF streaming, ID mapping, and typed results.

Uses PEP 562 lazy attribute loading so importing ``Auto3D.io`` or
``Auto3D.io.results`` never eagerly loads RDKit until SDF/record helpers are used.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

__all__ = [
    # Results
    "ConformerResult",
    "EnergyResult",
    "FailedRecord",
    "OptimizeResult",
    "ProgressEvent",
    "TautomerResult",
    "ThermoRecordProtocol",
    "ThermoResult",
    "ValidationIssue",
    "ValidationResult",
    # Records
    "ClassifiedRecords",
    "MolRecord",
    "SkipReason",
    "SkippedRecord",
    "UNPARSEABLE_RECORD_ID",
    "assign_inchikey_ids",
    "classify_mols",
    "decode_ids",
    "detect_input_format",
    "encode_ids",
    "extract_taut_tag",
    "has_dummy_atoms",
    "record_name",
    "record_skip_reason",
    "species_id",
    "strip_taut_suffix",
    # SDF
    "SdfBoundaryTracker",
    "classify_sdf",
    "count_sdf_output",
    "iter_sdf_raw_blocks",
    "open_sdf",
    "read_source_ids",
    "reconcile_ids",
    "reorder_sdf",
    "split_sdf_blocks",
    "write_sdf_atomic",
    # SMILES
    "SmiRecord",
    "combine_smi",
    "hash_enumerated_smi_ids",
    "hash_taut_smi",
    "iter_smi_records",
    "write_smi_records",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # Results
    "ConformerResult": ("Auto3D.io.results", "ConformerResult"),
    "EnergyResult": ("Auto3D.io.results", "EnergyResult"),
    "FailedRecord": ("Auto3D.io.results", "FailedRecord"),
    "OptimizeResult": ("Auto3D.io.results", "OptimizeResult"),
    "ProgressEvent": ("Auto3D.io.results", "ProgressEvent"),
    "TautomerResult": ("Auto3D.io.results", "TautomerResult"),
    "ThermoRecordProtocol": ("Auto3D.io.results", "ThermoRecordProtocol"),
    "ThermoResult": ("Auto3D.io.results", "ThermoResult"),
    "ValidationIssue": ("Auto3D.io.results", "ValidationIssue"),
    "ValidationResult": ("Auto3D.io.results", "ValidationResult"),
    # Records
    "ClassifiedRecords": ("Auto3D.io.records", "ClassifiedRecords"),
    "MolRecord": ("Auto3D.io.records", "MolRecord"),
    "SkipReason": ("Auto3D.io.records", "SkipReason"),
    "SkippedRecord": ("Auto3D.io.records", "SkippedRecord"),
    "UNPARSEABLE_RECORD_ID": ("Auto3D.io.records", "UNPARSEABLE_RECORD_ID"),
    "assign_inchikey_ids": ("Auto3D.io.records", "assign_inchikey_ids"),
    "classify_mols": ("Auto3D.io.records", "classify_mols"),
    "decode_ids": ("Auto3D.io.records", "decode_ids"),
    "detect_input_format": ("Auto3D.io.records", "detect_input_format"),
    "encode_ids": ("Auto3D.io.records", "encode_ids"),
    "extract_taut_tag": ("Auto3D.io.records", "extract_taut_tag"),
    "has_dummy_atoms": ("Auto3D.io.records", "has_dummy_atoms"),
    "record_name": ("Auto3D.io.records", "record_name"),
    "record_skip_reason": ("Auto3D.io.records", "record_skip_reason"),
    "species_id": ("Auto3D.io.records", "species_id"),
    "strip_taut_suffix": ("Auto3D.io.records", "strip_taut_suffix"),
    # SDF
    "SdfBoundaryTracker": ("Auto3D.io.sdf", "SdfBoundaryTracker"),
    "classify_sdf": ("Auto3D.io.sdf", "classify_sdf"),
    "count_sdf_output": ("Auto3D.io.sdf", "count_sdf_output"),
    "iter_sdf_raw_blocks": ("Auto3D.io.sdf", "iter_sdf_raw_blocks"),
    "open_sdf": ("Auto3D.io.sdf", "open_sdf"),
    "read_source_ids": ("Auto3D.io.sdf", "read_source_ids"),
    "reconcile_ids": ("Auto3D.io.sdf", "reconcile_ids"),
    "reorder_sdf": ("Auto3D.io.sdf", "reorder_sdf"),
    "split_sdf_blocks": ("Auto3D.io.sdf", "split_sdf_blocks"),
    "write_sdf_atomic": ("Auto3D.io.sdf", "write_sdf_atomic"),
    # SMILES
    "SmiRecord": ("Auto3D.io.smi", "SmiRecord"),
    "combine_smi": ("Auto3D.io.smi", "combine_smi"),
    "hash_enumerated_smi_ids": ("Auto3D.io.smi", "hash_enumerated_smi_ids"),
    "hash_taut_smi": ("Auto3D.io.smi", "hash_taut_smi"),
    "iter_smi_records": ("Auto3D.io.smi", "iter_smi_records"),
    "write_smi_records": ("Auto3D.io.smi", "write_smi_records"),
}

if TYPE_CHECKING:
    from Auto3D.io.records import (
        UNPARSEABLE_RECORD_ID as UNPARSEABLE_RECORD_ID,
    )
    from Auto3D.io.records import (
        ClassifiedRecords as ClassifiedRecords,
    )
    from Auto3D.io.records import (
        MolRecord as MolRecord,
    )
    from Auto3D.io.records import (
        SkippedRecord as SkippedRecord,
    )
    from Auto3D.io.records import (
        SkipReason as SkipReason,
    )
    from Auto3D.io.records import (
        assign_inchikey_ids as assign_inchikey_ids,
    )
    from Auto3D.io.records import (
        classify_mols as classify_mols,
    )
    from Auto3D.io.records import (
        decode_ids as decode_ids,
    )
    from Auto3D.io.records import (
        detect_input_format as detect_input_format,
    )
    from Auto3D.io.records import (
        encode_ids as encode_ids,
    )
    from Auto3D.io.records import (
        extract_taut_tag as extract_taut_tag,
    )
    from Auto3D.io.records import (
        has_dummy_atoms as has_dummy_atoms,
    )
    from Auto3D.io.records import (
        record_name as record_name,
    )
    from Auto3D.io.records import (
        record_skip_reason as record_skip_reason,
    )
    from Auto3D.io.records import (
        species_id as species_id,
    )
    from Auto3D.io.records import (
        strip_taut_suffix as strip_taut_suffix,
    )
    from Auto3D.io.results import (
        ConformerResult as ConformerResult,
    )
    from Auto3D.io.results import (
        EnergyResult as EnergyResult,
    )
    from Auto3D.io.results import (
        FailedRecord as FailedRecord,
    )
    from Auto3D.io.results import (
        OptimizeResult as OptimizeResult,
    )
    from Auto3D.io.results import (
        ProgressEvent as ProgressEvent,
    )
    from Auto3D.io.results import (
        TautomerResult as TautomerResult,
    )
    from Auto3D.io.results import (
        ThermoRecordProtocol as ThermoRecordProtocol,
    )
    from Auto3D.io.results import (
        ThermoResult as ThermoResult,
    )
    from Auto3D.io.results import (
        ValidationIssue as ValidationIssue,
    )
    from Auto3D.io.results import (
        ValidationResult as ValidationResult,
    )
    from Auto3D.io.sdf import (
        SdfBoundaryTracker as SdfBoundaryTracker,
    )
    from Auto3D.io.sdf import (
        classify_sdf as classify_sdf,
    )
    from Auto3D.io.sdf import (
        count_sdf_output as count_sdf_output,
    )
    from Auto3D.io.sdf import (
        iter_sdf_raw_blocks as iter_sdf_raw_blocks,
    )
    from Auto3D.io.sdf import (
        open_sdf as open_sdf,
    )
    from Auto3D.io.sdf import (
        read_source_ids as read_source_ids,
    )
    from Auto3D.io.sdf import (
        reconcile_ids as reconcile_ids,
    )
    from Auto3D.io.sdf import (
        reorder_sdf as reorder_sdf,
    )
    from Auto3D.io.sdf import (
        split_sdf_blocks as split_sdf_blocks,
    )
    from Auto3D.io.sdf import (
        write_sdf_atomic as write_sdf_atomic,
    )
    from Auto3D.io.smi import (
        SmiRecord as SmiRecord,
    )
    from Auto3D.io.smi import (
        combine_smi as combine_smi,
    )
    from Auto3D.io.smi import (
        hash_enumerated_smi_ids as hash_enumerated_smi_ids,
    )
    from Auto3D.io.smi import (
        hash_taut_smi as hash_taut_smi,
    )
    from Auto3D.io.smi import (
        iter_smi_records as iter_smi_records,
    )
    from Auto3D.io.smi import (
        write_smi_records as write_smi_records,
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
