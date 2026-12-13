"""Public tautomer enumeration and selection API (pure Python, zero pandas)."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from pathlib import Path

from rdkit import Chem

from Auto3D.api._io import MolInput, is_file_input, resolve_out_path
from Auto3D.api.conformers import generate_conformers
from Auto3D.domain.ranking import EnergyWindow, Selector, TopK, select_tautomers_mols
from Auto3D.foundation.config import Auto3DConfig
from Auto3D.foundation.exceptions import (
    ConfigurationError,
    FileFormatError,
    InputValidationError,
)
from Auto3D.foundation.fs import check_output_not_input, check_output_overwrite
from Auto3D.io.records import detect_input_format, record_name, strip_taut_suffix
from Auto3D.io.results import ConformerResult, FailedRecord, ProgressEvent, TautomerResult
from Auto3D.io.sdf import open_sdf, write_sdf_atomic

__all__ = ["generate_tautomers", "select_tautomers"]


def _build_tautomer_selector(k: int | None, window: float | None) -> Selector:
    """Validate and construct a mutually exclusive ``TopK`` or ``EnergyWindow`` selector."""
    if k is not None and window is not None:
        raise ConfigurationError(
            f"Only one of k or window may be specified, got k={k!r}, window={window!r}."
        )
    if k is not None:
        return TopK(k)
    if window is not None:
        return EnergyWindow(window)
    raise ConfigurationError("Either k or window must be specified for tautomer selection.")


def _load_tautomer_inputs(
    inputs: Path | str | Sequence[Chem.Mol] | ConformerResult,
    *,
    output: Path | str | None,
    overwrite: bool,
) -> tuple[Path | None, list[Chem.Mol | None], tuple[FailedRecord, ...]]:
    if isinstance(inputs, ConformerResult):
        out_path = resolve_out_path(
            inputs.output_path,
            output,
            label="",
            tag="top_tautomers",
            overwrite=overwrite,
        )
        if inputs.molecules is not None:
            mols: list[Chem.Mol | None] = [Chem.Mol(m) for m in inputs.molecules]
        else:
            mols = list(inputs.to_mols())
        return out_path, mols, inputs.failures

    if isinstance(inputs, (str, Path)):
        src = Path(inputs)
        if not src.exists():
            raise InputValidationError(f"Input file does not exist: {src}")
        if not src.is_file():
            raise InputValidationError(f"Input path is not a file: {src}")
        if detect_input_format(src) != "sdf":
            raise FileFormatError(f"Expected an '.sdf' input file, got {src.suffix!r} for {src}.")
        out_path = resolve_out_path(
            src,
            output,
            label="",
            tag="top_tautomers",
            overwrite=overwrite,
        )
        with open_sdf(src, remove_hs=False) as supplier:
            mols = list(supplier)
        return out_path, mols, ()

    if isinstance(inputs, Sequence) and not isinstance(inputs, (bytes, bytearray)):
        out_path = resolve_out_path(
            None, output, label="", tag="top_tautomers", overwrite=overwrite
        )
        copied: list[Chem.Mol | None] = []
        for idx, item in enumerate(inputs):
            if item is None:
                copied.append(None)
            elif isinstance(item, Chem.Mol):
                copied.append(Chem.Mol(item))
            else:
                raise InputValidationError(
                    f"Expected RDKit Mol at index {idx}, got {type(item).__name__}."
                )
        return out_path, copied, ()

    raise InputValidationError(
        f"Unsupported tautomer selection input type {type(inputs).__name__}; expected an SDF "
        "path, sequence of RDKit Mol, or ConformerResult."
    )


def select_tautomers(
    inputs: Path | str | Sequence[Chem.Mol] | ConformerResult,
    *,
    k: int | None = None,
    window: float | None = None,
    output: Path | str | None = None,
    overwrite: bool = False,
) -> TautomerResult:
    """Select the lowest-energy distinct tautomers per molecule by ``E_tot`` (Hartree).

    Tautomers are ranked by electronic energy (``E_tot``) without ZPE or thermal
    corrections. Writes atomically when given a file input or explicit ``output`` path.
    """
    started = time.monotonic()
    selector = _build_tautomer_selector(k, window)
    out_path, source_mols, upstream_failures = _load_tautomer_inputs(
        inputs,
        output=output,
        overwrite=overwrite,
    )

    input_base_ids: list[str] = []
    for mol in source_mols:
        if mol is not None:
            base_id = strip_taut_suffix(record_name(mol))
            if base_id:
                input_base_ids.append(base_id)

    selected = select_tautomers_mols(source_mols, selector)
    if out_path is not None:
        write_sdf_atomic(out_path, selected)

    surviving_ids = {record_name(mol) for mol in selected}
    seen_failed = {f.id for f in upstream_failures}
    extra_failures = [
        FailedRecord(id=mol_id, reason="no_valid_tautomers")
        for mol_id in dict.fromkeys(input_base_ids)
        if mol_id not in surviving_ids and mol_id not in seen_failed
    ]

    return TautomerResult(
        output_path=out_path,
        molecules=tuple(selected),
        n_molecules=len(surviving_ids),
        n_tautomers=len(selected),
        failures=(*upstream_failures, *extra_failures),
        elapsed_seconds=time.monotonic() - started,
    )


def generate_tautomers(
    inputs: MolInput,
    *,
    k: int | None = None,
    window: float | None = None,
    conformer_k: int = 1,
    engine: str | None = None,
    device: str | Sequence[str] | None = None,
    config: Auto3DConfig | None = None,
    output: Path | str | None = None,
    overwrite: bool = False,
    progress: Callable[[ProgressEvent], None] | None = None,
) -> TautomerResult:
    """Enumerate tautomers, generate 3D conformers, and select the most stable distinct tautomers."""
    started = time.monotonic()
    _build_tautomer_selector(k, window)

    if config is not None and not isinstance(config, Auto3DConfig):
        raise ConfigurationError(
            f"config must be an Auto3DConfig instance or None, got {type(config).__name__}."
        )
    base_cfg = Auto3DConfig() if config is None else config
    taut_cfg = base_cfg.with_overrides(
        tautomers={"enumerate": True},
        selection={"k": conformer_k},
    )

    if output is not None:
        if is_file_input(inputs):
            check_output_not_input(inputs, output)
        check_output_overwrite(output, overwrite=overwrite)

    conf_result = generate_conformers(
        inputs,
        engine=engine,
        device=device,
        config=taut_cfg,
        output=None,
        overwrite=overwrite,
        progress=progress,
    )
    taut_result = select_tautomers(
        conf_result,
        k=k,
        window=window,
        output=output,
        overwrite=overwrite,
    )
    return TautomerResult(
        output_path=taut_result.output_path,
        molecules=taut_result.molecules,
        n_molecules=taut_result.n_molecules,
        n_tautomers=taut_result.n_tautomers,
        failures=taut_result.failures,
        elapsed_seconds=time.monotonic() - started,
    )
