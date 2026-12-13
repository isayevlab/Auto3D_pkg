"""Public conformer generation API supporting both file paths and in-memory inputs."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

from Auto3D.api._io import MolInput, is_file_input, normalize_mol_input, resolve_out_path
from Auto3D.engines.potentials.protocol import Potential
from Auto3D.foundation.config import Auto3DConfig
from Auto3D.foundation.exceptions import ConfigurationError
from Auto3D.io.results import ConformerResult, ProgressEvent
from Auto3D.io.sdf import write_sdf_atomic
from Auto3D.orchestration.runner import ConformerPipeline

__all__ = ["generate_conformers"]


def _build_conformer_config(
    config: Auto3DConfig | None,
    *,
    k: int | None,
    window: float | None,
    engine: str | None,
    device: str | Sequence[str] | None,
    parallel_embedding: bool | None,
    for_file: bool,
) -> Auto3DConfig:
    if config is not None and not isinstance(config, Auto3DConfig):
        raise ConfigurationError(
            f"config must be an Auto3DConfig instance or None, got {type(config).__name__}."
        )
    base = Auto3DConfig() if config is None else config
    overrides: dict[str, Any] = {}

    if engine is not None:
        overrides["engine"] = engine

    selection_overrides: dict[str, Any] = {}
    if k is not None:
        selection_overrides["k"] = k
    if window is not None:
        selection_overrides["window"] = window
    if selection_overrides:
        overrides["selection"] = selection_overrides

    if device is not None:
        if isinstance(device, str):
            device_override: Any = device
        elif isinstance(device, Sequence) and not isinstance(device, (bytes, bytearray)):
            device_override = tuple(device)
        else:
            device_override = device
        overrides["compute"] = {"device": device_override}

    if for_file and parallel_embedding is not None:
        overrides["isomers"] = {"parallel": bool(parallel_embedding)}

    cfg = base.with_overrides(**overrides) if overrides else base
    cfg.selection.require()
    return cfg


def generate_conformers(
    inputs: MolInput,
    *,
    k: int | None = None,
    window: float | None = None,
    engine: str | None = None,
    device: str | Sequence[str] | None = None,
    config: Auto3DConfig | None = None,
    output: Path | str | None = None,
    overwrite: bool = False,
    mode: Literal["auto", "multiprocess", "inprocess"] = "auto",
    potential: Potential | None = None,
    parallel_embedding: bool | None = None,
    progress: Callable[[ProgressEvent], None] | None = None,
) -> ConformerResult:
    """Generate low-energy 3D conformers from a ``.smi``/``.sdf`` file or in-memory inputs.

    Bare ``str`` / ``Path`` values are always treated as file paths and executed through
    :meth:`ConformerPipeline.run_file`. ``Chem.Mol``, sequences of ``Chem.Mol`` or SMILES,
    and ``{id: smiles}`` mappings run directly in memory without disk I/O unless ``output``
    is explicitly provided.
    """
    if mode not in ("auto", "multiprocess", "inprocess"):
        raise ConfigurationError(
            f"Invalid execution mode {mode!r}; expected 'auto', 'inprocess', or 'multiprocess'."
        )

    if is_file_input(inputs):
        cfg = _build_conformer_config(
            config,
            k=k,
            window=window,
            engine=engine,
            device=device,
            parallel_embedding=parallel_embedding,
            for_file=True,
        )
        return ConformerPipeline(cfg).run_file(
            Path(inputs),
            output_path=Path(output) if output is not None else None,
            overwrite=overwrite,
            mode=mode,
            potential=potential,
            progress=progress,
        )

    cfg = _build_conformer_config(
        config,
        k=k,
        window=window,
        engine=engine,
        device=device,
        parallel_embedding=parallel_embedding,
        for_file=False,
    )
    out_path = resolve_out_path(None, output, label="", tag="", overwrite=overwrite)
    _, records, skipped = normalize_mol_input(
        inputs,
        keep=("no_conformer", "implicit_hydrogens"),
    )
    result = ConformerPipeline(cfg).run_in_memory(
        records,
        potential=potential,
        parallel_embedding=bool(parallel_embedding) if parallel_embedding is not None else False,
        progress=progress,
    )
    if out_path is not None:
        write_sdf_atomic(out_path, result.molecules or ())

    all_failures = (*skipped, *result.failures) if skipped else result.failures
    if out_path is not None or skipped:
        return ConformerResult(
            output_path=out_path,
            molecules=result.molecules,
            n_molecules=result.n_molecules,
            n_conformers=result.n_conformers,
            failures=all_failures,
            elapsed_seconds=result.elapsed_seconds,
            job_dir=result.job_dir,
        )
    return result
