"""Public conformer generation API supporting both file paths and in-memory inputs."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from Auto3D.api._io import (
    ConformerInput,
    normalize_conformer_input,
    normalize_device_arg,
    resolve_out_path,
)
from Auto3D.domain.filtering import ConformerFilter
from Auto3D.engines.batch_opt.steppers import StepperFactory
from Auto3D.engines.potentials.protocol import Potential
from Auto3D.foundation.config import Auto3DConfig
from Auto3D.foundation.events import EventSink, ProgressEvent, StageId
from Auto3D.foundation.exceptions import ConfigurationError
from Auto3D.io.results import ConformerResult
from Auto3D.io.sdf import write_sdf_atomic
from Auto3D.orchestration.runner import ConformerPipeline

if TYPE_CHECKING:
    import torch

__all__ = ["generate_conformers"]


def _build_conformer_setup(
    config: Auto3DConfig | None,
    *,
    potential: str | Potential | None,
    top_k: int | None,
    window_kcal_mol: float | None,
    device: str | torch.device | Sequence[str] | None,
    execution: Literal["auto", "inprocess", "multiprocess"] | None,
    conformer_filter: ConformerFilter | None,
    stepper_factory: StepperFactory | None,
) -> tuple[Auto3DConfig, Potential | None]:
    if config is not None and not isinstance(config, Auto3DConfig):
        raise ConfigurationError(
            f"config must be an Auto3DConfig instance or None, got {type(config).__name__}."
        )
    if conformer_filter is not None and not isinstance(conformer_filter, ConformerFilter):
        raise ConfigurationError(
            "conformer_filter must implement ConformerFilter or be None, "
            f"got {type(conformer_filter).__name__}."
        )
    if stepper_factory is not None and not callable(stepper_factory):
        raise ConfigurationError(
            "stepper_factory must be a callable StepperFactory or None, "
            f"got {type(stepper_factory).__name__}."
        )

    base = Auto3DConfig() if config is None else config
    overrides: dict[str, Any] = {}
    loaded_potential: Potential | None = None

    if potential is not None:
        if isinstance(potential, str):
            overrides["potential"] = potential
        elif isinstance(potential, Potential):
            loaded_potential = potential
            if potential.spec.name.strip():
                overrides["potential"] = potential.spec.name
        else:
            raise ConfigurationError(
                "potential must be a potential name/path string, Potential instance, or None, "
                f"got {type(potential).__name__}."
            )

    selection_overrides: dict[str, Any] = {}
    if top_k is not None:
        selection_overrides["top_k"] = top_k
    if window_kcal_mol is not None:
        selection_overrides["window_kcal_mol"] = window_kcal_mol
    if selection_overrides:
        overrides["selection"] = selection_overrides

    compute_overrides: dict[str, Any] = {}
    if device is not None:
        compute_overrides["device"] = normalize_device_arg(device)
    if execution is not None:
        compute_overrides["execution"] = execution
    if compute_overrides:
        overrides["compute"] = compute_overrides

    cfg = base.with_overrides(**overrides) if overrides else base
    return cfg, loaded_potential


def generate_conformers(
    inputs: ConformerInput,
    *,
    config: Auto3DConfig | None = None,
    potential: str | Potential | None = None,
    top_k: int | None = None,
    window_kcal_mol: float | None = None,
    device: str | torch.device | Sequence[str] | None = None,
    execution: Literal["auto", "inprocess", "multiprocess"] | None = None,
    conformer_filter: ConformerFilter | None = None,
    stepper_factory: StepperFactory | None = None,
    output: Path | str | None = None,
    overwrite: bool = False,
    progress: Callable[[ProgressEvent], None] | None = None,
    on_event: EventSink | None = None,
    mirror_stderr: bool = True,
    allow_unsafe_pickle: bool = False,
) -> ConformerResult:
    """Generate low-energy 3D conformers from a :class:`pathlib.Path` file or in-memory inputs.

    :class:`pathlib.Path` inputs run the disk-backed conformer pipeline (supporting
    ``.smi`` and ``.sdf`` files; file-based tautomer generation requires ``.smi``). Bare
    ``str`` values are parsed as single SMILES strings (never file paths); ``Chem.Mol``,
    sequences of ``Chem.Mol`` or SMILES, and ``{id: smiles}`` mappings execute directly in
    memory without disk I/O unless ``output`` is explicitly provided.

    Custom ``.pt`` potential files must be TorchScript archives by default; pass
    ``allow_unsafe_pickle=True`` only for trusted eager pickled PyTorch checkpoints
    (enables ``torch.load(..., weights_only=False)`` and emits a ``UserWarning``).
    """
    cfg, loaded_potential = _build_conformer_setup(
        config,
        potential=potential,
        top_k=top_k,
        window_kcal_mol=window_kcal_mol,
        device=device,
        execution=execution,
        conformer_filter=conformer_filter,
        stepper_factory=stepper_factory,
    )

    if isinstance(inputs, Path):
        return ConformerPipeline(cfg).run_file(
            inputs,
            output_path=Path(output) if output is not None else None,
            overwrite=overwrite,
            execution=cfg.compute.execution,
            potential=loaded_potential,
            conformer_filter=conformer_filter,
            stepper_factory=stepper_factory,
            progress=progress,
            on_event=on_event,
            mirror_stderr=mirror_stderr,
            allow_unsafe_pickle=allow_unsafe_pickle,
        )

    out_path = resolve_out_path(None, output, label="", tag="", overwrite=overwrite)
    _, records, skipped = normalize_conformer_input(
        inputs,
        keep=("no_conformer", "implicit_hydrogens"),
        check_duplicate_ids=True,
        stage=StageId.PREFLIGHT,
    )
    result = ConformerPipeline(cfg).run_in_memory(
        records,
        potential=loaded_potential,
        conformer_filter=conformer_filter,
        stepper_factory=stepper_factory,
        progress=progress,
        on_event=on_event,
        mirror_stderr=mirror_stderr,
        allow_unsafe_pickle=allow_unsafe_pickle,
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
            potential=result.potential,
        )
    return result
