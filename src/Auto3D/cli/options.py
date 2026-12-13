"""Reusable Typer option annotations and helpers matching ``Auto3DConfig`` 1:1."""

from __future__ import annotations

import contextlib
import os
from collections.abc import Iterator
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer


class Preset(StrEnum):
    """Named configuration presets for ``auto3d config init``."""

    quick = "quick"
    balanced = "balanced"
    thorough = "thorough"


def engine_autocomplete(incomplete: str) -> list[str]:
    """Lazily list registered potential names matching ``incomplete`` for shell completion."""
    try:
        from Auto3D.api.models import list_models

        names = [spec.name for spec in list_models()]
    except Exception:
        return []
    prefix = incomplete.casefold()
    return [name for name in names if name.casefold().startswith(prefix)]


def parse_device_option(value: str) -> str | tuple[str, ...]:
    """Parse a CLI ``--device`` string (supporting comma-separated ``cuda:N`` lists)."""
    if "," in value:
        return tuple(part.strip() for part in value.split(",") if part.strip())
    return value


@contextlib.contextmanager
def offline_mode(enabled: bool) -> Iterator[None]:
    """Temporarily set ``AUTO3D_OFFLINE=1`` while ``--offline`` is active."""
    if not enabled:
        yield
        return
    previous = os.environ.get("AUTO3D_OFFLINE")
    os.environ["AUTO3D_OFFLINE"] = "1"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("AUTO3D_OFFLINE", None)
        else:
            os.environ["AUTO3D_OFFLINE"] = previous


InputFile = Annotated[
    Path,
    typer.Argument(
        exists=True,
        dir_okay=False,
        readable=True,
        help="Input file (.smi or .sdf).",
    ),
]
OutputOption = Annotated[
    Path | None,
    typer.Option("-o", "--output", help="Output SDF path (default: derived from input)."),
]
EngineOption = Annotated[
    str,
    typer.Option(
        "--engine",
        autocompletion=engine_autocomplete,
        help="Potential name (see 'auto3d models list') or custom model file path.",
    ),
]
OptEngineOption = Annotated[
    str | None,
    typer.Option(
        "--engine",
        autocompletion=engine_autocomplete,
        help="Potential name (see 'auto3d models list') or custom model file path.",
    ),
]
DeviceOption = Annotated[
    str,
    typer.Option("--device", help="Compute device: auto, cpu, cuda, or cuda:N."),
]
OptDeviceOption = Annotated[
    str | None,
    typer.Option(
        "--device",
        help="Compute device: auto, cpu, cuda, cuda:N, or comma-separated cuda:N list.",
    ),
]
ForceTolOption = Annotated[
    float | None,
    typer.Option("--force-tol", help="Max-force convergence threshold (eV/A)."),
]
MaxStepsOption = Annotated[
    int | None,
    typer.Option("--max-steps", help="Maximum optimization steps per structure."),
]
PatienceOption = Annotated[
    int | None,
    typer.Option("--patience", help="Drop a conformer after this many non-improving steps."),
]
BatchAtomsOption = Annotated[
    int | None,
    typer.Option("--batch-atoms", help="Maximum atoms per optimization/evaluation batch."),
]
BatchAtomsPerGbOption = Annotated[
    int | None,
    typer.Option("--batch-atoms-per-gb", help="Atoms per optimization batch per GB of memory."),
]
AllowTf32Option = Annotated[
    bool,
    typer.Option("--allow-tf32/--no-allow-tf32", help="Allow TF32 matmul on Ampere+ GPUs."),
]
OptAllowTf32Option = Annotated[
    bool | None,
    typer.Option("--allow-tf32/--no-allow-tf32", help="Allow TF32 matmul on Ampere+ GPUs."),
]
KeepIntermediatesOption = Annotated[
    bool | None,
    typer.Option(
        "--keep-intermediates/--no-keep-intermediates",
        help="Archive intermediate files inside the job directory.",
    ),
]
ForceOption = Annotated[
    bool,
    typer.Option("-f", "--force", help="Overwrite an existing output file."),
]
JsonOption = Annotated[
    bool,
    typer.Option("--json", help="Emit structured JSON output to stdout."),
]
VerboseOption = Annotated[
    bool,
    typer.Option("-v", "--verbose", help="Enable verbose logging and show tracebacks on error."),
]
QuietOption = Annotated[
    bool,
    typer.Option("-q", "--quiet", help="Suppress non-error output."),
]
OfflineOption = Annotated[
    bool,
    typer.Option("--offline", help="Disable network downloads; require verified cached weights."),
]
