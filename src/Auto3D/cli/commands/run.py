"""Main ``auto3d run`` conformer-generation command."""

from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import typer

from Auto3D.cli.errors import (
    EXIT_PARTIAL,
    handle_error,
    handle_interrupt,
    job_directory_hint,
)
from Auto3D.cli.options import (
    BatchAtomsOption,
    BatchAtomsPerGbOption,
    ForceOption,
    ForceTolOption,
    InputFile,
    JsonOption,
    KeepIntermediatesOption,
    MaxStepsOption,
    OfflineOption,
    OptAllowTf32Option,
    OptDeviceOption,
    OptEngineOption,
    OutputOption,
    PatienceOption,
    QuietOption,
    VerboseOption,
    offline_mode,
    parse_device_option,
)
from Auto3D.cli.output import (
    console,
    emit_json,
    error_console,
    print_banner,
    print_result_summary,
    suppress_foreign_stdout,
)
from Auto3D.foundation.exceptions import InputValidationError
from Auto3D.foundation.logging import configure_logging, should_disable_progress_bars

if TYPE_CHECKING:
    from Auto3D.cli.progress import OptimizationDisplay
    from Auto3D.io.results import ProgressEvent


def _drop_none(mapping: dict[str, Any]) -> dict[str, Any]:
    return {key: val for key, val in mapping.items() if val is not None}


def run_command(
    input_file: InputFile,
    config_file: Annotated[
        Path | None,
        typer.Option("-c", "--config", help="YAML configuration file."),
    ] = None,
    output: OutputOption = None,
    k: Annotated[
        int | None,
        typer.Option("--k", help="Output top-k conformers per molecule."),
    ] = None,
    window: Annotated[
        float | None,
        typer.Option("--window", help="Energy window in kcal/mol (alternative to --k)."),
    ] = None,
    rmsd_tol: Annotated[
        float | None,
        typer.Option("--rmsd-tol", help="Heavy-atom RMSD duplicate threshold (Angstrom)."),
    ] = None,
    engine: OptEngineOption = None,
    device: OptDeviceOption = None,
    memory_gb: Annotated[
        int | None,
        typer.Option("--memory-gb", help="Available memory in GB (default: auto-detect)."),
    ] = None,
    batch_atoms_per_gb: BatchAtomsPerGbOption = None,
    allow_tf32: OptAllowTf32Option = None,
    execution: Annotated[
        str | None,
        typer.Option("--execution", help="Execution mode: auto, inprocess, or multiprocess."),
    ] = None,
    isomer_engine: Annotated[
        str | None,
        typer.Option("--isomer-engine", help="3D isomer engine: rdkit or omega."),
    ] = None,
    enumerate_isomers: Annotated[
        bool | None,
        typer.Option(
            "--enumerate-isomers/--no-enumerate-isomers",
            help="Enumerate unspecified cis/trans and R/S stereocenters.",
        ),
    ] = None,
    max_confs: Annotated[
        int | None,
        typer.Option("--max-confs", help="Maximum initial conformers per isomer."),
    ] = None,
    isomer_threads: Annotated[
        int | None,
        typer.Option("--isomer-threads", help="CPU threads for isomer embedding."),
    ] = None,
    parallel_embedding: Annotated[
        bool | None,
        typer.Option(
            "--parallel-embedding/--no-parallel-embedding",
            help="Enable or disable parallel conformer embedding.",
        ),
    ] = None,
    enumerate_tautomers: Annotated[
        bool | None,
        typer.Option(
            "--enumerate-tautomers/--no-enumerate-tautomers",
            help="Enumerate tautomers before generating conformers.",
        ),
    ] = None,
    tautomer_engine: Annotated[
        str | None,
        typer.Option("--tautomer-engine", help="Tautomer engine: rdkit or oechem."),
    ] = None,
    force_tol: ForceTolOption = None,
    max_steps: MaxStepsOption = None,
    patience: PatienceOption = None,
    batch_atoms: BatchAtomsOption = None,
    job_name: Annotated[
        str | None,
        typer.Option("--job-name", help="Name suffix for the isolated job directory."),
    ] = None,
    keep_intermediates: KeepIntermediatesOption = None,
    force: ForceOption = False,
    offline: OfflineOption = False,
    verbose: VerboseOption = False,
    quiet: QuietOption = False,
    json_output: JsonOption = False,
) -> None:
    """Generate low-energy 3D conformers from a ``.smi`` or ``.sdf`` input file."""
    started = time.monotonic()
    configure_logging(verbose=verbose, quiet=quiet)

    job_hint: str | None = None
    display: OptimizationDisplay | None = None

    with suppress_foreign_stdout(quiet), offline_mode(offline):
        try:
            if not input_file.exists():
                raise InputValidationError(f"Input file does not exist: {input_file}")

            from Auto3D.foundation.config import Auto3DConfig

            base_cfg = (
                Auto3DConfig.from_yaml(config_file) if config_file is not None else Auto3DConfig()
            )
            selection_ov = _drop_none({"k": k, "window": window, "rmsd_tol": rmsd_tol})
            isomers_ov = _drop_none(
                {
                    "engine": isomer_engine,
                    "enumerate": enumerate_isomers,
                    "max_confs": max_confs,
                    "threads": isomer_threads,
                    "parallel": parallel_embedding,
                }
            )
            tautomers_ov = _drop_none({"enumerate": enumerate_tautomers, "engine": tautomer_engine})
            optimization_ov = _drop_none(
                {
                    "force_tol": force_tol,
                    "max_steps": max_steps,
                    "patience": patience,
                    "batch_atoms": batch_atoms,
                }
            )
            compute_ov = _drop_none(
                {
                    "device": parse_device_option(device) if device is not None else None,
                    "memory_gb": memory_gb,
                    "batch_atoms_per_gb": batch_atoms_per_gb,
                    "allow_tf32": allow_tf32,
                    "execution": execution,
                }
            )
            top_ov = _drop_none(
                {
                    "engine": engine,
                    "job_name": job_name,
                    "keep_intermediates": keep_intermediates,
                    "selection": selection_ov or None,
                    "isomers": isomers_ov or None,
                    "tautomers": tautomers_ov or None,
                    "optimization": optimization_ov or None,
                    "compute": compute_ov or None,
                }
            )
            cfg = base_cfg.with_overrides(**top_ov) if top_ov else base_cfg
            cfg.selection.require()

            job_hint = job_directory_hint(input_file, cfg.job_name)

            if not quiet and not json_output:
                device_info = (
                    ", ".join(cfg.compute.device)
                    if isinstance(cfg.compute.device, tuple)
                    else cfg.compute.device
                )
                selection_info = (
                    f"k={cfg.selection.k}"
                    if cfg.selection.k is not None
                    else f"window={cfg.selection.window} kcal/mol"
                )
                print_banner(str(input_file), cfg.engine, device_info, selection_info)
                console.print()

            from Auto3D.api.conformers import generate_conformers

            show_live = (
                not quiet
                and not json_output
                and error_console.is_terminal
                and not should_disable_progress_bars()
            )
            if show_live:
                from rich.live import Live

                from Auto3D.cli.progress import OptimizationDisplay

                display = OptimizationDisplay()
                with Live(
                    display.make_panel(),
                    console=error_console,
                    refresh_per_second=8,
                ) as live:

                    def _on_progress(event: ProgressEvent) -> None:
                        assert display is not None
                        display.update(event)
                        live.update(display.make_panel())

                    result = generate_conformers(
                        input_file,
                        config=cfg,
                        output=output,
                        overwrite=force,
                        progress=_on_progress,
                    )
            else:
                result = generate_conformers(
                    input_file,
                    config=cfg,
                    output=output,
                    overwrite=force,
                )

            if json_output:
                emit_json({"success": len(result.failures) == 0, **result.to_dict()})
            elif not quiet:
                console.print()
                print_result_summary(result, verbose=verbose)

            if result.failures:
                raise SystemExit(EXIT_PARTIAL)
        except KeyboardInterrupt:
            handle_interrupt(
                stats=display.as_stats() if display is not None else None,
                job_dir=job_hint,
                elapsed_seconds=time.monotonic() - started,
                json_output=json_output,
            )
        except Exception as exc:
            handle_error(exc, verbose=verbose, json_output=json_output)
