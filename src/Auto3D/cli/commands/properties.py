"""Thin CLI wrappers for ``energy``, ``optimize``, ``thermo``, and ``tautomers``."""

from __future__ import annotations

import time
from typing import Annotated, Any

import typer

from Auto3D.cli.errors import EXIT_PARTIAL, handle_error, handle_interrupt
from Auto3D.cli.options import (
    AllowTf32Option,
    BatchAtomsOption,
    DeviceOption,
    EngineOption,
    ForceOption,
    ForceTolOption,
    InputFile,
    JsonOption,
    MaxStepsOption,
    OfflineOption,
    OutputOption,
    PatienceOption,
    QuietOption,
    VerboseOption,
    offline_mode,
    parse_device_option,
)
from Auto3D.cli.output import emit_json, print_success, print_warning, suppress_foreign_stdout
from Auto3D.foundation.constants import STANDARD_TEMPERATURE_K
from Auto3D.foundation.logging import configure_logging


def _report_property_result(
    command: str,
    result: Any,
    *,
    json_output: bool,
    quiet: bool,
    success: bool = True,
) -> None:
    if json_output:
        emit_json({"success": success, "command": command, **result.to_dict()})
    elif not quiet:
        out = str(result.output_path) if result.output_path is not None else "N/A"
        print_success(f"Wrote {out}")


def energy_command(
    input_file: InputFile,
    engine: EngineOption = "aimnet2",
    device: DeviceOption = "auto",
    batch_atoms: BatchAtomsOption = None,
    allow_tf32: AllowTf32Option = False,
    output: OutputOption = None,
    force: ForceOption = False,
    offline: OfflineOption = False,
    json_output: JsonOption = False,
    verbose: VerboseOption = False,
    quiet: QuietOption = False,
) -> None:
    """Compute single-point electronic energies (Hartree) for an SDF."""
    started = time.monotonic()
    configure_logging(verbose=verbose, quiet=quiet)
    with suppress_foreign_stdout(quiet), offline_mode(offline):
        try:
            from Auto3D.api.energy import compute_energy

            result = compute_energy(
                input_file,
                engine=engine,
                device=device,
                allow_tf32=allow_tf32,
                batch_atoms=batch_atoms,
                output=output,
                overwrite=force,
            )
            _report_property_result("energy", result, json_output=json_output, quiet=quiet)
        except KeyboardInterrupt:
            handle_interrupt(elapsed_seconds=time.monotonic() - started, json_output=json_output)
        except Exception as exc:
            handle_error(exc, verbose=verbose, json_output=json_output)


def optimize_command(
    input_file: InputFile,
    engine: EngineOption = "aimnet2",
    device: DeviceOption = "auto",
    force_tol: ForceTolOption = None,
    max_steps: MaxStepsOption = None,
    patience: PatienceOption = None,
    batch_atoms: BatchAtomsOption = None,
    allow_tf32: AllowTf32Option = False,
    output: OutputOption = None,
    force: ForceOption = False,
    offline: OfflineOption = False,
    json_output: JsonOption = False,
    verbose: VerboseOption = False,
    quiet: QuietOption = False,
) -> None:
    """Geometry-optimize 3D structures in an SDF without conformer enumeration."""
    started = time.monotonic()
    configure_logging(verbose=verbose, quiet=quiet)
    with suppress_foreign_stdout(quiet), offline_mode(offline):
        try:
            from Auto3D.api.optimize import optimize_geometry

            result = optimize_geometry(
                input_file,
                engine=engine,
                device=device,
                force_tol=force_tol,
                max_steps=max_steps,
                patience=patience,
                batch_atoms=batch_atoms,
                allow_tf32=allow_tf32,
                output=output,
                overwrite=force,
            )
            _report_property_result("optimize", result, json_output=json_output, quiet=quiet)
        except KeyboardInterrupt:
            handle_interrupt(elapsed_seconds=time.monotonic() - started, json_output=json_output)
        except Exception as exc:
            handle_error(exc, verbose=verbose, json_output=json_output)


def thermo_command(
    input_file: InputFile,
    engine: EngineOption = "aimnet2",
    device: DeviceOption = "auto",
    temperature: Annotated[
        float,
        typer.Option("--temperature", "-T", help="Temperature in Kelvin (> 0)."),
    ] = STANDARD_TEMPERATURE_K,
    thermo_model: Annotated[
        str,
        typer.Option(
            "--thermo-model",
            metavar="truhlar|grimme|rrho",
            help="Thermochemistry model: truhlar, grimme, rrho, or a registered plugin.",
        ),
    ] = "truhlar",
    low_freq_cutoff: Annotated[
        float | None,
        typer.Option(
            "--low-freq-cutoff",
            help="Quasi-harmonic low-frequency cutoff in cm^-1 (0 for plain RRHO).",
        ),
    ] = None,
    relative_gibbs: Annotated[
        bool,
        typer.Option(
            "--relative-gibbs/--no-relative-gibbs",
            help="Also stamp G_rel(kcal/mol) relative to each molecule's lowest-G conformer.",
        ),
    ] = False,
    force_tol: ForceTolOption = None,
    max_steps: MaxStepsOption = None,
    allow_tf32: AllowTf32Option = False,
    output: OutputOption = None,
    force: ForceOption = False,
    offline: OfflineOption = False,
    json_output: JsonOption = False,
    verbose: VerboseOption = False,
    quiet: QuietOption = False,
) -> None:
    """Compute ideal-gas RRHO/qRRHO thermochemistry (ZPE, H, S, G) for an SDF."""
    started = time.monotonic()
    configure_logging(verbose=verbose, quiet=quiet)
    with suppress_foreign_stdout(quiet), offline_mode(offline):
        try:
            from Auto3D.api.thermo import compute_thermo

            result = compute_thermo(
                input_file,
                engine=engine,
                device=device,
                temperature=temperature,
                thermo_model=thermo_model,
                force_tol=force_tol,
                max_steps=max_steps,
                low_freq_cutoff_cm=low_freq_cutoff,
                relative_gibbs=relative_gibbs,
                allow_tf32=allow_tf32,
                output=output,
                overwrite=force,
            )
            _report_property_result("thermo", result, json_output=json_output, quiet=quiet)
        except KeyboardInterrupt:
            handle_interrupt(elapsed_seconds=time.monotonic() - started, json_output=json_output)
        except Exception as exc:
            handle_error(exc, verbose=verbose, json_output=json_output)


def tautomers_command(
    input_file: InputFile,
    engine: EngineOption = "aimnet2",
    device: DeviceOption = "auto",
    k: Annotated[
        int | None,
        typer.Option("--k", help="Keep the top-k lowest-energy distinct tautomers."),
    ] = None,
    window: Annotated[
        float | None,
        typer.Option("--window", help="Keep tautomers within this kcal/mol window."),
    ] = None,
    conformer_k: Annotated[
        int,
        typer.Option("--conformer-k", help="Conformers retained per tautomer before ranking."),
    ] = 1,
    output: OutputOption = None,
    force: ForceOption = False,
    offline: OfflineOption = False,
    json_output: JsonOption = False,
    verbose: VerboseOption = False,
    quiet: QuietOption = False,
) -> None:
    """Enumerate tautomers, generate 3D conformers, and select the most stable ones."""
    started = time.monotonic()
    configure_logging(verbose=verbose, quiet=quiet)
    with suppress_foreign_stdout(quiet), offline_mode(offline):
        try:
            from Auto3D.api.tautomers import generate_tautomers

            effective_k = 1 if (k is None and window is None) else k
            result = generate_tautomers(
                input_file,
                k=effective_k,
                window=window,
                conformer_k=conformer_k,
                engine=engine,
                device=parse_device_option(device),
                output=output,
                overwrite=force,
            )
            ok = len(result.failures) == 0
            _report_property_result(
                "tautomers", result, json_output=json_output, quiet=quiet, success=ok
            )
            if not ok:
                if not json_output and not quiet:
                    print_warning(
                        f"{len(result.failures)} molecule(s) failed during tautomer selection."
                    )
                raise SystemExit(EXIT_PARTIAL)
        except KeyboardInterrupt:
            handle_interrupt(elapsed_seconds=time.monotonic() - started, json_output=json_output)
        except Exception as exc:
            handle_error(exc, verbose=verbose, json_output=json_output)
