"""Standalone 3D structure commands: energy, optimize, and thermo."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any

import typer

from Auto3D.cli._runtime import exit_code_for_workflow, run_cli_command
from Auto3D.cli.dashboard import live_run_session
from Auto3D.cli.errors import EXIT_PARTIAL
from Auto3D.cli.options import (
    AllowTf32Option,
    BatchAtomsOption,
    CompileOption,
    DeviceOption,
    ForceOption,
    JsonOption,
    MultiplicityOption,
    OfflineOption,
    OutputOption,
    PotentialOption,
    ProgressOption,
    QuietOption,
    SdfInputFile,
    UnsetType,
    VerboseOption,
    is_stdio_path,
    optimizer_autocomplete,
    parse_patience_option,
    read_stdin_input,
    resolve_offline_flag,
    stamp_multiplicity_mols,
    thermo_model_autocomplete,
    validate_multiplicity,
    write_mols_to_stdout_sdf,
)
from Auto3D.cli.output import emit_json
from Auto3D.cli.summaries import (
    print_energy_summary,
    print_optimize_summary,
    print_thermo_summary,
)
from Auto3D.cli.ui_mode import ProgressOptionMode, resolve_ui_mode
from Auto3D.foundation.constants import (
    DEFAULT_FORCE_TOL,
    DEFAULT_IMAG_CUTOFF_CM,
    DEFAULT_LOW_FREQ_CUTOFF_CM,
    DEFAULT_MAX_STEPS,
    DEFAULT_PATIENCE,
    DEFAULT_THERMO_FORCE_TOL,
    STANDARD_PRESSURE_PA,
    STANDARD_TEMPERATURE_K,
)
from Auto3D.foundation.exceptions import ConfigurationError, FileFormatError, InputValidationError


class RelaxerChoice(StrEnum):
    """Single-molecule relaxer backend prior to Hessian evaluation."""

    NATIVE = "native"
    ASE = "ase"


def _prepare_3d_cli_input(
    input_file: Path,
    *,
    multiplicity: int | None,
    output: Path | None,
    stdout_sdf: bool,
    potential: str,
    tag: str,
    overwrite: bool,
) -> tuple[Any, str, Path | None]:
    """Resolve an SDF path or stdin stream into an L5 API input and output path."""
    if multiplicity is not None:
        validate_multiplicity(multiplicity)

    effective_output: Path | None = None if stdout_sdf else output

    if is_stdio_path(input_file):
        mols = read_stdin_input("sdf")
        if multiplicity is not None:
            mols = stamp_multiplicity_mols(mols, multiplicity)
        return mols, "<stdin>", effective_output

    if not input_file.exists():
        raise InputValidationError(f"Input file does not exist: {input_file}")
    if not input_file.is_file():
        raise InputValidationError(f"Input path is not a file: {input_file}")

    if effective_output is not None:
        from Auto3D.foundation.fs import check_output_not_input

        check_output_not_input(input_file, effective_output)

    if multiplicity is None and not stdout_sdf:
        return input_file, input_file.name, effective_output

    from Auto3D.api._io import resolve_out_path
    from Auto3D.io.records import detect_input_format
    from Auto3D.io.sdf import open_sdf

    if detect_input_format(input_file) != "sdf":
        raise FileFormatError(
            f"Expected an '.sdf' input file, got {input_file.suffix!r} for {input_file}."
        )
    with open_sdf(input_file, remove_hs=False) as supplier:
        raw_mols = list(supplier)
    if not raw_mols:
        raise InputValidationError(f"No usable record in {input_file}: file contains no molecules.")
    if multiplicity is not None:
        from rdkit import Chem

        from Auto3D.domain.properties import set_multiplicity_prop

        loaded_mols: list[Any] = []
        for mol in raw_mols:
            if mol is None:
                loaded_mols.append(None)
            else:
                copy = Chem.Mol(mol)
                set_multiplicity_prop(copy, multiplicity)
                loaded_mols.append(copy)
    else:
        loaded_mols = raw_mols

    if not stdout_sdf and effective_output is None:
        pot_label = Path(potential).stem if ("/" in potential or "\\" in potential) else potential
        effective_output = resolve_out_path(
            input_file,
            None,
            label=pot_label,
            tag=tag,
            overwrite=overwrite,
        )
    return loaded_mols, input_file.name, effective_output


def energy_command(
    input_file: SdfInputFile,
    output: OutputOption = None,
    force: ForceOption = False,
    potential: PotentialOption = "aimnet2",
    device: DeviceOption = "auto",
    batch_atoms: BatchAtomsOption = None,
    multiplicity: MultiplicityOption = None,
    compile_model: CompileOption = False,
    allow_tf32: AllowTf32Option = False,
    offline: OfflineOption = False,
    progress: ProgressOption = ProgressOptionMode.AUTO,
    json_output: JsonOption = False,
    verbose: VerboseOption = False,
    quiet: QuietOption = False,
) -> None:
    """Compute single-point electronic energies (Hartree) for 3D structures in an SDF."""
    with run_cli_command(
        "energy",
        verbose=verbose,
        quiet=quiet,
        json_output=json_output,
    ) as ctx:
        effective_offline = resolve_offline_flag(offline)
        stdout_sdf = is_stdio_path(output)
        if stdout_sdf and json_output:
            raise ConfigurationError("Cannot combine '--output -' (stdout SDF) with '--json'.")

        workflow_input, input_label, effective_output = _prepare_3d_cli_input(
            input_file,
            multiplicity=multiplicity,
            output=output,
            stdout_sdf=stdout_sdf,
            potential=potential,
            tag="E",
            overwrite=force,
        )

        ui_mode = resolve_ui_mode(json_output=json_output, quiet=quiet, progress=progress)

        from Auto3D.api.energy import compute_energy

        with live_run_session(
            ui_mode,
            command="energy",
            input_label=input_label,
            potential=potential,
            verbose=verbose,
        ) as (on_event, dashboard, _mirror):
            if dashboard is not None:
                ctx.stats_provider = dashboard.as_stats
            result = compute_energy(
                workflow_input,
                potential=potential,
                device=device,
                batch_atoms=batch_atoms,
                compile_model=compile_model,
                allow_tf32=allow_tf32,
                offline=effective_offline,
                output=effective_output,
                overwrite=force,
                on_event=on_event,
            )

        exit_code = exit_code_for_workflow(
            len(result.molecules),
            len(result.failures),
            total_failure_code=EXIT_PARTIAL,
        )

        if stdout_sdf:
            write_mols_to_stdout_sdf(result.to_mols())
        elif json_output:
            emit_json(
                {
                    "command": "energy",
                    "success": exit_code == 0,
                    "exit_code": exit_code,
                    **result.to_dict(),
                }
            )
            ctx.json_emitted = True
        elif not quiet:
            print_energy_summary(result, verbose=verbose)

        if exit_code != 0:
            raise SystemExit(exit_code)


def optimize_command(
    input_file: SdfInputFile,
    output: OutputOption = None,
    force: ForceOption = False,
    potential: PotentialOption = "aimnet2",
    device: DeviceOption = "auto",
    optimizer: Annotated[
        str,
        typer.Option(
            "--optimizer",
            autocompletion=optimizer_autocomplete,
            help="Geometry step optimizer name.",
            rich_help_panel="Optimization",
        ),
    ] = "fire",
    force_tol: Annotated[
        float | None,
        typer.Option(
            "--force-tol",
            help=f"Max-force convergence threshold in eV/A (default: {DEFAULT_FORCE_TOL:g}).",
            rich_help_panel="Optimization",
        ),
    ] = None,
    max_steps: Annotated[
        int | None,
        typer.Option(
            "--max-steps",
            help=f"Maximum optimization steps per structure (default: {DEFAULT_MAX_STEPS}).",
            rich_help_panel="Optimization",
        ),
    ] = None,
    patience: Annotated[
        str | None,
        typer.Option(
            "--patience",
            metavar="N|off",
            help=f"Drop oscillating structures after N non-improving steps, or 'off'/'0' to disable (default: {DEFAULT_PATIENCE}).",
            rich_help_panel="Optimization",
        ),
    ] = None,
    batch_atoms: BatchAtomsOption = None,
    multiplicity: MultiplicityOption = None,
    compile_model: CompileOption = False,
    allow_tf32: AllowTf32Option = False,
    offline: OfflineOption = False,
    progress: ProgressOption = ProgressOptionMode.AUTO,
    json_output: JsonOption = False,
    verbose: VerboseOption = False,
    quiet: QuietOption = False,
) -> None:
    """Geometry-optimize 3D structures in an SDF without conformer enumeration."""
    with run_cli_command(
        "optimize",
        verbose=verbose,
        quiet=quiet,
        json_output=json_output,
    ) as ctx:
        effective_offline = resolve_offline_flag(offline)
        stdout_sdf = is_stdio_path(output)
        if stdout_sdf and json_output:
            raise ConfigurationError("Cannot combine '--output -' (stdout SDF) with '--json'.")

        parsed_patience = parse_patience_option(patience)
        workflow_input, input_label, effective_output = _prepare_3d_cli_input(
            input_file,
            multiplicity=multiplicity,
            output=output,
            stdout_sdf=stdout_sdf,
            potential=potential,
            tag="opt",
            overwrite=force,
        )

        ui_mode = resolve_ui_mode(json_output=json_output, quiet=quiet, progress=progress)

        from Auto3D.api.optimize import optimize_geometry

        opt_kwargs: dict[str, Any] = {
            "potential": potential,
            "device": device,
            "optimizer": optimizer,
            "force_tol": force_tol,
            "max_steps": max_steps,
            "batch_atoms": batch_atoms,
            "compile_model": compile_model,
            "allow_tf32": allow_tf32,
            "offline": effective_offline,
            "output": effective_output,
            "overwrite": force,
        }
        if not isinstance(parsed_patience, UnsetType):
            opt_kwargs["patience"] = parsed_patience

        with live_run_session(
            ui_mode,
            command="optimize",
            input_label=input_label,
            potential=potential,
            verbose=verbose,
        ) as (on_event, dashboard, _mirror):
            if dashboard is not None:
                ctx.stats_provider = dashboard.as_stats
            result = optimize_geometry(
                workflow_input,
                on_event=on_event,
                **opt_kwargs,
            )

        exit_code = exit_code_for_workflow(result.n_converged, len(result.failures))

        if stdout_sdf:
            write_mols_to_stdout_sdf(result.to_mols())
        elif json_output:
            emit_json(
                {
                    "command": "optimize",
                    "success": exit_code == 0,
                    "exit_code": exit_code,
                    **result.to_dict(),
                }
            )
            ctx.json_emitted = True
        elif not quiet:
            print_optimize_summary(result, verbose=verbose)

        if exit_code != 0:
            raise SystemExit(exit_code)


def thermo_command(
    input_file: SdfInputFile,
    output: OutputOption = None,
    force: ForceOption = False,
    potential: PotentialOption = "aimnet2",
    device: DeviceOption = "auto",
    model: Annotated[
        str,
        typer.Option(
            "--model",
            metavar="MODEL",
            autocompletion=thermo_model_autocomplete,
            help="Thermochemistry statistical-mechanics model (e.g. truhlar, grimme, rrho).",
            rich_help_panel="Thermochemistry",
        ),
    ] = "truhlar",
    temperature: Annotated[
        float,
        typer.Option(
            "-T",
            "--temperature",
            help="Temperature in Kelvin (> 0).",
            rich_help_panel="Thermochemistry",
        ),
    ] = STANDARD_TEMPERATURE_K,
    pressure: Annotated[
        float,
        typer.Option(
            "-P",
            "--pressure",
            help="Pressure in Pascal (> 0; 101325 Pa = 1 atm).",
            rich_help_panel="Thermochemistry",
        ),
    ] = STANDARD_PRESSURE_PA,
    low_freq_cutoff_cm: Annotated[
        float | None,
        typer.Option(
            "--low-freq-cutoff-cm",
            help=f"qRRHO low-frequency cutoff in cm^-1; 0 for plain RRHO (default: {DEFAULT_LOW_FREQ_CUTOFF_CM:g}).",
            rich_help_panel="Thermochemistry",
        ),
    ] = None,
    imag_cutoff_cm: Annotated[
        float | None,
        typer.Option(
            "--imag-cutoff-cm",
            help=f"Imaginary-mode saddle-point threshold in cm^-1 (default: {DEFAULT_IMAG_CUTOFF_CM:g}).",
            rich_help_panel="Thermochemistry",
        ),
    ] = None,
    force_tol: Annotated[
        float | None,
        typer.Option(
            "--force-tol",
            help=f"Stationary-point relaxation force threshold in eV/A (default: {DEFAULT_THERMO_FORCE_TOL:g}).",
            rich_help_panel="Relaxation",
        ),
    ] = None,
    max_steps: Annotated[
        int | None,
        typer.Option(
            "--max-steps",
            help=f"Maximum stationary-point relaxation steps per structure (default: {DEFAULT_MAX_STEPS}).",
            rich_help_panel="Relaxation",
        ),
    ] = None,
    no_relax: Annotated[
        bool,
        typer.Option(
            "--no-relax",
            help="Skip stationary-point relaxation and evaluate Hessian at input coordinates.",
            rich_help_panel="Relaxation",
        ),
    ] = False,
    relaxer: Annotated[
        RelaxerChoice,
        typer.Option(
            "--relaxer",
            case_sensitive=False,
            help="Single-molecule relaxer before Hessian: native (BFGS) or ase.",
            rich_help_panel="Relaxation",
        ),
    ] = RelaxerChoice.NATIVE,
    relative_gibbs: Annotated[
        bool,
        typer.Option(
            "--relative-gibbs/--no-relative-gibbs",
            help="Also compute relative Gibbs free energies (kcal/mol) per molecule.",
            rich_help_panel="Thermochemistry",
        ),
    ] = False,
    multiplicity: MultiplicityOption = None,
    allow_tf32: AllowTf32Option = False,
    offline: OfflineOption = False,
    progress: ProgressOption = ProgressOptionMode.AUTO,
    json_output: JsonOption = False,
    verbose: VerboseOption = False,
    quiet: QuietOption = False,
) -> None:
    """Compute ideal-gas RRHO/qRRHO thermochemistry (ZPE, H, S, G) for 3D structures in an SDF."""
    with run_cli_command(
        "thermo",
        verbose=verbose,
        quiet=quiet,
        json_output=json_output,
    ) as ctx:
        effective_offline = resolve_offline_flag(offline)
        stdout_sdf = is_stdio_path(output)
        if stdout_sdf and json_output:
            raise ConfigurationError("Cannot combine '--output -' (stdout SDF) with '--json'.")

        workflow_input, input_label, effective_output = _prepare_3d_cli_input(
            input_file,
            multiplicity=multiplicity,
            output=output,
            stdout_sdf=stdout_sdf,
            potential=potential,
            tag="G",
            overwrite=force,
        )

        resolved_relaxer: Any = None
        effective_max_steps = max_steps
        if no_relax:
            from Auto3D.engines.thermo.relaxer import NoOpRelaxer

            resolved_relaxer = NoOpRelaxer()
            if effective_max_steps is None:
                effective_max_steps = 0
        elif relaxer is RelaxerChoice.ASE:
            from Auto3D.engines.thermo.ase_bridge import ASEBFGSRelaxer

            resolved_relaxer = ASEBFGSRelaxer()

        ui_mode = resolve_ui_mode(json_output=json_output, quiet=quiet, progress=progress)

        from Auto3D.api.thermo import compute_thermo

        with live_run_session(
            ui_mode,
            command="thermo",
            input_label=input_label,
            potential=potential,
            verbose=verbose,
        ) as (on_event, dashboard, _mirror):
            if dashboard is not None:
                ctx.stats_provider = dashboard.as_stats
            result = compute_thermo(
                workflow_input,
                potential=potential,
                device=device,
                temperature_k=temperature,
                pressure_pa=pressure,
                model=model,
                low_freq_cutoff_cm=low_freq_cutoff_cm,
                imag_cutoff_cm=imag_cutoff_cm,
                force_tol=force_tol,
                max_steps=effective_max_steps,
                relative_gibbs=relative_gibbs,
                relaxer=resolved_relaxer,
                allow_tf32=allow_tf32,
                offline=effective_offline,
                output=effective_output,
                overwrite=force,
                on_event=on_event,
            )

        exit_code = exit_code_for_workflow(result.n_succeeded, len(result.failures))

        if stdout_sdf:
            write_mols_to_stdout_sdf(result.to_mols())
        elif json_output:
            emit_json(
                {
                    "command": "thermo",
                    "success": exit_code == 0,
                    "exit_code": exit_code,
                    **result.to_dict(),
                }
            )
            ctx.json_emitted = True
        elif not quiet:
            print_thermo_summary(result, verbose=verbose)

        if exit_code != 0:
            raise SystemExit(exit_code)
