"""Tautomer subcommands: generate, select, and enumerate."""

from __future__ import annotations

from dataclasses import replace
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import typer
from rich.markup import escape as escape_markup
from rich.table import Table

from Auto3D.cli._runtime import exit_code_for_workflow, run_cli_command
from Auto3D.cli.dashboard import live_run_session
from Auto3D.cli.errors import job_directory_hint
from Auto3D.cli.options import (
    BatchAtomsOption,
    ForceOption,
    JsonOption,
    MultiplicityOption,
    OfflineOption,
    OptDeviceOption,
    OptionalInputFile,
    OptPotentialOption,
    OutputOption,
    ProgressOption,
    QuietOption,
    SdfInputFile,
    UnsetType,
    VerboseOption,
    is_stdio_path,
    isomer_backend_autocomplete,
    optimizer_autocomplete,
    parse_device_option,
    parse_parallel_embedding,
    parse_patience_option,
    parse_set_overrides,
    read_stdin_input,
    resolve_offline_flag,
    stamp_multiplicity_mols,
    tautomer_backend_autocomplete,
    validate_multiplicity,
    write_mols_to_stdout_sdf,
)
from Auto3D.cli.output import console, document_stream, emit_json, print_success
from Auto3D.cli.summaries import print_tautomer_summary
from Auto3D.cli.ui_mode import ProgressOptionMode, resolve_ui_mode
from Auto3D.foundation.config import Preset
from Auto3D.foundation.constants import (
    DEFAULT_BATCH_ATOMS,
    DEFAULT_FORCE_TOL,
    DEFAULT_MAX_STEPS,
    DEFAULT_PATIENCE,
    DEFAULT_RMSD_TOL,
)
from Auto3D.foundation.events import StageId
from Auto3D.foundation.exceptions import ConfigurationError, FileFormatError, InputValidationError

if TYPE_CHECKING:
    from Auto3D.io.results import FailedRecord


class BasisChoice(StrEnum):
    """Energy basis choice for tautomer selection."""

    ELECTRONIC = "electronic"
    GIBBS = "gibbs"


def _drop_none(mapping: dict[str, Any]) -> dict[str, Any]:
    return {key: val for key, val in mapping.items() if val is not None}


def tautomers_generate_command(
    input_file: OptionalInputFile = None,
    smiles: Annotated[
        list[str] | None,
        typer.Option(
            "-s",
            "--smiles",
            help="Inline SMILES string to process (repeatable; alternative to INPUT_FILE).",
            rich_help_panel="Input & Output",
        ),
    ] = None,
    config_file: Annotated[
        Path | None,
        typer.Option(
            "-c",
            "--config",
            help="Configuration file (.yaml, .yml, .json, or .toml).",
            rich_help_panel="Input & Output",
        ),
    ] = None,
    preset: Annotated[
        Preset | None,
        typer.Option(
            "--preset",
            case_sensitive=False,
            help="Named configuration preset: quick, balanced, or thorough.",
            rich_help_panel="Input & Output",
        ),
    ] = None,
    set_overrides: Annotated[
        list[str] | None,
        typer.Option(
            "--set",
            metavar="KEY=VAL",
            help="Override any config field via dotted key=value (repeatable).",
            rich_help_panel="Input & Output",
        ),
    ] = None,
    output: OutputOption = None,
    force: ForceOption = False,
    job_name: Annotated[
        str | None,
        typer.Option(
            "--job-name",
            help="Custom suffix for the isolated job directory.",
            rich_help_panel="Input & Output",
        ),
    ] = None,
    keep_intermediates: Annotated[
        bool | None,
        typer.Option(
            "--keep-intermediates/--no-keep-intermediates",
            help="Archive intermediate files inside the job directory (default: off).",
            rich_help_panel="Input & Output",
        ),
    ] = None,
    top_k: Annotated[
        int | None,
        typer.Option(
            "-k",
            "--top-k",
            help="Keep the top-k lowest-energy distinct tautomers per molecule (default: 1).",
            rich_help_panel="Selection",
        ),
    ] = None,
    window: Annotated[
        float | None,
        typer.Option(
            "-w",
            "--window",
            help="Keep tautomers within this energy window in kcal/mol (alternative to --top-k).",
            rich_help_panel="Selection",
        ),
    ] = None,
    conformer_k: Annotated[
        int | None,
        typer.Option(
            "--conformer-k",
            help="Conformers kept per tautomer before tautomer ranking (default: 1).",
            rich_help_panel="Selection",
        ),
    ] = None,
    rmsd_tol: Annotated[
        float | None,
        typer.Option(
            "--rmsd-tol",
            help=f"Heavy-atom RMSD deduplication threshold in Angstrom (default: {DEFAULT_RMSD_TOL:g}).",
            rich_help_panel="Selection",
        ),
    ] = None,
    potential: OptPotentialOption = None,
    device: OptDeviceOption = None,
    memory_gb: Annotated[
        int | None,
        typer.Option(
            "--memory-gb",
            help="Available memory budget in GB (default: auto-detect).",
            rich_help_panel="Potential & Compute",
        ),
    ] = None,
    batch_atoms: BatchAtomsOption = None,
    batch_atoms_per_gb: Annotated[
        int | None,
        typer.Option(
            "--batch-atoms-per-gb",
            help=f"Atoms per optimization batch per GB of memory (default: {DEFAULT_BATCH_ATOMS}).",
            rich_help_panel="Potential & Compute",
        ),
    ] = None,
    execution: Annotated[
        str | None,
        typer.Option(
            "--execution",
            help="Execution mode: auto, inprocess, or multiprocess (default: auto).",
            rich_help_panel="Potential & Compute",
        ),
    ] = None,
    compile_model: Annotated[
        bool | None,
        typer.Option(
            "--compile/--no-compile",
            help="Enable torch.compile acceleration where supported (default: off).",
            rich_help_panel="Potential & Compute",
        ),
    ] = None,
    allow_tf32: Annotated[
        bool | None,
        typer.Option(
            "--allow-tf32/--no-allow-tf32",
            help="Allow TF32 matrix math on Ampere+ GPUs (default: off).",
            rich_help_panel="Potential & Compute",
        ),
    ] = None,
    multiplicity: MultiplicityOption = None,
    offline: OfflineOption = False,
    tautomer_backend: Annotated[
        str | None,
        typer.Option(
            "--tautomer-backend",
            autocompletion=tautomer_backend_autocomplete,
            help="Tautomer enumeration backend (default: rdkit).",
            rich_help_panel="Isomers & Tautomers",
        ),
    ] = None,
    isomer_backend: Annotated[
        str | None,
        typer.Option(
            "--isomer-backend",
            autocompletion=isomer_backend_autocomplete,
            help="3D isomer and conformer embedding backend (default: rdkit).",
            rich_help_panel="Isomers & Tautomers",
        ),
    ] = None,
    enumerate_stereo: Annotated[
        bool | None,
        typer.Option(
            "--enumerate-stereo/--no-enumerate-stereo",
            help="Enumerate unspecified cis/trans and R/S stereocenters (default: on).",
            rich_help_panel="Isomers & Tautomers",
        ),
    ] = None,
    max_conformers: Annotated[
        int | None,
        typer.Option(
            "--max-conformers",
            help="Maximum initial conformers per stereoisomer (default: auto).",
            rich_help_panel="Isomers & Tautomers",
        ),
    ] = None,
    isomer_threads: Annotated[
        int | None,
        typer.Option(
            "--isomer-threads",
            help="CPU threads for conformer embedding (default: 4).",
            rich_help_panel="Isomers & Tautomers",
        ),
    ] = None,
    parallel_embedding: Annotated[
        str | None,
        typer.Option(
            "--parallel-embedding",
            metavar="auto|on|off",
            help="Parallel conformer embedding: auto, on, or off (default: auto).",
            rich_help_panel="Isomers & Tautomers",
        ),
    ] = None,
    optimizer: Annotated[
        str | None,
        typer.Option(
            "--optimizer",
            autocompletion=optimizer_autocomplete,
            help="Geometry step optimizer name (default: fire).",
            rich_help_panel="Optimization",
        ),
    ] = None,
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
            help=f"Maximum optimization steps per conformer (default: {DEFAULT_MAX_STEPS}).",
            rich_help_panel="Optimization",
        ),
    ] = None,
    patience: Annotated[
        str | None,
        typer.Option(
            "--patience",
            metavar="N|off",
            help=f"Drop oscillating conformers after N non-improving steps, or 'off'/'0' to disable (default: {DEFAULT_PATIENCE}).",
            rich_help_panel="Optimization",
        ),
    ] = None,
    progress: ProgressOption = ProgressOptionMode.AUTO,
    json_output: JsonOption = False,
    verbose: VerboseOption = False,
    quiet: QuietOption = False,
) -> None:
    """Enumerate tautomers, generate 3D conformers, and select the lowest-energy tautomers."""
    with run_cli_command(
        "tautomers generate",
        verbose=verbose,
        quiet=quiet,
        json_output=json_output,
    ) as ctx:
        effective_offline = resolve_offline_flag(offline)
        stdout_sdf = is_stdio_path(output)
        if stdout_sdf and json_output:
            raise ConfigurationError("Cannot combine '--output -' (stdout SDF) with '--json'.")

        has_file = input_file is not None
        has_smiles = bool(smiles)
        if has_file and has_smiles:
            raise InputValidationError("Provide either INPUT_FILE or -s/--smiles, not both.")
        if not has_file and not has_smiles:
            raise InputValidationError(
                "Provide an INPUT_FILE (.smi or '-' for stdin) or -s/--smiles."
            )

        if config_file is not None and preset is not None:
            raise ConfigurationError("Specify either --config or --preset, not both.")

        from Auto3D.foundation.config import Auto3DConfig, SelectionConfig

        if config_file is not None:
            if not config_file.is_file():
                raise ConfigurationError(f"Config file not found: {config_file}")
            cfg = Auto3DConfig.from_file(config_file)
        elif preset is not None:
            cfg = Auto3DConfig.preset(preset.value)
        else:
            cfg = Auto3DConfig()

        dotted = parse_set_overrides(set_overrides)
        if dotted:
            cfg = cfg.with_overrides(**dotted)

        parsed_patience = parse_patience_option(patience)
        parsed_parallel = parse_parallel_embedding(parallel_embedding)

        isomers_ov = _drop_none(
            {
                "backend": isomer_backend,
                "enumerate_stereo": enumerate_stereo,
                "max_conformers": max_conformers,
                "threads": isomer_threads,
                "parallel": parsed_parallel,
            }
        )
        tautomers_ov: dict[str, Any] = {"enabled": True}
        if tautomer_backend is not None:
            tautomers_ov["backend"] = tautomer_backend

        optimization_ov: dict[str, Any] = _drop_none(
            {
                "optimizer": optimizer,
                "force_tol": force_tol,
                "max_steps": max_steps,
                "batch_atoms": batch_atoms,
            }
        )
        if not isinstance(parsed_patience, UnsetType):
            optimization_ov["patience"] = parsed_patience

        compute_ov = _drop_none(
            {
                "device": parse_device_option(device) if device is not None else None,
                "memory_gb": memory_gb,
                "batch_atoms_per_gb": batch_atoms_per_gb,
                "execution": execution,
                "compile_model": compile_model,
                "allow_tf32": allow_tf32,
                "offline": True if effective_offline else None,
            }
        )
        top_ov = _drop_none(
            {
                "potential": potential,
                "job_name": job_name,
                "keep_intermediates": keep_intermediates,
                "isomers": isomers_ov or None,
                "tautomers": tautomers_ov,
                "optimization": optimization_ov or None,
                "compute": compute_ov or None,
            }
        )
        if top_ov:
            cfg = cfg.with_overrides(**top_ov)

        conformer_selection: SelectionConfig | None = None
        if conformer_k is not None or rmsd_tol is not None:
            sel_updates = _drop_none({"top_k": conformer_k, "rmsd_tol": rmsd_tol})
            conformer_selection = cfg.selection.with_overrides(**sel_updates)

        if multiplicity is not None:
            validate_multiplicity(multiplicity)

        effective_output: Path | None = None if stdout_sdf else output
        workflow_input: Any
        input_label: str
        preflight_failures: tuple[FailedRecord, ...] = ()

        if has_smiles:
            assert smiles is not None
            input_label = f"{len(smiles)} inline SMILES"
            if multiplicity is not None:
                from Auto3D.api._io import (
                    classify_conformer_input,
                    log_skipped_records,
                    require_usable_records,
                    skipped_to_failures,
                )

                _, classified = classify_conformer_input(smiles)
                log_skipped_records(classified.skipped)
                require_usable_records(classified, None)
                preflight_failures = skipped_to_failures(
                    classified.skipped, stage=StageId.PREFLIGHT
                )
                workflow_input = stamp_multiplicity_mols(
                    [rec.mol for rec in classified.kept], multiplicity
                )
            else:
                workflow_input = list(smiles)
        elif is_stdio_path(input_file):
            input_label = "<stdin>"
            stdin_mols = read_stdin_input("auto")
            workflow_input = (
                stamp_multiplicity_mols(stdin_mols, multiplicity)
                if multiplicity is not None
                else stdin_mols
            )
        else:
            assert input_file is not None
            if not input_file.exists():
                raise InputValidationError(f"Input file does not exist: {input_file}")
            if not input_file.is_file():
                raise InputValidationError(f"Input path is not a file: {input_file}")
            input_label = input_file.name
            if effective_output is not None:
                from Auto3D.foundation.fs import check_output_not_input

                check_output_not_input(input_file, effective_output)
            if multiplicity is None and not stdout_sdf:
                workflow_input = input_file
                ctx.job_hint = job_directory_hint(input_file, cfg.job_name)
            else:
                from Auto3D.api._io import (
                    classify_conformer_input,
                    log_skipped_records,
                    require_usable_records,
                    skipped_to_failures,
                )
                from Auto3D.foundation.fs import check_output_not_input, derive_output_path

                _, classified = classify_conformer_input(input_file)
                log_skipped_records(classified.skipped)
                require_usable_records(classified, input_file)
                preflight_failures = skipped_to_failures(
                    classified.skipped, stage=StageId.PREFLIGHT
                )
                mols = [rec.mol for rec in classified.kept]
                workflow_input = (
                    stamp_multiplicity_mols(mols, multiplicity)
                    if multiplicity is not None
                    else mols
                )
                if not stdout_sdf and effective_output is None:
                    effective_output = derive_output_path(input_file, "top_tautomers", ".sdf")
                if effective_output is not None:
                    check_output_not_input(input_file, effective_output)

        ui_mode = resolve_ui_mode(json_output=json_output, quiet=quiet, progress=progress)

        from Auto3D.api.tautomers import generate_tautomers

        with live_run_session(
            ui_mode,
            command="tautomers generate",
            input_label=input_label,
            potential=cfg.potential,
            verbose=verbose,
        ) as (on_event, dashboard, mirror_stderr):
            if dashboard is not None:
                ctx.stats_provider = dashboard.as_stats
            result = generate_tautomers(
                workflow_input,
                config=cfg,
                top_k=top_k,
                window_kcal_mol=window,
                conformer_selection=conformer_selection,
                output=effective_output,
                overwrite=force,
                on_event=on_event,
                mirror_stderr=mirror_stderr,
            )

        if preflight_failures:
            result = replace(result, failures=preflight_failures + result.failures)

        exit_code = exit_code_for_workflow(result.n_molecules, len(result.failures))

        if stdout_sdf:
            write_mols_to_stdout_sdf(result.to_mols())
        elif json_output:
            emit_json(
                {
                    "command": "tautomers generate",
                    "success": exit_code == 0,
                    "exit_code": exit_code,
                    **result.to_dict(),
                }
            )
            ctx.json_emitted = True
        elif not quiet:
            print_tautomer_summary(result, verbose=verbose)

        if exit_code != 0:
            raise SystemExit(exit_code)


def tautomers_select_command(
    input_file: SdfInputFile,
    top_k: Annotated[
        int | None,
        typer.Option(
            "-k",
            "--top-k",
            help="Keep the top-k lowest-energy distinct tautomers per molecule (default: 1).",
            rich_help_panel="Selection",
        ),
    ] = None,
    window: Annotated[
        float | None,
        typer.Option(
            "-w",
            "--window",
            help="Keep tautomers within this energy window in kcal/mol (alternative to --top-k).",
            rich_help_panel="Selection",
        ),
    ] = None,
    basis: Annotated[
        BasisChoice,
        typer.Option(
            "--basis",
            case_sensitive=False,
            help="Energy basis used for tautomer ranking: electronic or gibbs.",
            rich_help_panel="Selection",
        ),
    ] = BasisChoice.ELECTRONIC,
    output: OutputOption = None,
    force: ForceOption = False,
    json_output: JsonOption = False,
    verbose: VerboseOption = False,
    quiet: QuietOption = False,
) -> None:
    """Select the lowest-energy distinct tautomers from an existing 3D SDF."""
    with run_cli_command(
        "tautomers select",
        verbose=verbose,
        quiet=quiet,
        json_output=json_output,
    ) as ctx:
        stdout_sdf = is_stdio_path(output)
        if stdout_sdf and json_output:
            raise ConfigurationError("Cannot combine '--output -' (stdout SDF) with '--json'.")

        effective_output: Path | None = None if stdout_sdf else output
        workflow_input: Any
        if is_stdio_path(input_file):
            workflow_input = read_stdin_input("sdf")
        else:
            if not input_file.exists():
                raise InputValidationError(f"Input file does not exist: {input_file}")
            if not input_file.is_file():
                raise InputValidationError(f"Input path is not a file: {input_file}")
            if stdout_sdf:
                from Auto3D.io.records import detect_input_format
                from Auto3D.io.sdf import open_sdf

                if detect_input_format(input_file) != "sdf":
                    raise FileFormatError(
                        f"Expected an '.sdf' input file, got {input_file.suffix!r} for {input_file}."
                    )
                with open_sdf(input_file, remove_hs=False) as supplier:
                    workflow_input = list(supplier)
            else:
                workflow_input = input_file

        from Auto3D.api.tautomers import select_tautomers

        result = select_tautomers(
            workflow_input,
            top_k=top_k,
            window_kcal_mol=window,
            basis=basis.value,
            output=effective_output,
            overwrite=force,
        )

        exit_code = exit_code_for_workflow(result.n_molecules, len(result.failures))

        if stdout_sdf:
            write_mols_to_stdout_sdf(result.to_mols())
        elif json_output:
            emit_json(
                {
                    "command": "tautomers select",
                    "success": exit_code == 0,
                    "exit_code": exit_code,
                    **result.to_dict(),
                }
            )
            ctx.json_emitted = True
        elif not quiet:
            print_tautomer_summary(result, verbose=verbose)

        if exit_code != 0:
            raise SystemExit(exit_code)


def tautomers_enumerate_command(
    input_file: OptionalInputFile = None,
    smiles: Annotated[
        list[str] | None,
        typer.Option(
            "-s",
            "--smiles",
            help="Inline SMILES string to enumerate (repeatable; alternative to INPUT_FILE).",
            rich_help_panel="Input & Output",
        ),
    ] = None,
    tautomer_backend: Annotated[
        str,
        typer.Option(
            "--tautomer-backend",
            autocompletion=tautomer_backend_autocomplete,
            help="Tautomer enumeration backend.",
            rich_help_panel="Tautomers",
        ),
    ] = "rdkit",
    output: Annotated[
        Path | None,
        typer.Option(
            "-o",
            "--output",
            help="Output .smi file path, or '-' for plain SMILES on stdout.",
            rich_help_panel="Input & Output",
        ),
    ] = None,
    force: ForceOption = False,
    json_output: JsonOption = False,
    verbose: VerboseOption = False,
    quiet: QuietOption = False,
) -> None:
    """Enumerate 2D tautomers without 3D embedding or loading PyTorch."""
    with run_cli_command(
        "tautomers enumerate",
        verbose=verbose,
        quiet=quiet,
        json_output=json_output,
    ) as ctx:
        stdout_smi = is_stdio_path(output)
        if stdout_smi and json_output:
            raise ConfigurationError("Cannot combine '--output -' with '--json'.")

        has_file = input_file is not None
        has_smiles = bool(smiles)
        if has_file and has_smiles:
            raise InputValidationError("Provide either INPUT_FILE or -s/--smiles, not both.")
        if not has_file and not has_smiles:
            raise InputValidationError(
                "Provide an INPUT_FILE (.smi/.sdf or '-' for stdin) or -s/--smiles."
            )

        workflow_input: Any
        if has_smiles:
            assert smiles is not None
            workflow_input = list(smiles)
        elif is_stdio_path(input_file):
            workflow_input = read_stdin_input("auto")
        else:
            assert input_file is not None
            if not input_file.exists():
                raise InputValidationError(f"Input file does not exist: {input_file}")
            if not input_file.is_file():
                raise InputValidationError(f"Input path is not a file: {input_file}")
            workflow_input = input_file

        if output is not None and not stdout_smi:
            from Auto3D.foundation.fs import check_output_not_input, check_output_overwrite

            if isinstance(workflow_input, Path):
                check_output_not_input(workflow_input, output)
            check_output_overwrite(output, overwrite=force)

        from rdkit import Chem

        from Auto3D.api.tautomers import enumerate_tautomers

        records = enumerate_tautomers(workflow_input, backend=tautomer_backend)
        rows = [(str(Chem.MolToSmiles(rec.mol)), rec.name) for rec in records]

        written_path: Path | None = None
        if output is not None and not stdout_smi:
            from Auto3D.io.smi import write_smi_records

            written_path = write_smi_records(output, rows)

        if stdout_smi:
            stream = document_stream()
            for smi_str, name in rows:
                stream.write(f"{smi_str} {name}\n")
            stream.flush()
        elif json_output:
            emit_json(
                {
                    "command": "tautomers enumerate",
                    "success": True,
                    "backend": tautomer_backend,
                    "n_tautomers": len(rows),
                    "output_path": str(written_path) if written_path is not None else None,
                    "tautomers": [{"name": name, "smiles": smi_str} for smi_str, name in rows],
                }
            )
            ctx.json_emitted = True
        elif not quiet:
            if written_path is not None:
                print_success(f"Wrote {len(rows)} tautomer(s) to {written_path}")
            else:
                table = Table(title=f"Enumerated Tautomers ({len(rows)})", show_header=True)
                table.add_column("#", justify="right", style="dim")
                table.add_column("Tautomer ID", style="cyan")
                table.add_column("SMILES")
                for idx, (smi_str, name) in enumerate(rows, start=1):
                    table.add_row(str(idx), escape_markup(name), escape_markup(smi_str))
                console.print(table)
