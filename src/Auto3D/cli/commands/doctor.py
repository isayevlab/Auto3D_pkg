"""Zero-torch, zero-RDKit environment and installation diagnostics (auto3d doctor)."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import os
import platform
import shutil
import subprocess
import sys
from typing import Any, Final

from rich.markup import escape as escape_markup
from rich.panel import Panel
from rich.table import Table

from Auto3D.cli._runtime import run_cli_command
from Auto3D.cli.commands.plugins import ENTRY_POINT_GROUPS, collect_plugin_inventory
from Auto3D.cli.options import JsonOption, QuietOption, VerboseOption
from Auto3D.cli.output import console, emit_json

_PACKAGE_SPECS: Final[tuple[tuple[str, str, str, bool], ...]] = (
    # (import_name, dist_name, install_hint, required)
    ("torch", "torch", "pip install torch", True),
    ("rdkit", "rdkit", "pip install rdkit", True),
    ("numpy", "numpy", "pip install numpy", True),
    ("aimnet", "aimnet", "pip install aimnet", False),
    ("torchani", "torchani", "pip install 'Auto3D[ani]'", False),
    ("ase", "ase", "pip install 'Auto3D[ase]'", False),
    ("openeye", "openeye-toolkits", "conda install -c openeye openeye-toolkits", False),
    ("textual", "textual", "pip install 'Auto3D[tui]'", False),
    ("pydantic", "pydantic", "pip install pydantic", True),
    ("typer", "typer", "pip install typer", True),
    ("rich", "rich", "pip install rich", True),
    ("yaml", "PyYAML", "pip install pyyaml", True),
)

_ENV_VARS: Final[tuple[str, ...]] = (
    "CUDA_VISIBLE_DEVICES",
    "AIMNET_CACHE_DIR",
    "TORCHANI_DATA_DIR",
    "AUTO3D_PROGRESS",
    "AUTO3D_OFFLINE",
    "NO_COLOR",
    "FORCE_COLOR",
)


def _probe_gpus_zero_cuda() -> list[dict[str, Any]]:
    """Query GPU inventory via nvidia-smi + NvidiaSmiGpuProbe without initializing CUDA."""
    from Auto3D.orchestration.resources import NvidiaSmiGpuProbe, _translate_cuda_visible_device

    exe = shutil.which("nvidia-smi")
    if exe is None:
        return []

    probe = NvidiaSmiGpuProbe()
    gpus: list[dict[str, Any]] = []
    if os.environ.get("CUDA_VISIBLE_DEVICES") is not None:
        visible_idx = 0
        while True:
            smi_id = _translate_cuda_visible_device(visible_idx)
            if smi_id is None:
                break
            try:
                proc = subprocess.run(
                    [
                        exe,
                        "-i",
                        smi_id,
                        "--query-gpu=index,name,memory.total,memory.free",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=True,
                )
                lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()]
                if lines:
                    parts = [p.strip() for p in lines[0].split(",")]
                    if len(parts) >= 4:
                        free_gb = probe.free_memory_gb(visible_idx)
                        gpus.append(
                            {
                                "index": parts[0],
                                "name": parts[1],
                                "memory_total_mib": parts[2],
                                "memory_free_mib": parts[3],
                                "probe_free_gb": free_gb,
                            }
                        )
            except (OSError, subprocess.SubprocessError):
                free_gb = probe.free_memory_gb(visible_idx)
                if free_gb is not None:
                    gpus.append(
                        {
                            "index": smi_id,
                            "name": "NVIDIA GPU",
                            "memory_total_mib": None,
                            "memory_free_mib": None,
                            "probe_free_gb": free_gb,
                        }
                    )
            visible_idx += 1
        return gpus

    try:
        proc = subprocess.run(
            [
                exe,
                "--query-gpu=index,name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        for visible_idx, line in enumerate(proc.stdout.strip().splitlines()):
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 4:
                continue
            free_gb = probe.free_memory_gb(visible_idx)
            gpus.append(
                {
                    "index": parts[0],
                    "name": parts[1],
                    "memory_total_mib": parts[2],
                    "memory_free_mib": parts[3],
                    "probe_free_gb": free_gb,
                }
            )
    except (OSError, subprocess.SubprocessError):
        gpu0 = probe.free_memory_gb(0)
        if gpu0 is not None:
            gpus.append(
                {
                    "index": "0",
                    "name": "NVIDIA GPU",
                    "memory_total_mib": None,
                    "memory_free_mib": None,
                    "probe_free_gb": gpu0,
                }
            )
    return gpus


def _inspect_package(
    import_name: str, dist_name: str, install_hint: str, required: bool
) -> dict[str, Any]:
    installed = False
    try:
        installed = importlib.util.find_spec(import_name) is not None
    except (ImportError, ValueError):
        installed = False

    version: str | None = None
    if installed:
        for candidate in (dist_name, import_name):
            try:
                version = importlib.metadata.version(candidate)
                break
            except importlib.metadata.PackageNotFoundError:
                continue

    return {
        "package": import_name,
        "distribution": dist_name,
        "installed": installed,
        "version": version,
        "required": required,
        "install_hint": install_hint,
    }


def _collect_doctor_report() -> dict[str, Any]:
    import Auto3D
    from Auto3D.api.potentials import list_potentials
    from Auto3D.orchestration.resources import SystemCpuMemoryProbe

    ram_gb, ram_source = SystemCpuMemoryProbe().available_gb()
    gpus = _probe_gpus_zero_cuda()
    packages = [_inspect_package(*spec) for spec in _PACKAGE_SPECS]

    potentials_cache: list[dict[str, Any]] = []
    for spec in list_potentials(include_unavailable=True):
        cache = spec.cache_status()
        available = spec.dependency is None or spec.dependency.is_available()
        potentials_cache.append(
            {
                "name": spec.name,
                "available": available,
                **cache.to_dict(),
            }
        )

    all_plugins = collect_plugin_inventory()
    plugin_counts: dict[str, int] = dict.fromkeys(ENTRY_POINT_GROUPS, 0)
    for row in all_plugins:
        kind = str(row["kind"])
        plugin_counts[kind] = plugin_counts.get(kind, 0) + 1

    env_vars = {var: os.environ.get(var) for var in _ENV_VARS}

    return {
        "auto3d_version": str(Auto3D.__version__),
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "memory_gb": ram_gb,
        "memory_source": ram_source,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpus": gpus,
        "packages": packages,
        "potentials": potentials_cache,
        "plugin_counts": plugin_counts,
        "environment": env_vars,
    }


def doctor_command(
    json_output: JsonOption = False,
    quiet: QuietOption = False,
    verbose: VerboseOption = False,
) -> None:
    """Inspect Auto3D environment, hardware, packages, weight cache, and plugins (zero torch/RDKit)."""
    with run_cli_command(
        "doctor",
        verbose=verbose,
        quiet=quiet,
        json_output=json_output,
    ) as ctx:
        report = _collect_doctor_report()

        if json_output:
            emit_json({"command": "doctor", "success": True, **report})
            ctx.json_emitted = True
            return

        if quiet:
            return

        # 1. Environment & Hardware panel
        env_grid = Table.grid(padding=(0, 2))
        env_grid.add_column(style="bold")
        env_grid.add_column()
        env_grid.add_row("Auto3D:", f"[cyan]{escape_markup(report['auto3d_version'])}[/cyan]")
        env_grid.add_row(
            "Python:",
            f"{escape_markup(report['python_version'])} "
            f"[dim]({escape_markup(report['python_executable'])})[/dim]",
        )
        env_grid.add_row("Platform:", escape_markup(report["platform"]))
        env_grid.add_row(
            "CPU / RAM:",
            f"{report['cpu_count'] or '?'} core(s)  |  "
            f"{report['memory_gb']} GB ({escape_markup(report['memory_source'])})",
        )
        cuda_vis = report["cuda_visible_devices"]
        env_grid.add_row(
            "CUDA_VISIBLE_DEVICES:",
            escape_markup(cuda_vis) if cuda_vis is not None else "[dim]<unset>[/dim]",
        )
        gpus = report["gpus"]
        if gpus:
            for gpu in gpus:
                mem_txt = (
                    f"{gpu['memory_free_mib']} / {gpu['memory_total_mib']} MiB free"
                    if gpu["memory_total_mib"] is not None
                    else f"~{gpu['probe_free_gb']} GB free"
                )
                env_grid.add_row(
                    f"GPU {escape_markup(str(gpu['index']))}:",
                    f"[green]{escape_markup(str(gpu['name']))}[/green] ({escape_markup(mem_txt)})",
                )
        else:
            env_grid.add_row("GPUs:", "[dim]None detected via nvidia-smi (CPU mode)[/dim]")

        console.print(
            Panel(
                env_grid,
                title="[bold]Auto3D Environment & Hardware[/bold]",
                border_style="blue",
                padding=(0, 1),
            )
        )

        # 2. Packages table
        pkg_table = Table(title="Packages & Optional Extras", show_header=True)
        pkg_table.add_column("Package", style="cyan")
        pkg_table.add_column("Role")
        pkg_table.add_column("Status")
        pkg_table.add_column("Version / Hint")
        for pkg in report["packages"]:
            role = "core" if pkg["required"] else "optional"
            if pkg["installed"]:
                status = "[green]installed[/green]"
                detail = f"v{pkg['version']}" if pkg["version"] else "installed"
            elif pkg["required"]:
                status = "[red]missing[/red]"
                detail = pkg["install_hint"]
            else:
                status = "[dim]not installed[/dim]"
                detail = f"[dim]{escape_markup(pkg['install_hint'])}[/dim]"
            pkg_table.add_row(
                escape_markup(str(pkg["package"])),
                role,
                status,
                detail if pkg["installed"] or not pkg["required"] else escape_markup(str(detail)),
            )
        console.print(pkg_table)

        # 3. Featured potentials cache table
        pot_table = Table(title="Featured Potential Cache Status", show_header=True)
        pot_table.add_column("Potential", style="cyan")
        pot_table.add_column("Backend")
        pot_table.add_column("Cache")
        pot_table.add_column("Detail", style="dim")
        for pot in report["potentials"]:
            backend_cell = (
                "[green]available[/green]" if pot["available"] else "[yellow]missing dep[/yellow]"
            )
            if pot["cached"] is True:
                cache_cell = "[green]ready[/green]"
            elif pot["cached"] is False:
                cache_cell = "[yellow]not cached[/yellow]"
            else:
                cache_cell = "[dim]unknown[/dim]"
            pot_table.add_row(
                escape_markup(str(pot["name"])),
                backend_cell,
                cache_cell,
                escape_markup(str(pot["detail"])),
            )
        console.print(pot_table)

        # 4. Registries & env summary
        reg_summary = "  |  ".join(
            f"{kind}: {count}" for kind, count in report["plugin_counts"].items()
        )
        env_set = [f"{k}={v}" for k, v in report["environment"].items() if v is not None]
        footer_lines = [
            f"[bold]Registries:[/bold] {escape_markup(reg_summary)}",
            f"[bold]Active Env:[/bold] {escape_markup(', '.join(env_set)) if env_set else '[dim]none set[/dim]'}",
        ]
        console.print(
            Panel(
                "\n".join(footer_lines),
                title="[bold]Plugins & Environment Variables[/bold]",
                border_style="cyan",
                padding=(0, 1),
            )
        )
