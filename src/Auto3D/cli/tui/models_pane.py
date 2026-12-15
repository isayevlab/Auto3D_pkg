"""Potentials registry, live 18-column Periodic Table, plugins, and zero-CUDA hardware pane.

Zero top-level ``torch``, ``rdkit``, or ``ase`` imports; ``test_potential`` (which loads PyTorch)
is imported lazily only when the user clicks "Run CH₄ Smoke Test".
"""

from __future__ import annotations

import importlib.metadata
import os
import platform
import shutil
import subprocess
from collections.abc import Callable
from typing import Any

from rich.markup import escape as escape_markup
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from textual import on, work
from textual.app import ComposeResult
from textual.containers import Container, Horizontal, Vertical, VerticalScroll
from textual.dom import NoActiveAppError
from textual.message import Message
from textual.widgets import Button, DataTable, Static
from textual.worker import NoActiveWorker, get_current_worker

from Auto3D.api.potentials import list_potentials
from Auto3D.cli.commands.plugins import ENTRY_POINT_GROUPS, collect_plugin_inventory
from Auto3D.cli.output import format_duration
from Auto3D.cli.periodic_table import format_element_summary, render_periodic_table
from Auto3D.engines.potentials.registry import potential_cache_status
from Auto3D.engines.potentials.spec import CacheStatus, PotentialSpec, format_elements
from Auto3D.foundation.events import AdvisoryEvent
from Auto3D.orchestration.resources import (
    CpuMemoryProbe,
    GpuProbe,
    NvidiaSmiGpuProbe,
    SystemCpuMemoryProbe,
    _translate_cuda_visible_device,
)


def _dependency_status(spec: PotentialSpec) -> tuple[bool, str]:
    dep = spec.dependency
    if dep is None:
        return True, "built-in"
    if not dep.is_available():
        return False, f"missing ({dep.package})"
    try:
        ver = importlib.metadata.version(dep.package)
        return True, f"v{ver}"
    except importlib.metadata.PackageNotFoundError:
        return True, "installed"


def _cache_cell(cache: CacheStatus) -> Text:
    if cache.cached is True:
        label = "bundled" if "bundled" in cache.detail.lower() else "cached"
        return Text(label, style="green")
    if cache.cached is False:
        return Text("not cached", style="yellow")
    return Text(cache.detail or "unknown", style="dim")


def _compact_elements(spec: PotentialSpec) -> str:
    elems = spec.capabilities.elements
    if elems is None:
        return "Model-defined"
    if len(elems) <= 7:
        return format_elements(elems)
    return f"{len(elems)} ({format_elements(sorted(elems)[:5])}, ...)"


def _auto3d_version() -> str:
    import Auto3D

    return str(Auto3D.__version__)


def _probe_gpus(gpu_probe: GpuProbe, *, custom_probe: bool) -> list[dict[str, Any]]:
    """Query GPU inventory via injected ``gpu_probe`` (or ``nvidia-smi``) without touching CUDA."""
    gpus: list[dict[str, Any]] = []

    if not custom_probe:
        exe = shutil.which("nvidia-smi")
        if exe is not None:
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
                            timeout=5,
                            check=True,
                        )
                        lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()]
                        if lines:
                            parts = [p.strip() for p in lines[0].split(",")]
                            if len(parts) >= 4:
                                free_gb = gpu_probe.free_memory_gb(visible_idx)
                                gpus.append(
                                    {
                                        "index": parts[0],
                                        "name": parts[1],
                                        "memory_total_mib": parts[2],
                                        "memory_free_mib": parts[3],
                                        "free_gb": free_gb,
                                    }
                                )
                    except (OSError, subprocess.SubprocessError):
                        free_gb = gpu_probe.free_memory_gb(visible_idx)
                        if free_gb is not None:
                            gpus.append(
                                {
                                    "index": smi_id,
                                    "name": f"GPU {smi_id}",
                                    "memory_total_mib": None,
                                    "memory_free_mib": None,
                                    "free_gb": free_gb,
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
                    timeout=5,
                    check=True,
                )
                for visible_idx, line in enumerate(proc.stdout.strip().splitlines()):
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) < 4:
                        continue
                    free_gb = gpu_probe.free_memory_gb(visible_idx)
                    gpus.append(
                        {
                            "index": parts[0],
                            "name": parts[1],
                            "memory_total_mib": parts[2],
                            "memory_free_mib": parts[3],
                            "free_gb": free_gb,
                        }
                    )
                if gpus:
                    return gpus
            except (OSError, subprocess.SubprocessError):
                pass

    # Hermetic probe path for injected GpuProbe (or fallback when nvidia-smi table is unavailable)
    for idx in range(16):
        free_gb = gpu_probe.free_memory_gb(idx)
        if free_gb is None:
            break
        gpus.append(
            {
                "index": str(idx),
                "name": f"GPU {idx}",
                "memory_total_mib": None,
                "memory_free_mib": None,
                "free_gb": free_gb,
            }
        )
    return gpus


class ModelsHardwarePane(Container):
    """Registered potentials browser, 18-column Periodic Table, plugins, and hardware card."""

    class DiagnosticMessage(Message):
        """Bubble a structured advisory to the parent app's Logs pane."""

        def __init__(self, event: AdvisoryEvent) -> None:
            super().__init__()
            self.event = event

    def __init__(
        self,
        *,
        gpu_probe: GpuProbe | None = None,
        cpu_probe: CpuMemoryProbe | None = None,
        id: str | None = None,
    ) -> None:
        super().__init__(id=id)
        self._custom_gpu_probe: bool = gpu_probe is not None
        self._gpu_probe: GpuProbe = NvidiaSmiGpuProbe() if gpu_probe is None else gpu_probe
        self._cpu_probe: CpuMemoryProbe = SystemCpuMemoryProbe() if cpu_probe is None else cpu_probe
        self._specs: list[PotentialSpec] = []
        self._selected_index: int = 0
        self._populating: bool = False
        self._busy: bool = False
        self._last_ptable_potential: str = ""
        self._last_hardware_snapshot: dict[str, Any] = {}
        self._hw_probe_cached: bool = False

    @property
    def selected_spec(self) -> PotentialSpec | None:
        """Return the currently highlighted :class:`PotentialSpec`, or ``None``."""
        if not self._specs:
            return None
        idx = max(0, min(self._selected_index, len(self._specs) - 1))
        return self._specs[idx]

    @property
    def last_periodic_table_potential(self) -> str:
        """Return the potential name last rendered in the Periodic Table widget."""
        return self._last_ptable_potential

    @property
    def last_hardware_snapshot(self) -> dict[str, Any]:
        """Return the latest zero-CUDA hardware probe snapshot dictionary."""
        return dict(self._last_hardware_snapshot)

    def compose(self) -> ComposeResult:
        with Horizontal(id="models-body"):
            with Vertical(id="models-left"):
                yield Static("Registered Potentials", classes="section-title")
                with Container(id="models-potentials-box"):
                    yield DataTable(id="models-potentials-table", cursor_type="row")
                yield Static("", id="models-selected-info")
                yield Static("Registered Plugins (5 Registries)", classes="section-title")
                with VerticalScroll(id="models-plugins-scroll", classes="card-grow"):
                    yield Static("", id="models-plugins-view")

            with Vertical(id="models-right"):
                with VerticalScroll(id="models-ptable-scroll"):
                    yield Static("", id="models-periodic-table")

                with VerticalScroll(id="models-hw-scroll", classes="card-grow"):
                    yield Static("", id="models-hardware-card")

                with Horizontal(id="models-actions-row"):
                    yield Button("Fetch Weights", variant="primary", id="models-fetch-btn")
                    yield Button("Run CH₄ Smoke Test", variant="default", id="models-test-btn")
                    yield Button("Refresh", id="models-refresh-btn")

                yield Static(
                    "[dim]Select a potential to inspect element coverage, cache readiness, or run a CH₄ test.[/dim]",
                    id="models-action-status",
                )

    def on_mount(self) -> None:
        table = self.query_one("#models-potentials-table", DataTable)
        table.add_columns("Potential", "Elements", "Chg", "Spin", "FP64", "Hessian", "Dep", "Cache")
        self.refresh_all()

    def _emit_advisory(self, level: str, message: str) -> None:
        self.post_message(
            self.DiagnosticMessage(
                AdvisoryEvent(level=level, message=message, source="Auto3D.tui.models")
            )
        )

    def refresh_all(self) -> None:
        """Reload potentials table, plugins summary, Periodic Table, and hardware probe card."""
        self._load_potentials_table()
        self._render_plugins_summary()
        self._render_selected_potential()
        self._render_hardware_card(refresh_probe=True)

    def select_potential(self, name: str) -> bool:
        """Highlight potential ``name`` in the table and update Periodic Table + cache views."""
        target = name.strip().casefold()
        for idx, spec in enumerate(self._specs):
            if spec.name.casefold() == target or any(a.casefold() == target for a in spec.aliases):
                self._selected_index = idx
                table = self.query_one("#models-potentials-table", DataTable)
                table.move_cursor(row=idx)
                self._render_selected_potential()
                self._render_hardware_card(refresh_probe=False)
                return True
        return False

    def _load_potentials_table(self) -> None:
        selected_name = self.selected_spec.name if self.selected_spec is not None else None
        self._specs = list(list_potentials(include_unavailable=True))

        table = self.query_one("#models-potentials-table", DataTable)
        self._populating = True
        try:
            table.clear(columns=False)
            for idx, spec in enumerate(self._specs):
                available, dep_label = _dependency_status(spec)
                cache = potential_cache_status(spec.name)
                dep_cell = Text(dep_label, style="green" if available else "yellow")
                table.add_row(
                    Text(spec.name, style="bold cyan"),
                    Text(_compact_elements(spec)),
                    Text("yes" if spec.capabilities.supports_charge else "no"),
                    Text("yes" if spec.capabilities.supports_spin else "no"),
                    Text("yes" if spec.capabilities.supports_fp64 else "no"),
                    Text("analytic" if spec.capabilities.has_analytic_hessian else "autograd"),
                    dep_cell,
                    _cache_cell(cache),
                    key=f"pot-{idx}-{spec.name}",
                )
        finally:
            self._populating = False

        if selected_name is not None:
            for idx, spec in enumerate(self._specs):
                if spec.name == selected_name:
                    self._selected_index = idx
                    break
        elif self._specs:
            self._selected_index = 0

    def _render_selected_potential(self) -> None:
        spec = self.selected_spec
        info_widget = self.query_one("#models-selected-info", Static)
        ptable_widget = self.query_one("#models-periodic-table", Static)

        if spec is None:
            info_widget.update("[dim]No potentials registered.[/dim]")
            ptable_widget.update("[dim]No potential selected.[/dim]")
            self._last_ptable_potential = ""
            return

        available, dep_label = _dependency_status(spec)
        cache = potential_cache_status(spec.name)
        aliases_txt = f"  ·  Aliases: {', '.join(spec.aliases)}" if spec.aliases else ""
        info_lines = [
            f"[bold cyan]{escape_markup(spec.display.title)}[/bold cyan] "
            f"[dim]({escape_markup(spec.name)}{escape_markup(aliases_txt)})[/dim]",
            escape_markup(spec.display.description),
            f"[bold]Elements:[/bold] {escape_markup(format_element_summary(spec.capabilities.elements))}  |  "
            f"[bold]Networks/step:[/bold] {escape_markup(spec.display.networks_per_step)}",
            f"[bold]Dependency:[/bold] "
            f"{'[green]' if available else '[yellow]'}{escape_markup(dep_label)}"
            f"{'[/green]' if available else '[/yellow]'}  |  "
            f"[bold]Cache:[/bold] {escape_markup(cache.detail or 'unknown')}",
        ]
        if spec.display.accuracy:
            info_lines.append(f"[bold]Accuracy:[/bold] {escape_markup(spec.display.accuracy)}")
        info_widget.update("\n".join(info_lines))

        self._last_ptable_potential = spec.name
        if spec.capabilities.elements is not None:
            ptable_widget.update(
                render_periodic_table(
                    spec.capabilities.elements,
                    title=f"{spec.name} Element Coverage",
                )
            )
        else:
            ptable_widget.update(
                Panel(
                    Text(
                        "Element coverage is model-defined for this custom potential.", style="dim"
                    ),
                    title=f"[bold]{escape_markup(spec.name)} Element Coverage[/bold]",
                    border_style="cyan",
                )
            )

    def _render_plugins_summary(self) -> None:
        rows = collect_plugin_inventory()
        grouped: dict[str, list[dict[str, Any]]] = {kind: [] for kind in ENTRY_POINT_GROUPS}
        for row in rows:
            grouped.setdefault(str(row["kind"]), []).append(row)

        table = Table(show_header=True, header_style="bold", box=None, expand=True, pad_edge=False)
        table.add_column("Registry", style="bold cyan", no_wrap=True)
        table.add_column("Group", style="dim", no_wrap=True)
        table.add_column("Count", justify="right", no_wrap=True)
        table.add_column("Entries")

        for kind, ep_group in ENTRY_POINT_GROUPS.items():
            items = grouped.get(kind, [])
            names = ", ".join(
                f"{item['name']}" + ("" if item["source"] == "built-in" else f" [{item['source']}]")
                for item in items
            )
            table.add_row(
                Text(kind),
                Text(ep_group),
                Text(str(len(items))),
                Text(names or "-", style="dim" if not names else ""),
            )

        self.query_one("#models-plugins-view", Static).update(table)

    def _probe_hardware_snapshot(self) -> dict[str, Any]:
        ram_gb, ram_source = self._cpu_probe.available_gb()
        gpus = _probe_gpus(self._gpu_probe, custom_probe=self._custom_gpu_probe)
        cpu_count = os.cpu_count()
        auto3d_ver = _auto3d_version()
        py_ver = platform.python_version()
        plat = platform.system() + " " + platform.machine()
        cuda_vis = os.environ.get("CUDA_VISIBLE_DEVICES")

        snapshot: dict[str, Any] = {
            "auto3d_version": auto3d_ver,
            "python_version": py_ver,
            "platform": plat,
            "cpu_count": cpu_count,
            "memory_gb": ram_gb,
            "memory_source": ram_source,
            "cuda_visible_devices": cuda_vis,
            "gpus": gpus,
        }
        self._last_hardware_snapshot = snapshot
        self._hw_probe_cached = True
        return snapshot

    def _render_hardware_card(self, *, refresh_probe: bool = False) -> None:
        snapshot = (
            self._probe_hardware_snapshot()
            if (refresh_probe or not self._hw_probe_cached)
            else self._last_hardware_snapshot
        )
        ram_gb = snapshot["memory_gb"]
        ram_source = str(snapshot["memory_source"])
        gpus = snapshot["gpus"]
        cpu_count = snapshot["cpu_count"]
        auto3d_ver = str(snapshot["auto3d_version"])
        py_ver = str(snapshot["python_version"])
        plat = str(snapshot["platform"])
        cuda_vis = snapshot.get("cuda_visible_devices")

        grid = Table.grid(padding=(0, 2))
        grid.add_column(style="bold", no_wrap=True)
        grid.add_column()
        grid.add_row(
            "Auto3D / Python:",
            f"[cyan]v{escape_markup(auto3d_ver)}[/cyan]  ·  Python {escape_markup(py_ver)} "
            f"[dim]({escape_markup(plat)})[/dim]",
        )
        grid.add_row(
            "CPU / Host RAM:",
            f"{cpu_count or '?'} core(s)  ·  [bold]{ram_gb} GB[/bold] "
            f"[dim]({escape_markup(ram_source)})[/dim]",
        )
        if gpus:
            for gpu in gpus:
                if gpu["memory_total_mib"] is not None:
                    vram_txt = f"{gpu['memory_free_mib']} / {gpu['memory_total_mib']} MiB free"
                else:
                    vram_txt = f"{gpu['free_gb']} GB free"
                grid.add_row(
                    f"GPU {escape_markup(str(gpu['index']))}:",
                    f"[green]{escape_markup(str(gpu['name']))}[/green] ({escape_markup(vram_txt)})",
                )
        else:
            grid.add_row("GPUs:", "[dim]None detected (CPU mode; zero-CUDA probe)[/dim]")

        if cuda_vis is not None:
            grid.add_row("CUDA_VISIBLE_DEVICES:", escape_markup(str(cuda_vis)))

        spec = self.selected_spec
        if spec is not None:
            cache = potential_cache_status(spec.name)
            cache_txt = (
                f"[green]{escape_markup(cache.detail or 'ready')}[/green]"
                if cache.cached is True
                else (
                    f"[yellow]{escape_markup(cache.detail or 'not cached')}[/yellow]"
                    if cache.cached is False
                    else f"[dim]{escape_markup(cache.detail or 'unknown')}[/dim]"
                )
            )
            grid.add_row(f"Cache ({escape_markup(spec.name)}):", cache_txt)
            if cache.path is not None:
                grid.add_row("Cache Path:", f"[dim]{escape_markup(str(cache.path))}[/dim]")

        self.query_one("#models-hardware-card", Static).update(
            Panel(
                grid,
                title="[bold]Hardware & Weight Cache (Zero-CUDA Probe)[/bold]",
                border_style="blue",
                padding=(0, 1),
            )
        )

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        if not self.is_mounted:
            return
        self.query_one("#models-fetch-btn", Button).disabled = busy
        self.query_one("#models-test-btn", Button).disabled = busy

    def _post_to_ui(self, fn: Callable[..., Any], *args: Any) -> bool:
        """Safely dispatch ``fn(*args)`` onto the UI thread from a background worker."""
        try:
            if get_current_worker().is_cancelled:
                return False
        except NoActiveWorker:
            pass
        if not self.is_mounted:
            return False
        try:
            self.app.call_from_thread(fn, *args)
            return True
        except (NoActiveAppError, RuntimeError):
            return False

    @work(thread=True, exclusive=True, group="models-io")
    def _fetch_weights_worker(self, potential_name: str) -> None:
        from Auto3D.api.potentials import fetch_potential

        delivered = False
        try:
            cache_status = fetch_potential(potential_name)
        except Exception as exc:
            delivered = self._post_to_ui(self._on_fetch_failed, potential_name, exc)
            return
        else:
            delivered = self._post_to_ui(self._on_fetch_done, potential_name, cache_status)
        finally:
            if not delivered:
                self._busy = False

    def _on_fetch_done(self, potential_name: str, status: CacheStatus) -> None:
        self._set_busy(False)
        if not self.is_mounted:
            return
        path_suffix = f" ({status.path})" if status.path is not None else ""
        if status.cached is False:
            msg = (
                f"Weights for {potential_name} are not locally cached: {status.detail}{path_suffix}"
            )
            self.query_one("#models-action-status", Static).update(
                f"[yellow]⚠ {escape_markup(msg)}[/yellow]"
            )
            self._emit_advisory("WARNING", msg)
        else:
            msg = f"Fetched {potential_name}: {status.detail}{path_suffix}"
            self.query_one("#models-action-status", Static).update(
                f"[green]✓ {escape_markup(msg)}[/green]"
            )
            self._emit_advisory("INFO", msg)
        self.refresh_all()

    def _on_fetch_failed(self, potential_name: str, exc: Exception) -> None:
        self._set_busy(False)
        if not self.is_mounted:
            return
        msg = f"Fetch failed for {potential_name}: {exc}"
        self.query_one("#models-action-status", Static).update(f"[red]✗ {escape_markup(msg)}[/red]")
        self._emit_advisory("ERROR", msg)

    @work(thread=True, exclusive=True, group="models-io")
    def _smoke_test_worker(self, potential_name: str) -> None:
        from Auto3D.api.potentials import test_potential

        delivered = False
        try:
            report = test_potential(potential_name)
        except Exception as exc:
            delivered = self._post_to_ui(self._on_smoke_failed, potential_name, exc)
            return
        else:
            delivered = self._post_to_ui(self._on_smoke_done, report)
        finally:
            if not delivered:
                self._busy = False

    def _on_smoke_done(self, report: dict[str, Any]) -> None:
        self._set_busy(False)
        if not self.is_mounted:
            return
        canon = str(report["canonical_name"])
        device = str(report["device"])
        dtype = str(report["dtype"])
        e_ha = float(report["energy_hartree"])
        e_ev = float(report["energy_ev"])
        fmax = float(report["max_force_ev_a"])
        elapsed = format_duration(float(report["elapsed_seconds"]))
        summary = (
            f"CH₄ smoke test passed for {canon} ({device}, {dtype}): "
            f"E={e_ha:.6f} Ha ({e_ev:.4f} eV), max|F|={fmax:.4f} eV/Å in {elapsed}"
        )
        self.query_one("#models-action-status", Static).update(
            f"[green]✓ {escape_markup(summary)}[/green]"
        )
        self._emit_advisory("INFO", summary)
        self.refresh_all()

    def _on_smoke_failed(self, potential_name: str, exc: Exception) -> None:
        self._set_busy(False)
        if not self.is_mounted:
            return
        msg = f"CH₄ smoke test failed for {potential_name}: {exc}"
        self.query_one("#models-action-status", Static).update(f"[red]✗ {escape_markup(msg)}[/red]")
        self._emit_advisory("ERROR", msg)

    # ======================== Event Handlers ========================

    @on(DataTable.RowHighlighted, "#models-potentials-table")
    def _on_potential_highlighted(self, event: DataTable.RowHighlighted) -> None:
        if self._populating:
            return
        if 0 <= event.cursor_row < len(self._specs):
            self._selected_index = event.cursor_row
            self._render_selected_potential()
            self._render_hardware_card(refresh_probe=False)

    @on(DataTable.RowSelected, "#models-potentials-table")
    def _on_potential_selected(self, event: DataTable.RowSelected) -> None:
        if self._populating:
            return
        if 0 <= event.cursor_row < len(self._specs):
            self._selected_index = event.cursor_row
            self._render_selected_potential()
            self._render_hardware_card(refresh_probe=False)

    @on(Button.Pressed, "#models-fetch-btn")
    def _on_fetch_pressed(self) -> None:
        spec = self.selected_spec
        if spec is None or self._busy:
            return
        self._set_busy(True)
        self.query_one("#models-action-status", Static).update(
            f"[cyan]Fetching weights for {escape_markup(spec.name)}...[/cyan]"
        )
        self._fetch_weights_worker(spec.name)

    @on(Button.Pressed, "#models-test-btn")
    def _on_test_pressed(self) -> None:
        spec = self.selected_spec
        if spec is None or self._busy:
            return
        self._set_busy(True)
        self.query_one("#models-action-status", Static).update(
            f"[cyan]Running CH₄ smoke test for {escape_markup(spec.name)}...[/cyan]"
        )
        self._smoke_test_worker(spec.name)

    @on(Button.Pressed, "#models-refresh-btn")
    def _on_refresh_pressed(self) -> None:
        self.refresh_all()
        self.query_one("#models-action-status", Static).update(
            "[dim]Refreshed potentials, cache status, and hardware probe.[/dim]"
        )


__all__ = ["ModelsHardwarePane"]
