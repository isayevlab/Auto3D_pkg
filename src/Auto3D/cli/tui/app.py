"""Main Textual workbench application (``Auto3DApp``) and ``launch_tui`` entrypoint.

Zero top-level ``torch``, ``rdkit``, or ``ase`` imports; all panes load heavy backends
lazily on user action or inside background worker threads.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any, Final

from textual import on
from textual.app import App, ComposeResult, SystemCommand
from textual.binding import Binding
from textual.screen import Screen
from textual.widgets import Footer, Header, Input, TabbedContent, TabPane

from Auto3D.cli.tui.inspector_pane import InspectorPane
from Auto3D.cli.tui.logs_pane import LogsDiagnosticsPane
from Auto3D.cli.tui.models_pane import ModelsHardwarePane
from Auto3D.cli.tui.run_pane import RunBuilderPane
from Auto3D.orchestration.resources import CpuMemoryProbe, GpuProbe

_RUN_SUFFIXES: Final[frozenset[str]] = frozenset(
    {".smi", ".smiles", ".yaml", ".yml", ".json", ".toml"}
)
_LOG_SUFFIXES: Final[frozenset[str]] = frozenset({".log", ".txt"})

TAB_INSPECTOR: Final[str] = "tab-inspector"
TAB_RUN: Final[str] = "tab-run"
TAB_MODELS: Final[str] = "tab-models"
TAB_LOGS: Final[str] = "tab-logs"


def _safe_is_dir(path: Path) -> bool:
    try:
        return path.is_dir()
    except OSError:
        return False


def _safe_is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


def _resolve_initial_tab(path: Path | None) -> str:
    """Route an initial CLI path to the most relevant workbench tab."""
    if path is None:
        return TAB_INSPECTOR
    if _safe_is_dir(path):
        if _safe_is_file(path / "Auto3D.log"):
            return TAB_LOGS
        return TAB_INSPECTOR
    suffix = path.suffix.casefold()
    if suffix == ".sdf":
        return TAB_INSPECTOR
    if suffix in _RUN_SUFFIXES:
        return TAB_RUN
    if suffix in _LOG_SUFFIXES:
        return TAB_LOGS
    return TAB_INSPECTOR


class Auto3DApp(App[None]):
    """Interactive Textual terminal workbench for Auto3D 4.0."""

    TITLE = "Auto3D"
    SUB_TITLE = "Interactive 3D Conformer Workbench"
    CSS_PATH = "theme.tcss"

    BINDINGS = [
        Binding("1", f"switch_tab('{TAB_INSPECTOR}')", "Inspector", show=True),
        Binding("2", f"switch_tab('{TAB_RUN}')", "Run Builder", show=True),
        Binding("3", f"switch_tab('{TAB_MODELS}')", "Models & HW", show=True),
        Binding("4", f"switch_tab('{TAB_LOGS}')", "Logs", show=True),
        Binding("h", "rotate_yaw_left", "Yaw-", show=False),
        Binding("l", "rotate_yaw_right", "Yaw+", show=False),
        Binding("k", "rotate_pitch_up", "Pitch+", show=False),
        Binding("j", "rotate_pitch_down", "Pitch-", show=False),
        Binding("H", "toggle_hydrogens", "Toggle H", show=False),
        Binding("e", "export_inspector", "Export", show=True),
        Binding("q", "quit_workbench", "Quit", show=True),
    ]

    def __init__(
        self,
        initial_path: Path | str | None = None,
        *,
        gpu_probe: GpuProbe | None = None,
        cpu_probe: CpuMemoryProbe | None = None,
    ) -> None:
        super().__init__()
        self._initial_path: Path | None = (
            Path(initial_path).expanduser() if initial_path is not None else None
        )
        self._initial_tab: str = _resolve_initial_tab(self._initial_path)
        self._gpu_probe: GpuProbe | None = gpu_probe
        self._cpu_probe: CpuMemoryProbe | None = cpu_probe

    @property
    def active_tab(self) -> str:
        """Return the ID of the currently active top-level tab."""
        return self.query_one("#main-tabs", TabbedContent).active

    @property
    def inspector_pane(self) -> InspectorPane:
        """Return the mounted :class:`InspectorPane`."""
        return self.query_one("#inspector-pane", InspectorPane)

    @property
    def run_pane(self) -> RunBuilderPane:
        """Return the mounted :class:`RunBuilderPane`."""
        return self.query_one("#run-pane", RunBuilderPane)

    @property
    def models_pane(self) -> ModelsHardwarePane:
        """Return the mounted :class:`ModelsHardwarePane`."""
        return self.query_one("#models-pane", ModelsHardwarePane)

    @property
    def logs_pane(self) -> LogsDiagnosticsPane:
        """Return the mounted :class:`LogsDiagnosticsPane`."""
        return self.query_one("#logs-pane", LogsDiagnosticsPane)

    def compose(self) -> ComposeResult:
        inspector_path = (
            self._initial_path
            if (
                self._initial_tab == TAB_INSPECTOR
                and self._initial_path is not None
                and _safe_is_file(self._initial_path)
            )
            else None
        )
        run_path = self._initial_path if self._initial_tab == TAB_RUN else None
        logs_path = self._initial_path if self._initial_tab == TAB_LOGS else None

        yield Header(show_clock=False)
        with TabbedContent(initial=self._initial_tab, id="main-tabs"):
            with TabPane("1 Inspector", id=TAB_INSPECTOR):
                yield InspectorPane(initial_path=inspector_path, id="inspector-pane")
            with TabPane("2 Run Builder", id=TAB_RUN):
                yield RunBuilderPane(initial_path=run_path, id="run-pane")
            with TabPane("3 Models & HW", id=TAB_MODELS):
                yield ModelsHardwarePane(
                    gpu_probe=self._gpu_probe,
                    cpu_probe=self._cpu_probe,
                    id="models-pane",
                )
            with TabPane("4 Logs", id=TAB_LOGS):
                yield LogsDiagnosticsPane(initial_path=logs_path, id="logs-pane")
        yield Footer()

    def on_mount(self) -> None:
        import Auto3D

        self.title = f"Auto3D {Auto3D.__version__}"
        if self._initial_path is not None:
            self.sub_title = self._initial_path.name or str(self._initial_path)

    def get_system_commands(self, screen: Screen[Any]) -> Iterable[SystemCommand]:
        yield from super().get_system_commands(screen)
        yield SystemCommand(
            "Inspector Tab",
            "Switch to the SDF Ensemble Inspector (1)",
            lambda: self.action_switch_tab(TAB_INSPECTOR),
        )
        yield SystemCommand(
            "Run Builder Tab",
            "Switch to the Auto3DConfig Run Builder (2)",
            lambda: self.action_switch_tab(TAB_RUN),
        )
        yield SystemCommand(
            "Models & Hardware Tab",
            "Switch to Potentials, Periodic Table & Hardware Probe (3)",
            lambda: self.action_switch_tab(TAB_MODELS),
        )
        yield SystemCommand(
            "Logs & Diagnostics Tab",
            "Switch to Live Advisories & Log Viewer (4)",
            lambda: self.action_switch_tab(TAB_LOGS),
        )
        yield SystemCommand(
            "Export Filtered SDF/CSV",
            "Open the Inspector export modal (e)",
            self.action_export_inspector,
        )
        yield SystemCommand(
            "Toggle Inspector E/G Basis",
            "Switch between Electronic (E) and Gibbs (G) energy basis",
            self._cmd_toggle_basis,
        )
        yield SystemCommand(
            "Reset 3D View",
            "Reset Inspector 3D structure rotation angles",
            self._cmd_reset_3d,
        )

    def _shortcuts_blocked(self) -> bool:
        return len(self.screen_stack) > 1 or isinstance(self.focused, Input)

    def _cmd_toggle_basis(self) -> None:
        self.inspector_pane.toggle_basis()

    def _cmd_reset_3d(self) -> None:
        self.inspector_pane.reset_3d_view()

    def _activate_tab(self, tab_id: str) -> None:
        tabs = self.query_one("#main-tabs", TabbedContent)
        if tabs.active == tab_id:
            return
        # Clear focus from widgets inside the outgoing TabPane so hiding it does not
        # bounce focus to a sibling inside the outgoing pane and revert TabbedContent.active.
        self.set_focus(None)
        tabs.active = tab_id

    def action_switch_tab(self, tab_id: str) -> None:
        if self._shortcuts_blocked():
            return
        self._activate_tab(tab_id)

    def action_rotate_yaw_left(self) -> None:
        if self._shortcuts_blocked() or self.active_tab != TAB_INSPECTOR:
            return
        self.inspector_pane.rotate_3d(delta_yaw=-15.0)

    def action_rotate_yaw_right(self) -> None:
        if self._shortcuts_blocked() or self.active_tab != TAB_INSPECTOR:
            return
        self.inspector_pane.rotate_3d(delta_yaw=15.0)

    def action_rotate_pitch_up(self) -> None:
        if self._shortcuts_blocked() or self.active_tab != TAB_INSPECTOR:
            return
        self.inspector_pane.rotate_3d(delta_pitch=15.0)

    def action_rotate_pitch_down(self) -> None:
        if self._shortcuts_blocked() or self.active_tab != TAB_INSPECTOR:
            return
        self.inspector_pane.rotate_3d(delta_pitch=-15.0)

    def action_toggle_hydrogens(self) -> None:
        if self._shortcuts_blocked() or self.active_tab != TAB_INSPECTOR:
            return
        self.inspector_pane.toggle_hydrogens()

    def action_export_inspector(self) -> None:
        if self._shortcuts_blocked() or self.active_tab != TAB_INSPECTOR:
            return
        self.inspector_pane.open_export_modal()

    def action_quit_workbench(self) -> None:
        if self._shortcuts_blocked():
            return
        self.exit()

    # ======================== Cross-Pane Message Routing ========================

    @on(RunBuilderPane.RunEventMessage)
    def _on_run_event_message(self, message: RunBuilderPane.RunEventMessage) -> None:
        self.logs_pane.append_event(message.event)

    @on(RunBuilderPane.OpenInInspectorMessage)
    def _on_open_in_inspector(self, message: RunBuilderPane.OpenInInspectorMessage) -> None:
        self._activate_tab(TAB_INSPECTOR)
        if message.output_path is not None and message.output_path.is_file():
            self.inspector_pane.load_path(message.output_path)
            self.sub_title = message.output_path.name
        elif message.molecules:
            self.inspector_pane.load_molecules(message.molecules, source_label="run output")
            self.sub_title = "run output"

    @on(ModelsHardwarePane.DiagnosticMessage)
    def _on_models_diagnostic(self, message: ModelsHardwarePane.DiagnosticMessage) -> None:
        self.logs_pane.append_advisory(message.event)

    @on(InspectorPane.DiagnosticMessage)
    def _on_inspector_diagnostic(self, message: InspectorPane.DiagnosticMessage) -> None:
        self.logs_pane.append_advisory(message.event)


def launch_tui(initial_path: Path | None = None) -> None:
    """Launch the Auto3D interactive Textual workbench."""
    Auto3DApp(initial_path=initial_path).run()


__all__ = [
    "Auto3DApp",
    "TAB_INSPECTOR",
    "TAB_LOGS",
    "TAB_MODELS",
    "TAB_RUN",
    "launch_tui",
]
