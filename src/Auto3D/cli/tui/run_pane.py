"""Interactive Auto3DConfig run builder, validator, CLI previewer, and live run launcher.

Zero top-level ``torch``, ``rdkit``, or ``ase`` imports; ``api.validation`` and
``api.conformers`` are imported lazily only when validating input or launching a run.
"""

from __future__ import annotations

import math
import shlex
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from rich.markup import escape as escape_markup
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from textual import on, work
from textual.app import ComposeResult
from textual.containers import Container, Horizontal, Vertical, VerticalScroll
from textual.dom import NoActiveAppError
from textual.message import Message
from textual.widgets import Button, Input, Label, Select, Static, Switch
from textual.worker import NoActiveWorker, get_current_worker

from Auto3D.cli.dashboard import RunDashboard
from Auto3D.cli.output import format_duration
from Auto3D.foundation.config import Auto3DConfig, Preset
from Auto3D.foundation.constants import DEFAULT_FORCE_TOL, DEFAULT_MAX_STEPS, DEFAULT_RMSD_TOL
from Auto3D.foundation.events import AdvisoryEvent, RunEvent
from Auto3D.foundation.exceptions import ConfigurationError

if TYPE_CHECKING:
    from rdkit import Chem

    from Auto3D.io.results import ConformerResult, ValidationResult

_CONFIG_SUFFIXES: Final[frozenset[str]] = frozenset({".yaml", ".yml", ".json", ".toml"})
_MOL_FILE_SUFFIXES: Final[frozenset[str]] = frozenset({".smi", ".smiles", ".sdf"})
_SELECT_NULL: Final[Any] = getattr(Select, "NULL", getattr(Select, "BLANK", None))


def _safe_is_file(path: Path) -> bool:
    """Return True if ``path`` refers to an existing file without raising ``OSError``."""
    try:
        return path.is_file()
    except OSError:
        return False


_DEFAULT_DEVICE_OPTIONS: Final[tuple[tuple[str, str], ...]] = (
    ("Auto (GPU if available)", "auto"),
    ("CPU", "cpu"),
    ("CUDA (auto GPU)", "cuda"),
    ("CUDA:0", "cuda:0"),
)


def _potential_select_options() -> list[tuple[str, str]]:
    from Auto3D.api.potentials import list_potentials

    options: list[tuple[str, str]] = []
    for spec in list_potentials(include_unavailable=True):
        available = spec.dependency is None or spec.dependency.is_available()
        label = spec.name if available else f"{spec.name} (missing dep)"
        options.append((label, spec.name))
    if not options:
        options.append(("aimnet2", "aimnet2"))
    return options


def _optimizer_select_options() -> list[tuple[str, str]]:
    from Auto3D.engines.batch_opt.steppers import STEPPER_REGISTRY

    options = [(entry.name, entry.name) for entry in STEPPER_REGISTRY.entries()]
    if not options:
        options.append(("fire", "fire"))
    return options


def _format_device_value(device: str | tuple[str, ...]) -> str:
    if isinstance(device, tuple):
        return ",".join(device)
    return device


def _parse_device_value(raw: str) -> str | tuple[str, ...]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if len(parts) > 1:
        return tuple(parts)
    return parts[0] if parts else "auto"


def _parse_strict_int(raw: str, field_name: str) -> int:
    text = raw.strip()
    if not text:
        raise ConfigurationError(f"{field_name} must not be empty.")
    try:
        return int(text)
    except ValueError as exc:
        raise ConfigurationError(f"{field_name} must be an integer, got {text!r}.") from exc


def _parse_finite_float(raw: str, field_name: str) -> float:
    text = raw.strip()
    if not text:
        raise ConfigurationError(f"{field_name} must not be empty.")
    try:
        value = float(text)
    except ValueError as exc:
        raise ConfigurationError(f"{field_name} must be a number, got {text!r}.") from exc
    if not math.isfinite(value):
        raise ConfigurationError(f"{field_name} must be finite, got {text!r}.")
    return value


class RunBuilderPane(Container):
    """Interactive ``Auto3DConfig`` form with live CLI preview, validation, and background run."""

    class RunEventMessage(Message):
        """Forward a live :data:`RunEvent` to the parent app (Logs pane)."""

        def __init__(self, event: RunEvent) -> None:
            super().__init__()
            self.event = event

    class OpenInInspectorMessage(Message):
        """Request opening a completed run output in the Inspector tab."""

        def __init__(
            self,
            *,
            output_path: Path | None,
            molecules: tuple[Chem.Mol, ...] | None = None,
        ) -> None:
            super().__init__()
            self.output_path = output_path
            self.molecules = molecules

    def __init__(
        self,
        initial_path: Path | None = None,
        *,
        id: str | None = None,
    ) -> None:
        super().__init__(id=id)
        self._initial_path: Path | None = initial_path
        self._base_config: Auto3DConfig = Auto3DConfig()
        self._potential_options: list[tuple[str, str]] = _potential_select_options()
        self._device_options: list[tuple[str, str]] = list(_DEFAULT_DEVICE_OPTIONS)
        self._optimizer_options: list[tuple[str, str]] = _optimizer_select_options()
        self._dashboard: RunDashboard | None = None
        self._job_running: bool = False
        self._last_result: ConformerResult | None = None
        self._last_validation: ValidationResult | None = None
        self._last_cli_preview: str = ""

    @property
    def last_cli_preview(self) -> str:
        """Return the latest rendered ``auto3d run ...`` CLI command string."""
        return self._last_cli_preview

    @property
    def last_validation(self) -> ValidationResult | None:
        """Return the latest :class:`ValidationResult` produced by the Validate button."""
        return self._last_validation

    @property
    def is_job_running(self) -> bool:
        """Return True while a background conformer run is in progress."""
        return self._job_running

    def compose(self) -> ComposeResult:
        default_pot = self._potential_options[0][1]
        for _, pot_val in self._potential_options:
            if pot_val == "aimnet2":
                default_pot = "aimnet2"
                break
        default_opt = self._optimizer_options[0][1]
        for _, opt_val in self._optimizer_options:
            if opt_val == "fire":
                default_opt = "fire"
                break

        with Horizontal(id="run-body"):
            with VerticalScroll(id="run-form-scroll"):
                yield Static("Presets & Config File", classes="section-title")
                with Horizontal(id="run-preset-row"):
                    yield Button("Quick", id="preset-quick")
                    yield Button("Balanced", id="preset-balanced")
                    yield Button("Thorough", id="preset-thorough")
                with Horizontal(classes="form-row"):
                    yield Label("Config File", classes="field-label")
                    yield Input(
                        placeholder="path/to/config.yaml (.yml/.json/.toml)",
                        id="run-config-path",
                    )
                    yield Button("Load", id="run-load-cfg-btn")
                    yield Button("Save YAML", id="run-save-cfg-btn")

                yield Static("Input & Validation", classes="section-title")
                with Horizontal(classes="form-row"):
                    yield Label("Input Mode", classes="field-label")
                    yield Select[str](
                        [
                            ("Auto (file or SMILES)", "auto"),
                            ("File Path (.smi/.sdf)", "file"),
                            ("Inline SMILES", "smiles"),
                        ],
                        value="auto",
                        allow_blank=False,
                        id="run-input-mode",
                    )
                with Horizontal(classes="form-row"):
                    yield Label("Input / SMILES", classes="field-label")
                    yield Input(
                        placeholder="molecules.smi / .sdf  OR  CCO",
                        id="run-input",
                    )
                    yield Button("Validate", id="run-validate-btn")
                yield Static(
                    "[dim]Click Validate to check syntax, elements, charge, and spin against the selected potential.[/dim]",
                    id="run-validation-badge",
                )

                yield Static("Potential & Compute", classes="section-title")
                with Horizontal(classes="form-row"):
                    yield Label("Potential", classes="field-label")
                    yield Select[str](
                        self._potential_options,
                        value=default_pot,
                        allow_blank=False,
                        id="run-potential-select",
                    )
                with Horizontal(classes="form-row"):
                    yield Label("Device", classes="field-label")
                    yield Select[str](
                        self._device_options,
                        value="auto",
                        allow_blank=False,
                        id="run-device-select",
                    )

                yield Static("Conformer Selection", classes="section-title")
                with Horizontal(classes="form-row"):
                    yield Label("Selection Mode", classes="field-label")
                    yield Select[str](
                        [
                            ("Top-K Conformers", "top_k"),
                            ("Energy Window (kcal/mol)", "window"),
                        ],
                        value="top_k",
                        allow_blank=False,
                        id="run-selection-mode",
                    )
                with Horizontal(classes="form-row"):
                    yield Label("Top-K / Window", classes="field-label")
                    yield Input(value="1", placeholder="1 or 5.0", id="run-selection-value")
                with Horizontal(classes="form-row"):
                    yield Label("RMSD Tol (Å)", classes="field-label")
                    yield Input(value=f"{DEFAULT_RMSD_TOL:g}", id="run-rmsd-tol")

                yield Static("Optimization", classes="section-title")
                with Horizontal(classes="form-row"):
                    yield Label("Optimizer", classes="field-label")
                    yield Select[str](
                        self._optimizer_options,
                        value=default_opt,
                        allow_blank=False,
                        id="run-optimizer-select",
                    )
                with Horizontal(classes="form-row"):
                    yield Label("Force Tol (eV/Å)", classes="field-label")
                    yield Input(value=f"{DEFAULT_FORCE_TOL:g}", id="run-force-tol")
                with Horizontal(classes="form-row"):
                    yield Label("Max Steps", classes="field-label")
                    yield Input(value=str(DEFAULT_MAX_STEPS), id="run-max-steps")

                yield Static("Isomers, Tautomers & Output", classes="section-title")
                with Horizontal(id="run-switches-row"):
                    yield Label("Enum Stereo:", classes="inline-label")
                    yield Switch(value=True, id="run-stereo-switch")
                    yield Label("Enum Tautomers:", classes="inline-label")
                    yield Switch(value=False, id="run-tautomers-switch")
                with Horizontal(classes="form-row"):
                    yield Label("Max Conformers", classes="field-label")
                    yield Input(value="", placeholder="auto", id="run-max-confs")
                with Horizontal(classes="form-row"):
                    yield Label("Output SDF", classes="field-label")
                    yield Input(
                        value="", placeholder="auto (derived from input)", id="run-output-path"
                    )
                    yield Label("Force:", classes="inline-label")
                    yield Switch(value=False, id="run-overwrite-switch")

            with Vertical(id="run-right"):
                with Vertical(classes="card"):
                    yield Static("Config Validation", classes="section-title")
                    yield Static("", id="run-config-status")

                with Vertical(classes="card"):
                    yield Static(
                        "CLI Command Preview (copy for SLURM / shell)", classes="section-title"
                    )
                    yield Static("", id="run-cli-preview")

                with Horizontal(id="run-actions-row"):
                    yield Button("Launch Run", variant="primary", id="run-launch-btn")
                    yield Button(
                        "Open in Inspector",
                        variant="success",
                        disabled=True,
                        id="run-open-inspector-btn",
                    )

                with VerticalScroll(id="run-progress-scroll", classes="card-grow"):
                    yield Static(
                        "[dim]Configure options and click Launch Run to execute with live telemetry.[/dim]",
                        id="run-progress-view",
                    )

    def on_mount(self) -> None:
        if self._initial_path is not None:
            self.prefill_path(self._initial_path)
        self._refresh_config_and_preview()

    def _emit_advisory(self, level: str, message: str) -> None:
        self.post_message(
            self.RunEventMessage(
                AdvisoryEvent(level=level, message=message, source="Auto3D.tui.run")
            )
        )

    def prefill_path(self, path: Path | str) -> None:
        """Pre-populate either config file or molecule input field from ``path``."""
        target = Path(path)
        suffix = target.suffix.casefold()
        if suffix in _CONFIG_SUFFIXES:
            self.query_one("#run-config-path", Input).value = str(target)
            self.load_config_file(target)
        else:
            self.query_one("#run-input", Input).value = str(target)
            self._refresh_config_and_preview()

    def _ensure_select_option(
        self,
        select_id: str,
        options: list[tuple[str, str]],
        value: str,
    ) -> None:
        if all(opt_val != value for _, opt_val in options):
            options.insert(0, (value, value))
            self.query_one(select_id, Select).set_options(options)

    def _populate_from_config(self, cfg: Auto3DConfig) -> None:
        self._base_config = cfg

        self._ensure_select_option("#run-potential-select", self._potential_options, cfg.potential)
        self.query_one("#run-potential-select", Select).value = cfg.potential

        dev_str = _format_device_value(cfg.compute.device)
        self._ensure_select_option("#run-device-select", self._device_options, dev_str)
        self.query_one("#run-device-select", Select).value = dev_str

        self._ensure_select_option(
            "#run-optimizer-select", self._optimizer_options, cfg.optimization.optimizer
        )
        self.query_one("#run-optimizer-select", Select).value = cfg.optimization.optimizer

        if cfg.selection.window_kcal_mol is not None:
            self.query_one("#run-selection-mode", Select).value = "window"
            self.query_one(
                "#run-selection-value", Input
            ).value = f"{cfg.selection.window_kcal_mol:g}"
        else:
            top_k = cfg.selection.top_k if cfg.selection.top_k is not None else 1
            self.query_one("#run-selection-mode", Select).value = "top_k"
            self.query_one("#run-selection-value", Input).value = str(top_k)

        self.query_one("#run-rmsd-tol", Input).value = f"{cfg.selection.rmsd_tol:g}"
        self.query_one("#run-force-tol", Input).value = f"{cfg.optimization.force_tol:g}"
        self.query_one("#run-max-steps", Input).value = str(cfg.optimization.max_steps)
        self.query_one("#run-stereo-switch", Switch).value = cfg.isomers.enumerate_stereo
        self.query_one("#run-tautomers-switch", Switch).value = cfg.tautomers.enabled
        self.query_one("#run-max-confs", Input).value = (
            str(cfg.isomers.max_conformers) if cfg.isomers.max_conformers is not None else ""
        )
        self._refresh_config_and_preview()

    def apply_preset(self, preset_name: Preset | str) -> Auto3DConfig:
        """Apply a named Auto3D preset (``quick``, ``balanced``, or ``thorough``) to the form."""
        preset_cfg = Auto3DConfig.preset(preset_name)
        try:
            current = self.build_config()
        except ConfigurationError:
            current = self._base_config
        cfg = current.with_overrides(
            selection={
                "top_k": preset_cfg.selection.top_k,
                "window_kcal_mol": preset_cfg.selection.window_kcal_mol,
            },
            optimization={
                "force_tol": preset_cfg.optimization.force_tol,
                "max_steps": preset_cfg.optimization.max_steps,
            },
        )
        self._populate_from_config(cfg)
        self._emit_advisory("INFO", f"Applied '{Preset(str(preset_name).lower()).value}' preset.")
        return cfg

    def load_config_file(self, path: Path | str) -> Auto3DConfig | None:
        """Load and validate an ``Auto3DConfig`` from ``.yaml``/``.yml``/``.json``/``.toml``."""
        cfg_path = Path(path).expanduser()
        status = self.query_one("#run-config-status", Static)
        try:
            cfg = Auto3DConfig.from_file(cfg_path)
        except Exception as exc:
            err = f"Config load failed: {exc}"
            status.update(f"[red]✗ {escape_markup(err)}[/red]")
            self._emit_advisory("ERROR", err)
            return None
        self._populate_from_config(cfg)
        self._emit_advisory("INFO", f"Loaded Auto3DConfig from {cfg_path}")
        return cfg

    def save_config_file(self, path: Path | str, *, overwrite: bool = True) -> Path | None:
        """Atomically serialize the current form's validated ``Auto3DConfig`` to YAML/JSON."""
        target = Path(path).expanduser()
        if not target.suffix:
            target = target.with_suffix(".yaml")
        status = self.query_one("#run-config-status", Static)
        try:
            cfg = self.build_config()
            saved = cfg.to_file(target, overwrite=overwrite)
        except Exception as exc:
            err = f"Config save failed: {exc}"
            status.update(f"[red]✗ {escape_markup(err)}[/red]")
            self._emit_advisory("ERROR", err)
            return None
        status.update(f"[green]✓ Saved config to {escape_markup(str(saved))}[/green]")
        self._emit_advisory("INFO", f"Saved Auto3DConfig to {saved}")
        return saved

    def _resolve_workflow_input(self) -> tuple[Path | str, bool]:
        """Resolve input field to ``(workflow_input, is_file)`` according to input mode."""
        raw = self.query_one("#run-input", Input).value.strip()
        if not raw:
            raise ConfigurationError("Provide an input file path (.smi/.sdf) or inline SMILES.")
        mode_sel = self.query_one("#run-input-mode", Select).value
        mode = str(mode_sel) if mode_sel != _SELECT_NULL else "auto"

        if mode == "file":
            return Path(raw).expanduser(), True
        if mode == "smiles":
            return raw, False

        candidate = Path(raw).expanduser()
        if _safe_is_file(candidate) or candidate.suffix.casefold() in _MOL_FILE_SUFFIXES:
            return candidate, True
        return raw, False

    def build_config(self) -> Auto3DConfig:
        """Build and strictly validate an :class:`Auto3DConfig` from the current form values."""
        pot_val = self.query_one("#run-potential-select", Select).value
        potential = str(pot_val) if pot_val != _SELECT_NULL else "aimnet2"

        dev_val = self.query_one("#run-device-select", Select).value
        device_raw = str(dev_val) if dev_val != _SELECT_NULL else "auto"

        opt_val = self.query_one("#run-optimizer-select", Select).value
        optimizer = str(opt_val) if opt_val != _SELECT_NULL else "fire"

        sel_mode_val = self.query_one("#run-selection-mode", Select).value
        sel_mode = str(sel_mode_val) if sel_mode_val != _SELECT_NULL else "top_k"
        sel_raw = self.query_one("#run-selection-value", Input).value

        selection_overrides: dict[str, Any] = {
            "rmsd_tol": _parse_finite_float(
                self.query_one("#run-rmsd-tol", Input).value, "selection.rmsd_tol"
            ),
        }
        if sel_mode == "window":
            selection_overrides["window_kcal_mol"] = _parse_finite_float(
                sel_raw, "selection.window_kcal_mol"
            )
            selection_overrides["top_k"] = None
        else:
            selection_overrides["top_k"] = _parse_strict_int(sel_raw, "selection.top_k")
            selection_overrides["window_kcal_mol"] = None

        force_tol = _parse_finite_float(
            self.query_one("#run-force-tol", Input).value, "optimization.force_tol"
        )
        max_steps = _parse_strict_int(
            self.query_one("#run-max-steps", Input).value, "optimization.max_steps"
        )

        max_confs_raw = self.query_one("#run-max-confs", Input).value.strip()
        max_confs: int | None = (
            _parse_strict_int(max_confs_raw, "isomers.max_conformers") if max_confs_raw else None
        )

        return self._base_config.with_overrides(
            potential=potential,
            selection=selection_overrides,
            isomers={
                "enumerate_stereo": self.query_one("#run-stereo-switch", Switch).value,
                "max_conformers": max_confs,
            },
            tautomers={
                "enabled": self.query_one("#run-tautomers-switch", Switch).value,
            },
            optimization={
                "optimizer": optimizer,
                "force_tol": force_tol,
                "max_steps": max_steps,
            },
            compute={
                "device": _parse_device_value(device_raw),
            },
        )

    def build_cli_preview(self, cfg: Auto3DConfig | None = None) -> str:
        """Format the current form state as a copy-pasteable ``auto3d run ...`` shell command."""
        tokens: list[str] = ["auto3d", "run"]
        raw_input = self.query_one("#run-input", Input).value.strip()
        mode_sel = self.query_one("#run-input-mode", Select).value
        mode = str(mode_sel) if mode_sel != _SELECT_NULL else "auto"

        if raw_input:
            candidate = Path(raw_input).expanduser()
            is_file = mode == "file" or (
                mode == "auto"
                and (_safe_is_file(candidate) or candidate.suffix.casefold() in _MOL_FILE_SUFFIXES)
            )
            if is_file:
                tokens.append(shlex.quote(raw_input))
            else:
                tokens.extend(["-s", shlex.quote(raw_input)])
        else:
            tokens.append("<INPUT_FILE>")

        active_cfg = cfg
        if active_cfg is None:
            try:
                active_cfg = self.build_config()
            except ConfigurationError:
                return " ".join(tokens)

        tokens.extend(["--potential", shlex.quote(active_cfg.potential)])
        if active_cfg.selection.window_kcal_mol is not None:
            tokens.extend(["--window", f"{active_cfg.selection.window_kcal_mol:g}"])
        elif active_cfg.selection.top_k is not None:
            tokens.extend(["--top-k", str(active_cfg.selection.top_k)])

        if not math.isclose(active_cfg.selection.rmsd_tol, DEFAULT_RMSD_TOL):
            tokens.extend(["--rmsd-tol", f"{active_cfg.selection.rmsd_tol:g}"])

        dev_str = _format_device_value(active_cfg.compute.device)
        if dev_str != "auto":
            tokens.extend(["--device", shlex.quote(dev_str)])

        if active_cfg.optimization.optimizer != "fire":
            tokens.extend(["--optimizer", shlex.quote(active_cfg.optimization.optimizer)])
        if not math.isclose(active_cfg.optimization.force_tol, DEFAULT_FORCE_TOL):
            tokens.extend(["--force-tol", f"{active_cfg.optimization.force_tol:g}"])
        if active_cfg.optimization.max_steps != DEFAULT_MAX_STEPS:
            tokens.extend(["--max-steps", str(active_cfg.optimization.max_steps)])

        if not active_cfg.isomers.enumerate_stereo:
            tokens.append("--no-enumerate-stereo")
        if active_cfg.isomers.max_conformers is not None:
            tokens.extend(["--max-conformers", str(active_cfg.isomers.max_conformers)])
        if active_cfg.tautomers.enabled:
            tokens.append("--enumerate-tautomers")

        out_raw = self.query_one("#run-output-path", Input).value.strip()
        if out_raw:
            tokens.extend(["-o", shlex.quote(out_raw)])
        if self.query_one("#run-overwrite-switch", Switch).value:
            tokens.append("--force")

        return " ".join(tokens)

    def _refresh_config_and_preview(self) -> None:
        status = self.query_one("#run-config-status", Static)
        preview = self.query_one("#run-cli-preview", Static)
        try:
            cfg = self.build_config()
        except ConfigurationError as exc:
            status.update(f"[red]✗ {escape_markup(str(exc))}[/red]")
            cmd = self.build_cli_preview(cfg=None)
            self._last_cli_preview = cmd
            preview.update(Text(cmd, style="dim"))
            return

        sel_desc = (
            f"window={cfg.selection.window_kcal_mol:g} kcal/mol"
            if cfg.selection.window_kcal_mol is not None
            else f"top_k={cfg.selection.top_k}"
        )
        status.update(
            f"[green]✓ Valid Auto3DConfig[/green]  "
            f"[dim]({escape_markup(cfg.potential)} · {escape_markup(sel_desc)} · "
            f"fmax={cfg.optimization.force_tol:g} · steps={cfg.optimization.max_steps})[/dim]"
        )
        cmd = self.build_cli_preview(cfg=cfg)
        self._last_cli_preview = cmd
        preview.update(Text(cmd, style="cyan"))

    def validate_current_input(self) -> ValidationResult | None:
        """Validate the current input file or inline SMILES via lazy ``api.validation``."""
        badge = self.query_one("#run-validation-badge", Static)
        try:
            workflow_input, _ = self._resolve_workflow_input()
        except ConfigurationError as exc:
            self._last_validation = None
            badge.update(f"[red]✗ {escape_markup(str(exc))}[/red]")
            return None

        pot_val = self.query_one("#run-potential-select", Select).value
        potential = str(pot_val) if pot_val != _SELECT_NULL else "aimnet2"

        from rdkit import rdBase

        from Auto3D.api.validation import validate_input

        try:
            with rdBase.BlockLogs():
                result = validate_input(workflow_input, potential=potential)
        except Exception as exc:
            self._last_validation = None
            msg = f"Validation error: {exc}"
            badge.update(f"[red]✗ {escape_markup(msg)}[/red]")
            self._emit_advisory("ERROR", msg)
            return None

        self._last_validation = result
        if result.valid:
            n_warn = sum(1 for issue in result.issues if issue.severity == "warning")
            warn_txt = f" ({n_warn} warning(s))" if n_warn > 0 else ""
            badge.update(
                f"[green]✓ Valid input[/green]: {result.n_records} record(s) compatible with "
                f"[cyan]{escape_markup(potential)}[/cyan]{escape_markup(warn_txt)}"
            )
        else:
            first = result.issues[0] if result.issues else None
            detail = f" — {first.reason}" if first is not None else ""
            badge.update(
                f"[red]✗ Invalid input[/red] ({len(result.issues)} issue(s)){escape_markup(detail)}"
            )
            self._emit_advisory("WARNING", result.summary())
        return result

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

    def _start_run(self) -> None:
        if self._job_running:
            self.notify("A conformer run is already in progress.", severity="warning")
            return

        progress_view = self.query_one("#run-progress-view", Static)
        try:
            cfg = self.build_config()
            workflow_input, is_file = self._resolve_workflow_input()
            if is_file and isinstance(workflow_input, Path) and not _safe_is_file(workflow_input):
                raise ConfigurationError(f"Input file does not exist: {workflow_input}")
        except ConfigurationError as exc:
            progress_view.update(f"[red]✗ Cannot launch run: {escape_markup(str(exc))}[/red]")
            self._emit_advisory("ERROR", str(exc))
            return

        out_raw = self.query_one("#run-output-path", Input).value.strip()
        output_path = Path(out_raw).expanduser() if out_raw else None
        overwrite = self.query_one("#run-overwrite-switch", Switch).value

        input_label = (
            workflow_input.name if isinstance(workflow_input, Path) else str(workflow_input)
        )
        self._dashboard = RunDashboard(
            command="run",
            input_label=input_label,
            potential=cfg.potential,
        )
        self._job_running = True
        self._last_result = None
        try:
            self.query_one("#run-launch-btn", Button).disabled = True
            self.query_one("#run-open-inspector-btn", Button).disabled = True
            self._render_dashboard()
            self._emit_advisory(
                "INFO",
                f"Launching conformer generation ({cfg.potential}) on {input_label}...",
            )
            self._execute_run_worker(workflow_input, cfg, output_path, overwrite)
        except Exception:
            self._job_running = False
            if self.is_mounted:
                self.query_one("#run-launch-btn", Button).disabled = False
            raise

    @work(thread=True, exclusive=True)
    def _execute_run_worker(
        self,
        workflow_input: Path | str,
        cfg: Auto3DConfig,
        output_path: Path | None,
        overwrite: bool,
    ) -> None:
        from Auto3D.api.conformers import generate_conformers

        def _sink(event: RunEvent) -> None:
            self._post_to_ui(self._handle_run_event, event)

        delivered = False
        try:
            result = generate_conformers(
                workflow_input,
                config=cfg,
                output=output_path,
                overwrite=overwrite,
                on_event=_sink,
                mirror_stderr=False,
            )
        except Exception as exc:
            delivered = self._post_to_ui(self._on_run_failed, exc)
            return
        else:
            delivered = self._post_to_ui(self._on_run_completed, result)
        finally:
            if not delivered:
                self._job_running = False

    def _dashboard_width(self) -> int:
        scroll = self.query_one("#run-progress-scroll", VerticalScroll)
        return max(44, scroll.size.width - 4) if scroll.size.width > 12 else 64

    def _render_dashboard(self) -> None:
        if self._dashboard is None or not self.is_mounted:
            return
        self.query_one("#run-progress-view", Static).update(
            self._dashboard.render(width=self._dashboard_width())
        )

    def _handle_run_event(self, event: RunEvent) -> None:
        if not self.is_mounted:
            return
        if self._dashboard is not None:
            self._dashboard.on_event(event)
            self._render_dashboard()
        self.post_message(self.RunEventMessage(event))

    def _on_run_completed(self, result: ConformerResult) -> None:
        self._job_running = False
        self._last_result = result
        if not self.is_mounted:
            return
        self.query_one("#run-launch-btn", Button).disabled = False

        can_open = (result.output_path is not None and _safe_is_file(result.output_path)) or bool(
            result.molecules
        )
        self.query_one("#run-open-inspector-btn", Button).disabled = not can_open

        grid = Table.grid(padding=(0, 2))
        grid.add_column(style="bold")
        grid.add_column()
        grid.add_row(
            "Molecules:",
            f"[green]{result.n_molecules}[/green] succeeded · [red]{len(result.failures)}[/red] failed",
        )
        grid.add_row("Conformers:", str(result.n_conformers))
        if result.potential:
            grid.add_row("Potential:", escape_markup(result.potential))
        out_label = str(result.output_path) if result.output_path is not None else "<in-memory>"
        grid.add_row("Output:", f"[cyan]{escape_markup(out_label)}[/cyan]")
        grid.add_row("Elapsed:", format_duration(result.elapsed_seconds))
        if result.job_dir is not None:
            grid.add_row("Job Dir:", f"[dim]{escape_markup(str(result.job_dir))}[/dim]")

        border = "green" if result.ok and result.n_molecules > 0 else "yellow"
        title = (
            "[bold green]Run Completed[/bold green]"
            if result.ok and result.n_molecules > 0
            else "[bold yellow]Run Completed with Issues[/bold yellow]"
        )
        self.query_one("#run-progress-view", Static).update(
            Panel(grid, title=title, border_style=border, padding=(0, 1))
        )
        self._emit_advisory("INFO", result.summary())

    def _on_run_failed(self, exc: Exception) -> None:
        self._job_running = False
        if not self.is_mounted:
            return
        self.query_one("#run-launch-btn", Button).disabled = False
        msg = f"{type(exc).__name__}: {exc}"
        self.query_one("#run-progress-view", Static).update(
            Panel(
                Text(msg, style="red"),
                title="[bold red]Run Failed[/bold red]",
                border_style="red",
                padding=(0, 1),
            )
        )
        self._emit_advisory("ERROR", f"Conformer run failed: {msg}")

    # ======================== Event Handlers ========================

    @on(Button.Pressed, "#preset-quick")
    def _on_preset_quick(self) -> None:
        self.apply_preset(Preset.QUICK)

    @on(Button.Pressed, "#preset-balanced")
    def _on_preset_balanced(self) -> None:
        self.apply_preset(Preset.BALANCED)

    @on(Button.Pressed, "#preset-thorough")
    def _on_preset_thorough(self) -> None:
        self.apply_preset(Preset.THOROUGH)

    @on(Button.Pressed, "#run-load-cfg-btn")
    def _on_load_cfg_btn(self) -> None:
        raw = self.query_one("#run-config-path", Input).value.strip()
        if raw:
            self.load_config_file(raw)

    @on(Button.Pressed, "#run-save-cfg-btn")
    def _on_save_cfg_btn(self) -> None:
        raw = self.query_one("#run-config-path", Input).value.strip() or "auto3d_config.yaml"
        target = Path(raw)
        if target.suffix.casefold() == ".toml":
            target = target.with_suffix(".yaml")
            raw = str(target)
        self.query_one("#run-config-path", Input).value = raw
        self.save_config_file(raw, overwrite=True)

    @on(Button.Pressed, "#run-validate-btn")
    def _on_validate_btn(self) -> None:
        self.validate_current_input()

    @on(Button.Pressed, "#run-launch-btn")
    def _on_launch_btn(self) -> None:
        self._start_run()

    @on(Button.Pressed, "#run-open-inspector-btn")
    def _on_open_inspector_btn(self) -> None:
        if self._last_result is None:
            return
        self.post_message(
            self.OpenInInspectorMessage(
                output_path=self._last_result.output_path,
                molecules=self._last_result.molecules,
            )
        )

    @on(Select.Changed, "#run-selection-mode")
    def _on_selection_mode_changed(self, event: Select.Changed) -> None:
        if event.value == _SELECT_NULL:
            return
        val_input = self.query_one("#run-selection-value", Input)
        mode = str(event.value)
        if mode == "top_k":
            # Ensure float window text becomes a clean positive int if needed.
            try:
                int(val_input.value.strip())
            except ValueError:
                val_input.value = "1"
        self._refresh_config_and_preview()

    @on(Input.Changed)
    def _on_any_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "run-config-path":
            return
        self._refresh_config_and_preview()

    @on(Select.Changed)
    def _on_any_select_changed(self, event: Select.Changed) -> None:
        if event.select.id == "run-selection-mode":
            return
        self._refresh_config_and_preview()

    @on(Switch.Changed)
    def _on_any_switch_changed(self) -> None:
        self._refresh_config_and_preview()


__all__ = ["RunBuilderPane"]
