"""Interactive SDF ensemble inspector pane with 2D/3D Braille views, Boltzmann stats, and export.

Zero top-level ``torch``, ``rdkit``, or ``ase`` imports; RDKit and ``domain.analysis`` are
imported lazily inside load, render, and export methods.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal

from rich.console import Group, RenderableType
from rich.markup import escape as escape_markup
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Container, Horizontal, Vertical, VerticalScroll
from textual.message import Message
from textual.screen import ModalScreen
from textual.widgets import (
    Button,
    DataTable,
    Input,
    Label,
    Select,
    Static,
    Switch,
    TabbedContent,
    TabPane,
)

from Auto3D.foundation.constants import HARTREE_TO_KCAL_PER_MOL, STANDARD_TEMPERATURE_K
from Auto3D.foundation.events import AdvisoryEvent
from Auto3D.foundation.properties import EnergyBasis, PropertyKey

if TYPE_CHECKING:
    from rdkit import Chem

    from Auto3D.domain.analysis import ConformerRecord, MoleculeGroup, SdfDataset

_BAR_BLOCKS: Final[str] = " ▏▎▍▌▋▊▉█"
_SELECT_NULL: Final[Any] = getattr(Select, "NULL", getattr(Select, "BLANK", None))

BasisChoice = Literal["auto", "electronic", "gibbs"]
SortChoice = Literal["energy", "boltzmann", "fmax", "index"]


def _fraction_bar(fraction: float | None, width: int = 10) -> str:
    """Render a smooth Unicode fractional bar in ``[0, 1]`` of up to ``width`` cells."""
    if fraction is None or not math.isfinite(fraction) or fraction <= 0.0:
        return ""
    clamped = min(1.0, max(0.0, fraction))
    eighths = round(clamped * width * 8)
    full = eighths // 8
    rem = eighths % 8
    bar = "█" * full
    if rem > 0 and full < width:
        bar += _BAR_BLOCKS[rem]
    return bar


def _sort_records(
    records: tuple[ConformerRecord, ...],
    sort_by: SortChoice,
) -> tuple[ConformerRecord, ...]:
    if sort_by == "energy":
        return records
    if sort_by == "index":
        return tuple(sorted(records, key=lambda r: r.index))
    if sort_by == "boltzmann":
        return tuple(
            sorted(
                records,
                key=lambda r: (
                    0 if r.boltzmann_weight is not None else 1,
                    -(r.boltzmann_weight if r.boltzmann_weight is not None else 0.0),
                    r.index,
                ),
            )
        )
    if sort_by == "fmax":
        return tuple(
            sorted(
                records,
                key=lambda r: (
                    0 if r.fmax_ev_a is not None else 1,
                    r.fmax_ev_a if r.fmax_ev_a is not None else 0.0,
                    r.index,
                ),
            )
        )
    return records


def _record_flags_text(rec: ConformerRecord) -> Text:
    """Build a compact colorized flags summary without raw property-key literals."""
    parts: list[tuple[str, str]] = []
    if rec.is_transition_state is True or rec.thermo_failed == "transition_state":
        parts.append(("TS", "bold yellow"))
    elif rec.thermo_failed:
        parts.append((f"Fail:{rec.thermo_failed}", "bold red"))
    if rec.opt_failed:
        parts.append((f"Fail:{rec.opt_failed}", "bold red"))
    if rec.stereo_changed is True:
        parts.append(("Stereo", "yellow"))
    if rec.oscillating is True:
        parts.append(("Osc", "yellow"))
    if not parts:
        return Text("-", style="dim")
    out = Text()
    for idx, (label, style) in enumerate(parts):
        if idx > 0:
            out.append(" ")
        out.append(label, style=style)
    return out


def _record_conv_text(rec: ConformerRecord) -> Text:
    if rec.converged is True:
        return Text("✓", style="bold green")
    if rec.converged is False:
        return Text("✗", style="bold red")
    return Text("-", style="dim")


def _export_dataset_to_path(
    dataset: SdfDataset,
    target: Path,
    *,
    fmt: str | None = None,
    overwrite: bool = False,
) -> Path:
    from Auto3D.domain.analysis import export_dataset_csv, export_dataset_sdf

    resolved_fmt = (fmt or target.suffix.lstrip(".")).strip().lower()
    if resolved_fmt == "sdf":
        return export_dataset_sdf(dataset, target, overwrite=overwrite)
    if resolved_fmt == "csv":
        return export_dataset_csv(dataset, target, overwrite=overwrite, delimiter=",")
    if resolved_fmt == "tsv":
        return export_dataset_csv(dataset, target, overwrite=overwrite, delimiter="\t")
    raise ValueError(f"Unsupported export format {resolved_fmt!r}; expected 'sdf' or 'csv'.")


class ExportModal(ModalScreen[Path | None]):
    """Modal dialog for exporting the currently filtered SDF dataset to ``.sdf`` or ``.csv``."""

    BINDINGS = [
        Binding("escape", "cancel", "Cancel", show=False),
    ]

    def __init__(
        self,
        dataset: SdfDataset,
        *,
        default_path: Path,
    ) -> None:
        super().__init__()
        self._dataset = dataset
        self._default_path = default_path

    def compose(self) -> ComposeResult:
        with Vertical(id="export-dialog"):
            yield Static("Export Filtered Dataset", id="export-title")
            yield Static(
                f"{self._dataset.n_molecules} molecule(s), "
                f"{self._dataset.n_conformers} conformer(s) "
                f"({self._dataset.basis.value} @ {self._dataset.temperature_k:g} K)",
                id="export-summary",
            )
            with Horizontal(classes="form-row"):
                yield Label("Format", classes="field-label")
                yield Select[str](
                    [("SDF (.sdf)", "sdf"), ("CSV (.csv)", "csv")],
                    value="csv" if self._default_path.suffix.lower() == ".csv" else "sdf",
                    allow_blank=False,
                    id="export-format-select",
                )
            with Horizontal(classes="form-row"):
                yield Label("Output Path", classes="field-label")
                yield Input(
                    value=str(self._default_path),
                    placeholder="/path/to/exported.sdf",
                    id="export-path-input",
                )
            with Horizontal(classes="form-row"):
                yield Label("Overwrite", classes="field-label")
                yield Switch(value=False, id="export-overwrite-switch")
            yield Static("", id="export-error")
            with Horizontal(id="export-buttons"):
                yield Button("Cancel", id="export-cancel-btn")
                yield Button("Export", variant="primary", id="export-confirm-btn")

    def action_cancel(self) -> None:
        self.dismiss(None)

    @on(Select.Changed, "#export-format-select")
    def _on_format_changed(self, event: Select.Changed) -> None:
        fmt = str(event.value) if event.value != _SELECT_NULL else "sdf"
        path_input = self.query_one("#export-path-input", Input)
        raw = path_input.value.strip()
        if raw:
            p = Path(raw)
            if p.suffix.lower() in (".sdf", ".csv", ".tsv"):
                path_input.value = str(p.with_suffix(f".{fmt}"))

    @on(Button.Pressed, "#export-cancel-btn")
    def _on_cancel_pressed(self) -> None:
        self.dismiss(None)

    @on(Input.Submitted, "#export-path-input")
    def _on_path_submitted(self) -> None:
        self._do_export()

    @on(Button.Pressed, "#export-confirm-btn")
    def _on_confirm_pressed(self) -> None:
        self._do_export()

    def _do_export(self) -> None:
        raw_path = self.query_one("#export-path-input", Input).value.strip()
        error_widget = self.query_one("#export-error", Static)
        if not raw_path:
            error_widget.update("[red]Enter an output file path.[/red]")
            return
        fmt_select = self.query_one("#export-format-select", Select)
        fmt = str(fmt_select.value) if fmt_select.value != _SELECT_NULL else "sdf"
        overwrite = self.query_one("#export-overwrite-switch", Switch).value
        target = Path(raw_path).expanduser()
        try:
            is_dir = target.is_dir()
        except OSError:
            is_dir = False
        if is_dir:
            error_widget.update(
                f"[red]Output path is an existing directory: {escape_markup(str(target))}[/red]"
            )
            return
        if not target.suffix:
            target = target.with_suffix(f".{fmt}")
        elif target.suffix.lower() != f".{fmt}":
            error_widget.update(
                f"[red]File extension {escape_markup(target.suffix)!r} does not match "
                f"selected format '.{escape_markup(fmt)}'.[/red]"
            )
            return
        try:
            exported = _export_dataset_to_path(
                self._dataset,
                target,
                fmt=fmt,
                overwrite=overwrite,
            )
        except Exception as exc:
            error_widget.update(f"[red]{escape_markup(str(exc))}[/red]")
            return
        self.dismiss(exported)


class InspectorPane(Container):
    """Interactive SDF ensemble browser with 2D/3D Braille previews, Boltzmann stats, and export."""

    class DiagnosticMessage(Message):
        """Bubble a structured advisory to the parent app's Logs pane."""

        def __init__(self, event: AdvisoryEvent) -> None:
            super().__init__()
            self.event = event

    def __init__(
        self,
        initial_path: Path | None = None,
        *,
        id: str | None = None,
    ) -> None:
        super().__init__(id=id)
        self._initial_path: Path | None = initial_path
        self._source_path: Path | None = initial_path
        self._raw_mols: tuple[Chem.Mol, ...] = ()
        self._dataset: SdfDataset | None = None
        self._filtered_dataset: SdfDataset | None = None
        self._displayed_groups: list[MoleculeGroup] = []
        self._displayed_records: list[ConformerRecord] = []
        self._selected_mol_id: str | None = None
        self._selected_record_idx: int = 0

        self._basis: BasisChoice = "auto"
        self._sort_by: SortChoice = "energy"
        self._temperature_k: float | None = None
        self._converged_only: bool = False
        self._exclude_ts: bool = False
        self._search_query: str = ""

        self.yaw_deg: float = 20.0
        self.pitch_deg: float = 15.0
        self.show_hydrogens: bool = False
        self.last_2d_render: str = ""
        self.last_3d_render: str = ""

        self._populating_mols: bool = False
        self._populating_confs: bool = False
        self._syncing_controls: bool = False

    @property
    def dataset(self) -> SdfDataset | None:
        """Return the loaded analyzed dataset, or ``None`` if none is loaded."""
        return self._dataset

    @property
    def filtered_dataset(self) -> SdfDataset | None:
        """Return the currently filtered dataset view, or ``None``."""
        return self._filtered_dataset

    @property
    def active_basis(self) -> BasisChoice:
        """Return the currently requested basis (``auto``, ``electronic``, or ``gibbs``)."""
        return self._basis

    @property
    def selected_group(self) -> MoleculeGroup | None:
        """Return the currently highlighted :class:`MoleculeGroup`, or ``None``."""
        if self._selected_mol_id is None:
            return self._displayed_groups[0] if self._displayed_groups else None
        for grp in self._displayed_groups:
            if grp.mol_id == self._selected_mol_id:
                return grp
        return self._displayed_groups[0] if self._displayed_groups else None

    @property
    def selected_record(self) -> ConformerRecord | None:
        """Return the currently highlighted :class:`ConformerRecord`, or ``None``."""
        if not self._displayed_records:
            return None
        idx = max(0, min(self._selected_record_idx, len(self._displayed_records) - 1))
        return self._displayed_records[idx]

    def compose(self) -> ComposeResult:
        with Horizontal(id="inspector-body"):
            with Vertical(id="inspector-sidebar"):
                yield Static("SDF File", classes="section-title")
                with Horizontal(id="inspector-path-row"):
                    yield Input(
                        value=str(self._initial_path) if self._initial_path is not None else "",
                        placeholder="Path to .sdf file...",
                        id="inspector-path-input",
                    )
                    yield Button("Load", variant="primary", id="inspector-load-btn")
                yield Input(
                    placeholder="Filter molecules by ID or formula...",
                    id="inspector-search-input",
                )
                yield DataTable(id="inspector-mol-table", cursor_type="row")

            with Vertical(id="inspector-main"):
                with Horizontal(id="inspector-controls"):
                    yield Select[str](
                        [
                            ("Basis: Auto", "auto"),
                            ("Basis: E (Ha)", "electronic"),
                            ("Basis: G (Ha)", "gibbs"),
                        ],
                        value="auto",
                        allow_blank=False,
                        id="inspector-basis-select",
                    )
                    yield Select[str](
                        [
                            ("Sort: Energy", "energy"),
                            ("Sort: Boltz", "boltzmann"),
                            ("Sort: Fmax", "fmax"),
                            ("Sort: Index", "index"),
                        ],
                        value="energy",
                        allow_blank=False,
                        id="inspector-sort-select",
                    )
                    yield Label("T(K):", classes="inline-label")
                    yield Input(
                        value=f"{STANDARD_TEMPERATURE_K:g}",
                        placeholder="298.15",
                        id="inspector-temp-input",
                    )
                    yield Label("Conv:", classes="inline-label")
                    yield Switch(value=False, id="inspector-conv-switch")
                    yield Label("No TS:", classes="inline-label")
                    yield Switch(value=False, id="inspector-no-ts-switch")
                    yield Button("Export", variant="default", id="inspector-export-btn")

                yield Static(
                    "[dim]Load an .sdf file to inspect conformers, Boltzmann weights, and structures.[/dim]",
                    id="inspector-status",
                    classes="status-bar",
                )

                with Container(id="inspector-conf-container"):
                    yield DataTable(id="inspector-conf-table", cursor_type="row")

                with TabbedContent(id="inspector-detail-tabs"):
                    with TabPane("Structure", id="detail-structure"):
                        with Horizontal(id="structure-toolbar"):
                            yield Button("◀ Yaw-", id="rot-yaw-left")
                            yield Button("Yaw+ ▶", id="rot-yaw-right")
                            yield Button("▲ Pitch+", id="rot-pitch-up")
                            yield Button("▼ Pitch-", id="rot-pitch-down")
                            yield Button("Reset", id="rot-reset")
                            yield Button("H: Off", id="rot-toggle-h")
                            yield Static("", id="structure-angles")
                        with Horizontal(id="structure-panels"):
                            with VerticalScroll(id="structure-2d-box"):
                                yield Static(
                                    "[dim]No structure selected.[/dim]", id="structure-2d-view"
                                )
                            with VerticalScroll(id="structure-3d-box"):
                                yield Static(
                                    "[dim]No structure selected.[/dim]", id="structure-3d-view"
                                )

                    with (
                        TabPane("Energy & Boltzmann", id="detail-energy"),
                        VerticalScroll(id="energy-scroll"),
                    ):
                        yield Static(
                            "[dim]Select a molecule to inspect energy & Boltzmann distribution.[/dim]",
                            id="energy-detail-view",
                        )

                    with (
                        TabPane("Thermochemistry", id="detail-thermo"),
                        VerticalScroll(id="thermo-scroll"),
                    ):
                        yield Static(
                            "[dim]Select a conformer to inspect thermochemistry terms.[/dim]",
                            id="thermo-detail-view",
                        )

                    with TabPane("SD Properties", id="detail-props"):
                        yield DataTable(id="inspector-props-table", cursor_type="row")

    def on_mount(self) -> None:
        mol_table = self.query_one("#inspector-mol-table", DataTable)
        mol_table.add_columns("ID", "Formula", "Confs", "Min E/G", "N_eff")
        props_table = self.query_one("#inspector-props-table", DataTable)
        props_table.add_columns("Property Key", "Value")
        self._update_angle_readout()

        if self._initial_path is not None and self._initial_path.is_file():
            self.load_path(self._initial_path)

    def _emit_advisory(self, level: str, message: str) -> None:
        self.post_message(
            self.DiagnosticMessage(
                AdvisoryEvent(level=level, message=message, source="Auto3D.tui.inspector")
            )
        )

    def load_path(self, path: Path | str) -> bool:
        """Load an SDF file from ``path`` and refresh all Inspector tables and detail views."""
        from rdkit import rdBase

        from Auto3D.domain.analysis import load_sdf_dataset

        sdf_path = Path(path).expanduser()
        self.query_one("#inspector-path-input", Input).value = str(sdf_path)
        status = self.query_one("#inspector-status", Static)

        try:
            with rdBase.BlockLogs():
                dataset = load_sdf_dataset(
                    sdf_path,
                    basis=self._basis,
                    temperature_k=self._temperature_k,
                    compute_rmsd=False,
                )
        except Exception as exc:
            err_msg = f"Failed to load {sdf_path}: {exc}"
            status.update(f"[red]✗ {escape_markup(err_msg)}[/red]")
            self._emit_advisory("ERROR", err_msg)
            return False

        self._source_path = sdf_path
        self._raw_mols = tuple(rec.mol for rec in dataset.all_records())
        self._dataset = dataset
        self._selected_mol_id = None
        self._selected_record_idx = 0

        # Reflect dataset temperature in the T(K) input when user hasn't forced one.
        if self._temperature_k is None:
            self._syncing_controls = True
            try:
                temp_input = self.query_one("#inspector-temp-input", Input)
                temp_input.value = f"{dataset.temperature_k:g}"
            finally:
                self._syncing_controls = False

        for warn in dataset.warnings:
            self._emit_advisory("WARNING", warn)

        self._apply_filters_and_refresh()
        self._emit_advisory(
            "INFO",
            f"Inspector loaded {sdf_path.name}: {dataset.n_molecules} molecule(s), "
            f"{dataset.n_conformers} conformer(s).",
        )
        return True

    def load_molecules(
        self,
        molecules: Sequence[Chem.Mol],
        *,
        source_label: str = "<in-memory>",
    ) -> bool:
        """Load an in-memory sequence of RDKit molecules directly into the Inspector."""
        from Auto3D.domain.analysis import load_sdf_dataset

        status = self.query_one("#inspector-status", Static)
        try:
            dataset = load_sdf_dataset(
                molecules,
                basis=self._basis,
                temperature_k=self._temperature_k,
                compute_rmsd=False,
            )
        except Exception as exc:
            err_msg = f"Failed to analyze {source_label}: {exc}"
            status.update(f"[red]✗ {escape_markup(err_msg)}[/red]")
            self._emit_advisory("ERROR", err_msg)
            return False

        self._source_path = None
        self._raw_mols = tuple(rec.mol for rec in dataset.all_records())
        self._dataset = replace(dataset, source=source_label)
        self._selected_mol_id = None
        self._selected_record_idx = 0
        self.query_one("#inspector-path-input", Input).value = ""
        if self._temperature_k is None:
            self._syncing_controls = True
            try:
                self.query_one("#inspector-temp-input", Input).value = f"{dataset.temperature_k:g}"
            finally:
                self._syncing_controls = False
        self._apply_filters_and_refresh()
        return True

    def _reanalyze_loaded(self) -> None:
        """Re-compute basis and Boltzmann statistics for the currently loaded molecules."""
        if not self._raw_mols:
            return
        from Auto3D.domain.analysis import load_sdf_dataset

        status = self.query_one("#inspector-status", Static)
        try:
            dataset = load_sdf_dataset(
                self._raw_mols,
                basis=self._basis,
                temperature_k=self._temperature_k,
                compute_rmsd=False,
            )
        except Exception as exc:
            status.update(f"[red]✗ {escape_markup(str(exc))}[/red]")
            return

        if self._source_path is not None:
            dataset = replace(dataset, source=self._source_path)
        elif self._dataset is not None:
            dataset = replace(dataset, source=self._dataset.source)
        self._dataset = dataset
        self._apply_filters_and_refresh()

    def set_basis(self, basis: BasisChoice) -> None:
        """Switch energy basis (``auto``, ``electronic``, or ``gibbs``) and refresh views."""
        self._basis = basis
        basis_select = self.query_one("#inspector-basis-select", Select)
        if basis_select.value != basis:
            basis_select.value = basis
        self._reanalyze_loaded()

    def toggle_basis(self) -> BasisChoice:
        """Toggle between electronic (``E``) and Gibbs (``G``) energy basis."""
        effective = (
            self._dataset.basis
            if (self._basis == "auto" and self._dataset is not None)
            else (EnergyBasis.GIBBS if self._basis == "gibbs" else EnergyBasis.ELECTRONIC)
        )
        next_basis: BasisChoice = "electronic" if effective is EnergyBasis.GIBBS else "gibbs"
        self.set_basis(next_basis)
        return next_basis

    def rotate_3d(self, delta_yaw: float = 0.0, delta_pitch: float = 0.0) -> None:
        """Adjust 3D projection yaw/pitch angles and re-render the 3D Braille canvas."""
        self.yaw_deg = (self.yaw_deg + float(delta_yaw)) % 360.0
        self.pitch_deg = max(-90.0, min(90.0, self.pitch_deg + float(delta_pitch)))
        self._update_angle_readout()
        self._render_3d_only()

    def reset_3d_view(self) -> None:
        """Reset 3D camera angles to defaults."""
        self.yaw_deg = 20.0
        self.pitch_deg = 15.0
        self._update_angle_readout()
        self._render_3d_only()

    def toggle_hydrogens(self) -> bool:
        """Toggle explicit hydrogen visibility in the 3D Braille projection."""
        self.show_hydrogens = not self.show_hydrogens
        btn = self.query_one("#rot-toggle-h", Button)
        btn.label = "H: On" if self.show_hydrogens else "H: Off"
        self._update_angle_readout()
        self._render_3d_only()
        return self.show_hydrogens

    def _build_export_dataset(self) -> SdfDataset | None:
        """Build an :class:`SdfDataset` honoring both switch filters and molecule search."""
        base = self._filtered_dataset
        if base is None:
            return None
        groups = tuple(self._displayed_groups)
        n_confs = sum(len(g.records) for g in groups)
        return replace(
            base,
            groups=groups,
            n_molecules=len(groups),
            n_conformers=n_confs,
        )

    def export_filtered(
        self,
        path: Path | str,
        *,
        fmt: str | None = None,
        overwrite: bool = False,
    ) -> Path:
        """Export the currently filtered dataset directly to ``path`` (``.sdf`` or ``.csv``)."""
        export_ds = self._build_export_dataset()
        if export_ds is None or export_ds.n_conformers == 0:
            raise ValueError("No conformers available to export.")
        return _export_dataset_to_path(
            export_ds,
            Path(path).expanduser(),
            fmt=fmt,
            overwrite=overwrite,
        )

    def open_export_modal(self) -> None:
        """Open the interactive export modal dialog for the filtered dataset."""
        export_ds = self._build_export_dataset()
        if export_ds is None or export_ds.n_conformers == 0:
            self.notify("Load an SDF with conformers before exporting.", severity="warning")
            return
        if self._source_path is not None:
            default_path = self._source_path.with_name(f"{self._source_path.stem}_filtered.sdf")
        else:
            default_path = Path.cwd() / "auto3d_filtered.sdf"

        def _handle_dismiss(exported: Path | None) -> None:
            if exported is not None:
                msg = f"Exported {export_ds.n_conformers} conformer(s) to {exported}"
                self.notify(msg, severity="information")
                self._emit_advisory("INFO", msg)

        self.app.push_screen(
            ExportModal(export_ds, default_path=default_path),
            _handle_dismiss,
        )

    def _apply_filters_and_refresh(self) -> None:
        if self._dataset is None:
            return
        from Auto3D.domain.analysis import filter_dataset

        filtered = filter_dataset(
            self._dataset,
            converged_only=self._converged_only,
            exclude_ts=self._exclude_ts,
        )
        self._filtered_dataset = filtered

        query = self._search_query.strip().casefold()
        if query:
            visible_groups = [
                g
                for g in filtered.groups
                if query in g.mol_id.casefold()
                or query in g.formula.casefold()
                or query in g.smiles.casefold()
            ]
        else:
            visible_groups = list(filtered.groups)

        self._displayed_groups = visible_groups
        self._populate_molecule_table()
        self._update_status_bar()

        if not visible_groups:
            self._selected_mol_id = None
            self._displayed_records = []
            self._clear_conformer_and_detail_views()
            return

        if self._selected_mol_id is None or not any(
            g.mol_id == self._selected_mol_id for g in visible_groups
        ):
            self._selected_mol_id = visible_groups[0].mol_id
            self._selected_record_idx = 0

        self._populate_conformer_table()
        self._refresh_detail_views()

    def _update_status_bar(self) -> None:
        status = self.query_one("#inspector-status", Static)
        ds = self._filtered_dataset
        if ds is None:
            status.update("[dim]No dataset loaded.[/dim]")
            return
        basis_label = "Gibbs (G)" if ds.basis is EnergyBasis.GIBBS else "Electronic (E)"
        src_name = ds.source.name if isinstance(ds.source, Path) else str(ds.source)
        parts = [
            f"[bold cyan]{escape_markup(src_name)}[/bold cyan]",
            f"{len(self._displayed_groups)}/{ds.n_molecules} mol(s)",
            f"{ds.n_conformers} conf(s)",
            f"{basis_label} @ {ds.temperature_k:g} K",
        ]
        if self._converged_only:
            parts.append("[green]conv-only[/green]")
        if self._exclude_ts:
            parts.append("[yellow]no-TS[/yellow]")
        if ds.warnings:
            parts.append(f"[yellow]{len(ds.warnings)} warn[/yellow]")
        status.update("  ·  ".join(parts))

    def _populate_molecule_table(self) -> None:
        table = self.query_one("#inspector-mol-table", DataTable)
        self._populating_mols = True
        try:
            table.clear(columns=False)
            for grp in self._displayed_groups:
                min_e = (
                    f"{grp.min_energy_hartree:.4f}" if grp.min_energy_hartree is not None else "-"
                )
                n_eff = f"{grp.n_eff:.2f}" if grp.n_eff is not None else "-"
                table.add_row(
                    Text(grp.mol_id, style="cyan"),
                    Text(grp.formula),
                    Text(str(len(grp.records)), justify="right"),
                    Text(min_e, justify="right"),
                    Text(n_eff, justify="right"),
                    key=grp.mol_id,
                )
        finally:
            self._populating_mols = False

    def _populate_conformer_table(self) -> None:
        table = self.query_one("#inspector-conf-table", DataTable)
        grp = self.selected_group
        self._populating_confs = True
        try:
            table.clear(columns=True)
            is_gibbs = grp is not None and grp.basis is EnergyBasis.GIBBS
            e_col = "G (Ha)" if is_gibbs else "E (Ha)"
            rel_col = "ΔG (kcal/mol)" if is_gibbs else "ΔE (kcal/mol)"
            table.add_columns(
                "#", "Name", e_col, rel_col, "Boltz %", "Pop", "Fmax", "Conv", "Flags"
            )

            if grp is None:
                self._displayed_records = []
                return

            ordered = list(_sort_records(grp.records, self._sort_by))
            self._displayed_records = ordered

            for rank, rec in enumerate(ordered, start=1):
                e_val = rec.energy_hartree(grp.basis)
                rel_val = rec.rel_energy_kcal_mol(grp.basis)
                boltz_str = (
                    f"{rec.boltzmann_weight * 100.0:.1f}%"
                    if rec.boltzmann_weight is not None
                    else "-"
                )
                pop_bar = Text(_fraction_bar(rec.boltzmann_weight, width=10), style="green")
                fmax_str = f"{rec.fmax_ev_a:.2e}" if rec.fmax_ev_a is not None else "-"
                table.add_row(
                    Text(str(rank), style="dim"),
                    Text(rec.name, style="cyan"),
                    Text(f"{e_val:.6f}" if e_val is not None else "-"),
                    Text(f"{rel_val:.3f}" if rel_val is not None else "-"),
                    Text(boltz_str),
                    pop_bar,
                    Text(fmax_str),
                    _record_conv_text(rec),
                    _record_flags_text(rec),
                    key=f"rec-{rec.index}",
                )
        finally:
            self._populating_confs = False

        if self._displayed_records:
            self._selected_record_idx = max(
                0, min(self._selected_record_idx, len(self._displayed_records) - 1)
            )

    def _clear_conformer_and_detail_views(self) -> None:
        self._populating_confs = True
        try:
            conf_table = self.query_one("#inspector-conf-table", DataTable)
            conf_table.clear(columns=False)
        finally:
            self._populating_confs = False
        self.query_one("#structure-2d-view", Static).update(
            "[dim]No conformers match filters.[/dim]"
        )
        self.query_one("#structure-3d-view", Static).update(
            "[dim]No conformers match filters.[/dim]"
        )
        self.query_one("#energy-detail-view", Static).update(
            "[dim]No conformers match filters.[/dim]"
        )
        self.query_one("#thermo-detail-view", Static).update(
            "[dim]No conformers match filters.[/dim]"
        )
        self.query_one("#inspector-props-table", DataTable).clear(columns=False)
        self.last_2d_render = ""
        self.last_3d_render = ""

    def _canvas_dimensions(self, box_id: str) -> tuple[int, int]:
        box = self.query_one(box_id, VerticalScroll)
        w = box.size.width - 4 if box.size.width > 12 else 36
        h = box.size.height - 4 if box.size.height > 6 else 12
        return max(24, min(56, w)), max(8, min(20, h))

    def _update_angle_readout(self) -> None:
        readout = self.query_one("#structure-angles", Static)
        h_txt = "ON" if self.show_hydrogens else "OFF"
        readout.update(
            f"Yaw: [cyan]{self.yaw_deg:.0f}°[/cyan]  "
            f"Pitch: [cyan]{self.pitch_deg:.0f}°[/cyan]  "
            f"H: [bold]{h_txt}[/bold]  "
            f"[dim](h/j/k/l rotate · H hydrogens)[/dim]"
        )

    def _render_3d_only(self) -> None:
        rec = self.selected_record
        view_3d = self.query_one("#structure-3d-view", Static)
        if rec is None:
            view_3d.update("[dim]No structure selected.[/dim]")
            self.last_3d_render = ""
            return
        from Auto3D.cli.mol_render import render_3d_braille

        w, h = self._canvas_dimensions("#structure-3d-box")
        try:
            braille_3d = render_3d_braille(
                rec.mol,
                yaw_deg=self.yaw_deg,
                pitch_deg=self.pitch_deg,
                width=w,
                height=h,
                show_hydrogens=self.show_hydrogens,
            )
        except Exception as exc:
            self.last_3d_render = ""
            view_3d.update(
                Panel(
                    Text(f"Unable to render 3D structure: {exc}", style="dim"),
                    title=f"[bold]3D Projection ({escape_markup(rec.name)})[/bold]",
                    border_style="cyan",
                )
            )
            self._emit_advisory("WARNING", f"3D render failed for {rec.name}: {exc}")
            return
        self.last_3d_render = braille_3d.plain
        title = f"3D Projection ({rec.name})  yaw={self.yaw_deg:.0f}° pitch={self.pitch_deg:.0f}°"
        view_3d.update(
            Panel(braille_3d, title=f"[bold]{escape_markup(title)}[/bold]", border_style="cyan")
        )

    def _refresh_detail_views(self) -> None:
        self._render_structure_tab()
        self._render_energy_tab()
        self._render_thermo_tab()
        self._render_props_tab()

    def _render_structure_tab(self) -> None:
        rec = self.selected_record
        view_2d = self.query_one("#structure-2d-view", Static)
        view_3d = self.query_one("#structure-3d-view", Static)
        if rec is None:
            view_2d.update("[dim]No structure selected.[/dim]")
            view_3d.update("[dim]No structure selected.[/dim]")
            self.last_2d_render = ""
            self.last_3d_render = ""
            return

        from Auto3D.cli.mol_render import render_2d_braille

        w2, h2 = self._canvas_dimensions("#structure-2d-box")
        try:
            braille_2d = render_2d_braille(rec.mol, width=w2, height=h2)
            self.last_2d_render = braille_2d.plain
            subtitle = f"{rec.formula} · MW {rec.mol_weight:.2f} · q={rec.formal_charge:+d}"
            view_2d.update(
                Panel(
                    braille_2d,
                    title=f"[bold]2D Diagram ({escape_markup(rec.name)})[/bold]",
                    subtitle=f"[dim]{escape_markup(subtitle)}[/dim]",
                    border_style="blue",
                )
            )
        except Exception as exc:
            self.last_2d_render = ""
            view_2d.update(
                Panel(
                    Text(f"Unable to render 2D structure: {exc}", style="dim"),
                    title=f"[bold]2D Diagram ({escape_markup(rec.name)})[/bold]",
                    border_style="blue",
                )
            )
            self._emit_advisory("WARNING", f"2D render failed for {rec.name}: {exc}")
        self._render_3d_only()

    def _render_energy_tab(self) -> None:
        view = self.query_one("#energy-detail-view", Static)
        grp = self.selected_group
        selected = self.selected_record
        if grp is None or not self._displayed_records:
            view.update(
                "[dim]Select a molecule to inspect energies and Boltzmann populations.[/dim]"
            )
            return

        is_gibbs = grp.basis is EnergyBasis.GIBBS
        rel_label = "ΔG (kcal/mol)" if is_gibbs else "ΔE (kcal/mol)"
        basis_name = "Gibbs (G)" if is_gibbs else "Electronic (E)"

        summary_line = Text()
        summary_line.append(f"{grp.mol_id}", style="bold cyan")
        summary_line.append(f"  |  Basis: {basis_name} @ {grp.temperature_k:g} K")
        if grp.n_eff is not None:
            summary_line.append("  |  N_eff: ", style="bold")
            summary_line.append(f"{grp.n_eff:.2f}", style="bold green")
        if grp.energy_span_kcal_mol is not None:
            summary_line.append("  |  Span: ", style="bold")
            summary_line.append(f"{grp.energy_span_kcal_mol:.3f} kcal/mol", style="yellow")
        if grp.min_energy_hartree is not None:
            summary_line.append(f"  |  Min: {grp.min_energy_hartree:.6f} Ha", style="dim")

        rel_vals = [
            v
            for rec in self._displayed_records
            if (v := rec.rel_energy_kcal_mol(grp.basis)) is not None and math.isfinite(v)
        ]
        max_rel = max(rel_vals) if rel_vals else 0.0

        chart = Table(show_header=True, header_style="bold", box=None, expand=True, pad_edge=False)
        chart.add_column("Conformer", style="cyan", no_wrap=True)
        chart.add_column(rel_label, justify="right", no_wrap=True)
        chart.add_column("Energy Bar", style="yellow", no_wrap=True)
        chart.add_column("Boltz %", justify="right", no_wrap=True)
        chart.add_column("Cum %", justify="right", style="dim", no_wrap=True)
        chart.add_column("Population Ladder", style="green", no_wrap=True)

        for rec in self._displayed_records[:30]:
            is_cur = selected is not None and rec.index == selected.index
            marker = "▶ " if is_cur else "  "
            name_cell = Text(f"{marker}{rec.name}", style="bold cyan" if is_cur else "cyan")

            rel = rec.rel_energy_kcal_mol(grp.basis)
            if rel is not None and math.isfinite(rel):
                rel_str = f"{rel:.3f}"
                e_frac = (rel / max_rel) if max_rel > 1e-9 else 0.0
                e_bar = _fraction_bar(e_frac, width=16) or "▏"
            else:
                rel_str = "-"
                e_bar = ""

            boltz_str = (
                f"{rec.boltzmann_weight * 100.0:.1f}%" if rec.boltzmann_weight is not None else "-"
            )
            cum_str = (
                f"{rec.cumulative_weight * 100.0:.1f}%"
                if rec.cumulative_weight is not None
                else "-"
            )
            pop_bar = _fraction_bar(rec.boltzmann_weight, width=18)
            chart.add_row(name_cell, rel_str, e_bar, boltz_str, cum_str, pop_bar)

        parts: list[RenderableType] = [summary_line, Text(""), chart]
        if len(self._displayed_records) > 30:
            parts.append(
                Text(
                    f"... showing first 30 of {len(self._displayed_records)} conformers.",
                    style="dim",
                )
            )
        if grp.warnings:
            parts.append(Text(""))
            for warn in grp.warnings:
                parts.append(Text(f"⚠ {warn}", style="yellow"))
        view.update(Group(*parts))

    def _render_thermo_tab(self) -> None:
        view = self.query_one("#thermo-detail-view", Static)
        rec = self.selected_record
        if rec is None:
            view.update("[dim]Select a conformer to inspect thermochemistry.[/dim]")
            return

        props = rec.properties
        has_thermo = any(
            v is not None
            for v in (
                rec.g_hartree,
                rec.h_hartree,
                rec.zpe_hartree,
                rec.s_hartree_per_k,
                rec.thermo_model,
                rec.n_imaginary_modes,
                rec.thermo_failed,
            )
        )
        if not has_thermo:
            view.update(
                Panel(
                    Text(
                        "No thermochemistry terms recorded on this conformer.\n"
                        "Run 'auto3d thermo <file.sdf>' to compute ZPE, H, S, and G.",
                        style="dim",
                    ),
                    title=f"[bold]Thermochemistry ({escape_markup(rec.name)})[/bold]",
                    border_style="blue",
                )
            )
            return

        grid = Table.grid(padding=(0, 2))
        grid.add_column(style="bold", no_wrap=True)
        grid.add_column()

        def _ha_row(label: str, val: float | None, *, include_kcal: bool = False) -> None:
            if val is None:
                return
            txt = f"{val:.6f} Ha"
            if include_kcal:
                txt += f"  ({val * HARTREE_TO_KCAL_PER_MOL:.3f} kcal/mol)"
            grid.add_row(label, txt)

        _ha_row("Electronic E:", rec.e_hartree)
        _ha_row("ZPE:", rec.zpe_hartree, include_kcal=True)
        _ha_row("Enthalpy H:", rec.h_hartree)
        if rec.s_hartree_per_k is not None:
            grid.add_row("Entropy S:", f"{rec.s_hartree_per_k:.6e} Ha/K")
            temp_for_ts = (
                rec.temperature_k if rec.temperature_k is not None else STANDARD_TEMPERATURE_K
            )
            ts_ha = temp_for_ts * rec.s_hartree_per_k
            grid.add_row(
                "T·S:",
                f"{ts_ha:.6f} Ha  ({ts_ha * HARTREE_TO_KCAL_PER_MOL:.3f} kcal/mol @ {temp_for_ts:g} K)",
            )
        _ha_row("Gibbs G:", rec.g_hartree)

        if rec.temperature_k is not None:
            grid.add_row("Temperature:", f"{rec.temperature_k:g} K")
        pressure = props.get(PropertyKey.PRESSURE_PA.value)
        if pressure is not None:
            grid.add_row("Pressure:", f"{escape_markup(pressure)} Pa")
        if rec.symmetry_number is not None:
            grid.add_row("Symmetry σ:", str(rec.symmetry_number))
        if rec.thermo_linearity is not None:
            grid.add_row("Linearity:", escape_markup(rec.thermo_linearity))

        vib_modes = props.get(PropertyKey.THERMO_VIB_MODES.value)
        if vib_modes is not None:
            grid.add_row("Vibrational Modes:", escape_markup(vib_modes))
        raised = props.get(PropertyKey.N_RAISED_MODES.value)
        if raised is not None:
            grid.add_row("Raised Low Modes:", escape_markup(raised))

        if rec.n_imaginary_modes is not None:
            imag_txt = str(rec.n_imaginary_modes)
            if rec.max_imaginary_cm is not None and rec.n_imaginary_modes > 0:
                imag_txt += f"  (max {rec.max_imaginary_cm:.1f} cm⁻¹)"
            inverted = props.get(PropertyKey.N_INVERTED_IMAGINARY_MODES.value)
            if inverted is not None and inverted != "0":
                imag_txt += f"  [inverted: {escape_markup(inverted)}]"
            grid.add_row("Imaginary Modes:", imag_txt)

        if rec.is_transition_state is True or rec.thermo_failed == "transition_state":
            grid.add_row(
                "Stationary Point:", "[bold yellow]Transition State / Saddle Point[/bold yellow]"
            )
        elif rec.thermo_failed:
            grid.add_row(
                "Thermo Status:", f"[bold red]{escape_markup(rec.thermo_failed)}[/bold red]"
            )
        else:
            grid.add_row("Stationary Point:", "[green]Local Minimum[/green]")

        if rec.thermo_model is not None:
            grid.add_row("Model:", escape_markup(rec.thermo_model))
        convention = props.get(PropertyKey.THERMO_CONVENTION.value)
        if convention is not None:
            grid.add_row("Convention:", escape_markup(convention))
        std_state = props.get(PropertyKey.THERMO_STANDARD_STATE.value)
        if std_state is not None:
            grid.add_row("Standard State:", escape_markup(std_state))

        view.update(
            Panel(
                grid,
                title=f"[bold]Thermochemistry ({escape_markup(rec.name)})[/bold]",
                border_style="cyan",
                padding=(0, 1),
            )
        )

    def _render_props_tab(self) -> None:
        table = self.query_one("#inspector-props-table", DataTable)
        table.clear(columns=False)
        rec = self.selected_record
        if rec is None:
            return
        for key in sorted(rec.properties):
            table.add_row(Text(key, style="cyan"), Text(rec.properties[key]))

    # ======================== Event Handlers ========================

    @on(Button.Pressed, "#inspector-load-btn")
    def _on_load_clicked(self) -> None:
        raw = self.query_one("#inspector-path-input", Input).value.strip()
        if raw:
            self.load_path(raw)

    @on(Input.Submitted, "#inspector-path-input")
    def _on_path_submitted(self, event: Input.Submitted) -> None:
        raw = event.value.strip()
        if raw:
            self.load_path(raw)

    @on(Input.Changed, "#inspector-search-input")
    def _on_search_changed(self, event: Input.Changed) -> None:
        self._search_query = event.value
        self._apply_filters_and_refresh()

    @on(Select.Changed, "#inspector-basis-select")
    def _on_basis_changed(self, event: Select.Changed) -> None:
        if event.value == _SELECT_NULL:
            return
        val = str(event.value)
        if val in ("auto", "electronic", "gibbs"):
            basis_val: BasisChoice = (
                "auto" if val == "auto" else ("electronic" if val == "electronic" else "gibbs")
            )
            if basis_val != self._basis:
                self._basis = basis_val
                self._reanalyze_loaded()

    @on(Select.Changed, "#inspector-sort-select")
    def _on_sort_changed(self, event: Select.Changed) -> None:
        if event.value == _SELECT_NULL:
            return
        val = str(event.value)
        if val in ("energy", "boltzmann", "fmax", "index"):
            self._sort_by = (
                "energy"
                if val == "energy"
                else ("boltzmann" if val == "boltzmann" else ("fmax" if val == "fmax" else "index"))
            )
            self._populate_conformer_table()
            self._refresh_detail_views()

    @on(Input.Submitted, "#inspector-temp-input")
    def _on_temp_submitted(self, event: Input.Submitted) -> None:
        self._parse_and_apply_temperature(event.value)

    @on(Input.Changed, "#inspector-temp-input")
    def _on_temp_changed(self, event: Input.Changed) -> None:
        if self._syncing_controls:
            return
        raw = event.value.strip()
        if not raw:
            if self._temperature_k is not None:
                self._temperature_k = None
                self._reanalyze_loaded()
            else:
                self._update_status_bar()
            return
        status = self.query_one("#inspector-status", Static)
        try:
            temp = float(raw)
        except ValueError:
            status.update(
                f"[red]✗ Invalid temperature {escape_markup(raw)!r}: "
                "must be a positive finite number (K).[/red]"
            )
            return
        if not (math.isfinite(temp) and temp > 0.0):
            status.update(
                f"[red]✗ Invalid temperature {escape_markup(raw)!r}: "
                "must be > 0 and finite (K).[/red]"
            )
            return
        if (
            self._temperature_k is None
            and self._dataset is not None
            and math.isclose(temp, self._dataset.temperature_k, rel_tol=1e-6, abs_tol=1e-6)
        ):
            self._update_status_bar()
            return
        if self._temperature_k is None or not math.isclose(
            temp, self._temperature_k, rel_tol=1e-9, abs_tol=0.0
        ):
            self._temperature_k = temp
            self._reanalyze_loaded()
        else:
            self._update_status_bar()

    def _parse_and_apply_temperature(self, raw: str) -> None:
        text = raw.strip()
        status = self.query_one("#inspector-status", Static)
        if not text:
            self._temperature_k = None
            self._reanalyze_loaded()
            return
        try:
            temp = float(text)
            if not (math.isfinite(temp) and temp > 0.0):
                raise ValueError("Temperature must be a positive finite number.")
        except ValueError as exc:
            status.update(
                f"[red]✗ Invalid temperature {escape_markup(text)!r}: {escape_markup(str(exc))}[/red]"
            )
            return
        self._temperature_k = temp
        self._reanalyze_loaded()

    @on(Switch.Changed, "#inspector-conv-switch")
    def _on_conv_switch(self, event: Switch.Changed) -> None:
        self._converged_only = event.value
        self._apply_filters_and_refresh()

    @on(Switch.Changed, "#inspector-no-ts-switch")
    def _on_no_ts_switch(self, event: Switch.Changed) -> None:
        self._exclude_ts = event.value
        self._apply_filters_and_refresh()

    @on(Button.Pressed, "#inspector-export-btn")
    def _on_export_btn(self) -> None:
        self.open_export_modal()

    @on(DataTable.RowHighlighted, "#inspector-mol-table")
    def _on_mol_highlighted(self, event: DataTable.RowHighlighted) -> None:
        if self._populating_mols:
            return
        if 0 <= event.cursor_row < len(self._displayed_groups):
            new_id = self._displayed_groups[event.cursor_row].mol_id
            if new_id != self._selected_mol_id:
                self._selected_mol_id = new_id
                self._selected_record_idx = 0
                self._populate_conformer_table()
                self._refresh_detail_views()

    @on(DataTable.RowSelected, "#inspector-mol-table")
    def _on_mol_selected(self, event: DataTable.RowSelected) -> None:
        if self._populating_mols:
            return
        if 0 <= event.cursor_row < len(self._displayed_groups):
            self._selected_mol_id = self._displayed_groups[event.cursor_row].mol_id
            self._selected_record_idx = 0
            self._populate_conformer_table()
            self._refresh_detail_views()

    @on(DataTable.RowHighlighted, "#inspector-conf-table")
    def _on_conf_highlighted(self, event: DataTable.RowHighlighted) -> None:
        if self._populating_confs:
            return
        if 0 <= event.cursor_row < len(self._displayed_records):
            self._selected_record_idx = event.cursor_row
            self._refresh_detail_views()

    @on(DataTable.RowSelected, "#inspector-conf-table")
    def _on_conf_selected(self, event: DataTable.RowSelected) -> None:
        if self._populating_confs:
            return
        if 0 <= event.cursor_row < len(self._displayed_records):
            self._selected_record_idx = event.cursor_row
            self._refresh_detail_views()

    @on(Button.Pressed, "#rot-yaw-left")
    def _on_rot_yaw_left(self) -> None:
        self.rotate_3d(delta_yaw=-15.0)

    @on(Button.Pressed, "#rot-yaw-right")
    def _on_rot_yaw_right(self) -> None:
        self.rotate_3d(delta_yaw=15.0)

    @on(Button.Pressed, "#rot-pitch-up")
    def _on_rot_pitch_up(self) -> None:
        self.rotate_3d(delta_pitch=15.0)

    @on(Button.Pressed, "#rot-pitch-down")
    def _on_rot_pitch_down(self) -> None:
        self.rotate_3d(delta_pitch=-15.0)

    @on(Button.Pressed, "#rot-reset")
    def _on_rot_reset(self) -> None:
        self.reset_3d_view()

    @on(Button.Pressed, "#rot-toggle-h")
    def _on_rot_toggle_h(self) -> None:
        self.toggle_hydrogens()


__all__ = [
    "ExportModal",
    "InspectorPane",
]
