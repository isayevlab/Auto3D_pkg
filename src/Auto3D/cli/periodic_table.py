"""Compact 18-column Periodic Table Rich renderable (pure stdlib + Rich; zero torch/RDKit)."""

from __future__ import annotations

from collections.abc import Collection
from typing import Final

from rich.console import Group, RenderableType
from rich.markup import escape as escape_markup
from rich.panel import Panel
from rich.text import Text

from Auto3D.engines.potentials.spec import ELEMENT_SYMBOLS, format_elements

# 18-column main periodic table rows (0 = empty cell, -1 = lanthanide marker, -2 = actinide marker)
_MAIN_ROWS: Final[tuple[tuple[int, ...], ...]] = (
    (1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2),
    (3, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 5, 6, 7, 8, 9, 10),
    (11, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 13, 14, 15, 16, 17, 18),
    tuple(range(19, 37)),
    tuple(range(37, 55)),
    (55, 56, -1, *range(72, 87)),
    (87, 88, -2, *range(104, 119)),
)

_LANTHANIDES: Final[tuple[int, ...]] = tuple(range(57, 72))
_ACTINIDES: Final[tuple[int, ...]] = tuple(range(89, 104))


def format_element_summary(supported_elements: Collection[int] | None) -> str:
    """Format atomic numbers as a compact human summary string."""
    if supported_elements is None:
        return "Model-defined"
    unique = sorted({int(z) for z in supported_elements if 1 <= int(z) <= 118})
    if not unique:
        return "None"
    noun = "element" if len(unique) == 1 else "elements"
    return f"{len(unique)} {noun}: {format_elements(unique)}"


def _element_cell(
    z: int,
    *,
    supported: frozenset[int],
    highlighted: frozenset[int],
) -> tuple[str, str]:
    if z == 0:
        return ("   ", "")
    if z == -1:
        return (" * ", "dim")
    if z == -2:
        return ("** ", "dim")

    sym = ELEMENT_SYMBOLS.get(z, f"{z}")
    cell = f"{sym:>2} "
    is_supported = z in supported
    is_highlighted = z in highlighted

    if is_highlighted:
        if is_supported:
            return (cell, "bold black on bright_green")
        return (cell, "bold white on red")
    if is_supported:
        return (cell, "bold bright_cyan")
    return (cell, "dim")


def render_periodic_table(
    supported_elements: Collection[int],
    *,
    title: str = "Element Coverage",
    highlight_elements: Collection[int] | None = None,
) -> RenderableType:
    """Render a compact 18-column Periodic Table highlighting supported (and input) elements."""
    supported = frozenset(int(z) for z in supported_elements if 1 <= int(z) <= 118)
    highlighted = (
        frozenset(int(z) for z in highlight_elements if 1 <= int(z) <= 118)
        if highlight_elements is not None
        else frozenset()
    )
    active = supported | highlighted

    lines: list[Text] = []
    for row in _MAIN_ROWS:
        line = Text()
        for z in row:
            txt, style = _element_cell(z, supported=supported, highlighted=highlighted)
            line.append(txt, style=style)
        lines.append(line)

    show_lan = any(z in active for z in _LANTHANIDES)
    show_act = any(z in active for z in _ACTINIDES)
    if show_lan or show_act:
        lines.append(Text(""))
    if show_lan:
        lan_line = Text("      *  ", style="dim")
        for z in _LANTHANIDES:
            txt, style = _element_cell(z, supported=supported, highlighted=highlighted)
            lan_line.append(txt, style=style)
        lines.append(lan_line)
    if show_act:
        act_line = Text("     **  ", style="dim")
        for z in _ACTINIDES:
            txt, style = _element_cell(z, supported=supported, highlighted=highlighted)
            act_line.append(txt, style=style)
        lines.append(act_line)

    legend = Text()
    legend.append("■ ", style="bold bright_cyan")
    legend.append("Supported", style="bold")
    legend.append("   ")
    legend.append("■ ", style="dim")
    legend.append("Unsupported", style="dim")
    if highlighted:
        legend.append("   ")
        legend.append(" In ", style="bold black on bright_green")
        legend.append(" Present & supported", style="dim")
        legend.append("   ")
        legend.append(" Ex ", style="bold white on red")
        legend.append(" Present & unsupported", style="dim")

    summary = Text(format_element_summary(supported), style="dim")
    body = Group(*lines, Text(""), legend, summary)
    return Panel(
        body,
        title=f"[bold]{escape_markup(title)}[/bold]",
        border_style="cyan",
        padding=(0, 1),
    )


__all__ = [
    "format_element_summary",
    "render_periodic_table",
]
