"""Unicode Braille 2D and 3D molecular terminal renderers (lazy RDKit only inside functions)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Final

from rich.text import Text

if TYPE_CHECKING:
    from rdkit import Chem

# Unicode Braille U+2800 bit layout: 2 columns x 4 rows per character cell
_BRAILLE_BASE: Final[int] = 0x2800
_BRAILLE_BITS: Final[tuple[tuple[int, int], ...]] = (
    (0x01, 0x08),
    (0x02, 0x10),
    (0x04, 0x20),
    (0x40, 0x80),
)

_CPK_COLORS: Final[dict[str, str]] = {
    "H": "white",
    "C": "grey70",
    "N": "bright_blue",
    "O": "bright_red",
    "S": "yellow",
    "F": "bright_green",
    "Cl": "green",
    "Br": "red",
    "I": "magenta",
    "P": "dark_orange",
    "B": "cyan",
    "Si": "cyan",
    "Pd": "bright_cyan",
    "Se": "dark_orange",
    "As": "magenta",
}


class _BrailleCanvas:
    """2x4 subpixel Unicode Braille canvas with per-cell depth/color and atom-label overlay."""

    def __init__(self, width: int, height: int) -> None:
        self.width = max(8, int(width))
        self.height = max(4, int(height))
        self.px_w = self.width * 2
        self.px_h = self.height * 4
        self._bits: list[list[int]] = [[0] * self.width for _ in range(self.height)]
        self._styles: list[list[str]] = [[""] * self.width for _ in range(self.height)]
        self._depth: list[list[float]] = [[-1e9] * self.width for _ in range(self.height)]
        self._labels: dict[tuple[int, int], tuple[str, str, float]] = {}

    def set_pixel(self, px: int, py: int, *, style: str = "white", z: float = 0.0) -> None:
        if px < 0 or py < 0 or px >= self.px_w or py >= self.px_h:
            return
        cx = px // 2
        cy = py // 4
        dx = px % 2
        dy = py % 4
        self._bits[cy][cx] |= _BRAILLE_BITS[dy][dx]
        if z >= self._depth[cy][cx]:
            self._depth[cy][cx] = z
            self._styles[cy][cx] = style

    def draw_line(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        *,
        style: str = "white",
        z0: float = 0.0,
        z1: float = 0.0,
        dashed: bool = False,
    ) -> None:
        ix0, iy0 = round(x0), round(y0)
        ix1, iy1 = round(x1), round(y1)
        dx = abs(ix1 - ix0)
        dy = abs(iy1 - iy0)
        steps = max(dx, dy)
        if steps == 0:
            self.set_pixel(ix0, iy0, style=style, z=max(z0, z1))
            return
        for i in range(steps + 1):
            if dashed and (i % 3 == 2):
                continue
            t = i / steps
            px = round(x0 + (x1 - x0) * t)
            py = round(y0 + (y1 - y0) * t)
            z = z0 + (z1 - z0) * t
            self.set_pixel(px, py, style=style, z=z)

    def place_label(
        self,
        cx: int,
        cy: int,
        text: str,
        *,
        style: str,
        z: float = 0.0,
    ) -> None:
        if cy < 0 or cy >= self.height or not text:
            return
        start_x = max(0, min(self.width - len(text), cx))
        for offset, ch in enumerate(text):
            pos = (start_x + offset, cy)
            prev = self._labels.get(pos)
            if prev is None or z >= prev[2]:
                self._labels[pos] = (ch, style, z)

    def to_text(self) -> Text:
        out = Text()
        for cy in range(self.height):
            if cy > 0:
                out.append("\n")
            for cx in range(self.width):
                label = self._labels.get((cx, cy))
                if label is not None:
                    out.append(label[0], style=label[1])
                else:
                    bits = self._bits[cy][cx]
                    if bits:
                        out.append(chr(_BRAILLE_BASE | bits), style=self._styles[cy][cx])
                    else:
                        out.append(" ")
        return out


def _cpk_style(symbol: str, *, depth_prefix: str = "") -> str:
    base = _CPK_COLORS.get(symbol, "white")
    if depth_prefix == "bold":
        return f"bold {base}"
    if depth_prefix == "dim":
        return f"dim {base}"
    return base


def _depth_style(z_norm: float) -> tuple[str, str]:
    """Map normalized depth ``z_norm`` in ``[-1, 1]`` to ``(bond_style, atom_prefix)``."""
    if z_norm >= 0.30:
        return ("bold white", "bold")
    if z_norm <= -0.30:
        return ("dim white", "dim")
    return ("white", "")


def _project_points(
    coords: list[tuple[float, float]],
    px_w: int,
    px_h: int,
    *,
    margin_x: float = 4.0,
    margin_y: float = 4.0,
) -> list[tuple[float, float]]:
    if not coords:
        return []
    xs = [p[0] for p in coords]
    ys = [p[1] for p in coords]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    span_x = max_x - min_x
    span_y = max_y - min_y
    cx = 0.5 * (min_x + max_x)
    cy = 0.5 * (min_y + max_y)

    usable_w = max(2.0, px_w - 2.0 * margin_x)
    usable_h = max(2.0, px_h - 2.0 * margin_y)
    if span_x < 1e-6 and span_y < 1e-6:
        scale = 1.0
    else:
        scale_x = usable_w / span_x if span_x >= 1e-6 else usable_h / span_y
        scale_y = usable_h / span_y if span_y >= 1e-6 else usable_w / span_x
        scale = min(scale_x, scale_y)

    mid_x = 0.5 * (px_w - 1)
    mid_y = 0.5 * (px_h - 1)
    return [(mid_x + (x - cx) * scale, mid_y - (y - cy) * scale) for x, y in coords]


def _draw_bond(
    canvas: _BrailleCanvas,
    p0: tuple[float, float],
    p1: tuple[float, float],
    bond_order: float,
    is_aromatic: bool,
    *,
    style: str,
    z0: float = 0.0,
    z1: float = 0.0,
) -> None:
    x0, y0 = p0
    x1, y1 = p1
    dx = x1 - x0
    dy = y1 - y0
    length = math.hypot(dx, dy)
    if length < 1e-6:
        canvas.set_pixel(round(x0), round(y0), style=style, z=max(z0, z1))
        return
    nx = -dy / length
    ny = dx / length

    if is_aromatic:
        canvas.draw_line(x0, y0, x1, y1, style=style, z0=z0, z1=z1)
        off = 1.4
        canvas.draw_line(
            x0 + nx * off,
            y0 + ny * off,
            x1 + nx * off,
            y1 + ny * off,
            style=style,
            z0=z0,
            z1=z1,
            dashed=True,
        )
    elif bond_order >= 2.5:
        canvas.draw_line(x0, y0, x1, y1, style=style, z0=z0, z1=z1)
        off = 1.7
        canvas.draw_line(
            x0 + nx * off, y0 + ny * off, x1 + nx * off, y1 + ny * off, style=style, z0=z0, z1=z1
        )
        canvas.draw_line(
            x0 - nx * off, y0 - ny * off, x1 - nx * off, y1 - ny * off, style=style, z0=z0, z1=z1
        )
    elif bond_order >= 1.5:
        off = 1.0
        canvas.draw_line(
            x0 + nx * off, y0 + ny * off, x1 + nx * off, y1 + ny * off, style=style, z0=z0, z1=z1
        )
        canvas.draw_line(
            x0 - nx * off, y0 - ny * off, x1 - nx * off, y1 - ny * off, style=style, z0=z0, z1=z1
        )
    else:
        canvas.draw_line(x0, y0, x1, y1, style=style, z0=z0, z1=z1)


def render_2d_braille(mol: Chem.Mol, *, width: int = 44, height: int = 16) -> Text:
    """Render a 2D molecular depiction on a Unicode Braille canvas with CPK heteroatom labels."""
    from rdkit import Chem
    from rdkit.Chem import rdDepictor

    if mol is None or mol.GetNumAtoms() == 0:
        return Text("No atoms to display.", style="dim")

    work = Chem.Mol(mol)
    has_heavy = any(atom.GetAtomicNum() > 1 for atom in work.GetAtoms())
    if has_heavy:
        try:
            work = Chem.RemoveHs(work)
        except Exception:
            pass

    work.RemoveAllConformers()
    try:
        rdDepictor.Compute2DCoords(work)
    except Exception:
        return Text("Unable to compute 2D coordinates.", style="dim")

    conf = work.GetConformer()
    n_atoms = work.GetNumAtoms()
    raw_xy = [
        (float(conf.GetAtomPosition(i).x), float(conf.GetAtomPosition(i).y)) for i in range(n_atoms)
    ]
    if any(not (math.isfinite(x) and math.isfinite(y)) for x, y in raw_xy):
        return Text("Conformer contains non-finite coordinates.", style="dim")

    canvas = _BrailleCanvas(width, height)
    pts = _project_points(raw_xy, canvas.px_w, canvas.px_h)
    if any(not (math.isfinite(px) and math.isfinite(py)) for px, py in pts):
        return Text("Conformer contains non-finite coordinates.", style="dim")

    visible_degree = [0] * n_atoms
    for bond in work.GetBonds():
        a0 = bond.GetBeginAtomIdx()
        a1 = bond.GetEndAtomIdx()
        visible_degree[a0] += 1
        visible_degree[a1] += 1
        _draw_bond(
            canvas,
            pts[a0],
            pts[a1],
            bond.GetBondTypeAsDouble(),
            bond.GetIsAromatic(),
            style="grey70",
        )

    for idx, atom in enumerate(work.GetAtoms()):
        sym = atom.GetSymbol()
        charge = atom.GetFormalCharge()
        show_label = sym != "C" or visible_degree[idx] == 0 or charge != 0
        if not show_label:
            continue
        label = sym
        if charge > 0:
            label += "+" if charge == 1 else f"+{charge}"
        elif charge < 0:
            label += "-" if charge == -1 else f"{charge}"
        px, py = pts[idx]
        cx = round(px / 2.0) - (len(label) // 2)
        cy = round(py / 4.0)
        canvas.place_label(cx, cy, label, style=_cpk_style(sym, depth_prefix="bold"), z=1.0)

    return canvas.to_text()


def render_3d_braille(
    mol: Chem.Mol,
    *,
    yaw_deg: float = 20.0,
    pitch_deg: float = 15.0,
    width: int = 44,
    height: int = 16,
    show_hydrogens: bool = False,
) -> Text:
    """Project a 3D conformer via yaw/pitch orthographic rotation onto a depth-shaded Braille canvas."""
    if mol is None or mol.GetNumAtoms() == 0:
        return Text("No atoms to display.", style="dim")
    if mol.GetNumConformers() == 0 or not mol.GetConformer().Is3D():
        return Text("No 3D conformer coordinates available.", style="dim")

    conf = mol.GetConformer()
    has_heavy = any(atom.GetAtomicNum() > 1 for atom in mol.GetAtoms())
    keep_indices = [
        atom.GetIdx()
        for atom in mol.GetAtoms()
        if show_hydrogens or not has_heavy or atom.GetAtomicNum() > 1
    ]
    if not keep_indices:
        return Text("No atoms to display.", style="dim")

    index_map = {orig: pos for pos, orig in enumerate(keep_indices)}

    yaw_f = float(yaw_deg)
    pitch_f = float(pitch_deg)
    if not (math.isfinite(yaw_f) and math.isfinite(pitch_f)):
        return Text("Conformer contains non-finite coordinates.", style="dim")

    yaw = math.radians(yaw_f)
    pitch = math.radians(pitch_f)
    cy_r, sy_r = math.cos(yaw), math.sin(yaw)
    cp_r, sp_r = math.cos(pitch), math.sin(pitch)

    raw_coords = [
        (
            float((p := conf.GetAtomPosition(i)).x),
            float(p.y),
            float(p.z),
        )
        for i in keep_indices
    ]
    if any(
        not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)) for x, y, z in raw_coords
    ):
        return Text("Conformer contains non-finite coordinates.", style="dim")

    n_keep = len(raw_coords)
    mean_x = sum(x for x, _, _ in raw_coords) / n_keep
    mean_y = sum(y for _, y, _ in raw_coords) / n_keep
    mean_z = sum(z for _, _, z in raw_coords) / n_keep
    if not (math.isfinite(mean_x) and math.isfinite(mean_y) and math.isfinite(mean_z)):
        return Text("Conformer contains non-finite coordinates.", style="dim")

    rotated_xy: list[tuple[float, float]] = []
    rotated_z: list[float] = []
    for rx, ry, rz in raw_coords:
        x = rx - mean_x
        y = ry - mean_y
        z = rz - mean_z
        # Yaw around Y axis
        x1 = cy_r * x + sy_r * z
        z1 = -sy_r * x + cy_r * z
        # Pitch around X axis
        y2 = cp_r * y - sp_r * z1
        z2 = sp_r * y + cp_r * z1
        if not (math.isfinite(x1) and math.isfinite(y2) and math.isfinite(z2)):
            return Text("Conformer contains non-finite coordinates.", style="dim")
        rotated_xy.append((x1, y2))
        rotated_z.append(z2)

    z_min = min(rotated_z)
    z_max = max(rotated_z)
    z_span = z_max - z_min
    if not math.isfinite(z_span):
        return Text("Conformer contains non-finite coordinates.", style="dim")
    z_norms = [0.0 if z_span < 1e-6 else (2.0 * (z - z_min) / z_span - 1.0) for z in rotated_z]

    canvas = _BrailleCanvas(width, height)
    pts = _project_points(rotated_xy, canvas.px_w, canvas.px_h)
    if any(not (math.isfinite(px) and math.isfinite(py)) for px, py in pts):
        return Text("Conformer contains non-finite coordinates.", style="dim")

    # Collect and depth-sort bonds back-to-front (painter's order)
    visible_degree = [0] * len(keep_indices)
    bonds_to_draw: list[tuple[float, int, int, float, bool]] = []
    for bond in mol.GetBonds():
        i0 = index_map.get(bond.GetBeginAtomIdx())
        i1 = index_map.get(bond.GetEndAtomIdx())
        if i0 is None or i1 is None:
            continue
        visible_degree[i0] += 1
        visible_degree[i1] += 1
        z_mid = 0.5 * (z_norms[i0] + z_norms[i1])
        bonds_to_draw.append((z_mid, i0, i1, bond.GetBondTypeAsDouble(), bond.GetIsAromatic()))
    bonds_to_draw.sort(key=lambda item: item[0])

    for z_mid, i0, i1, order, aromatic in bonds_to_draw:
        bond_style, _ = _depth_style(z_mid)
        _draw_bond(
            canvas,
            pts[i0],
            pts[i1],
            order,
            aromatic,
            style=bond_style,
            z0=z_norms[i0],
            z1=z_norms[i1],
        )

    # Depth-sort atom labels back-to-front
    atom_order = sorted(range(len(keep_indices)), key=lambda pos: z_norms[pos])
    for pos in atom_order:
        atom = mol.GetAtomWithIdx(keep_indices[pos])
        sym = atom.GetSymbol()
        charge = atom.GetFormalCharge()
        show_label = sym != "C" or visible_degree[pos] == 0 or charge != 0
        if not show_label:
            continue
        label = sym
        if charge > 0:
            label += "+" if charge == 1 else f"+{charge}"
        elif charge < 0:
            label += "-" if charge == -1 else f"{charge}"
        _, prefix = _depth_style(z_norms[pos])
        px, py = pts[pos]
        cx = round(px / 2.0) - (len(label) // 2)
        cy = round(py / 4.0)
        canvas.place_label(
            cx,
            cy,
            label,
            style=_cpk_style(sym, depth_prefix=prefix),
            z=z_norms[pos] + 0.05,
        )

    return canvas.to_text()


__all__ = [
    "render_2d_braille",
    "render_3d_braille",
]
