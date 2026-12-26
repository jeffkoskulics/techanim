"""Load GDSII/OASIS layouts, select high-density tiles, and rasterize stacked heightmaps.

Built-in open-source PDK layer-number conventions:
- SKY130_STACK: SkyWater 130nm PDK (google/skywater-pdk, Apache-2.0 License)
- GF180_STACK: GlobalFoundries 180nm MCU PDK (google/gf180mcu-pdk, Apache-2.0 License)
- GENERIC_STACK: Synthetic integer layer map (MIT License, this repository)

Contains no Manim imports so layout geometry and heightmap physics stay decoupled from scenes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import gdstk
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage


BBox = tuple[float, float, float, float]  # (xmin, ymin, xmax, ymax) in micrometers


@dataclass(frozen=True)
class LayerSpec:
    """Physical and material specification for one GDS/OASIS layer."""

    name: str
    layer: int
    datatype: int = 0
    thickness_nm: float = 120.0
    material: str = "Cu"
    atomic_number: float = 29.0
    se_yield: float = 1.18
    is_via: bool = False
    planarization: float = 0.25

    @property
    def key(self) -> tuple[int, int]:
        return (self.layer, self.datatype)


@dataclass(frozen=True)
class LayerStack:
    """Ordered bottom-to-top semiconductor process layer stack."""

    name: str
    layers: tuple[LayerSpec, ...]
    substrate_material: str = "SiO2"
    substrate_z: float = 10.8
    substrate_se_yield: float = 0.85

    def layer_keys(self) -> set[tuple[int, int]]:
        return {spec.key for spec in self.layers}

    def by_name(self) -> dict[str, LayerSpec]:
        return {spec.name: spec for spec in self.layers}

    def filter_layers(self, names: Iterable[str]) -> LayerStack:
        wanted = set(names)
        kept = tuple(spec for spec in self.layers if spec.name in wanted)
        if not kept:
            raise ValueError(f"None of {sorted(wanted)} exist in layer stack '{self.name}'")
        return LayerStack(
            name=f"{self.name}[subset]",
            layers=kept,
            substrate_material=self.substrate_material,
            substrate_z=self.substrate_z,
            substrate_se_yield=self.substrate_se_yield,
        )


GENERIC_STACK = LayerStack(
    name="generic",
    layers=(
        LayerSpec("diff", 1, 0, thickness_nm=45.0, material="Si", atomic_number=14.0, se_yield=0.96, planarization=0.10),
        LayerSpec("poly", 2, 0, thickness_nm=110.0, material="polySi", atomic_number=14.0, se_yield=1.03, planarization=0.15),
        LayerSpec("contact", 3, 0, thickness_nm=140.0, material="W", atomic_number=74.0, se_yield=1.36, is_via=True, planarization=0.20),
        LayerSpec("m1", 4, 0, thickness_nm=180.0, material="Cu", atomic_number=29.0, se_yield=1.18, planarization=0.25),
        LayerSpec("via1", 5, 0, thickness_nm=150.0, material="W", atomic_number=74.0, se_yield=1.38, is_via=True, planarization=0.25),
        LayerSpec("m2", 6, 0, thickness_nm=220.0, material="Cu", atomic_number=29.0, se_yield=1.20, planarization=0.30),
        LayerSpec("via2", 7, 0, thickness_nm=170.0, material="W", atomic_number=74.0, se_yield=1.38, is_via=True, planarization=0.30),
        LayerSpec("m3", 8, 0, thickness_nm=280.0, material="Cu", atomic_number=29.0, se_yield=1.22, planarization=0.35),
        LayerSpec("via3", 9, 0, thickness_nm=200.0, material="W", atomic_number=74.0, se_yield=1.40, is_via=True, planarization=0.35),
        LayerSpec("m4", 10, 0, thickness_nm=380.0, material="Cu", atomic_number=29.0, se_yield=1.24, planarization=0.40),
        LayerSpec("pad", 11, 0, thickness_nm=480.0, material="Al", atomic_number=13.0, se_yield=1.10, planarization=0.40),
        LayerSpec("dummy", 12, 0, thickness_nm=160.0, material="Cu", atomic_number=29.0, se_yield=1.16, planarization=0.25),
    ),
)

SKY130_STACK = LayerStack(
    name="sky130",
    layers=(
        LayerSpec("diff", 65, 20, thickness_nm=40.0, material="Si", atomic_number=14.0, se_yield=0.96, planarization=0.10),
        LayerSpec("poly", 66, 20, thickness_nm=180.0, material="polySi", atomic_number=14.0, se_yield=1.03, planarization=0.15),
        LayerSpec("licon", 66, 44, thickness_nm=220.0, material="W", atomic_number=74.0, se_yield=1.36, is_via=True, planarization=0.20),
        LayerSpec("li1", 67, 20, thickness_nm=100.0, material="TiN", atomic_number=18.7, se_yield=1.12, planarization=0.22),
        LayerSpec("mcon", 67, 44, thickness_nm=220.0, material="W", atomic_number=74.0, se_yield=1.36, is_via=True, planarization=0.25),
        LayerSpec("met1", 68, 20, thickness_nm=360.0, material="Al", atomic_number=13.0, se_yield=1.14, planarization=0.30),
        LayerSpec("via", 68, 44, thickness_nm=270.0, material="W", atomic_number=74.0, se_yield=1.38, is_via=True, planarization=0.30),
        LayerSpec("met2", 69, 20, thickness_nm=360.0, material="Al", atomic_number=13.0, se_yield=1.16, planarization=0.32),
        LayerSpec("via2", 69, 44, thickness_nm=420.0, material="W", atomic_number=74.0, se_yield=1.38, is_via=True, planarization=0.35),
        LayerSpec("met3", 70, 20, thickness_nm=845.0, material="Al", atomic_number=13.0, se_yield=1.18, planarization=0.38),
        LayerSpec("via3", 70, 44, thickness_nm=390.0, material="W", atomic_number=74.0, se_yield=1.40, is_via=True, planarization=0.38),
        LayerSpec("met4", 71, 20, thickness_nm=845.0, material="Al", atomic_number=13.0, se_yield=1.20, planarization=0.40),
        LayerSpec("via4", 71, 44, thickness_nm=505.0, material="W", atomic_number=74.0, se_yield=1.40, is_via=True, planarization=0.40),
        LayerSpec("met5", 72, 20, thickness_nm=1260.0, material="Al", atomic_number=13.0, se_yield=1.22, planarization=0.45),
        LayerSpec("pad", 76, 20, thickness_nm=1400.0, material="Al", atomic_number=13.0, se_yield=1.12, planarization=0.45),
    ),
)

GF180_STACK = LayerStack(
    name="gf180mcu",
    layers=(
        LayerSpec("comp", 22, 0, thickness_nm=50.0, material="Si", atomic_number=14.0, se_yield=0.96, planarization=0.10),
        LayerSpec("poly2", 30, 0, thickness_nm=200.0, material="polySi", atomic_number=14.0, se_yield=1.03, planarization=0.15),
        LayerSpec("contact", 33, 0, thickness_nm=260.0, material="W", atomic_number=74.0, se_yield=1.36, is_via=True, planarization=0.22),
        LayerSpec("metal1", 34, 0, thickness_nm=530.0, material="Al", atomic_number=13.0, se_yield=1.15, planarization=0.30),
        LayerSpec("via1", 35, 0, thickness_nm=350.0, material="W", atomic_number=74.0, se_yield=1.38, is_via=True, planarization=0.30),
        LayerSpec("metal2", 36, 0, thickness_nm=530.0, material="Al", atomic_number=13.0, se_yield=1.17, planarization=0.32),
        LayerSpec("via2", 38, 0, thickness_nm=350.0, material="W", atomic_number=74.0, se_yield=1.38, is_via=True, planarization=0.35),
        LayerSpec("metal3", 42, 0, thickness_nm=530.0, material="Al", atomic_number=13.0, se_yield=1.18, planarization=0.36),
        LayerSpec("via3", 40, 0, thickness_nm=350.0, material="W", atomic_number=74.0, se_yield=1.40, is_via=True, planarization=0.38),
        LayerSpec("metal4", 46, 0, thickness_nm=530.0, material="Al", atomic_number=13.0, se_yield=1.20, planarization=0.40),
        LayerSpec("via4", 41, 0, thickness_nm=450.0, material="W", atomic_number=74.0, se_yield=1.40, is_via=True, planarization=0.40),
        LayerSpec("metal5", 81, 0, thickness_nm=900.0, material="Al", atomic_number=13.0, se_yield=1.22, planarization=0.45),
        LayerSpec("pad", 37, 0, thickness_nm=1100.0, material="Al", atomic_number=13.0, se_yield=1.12, planarization=0.45),
    ),
)

BUILTIN_STACKS: dict[str, LayerStack] = {
    "generic": GENERIC_STACK,
    "sky130": SKY130_STACK,
    "gf180mcu": GF180_STACK,
}


@dataclass(frozen=True)
class TileCandidate:
    """A high-density layout crop selected for SEM rendering."""

    bbox_um: BBox
    density: float
    polygon_count: int
    score: float


@dataclass
class HeightmapStack:
    """Rasterized multi-layer topography and material properties for a layout tile."""

    height_nm: np.ndarray
    material_z: np.ndarray
    se_yield: np.ndarray
    top_layer_id: np.ndarray
    layer_masks: dict[str, np.ndarray]
    pixel_size_nm: float
    bbox_um: BBox
    stack: LayerStack
    mode: str = "conformal"
    metadata: dict[str, object] = field(default_factory=dict)

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.height_nm.shape[0]), int(self.height_nm.shape[1]))


def load_layout(path: str | Path, cell_name: str | None = None) -> tuple[gdstk.Library, gdstk.Cell]:
    """Load a GDSII (`.gds`, `.gds.gz`) or OASIS (`.oas`, `.oasis`) layout file.

    Returns `(library, selected_cell)`. When `cell_name` is None, picks the top-level
    cell with the largest bounding-box area.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Layout file not found: {file_path}")

    suffixes = [s.lower() for s in file_path.suffixes]
    if any(s in {".oas", ".oasis"} for s in suffixes):
        library = gdstk.read_oas(str(file_path))
    else:
        library = gdstk.read_gds(str(file_path))

    if cell_name is not None:
        matches = [c for c in library.cells if c.name == cell_name]
        if not matches:
            available = [c.name for c in library.cells[:10]]
            raise KeyError(f"Cell '{cell_name}' not found in {file_path.name}. Sample cells: {available}")
        return library, matches[0]

    candidates = library.top_level() or list(library.cells)
    if not candidates:
        raise ValueError(f"Layout file {file_path} contains no cells")

    def _cell_area(cell: gdstk.Cell) -> float:
        bb = cell.bounding_box()
        if bb is None:
            return -1.0
        return float((bb[1][0] - bb[0][0]) * (bb[1][1] - bb[0][1]))

    top_cell = max(candidates, key=_cell_area)
    return library, top_cell


def list_cell_layers(cell: gdstk.Cell) -> set[tuple[int, int]]:
    """Collect all `(layer, datatype)` pairs used in a cell hierarchy without flattening."""
    seen_layers: set[tuple[int, int]] = set()
    cells = [cell, *cell.dependencies(recursive=True)]
    for subcell in cells:
        if not isinstance(subcell, gdstk.Cell):
            continue
        for poly in subcell.polygons:
            seen_layers.add((int(poly.layer), int(poly.datatype)))
        for path in subcell.paths:
            for layer, dt in zip(path.layers, path.datatypes):
                seen_layers.add((int(layer), int(dt)))
    return seen_layers


def infer_layer_stack(cell: gdstk.Cell) -> LayerStack:
    """Infer the best matching `LayerStack` for the layers present in `cell`."""
    present = list_cell_layers(cell)
    if not present:
        return GENERIC_STACK

    best_stack: LayerStack | None = None
    best_overlap = 0
    for stack in (SKY130_STACK, GF180_STACK, GENERIC_STACK):
        overlap = len(present & stack.layer_keys())
        if overlap > best_overlap:
            best_overlap = overlap
            best_stack = stack

    if best_stack is not None and best_overlap > 0:
        return best_stack

    # Build a generic ascending stack from whatever layers are present.
    sorted_keys = sorted(present)
    materials = [
        ("Si", 14.0, 0.98),
        ("polySi", 14.0, 1.04),
        ("W", 74.0, 1.36),
        ("Cu", 29.0, 1.18),
        ("W", 74.0, 1.38),
        ("Cu", 29.0, 1.22),
    ]
    specs = []
    for idx, (layer, dt) in enumerate(sorted_keys):
        mat, z_val, se = materials[idx % len(materials)]
        is_via = mat == "W"
        specs.append(
            LayerSpec(
                name=f"L{layer}_{dt}",
                layer=layer,
                datatype=dt,
                thickness_nm=140.0 + 40.0 * min(idx, 6),
                material=mat,
                atomic_number=z_val,
                se_yield=se,
                is_via=is_via,
                planarization=min(0.45, 0.15 + 0.05 * idx),
            )
        )
    return LayerStack(name="inferred", layers=tuple(specs))


def _bboxes_intersect(a: BBox, b: BBox) -> bool:
    return not (a[2] < b[0] or a[0] > b[2] or a[3] < b[1] or a[1] > b[3])


def _normalize_bbox(raw: tuple[tuple[float, float], tuple[float, float]] | None) -> BBox | None:
    if raw is None:
        return None
    return (float(raw[0][0]), float(raw[0][1]), float(raw[1][0]), float(raw[1][1]))


def _reference_linear_matrix(
    rotation: float,
    magnification: float,
    x_reflection: bool,
) -> np.ndarray:
    """2x2 linear transform matching gdstk.Reference: x_reflection -> scale -> rotate."""
    c = float(np.cos(rotation))
    s = float(np.sin(rotation))
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    scale = float(magnification)
    if x_reflection:
        mat = rot @ np.array([[scale, 0.0], [0.0, -scale]], dtype=np.float64)
    else:
        mat = rot * scale
    return mat


def _transform_bbox(bbox: BBox, linear: np.ndarray, offset: np.ndarray) -> BBox:
    corners = np.array(
        [
            [bbox[0], bbox[1]],
            [bbox[0], bbox[3]],
            [bbox[2], bbox[1]],
            [bbox[2], bbox[3]],
        ],
        dtype=np.float64,
    )
    transformed = corners @ linear.T + offset
    return (
        float(transformed[:, 0].min()),
        float(transformed[:, 1].min()),
        float(transformed[:, 0].max()),
        float(transformed[:, 1].max()),
    )


def extract_polygons_in_bbox(
    cell: gdstk.Cell,
    bbox_um: BBox,
    layer_keys: set[tuple[int, int]] | None = None,
) -> dict[tuple[int, int], list[np.ndarray]]:
    """Extract polygons overlapping `bbox_um` via hierarchical bounding-box culling.

    Avoids full-chip flattening so large multi-megabyte GDSII/OASIS hierarchies can be
    cropped cleanly into high-resolution SEM tiles.
    """
    result: dict[tuple[int, int], list[np.ndarray]] = {}
    bbox_cache: dict[int, BBox | None] = {}

    def _cell_bbox(c: gdstk.Cell) -> BBox | None:
        cid = id(c)
        if cid not in bbox_cache:
            bbox_cache[cid] = _normalize_bbox(c.bounding_box())
        return bbox_cache[cid]

    def _visit(
        cur_cell: gdstk.Cell,
        linear: np.ndarray,
        offset: np.ndarray,
    ) -> None:
        local_bb = _cell_bbox(cur_cell)
        if local_bb is None:
            return
        world_bb = _transform_bbox(local_bb, linear, offset)
        if not _bboxes_intersect(world_bb, bbox_um):
            return

        # Direct polygons in this cell
        for poly in cur_cell.polygons:
            key = (int(poly.layer), int(poly.datatype))
            if layer_keys is not None and key not in layer_keys:
                continue
            pts = np.asarray(poly.points, dtype=np.float64)
            if pts.shape[0] < 3:
                continue
            wpts = pts @ linear.T + offset
            pbb = (
                float(wpts[:, 0].min()),
                float(wpts[:, 1].min()),
                float(wpts[:, 0].max()),
                float(wpts[:, 1].max()),
            )
            if _bboxes_intersect(pbb, bbox_um):
                result.setdefault(key, []).append(wpts)

        # Direct paths converted to polygons
        for path in cur_cell.paths:
            path_keys = set(zip((int(l) for l in path.layers), (int(d) for d in path.datatypes)))
            if layer_keys is not None and not (path_keys & layer_keys):
                continue
            for poly in path.to_polygons():
                key = (int(poly.layer), int(poly.datatype))
                if layer_keys is not None and key not in layer_keys:
                    continue
                pts = np.asarray(poly.points, dtype=np.float64)
                if pts.shape[0] < 3:
                    continue
                wpts = pts @ linear.T + offset
                pbb = (
                    float(wpts[:, 0].min()),
                    float(wpts[:, 1].min()),
                    float(wpts[:, 0].max()),
                    float(wpts[:, 1].max()),
                )
                if _bboxes_intersect(pbb, bbox_um):
                    result.setdefault(key, []).append(wpts)

        # Child references with repetition culling
        for ref in cur_cell.references:
            child = ref.cell
            if not isinstance(child, gdstk.Cell):
                continue
            child_bb = _cell_bbox(child)
            if child_bb is None:
                continue

            # Quick cull against full reference bbox in parent frame
            ref_local_bb = _normalize_bbox(ref.bounding_box())
            if ref_local_bb is not None:
                ref_world_bb = _transform_bbox(ref_local_bb, linear, offset)
                if not _bboxes_intersect(ref_world_bb, bbox_um):
                    continue

            ref_lin = _reference_linear_matrix(ref.rotation, ref.magnification, ref.x_reflection)
            ref_orig = np.asarray(ref.origin, dtype=np.float64)
            child_linear = linear @ ref_lin
            base_offset = ref_orig @ linear.T + offset

            rep = ref.repetition
            if rep.size <= 1:
                _visit(child, child_linear, base_offset)
                continue

            # Vectorized bounding-box filter across all array repetition offsets
            base_child_bb = _transform_bbox(child_bb, child_linear, base_offset)
            rep_offsets = np.asarray(rep.get_offsets(), dtype=np.float64)
            world_rep_offsets = rep_offsets @ linear.T

            xmin = base_child_bb[0] + world_rep_offsets[:, 0]
            ymin = base_child_bb[1] + world_rep_offsets[:, 1]
            xmax = base_child_bb[2] + world_rep_offsets[:, 0]
            ymax = base_child_bb[3] + world_rep_offsets[:, 1]

            keep = ~(
                (xmax < bbox_um[0])
                | (xmin > bbox_um[2])
                | (ymax < bbox_um[1])
                | (ymin > bbox_um[3])
            )
            for delta in world_rep_offsets[keep]:
                _visit(child, child_linear, base_offset + delta)

    _visit(cell, np.eye(2, dtype=np.float64), np.zeros(2, dtype=np.float64))
    return result


def find_high_density_tiles(
    cell: gdstk.Cell,
    tile_size_um: float | tuple[float, float] = 10.0,
    num_tiles: int = 4,
    stack: LayerStack | None = None,
    target_layers: Iterable[str] | None = None,
    stride_um: float | None = None,
    min_density: float = 0.08,
    max_density: float = 0.92,
    max_candidates: int = 256,
) -> list[TileCandidate]:
    """Locate high-density, feature-rich non-overlapping tiles inside a GDS/OASIS cell.

    Scores candidate crops by combining polygon density (favoring mid-to-high pattern
    density over empty space or solid power planes) with geometric feature complexity
    (number of distinct polygons and layers present).
    """
    raw_bb = _normalize_bbox(cell.bounding_box())
    if raw_bb is None:
        return []

    if isinstance(tile_size_um, tuple):
        tw, th = float(tile_size_um[0]), float(tile_size_um[1])
    else:
        tw = th = float(tile_size_um)

    xmin, ymin, xmax, ymax = raw_bb
    width = xmax - xmin
    height = ymax - ymin

    if width <= tw and height <= th:
        cx = 0.5 * (xmin + xmax)
        cy = 0.5 * (ymin + ymax)
        bbox = (cx - 0.5 * tw, cy - 0.5 * th, cx + 0.5 * tw, cy + 0.5 * th)
        return [TileCandidate(bbox_um=bbox, density=0.5, polygon_count=1, score=1.0)]

    resolved_stack = stack or infer_layer_stack(cell)
    if target_layers is not None:
        resolved_stack = resolved_stack.filter_layers(target_layers)
    layer_keys = resolved_stack.layer_keys()

    step_x = float(stride_um) if stride_um is not None else max(0.5 * tw, width / 16.0)
    step_y = float(stride_um) if stride_um is not None else max(0.5 * th, height / 16.0)

    xs = np.arange(xmin, max(xmin + 1e-9, xmax - tw) + 1e-9, step_x)
    ys = np.arange(ymin, max(ymin + 1e-9, ymax - th) + 1e-9, step_y)
    if xs.size == 0:
        xs = np.array([xmin])
    if ys.size == 0:
        ys = np.array([ymin])

    grid = [(float(x), float(y)) for y in ys for x in xs]
    if len(grid) > max_candidates:
        indices = np.linspace(0, len(grid) - 1, max_candidates, dtype=int)
        grid = [grid[i] for i in indices]

    scored: list[TileCandidate] = []
    probe_px = 64  # fast coarse raster for density estimation

    for x0, y0 in grid:
        bbox = (x0, y0, x0 + tw, y0 + th)
        polys_by_layer = extract_polygons_in_bbox(cell, bbox, layer_keys=layer_keys)
        poly_count = sum(len(v) for v in polys_by_layer.values())
        if poly_count == 0:
            continue

        # Coarse rasterization across all matched layers to estimate coverage and edge richness
        union_mask = np.zeros((probe_px, probe_px), dtype=np.uint8)
        active_layer_count = 0
        for polys in polys_by_layer.values():
            if not polys:
                continue
            active_layer_count += 1
            layer_img = _rasterize_polygons(polys, bbox, (probe_px, probe_px), supersample=1)
            union_mask = np.maximum(union_mask, (layer_img > 0.5).astype(np.uint8))

        density = float(union_mask.mean())
        if density < min_density or density > max_density:
            continue

        # Edge transition density rewards fine dense patterns over solid metal blocks
        gx = np.abs(np.diff(union_mask.astype(np.float32), axis=1)).mean()
        gy = np.abs(np.diff(union_mask.astype(np.float32), axis=0)).mean()
        edge_richness = float(gx + gy)

        # Peak density preference around ~0.45-0.65 (classic dense logic / SRAM)
        density_factor = float(np.exp(-((density - 0.52) / 0.30) ** 2))
        score = (
            edge_richness * 4.0
            + density_factor * 1.5
            + 0.25 * np.log1p(poly_count)
            + 0.35 * active_layer_count
        )
        scored.append(
            TileCandidate(
                bbox_um=bbox,
                density=density,
                polygon_count=poly_count,
                score=float(score),
            )
        )

    scored.sort(key=lambda t: t.score, reverse=True)

    # Non-maximum suppression: avoid overlapping crops
    selected: list[TileCandidate] = []
    min_dx = 0.75 * tw
    min_dy = 0.75 * th
    for cand in scored:
        cx = 0.5 * (cand.bbox_um[0] + cand.bbox_um[2])
        cy = 0.5 * (cand.bbox_um[1] + cand.bbox_um[3])
        overlaps = False
        for kept in selected:
            kx = 0.5 * (kept.bbox_um[0] + kept.bbox_um[2])
            ky = 0.5 * (kept.bbox_um[1] + kept.bbox_um[3])
            if abs(cx - kx) < min_dx and abs(cy - ky) < min_dy:
                overlaps = True
                break
        if not overlaps:
            selected.append(cand)
            if len(selected) >= num_tiles:
                break

    if not selected and scored:
        selected = scored[:num_tiles]
    return selected


def _rasterize_polygons(
    polygons: Sequence[np.ndarray],
    bbox_um: BBox,
    size_wh: tuple[int, int],
    supersample: int = 2,
) -> np.ndarray:
    """Rasterize world-coordinate polygons into a float32 mask in `[0, 1]`."""
    width_px, height_px = int(size_wh[0]), int(size_wh[1])
    ss = max(1, int(supersample))
    canvas_w = width_px * ss
    canvas_h = height_px * ss

    img = Image.new("L", (canvas_w, canvas_h), 0)
    draw = ImageDraw.Draw(img)

    xmin, ymin, xmax, ymax = bbox_um
    dx = max(xmax - xmin, 1e-12)
    dy = max(ymax - ymin, 1e-12)
    sx = canvas_w / dx
    sy = canvas_h / dy

    for pts in polygons:
        px = (pts[:, 0] - xmin) * sx
        # Flip Y so layout +Y points upward in image coordinates
        py = (ymax - pts[:, 1]) * sy
        coords = list(zip(px.tolist(), py.tolist()))
        if len(coords) >= 3:
            draw.polygon(coords, fill=255)

    if ss > 1:
        img = img.resize((width_px, height_px), resample=Image.Resampling.BOX)

    return np.asarray(img, dtype=np.float32) * (1.0 / 255.0)


def stack_layer_masks(
    layer_masks: dict[str, np.ndarray],
    stack: LayerStack,
    pixel_size_nm: float,
    bbox_um: BBox,
    mode: str = "conformal",
    metadata: dict[str, object] | None = None,
) -> HeightmapStack:
    """Combine per-layer float masks `[0, 1]` into a stacked 3D heightmap and material maps.

    Modes:
    - `"conformal"`: Multi-layer topographic accumulation with partial conformal planarization
      between levels (authentic for FEOL/delayered or unplanarized multi-layer SEM views).
    - `"damascene"`: CMP-planarized top-down BEOL surface with shallow conductor step/dishing
      and subtle subsurface contrast from the layer immediately below.
    """
    if mode not in {"conformal", "damascene"}:
        raise ValueError(f"Unsupported stack mode '{mode}'. Use 'conformal' or 'damascene'.")

    if not layer_masks:
        raise ValueError("layer_masks must contain at least one layer array")

    first = next(iter(layer_masks.values()))
    h_px, w_px = int(first.shape[0]), int(first.shape[1])

    height_nm = np.zeros((h_px, w_px), dtype=np.float32)
    material_z = np.full((h_px, w_px), stack.substrate_z, dtype=np.float32)
    se_yield = np.full((h_px, w_px), stack.substrate_se_yield, dtype=np.float32)
    top_layer_id = np.full((h_px, w_px), -1, dtype=np.int16)

    if mode == "conformal":
        z_cursor = 0.0
        for idx, spec in enumerate(stack.layers):
            mask = layer_masks.get(spec.name)
            if mask is None or float(mask.max()) <= 1e-6:
                continue
            mask = np.clip(mask.astype(np.float32, copy=False), 0.0, 1.0)

            # Each deposited level occupies a higher elevation band above the substrate.
            # Covered lower topography is mostly planarized (opaque conductor), retaining
            # only subtle conformal telegraphing (e.g., via dimpling), while exposed lower
            # layers in open spaces remain crisp.
            target_top = z_cursor + float(spec.thickness_nm)
            if float(height_nm.max()) > 0.0:
                sigma_px = max(0.8, (30.0 * max(spec.planarization, 0.2)) / max(pixel_size_nm, 1.0))
                smoothed = ndimage.gaussian_filter(height_nm, sigma=sigma_px)
                conformal_leak = (1.0 - spec.planarization) * 0.22
                elevated = target_top + conformal_leak * np.maximum(0.0, smoothed - z_cursor * 0.5)
                height_nm = (1.0 - mask) * height_nm + mask * np.maximum(height_nm + 0.15 * float(spec.thickness_nm), elevated)
            else:
                height_nm = mask * target_top

            material_z = material_z * (1.0 - mask) + float(spec.atomic_number) * mask
            se_yield = se_yield * (1.0 - mask) + float(spec.se_yield) * mask
            top_layer_id = np.where(mask >= 0.5, idx, top_layer_id)
            z_cursor += float(spec.thickness_nm) * (0.35 if spec.is_via else 0.65)
    else:
        # Damascene / CMP-planarized BEOL view: exposed top layer sits near planar surface
        # with realistic shallow step/dishing, while immediately underlying metal/via layers
        # show realistic subsurface voltage/topographic contrast.
        present_specs = [
            (idx, spec)
            for idx, spec in enumerate(stack.layers)
            if spec.name in layer_masks and float(layer_masks[spec.name].max()) > 1e-6
        ]
        # Compute metal-level depth from top (vias don't push the previous metal layer deep underground)
        metal_depth_above = 0
        depths_from_top: list[int] = [0] * len(present_specs)
        for pos in range(len(present_specs) - 1, -1, -1):
            _, spec = present_specs[pos]
            depths_from_top[pos] = metal_depth_above
            if not spec.is_via:
                metal_depth_above += 1

        for pos, (idx, spec) in enumerate(present_specs):
            mask = np.clip(layer_masks[spec.name].astype(np.float32, copy=False), 0.0, 1.0)
            depth = depths_from_top[pos]

            if depth >= 2:
                # Deep buried layer: only faint low-frequency topography ghosting
                sigma_px = max(1.0, 40.0 / max(pixel_size_nm, 1.0))
                ghost = ndimage.gaussian_filter(mask, sigma=sigma_px)
                height_nm = height_nm + ghost * 8.0
                continue

            if depth == 1:
                # Immediately underlying layer (or connecting via): distinct subsurface contrast
                sigma_px = max(0.7, 16.0 / max(pixel_size_nm, 1.0))
                soft = ndimage.gaussian_filter(mask, sigma=sigma_px)
                step_sub = 24.0 if spec.is_via else 18.0
                height_nm = height_nm + soft * step_sub
                blend_z = 0.50 if spec.is_via else 0.42
                material_z = material_z * (1.0 - blend_z * soft) + float(spec.atomic_number) * (blend_z * soft)
                se_yield = se_yield * (1.0 - 0.35 * soft) + float(spec.se_yield) * (0.35 * soft)
                top_layer_id = np.where((top_layer_id < 0) & (mask >= 0.5), idx, top_layer_id)
            else:
                # Top exposed CMP layer: crisp shallow relief + slight CMP dishing in wide metal
                step_nm = 38.0 if spec.is_via else 28.0
                dish_sigma = max(1.0, 120.0 / max(pixel_size_nm, 1.0))
                local_metal = ndimage.gaussian_filter(mask, sigma=dish_sigma)
                dishing_nm = 10.0 * mask * np.clip(local_metal - 0.35, 0.0, 1.0)
                height_nm = height_nm * (1.0 - 0.75 * mask) + mask * step_nm - dishing_nm
                material_z = material_z * (1.0 - mask) + float(spec.atomic_number) * mask
                se_yield = se_yield * (1.0 - mask) + float(spec.se_yield) * mask
                top_layer_id = np.where(mask >= 0.5, idx, top_layer_id)

    return HeightmapStack(
        height_nm=height_nm,
        material_z=material_z,
        se_yield=se_yield,
        top_layer_id=top_layer_id,
        layer_masks=layer_masks,
        pixel_size_nm=float(pixel_size_nm),
        bbox_um=bbox_um,
        stack=stack,
        mode=mode,
        metadata=dict(metadata or {}),
    )


def rasterize_tile(
    cell: gdstk.Cell,
    bbox_um: BBox | None = None,
    pixel_size_nm: float = 10.0,
    stack: LayerStack | None = None,
    active_layers: Iterable[str] | None = None,
    mode: str = "conformal",
    supersample: int = 2,
    max_pixels: int = 4096,
) -> HeightmapStack:
    """Rasterize a layout cell (or cropped bounding box) into a stacked `HeightmapStack`.

    Parameters
    ----------
    cell:
        `gdstk.Cell` to rasterize.
    bbox_um:
        Crop window `(xmin, ymin, xmax, ymax)` in micrometers. Defaults to full cell bbox.
    pixel_size_nm:
        Target pixel pitch in nanometers (e.g. `5.0`–`20.0` nm/px for high-mag SEM).
    stack:
        Process `LayerStack`. Auto-inferred from cell layers if omitted.
    active_layers:
        Optional subset of layer names from `stack` to include.
    mode:
        `"conformal"` (stacked multi-layer relief) or `"damascene"` (CMP-planarized top view).
    supersample:
        Anti-aliasing oversampling factor for polygon rasterization.
    max_pixels:
        Safety cap on either output image dimension; adjusts `pixel_size_nm` upward if needed.
    """
    if bbox_um is None:
        bbox_um = _normalize_bbox(cell.bounding_box())
        if bbox_um is None:
            raise ValueError(f"Cell '{cell.name}' has an empty bounding box")

    resolved_stack = stack or infer_layer_stack(cell)
    if active_layers is not None:
        resolved_stack = resolved_stack.filter_layers(active_layers)

    width_nm = (bbox_um[2] - bbox_um[0]) * 1000.0
    height_nm = (bbox_um[3] - bbox_um[1]) * 1000.0
    if width_nm <= 0.0 or height_nm <= 0.0:
        raise ValueError(f"Invalid non-positive bounding box: {bbox_um}")

    eff_pixel_nm = float(pixel_size_nm)
    width_px = max(1, int(round(width_nm / eff_pixel_nm)))
    height_px = max(1, int(round(height_nm / eff_pixel_nm)))

    if max(width_px, height_px) > max_pixels:
        scale = max_pixels / float(max(width_px, height_px))
        width_px = max(1, int(round(width_px * scale)))
        height_px = max(1, int(round(height_px * scale)))
        eff_pixel_nm = width_nm / float(width_px)

    polys_by_key = extract_polygons_in_bbox(cell, bbox_um, layer_keys=resolved_stack.layer_keys())

    layer_masks: dict[str, np.ndarray] = {}
    for spec in resolved_stack.layers:
        polys = polys_by_key.get(spec.key)
        if not polys:
            continue
        layer_masks[spec.name] = _rasterize_polygons(
            polys,
            bbox_um=bbox_um,
            size_wh=(width_px, height_px),
            supersample=supersample,
        )

    if not layer_masks:
        # Return an empty substrate stack so callers get a valid image rather than crashing
        empty_name = resolved_stack.layers[0].name
        layer_masks[empty_name] = np.zeros((height_px, width_px), dtype=np.float32)

    return stack_layer_masks(
        layer_masks=layer_masks,
        stack=resolved_stack,
        pixel_size_nm=eff_pixel_nm,
        bbox_um=bbox_um,
        mode=mode,
        metadata={"cell_name": cell.name},
    )


def gds_to_heightmaps(
    path: str | Path,
    tile_size_um: float | tuple[float, float] = 10.0,
    num_tiles: int = 4,
    pixel_size_nm: float = 10.0,
    cell_name: str | None = None,
    stack: LayerStack | None = None,
    active_layers: Iterable[str] | None = None,
    mode: str = "conformal",
) -> list[HeightmapStack]:
    """Convenience end-to-end loader: read GDS/OASIS, crop top dense tiles, and rasterize."""
    _, cell = load_layout(path, cell_name=cell_name)
    resolved_stack = stack or infer_layer_stack(cell)
    tiles = find_high_density_tiles(
        cell,
        tile_size_um=tile_size_um,
        num_tiles=num_tiles,
        stack=resolved_stack,
        target_layers=active_layers,
    )
    results = []
    for cand in tiles:
        hm = rasterize_tile(
            cell,
            bbox_um=cand.bbox_um,
            pixel_size_nm=pixel_size_nm,
            stack=resolved_stack,
            active_layers=active_layers,
            mode=mode,
        )
        hm.metadata["tile_density"] = cand.density
        hm.metadata["tile_polygon_count"] = cand.polygon_count
        hm.metadata["tile_score"] = cand.score
        results.append(hm)
    return results
