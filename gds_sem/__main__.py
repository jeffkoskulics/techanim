"""CLI entry point for `python -m gds_sem`."""

from __future__ import annotations

import argparse
from pathlib import Path

from .gds_to_heightmap import BUILTIN_STACKS, gds_to_heightmaps, rasterize_tile
from .scribe_generator import (
    create_aim_overlay_target,
    create_box_in_box_target,
    create_cd_grating,
    create_digital_logic_block,
    create_io_padframe_power_grid,
    create_scribe_line,
    create_seal_ring,
    create_sram_array,
    save_layout,
)
from .sem_renderer import SEM_PRESETS, render_with_preset, save_sem_image


def _cmd_render(args: argparse.Namespace) -> None:
    stack = BUILTIN_STACKS.get(args.stack) if args.stack else None
    active = args.layers.split(",") if args.layers else None
    heightmaps = gds_to_heightmaps(
        path=args.layout,
        tile_size_um=args.tile_size_um,
        num_tiles=args.num_tiles,
        pixel_size_nm=args.pixel_size_nm,
        cell_name=args.cell,
        stack=stack,
        active_layers=active,
        mode=args.mode,
    )
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.layout).stem.replace(".gds", "")
    for idx, hm in enumerate(heightmaps):
        sem_img = render_with_preset(hm, preset=args.preset, seed=args.seed + idx, scale_bar=args.scale_bar)
        out_path = save_sem_image(sem_img, out_dir / f"{stem}_tile{idx:02d}.png")
        print(
            f"Wrote {out_path} ({sem_img.image.shape[1]}x{sem_img.image.shape[0]} px, "
            f"{sem_img.pixel_size_nm:.1f} nm/px)"
        )


def _cmd_demo(args: argparse.Namespace) -> None:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    gds_dir = Path(args.gds_dir) if args.gds_dir else None

    targets = [
        ("01_digital_logic", create_digital_logic_block(), (1.0, 1.0, 9.0, 9.0), 10.0, "conformal", "default"),
        ("02_sram_array", create_sram_array(rows=14, cols=16), (0.8, 0.5, 7.2, 5.5), 8.0, "conformal", "cd_sem"),
        ("03_io_padframe_power_grid", create_io_padframe_power_grid(), None, 20.0, "conformal", "etd"),
        ("04_scribe_seal_ring", create_seal_ring(), (-9.0, -9.0, 1.0, 1.0), 14.0, "conformal", "etd"),
        ("05_scribe_box_in_box", create_box_in_box_target(overlay_dx_nm=35.0, overlay_dy_nm=-20.0), (-5.2, -5.2, 5.2, 5.2), 14.0, "damascene", "cd_sem"),
        ("06_scribe_aim_overlay", create_aim_overlay_target(overlay_dx_nm=30.0, overlay_dy_nm=-15.0), (-5.5, -5.5, 5.5, 5.5), 14.0, "damascene", "cd_sem"),
        ("07_scribe_cd_grating", create_cd_grating(line_width_nm=90.0, space_width_nm=90.0, num_lines=22), (-3.2, -2.5, 3.2, 2.5), 8.0, "conformal", "cd_sem"),
        ("08_scribe_line_strip", create_scribe_line(), None, 35.0, "conformal", "bse"),
    ]

    for idx, (name, cell, bbox, px_nm, mode, preset) in enumerate(targets):
        if gds_dir is not None:
            save_layout(cell, gds_dir / f"{name}.gds")
        hm = rasterize_tile(cell, bbox_um=bbox, pixel_size_nm=px_nm, mode=mode)
        sem_img = render_with_preset(hm, preset=preset, seed=args.seed + idx, scale_bar=args.scale_bar)
        out_path = save_sem_image(sem_img, out_dir / f"{name}.png")
        print(
            f"Wrote {out_path} ({sem_img.image.shape[1]}x{sem_img.image.shape[0]} px, "
            f"{sem_img.pixel_size_nm:.1f} nm/px, mode={mode}, preset={preset})"
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="gds_sem", description="Synthetic SEM image generator from GDSII/OASIS.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_render = sub.add_parser("render", help="Crop dense tiles from a GDSII/OASIS file and render SEM images.")
    p_render.add_argument("layout", help="Path to .gds, .gds.gz, or .oas file")
    p_render.add_argument("-o", "--out", default="build/sem_out", help="Output PNG directory")
    p_render.add_argument("--cell", default=None, help="Specific cell name (defaults to largest top-level cell)")
    p_render.add_argument("--stack", choices=sorted(BUILTIN_STACKS), default=None, help="Process layer stack preset")
    p_render.add_argument("--layers", default=None, help="Comma-separated layer names to include")
    p_render.add_argument("--tile-size-um", type=float, default=10.0, help="Square crop size in micrometers")
    p_render.add_argument("--num-tiles", type=int, default=4, help="Number of high-density tiles to render")
    p_render.add_argument("--pixel-size-nm", type=float, default=10.0, help="Resolution in nm/pixel")
    p_render.add_argument("--mode", choices=["conformal", "damascene"], default="conformal")
    p_render.add_argument("--preset", choices=sorted(SEM_PRESETS), default="default")
    p_render.add_argument("--scale-bar", action="store_true", help="Append calibrated SEM scale bar footer")
    p_render.add_argument("--seed", type=int, default=42)
    p_render.set_defaults(func=_cmd_render)

    p_demo = sub.add_parser("demo", help="Generate synthetic SEM showcase images across all 4 target feature classes.")
    p_demo.add_argument("-o", "--out", default="build/sem_demo", help="Output PNG directory")
    p_demo.add_argument("--gds-dir", default=None, help="Optional directory to also export generated .gds files")
    p_demo.add_argument("--scale-bar", action="store_true", help="Append calibrated SEM scale bar footer")
    p_demo.add_argument("--seed", type=int, default=42)
    p_demo.set_defaults(func=_cmd_demo)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
