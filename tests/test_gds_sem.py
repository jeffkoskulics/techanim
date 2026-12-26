"""Tests for the synthetic GDSII/OASIS -> heightmap -> SEM rendering pipeline.

Verifies layout geometry and SEM physics against known published/analytical results:
- Reuter (1972) empirical backscattered electron yield eta(Z)
- Programmed CD line/space grating pitch recovery from rendered SEM FFT spectrum
- Programmed Box-in-Box overlay shift recovery from layer centroids
- Poisson shot-noise standard deviation scaling as 1 / sqrt(dose)
- Secant-law topographic SE enhancement on a controlled 45-degree ramp
- Exact hierarchical GDS transform equivalence against gdstk.Reference.get_polygons()
"""

from __future__ import annotations

import ast
from pathlib import Path

import gdstk
import numpy as np
import pytest

from gds_sem import (
    GENERIC_STACK,
    GF180_STACK,
    SKY130_STACK,
    HeightmapStack,
    SEM_PRESETS,
    SEMConfig,
    SEMImage,
    add_scale_bar,
    create_aim_overlay_target,
    create_box_in_box_target,
    create_cd_grating,
    create_cd_pitch_sweep,
    create_digital_logic_block,
    create_dummy_fill,
    create_io_padframe_power_grid,
    create_scribe_line,
    create_seal_ring,
    create_sram_array,
    extract_polygons_in_bbox,
    find_high_density_tiles,
    gds_to_heightmaps,
    infer_layer_stack,
    load_layout,
    rasterize_tile,
    render_sem,
    render_with_preset,
    reuter_bse_coefficient,
    save_layout,
    save_sem_image,
)
from gds_sem.__main__ import main as cli_main


def test_gds_sem_has_no_manim_imports():
    """Layout and SEM physics modules must have zero Manim imports."""
    pkg_dir = Path(__file__).parents[1] / "gds_sem"
    py_files = sorted(pkg_dir.glob("*.py"))
    assert py_files
    for path in py_files:
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("manim"), f"{path.name} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("manim"), f"{path.name} imports from {mod}"


@pytest.mark.parametrize(
    "atomic_number,expected_eta",
    [
        # Reuter (1972): eta(Z) = -0.0254 + 0.016 Z - 1.86e-4 Z^2 + 8.3e-7 Z^3
        (13.0, 0.1530),  # Al
        (14.0, 0.1644),  # Si
        (29.0, 0.3024),  # Cu
        (74.0, 0.4765),  # W
        (79.0, 0.4870),  # Au
    ],
)
def test_reuter_bse_coefficient_matches_published_values(atomic_number, expected_eta):
    eta = float(reuter_bse_coefficient(np.array([atomic_number], dtype=np.float32))[0])
    assert eta == pytest.approx(expected_eta, abs=1e-3)


def test_cd_grating_pitch_recovered_from_rendered_sem():
    """FFT of a rendered CD-SEM grating must recover the exact programmed pitch in nm."""
    lw_nm, sp_nm = 90.0, 90.0
    expected_pitch_nm = lw_nm + sp_nm
    cell = create_cd_grating(
        line_width_nm=lw_nm,
        space_width_nm=sp_nm,
        num_lines=24,
        line_length_um=4.0,
        orientation="vertical",
        include_isolated_bars=False,
        layer_role="poly",
    )
    hm = rasterize_tile(cell, bbox_um=(-2.0, -1.5, 2.0, 1.5), pixel_size_nm=10.0)
    sem_img, px_nm = render_sem(hm, config=SEMConfig(seed=42, ler_sigma_nm=2.0), return_float=True)

    assert isinstance(sem_img, np.ndarray) and sem_img.ndim == 2
    assert px_nm == pytest.approx(10.0)

    # Average vertically to obtain 1D cross-section profile and find fundamental spatial frequency
    profile = sem_img[20:-20, :].mean(axis=0)
    profile = profile - profile.mean()
    freqs_per_nm = np.fft.rfftfreq(profile.size, d=px_nm)
    power = np.abs(np.fft.rfft(profile)) ** 2
    # Ignore DC and very low frequencies (grating envelope); inspect fundamental band
    valid = (freqs_per_nm > 1.0 / 400.0) & (freqs_per_nm < 1.0 / 110.0)
    peak_freq = float(freqs_per_nm[valid][np.argmax(power[valid])])
    measured_pitch_nm = 1.0 / peak_freq
    assert measured_pitch_nm == pytest.approx(expected_pitch_nm, rel=0.03)


def test_box_in_box_overlay_offset_matches_programmed_shift():
    """Inner-vs-outer box centroid difference must recover programmed overlay shift in nm."""
    dx_nm, dy_nm = 60.0, -40.0
    cell = create_box_in_box_target(
        outer_size_um=7.0,
        outer_bar_width_um=0.8,
        inner_size_um=3.2,
        inner_bar_width_um=0.6,
        overlay_dx_nm=dx_nm,
        overlay_dy_nm=dy_nm,
        include_sub_bars=False,
    )
    hm = rasterize_tile(cell, bbox_um=(-4.5, -4.5, 4.5, 4.5), pixel_size_nm=10.0, mode="damascene")

    def _centroid_nm(mask: np.ndarray, pixel_nm: float) -> tuple[float, float]:
        yy, xx = np.indices(mask.shape, dtype=np.float64)
        total = float(mask.sum())
        # Note: image +Y goes downward while layout +Y goes upward
        cx = float((xx * mask).sum() / total) * pixel_nm
        cy = float((-yy * mask).sum() / total) * pixel_nm
        return cx, cy

    outer_cx, outer_cy = _centroid_nm(hm.layer_masks["m1"], hm.pixel_size_nm)
    inner_cx, inner_cy = _centroid_nm(hm.layer_masks["m2"], hm.pixel_size_nm)
    assert (inner_cx - outer_cx) == pytest.approx(dx_nm, abs=hm.pixel_size_nm)
    assert (inner_cy - outer_cy) == pytest.approx(dy_nm, abs=hm.pixel_size_nm)


def test_poisson_shot_noise_scales_as_inverse_sqrt_dose():
    """On a flat uniform field, Poisson shot-noise std must scale as 1 / sqrt(dose)."""
    shape = (256, 256)
    hm = HeightmapStack(
        height_nm=np.zeros(shape, dtype=np.float32),
        material_z=np.full(shape, 29.0, dtype=np.float32),
        se_yield=np.full(shape, 1.18, dtype=np.float32),
        top_layer_id=np.zeros(shape, dtype=np.int16),
        layer_masks={},
        pixel_size_nm=10.0,
        bbox_um=(0.0, 0.0, 2.56, 2.56),
        stack=GENERIC_STACK,
    )

    def _flat_std(dose: float) -> float:
        cfg = SEMConfig(
            corner_rounding_nm=0.0,
            sidewall_width_nm=0.0,
            ler_sigma_nm=0.0,
            grain_strength=0.0,
            charging_strength=0.0,
            beam_fwhm_nm=0.0,
            dose_electrons=dose,
            read_noise=0.0,
            scanline_noise=0.0,
            gamma=1.0,
            seed=17,
        )
        arr, px = render_sem(hm, config=cfg, return_float=True)
        assert px == pytest.approx(10.0)
        return float(arr.std())

    std_low_dose = _flat_std(50.0)
    std_high_dose = _flat_std(200.0)
    assert std_low_dose / std_high_dose == pytest.approx(np.sqrt(200.0 / 50.0), rel=0.08)


def test_secant_law_slope_enhancement_on_controlled_ramp():
    """A 45-degree sloped ramp must produce stronger SE emission than a flat plateau."""
    h, w = 128, 256
    px_nm = 10.0
    height = np.zeros((h, w), dtype=np.float32)
    # Left half flat (h=0), right half linear ramp with slope dh/dx = 1.0 (45 deg)
    ramp_cols = np.arange(w // 2, w, dtype=np.float32) - (w // 2)
    height[:, w // 2 :] = ramp_cols[None, :] * px_nm

    hm = HeightmapStack(
        height_nm=height,
        material_z=np.full((h, w), 29.0, dtype=np.float32),
        se_yield=np.full((h, w), 1.18, dtype=np.float32),
        top_layer_id=np.zeros((h, w), dtype=np.int16),
        layer_masks={},
        pixel_size_nm=px_nm,
        bbox_um=(0.0, 0.0, w * px_nm * 1e-3, h * px_nm * 1e-3),
        stack=GENERIC_STACK,
    )
    cfg = SEMConfig(
        corner_rounding_nm=0.0,
        sidewall_width_nm=0.0,
        ler_sigma_nm=0.0,
        edge_bloom_strength=0.8,
        convex_edge_boost=0.0,
        trench_shadow_strength=0.0,
        etd_shading_strength=0.0,
        grain_strength=0.0,
        charging_strength=0.0,
        beam_fwhm_nm=0.0,
        dose_electrons=0.0,
        read_noise=0.0,
        scanline_noise=0.0,
        gamma=1.0,
        seed=0,
    )
    img, out_px = render_sem(hm, config=cfg, return_float=True)
    assert out_px == pytest.approx(px_nm)
    flat_mean = float(img[20:-20, 20 : w // 2 - 20].mean())
    ramp_mean = float(img[20:-20, w // 2 + 20 : -20].mean())
    assert ramp_mean > flat_mean + 0.5


def test_gds_and_oasis_round_trip(tmp_path):
    cell = create_box_in_box_target(overlay_dx_nm=30.0, overlay_dy_nm=-20.0)
    gds_path = save_layout(cell, tmp_path / "bib.gds")
    oas_path = save_layout(cell, tmp_path / "bib.oas")

    _, loaded_gds = load_layout(gds_path)
    _, loaded_oas = load_layout(oas_path)

    assert loaded_gds.name == cell.name
    assert loaded_oas.name == cell.name
    assert len(loaded_gds.polygons) == len(cell.polygons)
    assert len(loaded_oas.polygons) == len(cell.polygons)


def test_infer_layer_stack_matches_pdks():
    sky_cell = create_cd_grating(stack=SKY130_STACK)
    assert infer_layer_stack(sky_cell).name == "sky130"

    gf_cell = create_cd_grating(stack=GF180_STACK)
    assert infer_layer_stack(gf_cell).name == "gf180mcu"

    gen_cell = create_cd_grating(stack=GENERIC_STACK)
    assert infer_layer_stack(gen_cell).name == "generic"

    custom = gdstk.Cell("custom")
    custom.add(gdstk.rectangle((0, 0), (1, 1), layer=201, datatype=5))
    inferred = infer_layer_stack(custom)
    assert inferred.name == "inferred"
    assert (201, 5) in inferred.layer_keys()


def test_hierarchical_bbox_extraction_matches_gdstk_transforms():
    leaf = gdstk.Cell("leaf")
    leaf.add(gdstk.Polygon([(0.0, 0.0), (1.0, 0.0), (1.0, 0.4), (0.3, 0.8)], layer=4, datatype=0))

    mid = gdstk.Cell("mid")
    mid.add(gdstk.Reference(leaf, (1.5, -0.5), rotation=np.pi / 2, magnification=1.5, x_reflection=True))

    top = gdstk.Cell("top")
    ref = gdstk.Reference(mid, (2.0, 3.0), rotation=-np.pi / 4, columns=3, rows=2, spacing=(4.0, 3.0))
    top.add(ref)

    expected = [np.asarray(p.points, dtype=np.float64) for p in ref.get_polygons()]
    bb = top.bounding_box()
    full_bbox = (bb[0][0] - 1.0, bb[0][1] - 1.0, bb[1][0] + 1.0, bb[1][1] + 1.0)
    extracted = extract_polygons_in_bbox(top, full_bbox, layer_keys={(4, 0)})[(4, 0)]

    assert len(extracted) == len(expected)
    exp_centroids = sorted((round(p[:, 0].mean(), 5), round(p[:, 1].mean(), 5)) for p in expected)
    ext_centroids = sorted((round(p[:, 0].mean(), 5), round(p[:, 1].mean(), 5)) for p in extracted)
    assert ext_centroids == exp_centroids


def test_find_high_density_tiles_prefers_dense_region():
    cell = gdstk.Cell("sparse_and_dense")
    cell.add(gdstk.rectangle((1.0, 1.0), (2.0, 2.0), layer=4, datatype=0))
    grating = create_cd_grating(
        line_width_nm=150.0,
        space_width_nm=150.0,
        num_lines=20,
        line_length_um=6.0,
        layer_role="m1",
        origin=(25.0, 25.0),
    )
    for poly in grating.polygons:
        cell.add(poly)

    tiles = find_high_density_tiles(cell, tile_size_um=8.0, num_tiles=2, stride_um=4.0)
    assert len(tiles) >= 1
    best = tiles[0]
    cx = 0.5 * (best.bbox_um[0] + best.bbox_um[2])
    cy = 0.5 * (best.bbox_um[1] + best.bbox_um[3])
    assert 18.0 <= cx <= 32.0
    assert 18.0 <= cy <= 32.0


def test_scribe_and_die_generators_produce_valid_geometry():
    cells = [
        create_seal_ring(),
        create_box_in_box_target(overlay_dx_nm=40.0, overlay_dy_nm=-25.0),
        create_aim_overlay_target(),
        create_cd_grating(orientation="vertical"),
        create_cd_grating(orientation="horizontal"),
        create_cd_pitch_sweep(),
        create_scribe_line(),
        create_sram_array(rows=4, cols=4),
        create_digital_logic_block(width_um=6.0, num_rows=3),
        create_io_padframe_power_grid(size_um=12.0),
    ]
    for c in cells:
        bb = c.bounding_box()
        assert bb is not None
        assert bb[1][0] > bb[0][0]
        assert bb[1][1] > bb[0][1]


def test_dummy_fill_respects_keepout_zones():
    keepout = (-2.0, -2.0, 2.0, 2.0)
    fill = create_dummy_fill(
        bbox_um=(-6.0, -6.0, 6.0, 6.0),
        tile_size_um=0.5,
        pitch_um=1.0,
        keepout_boxes=[keepout],
    )
    assert len(fill.polygons) > 20
    for poly in fill.polygons:
        pts = np.asarray(poly.points)
        px0, py0 = pts[:, 0].min(), pts[:, 1].min()
        px1, py1 = pts[:, 0].max(), pts[:, 1].max()
        overlaps = not (px1 < keepout[0] or px0 > keepout[2] or py1 < keepout[1] or py0 > keepout[3])
        assert not overlaps


def test_z_contrast_and_edge_bloom_physics():
    # Single square tungsten pad on SiO2 substrate
    cell = gdstk.Cell("z_and_edge_test")
    cell.add(gdstk.rectangle((-1.0, -1.0), (1.0, 1.0), layer=5, datatype=0))  # via1 (W, Z=74)
    hm = rasterize_tile(cell, bbox_um=(-2.5, -2.5, 2.5, 2.5), pixel_size_nm=20.0, mode="conformal")

    # BSE mode: high-Z tungsten interior should be significantly brighter than SiO2 substrate
    bse_cfg = SEMConfig(
        z_contrast_weight=0.95,
        edge_bloom_strength=0.0,
        convex_edge_boost=0.0,
        trench_shadow_strength=0.0,
        etd_shading_strength=0.0,
        grain_strength=0.0,
        charging_strength=0.0,
        ler_sigma_nm=0.0,
        dose_electrons=0.0,
        read_noise=0.0,
        scanline_noise=0.0,
        seed=0,
    )
    bse_img, bse_px = render_sem(hm, config=bse_cfg, return_float=True)
    assert bse_px == pytest.approx(20.0)
    h, w = bse_img.shape
    center_val = float(bse_img[h // 2 - 10 : h // 2 + 10, w // 2 - 10 : w // 2 + 10].mean())
    corner_val = float(bse_img[:20, :20].mean())
    assert center_val > corner_val + 0.3

    # SE edge enhancement: step edge should be brighter than flat interior plateau
    edge_cfg = SEMConfig(
        z_contrast_weight=0.2,
        edge_bloom_strength=1.0,
        convex_edge_boost=0.3,
        trench_shadow_strength=0.0,
        etd_shading_strength=0.0,
        grain_strength=0.0,
        charging_strength=0.0,
        ler_sigma_nm=0.0,
        dose_electrons=0.0,
        read_noise=0.0,
        scanline_noise=0.0,
        seed=0,
    )
    se_img, _ = render_sem(hm, config=edge_cfg, return_float=True)
    interior_mean = float(se_img[h // 2 - 10 : h // 2 + 10, w // 2 - 10 : w // 2 + 10].mean())
    peak_edge = float(se_img.max())
    assert peak_edge > interior_mean + 0.2


def test_sem_image_return_contract_determinism_and_presets(tmp_path):
    cell = create_cd_grating(line_width_nm=100.0, space_width_nm=100.0, num_lines=8, line_length_um=2.0)
    hm = rasterize_tile(cell, bbox_um=(-1.5, -1.0, 1.5, 1.0), pixel_size_nm=15.0)

    res_a = render_sem(hm, SEMConfig(seed=123, ler_sigma_nm=4.0))
    res_b = render_sem(hm, SEMConfig(seed=123, ler_sigma_nm=4.0))
    res_c = render_sem(hm, SEMConfig(seed=999, ler_sigma_nm=4.0))

    assert isinstance(res_a, SEMImage)
    img_a, px_nm = res_a
    assert isinstance(img_a, np.ndarray) and img_a.ndim == 2 and img_a.dtype == np.uint8
    assert isinstance(px_nm, float) and px_nm == pytest.approx(15.0)
    assert np.array_equal(res_a.image, res_b.image)
    assert not np.array_equal(res_a.image, res_c.image)

    for preset_name in SEM_PRESETS:
        rendered, r_px = render_with_preset(hm, preset=preset_name, seed=7, scale_bar=True)
        assert rendered.ndim == 2 and rendered.dtype == np.uint8
        assert rendered.shape[0] > hm.shape[0]
        assert rendered.shape[1] == hm.shape[1]
        assert r_px == pytest.approx(15.0)

    annotated = add_scale_bar(res_a)
    assert isinstance(annotated, SEMImage)
    assert annotated.pixel_size_nm == pytest.approx(15.0)
    saved = save_sem_image(annotated, tmp_path / "out.png")
    assert saved.exists() and saved.stat().st_size > 100


def test_end_to_end_gds_to_heightmaps_and_cli(tmp_path):
    sram = create_sram_array(rows=6, cols=6)
    gds_file = save_layout(sram, tmp_path / "sram.gds")

    hms = gds_to_heightmaps(gds_file, tile_size_um=3.0, num_tiles=2, pixel_size_nm=20.0, mode="damascene")
    assert len(hms) >= 1
    assert hms[0].height_nm.ndim == 2
    assert hms[0].mode == "damascene"

    out_dir = tmp_path / "cli_out"
    cli_main(
        [
            "render",
            str(gds_file),
            "-o",
            str(out_dir),
            "--tile-size-um",
            "3.0",
            "--num-tiles",
            "1",
            "--pixel-size-nm",
            "25.0",
            "--scale-bar",
        ]
    )
    pngs = list(out_dir.glob("*.png"))
    assert len(pngs) == 1
