"""Physics-inspired SEM image renderer for stacked semiconductor heightmaps.

Models:
- Lithography corner rounding & finite etch sidewall slope (per process layer)
- Spatially correlated Line Edge Roughness (LER) via power-law PSD displacement fields
- Z-contrast via Reuter's backscattered electron coefficient + material SE yield
- Secondary electron (SE) edge enhancement (secant-law slope bloom + convex corner boost)
- Trench ambient occlusion (SE trapping) and directional Everhart-Thornley shading
- Polycrystalline metal grain texture, electron probe PSF blur, Poisson shot noise,
  detector readout noise, and subtle raster scan-line variation
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from skimage import filters

from .gds_to_heightmap import HeightmapStack, stack_layer_masks


class SEMImage(NamedTuple):
    """Rendered 2D synthetic SEM image paired with its calibrated pixel size in nm."""

    image: np.ndarray
    pixel_size_nm: float


@dataclass(frozen=True)
class SEMConfig:
    """Physical and imaging parameters for synthetic SEM rendering."""

    # Lithography & etch profile
    corner_rounding_nm: float = 18.0
    sidewall_width_nm: float = 12.0
    ler_sigma_nm: float = 3.2
    ler_corr_length_nm: float = 35.0
    ler_roughness_exp: float = 0.65

    # Contrast & topographic electron physics
    z_contrast_weight: float = 0.50
    edge_bloom_strength: float = 0.78
    edge_bloom_width_nm: float = 14.0
    convex_edge_boost: float = 0.24
    trench_shadow_strength: float = 0.35
    etd_shading_strength: float = 0.22
    etd_azimuth_deg: float = 45.0
    etd_elevation_deg: float = 35.0

    # Micro-texture & charging
    grain_strength: float = 0.045
    grain_scale_nm: float = 28.0
    charging_strength: float = 0.025

    # Electron optics & detector noise
    beam_fwhm_nm: float = 4.5
    dose_electrons: float = 150.0
    read_noise: float = 0.016
    scanline_noise: float = 0.010

    # Tone mapping & reproducibility
    contrast_percentiles: tuple[float, float] = (0.3, 99.7)
    gamma: float = 0.96
    detector_label: str = "InLens SE"
    accel_voltage_kv: float = 3.0
    seed: int | None = 42


# Named detector / inspection presets
PRESET_CD_SEM = SEMConfig(
    corner_rounding_nm=14.0,
    sidewall_width_nm=10.0,
    ler_sigma_nm=2.8,
    z_contrast_weight=0.38,
    edge_bloom_strength=0.92,
    edge_bloom_width_nm=12.0,
    convex_edge_boost=0.30,
    trench_shadow_strength=0.40,
    etd_shading_strength=0.10,
    beam_fwhm_nm=3.5,
    dose_electrons=180.0,
    detector_label="CD-SEM InLens",
    accel_voltage_kv=0.8,
)

PRESET_ETD_TOPO = SEMConfig(
    corner_rounding_nm=20.0,
    sidewall_width_nm=14.0,
    ler_sigma_nm=3.5,
    z_contrast_weight=0.45,
    edge_bloom_strength=0.72,
    edge_bloom_width_nm=16.0,
    convex_edge_boost=0.22,
    trench_shadow_strength=0.42,
    etd_shading_strength=0.42,
    etd_azimuth_deg=40.0,
    etd_elevation_deg=32.0,
    beam_fwhm_nm=5.0,
    dose_electrons=140.0,
    detector_label="ETD SE2",
    accel_voltage_kv=5.0,
)

PRESET_BSE_MATERIAL = SEMConfig(
    corner_rounding_nm=18.0,
    sidewall_width_nm=12.0,
    ler_sigma_nm=3.0,
    z_contrast_weight=0.88,
    edge_bloom_strength=0.30,
    edge_bloom_width_nm=10.0,
    convex_edge_boost=0.10,
    trench_shadow_strength=0.18,
    etd_shading_strength=0.06,
    grain_strength=0.06,
    beam_fwhm_nm=6.0,
    dose_electrons=120.0,
    detector_label="BSE",
    accel_voltage_kv=10.0,
)

SEM_PRESETS: dict[str, SEMConfig] = {
    "default": SEMConfig(),
    "cd_sem": PRESET_CD_SEM,
    "etd": PRESET_ETD_TOPO,
    "bse": PRESET_BSE_MATERIAL,
}


def reuter_bse_coefficient(atomic_number: np.ndarray) -> np.ndarray:
    """Empirical Reuter (1972) polynomial for backscattered electron yield eta(Z).

    Reference: W. Reuter, Proc. 6th Int. Conf. on X-Ray Optics and Microanalysis,
    University of Tokyo Press (1972), pp. 121-130; Goldstein et al., Scanning
    Electron Microscopy and X-Ray Microanalysis.
    """
    z = np.clip(atomic_number.astype(np.float32, copy=False), 1.0, 92.0)
    eta = -0.0254 + 0.016 * z - 1.86e-4 * (z**2) + 8.3e-7 * (z**3)
    return np.clip(eta, 0.01, 0.65)


def _correlated_noise_2d(
    shape: tuple[int, int],
    corr_length_px: float,
    rng: np.random.Generator,
    alpha: float = 0.65,
) -> np.ndarray:
    """Generate zero-mean, unit-variance 2D correlated Gaussian noise with Palasantzas-like PSD."""
    h, w = shape
    white = rng.standard_normal((h, w)).astype(np.float32)
    if corr_length_px <= 0.5:
        return white

    fy = np.fft.fftfreq(h).astype(np.float32)[:, None]
    fx = np.fft.rfftfreq(w).astype(np.float32)[None, :]
    k2 = (2.0 * np.pi * corr_length_px) ** 2 * (fx * fx + fy * fy)
    psd_sqrt = np.power(1.0 + k2, -0.5 * (alpha + 1.0)).astype(np.float32)

    spectrum = np.fft.rfft2(white) * psd_sqrt
    field = np.fft.irfft2(spectrum, s=(h, w)).astype(np.float32)
    std = float(field.std())
    if std > 1e-8:
        field = (field - float(field.mean())) / std
    return field


def _apply_litho_to_mask(
    mask: np.ndarray,
    pixel_size_nm: float,
    corner_rounding_nm: float,
    sidewall_width_nm: float,
    ler_sigma_nm: float,
    ler_corr_length_nm: float,
    ler_alpha: float,
    rng: np.random.Generator,
    is_via: bool = False,
) -> np.ndarray:
    """Apply optical corner rounding, finite sidewall slope, and correlated LER to one layer mask."""
    out = np.clip(mask.astype(np.float32, copy=False), 0.0, 1.0)
    if float(out.max()) <= 1e-6:
        return out

    px = max(float(pixel_size_nm), 0.5)

    # 1. Optical/litho corner rounding + finite sidewall taper
    eff_round_nm = corner_rounding_nm * (0.65 if is_via else 1.0)
    sigma_round_px = eff_round_nm / px
    if sigma_round_px > 0.25:
        blurred = ndimage.gaussian_filter(out, sigma=sigma_round_px, mode="nearest")
        # Preserve small isolated vias/narrow lines from excessive attenuation while rounding corners
        peak = float(blurred.max())
        if peak < 0.75 and float(out.max()) > 0.9:
            # Blend with tighter blur so sub-resolution vias stay intact as circular dots
            tight = ndimage.gaussian_filter(out, sigma=max(0.5, 0.45 * sigma_round_px), mode="nearest")
            blurred = np.maximum(blurred, tight)

        sidewall_px = max(0.55, sidewall_width_nm / px)
        # Slope steepness maps blurred edge transition to target physical sidewall width
        gain = float(np.clip(4.4 * np.sqrt(2.0 * np.pi) * sigma_round_px / sidewall_px, 4.5, 26.0))
        out = 1.0 / (1.0 + np.exp(-gain * (blurred - 0.5)))
        out = out.astype(np.float32)
    elif sidewall_width_nm > 0.0:
        out = ndimage.gaussian_filter(out, sigma=max(0.35, 0.35 * sidewall_width_nm / px), mode="nearest")

    # 2. Spatially correlated Line Edge Roughness (LER) via smooth coordinate warping
    ler_sigma_px = ler_sigma_nm / px
    if ler_sigma_px > 0.03:
        corr_px = max(1.0, ler_corr_length_nm / px)
        dx = _correlated_noise_2d(out.shape, corr_px, rng, alpha=ler_alpha) * ler_sigma_px
        dy = _correlated_noise_2d(out.shape, corr_px, rng, alpha=ler_alpha) * ler_sigma_px
        h, w = out.shape
        yy, xx = np.meshgrid(
            np.arange(h, dtype=np.float32),
            np.arange(w, dtype=np.float32),
            indexing="ij",
        )
        coords = np.array([yy + dy, xx + dx], dtype=np.float32)
        out = ndimage.map_coordinates(out, coords, order=1, mode="nearest").astype(np.float32)

    return np.clip(out, 0.0, 1.0)


def _apply_litho_stack(
    heightmap: HeightmapStack,
    config: SEMConfig,
    rng: np.random.Generator,
) -> HeightmapStack:
    """Apply independent per-layer corner rounding & LER, then re-stack the heightmap."""
    needs_litho = (
        config.corner_rounding_nm > 0.0
        or config.ler_sigma_nm > 0.0
        or config.sidewall_width_nm > 0.0
    )
    if not needs_litho:
        return heightmap

    if heightmap.layer_masks:
        specs = heightmap.stack.by_name()
        processed_masks: dict[str, np.ndarray] = {}
        for name, mask in heightmap.layer_masks.items():
            spec = specs.get(name)
            is_via = spec.is_via if spec is not None else False
            processed_masks[name] = _apply_litho_to_mask(
                mask=mask,
                pixel_size_nm=heightmap.pixel_size_nm,
                corner_rounding_nm=config.corner_rounding_nm,
                sidewall_width_nm=config.sidewall_width_nm,
                ler_sigma_nm=config.ler_sigma_nm,
                ler_corr_length_nm=config.ler_corr_length_nm,
                ler_alpha=config.ler_roughness_exp,
                rng=rng,
                is_via=is_via,
            )
        return stack_layer_masks(
            layer_masks=processed_masks,
            stack=heightmap.stack,
            pixel_size_nm=heightmap.pixel_size_nm,
            bbox_um=heightmap.bbox_um,
            mode=heightmap.mode,
            metadata=heightmap.metadata,
        )

    # Fallback when HeightmapStack was built directly without per-layer masks
    px = max(heightmap.pixel_size_nm, 0.5)
    h_nm = heightmap.height_nm.astype(np.float32, copy=True)
    mat_z = heightmap.material_z.astype(np.float32, copy=True)
    se_y = heightmap.se_yield.astype(np.float32, copy=True)
    if config.corner_rounding_nm > 0.0:
        sigma = max(0.3, 0.5 * config.corner_rounding_nm / px)
        h_nm = ndimage.gaussian_filter(h_nm, sigma=sigma, mode="nearest")
    if config.ler_sigma_nm > 0.0:
        ler_px = config.ler_sigma_nm / px
        corr_px = max(1.0, config.ler_corr_length_nm / px)
        dx = _correlated_noise_2d(h_nm.shape, corr_px, rng, alpha=config.ler_roughness_exp) * ler_px
        dy = _correlated_noise_2d(h_nm.shape, corr_px, rng, alpha=config.ler_roughness_exp) * ler_px
        h, w = h_nm.shape
        yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
        coords = np.array([yy + dy, xx + dx], dtype=np.float32)
        h_nm = ndimage.map_coordinates(h_nm, coords, order=1, mode="nearest")
        mat_z = ndimage.map_coordinates(mat_z, coords, order=1, mode="nearest")
        se_y = ndimage.map_coordinates(se_y, coords, order=1, mode="nearest")

    return HeightmapStack(
        height_nm=h_nm,
        material_z=mat_z,
        se_yield=se_y,
        top_layer_id=heightmap.top_layer_id,
        layer_masks={},
        pixel_size_nm=heightmap.pixel_size_nm,
        bbox_um=heightmap.bbox_um,
        stack=heightmap.stack,
        mode=heightmap.mode,
        metadata=heightmap.metadata,
    )


def render_sem(
    heightmap: HeightmapStack,
    config: SEMConfig | None = None,
    return_float: bool = False,
) -> SEMImage:
    """Render a stacked semiconductor `HeightmapStack` into a realistic synthetic SEM image.

    Returns `SEMImage(image, pixel_size_nm)`, a 2-tuple of a 2D `np.ndarray` (`uint8` in
    `0..255`, or `float32` in `[0, 1]` when `return_float=True`) and `pixel_size_nm` (`float`).
    """
    cfg = config or SEMConfig()
    rng = np.random.default_rng(cfg.seed)

    # Step 1: Per-layer lithography corner rounding, sidewall taper, and LER
    hm = _apply_litho_stack(heightmap, cfg, rng)
    px = max(float(hm.pixel_size_nm), 0.5)
    h_nm = hm.height_nm.astype(np.float32, copy=False)
    mat_z = hm.material_z.astype(np.float32, copy=False)
    se_y = hm.se_yield.astype(np.float32, copy=False)
    shape = h_nm.shape

    # Step 2: Material Z-contrast (Reuter BSE + material SE yield)
    eta = reuter_bse_coefficient(mat_z)
    bse_norm = np.clip((eta - 0.08) / 0.44, 0.05, 1.15)
    se_norm = np.clip((se_y - 0.60) / 0.85, 0.08, 1.15)
    w_z = float(np.clip(cfg.z_contrast_weight, 0.0, 1.0))
    material_signal = (1.0 - w_z) * se_norm + w_z * bse_norm

    # Step 3: Surface slope & topographic SE edge enhancement (secant law + SE escape bloom)
    # Dimensionless physical surface gradient (dh / dx in nm/nm)
    gy, gx = np.gradient(h_nm)
    gx = gx / px
    gy = gy / px
    slope = np.hypot(gx, gy)

    # Saturating secant-law edge yield (bright white rim along step edges)
    # Scale characteristic slope gently for damascene (shallow steps) vs conformal (tall steps)
    slope_ref = 0.45 if hm.mode == "damascene" else 1.35
    edge_core = 1.0 - np.power(1.0 + (slope / slope_ref) ** 2, -0.65)

    bloom_sigma_px = max(0.5, cfg.edge_bloom_width_nm / px)
    edge_halo = ndimage.gaussian_filter(edge_core, sigma=bloom_sigma_px, mode="nearest")
    edge_signal = 0.62 * edge_core + 0.38 * edge_halo

    # Convex top-edge boost (positive where surface curves downward around top corners)
    lap = ndimage.laplace(ndimage.gaussian_filter(h_nm, sigma=max(0.5, 0.6 * bloom_sigma_px)))
    h_span = max(float(np.percentile(h_nm, 99) - np.percentile(h_nm, 1)), 25.0)
    convexity = np.clip(-lap / (0.35 * h_span), -0.4, 1.0)
    convex_term = np.maximum(convexity, 0.0) * cfg.convex_edge_boost - np.maximum(-convexity, 0.0) * (
        0.35 * cfg.convex_edge_boost
    )

    # Step 4: Trench ambient occlusion (deep narrow spaces trap low-energy SEs)
    if cfg.trench_shadow_strength > 0.0 and h_span > 1.0:
        s_near = max(1.5, 55.0 / px)
        s_far = max(4.0, 220.0 / px)
        local_h = 0.55 * ndimage.gaussian_filter(h_nm, sigma=s_near, mode="nearest") + 0.45 * ndimage.gaussian_filter(
            h_nm, sigma=s_far, mode="nearest"
        )
        deficit = np.maximum(0.0, local_h - h_nm) / h_span
        trench_factor = np.exp(-cfg.trench_shadow_strength * 2.2 * deficit)
    else:
        trench_factor = np.ones(shape, dtype=np.float32)

    # Step 5: Directional Everhart-Thornley detector (ETD) shading
    if cfg.etd_shading_strength > 0.0:
        az = np.deg2rad(cfg.etd_azimuth_deg)
        el = np.deg2rad(cfg.etd_elevation_deg)
        dx_d = float(np.cos(el) * np.cos(az))
        dy_d = float(np.cos(el) * np.sin(az))
        dz_d = float(np.sin(el))

        # Scale normal gradient gently so tall walls shade smoothly without clipping to black
        g_scale = 0.5 / slope_ref
        nx = -gx * g_scale
        ny = -gy * g_scale
        nz = np.ones(shape, dtype=np.float32)
        inv_norm = 1.0 / np.sqrt(nx * nx + ny * ny + 1.0)
        ndotd = (nx * dx_d + ny * dy_d + nz * dz_d) * inv_norm
        etd_factor = np.clip(1.0 + cfg.etd_shading_strength * 1.4 * (ndotd - dz_d), 0.45, 1.55)
    else:
        etd_factor = np.ones(shape, dtype=np.float32)

    # Combine material contrast + topographic SE edge bloom + trench AO + ETD shading
    signal = (
        material_signal * 0.62 * trench_factor
        + cfg.edge_bloom_strength * edge_signal * (0.55 + 0.45 * material_signal)
        + convex_term * (0.45 + 0.55 * material_signal)
    ) * etd_factor

    # Step 6: Polycrystalline metal grain micro-texture & subtle dielectric charging
    if cfg.grain_strength > 0.0:
        grain_px = max(0.8, cfg.grain_scale_nm / px)
        grain = _correlated_noise_2d(shape, grain_px, rng, alpha=0.5)
        is_feature = (hm.top_layer_id >= 0).astype(np.float32)
        is_feature = ndimage.gaussian_filter(is_feature, sigma=0.7)
        signal = signal * (1.0 + cfg.grain_strength * grain * (0.25 + 0.75 * is_feature))

    if cfg.charging_strength > 0.0:
        charge_px = max(12.0, 0.18 * min(shape))
        charge = _correlated_noise_2d(shape, charge_px, rng, alpha=1.2)
        is_dielectric = (hm.top_layer_id < 0).astype(np.float32)
        is_dielectric = ndimage.gaussian_filter(is_dielectric, sigma=max(1.0, 25.0 / px))
        signal = signal + cfg.charging_strength * charge * (0.3 + 0.7 * is_dielectric)

    # Step 7: Electron probe PSF blur (FWHM -> Gaussian sigma)
    beam_sigma_px = (cfg.beam_fwhm_nm / 2.35482) / px
    if beam_sigma_px > 0.15:
        signal = filters.gaussian(signal, sigma=beam_sigma_px, preserve_range=True).astype(np.float32)

    # Normalize clean electron yield into positive range before Poisson sampling
    p_lo, p_hi = cfg.contrast_percentiles
    lo = float(np.percentile(signal, p_lo))
    hi = float(np.percentile(signal, p_hi))
    if hi - lo < 1e-6:
        clean = np.full(shape, 0.5, dtype=np.float32)
    else:
        clean = np.clip((signal - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)

    # Step 8: Poisson shot noise + detector readout noise + subtle raster scan-line drift
    noisy = clean
    if cfg.dose_electrons > 0.0:
        # Background pedestal ensures finite electron counts in deep dark trenches
        expected_e = np.maximum(1.0, cfg.dose_electrons * (0.14 + 0.86 * clean))
        sampled_e = rng.poisson(expected_e).astype(np.float32)
        noisy = (sampled_e / cfg.dose_electrons - 0.14) / 0.86

    if cfg.read_noise > 0.0:
        noisy = noisy + rng.normal(0.0, cfg.read_noise, size=shape).astype(np.float32)

    if cfg.scanline_noise > 0.0:
        row_drift = rng.normal(0.0, cfg.scanline_noise, size=(shape[0], 1)).astype(np.float32)
        row_drift = ndimage.gaussian_filter1d(row_drift, sigma=1.5, axis=0)
        noisy = noisy + row_drift

    # Final tone curve and clipping
    noisy = np.clip(noisy, 0.0, 1.0)
    if cfg.gamma != 1.0:
        noisy = np.power(noisy, float(cfg.gamma)).astype(np.float32)

    if return_float:
        return SEMImage(noisy, float(hm.pixel_size_nm))
    return SEMImage(np.clip(np.rint(noisy * 255.0), 0.0, 255.0).astype(np.uint8), float(hm.pixel_size_nm))


def add_scale_bar(
    image: np.ndarray | SEMImage,
    pixel_size_nm: float | None = None,
    detector_label: str = "InLens SE",
    accel_voltage_kv: float = 3.0,
    bar_height_px: int = 34,
) -> SEMImage:
    """Append an authentic dark SEM metadata footer with a calibrated scale bar."""
    if isinstance(image, SEMImage):
        arr = image.image
        px_nm = float(image.pixel_size_nm if pixel_size_nm is None else pixel_size_nm)
    else:
        if pixel_size_nm is None:
            raise ValueError("pixel_size_nm is required when passing a raw numpy array")
        arr = image
        px_nm = float(pixel_size_nm)

    if arr.dtype != np.uint8:
        img_u8 = np.clip(np.rint(arr * 255.0), 0.0, 255.0).astype(np.uint8)
    else:
        img_u8 = arr

    h, w = img_u8.shape[:2]
    footer_h = max(28, int(bar_height_px))
    out = np.zeros((h + footer_h, w), dtype=np.uint8)
    out[:h, :] = img_u8
    out[h:, :] = 14

    pil_img = Image.fromarray(out, mode="L")
    draw = ImageDraw.Draw(pil_img)

    # Pick a clean calibrated scale-bar length (~18-26% of image width)
    fov_nm = w * px_nm
    target_nm = 0.22 * fov_nm
    nice_values_nm = [50, 100, 200, 250, 500, 1000, 2000, 2500, 5000, 10000, 20000, 50000]
    bar_nm = min(nice_values_nm, key=lambda v: abs(v - target_nm))
    bar_px = max(12, int(round(bar_nm / px_nm)))
    bar_label = f"{bar_nm / 1000.0:g} um" if bar_nm >= 1000 else f"{bar_nm:g} nm"

    # Left-side calibrated scale bar
    pad_x = 12
    bar_y = h + footer_h // 2 - 2
    draw.rectangle((pad_x, bar_y, pad_x + bar_px, bar_y + 4), fill=235)
    draw.line((pad_x, bar_y - 3, pad_x, bar_y + 7), fill=235, width=1)
    draw.line((pad_x + bar_px, bar_y - 3, pad_x + bar_px, bar_y + 7), fill=235, width=1)
    draw.text((pad_x + bar_px + 8, h + footer_h // 2 - 6), bar_label, fill=235)

    # Right-side instrument metadata
    fov_um = fov_nm / 1000.0
    info = f"EHT={accel_voltage_kv:.1f} kV  |  {detector_label}  |  FOV={fov_um:.2f} um"
    text_bbox = draw.textbbox((0, 0), info)
    text_w = text_bbox[2] - text_bbox[0]
    if text_w + pad_x + bar_px + 80 < w:
        draw.text((w - text_w - pad_x, h + footer_h // 2 - 6), info, fill=205)

    return SEMImage(np.asarray(pil_img, dtype=np.uint8), px_nm)


def save_sem_image(image: np.ndarray | SEMImage, path: str | Path) -> Path:
    """Save a rendered SEM image (`SEMImage`, `uint8`, or `[0, 1]` float array) to disk via Pillow."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    raw = image.image if isinstance(image, SEMImage) else image
    if raw.dtype != np.uint8:
        arr = np.clip(np.rint(raw * 255.0), 0.0, 255.0).astype(np.uint8)
    else:
        arr = raw
    Image.fromarray(arr, mode="L").save(out)
    return out


def render_with_preset(
    heightmap: HeightmapStack,
    preset: str = "default",
    seed: int | None = 42,
    scale_bar: bool = False,
) -> SEMImage:
    """Render a heightmap using a named detector preset (`default`, `cd_sem`, `etd`, `bse`).

    Returns `SEMImage(image, pixel_size_nm)`.
    """
    if preset not in SEM_PRESETS:
        raise KeyError(f"Unknown preset '{preset}'. Choose from {sorted(SEM_PRESETS)}")
    cfg = replace(SEM_PRESETS[preset], seed=seed)
    sem_img = render_sem(heightmap, config=cfg)
    if scale_bar:
        sem_img = add_scale_bar(
            sem_img,
            detector_label=cfg.detector_label,
            accel_voltage_kv=cfg.accel_voltage_kv,
        )
    return sem_img
