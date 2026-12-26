"""Canvas: a raster picture redrawn for each frame, for what vector shapes do badly
(particle clouds, glows, textures, tilted solids)."""

import cairo
import numpy as np
from manim import ImageMobject, config

from . import theme


class Canvas(ImageMobject):
    """draw(ctx) paints with pycairo in scene units, origin at the scene's, y up.

    It is called again whenever something changes, so read clocks inside it. Text goes
    on the scene, not in here, where the layout check cannot see it.
    """

    def __init__(self, draw, width, height, center=(0, 0)):
        self.draw_on, self.at = draw, center
        self.scale_px = config.pixel_height / config.frame_height
        self.shape = round(height * self.scale_px), round(width * self.scale_px)
        super().__init__(np.zeros((*self.shape, 4), "uint8"))
        self.stretch_to_fit_width(width).stretch_to_fit_height(height)
        self.move_to([*center, 0]).set_z_index(-1)          # behind titles and labels
        self.add_updater(Canvas.redraw, call_updater=True)

    def redraw(self):
        rows, cols = self.shape
        surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, cols, rows)
        ctx = cairo.Context(surface)
        s = self.scale_px
        ctx.set_matrix(cairo.Matrix(s, 0, 0, -s, cols / 2 - s * self.at[0],
                                    rows / 2 + s * self.at[1]))
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_source_rgb(*rgb(theme.BG))     # opaque: no alpha edges to blend twice
        ctx.paint()
        self.draw_on(ctx)
        surface.flush()
        bgra = np.ndarray((rows, cols, 4), "uint8", surface.get_data(), strides=(surface.get_stride(), 4, 1))
        self.pixel_array = bgra[..., [2, 1, 0, 3]]


def rgb(color):
    return tuple(int(color[i:i + 2], 16) / 255 for i in (1, 3, 5))


def polygon(ctx, points, color, alpha=1.0):
    ctx.move_to(*points[0])
    for p in points[1:]:
        ctx.line_to(*p)
    ctx.close_path()
    ctx.set_source_rgba(*rgb(color), alpha)
    ctx.fill()


def polyline(ctx, points, color, width, alpha=1.0):
    """width in scene units."""
    ctx.move_to(*points[0])
    for p in points[1:]:
        ctx.line_to(*p)
    ctx.set_source_rgba(*rgb(color), alpha)
    ctx.set_line_width(width)
    ctx.stroke()


def picture(ctx, gray, corner, along, up, alpha=1.0):
    """Paint a 2D array (0 to 1, row 0 at corner) on the parallelogram corner, +along, +up."""
    rows, cols = gray.shape
    level = (np.clip(gray, 0, 1) * 255).astype("uint8")
    stride = cairo.ImageSurface.format_stride_for_width(cairo.FORMAT_RGB24, cols)
    data = np.zeros((rows, stride), "uint8")
    data[:, :cols * 4] = np.repeat(level, 4, axis=1)
    surface = cairo.ImageSurface.create_for_data(data, cairo.FORMAT_RGB24, cols, rows, stride)
    ctx.save()
    ctx.transform(cairo.Matrix(along[0] / cols, along[1] / cols, up[0] / rows, up[1] / rows, *corner))
    ctx.rectangle(0, 0, cols, rows)
    ctx.clip()
    ctx.set_source_surface(surface)
    ctx.get_source().set_filter(cairo.FILTER_BILINEAR)
    ctx.get_source().set_extend(cairo.EXTEND_PAD)
    ctx.paint_with_alpha(alpha)
    ctx.restore()


def cloud(ctx, points, color, dot=0.018, glow=0.35, strength=1.0):
    """Tiny dots smeared into a glow. points is (n, 2) or (n, 3) with a weight of 0 to 1."""
    points = np.asarray(points, float)
    if not len(points):
        return
    weight = points[:, 2] if points.shape[1] > 2 else np.ones(len(points))
    cell = glow / 6
    lo = points[:, :2].min(0) - 3 * glow
    size = np.ceil((points[:, :2].max(0) + 3 * glow - lo) / cell).astype(int) + 1
    grid, *_ = np.histogram2d(points[:, 1], points[:, 0], weights=weight, bins=size[::-1],
                              range=[[lo[1], lo[1] + size[1] * cell], [lo[0], lo[0] + size[0] * cell]])
    k = np.exp(-0.5 * (np.arange(-12, 13) / 4)**2)
    for axis in (0, 1):
        grid = np.apply_along_axis(np.convolve, axis, grid, k, "same")
    alpha = 1 - np.exp(-strength * grid / 40)
    r, g, b = rgb(color)
    data = np.empty((*grid.shape, 4), "uint8")
    for i, c in enumerate((b, g, r, 1.0)):              # premultiplied BGRA
        data[..., i] = np.round(255 * c * alpha)
    data = np.ascontiguousarray(data)
    surface = cairo.ImageSurface.create_for_data(data, cairo.FORMAT_ARGB32, size[0], size[1], size[0] * 4)
    ctx.save()
    ctx.translate(*lo)
    ctx.scale(cell, cell)
    ctx.set_source_surface(surface)
    ctx.get_source().set_filter(cairo.FILTER_BILINEAR)
    ctx.paint()
    ctx.restore()
    white = [0.45 + 0.55 * c for c in (r, g, b)]
    for w in (0.25, 0.5, 0.75, 1.0):                    # four brightness levels, one stroke each
        for x, y in points[(weight > w - 0.25) & (weight <= w), :2]:
            ctx.move_to(x, y)
            ctx.line_to(x, y)
        ctx.set_source_rgba(*white, 0.85 * w)
        ctx.set_line_width(dot * 2)
        ctx.stroke()
