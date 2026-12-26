"""Panel: a plot whose contents can follow a single clock."""

import numpy as np
from manim import (DOWN, LEFT, RIGHT, UP, DashedLine, Dot, Line, Rectangle,
                   VGroup, VMobject)

from . import theme
from .story import text


class Panel(VGroup):
    """Axes in data units. Give y (or x) limits > 0 and ylog/xlog for log scale.

    Ticks are a list of values, or {value: "label"}.
    """

    def __init__(self, x, y, width, height, xticks=(), yticks=(), xlabel="",
                 ylabel="", xlog=False, ylog=False, center=(0, 0)):
        super().__init__()
        self.fx = np.log10 if xlog else np.asarray
        self.fy = np.log10 if ylog else np.asarray
        self.xlim, self.ylim = x, y
        self.box = Rectangle(width=width, height=height, stroke_width=0)
        self.box.move_to([*center, 0])
        self.add(self.box)
        lo = self.box.get_corner(DOWN + LEFT)
        self.add(Line(lo, lo + RIGHT * width, color=theme.MUTED, stroke_width=2),
                 Line(lo, lo + UP * height, color=theme.MUTED, stroke_width=2))
        self.ticks = VGroup()
        for v, s in _labels(xticks):
            p = self.pt(v, y[0])
            self.ticks.add(Line(p, p + 0.08 * DOWN, color=theme.MUTED, stroke_width=2))
            self.ticks.add(text(s, theme.SMALL, theme.MUTED).move_to(p + 0.27 * DOWN))
        for v, s in _labels(yticks):
            p = self.pt(x[0], v)
            self.ticks.add(Line(p, p + 0.08 * LEFT, color=theme.MUTED, stroke_width=2))
            self.ticks.add(text(s, theme.SMALL, theme.MUTED)
                           .next_to(p + 0.08 * LEFT, LEFT, buff=0.1))
        self.add(self.ticks)
        if xlabel:
            self.add(text(xlabel, theme.SMALL, theme.MUTED)
                     .next_to(self.box, DOWN, buff=0.52))
        if ylabel:
            self.add(text(ylabel, theme.SMALL, theme.INK)
                     .next_to(self.box, UP, buff=0.12).align_to(self.box, LEFT))

    def pt(self, x, y):
        """Data to screen. Arrays give an (n, 3) array."""
        (x0, x1), (y0, y1) = self.fx(self.xlim), self.fy(self.ylim)
        lo, hi = self.box.get_corner(DOWN + LEFT), self.box.get_corner(UP + RIGHT)
        u = (self.fx(x) - x0) / (x1 - x0)
        v = (self.fy(y) - y0) / (y1 - y0)
        u, v = np.broadcast_arrays(u, v)
        return np.stack([lo[0] + u * (hi[0] - lo[0]),
                         lo[1] + v * (hi[1] - lo[1]), 0 * u], axis=-1)

    def line(self, xs, ys, color=theme.DATA, width=3):
        m = VMobject(stroke_color=color, stroke_width=width)
        return m.set_points_as_corners(self.pt(np.asarray(xs, float), np.asarray(ys, float)))

    def area(self, xs, ys, base=0.0, color=theme.DATA, opacity=0.35):
        xs = np.asarray(xs, float)
        ring = np.vstack([self.pt(xs, np.asarray(ys, float)),
                          self.pt(xs[::-1], np.full(len(xs), base))])
        m = VMobject(fill_color=color, fill_opacity=opacity, stroke_width=0)
        return m.set_points_as_corners(np.vstack([ring, ring[:1]]))

    def dots(self, xs, ys, color=theme.DATA, radius=0.05):
        """One object however many points: Manim copies objects constantly, so
        60 separate Dots cost far more than one shape with 60 circles."""
        m = VMobject(fill_color=color, fill_opacity=1, stroke_width=0)
        m.disc = Dot(radius=radius).points
        centres = self.pt(np.atleast_1d(np.asarray(xs, float)), np.atleast_1d(np.asarray(ys, float)))
        m.set_points((centres[:, None] + m.disc[None]).reshape(-1, 3))
        return m

    def hline(self, y, color=theme.MUTED, dashed=True):
        a, b = self.pt(self.xlim[0], y), self.pt(self.xlim[1], y)
        return (DashedLine if dashed else Line)(a, b, color=color, stroke_width=2)

    def vline(self, x, color=theme.MUTED, dashed=True):
        a, b = self.pt(x, self.ylim[0]), self.pt(x, self.ylim[1])
        return (DashedLine if dashed else Line)(a, b, color=color, stroke_width=2)

    def trace(self, xs, ys, clock, color=theme.DATA, dots=True, line=True):
        """Data revealed up to clock.get_value(), a ValueTracker in x units.

        Panels that share a clock stay in step.
        """
        xs, ys = np.asarray(xs, float), np.asarray(ys, float)
        out = VGroup()
        if line:
            path = VMobject(stroke_color=color, stroke_width=2.5)

            def grow(m):
                t = clock.get_value()
                n = np.searchsorted(xs, t, side="right")
                if n == 0:
                    m.clear_points()
                    return
                px, py = xs[:n], ys[:n]
                if n < len(xs) and t > xs[n - 1]:
                    px, py = np.append(px, t), np.append(py, np.interp(t, xs, ys))
                if len(px) > 1:
                    m.set_points_as_corners(self.pt(px, py))
                else:
                    m.clear_points()
            path.add_updater(grow, call_updater=True)
            out.add(path)
        if dots:
            marks = self.dots(xs, ys, color)
            every, per = marks.points.copy(), len(marks.disc)

            def show(m):
                m.set_points(every[:per * np.searchsorted(xs, clock.get_value(), side="right")])
            marks.add_updater(show, call_updater=True)
            out.add(marks)
        return out


def _labels(ticks):
    return ticks.items() if isinstance(ticks, dict) else [(v, f"{v:g}") for v in ticks]
