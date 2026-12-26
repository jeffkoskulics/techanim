"""Story: a Manim scene cut into beats that can be rendered separately."""

import textwrap

import numpy as np
from manim import UL, Create, FadeIn, FadeOut, Flash, MathTypst, Scene, Text, VGroup, Write

from . import theme

WORDS_PER_SECOND = 2.7
SIMPLE = (FadeIn, FadeOut, Create, Write, Flash)   # end state is just added or removed
FRAME_W, FRAME_H, MARGIN = 14.222, 8.0, 0.45


def text(s, size=theme.BODY, color=theme.INK, **kw):
    return Text(s, font=theme.FONT, font_size=size, color=color, **kw)


def math(s, size=40, color=theme.INK):
    """An equation in Typst math syntax, e.g. "S_t = max(0, S_(t-1) + z_t - k)"."""
    return MathTypst(s, font_size=size, color=color)


class Story(Scene):
    """Subclass, list the beats in order, and write one method for each.

        class Demo(Story):
            title = "..."
            beats = ["setup", "result"]

    Every beat runs in every process, so state carries over. Beats that were
    not asked for are skipped at almost no cost, which is what makes stills
    cheap and lets each beat render on its own core.
    """

    title = ""
    beats: list[str] = []

    only = None          # names of the beats to render; None = all
    stills = False       # skip everything, keep one frame per caption

    def setup(self):
        self.camera.background_color = theme.BG
        self.caption = None
        self._read_until = 0.0
        self.report = {"beats": [], "captions": [], "warnings": []}
        self.frames = {}

    @property
    def now(self):
        return float(self.renderer.time)

    def construct(self):
        for name in self.beats:
            wanted = not self.stills and (self.only is None or name in self.only)
            self.skipping = not wanted
            self.next_section(name, skip_animations=not wanted)
            self.beat, start = name, self.now
            if name == self.beats[0] and self.title:
                self.heading = text(self.title, theme.TITLE, weight="SEMIBOLD")
                self.heading.to_corner(UL, buff=MARGIN)
                self.add(self.heading)
            getattr(type(self), name)(self)
            self.finish_reading()
            self._close_caption()
            self.report["beats"].append(
                {"name": name, "start": start, "seconds": self.now - start})

    def play(self, *animations, **kw):
        """In a skipped beat, jump to the end state of simple animations."""
        if self.skipping and all(type(a) in SIMPLE for a in animations):
            for a in animations:
                if type(a) is FadeOut:
                    self.add(a.mobject)          # a new group takes its members out of the scene
                    self.remove(a.mobject)
                elif type(a) is not Flash:
                    self.add(a.mobject)
            self.renderer.time += kw.get("run_time") or max(a.run_time for a in animations)
        else:
            super().play(*animations, **kw)

    # --- captions -----------------------------------------------------------

    def say(self, words):
        """Replace the caption. The scene holds until it can be read."""
        self.finish_reading()
        self._close_caption()
        lines = textwrap.wrap(words, 78)
        if len(lines) > 2:
            raise ValueError(f"Caption is {len(lines)} lines, limit is 2: {words!r}")
        new = VGroup(*[text(line, theme.BODY) for line in lines])
        for i, line in enumerate(new):
            line.move_to([0, -3.22 - 0.42 * i, 0])
        start = self.now
        old, self.caption = self.caption, new
        if old is not None:
            self.play(FadeOut(old), run_time=0.2)
        self.play(FadeIn(new), run_time=0.3)
        self._read_until = self.now + len(words.split()) / WORDS_PER_SECOND
        self._open = (start, words)

    def finish_reading(self):
        left = self._read_until - self.now
        if left > 0.05:
            self.wait(left)

    def _close_caption(self):
        if getattr(self, "_open", None):
            start, words = self._open
            if self.stills:
                self._snap()
            self.report["captions"].append([start, self.now, words])
            self._open = None

    def clear_stage(self):
        """Fade out everything but the title. Call it first in a beat that needs
        an empty stage, not last in the one before, so stills show full frames."""
        self.finish_reading()
        self._close_caption()
        old = [m for m in self.mobjects if m is not getattr(self, "heading", None)]
        for m in old:
            m.clear_updaters()
        if drawn := [m for m in old if m.family_members_with_points()]:
            self.play(*[FadeOut(m) for m in drawn], run_time=0.4)
        self.remove(*old)
        self.caption = None

    # --- stills and layout check -------------------------------------------------------

    def _snap(self):
        """Keep the frame as it looks when the current caption has been read."""
        self.update_mobjects(0)
        self.renderer.update_frame(self)
        n = sum(k.startswith(self.beat + " ") for k in self.frames) + 1
        key = f"{self.beat} {n}"
        self.frames[key] = np.array(self.renderer.get_frame())[..., :3]
        self._lint(key)

    def _lint(self, beat):
        """Report text that leaves the frame or sits on other text."""
        boxes = []
        for top in self.mobjects:
            for m in top.get_family():
                if isinstance(m, (Text, MathTypst)) and m.width > 0 and _visible(m):
                    c, w, h = m.get_center(), m.width / 2, m.height / 2
                    label = getattr(m, "text", None) or "equation"
                    boxes.append((label, c[0] - w, c[0] + w, c[1] - h, c[1] + h))
        warn = self.report["warnings"].append
        for i, (a, l, r, b, t) in enumerate(boxes):
            if max(-l, r) > FRAME_W / 2 - 0.15 or max(-b, t) > FRAME_H / 2 - 0.15:
                warn(f"{beat}: off frame: {a!r}")
            for (a2, l2, r2, b2, t2) in boxes[i + 1:]:
                if min(r, r2) - max(l, l2) > 0.03 and min(t, t2) - max(b, b2) > 0.03:
                    warn(f"{beat}: overlap: {a!r} / {a2!r}")


def _visible(m):
    return any(s.get_fill_opacity() > 0.05 or s.get_stroke_opacity() > 0.05
               for s in m.family_members_with_points())
