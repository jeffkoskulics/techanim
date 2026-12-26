"""Why edges glow in an electron microscope, and what the ground wire sees."""

from types import SimpleNamespace

import edge_bloom_math as m
import numpy as np
from manim import (DOWN, LEFT, RIGHT, UP, Create, FadeIn, FadeOut, Line, ValueTracker, VGroup,
                   linear, smooth)

from techanim import Canvas, Panel, Story, text, theme
from techanim.canvas import cloud, picture, polygon, polyline

BEAM, COPPER, SHADE, OXIDE, SILICON = "#FFD27A", "#B07C4B", "#744F2D", "#33415A", "#262B35"
D = m.load()
WIDE, DEEP = 480.0, 180.0                   # imaged area, nm: two lines
MID = (D["x"] > 105) & (D["x"] < 135)
EDGE = m.LEFT + 2                           # beam position called "the edge"


def look(key, x):
    """A simulated quantity at beam position x; the lines repeat every PITCH."""
    return np.interp(np.mod(x, m.PITCH), D["x"], D[key])


def middle(key):
    return float(D[key][MID].mean())


def micrograph(key, low, high, dose=60, seed=4):
    """What scanning the area records, with counting noise from `dose` electrons a pixel."""
    x = np.arange(WIDE) + 0.5
    clean = np.tile(look(key, x), (int(DEEP), 1))
    spread = np.sqrt(np.maximum(look("seen", x), 0.05) / dose)
    noisy = clean + np.random.default_rng(seed).normal(0, 1, clean.shape) * spread
    return (noisy - low) / (high - low)


SEEN = micrograph("seen", 0.25, 1.0)
GROUND = micrograph("ground", -0.75, 0.35)


class View:
    """Orthographic camera on the block: tilt 0 looks straight down, 90 from the side."""

    def __init__(self, tilt, turn, scale, x, y, about):
        self.p = np.array([tilt, turn, scale, x, y, about], float)

    def toward(self, other, a):
        return View(*(self.p + a * (other.p - self.p)))

    def at(self, x, y, z):
        tilt, turn, s, cx, cy, about = self.p
        c, t = np.radians(turn), np.radians(tilt)
        x = np.asarray(x, float) - about
        return (cx + s * (x * np.cos(c) - y * np.sin(c)),
                cy + s * ((x * np.sin(c) + y * np.cos(c)) * np.cos(t) + z * np.sin(t)))


def block(ctx, v, x0, x1, low, lines=1, plugs=False):
    """The sample from x0 to x1, cut at y = 0 and at depth `low`, with the micrograph on top."""
    def front(a, b, bottom, top, color):
        polygon(ctx, [v.at(a, 0, bottom), v.at(b, 0, bottom), v.at(b, 0, top), v.at(a, 0, top)], color)

    def top(a, b, z):
        corner, along, up = (np.array(v.at(*p)) for p in ((a, 0, z), (b, 0, z), (a, DEEP, z)))
        gray = SEEN[:, np.arange(int(a), int(b)) % SEEN.shape[1]]
        picture(ctx, gray, corner, along - corner, up - corner)

    front(x0, x1, max(low, m.OXIDE_BOTTOM), 0, OXIDE)
    if low < m.OXIDE_BOTTOM:
        front(x0, x1, low, m.OXIDE_BOTTOM, SILICON)
    top(x0, x1, 0)
    for k in reversed(range(lines)):          # far to near
        a, b = m.LEFT + k * m.PITCH, m.RIGHT + k * m.PITCH
        polygon(ctx, [v.at(a, 0, 0), v.at(a, DEEP, 0), v.at(a, DEEP, m.HEIGHT), v.at(a, 0, m.HEIGHT)], SHADE)
        if plugs:
            front(k * m.PITCH + m.PLUG[0], k * m.PITCH + m.PLUG[1], max(low, m.OXIDE_BOTTOM), 1, COPPER)
        front(a, b, 0, m.HEIGHT, COPPER)
        top(a, b, m.HEIGHT)


def surface(x):
    u = np.mod(x, m.PITCH)
    return np.where((u >= m.LEFT) & (u < m.RIGHT), m.HEIGHT, 0.0)


def sweep(x0, x1, seconds, linger=7.0):
    """Beam position over time, slowing where the signal is bright so the bloom can be seen."""
    x = np.linspace(x0, x1, 2000)
    slow = 1 + linger * np.clip((look("seen", x) - 0.6) / 0.24, 0, 1)
    t = np.cumsum(slow)
    t = seconds * (t - t[0]) / (t[-1] - t[0])
    return lambda now: np.interp(now, t, x)


class Emission:
    """Secondary electrons as a function of time, so any frame can be drawn on its own.

    Each particle is reborn every `life` seconds where the beam is at that moment, and
    appears with a chance proportional to the simulated yield there.
    """

    def __init__(self, beam, n=2600, life=0.8, speed=62, seed=7):
        rng = np.random.default_rng(seed)
        self.beam, self.life, self.n = beam, life, n
        self.phase = rng.random(n)
        self.dice = rng.random((5, 5, n))
        self.pace = speed * rng.gamma(4, 0.25, n)

    def at(self, t):
        turn = np.floor(t / self.life - self.phase)
        born = (turn + self.phase) * self.life
        age = t - born
        chance, wall, out, spin, deep = self.dice[turn.astype(int) % 5, :, np.arange(self.n)].T
        x = self.beam(np.maximum(born, 0))
        alive = (born >= 0) & (chance < look("seen", x) / D["seen"].max())
        u, on = np.mod(x, m.PITCH), surface(x) > 0
        side = on & (wall < look("side", x) / np.maximum(look("emitted", x), 1e-6))
        left = u < m.PITCH / 2
        normal = np.sqrt(out)                                # cosine law
        tangent, spin = np.sqrt(1 - out), 2 * np.pi * spin
        a, b = tangent * np.cos(spin), tangent * np.sin(spin)
        go = np.where(side, [np.where(left, -normal, normal), a, b], [a * np.where(on, 1, 0.45), b, normal])
        z0 = np.where(side, m.HEIGHT - 18 * deep, surface(x))
        x0 = np.where(side, x - u + np.where(left, m.LEFT, m.RIGHT), x)
        r = self.pace * age
        z = z0 + go[2] * r + 25 * age**2                     # drifting up to the detector
        keep = alive & (z > 0)
        return (x0 + go[0] * r)[keep], (go[1] * r)[keep], z[keep], ((1 - age / self.life) ** 0.8)[keep]


def draw_beam(ctx, v, x, y=0.0, top=3.4):
    px, py = v.at(x, y, float(surface(x)))
    for width, alpha in ((0.16, 0.12), (0.09, 0.25), (0.035, 1.0)):
        polyline(ctx, [(px, py), (px, top)], BEAM, width, alpha)


def draw_cloud(ctx, v, emission, t, strength=0.16):
    x, y, z, w = emission.at(t)
    cloud(ctx, np.stack([*v.at(x, y, z), w], 1), theme.DATA, dot=0.011, glow=0.28, strength=strength)


def trimmed(paths, out):
    """Each electron's path as an array; backscattered ones carry on into vacuum."""
    result = []
    for k in range(paths.shape[1]):
        p = paths[:, k]
        p = p[:np.flatnonzero((p != p[-1]).any(1)).max(initial=0) + 2]
        if out[k]:
            step = p[-1] - p[-2]
            p = np.vstack([p, p[-1] + 90 * step / max(np.hypot(*step), 1e-6)])
        result.append(p)
    return result


FLAT = trimmed(D["flat_tracks"], D["flat_out"])
NEAR = trimmed(D["edge_tracks"], D["edge_out"])


def draw_tracks(ctx, v, tracks, grown, alpha=1.0):
    rng = np.random.default_rng(1)
    for p in tracks:
        n = max(2, int(np.ceil(grown * len(p))))
        polyline(ctx, np.stack(v.at(p[:n, 0], 0, p[:n, 1]), 1), BEAM, 0.014, 0.6 * alpha)
        freed = p[:-1][rng.random(len(p) - 1) < 0.35]
        freed = freed[:int(grown * len(freed))]
        ctx.set_line_width(0.02)
        for x, z in freed + rng.normal(0, 0.7, freed.shape):
            q = v.at(x, 0, z)
            ctx.move_to(*q)
            ctx.line_to(*q)
        ctx.set_source_rgba(0.62, 0.83, 0.97, 0.8 * alpha)
        ctx.stroke()


ABOVE = View(0, 0, 0.0185, 0, -1.55, WIDE / 2)
TILTED = View(62, 10, 0.0135, 0, 0.2, WIDE / 2)


class EdgeBloom(Story):
    title = "Why do edges glow?"
    beats = ["image", "scan", "inside", "ground", "mirror"]

    def flow(self, clock, seconds, *also):
        """Let time run, so electrons keep moving while the caption is read."""
        self.play(clock.animate(rate_func=linear, run_time=seconds).increment_value(seconds), *also)

    def image(self):
        shown = ValueTracker(0)

        def draw(ctx):
            rows = SEEN.shape[0]
            left = round(rows * (1 - shown.get_value()))
            corner, right = np.array(ABOVE.at(0, left, 0)), np.array(ABOVE.at(WIDE, left, 0))
            polygon(ctx, [ABOVE.at(*p, 0) for p in ((0, 0), (WIDE, 0), (WIDE, DEEP), (0, DEEP))], "#0B0E13")
            if left < rows:
                picture(ctx, SEEN[left:], corner, right - corner, np.array(ABOVE.at(0, DEEP, 0)) - corner)
        self.add(Canvas(draw, 14.2, 5.6, (0, 0.2)))
        self.say("Two copper lines on oxide, seen from above in an electron microscope.")
        self.play(shown.animate.set_value(1), run_time=3.5, rate_func=linear)
        p, q = ABOVE.at(WIDE - 110, 0, 0), ABOVE.at(WIDE - 10, 0, 0)
        bar = Line([p[0], p[1] - 0.25, 0], [q[0], q[1] - 0.25, 0], color=theme.MUTED, stroke_width=4)
        size = text("100 nm", theme.SMALL, theme.MUTED).next_to(bar, LEFT, buff=0.15)
        self.play(FadeIn(bar), FadeIn(size), run_time=0.4)
        self.say("It is the same copper everywhere. So why are the edges so bright?")
        tag = text("edges", theme.BODY, theme.ALERT).move_to([0, 2.4, 0])
        marks = VGroup(*[Line(tag.get_bottom() + 0.08 * DOWN, [*ABOVE.at(x, DEEP - 12, 0), 0],
                              color=theme.ALERT, stroke_width=3) for x in (m.RIGHT, m.PITCH + m.LEFT)])
        self.play(FadeIn(tag), Create(marks), run_time=0.7)

    def scan(self):
        wait, cross = 4.5, 16.0
        path = sweep(4, WIDE - 4, cross)
        beam = lambda t: path(np.asarray(t) - wait)
        clock, tilt, on = ValueTracker(0), ValueTracker(0), ValueTracker(0)
        emission = Emission(beam)

        def draw(ctx):
            v, t = ABOVE.toward(TILTED, tilt.get_value()), clock.get_value()
            block(ctx, v, 0, WIDE, -55, lines=2)
            if on.get_value():
                draw_cloud(ctx, v, emission, t)
                draw_beam(ctx, v, float(beam(t)), top=3.05)
        old = [o for o in self.mobjects if o not in (self.heading, self.caption)]
        self.add(Canvas(draw, 14.2, 4.75, (0, 1.2)))
        self.remove(*old)
        self.play(tilt.animate.set_value(1), run_time=2.2, rate_func=smooth)
        on.set_value(1)
        width = WIDE * TILTED.p[2] * np.cos(np.radians(TILTED.p[1]))
        p = Panel((0, WIDE), (0, 1), width, 0.9, xticks=range(0, 481, 120), yticks=[0, 1],
                  xlabel="beam position (nm)", ylabel="secondaries detected per beam electron",
                  center=(0, -1.6))
        where = SimpleNamespace(get_value=lambda: float(beam(clock.get_value())))
        x = np.arange(4, WIDE - 3, 2.0)
        trace = p.trace(x, look("seen", x), where, dots=False)
        self.add(trace)
        self.say("Tilt it and follow one scan line. Each blue dot is a secondary electron.")
        self.flow(clock, wait, FadeIn(p, run_time=0.5))
        self.say("Over flat copper the cloud is steady. At each edge it blooms.")
        self.flow(clock, cross)

    def inside(self):
        self.clear_stage()
        first, last = View(62, 10, 0.026, -2.7, -1.5, 120), View(90, 0, 0.030, -2.7, -1.6, 120)
        side, clock = ValueTracker(0), ValueTracker(0)
        flat, near, fade, skin = (ValueTracker(0) for _ in range(4))
        start = 110.0                                         # time at which the beam is at the edge
        emission = Emission(lambda t: np.where(np.asarray(t) < start, 120.0, EDGE))

        def draw(ctx):
            v, t = first.toward(last, side.get_value()), clock.get_value()
            block(ctx, v, -30, 285, -36)
            a = skin.get_value()
            if a:
                for x0, x1, z0, z1 in ((60, 180, 97, 100), (60, 63, 0, 100), (177, 180, 0, 100)):
                    q = [v.at(x, 0, z) for x, z in ((x0, z0), (x1, z0), (x1, z1), (x0, z1))]
                    polygon(ctx, q, theme.DATA, 0.75 * a)
            if flat.get_value() and fade.get_value() < 1:
                draw_tracks(ctx, v, FLAT, flat.get_value(), 1 - fade.get_value())
            if near.get_value():
                draw_tracks(ctx, v, NEAR, near.get_value())
            if t:
                draw_cloud(ctx, v, emission, t, 0.14)
                draw_beam(ctx, v, 120.0 if t < start else EDGE, top=3.0)
        c = Canvas(draw, 9.4, 5.7, (-2.41, 0.1))
        self.play(FadeIn(c), run_time=0.5)
        self.say("Slice one line open.")
        self.play(side.animate.set_value(1), run_time=1.6, rate_func=smooth)
        clock.set_value(0.01)
        self.say("Beam electrons scatter in the copper and free secondaries all along the way.")
        self.flow(clock, 5.5, flat.animate(rate_func=linear, run_time=5.5).set_value(1))
        self.say("But a secondary is slow. It escapes only from the last nanometer or so.")
        note = text("escape layer (drawn 3× thicker)", theme.SMALL, theme.DATA).move_to([2.6, 1.6, 0], LEFT)
        self.flow(clock, 5.2, skin.animate(run_time=1).set_value(1), FadeIn(note, run_time=1))

        def tally(name, value, color, y):
            return VGroup(text(name, theme.BODY, color).move_to([2.6, y, 0], LEFT),
                          text(f"{value:.2f}", 40, color, weight="SEMIBOLD").move_to([4.6, y, 0], LEFT))
        a = VGroup(text("detected per beam electron", theme.SMALL, theme.MUTED).move_to([2.6, 0.75, 0], LEFT),
                   tally("middle", middle("seen"), theme.INK, 0.15))
        self.play(FadeIn(a), run_time=0.4)
        self.say("Near an edge, the side wall is a second way out.")
        clock.set_value(start - 0.01)
        self.play(fade.animate.set_value(1), run_time=0.4)
        clock.set_value(start)
        self.flow(clock, 4.0, near.animate(rate_func=linear, run_time=4).set_value(1))
        b = tally("edge", look("seen", EDGE), theme.ALERT, -0.55)
        self.flow(clock, 3.5, FadeIn(b, run_time=0.4))

    def ground(self):
        self.clear_stage()
        v = View(90, 0, 0.0172, -3.9, 0.45, 120)
        knots = np.array([(0, 120), (9.5, 120), (11, EDGE), (21, EDGE), (22, 24)], float)
        path = sweep(24, 216, 12)
        beam = lambda t: np.where(np.asarray(t) < 22, np.interp(t, knots[:, 0], knots[:, 1]),
                                  path(np.asarray(t) - 22))
        clock, emission = ValueTracker(0.01), Emission(beam)
        fine = np.linspace(0, 34, 3401)
        moved = np.cumsum(look("ground", beam(fine))) * 0.01 * 130      # nm travelled in the plug

        def draw(ctx):
            t = clock.get_value()
            block(ctx, v, 0, m.PITCH, -178, plugs=True)
            slide = np.interp(t, fine, moved)
            for column in range(3):
                z = m.OXIDE_BOTTOM + np.mod(np.arange(12) * 15 + 5 * column - slide, 180)
                for q in zip(*v.at(np.full(12, 114.0 + 6 * column), 0, z)):
                    ctx.move_to(*q)
                    ctx.line_to(*q)
            ctx.set_line_width(0.055)
            ctx.set_source_rgb(0.80, 0.96, 0.86)
            ctx.stroke()
            flow = float(look("ground", beam(t)))                  # arrow along the plug
            half, tip = 10 + 40 * abs(flow), -np.sign(flow)
            a, b = (np.array(v.at(146, 0, -88 + s * tip * half)) for s in (-1, 1))
            polyline(ctx, [a, b], theme.MODEL, 0.05)
            polygon(ctx, [b + [0, 0.2 * tip], b + [-0.11, 0], b + [0.11, 0]], theme.MODEL)
            draw_cloud(ctx, v, emission, t, 0.14)
            draw_beam(ctx, v, float(beam(t)), top=3.0)
        self.play(FadeIn(Canvas(draw, 5.6, 5.7, (-3.9, 0.1))), run_time=0.5)
        names = VGroup(text("copper", theme.SMALL, theme.BG).move_to([*v.at(120, 0, 58), 0]),
                       text("oxide", theme.SMALL).move_to([*v.at(40, 0, -88), 0]),
                       text("electrons", theme.SMALL, theme.MODEL).move_to([*v.at(195, 0, -88), 0]),
                       text("grounded silicon", theme.SMALL).move_to([*v.at(120, 0, -164), 0]))
        self.play(FadeIn(names), run_time=0.3)

        def column(share, x, color):
            rows = [100, *(round(100 * float(share(k))) for k in ("emitted", "back", "lost"))]
            rows.append(100 - sum(rows[1:]))
            return VGroup(*[text(f"{n}".replace("-", "−"), theme.BODY, color if i == 4 else theme.INK,
                                 weight="SEMIBOLD" if i == 4 else "NORMAL").move_to([x, 1.45 - 0.62 * i, 0], RIGHT)
                            for i, n in enumerate(rows)]), rows
        labels = ["beam electrons in", "secondaries out", "backscattered out", "stopped elsewhere", "down to ground"]
        table = VGroup(*[text(s, theme.BODY, theme.MODEL if i == 4 else theme.INK).move_to([-0.3, 1.45 - 0.62 * i, 0], LEFT)
                         for i, s in enumerate(labels)])
        heads = [text(s, theme.SMALL, theme.MUTED).move_to([x, 2.1, 0], RIGHT) for s, x in (("middle", 4.6), ("edge", 6.4))]
        flat, rows = column(middle, 4.6, theme.MODEL)
        near, edge = column(lambda k: look(k, EDGE), 6.4, theme.ALERT)
        self.say("This line is grounded, so charge must balance.")
        self.flow(clock, 3.2, FadeIn(table, run_time=0.5), FadeIn(heads[0], run_time=0.5))
        out = rows[1] + rows[2] + rows[3]
        self.say(f"In the middle, 100 go in and {out} come out. The other {rows[4]} drain to ground.")
        self.flow(clock, 9.5 - clock.get_value(), FadeIn(flat, run_time=0.5))
        self.say("At the edge, more electrons leave than arrive.")
        self.flow(clock, 1.5)
        self.flow(clock, 3.0, FadeIn(heads[1], run_time=0.5), FadeIn(near, run_time=0.5))
        self.say(f"So the current reverses: the ground wire sends {-edge[4]} back up.")
        self.flow(clock, 21 - clock.get_value())
        self.play(FadeOut(VGroup(table, *heads, flat, near)), run_time=0.4)
        p = Panel((24, 216), (-0.8, 1), 5.6, 3.6, xticks=[60, 120, 180], yticks=[-0.5, 0, 0.5, 1],
                  xlabel="beam position (nm)", ylabel="electrons per beam electron", center=(3.4, 0.35))
        self.say("Scan across, and the ground current dips exactly where the image glows.")
        self.flow(clock, 1.0, FadeIn(p, run_time=0.5), Create(p.hline(0), run_time=0.5))
        x = np.arange(24, 217, 2.0)
        where = SimpleNamespace(get_value=lambda: float(beam(clock.get_value())))
        self.add(p.trace(x, look("seen", x), where, dots=False, color=theme.DATA),
                 p.trace(x, look("ground", x), where, dots=False, color=theme.MODEL))
        tags = [text("detected", theme.SMALL, theme.DATA).move_to(p.pt(120, 0.72)),
                text("down to ground", theme.SMALL, theme.MODEL).move_to(p.pt(120, -0.2))]
        self.flow(clock, 34 - clock.get_value(), *[FadeIn(s, run_time=0.5) for s in tags])

    def mirror(self):
        self.clear_stage()
        shown = ValueTracker(0)

        def draw(ctx):
            for gray, x in ((SEEN, -3.4), (GROUND, 3.4)):
                v = View(0, 0, 0.0132, x, -0.95, WIDE / 2)
                rows = gray.shape[0]
                left = round(rows * (1 - shown.get_value()))
                polygon(ctx, [v.at(*p, 0) for p in ((0, 0), (WIDE, 0), (WIDE, DEEP), (0, DEEP))], "#0B0E13")
                if left < rows:
                    c = np.array(v.at(0, left, 0))
                    picture(ctx, gray[left:], c, np.array(v.at(WIDE, left, 0)) - c, np.array(v.at(0, DEEP, 0)) - c)
        names = [text(s, theme.BODY, c).move_to([x, 2.0, 0]) for s, c, x in
                 (("from the electron detector", theme.DATA, -3.4), ("from the ground wire", theme.MODEL, 3.4))]
        names[1].align_to(names[0], UP)
        self.play(FadeIn(Canvas(draw, 14.2, 2.8, (0, 0.24))), *map(FadeIn, names), run_time=0.5)
        self.say("Edges glow because electrons there have a second way out.")
        self.play(shown.animate.set_value(1), run_time=4, rate_func=linear)
        self.say("The ground wire records the same edges, dark instead of bright.")
        self.say("Simulated: 3 keV beam, clean copper. Yields on flat material set from a published "
                 "curve; no charging, no field pulling electrons out.")
