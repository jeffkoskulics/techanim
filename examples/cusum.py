"""How a CUSUM chart catches a small shift that a 3-sigma chart misses."""

import cusum_math as m
import numpy as np
from manim import (DOWN, LEFT, RIGHT, UP, Create, FadeIn, Flash, ReplacementTransform,
                   ValueTracker, VGroup, Write, linear)
from scipy.stats import norm

from techanim import Panel, Story, math, text, theme

Z = m.data()
T = np.arange(1, m.N + 1)
S = m.cusum(Z)
H = m.matched_h()
ALARM = m.alarm(S, H)


class Cusum(Story):
    title = "Catching a small shift"
    beats = ["miss", "why", "rule", "race", "limits"]

    def miss(self):
        p = Panel((0, m.N), (-4, 4), 11.6, 4.4, xticks=range(0, 61, 10),
                               yticks={-3: "−3σ", 0: "0", 3: "+3σ"},
                               xlabel="sample", ylabel="measurement", center=(0.3, 0.15))
        bands = VGroup(p.hline(3), p.hline(-3))
        clock = ValueTracker(0)
        points = p.trace(T, Z, clock)
        self.play(FadeIn(p), Create(bands), run_time=0.8)
        self.add(points)
        self.say("A 3σ control chart watches a steady process.")
        self.play(clock.animate.set_value(m.SHIFT_AT), run_time=2.5, rate_func=linear)
        self.say("After sample 30 the true mean moves up by one standard deviation.")
        mean = p.line([0, 30.5, 30.5, m.N], [0, 0, 1, 1], theme.ALERT, 4)
        tag = text("true mean", theme.SMALL, theme.ALERT)
        tag.move_to(p.pt(55.5, -0.9))
        self.play(Create(mean), FadeIn(tag), run_time=1)
        self.play(clock.animate.set_value(m.N), run_time=2.5, rate_func=linear)
        self.say("Thirty shifted samples, and not one crosses a limit. The chart stays silent.")
        self.play(*[Flash(l.get_center(), color=theme.INK, line_length=0.12)
                    for l in bands], run_time=0.8)

    def why(self):
        self.clear_stage()
        p = Panel((-4, 5), (0, 0.45), 7.2, 4.0, xticks={-3: "−3σ", 0: "0", 1: "+1σ", 3: "+3σ"},
                  xlabel="one measurement", center=(-2.9, 0.15))
        x = np.linspace(-4, 5, 300)
        before, after = (p.line(x, norm.pdf(x - d), c) for d, c in
                         ((0, theme.MUTED), (1, theme.DATA)))
        names = [text(s, theme.SMALL, c).move_to(p.pt(x, 0.36)) for s, x, c in
                 (("before", -1.25, theme.MUTED), ("after", 2.1, theme.DATA))]
        self.play(FadeIn(p), Create(p.vline(3)), Create(before), FadeIn(names[0]), run_time=0.8)
        self.say("The chart judges each point on its own, against the +3σ limit.")
        self.play(ReplacementTransform(before.copy(), after), FadeIn(names[1]), run_time=1.2)
        tail = np.linspace(3, 5, 80)
        area = p.area(tail, norm.pdf(tail - 1), color=theme.ALERT, opacity=0.9)
        prob = math(f"p = P(z > 3) = {m.p_signal(1):.3f}", 38, theme.ALERT)
        arl = math(f'"average wait" = 1/p = {m.shewhart_arl(1):.0f} "samples"', 34)
        VGroup(prob, arl).arrange(DOWN, buff=0.6, aligned_edge=LEFT).move_to([4.0, 0.5, 0])
        self.say("After the shift, only about 2% of points land beyond it.")
        self.play(FadeIn(area), Write(prob), run_time=1)
        self.say("So the average wait for a signal is 44 samples.")
        self.play(Write(arl), run_time=1)

    def rule(self):
        self.clear_stage()
        self.say("A CUSUM chart keeps a running total instead, so evidence adds up.")
        eq = math("S_t = max(0, {{ S_(t-1) : old }} + {{ z_t : new }} - {{ k : k }})", 60)
        eq.move_to([0, 1.6, 0])
        eq.select("old").set_color(theme.MODEL)
        eq.select("new").set_color(theme.DATA)
        self.play(Write(eq), run_time=1.5)
        rows = VGroup(
            VGroup(text("steady process"), math('"drift" = 0 - k = -0.5'),
                   text("total falls back to zero", color=theme.MUTED)),
            VGroup(text("mean shifted by 1σ"), math('"drift" = 1 - k = +0.5', color=theme.ALERT),
                   text("total climbs", color=theme.ALERT)))
        for row, y in zip(rows, (-0.3, -1.4)):
            for cell, x in zip(row, (-5.9, -1.9, 2.5)):
                cell.move_to([x, y, 0], aligned_edge=LEFT)
        self.say("Each step adds the new reading and subtracts an allowance, k = 0.5.")
        self.play(FadeIn(rows[0], shift=0.2 * UP), run_time=0.6)
        self.say("A steady process drifts down to zero. A shifted one climbs.")
        self.play(FadeIn(rows[1], shift=0.2 * UP), run_time=0.6)

    def race(self):
        self.clear_stage()
        clock = ValueTracker(0)
        top = Panel((0, m.N), (-4, 4), 11.2, 1.75, yticks={-3: "−3σ", 3: "+3σ"},
                    ylabel="measurement", center=(0.2, 1.65))
        low = Panel((0, m.N), (0, 25), 11.2, 2.0, xticks=range(0, 61, 10), yticks=[0, 10, 20],
                    ylabel="running total S", xlabel="sample", center=(0.2, -1.0))
        limit = low.hline(H, theme.INK)
        tag = text(f"h = {H:.2f}", theme.SMALL).next_to(low.pt(m.N, H), RIGHT, buff=0.1)
        shift = VGroup(top.vline(30.5), low.vline(30.5))
        self.play(FadeIn(top), FadeIn(low), Create(VGroup(top.hline(3), top.hline(-3))),
                  Create(limit), FadeIn(tag), run_time=0.8)
        self.add(top.trace(T, Z, clock), low.trace(T, S, clock, theme.MODEL))
        self.say("Same data, both charts. The limits are set for equal false alarms, 1 in 370.")
        self.play(clock.animate.set_value(30.5), run_time=3, rate_func=linear)
        self.play(Create(shift), run_time=0.4)
        self.say("The shift begins. Watch the total.")
        self.play(clock.animate.set_value(ALARM), run_time=2.5, rate_func=linear)
        hit = low.dots([ALARM], [S[ALARM - 1]], theme.ALERT, 0.11)
        note = text(f"signal at sample {ALARM}", theme.SMALL, theme.ALERT)
        note.move_to(low.pt(ALARM + 1.5, 2.2), aligned_edge=LEFT)
        self.play(FadeIn(hit), Flash(hit, color=theme.ALERT), FadeIn(note), run_time=0.7)
        self.say(f"The CUSUM signals {ALARM - m.SHIFT_AT} samples after the shift.")
        self.play(clock.animate.set_value(m.N), run_time=2.5, rate_func=linear)

    def limits(self):
        self.clear_stage()
        d = np.linspace(0, 4, 81)
        p = Panel((0, 4), (1, 1000), 11.0, 4.3, xticks=range(5),
                  yticks={1: "1", 10: "10", 100: "100", 1000: "1000"}, ylog=True,
                  xlabel="size of shift (σ)", ylabel="average samples to signal", center=(0.3, 0.15))
        plain = p.line(d, m.shewhart_arl(d), theme.DATA, 4)
        cus = p.line(d, [m.cusum_arl(v, H) for v in d], theme.MODEL, 4)
        names = VGroup(text("3σ chart", theme.BODY, theme.DATA).move_to(p.pt(1.55, 70)),
                       text("CUSUM", theme.BODY, theme.MODEL).move_to(p.pt(0.5, 12)))
        self.play(FadeIn(p), run_time=0.6)
        self.say("On average the CUSUM wins for small shifts: 10 samples against 44 at 1σ.")
        self.play(Create(plain), Create(cus), FadeIn(names), run_time=1.8)
        ends = p.dots([1, 1], [m.shewhart_arl(1), m.cusum_arl(1, H)], theme.INK, 0.08)
        gap = p.line([1, 1], [m.cusum_arl(1, H), m.shewhart_arl(1)], theme.INK, 2)
        self.play(FadeIn(ends), Create(gap), run_time=0.6)
        c = m.crossover(H)
        cross = p.dots([c], [m.shewhart_arl(c)], theme.ALERT, 0.1)
        note = text(f"crossover {c:.1f}σ", theme.BODY, theme.ALERT)
        note.next_to(cross, UP + RIGHT, buff=0.2)
        self.say("Past about 2.6σ the plain chart is faster. Many shops run both.")
        self.play(FadeIn(cross), Flash(cross, color=theme.ALERT), FadeIn(note), run_time=0.8)
        self.say("Assumes independent, normal readings with a known mean and σ.")
