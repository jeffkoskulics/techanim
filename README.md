# techanim

Animate technical analysis: plots that share one clock, equations, captions, and a render loop that
stays cheap while you iterate. Built on [Manim Community](https://www.manim.community/). No LaTeX
needed; equations use Typst.

```python
from techanim import Panel, Story, math, theme
from manim import FadeIn, ValueTracker, linear
import numpy as np

t = np.linspace(0, 10, 200)

class Decay(Story):
    title = "RC discharge"
    beats = ["curve"]

    def curve(self):
        p = Panel((0, 10), (0, 1), 10, 4, xticks=range(0, 11, 2), yticks=[0, 1],
                  xlabel="time (s)", ylabel="V / V0")
        clock = ValueTracker(0)
        self.play(FadeIn(p))
        self.add(p.trace(t, np.exp(-t / 2), clock, dots=False))
        self.say("The capacitor loses a fixed fraction of its charge each second.")
        self.play(clock.animate.set_value(10), run_time=4, rate_func=linear)
```

## Use

```
python -m techanim stills  examples/cusum.py
python -m techanim preview examples/cusum.py --beats race
python -m techanim final   examples/cusum.py
```

| Stage | What you get | `cusum.py` (74 s of video), 2 vCPU |
| --- | --- | --- |
| stills | contact sheet, one frame per caption, layout warnings, captions as `.srt` | 3 s |
| preview | 480p, 15 fps | 21 s, or 9 s after a one-line edit |
| final | 1080p, 30 fps | 44 s |

Output goes to `build/<scene>/`. How to write scenes: [AUTHORING.md](AUTHORING.md).

## Install

```
sudo apt install libpango1.0-dev libcairo2-dev pkg-config ffmpeg fonts-inter
pip install -e ".[test]"
```

On macOS: `brew install cairo pango pkg-config ffmpeg font-inter`.

## Rendering on GitHub

Every push runs the tests and stills. Put `[final]` in the commit message to render 1080p videos to
the `renders` release, or `[bench]` to benchmark the runner into `bench/`.
The example's final takes 30 s there (4 vCPU), and a whole `[final]` run about 90 s.

## Examples

`examples/edge_bloom.py`: why edges look bright in an electron microscope, and why the ground current
reverses there. Its numbers come from a small Monte Carlo (`edge_bloom_math.py`), checked against
measured backscatter. Clouds and the tilted block are drawn with `Canvas`.

`examples/cusum.py`: how a CUSUM chart catches a 1σ shift that a 3σ chart misses. The data is
simulated, with a seed picked to show the average case (`pick_seed`).

MIT licence.
