"""Measure this machine: python tools/bench.py examples/cusum.py

Reports 1080p render time against worker count, then where the time goes, which
bounds what faster drawing (a GPU) could save.
"""

import os
import platform
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))
from techanim import render


def timed(spent, key, owner, name):
    inner = getattr(owner, name)

    def wrapper(*a, **k):
        t = time.perf_counter()
        try:
            return inner(*a, **k)
        finally:
            spent[key] += time.perf_counter() - t
    setattr(owner, name, wrapper)


def split(path, beat, media):
    from manim import config
    from manim.camera.camera import Camera
    from manim.scene.scene_file_writer import SceneFileWriter
    config.verbosity = "ERROR"
    spent = {"draw": 0.0, "video": 0.0}
    timed(spent, "draw", Camera, "capture_mobjects")
    timed(spent, "video", SceneFileWriter, "write_frame")
    timed(spent, "video", SceneFileWriter, "end_animation")
    t = time.perf_counter()
    render.render_beat((path, beat, "final", 30, media))
    return time.perf_counter() - t, spent


def main(path):
    media = "build/bench"
    beats = render.load(path).beats
    model = platform.processor()
    if Path("/proc/cpuinfo").exists():
        lines = [x for x in Path("/proc/cpuinfo").read_text().splitlines() if "model name" in x]
        model = lines[0].split(": ")[1] if lines else platform.machine()
    print(f"cpu      {model}, {os.cpu_count()} vCPU")
    jobs = 1
    while jobs <= min(os.cpu_count(), len(beats)):
        shutil.rmtree(media, ignore_errors=True)
        work = [(path, b, "final", 30, f"{media}/{b}") for b in beats]
        t = time.time()
        with ProcessPoolExecutor(jobs, get_context("spawn")) as pool:
            cpu = sum(c for _, _, c in pool.map(render.render_beat, work))
        print(f"workers  {jobs}: {time.time() - t:6.1f} s wall, {cpu:6.1f} CPU s")
        jobs = jobs * 2 if jobs * 2 <= os.cpu_count() or jobs == os.cpu_count() else os.cpu_count()
    total = {"all": 0.0, "draw": 0.0, "video": 0.0}
    for b in beats:
        with ProcessPoolExecutor(1, get_context("spawn")) as pool:
            wall, spent = pool.submit(split, path, b, f"{media}/s{b}").result()
        total["all"] += wall
        for k, v in spent.items():
            total[k] += v
    rest = total["all"] - total["draw"] - total["video"]
    print(f"split    draw {total['draw']:.1f} s, video {total['video']:.1f} s, "
          f"python {rest:.1f} s of {total['all']:.1f} s")
    print(f"bound    free drawing would make this at most "
          f"{total['all'] / (total['all'] - total['draw']):.2f}x faster")
    shutil.rmtree(media, ignore_errors=True)


if __name__ == "__main__":
    main(sys.argv[1])
