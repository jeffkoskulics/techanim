"""Render loop: stills -> preview -> final, with a cost estimate before each render.

    python -m techanim stills  examples/cusum.py
    python -m techanim preview examples/cusum.py --beats race
    python -m techanim final   examples/cusum.py
"""

import argparse
import hashlib
import importlib.util
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

QUALITY = {  # name: width, height, fps, first-guess CPU seconds per frame
    "preview": (854, 480, 15, 0.03),
    "final": (1920, 1080, 30, 0.04),
}


def load(path):
    from .story import Story
    path = Path(path).resolve()
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module
    spec.loader.exec_module(module)
    found = [c for c in vars(module).values()
             if inspect.isclass(c) and issubclass(c, Story) and c.__module__ == path.stem]
    if len(found) != 1:
        sys.exit(f"{path.name}: expected one Story, found {len(found)}")
    return found[0]


def settings(w, h, fps, media):
    return dict(pixel_width=w, pixel_height=h, frame_rate=fps, media_dir=str(media),
                verbosity="ERROR", progress_bar="none", disable_caching=True,
                video_encoder_options={"preset": "veryfast", "crf": "20"})


def run_stills(path, out):
    from manim import tempconfig
    from PIL import Image, ImageDraw
    cls = load(path)
    with tempconfig(settings(1280, 720, 15, out / "media") | {"write_to_movie": False}):
        scene = cls()
        scene.stills = True
        scene.render()
    w, h, cols = 640, 360, 3
    rows = -(-len(scene.frames) // cols)
    sheet = Image.new("RGB", (w * cols, h * rows), "#000")
    for i, (name, frame) in enumerate(scene.frames.items()):
        img = Image.fromarray(frame).resize((w, h), Image.LANCZOS)
        pen = ImageDraw.Draw(img)
        pen.rectangle([0, 0, w - 1, h - 1], outline="#555")
        pen.text((w - 8, 8), name, fill="#8C95A3", anchor="ra", font_size=15)
        sheet.paste(img, (w * (i % cols), h * (i // cols)))
    sheet.save(out / "stills.png")
    (out / "report.json").write_text(json.dumps(scene.report, indent=1))
    (out / "captions.srt").write_text(srt(scene.report["captions"]))
    return scene.report


def render_beat(job):
    path, beat, quality, fps, media = job
    from manim import tempconfig
    w, h, _, _ = QUALITY[quality]
    cls = load(path)
    t0 = time.process_time()
    with tempconfig(settings(w, h, fps, media) | {"output_file": beat}):
        scene = cls()
        scene.only = [beat]
        scene.render()
        movie = scene.renderer.file_writer.movie_file_path
    return beat, str(movie), time.process_time() - t0


def srt(captions):
    def stamp(t):
        ms = round(t * 1000)
        return f"{ms // 3600000:02}:{ms // 60000 % 60:02}:{ms // 1000 % 60:02},{ms % 1000:03}"
    return "\n".join(f"{i}\n{stamp(a)} --> {stamp(b)}\n{s}\n"
                     for i, (a, b, s) in enumerate(captions, 1))


def fingerprints(path):
    """One hash per beat, covering everything its frames can depend on.

    That is the library, the modules and data files the scene uses, the scene file
    outside its beats, the beat itself, and earlier beats back to the last one that
    cleared the stage.
    A beat that uses self.something set elsewhere depends on all earlier beats.
    """
    from .story import Story
    cls = load(path)
    path = Path(path).resolve()
    source = {b: inspect.getsource(getattr(cls, b)) for b in cls.beats}
    shared = path.read_text()
    for body in source.values():
        shared = shared.replace(body, "")
    shared = re.sub(r"beats = \[.*?\]", "", shared, flags=re.S)
    shared += "".join(f.read_text() for f in sorted(Path(__file__).parent.glob("*.py"))
                      if f.name not in ("render.py", "__main__.py"))
    shared += _used_files(path)
    known = {"renderer", "mobjects", "camera", "heading", "caption", *dir(Story)}
    out = {}
    for i, beat in enumerate(cls.beats):
        first = i
        if set(re.findall(r"self\.(\w+)", source[beat])) - known:
            first = 0
        elif i:
            first = i - 1
            while first and "clear_stage()" not in source[cls.beats[first]]:
                first -= 1
        needs = "".join(source[b] for b in cls.beats[first:i + 1])
        out[beat] = hashlib.sha256(f"{i == 0}{shared}{needs}".encode()).hexdigest()[:16]
    return out


def _used_files(scene):
    """Contents of files beside the scene that it names, directly or through another.

    A module counts when its name appears, a data file when its file name does.
    """
    beside = {f for f in scene.parent.rglob("*") if f.is_file() and "__pycache__" not in f.parts}
    todo, used = [scene], {scene}
    while todo:
        source = todo.pop().read_text()
        for f in beside - used:
            name = f.stem if f.suffix == ".py" else f.name
            if re.search(rf"\b{re.escape(name)}\b", source):
                used.add(f)
                if f.suffix == ".py":
                    todo.append(f)
    return "".join(f"{f.relative_to(scene.parent)} {hashlib.sha256(f.read_bytes()).hexdigest()}\n"
                   for f in sorted(used - {scene}))


def main():
    p = argparse.ArgumentParser(prog="techanim", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["stills", *QUALITY])
    p.add_argument("scene")
    p.add_argument("--beats", help="comma-separated names (default: all)")
    p.add_argument("--fps", type=int)
    p.add_argument("--jobs", type=int, default=os.cpu_count())
    p.add_argument("--budget", type=float, default=900,
                   help="refuse to start above this many CPU seconds (default 900)")
    a = p.parse_args()

    out = Path("build") / Path(a.scene).stem
    out.mkdir(parents=True, exist_ok=True)
    prints = fingerprints(a.scene)
    seen = out / "stills.txt"
    stale = not seen.exists() or seen.read_text() != str(prints)
    if a.stage == "stills" or stale:       # every render passes the cheap check first
        t0 = time.time()
        report = run_stills(a.scene, out)
        seen.write_text(str(prints))
        print(f"stills   {time.time() - t0:.1f} s -> {out / 'stills.png'}")
    else:
        report = json.loads((out / "report.json").read_text())
    for w in report["warnings"]:
        print("LAYOUT  ", w)
    if a.stage == "stills":
        for b in report["beats"]:
            print(f"  {b['name']:<12}{b['seconds']:6.1f} s")
        print(f"  {'total':<12}{sum(b['seconds'] for b in report['beats']):6.1f} s")
        return

    w, h, fps, guess = QUALITY[a.stage]
    fps = a.fps or fps
    length = {b["name"]: b["seconds"] for b in report["beats"]}
    beats = a.beats.split(",") if a.beats else list(length)
    if unknown := set(beats) - set(length):
        sys.exit(f"No such beat: {', '.join(unknown)}. Beats: {', '.join(length)}")

    clips = {b: out / a.stage / f"{b}_{fps}fps_{prints[b]}.mp4" for b in beats}
    todo = sorted((b for b in beats if not clips[b].exists()), key=lambda b: -length[b])
    ledger = out / "cost.json"
    rates = json.loads(ledger.read_text()) if ledger.exists() else {}
    frames = sum(length[b] for b in todo) * fps
    estimate = frames * rates.get(a.stage, guess)
    print(f"estimate {estimate:.0f} CPU s for {len(todo)} of {len(beats)} beats, "
          f"{frames:.0f} frames (budget {a.budget:.0f})")
    if estimate > a.budget:
        sys.exit("Over budget. Render fewer --beats, lower --fps, or raise --budget.")

    t0, cpu = time.time(), 0.0
    if todo:
        jobs = [(a.scene, b, a.stage, fps, str(out / a.stage / "tmp" / b)) for b in todo]
        with ProcessPoolExecutor(min(a.jobs, len(jobs)), get_context("spawn")) as pool:
            for beat, movie, seconds in pool.map(render_beat, jobs):
                for old in clips[beat].parent.glob(f"{beat}_{fps}fps_*.mp4"):
                    old.unlink()
                shutil.move(movie, clips[beat])
                cpu += seconds
        shutil.rmtree(out / a.stage / "tmp")
        rates[a.stage] = round(cpu / frames, 4)
        ledger.write_text(json.dumps(rates))

    name = a.stage if len(beats) == len(length) else f"{a.stage}_{'_'.join(beats)}"
    parts, movie = out / f"{name}.txt", out / f"{name}.mp4"
    parts.write_text("".join(f"file '{clips[b].resolve()}'\n" for b in beats))
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i",
                    str(parts), "-c", "copy", "-movflags", "+faststart", str(movie)], check=True)
    parts.unlink()
    print(f"{a.stage:<9}{time.time() - t0:.0f} s wall, {cpu:.0f} CPU s, "
          f"{movie.stat().st_size / 1e6:.1f} MB -> {movie}")
