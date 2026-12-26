# Making an animation

Read this before writing or changing a scene. It applies to people and to AI agents.

## The loop

1. **Outline.** One question, 3 to 6 beats, one claim per beat. Agree on this first.
2. **Numbers.** Put the analysis in `examples/<name>_math.py`, with no drawing. Test it against a
   published value or a simulation. Scenes read numbers from it; never type a result into a caption
   without checking it there.
3. **Stills.** `python -m techanim stills examples/<name>.py`. One frame per caption, seconds to
   run. Fix the layout here, and clear every `LAYOUT` warning.
4. **Preview.** `python -m techanim preview examples/<name>.py --beats <changed>`. Check motion
   and pacing only.
5. **Final.** Once, after the preview is approved. Push a commit with `[final]` in its message to
   render it on GitHub instead.

For a change request, edit the beat named in the still's corner and go back to step 3.

## Rules for scenes

- Subclass `Story`. List the beats; write one method for each.
- Start a beat with `self.clear_stage()` when it needs an empty stage. Don't clear at the end.
- Pass things between beats by redrawing them. Setting `self.something` works, but then an edit to
  any earlier beat re-renders this one.
- `self.say(...)` before the motion it explains. It holds the scene long enough to be read, at most
  two lines. Don't add `wait()` calls for reading time.
- One `ValueTracker` drives everything that shares a time axis, through `panel.trace(...)`.
- Colour by role: `DATA` measured, `MODEL` computed, `ALERT` the thing to notice. One alert at a time.
- Label curves directly. Units and axis names on every plot.
- Say when data is simulated or chosen, and end with the assumptions.
- Particle clouds, glows and textures go in a `Canvas`, drawn from the clock alone so that any frame
  can be rendered by itself. It costs about 3 times as much per frame as lines and text.
- Many points are one object: use `panel.dots`, not a loop of `Dot`.

## Cost

- The tool prints an estimate and refuses above `--budget` CPU seconds (default 900).
- Beats are cached by what they depend on, so only changed ones render. Keep data files
  in `examples/` and write each file name out in full, or a change to one goes unnoticed.
- `python tools/bench.py examples/cusum.py` measures a machine.
