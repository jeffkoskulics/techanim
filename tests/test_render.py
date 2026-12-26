import shutil
from pathlib import Path

from techanim import render

SCENE = Path(__file__).parents[1] / "examples" / "cusum.py"


def edited(tmp_path, old, new):
    for f in SCENE.parent.glob("*.py"):
        shutil.copy(f, tmp_path)
    copy = tmp_path / SCENE.name
    before = render.fingerprints(copy)
    source = copy.read_text()
    assert old in source
    copy.write_text(source.replace(old, new))
    after = render.fingerprints(copy)
    return [b for b in before if before[b] != after[b]]


def test_edit_rerenders_only_what_it_can_change(tmp_path):
    # the next beat too, because it opens by fading this one out
    assert edited(tmp_path, "Watch the total", "Look at the total") == ["race", "limits"]


def test_shared_code_rerenders_everything(tmp_path):
    assert len(edited(tmp_path, "S = m.cusum(Z)", "S = m.cusum(Z) + 0")) == 5


def test_data_file_behind_a_module_rerenders_everything(tmp_path):
    for f in SCENE.parent.glob("*.py"):
        shutil.copy(f, tmp_path)
    (tmp_path / "cells").mkdir()
    layout, other = tmp_path / "cells" / "layout.gds", tmp_path / "cells" / "unused.gds"
    layout.write_bytes(b"\x00\xff one")
    other.write_bytes(b"\x00\xff one")
    with open(tmp_path / "cusum_math.py", "a") as f:
        f.write('\nLAYOUT = "cells/layout.gds"\n')
    scene = tmp_path / SCENE.name
    before = render.fingerprints(scene)
    other.write_bytes(b"two")
    assert render.fingerprints(scene) == before
    layout.write_bytes(b"\x00\xff two")
    after = render.fingerprints(scene)
    assert all(before[b] != after[b] for b in before)


def test_stills_are_complete_and_clean(tmp_path):
    report = render.run_stills(SCENE, tmp_path)
    assert (tmp_path / "stills.png").exists()
    assert report["warnings"] == []
    assert len(report["captions"]) == 15


def test_srt():
    assert render.srt([[0, 1.5, "Hi"]]) == "1\n00:00:00,000 --> 00:00:01,500\nHi\n"
