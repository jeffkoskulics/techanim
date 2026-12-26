"""The Monte Carlo against measured backscatter, and the numbers the video quotes."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
import edge_bloom_math as m


def reuter(z):
    """Reuter's 1972 fit to measured backscatter at about 20 keV."""
    return -0.0254 + 0.016 * z - 1.86e-4 * z**2 + 8.3e-7 * z**3


@pytest.mark.parametrize("material", [m.CU, m.SI])
def test_backscatter_matches_measurement(material):
    assert m.backscatter(material, 20.0) == pytest.approx(reuter(m.Z[material]), rel=0.15)


def test_every_primary_is_accounted_for():
    d = m.load()
    assert np.allclose(d["back"] + d["kept"] + d["lost"], 1, atol=1e-5)
    assert np.allclose(d["ground"], d["kept"] - d["emitted"], atol=1e-5)


def test_stored_scan_is_current():
    """A small fresh run agrees with the data file, so the file is not stale."""
    d, xs = m.load(), np.array([62.0, 120.0])
    fresh = m.scan(xs, n=2500, seed=9)
    stored = [np.searchsorted(d["x"], x) for x in xs]
    for k in ("seen", "emitted", "back", "ground"):
        assert fresh[k] == pytest.approx(d[k][stored], abs=0.05)


def test_ground_current_reverses_at_the_edge():
    d = m.load()
    assert d["ground"][d["x"] == 120][0] > 0.05
    assert d["ground"][d["x"] == 62][0] < -0.4
