"""The numbers on screen, checked against published values and a simulation."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
import cusum_math as m


@pytest.mark.parametrize("delta,h,arl", [(0, 4, 168), (0, 5, 465), (1, 4, 8.38), (1, 5, 10.4)])
def test_textbook_cusum_arl(delta, h, arl):
    assert m.cusum_arl(delta, h) == pytest.approx(arl, rel=0.005)


def test_shewhart_arl():
    assert m.shewhart_arl(0) == pytest.approx(370.4, abs=0.1)
    assert m.shewhart_arl(1) == pytest.approx(43.9, abs=0.1)


def test_simulation_agrees():
    h, runs = m.matched_h(), 20_000
    rng = np.random.default_rng(0)
    up, down = np.zeros(runs), np.zeros(runs)
    length, alive = np.zeros(runs), np.ones(runs, bool)
    while alive.any():
        z = rng.normal(1.0, 1.0, runs)
        up, down = np.maximum(0, up + z - m.K), np.maximum(0, down - z - m.K)
        length += alive
        alive &= (up <= h) & (down <= h)
    assert length.mean() == pytest.approx(m.cusum_arl(1, h), rel=0.02)


def test_example_data_is_the_average_case():
    h = m.matched_h()
    assert m.pick_seed(h) == m.SEED
    assert m.alarm(m.cusum(m.data()), h) == m.SHIFT_AT + round(m.cusum_arl(1, h))
    assert abs(m.data()).max() < 3
