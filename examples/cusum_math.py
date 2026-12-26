"""Numbers behind examples/cusum.py. No drawing here, so it can be tested alone.

z is a measurement in standard deviations from target. delta is the true mean shift.
A run length is the number of samples until a chart signals; ARL is its average.
"""

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

K = 0.5            # CUSUM allowance: half the shift it is tuned for
SHIFT_AT = 30      # last in-control sample
N = 60
SEED = 0           # see pick_seed


def p_signal(delta):
    """Chance that one point falls outside +/-3 sigma limits."""
    return norm.sf(3 - delta) + norm.cdf(-3 - delta)


def shewhart_arl(delta):
    return 1 / p_signal(delta)


def cusum(z, k=K):
    s = np.zeros(len(z) + 1)
    for t, value in enumerate(z, 1):
        s[t] = max(0.0, s[t - 1] + value - k)
    return s[1:]


def _one_sided_arl(delta, h, k=K, n=80):
    """Page's integral equation by Gauss-Legendre quadrature, with an atom at S = 0."""
    x, w = np.polynomial.legendre.leggauss(n)
    x, w = h * (x + 1) / 2, w * h / 2
    s = np.r_[0, x]
    a = np.eye(n + 1)
    a[:, 0] -= norm.cdf(k - s - delta)
    a[:, 1:] -= norm.pdf(x[None] - s[:, None] + k - delta) * w
    return np.linalg.solve(a, np.ones(n + 1))[0]


def cusum_arl(delta, h):
    """Two-sided CUSUM."""
    return 1 / (1 / _one_sided_arl(delta, h) + 1 / _one_sided_arl(-delta, h))


def matched_h():
    """Threshold that gives the CUSUM the same false-alarm rate as 3-sigma limits."""
    return brentq(lambda h: cusum_arl(0, h) - shewhart_arl(0), 4, 6)


def crossover(h):
    """Shift above which the plain 3-sigma chart is faster on average."""
    return brentq(lambda d: shewhart_arl(d) - cusum_arl(d, h), 1, 5)


def data(seed=SEED):
    z = np.random.default_rng(seed).normal(size=N)
    z[SHIFT_AT:] += 1.0
    return z


def alarm(s, h):
    """First sample above h, counted from 1, or None."""
    over = np.flatnonzero(s > h)
    return int(over[0]) + 1 if len(over) else None


def pick_seed(h):
    """First seed that shows the average case: the CUSUM signals 10 samples after
    the shift (its ARL), with no point outside 3 sigma (about half of all runs)."""
    for seed in range(10_000):
        z = data(seed)
        if abs(z).max() < 3 and cusum(-z).max() < h and alarm(cusum(z), h) == SHIFT_AT + 10:
            return seed
