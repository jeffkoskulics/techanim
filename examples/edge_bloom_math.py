"""Numbers behind examples/edge_bloom.py: Monte Carlo of a beam crossing a copper line.

No drawing here. Lengths in nm, energies in keV, currents as electrons per beam electron.

Each primary scatters elastically (screened Rutherford cross-section) and loses energy
along its path (Bethe with the Joy-Luo correction). Every bit of energy lost can free
secondaries, which escape a surface at distance d with probability exp(-d / escape) / 2.

    python examples/edge_bloom_math.py     recomputes edge_bloom_data.npz (about a minute)
"""

from pathlib import Path

import numpy as np

BEAM = 3.0                          # keV
SPOT = 1.5                          # beam radius (1 sigma)
PITCH, LEFT, RIGHT, HEIGHT = 240.0, 60.0, 180.0, 100.0   # copper lines on oxide
PLUG = (110.0, 130.0)               # copper plug from each line down to grounded silicon
OXIDE_BOTTOM = -150.0
CUTOFF = 0.1                        # keV; below this an electron stays where it is
VACUUM, CU, OXIDE, SI = 0, 1, 2, 3
DATA = Path(__file__).with_name("edge_bloom_data.npz")

# atomic number, atomic weight, density (g/cm3), secondary escape depth (nm)
MATERIAL = {VACUUM: (1, 1, 1e-9, 1), CU: (29, 63.55, 8.96, 1.0),
            OXIDE: (10, 20.03, 2.20, 10.0), SI: (14, 28.09, 2.33, 2.0)}
Z, A, RHO, ESCAPE = np.array([MATERIAL[m] for m in range(4)], float).T
J = (9.76 * Z + 58.5 / Z**0.19) * 1e-3


def flat_yield(energy, peak, at):
    """Lin and Joy's universal curve for secondary yield, from its peak and peak energy."""
    e = energy / at
    return 1.28 * peak * e**-0.67 * (1 - np.exp(-1.614 * e**1.67))


# Yields on flat material are set, not predicted: clean copper peaks near 1.3 at 0.6 keV.
# Air-exposed copper gives more.
FLAT = {CU: flat_yield(BEAM, 1.3, 0.6), OXIDE: flat_yield(BEAM, 2.5, 0.42)}


def grating(x, z):
    """Material at a point of the line structure."""
    u = np.mod(x, PITCH)
    line = (u >= LEFT) & (u < RIGHT)
    m = np.full(x.shape, VACUUM)
    m[(z < HEIGHT) & line] = CU
    m[z < 0] = OXIDE
    m[(z < 0) & (u >= PLUG[0]) & (u < PLUG[1])] = CU
    m[z < OXIDE_BOTTOM] = SI
    return m


def stopping(m, e):
    """Energy loss, keV per nm."""
    return 78500 * Z[m] / (A[m] * e) * np.log(1.166 * (e + 0.85 * J[m]) / J[m]) * RHO[m] * 1e-7


def free_path(m, e):
    """Elastic mean free path (nm) and screening parameter."""
    a = 3.4e-3 * Z[m]**0.67 / e
    sigma = 5.21e-21 * (Z[m] / e)**2 * 4 * np.pi / (a * (1 + a)) * ((e + 511) / (e + 1024))**2
    return A[m] / (6.022e23 * RHO[m] * sigma) * 1e7, a


def turn(d, a, rng):
    """Scatter unit vectors d (n, 3) by the screened Rutherford law."""
    r = rng.random(len(d))
    c = 1 - 2 * a * r / (1 + a - r)
    s, phi = np.sqrt(np.maximum(0, 1 - c * c)), 2 * np.pi * rng.random(len(d))
    other = np.where(np.abs(d[:, 2:]) > 0.9, [[1.0, 0, 0]], [[0, 0, 1.0]])   # never parallel to d
    u = np.cross(d, other)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    v = np.cross(d, u)
    out = c[:, None] * d + s[:, None] * (np.cos(phi)[:, None] * u + np.sin(phi)[:, None] * v)
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def follow(x0, energy, material, top, rng, visit=None, record=0):
    """Follow electrons that enter straight down at x0.

    Returns (escaped, x, z) at the end of each, and the paths of the first `record`.
    visit(index, x, z, material, loss) is called for every step.
    """
    n = len(x0)
    pos = np.stack([x0, top(x0) - 1e-6], 1)
    d = np.tile([0.0, 0.0, -1.0], (n, 1))
    e, out = np.full(n, energy), np.zeros(n, bool)
    live = np.arange(n)
    paths = [pos[:record].copy()]
    ceiling = top(np.linspace(0, PITCH, 241)).max()
    while len(live):
        p, v, en = pos[live], d[live], e[live]
        m = material(p[:, 0], p[:, 1])
        path, a = free_path(m, en)
        step = np.minimum(-path * np.log(rng.random(len(live))), 5 * path)
        new = p + step[:, None] * v[:, [0, 2]]
        inside = material(new[:, 0], new[:, 1]) != VACUUM
        loss = np.minimum(stopping(m, en) * step, en)
        if visit:
            mid = (p + new) / 2
            ok = material(mid[:, 0], mid[:, 1]) != VACUUM
            visit(live[ok], mid[ok, 0], mid[ok, 1], m[ok], loss[ok])
        en = en - loss
        # leaving: fly straight until it meets the structure again or clears the top
        fly = np.flatnonzero(~inside)
        while len(fly):
            new[fly] += 2.0 * v[fly][:, [0, 2]]
            hit = material(new[fly, 0], new[fly, 1]) != VACUUM
            gone = new[fly, 1] > ceiling + 1
            out[live[fly[gone]]] = True
            fly = fly[~hit & ~gone]
        pos[live], e[live] = new, en
        d[live] = turn(v, a, rng)
        if record:
            paths.append(pos[:record].copy())
        live = live[(en > CUTOFF) & ~out[live]]
    return out, pos[:, 0], pos[:, 1], np.array(paths)


def backscatter(material, energy, n=8000, seed=0):
    """Backscattered fraction from a thick flat sample, for checking against experiment."""
    rng = np.random.default_rng(seed)
    out, *_ = follow(np.zeros(n), energy,
                     lambda x, z: np.where(z < 0, material, VACUUM), lambda x: 0 * x, rng)
    return out.mean()


def surfaces(x, z):
    """Distance to the top, left and right faces a secondary could leave by (inf if none)."""
    u = np.mod(x, PITCH)
    line = (u >= LEFT) & (u < RIGHT)
    far = np.full(x.shape, np.inf)
    top = np.where(line, np.where(z > 0, HEIGHT - z, far), -z)
    side = line & (z > 0)
    return top, np.where(side, u - LEFT, far), np.where(side, RIGHT - u, far)


def seen(x, z, side):
    """Share of cosine-law secondaries that clear the neighbouring walls (no extraction field)."""
    u, gap = np.mod(x, PITCH), PITCH - (RIGHT - LEFT)
    depth = HEIGHT - z
    if side:
        return (1 - depth / np.hypot(depth, gap)) / 2
    line = (u >= LEFT) & (u < RIGHT)
    to_left = np.where(u < LEFT, u + PITCH - RIGHT, u - RIGHT)
    floor = (to_left / np.hypot(to_left, HEIGHT) + (gap - to_left) / np.hypot(gap - to_left, HEIGHT)) / 2
    return np.where(line, 1.0, floor)


def flat_energy_near_surface(material, n=20000, seed=1):
    """Energy lost per primary in flat material, weighted by the chance to escape."""
    rng, total = np.random.default_rng(seed), [0.0]

    def visit(i, x, z, m, loss):
        total[0] += (loss * np.exp(z / ESCAPE[m]) / 2).sum()
    follow(np.zeros(n), BEAM, lambda x, z: np.where(z < 0, material, VACUUM),
           lambda x: 0 * x, rng, visit)
    return total[0] / n


def scan(xs, n=4000, seed=2):
    """Send n electrons down at each x across the line that starts at LEFT.

    Per beam electron: `seen` secondaries reaching the detector, `emitted` secondaries
    leaving the line, `back` backscattered, `kept` primaries stopping in the line's copper,
    `lost` primaries stopping elsewhere. `ground` is the net flow of electrons from the line
    into the ground wire; negative means the wire supplies electrons.
    """
    cost = {CU: flat_energy_near_surface(CU) / FLAT[CU],
            OXIDE: flat_energy_near_surface(OXIDE) / FLAT[OXIDE]}
    cost = np.array([np.inf, cost[CU], cost[OXIDE], np.inf])
    rng = np.random.default_rng(seed)
    start = np.repeat(xs, n) + rng.normal(0, SPOT, n * len(xs))
    which = np.repeat(np.arange(len(xs)), n)
    got = {k: np.zeros(len(xs)) for k in ("seen", "emitted", "side")}

    def visit(i, x, z, m, loss):
        made = loss / cost[m]
        for k, dist in enumerate(surfaces(x, z)):
            leave = made * np.exp(-dist / ESCAPE[m]) / 2
            got["seen"] += np.bincount(which[i], leave * seen(x, z, k > 0), len(xs))
            home = (x >= LEFT) & (x < RIGHT) & (z > 0)
            got["emitted"] += np.bincount(which[i], leave * home, len(xs))
            if k:
                got["side"] += np.bincount(which[i], leave * home, len(xs))

    top = lambda x: np.where((np.mod(x, PITCH) >= LEFT) & (np.mod(x, PITCH) < RIGHT), HEIGHT, 0.0)
    out, x, z, _ = follow(start, BEAM, grating, top, rng, visit)
    mean = lambda a: a.reshape(len(xs), n).mean(1)
    home = (x >= LEFT) & (x < RIGHT) & (grating(x, z) == CU)
    r = {k: v / n for k, v in got.items()}
    r |= {"back": mean(out), "kept": mean(~out & home), "lost": mean(~out & ~home)}
    if np.allclose(xs + xs[::-1], LEFT + RIGHT):        # the line is symmetric, so average halves
        r = {k: (v + v[::-1]) / 2 for k, v in r.items()}
    r["ground"] = r["kept"] - r["emitted"]
    return r


def tracks(x, n=40, seed=5):
    """Paths of n primaries entering at x, as (step, electron, xz)."""
    top = lambda u: np.where((np.mod(u, PITCH) >= LEFT) & (np.mod(u, PITCH) < RIGHT), HEIGHT, 0.0)
    rng = np.random.default_rng(seed)
    out, _, _, paths = follow(x + rng.normal(0, SPOT, n), BEAM, grating, top, rng, record=n)
    return paths.astype("float32"), out


def main():
    xs = np.arange(0, PITCH + 1, 2.0)
    r = scan(xs)
    middle, edge = (LEFT + RIGHT) / 2, LEFT + 2.0
    a, a_out = tracks(middle)
    b, b_out = tracks(edge)
    np.savez_compressed(DATA, x=xs, **{k: v.astype("float32") for k, v in r.items()},
                        flat_tracks=a, flat_out=a_out, edge_tracks=b, edge_out=b_out)


def load():
    return dict(np.load(DATA))


if __name__ == "__main__":
    main()
