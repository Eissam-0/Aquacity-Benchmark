"""Checks on the WCA2D flood solver in run/wca2d.py.

These use small random grids, so they run in seconds and need none of the generated data.
"""
import numpy as np
from wca2d import flood_step

DX, DT, RELAX = 100.0, 120.0, 0.22  # cell size (m), substep (s) and relaxation, as in stage A


def bumpy_ground(seed, n=40):
    """Random ground, random water on it and random roughness, all in the ranges of stage A."""
    rng = np.random.default_rng(seed)
    zb = rng.uniform(0.0, 5.0, (n, n))         # ground level (m)
    h = rng.uniform(0.0, 0.5, (n, n))          # water depth (m)
    nman = rng.uniform(0.016, 0.070, (n, n))   # Manning's n, the range of the land use zones
    return h, zb, nman


def route(h, zb, nman, steps):
    """Run the solver for a number of substeps, the way stage A does."""
    for _ in range(steps):
        h = h + flood_step(h, zb, nman, RELAX, DX, DT)
        np.maximum(h, 0.0, out=h)
    return h


def test_water_is_conserved():
    for seed in range(5):
        h, zb, nman = bumpy_ground(seed)
        before = h.sum()
        after = route(h, zb, nman, 300).sum()
        assert abs(after - before) <= 1e-9 * before


def test_depth_never_goes_negative():
    h, zb, nman = bumpy_ground(1)
    for _ in range(100):
        new = h + flood_step(h, zb, nman, RELAX, DX, DT)
        assert new.min() >= -1e-12   # a cell never gives away more water than it holds
        h = np.maximum(new, 0.0)


def test_dry_ground_stays_dry():
    _, zb, nman = bumpy_ground(2)
    dh = flood_step(np.zeros_like(zb), zb, nman, RELAX, DX, DT)
    assert not dh.any()


def test_lake_at_rest_stays_still():
    _, zb, nman = bumpy_ground(3)
    h = 6.0 - zb                      # flat water surface at 6 m, above all the ground
    dh = flood_step(h, zb, nman, RELAX, DX, DT)
    assert np.abs(dh).max() < 1e-12   # only rounding, no flow


def test_water_runs_downhill():
    n = 9
    zb = np.tile(np.arange(n, dtype=np.float64)[::-1], (n, 1))  # ground falls by 1 m per cell toward the east
    h = np.zeros((n, n))
    h[4, 4] = 0.5                     # one wet cell in the middle
    nman = np.full((n, n), 0.03)
    dh = flood_step(h, zb, nman, RELAX, DX, DT)
    assert dh[4, 4] < 0               # the wet cell loses water
    assert dh[4, 5] > 0               # its lower neighbour to the east gets it
    assert dh[4, 3] == 0              # the higher neighbour to the west gets nothing
    assert abs(dh.sum()) < 1e-15      # and nothing is lost on the way


def test_rougher_ground_moves_less_water():
    n = 9
    zb = np.tile(np.arange(n, dtype=np.float64)[::-1] * 0.01, (n, 1))  # gentle slope, 1 cm per cell
    h = np.zeros((n, n))
    h[4, 4] = 0.05                    # shallow, so neither case reaches the relaxation cap
    smooth = flood_step(h, zb, np.full((n, n), 0.016), RELAX, DX, DT)  # paved
    rough = flood_step(h, zb, np.full((n, n), 0.070), RELAX, DX, DT)   # vegetated
    assert -rough[4, 4] < -smooth[4, 4]
