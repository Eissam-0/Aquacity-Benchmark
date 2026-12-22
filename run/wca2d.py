"""The WCA2D flood solver of stage A (Guidolin et al. 2016).

One call of flood_step moves water between neighbouring cells for one routing substep.
Stage A calls it 30 times per simulated hour, with substeps of 120 s. It sits in its own
file so the tests in tests/ can check it without building a whole city.
"""
import numpy as np
from numba import njit  # compiles the loop below, the slow part of stage A


@njit(cache=True, fastmath=True)  # compiled with numba: this loop is the slow part
def flood_step(h, zb, nman, relax, dx, dt):
    """Weighted cellular automata step (Guidolin et al. 2016).

    The volume leaving a cell is set by Manning's law evaluated toward the
    steepest downhill neighbour and then scaled by that neighbour's weight,
    so surface roughness controls the routing speed. The relaxation cap and
    the cap on the available depth keep the scheme stable and conserve mass.

    h is the water depth (m), zb the ground level (m), nman Manning's n,
    relax the relaxation factor, dx the cell size (m) and dt the substep (s).
    Returns the change of depth of every cell (m). Border cells receive water
    but never pass it on.
    """
    H, W = h.shape; dh = np.zeros_like(h)  # change of depth in each cell
    for i in range(1, H-1):                # skip the border cells
        for j in range(1, W-1):
            hc = h[i,j]              # water depth here (m)
            if hc <= 1e-6: continue  # dry cell, nothing to move
            eta = hc + zb[i,j]       # water surface level
            # drop in water level toward north and south
            dn = eta-(h[i-1,j]+zb[i-1,j]); ds = eta-(h[i+1,j]+zb[i+1,j])
            de = eta-(h[i,j+1]+zb[i,j+1]); dw = eta-(h[i,j-1]+zb[i,j-1])  # and toward east and west
            tot = 0.0; dmax = 0.0  # sum of the positive drops, and the largest one
            if dn > 0:  # only lower neighbours take water
                tot += dn
                if dn > dmax: dmax = dn
            if ds > 0:
                tot += ds
                if ds > dmax: dmax = ds
            if de > 0:
                tot += de
                if de > dmax: dmax = de
            if dw > 0:
                tot += dw
                if dw > dmax: dmax = dw
            if tot <= 0.0: continue  # no lower neighbour, the water stays
            # Manning discharge toward the steepest neighbour, as an equivalent depth
            n = nman[i,j]  # roughness of this cell
            if n <= 0.0: n = 0.03  # default if a cell has no roughness
            slope = dmax/dx  # water surface slope toward the steepest neighbour
            v = (hc**(2.0/3.0))*np.sqrt(slope)/n  # flow speed from Manning's formula (m/s)
            i_max = v*hc*dt/dx  # depth that can leave toward that neighbour in one substep (m)
            wmax = dmax/tot  # share of the steepest neighbour
            move = i_max/wmax  # total depth to move so the steepest neighbour gets i_max
            cap = relax*tot  # relaxation limit, keeps the scheme stable
            if move > cap: move = cap
            if move > hc: move = hc  # never more than the water in the cell
            if move <= 0.0: continue
            if dn > 0: dh[i-1,j] += move*dn/tot  # share the water among the lower neighbours by their drop
            if ds > 0: dh[i+1,j] += move*ds/tot
            if de > 0: dh[i,j+1] += move*de/tot
            if dw > 0: dh[i,j-1] += move*dw/tot
            dh[i,j] -= move  # and take it out of this cell
    return dh
