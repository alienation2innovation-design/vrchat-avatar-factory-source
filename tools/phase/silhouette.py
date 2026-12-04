"""Exact silhouette extents of a triangle mesh: for each height z, the extreme x / y of the plane section (edge-plane intersections, not vertex bins).

    slice_extents(V, F, zs, x_abs_max)  ->  {"xmin","xmax","ymin","ymax"} arrays, NaN where the mesh has no section at that height
    midline_floor(V, F, x_tol)          ->  the lowest z of any surface point with |x| <= x_tol (exact: triangles clipped to the slab), or None

Used by the trousers silhouette gates (tools/phase/trousers_instruments.py); no thresholds live here.
"""
from __future__ import annotations

import numpy as np


def slice_extents(V, F, zs, x_abs_max=0.32):
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    tri = V[F]                                                    # (n, 3, 3)
    zmin, zmax = tri[:, :, 2].min(1), tri[:, :, 2].max(1)
    out = {k: np.full(len(zs), np.nan) for k in ("xmin", "xmax", "ymin", "ymax")}
    for i, z in enumerate(zs):
        sel = np.where((zmin <= z) & (zmax >= z))[0]
        if not len(sel):
            continue
        t = tri[sel]
        pts = []
        for a, b in ((0, 1), (1, 2), (2, 0)):
            pa, pb = t[:, a], t[:, b]
            da, db = pa[:, 2] - z, pb[:, 2] - z
            cross = (da * db) < 0
            if cross.any():
                s = (da[cross] / (da[cross] - db[cross]))[:, None]
                pts.append(pa[cross] + s * (pb[cross] - pa[cross]))
            on = (da == 0)                                         # a vertex exactly on the plane
            if on.any():
                pts.append(pa[on])
        if not pts:
            continue
        P = np.vstack(pts)
        P = P[np.abs(P[:, 0]) <= x_abs_max]
        if not len(P):
            continue
        out["xmin"][i], out["xmax"][i] = P[:, 0].min(), P[:, 0].max()
        out["ymin"][i], out["ymax"][i] = P[:, 1].min(), P[:, 1].max()
    return out


def midline_floor(V, F, x_tol=0.010, z_min=None, with_point=False):
    """Lowest height of the surface inside the slab |x| <= x_tol (the midline between the legs), optionally only above `z_min`: every triangle that reaches the slab is clipped to it (Sutherland-Hodgman, the two x planes and
    the z plane) and the minimum z of the clipped polygon is its minimum (z is linear, so the minimum over a convex polygon is at a vertex).  None when no surface reaches the slab.  `with_point` returns (z, [x, y, z]) of the lowest
    point, the evidence of WHERE cloth crosses the midline.  The crotch bridge of a garment is exactly this point."""
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    tri = V[F]
    sel = np.where((tri[:, :, 0].min(1) <= x_tol) & (tri[:, :, 0].max(1) >= -x_tol) & ((tri[:, :, 2].max(1) >= z_min) if z_min is not None else True))[0]
    planes = [(np.array([1.0, 0, 0]), x_tol), (np.array([-1.0, 0, 0]), x_tol)]
    if z_min is not None:
        planes.append((np.array([0, 0, -1.0]), -z_min))                  # keep -z <= -z_min, i.e. z >= z_min
    best = None
    for t in tri[sel]:
        poly = [p for p in t]
        for n, off in planes:
            out = []
            for i in range(len(poly)):
                a, b = poly[i], poly[(i + 1) % len(poly)]
                da, db = float(n @ a) - off, float(n @ b) - off
                if da <= 0:
                    out.append(a)
                if (da <= 0) != (db <= 0):
                    out.append(a + (da / (da - db)) * (b - a))
            poly = out
            if not poly:
                break
        if poly:
            q = min(poly, key=lambda p: p[2])
            if best is None or q[2] < best[2]:
                best = q
    if best is None:
        return None
    return (float(best[2]), [float(c) for c in best]) if with_point else float(best[2])
