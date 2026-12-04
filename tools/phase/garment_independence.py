"""v5j K1 detector: does a garment shell follow the body's local curvature (a painted body) or stand as cloth?

`curvature_field` is a discrete mean-curvature proxy (signed Laplacian along the vertex normal, scale-free by the local edge length).  `garment_independence` correlates the shell's field with the body's field
(averaged over a ball of the shell's own edge length around each shell vertex's nearest body point, so both are read at the shell's scale) over the free region.  A shell that is the body in cloth colour scores near 1;
cloth that billows independently scores near 0.  Gate: `INDEPENDENCE_MAX` (calibrated in tests/unit/pipeline/test_garment_independence.py so the v5i harem shell fails and a billowed cylinder passes).
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from tools.phase import clearance as CL
from tools.phase import garment_shell as GS

INDEPENDENCE_MAX = 0.45


def curvature_field(V, F):
    a = GS.adjacency(V, F)
    deg = np.asarray(a.sum(axis=1)).ravel()
    lap = (a @ V) / np.maximum(deg, 1)[:, None] - V
    n = CL.vertex_normals(V, F, smooth=0)
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    h = np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1).mean()
    return np.einsum("ij,ij->i", lap, n) / (h * h), float(h)


def garment_independence(S, Fs, body_V, body_F, free_mask=None, radius=None):
    """Pearson correlation of shell vs body curvature over the free vertices.  Returns (corr, n_used)."""
    hs, edge = curvature_field(S, Fs)
    hb, _ = curvature_field(body_V, body_F)
    # the body's field is read at the shell's scale: mean of body curvature within `radius` of the nearest body vertex
    radius = radius or 1.5 * edge
    tree = cKDTree(body_V)
    _, nn = tree.query(S)
    balls = tree.query_ball_point(body_V[nn], r=radius)
    hb_at = np.array([hb[b].mean() for b in balls])
    free = np.ones(len(S), bool) if free_mask is None else free_mask
    k = free & np.isfinite(hs) & np.isfinite(hb_at)
    if k.sum() < 10:
        return float("nan"), int(k.sum())
    return float(np.corrcoef(hs[k], hb_at[k])[0, 1]), int(k.sum())
