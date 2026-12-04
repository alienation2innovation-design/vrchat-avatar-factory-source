"""Conforming local refinement + projection (Part face-dot F3): the faces of a patch are split (midpoint of every edge of a patch face), the neighbours are closed by 2- and 1-edge splits so the mesh stays
watertight, and every new vertex moves to the closest point of the registered source within `project_window_m` (loft-then-project).  Original vertices never move.  Triangle count rises only in and
at the border of the patch."""
from __future__ import annotations

import numpy as np


def refine_patch(vertices, faces, face_mask, source=None, *, project_window_m=0.0015):
    V = np.asarray(vertices, float)
    F = np.asarray(faces, np.int64)
    mask = np.asarray(face_mask, bool)
    split = {}
    newv = []
    n0 = len(V)

    def mid(a, b):
        k = (a, b) if a < b else (b, a)
        if k not in split:
            split[k] = n0 + len(newv)
            newv.append((V[a] + V[b]) / 2.0)
        return split[k]
    edges = set()
    for f in F[mask]:
        for k in range(3):
            a, b = int(f[k]), int(f[(k + 1) % 3])
            edges.add((a, b) if a < b else (b, a))
    for a, b in sorted(edges):
        mid(a, b)
    out = []
    for f in F:
        a, b, c = int(f[0]), int(f[1]), int(f[2])
        s = [((x, y) if x < y else (y, x)) in split for x, y in ((a, b), (b, c), (c, a))]
        cnt = sum(s)
        if cnt == 0:
            out.append((a, b, c))
            continue
        if cnt == 3:
            m1, m2, m3 = mid(a, b), mid(b, c), mid(c, a)
            out += [(a, m1, m3), (m1, b, m2), (m3, m2, c), (m1, m2, m3)]
        elif cnt == 1:
            if s[0]:
                m = mid(a, b)
                out += [(a, m, c), (m, b, c)]
            elif s[1]:
                m = mid(b, c)
                out += [(b, m, a), (m, c, a)]
            else:
                m = mid(c, a)
                out += [(c, m, b), (m, a, b)]
        else:                                             # two edges split: rotate so the unsplit edge is (c, a)
            if not s[0]:
                a, b, c = b, c, a                          # unsplit (a,b) -> after rotation it is the (c, a) edge
            elif not s[1]:
                a, b, c = c, a, b
            m1, m2 = mid(a, b), mid(b, c)
            out += [(m1, b, m2), (a, m1, m2), (a, m2, c)]
    V2 = np.vstack([V, np.asarray(newv)]) if newv else V.copy()
    moved = 0
    if source is not None and newv:
        q, d, _f = source.closest(V2[n0:], k=96)
        q, d = np.asarray(q, float), np.asarray(d, float)
        ok = d <= project_window_m
        V2[n0:][ok] = q[ok]
        moved = int(ok.sum())
    return V2, np.asarray(out, np.int64), {"new_vertices": int(len(newv)), "projected": moved, "faces_before": int(len(F)), "faces_after": int(len(out)), "patch_faces": int(mask.sum())}


def patch_chordal_deviation(vertices, faces, face_mask, source) -> dict:
    """The instrument for 'lumpy/pebbled' where the roughness row is blind: distance from the CENTROID of every patch face (a coarse face sags off a curved source between its vertices, which shows as faceting
    and lumps in the shading) to the registered source.  p50 / p95 / max in mm.  Vertex positions on the source give 0 there, so the vertices cannot hide it."""
    V = np.asarray(vertices, float)
    F = np.asarray(faces, np.int64)
    sel = F[np.asarray(face_mask, bool)]
    cen = V[sel].mean(axis=1)
    _q, d, _f = source.closest(cen, k=96)
    d = np.asarray(d, float) * 1000.0
    return {"faces": int(len(sel)), "p50_mm": float(np.percentile(d, 50)), "p95_mm": float(np.percentile(d, 95)), "max_mm": float(d.max())}
