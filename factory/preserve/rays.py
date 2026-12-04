# factory/preserve/rays.py
"""Ray-triangle first hits over a face subset (the occlusion primitive).

Brute force by construction: every ray against every candidate face
(Moller-Trumbore), which the unit tests certify. Coverage restricts
`candidate_faces` to the occluder set and the origins to draft faces; a
grid-accelerated variant is a later performance task that must reproduce
these tests bit for bit.
"""
from __future__ import annotations

import numpy as np


def _moller_trumbore(o, d, tri):
    e1 = tri[:, 1] - tri[:, 0]
    e2 = tri[:, 2] - tri[:, 0]
    p = np.cross(d, e2)
    det = np.einsum("ij,ij->i", e1, p)
    ok = np.abs(det) > 1e-14
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    s = o - tri[:, 0]
    u = np.einsum("ij,ij->i", s, p) * inv
    q = np.cross(s, e1)
    v = np.einsum("j,ij->i", d, q) * inv
    t = np.einsum("ij,ij->i", e2, q) * inv
    hit = ok & (u >= -1e-12) & (v >= -1e-12) & (u + v <= 1 + 1e-12)
    return np.where(hit, t, np.inf)


def first_hit(origins, directions, V, F, *, candidate_faces=None, t_min: float = 1e-6,
              t_max: float = np.inf):
    """Per ray: (t, face) of the nearest hit among `candidate_faces` with
    t in [t_min, t_max]; `t = inf, face = -1` when nothing is hit."""
    V = np.asarray(V, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64)
    origins = np.asarray(origins, dtype=np.float64).reshape(-1, 3)
    directions = np.asarray(directions, dtype=np.float64).reshape(-1, 3)
    faces = np.arange(len(F)) if candidate_faces is None else np.asarray(candidate_faces, dtype=np.int64)
    t_out = np.full(len(origins), np.inf)
    f_out = np.full(len(origins), -1, dtype=np.int64)
    if faces.size == 0 or len(origins) == 0:
        return t_out, f_out
    tri = V[F[faces]]
    for i in range(len(origins)):
        d = directions[i] / max(float(np.linalg.norm(directions[i])), 1e-12)
        t = _moller_trumbore(np.repeat(origins[i][None], len(faces), 0), d, tri)
        t[(t < t_min) | (t > t_max)] = np.inf
        j = int(np.argmin(t))
        if np.isfinite(t[j]):
            t_out[i] = t[j]
            f_out[i] = faces[j]
    return t_out, f_out
