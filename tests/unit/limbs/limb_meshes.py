"""Analytic test meshes: tubes whose cross-sections are known in closed form.

A tube runs along +Z from z=0 to z=length, `n_around` vertices per row,
`n_along + 1` rows, quads split into triangles, capped with a fan at
each end so the mesh is closed. `profile(z)` returns (a, b): the
semi-axes along X and Y at that height. Cutting at a vertex row gives
exactly `n_around` crossings on the analytic curve; cutting between
rows gives 2 * n_around crossings slightly inside it.
"""
from __future__ import annotations

import numpy as np


def tube(profile, length: float, n_around: int = 64, n_along: int = 20,
         caps: bool = True, drop_strip: int | None = None):
    """(vertices, faces) of a closed elliptical tube.

    `drop_strip` removes the quads of one angular column over the whole
    length, leaving the surface OPEN along a seam -- the fixture for a
    cut that cannot close.
    """
    rows = n_along + 1
    zs = np.linspace(0.0, length, rows)
    th = np.linspace(0.0, 2.0 * np.pi, n_around, endpoint=False)
    verts = []
    for z in zs:
        a, b = profile(float(z))
        for t in th:
            verts.append((a * np.cos(t), b * np.sin(t), z))
    faces = []
    for r in range(n_along):
        for i in range(n_around):
            if drop_strip is not None and i == drop_strip:
                continue
            j = (i + 1) % n_around
            v00, v01 = r * n_around + i, r * n_around + j
            v10, v11 = (r + 1) * n_around + i, (r + 1) * n_around + j
            faces.append((v00, v01, v11))
            faces.append((v00, v11, v10))
    if caps:
        c0 = len(verts)
        verts.append((0.0, 0.0, 0.0))
        c1 = len(verts)
        verts.append((0.0, 0.0, float(length)))
        for i in range(n_around):
            j = (i + 1) % n_around
            faces.append((c0, j, i))
            top = n_along * n_around
            faces.append((c1, top + i, top + j))
    return np.array(verts, dtype=np.float64), np.array(faces, dtype=np.int64)


def cylinder(radius: float, length: float, **kw):
    return tube(lambda z: (radius, radius), length, **kw)


def ellipse_tube(a: float, b: float, length: float, **kw):
    return tube(lambda z: (a, b), length, **kw)


def rotation_90_z():
    """An EXACT 90-degree rotation about Z (a signed permutation)."""
    return np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


def rotation_90_x():
    return np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])


def transform(vertices, R, t):
    return np.asarray(vertices) @ np.asarray(R).T + np.asarray(t)
