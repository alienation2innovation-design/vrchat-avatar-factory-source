# factory/preserve/distance.py
"""Exact point-to-triangle closest points, over ALL given faces.

`factory/connector/nearest.py` already records why subsampling a target
set invents drift; this index does the surface version of the same
promise: the answer is the exact minimum over every candidate face, and
`candidate_faces` narrows the SEARCH DOMAIN (the spec's ownership
constraint), never the sampling.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np


def closest_point_on_triangles(points, tri):
    """Ericson, Real-Time Collision Detection §5.1.5, vectorised.
    points (P,3); tri (P,3,3) -> closest (P,3), barycentric (P,3)."""
    p = np.asarray(points, dtype=np.float64)
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    ab, ac, ap = b - a, c - a, p - a
    d1 = np.einsum("ij,ij->i", ab, ap); d2 = np.einsum("ij,ij->i", ac, ap)
    bp = p - b
    d3 = np.einsum("ij,ij->i", ab, bp); d4 = np.einsum("ij,ij->i", ac, bp)
    cp = p - c
    d5 = np.einsum("ij,ij->i", ab, cp); d6 = np.einsum("ij,ij->i", ac, cp)
    u = np.zeros(len(p)); v = np.zeros(len(p)); w = np.zeros(len(p))
    done = np.zeros(len(p), dtype=bool)

    m = (d1 <= 0) & (d2 <= 0)                       # vertex A
    u[m] = 1; done |= m
    m = ~done & (d3 >= 0) & (d4 <= d3)              # vertex B
    v[m] = 1; done |= m
    m = ~done & (d6 >= 0) & (d5 <= d6)              # vertex C
    w[m] = 1; done |= m
    vc = d1 * d4 - d3 * d2
    m = ~done & (vc <= 0) & (d1 >= 0) & (d3 <= 0)   # edge AB
    t = np.where(d1 - d3 != 0, d1 / np.where(d1 - d3 != 0, d1 - d3, 1), 0)
    v[m] = t[m]; u[m] = 1 - t[m]; done |= m
    vb = d5 * d2 - d1 * d6
    m = ~done & (vb <= 0) & (d2 >= 0) & (d6 <= 0)   # edge AC
    t = np.where(d2 - d6 != 0, d2 / np.where(d2 - d6 != 0, d2 - d6, 1), 0)
    w[m] = t[m]; u[m] = 1 - t[m]; done |= m
    va = d3 * d6 - d5 * d4
    m = ~done & (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)   # edge BC
    den = (d4 - d3) + (d5 - d6)
    t = np.where(den != 0, (d4 - d3) / np.where(den != 0, den, 1), 0)
    w[m] = t[m]; v[m] = 1 - t[m]; done |= m
    m = ~done                                       # interior
    denom = va + vb + vc
    denom = np.where(denom != 0, denom, 1)
    vv = vb / denom; ww = vc / denom
    v[m] = vv[m]; w[m] = ww[m]; u[m] = 1 - vv[m] - ww[m]
    bary = np.stack([u, v, w], axis=1)
    closest = bary[:, 0:1] * a + bary[:, 1:2] * b + bary[:, 2:3] * c
    return closest, bary


class TriangleIndex:
    """Uniform grid over face AABBs; exact nearest over the searched set."""

    def __init__(self, V, F, cell: float | None = None):
        self.V = np.asarray(V, dtype=np.float64)
        self.F = np.asarray(F, dtype=np.int64)
        tri = self.V[self.F]
        self.lo = tri.min(axis=1); self.hi = tri.max(axis=1)
        if cell is None:
            extent = (self.V.max(axis=0) - self.V.min(axis=0)).max() or 1.0
            cell = extent / max(1.0, len(self.F) ** (1 / 3))
        self.cell = float(cell)
        self.grid: dict[tuple[int, int, int], list[int]] = defaultdict(list)
        lo_k = np.floor(self.lo / self.cell).astype(np.int64)
        hi_k = np.floor(self.hi / self.cell).astype(np.int64)
        for fi in range(len(self.F)):
            for x in range(lo_k[fi, 0], hi_k[fi, 0] + 1):
                for y in range(lo_k[fi, 1], hi_k[fi, 1] + 1):
                    for z in range(lo_k[fi, 2], hi_k[fi, 2] + 1):
                        self.grid[(x, y, z)].append(fi)

    def _shell(self, p, radius: int, allowed):
        """Faces in the cells at Chebyshev radius exactly `radius` round p
        (the whole cube at radius 0), so a growing search never rescans."""
        k = np.floor(p / self.cell).astype(np.int64)
        out = set()
        r = radius
        for x in range(k[0] - r, k[0] + r + 1):
            dx = abs(x - k[0])
            for y in range(k[1] - r, k[1] + r + 1):
                dy = abs(y - k[1])
                if r and max(dx, dy) < r:
                    zs = (k[2] - r, k[2] + r)          # only the two end caps are on the shell
                else:
                    zs = range(k[2] - r, k[2] + r + 1)
                for z in zs:
                    for fi in self.grid.get((x, y, z), ()):
                        if allowed is None or fi in allowed:
                            out.add(fi)
        return out

    def _faces_near(self, p, radius: int, allowed):
        out = set()
        for r in range(radius + 1):
            out |= self._shell(p, r, allowed)
        return out

    def closest(self, points, candidate_faces=None, max_m=None):
        """Exact nearest point on the searched faces. `max_m` (a scalar or one
        bound per point) ends a point's search once every unsearched face is
        farther than the bound: such a point reports inf and face -1 -- the
        caller asked "is anything nearer than this", not "where is it".
        MEASURED (B0 run 10): the unbounded nearest-other-carrier search
        from a vertex deep inside one carrier was 525 of 533 s on a
        9k-face level."""
        pts = np.asarray(points, dtype=np.float64)
        allowed = None if candidate_faces is None else set(
            np.asarray(candidate_faces, dtype=np.int64).tolist())
        if allowed is not None and not allowed:
            raise ValueError("an empty candidate face set is not a search domain")
        bounds = None if max_m is None else np.broadcast_to(np.asarray(max_m, dtype=np.float64), (len(pts),))
        dist = np.full(len(pts), np.inf); face = np.full(len(pts), -1, dtype=np.int64)
        bary = np.zeros((len(pts), 3)); closest = np.zeros((len(pts), 3))
        tri = self.V[self.F]
        for i, p in enumerate(pts):
            radius = 0
            best = np.inf
            seen = 0
            bound = np.inf if bounds is None else float(bounds[i])
            while True:
                faces = self._shell(p, radius, allowed)
                if faces:
                    seen += len(faces)
                    fs = np.fromiter(faces, dtype=np.int64)
                    cp, bc = closest_point_on_triangles(np.repeat(p[None], len(fs), 0), tri[fs])
                    d = np.linalg.norm(cp - p, axis=1)
                    j = int(np.argmin(d))
                    if d[j] < best:
                        best = d[j]; face[i] = fs[j]; bary[i] = bc[j]; closest[i] = cp[j]
                # every face within `best` is inside the searched cube once the
                # cube's inner radius exceeds `best`; the same holds for the
                # bound: nothing unsearched can be nearer than it
                inner = radius * self.cell
                if best <= inner or (np.isfinite(bound) and bound <= inner):
                    break
                radius += 1
                if allowed is not None and radius > 3 and seen >= len(allowed):
                    break
                if radius > 64 and not np.isfinite(best) and not np.isfinite(bound):
                    faces = allowed if allowed is not None else set(range(len(self.F)))
                    fs = np.fromiter(faces, dtype=np.int64)
                    cp, bc = closest_point_on_triangles(np.repeat(p[None], len(fs), 0), tri[fs])
                    d = np.linalg.norm(cp - p, axis=1); j = int(np.argmin(d))
                    best = d[j]; face[i] = fs[j]; bary[i] = bc[j]; closest[i] = cp[j]
                    break
            if np.isfinite(bound) and best > bound:
                best = np.inf; face[i] = -1; bary[i] = 0.0; closest[i] = 0.0
            dist[i] = best
        return dist, face, bary, closest
