"""Exact point-to-triangle-mesh distance without rtree: the nearest of a dense sampling of the mesh names a face; the exact distance is the minimum over that face and every face sharing one of its vertices (the
closest surface point lies on a face near the nearest sample unless a triangle is much larger than the sample spacing, which the 1-ring covers).  Vectorised point-triangle distance (Ericson, Real-Time Collision Detection)."""
from __future__ import annotations

import numpy as np


def _ckdtree():
    """scipy is imported lazily: Blender's Python has none, and point_triangle_dist / closest_point_triangle must import there."""
    from scipy.spatial import cKDTree
    return cKDTree


def point_triangle_dist(P, A, B, C):
    """Distances from points P (n,3) to triangles (A,B,C each (n,3))."""
    ab, ac, ap = B - A, C - A, P - A
    d1, d2 = np.einsum("ij,ij->i", ab, ap), np.einsum("ij,ij->i", ac, ap)
    bp = P - B
    d3, d4 = np.einsum("ij,ij->i", ab, bp), np.einsum("ij,ij->i", ac, bp)
    cp = P - C
    d5, d6 = np.einsum("ij,ij->i", ab, cp), np.einsum("ij,ij->i", ac, cp)
    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4
    out = np.empty(len(P))
    # general case: inside the face
    denom = va + vb + vc
    denom = np.where(np.abs(denom) < 1e-30, 1e-30, denom)
    v, w = vb / denom, vc / denom
    Q = A + ab * v[:, None] + ac * w[:, None]
    inside = (va >= 0) & (vb >= 0) & (vc >= 0)
    best = np.linalg.norm(P - Q, axis=1)
    best = np.where(inside, best, np.inf)
    # edges / vertices: take the min over the three clamped-segment distances (robust and simple)
    def seg(P, X, Y):
        d = Y - X
        t = np.clip(np.einsum("ij,ij->i", P - X, d) / np.maximum(np.einsum("ij,ij->i", d, d), 1e-30), 0, 1)
        return np.linalg.norm(P - (X + d * t[:, None]), axis=1)
    out = np.minimum(best, np.minimum(seg(P, A, B), np.minimum(seg(P, B, C), seg(P, C, A))))
    return out


class MeshDistance:
    """Distance from points to a triangle mesh.

    `exact=True` (the default, AC-2.2 / Astra P3) is GLOBALLY correct: the sample-and-1-ring search gives an upper bound U on the distance, and every triangle whose bounding sphere comes within U of the point is then
    evaluated exactly (triangles are grouped by size so that a few large ones do not inflate the search radius for the small ones).  `exact=False` is the old candidate-selection search: fast, an UPPER BOUND, and wrong
    whenever a nearer triangle is not a neighbour of the nearest sample (a small disconnected sheet over a large triangle); use it only inside iterative loops that a final `exact` measurement follows."""

    def __init__(self, V, F, per_face=4, seed=0, exact=True):
        self.V, self.F = np.asarray(V, float), np.asarray(F, np.int64)
        rng = np.random.default_rng(seed)
        b = rng.dirichlet([1, 1, 1], size=(len(F), per_face))
        self.S = np.einsum("nkj,njd->nkd", b, self.V[self.F]).reshape(-1, 3)
        self.owner = np.repeat(np.arange(len(F)), per_face)
        self.tree = _ckdtree()(self.S)
        # vertex -> faces
        order = np.argsort(self.F.ravel(), kind="stable")
        self.vf_face = np.repeat(np.arange(len(F)), 3)[order]
        self.vf_start = np.searchsorted(self.F.ravel()[order], np.arange(len(V) + 1))
        self.exact = bool(exact)
        self._classes = None

    def _build_classes(self):
        tri = self.V[self.F]
        cen = tri.mean(1)
        rad = np.linalg.norm(tri - cen[:, None, :], axis=2).max(1)
        cls = np.floor(np.log2(np.maximum(rad, 1e-6) / 1e-3)).astype(int).clip(0, 12)             # 1 mm, 2 mm, 4 mm ... bins
        self._classes = []
        for c in np.unique(cls):
            ids = np.flatnonzero(cls == c)
            self._classes.append((ids, cen[ids], rad[ids], float(rad[ids].max()), _ckdtree()(cen[ids])))

    def distance(self, P, exact=None):
        P = np.asarray(P, float)
        best = self._fast(P)
        if self.exact if exact is None else exact:
            best = self._refine_exact(P, best)
        return best

    def _refine_exact(self, P, U, chunk=40000):
        if self._classes is None:
            self._build_classes()
        out = U.copy()
        for lo in range(0, len(P), chunk):
            pp, uu = P[lo:lo + chunk], U[lo:lo + chunk]
            for ids, cen, rad, rmax, tree in self._classes:
                lists = tree.query_ball_point(pp, uu + rmax + 1e-9)
                cnt = np.fromiter((len(l) for l in lists), dtype=np.int64, count=len(lists))
                if cnt.sum() == 0:
                    continue
                pi = np.repeat(np.arange(len(pp)), cnt)
                ti = np.concatenate([np.asarray(l, dtype=np.int64) for l in lists if len(l)])
                keep = np.linalg.norm(pp[pi] - cen[ti], axis=1) - rad[ti] <= uu[pi]                    # the bounding-sphere test: a triangle farther than the upper bound cannot be nearer
                pi, ti = pi[keep], ti[keep]
                if not len(pi):
                    continue
                tri = self.V[self.F[ids[ti]]]
                d = point_triangle_dist(pp[pi], tri[:, 0], tri[:, 1], tri[:, 2])
                np.minimum.at(out, lo + pi, d)
        return out

    def _fast(self, P):
        P = np.asarray(P, float)
        _, i = self.tree.query(P)
        f0 = self.owner[i]
        best = np.full(len(P), np.inf)
        cand = [f0]
        for k in range(3):
            vs = self.F[f0, k]
            cnt = self.vf_start[vs + 1] - self.vf_start[vs]
            for j in range(int(cnt.max())):
                ok = cnt > j
                f = np.where(ok, self.vf_face[np.minimum(self.vf_start[vs] + j, len(self.vf_face) - 1)], f0)
                cand.append(f)
        for f in cand:
            tri = self.V[self.F[f]]
            best = np.minimum(best, point_triangle_dist(P, tri[:, 0], tri[:, 1], tri[:, 2]))
        return best


def brute_force_distance(V, F, P, chunk=512):
    """The reference: every point against EVERY triangle (O(points x triangles)); only for verification of extrema and for tests."""
    V, F, P = np.asarray(V, float), np.asarray(F, np.int64), np.asarray(P, float)
    tri = V[F]
    out = np.full(len(P), np.inf)
    for i in range(len(P)):
        d = point_triangle_dist(np.repeat(P[i:i + 1], len(F), axis=0), tri[:, 0], tri[:, 1], tri[:, 2])
        out[i] = d.min()
    return out


def closest_point_triangle(P, A, B, C):
    """Closest points on triangles to points (Ericson, Real-Time Collision Detection 5.1.5), vectorised.  Returns (Q, v, w): the point and its barycentric coordinates (Q = A + v*(B-A) + w*(C-A))."""
    ab, ac, ap = B - A, C - A, P - A
    dot = lambda x, y: np.einsum("ij,ij->i", x, y)
    d1, d2 = dot(ab, ap), dot(ac, ap)
    bp = P - B
    d3, d4 = dot(ab, bp), dot(ac, bp)
    cp = P - C
    d5, d6 = dot(ab, cp), dot(ac, cp)
    vc, vb, va = d1 * d4 - d3 * d2, d5 * d2 - d1 * d6, d3 * d6 - d5 * d4
    denom = va + vb + vc
    denom = np.where(np.abs(denom) < 1e-30, 1e-30, denom)
    v_in, w_in = vb / denom, vc / denom
    conds = [(d1 <= 0) & (d2 <= 0), (d3 >= 0) & (d4 <= d3), (vc <= 0) & (d1 >= 0) & (d3 <= 0), (d6 >= 0) & (d5 <= d6), (vb <= 0) & (d2 >= 0) & (d6 <= 0), (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)]
    t_ab = d1 / np.where(np.abs(d1 - d3) < 1e-30, 1e-30, d1 - d3)
    t_ac = d2 / np.where(np.abs(d2 - d6) < 1e-30, 1e-30, d2 - d6)
    t_bc = (d4 - d3) / np.where(np.abs((d4 - d3) + (d5 - d6)) < 1e-30, 1e-30, (d4 - d3) + (d5 - d6))
    zero, one = np.zeros_like(d1), np.ones_like(d1)
    v = np.select(conds, [zero, one, t_ab, zero, zero, one - t_bc], default=v_in)
    w = np.select(conds, [zero, zero, zero, one, t_ac, t_bc], default=w_in)
    return A + ab * v[:, None] + ac * w[:, None], v, w


def closest_on_mesh(V, F, vertex_normals, P, md=None):
    """Closest point on the mesh surface and the smooth (barycentrically interpolated vertex-normal) outward normal there, for a SMOOTH offset construction (a nearest-sample snap is piecewise constant).
    The candidate triangles are the nearest sample's face and its vertex neighbours: local, not global; fine for points a few mm from a smooth surface."""
    md = md or MeshDistance(V, F)
    P = np.asarray(P, float)
    _, i = md.tree.query(P)
    f0 = md.owner[i]
    best = np.full(len(P), np.inf)
    Qb = np.zeros_like(P)
    Nb = np.zeros_like(P)
    cand = [f0]
    for k in range(3):
        vs = md.F[f0, k]
        cnt = md.vf_start[vs + 1] - md.vf_start[vs]
        for j in range(int(cnt.max())):
            ok = cnt > j
            cand.append(np.where(ok, md.vf_face[np.minimum(md.vf_start[vs] + j, len(md.vf_face) - 1)], f0))
    for f in cand:
        tri = md.V[md.F[f]]
        Q, v, w = closest_point_triangle(P, tri[:, 0], tri[:, 1], tri[:, 2])
        d = np.linalg.norm(P - Q, axis=1)
        better = d < best
        n = (1 - v - w)[:, None] * vertex_normals[md.F[f, 0]] + v[:, None] * vertex_normals[md.F[f, 1]] + w[:, None] * vertex_normals[md.F[f, 2]]
        best = np.where(better, d, best)
        Qb = np.where(better[:, None], Q, Qb)
        Nb = np.where(better[:, None], n, Nb)
    Nb /= np.maximum(np.linalg.norm(Nb, axis=1, keepdims=True), 1e-12)
    return Qb, Nb
