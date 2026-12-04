"""v5j K2: collar-on-slope.  The v5i neck collar was a horizontal free-air band; the design's collar sits ON the shoulder slope, so a world-horizontal ring crossed the body 5-30 mm (and the construction was
wrongly reported as "blocked").  Here the collar is a strip laid ON the body: a closed curve around the neck axis (height varying with azimuth) is projected onto the body surface, and the strip across the
curve follows the surface (each strip row is re-projected onto the body), offset outward by `gap` plus a rolled-edge profile of `thick`.  The band's plane is the local surface, not world-horizontal.  Same
surface-projection construction as the anklets (j5_bands), generalised to a curve that moves in z.

    python -m tools.phase.collar_slope <geom_dir> <anchors_v2.json> <out_dir>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from factory.avatar import self_intersection as SI  # noqa: E402
from tools.phase import clearance as CL  # noqa: E402

PROFILE = [(-0.5, 0.0), (-0.485, 0.55), (-0.42, 1.0), (-0.3, 0.8), (-0.12, 0.85), (0.0, 1.0), (0.12, 0.85), (0.3, 0.8), (0.42, 1.0), (0.485, 0.55), (0.5, 0.0)]


def ring_blur(a, k):
    h = len(k) // 2
    return np.stack([np.convolve(np.r_[a[-h:, d], a[:, d], a[:h, d]], k, mode='valid') for d in range(3)], 1)


NSMOOTH = 15


class Surface:
    """Dense sampling of a mesh with the vertex normal at each sample, for nearest-surface projection."""

    def __init__(self, V, F, per_face=6, seed=3):
        rng = np.random.default_rng(seed)
        bary = rng.dirichlet([1, 1, 1], size=(len(F), per_face))
        self.P = np.einsum("nkj,njd->nkd", bary, V[F]).reshape(-1, 3)
        vn = CL.vertex_normals(V, F, smooth=2)
        self.N = np.einsum("nkj,njd->nkd", bary, vn[F]).reshape(-1, 3)
        self.N /= np.maximum(np.linalg.norm(self.N, axis=1), 1e-12)[:, None]
        self.tree = cKDTree(self.P)

    def project(self, X):
        _, i = self.tree.query(X)
        return self.P[i], self.N[i]


def curve_on_surface(surf, centre, axis, e1, e2, z_of_theta, segs=96, wedge=np.deg2rad(2.5), zwin=0.006):
    """For each azimuth, the surface sample NEAREST THE NECK AXIS within the wedge and within `zwin` of the target height (the neck column, or the slope surface where the column has ended): the curve lies on the body, along the slope.  The curve is then smoothed around the ring."""
    rel = surf.P - centre
    h = rel @ axis
    pa = np.arctan2(rel @ e2, rel @ e1)
    pr = np.linalg.norm(rel - np.outer(h, axis), axis=1)
    pts = np.zeros((segs, 3))
    for i in range(segs):
        a = 2 * np.pi * i / segs
        zt = z_of_theta(a)
        m = (np.abs(np.angle(np.exp(1j * (pa - a)))) < wedge) & (np.abs(h - zt) < zwin) & (pr < 0.20)
        if not m.any():
            raise RuntimeError(f"no body surface at azimuth {np.rad2deg(a):.0f} deg, height {zt:.3f}")
        j = np.flatnonzero(m)[np.argmin(pr[m])]
        pts[i] = surf.P[j]
    k = np.ones(5) / 5
    pts = np.stack([np.convolve(np.r_[pts[-2:, d], pts[:, d], pts[:2, d]], k, mode='valid') for d in range(3)], 1)
    return pts


def slope_band(surf, curve, width, thick, gap, body=None, floor_mm=2.4):
    """Strip across the closed curve: row k is the curve shifted `PROFILE[k][0]*width` along the local surface direction perpendicular to the curve, re-projected onto the body, then offset along the surface normal by
    gap + PROFILE[k][1]*thick.  Returns V, F (closed ring of rows)."""
    segs = len(curve)
    t = np.roll(curve, -1, axis=0) - np.roll(curve, 1, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None]
    _, n0 = surf.project(curve)
    w = np.cross(n0, t)
    w /= np.linalg.norm(w, axis=1)[:, None]
    # orient the across-direction consistently upward (+axis-ish) so rows do not flip
    up = np.array([0, 0, 1.0])
    w = np.where((w @ up)[:, None] < 0, -w, w)
    Ps, Ns = [], []
    for zf, rf in PROFILE:
        X = curve + w * (zf * width)
        P, N = surf.project(X)
        Ps.append(P)
        Ns.append(N)
    k = np.ones(NSMOOTH) / NSMOOTH                                  # the muscle ridges under the strip must not corrugate it: smooth the projected rows and normals around the ring, then across the rows
    def ring(a):
        return np.stack([np.convolve(np.r_[a[-(NSMOOTH // 2):, d], a[:, d], a[:NSMOOTH // 2, d]], k, mode="valid") for d in range(3)], 1)
    Ps = [ring(p) for p in Ps]
    Ns = [ring(nn) for nn in Ns]
    Ns = [nn / np.linalg.norm(nn, axis=1)[:, None] for nn in Ns]
    Ps = np.array(Ps)
    mid = Ps.mean(axis=0)
    Ps = 0.5 * Ps + 0.5 * (mid + (Ps - mid))                         # (kept explicit: rows retain their own across-strip offset)
    V = [Ps[i] + Ns[i] * (gap + PROFILE[i][1] * thick) for i in range(len(PROFILE))]
    V = np.concatenate(V)
    Nall = np.concatenate(Ns)
    if body is not None:                                            # exact clearance floor (point-to-triangle, not the sampled signed clearance): a vertex under the floor moves out along its row normal by the deficit
        from tools.phase.surface_distance import MeshDistance
        md = MeshDistance(body[0], body[1], per_face=8)
        for _ in range(60):
            sg = np.where(CL.signed_clearance(V, body[0], body[1]) >= 0, 1.0, -1.0)      # sign from the inside/outside test, magnitude from the exact point-to-triangle distance
            c = md.distance(V) * 1000.0 * sg
            low = c < floor_mm
            if not low.any():
                break
            V[low] += Nall[low] * ((floor_mm + 0.5 - c[low]) / 1000.0)[:, None]
    F = []
    n = len(PROFILE)
    for k in range(n - 1):
        for i in range(segs):
            j = (i + 1) % segs
            a, b, c, d = k * segs + i, k * segs + j, (k + 1) * segs + j, (k + 1) * segs + i
            F += [(a, b, c), (a, c, d)]
    return V, np.asarray(F, np.int64)


def check(Vb, Fb, V, F):
    cl = CL.signed_clearance(Vb, V, F) * 1000.0
    both = SI.census(np.vstack([V, Vb]), np.vstack([F, Fb + len(V)]))["crossing_pairs"] - SI.census(V, F)["crossing_pairs"]
    own = SI.census(Vb, Fb)["crossing_pairs"]
    return {"min_clearance_mm": round(float(cl.min()), 2), "crossings_with_body": int(both), "self_crossings": int(own)}


def main(geom, anchors, out, width=0.016, thick=0.0025, gap=0.003, dip=0.028, z0=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    z = np.load(Path(geom) / "asm-v5.npz")
    V, F = z["V"].astype(float), z["F"].reshape(-1, 3).astype(np.int64)
    A = {a["name"]: a for a in json.loads(Path(anchors).read_text("utf-8"))["anchors"]}["neck"]
    c = np.array(A["origin_m"]) + np.array([0, 0, -0.014])
    ax = np.array(A["normal"])
    e1 = np.array(A["tangent"])
    e1 = e1 - ax * (e1 @ ax)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(ax, e1)
    front = np.arctan2(-e2[1] if abs(e2[1]) > abs(e1[1]) else -e1[1], 1.0)  # replaced below by an explicit front test
    # front = the azimuth whose in-plane direction is -y (the body faces -y)
    fa = np.arctan2(-1.0 * e2[1], -1.0 * e1[1])
    surf = Surface(V, F)

    def z_of_theta(a):
        return 0.0 - dip * np.cos(a - fa) ** 2 * (np.cos(a - fa) > 0)      # the collar dips onto the upper chest at the front and rides the slope to the sides
    curve = curve_on_surface(surf, c, ax, e1, e2, z_of_theta)
    Vb, Fb = slope_band(surf, curve, width, thick, gap, body=(V, F))
    r = check(Vb, Fb, V, F)
    r.update({"triangles": int(len(Fb)), "curve_height_range_mm": [round(float(((curve - c) @ ax).min() * 1000), 1), round(float(((curve - c) @ ax).max() * 1000), 1)],
              "construction": "surface-projected closed curve (collar-on-slope), strip re-projected per row", "hard_ok": bool(r["min_clearance_mm"] >= 2.0 and r["crossings_with_body"] == 0 and r["self_crossings"] == 0)})
    np.savez(out / "neck-slope-collar.npz", V=Vb, F=Fb)
    (out / "neck-slope-collar.json").write_text(json.dumps(r, indent=1), "utf-8")
    print(r)
    return r


if __name__ == "__main__":
    main(*sys.argv[1:4])
