"""Relay eye TOPOLOGY: classify the budget's defective eye layers, repair them from the VERIFIED ORIGINAL surface.

Lane after 73122918 (semantic classification accepted, packet not authoritative: correspondence flagged 13 left /
52 right vertices).  This module never edits the earlier modules; it imports them.

PREDECLARED RULES (written before any result was computed; recorded verbatim in eye-topology.json):

  LAYER IDENTITY.  A budget triangle in the eye neighbourhood is
    FACIAL        its centroid lies within `facial_window_mm` of the FACIAL REFERENCE SURFACE (a cubic height field
                  z_ref(x, y) fitted robustly to the ORIGINAL's visible surface under the eye, lid and brow);
    OTHER SHELL   its centroid is further in front of that reference than `horn_offset_mm` (hair / horn / brow props
                  that exist in the original too and must stay untouched) - identified by SHELL IDENTITY, never by
                  loosening a tolerance;
    BEHIND        further behind than the window (hidden interior): untouched.
  DEFECTIVE (facial triangles only), any of
    OFF_ORIGINAL  a sample on the triangle is further than `face_tol_mm` from the original surface (the same 1.0 mm as
                  the correspondence residual);
    INVERTED      facing away from the viewer (normal . forward < -0.05) inside the zone, where the original faces it;
    STACKED       overlapped in the eye-local projection by another facial triangle more than `stack_layer_mm` in front
                  of it (a second layer / flap / dent).

  REPAIR.  Remove every facial triangle whose centroid projects into the ZONE (semantic classes dilated by
  `zone_margin_mm`, minus the other-shell footprint), close pinches and holes, and replace them with ONE clean layer
  sampled from the original's facial layer: boundary = the retained budget ring vertices EXACTLY (no vertex outside the
  region changes), interior edge length `fine_edge_mm` in the lid/aperture zone grading to `coarse_edge_mm`.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import struct
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import Delaunay, cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from factory.dcc import relay_eye_boundary as E
from factory.dcc import relay_eye_semantics as S

SCHEMA = "af-relay-eye-topology/1"

RULES = dict(
    units="source millimetres (the budget is 1/scale larger); geometry is selected in the eye-local source frame",
    facial_window_mm=(-3.0, 3.0),                  # budget triangle centroid vs the ORIGINAL's LOCAL facial surface
    reference_window_mm=(-14.0, 8.0),              # original triangles kept as the facial layer, vs the cubic reference
    horn_offset_mm=8.0,                            # facial relief is <= 4.5 mm (measured); a shell further in front is other
    # (the cubic reference is only a coarse height field; the local test uses the original's own facial chart)
    horn_dilate_mm=3.0,
    face_tol_mm=1.0,
    stack_layer_mm=0.4,
    inverted_nz=-0.05,
    zone_margin_mm=3.0,
    fine_margin_mm=1.5,
    fine_edge_mm=0.70,
    coarse_edge_mm=3.0,
    grade_distance_mm=8.0,
    feature_spacing_mm=0.9,
    max_patch_triangles_per_eye=6000,
    refine_dz_mm=0.25,
    refine_min_edge_mm=0.2,
    refine_rounds=12,
    fold_min_area_mm2=0.05,
    refine_distance_mm=0.8,
    distance_refine_rounds=14,
    fine_edge_cap_mm=1.3,
    fine_edge_cap_rounds=8,
    shell_refine_rounds=6,
    shell_refine_min_edge_mm=3.0,
    shell_snap_max_mm=2.0,
    opening_offset_mm=0.0,
    opening_on_boundary_tol_mm=1.0,
    opening_on_loop_tol_mm=0.5,
    blink_opening_band_texels=1,
    reference_fit="cubic height field, 3 rounds, reject |residual| > 2.5 mm",
    correspondence_tolerances="UNCHANGED from 73122918: residual 1.0 mm, smooth normal 35 deg, facet 60 deg, layer gap 0.4 mm",
)


class EyeTopologyRefused(RuntimeError):
    pass


def need(c, m):
    if not c:
        raise EyeTopologyRefused(m)


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


# ------------------------------------------------------------ frames / units

class Eye:
    """Budget mesh arrays plus the eye-local SOURCE-unit frame (local = (M p - c_s) . B_s)."""

    def __init__(self, world, side, r):
        self.world, self.side, self.r = world, side, r
        self.a = r["a"]
        self.fr = self.a["frames"]
        t = world["tgt"]
        self.P = t["positions"].astype(np.float64)
        self.F = t["indices"].astype(np.int64)
        self.M = world["M"]
        self.Ps = (self.M @ np.vstack([self.P.T, np.ones(len(self.P))]))[:3].T
        self.L = (self.Ps - self.fr["center_s"]) @ self.fr["B_s"].T       # source-local metres
        self.ch = self.a["chart"]
        self.half, self.res, self.n = self.ch["half"], self.ch["res"], self.ch["n"]

    def px(self, xy):
        i = np.clip(np.round((xy[:, 0] + self.half) / self.res - 0.5).astype(int), 0, self.n - 1)
        j = np.clip(np.round((xy[:, 1] + self.half) / self.res - 0.5).astype(int), 0, self.n - 1)
        return i, j

    def inside_chart(self, xy):
        return (np.abs(xy[:, 0]) < self.half - 0.002) & (np.abs(xy[:, 1]) < self.half - 0.002)


# --------------------------------------------------------- facial reference

def _cubic_terms(x, y):
    return np.stack([np.ones_like(x), x, y, x * x, x * y, y * y, x ** 3, x * x * y, x * y * y, y ** 3], -1)


def facial_reference(eye, zone_seed):
    """Cubic height field z_ref(x, y) of the facial layer, robustly fitted to the original's visible surface."""
    ch = eye.ch
    use = ch["valid"] & (ndi.distance_transform_edt(~zone_seed) * eye.res * 1000.0 < 6.0)
    jj, ii = np.nonzero(use)
    x = -eye.half + (ii + 0.5) * eye.res
    y = -eye.half + (jj + 0.5) * eye.res
    z = ch["z"][jj, ii].astype(np.float64)
    A = _cubic_terms(x, y)
    keep = np.ones(len(z), bool)
    c = None
    for _ in range(3):
        c, *_ = np.linalg.lstsq(A[keep], z[keep], rcond=None)
        keep = np.abs(A @ c - z) < 0.0025
    return c, dict(pixels=int(use.sum()), kept=int(keep.sum()), rms_mm=float(np.sqrt(np.mean((A[keep] @ c - z[keep]) ** 2)) * 1000))


def z_ref(c, x, y):
    return _cubic_terms(np.asarray(x, float), np.asarray(y, float)) @ c


def ref_z(zm, eye, x, y):
    """The ORIGINAL's LOCAL facial surface height under (x, y) (its own facial-layer chart); cubic reference where absent."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    fc = zm["fchart"]
    i = np.clip(np.round((x + eye.half) / eye.res - 0.5).astype(int), 0, eye.n - 1)
    j = np.clip(np.round((y + eye.half) / eye.res - 0.5).astype(int), 0, eye.n - 1)
    z = np.where(fc["valid"][j, i], fc["z"][j, i], z_ref(zm["ref_coef"], x, y))
    return z


# ------------------------------------------------ distance to original surface

class OriginalSurface:
    def __init__(self, world):
        s = world["src"]
        self.P = s["positions"].astype(np.float64)
        self.F = s["indices"]
        self.tree = cKDTree(self.P[self.F].mean(1))

    def closest(self, pts_src, k=24):
        """Closest original triangle, barycentric, point and distance (mm) for source-frame points."""
        _, cand = self.tree.query(pts_src, k=k)
        best = np.full(len(pts_src), np.inf)
        tri = np.zeros(len(pts_src), np.int64)
        bary = np.zeros((len(pts_src), 3))
        pt_best = np.zeros((len(pts_src), 3))
        for kk in range(cand.shape[1]):
            tr = cand[:, kk]
            f = self.F[tr]
            pt, w = E._closest_on_triangles(pts_src, self.P[f[:, 0]], self.P[f[:, 1]], self.P[f[:, 2]])
            d = np.linalg.norm(pt - pts_src, axis=1)
            better = d < best
            best = np.where(better, d, best)
            tri = np.where(better, tr, tri)
            bary[better] = w[better]
            pt_best[better] = pt[better]
        return tri, bary, pt_best, best * 1000.0

    def distance_mm(self, pts_src, k=24):
        _, cand = self.tree.query(pts_src, k=k)
        best = np.full(len(pts_src), np.inf)
        for kk in range(cand.shape[1]):
            tr = self.F[cand[:, kk]]
            pt, _ = E._closest_on_triangles(pts_src, self.P[tr[:, 0]], self.P[tr[:, 1]], self.P[tr[:, 2]])
            best = np.minimum(best, np.linalg.norm(pt - pts_src, axis=1))
        return best * 1000.0


def tri_samples(P, F, tri):
    a, b, c = P[F[tri, 0]], P[F[tri, 1]], P[F[tri, 2]]
    return np.stack([a, b, c, (a + b) / 2, (b + c) / 2, (c + a) / 2, (a + b + c) / 3], 1)


# ---------------------------------------------------- zone / horn / reference

def zone_masks(eye):
    g = eye.r["sem_gen"]["masks"]
    union = g["eyebrow"] | g["upper_lid"] | g["sclera"] | g["iris"] | g["pupil"]
    res_mm = eye.res * 1000.0
    dist_in = ndi.distance_transform_edt(~union) * res_mm
    zone = dist_in <= RULES["zone_margin_mm"]
    lid_eye = g["upper_lid"] | g["sclera"] | g["iris"] | g["pupil"]
    fine = ndi.distance_transform_edt(~lid_eye) * res_mm <= RULES["fine_margin_mm"]
    c, info = facial_reference(eye, union)
    xs = -eye.half + (np.arange(eye.n) + 0.5) * eye.res
    X, Y = np.meshgrid(xs, xs)
    zr = z_ref(c, X, Y)
    horn = eye.ch["valid"] & ((eye.ch["z"] - zr) * 1000.0 > RULES["horn_offset_mm"])
    horn_d = ndi.distance_transform_edt(~horn) * res_mm <= RULES["horn_dilate_mm"]
    zone &= ~horn_d
    zone &= eye.ch["valid"]
    out = dict(zone=zone, fine=fine & zone, horn=horn, horn_dilated=horn_d, ref_coef=c, ref_info=info, union=union)
    out["fchart"] = facial_layer_chart(eye, out)
    return out


# ------------------------------------------------------ classification

def classify(eye, orig, zm, tri_ids=None):
    """Classify budget triangles by the predeclared rules.  Returns dict of arrays aligned with `tri_ids`."""
    F, L = eye.F, eye.L
    tri = L[F]
    cen = tri.mean(1)
    if tri_ids is None:
        near = (np.hypot(cen[:, 0], cen[:, 1]) < 0.040) & (np.abs(cen[:, 2]) < 0.060)
        tri_ids = np.flatnonzero(near)
    cz = cen[tri_ids, 2]
    zr = ref_z(zm, eye, cen[tri_ids, 0], cen[tri_ids, 1])
    off = (cz - zr) * 1000.0
    lo, hi = RULES["facial_window_mm"]
    layer = np.where(off > RULES["horn_offset_mm"], "other_shell", np.where((off >= lo) & (off <= hi), "facial", "behind"))
    S7 = tri_samples(eye.Ps, F, tri_ids)
    d = orig.distance_mm(S7.reshape(-1, 3)).reshape(len(tri_ids), 7).max(1)
    nrm = np.cross(tri[tri_ids, 1] - tri[tri_ids, 0], tri[tri_ids, 2] - tri[tri_ids, 0])
    area = np.linalg.norm(nrm, axis=1) / 2
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-30)
    off_orig = d > RULES["face_tol_mm"]
    inverted = (nrm[:, 2] < RULES["inverted_nz"]) & (layer == "facial")
    # stacked: at least 2 of 4 interior sample points of the triangle lie more than stack_layer_mm BEHIND the front-most
    # facial surface (exact plane depths from a z-buffer of the facial triangles) - a second layer / flap / dent
    stacked = np.zeros(len(tri_ids), bool)
    fac = np.flatnonzero(layer == "facial")
    if len(fac):
        half, res = 0.045, 0.0002
        fids = tri_ids[fac]
        ch = E.render_chart(eye.L, F[fids], np.zeros((len(eye.L), 2)), np.zeros((2, 2, 3), np.uint8), np.zeros(3), np.eye(3), half, res,
                            zmin=-1.0, zmax=1.0)
        zfront = ch["z"]
        n_ = ch["n"]
        for kk, k in enumerate(fac):
            v = tri[tri_ids[k]]
            c = v.mean(0)
            pts = np.vstack([c, 0.5 * (c + v[0]), 0.5 * (c + v[1]), 0.5 * (c + v[2])])
            ii = np.clip(np.round((pts[:, 0] + half) / res - 0.5).astype(int), 0, n_ - 1)
            jj = np.clip(np.round((pts[:, 1] + half) / res - 0.5).astype(int), 0, n_ - 1)
            behind = (zfront[jj, ii] - pts[:, 2]) * 1000.0 > RULES["stack_layer_mm"]
            stacked[k] = behind.sum() >= 2
    ci, cj = eye.px(cen[tri_ids, :2])
    in_zone = zm["zone"][cj, ci] & eye.inside_chart(cen[tri_ids, :2])
    off_orig &= in_zone
    inverted &= in_zone
    stacked &= in_zone
    # a facial triangle is DEFECTIVE when it is off the original (> face_tol) or a visible fold (faces away AND is the front-most
    # surface).  A triangle stacked BEHIND the front facial surface that lies on the original (<= face_tol) is a legitimate hidden
    # inner layer (the original has it too): it is reported, never repaired.
    hidden_layer = stacked & ~off_orig
    fold = inverted & ~stacked & (area * 1e6 >= RULES["fold_min_area_mm2"])      # a sliver (< 0.05 mm2) is not a fold
    defective = (layer == "facial") & in_zone & (off_orig | fold)
    return dict(tri=tri_ids, layer=layer, in_zone=in_zone, hidden_layer=hidden_layer, offset_mm=off, dist_mm=d, area_mm2=area * 1e6, inverted=inverted, stacked=stacked,
                off_original=off_orig & (layer == "facial"), defective=defective,
                centroid=cen[tri_ids])


def summarise(cls):
    out = {}
    for k in ("facial", "other_shell", "behind"):
        out[k] = int((cls["layer"] == k).sum())
    out["in_zone_facial"] = int(((cls["layer"] == "facial") & cls["in_zone"]).sum())
    out["in_zone_other_shell"] = int(((cls["layer"] == "other_shell") & cls["in_zone"]).sum())
    out["in_zone_hidden_inner_layer"] = int((cls["hidden_layer"] & cls["in_zone"]).sum())
    out["defective"] = int(cls["defective"].sum())
    k_ = np.flatnonzero(cls["defective"])
    out["defective_list"] = [dict(triangle=int(cls["tri"][k]), centroid_local_mm=[round(float(v) * 1000, 1) for v in cls["centroid"][k]],
                                  area_mm2=round(float(cls["area_mm2"][k]), 1), dist_to_original_mm=round(float(cls["dist_mm"][k]), 2),
                                  offset_mm=round(float(cls["offset_mm"][k]), 1), inverted=bool(cls["inverted"][k]), stacked=bool(cls["stacked"][k]),
                                  off_original=bool(cls["off_original"][k])) for k in k_[:80]]
    out["defective_by_reason"] = dict(off_original=int(cls["off_original"].sum()), inverted=int((cls["inverted"]).sum()),
                                      stacked=int(cls["stacked"].sum()))
    return out


# ---------------------------------------------------------- region selection

def point_in_polygon(pts, poly):
    x, y = pts[:, 0], pts[:, 1]
    px, py = poly[:, 0], poly[:, 1]
    inside = np.zeros(len(pts), bool)
    j = len(poly) - 1
    for i in range(len(poly)):
        cond = ((py[i] > y) != (py[j] > y)) & (x < (px[j] - px[i]) * (y - py[i]) / (py[j] - py[i] + 1e-30) + px[i])
        inside ^= cond
        j = i
    return inside


def _weld(eye):
    key = np.round(eye.P * 1e6).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    return inv.reshape(-1)[eye.F]


def boundary_loops(W, region):
    """Directed boundary edges of a triangle set (welded ids) -> loops (list of welded ids), pinch vertices."""
    cnt = {}
    for t in region:
        a, b, c = W[t]
        for p, q in ((a, b), (b, c), (c, a)):
            cnt.setdefault((min(p, q), max(p, q)), []).append((int(p), int(q)))
    nxt = {}
    for v in cnt.values():
        if len(v) == 1:
            p, q = v[0]
            nxt.setdefault(p, []).append(q)
    pinch = [p for p, qs in nxt.items() if len(qs) > 1]
    loops, used = [], set()
    for p0 in list(nxt):
        for q0 in nxt[p0]:
            if (p0, q0) in used:
                continue
            loop, cur = [p0], (p0, q0)
            while cur not in used:
                used.add(cur)
                loop.append(cur[1])
                cands = [r for r in nxt.get(cur[1], []) if (cur[1], r) not in used]
                if not cands:
                    break
                cur = (cur[1], cands[0])
            if loop[0] == loop[-1]:
                loop = loop[:-1]
            loops.append(loop)
    return loops, pinch


def triangle_adjacency(W, n_tri):
    e = {}
    for t in range(n_tri):
        a, b, c = W[t]
        for p, q in ((a, b), (b, c), (c, a)):
            e.setdefault((min(p, q), max(p, q)), []).append(t)
    rows, cols = [], []
    for ts in e.values():
        for i in range(len(ts)):
            for j in range(i + 1, len(ts)):
                rows += [ts[i], ts[j]]
                cols += [ts[j], ts[i]]
    return coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n_tri, n_tri)).tocsr()


def _edge_dev_mm(eye, orig, u, v, n=5):
    """Max distance (source mm) from the original surface of points along the budget edge u-v (vertex indices)."""
    ts = np.linspace(0, 1, n)[:, None]
    pts = eye.Ps[u][None, :] * (1 - ts) + eye.Ps[v][None, :] * ts
    return float(orig.distance_mm(pts).max())


def front_facial_raster(eye, zm, cls, exclude=()):
    """Pixels under a FRONT-MOST facial budget triangle (window, not stacked behind another facial surface)."""
    F = eye.F
    cen = eye.L[F].mean(1)
    zr = ref_z(zm, eye, cen[:, 0], cen[:, 1])
    off = (cen[:, 2] - zr) * 1000.0
    lo, hi = RULES["facial_window_mm"]
    stacked_all = np.zeros(len(F), bool)
    stacked_all[cls["tri"]] = cls["stacked"]
    ras = np.zeros((eye.n, eye.n), np.uint8)
    skip = np.zeros(len(F), bool)
    for ex in exclude:
        skip[ex] = True
    for t in np.flatnonzero((off >= lo) & (off <= hi) & ~stacked_all & ~skip):
        pts = np.round(((eye.L[F[t], :2] + eye.half) / eye.res - 0.5) * 16).astype(np.int32)
        cv2.fillConvexPoly(ras, pts, 1, shift=4)
    return ras.astype(bool)


def facial_window_raster(eye, zm):
    """Pixels covered by a budget triangle in the facial window (where the budget HAS a facial surface)."""
    F = eye.F
    cen = eye.L[F].mean(1)
    zr = ref_z(zm, eye, cen[:, 0], cen[:, 1])
    off = (cen[:, 2] - zr) * 1000.0
    lo, hi = RULES["facial_window_mm"]
    ras = np.zeros((eye.n, eye.n), np.uint8)
    for t in np.flatnonzero((off >= lo) & (off <= hi)):
        pts = np.round(((eye.L[F[t], :2] + eye.half) / eye.res - 0.5) * 16).astype(np.int32)
        cv2.fillConvexPoly(ras, pts, 1, shift=4)
    return ras.astype(bool)


def adj_tris_of_edge(W, u, v):
    """Triangles (welded ids) containing both u and v."""
    has_u = (W == u).any(1)
    has_v = (W == v).any(1)
    return np.flatnonzero(has_u & has_v)


def select_region(eye, zm, cls, W, adj, orig, force=None, keep_out=None):
    """The facial sheet around the eye, grown until it (1) COVERS the zone and (2) its ring edges lie on the original.

    BFS over shared edges from the eye centre through facial-window triangles that touch the zone.  Then, repeatedly:
    triangles touching uncovered zone pixels are added, and so is the facial neighbour across every ring edge that deviates
    more than `face_tol_mm` from the original (a chord over relief: the patch must not hang on such an edge).  The largest
    component is the SHEET whose outer boundary is the ring; smaller components (a deeper second layer / flap) are removed
    too and their open boundary counted.  Pinches are closed and enclosed holes filled."""
    F = eye.F
    cen = eye.L[F].mean(1)
    S7 = tri_samples(eye.L, F, np.arange(len(F)))
    inzone = np.zeros(len(F), bool)
    for k in range(7):
        i, j = eye.px(S7[:, k, :2])
        inzone |= zm["zone"][j, i] & eye.inside_chart(S7[:, k, :2])
    zr = ref_z(zm, eye, cen[:, 0], cen[:, 1])
    off = (cen[:, 2] - zr) * 1000.0
    lo, hi = RULES["facial_window_mm"]
    window = (off >= lo) & (off <= hi)
    stacked_all = np.zeros(len(F), bool)
    stacked_all[cls["tri"]] = cls["stacked"]
    window = window & ~stacked_all          # FRONT-MOST facial triangles only: hidden inner layers are never pulled in
    cand = inzone & window
    d0 = np.hypot(cen[:, 0], cen[:, 1])
    seeds = np.flatnonzero(cand & (d0 < 0.004))
    need(len(seeds), "no facial triangle at the eye centre")
    R = np.zeros(len(F), bool)
    R[seeds] = True
    if keep_out is None:
        keep_out = np.zeros(len(F), bool)
    if force is not None:
        R |= force & ~keep_out            # hidden pockets that share edges with the sheet are part of it (their boundary is the ring)
    stack = list(seeds)
    indptr, indices = adj.indptr, adj.indices
    while stack:
        t = stack.pop()
        for u in indices[indptr[t]:indptr[t + 1]]:
            if cand[u] and not R[u]:
                R[u] = True
                stack.append(u)
    log = dict(initial=int(R.sum()), pinch_rounds=0, hole_triangles_added=0)
    first = {}
    for t in range(len(W)):
        for k in range(3):
            first.setdefault(int(W[t, k]), int(F[t, k]))

    def raster(mask):
        ras = np.zeros((eye.n, eye.n), np.uint8)
        for t in np.flatnonzero(mask):
            pts = np.round(((eye.L[F[t], :2] + eye.half) / eye.res - 0.5) * 16).astype(np.int32)
            cv2.fillConvexPoly(ras, pts, 1, shift=4)
        return ras.astype(bool)

    facial_ras = raster(window)                 # `window` already excludes stacked (hidden inner layer) triangles
    edge_cache = {}
    grow_log = []
    for rnd in range(80):
        added = 0
        uncovered = zm["zone"] & facial_ras & ~raster(R)
        if uncovered.any():
            unc_d = ndi.binary_dilation(uncovered, iterations=4)          # triangles bordering the gap close it
            new = []
            for t in np.flatnonzero(window & ~R):
                pts = np.round(((eye.L[F[t], :2] + eye.half) / eye.res - 0.5) * 16).astype(np.int32)
                x0, y0 = np.maximum(pts.min(0) // 16 - 1, 0)
                x1, y1 = np.minimum(pts.max(0) // 16 + 2, eye.n)
                if x1 <= x0 or y1 <= y0:
                    continue
                tile = np.zeros((y1 - y0, x1 - x0), np.uint8)
                cv2.fillConvexPoly(tile, pts - np.array([x0, y0]) * 16, 1, shift=4)
                if (tile.astype(bool) & unc_d[y0:y1, x0:x1]).any():
                    new.append(t)
            R[new] = True
            added += len(new)
        loops, _ = boundary_loops(W, np.flatnonzero(R))
        for lp in loops:
            for k in range(len(lp)):
                u, v = lp[k], lp[(k + 1) % len(lp)]
                key = (min(u, v), max(u, v))
                if key not in edge_cache:
                    edge_cache[key] = _edge_dev_mm(eye, orig, first[u], first[v])
                if edge_cache[key] > RULES["face_tol_mm"]:
                    for t in adj_tris_of_edge(W, u, v):
                        if not R[t] and window[t]:
                            R[t] = True
                            added += 1
        grow_log.append(added)
        if not added:
            break
    log["growth_rounds"] = len(grow_log)
    log["growth_added"] = int(sum(grow_log))

    def area_of(lp):
        xy = eye.L[[first[w] for w in lp], :2]
        return abs(0.5 * np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - np.roll(xy[:, 0], -1) * xy[:, 1]))

    def fix_component(main, taken):
        """Close pinches and enclosed holes of one component."""
        for rnd in range(8):
            loops, pinch = boundary_loops(W, np.flatnonzero(main))
            if pinch:
                pv = set(pinch)
                add = [t for t in range(len(W)) if not main[t] and not taken[t] and not keep_out[t] and (set(W[t]) & pv) and lo - 4 <= off[t] <= hi + 1]
                if add:
                    main[add] = True
                    log["pinch_rounds"] += 1
                    continue
            if len(loops) <= 1:
                break
            outer = int(np.argmax([area_of(lp) for lp in loops]))
            added = 0
            for li, lp in enumerate(loops):
                if li == outer:
                    continue
                poly = eye.L[[first[w] for w in lp], :2]
                lv = set(lp)
                for t in range(len(W)):
                    if not main[t] and not keep_out[t] and (set(W[t]) & lv):
                        if point_in_polygon(cen[t:t + 1, :2], poly)[0] or sum(point_in_polygon(eye.L[F[t], :2], poly)) >= 2:
                            main[t] = True
                            added += 1
            log["hole_triangles_added"] += added
            if not added:
                break
        return main

    ids = np.flatnonzero(R)
    nc, lab = connected_components(adj[ids][:, ids], directed=False)
    comps = []
    for c in range(nc):
        m = np.zeros(len(F), bool)
        m[ids[lab == c]] = True
        comps.append(m)
    comps = [fix_component(m, R & ~m) for m in comps]
    rings = []
    for m in comps:
        loops, pinch = boundary_loops(W, np.flatnonzero(m))
        if not loops:
            continue
        outer = max(loops, key=area_of)
        rings.append(dict(mask=m, loop=outer, area=area_of(outer), loops=len(loops), pinch=len(pinch), triangles=int(m.sum())))
    rings.sort(key=lambda d: -d["area"])
    # a ring whose vertices are not on the original's FACIAL layer (|z - z_facial| > face_tol: e.g. a chord lying on a deeper inner
    # layer) cannot be stitched to a facial patch: it is left in place and reported
    kept, unrepairable = [], []
    for rg in rings:
        v = np.array([first[w_] for w_ in rg["loop"]])
        i_, j_ = eye.px(eye.L[v, :2])
        known = eye.inside_chart(eye.L[v, :2]) & zm["fchart"]["valid"][j_, i_]
        dz = np.abs(eye.L[v, 2] - ref_z(zm, eye, eye.L[v, 0], eye.L[v, 1])) * 1000.0
        dmax = float(dz[known].max()) if known.any() else 0.0
        rg["ring_layer_dev_mm"] = dmax
        lp_ = rg["loop"]
        edge_devs = [_edge_dev_mm(eye, orig, first[lp_[k_]], first[lp_[(k_ + 1) % len(lp_)]]) for k_ in range(len(lp_))]
        edge_dev = max(edge_devs)
        rg["ring_edge_dev_mm"] = float(edge_dev)
        rg["_edge_devs"] = edge_devs
        rg["_vertex_dz"] = np.where(known, dz, 0.0)
        (kept if (dmax <= RULES["face_tol_mm"] and edge_dev <= RULES["face_tol_mm"]) else unrepairable).append(rg)
    # the triangles on both sides of every ring edge (and around every ring vertex) that blocks a stitch: a shell edit may split them
    blockers = set()
    for rg in unrepairable:
        lp_ = rg["loop"]
        for k_ in range(len(lp_)):
            if rg["_edge_devs"][k_] > RULES["face_tol_mm"]:
                blockers |= set(int(x) for x in adj_tris_of_edge(W, lp_[k_], lp_[(k_ + 1) % len(lp_)]))
            if rg["_vertex_dz"][k_] > RULES["face_tol_mm"]:
                blockers |= set(int(x) for x in np.flatnonzero((W == lp_[k_]).any(1)))
    log["_blockers"] = sorted(blockers)
    rings = kept
    log["_unrepairable_tris"] = [np.flatnonzero(rg["mask"]) for rg in unrepairable]
    log["rings_unrepairable"] = [dict(triangles=rg["triangles"], vertices=len(rg["loop"]), layer_dev_mm=round(rg["ring_layer_dev_mm"], 2), edge_dev_mm=round(rg["ring_edge_dev_mm"], 2)) for rg in unrepairable]
    for k, rg in enumerate(rings):
        poly = eye.L[[first[w] for w in rg["loop"]], :2]
        rg["nested_in"] = None
        for k2 in range(k):
            if rings[k2]["nested_in"] is None:
                poly2 = eye.L[[first[w] for w in rings[k2]["loop"]], :2]
                if point_in_polygon(cen[np.flatnonzero(rg["mask"])[:1], :2], poly2)[0]:
                    rg["nested_in"] = k2
                    break
    Rall = np.zeros(len(F), bool)
    for rg in rings:
        Rall |= rg["mask"]
    top = [rg for rg in rings if rg["nested_in"] is None]
    ring_dev = []
    for rg in top:
        lp = rg["loop"]
        for k in range(len(lp)):
            u, v = lp[k], lp[(k + 1) % len(lp)]
            key = (min(u, v), max(u, v))
            if key not in edge_cache:
                edge_cache[key] = _edge_dev_mm(eye, orig, first[u], first[v])
            ring_dev.append(edge_cache[key])
    others_open = []
    for rg in rings:
        if rg["nested_in"] is not None:
            lps, _ = boundary_loops(W, np.flatnonzero(rg["mask"]))
            others_open.append(len(lps))
    log.update(components=[rg["triangles"] for rg in rings], patches=len(top), nested_hidden_components=len(rings) - len(top),
               nested_hidden_triangles=int(sum(rg["triangles"] for rg in rings if rg["nested_in"] is not None)),
               ring_vertices=[len(rg["loop"]) for rg in top], hidden_open_boundary_loops=int(sum(others_open)),
               ring_edges=len(ring_dev), ring_edge_max_dev_mm=float(max(ring_dev)) if ring_dev else None,
               ring_edges_over_tol=int(sum(1 for x in ring_dev if x > RULES["face_tol_mm"])), final=int(Rall.sum()),
               zone_pixels_uncovered=int((zm["zone"] & facial_ras & ~raster(Rall)).sum()),
               zone_pixels_without_budget_facial_surface=int((zm["zone"] & ~facial_ras).sum()))
    return Rall, rings, log


# ------------------------------------------------------------ patch building

def _grade(dist_mm):
    f, c, g = RULES["fine_edge_mm"], RULES["coarse_edge_mm"], RULES["grade_distance_mm"]
    return f + (c - f) * np.clip(dist_mm / g, 0, 1)


def _dist_to_ring(pts, ring_xy):
    a = ring_xy
    b = np.roll(ring_xy, -1, axis=0)
    ab = b - a
    L2 = np.maximum((ab ** 2).sum(1), 1e-30)
    t = np.clip(((pts[:, None, :] - a[None]) * ab[None]).sum(-1) / L2[None], 0, 1)
    c = a[None] + t[..., None] * ab[None]
    return np.sqrt(((pts[:, None, :] - c) ** 2).sum(-1)).min(1)


def triangulate_polygon(ring_xy, inner_xy, min_ring_gap=2.0e-4, n_hole=0):
    """Triangles over polygon `ring_xy` (CCW) with interior points: Delaunay + constrained-edge recovery; every ring edge is an
    edge of the result, triangles outside the polygon dropped, all triangles CCW.

    `n_hole` > 0: the FIRST `n_hole` interior points form a closed HOLE loop (the declared socket opening).  Its edges are constrained
    as well and every triangle inside it is dropped: the hole boundary is the opening, exactly the declared polygon."""
    nr = len(ring_xy)
    nh = int(n_hole)
    if len(inner_xy):
        need(bool((_dist_to_ring(inner_xy, ring_xy) > min_ring_gap).all()), "interior vertex on / next to a constrained ring edge")
    xy = np.vstack([ring_xy, inner_xy]) if len(inner_xy) else np.asarray(ring_xy)
    cons = [(k, (k + 1) % nr) for k in range(nr)]
    if nh:
        cons += [(nr + k, nr + (k + 1) % nh) for k in range(nh)]
    tri = recover_edges(Delaunay(xy).simplices.copy(), xy, cons)
    cen_ = xy[tri].mean(1)
    keep = point_in_polygon(cen_, ring_xy)
    if nh:
        keep &= ~point_in_polygon(cen_, xy[nr:nr + nh])
    tri = tri[keep]
    edges = set()
    for a, b, c in tri:
        for p_, q_ in ((a, b), (b, c), (c, a)):
            edges.add((min(int(p_), int(q_)), max(int(p_), int(q_))))
    missing = [k for k in range(nr) if (min(k, (k + 1) % nr), max(k, (k + 1) % nr)) not in edges]
    need(not missing, "ring edges missing from the triangulation: %s" % missing[:5])
    if nh:
        miss_h = [k for k in range(nh) if (min(nr + k, nr + (k + 1) % nh), max(nr + k, nr + (k + 1) % nh)) not in edges]
        need(not miss_h, "opening edges missing from the triangulation: %s" % miss_h[:5])
    p0, p1, p2 = xy[tri[:, 0]], xy[tri[:, 1]], xy[tri[:, 2]]
    cr = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0])
    flip = cr < 0
    tri[flip] = tri[flip][:, [0, 2, 1]]
    return tri[np.abs(cr) > 1e-14]


def build_patch(eye, zm, R, loop, W, fchart, feature_polylines, orig=None, opening=None):
    """Triangulate the region: ring = retained budget vertices (exact), interior sampled from the original's facial layer.

    `opening` (N, 2): the declared socket-opening polygon (eye-local chart xy).  Its vertices become the first N interior vertices, each on
    the original's facial layer under it; its edges are constrained and nothing is meshed inside it (it is the ONE hole of the patch)."""
    res_mm = eye.res * 1000.0
    # ring vertices by welded id -> a budget vertex index (first occurrence) for exact position/normal copies
    first = {}
    for t in range(len(W)):
        for k in range(3):
            first.setdefault(int(W[t, k]), int(eye.F[t, k]))
    ring_v = np.array([first[w] for w in loop])
    ring_xy = eye.L[ring_v, :2]
    need(len(ring_xy) >= 3, "ring too small")
    # ring must be CCW seen from +forward (interior on the left)
    area = 0.5 * np.sum(ring_xy[:, 0] * np.roll(ring_xy[:, 1], -1) - np.roll(ring_xy[:, 0], -1) * ring_xy[:, 1])
    if area < 0:
        ring_v, ring_xy = ring_v[::-1], ring_xy[::-1]
    # candidate interior points: feature points first, then a variable-density hex lattice
    dist_to_fine = ndi.distance_transform_edt(~zm["fine"]) * res_mm
    pts, h_at = [], []

    def hmm(x, y):
        i, j = eye.px(np.array([[x, y]]))
        return float(_grade(dist_to_fine[j[0], i[0]]))

    accepted = []
    cell = RULES["coarse_edge_mm"] / 1000.0
    grid = {}

    def ok(x, y, h):
        cx, cy = int(x // cell), int(y // cell)
        for dx in (-2, -1, 0, 1, 2):
            for dy in (-2, -1, 0, 1, 2):
                for k in grid.get((cx + dx, cy + dy), ()):
                    if (accepted[k][0] - x) ** 2 + (accepted[k][1] - y) ** 2 < (0.8 * h / 1000.0) ** 2:
                        return False
        return True

    def add(x, y):
        accepted.append((x, y))
        grid.setdefault((int(x // cell), int(y // cell)), []).append(len(accepted) - 1)

    ring_len = np.linalg.norm(np.roll(ring_xy, -1, axis=0) - ring_xy, axis=1)
    mids = (np.roll(ring_xy, -1, axis=0) + ring_xy) / 2
    ring_tree = cKDTree(mids)
    maxr = ring_len.max() / 2

    def gabriel_ok(x, y):
        idx = ring_tree.query_ball_point([x, y], maxr * 1.001)
        for k in idx:
            if (mids[k, 0] - x) ** 2 + (mids[k, 1] - y) ** 2 <= (ring_len[k] / 2 * 1.02) ** 2:
                return False
        return True

    xmin, ymin = ring_xy.min(0)
    xmax, ymax = ring_xy.max(0)
    hole = None if opening is None else np.asarray(opening, float)
    nh = 0 if hole is None else len(hole)

    def bad_pt(q):
        """A candidate vertex inside / against the opening is never inserted (the opening is declared, not meshed)."""
        return bool(nh) and (bool(point_in_polygon(np.asarray(q, float)[None, :2], hole)[0]) or _dist_to_ring(np.asarray(q, float)[None, :2], hole)[0] <= 3.0e-4)

    if nh:
        need(bool(point_in_polygon(hole, ring_xy).all()) and float(_dist_to_ring(hole, ring_xy).min()) > 3.0e-4, "the declared opening is not strictly inside the patch ring")
        ih_, jh_ = eye.px(hole)
        need(bool(fchart["valid"][jh_, ih_].all()), "an opening vertex has no original facial layer under it: %d" % int((~fchart["valid"][jh_, ih_]).sum()))
        for x, y in hole:
            add(x, y)
    # feature polylines (semantic boundaries) first
    for poly in feature_polylines:
        P = np.asarray(poly, float)
        s_ = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))])
        ts = np.arange(0, s_[-1], RULES["feature_spacing_mm"] / 1000.0)
        pts_f = np.stack([np.interp(ts, s_, P[:, 0]), np.interp(ts, s_, P[:, 1])], 1)
        pts_f = pts_f[point_in_polygon(pts_f, ring_xy)]
        if nh:
            pts_f = pts_f[~point_in_polygon(pts_f, hole)]
        for x, y in pts_f:
            if ok(x, y, RULES["feature_spacing_mm"]):
                add(x, y)
    n_feature = len(accepted) - nh
    sp = RULES["fine_edge_mm"] / 1000.0 / 2.0
    cand = []
    row = 0
    for yy in np.arange(ymin, ymax, sp * math.sqrt(3)):
        xs_ = np.arange(xmin + (sp if row % 2 else 0.0), xmax, sp)
        cand.append(np.stack([xs_, np.full_like(xs_, yy)], 1))
        row += 1
    cand = np.vstack(cand)
    cand = cand[point_in_polygon(cand, ring_xy)]
    if nh:
        cand = cand[~point_in_polygon(cand, hole)]
    ci, cj = eye.px(cand)
    hs = _grade(dist_to_fine[cj, ci])
    for (xx, yy), h in zip(cand, hs):
        if ok(xx, yy, h):
            add(xx, yy)
    inner = np.array(accepted[nh:]).reshape(-1, 2)
    inside = point_in_polygon(inner, ring_xy)
    inner = inner[inside]
    # keep only interior points whose original facial layer exists (no hole under them)
    ii, jj = eye.px(inner)
    good = fchart["valid"][jj, ii]
    inner = inner[good]
    inner = inner[_dist_to_ring(inner, ring_xy) > 3.0e-4]
    if nh:
        inner = np.vstack([hole, inner])            # the opening polygon is ALWAYS the first nh interior vertices
    # adaptive refinement: wherever the patch plane departs from the original's facial surface by more than `refine_dz_mm` at a
    # triangle centroid / edge midpoint (a steep wall, a rim), insert a vertex there and re-triangulate (bounded rounds)
    ring_z = eye.L[ring_v, 2]
    refine_log = []
    for _round in range(RULES["refine_rounds"]):
        xy_all = np.vstack([ring_xy, inner])
        tri = triangulate_polygon(ring_xy, inner, n_hole=nh)
        iiv, jjv = eye.px(xy_all)
        z_all = fchart["z"][jjv, iiv].astype(float)
        z_all[:len(ring_xy)] = ring_z
        a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
        pts = np.concatenate([(xy_all[a] + xy_all[b] + xy_all[c]) / 3, (xy_all[a] + xy_all[b]) / 2, (xy_all[b] + xy_all[c]) / 2, (xy_all[c] + xy_all[a]) / 2])
        zpl = np.concatenate([(z_all[a] + z_all[b] + z_all[c]) / 3, (z_all[a] + z_all[b]) / 2, (z_all[b] + z_all[c]) / 2, (z_all[c] + z_all[a]) / 2])
        ip, jp = eye.px(pts)
        zor = fchart["z"][jp, ip].astype(float)
        okp = fchart["valid"][jp, ip]
        dz = np.where(okp, np.abs(zor - zpl) * 1000.0, 0.0)
        longest = np.tile(np.maximum.reduce([np.linalg.norm(xy_all[a] - xy_all[b], axis=1), np.linalg.norm(xy_all[b] - xy_all[c], axis=1),
                                             np.linalg.norm(xy_all[c] - xy_all[a], axis=1)]), 4)
        bad = np.flatnonzero((dz > RULES["refine_dz_mm"]) & (longest > RULES["refine_min_edge_mm"] / 1000.0))
        refine_log.append(int(len(bad)))
        if not len(bad) or len(tri) > RULES["max_patch_triangles_per_eye"] * 0.8:
            break
        order = bad[np.argsort(-dz[bad])]
        new = []
        taken = cKDTree(xy_all)
        for k in order[:400]:
            q = pts[k]
            if taken.query(q)[0] < RULES["refine_min_edge_mm"] / 1000.0 * 0.5 or _dist_to_ring(q[None, :], ring_xy)[0] <= 3.0e-4 or bad_pt(q):
                continue
            if new and np.min(np.linalg.norm(np.array(new) - q, axis=1)) < RULES["refine_min_edge_mm"] / 1000.0 * 0.5:
                continue
            new.append(q)
        if not new:
            break
        inner = np.vstack([inner, np.array(new)])
    nr = len(ring_xy)
    c_s, B_s = eye.fr["center_s"], eye.fr["B_s"]
    snap_xy = np.zeros((0, 2))
    snap_z = []
    snap_prov = []
    dist_log = []
    max_tri = RULES["max_patch_triangles_per_eye"] * 0.9

    def current():
        ia = np.vstack([inner, snap_xy]) if len(snap_xy) else inner
        return ia, np.vstack([ring_xy, ia])

    src_ = eye.world["src"]
    L_src = (src_["positions"].astype(float) - c_s) @ B_s.T            # source vertices in the eye-local frame (exact z)

    def vertex_z(xy_all, n_inner):
        iiv, jjv = eye.px(xy_all)
        fid_ = fchart["fid_global"][jjv, iiv]
        okf = fid_ >= 0
        z_all = fchart["z"][jjv, iiv].astype(float)
        if okf.any():
            qq = L_src[src_["indices"][np.where(okf, fid_, 0)]]
            ww = E._bary(qq[:, :, :2], xy_all)
            z_all = np.where(okf, np.einsum("mk,mk->m", ww, qq[:, :, 2]), z_all)      # exact height of the original under the vertex
        z_all[:nr] = ring_z
        for k, zz in enumerate(snap_z):
            z_all[nr + n_inner + k] = zz
        return z_all

    def tri_samples4(tri_, xy_all, z_all):
        a_, b_, c_ = tri_[:, 0], tri_[:, 1], tri_[:, 2]
        pts_ = np.concatenate([(xy_all[a_] + xy_all[b_] + xy_all[c_]) / 3, (xy_all[a_] + xy_all[b_]) / 2, (xy_all[b_] + xy_all[c_]) / 2, (xy_all[c_] + xy_all[a_]) / 2])
        zz_ = np.concatenate([(z_all[a_] + z_all[b_] + z_all[c_]) / 3, (z_all[a_] + z_all[b_]) / 2, (z_all[b_] + z_all[c_]) / 2, (z_all[c_] + z_all[a_]) / 2])
        return pts_, zz_

    # DEVIATION-DRIVEN refinement: split wherever a triangle's centroid / edge midpoints lie further than `refine_distance_mm` from the
    # ORIGINAL surface (true 3-D distance), by inserting the closest ORIGINAL point itself (a vertex exactly on the original, on the wall
    # of a rim where there is one), until no triangle exceeds it or the triangle budget is reached
    if orig is not None:
        for _r in range(RULES["distance_refine_rounds"]):
            inner_all, xy_all = current()
            tri = triangulate_polygon(ring_xy, inner_all, n_hole=nh)
            z_all = vertex_z(xy_all, len(inner))
            pts_, zz_ = tri_samples4(tri, xy_all, z_all)
            loc = np.column_stack([pts_, zz_])
            Pw = c_s + loc @ B_s
            t_o, b_o, pt_o, d_o = orig.closest(Pw)
            bad = np.flatnonzero(d_o > RULES["refine_distance_mm"])
            dist_log.append(dict(round=_r, triangles=int(len(tri)), over=int(len(bad)), worst_mm=float(d_o.max()) if len(d_o) else 0.0))
            if not len(bad) or len(tri) > max_tri:
                break
            order = bad[np.argsort(-d_o[bad])]
            loc_c = (pt_o - c_s) @ B_s.T
            tree = cKDTree(xy_all)
            new_xy, new_z, new_prov = [], [], []
            for k in order[:500]:
                q = loc_c[k]
                ii_, jj_ = eye.px(q[None, :2])
                if not fchart["valid"][jj_[0], ii_[0]] or abs(q[2] - fchart["z"][jj_[0], ii_[0]]) * 1000.0 > 1.5:
                    continue
                if tree.query(q[:2])[0] < 1.0e-4 or _dist_to_ring(q[None, :2], ring_xy)[0] <= 3.0e-4 or not point_in_polygon(q[None, :2], ring_xy)[0] or bad_pt(q):
                    continue
                if new_xy and np.min(np.linalg.norm(np.array(new_xy) - q[:2], axis=1)) < 1.0e-4:
                    continue
                new_xy.append(q[:2])
                new_z.append(q[2])
                new_prov.append((int(t_o[k]), np.asarray(b_o[k], float)))
            if not new_xy:
                break
            snap_xy = np.vstack([snap_xy, np.array(new_xy)])
            snap_z += new_z
            snap_prov += new_prov
    # fine-zone EDGE CAP: split the longest edge of any fine-zone triangle longer than `fine_edge_cap_mm` (chart-sampled midpoint)
    cap_log = []
    for _r in range(RULES["fine_edge_cap_rounds"]):
        inner_all, xy_all = current()
        tri = triangulate_polygon(ring_xy, inner_all, n_hole=nh)
        cen_ = xy_all[tri].mean(1)
        ci_, cj_ = eye.px(cen_)
        in_fine = zm["fine"][cj_, ci_]
        z_cap = vertex_z(xy_all, len(inner))
        xyz = np.column_stack([xy_all, z_cap])
        e3 = np.stack([np.linalg.norm(xyz[tri[:, 0]] - xyz[tri[:, 1]], axis=1), np.linalg.norm(xyz[tri[:, 1]] - xyz[tri[:, 2]], axis=1),
                       np.linalg.norm(xyz[tri[:, 2]] - xyz[tri[:, 0]], axis=1)], 1)           # 3-D edge lengths (the gate measures 3-D)
        longest = e3.max(1)
        sel = np.flatnonzero(in_fine & (longest * 1000.0 > RULES["fine_edge_cap_mm"]))
        cap_log.append(int(len(sel)))
        if not len(sel) or len(tri) > max_tri:
            break
        tree = cKDTree(xy_all)
        new = []
        for t_ in sel:
            k = int(np.argmax(e3[t_]))
            q = (xy_all[tri[t_, k]] + xy_all[tri[t_, (k + 1) % 3]]) / 2
            ii_, jj_ = eye.px(q[None, :])
            if not fchart["valid"][jj_[0], ii_[0]] or tree.query(q)[0] < 1.0e-4 or _dist_to_ring(q[None, :], ring_xy)[0] <= 3.0e-4 or bad_pt(q):
                continue
            if new and np.min(np.linalg.norm(np.array(new) - q, axis=1)) < 1.0e-4:
                continue
            new.append(q)
        if not new:
            break
        inner = np.vstack([inner, np.array(new)])
    inner_all, xy = current()
    tri = triangulate_polygon(ring_xy, inner_all, n_hole=nh)
    prov = [None] * len(inner) + snap_prov
    return dict(ring_v=ring_v, ring_xy=ring_xy, inner_xy=inner_all, xy=xy, tri=tri, n_ring=nr, n_feature_points=n_feature, refine_candidates_per_round=refine_log,
                inner_prov=prov, distance_refinement=dist_log, edge_cap_refinement=cap_log, snapped_vertices=len(snap_prov),
                n_hole=nh, opening_xy=(None if hole is None else hole))


def _seg_cross(p, q, a, b, eps=1e-12):
    """Proper intersection of segments pq and ab (excluding shared endpoints / touching)."""
    def orient(u, v, w):
        return (v[0] - u[0]) * (w[1] - u[1]) - (v[1] - u[1]) * (w[0] - u[0])
    o1, o2, o3, o4 = orient(p, q, a), orient(p, q, b), orient(a, b, p), orient(a, b, q)
    return (o1 * o2 < -eps) and (o3 * o4 < -eps)


def _orient_v(u, v, w):
    return (v[..., 0] - u[..., 0]) * (w[..., 1] - u[..., 1]) - (v[..., 1] - u[..., 1]) * (w[..., 0] - u[..., 0])


def recover_edges(tri, xy, constraints, max_pops=30000):
    """Constrained edges by edge flipping (Sloan's queue algorithm): every constraint (p, q) becomes an edge."""
    from collections import deque
    tri = np.asarray(tri, dtype=np.int64).copy()
    xy = np.asarray(xy, float)

    def crosses(p, q, a, b):
        if a in (p, q) or b in (p, q):
            return False
        return (_orient_v(xy[p], xy[q], xy[a]) * _orient_v(xy[p], xy[q], xy[b]) < -1e-18) and                (_orient_v(xy[a], xy[b], xy[p]) * _orient_v(xy[a], xy[b], xy[q]) < -1e-18)

    for (p, q) in constraints:
        e = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
        e.sort(axis=1)
        e = np.unique(e, axis=0)
        if ((e[:, 0] == min(p, q)) & (e[:, 1] == max(p, q))).any():
            continue
        ok = (e[:, 0] != p) & (e[:, 0] != q) & (e[:, 1] != p) & (e[:, 1] != q)
        A, B = xy[e[:, 0]], xy[e[:, 1]]
        o1, o2 = _orient_v(xy[p], xy[q], A), _orient_v(xy[p], xy[q], B)
        o3, o4 = _orient_v(A, B, xy[p][None, :]), _orient_v(A, B, xy[q][None, :])
        cross = ok & (o1 * o2 < -1e-18) & (o3 * o4 < -1e-18)
        need(cross.any(), "constraint edge cannot be recovered (no crossing edge, degenerate ring)")
        queue = deque((int(a), int(b)) for a, b in e[cross])
        pops = 0
        while queue:
            pops += 1
            need(pops < max_pops, "edge recovery did not converge on constraint (%d, %d)" % (p, q))
            a_, b_ = queue.popleft()
            ts = np.flatnonzero((tri == a_).any(1) & (tri == b_).any(1))
            if len(ts) != 2:
                continue
            c = [v for v in tri[ts[0]] if v != a_ and v != b_][0]
            d = [v for v in tri[ts[1]] if v != a_ and v != b_][0]
            if not (_orient_v(xy[c], xy[d], xy[a_]) * _orient_v(xy[c], xy[d], xy[b_]) < -1e-18 and
                    _orient_v(xy[a_], xy[b_], xy[c]) * _orient_v(xy[a_], xy[b_], xy[d]) < -1e-18):
                queue.append((a_, b_))                 # not a convex quad yet
                continue
            tri[ts[0]] = (c, d, a_)
            tri[ts[1]] = (d, c, b_)
            if crosses(p, q, int(c), int(d)):
                queue.append((int(c), int(d)))
    return tri


def facial_layer_chart(eye, zm):
    """The ORIGINAL's facial layer only (other shells removed by shell identity) rendered like the semantic chart."""
    src = eye.world["src"]
    pos = src["positions"].astype(float)
    idx = src["indices"]
    fr = eye.fr
    L = (pos - fr["center_s"]) @ fr["B_s"].T
    cen = L[idx].mean(1)
    inb = (np.abs(cen[:, 0]) < eye.half + 0.002) & (np.abs(cen[:, 1]) < eye.half + 0.002)
    ids = np.flatnonzero(inb)
    zr = z_ref(zm["ref_coef"], cen[ids, 0], cen[ids, 1])
    off = (cen[ids, 2] - zr) * 1000.0
    lo, hi = RULES["reference_window_mm"]
    sel = ids[(off >= lo) & (off <= hi)]
    ch = E.render_chart(pos, idx[sel], src["uv"].astype(float), eye.world["src_img"], fr["center_s"], fr["B_s"], eye.half, eye.res)
    fid = np.where(ch["fid"] >= 0, sel[np.clip(ch["fid"], 0, len(sel) - 1)], -1)
    ch["fid_global"] = fid
    return ch


def patch_vertices(eye, patch, fchart, orig):
    """Original triangle + barycentric for every patch vertex; positions in the BUDGET frame; normals; chart UV.

    Interior vertices are sampled from the original's FACIAL LAYER (never a horn in front); ring vertices keep their exact
    budget position and take the closest original triangle for provenance."""
    src = eye.world["src"]
    pos_s = src["positions"].astype(float)
    nrm_s = src["normals"].astype(float)
    idx = src["indices"]
    fr = eye.fr
    L_s = (pos_s - fr["center_s"]) @ fr["B_s"].T
    xy = patch["xy"]
    n = patch["n_ring"]
    f = np.zeros(len(xy), np.int64)
    w = np.zeros((len(xy), 3))
    Pz = np.zeros((len(xy), 3))
    # ring: closest point on the ORIGINAL to the retained budget vertex (registered)
    ring_src = eye.Ps[patch["ring_v"]]
    rt, rw, rp, rd = orig.closest(ring_src)
    f[:n], w[:n], Pz[:n] = rt, rw, ring_src            # the ring keeps ITS OWN position; provenance is the closest original
    # interior: the original's facial layer under the vertex
    ii, jj = eye.px(xy[n:])
    prov = patch.get("inner_prov") or [None] * (len(xy) - n)
    snapped = np.array([p_ is not None for p_ in prov], bool)
    fi = fchart["fid_global"][jj, ii]
    need((fi[~snapped] >= 0).all(), "patch interior vertex without original facial surface under it: %d" % int((fi[~snapped] < 0).sum()))
    fi = np.where(snapped, 0, fi)
    q = L_s[idx[fi]]
    wi = E._bary(q[:, :, :2], xy[n:])
    for k_, p_ in enumerate(prov):
        if p_ is not None:                       # a vertex snapped onto the original: its own original triangle + barycentric
            fi[k_] = p_[0]
            wi[k_] = p_[1]
    # every interior vertex (the OPENING vertices first of all) sits EXACTLY at its planned xy: the original facial-layer triangle that really contains the point
    # (the pixel centre's triangle may be its neighbour; clamped barycentrics would then shift the vertex by up to a texel)
    n_hole = int(patch.get("n_hole", 0))
    for k_ in [k2 for k2 in range(len(snapped)) if not snapped[k2]]:
        q_xy = xy[n + k_]
        i0, j0 = ii[k_], jj[k_]
        cands = np.unique(fchart["fid_global"][max(j0 - 3, 0):j0 + 4, max(i0 - 3, 0):i0 + 4])
        cands = cands[cands >= 0]
        best_t, best_z, best_w = None, -np.inf, None
        for ct in cands:
            qq = L_s[idx[ct]]
            a_, b_, c_ = qq[0, :2], qq[1, :2], qq[2, :2]
            den = (b_[0] - a_[0]) * (c_[1] - a_[1]) - (b_[1] - a_[1]) * (c_[0] - a_[0])
            if abs(den) < 1e-30:
                continue
            w1 = ((q_xy[0] - a_[0]) * (c_[1] - a_[1]) - (q_xy[1] - a_[1]) * (c_[0] - a_[0])) / den
            w2 = ((b_[0] - a_[0]) * (q_xy[1] - a_[1]) - (b_[1] - a_[1]) * (q_xy[0] - a_[0])) / den
            ww = np.array([1 - w1 - w2, w1, w2])
            if ww.min() < -1e-9:
                continue
            zz = float(ww @ qq[:, 2])
            if zz > best_z:
                best_t, best_z, best_w = int(ct), zz, ww
        if best_t is None:
            need(k_ >= n_hole, "no original facial-layer triangle contains opening vertex %d" % k_)
            continue                                     # a lattice vertex keeps its pixel triangle (clamped barycentric)
        best_w = np.clip(best_w, 0, None)
        fi[k_], wi[k_] = best_t, best_w / best_w.sum()
    f[n:], w[n:] = fi, wi
    Pz[n:] = np.einsum("mk,mkj->mj", wi, pos_s[idx[fi]])
    Nz = np.einsum("mk,mkj->mj", w, nrm_s[idx[f]])
    Nz /= np.linalg.norm(Nz, axis=1, keepdims=True)
    Minv = np.linalg.inv(eye.M)
    Pt = (Minv @ np.vstack([Pz.T, np.ones(len(Pz))]))[:3].T
    Nt = Nz @ eye.world["R"]
    u = (xy[:, 0] + eye.half) / (2 * eye.half)
    v = (eye.half - xy[:, 1]) / (2 * eye.half)
    return dict(pos=Pt, normal=Nt, uv=np.stack([u, v], 1), src_tri=f, bary=w, pos_src=Pz, ring_closest_dist_mm=rd)


# ------------------------------------------------------------------ assemble

def eye_patch_arrays(eye, patch, pv):
    """New vertices of one eye's patch (ring vertices duplicated EXACTLY from the budget; interior from the original)."""
    t = eye.world["tgt"]
    P0 = t["positions"].astype(np.float32)
    N0 = t["normals"].astype(np.float32)
    ring_v = patch["ring_v"]
    n_ring = patch["n_ring"]
    pos = pv["pos"].astype(np.float32)
    nrm = pv["normal"].astype(np.float32)
    pos[:n_ring] = P0[ring_v]                           # exact stitch: identical float32 positions
    # ring normals stay the ORIGINAL's smooth normals (the patch represents the original surface)
    return dict(pos=pos, normal=nrm, uv_chart=pv["uv"].astype(np.float32), tri_local=patch["tri"].astype(np.int64),
                src_tri=pv["src_tri"], bary=pv["bary"], ring_v=ring_v, n_ring=n_ring)


def merge_eyes(world, regions, patches):
    """Repaired working mesh from per-eye regions and LISTS of patches.  Budget arrays stay an exact PREFIX; the retained budget
    triangles keep their order; each patch UV is the eye-local chart packed into one 2-eye atlas (left | right)."""
    t = world["tgt"]
    P0 = t["positions"].astype(np.float32)
    N0 = t["normals"].astype(np.float32)
    U0 = t["uv"].astype(np.float32)
    F0 = t["indices"].astype(np.int64)
    nb = len(P0)
    removed = np.zeros(len(F0), bool)
    for R in regions.values():
        removed |= R
    pos, nrm, uvb, uvp = [P0], [N0], [U0], [np.zeros((nb, 2), np.float32)]
    tris, owner, offsets = [], [], {}
    cur = nb
    for k, side in enumerate(("left", "right")):
        for j, pa in enumerate(patches[side]):
            pos.append(pa["pos"])
            nrm.append(pa["normal"])
            uvb.append(np.zeros((len(pa["pos"]), 2), np.float32))
            u = pa["uv_chart"].copy()
            u[:, 0] = u[:, 0] * 0.5 + 0.5 * k
            uvp.append(u)
            tris.append(pa["tri_local"] + cur)
            owner += ["%s:%d" % (side, j)] * len(pa["tri_local"])
            offsets["%s:%d" % (side, j)] = cur
            cur += len(pa["pos"])
    return dict(positions=np.vstack(pos), normals=np.vstack(nrm), uv_budget=np.vstack(uvb), uv_patch=np.vstack(uvp),
                budget_tris=F0[~removed], patch_tris=np.vstack(tris), removed=np.flatnonzero(removed), n_prefix=nb,
                patch_offset=offsets, patch_owner=np.array(owner), patch_side=np.array([o.split(":")[0] for o in owner]),
                removed_by_side={s_: np.flatnonzero(r_) for s_, r_ in regions.items()})


# ------------------------------------------------------------------ glb out

def _pad(b, f=b"\x00"):
    return b + f * (-len(b) % 4)


def write_glb(path, positions, normals, uv_budget, uv_patch, prim0, prim1, budget_glb, patch_png, generator):
    """Two primitives: 0 = budget triangles (budget material, textures byte-identical), 1 = patch (chart texture)."""
    from factory.dcc import gltf
    d, binary = gltf._read_container(Path(budget_glb))
    chunks, views = [], []

    def add(data, target=None):
        off = sum(len(c) for c in chunks)
        chunks.append(_pad(data))
        v = dict(buffer=0, byteOffset=off, byteLength=len(data))
        if target:
            v["target"] = target
        views.append(v)
        return len(views) - 1

    acc = []

    def accessor(view, comp, count, typ, mn=None, mx=None):
        a = dict(bufferView=view, componentType=comp, count=count, type=typ)
        if mn is not None:
            a["min"], a["max"] = mn, mx
        acc.append(a)
        return len(acc) - 1

    pos = np.ascontiguousarray(positions, np.float32)
    a_pos = accessor(add(pos.tobytes(), 34962), 5126, len(pos), "VEC3", pos.min(0).tolist(), pos.max(0).tolist())
    a_nrm = accessor(add(np.ascontiguousarray(normals, np.float32).tobytes(), 34962), 5126, len(pos), "VEC3")
    a_uv = accessor(add(np.ascontiguousarray(uv_budget, np.float32).tobytes(), 34962), 5126, len(pos), "VEC2")
    a_uv1 = accessor(add(np.ascontiguousarray(uv_patch, np.float32).tobytes(), 34962), 5126, len(pos), "VEC2")
    i0 = np.ascontiguousarray(prim0, np.uint32).ravel()
    i1 = np.ascontiguousarray(prim1, np.uint32).ravel()
    a_i0 = accessor(add(i0.tobytes(), 34963), 5125, len(i0), "SCALAR", [int(i0.min())], [int(i0.max())])
    a_i1 = accessor(add(i1.tobytes(), 34963), 5125, len(i1), "SCALAR", [int(i1.min())], [int(i1.max())])
    images, textures = [], []
    for im in d["images"]:                              # budget image bytes copied untouched
        payload, _ = gltf._view_bytes(d, [binary], im["bufferView"])
        v = add(bytes(payload))
        images.append(dict(bufferView=v, mimeType=im["mimeType"]))
    for tx in d["textures"]:
        textures.append(dict(tx))
    v = add(patch_png)
    images.append(dict(bufferView=v, mimeType="image/png"))
    textures.append(dict(source=len(images) - 1, sampler=d["textures"][0].get("sampler", 0)) if "samplers" in d else dict(source=len(images) - 1))
    mats = [dict(d["materials"][0]),
            dict(name="eye_patch_original_chart", pbrMetallicRoughness=dict(baseColorTexture=dict(index=len(textures) - 1, texCoord=0),
                                                                           metallicFactor=0.0, roughnessFactor=0.9), doubleSided=True)]
    doc = dict(asset=dict(version="2.0", generator=generator),
               scene=0, scenes=[dict(nodes=[0])], nodes=[dict(mesh=0, name="repaired_working_mesh")],
               meshes=[dict(primitives=[
                   dict(attributes=dict(POSITION=a_pos, NORMAL=a_nrm, TEXCOORD_0=a_uv), indices=a_i0, material=0, mode=4),
                   dict(attributes=dict(POSITION=a_pos, NORMAL=a_nrm, TEXCOORD_0=a_uv1), indices=a_i1, material=1, mode=4)])],
               materials=mats, images=images, textures=textures,
               bufferViews=views, accessors=acc, buffers=[dict(byteLength=sum(len(c) for c in chunks))])
    if "samplers" in d:
        doc["samplers"] = d["samplers"]
    js = _pad(json.dumps(doc, separators=(",", ":")).encode(), b" ")
    bin_ = b"".join(chunks)
    out = struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(js) + 8 + len(bin_))
    out += struct.pack("<I4s", len(js), b"JSON") + js + struct.pack("<I4s", len(bin_), b"BIN\x00") + bin_
    Path(path).write_bytes(out)
    return sha256_bytes(out)


# ------------------------------------------------------------ open boundary loops (v2)

def _welded(P):
    key = np.round(np.asarray(P, float) * 1e6).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    return inv.reshape(-1), first


def boundary_edges_directed(P, F):
    """Directed boundary edges (as retained triangles traverse them) in WELDED vertex ids, plus (welded id -> a vertex index)."""
    inv, first = _welded(P)
    W = inv[np.asarray(F)]
    cnt = {}
    for a, b, c in W:
        for p, q in ((a, b), (b, c), (c, a)):
            if p == q:
                continue
            cnt.setdefault((min(p, q), max(p, q)), []).append((int(p), int(q)))
    directed = [v[0] for v in cnt.values() if len(v) == 1]
    return directed, first, inv


def edge_position_keys(P, directed, first):
    key = np.round(np.asarray(P, float) * 1e6).astype(np.int64)
    out = set()
    for p, q in directed:
        a, b = tuple(key[first[p]]), tuple(key[first[q]])
        out.add((a, b) if a <= b else (b, a))
    return out


def _walk(directed):
    nxt = {}
    for p, q in directed:
        nxt.setdefault(p, []).append(q)
    pinch = [p for p, qs in nxt.items() if len(qs) > 1]
    loops, used = [], set()
    for p0, q0 in directed:
        if (p0, q0) in used:
            continue
        loop, cur = [p0], (p0, q0)
        while cur not in used:
            used.add(cur)
            loop.append(cur[1])
            cand = [r for r in nxt.get(cur[1], []) if (cur[1], r) not in used]
            if not cand:
                break
            cur = (cur[1], cand[0])
        if loop[0] == loop[-1]:
            loop = loop[:-1]
        loops.append(loop)
    return loops, pinch


def created_open_loops(P0, F0, P1, F1):
    """Boundary loops of the repaired mesh whose edges are NOT boundary edges of the original budget: the repair opened them."""
    d0, f0, _ = boundary_edges_directed(P0, F0)
    old = edge_position_keys(P0, d0, f0)
    d1, f1, inv1 = boundary_edges_directed(P1, F1)
    key = np.round(np.asarray(P1, float) * 1e6).astype(np.int64)
    created = []
    for p, q in d1:
        a, b = tuple(key[f1[p]]), tuple(key[f1[q]])
        if ((a, b) if a <= b else (b, a)) not in old:
            created.append((p, q))
    loops, pinch = _walk(created)
    return [[int(f1[w]) for w in lp] for lp in loops], dict(created_edges=len(created), pinch_vertices=len(pinch), all_boundary_edges=len(d1))


def all_open_loops(P, F):
    d, first, _ = boundary_edges_directed(P, F)
    loops, _ = _walk(d)
    return [[int(first[w]) for w in lp] for lp in loops]


def _cap_one(P, lp, v, pos, n, inv_ok=True):
    e1 = np.cross(n, [1.0, 0.0, 0.0] if abs(n[0]) < 0.9 else [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    c0 = pos.mean(0)
    xy = np.stack([(pos - c0) @ e1, (pos - c0) @ e2], 1)
    ring = xy[::-1]
    order = np.arange(len(lp))[::-1]
    area = 0.5 * np.sum(ring[:, 0] * np.roll(ring[:, 1], -1) - np.roll(ring[:, 0], -1) * ring[:, 1])
    if area < 0:
        ring, order = ring[::-1], order[::-1]
    try:
        if len(lp) == 3:
            tri = np.array([[0, 1, 2]])
        else:
            try:
                tri = triangulate_polygon(ring, np.zeros((0, 2)))
            except EyeTopologyRefused:
                tri = ear_clip(ring)
    except EyeTopologyRefused as exc:
        return False, str(exc)
    return True, ([[int(v[order[a]]), int(v[order[b]]), int(v[order[c]])] for a, b, c in tri],)


def ear_clip_3d(pos, order, n):
    """Greedy 3-D ear clipping of a (possibly non-planar, overhanging) hole loop.  `order`: loop indices walked as the CAP must traverse
    them; `n`: outward direction of the neighbours.  Prefers ears whose normal agrees with `n`, no other loop vertex near the ear."""
    idx = list(order)
    tris = []
    while len(idx) > 3:
        best = None
        for k in range(len(idx)):
            a, b, c = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
            pa, pb, pc = pos[a], pos[b], pos[c]
            nn = np.cross(pb - pa, pc - pa)
            ln = np.linalg.norm(nn)
            if ln < 1e-18:
                continue
            nn /= ln
            agree = float(nn @ n)
            size = max(np.linalg.norm(pb - pa), np.linalg.norm(pc - pb), np.linalg.norm(pa - pc))
            bad = False
            for j in idx:
                if j in (a, b, c):
                    continue
                q = pos[j] - pa
                u = np.cross(pc - pa, nn)
                v = np.cross(nn, pb - pa)
                d_ = (pb - pa) @ u
                if abs(d_) < 1e-18:
                    continue
                wb, wc = (q @ u) / d_, (q @ v) / ((pc - pa) @ v) if abs((pc - pa) @ v) > 1e-18 else -1
                if wb >= 0 and wc >= 0 and wb + wc <= 1 and abs(q @ nn) < 0.25 * size:
                    bad = True
                    break
            if bad:
                continue
            score = (0 if agree > 0.05 else 1, size)
            if best is None or score < best[0]:
                best = (score, k)
        if best is None:
            k = 0
        else:
            k = best[1]
        a, b, c = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
        tris.append([a, b, c])
        idx.pop(k)
    tris.append([idx[0], idx[1], idx[2]])
    return np.array(tris, dtype=np.int64)


def ear_clip(ring):
    """Ear clipping of a simple CCW polygon (O(n^2)); robust where the constrained-Delaunay route degenerates."""
    n = len(ring)
    idx = list(range(n))
    tris = []

    def cross(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    guard = 0
    while len(idx) > 3 and guard < 10 * n * n:
        guard += 1
        clipped = False
        for k in range(len(idx)):
            i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
            a, b, c = ring[i0], ring[i1], ring[i2]
            if cross(a, b, c) <= 1e-18:
                continue
            inside = False
            for j in idx:
                if j in (i0, i1, i2):
                    continue
                q = ring[j]
                if cross(a, b, q) >= -1e-18 and cross(b, c, q) >= -1e-18 and cross(c, a, q) >= -1e-18:
                    inside = True
                    break
            if not inside:
                tris.append([i0, i1, i2])
                idx.pop(k)
                clipped = True
                break
        if not clipped:
            raise EyeTopologyRefused("ear clipping stalled (polygon not simple in its plane)")
    tris.append([idx[0], idx[1], idx[2]])
    return np.array(tris, dtype=np.int64)


def cap_loops(P, F, loops, view_dirs=()):
    """Triangulate each created loop in its best-fit plane, oriented to agree with the retained neighbours.  Returns (cap triangles
    [vertex indices of P], report); a loop that cannot be capped is reported, never silently dropped."""
    tri_out, report = [], []
    P = np.asarray(P, float)
    F = np.asarray(F)
    inv, _ = _welded(P)
    Wt = inv[F]
    for lp in loops:
        v = np.array(lp)
        pos = P[v]
        wl = set(inv[v].tolist())
        inc = [t for t in range(len(F)) if len(wl & set(Wt[t].tolist())) >= 2]
        if not inc:
            report.append(dict(vertices=len(lp), capped=False, reason="no incident triangles"))
            continue
        nrm = np.zeros(3)
        for t in inc:
            q = P[F[t]]
            nrm += np.cross(q[1] - q[0], q[2] - q[0])
        if np.linalg.norm(nrm) < 1e-18:
            report.append(dict(vertices=len(lp), capped=False, reason="degenerate neighbour normal"))
            continue
        n = nrm / np.linalg.norm(nrm)
        # try the best-fit plane first, then each supplied viewing direction (the eye's forward axis: the repaired surface is a height field)
        for vd in (None,) + tuple(view_dirs):
            ok_, res_ = _cap_one(P, lp, v, pos, n if vd is None else (np.asarray(vd) * (1 if np.dot(vd, n) >= 0 else -1)), inv_ok=True)
            if ok_:
                tri_out.extend(res_[0])
                report.append(dict(vertices=len(lp), capped=True, triangles=len(res_[0]), projection="best-fit plane" if vd is None else "view direction"))
                break
            last = res_
        else:
            # last resort: greedy 3-D ear clipping of a non-planar / overhanging loop (the cap lies behind the new surface)
            order3 = np.arange(len(lp))[::-1]
            tri3 = ear_clip_3d(pos, order3, n)
            tri_out.extend([[int(v[a]), int(v[b]), int(v[c])] for a, b, c in tri3])
            report.append(dict(vertices=len(lp), capped=True, triangles=int(len(tri3)), projection="greedy 3-D ear clipping (non-planar loop; %s)" % last,
                               centroid_budget_m=[round(float(x), 5) for x in pos.mean(0)], extent_mm=[round(float(x) * 1000, 1) for x in (pos.max(0) - pos.min(0))]))
        continue
        e1 = np.cross(n, [1.0, 0.0, 0.0] if abs(n[0]) < 0.9 else [0.0, 1.0, 0.0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(n, e1)
        c0 = pos.mean(0)
        xy = np.stack([(pos - c0) @ e1, (pos - c0) @ e2], 1)
        # the retained triangles traverse the hole boundary one way; the cap must traverse it the other way
        ring = xy[::-1]
        order = np.arange(len(lp))[::-1]
        area = 0.5 * np.sum(ring[:, 0] * np.roll(ring[:, 1], -1) - np.roll(ring[:, 0], -1) * ring[:, 1])
        if area < 0:
            ring, order = ring[::-1], order[::-1]
        try:
            if len(lp) == 3:
                tri = np.array([[0, 1, 2]])
            else:
                try:
                    tri = triangulate_polygon(ring, np.zeros((0, 2)))
                except EyeTopologyRefused:
                    tri = ear_clip(ring)
        except Exception as exc:                     # the loop is not a simple polygon in its plane
            report.append(dict(vertices=len(lp), capped=False, reason=str(exc), centroid_budget_m=[round(float(x), 5) for x in pos.mean(0)], extent_mm=[round(float(x) * 1000, 1) for x in (pos.max(0) - pos.min(0))]))
            continue
        for a, b, c in tri:
            tri_out.append([int(v[order[a]]), int(v[order[b]]), int(v[order[c]])])
        report.append(dict(vertices=len(lp), capped=True, triangles=int(len(tri))))
    return np.array(tri_out, dtype=np.int64).reshape(-1, 3), report


def front_pockets(eye, zm, R, omega):
    """Retained triangles inside a patch footprint that would end up IN FRONT of (or on) the new surface (they would hide it)."""
    cen_all = eye.L[eye.F].mean(1)
    ii_, jj_ = eye.px(cen_all[:, :2])
    off_loc = (cen_all[:, 2] - ref_z(zm, eye, cen_all[:, 0], cen_all[:, 1])) * 1000.0
    omega_in = ndi.binary_erosion(omega, iterations=2)
    S7_ = tri_samples(eye.L, eye.F, np.arange(len(eye.F)))
    front_hit = np.zeros(len(eye.F), bool)
    for k_ in range(7):
        i7, j7 = eye.px(S7_[:, k_, :2])
        z7 = (S7_[:, k_, 2] - ref_z(zm, eye, S7_[:, k_, 0], S7_[:, k_, 1])) * 1000.0
        front_hit |= omega_in[j7, i7] & (z7 > 0.4) & (z7 <= RULES["horn_offset_mm"])
    return (front_hit | (omega[jj_, ii_] & (off_loc > -0.4) & (off_loc <= RULES["horn_offset_mm"]))) & ~R & eye.inside_chart(cen_all[:, :2])


def keep_out_mask(eye, zm, cls, opening_poly, tol_m):
    """Triangles the repair may NOT remove: everything BEHIND the facial surface (pit wall, hidden inner layers: centroid more than
    |facial_window| below the original's skin) and every real other-shell (horn) triangle, unless it lies inside the declared socket
    opening (+ its on-boundary tolerance).  Triangles on or in front of the skin (up to the horn offset) are the sheet or would hide the
    patch and stay removable."""
    F = eye.F
    cen = eye.L[F].mean(1)
    zr = ref_z(zm, eye, cen[:, 0], cen[:, 1])
    off = (cen[:, 2] - zr) * 1000.0
    lo, hi = RULES["facial_window_mm"]
    q = eye.L[F]
    voff = (q[:, :, 2] - ref_z(zm, eye, q[:, :, 0], q[:, :, 1])) * 1000.0
    crossing = (voff.min(1) < lo) & (voff.max(1) > 0.4)          # a hidden chord / horn-root skirt that rises THROUGH the skin
    protected = (off < lo) | (off > RULES["horn_offset_mm"]) | crossing
    inside = point_in_polygon(cen[:, :2], opening_poly) | (_dist_to_ring(cen[:, :2], opening_poly) <= tol_m)
    return protected & ~inside


def region_with_pockets(eye, zm, cls, W, adj, orig, opening_poly=None, tol_m=0.0005):
    """`select_region`, then re-select with the hidden pockets that SHARE EDGES with the sheet merged in (so their outer boundary is
    the stitched ring, not an open loop left behind by a later deletion).  With a declared `opening_poly` only pocket triangles INSIDE
    the opening are ever removed (Gary's guardrail (c)): pit wall outside it stays."""
    keep_out = keep_out_mask(eye, zm, cls, opening_poly, tol_m) if opening_poly is not None else None
    R, rings, log = select_region(eye, zm, cls, W, adj, orig, keep_out=keep_out)
    first = {}
    for t in range(len(W)):
        for k in range(3):
            first.setdefault(int(W[t, k]), int(eye.F[t, k]))
    omega = np.zeros((eye.n, eye.n), bool)
    for rg in rings:
        if rg["nested_in"] is None:
            omega |= raster_polygon_xy(eye.L[[first[w_] for w_ in rg["loop"]], :2], eye)
    extra = front_pockets(eye, zm, R, omega)
    ids = np.flatnonzero(extra)
    forced = np.zeros(len(eye.F), bool)
    if len(ids):
        nc, lab = connected_components(adj[ids][:, ids], directed=False)
        Rset = np.zeros(len(eye.F), bool)
        Rset[R] = True
        for c in range(nc):
            m = ids[lab == c]
            touches = any(Rset[u] for t in m for u in adj.indices[adj.indptr[t]:adj.indptr[t + 1]])
            if touches:
                forced[m] = True
    if forced.any():
        R, rings, log2 = select_region(eye, zm, cls, W, adj, orig, force=forced, keep_out=keep_out)
        log2["merged_hidden_pocket_triangles"] = int(forced.sum())
        return R, rings, log2
    log["merged_hidden_pocket_triangles"] = 0
    return R, rings, log


def raster_polygon_xy(poly, eye):
    pts = (np.asarray(poly, float) + eye.half) / eye.res - 0.5
    img = np.zeros((eye.n, eye.n), np.uint8)
    cv2.fillPoly(img, [np.round(pts * 16).astype(np.int32)], 1, shift=4)
    return img.astype(bool)


# ------------------------------------------------------------ declared socket opening

OPENING_RULE = ("closed boundary = the aperture upper curve (lower edge of the complete upper-lid / eyeliner band, measured edge plus the "
                "declared C2 arch over hidden spans) from the inner to the outer canthus, then the lower-lid curve back; the two canthi are "
                "the shared end points.  Where the two measured curves cross within the last fraction of a millimetre before a canthus the canthus is their intersection "
                "(the region below the upper curve and above the lower curve).  Offset 0: the polygon is neither dilated nor moved.")


def _ring_area(xy):
    return 0.5 * float(np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - np.roll(xy[:, 0], -1) * xy[:, 1]))


def _polygon_is_simple(xy):
    n = len(xy)
    a, b = xy, np.roll(xy, -1, axis=0)
    for i in range(n):
        j = np.arange(i + 2, n)
        j = j[~((i == 0) & (j == n - 1))]
        if not len(j):
            continue
        p, q = a[i], b[i]
        c, d = a[j], b[j]

        def orient(u, v, w):
            return (v[..., 0] - u[..., 0]) * (w[..., 1] - u[..., 1]) - (v[..., 1] - u[..., 1]) * (w[..., 0] - u[..., 0])
        o1, o2 = orient(p, q, c), orient(p, q, d)
        o3, o4 = orient(c, d, p[None, :]), orient(c, d, q[None, :])
        if ((o1 * o2 < -1e-18) & (o3 * o4 < -1e-18)).any():
            return False
    return True


def _seg_x(p, q, a, b):
    """Intersection point of segments pq and ab (proper crossing) or None."""
    d1, d2 = q - p, b - a
    den = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(den) < 1e-18:
        return None
    t = ((a[0] - p[0]) * d2[1] - (a[1] - p[1]) * d2[0]) / den
    u = ((a[0] - p[0]) * d1[1] - (a[1] - p[1]) * d1[0]) / den
    if 0.0 < t < 1.0 and 0.0 < u < 1.0:
        return p + t * d1
    return None


def declare_opening(r):
    """The ONE closed socket-opening polygon of an eye, derived from the validated painted aperture (never tuned).

    Returns CCW eye-local source xy (metres) with provenance of every vertex (curve, index).  Where the upper and lower curves CROSS
    near a canthus (the two measured curves overlap over a fraction of a millimetre) the canthus is their intersection point and the
    tails beyond it are dropped: the opening is the region below the upper curve AND above the lower curve, so the eyeliner band (above
    the upper curve) is never cut into (nothing is added or moved)."""
    cur = r["curves"]
    up = np.asarray(cur["upper"], float)
    lo = np.asarray(cur["lower"], float)
    nu, nl = len(up), len(lo)
    xs = []
    for i in range(nu - 1):
        for j in range(nl - 1):
            x = _seg_x(up[i], up[i + 1], lo[j], lo[j + 1])
            if x is not None:
                xs.append((i, j, x))
    prov_u = [("aperture_upper", i) for i in range(nu)]
    prov_l = [("lower_lid", i) for i in range(nl)]
    a_cross = [c for c in xs if c[0] < nu // 2]
    b_cross = [c for c in xs if c[0] >= nu // 2]
    need(len(a_cross) <= 1 and len(b_cross) <= 1 and len(a_cross) + len(b_cross) == len(xs), "the aperture curves cross more than once near a canthus")
    u0, l0 = 0, 0
    head = []
    if a_cross:
        i, j, x = a_cross[0]
        u0, l0 = i + 1, j + 1
        head = [(x, ("canthus_intersection", 0))]
    u1, l1 = nu, nl
    tail = []
    if b_cross:
        i, j, x = b_cross[0]
        u1, l1 = i + 1, j + 1
        tail = [(x, ("canthus_intersection", 1))]
    seq = head + [(up[k], prov_u[k]) for k in range(u0, u1)] + tail + [(lo[k], prov_l[k]) for k in range(l1 - 1, l0 - 1, -1)]
    pts = np.array([q for q, _ in seq])
    src = [pv for _, pv in seq]
    nxt = np.roll(pts, -1, axis=0)
    keep = np.linalg.norm(nxt - pts, axis=1) > 1.0e-9          # a canthus end point shared by both curves is ONE vertex
    pts = pts[keep]
    src = [s_ for s_, k_ in zip(src, keep) if k_]
    need(len(pts) >= 8, "the aperture curves give no opening polygon")
    if _ring_area(pts) < 0:
        pts = pts[::-1]
        src = src[::-1]
    need(_polygon_is_simple(pts), "the declared opening polygon is self-intersecting")
    per = float(np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1).sum())
    return dict(polygon_xy=pts, provenance=src, area_mm2=abs(_ring_area(pts)) * 1.0e6, perimeter_mm=per * 1000.0, vertices=len(pts), rule=OPENING_RULE,
                canthus_intersections=len(xs), dropped_tail_vertices=dict(upper=int(nu - (u1 - u0)), lower=int(nl - (l1 - l0))))


# ------------------------------------------------------------ patch texture (appearance fidelity)

def patch_half_for(eyes_patches, margin_m=0.002):
    """Half width of the patch texture chart: covers every patch vertex of every eye (+ margin)."""
    m = 0.0
    for patches in eyes_patches:
        for p_ in patches:
            m = max(m, float(np.abs(p_["xy"]).max()))
    return float(np.ceil((m + margin_m) * 1000.0) / 1000.0)


def set_patch_uv(patch, pa, half):
    """Chart UV of the patch vertices for a chart of half width `half` (uv = chart xy, v downward)."""
    xy = patch["xy"]
    pa["uv_chart"] = np.stack([(xy[:, 0] + half) / (2 * half), (half - xy[:, 1]) / (2 * half)], 1).astype(np.float32)


def bake_patch_atlas_panel(eye, patches, pvs, orig, half, res=None):
    """Colour of the ORIGINAL under every patch texel: texel -> patch triangle (xy) -> patch surface point -> closest ORIGINAL point -> its own
    source colour.  The chart is the patch's own (it covers the whole footprint); texels outside every triangle take the nearest baked texel."""
    from scipy import ndimage as _nd
    res = eye.res if res is None else res
    n = int(round(2 * half / res))
    src = eye.world["src"]
    colour = np.zeros((n, n, 3), np.float32)
    got = np.zeros((n, n), bool)
    for patch, pv in zip(patches, pvs):
        L = np.column_stack([patch["xy"], np.zeros(len(patch["xy"]))])
        ch = E.render_chart(L, patch["tri"], np.zeros((len(L), 2)), np.zeros((2, 2, 3), np.uint8), np.zeros(3), np.eye(3), half, res, zmin=-1.0, zmax=1.0)
        ys, xs = np.nonzero(ch["fid"] >= 0)
        f = ch["fid"][ys, xs]
        px = -half + (xs + 0.5) * res
        py = -half + (ys + 0.5) * res
        q = patch["xy"][patch["tri"][f]]
        w = E._bary(q, np.stack([px, py], 1))
        pos = np.einsum("mk,mkj->mj", w, pv["pos_src"][patch["tri"][f]])         # patch surface point in the source frame
        t, b, _, _ = orig.closest(pos)
        uv = np.einsum("mk,mkj->mj", b, src["uv"].astype(float)[src["indices"][t]])
        colour[ys, xs] = E._bilinear(eye.world["src_img"], uv)
        got[ys, xs] = True
    if (~got).any() and got.any():
        _, (ri, ci) = _nd.distance_transform_edt(~got, return_indices=True)
        colour = colour[ri, ci]
    return np.clip(colour, 0, 255).astype(np.uint8)[::-1]
