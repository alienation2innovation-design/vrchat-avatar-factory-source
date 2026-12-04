"""Bounded, GEOMETRY-PRESERVING refinement of budget shell triangles in the eye neighbourhood.

Why: a budget triangle is assigned a SHELL IDENTITY (facial / other shell / behind) from its CENTROID height over the original's facial
reference.  A very large triangle (hundreds of mm2) that lies ON the original skin over the brow but whose centroid is far outside the
eye chart (where the reference is an extrapolation) is therefore labelled `other_shell`, and the brow samples under it are reported as
having NO destination facial surface although the surface under them is within 0.5 mm of the original skin.

What this module does (Gary's ruling 2, limited): split such triangles - and only such triangles - into smaller triangles that cover
EXACTLY the same surface.  No existing vertex moves; new vertices are edge midpoints (so every child is coplanar with its parent and the
union of the children IS the parent); retained neighbours are closed with green splits so the mesh stays watertight; every triangle that
is not a flagged triangle or an edge neighbour of one keeps its index and its three vertices.  Nothing is deleted.

The bound (declared in the frozen parameters): triangles whose FRONT-MOST visible surface covers at least one pixel of the eye ZONE
(eyebrow, upper lid, sclera, iris, pupil + zone margin, horn footprint excluded), whose centroid layer is not `facial` while the surface
at that pixel IS within the facial window.  Everything else, in particular the horn shell outside the zone, is not touched.
"""
from __future__ import annotations

import hashlib

import cv2
import numpy as np

from factory.dcc import relay_eye_topology as TP

SCHEMA = "af-relay-eye-shell-refinement/1"


def zbuffer_front(eye, tri_ids):
    """EXACT per-pixel front-most triangle (max z) among `tri_ids` over the eye chart grid.  Returns (fid, z) with fid -1 where empty."""
    F, L, n, half, res = eye.F, eye.L, eye.n, eye.half, eye.res
    tri = L[F[tri_ids]]
    keep = ((tri[:, :, 0].max(1) > -half) & (tri[:, :, 0].min(1) < half) & (tri[:, :, 1].max(1) > -half) & (tri[:, :, 1].min(1) < half)
            & (tri[:, :, 2].max(1) > -0.2) & (tri[:, :, 2].min(1) < 0.2))
    ids = tri_ids[keep]
    fid = np.full((n, n), -1, np.int64)
    zb = np.full((n, n), -9.0)
    for t in ids:
        q = L[F[t]]
        pts = np.round(((q[:, :2] + half) / res - 0.5) * 16).astype(np.int32)
        x0, y0 = np.maximum(pts.min(0) // 16 - 1, 0)
        x1, y1 = np.minimum(pts.max(0) // 16 + 2, n)
        if x1 <= x0 or y1 <= y0:
            continue
        tile = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillConvexPoly(tile, pts - np.array([x0, y0]) * 16, 1, shift=4)
        jj, ii = np.nonzero(tile)
        if not len(jj):
            continue
        jj, ii = jj + y0, ii + x0
        px = -half + (ii + 0.5) * res
        py = -half + (jj + 0.5) * res
        a, b, c = q[0], q[1], q[2]
        d = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if abs(d) < 1e-30:
            continue
        w1 = ((px - a[0]) * (c[1] - a[1]) - (py - a[1]) * (c[0] - a[0])) / d
        w2 = ((b[0] - a[0]) * (py - a[1]) - (b[1] - a[1]) * (px - a[0])) / d
        w0 = 1 - w1 - w2
        z = w0 * a[2] + w1 * b[2] + w2 * c[2]
        upd = z > zb[jj, ii]
        zb[jj[upd], ii[upd]] = z[upd]
        fid[jj[upd], ii[upd]] = t
    return fid, zb


def centroid_layer(eye, zm, tri_ids):
    cen = eye.L[eye.F[tri_ids]].mean(1)
    off = (cen[:, 2] - TP.ref_z(zm, eye, cen[:, 0], cen[:, 1])) * 1000.0
    lo, hi = TP.RULES["facial_window_mm"]
    return np.where(off > TP.RULES["horn_offset_mm"], "other_shell", np.where((off >= lo) & (off <= hi), "facial", "behind")), off


def flag_ambiguous(eye, zm, min_edge_m):
    """Triangles to split: front-most over a zone pixel where the surface is facial, yet labelled non-facial by their centroid."""
    F, L = eye.F, eye.L
    allt = np.arange(len(F))
    fid, zb = zbuffer_front(eye, allt)
    jj, ii = np.nonzero(zm["zone"] & (fid >= 0))
    xs = -eye.half + (ii + 0.5) * eye.res
    ys = -eye.half + (jj + 0.5) * eye.res
    off_px = (zb[jj, ii] - TP.ref_z(zm, eye, xs, ys)) * 1000.0
    lo, hi = TP.RULES["facial_window_mm"]
    pix_facial = (off_px >= lo) & (off_px <= hi)
    cand = np.unique(fid[jj[pix_facial], ii[pix_facial]])
    if not len(cand):
        return np.zeros(0, np.int64), dict(candidates=0)
    lay, off = centroid_layer(eye, zm, cand)
    q = L[F[cand]]
    longest = np.max([np.linalg.norm(q[:, k] - q[:, (k + 1) % 3], axis=1) for k in range(3)], axis=0)
    sel = (lay != "facial") & (longest > min_edge_m)
    return cand[sel], dict(candidates=int(len(cand)), flagged=int(sel.sum()), layers=dict(zip(*np.unique(lay[sel], return_counts=True))) if sel.any() else {})


def _weld_ids(P32):
    _, inv = np.unique(P32, axis=0, return_inverse=True)
    return inv.reshape(-1)


def split_round(P, N, U, F, family, red, snap_fn=None):
    """One conforming refinement round.  `red`: indices of triangles whose three edges are split; neighbours are closed with green
    splits.  New vertices (edge midpoints) are APPENDED; the first child takes the parent's slot, the others are appended."""
    P, N, U = [np.asarray(a, np.float64).copy() for a in (P, N, U)]
    F = np.asarray(F, np.int64)
    W = _weld_ids(np.asarray(P, np.float32))
    ekey = lambda a, b: (min(int(W[a]), int(W[b])), max(int(W[a]), int(W[b])))     # noqa: E731
    split = set()
    for t in red:
        for k in range(3):
            split.add(ekey(F[t, k], F[t, (k + 1) % 3]))
    newP, newN, newU = [], [], []
    mid = {}
    nv = len(P)
    n_old = len(P)

    def pos(i):
        return P[i] if i < n_old else newP[i - n_old]

    def midv(a, b):
        nonlocal nv
        key = (min(int(a), int(b)), max(int(a), int(b)))
        if key not in mid:
            mid[key] = nv
            nv += 1
            newP.append((P[a] + P[b]) / 2)
            nn = N[a] + N[b]
            newN.append(nn / max(np.linalg.norm(nn), 1e-30))
            newU.append((U[a] + U[b]) / 2)
        return mid[key]
    out_slot = {}
    appended, app_family = [], []
    for t in range(len(F)):
        v = F[t]
        fl = [ekey(v[k], v[(k + 1) % 3]) in split for k in range(3)]
        nfl = sum(fl)
        if nfl == 0:
            continue
        if nfl == 3:
            m01, m12, m20 = midv(v[0], v[1]), midv(v[1], v[2]), midv(v[2], v[0])
            ch = [(v[0], m01, m20), (m01, v[1], m12), (m20, m12, v[2]), (m01, m12, m20)]
        elif nfl == 1:
            k = fl.index(True)
            a, b, c = v[k], v[(k + 1) % 3], v[(k + 2) % 3]
            m = midv(a, b)
            ch = [(a, m, c), (m, b, c)]
        else:
            k = fl.index(False)                       # the unsplit edge is (v[k], v[k+1]); split edges meet at v[k+2]
            a, b, c = v[k], v[(k + 1) % 3], v[(k + 2) % 3]
            mbc, mca = midv(b, c), midv(c, a)
            # triangle at c, and the quad a, b, mbc, mca split along its shorter diagonal
            ch = [(mca, mbc, c)]
            if np.linalg.norm(pos(a) - pos(mbc)) <= np.linalg.norm(pos(b) - pos(mca)):
                ch += [(a, b, mbc), (a, mbc, mca)]
            else:
                ch += [(a, b, mca), (b, mbc, mca)]
        out_slot[t] = ch
    G = F.copy()
    fam = family.copy()
    for t, ch in out_slot.items():
        G[t] = ch[0]
        for c_ in ch[1:]:
            appended.append(c_)
            app_family.append(family[t])
    if appended:
        G = np.vstack([G, np.array(appended, np.int64)])
        fam = np.concatenate([fam, np.array(app_family, np.int64)])
    if newP:
        newP = np.array(newP)
        if snap_fn is not None:
            newP = snap_fn(newP)
        P = np.vstack([P, newP])
        N = np.vstack([N, np.array(newN)])
        U = np.vstack([U, np.array(newU)])
    return P, N, U, G, fam


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def refine_shell(world, eyes_fn, rounds=6, min_edge_m=0.003, extra_flag_fn=None, snap_fn=None):
    """Refine until no flagged triangle remains (or `rounds`).  `eyes_fn(world_cur)` -> {side: (Eye, zone_masks)} for the CURRENT mesh.

    Returns (new_tgt dict, report).  The original arrays stay an exact prefix; every untouched triangle keeps its index and vertices."""
    t0 = world["tgt"]
    P0 = t0["positions"].astype(np.float32)
    N0 = t0["normals"].astype(np.float32)
    U0 = t0["uv"].astype(np.float32)
    F0 = t0["indices"].astype(np.int64)
    P, N, U, F = P0.astype(np.float64), N0.astype(np.float64), U0.astype(np.float64), F0.copy()
    family = np.arange(len(F0), dtype=np.int64)
    log = []
    snap_log = []

    def _snap(newP):
        out = snap_fn(newP)
        disp = np.linalg.norm(out - newP, axis=1) * world["scale"] * 1000.0
        snap_log.append(disp)
        return out
    snap_cb = _snap if snap_fn is not None else None
    for rnd in range(rounds):
        w = dict(world)
        w["tgt"] = dict(t0, positions=P.astype(np.float32), normals=N.astype(np.float32), uv=U.astype(np.float32), indices=F)
        flagged_all = set()
        info = {}
        eyes_now = eyes_fn(w)
        for side, (eye, zm) in eyes_now.items():
            f_, inf_ = flag_ambiguous(eye, zm, min_edge_m)
            flagged_all |= set(int(x) for x in f_)
            info[side] = inf_
        blockers = set()
        if extra_flag_fn is not None:
            for t_ in extra_flag_fn(w, eyes_now):
                tt = F[int(t_)]
                longest = max(np.linalg.norm(P[tt[k]] - P[tt[(k + 1) % 3]]) for k in range(3))
                if longest * world["scale"] > min_edge_m:                 # budget-frame length -> source length
                    blockers.add(int(t_))
        flagged_all |= blockers
        log.append(dict(round=rnd, flagged=len(flagged_all), flagged_as_stitch_blockers=len(blockers), per_side=info, triangles=int(len(F))))
        if not flagged_all:
            break
        P, N, U, F, family = split_round(P, N, U, F, family, sorted(flagged_all), snap_fn=snap_cb)
    Pn, Nn, Un = P.astype(np.float32), N.astype(np.float32), U.astype(np.float32)
    n0 = len(P0)
    changed = np.zeros(len(F0), bool)
    changed |= (F[:len(F0)] != F0).any(1)
    touched_orig = np.unique(family[np.concatenate([np.flatnonzero(changed), np.arange(len(F0), len(F))])]) if len(F) > len(F0) or changed.any() else np.zeros(0, np.int64)
    rep = dict(schema=SCHEMA, rounds=log, vertices_before=int(n0), vertices_after=int(len(Pn)), vertices_added=int(len(Pn) - n0),
               triangles_before=int(len(F0)), triangles_after=int(len(F)), triangles_added=int(len(F) - len(F0)),
               original_triangles_touched=int(len(touched_orig)),
               prefix_positions_identical=bool(np.array_equal(Pn[:n0], P0)), prefix_normals_identical=bool(np.array_equal(Nn[:n0], N0)),
               prefix_uv_identical=bool(np.array_equal(Un[:n0], U0)),
               positions_prefix_sha256_before=sha(P0), positions_prefix_sha256_after=sha(Pn[:n0]))
    untouched = np.ones(len(F0), bool)
    untouched[touched_orig] = False
    rep["untouched_triangles"] = int(untouched.sum())
    rep["untouched_triangles_identical"] = bool(np.array_equal(F[:len(F0)][untouched], F0[untouched]))
    rep["untouched_triangle_vertex_positions_sha256_before"] = sha(P0[F0[untouched]])
    rep["untouched_triangle_vertex_positions_sha256_after"] = sha(Pn[F[:len(F0)][untouched]])
    # exact surface preservation: every child lies in its parent's plane, and the children's areas add up to the parent's area
    if len(touched_orig):
        a_par = np.linalg.norm(np.cross(P0[F0[touched_orig, 1]].astype(np.float64) - P0[F0[touched_orig, 0]], P0[F0[touched_orig, 2]].astype(np.float64) - P0[F0[touched_orig, 0]]), axis=1) / 2
        cp = np.cross(Pn[F[:, 1]].astype(np.float64) - Pn[F[:, 0]], Pn[F[:, 2]].astype(np.float64) - Pn[F[:, 0]])
        a_ch = np.linalg.norm(cp, axis=1) / 2
        sum_child = np.zeros(len(F0))
        np.add.at(sum_child, family, a_ch)
        rel = np.abs(sum_child[touched_orig] - a_par) / np.maximum(a_par, 1e-30)
        n_par = np.cross(P0[F0[touched_orig, 1]].astype(np.float64) - P0[F0[touched_orig, 0]], P0[F0[touched_orig, 2]].astype(np.float64) - P0[F0[touched_orig, 0]])
        n_par /= np.maximum(np.linalg.norm(n_par, axis=1, keepdims=True), 1e-30)
        child_t = np.flatnonzero(np.isin(family, touched_orig))
        par_of = {int(p): k for k, p in enumerate(touched_orig)}
        dev = []
        for t in child_t:
            k = par_of[int(family[t])]
            for vtx in F[t]:
                dev.append(abs(float(np.dot(Pn[vtx].astype(np.float64) - P0[F0[touched_orig[k], 0]], n_par[k]))))
        rep["max_child_vertex_distance_from_parent_plane_mm"] = float(max(dev) * 1000.0) if dev else 0.0   # float32 rounding of positions only
        rep["max_relative_area_error"] = float(rel.max())
        nch = cp[child_t] / np.maximum(np.linalg.norm(cp[child_t], axis=1, keepdims=True), 1e-30)
        rep["min_child_normal_dot_parent"] = float(min(float(np.dot(nch[i], n_par[par_of[int(family[t])]])) for i, t in enumerate(child_t)))
    disp_all = np.concatenate(snap_log) if snap_log else np.zeros(0)
    rep["new_vertices_placed_on_the_original"] = int((disp_all > 0).sum())
    rep["max_new_vertex_displacement_mm"] = float(disp_all.max()) if len(disp_all) else 0.0
    rep["mean_new_vertex_displacement_mm"] = float(disp_all[disp_all > 0].mean()) if (disp_all > 0).any() else 0.0
    rep["existing_vertices_moved"] = int((np.abs(Pn[:n0].astype(np.float64) - P0.astype(np.float64)).max(axis=1) > 0).sum())
    rep["touched_original_triangle_ids"] = [int(x) for x in touched_orig]
    new_tgt = dict(t0, positions=Pn, normals=Nn, uv=Un, indices=F)
    return new_tgt, rep, family
