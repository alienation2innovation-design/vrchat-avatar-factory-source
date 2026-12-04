"""Phase 1: fit the previously built hands (rest-form of the accepted e98e90a6 line) to the wrist rings of the accepted base body and build the wrist strip.

Rigid transform plus ONE uniform scale per hand (no deformation of the digits): the hand's wrist ring normal is aligned to the forearm wrist ring normal, the ring is scaled to the forearm
ring's mean radius, and the hand is placed `GAP_M` beyond the forearm ring.  The hand's open boundary is split (longest boundary edge first, midpoint) to the forearm ring's vertex count, the
two rings are put in the same rotational sense and cyclically aligned for the least squared distance, and a ruled strip of `ROWS` bands joins them; the strip's forearm-side ring is the
forearm's own wrist ring coordinates, exactly, so the assembly weld closes it.  Output per side: V, F of hand + strip (the hand part) and a report.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from factory.avatar import neck_region as N

GAP_M = 0.008
ROWS = 4


def _loop(F):
    loops = N.boundary_loops(np.asarray(F, np.int64))
    if len(loops) != 1:
        raise RuntimeError(f"expected one boundary loop, found {len(loops)}")
    return [int(x) for x in loops[0]]


def _plane(P):
    c = P.mean(axis=0)
    _u, _s, vt = np.linalg.svd(P - c)
    return c, vt[2], vt[0]


def _rot_to(a, b):
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(a @ b)
    if np.linalg.norm(v) < 1e-12:
        return np.eye(3) if c > 0 else -np.eye(3)
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k * (1.0 / (1.0 + c))


def split_ring(V, F, ring, target):
    """Split the longest boundary edges (midpoint) until the ring has `target` vertices.  Returns V, F, ring (all new arrays/lists)."""
    V = [list(map(float, v)) for v in V]
    F = [list(map(int, f)) for f in F]
    ring = list(ring)
    while len(ring) < target:
        n = len(ring)
        lens = [np.linalg.norm(np.asarray(V[ring[i]]) - np.asarray(V[ring[(i + 1) % n]])) for i in range(n)]
        i = int(np.argmax(lens))
        a, b = ring[i], ring[(i + 1) % n]
        hit = None
        for k, f in enumerate(F):
            for s in range(3):
                if f[s] == a and f[(s + 1) % 3] == b:
                    hit = (k, s)
                    break
            if hit:
                break
        if hit is None:                       # the loop runs against the face winding: the edge appears as (b, a)
            for k, f in enumerate(F):
                for s in range(3):
                    if f[s] == b and f[(s + 1) % 3] == a:
                        hit = (k, s)
                        break
                if hit:
                    break
            k, s = hit
            f = F[k]
            u, w, c = f[s], f[(s + 1) % 3], f[(s + 2) % 3]            # (u, w) == (b, a)
        else:
            k, s = hit
            f = F[k]
            u, w, c = f[s], f[(s + 1) % 3], f[(s + 2) % 3]
        m = len(V)
        V.append(((np.asarray(V[u]) + np.asarray(V[w])) / 2.0).tolist())
        F[k] = [u, m, c]
        F.append([m, w, c])
        ring.insert(i + 1, m)
    return np.asarray(V), np.asarray(F, np.int64), ring


def fit_hand(hand_V, hand_F, fore_ring_pts, fore_centroid, *, fore_forward, flip=False, gap_m=GAP_M, rows=ROWS, extra_scale=1.0):
    """hand_V in the old character frame; fore_ring_pts = the forearm wrist ring vertices IN LOOP ORDER; fore_centroid = a point on the forearm side (to orient the ring normal outward).
    flip=True rolls the hand by 180 degrees about the forearm axis (the ellipse symmetry the ring cannot resolve)."""
    hV = np.asarray(hand_V, float)
    hF = np.asarray(hand_F, np.int64)
    hring = _loop(hF)
    hc, hn, _ = _plane(hV[hring])
    if (hV.mean(axis=0) - hc) @ hn < 0:
        hn = -hn
    fc, fn, _ = _plane(fore_ring_pts)
    if (fc - fore_centroid) @ fn < 0:
        fn = -fn
    R1 = _rot_to(hn, fn)
    if flip:
        th = np.pi
        k = fn / np.linalg.norm(fn)
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        R1 = (np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K) @ R1
    r_h = float(np.linalg.norm(hV[hring] - hc, axis=1).mean())
    r_f = float(np.linalg.norm(fore_ring_pts - fc, axis=1).mean())
    s = r_f / r_h * float(extra_scale)
    place = fc + fn * gap_m
    V1 = (s * (R1 @ (hV - hc).T)).T + place
    # ring: make both rings turn the same way about fn, split the hand ring to the forearm count, align cyclically
    nf = len(fore_ring_pts)
    V2, F2, hring2 = split_ring(V1, hF, hring, nf)
    fa = np.asarray(fore_ring_pts, float)

    def turn(P, c):
        a = np.cross(P - c, np.roll(P, -1, axis=0) - c)
        return float((a @ fn).sum())
    if turn(fa, fa.mean(axis=0)) * turn(V2[hring2], V2[hring2].mean(axis=0)) < 0:
        hring2 = hring2[::-1]
    hp = V2[hring2]
    hc2 = hp.mean(axis=0)
    # compare in-plane shapes (project out fn, centre each)
    def inplane(P, c):
        q = P - c
        return q - np.outer(q @ fn, fn)
    fq, hq = inplane(fa, fa.mean(axis=0)), inplane(hp, hc2)
    cost = [float(((fq - np.roll(hq, -sh, axis=0)) ** 2).sum()) for sh in range(nf)]
    sh = int(np.argmin(cost))
    hring2 = hring2[sh:] + hring2[:sh]
    hp = V2[hring2]
    hq2 = inplane(hp, hp.mean(axis=0))
    cosang = (fq * hq2).sum(axis=1) / np.maximum(np.linalg.norm(fq, axis=1) * np.linalg.norm(hq2, axis=1), 1e-12)
    pair_report = {"pair_dist_mm_median": float(np.median(np.linalg.norm(fa - hp, axis=1)) * 1e3), "pair_dist_mm_max": float(np.linalg.norm(fa - hp, axis=1).max() * 1e3),
                   "in_plane_angle_deg_median": float(np.degrees(np.arccos(np.clip(cosang, -1, 1))).__array__().tolist().__len__() and np.median(np.degrees(np.arccos(np.clip(cosang, -1, 1))))),
                   "in_plane_angle_deg_max": float(np.degrees(np.arccos(np.clip(cosang, -1, 1))).max()), "hand_ring_planarity_mm": float(np.abs((hp - hp.mean(axis=0)) @ fn).max() * 1e3)}
    # the strip: interior rows interpolated, forearm ring EXACT
    base = len(V2)
    ring_ids = [list(range(base + r * nf, base + (r + 1) * nf)) for r in range(rows - 1)]
    Vs = [V2]
    for r in range(1, rows):
        t = r / rows
        Vs.append((1 - t) * fa + t * hp)
    farm = base + (rows - 1) * nf
    Vs.append(fa)
    Vall = np.vstack(Vs)
    fore_ids = list(range(farm, farm + nf))
    layers = [fore_ids] + ring_ids + [hring2]            # forearm -> ... -> hand ring
    Fstrip = []
    for a, b in zip(layers[:-1], layers[1:]):
        for i in range(nf):
            j = (i + 1) % nf
            Fstrip.append([a[i], a[j], b[j]])
            Fstrip.append([a[i], b[j], b[i]])
    Fstrip = np.asarray(Fstrip, np.int64)
    if fore_forward:                       # the forearm already has directed edge ring[0] -> ring[1]; a consistent surface uses it the other way round
        Fstrip = Fstrip[:, ::-1].copy()

    def directed(Fs):
        return {(int(f[k]), int(f[(k + 1) % 3])) for f in Fs for k in range(3)}
    strip_dir = directed(Fstrip)
    h0, h1 = hring2[0], hring2[1]
    hand_flipped = False
    hd = directed(F2)
    if ((h0, h1) in hd and (h0, h1) in strip_dir) or ((h1, h0) in hd and (h1, h0) in strip_dir):
        F2 = F2[:, ::-1].copy()                 # the hand must traverse its wrist ring against the strip
        hand_flipped = True
    F_all = np.vstack([F2, Fstrip])
    return {"V": Vall, "F": F_all, "forearm_ring_ids": fore_ids, "scale": s, "rotation": R1, "ring_radius_mm": [r_h * 1e3, r_f * 1e3], "cyclic_shift": sh, "shift_cost_mm2": cost[sh] * 1e6,
            "hand_ring_vertices_before_after": [len(hring), nf], "place": place.tolist(), "forearm_normal": fn.tolist(), "extra_scale": float(extra_scale), "strip_reversed": bool(fore_forward), "hand_reversed": hand_flipped, "pairs": pair_report}


def orient_outward(V, F, ref_point):
    """Flip all faces if the mean (face normal . (centroid - ref_point)) over the hand faces is negative."""
    tri = V[F]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    c = tri.mean(axis=1)
    return F if float((n * (c - ref_point)).sum(axis=1).mean()) >= 0 else F[:, ::-1].copy()


def slice_positive(V, F, normal, origin, eps=1e-9):
    """Keep the part of the mesh on the +normal side of the plane; new vertices lie exactly on the plane; no cap.  Returns (V2, F2) with unreferenced vertices dropped."""
    V = np.asarray(V, float)
    d = (V - np.asarray(origin, float)) @ np.asarray(normal, float)
    new_v = [list(v) for v in V]
    cache = {}

    def cross(a, b):
        key = (a, b) if a < b else (b, a)
        if key not in cache:
            t = d[a] / (d[a] - d[b])
            new_v.append((V[a] + t * (V[b] - V[a])).tolist())
            cache[key] = len(new_v) - 1
        return cache[key]
    out = []
    for f in np.asarray(F, np.int64):
        a, b, c = int(f[0]), int(f[1]), int(f[2])
        pos = [d[a] > eps, d[b] > eps, d[c] > eps]
        n = sum(pos)
        if n == 3:
            out.append((a, b, c))
        elif n == 0:
            continue
        elif n == 1:
            i = pos.index(True)
            t = [a, b, c]
            p0, p1, p2 = t[i], t[(i + 1) % 3], t[(i + 2) % 3]
            out.append((p0, cross(p0, p1), cross(p0, p2)))
        else:
            i = pos.index(False)
            t = [a, b, c]
            q0, p1, p2 = t[i], t[(i + 1) % 3], t[(i + 2) % 3]          # q0 is below the plane
            m1, m2 = cross(q0, p1), cross(q0, p2)
            out.append((p1, p2, m2))
            out.append((p1, m2, m1))
    F2 = np.asarray(out, np.int64)
    V2 = np.asarray(new_v)
    used = np.unique(F2)
    rm = -np.ones(len(V2), np.int64)
    rm[used] = np.arange(len(used))
    return V2[used], rm[F2]


def _smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def fit_hand_v2(hand_V, hand_F, fore_ring_pts, fore_centroid, *, fore_forward, tip_target_m, flip=False, gap_m=0.006, rows=3, cut_depth_m=0.020, taper_m=0.045, rho_limits=(0.8, 1.25), fuse_morph=True):
    """v5e order E6.  The reused hand is scaled UNIFORMLY (no digit groups exist on it, so per-finger scaling cannot be applied) until its farthest vertex is `tip_target_m` from the forearm's wrist ring centre
    (the design hand's wrist-to-claw length).  Its jagged proximal end is cut away on a plane perpendicular to the forearm axis `cut_depth_m` (hand-frame, scaled) beyond the old ring, the cut ring is resampled to
    the forearm ring's vertex count, the first `taper_m` of the hand is eased radially from the forearm ring's radius to the hand's own (smoothstep, C1 at both ends) and a short matched-count strip of `rows` bands
    (the forearm ring EXACT) joins them.  Returns the same dict as fit_hand plus the scale and the cut ring numbers."""
    from factory.avatar import ring_clean as RC
    hV = np.asarray(hand_V, float)
    hF = np.asarray(hand_F, np.int64)
    hring = _loop(hF)
    hc, hn, _ = _plane(hV[hring])
    if (hV.mean(axis=0) - hc) @ hn < 0:
        hn = -hn
    fa = np.asarray(fore_ring_pts, float)
    fc, fn, _ = _plane(fa)
    if (fc - fore_centroid) @ fn < 0:
        fn = -fn
    R1 = _rot_to(hn, fn)
    if flip:
        k = fn / np.linalg.norm(fn)
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        R1 = (np.eye(3) + np.sin(np.pi) * K + (1 - np.cos(np.pi)) * K @ K) @ R1
    nf = len(fa)
    r_f = float(np.linalg.norm(fa - fc, axis=1).mean())

    def build(s):
        V1 = (s * (R1 @ (hV - hc).T)).T                       # hand frame: old ring centre at the origin, +fn toward the fingers
        cut = cut_depth_m * s
        v, f = slice_positive(V1, hF, fn, fn * cut)
        loops = N.boundary_loops(f)
        if len(loops) != 1:
            raise RuntimeError(f"the cut hand has {len(loops)} boundary loops")
        ring = [int(x) for x in loops[0]]
        c0 = v[ring].mean(axis=0)
        r_h = float(np.linalg.norm((v[ring] - c0) - np.outer((v[ring] - c0) @ fn, fn), axis=1).mean())
        return v, f, ring, c0, r_h, cut

    # scale so the farthest vertex is tip_target from the forearm ring centre once placed with the cut ring `gap` beyond it
    def tip_for(s):
        v, f, ring, c0, r_h, cut = build(s)
        place = fc + fn * gap_m - c0
        return float(np.linalg.norm((v + place) - fc, axis=1).max())
    lo, hi = 0.05, 1.5
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if tip_for(mid) < tip_target_m:
            lo = mid
        else:
            hi = mid
    s = 0.5 * (lo + hi)
    v, f, ring, c0, r_h, cut = build(s)
    shift = fc + fn * gap_m - c0
    v = v + shift
    c0 = c0 + shift
    # C1 blend band (hand side): the radial distance from the arm axis is eased from the ring's own radius to the hand's natural radius over `taper_m` (r' = r_ring + (r - r_ring) * smoothstep(a / taper_m)):
    # zero radial slope at the ring, so the arm's taper continues into the palm and the join has no step
    a = (v - c0) @ fn
    perp = (v - c0) - np.outer(a, fn)
    m = np.linalg.norm(perp, axis=1)
    if fuse_morph:
        taper_for_radial = 0.0
    r_ring = float(np.linalg.norm(perp[ring], axis=1).mean())
    sm_ = np.where(a < taper_m, _smoothstep(a / taper_m), 1.0)
    m2 = r_ring + (m - r_ring) * sm_
    scale_r = np.where(m > 1e-9, m2 / np.maximum(m, 1e-9), 1.0)
    v = c0 + np.outer(a, fn) + perp * scale_r[:, None]
    rho = r_f / r_h
    # ring: resample the (now planar) cut ring to the forearm count
    ringpts = v[ring]
    perimeter = float(np.linalg.norm(np.roll(ringpts, -1, axis=0) - ringpts, axis=1).sum())
    out = RC.resample_ring(v, f, ring, spacing_m=perimeter / nf, rows=2)
    v2, f2, hring2 = out["vertices"], out["faces"], list(out["ring"])
    if len(hring2) != nf:
        raise RuntimeError(f"resampled hand ring has {len(hring2)} vertices, forearm ring {nf}")

    def turn(P, c):
        aa = np.cross(P - c, np.roll(P, -1, axis=0) - c)
        return float((aa @ fn).sum())
    if turn(fa, fa.mean(axis=0)) * turn(v2[hring2], v2[hring2].mean(axis=0)) < 0:
        hring2 = hring2[::-1]
    hp = v2[hring2]

    def inplane(P, c):
        q = P - c
        return q - np.outer(q @ fn, fn)
    fq, hq = inplane(fa, fa.mean(axis=0)), inplane(hp, hp.mean(axis=0))
    cost = [float(((fq - np.roll(hq, -sh, axis=0)) ** 2).sum()) for sh in range(nf)]
    sh = int(np.argmin(cost))
    hring2 = hring2[sh:] + hring2[:sh]
    hp = v2[hring2]
    if fuse_morph:
        # FUSE: the hand's wrist end is morphed onto the forearm ring itself (ring vertex k of the hand goes to forearm ring vertex k; the displacement dies out over `taper_m` with a smoothstep, C1 at both ends) so the
        # two parts SHARE the ring after the assembly weld: no strip, no collar.  Everything farther than `taper_m` from the ring is the hand exactly as scaled.
        disp = fa - hp
        a2 = (v2 - fc) @ fn
        tree_ = cKDTree(hp)
        _d, near_k = tree_.query(v2)
        w = np.where(a2 < taper_m, 1.0 - _smoothstep(a2 / taper_m), 0.0)
        v3 = v2 + w[:, None] * disp[near_k]
        v3[hring2] = fa
        directed2 = {(int(ff[k]), int(ff[(k + 1) % 3])) for ff in f2 for k in range(3)}
        h0, h1 = hring2[0], hring2[1]
        same = (h0, h1) in directed2          # the hand traverses ring[k] -> ring[k+1] like the forearm ring order
        hand_flipped = bool(same == bool(fore_forward))
        f3 = f2[:, ::-1].copy() if hand_flipped else f2
        tip = float(np.linalg.norm(v3 - fc, axis=1).max())
        return {"V": v3, "F": f3, "forearm_ring_ids": list(hring2), "scale": s, "rotation": R1, "cut_ring_radius_mm": r_h * 1e3, "forearm_ring_radius_mm": r_f * 1e3, "taper_rho": rho, "gap_mm": 0.0,
                "tip_from_wrist_ring_mm": tip * 1e3, "tip_target_mm": tip_target_m * 1e3, "cyclic_shift": sh, "strip_reversed": False, "hand_reversed": hand_flipped, "cut_depth_mm": cut * 1e3, "taper_mm": taper_m * 1e3, "fuse": "morph (shared ring)",
                "ring_morph_mm": {"median": float(np.median(np.linalg.norm(disp, axis=1)) * 1e3), "max": float(np.linalg.norm(disp, axis=1).max() * 1e3)}}
    base = len(v2)
    Vs = [v2]
    for r in range(1, rows):
        t = r / rows
        Vs.append((1 - t) * fa + t * hp)
    farm = base + (rows - 1) * nf
    Vs.append(fa)
    Vall = np.vstack(Vs)
    ring_ids = [list(range(base + r * nf, base + (r + 1) * nf)) for r in range(rows - 1)]
    fore_ids = list(range(farm, farm + nf))
    layers = [fore_ids] + ring_ids + [hring2]
    Fstrip = []
    for aa_, bb_ in zip(layers[:-1], layers[1:]):
        for i in range(nf):
            j = (i + 1) % nf
            Fstrip.append([aa_[i], aa_[j], bb_[j]])
            Fstrip.append([aa_[i], bb_[j], bb_[i]])
    Fstrip = np.asarray(Fstrip, np.int64)
    if fore_forward:
        Fstrip = Fstrip[:, ::-1].copy()

    def directed(Fs):
        return {(int(ff[k]), int(ff[(k + 1) % 3])) for ff in Fs for k in range(3)}
    strip_dir = directed(Fstrip)
    h0, h1 = hring2[0], hring2[1]
    hd = directed(f2)
    hand_flipped = False
    if ((h0, h1) in hd and (h0, h1) in strip_dir) or ((h1, h0) in hd and (h1, h0) in strip_dir):
        f2 = f2[:, ::-1].copy()
        hand_flipped = True
    F_all = np.vstack([f2, Fstrip])
    tip = float(np.linalg.norm(v2 - fc, axis=1).max())
    return {"V": Vall, "F": F_all, "forearm_ring_ids": fore_ids, "scale": s, "rotation": R1, "cut_ring_radius_mm": r_h * 1e3, "forearm_ring_radius_mm": r_f * 1e3, "taper_rho": rho, "gap_mm": gap_m * 1e3,
            "tip_from_wrist_ring_mm": tip * 1e3, "tip_target_mm": tip_target_m * 1e3, "cyclic_shift": sh, "strip_reversed": bool(fore_forward), "hand_reversed": hand_flipped, "cut_depth_mm": cut * 1e3, "taper_mm": taper_m * 1e3}


def taper_forearm(V, F, ring, fore_centroid, target_radius_m, *, length_m=0.035, rho_limits=(0.7, 1.0)):
    """The forearm's last `length_m` is eased radially toward the radius the hand arrives with (smoothstep, C1 at both ends): the arm tapers INTO the wrist instead of ending in a collar.  Only the vertices of the
    forearm component that owns `ring` and lie within `length_m` (axially) of it move.  Returns (V2, report)."""
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    ring = [int(x) for x in ring]
    fc, fn, _ = _plane(V[ring])
    if (fc - fore_centroid) @ fn < 0:
        fn = -fn
    r_f = float(np.linalg.norm((V[ring] - fc) - np.outer((V[ring] - fc) @ fn, fn), axis=1).mean())
    rho = float(np.clip(target_radius_m / r_f, rho_limits[0], rho_limits[1]))
    # the component of the mesh that contains the ring
    import scipy.sparse as sp
    import scipy.sparse.csgraph as cg
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(V),) * 2).tocsr()
    _n, lab = cg.connected_components(A + A.T, directed=False)
    comp = lab == lab[ring[0]]
    a = -((V - fc) @ fn)                                        # distance back from the ring along the arm
    sel = comp & (a >= -1e-4) & (a < length_m)
    f_rad = rho + (1.0 - rho) * _smoothstep(np.where(sel, a, length_m) / length_m)
    out = V.copy()
    perp = (V - fc) - np.outer((V - fc) @ fn, fn)
    out[sel] = fc + np.outer((V - fc)[sel] @ fn, fn) + perp[sel] * f_rad[sel][:, None]
    return out, {"forearm_ring_radius_mm": r_f * 1e3, "target_radius_mm": target_radius_m * 1e3, "rho": rho, "length_mm": length_m * 1e3, "vertices_moved": int(sel.sum())}
