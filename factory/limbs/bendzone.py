"""WHERE DOES THE POSED SKIN BEND, AND WHAT DO THE WEIGHTS ALLOW (lane K2).

Pure numpy, Blender-free and Unity-free. Everything here is a MEASUREMENT or a
HOST-SIDE COUNTERFACTUAL on a fixed mesh; nothing edits a candidate.

ONE ARC COORDINATE. Every quantity is expressed against ``s``, the arc length
in mm along the arm from the shoulder joint (the UpperArm head):

  pass 1  the bone polyline u -> e -> h with a MITRE plane at the elbow;
  pass 2  the ring-centroid path of pass 1 (area weighted, smoothed) becomes
          the CENTRELINE; each vertex's station is the arc coordinate of its
          closest centreline point. The mitre plane's slanted rings (+-r sin(half
          angle), ~10 mm on a 60 mm limb) are gone and the coordinate is the
          arm's own, not the bones'.

Bone joints, cuff rims and weight zones are all projected onto that one
coordinate, so they can be compared with each other and with the sculpt's
elbow (measured elsewhere, lane K1).

BEND DISTRIBUTION. A pose's bend at station ``s`` is the angle between the
posed tangent of the ring-centroid path and the REST tangent carried rigidly by
the upper arm's own motion (``R_carry t_rest``). It is 0 where the skin simply
rides the upper arm and reaches the joint's flexion where it rides the forearm,
so the stations where it reaches 10 / 50 / 90 % of its plateau say where the
skin actually turns, independent of the rest curvature of the sculpt.

Definitions are conservative and reported with their limits: centroids are of
REST-fixed ring membership (a ring is the set of vertices whose rest station
falls in a 4 mm bin), weighted by their REST vertex areas so mesh density does
not move the centroid.
"""
from __future__ import annotations

import math

import numpy as np

SCHEMA = "af-bendzone/1"
STEP = 4.0                # arc-station step, in the points' own units (millimetres in the studies)


# --------------------------------------------------------------------------
# geometry helpers
# --------------------------------------------------------------------------

def _unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(n > 0, n, 1.0)


def vertex_areas(co, tris):
    """1/3 of the incident triangle areas per vertex (rest values are held
    fixed for posed centroids)."""
    co = np.asarray(co, float)
    tris = np.asarray(tris, int)
    a = 0.5 * np.linalg.norm(np.cross(co[tris[:, 1]] - co[tris[:, 0]], co[tris[:, 2]] - co[tris[:, 0]]), axis=1)
    out = np.zeros(len(co))
    for k in range(3):
        np.add.at(out, tris[:, k], a / 3.0)
    return out


def polyline_stations(P, joints):
    """Mitre-plane arc coordinate (same units as the points) and radial
    distance of points to the polyline joints[0] -> ... -> joints[-1]. Ends
    are open: points beyond either end are projected on the extended end
    segment."""
    J = np.asarray(joints, float)
    seg = J[1:] - J[:-1]
    L = np.linalg.norm(seg, axis=1)
    d = seg / L[:, None]
    cum = np.r_[0.0, np.cumsum(L)]
    P = np.asarray(P, float)
    # mitre planes at interior joints
    cuts = []
    for j in range(1, len(J) - 1):
        n = _unit(d[j - 1] + d[j])
        cuts.append((J[j], n))
    which = np.zeros(len(P), int)
    for j, (c, n) in enumerate(cuts):
        which += ((P - c) @ n >= 0).astype(int)
    s = np.zeros(len(P))
    r = np.zeros(len(P))
    for k in range(len(seg)):
        m = which == k
        if not np.any(m):
            continue
        rel = P[m] - J[k]
        tt = rel @ d[k]
        s[m] = cum[k] + tt
        r[m] = np.linalg.norm(rel - np.outer(tt, d[k]), axis=1)
    return s, r


class Centreline:
    """A polyline with arc coordinate; closest-point projection. Extended by
    ``ext`` at both ends so points beyond the ends project on the extension."""

    def __init__(self, pts, ext=60.0):
        pts = np.asarray(pts, float)
        d0 = _unit(pts[1] - pts[0])
        d1 = _unit(pts[-1] - pts[-2])
        self.pts = np.vstack([pts[0] - d0 * ext, pts, pts[-1] + d1 * ext])
        seg = self.pts[1:] - self.pts[:-1]
        self.len = np.linalg.norm(seg, axis=1)
        self.cum = np.r_[0.0, np.cumsum(self.len)] - ext   # arc 0 == first given point
        self.dir = seg / self.len[:, None]

    def shift(self, delta):
        """Move the arc origin: arc' = arc - delta."""
        self.cum = self.cum - float(delta)

    def project(self, P, chunk=4096):
        P = np.asarray(P, float)
        s = np.zeros(len(P))
        r = np.zeros(len(P))
        A, D, Ln = self.pts[:-1], self.dir, self.len
        for i0 in range(0, len(P), chunk):
            Q = P[i0:i0 + chunk]
            rel = Q[:, None, :] - A[None, :, :]
            t = np.clip(np.einsum("nsk,sk->ns", rel, D), 0.0, Ln[None, :])
            dist = np.linalg.norm(rel - t[:, :, None] * D[None, :, :], axis=2)
            j = np.argmin(dist, axis=1)
            ar = np.arange(len(Q))
            s[i0:i0 + chunk] = self.cum[j] + t[ar, j]
            r[i0:i0 + chunk] = dist[ar, j]
        return s, r


def bin_members(s, mask, s0, s1, step=STEP, half=None):
    """Ring membership per station centre s0 + step/2 + k step: vertices with
    |s - centre| < half (default step/2, i.e. disjoint bins; a larger half
    gives overlapping sliding windows for sparse meshes). Restricted to mask.
    Returns (centres, [index arrays])."""
    half = step / 2.0 if half is None else float(half)
    centres = np.arange(s0 + step / 2.0, s1, step)
    idx = np.where(mask)[0]
    order = np.argsort(s[idx], kind="stable")
    idx = idx[order]
    ss = s[idx]
    lo = np.searchsorted(ss, centres - half, side="left")
    hi = np.searchsorted(ss, centres + half, side="left")
    return centres, [np.sort(idx[a:b]) for a, b in zip(lo, hi)]


def ring_centroids(points, members, weights):
    """Weighted centroid per ring (nan rows for empty rings)."""
    out = np.full((len(members), 3), np.nan)
    for i, m in enumerate(members):
        if len(m):
            w = weights[m]
            if w.sum() > 0:
                out[i] = (points[m] * w[:, None]).sum(axis=0) / w.sum()
    return out


def smooth_path(C, half=2):
    """Moving average of a centroid path (nan-safe, edges use what exists)."""
    out = np.full_like(C, np.nan)
    for i in range(len(C)):
        lo, hi = max(0, i - half), min(len(C), i + half + 1)
        blk = C[lo:hi]
        ok = np.all(np.isfinite(blk), axis=1)
        if ok.any():
            out[i] = blk[ok].mean(axis=0)
    return out


def tangents(C, half=2):
    """Central-difference unit tangents over +-half stations (nan where absent)."""
    T = np.full_like(C, np.nan)
    n = len(C)
    for i in range(n):
        a, b = max(0, i - half), min(n - 1, i + half)
        if b > a and np.all(np.isfinite(C[a])) and np.all(np.isfinite(C[b])):
            T[i] = _unit(C[b] - C[a])
    return T


def build_centreline(rest_pts, weights, s, mask, s_range, step=STEP, half=12.0, deg=5, sample_mm=2.0):
    """Centreline = a low-order polynomial fit of the ring centroids (sliding
    windows of +-half) against the station ``s``, sampled every ``sample_mm``.
    A vertex ring of a coarse mesh is a lumpy sample of the limb: its centroid
    scatters by several mm, and a piecewise path through those scatters is
    several times longer than the limb, so the path is FITTED, not connected.
    Returns (Centreline, centroids, centres, fit_rms_mm)."""
    s0, s_end = s_range
    centres, mem = bin_members(s, mask, s0, s_end, step, half)
    cent = ring_centroids(rest_pts, mem, weights)
    ok = np.all(np.isfinite(cent), axis=1)
    x = (centres[ok] - s0) / (s_end - s0)
    coef = [np.polyfit(x, cent[ok][:, k], deg) for k in range(3)]
    xs = np.arange(0.0, (s_end - s0) + 1e-9, sample_mm) / (s_end - s0)
    pts = np.stack([np.polyval(c, xs) for c in coef], axis=1)
    rms = float(np.sqrt(np.mean(np.sum((np.stack([np.polyval(c, x) for c in coef], axis=1) - cent[ok]) ** 2, axis=1))))
    return Centreline(pts, ext=60.0), cent, centres, rms


def kabsch(A, B, w=None):
    """Proper rotation R minimising sum w |R (A - cA) - (B - cB)|^2."""
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    w = np.ones(len(A)) if w is None else np.asarray(w, float)
    w = w / w.sum()
    ca, cb = (A * w[:, None]).sum(axis=0), (B * w[:, None]).sum(axis=0)
    H = ((A - ca) * w[:, None]).T @ (B - cb)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d])
    return Vt.T @ D @ U.T


def ring_swing_profile(rest_pts, pose_pts, members, weights, R_carry, tang, min_verts=6):
    """Per ring: the LOCAL ROTATION of the skin between rest and pose
    (weighted Kabsch over the ring's vertices), taken relative to the upper
    arm's rigid carry, then split against the ring's own rest axis ``tang``:
    swing = angle between (R_rel t) and t (the bend), total = the rotation
    angle. Robust where centroid tangents are noisy (it uses every vertex's
    displacement, not the ring's centre alone)."""
    n = len(members)
    swing = np.full(n, np.nan)
    total = np.full(n, np.nan)
    Rc = np.asarray(R_carry, float)
    for i, m in enumerate(members):
        if len(m) < min_verts:
            continue
        R = kabsch(rest_pts[m], pose_pts[m], weights[m])
        Rrel = Rc.T @ R
        t = tang[i]
        c = float(np.clip(np.dot(Rrel @ t, t), -1.0, 1.0))
        swing[i] = math.degrees(math.acos(c))
        total[i] = math.degrees(math.acos(float(np.clip((np.trace(Rrel) - 1) / 2, -1.0, 1.0))))
    return swing, total


def centreline_tangent(cl, s):
    """Unit tangent of the centreline at arc coordinate(s) s."""
    s = np.atleast_1d(np.asarray(s, float))
    j = np.clip(np.searchsorted(cl.cum, s) - 1, 0, len(cl.dir) - 1)
    return cl.dir[j]


# --------------------------------------------------------------------------
# bend distribution
# --------------------------------------------------------------------------

def angle_between(a, b):
    """Unsigned angle in degrees between unit-vector rows (nan-safe)."""
    c = np.clip(np.sum(a * b, axis=-1), -1.0, 1.0)
    return np.degrees(np.arccos(c))


def added_bend_profile(C_rest, C_pose, R_carry, half=2):
    """Angle (deg) between the posed centroid-path tangent and the rest
    tangent carried by ``R_carry`` (the upper arm's rigid motion), per ring."""
    Tr = tangents(C_rest, half)
    Tp = tangents(C_pose, half)
    return angle_between(Tp, Tr @ np.asarray(R_carry, float).T)


def posed_turning_profile(C_pose, half=2, ref_at=0):
    """Angle between each posed tangent and the reference tangent (index
    ``ref_at``): the pose's OWN cumulative turning (includes the rest bend)."""
    T = tangents(C_pose, half)
    ref = T[ref_at]
    return angle_between(T, ref[None, :])


def bend_zone(s, theta, fracs=(0.1, 0.5, 0.9), plateau_window=(None, None), straight_frac=0.05):
    """Stations where the cumulative bend reaches the given fractions of its
    plateau, the zone length (first to last fraction) and the straight length
    (station where ``straight_frac`` is first exceeded).

    theta is forced monotone by a running maximum (the raw non-monotone excess
    is returned so a noisy profile is not hidden). The plateau is the median
    of theta over ``plateau_window`` (s_lo, s_hi); default the last quarter.
    Returns a dict; ``bends`` is False when the plateau is below 3 deg (a rigid
    arm: no zone is invented)."""
    s = np.asarray(s, float)
    th = np.asarray(theta, float)
    ok = np.isfinite(th)
    s, th = s[ok], th[ok]
    lo, hi = plateau_window
    if lo is None:
        lo = s[0] + 0.75 * (s[-1] - s[0])
    if hi is None:
        hi = s[-1]
    sel = (s >= lo) & (s <= hi)
    plateau = float(np.median(th[sel])) if sel.any() else float("nan")
    out = {"plateau_deg": plateau, "bends": bool(plateau >= 3.0), "stations": {}, "zone_mm": None,
           "straight_mm": None, "nonmonotone_excess_deg": None}
    if not out["bends"]:
        return out
    run = np.maximum.accumulate(th)
    out["nonmonotone_excess_deg"] = float(np.max(run - th))

    def cross(level):
        k = int(np.argmax(run >= level))
        if run[k] < level:
            return None
        if k == 0:
            return float(s[0])
        f = (level - run[k - 1]) / (run[k] - run[k - 1])
        return float(s[k - 1] + f * (s[k] - s[k - 1]))

    for f in fracs:
        out["stations"][str(f)] = cross(f * plateau)
    st = [out["stations"][str(f)] for f in fracs]
    if st[0] is not None and st[-1] is not None:
        out["zone_mm"] = float(st[-1] - st[0])
    out["straight_at"] = cross(straight_frac * plateau)
    return out


# --------------------------------------------------------------------------
# weight zones
# --------------------------------------------------------------------------

def ring_weight_table(W, members, cols=None):
    """Mean weight of each column over each ring: (n_rings, n_cols) with nan
    rows for empty rings."""
    out = np.full((len(members), W.shape[1]), np.nan)
    for i, m in enumerate(members):
        if len(m):
            out[i] = W[m].mean(axis=0)
    return out


def _first_below(s, y, level, after=-np.inf):
    ok = np.isfinite(y) & (s > after)
    for i in np.where(ok)[0]:
        if y[i] < level:
            return float(s[i])
    return None


def weight_zones(s, table, names, rigid_name, rigid_level=0.99, lo_search=None):
    """Zones from a ring x bone mean-weight table over stations ``s``.

    rigid_end : first station after the rigid run starts where ``rigid_name``
                drops below rigid_level (rigid_start = first station at or
                above the level)
    blend     : the run of stations where NO bone has a ring-mean >= rigid_level,
                as (start, end, length), taken as the widest such contiguous run
    half      : where ``rigid_name``'s weight crosses 0.5 (interpolated)"""
    s = np.asarray(s, float)
    j = names.index(rigid_name)
    y = table[:, j]
    ok = np.isfinite(y)
    rigid_start = next((float(s[i]) for i in np.where(ok)[0] if y[i] >= rigid_level), None)
    rigid_end = None if rigid_start is None else _first_below(s, y, rigid_level, after=rigid_start)
    mx = np.nanmax(np.where(np.isfinite(table), table, -1.0), axis=1)
    inblend = np.isfinite(y) & (mx < rigid_level)
    runs, cur = [], None
    for i in range(len(s)):
        if inblend[i]:
            cur = [i, i] if cur is None else [cur[0], i]
        elif cur is not None:
            runs.append(cur)
            cur = None
    if cur is not None:
        runs.append(cur)
    blend = None
    if runs:
        a, b = max(runs, key=lambda r: r[1] - r[0])
        step = float(s[1] - s[0]) if len(s) > 1 else 0.0
        blend = {"start": float(s[a] - step / 2), "end": float(s[b] + step / 2),
                 "length": float(s[b] - s[a] + step)}
    half = None
    if rigid_start is not None:
        for i in range(1, len(s)):
            if ok[i] and ok[i - 1] and y[i - 1] >= 0.5 > y[i] and s[i] > rigid_start:
                f = (y[i - 1] - 0.5) / (y[i - 1] - y[i])
                half = float(s[i - 1] + f * (s[i] - s[i - 1]))
                break
    return {"rigid_start": rigid_start, "rigid_end": rigid_end, "blend": blend, "half": half}


# --------------------------------------------------------------------------
# counterfactual weights: a smooth partition of unity
# --------------------------------------------------------------------------

def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def proximal_share(s, c, length, kind="smoothstep"):
    """Share of the arc-blended mass that stays with the PROXIMAL bone: 1
    before c - length/2, 0 after c + length/2, smooth between. length <= 0 is
    a hard split at c."""
    s = np.asarray(s, float)
    if length <= 0:
        return (s < c).astype(float)
    x = (s - (c - length / 2.0)) / length
    if kind == "linear":
        return 1.0 - np.clip(x, 0.0, 1.0)
    return 1.0 - smoothstep(x)


def resplit(W, cols, s, prox, chain, c, length, chain_split, kind="smoothstep", p_today=None):
    """WEIGHTS-ONLY counterfactual. ``prox`` names the proximal column (the
    UpperArm), ``chain`` the ordered distal columns (helper, node, LowerArm).
    Each vertex's mass M = w_prox + sum(w_chain) is preserved exactly; it is
    re-split as share p to ``prox`` and (1 - p) to the chain in the vertex's
    OWN chain proportions where it has chain weight, otherwise in
    ``chain_split(s)`` (fractions summing to 1). Every other column is
    untouched, so row sums are unchanged.

    p is the smooth partition p(s) = proximal_share(s, c, length) when
    ``p_today`` is None. When ``p_today`` (the TODAY rule's share at each
    vertex's station, a function of s only) is given, the change is applied in
    DELTA form, p_v' = clip(p_v + p(s) - p_today(s), 0, 1): the vertex's own
    departure from the station rule (weights that differ around the ring, e.g.
    inner versus outer elbow) is kept, and p == p_today reproduces today's
    weights exactly."""
    W = np.array(W, float)
    ip = cols.index(prox)
    ic = [cols.index(n) for n in chain]
    M = W[:, ip] + W[:, ic].sum(axis=1)
    cm = W[:, ic].sum(axis=1)
    own = np.where(cm[:, None] > 1e-9, W[:, ic] / np.where(cm[:, None] > 1e-9, cm[:, None], 1.0), np.nan)
    fb = np.asarray(chain_split(s), float)          # (n, k)
    prop = np.where(np.isfinite(own), own, fb)
    target = proximal_share(s, c, length, kind)
    if p_today is None:
        p = target
    else:
        p_now = np.where(M > 1e-9, W[:, ip] / np.maximum(M, 1e-9), 1.0)
        p = np.clip(p_now + target - p_today, 0.0, 1.0)
    W[:, ip] = M * p
    for k, i in enumerate(ic):
        W[:, i] = M * (1.0 - p) * prop[:, k]
    return W


def edge_stretch(P_rest, P_pose, tris):
    """Posed / rest length of every triangle edge: (min, p1, p99, max)."""
    e = np.unique(np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1), axis=0)
    a = np.linalg.norm(P_rest[e[:, 0]] - P_rest[e[:, 1]], axis=1)
    b = np.linalg.norm(P_pose[e[:, 0]] - P_pose[e[:, 1]], axis=1)
    r = b / np.maximum(a, 1e-9)
    return {"min": float(r.min()), "p1": float(np.percentile(r, 1)), "p99": float(np.percentile(r, 99)), "max": float(r.max())}


def profile_interp(s_bins, values):
    """Piecewise-linear profile over bin centres, held constant beyond the
    ends, nan bins dropped."""
    s_bins = np.asarray(s_bins, float)
    v = np.asarray(values, float)
    ok = np.isfinite(v)
    return lambda x: np.interp(x, s_bins[ok], v[ok])


# --------------------------------------------------------------------------
# triangle-triangle crossing pairs (pure numpy)
# --------------------------------------------------------------------------

def _seg_tri(P0, P1, T):
    """Segment P0-P1 pierces triangle T (rows (n,3,3)); Moller-Trumbore with
    t in [0, 1]."""
    e1 = T[:, 1] - T[:, 0]
    e2 = T[:, 2] - T[:, 0]
    d = P1 - P0
    h = np.cross(d, e2)
    a = np.einsum("ij,ij->i", e1, h)
    ok = np.abs(a) > 1e-18
    f = np.where(ok, 1.0 / np.where(ok, a, 1.0), 0.0)
    sv = P0 - T[:, 0]
    u = f * np.einsum("ij,ij->i", sv, h)
    q = np.cross(sv, e1)
    v = f * np.einsum("ij,ij->i", d, q)
    t = f * np.einsum("ij,ij->i", e2, q)
    return ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t >= 0) & (t <= 1)


def tri_pairs_crossing(A, B, same_mesh_index=None, chunk=192):
    """Number of intersecting triangle pairs between A (na,3,3) and B
    (nb,3,3). When ``same_mesh_index`` = (ia, ib) vertex-index arrays (na,3),
    (nb,3) are given, pairs sharing a vertex are skipped (the replay's
    definition). Broadphase: AABB overlap in chunks; narrow: 6 segment-triangle
    tests. Coplanar overlap is not counted (measure zero on skinned meshes)."""
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    if len(A) == 0 or len(B) == 0:
        return 0
    amin, amax = A.min(axis=1), A.max(axis=1)
    bmin, bmax = B.min(axis=1), B.max(axis=1)
    total = 0
    for i0 in range(0, len(A), chunk):
        sl = slice(i0, i0 + chunk)
        ov = np.all((amin[sl, None, :] <= bmax[None, :, :]) & (amax[sl, None, :] >= bmin[None, :, :]), axis=2)
        ia, ib = np.nonzero(ov)
        if len(ia) == 0:
            continue
        ia = ia + i0
        if same_mesh_index is not None:
            IA, IB = same_mesh_index
            share = np.zeros(len(ia), bool)
            for x in range(3):
                for y in range(3):
                    share |= IA[ia, x] == IB[ib, y]
            ia, ib = ia[~share], ib[~share]
            if len(ia) == 0:
                continue
        TA, TB = A[ia], B[ib]
        hit = np.zeros(len(ia), bool)
        for k in range(3):
            hit |= _seg_tri(TA[:, k], TA[:, (k + 1) % 3], TB)
            hit |= _seg_tri(TB[:, k], TB[:, (k + 1) % 3], TA)
        total += int(hit.sum())
    return total


def self_crossing_pairs(P, tris, chunk=192):
    """Intersecting non-adjacent (no shared vertex) triangle pairs within one
    mesh, each unordered pair counted once."""
    T = P[tris]
    n = len(T)
    tmin, tmax = T.min(axis=1), T.max(axis=1)
    total = 0
    for i0 in range(0, n, chunk):
        sl = slice(i0, i0 + chunk)
        ov = np.all((tmin[sl, None, :] <= tmax[None, :, :]) & (tmax[sl, None, :] >= tmin[None, :, :]), axis=2)
        ia, ib = np.nonzero(ov)
        ia = ia + i0
        keep = ib > ia
        ia, ib = ia[keep], ib[keep]
        if len(ia) == 0:
            continue
        share = np.zeros(len(ia), bool)
        for x in range(3):
            for y in range(3):
                share |= tris[ia, x] == tris[ib, y]
        ia, ib = ia[~share], ib[~share]
        if len(ia) == 0:
            continue
        TA, TB = T[ia], T[ib]
        hit = np.zeros(len(ia), bool)
        for k in range(3):
            hit |= _seg_tri(TA[:, k], TA[:, (k + 1) % 3], TB)
            hit |= _seg_tri(TB[:, k], TB[:, (k + 1) % 3], TA)
        total += int(hit.sum())
    return total


def ring_girth(points, members):
    """Mean distance of a ring's vertices to their own centroid (the replay's
    slice girth definition); nan for rings with < 3 vertices."""
    out = np.full(len(members), np.nan)
    for i, m in enumerate(members):
        if len(m) >= 3:
            p = points[m]
            out[i] = np.linalg.norm(p - p.mean(axis=0), axis=1).mean()
    return out
