"""source_defect (face-dot / Meshy-images order R2): a LOCAL artefact of the source mesh, a protrusion more than `HEIGHT_MM` above the smoothed surface that is small (`MAX_EXTENT_MM`) and isolated (the surface
returns to within `SETTLE_MM` of the smoothed one around it).  The geometry check here only NOMINATES; whether the feature exists in the Meshy design images is decided by judge-a on the reference-image panel
(factory.avatar.reference_panel).  A flagged and image-confirmed defect is flattened to the smoothed surface (`flatten`), and its patch is reported as an exclusion for the deviation gates; the correction is
never applied to a silhouette or to a feature the images show."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph as cg
import scipy.sparse.linalg  # noqa: F401  (sp.linalg)

HEIGHT_MM = 2.0
MAX_EXTENT_MM = 14.0
SETTLE_MM = 0.8
SMOOTH_ITERATIONS = 20


def _adjacency(F, n):
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    a = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    return ((a + a.T) > 0).astype(float).tocsr()


def _normals(V, F):
    cr = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    n = np.zeros_like(V)
    for k in range(3):
        np.add.at(n, F[:, k], cr)
    return n / np.maximum(np.linalg.norm(n, axis=1), 1e-30)[:, None]


def smoothed(V, F, iterations=SMOOTH_ITERATIONS, lam=0.5, mu=-0.53, adjacency=None):
    a = adjacency if adjacency is not None else _adjacency(F, len(V))
    deg = np.asarray(a.sum(axis=1)).ravel()
    P = np.asarray(V, float).copy()
    for _ in range(iterations):
        for f in (lam, mu):
            P = P + f * ((a @ P) / np.maximum(deg, 1)[:, None] - P)
    return P


ANNULUS_MM = (7.0, 14.0)
GROW_MM = 1.0


def protrusion_height_mm(V, F, annulus_mm=ANNULUS_MM):
    """Height of every vertex above the plane fitted to the ring of surface points 7-14 mm around it (the normal of that plane oriented like the vertex's own normal).  A nub that a smoothing filter would
    keep (it is wider than the filter) still stands 3 mm above the ring around it; a gentle anatomical swell does not."""
    from scipy.spatial import cKDTree
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    n = _normals(V, F)
    tree = cKDTree(V)
    r1, r2 = annulus_mm[0] / 1000.0, annulus_mm[1] / 1000.0
    outer = tree.query_ball_point(V, r2)
    h = np.zeros(len(V))
    for i, ids in enumerate(outer):
        ids = np.asarray(ids)
        d = np.linalg.norm(V[ids] - V[i], axis=1)
        ring = ids[d >= r1]
        if len(ring) < 8:
            continue
        pts = V[ring]
        c = pts.mean(axis=0)
        _u, _s, vt = np.linalg.svd(pts - c, full_matrices=False)
        nn = vt[2]
        if nn @ n[i] < 0:
            nn = -nn
        h[i] = float((V[i] - c) @ nn) * 1000.0
    return h


def detect(V, F, *, height_mm=HEIGHT_MM, max_extent_mm=MAX_EXTENT_MM, radius_mm=9.0) -> list:
    """Nominate protrusions.  Every vertex higher than `height_mm` is a candidate peak; from each unclaimed peak (tallest first) the cluster grows over connected vertices at least half as high as the peak and
    within `radius_mm` of it.  A cluster larger than `max_extent_mm` is a ridge or a limb feature and is dropped.  Returns {vertices, centre, height_mm, extent_mm, normal, count}, tallest first."""
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    a = _adjacency(F, len(V)).tolil().rows
    n = _normals(V, F)
    h = protrusion_height_mm(V, F)
    peaks = np.flatnonzero(h > height_mm)
    peaks = peaks[np.argsort(-h[peaks])]
    claimed = np.zeros(len(V), bool)
    out = []
    for p0 in peaks:
        if claimed[p0]:
            continue
        thr = max(0.5 * h[p0], 0.5)
        members, stack = {int(p0)}, [int(p0)]
        while stack:
            u = stack.pop()
            for w in a[u]:
                if w not in members and not claimed[w] and h[w] >= thr and np.linalg.norm(V[w] - V[p0]) <= radius_mm / 1000.0:
                    members.add(int(w))
                    stack.append(int(w))
        m = np.fromiter(members, np.int64)
        claimed[m] = True
        pts = V[m]
        extent = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)) * 1000.0)
        if extent > max_extent_mm:
            continue
        out.append({"vertices": m.tolist(), "centre": V[p0].tolist(), "height_mm": float(h[p0]), "extent_mm": extent, "normal": n[p0].tolist(), "count": int(len(m))})
    return out


def flatten(V, F, cluster, *, rings=2) -> np.ndarray:
    """Move the cluster's vertices (and `rings` rings around it, blended) onto the smoothed surface.  Returns new vertices; nothing else moves."""
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    a = _adjacency(F, len(V))
    P = smoothed(V, F, adjacency=a)
    core = np.asarray(cluster["vertices"], np.int64)
    w = np.zeros(len(V))
    w[core] = 1.0
    frontier = core
    for r in range(1, rings + 1):
        nxt = np.unique(a[frontier].indices)
        nxt = nxt[w[nxt] == 0]
        w[nxt] = 1.0 - r / (rings + 1.0)
        frontier = nxt
    out = V.copy()
    out[w > 0] = V[w > 0] + w[w > 0, None] * (P[w > 0] - V[w > 0])
    return out


def flatten_to_ring_plane(V, F, cluster, *, core_mm=None, blend_mm=9.0, annulus_mm=(9.0, 15.0)):
    """Correct a confirmed source_defect on a candidate mesh: the surface in the patch is brought down to the plane fitted to the ring of surface 9-15 mm around the bump (oriented with the bump's normal);
    vertices above that plane are lowered onto it with a smoothstep weight (1 at the bump, 0 at `blend_mm`).  Vertices below the plane are not raised.  Returns (new vertices, report); nothing else moves."""
    from scipy.spatial import cKDTree
    V = np.asarray(V, float)
    c = np.asarray(cluster["centre"], float)
    n = np.asarray(cluster["normal"], float)
    n /= np.linalg.norm(n)
    d = np.linalg.norm(V - c, axis=1)
    ring = np.flatnonzero((d >= annulus_mm[0] / 1000.0) & (d <= annulus_mm[1] / 1000.0))
    pts = V[ring]
    ctr = pts.mean(axis=0)
    _u, _s, vt = np.linalg.svd(pts - ctr, full_matrices=False)
    pn = vt[2] if vt[2] @ n >= 0 else -vt[2]
    h = (V - ctr) @ pn
    t = np.clip(1.0 - d / (blend_mm / 1000.0), 0.0, 1.0)
    w = t * t * (3.0 - 2.0 * t)
    drop = np.where(h > 0, h * w, 0.0)
    out = V - drop[:, None] * pn
    return out, {"centre": c.tolist(), "plane_normal": pn.tolist(), "ring_vertices": int(len(ring)), "max_drop_mm": float(drop.max() * 1000), "vertices_moved": int((drop > 1e-9).sum()), "blend_mm": blend_mm}


def group_flags(rows, link_mm=30.0):
    """Single-link groups of confirmed flags closer than `link_mm`: one local artefact is often nominated twice (its tip and its base).  Returns [{'rows': [...], 'centre': mean of the flag centres}]."""
    n = len(rows)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for i in range(n):
        for j in range(i + 1, n):
            if rows[i]["region"] == rows[j]["region"] and np.linalg.norm(np.asarray(rows[i]["centre_m"]) - np.asarray(rows[j]["centre_m"])) * 1000.0 < link_mm:
                parent[find(i)] = find(j)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(rows[i])
    return [{"rows": g, "centre": np.mean([r["centre_m"] for r in g], axis=0).tolist()} for g in groups.values()]


def feature_vertices(V, F, min_dihedral_deg=50.0):
    """Vertices on a sharp edge (any adjacent edge whose two face normals differ by more than `min_dihedral_deg`): creases such as the lower edge of the nose block."""
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    cr = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    n = cr / np.maximum(np.linalg.norm(cr, axis=1), 1e-30)[:, None]
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    fid = np.tile(np.arange(len(F)), 3)
    key = np.sort(e, axis=1)
    order = np.lexsort((key[:, 1], key[:, 0]))
    ks, fs = key[order], fid[order]
    same = np.all(ks[1:] == ks[:-1], axis=1)
    a, b = fs[:-1][same], fs[1:][same]
    ang = np.degrees(np.arccos(np.clip((n[a] * n[b]).sum(axis=1), -1, 1)))
    sharp = ks[:-1][same][ang > min_dihedral_deg]
    out = np.zeros(len(V), bool)
    out[np.unique(sharp.ravel())] = True
    return out


def fair_patch(V, F, centre, radius_m=0.007, *, boundary_rings=2, hold_features=False, feature_dihedral_deg=50.0):
    """Replace the patch within `radius_m` of `centre` by the membrane that joins its surroundings (bi-harmonic, uniform weights): the free vertices solve L^2 x = 0 with the `boundary_rings` rings beyond
    them held at their positions.  A bump the design does not have disappears; the surroundings are not touched.  Returns (new vertices, report)."""
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    a = _adjacency(F, len(V))
    deg = np.asarray(a.sum(axis=1)).ravel()
    L = sp.diags(deg) - a
    free = np.linalg.norm(V - np.asarray(centre, float), axis=1) < radius_m
    fixed = np.zeros(len(V), bool)
    if hold_features:                                                # a crease inside the patch is a constraint, not something to smooth away
        feat = feature_vertices(V, F, feature_dihedral_deg) & free
        free &= ~feat
        fixed |= feat
    frontier = free.copy()
    for _ in range(boundary_rings):
        nxt = (a @ frontier.astype(float)) > 0
        nxt &= ~free & ~fixed
        fixed |= nxt
        frontier = nxt
    idx = np.flatnonzero(free | fixed)
    M = L @ sp.diags(1.0 / np.maximum(deg, 1)) @ L                  # bi-Laplacian (normalised)
    Mi = M[idx][:, idx].tocsc()
    fr = free[idx]
    Mff = Mi[fr][:, fr]
    Mfb = Mi[fr][:, ~fr]
    out = V.copy()
    xb = V[idx][~fr]
    sol = sp.linalg.spsolve(Mff.tocsc(), -(Mfb @ xb))
    out[idx[fr]] = np.asarray(sol).reshape(-1, 3)
    moved = np.linalg.norm(out - V, axis=1)
    return out, {"free_vertices": int(free.sum()), "fixed_vertices": int(fixed.sum()), "max_move_mm": float(moved.max() * 1000), "radius_mm": radius_m * 1000, "hold_features": bool(hold_features)}


def smooth_patch_projection(V, F, source_V, source_F, centre, *, core_m=0.005, blend_m=0.010, region_m=0.035, iterations=160):
    """Correct a confirmed defect on a candidate by pulling the candidate's patch onto a LOCALLY SMOOTHED copy of the source: the source within `region_m` of the defect is relaxed (uniform Laplacian,
    `iterations`, the region's outer vertices held), then every candidate vertex within `blend_m` of the centre moves to the closest point of that relaxed surface with a smoothstep weight (1 inside `core_m`).
    Features larger than the relaxation scale (the nose block) are untouched outside `blend_m`; a bump smaller than it flattens."""
    from scipy.spatial import cKDTree
    sv = np.asarray(source_V, float)
    sf = np.asarray(source_F, np.int64)
    c = np.asarray(centre, float)
    inreg = np.linalg.norm(sv - c, axis=1) < region_m
    fk = inreg[sf].all(axis=1)
    sub = sf[fk]
    used = np.unique(sub)
    rm = -np.ones(len(sv), np.int64)
    rm[used] = np.arange(len(used))
    lv, lf = sv[used].copy(), rm[sub]
    a = _adjacency(lf, len(lv))
    deg = np.asarray(a.sum(axis=1)).ravel()
    e = np.sort(np.vstack([lf[:, [0, 1]], lf[:, [1, 2]], lf[:, [2, 0]]]), axis=1)
    u, cnt = np.unique(e, axis=0, return_counts=True)
    hold = np.zeros(len(lv), bool)
    hold[np.unique(u[cnt == 1].ravel())] = True
    hold |= np.linalg.norm(lv - c, axis=1) > region_m * 0.8
    for _ in range(iterations):
        avg = (a @ lv) / np.maximum(deg, 1)[:, None]
        lv = np.where(hold[:, None], lv, avg)
    from factory.avatar import c5_derive as D
    surf = D.SourceSurface(lv, lf)
    V = np.asarray(V, float)
    d = np.linalg.norm(V - c, axis=1)
    sel = np.flatnonzero(d < blend_m)
    q, dist, _f = surf.closest(V[sel], k=96)
    q = np.asarray(q, float)
    t = np.clip((blend_m - d[sel]) / (blend_m - core_m), 0.0, 1.0)
    w = t * t * (3.0 - 2.0 * t)
    out = V.copy()
    out[sel] = V[sel] + w[:, None] * (q - V[sel])
    mv = np.linalg.norm(out - V, axis=1)
    return out, {"vertices_moved": int((mv > 1e-9).sum()), "max_move_mm": float(mv.max() * 1000), "relaxed_region_vertices": int(len(lv)), "iterations": iterations, "core_mm": core_m * 1000, "blend_mm": blend_m * 1000}


def _distance_to_polyline(V, pts):
    pts = np.asarray(pts, float)
    if len(pts) == 1:
        return np.linalg.norm(V - pts[0], axis=1)
    best = np.full(len(V), np.inf)
    for a, b in zip(pts[:-1], pts[1:]):
        ab = b - a
        t = np.clip(((V - a) @ ab) / max(ab @ ab, 1e-18), 0.0, 1.0)
        best = np.minimum(best, np.linalg.norm(V - (a + t[:, None] * ab), axis=1))
    return best


def crease_aware_flatten(V, F, points, *, radius_m=0.006, crease_deg=60.0, groove_depth_m=0.001, groove_half_width_m=0.002, midline_x=None, boundary_rings=3):
    """v5e order E2.  Patch = every vertex within `radius_m` of any of the confirmed defect `points`, minus vertices on a hard edge (dihedral > `crease_deg`: the nose block's lower edge), which are held as
    boundary constraints.  The patch is replaced by the bi-harmonic membrane that joins its surroundings (C1 to the boundary ring), then a single groove of `groove_depth_m` is cut along the midline of the patch.
    Returns (V2, patch_vertex_ids, report)."""
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    pts = np.asarray(points, float)
    d = _distance_to_polyline(V, pts)                      # the defect points of one artefact are its tip and its base: the patch is the capsule between them
    free = d < radius_m
    feat = feature_vertices(V, F, crease_deg)
    free &= ~feat
    a = _adjacency(F, len(V))
    deg = np.asarray(a.sum(axis=1)).ravel()
    L = sp.diags(deg) - a
    fixed = feat & (d < radius_m * 1.8)
    frontier = free.copy()
    for _ in range(boundary_rings):
        nxt = ((a @ frontier.astype(float)) > 0) & ~free & ~fixed
        fixed |= nxt
        frontier = nxt
    idx = np.flatnonzero(free | fixed)
    M = L @ sp.diags(1.0 / np.maximum(deg, 1)) @ L
    Mi = M[idx][:, idx].tocsc()
    fr = free[idx]
    sol = sp.linalg.spsolve(Mi[fr][:, fr].tocsc(), -(Mi[fr][:, ~fr] @ V[idx][~fr]))
    out = V.copy()
    out[idx[fr]] = np.asarray(sol).reshape(-1, 3)
    patch = np.flatnonzero(free)
    # the groove: along the patch midline, inward along the local normal
    mx = float(np.mean(pts[:, 0])) if midline_x is None else float(midline_x)
    cr = np.cross(out[F[:, 1]] - out[F[:, 0]], out[F[:, 2]] - out[F[:, 0]])
    n = np.zeros_like(out)
    for k in range(3):
        np.add.at(n, F[:, k], cr)
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-30)[:, None]
    dx = np.abs(out[patch, 0] - mx)
    gw = np.clip(1.0 - (dx / groove_half_width_m) ** 2, 0.0, 1.0)
    out[patch] -= (groove_depth_m * gw)[:, None] * n[patch]
    moved = np.linalg.norm(out - V, axis=1)
    return out, patch, {"patch_vertices": int(len(patch)), "held_crease_vertices": int((feat & (d < radius_m * 1.8)).sum()), "max_move_mm": float(moved.max() * 1000), "groove_vertices": int((gw > 0).sum()), "groove_depth_mm": groove_depth_m * 1000,
                        "groove_half_width_mm": groove_half_width_m * 1000, "membrane_boundary_rings": boundary_rings}


def pinned_set(V, F, points, *, crease_deg=60.0, near_m=0.015, extra_rings=1):
    """v5f F3.  Every vertex on an edge with dihedral > `crease_deg` within `near_m` of the defect points, plus `extra_rings` rings beyond: hard constraints (zero displacement)."""
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    feat = feature_vertices(V, F, crease_deg) & (_distance_to_polyline(V, np.asarray(points, float)) < near_m)
    a = _adjacency(F, len(V))
    pin = feat.copy()
    for _ in range(extra_rings):
        pin |= (a @ pin.astype(float)) > 0
    return pin


def remove_bulb(V, F, points, *, crease_deg=60.0, patch_m=0.012, ring_height_mm=0.5, above_mm=0.3, boundary_rings=3, groove_depth_m=0.0, groove_half_width_m=0.002, midline_x=None):
    """v5f F3: hard-edge vertices are pinned; the plane is fitted to the patch boundary ring (vertices whose protrusion above the plane of their own annulus is < `ring_height_mm`); every unpinned vertex more than
    `above_mm` above that plane is replaced by the bi-harmonic membrane (C1) that joins the ring, with the pinned set untouched.  A groove (default off) follows AFTER the protrusion has been measured.
    Returns (V2, free_ids, pinned_mask, report)."""
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    pts = np.asarray(points, float)
    d = _distance_to_polyline(V, pts)
    pin = pinned_set(V, F, pts, crease_deg=crease_deg)
    near = d < patch_m
    n = _normals(V, F)
    h = protrusion_height_mm(V, F)
    ring = near & (h < ring_height_mm) & ~pin
    # plane through the ring vertices that lie just outside the bulb: those at the outer rim of the patch
    rim = ring & (d > 0.6 * patch_m) if (ring & (d > 0.6 * patch_m)).sum() >= 6 else ring
    if pin.any():                                         # the ring that defines the plane must not include the far side of a hard edge
        from scipy.spatial import cKDTree
        far = cKDTree(V[pin]).query(V)[0] > 0.004
        rim = rim & far if (rim & far).sum() >= 6 else rim
    if not rim.any():
        return V.copy(), np.zeros(0, np.int64), pin, {"pinned_vertices": int(pin.sum()), "pinned_max_displacement_mm": 0.0, "free_vertices": 0, "positive_protrusion_max_mm": {"before": 0.0, "after": 0.0}, "ring_vertices": 0, "max_move_mm": 0.0, "skipped": "no boundary ring below the protrusion limit"}
    nn = n[rim].mean(axis=0)                              # a ring on one side only cannot fix a tilt: the normal is the ring's mean surface normal, the offset the 10th-percentile ring height (the ring itself may carry the bulb's tail)
    nn /= np.linalg.norm(nn)
    c = V[rim].mean(axis=0)
    c = c + (np.percentile((V[rim] - c) @ nn, 10)) * nn
    if nn @ n[near].mean(axis=0) < 0:
        nn = -nn
    above = (V - c) @ nn * 1000.0
    free = near & (above > above_mm) & ~pin
    a = _adjacency(F, len(V))
    deg = np.asarray(a.sum(axis=1)).ravel()
    L = sp.diags(deg) - a
    fixed = np.zeros(len(V), bool)
    frontier = free.copy()
    for _ in range(boundary_rings):
        nxt = ((a @ frontier.astype(float)) > 0) & ~free
        fixed |= nxt
        frontier = nxt
    fixed |= pin & (a @ (free | fixed).astype(float) > 0)
    idx = np.flatnonzero(free | fixed)
    M = L @ sp.diags(1.0 / np.maximum(deg, 1)) @ L
    Mi = M[idx][:, idx].tocsc()
    fr = free[idx]
    sol = sp.linalg.spsolve(Mi[fr][:, fr].tocsc(), -(Mi[fr][:, ~fr] @ V[idx][~fr]))
    out = V.copy()
    out[idx[fr]] = np.asarray(sol).reshape(-1, 3)
    over = free & (((out - c) @ nn) > 0.0)   # a bi-harmonic membrane may overshoot a steep neighbour: no replaced vertex stays above the ring plane
    out[over] -= (((out[over] - c) @ nn))[:, None] * nn
    if groove_depth_m > 0:
        mx = float(np.mean(pts[:, 0])) if midline_x is None else float(midline_x)
        patch = np.flatnonzero(free)
        nrm = _normals(out, F)
        gw = np.clip(1.0 - (np.abs(out[patch, 0] - mx) / groove_half_width_m) ** 2, 0.0, 1.0)
        out[patch] -= (groove_depth_m * gw)[:, None] * nrm[patch]
    hp = protrusion_height_mm(out, F)
    hb = h
    moved = np.linalg.norm(out - V, axis=1)
    return out, np.flatnonzero(free), pin, {"pinned_vertices": int(pin.sum()), "pinned_max_displacement_mm": float(moved[pin].max() * 1000) if pin.any() else 0.0, "free_vertices": int(free.sum()),
                                           "positive_protrusion_max_mm": {"before": float(max(hb[near].max(), 0)), "after": float(max(hp[near].max(), 0))}, "ring_vertices": int(ring.sum()), "max_move_mm": float(moved.max() * 1000)}
