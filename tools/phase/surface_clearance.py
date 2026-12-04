"""Signed clearance from sample points to TRIANGLE SURFACES (not to vertices).

NEAREST-VERTEX DISTANCE IS NOT A CLEARANCE CLAIM and this module deliberately offers none.  A vertex is only the
closest point of a triangle when the foot of the perpendicular falls outside the face; on a coarse or sliver mesh the
nearest vertex can be several times farther than the surface, and it carries no side.  The audit's witness: the
triangle (-.01,-.01,0),(.01,-.01,0),(0,.01,0) with points (0,0,+.001) and (0,0,-.001) -- both are 10 mm+ from every
vertex yet exactly 1 mm from the surface, on opposite sides.

Measurement domain = the REFERENCE surface.  The sign (inside/outside) is only defined when the reference is a CLOSED,
manifold, consistently oriented mesh; it is taken from the generalised winding number.  The samples may be anything
(an open garment sampled against a closed body is measurable).  An open reference, or a reference whose winding
number is not 0/1 at a sample (self-overlapping / layered), is UNCERTAIN: valid False and no sign is invented.

numpy only (Blender's Python has no scipy).  `bvh_signed` imports mathutils lazily and only runs inside Blender.
"""
from __future__ import annotations

import numpy as np

from tools.phase.surface_distance import closest_point_triangle, point_triangle_dist  # noqa: F401  (scipy-free import)

WIND_TOL = 0.2          # |winding - round(winding)| above this, or a round value outside {0,1}, is layered/ambiguous


def closed_manifold_check(V, F):
    """(ok, reason).  Every undirected edge in exactly two faces, every directed edge exactly once (consistent orientation), no degenerate index."""
    F = np.asarray(F, np.int64)
    if F.ndim != 2 or F.shape[1] != 3 or len(F) == 0:
        return False, "no triangles"
    d = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    if (d[:, 0] == d[:, 1]).any():
        return False, "degenerate edge"
    key = d[:, 0] * (int(F.max()) + 1) + d[:, 1]
    if len(np.unique(key)) != len(key):
        return False, "a directed edge repeats (inconsistent orientation or non-manifold)"
    und = np.sort(d, axis=1)
    ukey = und[:, 0] * (int(F.max()) + 1) + und[:, 1]
    _, cnt = np.unique(ukey, return_counts=True)
    if (cnt != 2).any():
        return False, "%d edges are not shared by exactly two faces (open or non-manifold)" % int((cnt != 2).sum())
    return True, ""


def signed_volume(V, F):
    t = np.asarray(V, float)[np.asarray(F, np.int64)]
    return float(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6.0)


def winding_number(V, F, P, chunk=256):
    """Generalised winding number of each point (Van Oosterom-Strakosz solid angle sum / 4 pi)."""
    V, F, P = np.asarray(V, float), np.asarray(F, np.int64), np.asarray(P, float)
    T = V[F]
    out = np.zeros(len(P))
    for lo in range(0, len(P), chunk):
        p = P[lo:lo + chunk]
        a = T[None, :, 0, :] - p[:, None, :]
        b = T[None, :, 1, :] - p[:, None, :]
        c = T[None, :, 2, :] - p[:, None, :]
        la, lb, lc = (np.linalg.norm(x, axis=2) for x in (a, b, c))
        num = np.einsum("pfk,pfk->pf", a, np.cross(b, c))
        den = la * lb * lc + np.einsum("pfk,pfk->pf", a, b) * lc + np.einsum("pfk,pfk->pf", a, c) * lb + np.einsum("pfk,pfk->pf", b, c) * la
        out[lo:lo + chunk] = (2.0 * np.arctan2(num, den)).sum(axis=1) / (4.0 * np.pi)
    return out


def _unsigned(V, F, P):
    V, F, P = np.asarray(V, float), np.asarray(F, np.int64), np.asarray(P, float)
    tri = V[F]
    dist = np.empty(len(P))
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    side = np.zeros(len(P))
    for i in range(len(P)):
        rep = np.repeat(P[i:i + 1], len(F), axis=0)
        Q, _, _ = closest_point_triangle(rep, tri[:, 0], tri[:, 1], tri[:, 2])
        d = np.linalg.norm(rep - Q, axis=1)
        j = int(np.argmin(d))
        dist[i] = d[j]
        side[i] = np.sign(float(np.dot(P[i] - Q[j], nrm[j])))
    return dist, side


def triangle_side_signed(V, F, P):
    """UNCLOSED-SURFACE helper: exact distance to the nearest triangle and the side of THAT TRIANGLE'S normal (+1 front, -1 back, 0 on it).
    This is a local face side, NOT inside/outside of a solid; it is what the witness triangle needs and it must not be reported as clearance for an open reference."""
    d, s = _unsigned(V, F, P)
    return d, s


def brute_force_signed(V, F, P):
    """Oracle: exact distance to every triangle; sign from the winding number of a closed reference (outside +1, inside -1).  Returns the same dict shape as `signed_clearance`."""
    r = signed_clearance(V, F, P)
    V, F, P = np.asarray(V, float), np.asarray(F, np.int64), np.asarray(P, float).reshape(-1, 3)
    tri = V[F]
    r["distance"] = np.array([point_triangle_dist(np.repeat(p[None], len(F), 0), tri[:, 0], tri[:, 1], tri[:, 2]).min() for p in P])     # independent routine (Ericson edge/face clamp)
    return r


def signed_clearance(V, F, P):
    """{distance (n,), sign (n,), domain, valid (n,) bool, reason (str or list)}; domain 'closed' | 'open' | 'layered_ambiguous' (per-run: the worst of the samples)."""
    V, F, P = np.asarray(V, float), np.asarray(F, np.int64), np.asarray(P, float).reshape(-1, 3)
    n = len(P)
    ok, why = closed_manifold_check(V, F)
    if not ok:
        return {"distance": _unsigned(V, F, P)[0] if len(F) else np.full(n, np.inf), "sign": np.zeros(n), "domain": "open", "valid": np.zeros(n, bool), "reason": "reference is not closed: " + why}
    dist, _ = _unsigned(V, F, P)
    w = winding_number(V, F, P)
    if signed_volume(V, F) < 0:
        w = -w                                    # inside-out orientation: normalise so inside is +1
    r = np.round(w)
    clean = (np.abs(w - r) <= WIND_TOL) & np.isin(r, (0, 1))
    sign = np.where(r >= 1, -1.0, 1.0)
    sign = np.where(clean, sign, 0.0)
    domain = "closed" if clean.all() else "layered_ambiguous"
    reason = "" if clean.all() else "%d sample(s) have a winding number outside {0,1} (self-overlapping or layered reference)" % int((~clean).sum())
    return {"distance": dist, "sign": sign, "domain": domain, "valid": clean, "reason": reason}


def bvh_signed(V, F, P):
    """Blender-side: nearest-surface distance from a mathutils BVHTree, sign from the numpy winding number.  Same result shape as `signed_clearance`.  mathutils is imported LAZILY (Blender only)."""
    from mathutils import Vector                           # noqa: PLC0415
    from mathutils.bvhtree import BVHTree                  # noqa: PLC0415
    V, F, P = np.asarray(V, float), np.asarray(F, np.int64), np.asarray(P, float).reshape(-1, 3)
    ok, why = closed_manifold_check(V, F)
    tree = BVHTree.FromPolygons([tuple(v) for v in V], [tuple(int(i) for i in f) for f in F])
    dist = np.empty(len(P))
    for i, p in enumerate(P):
        loc, _n, _i, d = tree.find_nearest(Vector(p))
        dist[i] = d if loc is not None else np.inf
    if not ok:
        return {"distance": dist, "sign": np.zeros(len(P)), "domain": "open", "valid": np.zeros(len(P), bool), "reason": "reference is not closed: " + why}
    w = winding_number(V, F, P)
    if signed_volume(V, F) < 0:
        w = -w
    r = np.round(w)
    clean = (np.abs(w - r) <= WIND_TOL) & np.isin(r, (0, 1))
    return {"distance": dist, "sign": np.where(clean, np.where(r >= 1, -1.0, 1.0), 0.0), "domain": "closed" if clean.all() else "layered_ambiguous", "valid": clean,
            "reason": "" if clean.all() else "layered reference at %d sample(s)" % int((~clean).sum())}


def closed_proxy(V, F, max_hole_mm=30.0, unit_scale=1000.0):
    """An explicit MEASUREMENT PROXY for a nearly closed reference: the largest connected component of the mesh with every small boundary loop capped by a centroid fan, so a signed distance is defined.  Returns (V2, F2, report).  The proxy is a declared
    measurement domain, not geometry: the report lists each capped loop (size, diameter, centre) and `valid` is False (with the reason) when a loop is larger than `max_hole_mm`, when an edge is shared by more than two faces, or when orientation is inconsistent, so a big
    opening can never be silently bridged.  A reference that still fails `closed_manifold_check` after capping is reported invalid, never guessed."""
    V, F = np.asarray(V, float), np.asarray(F, np.int64)
    par = list(range(len(V)))

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a
    for t in F:
        for a, b in ((t[0], t[1]), (t[1], t[2])):
            ra, rb = find(int(a)), find(int(b))
            if ra != rb:
                par[ra] = rb
    roots = np.array([find(int(t[0])) for t in F])
    u, c = np.unique(roots, return_counts=True)
    main = u[int(np.argmax(c))]
    Fm = F[roots == main]
    used = np.unique(Fm)
    remap = -np.ones(len(V), np.int64)
    remap[used] = np.arange(len(used))
    V2, F2 = V[used], remap[Fm]
    rep = {"component_triangles": int(len(F2)), "components_total": int(len(u)), "loops": [], "capped": 0, "valid": True, "reason": ""}
    edge_faces = {}
    for t in F2:
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            edge_faces.setdefault((min(a, b), max(a, b)), []).append((int(a), int(b)))
    if any(len(v) > 2 for v in edge_faces.values()):
        rep.update(valid=False, reason="non-manifold edges in the reference component")
        return V2, F2, rep
    nxt = {}
    for k, v in edge_faces.items():
        if len(v) == 1:
            a, b = v[0]
            nxt[a] = b                                   # directed boundary edge a -> b as the face uses it
    seen, new_v, new_f = set(), [], []
    for start in list(nxt):
        if start in seen:
            continue
        loop, cur = [], start
        while cur not in seen and cur in nxt:
            seen.add(cur)
            loop.append(cur)
            cur = nxt[cur]
        pts = V2[loop]
        diam = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0))) * unit_scale
        info = {"vertices": len(loop), "diameter_mm": round(diam, 2), "centre": [round(float(x), 4) for x in pts.mean(axis=0)]}
        rep["loops"].append(info)
        if diam > max_hole_mm or cur != start:
            rep.update(valid=False, reason="boundary loop of %.1f mm (limit %.1f) or an unclosed boundary: the reference is open here" % (diam, max_hole_mm))
            continue
        ci = len(V2) + len(new_v)
        new_v.append(pts.mean(axis=0))
        for i in range(len(loop)):
            a, b = loop[i], loop[(i + 1) % len(loop)]
            new_f.append((b, a, ci))                     # the cap runs opposite to the boundary edge
        rep["capped"] += 1
    if new_v:
        V2 = np.vstack([V2, np.array(new_v)])
        F2 = np.vstack([F2, np.array(new_f, np.int64)])
    if rep["valid"]:
        ok, why = closed_manifold_check(V2, F2)
        if not ok:
            rep.update(valid=False, reason="still not closed after capping small loops: " + why)
    return V2, F2, rep


def holes_clear_of(samples, report, min_mm=40.0, unit_scale=1000.0):
    """(ok, nearest_mm): ok when every sample is at least `min_mm` from the centre of every capped loop of a `closed_proxy` report.  After capping, the winding number is exact for the PROXY; the proxy only stands in for the real surface across the cap, so a clearance claim may not
    be made close to a cap.  `nearest_mm` is reported so the standoff is evidence, not an assumption."""
    P = np.asarray(samples, float).reshape(-1, 3)
    nearest = float("inf")
    for lp in report.get("loops", []):
        c = np.asarray(lp["centre"], float)
        nearest = min(nearest, float((np.linalg.norm(P - c, axis=1) * unit_scale).min()))
    return nearest >= min_mm, nearest


def clearance_report(sample_pts, ref_V, ref_F, min_mm, expect_side="outside", unit_scale=1000.0, measure=signed_clearance):
    """status 'pass' only when EVERY sample is valid, on the expected side, and at least `min_mm` from the surface; 'uncertain' when any sample has no defined sign (open / layered reference); else 'fail'.
    `unit_scale` converts the coordinate unit to millimetres (1000 for metres)."""
    if expect_side not in ("outside", "inside"):
        raise ValueError("expect_side must be 'outside' or 'inside'")
    m = measure(ref_V, ref_F, sample_pts)
    d_mm = np.asarray(m["distance"], float) * unit_scale
    want = 1.0 if expect_side == "outside" else -1.0
    valid = np.asarray(m["valid"], bool)
    wrong = valid & (np.asarray(m["sign"]) != want)
    short = valid & ~wrong & (d_mm < min_mm)
    if not valid.all():
        status = "uncertain"
    elif wrong.any() or short.any():
        status = "fail"
    else:
        status = "pass"
    return {"status": status, "domain": m["domain"], "reason": m["reason"], "min_mm_required": float(min_mm), "expect_side": expect_side, "samples": int(len(d_mm)),
            "uncertain_samples": int((~valid).sum()), "wrong_side_samples": int(wrong.sum()), "too_close_samples": int(short.sum()),
            "min_distance_mm": float(d_mm.min()) if len(d_mm) else None, "distance_mm": d_mm, "sign": np.asarray(m["sign"])}
