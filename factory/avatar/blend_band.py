"""Part F F1: the torso's authored-zone blend band.

The torso's pelvis/tail zone is authored under-garment skin that lies ~10 mm INSIDE the registered master over many rows.  The hip rings and the tail root are cut on that
zone, so the neighbouring regions (whose source begins ON the master) have to climb the gap from the wrong side.  The order (Part F F1) makes the torso end the zone on the
master before it hands a ring over: over the last `BAND_M` of surface before each affected ring the authored skin is blended C1-smoothly out to the master surface
(0 % at the band edge, 100 % at the ring).  The ring vertices land on the master AND stay on their cut plane (alternating projection), so the ring is still one planar loop.

Nothing here reads or changes a gate limit.  `blend_band_c1_row` is the new detector: the largest normal change across any edge that straddles the band edge, limit `C1_LIMIT_DEG`.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph as cg

BAND_M = 0.030
C1_LIMIT_DEG = 15.0
AUTHORED_MIN_OFFSET_MM = 3.0            # a ring whose median distance from the master is above this sits inside the authored zone


def _graph(v, f):
    e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    w = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)
    g = sp.coo_matrix((w, (e[:, 0], e[:, 1])), shape=(len(v),) * 2).tocsr()
    return g.maximum(g.T)


def surface_distance(vertices, faces, ring_ids) -> np.ndarray:
    """Distance along the mesh surface (edge lengths, metres) from the nearest vertex of `ring_ids`."""
    v = np.asarray(vertices, float)
    return cg.dijkstra(_graph(v, np.asarray(faces, np.int64)), indices=np.asarray(ring_ids, np.int64), min_only=True)


def smoothstep_weight(d, band_m=BAND_M):
    """C1 blend weight: 1 at the ring (d = 0), 0 at the band edge (d >= band_m), zero slope at both ends."""
    t = np.clip(1.0 - np.asarray(d, float) / band_m, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def linear_weight(d, band_m=BAND_M):
    """The NEGATIVE CONTROL profile: continuous but with a slope jump at the band edge, so it must fail the C1 row."""
    return np.clip(1.0 - np.asarray(d, float) / band_m, 0.0, 1.0)


def authored_zone_declaration(vertices, faces, rings, source) -> dict:
    """HOST-PLAN declaration: the authored zone's offset from the master and which open rings sit inside it, by measurement."""
    v = np.asarray(vertices, float)
    off = np.asarray(source.closest(v, k=96)[1], float) * 1000.0
    inside = off > AUTHORED_MIN_OFFSET_MM
    per_ring, affected = {}, []
    for name, ids in rings.items():
        ids = np.asarray(ids if not isinstance(ids[0], list) else [x for lp in ids for x in lp], np.int64)
        med = float(np.median(off[ids]))
        per_ring[name] = {"ring_vertices": int(len(ids)), "median_offset_mm": round(med, 3), "max_offset_mm": round(float(off[ids].max()), 3), "inside_authored_zone": bool(med > AUTHORED_MIN_OFFSET_MM)}
        if med > AUTHORED_MIN_OFFSET_MM:
            affected.append(name)
    ins = off[inside] if inside.any() else np.zeros(1)
    return {"offset_from_master_mm": {"median": round(float(np.median(ins)), 3), "p95": round(float(np.percentile(ins, 95)), 3), "max": round(float(off.max()), 3)},
            "authored_vertices": int(inside.sum()), "total_vertices": int(len(v)), "threshold_mm": AUTHORED_MIN_OFFSET_MM, "rings": per_ring, "rings_inside": affected,
            "boundary": "every vertex more than the threshold from the master; the zone's upper edge is the skin/under-garment join at the hem plane (upper-girdle ring and everything above it are on the master)"}


def _ring_plane(points):
    c = points.mean(axis=0)
    _u, _s, vh = np.linalg.svd(points - c, full_matrices=False)
    return c, vh[-1]


def _land_ring(points, centre, normal, source, *, planar=True, iterations=30, evenings=6):
    """Land the ring ON the master.  planar=True keeps it IN its cut plane (alternating projection with the plane); planar=False lands it on the master alone and then evens the spacing along the loop.

    The tail root needs planar=False: its cut plane is 54 degrees off the tail axis (Part D D0), so a ring held in that plane slides 24 mm around the funnel and folds.  `points` is the loop in order."""
    def land(q, n_it):
        for _ in range(n_it):
            q = np.asarray(source.closest(q, k=96)[0], float)
            if planar:
                q = q - ((q - centre) @ normal)[:, None] * normal
        return q
    p = land(np.asarray(points, float), iterations)
    if not planar:
        for _ in range(evenings):
            p = np.asarray(source.closest(0.5 * p + 0.25 * (np.roll(p, 1, axis=0) + np.roll(p, -1, axis=0)), k=96)[0], float)
    return p


def _smooth_field(u, faces, free, iterations):
    """Uniform Laplacian smoothing of the vector field `u` on the vertices flagged `free` (the rest are held)."""
    f = np.asarray(faces, np.int64)
    e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    a = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(u),) * 2).tocsr()
    a = ((a + a.T) > 0).astype(float)
    deg = np.asarray(a.sum(axis=1)).ravel()
    out = u.copy()
    for _ in range(iterations):
        avg = (a @ out) / np.maximum(deg, 1)[:, None]
        out[free] = avg[free]
    return out


def apply_blend_band(vertices, faces, rings, source, affected, *, band_m=BAND_M, weight=smoothstep_weight, iterations=30, smooth_iterations=60, margin_m=0.015, nonplanar=("tail-root",)) -> dict:
    """Blend the authored skin out to the master over `band_m` before every ring in `affected`.  Returns new vertices (float64) and a report.

    A vertex at surface distance d from the nearest affected ring moves to p + w(d) (m - p), m = the nearest point of the master.  The ring vertices (w = 1) are then alternated between the master and
    their ring's own cut plane, so a ring lands ON the master and stays planar.  Vertices of the other rings and everything farther than `band_m` are not touched (the caller proves it by sha)."""
    v0 = np.asarray(vertices, float)
    f = np.asarray(faces, np.int64)
    ring_ids = {n: np.asarray(rings[n], np.int64) for n in affected}
    allr = np.unique(np.concatenate(list(ring_ids.values()))) if ring_ids else np.zeros(0, np.int64)
    d = surface_distance(v0, f, allr) if len(allr) else np.full(len(v0), np.inf)
    w = np.where(d < band_m, weight(d, band_m), 0.0)
    sel = np.flatnonzero(w > 0)
    v = v0.copy()
    # the displacement field toward the master: the nearest master point jumps across a crease, so the field is smoothed over the band and a margin before the weight is applied.  The ring
    # vertices carry their own target (on the master AND on the cut plane, by alternating projection) and are held while the rest of the field relaxes toward them.
    reach = np.flatnonzero(d < band_m + margin_m)
    q, _dist, _f = source.closest(v0[reach], k=96)
    u = np.zeros_like(v0)
    u[reach] = np.asarray(q, float) - v0[reach]
    free = np.zeros(len(v0), bool)
    free[reach] = True
    plane_dev = {}
    for name, ids in ring_ids.items():
        c, n = _ring_plane(v0[ids])
        p = _land_ring(v0[ids], c, n, source, planar=name not in nonplanar, iterations=iterations)
        u[ids] = p - v0[ids]
        free[ids] = False
        plane_dev[name] = (c, n, p)
    u = _smooth_field(u, f, free, smooth_iterations)
    v[sel] = v0[sel] + w[sel, None] * u[sel]
    v, fold_report = _relax_folds(v0, v, f, ring_mask=np.isin(np.arange(len(v0)), allr))
    ring_report = {}
    for name, (c, n, p) in plane_dev.items():
        ids = ring_ids[name]
        ring_report[name] = {"planar_before_mm": round(float(np.abs((v0[ids] - c) @ n).max()) * 1000.0, 5), "planar_after_mm": round(float(np.abs((v[ids] - c) @ n).max()) * 1000.0, 5),
                             "on_master_mm_max": round(float(np.asarray(source.closest(v[ids], k=96)[1], float).max()) * 1000.0, 4),
                             "ring_move_mm_median": round(float(np.median(np.linalg.norm(v[ids] - v0[ids], axis=1))) * 1000.0, 3)}
    plane_dev = ring_report
    move = np.linalg.norm(v - v0, axis=1)
    return {"vertices": v, "distance": d, "weight": w,
            "report": {"band_mm": band_m * 1000.0, "profile": getattr(weight, "__name__", "custom"), "affected_rings": list(affected), "vertices_in_band": int(len(sel)),
                       "fold_relax": fold_report, "vertices_moved": int((move > 0).sum()), "max_move_mm": round(float(move.max()) * 1000.0, 3), "ring_planarity": plane_dev}}


def folded_faces(v0, v1, faces, *, min_cos=0.3):
    """Faces whose normal turned by more than acos(min_cos) against the pre-blend mesh (a fold-over), or collapsed to under a tenth of their area."""
    f = np.asarray(faces, np.int64)
    n0 = np.cross(v0[f[:, 1]] - v0[f[:, 0]], v0[f[:, 2]] - v0[f[:, 0]])
    n1 = np.cross(v1[f[:, 1]] - v1[f[:, 0]], v1[f[:, 2]] - v1[f[:, 0]])
    a0, a1 = np.linalg.norm(n0, axis=1), np.linalg.norm(n1, axis=1)
    cs = (n0 * n1).sum(axis=1) / np.maximum(a0 * a1, 1e-30)
    return np.flatnonzero((cs < min_cos) | (a1 < 0.1 * a0))


def _relax_folds(v0, v1, faces, *, ring_mask, rounds=60):
    """Smooth the free vertices of any folded face and their neighbours (never a ring vertex) until no face is folded; a report of what was needed."""
    f = np.asarray(faces, np.int64)
    v = v1.copy()
    e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    a = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(v),) * 2).tocsr()
    a = ((a + a.T) > 0).astype(float)
    deg = np.asarray(a.sum(axis=1)).ravel()
    first = int(len(folded_faces(v0, v, f)))
    used = 0
    for used in range(rounds):
        bad = folded_faces(v0, v, f)
        if not len(bad):
            break
        grow = np.zeros(len(v), bool)
        grow[np.unique(f[bad])] = True
        grow = (a @ grow.astype(float)) > 0
        grow &= ~ring_mask
        avg = (a @ v) / np.maximum(deg, 1)[:, None]
        v[grow] = 0.5 * v[grow] + 0.5 * avg[grow]
    return v, {"folded_before": first, "folded_after": int(len(folded_faces(v0, v, f))), "rounds": int(used)}


def _face_normals(v, f):
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    return n / np.maximum(np.linalg.norm(n, axis=1), 1e-30)[:, None]


def blend_band_c1_row(vertices, faces, ring_ids, original_vertices, *, band_m=BAND_M, limit_deg=C1_LIMIT_DEG, half_m=0.003, sector=6) -> dict:
    """The C1 detector.  A blend is C1 across the band edge when it introduces no turn of the surface there: the faces just inside the edge (surface distance in [band - half, band)) must keep the
    normal they had before the blend.  For each patch (a run of `sector` neighbouring ring vertices carried outward by surface distance) the mean angle between the blended and the original face normals
    over those faces; max / p99 over the patches, limit `limit_deg`.  A profile with a slope jump at the edge (the linear negative control) turns the surface there by atan(offset / band); a smoothstep by
    almost nothing.  `ring_ids` = the ring vertices the band belongs to; `original_vertices` = the mesh before the blend."""
    v = np.asarray(vertices, float)
    v0 = np.asarray(original_vertices, float)
    f = np.asarray(faces, np.int64)
    rid = np.asarray(ring_ids, np.int64)
    dist, _pred, src = cg.dijkstra(_graph(v0, f), indices=rid, min_only=True, return_predecessors=True)
    slot = np.full(len(v), -1, np.int64)
    slot[rid] = np.arange(len(rid))
    patch = np.where(src >= 0, slot[np.maximum(src, 0)] // sector, -1)
    n1, n0 = _face_normals(v, f), _face_normals(v0, f)
    turn = np.degrees(np.arccos(np.clip((n1 * n0).sum(axis=1), -1.0, 1.0)))
    cd = dist[f].mean(axis=1)
    pf = patch[f[:, 0]]
    ok = (patch[f[:, 0]] == patch[f[:, 1]]) & (patch[f[:, 1]] == patch[f[:, 2]]) & (pf >= 0) & (cd >= band_m - half_m) & (cd < band_m)
    angles = [float(turn[ok & (pf == pid)].mean()) for pid in np.unique(pf[ok]) if (ok & (pf == pid)).sum() >= 2]
    ang = np.asarray(angles)
    mx = float(ang.max()) if len(ang) else None
    return {"patches": int(len(ang)), "max_deg": mx, "p99_deg": float(np.percentile(ang, 99)) if len(ang) else None, "limit_deg": limit_deg, "half_window_mm": half_m * 1000.0,
            "pass": bool(len(ang) and mx <= limit_deg)}
