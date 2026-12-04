"""Part C step 3: the two gate rows for what the decimator used to flatten, and the source-side feature detector they share.

  groove_deviation  - detect the source's fine grooves and ridges (high-curvature lines); measure, at every detected feature point, the distance from that point to the candidate surface.  Limit 0.5 mm (max).
  surface_roughness - the candidate's local normal spread relative to the source's own at the same place; p95 of the ratio over the interior.  Limit 1.5: only roughness the BUILD added counts, a candidate
                      smoother than the sculpt scores below 1.

Both rows are build-vs-source (lesson 202): the sculpt's own detail is never charged to the build.  Neither row moves a limit of any existing row."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from factory.avatar import neck_region as N

GROOVE_LIMIT_MM = 0.5
ROUGHNESS_P95_LIMIT = 1.5
FEATURE_ANGLE_DEG = 28.0           # normal turn within FEATURE_RADIUS_M that makes a vertex a groove/ridge vertex
FEATURE_RADIUS_M = 0.0025
BOUNDARY_MARGIN_M = 0.020          # features/vertices this close to an open ring are not judged: the transition strip (up to about 2 target edges deep) is constructed, with its own rows (ratio, dihedral, grazing), and the source is torn or absent there
ROUGHNESS_FLOOR_DEG = 4.0          # a 6 mm mesh cannot represent the normal field better than this: errors under it are the density window, not roughness


def vertex_normals(v, f):
    v = np.asarray(v, float)
    f = np.asarray(f, np.int64)
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n = np.zeros_like(v)
    for k in range(3):
        np.add.at(n, f[:, k], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1), 1e-18)[:, None]


def _boundary_points(v, f):
    loops = N.boundary_loops(np.asarray(f, np.int64))
    return np.asarray(v, float)[np.concatenate([np.asarray(lp) for lp in loops])] if loops else np.zeros((0, 3))


def detect_features(src_v, src_f, *, angle_deg=FEATURE_ANGLE_DEG, radius_m=FEATURE_RADIUS_M, margin_m=BOUNDARY_MARGIN_M) -> dict:
    """Vertices of the source whose normal turns by more than `angle_deg` against the mean normal of the vertices within `radius_m`: the thin grooves and ridges.  Vertices within `margin_m` of
    an open ring are dropped.  Returns {points, angle_deg (per feature), count, fraction}."""
    v = np.asarray(src_v, float)
    n = vertex_normals(v, src_f)
    tree = cKDTree(v)
    nb = tree.query_ball_point(v, radius_m)
    turn = np.empty(len(v))
    for i, ids in enumerate(nb):
        m = n[ids].mean(axis=0)
        nm = np.linalg.norm(m)
        turn[i] = 90.0 if nm < 1e-9 else float(np.degrees(np.arccos(np.clip(n[i] @ (m / nm), -1.0, 1.0))))
    sel = turn >= angle_deg
    bp = _boundary_points(v, src_f)
    if len(bp):
        sel &= cKDTree(bp).query(v)[0] > margin_m
    return {"points": v[sel], "turn_deg": turn[sel], "count": int(sel.sum()), "fraction": float(sel.mean())}


def groove_deviation_row(cand_v, cand_f, features) -> dict:
    """Exact distance from each detected source feature point to the candidate surface (nearest of the 24 closest candidate faces, point-to-triangle)."""
    from factory.avatar import c5_derive as D
    pts = np.asarray(features["points"], float) if isinstance(features, dict) else np.asarray(features, float)
    if not len(pts):
        return {"features": 0, "max_mm": 0.0, "p95_mm": 0.0, "mean_mm": 0.0, "over_limit": 0, "limit_mm": GROOVE_LIMIT_MM, "note": "the source region has no groove or ridge at the detector's threshold: nothing to deviate from"}
    _p, d, _f = D.SourceSurface(np.asarray(cand_v, float), np.asarray(cand_f, np.int64)).closest(pts, k=24)
    return {"features": int(len(pts)), "max_mm": float(d.max() * 1000), "p95_mm": float(np.percentile(d, 95) * 1000), "mean_mm": float(d.mean() * 1000),
            "over_limit": int((d * 1000 > GROOVE_LIMIT_MM).sum()), "limit_mm": GROOVE_LIMIT_MM}


def _vertex_neighbours(f, n):
    adj = [set() for _ in range(n)]
    for t in np.asarray(f, np.int64):
        for a_, b_ in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            adj[int(a_)].add(int(b_))
            adj[int(b_)].add(int(a_))
    return adj


def roughness_row(cand_v, cand_f, src_v, src_f, *, margin_m=BOUNDARY_MARGIN_M, floor_deg=ROUGHNESS_FLOOR_DEG) -> dict:
    """The candidate's normal error relative to the source's own normal variation at that place, at the candidate's own vertex scale.
    Per interior candidate vertex i: e_i = angle between its normal and the source normal at the closest source point (what the build did to the surface's direction there); s_i = the source's own RMS
    normal spread within r_i of that point (r_i = mean length of i's edges: how much the sculpt itself turns at the scale the candidate samples it).  ratio_i = e_i^2 / max(s_i^2, floor^2): a smooth
    decimation of a detailed sculpt stays well under 1, noise or crumpling added by the build in a place where the sculpt is calm does not.  p95 over the interior (further than `margin_m` from any open ring)."""
    cv = np.asarray(cand_v, float)
    cf = np.asarray(cand_f, np.int64)
    sv = np.asarray(src_v, float)
    cn, sn = vertex_normals(cv, cf), vertex_normals(sv, src_f)
    adj = _vertex_neighbours(cf, len(cv))
    used = np.unique(cf.ravel())
    keep = np.zeros(len(cv), bool)
    keep[used] = True
    bp = _boundary_points(cv, cf)
    if len(bp):
        keep &= cKDTree(bp).query(cv)[0] > margin_m
    idx = np.flatnonzero(keep)
    if not len(idx):
        return {"vertices": 0, "p95_ratio": None, "limit": ROUGHNESS_P95_LIMIT}
    rad = np.array([float(np.linalg.norm(cv[list(adj[int(i)])] - cv[i], axis=1).mean()) for i in idx])
    tree = cKDTree(sv)
    _d, nearest = tree.query(cv[idx])
    err = np.degrees(np.arccos(np.clip((cn[idx] * sn[nearest]).sum(axis=1), -1.0, 1.0)))
    spread = np.empty(len(idx))
    for k, ids in enumerate(tree.query_ball_point(sv[nearest], rad)):
        m = sn[ids].mean(axis=0)
        m = m / max(np.linalg.norm(m), 1e-9)
        ang = np.degrees(np.arccos(np.clip(sn[ids] @ m, -1.0, 1.0)))
        spread[k] = float(np.sqrt((ang ** 2).mean()))
    ratio = (err ** 2) / np.maximum(spread ** 2, floor_deg ** 2)
    worst = np.argsort(-ratio)[:5]
    return {"vertices": int(len(idx)), "p95_ratio": float(np.percentile(ratio, 95)), "p99_ratio": float(np.percentile(ratio, 99)), "fraction_over_4": float((ratio > 4.0).mean()), "max_ratio": float(ratio.max()), "mean_ratio": float(ratio.mean()), "limit": ROUGHNESS_P95_LIMIT, "floor_deg": floor_deg,
            "normal_error_deg_p50": float(np.percentile(err, 50)), "normal_error_deg_p95": float(np.percentile(err, 95)), "source_spread_deg_p50": float(np.percentile(spread, 50)),
            "mean_scale_mm": float(rad.mean() * 1000), "worst_at": [np.round(cv[idx[i]], 4).tolist() for i in worst]}


def problems(groove, rough, strip=False) -> list:
    """`strip` = False leaves the Part E strip_source_deviation row out (callers that predate it); None = required and not measured; a dict = judged."""
    out = []
    if not groove or groove.get("max_mm") is None:
        out.append("groove_deviation: not measured")
    elif groove["max_mm"] > GROOVE_LIMIT_MM:
        out.append(f"groove_deviation: {groove['max_mm']:.2f} mm > {GROOVE_LIMIT_MM} mm along {groove['over_limit']} of {groove['features']} detected source grooves/ridges")
    if not rough or rough.get("p95_ratio") is None:
        out.append("surface_roughness: not measured")
    elif rough["p95_ratio"] > ROUGHNESS_P95_LIMIT:
        out.append(f"surface_roughness: p95 ratio {rough['p95_ratio']:.2f} > {ROUGHNESS_P95_LIMIT}")
    if strip is not False:
        if not strip or strip.get("p95_mm") is None:
            out.append("strip_source_deviation: not measured")
        elif strip["p95_mm"] > STRIP_DEVIATION_P95_LIMIT_MM:
            worst = max((n for n, x in strip["per_ring"].items() if x["p95_mm"] is not None), key=lambda n: strip["per_ring"][n]["p95_mm"])
            out.append(f"strip_source_deviation: p95 {strip['p95_mm']:.2f} mm > {STRIP_DEVIATION_P95_LIMIT_MM} mm (max {strip['max_mm']:.2f}; worst ring {worst} p95 {strip['per_ring'][worst]['p95_mm']:.2f})")
    return out


def measure(cand_v, cand_f, src_v, src_f) -> dict:
    """Both rows for one candidate against its source region: {"groove_deviation": ..., "surface_roughness": ...} (what `neck_region.neck_metrics` stores and `problems` judges)."""
    feats = detect_features(src_v, src_f)
    return {"groove_deviation": groove_deviation_row(cand_v, cand_f, feats) | {"detected_features": feats["count"], "feature_fraction": feats["fraction"]},
            "surface_roughness": roughness_row(cand_v, cand_f, src_v, src_f)}


# ------------------------------------------------------------------------------------------------------------------------------------------------ Part E E1: strip_source_deviation
STRIP_DEVIATION_P95_LIMIT_MM = 0.5
STRIP_ROWS = 4                     # vertex rings counted from an open ring: the loft rows (the first interior row beyond them is a decimated-mesh row on the source)
STRIP_PROJECT_WINDOW_M = 0.003     # loft-then-project: a loft vertex moves onto the source only when the nearest source point is this close; a farther one is left and counted


def boundary_depths(faces, ring_ids, n_vertices, rows=STRIP_ROWS):
    """Graph depth of every vertex from the ring (ring = 0); vertices deeper than `rows` get -1."""
    f = np.asarray(faces, np.int64)
    nb = [set() for _ in range(n_vertices)]
    for t in f:
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            nb[int(a)].add(int(b))
            nb[int(b)].add(int(a))
    depth = -np.ones(n_vertices, np.int64)
    frontier = [int(i) for i in ring_ids]
    for i in frontier:
        depth[i] = 0
    for d in range(1, rows + 1):
        nxt = []
        for i in frontier:
            for j in nb[i]:
                if depth[j] < 0:
                    depth[j] = d
                    nxt.append(j)
        frontier = nxt
    return depth


def strip_source_deviation_row(cand_v, cand_f, ring_loops, source, *, rows=STRIP_ROWS, limit_mm=STRIP_DEVIATION_P95_LIMIT_MM) -> dict:
    """Part E E1 detector.  For every open ring, the vertices on the next `rows` rings of the graph (the strip: the ring itself is not judged, it is owned by the cut) are measured against the registered source
    (exact point-to-triangle, `source` = a c5_derive.SourceSurface).  p95 and max of the distance, overall and per ring.  A strip built by a straight loft leaves the source across a crease; one that was projected does not."""
    v = np.asarray(cand_v, float)
    out, allv = {}, []
    for name, ids in ring_loops.items():
        depth = boundary_depths(cand_f, ids, len(v), rows)
        strip = np.flatnonzero(depth > 0)
        if not len(strip):
            out[name] = {"vertices": 0, "p95_mm": None, "max_mm": None}
            continue
        _q, d, _f = source.closest(v[strip], k=96)
        d = np.asarray(d, float) * 1000.0
        allv.append(d)
        out[name] = {"vertices": int(len(strip)), "p95_mm": float(np.percentile(d, 95)), "max_mm": float(d.max())}
    cat = np.concatenate(allv) if allv else np.zeros(0)
    return {"p95_mm": float(np.percentile(cat, 95)) if len(cat) else None, "max_mm": float(cat.max()) if len(cat) else None, "vertices": int(len(cat)), "rows": int(rows), "limit_p95_mm": limit_mm,
            "per_ring": out, "pass": bool(len(cat) and np.percentile(cat, 95) <= limit_mm)}


def project_strip_rows(vertices, faces, ring_ids_by_name, source, *, rows=STRIP_ROWS, window_m=STRIP_PROJECT_WINDOW_M, keep=None) -> dict:
    """Loft-then-project (Part E E1).  Every vertex at graph depth 1..rows-1 from an open ring (the loft rows between the ring and the first row; depth `rows` is the decimated row, already on the source) moves to
    the nearest point of the source when that point is within `window_m`; otherwise it stays and is counted.  Ring vertices (depth 0) are never moved; `keep` = extra vertex ids that must not move.  The move is
    to the nearest point, which is the surface-normal projection the order describes (the closest point is the foot of the normal)."""
    v = np.array(vertices, float)
    pinned = np.zeros(len(v), bool)
    allowed = np.zeros(len(v), bool)
    for ids in ring_ids_by_name.values():
        pinned[np.asarray(ids, np.int64)] = True
        depth = boundary_depths(faces, ids, len(v), rows)
        allowed |= (depth > 0) & (depth < rows)
    if keep is not None:
        pinned[np.asarray(keep, np.int64)] = True
    sel = np.flatnonzero(allowed & ~pinned)
    moved = left = 0
    max_move = 0.0
    if len(sel):
        q, d, _f = source.closest(v[sel], k=96)
        q, d = np.asarray(q, float), np.asarray(d, float)
        ok = d <= window_m
        v[sel[ok]] = q[ok]
        moved, left = int(ok.sum()), int((~ok).sum())
        max_move = float(d[ok].max() * 1000.0) if ok.any() else 0.0
    return {"vertices": v, "report": {"rows": int(rows), "window_mm": window_m * 1000.0, "candidates": int(len(sel)), "projected": moved, "left_in_place": left, "max_move_mm": max_move}}
