"""Part C step 1: an interface ring of the torso resampled at the density rule, and the band around it re-lofted.

The hip rings (leg openings squared up by `square_up_openings`, edges 2.8-15 mm) and the tail-root ring (a hole planarized and sliver-collapsed, 27 vertices, 5.5-18 mm) came out of the chain with
UNEVEN spacing: build-introduced irregularity, not the sculpt's.  `resample_ring` takes any closed boundary loop (no plane or axis assumption):

  1. the ring polyline is sampled evenly at `spacing_m` (count = perimeter / spacing); the samples lie ON the polyline, so the ring plane, planarity and the ring's own outline are unchanged;
  2. the faces within `rows` graph rows of the ring are removed, leaving a band loop of existing mesh vertices (none of them moved);
  3. ring and band loop are lofted with rows following the count schedule, every strip triangulated by arclength fraction (`strip_by_arclength`), the intermediate rows relaxed, diagonals flipped
     where that takes a dihedral or ratio out;
  4. several phases of the even sampling are built and the one with the fewest bad-ratio faces, then the smallest dihedral, is kept.

Only the ring and the band around it change.  `parent` maps every output vertex to the input vertex it descends from (a new row vertex descends from the nearest band vertex), so zone and source-face
arrays follow."""
from __future__ import annotations

import numpy as np

from factory.avatar import c5_derive as D
from factory.avatar import c007_seamless as C
from factory.avatar import region_retopo


class RingCleanError(RuntimeError):
    pass


def _depths(faces, n_vertices, seeds):
    adj = [set() for _ in range(int(n_vertices))]
    for t in faces:
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            adj[int(a)].add(int(b))
            adj[int(b)].add(int(a))
    depth = np.full(int(n_vertices), 10 ** 6, np.int64)
    frontier = [int(s) for s in seeds]
    depth[frontier] = 0
    k = 0
    while frontier:
        k += 1
        nxt = []
        for u in frontier:
            for w in adj[u]:
                if depth[w] > k:
                    depth[w] = k
                    nxt.append(w)
        frontier = nxt
    return depth


def _signed_turn(points, normal):
    p = np.asarray(points, float)
    a = np.cross(p, np.roll(p, -1, axis=0)).sum(axis=0)
    return float(a @ normal)


def _fractions(points):
    return C._row_fractions(points)


def edge_stats_mm(points):
    p = np.asarray(points, float)
    e = np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1) * 1000.0
    return {"min": float(e.min()), "median": float(np.median(e)), "max": float(e.max()), "max_over_min": float(e.max() / max(e.min(), 1e-9))}


def _build(v, f, ring, depth, target, rows, max_step_ratio, project):
    n_old = len(v)
    drop = depth[f].min(axis=1) < rows                        # a face with a vertex inside the band goes
    kept = f[~drop]
    if not len(kept):
        raise RingCleanError("the band removed the whole mesh")
    original_boundaries = {frozenset(map(int, lp)) for lp in D.boundary_loops_tri(f)}
    ring_centre = v[np.asarray(ring)].mean(axis=0)
    new_loops = [lp for lp in D.boundary_loops_tri(kept) if frozenset(map(int, lp)) not in original_boundaries]
    if not new_loops:
        raise RingCleanError("the band cut exposed no new loop")
    loop = min(new_loops, key=lambda lp: float(np.linalg.norm(v[np.asarray(lp)].mean(axis=0) - ring_centre)))
    inner = v[np.asarray(loop, np.int64)]
    # same direction, start near the target's first sample
    c, nrm = _plane(target)
    if _signed_turn(inner, nrm) * _signed_turn(target, nrm) < 0:
        loop = list(reversed(loop))
        inner = inner[::-1]
    s = int(np.argmin(np.linalg.norm(inner - target[0], axis=1)))
    loop = list(loop[s:]) + list(loop[:s])
    inner = np.roll(inner, -s, axis=0)
    ordered = np.asarray(loop, np.int64)
    schedule = region_retopo.count_schedule(len(inner), len(target), max_step_ratio=float(max_step_ratio), hold=0)
    schedule = schedule + [schedule[-1]] * max(0, int(rows) - (len(schedule) - 1))
    fair = C.fair_closed_loop_3d(inner, iterations=10)
    a_t, b_t = _fractions(fair), _fractions(target)
    rows_pts = []
    for index, cnt in enumerate(schedule):
        alpha = index / max(len(schedule) - 1, 1)
        if index == 0:
            rows_pts.append(inner.copy())
        elif index == len(schedule) - 1:
            rows_pts.append(target.copy())
        else:
            tq = np.arange(int(cnt), dtype=float) / int(cnt)
            rows_pts.append((1.0 - alpha) * C._sample_closed(fair, a_t, tq) + alpha * C._sample_closed(target, b_t, tq))
    points = v.tolist()
    ids_by_row = [ordered]
    for r in range(1, len(rows_pts)):
        ids = np.arange(len(points), len(points) + len(rows_pts[r]), dtype=np.int64)
        points.extend(rows_pts[r].tolist())
        ids_by_row.append(ids)
    adapter = []
    for r in range(len(rows_pts) - 1):
        ta = a_t if r == 0 else _fractions(rows_pts[r])
        tb = _fractions(rows_pts[r + 1])
        for tri in C.strip_by_arclength(ta, tb):
            adapter.append([int(ids_by_row[r][k] if which == "a" else ids_by_row[r + 1][k]) for which, k in tri])
    adapter, _w = D.copy_component_winding_from_boundary(kept, ordered.tolist(), np.asarray(adapter, np.int64))
    pts = np.asarray(points, float)
    free = np.zeros(len(pts), bool)
    for ids in ids_by_row[1:-1]:
        free[ids] = True
    if free.any():
        if project is not None:
            pts[free] = np.asarray(project(pts[free]), float)
        else:
            pts = D.taubin_tri(pts, adapter, free, iters=20)
    all_tris = np.vstack([kept, adapter])
    flippable = np.r_[np.zeros(len(kept), bool), np.ones(len(adapter), bool)]
    fl = C.flip_edges_to_reduce_dihedral(pts, all_tris, flippable)
    all_tris = fl["faces"]
    fr = C.flip_edges_to_reduce_face_ratio(pts, all_tris, flippable)
    all_tris = fr["faces"]
    strip = all_tris[len(kept):]
    tri = pts[strip]
    lens = np.stack([np.linalg.norm(tri[:, i] - tri[:, (i + 1) % 3], axis=1) for i in range(3)], 1)
    ratio = lens.max(1) / np.maximum(lens.min(1), 1e-12)
    cr = np.cross(pts[all_tris[:, 1]] - pts[all_tris[:, 0]], pts[all_tris[:, 2]] - pts[all_tris[:, 0]])
    unit = cr / np.maximum(np.linalg.norm(cr, axis=1), 1e-18)[:, None]
    emap = {}
    for k, t in enumerate(all_tris):
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            emap.setdefault((min(int(a), int(b)), max(int(a), int(b))), []).append(k)
    dih = [float(np.degrees(np.arccos(np.clip(unit[a] @ unit[b], -1, 1)))) for fl_ in emap.values() if len(fl_) == 2 for a, b in [fl_] if max(a, b) >= len(kept)]
    return {"points": pts, "faces": all_tris, "ring_ids": ids_by_row[-1], "ordered_inner": ordered, "strip_faces": int(len(strip)),
            "bad_ratio": int((ratio > 3.6).sum()), "ratio_max": float(ratio.max()), "dihedral_max": float(max(dih) if dih else 0.0), "schedule": list(map(int, schedule)), "n_old": n_old}


def _plane(points):
    p = np.asarray(points, float)
    c = p.mean(axis=0)
    n = np.linalg.svd(p - c, full_matrices=False)[2][-1]
    return c, n


def resample_ring(vertices, faces, ring, *, spacing_m, rows=2, max_step_ratio=1.45, project=None, phases=tuple(i / 10.0 for i in range(10))) -> dict:
    v = np.asarray(vertices, float)
    f = np.asarray(faces, np.int64)
    ring = [int(x) for x in ring]
    P = v[np.asarray(ring)]
    perimeter = float(np.linalg.norm(np.roll(P, -1, axis=0) - P, axis=1).sum())
    count = max(8, int(round(perimeter / float(spacing_m))))
    depth = _depths(f, len(v), ring)
    tried, best = [], None
    for ph in phases:
        target = C._even_closed(P, count, phase=ph)
        try:
            out = _build(v, f, ring, depth, target, int(rows), max_step_ratio, project)
        except (RingCleanError, ValueError, RuntimeError) as e:
            tried.append({"phase": ph, "error": str(e)[:120]})
            continue
        key = (out["bad_ratio"], out["dihedral_max"], out["ratio_max"])
        tried.append({"phase": ph, "bad_ratio": out["bad_ratio"], "ratio_max": round(out["ratio_max"], 2), "dihedral_max": round(out["dihedral_max"], 1)})
        if best is None or key < best[0]:
            best = (key, ph, out)
    if best is None:
        raise RingCleanError("no phase of the even ring could be lofted: " + str(tried))
    _key, phase, out = best
    pts, tris = out["points"], out["faces"]
    used = np.unique(tris.ravel())
    remap = np.full(len(pts), -1, np.int64)
    remap[used] = np.arange(len(used))
    new_points = pts[used]
    inner = np.asarray(out["ordered_inner"], np.int64)
    parent = np.empty(len(used), np.int64)
    for k, old in enumerate(used):
        if old < out["n_old"]:
            parent[k] = old
        else:
            parent[k] = inner[int(np.argmin(np.linalg.norm(pts[inner] - pts[old], axis=1)))]
    return {"vertices": new_points, "faces": remap[tris], "parent": parent, "ring": remap[np.asarray(out["ring_ids"], np.int64)].tolist(),
            "report": {"ring_before": len(ring), "ring_after": int(count), "edge_mm_before": edge_stats_mm(P), "edge_mm_after": edge_stats_mm(new_points[remap[np.asarray(out["ring_ids"], np.int64)]]),
                       "rows": int(rows), "schedule": out["schedule"], "strip_faces": out["strip_faces"], "ratio_max": out["ratio_max"], "dihedral_max": out["dihedral_max"], "phase": float(phase), "phases_tried": tried}}


def extrude_ring(vertices, faces, ring, *, axis, row_len_m, margin_m=0.002, taubin_iters=40) -> dict:
    """Extrude a boundary ring along `axis` to a plane PERPENDICULAR to it (every vertex moves along the axis onto the plane, in rows about `row_len_m` long), the way the leg openings are squared up.
    The plane sits `margin_m` beyond the ring's farthest vertex along the axis, so every vertex moves by at least `margin_m`.  The new end ring is planar and perpendicular to the axis; the rows
    between are relaxed (the ring and the end ring stay put).  Returns {vertices, faces, ring (the new end ring), parent (old vertex id per new vertex), report}."""
    v = np.asarray(vertices, float)
    f = np.asarray(faces, np.int64)
    ring = [int(x) for x in ring]
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    P = v[np.asarray(ring)]
    c = P.mean(axis=0)
    proj = (P - c) @ a
    if float(np.median(proj)) < float(np.mean(proj)) - 1e9:
        raise RingCleanError("unreachable")
    plane = float(proj.max()) + float(margin_m)
    s_i = plane - proj
    # the axis must point away from the body: the ring's neighbours lie behind the plane
    nbr = np.unique(f[np.isin(f, ring).any(axis=1)].ravel())
    nbr = nbr[~np.isin(nbr, ring)]
    if len(nbr) and float(((v[nbr] - c) @ a).mean()) > float(proj.mean()):
        raise RingCleanError("the axis points into the body: the ring's neighbours lie ahead of the ring along it")
    K = max(1, int(np.ceil(float(s_i.max()) / float(row_len_m))))
    pts = v.tolist()
    parent = list(range(len(v)))
    prev = list(ring)
    strips = []
    rows = [list(ring)]
    for k in range(1, K + 1):
        ids = []
        for j, x in enumerate(ring):
            q = v[x] + a * s_i[j] * (k / K)
            pts.append(q.tolist())
            parent.append(x)
            ids.append(len(pts) - 1)
        for i in range(len(ring)):
            a_, b_ = prev[i], prev[(i + 1) % len(ring)]
            c_, d_ = ids[(i + 1) % len(ring)], ids[i]
            strips.extend(([a_, b_, c_], [a_, c_, d_]))
        prev = ids
        rows.append(ids)
    strip, _w = D.copy_component_winding_from_boundary(f, ring, np.asarray(strips, np.int64))
    F2 = np.vstack([f, strip])
    V2 = np.asarray(pts, float)
    free = np.zeros(len(V2), bool)
    for ids in rows[1:-1]:
        free[ids] = True
    if free.any():
        V2 = D.taubin_tri(V2, F2, free, iters=int(taubin_iters))
    end = rows[-1]
    return {"vertices": V2, "faces": F2, "ring": end, "parent": np.asarray(parent, np.int64),
            "report": {"rows": K, "extruded_mm": {"min": float(s_i.min() * 1000), "max": float(s_i.max() * 1000)}, "axis": a.tolist(), "end_ring_planarity_mm": float(np.abs((V2[end] - V2[end].mean(0)) @ a).max() * 1000)}}
