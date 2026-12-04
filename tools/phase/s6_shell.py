"""S6-T: the garment shell's designed openings and the open-edge census (hard detector T1).

A garment shell has EXACTLY its designed openings -- waist top, two cuff bottoms, one tail port -- each a single clean rim loop; every other boundary edge is a defect.

  boundary_loops(F)        the boundary edge loops of a triangle mesh
  census(F, expected)      {"loops": n, "loop_sizes": [...], "other_boundary_edges": ..., "pass": loops == expected and every loop is a clean simple cycle}
  open_generation(...)     cut the designed openings out of the CLOSED generation (a solid made by the image-to-3D): the waist lid, the two cuff-hole lids, the tail port; returns the open faces
  tail_profile(...)        the ship body's tail axis and radius per height (from the tail part)
"""
from __future__ import annotations

import numpy as np

EXPECTED_RIMS = 4


def boundary_edges(F):
    e = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    u, inv, c = np.unique(e, axis=0, return_inverse=True, return_counts=True)
    return u[c == 1], int((c > 2).sum())


def boundary_loops(F):
    """Boundary loops as vertex-index lists; a vertex with more than two boundary edges (a pinch) ends a loop as non-simple (reported by census)."""
    be, _ = boundary_edges(F)
    adj = {}
    for a, b in be:
        adj.setdefault(int(a), []).append(int(b))
        adj.setdefault(int(b), []).append(int(a))
    seen = set()
    loops = []
    for start in adj:
        if start in seen:
            continue
        loop, prev, cur = [start], None, start
        seen.add(start)
        while True:
            nxt = [n for n in adj[cur] if n != prev and n not in seen]
            if not nxt:
                break
            prev, cur = cur, nxt[0]
            loop.append(cur)
            seen.add(cur)
        loops.append(loop)
    return loops


def census(F, expected=EXPECTED_RIMS, min_loop_edges=8):
    """The T1 detector.  A pass needs exactly `expected` loops, each simple (no pinch vertex) and longer than `min_loop_edges` (a short loop is a pinhole), and no non-manifold edge."""
    be, nonman = boundary_edges(F)
    loops = boundary_loops(F)
    deg = {}
    for a, b in be:
        deg[int(a)] = deg.get(int(a), 0) + 1
        deg[int(b)] = deg.get(int(b), 0) + 1
    pinch = sum(1 for v in deg.values() if v > 2)
    sizes = sorted((len(l) for l in loops), reverse=True)
    pinholes = [s for s in sizes if s <= min_loop_edges]
    ok = len(loops) == expected and pinch == 0 and nonman == 0 and not pinholes
    return {"loops": len(loops), "expected": expected, "loop_sizes": sizes, "boundary_edges": int(len(be)), "pinch_vertices": int(pinch), "nonmanifold_edges": int(nonman), "pinholes": pinholes, "pass": bool(ok)}


def face_normals_areas(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    a = np.linalg.norm(n, axis=1) / 2.0
    n = n / (np.linalg.norm(n, axis=1)[:, None] + 1e-30)
    return n, a


def _polygon_contains(poly, pts):
    """Even-odd point-in-polygon for 2D pts against a closed polygon (vectorised over points)."""
    x, y = pts[:, 0], pts[:, 1]
    inside = np.zeros(len(pts), bool)
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        cond = ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / (yj - yi + 1e-30) + xi)
        inside ^= cond
        j = i
    return inside


def tail_profile(BV, tail_mask, z_hi=None, bin_m=0.01, extend_to=0.94):
    """(z, centre_xy, radius) of the ship body's tail per height bin (the tail hangs behind the legs, so it is profiled by z)."""
    T = BV[tail_mask]
    z_hi = z_hi if z_hi is not None else T[:, 2].max()
    rows = []
    for z in np.arange(T[:, 2].min() + bin_m, z_hi + 1e-9, bin_m):
        s = T[np.abs(T[:, 2] - z) < bin_m / 2]
        if len(s) < 6:
            continue
        c = s[:, :2].mean(0)
        rows.append((z, c[0], c[1], float(np.linalg.norm(s[:, :2] - c, axis=1).mean())))
    rows = np.array(rows)
    if extend_to is not None and rows[:, 0].max() < extend_to:
        # the tail continues up into the pelvis: extend its axis along the line through its last 10 cm (the garment's back wall crosses the tail at the ROOT, above the visible part)
        last = rows[rows[:, 0] > rows[:, 0].max() - 0.10]
        zz = last[:, 0]
        cx = np.polyfit(zz, last[:, 1], 1)
        cy = np.polyfit(zz, last[:, 2], 1)
        rad = float(last[-3:, 3].mean())
        ext = [(z, np.polyval(cx, z), np.polyval(cy, z), rad) for z in np.arange(rows[:, 0].max() + bin_m, extend_to + 1e-9, bin_m)]
        rows = np.vstack([rows, np.array(ext)])
    return rows


def open_generation(V, F, anchors, tail_prof=None, *, tail_gap_m=0.003, waist_cut_m=0.06):
    """V (aligned, z-up, metres), F closed welded generation.  Returns (keep_mask over F, info): the faces that remain once the waist lid, the cuff-hole lids and the tail port are cut."""
    n, a = face_normals_areas(V, F)
    C = V[F].mean(1)
    keep = np.ones(len(F), bool)
    info = {}
    # --- waist opening: the generation is a closed solid that narrows toward a lid at the top; a horizontal plane cut `waist_cut_m` below the top plane removes the lid and leaves ONE clean rim loop
    #     (the ship torso passes through it).  Measured: planes at 0.93/0.95/0.99 left extra loops, 0.97 left one.
    zt = V[:, 2].max()
    lid = np.flatnonzero(C[:, 2] > zt - waist_cut_m)
    keep[lid] = False
    info["waist"] = {"top_plane_z": float(zt), "cut_z": float(zt - waist_cut_m), "faces_removed": int(len(lid))}
    # --- cuff-hole lids: faces inside the ring's hole column, above the ring bottom
    zb = anchors["z_bottom"]
    cuffs = {}
    for sgn in (1, -1):
        ring = np.flatnonzero((C[:, 2] < zb + 0.03) & (C[:, 0] * sgn > 0.05))
        axis = C[ring, :2].mean(0)
        r = np.linalg.norm(C[ring, :2] - axis, axis=1)
        r_in = float(np.percentile(r, 2))
        rr = np.linalg.norm(C[:, :2] - axis, axis=1)
        lidf = np.flatnonzero((rr < r_in - 0.0008) & (C[:, 2] > zb + 0.005) & (C[:, 2] < zb + 0.16) & (C[:, 0] * sgn > 0.02))
        keep[lidf] = False
        cuffs["L" if sgn > 0 else "R"] = {"axis_xy": axis.tolist(), "inner_radius_m": r_in, "lid_faces": int(len(lidf))}
    info["cuffs"] = cuffs
    # --- tail port: faces closer to the tail axis than the tail's own radius + the port clearance
    d_port = np.full(len(F), np.inf)
    for z, x, y, rad in (tail_prof if tail_prof is not None else []):
        m = np.abs(C[:, 2] - z) < 0.006
        if m.any():
            d = np.linalg.norm(C[m, :2] - np.array([x, y]), axis=1) - (rad + tail_gap_m)
            d_port[m] = np.minimum(d_port[m], d)
    port = d_port < 0
    keep[port] = False
    info["tail_port"] = {"faces_removed": int(port.sum()), "gap_m": tail_gap_m}
    return keep, info


def fill_small_holes(F, max_edges=12):
    """Close boundary loops of at most `max_edges` edges with a triangle fan (pinholes); returns (F', filled loop sizes).  The fan's winding opposes the surrounding faces' boundary edges."""
    directed = set()
    for f in F:
        directed.update(((int(f[0]), int(f[1])), (int(f[1]), int(f[2])), (int(f[2]), int(f[0]))))
    add, sizes = [], []
    for loop in boundary_loops(F):
        if len(loop) <= max_edges and len(loop) >= 3:
            l = list(loop)
            if (l[0], l[1]) in directed:           # the loop runs with an existing face: reverse it for the fan
                l = l[::-1]
            if len(l) == 4:                                  # a quad hole: use the diagonal that is not already an edge (else it would make a non-manifold edge)
                existing = {tuple(sorted(p)) for f in F for p in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0]))}
                if tuple(sorted((l[0], l[2]))) in existing:
                    l = l[1:] + l[:1]
            for i in range(1, len(l) - 1):
                add.append([l[0], l[i], l[i + 1]])
            sizes.append(len(loop))
    if add:
        F = np.vstack([F, np.array(add, F.dtype)])
    return F, sizes


def clean_topology(V, F, max_rounds=10, hole_edges=24):
    """Remove faces that make an edge non-manifold (keeping the two largest faces on that edge), drop unreferenced vertices, then fill pinholes.  Returns (V', F', report)."""
    F = np.asarray(F).copy()
    removed = 0
    for _ in range(max_rounds):
        e = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
        fid = np.tile(np.arange(len(F)), 3)
        u, inv, c = np.unique(e, axis=0, return_inverse=True, return_counts=True)
        bad_edges = np.flatnonzero(c > 2)
        if not len(bad_edges):
            break
        _, areas = face_normals_areas(V, F)
        drop = set()
        for be in bad_edges:
            fs = fid[inv == be]
            order = fs[np.argsort(-areas[fs])]
            drop.update(int(x) for x in order[2:])
        keep = np.ones(len(F), bool)
        keep[list(drop)] = False
        removed += int((~keep).sum())
        F = F[keep]
    F, filled = fill_small_holes(F, hole_edges)
    used, inv2 = np.unique(F.reshape(-1), return_inverse=True)
    return V[used], inv2.reshape(-1, 3), {"nonmanifold_faces_removed": removed, "filled_holes": filled}


def drop_nonmanifold(V, F, max_rounds=10):
    """Remove the faces that make an edge non-manifold (the two largest faces on the edge stay) WITHOUT filling any hole afterwards (a fill can rebuild the same fold); drop unreferenced vertices.  Returns (V', F', removed)."""
    F = np.asarray(F).copy()
    removed = 0
    for _ in range(max_rounds):
        e = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
        fid = np.tile(np.arange(len(F)), 3)
        u, inv, c = np.unique(e, axis=0, return_inverse=True, return_counts=True)
        bad_edges = np.flatnonzero(c > 2)
        if not len(bad_edges):
            break
        _, areas = face_normals_areas(V, F)
        drop = set()
        for be in bad_edges:
            fs = fid[inv == be]
            drop.update(int(x) for x in fs[np.argsort(-areas[fs])][2:])
        keep = np.ones(len(F), bool)
        keep[list(drop)] = False
        removed += int((~keep).sum())
        F = F[keep]
    used, inv2 = np.unique(F.reshape(-1), return_inverse=True)
    return np.asarray(V)[used], inv2.reshape(-1, 3), removed


def prune_peninsulas(F, keep, rounds=4, min_neighbours=2):
    """Drop kept faces that touch fewer than `min_neighbours` other kept faces across their edges (slivers and one-face peninsulas left at a cut rim); returns the new keep mask."""
    keep = keep.copy()
    for _ in range(rounds):
        idx = np.flatnonzero(keep)
        Fk = F[idx]
        e = np.sort(np.vstack([Fk[:, [0, 1]], Fk[:, [1, 2]], Fk[:, [2, 0]]]), axis=1)
        u, inv, c = np.unique(e, axis=0, return_inverse=True, return_counts=True)
        shared = (c[inv] >= 2).astype(int).reshape(3, len(Fk)).sum(axis=0)
        weak = shared < min_neighbours
        if not weak.any():
            break
        keep[idx[weak]] = False
    return keep
