"""Phase 3: one tangential smoothing pass over the band of +-ROWS rows around every shared join ring of an assembly (`factory.avatar.assembly_join.assemble` dict).

Vertices move ALONG the surface only (the Laplacian step is projected onto the tangent plane of the vertex's own area-weighted normal), then, where the registered master lies within
`REPROJECT_M`, the vertex is re-projected onto it (the authored under-garment zone has no master within that window; it just keeps its tangent move).  Wrist rings and other open
boundaries never move.  Each join is judged on its own: smoothing applied to that band alone, dihedral p95/max and ring-face ratio before/after; a join that gets worse is reverted (that join only).
"""
from __future__ import annotations

import numpy as np

from factory.avatar import assembly_join as AJ

ROWS = 4
ITERATIONS = 10
LAMBDA = 0.5
REPROJECT_M = 0.003


def _adjacency(F, n):
    """Sparse 0/1 vertex adjacency (CSR)."""
    import scipy.sparse as sp
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    a = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    return ((a + a.T) > 0).astype(float).tocsr()


def _vertex_normals(V, F):
    cr = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    n = np.zeros_like(V)
    for k in range(3):
        np.add.at(n, F[:, k], cr)
    return n / np.maximum(np.linalg.norm(n, axis=1), 1e-30)[:, None]


def band_vertices(F, nb, ring_ids, rows=ROWS):
    depth = {int(i): 0 for i in ring_ids}
    frontier = np.asarray(list(depth), np.int64)
    for d in range(1, rows + 1):
        nxt = [int(j) for j in np.unique(nb[frontier].indices) if int(j) not in depth]
        for j in nxt:
            depth[j] = d
        frontier = np.asarray(nxt, np.int64)
        if not len(frontier):
            break
    return depth


def relax(V, F, nb, band: dict, fixed: np.ndarray, source=None, *, iterations=ITERATIONS, lam=LAMBDA, reproject_m=REPROJECT_M):
    """Return new vertices with `band` (vertex -> depth) relaxed tangentially; `fixed` vertices (boundaries) never move."""
    P = V.copy()
    ids = np.array([i for i in band if not fixed[i]], np.int64)
    if not len(ids):
        return P
    deg = np.asarray(nb.sum(axis=1)).ravel()
    for _ in range(iterations):
        n = _vertex_normals(P, F)[ids]
        avg = (nb[ids] @ P) / np.maximum(deg[ids], 1)[:, None]
        lap = avg - P[ids]
        lap = lap - (lap * n).sum(axis=1)[:, None] * n
        P[ids] = P[ids] + lam * lap
        if source is not None:
            q, d, _f = source.closest(P[ids], k=96)
            q, d = np.asarray(q, float), np.asarray(d, float)
            ok = d <= reproject_m
            P[ids[ok]] = q[ok]
    return P


def smooth_joins(asm: dict, source=None, *, rows=ROWS, iterations=ITERATIONS) -> dict:
    """Per-join smoothing with per-join revert.  Returns {'asm': new assembly dict, 'report': {...}}."""
    V0, F = np.asarray(asm["vertices"], float), np.asarray(asm["faces"], np.int64)
    nb = _adjacency(F, len(V0))
    rows0 = AJ.join_rows(asm, declared_open={})
    fixed = np.zeros(len(V0), bool)
    for lp in __import__("factory.avatar.neck_region", fromlist=["x"]).boundary_loops(F):
        fixed[np.asarray(lp, np.int64)] = True
    from factory.avatar import self_intersection as SI
    base_cross = SI.census(V0, F)["crossing_pairs"]
    report, keep = {}, {}
    for name, j in rows0["joins"].items():
        band = band_vertices(F, nb, j["vertex_ids"], rows)
        Vj = relax(V0, F, nb, band, fixed, source, iterations=iterations)
        rj = AJ.join_rows({**asm, "vertices": Vj}, declared_open={})["joins"][name]
        b = j
        crossings = SI.census(Vj, F)["crossing_pairs"]
        worse = crossings > base_cross or (rj["dihedral_p95_deg"] > b["dihedral_p95_deg"] + 1e-6) or (rj["dihedral_max_deg"] > b["dihedral_max_deg"] + 1e-6) or (rj["ring_face_ratio_max"] > b["ring_face_ratio_max"] * 1.05)
        report[name] = {"band_vertices": len(band), "self_crossings_alone": int(crossings), "self_crossings_before": int(base_cross), "before": {k: b[k] for k in ("dihedral_p95_deg", "dihedral_max_deg", "ring_face_ratio_max")},
                        "single_join_after": {k: rj[k] for k in ("dihedral_p95_deg", "dihedral_max_deg", "ring_face_ratio_max")}, "reverted": bool(worse)}
        if not worse:
            keep[name] = band
    V = V0.copy()
    for name, band in keep.items():
        V = relax(V, F, nb, band, fixed, source, iterations=iterations)
    while keep and SI.census(V, F)["crossing_pairs"] > base_cross:           # combined bands must not create crossings either: drop the last kept join and redo
        last = list(keep)[-1]
        keep.pop(last)
        report[last]["reverted"] = True
        report[last]["reverted_because"] = "combined smoothing created self-crossings"
        V = V0.copy()
        for name, band in keep.items():
            V = relax(V, F, nb, band, fixed, source, iterations=iterations)
    out = {**asm, "vertices": V}
    final = AJ.join_rows(out, declared_open={})
    for name, j in final["joins"].items():
        report[name]["final"] = {k: j[k] for k in ("dihedral_p95_deg", "dihedral_max_deg", "ring_face_ratio_max")}
    return {"asm": out, "report": report, "rows": final}
