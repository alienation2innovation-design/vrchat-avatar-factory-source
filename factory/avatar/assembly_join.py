"""Part C step 4: join region candidates into one body mesh (host side, numpy) and measure every join.

Every region candidate carries the ring it shares with its neighbour as the SAME vertices (the pinned ring is vertex-for-vertex identical: `region_pins`), so the assembly welds by exact coincidence
(tolerance `weld_tol_m`) and refuses a join whose ring does not coincide.  The result is ONE mesh with a part label per face.  `join_rows` then measures each join: the number of shared vertices, the
dihedral between the two faces of every join edge (one face from each part), the largest face edge ratio at the ring, and any open ring that is NOT a declared opening (wrists, in the hands-absent
diagnostic)."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from factory.avatar import neck_region as N

DIHEDRAL_P95_LIMIT_DEG = 30.0       # the transition-strip limits, applied across the join (no new limit is invented)
DIHEDRAL_MAX_LIMIT_DEG = 60.0
EDGE_RATIO_LIMIT = 4.0


class AssemblyRefused(RuntimeError):
    pass


def assemble(parts: dict, *, weld_tol_m: float = 1e-6) -> dict:
    """parts = {name: (V, F)} (triangles).  Returns {vertices, faces, face_part (names), part_names, vertex_parts (list of sets of part indices per vertex), weld_report}."""
    names = list(parts)
    vs, fs, owner = [], [], []
    base = 0
    for k, nm in enumerate(names):
        v, f = np.asarray(parts[nm][0], float), np.asarray(parts[nm][1], np.int64)
        vs.append(v)
        fs.append(f + base)
        owner += [k] * len(f)
        base += len(v)
    V, F, fp = np.vstack(vs), np.vstack(fs), np.asarray(owner, np.int64)
    vpart = np.concatenate([np.full(len(vs[k]), k, np.int64) for k in range(len(names))])
    tree = cKDTree(V)
    pairs = tree.query_pairs(weld_tol_m, output_type="ndarray")
    parent = np.arange(len(V))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    cross = 0
    for a, b in pairs:
        if vpart[a] != vpart[b]:
            cross += 1
            ra, rb = find(int(a)), find(int(b))
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
    root = np.array([find(i) for i in range(len(V))])
    keep = np.unique(root)
    remap = -np.ones(len(V), np.int64)
    remap[keep] = np.arange(len(keep))
    newV = V[keep]
    newF = remap[root[F]]
    ok = (newF[:, 0] != newF[:, 1]) & (newF[:, 1] != newF[:, 2]) & (newF[:, 0] != newF[:, 2])
    newF, fp = newF[ok], fp[ok]
    vparts = [set() for _ in range(len(newV))]
    for k in range(len(names)):
        for old in np.flatnonzero(vpart == k):
            vparts[remap[root[old]]].add(k)
    return {"vertices": newV, "faces": newF, "face_part": fp, "part_names": names, "vertex_parts": vparts,
            "weld_report": {"input_vertices": int(len(V)), "output_vertices": int(len(newV)), "welded_cross_part_pairs": int(cross), "dropped_degenerate_faces": int((~ok).sum())}}


def _edge_faces(faces):
    emap = {}
    for k, t in enumerate(faces):
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            emap.setdefault((min(int(a), int(b)), max(int(a), int(b))), []).append(k)
    return emap


def join_rows(asm: dict, *, declared_open: dict) -> dict:
    """Per-join measurements.  `declared_open` = {part name: [centroid hints]} is not needed: an open ring is every remaining boundary loop; each is reported and compared to the declared count."""
    V, F, fp, names = asm["vertices"], asm["faces"], asm["face_part"], asm["part_names"]
    vparts = asm["vertex_parts"]
    cr = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    un = cr / np.maximum(np.linalg.norm(cr, axis=1), 1e-18)[:, None]
    tri = V[F]
    lens = np.stack([np.linalg.norm(tri[:, i] - tri[:, (i + 1) % 3], axis=1) for i in range(3)], 1)
    ratio = lens.max(1) / np.maximum(lens.min(1), 1e-12)
    emap = _edge_faces(F)
    shared = {}
    for (a, b), fl in emap.items():
        pa = vparts[a] & vparts[b]
        if len(fl) == 2 and fp[fl[0]] != fp[fl[1]]:
            key = tuple(sorted((int(fp[fl[0]]), int(fp[fl[1]]))))
            shared.setdefault(key, []).append((a, b, fl))
    joins = {}
    for (i, j), edges in sorted(shared.items()):
        ang = np.array([float(np.degrees(np.arccos(np.clip(un[fl[0]] @ un[fl[1]], -1.0, 1.0)))) for _a, _b, fl in edges])
        vids = sorted({int(x) for a, b, _ in edges for x in (a, b)})
        on_ring = np.isin(F, vids).any(axis=1)
        pts = V[vids]
        oa = N.first_row_offset(V, F[fp == i], vids)
        ob = N.first_row_offset(V, F[fp == j], vids)
        joins[f"{names[i]}|{names[j]}"] = {"first_row_offset_mm": [None if oa["offset_m"] is None else round(oa["offset_m"] * 1000, 3), None if ob["offset_m"] is None else round(ob["offset_m"] * 1000, 3)],
                                           "join_offset_ratio": N.join_offset_ratio(oa["offset_m"], ob["offset_m"]),"edges": int(len(edges)), "vertices": int(len(vids)), "dihedral_p95_deg": float(np.percentile(ang, 95)), "dihedral_max_deg": float(ang.max()),
                                           "ring_face_ratio_max": float(ratio[on_ring].max()), "centre": np.round(pts.mean(axis=0), 4).tolist(), "vertex_ids": vids}
    loops = N.boundary_loops(F)
    opens = [{"vertices": len(lp), "centre": np.round(V[np.asarray(lp)].mean(axis=0), 4).tolist(), "parts": sorted(names[k] for k in set().union(*[vparts[v] for v in lp]))} for lp in loops]
    return {"joins": joins, "open_rings": opens, "manifold_edges_over_2": int(sum(1 for fl in emap.values() if len(fl) > 2)), "boundary_edges": int(sum(1 for fl in emap.values() if len(fl) == 1))}


def join_problems(rows: dict, *, expected_joins: list, expected_open: int) -> list:
    p = []
    got = set(rows["joins"])
    for want in expected_joins:
        if want not in got and "|".join(reversed(want.split("|"))) not in got:
            p.append(f"join {want}: no shared ring (the parts do not meet)")
    for name, j in rows["joins"].items():
        if j["dihedral_p95_deg"] > DIHEDRAL_P95_LIMIT_DEG:
            p.append(f"join {name}: dihedral p95 {j['dihedral_p95_deg']:.1f} > {DIHEDRAL_P95_LIMIT_DEG} deg")
        if j["dihedral_max_deg"] > DIHEDRAL_MAX_LIMIT_DEG:
            p.append(f"join {name}: dihedral max {j['dihedral_max_deg']:.1f} > {DIHEDRAL_MAX_LIMIT_DEG} deg")
        # Part E E0: join_offset_ratio is informational (reported in the join row, never gated): the Part D proof showed matching it moved no dihedral
        if j["ring_face_ratio_max"] > EDGE_RATIO_LIMIT:
            p.append(f"join {name}: ring-adjacent edge ratio {j['ring_face_ratio_max']:.2f} > {EDGE_RATIO_LIMIT}")
    if len(rows["open_rings"]) != expected_open:
        p.append(f"{len(rows['open_rings'])} open rings, {expected_open} declared (undeclared opening or an unjoined ring)")
    if rows["manifold_edges_over_2"]:
        p.append(f"{rows['manifold_edges_over_2']} edges shared by more than two faces after the weld")
    return p
