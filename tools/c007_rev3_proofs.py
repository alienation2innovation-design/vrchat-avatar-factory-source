"""Seam order rev 3: the two proofs that decide whether a gate failure is a mesh defect or a definition problem, run on a delivered plan (plan-<it>.npz).

R2  every vertex over the transition-strip edge ratio: its incident faces' correspondence to the source (mm), whether it is a source vertex, and the same ratio on the source mesh at that vertex.
    A definition fix is allowed only if EVERY offender has all faces at <= 1e-4 mm and a source ratio >= the measured one; any offender on a created or moved face is a mesh defect.
R3  every edge over the cut-loop dihedral limit in the stitched row of a ring: the build dihedral against the source dihedral at the same place, three ways (source edges within one build
    edge, source face normals under the two build faces, area-weighted source normals in each face's footprint).  Source below 60 deg is a build defect; at or above, the groove is in the sculpt.

    python -m tools.c007_rev3_proofs --plan <plan.npz> --out <dir> [--ring upper-girdle]
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from factory.avatar import c007_seamless as C
from factory.avatar import c5_derive as D

CORRESPONDENCE_MM = 1e-4


def load_plan(path):
    d = np.load(path, allow_pickle=True)
    V = np.asarray(d["V"], float)
    F = np.asarray(d["F"], np.int64)
    L = np.asarray(d["F_len"], np.int64)
    faces = np.asarray([F[k:k + n] for n, k in zip(L, np.r_[0, np.cumsum(L)[:-1]])], np.int64)
    return V, faces, np.asarray(d["authored_face"], bool), np.asarray(d["source_surface_V"], float), np.asarray(d["source_surface_F"], np.int64)


def r2_table(plan, ratio_limit=4.0) -> dict:
    V, faces, au, SV, SF = load_plan(plan)
    surf = D.SourceSurface(SV, SF)
    corr = np.zeros(len(V))
    for i in range(0, len(V), 4000):
        q = V[i:i + 4000]
        corr[i:i + 4000] = np.linalg.norm(surf.closest(q, k=24)[0] - q, axis=1) * 1000.0
    fcorr = corr[faces].max(axis=1)
    info = C.strip_vertex_ratios(V, faces, au)
    sl = collections.defaultdict(set)
    for f in SF:
        for a, b in zip(f, np.roll(f, -1)):
            sl[int(a)].add(int(b)); sl[int(b)].add(int(a))
    tree = cKDTree(SV)
    vf = collections.defaultdict(list)
    for fi, f in enumerate(faces):
        for v in f:
            vf[int(v)].append(fi)
    rows = []
    for v, r in sorted(info["ratio"].items(), key=lambda kv: -kv[1]):
        if r <= ratio_limit:
            continue
        inc = vf[v]
        dist, si = tree.query(V[v])
        src = None
        if dist * 1000.0 <= CORRESPONDENCE_MM:
            el = [np.linalg.norm(SV[si] - SV[u]) for u in sl[si]]
            src = float(max(el) / min(el)) if min(el) > 0 else None
        rows.append({"vertex": int(v), "z_mm": round(float(V[v][2] * 1000), 1), "ratio": round(float(r), 2), "faces": len(inc), "faces_over_1e-4_mm": int(sum(fcorr[k] > CORRESPONDENCE_MM for k in inc)),
                     "max_face_correspondence_mm": round(float(max(fcorr[k] for k in inc)), 5), "is_source_vertex": src is not None, "source_ratio": None if src is None else round(src, 2),
                     "authored_faces": int(sum(au[k] for k in inc))})
    created = [r for r in rows if r["faces_over_1e-4_mm"]]
    provable = [r for r in rows if not r["faces_over_1e-4_mm"] and r["source_ratio"] is not None and r["source_ratio"] >= r["ratio"]]
    return {"max_ratio": info["max"], "offenders": len(rows), "offenders_on_created_or_moved_faces": len(created), "offenders_provably_the_sculpt": len(provable),
            "definition_fix_allowed": bool(rows) and len(provable) == len(rows), "rows": rows}


def r3_groove(plan, ring_name="upper-girdle", over_deg=40.0, limit_deg=60.0) -> dict:
    V, faces, _au, SV, SF = load_plan(plan)
    ids = np.asarray(C.classify_boundary_rings(V, faces)[ring_name], np.int64)

    def unit(P, T):
        c = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
        return c / np.maximum(np.linalg.norm(c, axis=1), 1e-18)[:, None], 0.5 * np.linalg.norm(c, axis=1)

    SN, SA = unit(SV, SF)
    ct = cKDTree(SV[SF].mean(axis=1))
    sef = collections.defaultdict(list)
    for k, f in enumerate(SF):
        for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
            sef[(min(a, b), max(a, b))].append(k)
    mids, angs = [], []
    for e, fl in sef.items():
        if len(fl) == 2:
            mids.append((SV[e[0]] + SV[e[1]]) / 2)
            angs.append(np.degrees(np.arccos(np.clip(SN[fl[0]] @ SN[fl[1]], -1, 1))))
    mt, angs = cKDTree(np.array(mids)), np.array(angs)
    N, _ = unit(V, faces)
    ef = collections.defaultdict(list)
    for k, f in enumerate(faces):
        for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
            ef[(min(a, b), max(a, b))].append(k)
    row = set(np.flatnonzero(np.isin(faces, ids).any(axis=1)).tolist())
    row |= {g for k in list(row) for e in ((faces[k][0], faces[k][1]), (faces[k][1], faces[k][2]), (faces[k][2], faces[k][0])) for g in ef[(min(e), max(e))]}
    out = []
    for e, fl in ef.items():
        if len(fl) != 2 or fl[0] not in row or fl[1] not in row:
            continue
        build = float(np.degrees(np.arccos(np.clip(N[fl[0]] @ N[fl[1]], -1, 1))))
        if build <= over_deg:
            continue
        m = (V[e[0]] + V[e[1]]) / 2
        ln = float(np.linalg.norm(V[e[0]] - V[e[1]]))
        near = mt.query_ball_point(m, max(ln, 0.003))
        c1, c2 = V[faces[fl[0]]].mean(axis=0), V[faces[fl[1]]].mean(axis=0)
        i1, i2 = ct.query(c1)[1], ct.query(c2)[1]
        fp = []
        for c in (c1, c2):
            idx = ct.query_ball_point(c, max(ln, 0.003))
            w = (SA[idx][:, None] * SN[idx]).sum(axis=0)
            fp.append(w / max(np.linalg.norm(w), 1e-18))
        out.append({"at_mm": np.round(m * 1000, 0).tolist(), "edge_mm": round(ln * 1000, 1), "build_deg": round(build, 1),
                    "source_edges_within_one_build_edge_deg": round(float(angs[near].max()) if near else 0.0, 1),
                    "source_face_normals_under_the_two_faces_deg": round(float(np.degrees(np.arccos(np.clip(SN[i1] @ SN[i2], -1, 1)))), 1),
                    "source_footprint_normals_deg": round(float(np.degrees(np.arccos(np.clip(fp[0] @ fp[1], -1, 1)))), 1)})
    out.sort(key=lambda r: -r["build_deg"])
    worst = out[0] if out else None
    source_at_worst = max(worst["source_edges_within_one_build_edge_deg"], worst["source_face_normals_under_the_two_faces_deg"], worst["source_footprint_normals_deg"]) if worst else None
    return {"ring": ring_name, "limit_deg": limit_deg, "edges_over": len(out), "worst": worst, "source_at_worst_deg": source_at_worst,
            "verdict": None if worst is None else ("BUILD_DEFECT" if source_at_worst < limit_deg else "GROOVE_IN_THE_SCULPT"), "rows": out}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ring", default="upper-girdle")
    a = ap.parse_args(argv)
    doc = {"schema": "af-c007-rev3-proofs/1", "plan": a.plan, "r2": r2_table(a.plan), "r3": r3_groove(a.plan, a.ring)}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "R2-R3-proofs.json").write_text(json.dumps(doc, indent=1), "utf-8")
    r2, r3 = doc["r2"], doc["r3"]
    print("R2: %d offenders (max %.2f); %d on created/moved faces; %d provably the sculpt; definition fix allowed: %s" % (r2["offenders"], r2["max_ratio"], r2["offenders_on_created_or_moved_faces"], r2["offenders_provably_the_sculpt"], r2["definition_fix_allowed"]))
    print("R3: %s %s worst %s source %s" % (r3["ring"], r3["verdict"], r3["worst"] and r3["worst"]["build_deg"], r3["source_at_worst_deg"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
