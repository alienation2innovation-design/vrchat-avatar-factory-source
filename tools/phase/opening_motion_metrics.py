"""Density-normalised cloth motion metrics around a point (a garment's tail opening), from the per-pose vertex dumps of the Unity garment pass (AFGarment.Run -afDump).  Reusable regression check.

    python tools/phase/opening_motion_metrics.py <dump_dir> --centre X Y Z [--radius 0.09] [--rmin 0.0] [--out report.json] [--poses a,b,...] [--compare <other_dump_dir>]

WHY.  Raw counts of stretched edges or folded faces are not comparable between meshes of different density (subdividing a region doubles the edges that are over 2x without any new stretch).  So every figure here is a FRACTION OF REST AREA of the
host triangles whose REST centroid lies within `radius` of the centre, plus percentiles of per-triangle ratios:
  stretch2_area   fraction of rest area carried by triangles with any edge posed/rest > 2 (rest edge > 5 mm)
  stretch15_area  the same for > 1.5
  fold_area       fraction of rest area carried by triangles whose posed normal opposes their posed neighbours' mean normal while the rest normals agree (a fold-over that rest does not have)
  edge_p99 / edge_max   percentiles of the edge ratios in the region (area-weighted by the edge's two triangles)
  area_ratio_p99        per-triangle posed/rest area, 99th percentile (area-weighted)
Coordinates are the dump's own (Unity: Y up).  Compare two dumps pose by pose with --compare."""
import argparse
import json
from pathlib import Path

import numpy as np


def load(d):
    d = Path(d)
    D = d / "dump" if (d / "dump").is_dir() else d
    g = json.loads((D / "geometry.json").read_text())
    T = np.array(g["triangles"]).reshape(-1, 3)
    host = np.zeros(g["vertices"], bool)
    host[g["host"]] = True
    T = T[host[T].all(axis=1)]
    rd = lambda n: np.fromfile(D / n, dtype="<f4").reshape(-1, 3).astype(float)
    poses = sorted(p.name[:-len("_driven_V.f32")] for p in D.glob("*_driven_V.f32") if not p.name.startswith("rest"))
    return D, T, rd, poses


def tri_area(P, T):
    return 0.5 * np.linalg.norm(np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]), axis=1)


def tri_normal(P, T):
    n = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def wpct(v, w, q):
    o = np.argsort(v)
    c = np.cumsum(w[o])
    return float(v[o][np.searchsorted(c, q * c[-1])])


def measure(dump, centre, radius, pose, loaded=None, rmin=0.0):
    D, T, rd, _ = loaded or load(dump)
    R, P = rd("rest_V.f32"), rd(pose + "_driven_V.f32")
    cen = R[T].mean(axis=1)
    dcen = np.linalg.norm(cen - np.array(centre), axis=1)
    sel = (dcen < radius) & (dcen >= rmin)       # rmin > 0 measures an ANNULUS: two candidates whose cloth content differs inside a radius (a cut and hem) are compared over the same rest-space ring
    Ts = T[sel]
    if not len(Ts):
        return None
    ra, pa = tri_area(R, Ts), tri_area(P, Ts)
    w = np.maximum(ra, 1e-12)
    er = np.zeros((len(Ts), 3))
    for k, (a, b) in enumerate(((0, 1), (1, 2), (2, 0))):
        rl = np.linalg.norm(R[Ts[:, a]] - R[Ts[:, b]], axis=1)
        pl = np.linalg.norm(P[Ts[:, a]] - P[Ts[:, b]], axis=1)
        er[:, k] = np.where(rl > 0.005, pl / np.maximum(rl, 1e-9), 1.0)
    emax = er.max(axis=1)
    # folds: neighbour triangles share an edge (by vertex index); posed normals opposing while rest normals agree
    edge_tris = {}
    for i, t in enumerate(T):
        for a, b in ((0, 1), (1, 2), (2, 0)):
            edge_tris.setdefault((min(t[a], t[b]), max(t[a], t[b])), []).append(i)
    nr, npz = tri_normal(R, T), tri_normal(P, T)
    fold = np.zeros(len(T), bool)
    for tr in edge_tris.values():
        if len(tr) == 2 and (nr[tr[0]] @ nr[tr[1]]) > 0 and (npz[tr[0]] @ npz[tr[1]]) < 0:
            fold[tr] = True
    idx = np.where(sel)[0]
    return {"triangles": int(len(Ts)), "rest_area_m2": round(float(ra.sum()), 5), "stretch2_area": round(float(w[emax > 2].sum() / w.sum()), 5), "stretch15_area": round(float(w[emax > 1.5].sum() / w.sum()), 5),
            "fold_area": round(float(w[fold[idx]].sum() / w.sum()), 5), "edge_p99": round(wpct(emax, w, 0.99), 3), "edge_max": round(float(emax.max()), 3), "area_ratio_p99": round(wpct(pa / np.maximum(ra, 1e-12), w, 0.99), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump")
    ap.add_argument("--centre", nargs=3, type=float, required=True)
    ap.add_argument("--radius", type=float, default=0.09)
    ap.add_argument("--rmin", type=float, default=0.0, help="inner radius: measure the annulus rmin..radius")
    ap.add_argument("--poses")
    ap.add_argument("--out")
    ap.add_argument("--compare")
    a = ap.parse_args()
    L1 = load(a.dump)
    poses = a.poses.split(",") if a.poses else L1[3]
    rep = {"dump": str(a.dump), "centre": a.centre, "radius": a.radius, "poses": {}}
    L2 = load(a.compare) if a.compare else None
    for p in poses:
        rep["poses"][p] = {"this": measure(a.dump, a.centre, a.radius, p, L1, a.rmin)}
        if L2:
            rep["poses"][p]["other"] = measure(a.compare, a.centre, a.radius, p, L2, a.rmin)
    if a.out:
        Path(a.out).write_text(json.dumps(rep, indent=1))
    for p, v in rep["poses"].items():
        row = lambda m: "tri %4d  s2 %.4f  s1.5 %.4f  fold %.4f  p99 %.2f  max %.2f  areap99 %.2f" % (m["triangles"], m["stretch2_area"], m["stretch15_area"], m["fold_area"], m["edge_p99"], m["edge_max"], m["area_ratio_p99"]) if m else "(none)"
        print("%-8s this  %s" % (p, row(v["this"])))
        if L2:
            print("%-8s other %s" % ("", row(v["other"])))


if __name__ == "__main__":
    main()
