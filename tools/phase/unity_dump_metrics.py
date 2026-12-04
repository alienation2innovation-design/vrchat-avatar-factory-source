"""Metrics on a Unity `AFGarment -afDump` directory: per-piece edge stretch over a rest-space domain, and the depth of a piece's vertices inside the posed body.  Pure numpy; avatar-agnostic (pieces are selected by a point in REST space, never by a name).

    python -m tools.phase.unity_dump_metrics --dump DIR --piece NAME=x,y,z [--piece ...] --poses crouch,sit [--body-depth NAME] --out report.json

The dump holds geometry.json (vertex count, triangles as a flat index list, body_triangles), rest_V.f32, <pose>_driven_V.f32 (the whole garment renderer, correctives included) and <pose>_driven_body.f32 (the body renderer).  A "piece" is the connected set of triangles
that contains the vertex nearest the given rest-space point, connected through POSITION-welded vertices (Unity splits a vertex at every UV seam, so index connectivity alone would cut a piece into islands).

Stretch: per undirected edge of the piece, posed length / rest length, over edges whose REST length exceeds `min_edge_m`.  `excess_over_2x_mm` is the sum of (posed - 2 x rest) over the edges past 2x: an ABSOLUTE posed measure, so a repair that removes cloth cannot improve it by shrinking its own denominator.
Body depth: the signed clearance of the piece's vertices to the posed body (a closed proxy: small boundary loops capped, declared in the report; a vertex whose sign is undefined is counted as `unmeasured`, never as clear)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def load(dump):
    d = Path(dump)
    g = json.loads((d / "geometry.json").read_text(encoding="utf-8"))
    n = int(g["vertices"])
    tri = np.asarray(g["triangles"], np.int64).reshape(-1, 3)
    rest = np.fromfile(d / "rest_V.f32", np.float32).reshape(-1, 3).astype(np.float64)
    return g, n, tri, rest


def welded_ids(P, tol=1e-5):
    """Vertex -> id of its position class (vertices that share a position within `tol` get one id)."""
    key = np.round(P / tol).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    return inv.ravel()


def piece_triangles(tri, rest, point):
    """Indices of the triangles of the position-connected piece that owns the vertex nearest `point`."""
    wid = welded_ids(rest)
    nw = int(wid.max()) + 1
    par = np.arange(nw)

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a

    for a, b, c in tri:
        ra, rb, rc = find(wid[a]), find(wid[b]), find(wid[c])
        if ra != rb:
            par[ra] = rb
        if find(rc) != find(rb):
            par[find(rc)] = rb
    root = find(wid[int(np.argmin(np.linalg.norm(rest - np.asarray(point, float), axis=1)))])
    keep = np.array([find(wid[t[0]]) == root for t in tri])
    return np.flatnonzero(keep)


def folded_triangles(tri_sel, rest, posed, cos_limit=-0.2):
    """Triangles whose posed normal opposes their rest normal (cosine below `cos_limit`): cloth folded over itself.  Degenerate triangles are skipped."""
    def nrm(P):
        n = np.cross(P[tri_sel[:, 1]] - P[tri_sel[:, 0]], P[tri_sel[:, 2]] - P[tri_sel[:, 0]])
        ln = np.linalg.norm(n, axis=1)
        return n / np.maximum(ln, 1e-12)[:, None], ln
    n0, l0 = nrm(rest)
    n1, l1 = nrm(posed)
    ok = (l0 > 1e-9) & (l1 > 1e-9)
    return int(((n0 * n1).sum(axis=1)[ok] < cos_limit).sum())


def stretch(tri_sel, rest, posed, min_edge_m=0.002):
    e = set()
    for a, b, c in tri_sel:
        for u, v in ((a, b), (b, c), (c, a)):
            e.add((min(u, v), max(u, v)))
    E = np.array(sorted(e))
    rl = np.linalg.norm(rest[E[:, 0]] - rest[E[:, 1]], axis=1)
    pl = np.linalg.norm(posed[E[:, 0]] - posed[E[:, 1]], axis=1)
    k = rl > min_edge_m
    r = pl[k] / rl[k]
    over = r > 2
    return {"folded_triangles": folded_triangles(tri_sel, rest, posed), "edges": int(k.sum()), "over_1_5x": int((r > 1.5).sum()), "over_2x": int(over.sum()), "max_ratio": round(float(r.max()), 3),
            "excess_over_2x_mm": round(float(np.clip(pl[k] - 2 * rl[k], 0, None)[over].sum()) * 1000, 2)}


def body_depth(vertex_ids, posed_garment, body_V, body_tri, cap_mm=60.0):
    from tools.phase import surface_clearance as SC
    V2, F2, rep = SC.closed_proxy(body_V, body_tri, max_hole_mm=cap_mm)
    if not rep["valid"]:
        return {"domain": "UNCERTAIN", "reason": rep["reason"], "capped_loops": rep["loops"]}
    r = SC.signed_clearance(V2, F2, posed_garment[vertex_ids])
    sd = np.where(r["valid"], r["sign"] * r["distance"], np.nan)
    inside = sd < 0
    return {"domain": r["domain"], "capped_loops": [l["diameter_mm"] for l in rep["loops"]], "vertices": int(len(vertex_ids)), "unmeasured": int((~r["valid"]).sum()),
            "inside": int(np.nansum(inside)), "inside_fraction": round(float(np.nansum(inside)) / max(len(vertex_ids), 1), 4),
            "max_depth_mm": round(float(-np.nanmin(sd)) * 1000, 2) if np.isfinite(sd).any() else None}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--piece", action="append", required=True, help="NAME=x,y,z (a point in REST space on the piece)")
    ap.add_argument("--poses", required=True)
    ap.add_argument("--body-depth", action="append", default=[], help="piece NAMEs whose vertices get a body-depth measurement")
    ap.add_argument("--min-edge-m", type=float, default=0.002)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    g, n, tri, rest = load(a.dump)
    poses = a.poses.split(",")
    d = Path(a.dump)
    out = {"dump": str(d), "min_edge_m": a.min_edge_m, "pieces": {}}
    body_tri = np.asarray(g["body_triangles"], np.int64).reshape(-1, 3)
    for spec in a.piece:
        name, pt = spec.split("=")
        point = [float(x) for x in pt.split(",")]
        sel = piece_triangles(tri, rest, point)
        verts = np.unique(tri[sel].ravel())
        res = {"point": point, "triangles": int(len(sel)), "vertices": int(len(verts)), "poses": {}}
        for pose in poses:
            P = np.fromfile(d / ("%s_driven_V.f32" % pose), np.float32).reshape(-1, 3).astype(np.float64)
            row = {"stretch": stretch(tri[sel], rest, P, a.min_edge_m)}
            if name in a.body_depth:
                B = np.fromfile(d / ("%s_driven_body.f32" % pose), np.float32).reshape(-1, 3).astype(np.float64)
                row["body_depth"] = body_depth(verts, P, B, body_tri)
            res["poses"][pose] = row
        out["pieces"][name] = res
    Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps({k: {p: v["stretch"] for p, v in r["poses"].items()} for k, r in out["pieces"].items()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
