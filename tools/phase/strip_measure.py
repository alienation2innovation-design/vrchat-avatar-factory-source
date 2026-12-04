"""Strip-specific deformation of a hanging garment piece (numpy only): how the piece's OWN edges stretch, compress and fold in each driven pose of the candidate's Unity pose pass.

    python -m tools.phase.strip_measure <pose-pass dump dir> <shape-function dump dir> <toggle shape of the piece> <out.json>

WHY (lord-z, 2026-11-05): `side_strips|deformation` was recorded with the HOST trousers' figures because no strip instrument existed.  The piece is identified the way the toggle check identifies it -- the vertices its own toggle
shape owns in the shape-function dump of the SAME imported renderer (same vertex order; the two rest poses are compared and the tool refuses if they differ) -- and then split into its connected parts (each cloth strip, each gold
edge), so a long gold edge cannot hide behind a wide cloth strip's average.

Per pose and per part: edge length ratio against the rest pose of the same pass (p50, p99, max, min; edges over 1.5x and 2x), and ADJACENT-NORMAL REVERSALS: pairs of edge-sharing triangles whose normals agreed at rest
(positive dot product) and oppose in the pose.  That count says the surface has creased sharply back on itself somewhere; it is NOT a count of triangle intersections and does not show that cloth passes through cloth or
body.  It is a pointer to where to look, never a figure to minimise in place of inspecting the cloth in the captures (Codex, 2026-11-05: the earlier field name `fold_overs` overstated it).
It measures; it does not judge.  The defect's own criterion ("lower than z2x, no new fold") needs the same numbers on z2x, whose pose-pass dump no longer exists, so a verdict against that criterion is not available from this tool."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from tools.phase import shape_function_check as SFC


def measure(pass_dump, shape_dump, toggle_shape, renderer=None):
    PD, SD = Path(pass_dump), Path(shape_dump)
    geo = json.loads((PD / "geometry.json").read_text(encoding="utf-8"))
    n = int(geo["vertices"])
    T = np.asarray(geo["triangles"], np.int64).reshape(-1, 3)
    loadp = lambda name: np.fromfile(PD / ("%s_V.f32" % name), dtype=np.float32).reshape(-1, 3).astype(np.float64)
    meta = json.loads((SD / "meta.json").read_text(encoding="utf-8"))
    R = meta["renderers"]
    offs = np.cumsum([0] + [r["vertices"] for r in R])
    cand = [i for i, r in enumerate(R) if r["vertices"] == n and (renderer is None or r["name"] == renderer)]
    if len(cand) != 1:
        raise SystemExit("REFUSED: cannot identify the pose pass's garment renderer in the shape-function dump (%d candidates with %d vertices)" % (len(cand), n))
    gi = cand[0]
    loads = lambda name: np.fromfile(SD / ("pose_%s.bin" % name), dtype=np.float32).reshape(-1, 3).astype(np.float64)[offs[gi]:offs[gi + 1]]
    srest = loads("rest")
    own = np.linalg.norm(loads("tog_" + toggle_shape) - srest, axis=1) * 1000.0 > SFC.MOVED_MM
    if not own.any():
        raise SystemExit("REFUSED: %s owns no vertex of %s" % (toggle_shape, R[gi]["name"]))
    # same mesh, same vertex order: compare the two rests up to a rigid offset (the two jobs may place the avatar differently; shape and order must agree)
    prest = loadp("rest_driven") if (PD / "rest_driven_V.f32").is_file() else loadp("rest")
    e_idx = T[:2000].ravel()
    da = np.linalg.norm(srest[e_idx] - srest[np.roll(e_idx, 1)], axis=1)
    db = np.linalg.norm(prest[e_idx] - prest[np.roll(e_idx, 1)], axis=1)
    order_err = float(np.abs(da - db).max() * 1000.0)
    wid, _first = SFC._weld(srest)
    parts = SFC._clusters(own, T, wid)
    parts.sort(key=lambda c: -len(c))
    poses = sorted(p.name[:-len("_V.f32")] for p in PD.glob("*_driven_V.f32"))
    rest_name = "rest_driven" if "rest_driven" in poses else "rest"
    R0 = loadp(rest_name)
    out = {"schema": "af-strip-measure/1", "piece_toggle": toggle_shape, "renderer": R[gi]["name"], "owned_vertices": int(own.sum()), "rest_pose": rest_name, "vertex_order_check_mm": round(order_err, 4), "parts": [], "poses": {}}
    if order_err > 20.0:
        raise SystemExit("REFUSED: the pose pass and the shape-function dump disagree on edge lengths at rest by %.1f mm: not the same mesh or vertex order" % order_err)
    part_info = []
    for k, C in enumerate(parts):
        m = np.zeros(n, bool)
        m[C] = True
        tt = T[m[T].all(axis=1)]
        if not len(tt):
            continue
        E = np.unique(np.sort(np.vstack([tt[:, [0, 1]], tt[:, [1, 2]], tt[:, [2, 0]]]), axis=1), axis=0)
        # adjacent triangle pairs (sharing an edge, on welded ids so UV seams do not hide a neighbour)
        wt = wid[tt]
        edge_owner = {}
        pairs = []
        for ti, tri in enumerate(wt):
            for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
                key = (min(a, b), max(a, b))
                if key in edge_owner:
                    pairs.append((edge_owner[key], ti))
                else:
                    edge_owner[key] = ti
        pairs = np.array(pairs, np.int64).reshape(-1, 2)
        c0 = R0[C]
        part_info.append((k, tt, E, pairs))
        out["parts"].append({"part": k, "vertices": int(len(C)), "triangles": int(len(tt)), "edges": int(len(E)), "rest_bbox_min": [round(float(x), 3) for x in c0.min(axis=0)], "rest_bbox_max": [round(float(x), 3) for x in c0.max(axis=0)],
                             "rest_length_m": round(float(np.linalg.norm(c0.max(axis=0) - c0.min(axis=0))), 3)})
    nrm = lambda P, tt: np.cross(P[tt[:, 1]] - P[tt[:, 0]], P[tt[:, 2]] - P[tt[:, 0]])
    for pose in poses:
        if pose == rest_name:
            continue
        P = loadp(pose)
        rows = []
        for k, tt, E, pairs in part_info:
            l0 = np.linalg.norm(R0[E[:, 0]] - R0[E[:, 1]], axis=1)
            l1 = np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1)
            ok = l0 > 1e-6
            r = l1[ok] / l0[ok]
            n0, n1 = nrm(R0, tt), nrm(P, tt)
            folds = 0
            if len(pairs):
                d0 = np.einsum("ij,ij->i", n0[pairs[:, 0]], n0[pairs[:, 1]])
                d1 = np.einsum("ij,ij->i", n1[pairs[:, 0]], n1[pairs[:, 1]])
                folds = int(((d0 > 0) & (d1 < 0)).sum())
            rows.append({"part": k, "stretch_p50": round(float(np.percentile(r, 50)), 3), "stretch_p99": round(float(np.percentile(r, 99)), 3), "stretch_max": round(float(r.max()), 3), "stretch_min": round(float(r.min()), 3),
                         "edges_over_1_5x": int((r > 1.5).sum()), "edges_over_2x": int((r > 2.0).sum()), "edges": int(len(r)), "adjacent_normal_reversals": folds, "adjacent_pairs": int(len(pairs))})
        out["poses"][pose] = rows
    worst = max(((row["stretch_max"], pose, row["part"]) for pose, rows in out["poses"].items() for row in rows), default=None)
    out["summary"] = {"worst_stretch": {"ratio": worst[0], "pose": worst[1], "part": worst[2]} if worst else None,
                      "metric_note": "adjacent_normal_reversals counts edge-sharing triangle pairs whose normals flipped relative to each other; it is not a confirmed intersection count", "edges_over_2x_by_pose": {pose: int(sum(r["edges_over_2x"] for r in rows)) for pose, rows in out["poses"].items()},
                      "adjacent_normal_reversals_by_pose": {pose: int(sum(r["adjacent_normal_reversals"] for r in rows)) for pose, rows in out["poses"].items()}}
    return out


if __name__ == "__main__":
    res = measure(sys.argv[1], sys.argv[2], sys.argv[3])
    Path(sys.argv[4]).write_text(json.dumps(res, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps({"parts": res["parts"], "summary": res["summary"], "vertex_order_check_mm": res["vertex_order_check_mm"]}, indent=1))
