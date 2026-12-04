"""Shoulder / upper-arm surface diagnostics from an AFArmMotion capture (DIAGNOSTIC: no thresholds are claimed as pass/fail; whole-arm plan 2026-11-08, steps 2-3).

Reads Unity's own baked vertices (`<pose>_r<s>_baked.f32`), the triangles and the full bone weights the capture dumped.  The reference shape is the capture's own `rest` pose (the Humanoid rest), so every number is a
change caused by the pose.  Per side, the region is the skin within REGION_M of the UpperArm joint at rest, split into zones by the rest position relative to that joint in the body frame:
  top (above the joint), front (forward), back (behind), under (below: the armpit and the side of the chest).
Per pose and zone:
  fold_edges        interior edges whose dihedral angle changed by more than FOLD_DEG from rest (creases, folds, buckling)
  compressed / stretched   triangles whose area fell below 0.5x / rose above 2x of rest
  max_edge_stretch  the longest edge relative to its rest length
Ownership (rest): per zone, the mean weight of each bone and the share of vertices whose largest weight is each bone.

    python -m tools.phase.arm_surface <capture dir> [--renderer 0] [--out arm_surface.json]
"""
import argparse
import json

import sys
from pathlib import Path

import numpy as np

REGION_M = 0.16
FOLD_DEG = 60.0
SIDES = ("Left", "Right")


def _load(d, meta, r):
    n = next(x["vertices"] for x in meta["dump_renderers"] if x["index"] == r)
    tri = np.fromfile(d / "dump" / ("r%d_triangles.i32" % r), dtype=np.int32).reshape(-1, 3)
    bi = np.fromfile(d / "dump" / ("r%d_bw_index.i32" % r), dtype=np.int32).reshape(n, 4)
    bw = np.fromfile(d / "dump" / ("r%d_bw_weight.f32" % r), dtype=np.float32).reshape(n, 4)
    names = next(x for x in meta["dump_renderers"] if x["index"] == r)
    hum = [h or b for h, b in zip(names["bones_humanoid"], names["bones"])]
    return n, tri, bi, bw, hum


def _pose(d, name, r, n):
    return np.fromfile(d / "dump" / ("%s_r%d_baked.f32" % (name, r)), dtype=np.float32).reshape(n, 3).astype(np.float64)


def _edges(tri):
    e = {}
    for t, (a, b, c) in enumerate(tri):
        for u, v in ((a, b), (b, c), (c, a)):
            e.setdefault((min(u, v), max(u, v)), []).append(t)
    return e


def _normals(P, tri):
    n = np.cross(P[tri[:, 1]] - P[tri[:, 0]], P[tri[:, 2]] - P[tri[:, 0]])
    a = np.linalg.norm(n, axis=1)
    return n / np.maximum(a, 1e-12)[:, None], 0.5 * a


def _quat_mat(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def analyse(capture_dir, renderer=0, positions=None):
    """positions: optional {pose name: (n, 3) world vertices} replacing Unity's baked vertices (an exact offline prediction, tools/phase/arm_weight_predict.py); the zones and the rest reference stay the capture's."""
    d = Path(capture_dir)
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    rows = {r["name"]: r for r in meta["poses"]}
    n, tri, bi, bw, hum = _load(d, meta, renderer)
    rest = _pose(d, "rest", renderer, n)
    fr = meta["body_frame"]
    up, fwd = np.array(fr["up"]), np.array(fr["forward"])
    edges = {k: v for k, v in _edges(tri).items() if len(v) == 2}
    ek = np.array(list(edges.keys())); et = np.array(list(edges.values()))
    nr, ar = _normals(rest, tri)
    rest_dot = np.einsum("ij,ij->i", nr[et[:, 0]], nr[et[:, 1]])
    rest_len = np.linalg.norm(rest[ek[:, 0]] - rest[ek[:, 1]], axis=1)
    out = {"schema": "af-arm-surface/1", "capture": str(d), "renderer": renderer, "region_m": REGION_M, "fold_deg": FOLD_DEG, "reference": "the capture's rest pose (Humanoid rest)",
           "scope": "DIAGNOSTIC: Unity BakeMesh vertices; no pass/fail threshold is claimed", "sides": {}}
    for side in SIDES:
        j = np.array(rows["rest"]["bones"][side + "UpperArm"])
        rel = rest - j
        dist = np.linalg.norm(rel, axis=1)
        reg = dist < REGION_M
        zone = np.full(n, "", dtype=object)
        # zones by the dominant direction from the joint (outward-pointing skin on the arm itself is 'arm')
        comp = {"top": rel @ up, "under": -(rel @ up), "front": rel @ fwd, "back": -(rel @ fwd)}
        keys = list(comp)
        stack = np.stack([comp[k] for k in keys], axis=1)
        zone[reg] = np.array(keys, dtype=object)[np.argmax(stack[reg], axis=1)]
        own = {}
        for z in keys:
            vs = np.where(zone == z)[0]
            if not len(vs):
                continue
            tot = {}
            dom = {}
            for v in vs:
                for k in range(4):
                    if bw[v, k] > 0:
                        tot[hum[bi[v, k]]] = tot.get(hum[bi[v, k]], 0.0) + float(bw[v, k])
                b = hum[bi[v, int(np.argmax(bw[v]))]]
                dom[b] = dom.get(b, 0) + 1
            own[z] = {"vertices": int(len(vs)), "mean_weight": {b: round(w / len(vs), 3) for b, w in sorted(tot.items(), key=lambda x: -x[1])[:5]},
                      "dominant_share": {b: round(c / len(vs), 3) for b, c in sorted(dom.items(), key=lambda x: -x[1])[:5]}}
        poses = {}
        for name, row in rows.items():
            if name == "rest" or (positions is None and not (d / "dump" / ("%s_r%d_baked.f32" % (name, renderer))).is_file()) or (positions is not None and name not in positions):
                continue
            P = positions[name] if positions is not None else _pose(d, name, renderer, n)
            npn, ap = _normals(P, tri)
            dots = np.einsum("ij,ij->i", npn[et[:, 0]], npn[et[:, 1]])
            change = np.degrees(np.abs(np.arccos(np.clip(dots, -1, 1)) - np.arccos(np.clip(rest_dot, -1, 1))))
            ln = np.linalg.norm(P[ek[:, 0]] - P[ek[:, 1]], axis=1) / np.maximum(rest_len, 1e-9)
            area = ap / np.maximum(ar, 1e-12)
            zs = {}
            for z in keys:
                vm = zone == z
                if not vm.any():
                    continue
                em = vm[ek[:, 0]] & vm[ek[:, 1]]
                tm = vm[tri].all(axis=1)
                zs[z] = {"fold_edges": int((change[em] > FOLD_DEG).sum()), "edges": int(em.sum()), "compressed": int((area[tm] < 0.5).sum()), "stretched": int((area[tm] > 2.0).sum()),
                         "triangles": int(tm.sum()), "max_edge_stretch": round(float(ln[em].max()), 3) if em.any() else None}
            poses[name] = {"zones": zs, "fold_edges_total": int(sum(v["fold_edges"] for v in zs.values()))}
        out["sides"][side] = {"joint_rest": j.tolist(), "ownership_rest": own, "poses": poses}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("capture"); ap.add_argument("--renderer", type=int, default=0); ap.add_argument("--out", default="arm_surface.json")
    a = ap.parse_args(argv)
    res = analyse(a.capture, a.renderer)
    p = Path(a.capture) / a.out
    p.write_text(json.dumps(res, indent=1) + chr(10), encoding="utf-8", newline=chr(10))
    print(p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
