"""Corrected edge-stretch report next to the raw one: names the excluded degenerate edges, keeps absolute deformation (mm) and fold-over/visible-damage proxies.
usage: stretch_report.py DUMP_DIR OUT_JSON [mode_suffixes...]"""
import json
import sys
from pathlib import Path

import numpy as np

D = Path(sys.argv[1])
OUT = Path(sys.argv[2])
modes = sys.argv[3:] or ["none", "driven"]
g = json.loads((D / "geometry.json").read_text())
T = np.array(g["triangles"]).reshape(-1, 3)
host = np.zeros(g["vertices"], bool)
host[g["host"]] = True
L = lambda n: np.fromfile(D / n, dtype="<f4").reshape(-1, 3).astype(float)
R = L("rest_V.f32")
E = np.unique(np.sort(np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1), axis=0)
E = E[host[E[:, 0]] & host[E[:, 1]]]
rl = np.linalg.norm(R[E[:, 0]] - R[E[:, 1]], axis=1)
MIN_REST = 0.005          # a ratio against a rest edge shorter than 5 mm is dominated by float noise and the mesh's own welding, not by deformation
degenerate = np.where(rl < 0.001)[0]
tri_h = T[host[T[:, 0]] & host[T[:, 1]] & host[T[:, 2]]]
res = {"rule": "edge stretch = posed length / rest length of the same edge; edges with rest length < %.0f mm are reported separately (absolute change in mm) and excluded from the ratio" % (MIN_REST * 1000),
       "excluded_edges": [], "poses": {}}
for k in degenerate:
    a, b = E[k]
    row = {"vertices": [int(a), int(b)], "rest_length_mm": round(float(rl[k]) * 1000, 4), "rest_positions_m": [np.round(R[a], 4).tolist(), np.round(R[b], 4).tolist()]}
    # why degenerate: an edge between two vertices at (almost) the same place that are separate vertices in the mesh (an unwelded seam / hem duplicate), so a few tenths of a millimetre of skinning difference is a large ratio
    row["posed"] = {}
    for f in sorted(D.glob("*_V.f32")):
        if f.name.startswith("rest_") or "_body" in f.name:
            continue
        V = L(f.name)
        row["posed"][f.name[:-6]] = {"length_mm": round(float(np.linalg.norm(V[a] - V[b])) * 1000, 3), "ratio": round(float(np.linalg.norm(V[a] - V[b]) / max(rl[k], 1e-9)), 2)}
    res["excluded_edges"].append(row)
keep = rl >= MIN_REST
# fold-over = two triangles that share an edge and faced the same way at rest but face opposite ways posed (rotation-invariant; the Unity capture's own definition)
from collections import defaultdict
_ed = defaultdict(list)
for ti, t in enumerate(tri_h):
    for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
        _ed[(min(a, b), max(a, b))].append(ti)
PAIRS = np.array([v[:2] for v in _ed.values() if len(v) == 2])


def foldovers(R0, V0):
    def nrm(A):
        return np.cross(A[tri_h[:, 1]] - A[tri_h[:, 0]], A[tri_h[:, 2]] - A[tri_h[:, 0]])
    n0, n1 = nrm(R0), nrm(V0)
    d0 = np.einsum("ij,ij->i", n0[PAIRS[:, 0]], n0[PAIRS[:, 1]])
    d1 = np.einsum("ij,ij->i", n1[PAIRS[:, 0]], n1[PAIRS[:, 1]])
    return int(((d0 > 0) & (d1 < 0)).sum())


for pose in ("rest", "zero", "crouch", "sit", "lsit", "lcrouch"):
    res["poses"][pose] = {}
    for m in modes:
        p = D / ("%s_%s_V.f32" % (pose, m))
        if not p.exists():
            continue
        V = L(p.name)
        pl = np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1)
        s = np.where(keep, pl / np.maximum(rl, 1e-9), 1.0)
        raw = pl / np.maximum(rl, 1e-9)
        absd = np.abs(pl - rl)
        flipped = foldovers(R, V)
        res["poses"][pose][m] = {"raw_max": round(float(raw.max()), 2), "corrected_max": round(float(s.max()), 2), "edges_over_1p5": int((s > 1.5).sum()), "edges_over_2": int((s > 2).sum()),
                                 "absolute_change_mm": {"max": round(float(absd.max()) * 1000, 1), "p99": round(float(np.percentile(absd, 99)) * 1000, 1)}, "fold_overs": flipped}
OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
print(json.dumps({"excluded": res["excluded_edges"], "sit": res["poses"]["sit"], "crouch": res["poses"]["crouch"]}, indent=1)[:3500])
