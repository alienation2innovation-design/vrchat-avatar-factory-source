"""READ-ONLY: where the trousers' over-stretched edges are in z4i's recorded Unity crouch dump, and what the Blender weights of those vertices look like."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

D = Path(r"C:\Projects\vrchat-avatar-factory\builds\_avatar\lord-z-ship-z4i\regression\dump-20261105T120928Z\dump")
SNAP = Path(r"C:\Projects\vrchat-avatar-factory\builds\_avatar\_component-snapshots")
SHA = "7b4650754d7c02d2fe9b3fcf843e45466c44b06522e2925cfedca02a9a55ff6d"
g = json.loads((D / "geometry.json").read_text(encoding="utf-8"))
n = g["vertices"]
f32 = lambda name: np.fromfile(D / name, dtype="<f4").reshape(-1, 3).astype(np.float64)  # noqa: E731
bind, rest = f32("bind_V.f32"), f32("rest_driven_V.f32")
tri = np.array(g["triangles"], dtype=np.int64).reshape(-1, 3)
host = np.zeros(n, bool)
host[np.array(g["host"])] = True
ht = tri[host[tri].all(1)]
E = np.unique(np.sort(np.concatenate([ht[:, [0, 1]], ht[:, [1, 2]], ht[:, [2, 0]]]), axis=1), axis=0)
L0 = np.linalg.norm(rest[E[:, 0]] - rest[E[:, 1]], axis=1)
print("unity garment verts %d, host verts %d, host edges %d" % (n, host.sum(), len(E)))

z = np.load(SNAP / (SHA + ".npz"), allow_pickle=True)
meta = json.loads((SNAP / (SHA + ".json")).read_text(encoding="utf-8"))
ob = meta["objects"]["Lord_Z_Garments"]
pre = ob["prefix"] + "_"
BV, BW, G = z[pre + "verts"].astype(np.float64), z[pre + "weights"].astype(np.float64), ob["groups"]
# Unity <- Blender axis mapping: try the usual candidates and keep the one with the smallest nearest-neighbour residual
cands = {"(-x, z, -y)": lambda v: np.stack([-v[:, 0], v[:, 2], -v[:, 1]], 1), "(x, z, y)": lambda v: np.stack([v[:, 0], v[:, 2], v[:, 1]], 1),
         "(-x, z, y)": lambda v: np.stack([-v[:, 0], v[:, 2], v[:, 1]], 1), "(x, z, -y)": lambda v: np.stack([v[:, 0], v[:, 2], -v[:, 1]], 1)}
best = None
for name, fn in cands.items():
    t = cKDTree(fn(BV))
    d, i = t.query(bind)
    res = float(np.median(d))
    if best is None or res < best[0]:
        best = (res, name, i, d)
print("axis map %s: median residual %.5f m, max %.5f m" % (best[1], best[0], best[3].max()))
u2b = best[2]                                                               # unity vertex -> blender vertex

for pose in ("crouch", "sit", "lcrouch", "lhip90"):
    P = f32("%s_driven_V.f32" % pose)
    r = np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1) / np.maximum(L0, 1e-9)
    over = r > 2.0
    print("%-8s edges over 2x: %d, max %.2f, p99 %.2f" % (pose, over.sum(), r.max(), np.percentile(r, 99)))
    if pose != "crouch":
        continue
    # which vertices carry the over-stretched edges
    cnt = np.zeros(n, int)
    np.add.at(cnt, E[over].ravel(), 1)
    vs = np.where(cnt > 0)[0]
    bv = np.unique(u2b[vs])
    print("  vertices on over-2x edges: %d unity / %d blender" % (len(vs), len(bv)))
    top = np.argsort(-r)[:14]
    dom = lambda b: ", ".join("%s %.2f" % (G[k], BW[b, k]) for k in np.argsort(-BW[b])[:3] if BW[b, k] > 0.02)  # noqa: E731
    for e in top:
        a, b = E[e]
        print("   %.2fx  rest %.1f mm  blender %d [%s]  --  %d [%s]  rest pos (%.3f, %.3f, %.3f)" % (r[e], L0[e] * 1000, u2b[a], dom(u2b[a]), u2b[b], dom(u2b[b]), *rest[a]))
    # spatial clusters of the over-stretched edges (by rest position: height y and side x)
    mid = (rest[E[over, 0]] + rest[E[over, 1]]) / 2
    print("  over-2x edge midpoints: height y %.2f..%.2f m (median %.2f); |x| median %.3f; front(+z)/back(-z) split %d/%d"
          % (mid[:, 1].min(), mid[:, 1].max(), np.median(mid[:, 1]), np.median(np.abs(mid[:, 0])), (mid[:, 2] > 0).sum(), (mid[:, 2] <= 0).sum()))
    # weight discontinuity along those edges: L1 distance of the two ends' weight rows
    wd = np.abs(BW[u2b[E[:, 0]]] - BW[u2b[E[:, 1]]]).sum(1)
    print("  weight-row difference across an edge (L1): over-2x edges median %.2f, p90 %.2f; all host edges median %.2f, p90 %.2f"
          % (np.median(wd[over]), np.percentile(wd[over], 90), np.median(wd), np.percentile(wd, 90)))
    big = over & (wd > 0.8)
    print("  over-2x edges whose two ends differ by more than 0.8 in weights: %d (stretch sum share %.0f%%)" % (big.sum(), 100 * (r[big] - 1).sum() / max((r[over] - 1).sum(), 1e-9)))
    np.save(Path(__file__).with_name("crouch_over_edges.npy"), np.column_stack([u2b[E[over, 0]], u2b[E[over, 1]], (r[over] * 1000).astype(int)]))
