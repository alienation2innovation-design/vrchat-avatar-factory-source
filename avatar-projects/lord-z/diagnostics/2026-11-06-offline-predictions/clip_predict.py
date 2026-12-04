"""READ-ONLY feasibility prediction for a NEW weighting method on the trousers' clipping rows, on z4i's recorded Unity dump (no application; nothing written to the project).

Method under test ("follow the skin underneath"): a trouser vertex that ends up inside the body in the deep poses gets its weight row blended toward the row of the
body vertex nearest to it at rest (alpha).  Linear blend skinning is linear in the weights, so the posed position under the blended row is
(1 - alpha) * recorded position + alpha * (the position it would have riding rigidly on that skin point), and the second term is taken from the recorded body
motion itself (local rigid fit of the body's neighbourhood, rest -> pose).  The inside test is Unity's own (nearest body vertex, its normal)."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

D = Path(r"C:\Projects\vrchat-avatar-factory\builds\_avatar\lord-z-ship-z4i\regression\dump-20261105T120928Z\dump")
g = json.loads((D / "geometry.json").read_text(encoding="utf-8"))
n = g["vertices"]
f32 = lambda name: np.fromfile(D / name, dtype="<f4").reshape(-1, 3).astype(np.float64)  # noqa: E731
POSES = ["crouch", "sit", "lcrouch", "lsit", "lhip90", "rhip90", "zero"]
tri = np.array(g["triangles"], dtype=np.int64).reshape(-1, 3)
btri = np.array(g["body_triangles"], dtype=np.int64).reshape(-1, 3)
host_ids = np.array(g["host"])
host = np.zeros(n, bool)
host[host_ids] = True
ht = tri[host[tri].all(1)]
E = np.unique(np.sort(np.concatenate([ht[:, [0, 1]], ht[:, [1, 2]], ht[:, [2, 0]]]), axis=1), axis=0)
restC, restB = f32("rest_driven_V.f32"), f32("rest_driven_body.f32")
L0 = np.linalg.norm(restC[E[:, 0]] - restC[E[:, 1]], axis=1)
ok_edge = L0 > 0.002                                                       # the measure's own minimum edge (a 0.1 mm edge is not a stretch reading)


def normals(Vb):
    N = np.zeros_like(Vb)
    fn = np.cross(Vb[btri[:, 1]] - Vb[btri[:, 0]], Vb[btri[:, 2]] - Vb[btri[:, 0]])
    for k in range(3):
        np.add.at(N, btri[:, k], fn)
    return N / np.maximum(np.linalg.norm(N, axis=1), 1e-12)[:, None]


def inside(P, Vb, Nb=None, tree=None):
    Nb = normals(Vb) if Nb is None else Nb
    tree = cKDTree(Vb) if tree is None else tree
    d, j = tree.query(P)
    return np.einsum("ij,ij->i", P - Vb[j], Nb[j]) < 0


# body neighbourhoods (one ring by triangles) for the local rigid fit
nb = [[] for _ in range(len(restB))]
for a, b, c in btri:
    nb[a] += [b, c]
    nb[b] += [a, c]
    nb[c] += [a, b]
treeR = cKDTree(restB)
_, nnb = treeR.query(restC[host_ids], k=1)                                 # nearest body vertex at rest, per host vertex


def ride(v_rest, j, Bp):
    """Where a point v_rest (rest) goes when it rides rigidly on the body around vertex j: Kabsch fit of j's two-ring, rest -> posed."""
    ring = set(nb[j]) | {j}
    for q in list(ring):
        ring |= set(nb[q])
    ring = np.fromiter(ring, dtype=np.int64)
    A, B = restB[ring], Bp[ring]
    ca, cb = A.mean(0), B.mean(0)
    Hm = (A - ca).T @ (B - cb)
    U, S, Vt = np.linalg.svd(Hm)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return R @ (v_rest - ca) + cb


base, posed, bodyp = {}, {}, {}
for p in POSES:
    posed[p], bodyp[p] = f32("%s_driven_V.f32" % p), f32("%s_driven_body.f32" % p)
    ins = inside(posed[p][host_ids], bodyp[p])
    r = np.linalg.norm(posed[p][E[:, 0]] - posed[p][E[:, 1]], axis=1) / np.maximum(L0, 1e-9)
    base[p] = {"inside": ins, "frac": ins.mean(), "over2x": int(((r > 2) & ok_edge).sum()), "max": float(r[ok_edge].max())}
print("recorded (Unity's own inside test replicated): " + "  ".join("%s %.4f (%d over 2x, max %.2f)" % (p, base[p]["frac"], base[p]["over2x"], base[p]["max"]) for p in POSES))

# rows under test: host vertices inside the body in crouch (the criterion's pose)
rows = np.where(base["crouch"]["inside"])[0]
print("host vertices inside in crouch: %d of %d" % (len(rows), len(host_ids)))


def trial(alpha, ring_alpha, select):
    """Blend the selected rows by alpha and their one-ring neighbours (in the host) by ring_alpha.  Returns per-pose fraction, over-2x edges, max stretch."""
    sel = rows[select]
    a = np.zeros(len(host_ids))
    a[sel] = alpha
    if ring_alpha:
        pos = {int(v): i for i, v in enumerate(host_ids)}
        hs = set(int(host_ids[i]) for i in sel)
        for u, v in E:
            if int(u) in hs and int(v) in pos and a[pos[int(v)]] == 0:
                a[pos[int(v)]] = ring_alpha
            if int(v) in hs and int(u) in pos and a[pos[int(u)]] == 0:
                a[pos[int(u)]] = ring_alpha
    moved = np.where(a > 0)[0]
    out = {}
    for p in POSES:
        P = posed[p].copy()
        for i in moved:
            v = host_ids[i]
            P[v] = (1 - a[i]) * posed[p][v] + a[i] * ride(restC[v], int(nnb[i]), bodyp[p])
        ins = inside(P[host_ids], bodyp[p])
        r = np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1) / np.maximum(L0, 1e-9)
        out[p] = {"frac": float(ins.mean()), "over2x": int(((r > 2) & ok_edge).sum()), "max": float(r[ok_edge].max())}
    return out, len(moved)


# how deep each inside row sits (crouch), to try the shallow ones first: they need the least change
Nb = normals(bodyp["crouch"])
d, j = cKDTree(bodyp["crouch"]).query(posed["crouch"][host_ids[rows]])
depth = -np.einsum("ij,ij->i", posed["crouch"][host_ids[rows]] - bodyp["crouch"][j], Nb[j])
print("depth of those rows in crouch, mm: p10 %.1f  p50 %.1f  p90 %.1f  max %.1f" % tuple(np.percentile(depth, q) * 1000 for q in (10, 50, 90, 100)))
order = np.argsort(depth)
for label, select, alpha, ring in (("all rows, alpha 1.0", slice(None), 1.0, 0.0), ("all rows, alpha 0.5", slice(None), 0.5, 0.0), ("all rows, alpha 0.5 + ring 0.25", slice(None), 0.5, 0.25),
                                   ("shallowest 60, alpha 1.0", order[:60], 1.0, 0.0), ("shallowest 60, alpha 0.6 + ring 0.3", order[:60], 0.6, 0.3),
                                   ("shallowest 30, alpha 1.0", order[:30], 1.0, 0.0), ("deepest 60, alpha 1.0", order[-60:], 1.0, 0.0)):
    out, moved = trial(alpha, ring, select)
    print("%-36s rows %3d | " % (label, moved) + "  ".join("%s %.4f/%d/%.2f" % (p, out[p]["frac"], out[p]["over2x"], out[p]["max"]) for p in POSES))
    sys.stdout.flush()
