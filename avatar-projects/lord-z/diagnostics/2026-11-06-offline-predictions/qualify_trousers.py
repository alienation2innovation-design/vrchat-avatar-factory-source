"""READ-ONLY qualification of a trouser weighting predictor against z4i's ACTUAL recorded Unity deformation (AFGarment dump of 2026-11-05).

Codex review, 2026-11-06, point 4.  The earlier clip_predict.py (a) did not reproduce Unity's own inside-body count on the unchanged candidate (0.0353 against 0.0521
in crouch) and (b) stood in for a weight transfer with a local rigid fit of the body's motion, which is not the same thing as giving a cloth vertex the skin's weight
row.  Neither may be used to reject a method.  This script builds the real thing and says, from the recorded data, how far it can be trusted:

  A. skinning model   posed cloth = sum_b W[v,b] * M_b(pose) * (bind_v + driven corrective keys).  The per-bone matrices M_b are SOLVED from Unity's recorded posed
                      garment (half of the vertices) and checked on the other half and on the BODY, which took no part in the fit.
  B. inside test      Unity's rule (nearest body vertex, inside when behind that vertex's baked normal) with normals rebuilt from the candidate's own custom normals,
                      skinned with the solved matrices; compared with the count Unity recorded for every pose.
  C. only if A and B hold: an exact weight transfer (a cloth row replaced by / blended toward the weight row of the body vertex beneath it) evaluated with the solved
     matrices.

Nothing is written to the project; no application runs."""
import json
import re
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(r"C:\Projects\vrchat-avatar-factory\builds")
RUN = ROOT / "_avatar" / "lord-z-ship-z4i" / "regression" / "dump-20261105T120928Z"
D = RUN / "dump"
SNAP = ROOT / "_avatar" / "_component-snapshots"
SHA = "7b4650754d7c02d2fe9b3fcf843e45466c44b06522e2925cfedca02a9a55ff6d"
g = json.loads((D / "geometry.json").read_text(encoding="utf-8"))
gar = json.loads((RUN / "garment.json").read_text(encoding="utf-8"))
z = np.load(SNAP / (SHA + ".npz"), allow_pickle=True)
sm = json.loads((SNAP / (SHA + ".json")).read_text(encoding="utf-8"))
to_unity = lambda v: np.stack([-v[:, 0], v[:, 2], -v[:, 1]], 1)  # noqa: E731
f32 = lambda name: np.fromfile(D / name, dtype="<f4").reshape(-1, 3).astype(np.float64)  # noqa: E731
POSES = [p["pose"] for p in gar["poses"]]
unity_inside = {p["pose"]: p["host"]["inside_body_fraction"] for p in gar["poses"]}
driven = {p["pose"]: {m.group(1): float(m.group(2)) / 100.0 for m in re.finditer(r"([A-Za-z0-9_]+)=([0-9.]+)", p.get("driven_weights_over_0_5") or "")} for p in gar["poses"]}

go = sm["objects"]["Lord_Z_Garments"]
gp = go["prefix"] + "_"
GV, GW, GG = to_unity(z[gp + "verts"].astype(np.float64)), z[gp + "weights"].astype(np.float64), go["groups"]
keys = {name: to_unity(z[gp + "key%d" % i].astype(np.float64)) - GV for i, name in enumerate(go["key_order"]) if i > 0}
bo = sm["objects"]["Lord_Z_Base_Body"]
bp = bo["prefix"] + "_"
BV, BW, BG = to_unity(z[bp + "verts"].astype(np.float64)), z[bp + "weights"].astype(np.float64), bo["groups"]

bind = f32("bind_V.f32")
n = len(bind)
d0, u2b = cKDTree(GV).query(bind)
print("cloth: %d unity vertices matched to blender vertices within %.6f mm (max)" % (n, d0.max() * 1000))
host_ids = np.array(g["host"])
tri = np.array(g["triangles"], dtype=np.int64).reshape(-1, 3)
btri = np.array(g["body_triangles"], dtype=np.int64).reshape(-1, 3)
Wc = GW[u2b]                                                                # the cloth's weight rows, unity vertex order
used = np.where(Wc.sum(0) > 1e-6)[0]                                        # bones that carry cloth weight: only these can be solved from the cloth


def rest_shape(pose, base=None):
    x = (bind if base is None else base).copy()
    for k, w in driven[pose].items():
        if k in keys:
            x = x + w * keys[k][u2b]
    return x


def solve(pose, rows):
    """Least squares for the 3x4 matrix of every bone that carries cloth weight, from Unity's posed cloth restricted to `rows`."""
    x = rest_shape(pose)[rows]
    P = f32("%s_driven_V.f32" % pose)[rows]
    A = np.zeros((len(rows), 4 * len(used)))
    for j, b in enumerate(used):
        w = Wc[rows, b]
        A[:, 4 * j:4 * j + 3] = w[:, None] * x
        A[:, 4 * j + 3] = w
    X, *_ = np.linalg.lstsq(A, P, rcond=None)
    return {int(b): X[4 * j:4 * j + 4].T for j, b in enumerate(used)}      # bone -> 3x4


def skin(M, W, x, groups):
    out = np.zeros_like(x)
    cov = np.zeros(len(x))
    for gi, name in enumerate(groups):
        b = GG.index(name) if name in GG else None
        if b is None or b not in M:
            continue
        w = W[:, gi]
        nz = w > 0
        if nz.any():
            out[nz] += w[nz, None] * (x[nz] @ M[b][:, :3].T + M[b][:, 3])
            cov[nz] += w[nz]
    return out, cov


rng = np.random.default_rng(7)
perm = rng.permutation(n)
fit, hold = np.sort(perm[: n // 2]), np.sort(perm[n // 2:])
print("A. skinning model: bones solved from the cloth %d of %d; fitted on %d cloth vertices, checked on the other %d and on the body (not in the fit)" % (len(used), len(GG), len(fit), len(hold)))
MAT, worst_hold, body_map = {}, 0.0, None
host_mask = np.zeros(n, bool)
host_mask[host_ids] = True
for pose in POSES:
    M = solve(pose, fit)
    MAT[pose] = M
    pred, _ = skin(M, Wc, rest_shape(pose), GG)
    P = f32("%s_driven_V.f32" % pose)
    e = np.linalg.norm(pred - P, axis=1) * 1000
    hh = hold[host_mask[hold]]
    # the body: blender bind vertices skinned with the SAME matrices, against Unity's posed body
    bpred, cov = skin(M, BW, BV, BG)
    Bact = f32("%s_driven_body.f32" % pose)
    okb = cov > 0.999
    dd, jj = cKDTree(Bact).query(bpred[okb])
    if pose == "rest":
        body_map = (np.where(okb)[0], jj, dd)
    legs = okb & (BV[:, 1] < 0.95) & (BV[:, 1] > 0.15)                      # hips to ankles: where the trousers are
    dl, _ = cKDTree(Bact).query(bpred[legs])
    worst_hold = max(worst_hold, float(np.percentile(e[hh], 99)))
    print("   %-8s cloth held-out: median %.4f p99 %.4f max %.4f mm (trousers held-out p99 %.4f) | body hips-to-ankles (%d verts): nearest recorded vertex median %.4f p99 %.4f mm"
          % (pose, np.median(e[hold]), np.percentile(e[hold], 99), e[hold].max(), np.percentile(e[hh], 99), int(legs.sum()), np.median(dl) * 1000, np.percentile(dl, 99) * 1000))
A_ok = worst_hold < 0.05
print("   => the skinning model %s Unity's recorded cloth on vertices it never saw (worst trousers held-out p99 %.4f mm)" % ("REPRODUCES" if A_ok else "DOES NOT reproduce", worst_hold))

# ---- B. Unity's inside test with rebuilt normals
loop_vert, cn = z[bp + "loop_vert"], to_unity(z[bp + "custom_normals"].astype(np.float64))
VN = np.zeros_like(BV)
np.add.at(VN, loop_vert, cn)
VN /= np.maximum(np.linalg.norm(VN, axis=1), 1e-12)[:, None]


def geo_normals(Vb):
    N = np.zeros_like(Vb)
    fn = np.cross(Vb[btri[:, 1]] - Vb[btri[:, 0]], Vb[btri[:, 2]] - Vb[btri[:, 0]])
    for k in range(3):
        np.add.at(N, btri[:, k], fn)
    return N / np.maximum(np.linalg.norm(N, axis=1), 1e-12)[:, None]


def unity_normals(pose):
    """Per UNITY body vertex: the blender vertex's custom normal skinned with the solved matrices where the vertex is matched, else the geometric normal."""
    M = MAT[pose]
    Bact = f32("%s_driven_body.f32" % pose)
    N = geo_normals(Bact)
    bpred, cov = skin(M, BW, BV, BG)
    nrm = np.zeros_like(BV)
    for gi, name in enumerate(BG):
        b = GG.index(name) if name in GG else None
        if b is None or b not in M:
            continue
        w = BW[:, gi]
        nz = w > 0
        if nz.any():
            nrm[nz] += w[nz, None] * (VN[nz] @ M[b][:, :3].T)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1), 1e-12)[:, None]
    okb = np.where(cov > 0.999)[0]
    dd, jj = cKDTree(bpred[okb]).query(Bact)                                # every unity body vertex -> its blender vertex (in this pose)
    hit = dd < 2e-4
    N[hit] = nrm[okb[jj[hit]]]
    return Bact, N, float(hit.mean())


def inside(P, Bact, N, tree=None):
    tree = tree or cKDTree(Bact)
    _, j = tree.query(P)
    return np.einsum("ij,ij->i", P - Bact[j], N[j]) < 0


print("B. Unity's inside test on the UNCHANGED candidate: recorded by Unity | rebuilt (custom normals skinned) | geometric normals only")
B_dev = 0
cache = {}
for pose in POSES:
    Bact, N, hit = unity_normals(pose)
    P = f32("%s_driven_V.f32" % pose)[host_ids]
    t = cKDTree(Bact)
    mine = int(inside(P, Bact, N, t).sum())
    geo = int(inside(P, Bact, geo_normals(Bact), t).sum())
    rec = int(round(unity_inside[pose] * len(host_ids)))
    cache[pose] = (Bact, N, t)
    B_dev = max(B_dev, abs(mine - rec))
    print("   %-8s %4d (%.4f) | %4d (%.4f)  difference %+d | %4d   [body vertices matched for normals: %.1f%%]" % (pose, rec, unity_inside[pose], mine, mine / len(host_ids), mine - rec, geo, 100 * hit))
B_ok = B_dev <= 3
print("   => the rebuilt inside test %s Unity's recorded counts (largest difference %d vertices of %d)" % ("REPRODUCES" if B_ok else "DOES NOT reproduce", B_dev, len(host_ids)))

if not (A_ok and B_ok):
    print("C. NOT RUN: a predictor that does not reproduce the unchanged candidate is not used to accept or reject a method.")
    raise SystemExit(0)

# ---- C. the exact weight transfer under the qualified model
ht = tri[host_mask[tri].all(1)]
E = np.unique(np.sort(np.concatenate([ht[:, [0, 1]], ht[:, [1, 2]], ht[:, [2, 0]]]), axis=1), axis=0)
restC = f32("rest_driven_V.f32")
L0 = np.linalg.norm(restC[E[:, 0]] - restC[E[:, 1]], axis=1)
ok_edge = L0 > 0.002
_, nn_body = cKDTree(BV).query(bind)                                        # the body vertex beneath each cloth vertex, in BIND space
skin_rows = np.zeros((n, len(GG)))
for gi, name in enumerate(BG):
    if name in GG:
        skin_rows[:, GG.index(name)] = BW[nn_body, gi]
lost = 1.0 - skin_rows.sum(1)                                               # body weight on bones the cloth has no group for


def evaluate(Wn):
    out = {}
    for pose in POSES:
        Bact, N, t = cache[pose]
        P, _ = skin(MAT[pose], Wn, rest_shape(pose), GG)
        ins = inside(P[host_ids], Bact, N, t)
        r = np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1) / np.maximum(L0, 1e-9)
        out[pose] = (int(ins.sum()), int(((r > 2) & ok_edge).sum()), float(r[ok_edge].max()))
    return out


base = evaluate(Wc)
print("C. exact weight transfer under the qualified model (inside count / edges over 2x / largest stretch), %d trouser vertices; the criterion pose is crouch (limit 0.05 = %d vertices):" % (len(host_ids), int(0.05 * len(host_ids))))
print("   %-44s " % "model, current weights" + "  ".join("%s %d/%d/%.2f" % (p, *base[p]) for p in POSES if p != "rest"))
Bact, N, t = cache["crouch"]
Pc, _ = skin(MAT["crouch"], Wc, rest_shape("crouch"), GG)
ins_c = np.zeros(n, bool)
ins_c[host_ids] = inside(Pc[host_ids], Bact, N, t)
rows = np.where(ins_c & (lost < 0.02))[0]
print("   rows inside in crouch: %d; of them %d have a skin row the cloth's bone groups can carry" % (int(ins_c.sum()), len(rows)))
ring = {}
for a_, b_ in E:
    ring.setdefault(int(a_), set()).add(int(b_))
    ring.setdefault(int(b_), set()).add(int(a_))
for label, alpha, ring_alpha in (("skin row, alpha 1.0", 1.0, 0.0), ("skin row, alpha 0.5", 0.5, 0.0), ("skin row, alpha 0.3", 0.3, 0.0), ("skin row, alpha 0.5, neighbours 0.25", 0.5, 0.25), ("skin row, alpha 0.3, neighbours 0.15", 0.3, 0.15)):
    a = np.zeros(n)
    a[rows] = alpha
    if ring_alpha:
        for v in rows:
            for q in ring.get(int(v), ()):
                if a[q] == 0 and lost[q] < 0.02:
                    a[q] = ring_alpha
    Wn = (1 - a)[:, None] * Wc + a[:, None] * skin_rows
    res = evaluate(Wn)
    print("   %-44s " % ("%s (rows %d)" % (label, int((a > 0).sum()))) + "  ".join("%s %d/%d/%.2f" % (p, *res[p]) for p in POSES if p != "rest"))
