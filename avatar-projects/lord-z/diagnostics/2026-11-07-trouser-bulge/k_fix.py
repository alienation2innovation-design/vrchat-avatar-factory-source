"""PREDICTION ONLY, no file written to any candidate: the forward bump of the trouser rest shape straightened in depth, evaluated at every dumped pose through the validated reconstruction."""
import json, pickle, re, sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
S = Path(sys.argv[1]); d = pickle.load(open(S / "k_iso.pkl", "rb"))
exec(open(S / "k_eval.py", encoding="utf-8").read().split('POSES = [')[0].split('S = Path(sys.argv[1]); d = pickle.load(open(S / "k_iso.pkl", "rb"))')[1])
ALLP = [p for p in ("rest", "w0", "w1", "w2", "w3", "w4", "w5", "lhip30", "lhip45", "lhip60", "rhip30", "rhip45", "rhip60", "lhip45k90", "rhip45k90", "lhip90", "rhip90", "lsit", "rsit", "sit", "crouch", "lcrouch") if p in DUMPS or True]
DUMPS.update({"w4": Z / "regression/walk/dump", "rhip30": Z / "midraise/dump", "rhip45k90": Z / "midraise/dump", "rhip90": Z / "regression/dump/dump", "lcrouch": Z / "regression/dump/dump"})
ALLP = [p for p in ALLP if (DUMPS[p] / f"{p}_driven_skin_garment.f32").is_file() and p in rows]
geo = json.load(open(Z / "regression/walk/dump/geometry.json")); tri = np.array(geo["triangles"]).reshape(-1, 3); piece = np.array(geo["piece"])
ht = tri[np.isin(tri, host).all(1)]


def normals(V):
    n = np.zeros_like(V); c = np.cross(V[ht[:, 1]] - V[ht[:, 0]], V[ht[:, 2]] - V[ht[:, 0]])
    for i in range(3):
        np.add.at(n, ht[:, i], c)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def behind(V):
    N = normals(V); dd, j = cKDTree(V[host]).query(V[piece]); h = host[j]
    return float(np.mean(((V[piece] - V[h]) * N[h]).sum(1) < 0))


def stretch_host(V, P0):
    e = np.unique(np.sort(np.r_[ht[:, [0, 1]], ht[:, [1, 2]], ht[:, [2, 0]]], axis=1), axis=0)
    a = np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1); b = np.linalg.norm(P0[e[:, 0]] - P0[e[:, 1]], axis=1); ok = b > 1e-3
    r = a[ok] / b[ok]
    return float((r > 2).sum()), float(np.percentile(r, 99))


Y = np.arange(0.40, 0.84, 0.01)


def design(belly_mm, y_low=0.44, y_high=0.78, pivot=0.03):
    D = np.zeros_like(bind); info = {}
    for leg, ids in (("R", R_), ("L", L_)):
        z, y = bind[ids, 2], bind[ids, 1]
        F = np.array([np.percentile(z[np.abs(y - b) < 0.012], 95) for b in Y])
        F = np.convolve(np.pad(F, 2, mode="edge"), np.ones(5) / 5, mode="valid")
        fl, fh = np.interp(y_low, Y, F), np.interp(y_high, Y, F)
        T = fl + (fh - fl) * (Y - y_low) / (y_high - y_low)
        T = T + belly_mm / 1000 * np.sin(np.clip((Y - y_low) / (y_high - y_low), 0, 1) * np.pi)
        s = np.where((Y >= y_low) & (Y <= y_high), np.minimum(1.0, (T - pivot) / (F - pivot)), 1.0)
        s = np.convolve(np.pad(s, 4, mode="edge"), np.ones(9) / 9, mode="valid")
        fwd = z > pivot
        D[ids[fwd], 2] = (pivot + (z[fwd] - pivot) * np.interp(y[fwd], Y, s)) - z[fwd]
        info[leg] = dict(scale_min=float(s.min()), max_move_mm=float(-D[ids, 2].min() * 1000), peak_before=float(F.max() * 1000), peak_after=float((pivot + (F - pivot) * s).max() * 1000))
    return D, info


def pose_V(p, D, restore=True):
    w = weights(p); P = bind + D
    for k, v in w.items():
        if k not in keys:
            continue
        dk = keys[k]
        if restore and k.startswith("Corr_Hip"):
            sign = 1 if k.endswith("_R") else -1
            dk = dk.copy(); own = np.intersect1d(np.where(np.sign(bind[:, 0]) == sign)[0], host); dk[own] = dk[own] - D[own]   # the hip key keeps its absolute rows on its own leg, as z4i's do
        P = P + dk * v
    return skin(DUMPS[p], p, P)


print("calibration: Unity recorded behind vs this rule", [(p, round(rows[p]["piece"]["behind_host_fraction"], 4), round(behind(np.fromfile(DUMPS[p] / f"{p}_driven_V.f32", "<f4").reshape(-1, 3).astype(float)), 4)) for p in ("w0", "w1", "w2", "lhip30")])
print("reconstruction vs Unity at w1 with D=0, trousers max mm", np.linalg.norm(pose_V("w1", 0 * bind)[host] - np.fromfile(DUMPS["w1"] / "w1_driven_V.f32", "<f4").reshape(-1, 3)[host], axis=1).max() * 1000)
out = {}
for belly in (None, 25, 15, 8):
    D, info = (0 * bind, {}) if belly is None else design(belly)
    res = {}
    for p in ALLP:
        V = pose_V(p, D); sc = score(V)
        res[p] = dict(side=max(sc["R side front"][0], sc["L side front"][0]), q3=max(sc["R 3q out"][0], sc["L 3q out"][0]), front=max(sc["R front out"][0], sc["L front out"][0]), inside=inside(DUMPS[p], p, V), behind=behind(V), over2x=stretch_host(V, bind + D)[0])
    out[belly] = res
    print("\n=== depth straighten, belly left at thigh front:", belly, info)
    print("pose: side-front prominence, 3q, front | inside | banner behind | over-2x edges")
    for p, r in res.items():
        print(f" {p:10s} {r['side']:4.0f} {r['q3']:4.0f} {r['front']:4.0f} | {r['inside']:.4f} | {r['behind']*100:5.2f} % | {r['over2x']:.0f}")
pickle.dump(out, open(S / "k_fix.pkl", "wb"))
# clearance at rest of a chosen design
D, _ = design(15); V = bind + D; B = np.fromfile(DUMPS["rest"] / "rest_driven_body.f32", "<f4").reshape(-1, 3); N = np.fromfile(DUMPS["rest"] / "rest_driven_body_N.f32", "<f4").reshape(-1, 3)
dist, j = cKDTree(B).query(V[host]); sd = ((V[host] - B[j]) * N[j]).sum(1)
print("rest nearest-body mm for moved cloth", round(float(dist[np.abs(D[host, 2]) > 1e-4].min()) * 1000, 1), "signed min", round(float(sd[np.abs(D[host, 2]) > 1e-4].min()) * 1000, 1), "moved verts", int((np.abs(D[host, 2]) > 1e-4).sum()))
