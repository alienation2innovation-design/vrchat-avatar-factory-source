"""Isolate rest shape, skinning and each corrective at the walk poses on the real Unity renderer data; validated against Unity's own posed vertices."""
import json, re, sys, pickle
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from tools.phase import component_digest as CD

B = Path(r"C:/Projects/vrchat-avatar-factory/builds"); A = B / "_avatar"
SHA = "7b4650754d7c02d2fe9b3fcf843e45466c44b06522e2925cfedca02a9a55ff6d"
D = A / "lord-z-ship-z4l/regression/walk/dump"; G = json.load(open(A / "lord-z-ship-z4l/regression/walk/garment.json"))
snap = CD.load(A / "_component-snapshots" / SHA); g = snap["objects"]["Lord_Z_Garments"]
geo = json.load(open(D / "geometry.json")); bind = np.fromfile(D / "bind_V.f32", "<f4").reshape(-1, 3).astype(float); n = len(bind)
host = np.array(geo["host"]); piece = np.array(geo["piece"])
basis = g["keys"][g["key_order"][0]]; print("keys", g["key_order"])
best = None
for name, T in (("-x,z,-y", lambda v: np.c_[-v[:, 0], v[:, 2], -v[:, 1]]), ("x,z,y", lambda v: np.c_[v[:, 0], v[:, 2], v[:, 1]]), ("-x,z,y", lambda v: np.c_[-v[:, 0], v[:, 2], v[:, 1]]), ("x,z,-y", lambda v: np.c_[v[:, 0], v[:, 2], -v[:, 1]]), ("x,y,z", lambda v: v), ("-x,y,z", lambda v: np.c_[-v[:, 0], v[:, 1], v[:, 2]])):
    d = cKDTree(T(basis)).query(bind)[0]
    if best is None or d.max() < best[1]:
        best = (name, d.max(), T)
print("axis map", best[0], "max match m", best[1]); T = best[2]
_, idx = cKDTree(T(basis)).query(bind)     # unity vertex -> blend vertex
keys = {k: T(g["keys"][k] - basis)[idx] for k in g["key_order"][1:]}
W = g["weights"][idx]; groups = g["groups"]
bones = json.load(open(D / "skin_bones_garment.json")); gi = [groups.index(b) if b in groups else -1 for b in bones]
print("bones", len(bones), "unmatched", sum(i < 0 for i in gi))
Wb = np.stack([W[:, i] if i >= 0 else np.zeros(n) for i in gi], 1)
order = np.argsort(-Wb, 1); keep = np.zeros_like(Wb); r = np.arange(n)[:, None]; keep[r, order[:, :4]] = Wb[r, order[:, :4]]; keep /= np.maximum(keep.sum(1, keepdims=True), 1e-9)


def skin(pose, P):
    M = np.fromfile(D / f"{pose}_driven_skin_garment.f32", "<f4").reshape(-1, 4, 4)
    Ph = np.c_[P, np.ones(len(P))]
    return np.einsum("ij,jkl,il->ik", keep, M[:, :3, :], Ph)


rows = {r["pose"]: r for r in G["poses"]}
out = {}
for pose in ("rest", "w0", "w1", "w2", "w3", "w4", "w5", "lsit"):
    drive = {m[0]: float(m[1]) / 100 for m in re.findall(r"(\w+)=([\d.]+)", rows[pose].get("driven_weights_over_0_5") or "")}
    Vu = np.fromfile(D / f"{pose}_driven_V.f32", "<f4").reshape(-1, 3).astype(float)
    S0 = skin(pose, bind)
    # each key's world contribution at this pose: the skinned displacement (blend deltas are skinned with the vertex)
    names = [k for k in keys if np.abs(keys[k][host]).max() > 1e-6 or np.abs(keys[k][piece]).max() > 1e-6]
    C = {k: skin(pose, bind + keys[k]) - S0 for k in keys}
    pred = S0 + sum(C[k] * w for k, w in drive.items() if k in C)
    err = np.linalg.norm(pred - Vu, axis=1) * 1000
    print(f"{pose}: drive {drive} | predicted vs Unity: all p99 {np.percentile(err,99):.2f} max {err.max():.2f} mm; trousers p99 {np.percentile(err[host],99):.2f} max {err[host].max():.2f}; skin-only vs Unity trousers max {np.linalg.norm(S0[host]-Vu[host],axis=1).max()*1000:.1f} mm")
    out[pose] = dict(drive=drive, Vu=Vu, S0=S0, C={k: C[k] for k in drive if k in C})
hb = bind[host]
print("host bbox bind", hb.min(0), hb.max(0))
print("key sizes on the trousers, mm (max, p99 of moved, n moved, height range y of moved):")
for k, v in keys.items():
    m = np.linalg.norm(v[host], axis=1) * 1000
    if m.max() > 0.01:
        mv = m > 0.1
        print(f"  {k}: max {m.max():.1f} p99 {np.percentile(m[mv],99) if mv.any() else 0:.1f} n {mv.sum()} y {hb[mv,1].min():.3f}..{hb[mv,1].max():.3f}  x-sign {np.mean(np.sign(hb[mv,0])):.2f}")
pickle.dump(dict(out={p: {k: v for k, v in x.items()} for p, x in out.items()}, keys=keys, bind=bind, host=host, piece=piece, geo_tri=np.array(geo["triangles"]).reshape(-1, 3), idx=idx, keep=keep, bones=bones), open(sys.argv[1], "wb"))
