"""Remaining defects on z4m, predicted only: (A) the knee-band corner, (B) deep-bend return of the old outer shape.  Thigh-frame measure, because a raised leg's outline is not itself a bulge."""
import json, re, sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from tools.phase import component_digest as CD
B = Path(r"C:/Projects/vrchat-avatar-factory/builds"); A = B / "_avatar"; R = B / "_missions/lord-z/repairs/lz-trouser-silhouette"
D = A / "lord-z-ship-z4m/verification/dump"; geo = json.load(open(D / "geometry.json")); host = np.array(geo["host"]); n = geo["vertices"]
bind = np.fromfile(D / "bind_V.f32", "<f4").reshape(-1, 3).astype(float); R_, L_ = host[bind[host, 0] > 0], host[bind[host, 0] < 0]
snap = CD.load(A / "_component-snapshots" / json.load(open(R / "attempt-12.blend.preservation.json"))["output"]["sha256"]); g = snap["objects"]["Lord_Z_Garments"]; basis = g["keys"]["Basis"]
T = lambda v: np.c_[-v[:, 0], v[:, 2], -v[:, 1]]; _, idx = cKDTree(T(basis)).query(bind); keys = {k: T(g["keys"][k] - basis)[idx] for k in g["key_order"][1:]}
bones = json.load(open(D / "skin_bones_garment.json")); gi = [g["groups"].index(b) if b in g["groups"] else -1 for b in bones]; W = g["weights"][idx]; Wb = np.stack([W[:, i] if i >= 0 else np.zeros(n) for i in gi], 1)
o = np.argsort(-Wb, 1); keep = np.zeros_like(Wb); r = np.arange(n)[:, None]; keep[r, o[:, :4]] = Wb[r, o[:, :4]]; keep /= np.maximum(keep.sum(1, keepdims=True), 1e-9); bi = {x: i for i, x in enumerate(bones)}
rows = {x["pose"]: x for x in json.load(open(A / "lord-z-ship-z4m/verification/garment.json"))["poses"]}


def posed(p, edit=None, base=None):
    w = {m[0]: float(m[1]) / 100 for m in re.findall(r"(Corr\w*_\w+)=([\d.]+)", rows[p].get("driven_weights_over_0_5") or "")}
    P = (bind if base is None else base).copy()
    for k, v in w.items():
        if k in keys:
            P = P + (keys[k] + (edit or {}).get(k, 0)) * v
    M = np.fromfile(D / f"{p}_driven_skin_garment.f32", "<f4").reshape(-1, 4, 4)
    return np.einsum("ij,jkl,il->ik", keep, M[:, :3, :], np.c_[P, np.ones(len(P))])


def inside(p, V):
    B_ = np.fromfile(D / f"{p}_driven_body.f32", "<f4").reshape(-1, 3); N = np.fromfile(D / f"{p}_driven_body_N.f32", "<f4").reshape(-1, 3); dist, j = cKDTree(B_).query(V[host])
    return float(np.mean((((V[host] - B_[j]) * N[j]).sum(1) < 0) & (dist < .06))) * 100


def outer_in_bone(p, V, ids, bone, sign):
    """Outer side of the leg in the bone's own frame, by rest height: how far it stands beyond the rest line (mm), max over thigh bands."""
    M = np.fromfile(D / f"{p}_driven_skin_garment.f32", "<f4").reshape(-1, 4, 4)[bi[bone]]; L = (np.linalg.inv(M) @ np.c_[V[ids], np.ones(len(ids))].T).T[:, :3]; y = bind[ids, 1]; out = []
    for z in np.arange(.42, .72, .03):
        m = np.abs(y - z) < .02
        out.append((np.percentile(sign * L[m, 0], 95) - np.percentile(sign * bind[ids][m, 0], 95)) * 1000)
    return float(np.max(out)), float(np.arange(.42, .72, .03)[int(np.argmax(out))])


print("B. outer side of the raised leg beyond its rest line, in the thigh's own frame (mm, height); inside %")
legs = {"lhip": ("Left", L_, -1), "rhip": ("Right", R_, 1)}
print("Corr_Hip90 outer row at height .45-.55, full weight: L", np.round(np.abs(keys["Corr_Hip90_L"][L_, 0][np.abs(bind[L_, 1] - .5) < .05]).max() * 1000), "R", np.round(np.abs(keys["Corr_Hip90_R"][R_, 0][np.abs(bind[R_, 1] - .5) < .05]).max() * 1000))
def trim(f):
    e = {}
    for k, ids, sgn in (("Corr_Hip90_L", L_, -1), ("Corr_Hip90_R", R_, 1)):
        v = np.zeros_like(bind); out = keys[k][ids, 0] * sgn > 0; v[ids[out], 0] = -(1 - f) * keys[k][ids[out], 0]; e[k] = v
    return e
for f in (1.0, .75, .5, .25, 0.0):
    line = []
    for p, (side, ids, s) in (("lhip60", legs["lhip"]), ("lhip90", legs["lhip"]), ("lsit", legs["lhip"]), ("rhip90", legs["rhip"])):
        V = posed(p, trim(f)); e = outer_in_bone(p, V, ids, side + "UpperLeg", s); line.append(f"{p} out {e[0]:.0f}@{e[1]:.2f} in {inside(p,V):.2f}")
    for p in ("sit", "crouch", "lcrouch"):
        line.append(f"{p} in {inside(p,posed(p,trim(f))):.2f}")
    print(f" Corr_Hip90 outer row kept {f:.2f}: " + " | ".join(line))

print("\nA. knee band: rest outer line and the corner when the knee bends")
for side, ids, s in (("L", L_, -1), ("R", R_, 1)):
    print(side, "rest outer mm by height", {round(float(z), 2): round(float(np.percentile(s * bind[ids, 0][np.abs(bind[ids, 1] - z) < .012], 95) * 1000)) for z in np.arange(.20, .46, .03)})
def corner_edit(h):
    """Basis only: the outer side between z .22 and .44 pulled to a straight line (hypothetical)"""
    P = bind.copy()
    for ids, s in ((L_, -1), (R_, 1)):
        y = bind[ids, 1]; zs = np.arange(.20, .46, .01); pr = np.array([np.percentile(s * bind[ids, 0][np.abs(y - z) < .012], 95) for z in zs])
        tgt = np.interp(zs, [.215, .44], [np.interp(.215, zs, pr), np.interp(.44, zs, pr)]) + h * np.sin(np.clip((zs - .215) / .225, 0, 1) * np.pi)
        sc = np.minimum(1, (tgt - .11) / np.maximum(pr - .11, 1e-6)); sc = np.convolve(np.pad(sc, 2, mode="edge"), np.ones(5) / 5, mode="valid"); ax = s * bind[ids, 0]; o_ = ax > .11
        P[ids[o_], 0] = s * (.11 + (ax[o_] - .11) * np.interp(y[o_], zs, sc))
    return P
def prom(V, ids, s):
    y = V[ids, 1]; u = s * V[ids, 0]; bands = np.arange(.22, .60, .02); p = np.array([np.percentile(u[np.abs(y - b) < .015], 97) if (np.abs(y - b) < .015).sum() > 3 else np.nan for b in bands]); best = 0
    for i in range(4, len(bands) - 4):
        if not np.isnan(p[[i - 4, i, i + 4]]).any():
            best = max(best, p[i] - .5 * (p[i - 4] + p[i + 4]))
    return best * 1000
for h in (None, .012, .006, 0.0):
    P = bind if h is None else corner_edit(h); line = []
    for pp in ("rest", "w2", "w5", "lhip45k90", "lsit", "crouch"):
        V = posed(pp, base=P); line.append(f"{pp} corner {max(prom(V,L_,-1),prom(V,R_,1)):.0f} in {inside(pp,V):.2f}")
    print(f" outer knee band straightened, fullness {h}: " + " | ".join(line))
