"""Matched evidence for z4m against z4i: z4i's three-quarter motion, preservation, silhouette on Unity's vertices, and the prediction for the next correction of the deep-bend defect (no write)."""
import json, re, sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from factory.avatar import capture_chain as CC
from factory.ops import registry
from tools.phase import component_digest as CD
from tools.phase.ship_finish_chain import default_unity_runner
repo = Path(".").resolve(); B = Path(r"C:/Projects/vrchat-avatar-factory/builds"); A = B / "_avatar"; R = B / "_missions/lord-z/repairs/lz-trouser-silhouette"
KEYS = "w0,w1,w2,w3,w4,w5,w0,rest,lhip60,rest,rhip60,rest"
av = "lord-z-ship-z4i"; proj = B / "_unity" / av; out = A / av / "motion-review/threeq"; out.mkdir(parents=True, exist_ok=True)
if not (out / "garment.json").is_file():
    res = default_unity_runner(proj, "AFGarment.Run", A / av / "chain-logs/motion-review-threeq.log", ["-afCaptureOut", out, "-afPrefab", "Assets/LordZ/Prefabs/LordZ_Ship_z4i_rt.prefab", "-afFxController", "Assets/LordZ/Fx/FX_Combined.controller", "-afPieceToggle", "Toggle_banner_off", "-afPieceMaterial", "panel", "-afHostToggle", "Toggle_trousers_off", "-afPoses", "rest", "-afNoClose", "1", "-afFrames", "10", "-afSeqKeys", KEYS, "-afSeqView", "threeq"],
                               {"UNITY_BATCH": "0", "AF_AVATAR_ID": av, "AF_OPERATION": "motion-review-threeq"}, candidate=proj / "Assets/LordZ/Model/lord-z.fbx", outputs=[str(out / "garment.json")])
    print("z4i threeq", res.get("ok"), res.get("reason") or "")
doc = registry.call(repo, "preservation-verify", {"product": "lord-z", "parent": str(R / "attempt-11.blend"), "successor": str(R / "attempt-12.blend"), "scope": str(R / "job-attempt-12.json")})
print("preservation", doc.get("state"), doc.get("stage"), (doc.get("summary") or "")[:400]); print((doc.get("data") or {}).get("changed"))
ai = CC.assembly_identity(B / "_unity/lord-z-ship-z4i"); am = CC.assembly_identity(B / "_unity/lord-z-ship-z4m")
print("class changes", [k for k in set(ai["classes"]) | set(am["classes"]) if ai["classes"].get(k) != am["classes"].get(k)])
for f in ("material-parity.json", "armref-verify.json", "toggles.txt"):
    print(f, "identical" if (A / "lord-z-ship-z4i" / f).read_bytes() == (A / "lord-z-ship-z4m" / f).read_bytes() else "differs")
print("parity", json.load(open(A / "lord-z-ship-z4m/material-parity.json")).get("ok"))
D = A / "lord-z-ship-z4m/verification/dump"; Di = A / "lord-z-ship-z4i/regression/walk/dump"; Dm = A / "lord-z-ship-z4i-fxdiag/before/dump"
geo = json.load(open(D / "geometry.json")); host = np.array(geo["host"]); piece = np.array(geo["piece"]); n = geo["vertices"]
bind = np.fromfile(D / "bind_V.f32", "<f4").reshape(-1, 3).astype(float)
R_, L_ = host[bind[host, 0] > 0], host[bind[host, 0] < 0]


def prom(V, ids, fn):
    y = V[ids, 1]; u = fn(V[ids]); bands = np.arange(y.min() + .04, y.max() - .02, .02)
    p = np.array([np.percentile(u[np.abs(y - b) < .015], 97) if (np.abs(y - b) < .015).sum() > 3 else np.nan for b in bands])
    best = (0.0, 0.0)
    for i in range(4, len(bands) - 4):
        if not np.isnan(p[[i - 4, i, i + 4]]).any():
            q = p[i] - .5 * (p[i - 4] + p[i + 4])
            if q > best[0]:
                best = (q, bands[i])
    return round(best[0] * 1000), round(best[1], 2)


def sc(V):
    o = {}
    for leg, ids, s in (("R", R_, 1), ("L", L_, -1)):
        o[leg] = dict(side=prom(V, ids, lambda p: p[:, 2]), front=prom(V, ids, lambda p: s * p[:, 0]), q3=prom(V, ids, lambda p: .707 * (s * p[:, 0] + p[:, 2])))
    return o


def worst(s, k):
    return max(s["R"][k], s["L"][k])


print("\nUnity vertices: silhouette prominence mm (height) z4i -> z4m; banner lower-half gap to nearest cloth median/max mm")
low = piece[bind[piece, 1] < np.percentile(bind[piece, 1], 50)]
for p in ("rest", "w0", "w1", "w2", "w3", "w4", "w5", "lhip30", "lhip45", "lhip60", "rhip60", "lhip45k90", "lhip90", "lsit", "sit", "crouch"):
    src = next((d for d in (Di, Dm, A / "lord-z-ship-z4i/regression/dump/dump" if (A / "lord-z-ship-z4i/regression/dump/dump").is_dir() else A / "lord-z-ship-z4i/regression/dump", ) if (d / f"{p}_driven_V.f32").is_file()), None)
    Vm = np.fromfile(D / f"{p}_driven_V.f32", "<f4").reshape(-1, 3).astype(float)
    Vi = None if src is None else np.fromfile(src / f"{p}_driven_V.f32", "<f4").reshape(-1, 3).astype(float)
    a = sc(Vi) if Vi is not None else None; b = sc(Vm)
    g = lambda V: cKDTree(V[host]).query(V[low])[0] * 1000
    gm = g(Vm); gi = g(Vi) if Vi is not None else np.array([0])
    print(f"{p:10s} side {worst(a,'side') if a else '-'} -> {worst(b,'side')} | front {worst(a,'front') if a else '-'} -> {worst(b,'front')} | 3q {worst(a,'q3') if a else '-'} -> {worst(b,'q3')} | gap med {np.median(gi):.0f}->{np.median(gm):.0f} max {gi.max():.0f}->{gm.max():.0f}")

# ---- next correction of the deep-bend defect, predicted on z4m: where the cloth's blend sits against the hip joint
snap = CD.load(A / "_component-snapshots" / json.load(open(R / "attempt-12.blend.preservation.json"))["output"]["sha256"]); g = snap["objects"]["Lord_Z_Garments"]
basis = g["keys"]["Basis"]; T = lambda v: np.c_[-v[:, 0], v[:, 2], -v[:, 1]]
_, idx = cKDTree(T(basis)).query(bind); keys = {k: T(g["keys"][k] - basis)[idx] for k in g["key_order"][1:]}
bones = json.load(open(D / "skin_bones_garment.json")); gi = [g["groups"].index(b) if b in g["groups"] else -1 for b in bones]
W = g["weights"][idx]; Wb = np.stack([W[:, i] if i >= 0 else np.zeros(n) for i in gi], 1)
def norm4(Wb):
    o = np.argsort(-Wb, 1); k = np.zeros_like(Wb); r = np.arange(n)[:, None]; k[r, o[:, :4]] = Wb[r, o[:, :4]]
    return k / np.maximum(k.sum(1, keepdims=True), 1e-9)
b = {x: i for i, x in enumerate(bones)}
rows = {r["pose"]: r for r in json.load(open(A / "lord-z-ship-z4m/verification/garment.json"))["poses"]}
def posed(p, keep):
    w = {m[0]: float(m[1]) / 100 for m in re.findall(r"(Corr\w*_\w+)=([\d.]+)", rows[p].get("driven_weights_over_0_5") or "")}
    P = bind.copy()
    for k, v in w.items():
        if k in keys: P = P + keys[k] * v
    M = np.fromfile(D / f"{p}_driven_skin_garment.f32", "<f4").reshape(-1, 4, 4)
    return np.einsum("ij,jkl,il->ik", keep, M[:, :3, :], np.c_[P, np.ones(len(P))])
def inside(p, V):
    B_ = np.fromfile(D / f"{p}_driven_body.f32", "<f4").reshape(-1, 3); N = np.fromfile(D / f"{p}_driven_body_N.f32", "<f4").reshape(-1, 3)
    dist, j = cKDTree(B_).query(V[host]); return float(np.mean((((V[host] - B_[j]) * N[j]).sum(1) < 0) & (dist < .06)))
print("\nthigh weight by height on the trouser cloth; leg head at height", 0.698)
for yy in (.70, .75, .80, .85, .90):
    m = np.abs(bind[L_, 1] - yy) < .025; print(yy, "thigh %.2f hips %.2f" % (Wb[L_][m, b["LeftUpperLeg"]].mean(), Wb[L_][m, b["Hips"]].mean()))
base = norm4(Wb)
print("check: rebuilt vs Unity at lhip60 trousers max mm %.2f" % (np.linalg.norm(posed("lhip60", base)[host] - np.fromfile(D / "lhip60_driven_V.f32", "<f4").reshape(-1, 3)[host], axis=1).max() * 1000))
for dz in (0, -.03, -.06, -.09):
    Wn = Wb.copy()
    for leg, ids in (("Left", L_), ("Right", R_)):
        th, hp = b[leg + "UpperLeg"], b["Hips"]
        total = Wb[ids, th] + Wb[ids, hp]; y = bind[ids, 1]; zone = (y > .62) & (y < 1.0)
        prof_y = np.arange(.60, 1.02, .02); prof = np.array([np.mean((Wb[ids, th] / np.maximum(total, 1e-9))[np.abs(y - q) < .02]) if (np.abs(y - q) < .02).any() else 1 for q in prof_y])
        frac_old = Wb[ids, th] / np.maximum(total, 1e-9); shift = np.interp(y - dz * 1, prof_y, prof) - np.interp(y, prof_y, prof)
        frac = np.clip(frac_old + shift, 0, 1)
        Wn[ids[zone], th] = (total * frac)[zone]; Wn[ids[zone], hp] = (total * (1 - frac))[zone]
    k = norm4(Wn); line = []
    for p in ("rest", "w0", "w3", "lhip45", "lhip60", "lhip90", "lsit", "sit", "crouch"):
        V = posed(p, k); s = sc(V); line.append(f"{p}: side {worst(s,'side')[0]} 3q {worst(s,'q3')[0]} in {inside(p,V)*100:.2f}")
    print(f"blend moved {dz*100:+.0f} cm: " + " | ".join(line))
