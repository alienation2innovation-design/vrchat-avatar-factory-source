"""Where do the trousers bend, against where the leg bends?  Skin weights by height on the cloth and on the body beneath it, and the knee's actual height."""
import json, pickle, sys
from pathlib import Path
import numpy as np
from tools.phase import component_digest as CD
A = Path(r"C:/Projects/vrchat-avatar-factory/builds/_avatar")
snap = CD.load(A / "_component-snapshots/7b4650754d7c02d2fe9b3fcf843e45466c44b06522e2925cfedca02a9a55ff6d")
rig = snap["rig"]["Armature"]["bones"]
for b in ("Hips", "LeftUpperLeg", "LeftLowerLeg", "LeftFoot", "RightUpperLeg", "RightLowerLeg", "RightFoot"):
    m = np.array(rig[b]["matrix_local"]).reshape(4, 4); print(b, "head (blender x,y,z)", np.round(m[:3, 3], 4), "len", round(rig[b]["length"], 3))
g = snap["objects"]["Lord_Z_Garments"]; bd = snap["objects"]["Lord_Z_Base_Body"]
print("body groups has legs", [x for x in bd["groups"] if "Leg" in x])
d = pickle.load(open(Path(sys.argv[1]) / "k_iso.pkl", "rb")); host, idx = d["host"], d["idx"]
hb = np.unique(idx[host])     # blend vertex ids of the trousers
V = g["verts"]; side = {"Left": hb[V[hb, 0] > 0], "Right": hb[V[hb, 0] < 0]}
print("blend x sign: Left>0 check", {k: round(float(np.mean(V[v, 0])), 3) for k, v in side.items()})
for leg, ids in side.items():
    gu, gl, gf, gh = (g["groups"].index(n) for n in (leg + "UpperLeg", leg + "LowerLeg", leg + "Foot", "Hips"))
    bu, bl, bf, bh = (bd["groups"].index(n) for n in (leg + "UpperLeg", leg + "LowerLeg", leg + "Foot", "Hips"))
    sgn = 1 if leg == "Left" else -1
    B = bd["verts"]; bids = np.where((B[:, 0] * sgn > 0.02) & (B[:, 2] < 1.0))[0]
    print(f"\n{leg}: height z | cloth mean weight Hips / thigh / shin / foot (n) | body beneath: thigh / shin")
    for z in np.arange(0.20, 0.92, 0.05):
        m = np.abs(V[ids, 2] - z) < 0.025; W = g["weights"][ids][m]
        mb = np.abs(B[bids, 2] - z) < 0.025; Wb = bd["weights"][bids][mb]
        fr = lambda c, W_=W: np.mean(W_[:, c]) if len(W_) else float("nan")
        print(f"  {z:.2f} | {fr(gh):.2f} {fr(gu):.2f} {fr(gl):.2f} {fr(gf):.2f} ({m.sum()}) | {fr(bu,Wb):.2f} {fr(bl,Wb):.2f} ({mb.sum()})")
    sl = g["weights"][ids][:, gl]; z = V[ids, 2]
    print("  cloth shin weight crosses 0.5 at z ~", round(float(np.interp(0.5, *[(lambda a: a)(x) for x in zip(*sorted((np.mean(sl[np.abs(z - zz) < .025]), zz) for zz in np.arange(.25, .6, .025)))])), 3))
    bl_ = bd["weights"][bids][:, bl]; zb = B[bids, 2]
    print("  body shin weight crosses 0.5 at z ~", round(float(np.interp(0.5, *[x for x in zip(*sorted((np.mean(bl_[np.abs(zb - zz) < .025]), zz) for zz in np.arange(.25, .7, .025)))])), 3))
