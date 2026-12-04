"""Prototype, no candidate written: the real pure function on the exact snapshot, flap and sash carried, for several fullness values; the whole garment at rest and at the walk key poses, through the validated reconstruction."""
import json, pickle, re, sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from tools.phase import trouser_taper as TT, component_digest as CD
S = Path(sys.argv[1]); d = pickle.load(open(S / "k_iso.pkl", "rb"))
src = open(S / "k_fix.py", encoding="utf-8").read()
exec(src[src.index('exec(open(S / "k_eval.py"'):src.index('print("calibration')])
snap = CD.load(A / "_component-snapshots/7b4650754d7c02d2fe9b3fcf843e45466c44b06522e2925cfedca02a9a55ff6d"); g = snap["objects"]["Lord_Z_Garments"]
V = g["verts"].astype(float); cloth = TT.material_vertices(g, list(g["slots"]).index("Lord_Z_cloth_green"))
idx = d["idx"]
members = {}
for kn in ("Toggle_side_flap_off", "Toggle_sash_off"):
    moved = np.nonzero(np.linalg.norm(g["keys"][kn] - g["keys"]["Basis"], axis=1) > 1e-6)[0]
    members[kn] = [int(i) for i in moved if int(i) not in set(int(c) for c in cloth)]
    print(kn, "members", len(members[kn]), "height", V[members[kn], 2].min().round(3), V[members[kn], 2].max().round(3), "forward max", (-V[members[kn], 1]).max().round(3))
tris = TT.triangles(g, list(g["slots"]).index("Lord_Z_cloth_green")); sm0 = TT.smoothness(V, tris)
print("smoothness before", sm0)
ri = {}
for f in (A / "lord-z-ship-z4i/regression/walk/garment.json", A / "lord-z-ship-z4i-fxdiag/before/garment.json"):
    for r in json.load(open(f))["poses"]:
        ri.setdefault(r["pose"], r)


def to_unity(D):
    return np.c_[-D[:, 0], D[:, 2], -D[:, 1]][idx]


def posed(p, Dm):
    w = {m[0]: float(m[1]) / 100 for m in re.findall(r"(Corr\w*_\w+)=([\d.]+)", ri[p].get("driven_weights_over_0_5") or "")}
    P = bind + Dm
    for k, v in w.items():
        if k in keys:
            dk = keys[k]
            if k.startswith("Corr_Hip"):
                sign = 1 if k.endswith("_R") else -1
                dk = dk.copy(); own = np.intersect1d(np.where(np.sign(bind[:, 0]) == sign)[0], host); dk[own] = dk[own] - Dm[own]
            P = P + dk * v
    return skin(DUMPS[p], p, P)


res = {}
for full in (0.040, 0.025, 0.015):
    D, tables, moved = TT.straighten_depth(V, cloth, z_low_m=0.44, z_high_m=0.78, pivot_forward_m=0.03, fullness_m=full)
    for kn, m in members.items():
        Dc = TT.carry_depth(V, m, tables, pivot_forward_m=0.03); D[m] = Dc[m]
    sm1 = TT.smoothness(V + D, tris); Du = to_unity(D)
    print(f"\nfullness {full*1000:.0f} mm: moved {len(moved)} max {max(t['max_move_mm'] for t in tables.values())} mm; scale min {min(t['scale_min'] for t in tables.values())}; fold p95 {sm0['p95_deg']} -> {sm1['p95_deg']}, over60 {sm0['over_60']} -> {sm1['over_60']}; carried max {np.abs(D[sum(members.values(), [])]).max()*1000:.1f} mm")
    print("  depth prominence mm", {n: (round(TT.depth_prominence(V[cloth[np.sign(V[cloth,0])==s]], z_low_m=.44, z_high_m=.78)*1000,1), round(TT.depth_prominence((V+D)[cloth[np.sign(V[cloth,0])==s]], z_low_m=.44, z_high_m=.78)*1000,1)) for n,s in (("left",1),("right",-1))})
    line = []
    for p in ("rest", "w0", "w1", "w2", "w3", "w4", "w5", "lhip30", "lhip45", "lhip60", "rhip45", "lhip45k90", "lhip90", "lsit", "sit", "crouch"):
        if p not in ri and p not in rows:
            continue
        if p not in ri:
            ri[p] = rows[p]
        Vp = posed(p, Du); sc = score(Vp)
        line.append(f"{p}: side {max(sc['R side front'][0],sc['L side front'][0]):.0f} 3q {max(sc['R 3q out'][0],sc['L 3q out'][0]):.0f} in {inside(DUMPS[p],p,Vp):.4f} ban {behind(Vp)*100:.1f}")
    print("  " + " | ".join(line))
    res[full] = D
    # flap / sash rest distance to the cloth: do they still lie on it
    vs = V + D
    for kn, m in members.items():
        dd0 = cKDTree(V[cloth]).query(V[m])[0]; dd1 = cKDTree(vs[cloth]).query(vs[m])[0]
        print(f"  {kn}: nearest cloth median {np.median(dd0)*1000:.1f} -> {np.median(dd1)*1000:.1f} mm, p95 {np.percentile(dd0,95)*1000:.1f} -> {np.percentile(dd1,95)*1000:.1f}")
    # body clearance, unposed
    B = np.fromfile(DUMPS['rest']/'rest_driven_body.f32','<f4').reshape(-1,3); N = np.fromfile(DUMPS['rest']/'rest_driven_body_N.f32','<f4').reshape(-1,3)
    mv = np.abs(Du[host]).sum(1) > 1e-6; dist, j = cKDTree(B).query((bind + Du)[host][mv]); sd = (((bind+Du)[host][mv]-B[j])*N[j]).sum(1)
    print(f"  rest: moved cloth nearest body vertex {dist.min()*1000:.1f} mm, behind normal {(sd<0).sum()}")
pickle.dump({k: v for k, v in res.items()}, open(S / "d_proto.pkl", "wb"))
