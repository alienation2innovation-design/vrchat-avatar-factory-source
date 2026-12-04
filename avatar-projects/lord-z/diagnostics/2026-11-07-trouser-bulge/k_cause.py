"""Cause per region: (1) rest shape; (2) skinning, as non-rigid change in the leg's own bone frames; (3) each corrective, including at larger bends."""
import json, pickle, re, sys
from pathlib import Path
import numpy as np
S = Path(sys.argv[1]); d = pickle.load(open(S / "k_iso.pkl", "rb"))
A = Path(r"C:/Projects/vrchat-avatar-factory/builds/_avatar")
keys, bind, host, keep, bones = d["keys"], d["bind"], d["host"], d["keep"], d["bones"]
W = A / "lord-z-ship-z4l/regression/walk/dump"; M_ = A / "lord-z-ship-z4l/midraise/dump"; St = A / "lord-z-ship-z4l/regression/dump"
print("garment weights on legs: bones", [b for b in bones if "Leg" in b or "Foot" in b or "Hip" in b])
R_ = host[bind[host, 0] > 0]; L_ = host[bind[host, 0] < 0]
bi = {b: i for i, b in enumerate(bones)}
print("\n(1) REST: side profile of the trouser front (95th pct z), back (5th) and outer x, by height, mm; centre = mid of front/back")
print(" y   | front R  back R  depth R | front L  back L  depth L | outer R outer L")
Y = np.arange(0.20, 0.86, 0.05)
for y in Y:
    row = []
    for ids in (R_, L_):
        m = np.abs(bind[ids, 1] - y) < 0.02; z = bind[ids, 2][m]; row += [np.percentile(z, 95) * 1000, np.percentile(z, 5) * 1000]
    oR = np.percentile(np.abs(bind[R_, 0][np.abs(bind[R_, 1] - y) < .02]), 95) * 1000; oL = np.percentile(np.abs(bind[L_, 0][np.abs(bind[L_, 1] - y) < .02]), 95) * 1000
    print(f"{y:.2f} | {row[0]:6.0f} {row[1]:6.0f} {row[0]-row[1]:6.0f}  | {row[2]:6.0f} {row[3]:6.0f} {row[2]-row[3]:6.0f}  | {oR:6.0f} {oL:6.0f}")
print("\n(2) SKINNING: per pose, the driven vertex taken back through the UPPER and LOWER leg bone: how far cloth is from where a rigid bone would carry it, by rest height (median outward mm in the bone frame, for the leg with the bigger knee bend)")


def local(dump, pose, V, bone):
    M = np.fromfile(dump / f"{pose}_driven_skin_garment.f32", "<f4").reshape(-1, 4, 4)[bi[bone]]
    h = np.c_[V, np.ones(len(V))]
    return (np.linalg.inv(M) @ h.T).T[:, :3]


def leg_ids(side):
    return R_ if side == "Right" else L_


for pose, side, kb in (("w2", "Right", "45"), ("w5", "Left", "45"), ("w0", "Left", "8, hip 25"), ("w1", "Left", "25, hip 10"), ("w3", "Right", "8, hip 25")):
    ids = leg_ids(side); V = np.fromfile(W / f"{pose}_driven_V.f32", "<f4").reshape(-1, 3).astype(float)
    lo = local(W, pose, V, side + "LowerLeg"); up = local(W, pose, V, side + "UpperLeg")
    print(f"{pose} {side} knee {kb}: y band: |residual to shin frame| median, |residual to thigh frame| median, max of the smaller of the two")
    res = []
    for y in np.arange(0.20, 0.86, 0.05):
        m = np.abs(bind[ids, 1] - y) < 0.02
        a = np.linalg.norm(lo[ids][m] - bind[ids][m], axis=1) * 1000; b = np.linalg.norm(up[ids][m] - bind[ids][m], axis=1) * 1000
        res.append(f"{y:.2f}:{np.median(a):.0f}/{np.median(b):.0f}/{np.minimum(a,b).max():.0f}")
    print("   " + "  ".join(res))
print("\n(3) CORRECTIVES: weight in each pose and the contribution to the trousers (max mm), plus how far it pushes the outer side")
rows = {}
for f in (A / "lord-z-ship-z4l/midraise/garment.json", A / "lord-z-ship-z4l/regression/walk/garment.json", A / "lord-z-ship-z4l/captures/stills/garment.json"):
    for r in json.load(open(f))["poses"]:
        rows.setdefault(r["pose"], r)
for p in ("w0", "w1", "w2", "lhip20", "lhip30", "lhip45", "lhip60", "lhip90", "lsit", "crouch"):
    dr = {m[0]: float(m[1]) / 100 for m in re.findall(r"(Corr_\w+)=([\d.]+)", rows[p].get("driven_weights_over_0_5") or "")}
    parts = []
    for k, w in dr.items():
        mm = np.linalg.norm(keys[k][host], axis=1) * 1000 * w
        lat = np.abs(keys[k][host, 0]) * 1000 * w
        parts.append(f"{k} {w*100:.0f}%: max {mm.max():.0f} lateral {lat.max():.0f}")
    print(p, " | ".join(parts))
print("\nCorr_Hip90 by rest height, full weight: max lateral (outward signed) and forward, mm on the same-side leg")
for side, k, ids in (("L", "Corr_Hip90_L", L_), ("R", "Corr_Hip90_R", R_)):
    out = []
    for y in np.arange(0.25, 0.86, 0.1):
        m = np.abs(bind[ids, 1] - y) < 0.05; dv = keys[k][ids][m]; sgn = np.sign(bind[ids, 0][m])
        o = (dv[:, 0] * sgn) * 1000
        out.append(f"{y:.2f}: out {o.max():.0f} in {o.min():.0f} fwd {dv[:,2].max()*1000:.0f} back {dv[:,2].min()*1000:.0f}")
    print(side, "  ".join(out))
