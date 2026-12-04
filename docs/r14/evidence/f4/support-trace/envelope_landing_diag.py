"""HOST DIAGNOSTIC (cycle 3 preflight; no writer, no Blender, no candidate bytes).  Question: with the cap bounded by floor_m (no vertex through the body), the envelope collapses 154 retained faces.  Are they the intended
flattening of a standing lip onto the surface the cap law aims at (landing between the floor and the cap height E(z), small groups, perpendicular side walls) or damage?  What does the corrected guard make of them with the law's own
landing band, and does it still refuse the adversarial cases?

python -B docs/r14/evidence/f4/support-trace/envelope_landing_diag.py"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
src = open(Path(__file__).with_name("window_diagnostic.py"), encoding="utf-8").read().split("out = {")[0]
src = src.replace("REPO = Path(__file__).resolve().parents[5]", "REPO = Path(%r)" % str(REPO)).replace('OUT = Path(__file__).with_name("window-diagnostic.json")', "OUT = None")
exec(compile(src, "diag", "exec"))
from tools.phase import s6_hybrid as HY, s6t_envelope as EV
import tools.phase.deformation_integrity as DIM

SCR = Path("C:/Users/developer/AppData/Local/Temp/claude/C--Projects-vrchat-avatar-factory-worktrees-relay-producer-integration/8ef75458-53f6-469a-be5f-6413c8b2ff82/scratchpad")
OUT = Path(__file__).with_name("envelope-landing-diag.json")
h = r["hybrid"]; env = h["envelope"]
layer = (env["layer_cap"]["T0_m"], env["layer_cap"]["z0"], env["layer_cap"]["z1"])
bo = HY.BodyOffset(bv, bf)
RIM = 1.012
P1 = np.load(SCR / "ramp086_profile.npz")["P1"]
Pn, _ = HY.enforce_standoff(P1, bv, bf, h["off_m"], h["z_full"], h["z_zero"], bo=bo, snap=h.get("snap"), eps=h.get("eps", 0.0))
dxy = np.hypot(P1[:, 0] - txy[0], P1[:, 1] - txy[1])
s_ = np.clip((dxy - 0.06) / 0.06, 0, 1)
P2 = P1 + ((s_ * s_ * (3 - 2 * s_))[:, None]) * (Pn - P1)
real = DIM.require_intact
DIM.require_intact = lambda b_, a_, f_, *, stage, **kw: {"pass": True}
try:
    P3 = EV.cap_outer_standoff(P2, bo, env["knots"], layer_cap=layer, faces=gk, floor_m=0.0038)[0]
finally:
    DIM.require_intact = real
rep = {"kind": "HOST_DIAGNOSTIC_NO_CANDIDATE"}
a, b = P2[gk], P3[gk]
oa = np.linalg.norm(np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]), axis=1); na = np.linalg.norm(np.cross(b[:, 1] - b[:, 0], b[:, 2] - b[:, 0]), axis=1)
ok = oa > 1e-12
cen = a.mean(1)
col = np.flatnonzero(ok & (np.divide(na, oa, out=np.ones_like(oa), where=ok) < 0.05) & (cen[:, 2] <= RIM))
n0 = np.cross(a[col][:, 1] - a[col][:, 0], a[col][:, 2] - a[col][:, 0]); n0 /= np.maximum(np.linalg.norm(n0, axis=1, keepdims=True), 1e-18)
_, ib = bo.tree.query(cen[col])
cosb = np.abs((n0 * bo.N[ib]).sum(1))
Eh = EV.cap_height(cen[col, 2], env["knots"]) * 1000
sd_after = np.stack([bo.standoff(b[col][:, k]) * 1000 for k in range(3)], 1)
vs = gk[col]
g = coo_matrix((np.ones(3 * len(col)), (np.repeat(np.arange(len(col)), 3), vs.ravel())), shape=(len(col), len(P2))).tocsr()
adj = (g @ g.T).tocoo()
_, lab = connected_components(coo_matrix((np.ones(len(adj.data)), (adj.row, adj.col)), shape=(len(col), len(col))), directed=False)
ext = [float(np.linalg.norm(a[col[lab == k]].reshape(-1, 3).max(0) - a[col[lab == k]].reshape(-1, 3).min(0))) * 1000 for k in range(lab.max() + 1)]
el = np.linalg.norm(a[col] - np.roll(a[col], -1, axis=1), axis=2).max(1) * 1000
rep["collapsed"] = {"faces": int(len(col)), "groups": int(lab.max() + 1), "group_extent_mm_top": [round(x, 1) for x in sorted(ext, reverse=True)[:10]], "z_range": [round(float(cen[col, 2].min()), 3), round(float(cen[col, 2].max()), 3)],
                    "orientation_cos_p50_p90": [round(float(np.median(cosb)), 3), round(float(np.percentile(cosb, 90)), 3)], "longest_edge_mm_p50_max": [round(float(np.median(el)), 2), round(float(el.max()), 2)],
                    "cap_height_E_mm_p0_p50_p100": [round(float(np.percentile(Eh, q)), 1) for q in (0, 50, 100)], "standoff_after_mm_vs_E": {"inside_[floor-0.5, E+1]": int(((sd_after >= 3.3) & (sd_after <= Eh[:, None] + 1.0)).all(1).sum()),
                    "above_E+1": int((sd_after > Eh[:, None] + 1.0).any(1).sum()), "below_floor-0.5": int((sd_after < 3.3).any(1).sum())}}
print(json.dumps(rep["collapsed"]), flush=True)


def landing(P):
    """signed standoff minus the law's band: callable band (floor-0.5 mm, E(z)+1 mm) per point"""
    return bo.standoff(P)


# corrected guard with the law's own landing band (a callable band) -- implemented in the guard in this commit
try:
    rr = DIM.require_intact(P2, P3, gk[cen[:, 2] <= RIM], stage="envelope", flatten_zone=(0.7, 2.0), flatten_surface=bo.standoff,
                            flatten_band_m=lambda pts: (np.full(len(pts), 0.0033), EV.cap_height(pts[:, 2], env["knots"]) + 0.001))
    rep["guard"] = {"pass": True, "exempt": rr["flatten_zone_collapsed_faces"], "groups": rr["flatten_zone_groups"]}
except DIM.DeformationError as exc:
    rep["guard"] = {"pass": False, "problems": exc.report["problems"], "exempt": exc.report.get("flatten_zone_collapsed_faces"), "groups": exc.report.get("flatten_zone_groups")}
print(json.dumps(rep["guard"], default=float), flush=True)
OUT.write_text(json.dumps(rep, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")
print("wrote", OUT)

# the faces the corrected guard still refuses: what are they?
band_lo, band_hi = 0.0033, EV.cap_height(cen[col, 2], env["knots"]) + 0.001
on = ((sd_after / 1000 >= band_lo) & (sd_after / 1000 <= band_hi[:, None])).all(1)
small = (el <= 6.0)
bad = np.flatnonzero(~(on & small))
tang = []
for k in col:
    pass
rep["refused_faces"] = [{"z": round(float(cen[col[i], 2]), 3), "xy_mm": [round(float(cen[col[i], 0]) * 1000), round(float(cen[col[i], 1]) * 1000)], "longest_edge_mm": round(float(el[i]), 1), "on_band": bool(on[i]), "standoff_after_mm": [round(float(x), 1) for x in sd_after[i]],
                        "E_mm": round(float(Eh[i]), 1), "orientation_cos": round(float(cosb[i]), 3), "dist_tail_axis_mm": round(float(np.hypot(cen[col[i], 0] - txy[0], cen[col[i], 1] - txy[1])) * 1000)} for i in bad]
for x in rep["refused_faces"]:
    print(x)
OUT.write_text(json.dumps(rep, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")

# tangential preservation: is the collapse a compression ALONG the body normal (the wall flattened onto its surface) or an in-plane crush?  per face: min over its edges of tangential length after / before
def tangential_ratio(faces_idx):
    A_, B_ = P2[gk[faces_idx]], P3[gk[faces_idx]]
    _, ib_ = bo.tree.query(A_.mean(1))
    N_ = bo.N[ib_][:, None, :]
    ea, eb = np.roll(A_, -1, axis=1) - A_, np.roll(B_, -1, axis=1) - B_
    ta, tb = ea - (ea * N_).sum(2, keepdims=True) * N_, eb - (eb * N_).sum(2, keepdims=True) * N_
    la, lb = np.linalg.norm(ta, axis=2), np.linalg.norm(tb, axis=2)
    return (lb / np.maximum(la, 1e-9)).min(1), la.max(1)


tr, tla = tangential_ratio(col)
rep["tangential_ratio_min_edge"] = {"all_collapsed": [round(float(np.percentile(tr, q)), 2) for q in (0, 10, 50, 100)], "refused_7": [round(float(tr[i]), 2) for i in bad], "refused_7_longest_tangential_edge_mm": [round(float(tla[i]) * 1000, 1) for i in bad]}
print(json.dumps(rep["tangential_ratio_min_edge"]), flush=True)
OUT.write_text(json.dumps(rep, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")
