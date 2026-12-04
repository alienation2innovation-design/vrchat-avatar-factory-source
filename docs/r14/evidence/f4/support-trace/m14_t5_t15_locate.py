"""Where the m14 T5 maximum sits and where the T15 B-direction slope at z 0.77 appears (diagnostic, local, no replay).
(1) T5: the gate's own samples (final vs fitted source, per_face=2, exact) - the worst ones, their xyz, the nearest rim loop vertex, the fitted source's clearance there, and the count over 4 mm by region.
(2) T15: the B outline (back half-extent) and its 10 mm slope at z 0.74-0.80 for the fitted source, the retopologised shell and every post-fit stage output, m9 and m14, so the stage that steepens z 0.77 is named.
python -B m14_t5_t15_locate.py M14.pkl M9.pkl OUT.json"""
import io
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
from tools.phase import s6t_run as T, s2_garment_derive as D, surface_distance as SD, s6_refit as RF, visual_defects as VD    # noqa: E402

REP = REPO / "docs/r14/evidence/f4/support-trace"
b = np.load("C:/s/z1/lod-z2.npz", allow_pickle=True)
BV, BF = b["V"].astype(float), b["F"].astype(np.int64)
D.install_robust_sign()
parts = T.body_parts()
tail = BV[parts["tail"]]
txy = tail[tail[:, 2] > tail[:, 2].max() - 0.03].mean(0)[:2]


def load(arts, name):
    a = np.load(io.BytesIO(arts[name]))
    return a["V"].astype(float), a["F"].astype(np.int64)


def stages(arts, rep):
    P = rep["parameters"]
    loV, loF = load(arts, "trousers.prefit.npz")
    snaps = {"retopologised": loV}
    orig = T.ClothLedger.step

    def step(self, name, vertices):
        snaps[name] = np.array(vertices, float)
        return orig(self, name, vertices)
    T.ClothLedger.step = step
    try:
        T.post_fit(loV, loF, BV, BF, parts, P["hybrid"], P["lobes"], notch_hold=bool(P["shape_cfg"].get("notch_hold")), midline=bool(P["shape_cfg"].get("midline")))
    finally:
        T.ClothLedger.step = orig
    return snaps, loF


def b_profile(V, F, rz):
    keep = np.hypot(V[F][:, :, 0].mean(1) - txy[0], V[F][:, :, 1].mean(1) - txy[1]) > VD.EXCLUDE_R_M
    zs, W = VD.outline_profile(V, F[keep], float(rz) - 0.005, VD.Z_LO)
    return zs, np.asarray(W["B"], float)


def slope_at(zs, w, z, span=0.010):
    hi = np.interp(z + span / 2, zs, w)
    lo = np.interp(z - span / 2, zs, w)
    return float((hi - lo) / span)


out = {}
arts14 = pickle.loads(Path(sys.argv[1]).read_bytes())
rep14 = json.loads((REP / "full-replay-m14.json").read_text())
Vf, Ff = load(arts14, "trousers.npz")
fV, fF = load(arts14, "trousers.fitted_source.npz")
meas, pts, dist = RF.fidelity(Vf, Ff, SD.MeshDistance(fV, fF, per_face=2, exact=True))
dist = np.asarray(dist, float)
pts = np.asarray(pts, float)
order = np.argsort(-dist)[:10]
loopV = None
from tools.phase import s6_shell as SH
loops = SH.boundary_loops(Ff)
rimv = np.unique(np.concatenate([np.asarray(l) for l in loops]))
rt = cKDTree(Vf[rimv])
fcl = D.robust_signed_clearance(fV, BV, BF) * 1000.0
ft = cKDTree(fV)
out["T5"] = {"gate_max_mm": float(dist.max()), "samples_over_4mm": int((dist > 4).sum()), "samples_over_3mm": int((dist > 3).sum()),
             "worst_samples": [{"xyz_m": [round(float(x), 4) for x in pts[i]], "dist_mm": round(float(dist[i]), 2), "distance_to_nearest_boundary_vertex_mm": round(float(rt.query(pts[i])[0] * 1000), 2),
                                "fitted_source_clearance_at_nearest_mm": round(float(fcl[ft.query(pts[i])[1]]), 2)} for i in order]}
over = np.flatnonzero(dist > 4)
out["T5"]["over_4mm_within_6mm_of_a_boundary_vertex"] = int((rt.query(pts[over])[0] < 0.006).sum()) if len(over) else 0
out["T5"]["over_4mm_total"] = int(len(over))
# T15 per stage
for tag, pkl, repf in (("m9", sys.argv[2], "full-replay-m9.json"), ("m14", sys.argv[1], "full-replay-m14.json")):
    arts = pickle.loads(Path(pkl).read_bytes())
    rep = json.loads((REP / repf).read_text())
    rz = rep["measurements"]["T6_waistband_placement"]["rim_z_min_m"]
    loF = load(arts, "trousers.prefit.npz")[1]
    snaps = stages(arts, rep)[0] if tag == "m14" else {"retopologised": load(arts, "trousers.prefit.npz")[0], "final": load(arts, "trousers.npz")[0]}      # m9 ran under its own older rim law: only its saved shells are compared
    rows = {}
    fvx, ffx = load(arts, "trousers.fitted_source.npz")
    zs, w = b_profile(fvx, ffx, rz)
    rows["fitted_source"] = {"slope_at_0.77": round(slope_at(zs, w, 0.77), 3), "max_abs_slope_0.74_0.80": round(max(abs(slope_at(zs, w, z)) for z in np.arange(0.74, 0.801, 0.005)), 3)}
    for n, V in snaps.items():
        zs, w = b_profile(V, loF, rz)
        rows[n] = {"slope_at_0.77": round(slope_at(zs, w, 0.77), 3), "max_abs_slope_0.74_0.80": round(max(abs(slope_at(zs, w, z)) for z in np.arange(0.74, 0.801, 0.005)), 3),
                   "half_extent_B_mm_at_0.76_0.77_0.78": [round(float(np.interp(z, zs, w)) * 1000, 2) for z in (0.76, 0.77, 0.78)]}
    out["T15_" + tag] = rows
Path(sys.argv[3]).write_text(json.dumps(out, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")
print(json.dumps(out, indent=1, default=float))
