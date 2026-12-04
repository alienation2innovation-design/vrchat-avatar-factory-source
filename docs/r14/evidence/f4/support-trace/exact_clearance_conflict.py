"""T4 / T5 / T9 against the clearance requirement with EXACT geometry: exact point-to-triangle distance (surface_distance.MeshDistance) and the generalised winding number for the sign.
The pipeline reads clearance as (nearest body SAMPLE distance) with the sign of a z-column ray parity; both are approximations that fail near the surface (a sample can be 7 mm from a point that is 0.5 mm from a large flat face; parity flips within a millimetre of a steep wall).
For every shell vertex this gives the movement the requirement really demands, which no repair algorithm can undercut, and compares it with the movement the replay actually applied.
python -B exact_clearance_conflict.py ARTIFACTS.pkl OUT.json"""
import io
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
from tools.phase import displacement as DP, s2_garment_derive as D, s6_shell as SH, surface_distance as SD     # noqa: E402

FLOOR, GATE, BAND_HI = 2.4, 2.0, 3.5
T4_CAP, T5_P95, T5_MAX, T9_CAP = 8.0, 1.5, 4.0, 8.0
arts = pickle.loads(Path(sys.argv[1]).read_bytes())
b = np.load("C:/s/z1/lod-z2.npz", allow_pickle=True)
BV, BF = b["V"].astype(float), b["F"].astype(np.int64)
MD = SD.MeshDistance(BV, BF)


def load(name):
    a = np.load(io.BytesIO(arts[name]))
    return a["V"].astype(float), a["F"].astype(np.int64)


def signed_exact(P, near_mm=25.0):
    d = MD.distance(P) * 1000.0
    s = np.abs(d).copy()
    near = np.flatnonzero(d < near_mm)
    if len(near):
        inside = D.winding_inside(P[near], BV, BF) > 0.5
        s[near[inside]] *= -1.0
    return s


loV, loF = load("trousers.prefit.npz")
V2, F2 = load("trousers.npz")
fV, fF = load("trousers.fitted_source.npz")
assert len(V2) == len(loV)
sd_lo = signed_exact(loV)
need = np.maximum(0, FLOOR - sd_lo)
need_gate = np.maximum(0, GATE - sd_lo)
net = np.linalg.norm(V2 - loV, axis=1) * 1000.0
res = {"T4": {"as_gated_mm": 9.276, "exact_required_push_max_mm": float(need.max()), "cap_mm": T4_CAP, "exact_pass": bool(need.max() <= T4_CAP), "vertices_needing_push_exact": int((need > 0).sum()),
              "vertices_genuinely_inside_body": int((sd_lo < 0).sum()), "deepest_genuine_intrusion_mm": float(-sd_lo.min()) if (sd_lo < 0).any() else 0.0,
              "worst": [{"xyz_m": [round(float(x), 4) for x in loV[i]], "signed_exact_mm": round(float(sd_lo[i]), 2), "need_mm": round(float(need[i]), 2)} for i in np.argsort(-need)[:12]]}}

# T9: what the vertices that exceed the cap were asked to do, with exact numbers
loops = SH.boundary_loops(loF)
z = DP.zones_for(V2, loops, 0.95)
hi = np.flatnonzero(net > T9_CAP)
excess = net - need
res["T9"] = {"cap_mm": T9_CAP, "over_cap": int(len(hi)), "net_max_mm": float(net.max()),
             "over_cap_vertices": [{"zone": [k for k in z if z[k][i]][0], "xyz_m": [round(float(x), 4) for x in loV[i]], "net_mm": round(float(net[i]), 2), "prefit_signed_exact_mm": round(float(sd_lo[i]), 2), "movement_floor_requires_mm": round(float(need[i]), 2),
                                   "movement_to_leave_band_hi_mm": round(float(max(0, sd_lo[i] - BAND_HI)), 2)} for i in hi[np.argsort(-net[hi])]],
             "net_minus_required_mm": {"p50": float(np.percentile(excess, 50)), "p99": float(np.percentile(excess, 99)), "max": float(excess.max())},
             "vertices_moving_more_than_required_by_over_2mm": int((excess > 2.0).sum()), "vertices_moving_more_than_8mm_while_floor_required_under_3mm": int(((net > 8) & (need < 3)).sum())}
# the movement the floor requires at every shell vertex is at most this: the lower bound of any algorithm's net displacement over the shell
res["T9"]["lower_bound_of_net_displacement_mm"] = float(need.max())

# T5 direction: final samples -> fitted source
rng = np.random.default_rng(1)
tri = V2[F2]
bary = rng.dirichlet([1, 1, 1], size=(len(F2), 2))
FS = np.vstack([V2, tri.mean(1), np.einsum("nkj,njd->nkd", bary, tri).reshape(-1, 3)])
fSv = np.vstack([fV, fV[fF].mean(1)])
treeF = cKDTree(fSv)
d5, i5 = treeF.query(FS)
d5 *= 1000.0
over = np.flatnonzero(d5 > T5_P95)
bad = np.flatnonzero(d5 > T5_MAX)
sd_fit = np.full(len(FS), np.nan)
sd_fit[over] = signed_exact(fSv[i5[over]])
need5 = np.maximum(0, FLOOR - sd_fit)
res["T5"] = {"final_to_fitted_max_mm": float(d5.max()), "p95_mm": float(np.percentile(d5, 95)), "samples": int(len(FS)), "over_p95_limit": int(len(over)), "over_max_limit": int(len(bad)),
             "over_max_samples_movement_floor_requires_mm": {"max": float(np.nanmax(need5[bad])) if len(bad) else None, "p50": float(np.nanmedian(need5[bad])) if len(bad) else None},
             "over_max_samples_fitted_source_signed_clearance_mm": {"min": float(np.nanmin(sd_fit[bad])) if len(bad) else None, "p50": float(np.nanmedian(sd_fit[bad])) if len(bad) else None},
             "over_max_samples_where_requirement_explains_the_move(need >= d - 0.5)": int((need5[bad] >= d5[bad] - 0.5).sum()) if len(bad) else 0,
             "over_p95_samples_where_requirement_explains_the_move": int((need5[over] >= d5[over] - 0.5).sum()),
             "over_max_where": {"z": [round(float(FS[bad][:, 2].min()), 3), round(float(FS[bad][:, 2].max()), 3)]} if len(bad) else None,
             "lower_bound_final_to_fitted_mm": float(np.nanmax(need5)) if len(over) else 0.0,
             "worst": [{"xyz_m": [round(float(x), 4) for x in FS[i]], "d_mm": round(float(d5[i]), 2), "fitted_signed_exact_mm": round(float(sd_fit[i]), 2), "movement_floor_requires_mm": round(float(need5[i]), 2)} for i in bad[np.argsort(-d5[bad])][:15]]}
# the fitted source itself: how far is it from compliance, exactly
sf_idx = np.flatnonzero((fV[:, 2] > 0.55) & (fV[:, 2] < 1.12))
dd = MD.distance(fV[sf_idx]) * 1000.0
CI = D.ColumnInside(BV, BF)
par = CI.inside(fV[sf_idx])
cand = sf_idx[(dd < FLOOR + 0.05) | par]                  # the exact sign is decided for every vertex under the floor or that the parity test calls inside (the others are outside the floor by more than a millimetre of parity error)
sdf = np.full(len(fV), 99.0)
sdf[sf_idx] = dd
sdf[cand] = signed_exact(fV[cand])
needf = np.maximum(0, FLOOR - sdf)
sel = sdf < 99
res["fitted_source_exact"] = {"vertices_in_band": int(len(sf_idx)), "winding_evaluated_on": int(len(cand)), "genuinely_inside": int((sdf < 0).sum()), "deepest_mm": float(-sdf.min()), "under_floor_2p4": int((sdf < FLOOR).sum()), "under_gate_2p0": int((sdf < GATE).sum()),
                              "movement_floor_requires_mm": {"max": float(needf.max()), "p99": float(np.percentile(needf[sf_idx], 99.9)), "vertices_over_t5_max": int((needf > T5_MAX).sum()), "vertices_over_t5_p95": int((needf > T5_P95).sum())}}
Path(sys.argv[2]).write_text(json.dumps(res, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")
print(json.dumps({"T4": {k: v for k, v in res["T4"].items() if k != "worst"}, "T9": {k: v for k, v in res["T9"].items() if k != "over_cap_vertices"}, "T5": {k: v for k, v in res["T5"].items() if k != "worst"}, "fitted_source_exact": res["fitted_source_exact"]}, indent=1, default=float))
print(json.dumps(res["T9"]["over_cap_vertices"]))
