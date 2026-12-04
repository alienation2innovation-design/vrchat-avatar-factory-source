"""Do T4 / T5 / T9 conflict with the clearance requirement, or does the repair stall?  Measured at the SAME locations on the replay's own artifacts (replay_and_keep.py pickle).

For every vertex of the retopologised shell (trousers.prefit.npz) that stands inside the clearance floor (T4's `need0 = 2.4 mm - signed clearance`), the script reads, at that location:
  sc_prefit    signed clearance of the retopologised vertex
  sc_fitted    signed clearance of the fitted-source surface nearest to it (vertices + face centres)
  d_shell_src  distance retopologised vertex -> fitted-source surface (the T5 pre-fit quantity)
  sc_raw       signed clearance of the registered raw source nearest to it (before shaping / fit)
  need_*       the movement that would lift THAT surface to 2.0 mm (the clearance gate) and to 2.4 mm (the repair floor)
  net, path    the final geometry's net / path displacement from the retopologised shell (T9) and its distance to the fitted source (T5)
Compatibility is decided by lower bounds that no algorithm can beat: lifting a surface point to clearance c needs a movement of at least (c - signed clearance) (the body surface is the feasible-set boundary),
so a requirement set is INCOMPATIBLE at a location only when that bound exceeds a limit that applies to the same surface.

python -B clearance_conflict.py ARTIFACTS.pkl OUT.json
"""
import io
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
from tools.phase import clearance as CL, displacement as DP, s2_garment_derive as D, s6_shell as SH     # noqa: E402
D.install_robust_sign()                                   # T4's own measure (fit_smooth) reads clearance with the robust sign; the dense-sample sign misreads folds

GATE_MM, FLOOR_MM = 2.0, 2.4
T4_CAP, T5_P95, T5_MAX, T9_CAP = 8.0, 1.5, 4.0, 8.0

arts = pickle.loads(Path(sys.argv[1]).read_bytes())


def load(name):
    a = np.load(io.BytesIO(arts[name]))
    return a["V"].astype(float), a["F"].astype(np.int64)


b = np.load("C:/s/z1/lod-z2.npz", allow_pickle=True)
BV, BF = b["V"].astype(float), b["F"].astype(np.int64)
loV, loF = load("trousers.prefit.npz")
fV, fF = load("trousers.fitted_source.npz")
V2, F2 = load("trousers.npz")
rV, rF = load("trousers.source.npz")


def surface_points(V, F, per_face=1):
    tri = V[F]
    return np.vstack([V, tri.mean(1)])


def clear(P):
    return CL.signed_clearance(P, BV, BF) * 1000.0


print("clearance of the retopologised shell ...", flush=True)
sc_lo = clear(loV)
need0 = np.maximum(0.0, FLOOR_MM - sc_lo)
res = {"t4_reproduced_mm": float(need0.max()), "vertices_needing_push": int((need0 > 0).sum()), "vertices_over_t4_cap": int((need0 > T4_CAP).sum())}

fS = surface_points(fV, fF)
print("clearance of the fitted source (%d points) ..." % len(fS), flush=True)
sc_f = clear(fS)
res["fitted_source"] = {"points": int(len(fS)), "min_clearance_mm": float(sc_f.min()), "points_inside_body": int((sc_f < 0).sum()), "points_under_gate_2mm": int((sc_f < GATE_MM).sum()), "points_under_floor_2p4mm": int((sc_f < FLOOR_MM).sum()),
                        "movement_to_gate_max_mm": float(np.maximum(0, GATE_MM - sc_f).max()), "movement_to_floor_max_mm": float(np.maximum(0, FLOOR_MM - sc_f).max()),
                        "points_needing_more_than_t5_max_to_gate": int((GATE_MM - sc_f > T5_MAX).sum()), "points_needing_more_than_t5_max_to_floor": int((FLOOR_MM - sc_f > T5_MAX).sum()),
                        "points_needing_more_than_t5_p95_to_floor": int((FLOOR_MM - sc_f > T5_P95).sum())}
treeF = cKDTree(fS)

# the raw source in the band where the violators live
m = (rV[:, 2] > 0.70) & (rV[:, 2] < 1.08)
rS = rV[m]
print("clearance of the registered raw source (%d vertices in z 0.70-1.08) ..." % len(rS), flush=True)
sc_r = clear(rS)
treeR = cKDTree(rS)
res["raw_source_z0.70-1.08"] = {"vertices": int(len(rS)), "min_clearance_mm": float(sc_r.min()), "inside_body": int((sc_r < 0).sum()), "under_floor_2p4mm": int((sc_r < FLOOR_MM).sum())}

# T5 / T9 on the final geometry
treeFinal = cKDTree(V2)
d_final_src = cKDTree(fS).query(V2)[0] * 1000.0
net = np.linalg.norm(V2 - loV, axis=1) * 1000.0 if len(V2) == len(loV) else None
res["final_vs_fitted_source_mm"] = {"max": float(d_final_src.max()), "p95": float(np.percentile(d_final_src, 95))}

# the locations
idx = np.flatnonzero(need0 > 0)
dist_src, ip = treeF.query(loV[idx])
dist_raw, ir = treeR.query(loV[idx])
rows = []
for k, i in enumerate(idx):
    rows.append({"v": int(i), "xyz_m": [round(float(x), 4) for x in loV[i]], "need_floor_mm": round(float(need0[i]), 2), "sc_prefit_mm": round(float(sc_lo[i]), 2), "sc_fitted_mm": round(float(sc_f[ip[k]]), 2),
                 "d_shell_to_fitted_mm": round(float(dist_src[k] * 1000), 2), "sc_raw_mm": round(float(sc_r[ir[k]]), 2), "d_shell_to_raw_mm": round(float(dist_raw[k] * 1000), 1),
                 "need_gate_from_fitted_mm": round(float(max(0, GATE_MM - sc_f[ip[k]])), 2), "need_floor_from_fitted_mm": round(float(max(0, FLOOR_MM - sc_f[ip[k]])), 2),
                 "final_net_mm": round(float(net[i]), 2) if net is not None else None})
R = {k: np.array([r[k] for r in rows], float) for k in ("need_floor_mm", "sc_prefit_mm", "sc_fitted_mm", "d_shell_to_fitted_mm", "sc_raw_mm", "need_gate_from_fitted_mm", "need_floor_from_fitted_mm")}
ex = R["sc_prefit_mm"] - R["sc_fitted_mm"]                 # how much deeper the retopologised vertex sits than the surface it was fitted to
res["locations"] = {
    "count": len(rows),
    "of_which_fitted_source_itself_under_floor": int((R["sc_fitted_mm"] < FLOOR_MM).sum()),
    "of_which_fitted_source_itself_under_gate": int((R["sc_fitted_mm"] < GATE_MM).sum()),
    "of_which_fitted_source_needs_more_than_t5_max_to_reach_gate": int((R["need_gate_from_fitted_mm"] > T5_MAX).sum()),
    "of_which_fitted_source_needs_more_than_t5_max_to_reach_floor": int((R["need_floor_from_fitted_mm"] > T5_MAX).sum()),
    "of_which_fitted_source_needs_more_than_t4_cap_to_reach_floor": int((R["need_floor_from_fitted_mm"] > T4_CAP).sum()),
    "need_from_fitted_floor_mm": {"max": float(R["need_floor_from_fitted_mm"].max()), "p95": float(np.percentile(R["need_floor_from_fitted_mm"], 95)), "p50": float(np.percentile(R["need_floor_from_fitted_mm"], 50))},
    "need_from_shell_floor_mm": {"max": float(R["need_floor_mm"].max()), "p95": float(np.percentile(R["need_floor_mm"], 95)), "p50": float(np.percentile(R["need_floor_mm"], 50))},
    "shell_deeper_than_its_fitted_surface_mm": {"max": float(ex.min() * -1), "p95_deeper": float(-np.percentile(ex, 5)), "p50": float(-np.percentile(ex, 50))},
    "shell_to_fitted_distance_mm": {"max": float(R["d_shell_to_fitted_mm"].max()), "p95": float(np.percentile(R["d_shell_to_fitted_mm"], 95))},
}
# the worst 25 by T4 need, with everything beside them
rows_sorted = sorted(rows, key=lambda r: -r["need_floor_mm"])
res["worst_by_t4_need"] = rows_sorted[:25]

# T9: the vertices whose net displacement exceeds the cap, and what their clearance said
if net is not None:
    loops = SH.boundary_loops(loF)
    z = DP.zones_for(V2, loops, 0.95)
    hi = np.flatnonzero(net > T9_CAP)
    dist_src9, ip9 = treeF.query(loV[hi]) if len(hi) else (np.array([]), np.array([], int))
    res["T9_over_cap"] = {"count": int(len(hi)), "by_zone": {k: int((z[k][hi]).sum()) for k in z},
                          "worst": [{"v": int(i), "zone": [k for k in z if z[k][i]][0], "xyz_m": [round(float(x), 4) for x in loV[i]], "net_mm": round(float(net[i]), 2), "sc_prefit_mm": round(float(sc_lo[i]), 2), "sc_fitted_mm": round(float(sc_f[ip9[j]]), 2),
                                     "minimum_move_prefit_to_floor_mm": round(float(max(0, FLOOR_MM - sc_lo[i])), 2), "minimum_move_prefit_to_band_hi_mm": round(float(max(0, sc_lo[i] - 3.5)), 2)} for j, i in enumerate(hi[np.argsort(-net[hi])][:25])]}
    res["T9_over_cap"]["worst"] = [dict(w) for w in res["T9_over_cap"]["worst"]]
    # for every vertex: net displacement against the movement the clearance floor alone requires
    need_move = np.maximum(0, FLOOR_MM - sc_lo)
    over = net - need_move
    res["T9_excess_over_required_move_mm"] = {"p50": float(np.percentile(over, 50)), "p99": float(np.percentile(over, 99)), "max": float(over.max()),
                                                "vertices_where_net_exceeds_requirement_by_more_than_2mm": int((over > 2.0).sum())}

# ---- T5 direction (final -> fitted source), the pairing the gate uses -------------------------------------------------------------------------------------------------------------------------
rng = np.random.default_rng(1)
tri = V2[F2]
bary = rng.dirichlet([1, 1, 1], size=(len(F2), 2))
FS = np.vstack([V2, tri.mean(1), np.einsum("nkj,njd->nkd", bary, tri).reshape(-1, 3)])
d5, i5 = treeF.query(FS)
d5 *= 1000.0
sc_fin = clear(FS)
sc_fit_at = sc_f[i5]
need_gate = np.maximum(0, GATE_MM - sc_fit_at)
need_floor = np.maximum(0, FLOOR_MM - sc_fit_at)
over = np.flatnonzero(d5 > T5_P95)
bad = np.flatnonzero(d5 > T5_MAX)
res["T5_final_to_fitted"] = {"samples": int(len(FS)), "max_mm": float(d5.max()), "p95_mm": float(np.percentile(d5, 95)), "samples_over_p95_limit": int(len(over)), "samples_over_max_limit": int(len(bad)),
                              "over_max__fitted_source_clearance_mm": {"min": float(sc_fit_at[bad].min()) if len(bad) else None, "p50": float(np.median(sc_fit_at[bad])) if len(bad) else None},
                              "over_max__movement_the_gate_requires_mm": {"max": float(need_gate[bad].max()) if len(bad) else None, "p50": float(np.median(need_gate[bad])) if len(bad) else None},
                              "over_max__movement_the_floor_requires_mm": {"max": float(need_floor[bad].max()) if len(bad) else None},
                              "over_max__explained_by_clearance_(need_floor >= distance - 0.5mm)": int((need_floor[bad] >= d5[bad] - 0.5).sum()) if len(bad) else 0,
                              "over_max__moved_beyond_requirement_(distance > need_floor + 1mm)": int((d5[bad] > need_floor[bad] + 1.0).sum()) if len(bad) else 0,
                              "over_p95_limit__explained_by_clearance": int((need_floor[over] >= d5[over] - 0.5).sum()), "over_p95_limit__beyond_requirement": int((d5[over] > need_floor[over] + 1.0).sum()),
                              "final_min_clearance_mm": float(sc_fin.min()), "final_samples_under_gate": int((sc_fin < GATE_MM).sum())}
def where(sel):
    P = FS[sel]
    if not len(P):
        return None
    return {"z_range_m": [round(float(P[:, 2].min()), 3), round(float(P[:, 2].max()), 3)], "x_range_m": [round(float(P[:, 0].min()), 3), round(float(P[:, 0].max()), 3)], "y_range_m": [round(float(P[:, 1].min()), 3), round(float(P[:, 1].max()), 3)]}
res["T5_final_to_fitted"]["over_max_where"] = where(bad)
worst = bad[np.argsort(-d5[bad])][:30]
res["T5_final_to_fitted"]["worst"] = [{"xyz_m": [round(float(x), 4) for x in FS[i]], "d_to_fitted_mm": round(float(d5[i]), 2), "sc_fitted_mm": round(float(sc_fit_at[i]), 2), "sc_final_mm": round(float(sc_fin[i]), 2),
                                        "move_gate_requires_mm": round(float(need_gate[i]), 2), "move_floor_requires_mm": round(float(need_floor[i]), 2)} for i in worst]

Path(sys.argv[2]).write_text(json.dumps(res, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")
print(json.dumps({k: v for k, v in res.items() if k not in ("worst_by_t4_need", "T9_over_cap", "fitted_source", "raw_source_z0.70-1.08")}, indent=1, default=float))
if "T9_over_cap" in res:
    print(json.dumps({k: v for k, v in res["T9_over_cap"].items() if k != "worst"}))
