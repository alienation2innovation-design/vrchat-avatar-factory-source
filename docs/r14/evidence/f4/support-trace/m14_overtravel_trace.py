"""m14 over-travel trace (diagnostic, no replay, no allowance cost): re-runs ONLY the post-fit stages on m14's own saved retopologised shell with every stage output captured, and attributes
(A) T9 'rest' net displacement and (B) T5 final-vs-fitted-source distance to the stage that moved each worst vertex; (C) rechecks the fitted-source intrusion on m14's own fitted source with the exact estimator;
(D) measures the B-direction outline slope (T15) at each stage of m9 and m14 to locate where it regresses.
python -B m14_overtravel_trace.py M14.pkl M9.pkl OUT.json"""
import io
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
from tools.phase import s6t_run as T, s2_garment_derive as D, surface_distance as SD, displacement as DP, s6_shell as SH, visual_defects as VD    # noqa: E402

REP = REPO / "docs/r14/evidence/f4/support-trace"
rep14 = json.loads((REP / "full-replay-m14.json").read_text())
rep9 = json.loads((REP / "full-replay-m9.json").read_text())
P14 = rep14["parameters"]
b = np.load("C:/s/z1/lod-z2.npz", allow_pickle=True)
BV, BF = b["V"].astype(float), b["F"].astype(np.int64)
D.install_robust_sign()
parts = T.body_parts()


def load(arts, name):
    a = np.load(io.BytesIO(arts[name]))
    return a["V"].astype(float), a["F"].astype(np.int64)


def sc(P):
    return D.robust_signed_clearance(P, BV, BF) * 1000.0


def trace(arts):
    loV, loF = load(arts, "trousers.prefit.npz")
    snaps = {}
    orig = T.ClothLedger.step

    def step(self, name, vertices):
        snaps[name] = np.array(vertices, float)
        return orig(self, name, vertices)
    T.ClothLedger.step = step
    try:
        V2 = T.post_fit(loV, loF, BV, BF, parts, P14["hybrid"], P14["lobes"], notch_hold=bool(P14["shape_cfg"].get("notch_hold")), midline=bool(P14["shape_cfg"].get("midline")))[0]
    finally:
        T.ClothLedger.step = orig
    return loV, loF, V2, snaps


a14 = pickle.loads(Path(sys.argv[1]).read_bytes())
a9 = pickle.loads(Path(sys.argv[2]).read_bytes())
loV, loF, V2, snaps = trace(a14)
Vf, Ff = load(a14, "trousers.npz")
fV, fF = load(a14, "trousers.fitted_source.npz")
res = {"local_rerun_matches_final_bytes_max_diff_mm": float(np.abs(V2 - Vf).max() * 1000.0)}
names = list(snaps)
loops = SH.boundary_loops(loF)
z = DP.zones_for(Vf, loops, 0.95)
zone_of = np.array(["rest"] * len(Vf), dtype=object)
for k in ("rim", "fitted"):
    if k in z:
        zone_of[np.asarray(z[k], bool)] = k
net = np.linalg.norm(Vf - loV, axis=1) * 1000
sd_lo = sc(loV)
need = np.maximum(0, 2.4 - sd_lo)
prev = loV
per = {}
for n in names:
    per[n] = np.linalg.norm(snaps[n] - prev, axis=1) * 1000
    prev = snaps[n]
rest = np.flatnonzero((zone_of == "rest") & (net > 4.0))
rest = rest[np.argsort(-net[rest])][:15]
res["T9_rest_top"] = [{"v": int(i), "xyz_m": [round(float(x), 4) for x in loV[i]], "net_mm": round(float(net[i]), 2), "prefit_signed_mm": round(float(sd_lo[i]), 2), "clearance_need_mm": round(float(need[i]), 2),
                       "stages_mm": {n: round(float(per[n][i]), 2) for n in names if per[n][i] > 0.05}} for i in rest]
big = np.flatnonzero(net > 6.0)
res["vertices_net_over_6mm"] = {"count": int(len(big)), "zones": {k: int((zone_of[big] == k).sum()) for k in ("rim", "fitted", "rest")},
                                "dominant_stage_counts": {n: int(sum(1 for i in big if max(names, key=lambda m: per[m][i]) == n)) for n in names}}
res["stage_max_mm"] = {n: round(float(per[n].max()), 2) for n in names}
res["stage_moved_vertices_over_1mm"] = {n: int((per[n] > 1.0).sum()) for n in names}
mdf = SD.MeshDistance(fV, fF)
dv = mdf.distance(Vf) * 1000
res["T5_vertex_distance_to_fitted_source"] = {"max_mm": float(dv.max()), "over_4mm": int((dv > 4).sum()), "over_3mm": int((dv > 3).sum())}
sdf = sc(fV)
tree = cKDTree(fV)
rows = []
for i in np.argsort(-dv)[:12]:
    j = tree.query(Vf[i])[1]
    rows.append({"v": int(i), "zone": str(zone_of[i]), "xyz_m": [round(float(x), 4) for x in Vf[i]], "dist_to_fitted_mm": round(float(dv[i]), 2), "net_from_prefit_mm": round(float(net[i]), 2),
                 "prefit_signed_mm": round(float(sd_lo[i]), 2), "fitted_source_signed_at_nearest_mm": round(float(sdf[j]), 2), "final_signed_mm": round(float(sc(Vf[i:i + 1])[0]), 2),
                 "stages_mm": {n: round(float(per[n][i]), 2) for n in names if per[n][i] > 0.05}})
res["T5_worst_vertices"] = rows
res["fitted_source_m14"] = {"vertices": int(len(fV)), "min_signed_mm": float(sdf.min()), "under_2.4mm": int((sdf < 2.4).sum()), "under_2.0mm": int((sdf < 2.0).sum()), "inside_body": int((sdf < 0).sum()),
                            "requires_min_move_to_2.4_mm": float(max(0.0, 2.4 - sdf.min())), "requires_to_2.0_mm": float(max(0.0, 2.0 - sdf.min())),
                            "worst": [{"xyz_m": [round(float(x), 4) for x in fV[i]], "signed_mm": round(float(sdf[i]), 2)} for i in np.argsort(sdf)[:8]]}
wi = int(np.argmin(sdf))
near = np.flatnonzero(np.linalg.norm(Vf - fV[wi], axis=1) < 0.012)
res["fitted_source_m14"]["final_vertices_within_12mm_of_worst"] = {"count": int(len(near)), "dist_to_fitted_mm_max": float(dv[near].max()) if len(near) else None, "dist_to_fitted_mm_p50": float(np.median(dv[near])) if len(near) else None,
                                                                    "final_signed_mm_min": float(sc(Vf[near]).min()) if len(near) else None,
                                                                    "T5_over_4mm_among_them": int((dv[near] > 4).sum()), "T5_over_4mm_elsewhere": int((dv > 4).sum() - (dv[near] > 4).sum())}


def t15(arts, rep):
    out = {}
    rz = rep["measurements"]["T6_waistband_placement"]["rim_z_min_m"]
    tail = BV[parts["tail"]]
    txy = tail[tail[:, 2] > tail[:, 2].max() - 0.03].mean(0)[:2]
    for nm in ("trousers.source.npz", "trousers.fitted_source.npz", "trousers.prefit.npz", "trousers.npz"):
        V, F = load(arts, nm)
        try:
            r = VD.transition_defects(V, F, rz, exclude_xy=txy)
            pdb = r.get("per_direction", {}).get("B", {})
            out[nm] = {"max_abs_slope": r.get("max_abs_slope"), "worst_direction": r.get("worst_direction"), "worst_z": r.get("worst_z"), "B": pdb.get("max_abs_slope"), "B_z": pdb.get("worst_z")}
        except Exception as ex:
            out[nm] = {"error": str(ex)[:120]}
    return out


res["T15_by_stage"] = {"m9": t15(a9, rep9), "m14": t15(a14, rep14)}
Path(sys.argv[3]).write_text(json.dumps(res, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")
print(json.dumps({k: res[k] for k in ("local_rerun_matches_final_bytes_max_diff_mm", "stage_max_mm", "vertices_net_over_6mm", "T5_vertex_distance_to_fitted_source", "fitted_source_m14", "T15_by_stage")}, indent=1, default=float))
