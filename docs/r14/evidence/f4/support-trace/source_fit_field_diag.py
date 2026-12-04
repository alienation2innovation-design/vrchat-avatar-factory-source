"""HOST DIAGNOSTIC (cycle 3; no writer, no candidate).  Attempt 1's source-fit clearance repair lifts 34,259 vertices (worst 16.8 mm) with 8 mm spread bands and stretches 28,040 edges per round.  Where are those vertices, and does the same
repair applied as a smooth displacement FIELD (the cloth-coordinate field the envelope uses) pass the guard and still clear the body?

python -B docs/r14/evidence/f4/support-trace/source_fit_field_diag.py <attempt_dir>      writes source-fit-field-diag.json beside this file."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
from tools.phase import s6t_run as T, deformation_integrity as DI, garment_support as GS, s6t_envelope as EV
from tools.phase import clearance as CL, s2_garment_derive as D_

d = Path(sys.argv[1])
z = np.load(d / "trousers.source.npz")
W, inv, G = T.weld_map(z["V"].astype(float), z["F"])
used, inv2 = np.unique(G.ravel(), return_inverse=True)
hV, hF = W[used], inv2.reshape(-1, 3)
BODY = np.load("C:/s/z1/lod-z2.npz")
BV, BF = BODY["V"].astype(float), BODY["F"]
txy = GS.tail_root_xy(BV, T.body_parts())
smp = D_.surface_samples(BV, BF, per_face=4)
bt = cKDTree(smp)
rep = {"kind": "HOST_DIAGNOSTIC_NO_CANDIDATE"}
gt = np.flatnonzero(bt.query(hV)[0] < 0.012)
sc = CL.signed_clearance(hV[gt], BV, BF) * 1000.0
need = np.maximum(0.0, 3.0 - sc)
v = gt[need > 0.05]
rep["where"] = {"vertices_within_12mm": int(len(gt)), "need_lifting": int(len(v)), "inside_the_body(sc<0)": int((sc < 0).sum()), "need_mm_p50_p95_max": [round(float(np.percentile(need[need > 0.05], q)), 1) for q in (50, 95, 100)],
                "z_hist_0.04": {str(round(float(a), 2)): int(((hV[v, 2] >= a) & (hV[v, 2] < a + 0.04)).sum()) for a in np.arange(0.2, 1.05, 0.04) if ((hV[v, 2] >= a) & (hV[v, 2] < a + 0.04)).any()},
                "front_back_side(y<-0.04,y>0.04,else)": [int((hV[v, 1] < -0.04).sum()), int((hV[v, 1] > 0.04).sum()), int((np.abs(hV[v, 1]) <= 0.04).sum())],
                "abs_x_mm_hist(0-30,30-100,100+)": [int((np.abs(hV[v, 0]) * 1000 < 30).sum()), int(((np.abs(hV[v, 0]) * 1000 >= 30) & (np.abs(hV[v, 0]) * 1000 < 100)).sum()), int((np.abs(hV[v, 0]) * 1000 >= 100).sum())]}
print(json.dumps(rep["where"]), flush=True)
rep["variants"] = []


def repair(cell, rounds, gain):
    V = hV.copy()
    g = np.flatnonzero(bt.query(V)[0] < 0.012)
    for r_ in range(rounds):
        s_ = CL.signed_clearance(V[g], BV, BF) * 1000.0
        n_ = np.maximum(0.0, 3.0 - s_)
        vi = np.flatnonzero(n_ > 0.05)
        if not len(vi):
            break
        _, i2 = bt.query(V[g][vi])
        away = V[g][vi] - smp[i2]
        away *= np.where(s_[vi] >= 0, 1.0, -1.0)[:, None]
        away /= np.maximum(np.linalg.norm(away, axis=1), 1e-9)[:, None]
        prop = np.zeros_like(V)
        prop[g[vi]] = away * n_[vi][:, None] / 1000.0 * gain
        V = V + EV.continuous_displacement(V, prop, cell)
        g = np.flatnonzero(bt.query(V)[0] < 0.012)
    left = int((np.maximum(0.0, 3.0 - CL.signed_clearance(V[g], BV, BF) * 1000.0) > 0.05).sum())
    try:
        r = DI.require_intact(hV, V, hF, stage="source-fit", collapse_budget_m2=9.9e-5)
        out = {"pass": True, "max_edge_stretch": round(float(r["max_edge_stretch"]), 2), "sub_res": r["sub_resolution_collapsed_faces"]}
    except DI.DeformationError as e:
        out = {"pass": False, "problems": e.report["problems"], "max_edge_stretch": round(float(e.report["max_edge_stretch"]), 1)}
    out.update({"cell_m": cell, "rounds": r_ + 1, "gain": gain, "violating_after": left, "max_move_mm": round(float(np.linalg.norm(V - hV, axis=1).max() * 1000), 1)})
    print(json.dumps(out), flush=True)
    rep["variants"].append(out)


for cell, rounds, gain in ((0.02, 40, 2.0), (0.02, 30, 3.0), (0.015, 40, 2.5)):
    repair(cell, rounds, gain)
Path(__file__).with_name("source-fit-field-diag.json").write_text(json.dumps(rep, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")


# collateral of the chosen configuration: how far does the field move cloth that did NOT need lifting, and does the fitted waistband stay within 8 mm of the body?
def collateral(cell, rounds, gain):
    V = hV.copy()
    g = np.flatnonzero(bt.query(V)[0] < 0.012)
    need0 = np.zeros(len(V)); need0[g] = np.maximum(0.0, 3.0 - CL.signed_clearance(V[g], BV, BF) * 1000.0)
    for r_ in range(rounds):
        s_ = CL.signed_clearance(V[g], BV, BF) * 1000.0
        n_ = np.maximum(0.0, 3.0 - s_)
        vi = np.flatnonzero(n_ > 0.05)
        if not len(vi):
            break
        _, i2 = bt.query(V[g][vi])
        away = V[g][vi] - smp[i2]
        away *= np.where(s_[vi] >= 0, 1.0, -1.0)[:, None]
        away /= np.maximum(np.linalg.norm(away, axis=1), 1e-9)[:, None]
        prop = np.zeros_like(V)
        prop[g[vi]] = away * n_[vi][:, None] / 1000.0 * gain
        V = V + EV.continuous_displacement(V, prop, cell)
        g = np.flatnonzero(bt.query(V)[0] < 0.012)
    mv = np.linalg.norm(V - hV, axis=1) * 1000
    fine = need0 <= 0.05
    zc = hV[:, 2]
    far = np.hypot(hV[:, 0] - txy[0], hV[:, 1] - txy[1]) > 0.15
    zone = (zc > 0.95) & far
    cl0 = CL.signed_clearance(hV[zone & (bt.query(hV)[0] < 0.05)], BV, BF) * 1000
    cl1 = CL.signed_clearance(V[zone & (bt.query(hV)[0] < 0.05)], BV, BF) * 1000
    out = {"cell_m": cell, "rounds": rounds, "gain": gain, "moved_mm_of_vertices_that_did_not_need_lifting_p50_p95_max": [round(float(np.percentile(mv[fine], q)), 1) for q in (50, 95, 100)],
           "moved_gt_5mm_without_need": int((mv[fine] > 5).sum()), "waistband_zone_clearance_mm_p5_p50_p95_before": [round(float(np.percentile(cl0, q)), 1) for q in (5, 50, 95)], "after": [round(float(np.percentile(cl1, q)), 1) for q in (5, 50, 95)]}
    print(json.dumps(out), flush=True)
    rep["collateral"] = out


collateral(0.02, 30, 3.0)
Path(__file__).with_name("source-fit-field-diag.json").write_text(json.dumps(rep, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")
