"""HOST DIAGNOSTIC (cycle 3; no writer, no candidate).  Attempt 1 refused at the source-fit stage (71,419 face edges above 4x, max 184x, 2,511 collapsed faces).  Which sub-step of source_fit does it, and where on the surface?
Reads the attempt's own saved fitted source shell (scratch) and replays source_fit's sub-steps with the production guard after each.

python -B docs/r14/evidence/f4/support-trace/source_fit_diag.py <attempt_dir>      writes source-fit-diag.json beside this file."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
from tools.phase import s6t_run as T, s6_shell as SH, deformation_integrity as DI, garment_support as GS
from tools.phase import clearance as CL, s2_garment_derive as D_

d = Path(sys.argv[1])
z = np.load(d / "trousers.source.npz")
W, inv, G = T.weld_map(z["V"].astype(float), z["F"])
used, inv2 = np.unique(G.ravel(), return_inverse=True)
hV, hF = W[used], inv2.reshape(-1, 3)
BODY = np.load("C:/s/z1/lod-z2.npz")
BV, BF = BODY["V"].astype(float), BODY["F"]
parts = T.body_parts()
txy = GS.tail_root_xy(BV, parts)
rep = {"kind": "HOST_DIAGNOSTIC_NO_CANDIDATE", "faces": int(len(hF)), "steps": []}


def judge(name, A, B):
    try:
        r = DI.require_intact(A, B, hF, stage=name)
        out = {"step": name, "pass": True, "max_edge_stretch": round(float(r["max_edge_stretch"]), 2)}
    except DI.DeformationError as e:
        r = e.report
        out = {"step": name, "pass": False, "problems": r["problems"], "max_edge_stretch": round(float(r["max_edge_stretch"]), 1)}
        old = np.linalg.norm(A[hF] - np.roll(A[hF], -1, axis=1), axis=2); new = np.linalg.norm(B[hF] - np.roll(B[hF], -1, axis=1), axis=2)
        st = np.argwhere(new > 4 * np.maximum(old, 1e-6))
        if len(st):
            mid = A[hF[st[:, 0]]].mean(1)
            out["stretched_face_edges_located"] = {"z_p5_p50_p95": [round(float(np.percentile(mid[:, 2], q)), 3) for q in (5, 50, 95)], "dist_tail_axis_mm_p5_p50_p95": [round(float(np.percentile(np.hypot(mid[:, 0] - txy[0], mid[:, 1] - txy[1]) * 1000, q)), 0) for q in (5, 50, 95)],
                                                   "new_mm_max": round(float(new[st[:, 0], st[:, 1]].max() * 1000), 1)}
    dd = np.linalg.norm(B - A, axis=1)
    out["max_move_mm"] = round(float(dd.max() * 1000), 1)
    out["moved_gt_1mm"] = int((dd > 1e-3).sum())
    print(json.dumps(out), flush=True)
    rep["steps"].append(out)
    return out


V = hV.copy()
loops = [l for l in SH.boundary_loops(hF) if len(l) >= T.MIN_RIM_LOOP]
rep["boundary_loops"] = [{"vertices": int(len(l)), "mean_z": round(float(V[l].mean(0)[2]), 3)} for l in loops]
cuff = [l for l in loops if V[l].mean(0)[2] < 0.30]
X = V.copy()
for l in cuff:
    X = T.hold_rim(X, hF, l, BV, BF, 3.8)
moved = np.unique(np.concatenate(cuff)) if cuff else np.zeros(0, np.int64)
Vn = V + T.spread_delta(V, moved, (X - V)[moved], 0.012)
judge("1 cuff rims", V, Vn); V = Vn
tail_ = BV[parts["tail"]]
root_xy = tail_[tail_[:, 2] > tail_[:, 2].max() - 0.03].mean(0)[:2]
X, wr = T.smooth_waist_rim(V, hF, fixed_xy=root_xy, fixed_r=0.14)
wl = max(loops, key=lambda l: float(V[l][:, 2].mean()))
Vn = V + T.spread_delta(V, wl, (X - V)[wl], 0.012)
judge("2 waist rim", V, Vn); V = Vn
X, rim = T.tail_rim(V, hF, BV, BF, parts, within_m=0.12)
loop_t = np.asarray(rim["loop_index_vertices"], np.int64)
d_all = X - V
d_loop = np.zeros_like(V); d_loop[loop_t] = d_all[loop_t]
sp = T.spread_delta(V, loop_t, d_all[loop_t], 0.012)
take = np.linalg.norm(sp, axis=1) > np.linalg.norm(d_all, axis=1)
Vn = V + np.where(take[:, None], sp, d_all)
judge("3 tail-port rim", V, Vn); V = Vn
smp = D_.surface_samples(BV, BF, per_face=4)
bt = cKDTree(smp)
gt_idx = np.flatnonzero(bt.query(V)[0] < 0.012)
for r_ in range(10):
    sc = CL.signed_clearance(V[gt_idx], BV, BF) * 1000.0
    need = np.maximum(0.0, 3.0 - sc)
    v_ = np.flatnonzero(need > 0.05)
    if not len(v_):
        break
    _, i2 = bt.query(V[gt_idx][v_])
    away = V[gt_idx][v_] - smp[i2]
    away *= np.where(sc[v_] >= 0, 1.0, -1.0)[:, None]
    away /= np.maximum(np.linalg.norm(away, axis=1), 1e-9)[:, None]
    Vn = V + T.spread_delta(V, gt_idx[v_], away * need[v_][:, None] / 1000.0, 0.008)
    if r_ in (0, 1, 2, 9):
        judge("4 clearance round %d (%d vertices need lifting, worst %.1f mm)" % (r_ + 1, len(v_), need.max()), V, Vn)
    V = Vn
    gt_idx = np.flatnonzero(bt.query(V)[0] < 0.012)
judge("TOTAL source_fit", hV, V)
Path(__file__).with_name("source-fit-diag.json").write_text(json.dumps(rep, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")
