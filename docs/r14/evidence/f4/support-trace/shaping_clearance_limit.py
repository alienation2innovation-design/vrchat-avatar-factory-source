"""Offline: does a body-aware limit inside the silhouette shaping keep the shell out of the body (the shaping puts 23,800 vertices of z 0.84-0.94 inside the body; the source-fit clearance repair then lifts them and bumps the right-side outline)?
Variants on the captured pre-shaping shell: baseline (production, depth_smooth on); LIMIT (per pass, each moved vertex is pulled back along its own shift to the largest fraction that keeps clearance >= floor, the fraction smoothed over the mesh);
Diagnostic only.   python -B shaping_clearance_limit.py CAPTURE.pkl OUT.json [FLOOR_MM]"""
import json, pickle, sys, time
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
from tools.phase import intent_plan as IP, opening_defects as OD, s6t_run as T, s6t_shape as SHP, trousers_instruments as TI, visual_defects as VD, silhouette as SIL, clearance as CL     # noqa: E402

cap = pickle.loads(Path(sys.argv[1]).read_bytes())
FLOOR = float(sys.argv[3]) if len(sys.argv) > 3 else 3.0
Ws0, G, keep, W, BV, BF, y0, lm, ease = cap["Ws"], cap["G"], cap["keep"], cap["W"], cap["BV"], cap["BF"], cap["y0"], cap["lm"], dict(cap["ease"])
ease["depth_smooth"] = {**IP.DEPTH_SMOOTH, "z_lo": ease["z0"]}
ease["depth_slope"] = dict(IP.DEPTH_SLOPE)
cfg = cap["shape_cfg_full"]
parts = T.body_parts()
ROOT = (7.671434307537441e-05, 0.18132266093577656)
kb = np.zeros(len(BV), bool)
for n in TI.KEEP_PARTS:
    kb |= parts[n]
Fk = G[keep]
used = np.unique(Fk.reshape(-1))
zs_ = np.round(np.arange(0.24, float(cfg["z_out"][1]) + 0.0101, float(ease.get("grid_step_m", 0.002))), 4)
Z = np.round(np.arange(0.84, 0.9401, 0.01), 3)
e_ = Fk
A = coo_matrix((np.ones(3 * len(e_)), (np.concatenate([e_[:, 0], e_[:, 1], e_[:, 2]]), np.concatenate([e_[:, 1], e_[:, 2], e_[:, 0]]))), shape=(len(Ws0), len(Ws0))).tocsr()
A = ((A + A.T) > 0).astype(float)
deg = np.asarray(A.sum(1)).ravel()


def clearance(P, idx):
    return CL.signed_clearance(P[idx], BV, BF) * 1000.0


def limit(P_old, P_new, floor_mm, smooth_iters):
    """Per vertex: s in [0,1], the largest fraction of its shift that keeps clearance >= min(floor, the clearance it had); s is then smoothed over the mesh (min with the smoothed value keeps it a limit)."""
    mv = np.flatnonzero((np.linalg.norm(P_new - P_old, axis=1) > 1e-6) & np.isin(np.arange(len(P_old)), used) & (P_old[:, 2] > 0.60) & (P_old[:, 2] < 1.07))
    c_new = clearance(P_new, mv)
    c_old = clearance(P_old, mv)
    need = c_new < np.minimum(floor_mm, c_old)
    s = np.ones(len(P_old))
    if need.any():
        sel = mv[need]
        lo, hi = np.zeros(len(sel)), np.ones(len(sel))
        for _ in range(8):
            mid = 0.5 * (lo + hi)
            ok = clearance(P_old + (P_new - P_old) * mid[:, None] * 0 + 0, sel) if False else None
            Pt = P_old[sel] + (P_new[sel] - P_old[sel]) * mid[:, None]
            c = CL.signed_clearance(Pt, BV, BF) * 1000.0
            good = c >= np.minimum(floor_mm, c_old[need])
            lo = np.where(good, mid, lo)
            hi = np.where(good, hi, mid)
        s[sel] = lo
        for _ in range(smooth_iters):                        # spread the limit over the surface, never above the vertex's own limit
            sm = (A @ s + s) / (deg + 1.0)
            s = np.minimum(s, sm)
    return P_old + (P_new - P_old) * s[:, None], int(need.sum())


def measure(P):
    rough = OD.roughness(P, Fk, ROOT, 1.07)
    t15 = VD.transition_defects(P, Fk, 1.0, exclude_xy=np.asarray(ROOT), body=(BV, BF, kb))
    idx = used[(P[used, 2] > 0.84) & (P[used, 2] < 0.94)]
    sc = clearance(P, idx)
    e = SIL.slice_extents(P, Fk, Z)
    R = -e["xmin"] * 1000
    L = e["xmax"] * 1000
    return {"inside_body": int((sc < 0).sum()), "below_3mm": int((sc < 3.0).sum()), "min_clear_mm": round(float(sc.min()), 2), "R_peak_slope": round(float(np.abs(np.diff(R)).max() / 10), 3), "L_peak_slope": round(float(np.abs(np.diff(L)).max() / 10), 3),
            "R_mm": [round(float(v), 1) for v in R], "T16_share_over_1mm": round(rough["share_over_1mm"], 4), "T15_max_slope": round(t15.get("max_abs_slope", float("nan")), 3), "T15_pinches": t15.get("pinches") if isinstance(t15.get("pinches"), int) else None,
            "T15_worst": [t15.get("worst_direction"), t15.get("worst_z")]}


def run(mode, floor_mm=FLOOR, iters=6):
    P = Ws0.copy()
    for k in range(3):
        Tt = SHP.build_targets(zs_, P, BV, parts, W, lm["z_crotch"], lm["z_cuff"], ease=ease, BF=BF, shell_F=Fk)
        Pn = SHP.shape_to_profile(P, Tt, y0, z_in=tuple(cfg.get("z_in", (0.235, 0.25))), z_in_depth=tuple(cfg.get("z_in_depth", (0.45, 0.55))), z_out=tuple(cfg["z_out"]), ease=ease)[0]
        if mode == "limit":
            Pn, n = limit(P, Pn, floor_mm, iters)
            print("  pass", k + 1, "limited", n, flush=True)
        P = Pn
    return P


res = {"pre_shaping": measure(Ws0)}
import os
ITERS = [int(x) for x in os.environ.get("ITERS", "6").split(",")]
for name, mode, it in [("baseline", "base", 0)] + [("limit_floor_%.1f_smooth_%d" % (FLOOR, i), "limit", i) for i in ITERS]:
    t0 = time.time()
    res[name] = measure(run(mode, iters=it))
    print(name, json.dumps(res[name]), "%.0fs" % (time.time() - t0), flush=True)
Path(sys.argv[2]).write_text(json.dumps(res, indent=1) + chr(10), encoding="utf-8", newline=chr(10))
