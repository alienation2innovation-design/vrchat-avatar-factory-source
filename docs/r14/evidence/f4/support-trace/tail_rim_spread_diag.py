"""HOST DIAGNOSTIC (cycle 3; no writer, no candidate).  source-fit's tail-port rim step moves the rim up to 28 mm and spreads that over a 12 mm band (strain ~2.3): 301 face edges stretch above 4x.  How wide must the band be for the move to pass the guard,
and what does it do to the rim itself?

python -B docs/r14/evidence/f4/support-trace/tail_rim_spread_diag.py <attempt_dir>"""
import json, sys
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
from tools.phase import s6t_run as T, deformation_integrity as DI
d = Path(sys.argv[1])
z = np.load(d / "trousers.source.npz")
W, inv, G = T.weld_map(z["V"].astype(float), z["F"])
used, inv2 = np.unique(G.ravel(), return_inverse=True)
hV, hF = W[used], inv2.reshape(-1, 3)
BODY = np.load("C:/s/z1/lod-z2.npz")
BV, BF = BODY["V"].astype(float), BODY["F"]
parts = T.body_parts()
X, rim = T.tail_rim(hV, hF, BV, BF, parts, within_m=0.12)
loop_t = np.asarray(rim["loop_index_vertices"], np.int64)
d_all = X - hV
print("rim loop", len(loop_t), "moved mm p50/p95/max", [round(float(np.percentile(np.linalg.norm(d_all[loop_t], axis=1) * 1000, q)), 1) for q in (50, 95, 100)], "clearance before", [round(x, 1) for x in rim["clearance_before_mm"]], "after", [round(x, 1) for x in rim["clearance_after_mm"]], flush=True)
out = []
for R in (0.012, 0.03, 0.05, 0.08):
    sp = T.spread_delta(hV, loop_t, d_all[loop_t], R)
    take = np.linalg.norm(sp, axis=1) > np.linalg.norm(d_all, axis=1)
    V = hV + np.where(take[:, None], sp, d_all)
    try:
        r = DI.require_intact(hV, V, hF, stage="tail-rim", collapse_budget_m2=9.9e-5)
        o = {"R": R, "pass": True, "max_stretch": round(float(r["max_edge_stretch"]), 2)}
    except DI.DeformationError as e:
        o = {"R": R, "pass": False, "problems": e.report["problems"], "max_stretch": round(float(e.report["max_edge_stretch"]), 1)}
    o["moved_gt_1mm"] = int((np.linalg.norm(V - hV, axis=1) > 1e-3).sum())
    print(json.dumps(o), flush=True)
    out.append(o)
Path(__file__).with_name("tail-rim-spread-diag.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")


# the stretch is ALONG the rim (neighbouring rim vertices move 28 mm and 10 mm): smooth the rim's own displacement along the loop
from tools.phase import surface_distance as SD
from tools.phase import s6t_envelope as EV
md = SD.MeshDistance(BV, BF)


def loop_smooth(dl, w):
    k = w // 2
    pad = np.concatenate([dl[-k:], dl, dl[:k]])
    ker = np.ones(w) / w
    return np.stack([np.convolve(pad[:, c], ker, mode="valid") for c in range(3)], 1)


out2 = []
for w in (11, 31, 61, 121):
    for mode in ("spread", "field"):
        dl = loop_smooth(d_all[loop_t], w)
        if mode == "spread":
            sp = T.spread_delta(hV, loop_t, dl, 0.012)
            V = hV + sp
        else:
            prop = np.zeros_like(hV); prop[loop_t] = dl
            V = hV + EV.continuous_displacement(hV, prop, 0.02)
        try:
            r = DI.require_intact(hV, V, hF, stage="tail-rim", collapse_budget_m2=9.9e-5)
            o = {"window": w, "mode": mode, "pass": True, "max_stretch": round(float(r["max_edge_stretch"]), 2)}
        except DI.DeformationError as e:
            o = {"window": w, "mode": mode, "pass": False, "problems": e.report["problems"], "max_stretch": round(float(e.report["max_edge_stretch"]), 1)}
        cl = md.distance(V[loop_t]) * 1000
        o["rim_clearance_mm_min_mean_max"] = [round(float(cl.min()), 1), round(float(cl.mean()), 1), round(float(cl.max()), 1)]
        print(json.dumps(o), flush=True)
        out2.append(o)
Path(__file__).with_name("tail-rim-spread-diag.json").write_text(json.dumps({"band_width": out, "loop_smoothing": out2}, indent=1) + "\n", encoding="utf-8", newline="\n")


# harmonic spread of the (loop-smoothed) rim displacement
out3 = []
for w in (3, 5, 9, 15):
    for R in (0.05,):
        dl = loop_smooth(d_all[loop_t], w) if w > 1 else d_all[loop_t]
        V = hV + T.harmonic_spread(hV, hF, loop_t, dl, R)
        try:
            r = DI.require_intact(hV, V, hF, stage="tail-rim", collapse_budget_m2=9.9e-5)
            o = {"window": w, "R": R, "pass": True, "max_stretch": round(float(r["max_edge_stretch"]), 2)}
        except DI.DeformationError as e:
            o = {"window": w, "R": R, "pass": False, "problems": e.report["problems"], "max_stretch": round(float(e.report["max_edge_stretch"]), 1)}
        cl = md.distance(V[loop_t]) * 1000
        o["rim_clearance_mm_min_mean_max"] = [round(float(cl.min()), 1), round(float(cl.mean()), 1), round(float(cl.max()), 1)]
        o["moved_gt_1mm"] = int((np.linalg.norm(V - hV, axis=1) > 1e-3).sum())
        print("harmonic", json.dumps(o), flush=True)
        out3.append(o)
Path(__file__).with_name("tail-rim-spread-diag.json").write_text(json.dumps({"band_width": out, "loop_smoothing": out2, "harmonic": out3}, indent=1) + "\n", encoding="utf-8", newline="\n")
