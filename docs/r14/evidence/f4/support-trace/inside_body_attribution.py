"""Where do the shell vertices that stand inside (or within 3 mm of) the body at z 0.84-0.94 come from?  Pre-shaping shell, shaping output without and with the depth smoothing, by side and by azimuth sector.  Diagnostic only.
python -B inside_body_attribution.py CAPTURE.pkl OUT.json"""
import json, pickle, sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
from tools.phase import intent_plan as IP, s6t_run as T, s6t_shape as SHP, clearance as CL     # noqa: E402

cap = pickle.loads(Path(sys.argv[1]).read_bytes())
Ws, G, keep, W, BV, BF, y0, lm, ease = cap["Ws"], cap["G"], cap["keep"], cap["W"], cap["BV"], cap["BF"], cap["y0"], cap["lm"], dict(cap["ease"])
cfg = cap["shape_cfg_full"]
parts = T.body_parts()
Fk = G[keep]
zs_ = np.round(np.arange(0.24, float(cfg["z_out"][1]) + 0.0101, float(ease.get("grid_step_m", 0.002))), 4)
sel = np.zeros(len(Ws), bool)
used = np.unique(Fk.reshape(-1))
sel[used] = True
sel &= (Ws[:, 2] > 0.84) & (Ws[:, 2] < 0.94)


def shape(ease_):
    P = Ws.copy()
    for _ in range(3):
        Tt = SHP.build_targets(zs_, P, BV, parts, W, lm["z_crotch"], lm["z_cuff"], ease=ease_, BF=BF, shell_F=Fk)
        P = SHP.shape_to_profile(P, Tt, y0, z_in=tuple(cfg.get("z_in", (0.235, 0.25))), z_in_depth=tuple(cfg.get("z_in_depth", (0.45, 0.55))), z_out=tuple(cfg["z_out"]), ease=ease_)[0]
    return P


def census(P):
    idx = np.flatnonzero(sel)
    sc = CL.signed_clearance(P[idx], BV, BF) * 1000.0
    bad = sc < 3.0
    cx, cy = P[idx][:, 0], P[idx][:, 1] - 0.0
    ang = np.degrees(np.arctan2(cy - 0.0, cx))
    sector = lambda m: {"front(-y)": int((m & (cy < -0.08)).sum()), "back(+y)": int((m & (cy > 0.08)).sum()), "right(-x)": int((m & (np.abs(cy) <= 0.08) & (cx < 0)).sum()), "left(+x)": int((m & (np.abs(cy) <= 0.08) & (cx > 0)).sum())}
    return {"n": int(len(idx)), "below_3mm": int(bad.sum()), "inside_body": int((sc < 0).sum()), "min_mm": round(float(sc.min()), 2), "p1_mm": round(float(np.percentile(sc, 1)), 2), "below_3mm_by_sector": sector(bad), "inside_by_sector": sector(sc < 0)}


off = dict(ease)
on = {**ease, "depth_smooth": {**IP.DEPTH_SMOOTH, "z_lo": ease["z0"]}}
res = {"pre_shaping": census(Ws), "shaping_without_depth_smooth": census(shape(off)), "shaping_with_depth_smooth": census(shape(on))}
print(json.dumps(res, indent=1))
Path(sys.argv[2]).write_text(json.dumps(res, indent=1) + chr(10), encoding="utf-8", newline=chr(10))
