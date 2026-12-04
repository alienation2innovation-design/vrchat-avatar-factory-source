"""Per-stage lateral silhouette at z 0.84-0.94 (R = -x extreme, L = +x extreme, mm): pre-shaping shell, shaping output (production ease incl. depth_smooth), source-fit output, retopology output (prefit), post-fit final.
Diagnostic only.  python -B step_bisect.py CAPTURE.pkl ARTIFACTS.pkl OUT.json"""
import io
import json
import pickle
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
from tools.phase import intent_plan as IP, s6t_run as T, s6t_shape as SHP, trousers_instruments as TI      # noqa: E402

cap = pickle.loads(Path(sys.argv[1]).read_bytes())
art = pickle.loads(Path(sys.argv[2]).read_bytes())
Ws, G, keep, W, BV, BF, y0, lm, ease = cap["Ws"], cap["G"], cap["keep"], cap["W"], cap["BV"], cap["BF"], cap["y0"], cap["lm"], dict(cap["ease"])
ease["depth_smooth"] = {**IP.DEPTH_SMOOTH, "z_lo": ease["z0"]}
cfg = cap["shape_cfg_full"]
parts = T.body_parts()
Fk = G[keep]
zs_ = np.round(np.arange(0.24, float(cfg["z_out"][1]) + 0.0101, float(ease.get("grid_step_m", 0.002))), 4)
Z = np.round(np.arange(0.84, 0.9401, 0.01), 3)


def ext(V, F):
    from tools.phase import silhouette as SIL
    e = SIL.slice_extents(V, F, Z)
    return {"R_mm": [round(float(v) * 1000, 1) for v in -e["xmin"]], "L_mm": [round(float(v) * 1000, 1) for v in e["xmax"]], "B_mm": [round(float(v) * 1000, 1) for v in e["ymax"]], "F_mm": [round(float(v) * 1000, 1) for v in -e["ymin"]]}


def slope_peak(row):
    d = np.abs(np.diff(row)) / 10.0
    return round(float(d.max()), 3), float(Z[int(d.argmax())])


P = Ws.copy()
out = {"z": Z.tolist(), "pre_shaping": ext(P, Fk)}
for i in range(3):
    Tt = SHP.build_targets(zs_, P, BV, parts, W, lm["z_crotch"], lm["z_cuff"], ease=ease, BF=BF, shell_F=Fk)
    P = SHP.shape_to_profile(P, Tt, y0, z_in=tuple(cfg.get("z_in", (0.235, 0.25))), z_in_depth=tuple(cfg.get("z_in_depth", (0.45, 0.55))), z_out=tuple(cfg["z_out"]), ease=ease)[0]
    if i == 2:
        out["shaping_output"] = ext(P, Fk)
for name, key in (("source_fit_output", "trousers.fitted_source.npz"), ("retopology_output_prefit", "trousers.prefit.npz"), ("post_fit_final", "trousers.npz")):
    z = np.load(io.BytesIO(art[key]))
    out[name] = ext(z["V"].astype(float), z["F"])
for k, v in out.items():
    if isinstance(v, dict) and "R_mm" in v:
        v["R_peak_slope_mm_per_mm"] = slope_peak(v["R_mm"])
        v["L_peak_slope_mm_per_mm"] = slope_peak(v["L_mm"])
        print(k, "R", v["R_mm"], v["R_peak_slope_mm_per_mm"], "L", v["L_mm"], v["L_peak_slope_mm_per_mm"], flush=True)
Path(sys.argv[3]).write_text(json.dumps(out, indent=1) + chr(10), encoding="utf-8", newline=chr(10))
