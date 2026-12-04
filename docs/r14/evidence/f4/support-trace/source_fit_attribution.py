"""Inside the source-fit stage: which sub-step moves the right-side lateral extent at z 0.84-0.94?  The shell entering source-fit (production chain through shaping, in memory) is fitted three ways: complete, rims only
(clearance rounds 0), and complete with the clearance repair gated off for the right-side zone, diagnostic only.  Lateral extremes in mm per height.

python -B source_fit_attribution.py OUT.json"""
import copy
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
from tools.phase import s6t_make as MK, s6t_run as T, silhouette as SIL, clearance as CL     # noqa: E402

FLAGS = ["--intent", "contracts/components/lord-z/intent/trousers.json", "--out", "C:/Users/developer/AppData/Local/Temp/claude/cycle3/attr-nowrite", "--lobe-seeds", "C:/s/t3/seeds.npz", "--hybrid-off", "0.0038", "--h0", "0.012", "--h1", "0.035",
         "--snap", "0.014", "0.034", "--eps", "0.3", "--source-fit", "--registration", "landmark-piecewise", "--crotch-offset", "-0.0045", "--notch-hold", "--env-cap", "0.5:0.075,0.62:0.032,0.74:0.012,0.9:0.005",
         "--layer-cap", "0.007,0.55,0.70", "--budget", "10500", "--profile-over", json.dumps({"z_smooth": 2, "th_dilate": 1, "clear_ramp": [[0.45, 0.02], [0.6, 0.01], [0.72, 0.0038]]})]
kw = MK.build_run_args(MK.make_parser().parse_args(FLAGS))
r = T.preflight(**kw)
Ws, Fh, BV, BF = r["Ws"], r["Fh"], r["BV"], r["BF"]
parts = T.body_parts()
used, inv2 = np.unique(Fh.reshape(-1), return_inverse=True)
hV, hF = Ws[used], inv2.reshape(-1, 3)
law = kw["hybrid"]["source_fit_law"]
Z = np.round(np.arange(0.84, 0.9401, 0.01), 3)


def ext(V):
    e = SIL.slice_extents(V, hF, Z)
    return {"R_mm": [round(float(v) * 1000, 1) for v in -e["xmin"]], "L_mm": [round(float(v) * 1000, 1) for v in e["xmax"]]}


out = {"z": Z.tolist(), "entering_source_fit": ext(hV)}
full, info = T.source_fit(hV, hF, BV, BF, parts, law=law)
out["full"] = ext(full)
law0 = {**law, "clear_gain": 0.0}                                  # the repair loop runs but displaces nothing
rims, _ = T.source_fit(hV, hF, BV, BF, parts, law=law0)
out["rims_only_clear_gain_zero"] = ext(rims)
sc = CL.signed_clearance(hV[(hV[:, 2] > 0.84) & (hV[:, 2] < 0.94)], BV, BF) * 1000.0
sel = (hV[:, 2] > 0.84) & (hV[:, 2] < 0.94)
out["clearance_entering_mm"] = {"min": float(sc.min()), "p1": float(np.percentile(sc, 1)), "n_below_3mm": int((sc < 3.0).sum()), "n_below_3mm_right": int(((sc < 3.0) & (hV[sel][:, 0] < 0)).sum()), "n_below_3mm_left": int(((sc < 3.0) & (hV[sel][:, 0] > 0)).sum())}
d_full = np.linalg.norm(full - hV, axis=1) * 1000
d_rim = np.linalg.norm(rims - hV, axis=1) * 1000
for nm, d in (("full", d_full), ("rims_only", d_rim)):
    zone = sel & (hV[:, 0] < -0.15)
    out["moved_R_zone_" + nm] = {"max_mm": float(d[zone].max()), "p95_mm": float(np.percentile(d[zone], 95)), "mean_mm": float(d[zone].mean())}
    zone = sel & (hV[:, 0] > 0.15)
    out["moved_L_zone_" + nm] = {"max_mm": float(d[zone].max()), "p95_mm": float(np.percentile(d[zone], 95)), "mean_mm": float(d[zone].mean())}
print(json.dumps(out, indent=1))
Path(sys.argv[1]).write_text(json.dumps(out, indent=1) + chr(10), encoding="utf-8", newline=chr(10))
