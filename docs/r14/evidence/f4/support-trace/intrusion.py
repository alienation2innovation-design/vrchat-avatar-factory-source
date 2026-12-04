"""HOST DIAGNOSTIC: how far does the REGISTERED a2 source garment intrude into the body, by height?  (signed standoff from the nearest body surface sample along its smooth normal, tail zone excluded)
python -B docs/r14/evidence/f4/support-trace/intrusion.py"""
import json, sys
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
src = open(Path(__file__).with_name("window_diagnostic.py"), encoding="utf-8").read().split("out = {")[0]
src = src.replace("REPO = Path(__file__).resolve().parents[5]", "REPO = Path(%r)" % str(REPO)).replace('OUT = Path(__file__).with_name("window-diagnostic.json")', "OUT = None")
exec(compile(src, "diag", "exec"))
from tools.phase import s6_hybrid as HY
bo = HY.BodyOffset(bv, bf)
P = w[used]
far = np.hypot(P[:, 0] - txy[0], P[:, 1] - txy[1]) > 0.09
_, i = bo.tree.query(P)
sd = ((P - bo.S[i]) * bo.N[i]).sum(1) * 1000
rows = {}
print("z-band      verts   inside%  <3.8mm%   min    p1     median(mm)")
for lo in np.arange(0.20, 1.10, 0.04):
    m = far & (P[:, 2] >= lo) & (P[:, 2] < lo + 0.04)
    if m.sum() < 20:
        continue
    s = sd[m]
    rows[round(float(lo), 2)] = {"verts": int(m.sum()), "inside_pct": round(float((s < 0).mean() * 100), 1), "under_offset_pct": round(float((s < 3.8).mean() * 100), 1), "min_mm": round(float(s.min()), 1), "p1_mm": round(float(np.percentile(s, 1)), 1), "median_mm": round(float(np.median(s)), 1)}
    r = rows[round(float(lo), 2)]
    print("%.2f-%.2f %7d %7.1f %8.1f %7.1f %6.1f %8.1f" % (lo, lo + 0.04, r["verts"], r["inside_pct"], r["under_offset_pct"], r["min_mm"], r["p1_mm"], r["median_mm"]))
Path(__file__).with_name("intrusion.json").write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8", newline="\n")
