"""HOST DIAGNOSTIC: where in height / around the ring does the supported ring-family profile stretch the saved a2 source's edges (>4x)?  python -B docs/r14/evidence/f4/support-trace/stretch_locate.py [pel_lo leg_hi]"""
import copy, json, sys
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
src = open(Path(__file__).with_name("window_diagnostic.py"), encoding="utf-8").read().split("out = {")[0]
src = src.replace("REPO = Path(__file__).resolve().parents[5]", "REPO = Path(%r)" % str(REPO)).replace('OUT = Path(__file__).with_name("window-diagnostic.json")', "OUT = None")
exec(compile(src, "diag", "exec"))
pel_lo, leg_hi = (float(sys.argv[1]), float(sys.argv[2])) if len(sys.argv) > 2 else (0.76, 0.82)
params = copy.deepcopy(base)
params["z_pel_lo"], params["z_leg_hi"] = pel_lo, leg_hi
model = PR.build(w[used], bv, parts, params, BF=bf)
prof = w.copy()
prof[used] = PR.apply(w[used], model)
a, b = w[gk], prof[gk]
old = np.linalg.norm(a - np.roll(a, -1, axis=1), axis=2)
new = np.linalg.norm(b - np.roll(b, -1, axis=1), axis=2)
ratio = np.where(old > 1e-8, new / np.maximum(old, 1e-8), 1.0)
bad = ratio.max(1) > 4.0
zc = a[:, :, 2].mean(1)
print("pel_lo", pel_lo, "leg_hi", leg_hi, "faces with >4x edge:", int(bad.sum()), "of", len(gk))
hist = {}
for z in np.round(zc[bad] / 0.02) * 0.02:
    hist[round(float(z), 2)] = hist.get(round(float(z), 2), 0) + 1
print("by height", dict(sorted(hist.items())))
c = a[bad].mean(1)
print("x range of stretched faces %.3f..%.3f, y %.3f..%.3f" % (c[:, 0].min(), c[:, 0].max(), c[:, 1].min(), c[:, 1].max()))
d = np.linalg.norm(prof[used] - w[used], axis=1) * 1000
for lo in np.arange(0.60, 1.0, 0.04):
    m = (w[used][:, 2] >= lo) & (w[used][:, 2] < lo + 0.04)
    if m.any():
        print("z %.2f..%.2f: displacement mm median %.1f p95 %.1f max %.1f" % (lo, lo + 0.04, np.median(d[m]), np.percentile(d[m], 95), d[m].max()))
