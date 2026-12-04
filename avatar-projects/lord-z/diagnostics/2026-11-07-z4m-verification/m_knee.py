"""Knee corner: the blend width across the knee, predicted only."""
import sys
from pathlib import Path
S = Path(sys.argv[1]); src = open(S / "m_next.py", encoding="utf-8").read(); exec(src[:src.index('print("B. outer side')])
exec(src[src.index("def prom(V, ids, s):"):src.index("for h in (None, .012")])
import numpy as np
def keep_of(Wn):
    o = np.argsort(-Wn, 1); k = np.zeros_like(Wn); r = np.arange(n)[:, None]; k[r, o[:, :4]] = Wn[r, o[:, :4]]; return k / np.maximum(k.sum(1, keepdims=True), 1e-9)
base = keep.copy()
def width(fac, centre=.355):
    Wn = Wb.copy()
    for leg, ids in (("Left", L_), ("Right", R_)):
        th, sh = bi[leg + "UpperLeg"], bi[leg + "LowerLeg"]; total = Wb[ids, th] + Wb[ids, sh]; y = bind[ids, 1]; frac = Wb[ids, sh] / np.maximum(total, 1e-9)
        ys = np.arange(.18, .60, .01); pr = np.array([np.mean(frac[np.abs(y - q) < .012]) if (np.abs(y - q) < .012).any() else np.nan for q in ys]); ok = ~np.isnan(pr); pr = np.interp(ys, ys[ok], pr[ok]); pr = np.minimum.accumulate(pr)
        new = np.interp(centre + (y - centre) / fac, ys, pr); use = total > .5
        Wn[ids[use], sh] = (total * new)[use]; Wn[ids[use], th] = (total * (1 - new))[use]
    return keep_of(Wn)
for fac in (1.0, .6, 1.4, 1.8):
    keep = width(fac); line = []
    for pp in ("rest", "w1", "w2", "w5", "lhip45k90", "lsit", "sit", "crouch"):
        V = posed(pp); line.append(f"{pp} corner {max(prom(V,L_,-1),prom(V,R_,1)):.0f} in {inside(pp,V):.2f}")
    print(f"blend width x{fac}: " + " | ".join(line))
keep = base
