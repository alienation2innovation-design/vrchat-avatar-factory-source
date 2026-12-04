"""HOST DIAGNOSTIC (cycle 3 preflight; no writer, no Blender, no candidate bytes).  Question: the 9 profile-stage edges that still grow above 4x after the hug-ramp correction sit at the midline, z 0.841-0.847 (the top of the crotch web
where the garment's two legs have just merged).  Which pelvis fade start removes them, and what does that do to the outline between 0.80 and 0.90?

python -B docs/r14/evidence/f4/support-trace/pelvis_fade_diag.py"""
import copy, json, sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
src = open(Path(__file__).with_name("window_diagnostic.py"), encoding="utf-8").read().split("out = {")[0]
src = src.replace("REPO = Path(__file__).resolve().parents[5]", "REPO = Path(%r)" % str(REPO)).replace('OUT = Path(__file__).with_name("window-diagnostic.json")', "OUT = None")
exec(compile(src, "diag", "exec"))

OUT = Path(__file__).with_name("pelvis-fade-diag.json")
RIM = 1.012
e = np.unique(np.sort(np.vstack([gk[:, [0, 1]], gk[:, [1, 2]], gk[:, [2, 0]]]), axis=1), axis=0)
rep = {"kind": "HOST_DIAGNOSTIC_NO_CANDIDATE", "variants": []}


def hw(P, lo):
    far = np.hypot(P[:, 0] - txy[0], P[:, 1] - txy[1]) > 0.09
    m = far & (P[:, 2] >= lo) & (P[:, 2] < lo + 0.01)
    return round(float(np.abs(P[m, 0]).max() * 1000), 1) if m.sum() > 8 else None


for name, z_pel_lo, pel_fade, fit_zero in (("pelvis fade 0.82-0.90, ramp 0.86 (as measured)", 0.82, (0.82, 0.90), 0.86), ("pelvis fade 0.84-0.92, ramp 0.88", 0.84, (0.84, 0.92), 0.88), ("pelvis fade 0.86-0.94, ramp 0.90", 0.86, (0.86, 0.94), 0.90)):
    params = copy.deepcopy(base)
    params.update(dict(z_leg_hi=0.78, z_pel_lo=z_pel_lo, leg_fade=(0.70, 0.78), pel_fade=pel_fade))
    params["pelvis"]["fit"].update({"z_zero": fit_zero, "z_full": 0.95})
    try:
        model = PR.build(w[used], bv, parts, params, BF=bf)
    except PR.ProfileSupportError as exc:
        rep["variants"].append({"variant": name, "refused": str(exc)})
        print(name, "REFUSED", exc, flush=True)
        continue
    P1 = w.copy(); P1[used] = PR.apply(w[used], model)
    old = np.linalg.norm(w[e[:, 0]] - w[e[:, 1]], axis=1); new = np.linalg.norm(P1[e[:, 0]] - P1[e[:, 1]], axis=1)
    ok = old > 1e-8
    ratio = np.divide(new, old, out=np.ones_like(old), where=ok)
    mid = 0.5 * (w[e[:, 0]] + w[e[:, 1]])
    st = ok & (ratio > 4) & (mid[:, 2] <= RIM)
    out = {"variant": name, "stretched_retained": int(st.sum()), "new_mm_max": round(float(new[st].max() * 1000), 2) if st.any() else None, "z_range": [round(float(mid[st, 2].min()), 3), round(float(mid[st, 2].max()), 3)] if st.any() else None,
           "abs_x_mm_max": round(float(np.abs(mid[st, 0]).max() * 1000), 0) if st.any() else None,
           "halfwidth_mm_0.80_0.84_0.88_0.92": [hw(P1[used], z) for z in (0.80, 0.84, 0.88, 0.92)], "max_lateral_slope_0.80_0.96": None}
    xs = [hw(P1[used], z) for z in np.round(np.arange(0.80, 0.96, 0.01), 3)]
    out["max_lateral_slope_0.80_0.96"] = round(max(abs(b - a) / 10.0 for a, b in zip(xs, xs[1:]) if a and b), 2)
    print(json.dumps(out), flush=True)
    rep["variants"].append(out)
OUT.write_text(json.dumps(rep, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")
print("wrote", OUT)
