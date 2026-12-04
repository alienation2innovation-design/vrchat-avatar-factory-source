"""HOST DIAGNOSTIC (cycle 3 preflight; no writer, no Blender, no candidate bytes).  Question: does bounding the envelope cap so that no vertex ends below the lesser of its own standoff and the hug offset (floor_m) remove the port-rim ring
collapse (the cap moved it ~24 mm inside the body) without changing the cap's work elsewhere (the billow taper)?

Chain: ramp-0.86 profile -> standoff with the 60-120 mm tail-root fade (cycle-3 corrections) -> envelope with and without floor_m.
python -B docs/r14/evidence/f4/support-trace/envelope_floor_diag.py"""
import json, sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
src = open(Path(__file__).with_name("window_diagnostic.py"), encoding="utf-8").read().split("out = {")[0]
src = src.replace("REPO = Path(__file__).resolve().parents[5]", "REPO = Path(%r)" % str(REPO)).replace('OUT = Path(__file__).with_name("window-diagnostic.json")', "OUT = None")
exec(compile(src, "diag", "exec"))
from tools.phase import s6_hybrid as HY, s6t_envelope as EV
import tools.phase.deformation_integrity as DIM

SCR = Path("C:/Users/developer/AppData/Local/Temp/claude/C--Projects-vrchat-avatar-factory-worktrees-relay-producer-integration/8ef75458-53f6-469a-be5f-6413c8b2ff82/scratchpad")
OUT = Path(__file__).with_name("envelope-floor-diag.json")
h = r["hybrid"]; env = h["envelope"]
layer = (env["layer_cap"]["T0_m"], env["layer_cap"]["z0"], env["layer_cap"]["z1"])
bo = HY.BodyOffset(bv, bf)
RIM = 1.012
P1 = np.load(SCR / "ramp086_profile.npz")["P1"]
Pn, _ = HY.enforce_standoff(P1, bv, bf, h["off_m"], h["z_full"], h["z_zero"], bo=bo, snap=h.get("snap"), eps=h.get("eps", 0.0))
dxy = np.hypot(P1[:, 0] - txy[0], P1[:, 1] - txy[1])
s_ = np.clip((dxy - 0.06) / 0.06, 0, 1)
P2 = P1 + ((s_ * s_ * (3 - 2 * s_))[:, None]) * (Pn - P1)
e = np.unique(np.sort(np.vstack([gk[:, [0, 1]], gk[:, [1, 2]], gk[:, [2, 0]]]), axis=1), axis=0)
rep = {"kind": "HOST_DIAGNOSTIC_NO_CANDIDATE"}


def hw(P, lo):
    far = np.hypot(P[:, 0] - txy[0], P[:, 1] - txy[1]) > 0.09
    m = far & (P[:, 2] >= lo) & (P[:, 2] < lo + 0.01)
    return round(float(np.abs(P[m, 0]).max() * 1000), 1) if m.sum() > 8 else None


def cap(floor):
    real = DIM.require_intact
    DIM.require_intact = lambda b_, a_, f_, *, stage, **kw: {"pass": True}
    try:
        return EV.cap_outer_standoff(P2, bo, env["knots"], layer_cap=layer, faces=gk, floor_m=floor)[0]
    finally:
        DIM.require_intact = real


def judge(name, P3):
    a, b = P2[gk], P3[gk]
    oa = np.linalg.norm(np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]), axis=1); na = np.linalg.norm(np.cross(b[:, 1] - b[:, 0], b[:, 2] - b[:, 0]), axis=1)
    ok = oa > 1e-12
    col = ok & (np.divide(na, oa, out=np.ones_like(oa), where=ok) < 0.05) & (a.mean(1)[:, 2] <= RIM)
    old = np.linalg.norm(P2[e[:, 0]] - P2[e[:, 1]], axis=1); new = np.linalg.norm(P3[e[:, 0]] - P3[e[:, 1]], axis=1)
    okk = old > 1e-8
    ratio = np.divide(new, old, out=np.ones_like(old), where=okk)
    mid = 0.5 * (P2[e[:, 0]] + P2[e[:, 1]])
    st = okk & (ratio > 4) & (mid[:, 2] <= RIM)
    sd0, sd1 = bo.standoff(P2[used]) * 1000, bo.standoff(P3[used]) * 1000
    deeper = sd1 < np.minimum(sd0, 3.8) - 1.0
    cv = np.unique(gk[np.flatnonzero(col)].ravel()) if col.any() else np.zeros(0, int)
    out = {"variant": name, "collapsed_retained": int(col.sum()), "stretched_gt4x_retained": int(st.sum()), "new_gt_3.6mm": int((st & (new > 0.0036)).sum()), "new_mm_max": round(float(new[st].max() * 1000), 1) if st.any() else None,
           "vertices_ending_deeper_than_min(before,3.8mm)_by_>1mm": int(deeper.sum()), "collapsed_faces_vertex_standoff_after_mm_p0_p50_p100": [round(float(np.percentile(bo.standoff(P3[cv]) * 1000, q)), 1) for q in (0, 50, 100)] if len(cv) else None,
           "max_shift_mm": round(float(np.linalg.norm(P3 - P2, axis=1)[used].max() * 1000), 1), "halfwidth_mm_z0.55_0.65_0.75_0.85": [hw(P3[used], z) for z in (0.55, 0.65, 0.75, 0.85)]}
    print(json.dumps(out), flush=True)
    return out


rep["variants"] = [judge("floor_m=None (as run)", cap(None)), judge("floor_m=0.0038 (bounded cap)", cap(0.0038))]
rep["halfwidth_before_cap_mm_z0.55_0.65_0.75_0.85"] = [hw(P2[used], z) for z in (0.55, 0.65, 0.75, 0.85)]
OUT.write_text(json.dumps(rep, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")
print("wrote", OUT)
