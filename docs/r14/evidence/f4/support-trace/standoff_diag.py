"""HOST DIAGNOSTIC (cycle 3 preflight; no writer, no Blender, no candidate bytes).  Question: why does the standoff stage stretch the shell at the tail port (39-43 retained edges, up to 9 mm), and does a smooth fade of the standoff
weight toward the tail root (the shared tail-root exclusion the later post-fit stage already applies as a HARD disc) remove it without moving the fit anywhere else?

Chain: ramp-0.86 profile (cycle-3 profile correction) -> enforce_standoff variants.  python -B docs/r14/evidence/f4/support-trace/standoff_diag.py"""
import copy, json, sys
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
src = open(Path(__file__).with_name("window_diagnostic.py"), encoding="utf-8").read().split("out = {")[0]
src = src.replace("REPO = Path(__file__).resolve().parents[5]", "REPO = Path(%r)" % str(REPO)).replace('OUT = Path(__file__).with_name("window-diagnostic.json")', "OUT = None")
exec(compile(src, "diag", "exec"))
from tools.phase import s6_hybrid as HY

SCR = Path("C:/Users/developer/AppData/Local/Temp/claude/C--Projects-vrchat-avatar-factory-worktrees-relay-producer-integration/8ef75458-53f6-469a-be5f-6413c8b2ff82/scratchpad")
OUT = Path(__file__).with_name("standoff-diag.json")
h = r["hybrid"]
bo = HY.BodyOffset(bv, bf)
RIM = 1.012
e = np.unique(np.sort(np.vstack([gk[:, [0, 1]], gk[:, [1, 2]], gk[:, [2, 0]]]), axis=1), axis=0)
cache = SCR / "ramp086_profile.npz"
if cache.is_file():
    P1 = np.load(cache)["P1"]
else:
    params = copy.deepcopy(base)
    params.update(dict(z_leg_hi=0.78, z_pel_lo=0.82, leg_fade=(0.70, 0.78), pel_fade=(0.82, 0.90)))
    params["pelvis"]["fit"].update({"z_zero": 0.86, "z_full": 0.95})
    model = PR.build(w[used], bv, parts, params, BF=bf)
    P1 = w.copy(); P1[used] = PR.apply(w[used], model)
    np.savez(cache, P1=P1)
rep = {"kind": "HOST_DIAGNOSTIC_NO_CANDIDATE"}


def stretched(P0, P1_):
    old = np.linalg.norm(P0[e[:, 0]] - P0[e[:, 1]], axis=1); new = np.linalg.norm(P1_[e[:, 0]] - P1_[e[:, 1]], axis=1)
    ok = old > 1e-8
    ratio = np.divide(new, old, out=np.ones_like(old), where=ok)
    mid = 0.5 * (P0[e[:, 0]] + P0[e[:, 1]])
    return ok & (ratio > 4) & (mid[:, 2] <= RIM), new, mid


def summarize(name, P0, Pn):
    st, new, mid = stretched(P0, Pn)
    d = np.linalg.norm(Pn - P0, axis=1)
    dtail = np.hypot(mid[:, 0] - txy[0], mid[:, 1] - txy[1]) * 1000
    out = {"variant": name, "stretched_retained": int(st.sum()), "new_gt_3.6mm": int((st & (new > 0.0036)).sum()), "new_mm_max": round(float(new[st].max() * 1000), 1) if st.any() else None,
           "stretched_dist_to_tail_axis_mm_min_max": [round(float(dtail[st].min()), 0), round(float(dtail[st].max()), 0)] if st.any() else None, "max_move_mm": round(float(d[used].max() * 1000), 2), "vertices_moved_gt_1mm": int((d[used] > 1e-3).sum())}
    # fit quality away from the root: the standoff the fitted zone ends with (should reach off_m = 3.8 mm everywhere except under the fade)
    sd = bo.standoff(Pn[used]) * 1000
    zz = Pn[used][:, 2]
    far = np.hypot(Pn[used][:, 0] - txy[0], Pn[used][:, 1] - txy[1]) > 0.15
    m = (zz > 0.95) & (zz < RIM) & far
    out["min_standoff_mm_fitted_zone_far_from_root"] = round(float(np.percentile(sd[m], 1)), 2)
    near = (np.hypot(Pn[used][:, 0] - txy[0], Pn[used][:, 1] - txy[1]) < 0.12) & (zz > 0.9) & (zz < RIM)
    out["min_standoff_mm_p1_within_120mm_of_root"] = round(float(np.percentile(sd[near], 1)), 2) if near.any() else None
    print(json.dumps(out), flush=True)
    return out


# ---- diagnosis of the as-run standoff: what do the stretched edges have in common ----------------------------------------------------------------------------------------------------------------------
P2, _ = HY.enforce_standoff(P1, bv, bf, h["off_m"], h["z_full"], h["z_zero"], bo=bo, snap=h.get("snap"), eps=h.get("eps", 0.0))
st, new, mid = stretched(P1, P2)
_, i0 = bo.tree.query(P1[e[st, 0]]); _, i1 = bo.tree.query(P1[e[st, 1]])
cosn = (bo.N[i0] * bo.N[i1]).sum(1)
dv0, dv1 = P2[e[st, 0]] - P1[e[st, 0]], P2[e[st, 1]] - P1[e[st, 1]]
n0, n1 = np.linalg.norm(dv0, axis=1), np.linalg.norm(dv1, axis=1)
cosd = (dv0 * dv1).sum(1) / np.maximum(n0 * n1, 1e-12)
dsamp = np.linalg.norm(bo.S[i0] - bo.S[i1], axis=1)
dtail = np.hypot(mid[st, 0] - txy[0], mid[st, 1] - txy[1]) * 1000
rep["diagnosis"] = {"stretched_edges": int(st.sum()), "z_range": [round(float(mid[st, 2].min()), 3), round(float(mid[st, 2].max()), 3)], "dist_to_tail_axis_mm_p0_p50_p100": [round(float(np.percentile(dtail, q)), 0) for q in (0, 50, 100)],
                    "angle_between_endpoint_body_normals_deg_p50_p90_max": [round(float(np.degrees(np.arccos(np.clip(np.percentile(cosn, q), -1, 1)))), 1) for q in (50, 10, 0)],
                    "body_sample_separation_mm_p50_max": [round(float(np.median(dsamp)) * 1000, 1), round(float(dsamp.max()) * 1000, 1)],
                    "endpoint_displacement_mm_p50_max": [round(float(np.median(np.maximum(n0, n1))) * 1000, 2), round(float(np.maximum(n0, n1).max()) * 1000, 2)],
                    "endpoint_displacement_difference_mm_p50_max": [round(float(np.median(np.linalg.norm(dv0 - dv1, axis=1))) * 1000, 2), round(float(np.linalg.norm(dv0 - dv1, axis=1).max()) * 1000, 2)]}
print(json.dumps(rep["diagnosis"]), flush=True)
rep["variants"] = [summarize("as run (no tail-root handling)", P1, P2)]
# ---- variant: smooth fade of the weight toward the tail root ---------------------------------------------------------------------------------------------------------------------------------------------
orig_hw = HY.height_weight


def run_fade(r0, r1):
    def hw_(z, z_full, z_zero):
        return orig_hw(z, z_full, z_zero)
    # enforce_standoff multiplies by height_weight only; emulate the fade by a wrapper around the position-dependent weight: compute the push with the unfaded routine, then scale the displacement by the fade
    Pn, _ = HY.enforce_standoff(P1, bv, bf, h["off_m"], h["z_full"], h["z_zero"], bo=bo, snap=h.get("snap"), eps=h.get("eps", 0.0))
    dxy = np.hypot(P1[:, 0] - txy[0], P1[:, 1] - txy[1])
    s = np.clip((dxy - r0) / (r1 - r0), 0, 1)
    f = (s * s * (3 - 2 * s))[:, None]
    return P1 + f * (Pn - P1)


for r0, r1 in ((0.06, 0.12), (0.08, 0.16), (0.10, 0.20)):
    rep["variants"].append(summarize("displacement faded %d-%d mm from the tail root (smoothstep)" % (r0 * 1000, r1 * 1000), P1, run_fade(r0, r1)))
OUT.write_text(json.dumps(rep, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")
print("wrote", OUT)
