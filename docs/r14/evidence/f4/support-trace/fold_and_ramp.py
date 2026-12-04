"""HOST DIAGNOSTIC (no writer, no Blender, no candidate bytes, no render).

  A. what the envelope's collapsed faces ARE: orientation of each collapsed face against the body normal (fold walls stand roughly perpendicular to it), size, and the displacement gradient across it.
  B. does the profile stage's 0.93 -> 0.95 hug ramp (the pelvis family's `fit` window = the intent's zone C start) cause the cinch and the large silhouette corrections?  The same chain (profile -> standoff -> envelope -> 3 silhouette
     passes, the writer's order and production functions) with the pelvis fit window set earlier, compared on stretch, collapse, correction size and half-width slope.

python -B docs/r14/evidence/f4/support-trace/fold_and_ramp.py     writes fold-and-ramp.json beside this file."""
import copy, json, sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
src = open(Path(__file__).with_name("window_diagnostic.py"), encoding="utf-8").read().split("out = {")[0]
src = src.replace("REPO = Path(__file__).resolve().parents[5]", "REPO = Path(%r)" % str(REPO)).replace('OUT = Path(__file__).with_name("window-diagnostic.json")', "OUT = None")
exec(compile(src, "diag", "exec"))
from tools.phase import s6_hybrid as HY, s6t_envelope as EV, s6t_shape as SHP
import tools.phase.deformation_integrity as DIM

OUT = Path(__file__).with_name("fold-and-ramp.json")
CACHE = Path("C:/Users/developer/AppData/Local/Temp/claude/C--Projects-vrchat-avatar-factory-worktrees-relay-producer-integration/8ef75458-53f6-469a-be5f-6413c8b2ff82/scratchpad/stages.npz")
S = np.load(CACHE)
Wfig, Wso, Wenv = S["Wfig"], S["Wso"], S["Wenv"]
h = r["hybrid"]
env = h["envelope"]
layer = (env["layer_cap"]["T0_m"], env["layer_cap"]["z0"], env["layer_cap"]["z1"])
bo = HY.BodyOffset(bv, bf)
RIM = 1.012
sc, lm, ease = r["shape_cfg"], r["landmarks"], r["shape_cfg"]["ease"]
rep = {"kind": "HOST_DIAGNOSTIC_NO_CANDIDATE"}
e = np.unique(np.sort(np.vstack([gk[:, [0, 1]], gk[:, [1, 2]], gk[:, [2, 0]]]), axis=1), axis=0)

# ---- A. envelope collapses: orientation, size, displacement gradient ------------------------------------------------------------------------------------------------------------------------------------
def face_geo(P):
    a = P[gk]
    n = np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0])
    A = np.linalg.norm(n, axis=1)
    return n / np.maximum(A[:, None], 1e-18), A / 2, a.mean(1)


n0, A0, c0 = face_geo(Wso)
n1, A1, c1 = face_geo(Wenv)
ok = A0 > 1e-12
col = ok & (A1 / np.maximum(A0, 1e-18) < 0.05) & (c0[:, 2] <= RIM)
_, ib = bo.tree.query(c0)
cosb = np.abs((n0 * bo.N[ib]).sum(1))                 # 1 = face lies along the body surface, 0 = face stands perpendicular to it (a fold wall)
d = np.linalg.norm(Wenv - Wso, axis=1)
a = gk
dmax = np.abs(d[a] - d[a].mean(1, keepdims=True)).max(1)
edge_len = np.linalg.norm(Wso[a] - np.roll(Wso[a], -1, axis=1), axis=2).max(1)
retained = ok & (c0[:, 2] <= RIM)
A = {"collapsed_retained_faces": int(col.sum()),
     "orientation_cos_to_body_normal": {"collapsed_p50": round(float(np.median(cosb[col])), 3), "collapsed_p90": round(float(np.percentile(cosb[col], 90)), 3), "all_retained_faces_p50": round(float(np.median(cosb[retained])), 3),
                                        "collapsed_with_cos_lt_0.5": int((cosb[col] < 0.5).sum())},
     "area_mm2": {"before": round(float(A0[col].sum()) * 1e6, 1), "after": round(float(A1[col].sum()) * 1e6, 1), "retained_garment_total": round(float(A0[retained].sum()) * 1e6, 0), "fraction_of_garment": float(A0[col].sum() / A0[retained].sum())},
     "face_longest_edge_mm_before": [round(float(edge_len[col].min() * 1000), 2), round(float(np.median(edge_len[col]) * 1000), 2), round(float(edge_len[col].max() * 1000), 2)],
     "vertex_shift_difference_across_face_mm_p50_max": [round(float(np.median(dmax[col]) * 1000), 2), round(float(dmax[col].max() * 1000), 2)],
     "shift_gradient_across_face_p50_max": [round(float(np.median(dmax[col] / np.maximum(edge_len[col], 1e-9))), 2), round(float(np.max(dmax[col] / np.maximum(edge_len[col], 1e-9))), 2)],
     "z_hist": {str(round(float(lo), 2)): int(((c0[col, 2] >= lo) & (c0[col, 2] < lo + 0.02)).sum()) for lo in np.arange(0.8, 1.02, 0.02) if ((c0[col, 2] >= lo) & (c0[col, 2] < lo + 0.02)).any()}}
rep["A_envelope_collapses"] = A
print(json.dumps(A), flush=True)


# ---- B. ramp experiment --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def metrics(name, P0, P1):
    old = np.linalg.norm(P0[e[:, 0]] - P0[e[:, 1]], axis=1)
    new = np.linalg.norm(P1[e[:, 0]] - P1[e[:, 1]], axis=1)
    okk = old > 1e-8
    ratio = np.divide(new, old, out=np.ones_like(old), where=okk)
    mid = 0.5 * (P0[e[:, 0]] + P0[e[:, 1]])
    st = okk & (ratio > 4.0) & (mid[:, 2] <= RIM)
    a0, a1 = P0[gk], P1[gk]
    o = np.linalg.norm(np.cross(a0[:, 1] - a0[:, 0], a0[:, 2] - a0[:, 0]), axis=1)
    nn = np.linalg.norm(np.cross(a1[:, 1] - a1[:, 0], a1[:, 2] - a1[:, 0]), axis=1)
    okf = o > 1e-12
    cl = okf & (np.divide(nn, o, out=np.ones_like(o), where=okf) < 0.05) & (a0.mean(1)[:, 2] <= RIM)
    return {"stage": name, "stretched_gt4x_retained": int(st.sum()), "of_which_new_gt_12mm": int((st & (new > 0.012)).sum()), "new_mm_max": round(float(new[st].max() * 1000), 1) if st.any() else None, "collapsed_retained": int(cl.sum()),
            "max_shift_mm": round(float(np.linalg.norm(P1[used] - P0[used], axis=1).max() * 1000), 1)}


def hw(P, lo):
    far = np.hypot(P[:, 0] - txy[0], P[:, 1] - txy[1]) > 0.09
    m = far & (P[:, 2] >= lo) & (P[:, 2] < lo + 0.01)
    return float(np.abs(P[m, 0]).max() * 1000) if m.sum() > 8 else None


def chain(label, pel_fit):
    params = copy.deepcopy(base)
    params.update(dict(z_leg_hi=0.78, z_pel_lo=0.82, leg_fade=(0.70, 0.78), pel_fade=(0.82, 0.90)))
    if pel_fit:
        params["pelvis"]["fit"].update(pel_fit)
    model = PR.build(w[used], bv, parts, params, BF=bf)
    P1 = w.copy(); P1[used] = PR.apply(w[used], model)
    out = {"label": label, "pelvis_fit_window": [params["pelvis"]["fit"]["z_zero"], params["pelvis"]["fit"]["z_full"]], "stages": [metrics("profile", w, P1)]}
    P2, _ = HY.enforce_standoff(P1, bv, bf, h["off_m"], h["z_full"], h["z_zero"], bo=bo, snap=h.get("snap"), eps=h.get("eps", 0.0))
    out["stages"].append(metrics("standoff", P1, P2))
    real = DIM.require_intact
    DIM.require_intact = lambda b_, a_, f_, *, stage, **kw: {"pass": True}                    # diagnostic: let the stage finish so the NEXT damaging operation is visible
    try:
        P3, _ = EV.cap_outer_standoff(P2, bo, env["knots"], layer_cap=layer, faces=gk)
        out["stages"].append(metrics("envelope", P2, P3))
        P4 = P3.copy()
        shifts = []
        for k in range(int(ease.get("passes", 1))):
            zs_ = np.round(np.arange(0.24, float(sc["z_out"][1]) + 0.0101, float(ease.get("grid_step_m", 0.002))), 4)
            T_ = SHP.build_targets(zs_, P4, bv, parts, v, lm["z_crotch"], lm["z_cuff"], ease=ease, BF=bf, shell_F=gk)
            prior = P4.copy()
            P4, si = SHP.shape_to_profile(P4, T_, r["y0"], z_in=tuple(sc.get("z_in", (0.235, 0.25))), z_in_depth=tuple(sc.get("z_in_depth", (0.45, 0.55))), z_out=tuple(sc["z_out"]), ease=ease)
            out["stages"].append(metrics("silhouette-%d" % (k + 1), prior, P4))
            shifts.append(round(si["max_shift_mm"], 1))
    finally:
        DIM.require_intact = real
    out["silhouette_max_shift_mm"] = shifts
    zb = np.round(np.arange(0.86, 0.98, 0.01), 3)
    out["halfwidth_mm"] = {"profile": {str(round(float(z + 0.005), 3)): hw(P1[used], z) for z in zb}, "final_after_shape": {str(round(float(z + 0.005), 3)): hw(P4[used], z) for z in zb}}
    prof = [out["halfwidth_mm"]["profile"][str(round(float(z + 0.005), 3))] for z in zb]
    fin = [out["halfwidth_mm"]["final_after_shape"][str(round(float(z + 0.005), 3))] for z in zb]
    sl = lambda xs: round(float(max(abs(b - a) / 10.0 for a, b in zip(xs, xs[1:]))), 2)
    out["max_lateral_slope_0.86_0.97"] = {"profile": sl(prof), "final_after_shape": sl(fin), "intent_slope_limit": ease["slope_limit"]}
    print(json.dumps({k: out[k] for k in ("label", "pelvis_fit_window", "stages", "silhouette_max_shift_mm", "max_lateral_slope_0.86_0.97")}), flush=True)
    return out


rep["B_ramp_experiment"] = [chain("as run (hug ramp 0.93 -> 0.95)", None), chain("ramp 0.90 -> 0.95", {"z_zero": 0.90, "z_full": 0.95}), chain("ramp 0.86 -> 0.95 (starts where the pelvis family does)", {"z_zero": 0.86, "z_full": 0.95})]
OUT.write_text(json.dumps(rep, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")
print("wrote", OUT)
