"""HOST DIAGNOSTIC (no writer, no Blender, no candidate bytes, no render).

  1. Does the envelope's collapse at the tail port come from the cap reading the TAIL as body?  The same envelope input (profile + standoff, figure windows) capped against the body with and without the tail's faces.
  2. The thin band at z ~ 0.779 where the first silhouette pass stretches the back of the shell: the pass's displacement by height in 5 mm bins, and the same pass when the leg family fades out earlier (0.62-0.70 instead of 0.70-0.78).

python -B docs/r14/evidence/f4/support-trace/tail_envelope_and_band.py     writes tail-envelope-and-band.json beside this file."""
import copy, json, sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
src = open(Path(__file__).with_name("window_diagnostic.py"), encoding="utf-8").read().split("out = {")[0]
src = src.replace("REPO = Path(__file__).resolve().parents[5]", "REPO = Path(%r)" % str(REPO)).replace('OUT = Path(__file__).with_name("window-diagnostic.json")', "OUT = None")
exec(compile(src, "diag", "exec"))
from tools.phase import s6_hybrid as HY, s6t_envelope as EV, s6t_shape as SHP
import tools.phase.deformation_integrity as DIM

OUT = Path(__file__).with_name("tail-envelope-and-band.json")
CACHE = Path("C:/Users/developer/AppData/Local/Temp/claude/C--Projects-vrchat-avatar-factory-worktrees-relay-producer-integration/8ef75458-53f6-469a-be5f-6413c8b2ff82/scratchpad/stages.npz")
S = np.load(CACHE)
Wfig, Wso, Wenv = S["Wfig"], S["Wso"], S["Wenv"]
h = r["hybrid"]; env = h["envelope"]
layer = (env["layer_cap"]["T0_m"], env["layer_cap"]["z0"], env["layer_cap"]["z1"])
sc, lm, ease = r["shape_cfg"], r["landmarks"], r["shape_cfg"]["ease"]
bo = HY.BodyOffset(bv, bf)
RIM = 1.012
rep = {"kind": "HOST_DIAGNOSTIC_NO_CANDIDATE"}


def collapsed(P0, P1):
    a, b = P0[gk], P1[gk]
    oa = np.linalg.norm(np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]), axis=1)
    na = np.linalg.norm(np.cross(b[:, 1] - b[:, 0], b[:, 2] - b[:, 0]), axis=1)
    ok = oa > 1e-12
    return np.flatnonzero(ok & (np.divide(na, oa, out=np.ones_like(oa), where=ok) < 0.05) & (a.mean(1)[:, 2] <= RIM))


def standoff(bo_, P):
    _, i = bo_.tree.query(P)
    return ((P - bo_.S[i]) * bo_.N[i]).sum(1)


def cap(P, bo_):
    real = DIM.require_intact
    DIM.require_intact = lambda b_, a_, f_, *, stage, **kw: {"pass": True}
    try:
        return EV.cap_outer_standoff(P, bo_, env["knots"], layer_cap=layer, faces=gk)[0]
    finally:
        DIM.require_intact = real


# ---- 1 ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
tailm = parts0["tail"]
bf_nt = bf[~tailm[bf].any(1)]
bo_nt = HY.BodyOffset(bv, bf_nt)
out1 = {"body_faces": int(len(bf)), "body_faces_without_tail": int(len(bf_nt))}
for name, bo_, Pn in (("with the tail (as the writer does)", bo, Wenv), ("without the tail's faces", bo_nt, cap(Wso, bo_nt))):
    idx = collapsed(Wso, Pn)
    cen = Wso[gk[idx]].mean(1) if len(idx) else np.zeros((0, 3))
    dt = np.hypot(cen[:, 0] - txy[0], cen[:, 1] - txy[1]) * 1000 if len(idx) else np.zeros(0)
    vs = np.unique(gk[idx].ravel()) if len(idx) else np.zeros(0, int)
    out1[name] = {"collapsed_retained": int(len(idx)), "within_60mm_of_tail_axis": int((dt < 60).sum()), "z_range": [round(float(cen[:, 2].min()), 3), round(float(cen[:, 2].max()), 3)] if len(idx) else None,
                  "standoff_mm_after_vs_the_same_body_p0_p50_p100": [round(float(np.percentile(standoff(bo_, Pn[vs]) * 1000, q)), 1) for q in (0, 50, 100)] if len(vs) else None,
                  "max_shift_mm": round(float(np.linalg.norm(Pn - Wso, axis=1)[used].max() * 1000), 1)}
    print(name, json.dumps(out1[name]), flush=True)
rep["1_envelope_with_and_without_the_tail"] = out1

# ---- 2 ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
e = np.unique(np.sort(np.vstack([gk[:, [0, 1]], gk[:, [1, 2]], gk[:, [2, 0]]]), axis=1), axis=0)


def silhouette1(P):
    SHP.Z_TOL_RAMP = tuple(sc.get("tol_ramp", SHP.Z_TOL_RAMP))
    zs_ = np.round(np.arange(0.24, float(sc["z_out"][1]) + 0.0101, float(ease.get("grid_step_m", 0.002))), 4)
    T_ = SHP.build_targets(zs_, P, bv, parts, v, lm["z_crotch"], lm["z_cuff"], ease=ease, BF=bf, shell_F=gk)
    P4, si = SHP.shape_to_profile(P, T_, r["y0"], z_in=tuple(sc.get("z_in", (0.235, 0.25))), z_in_depth=tuple(sc.get("z_in_depth", (0.45, 0.55))), z_out=tuple(sc["z_out"]), ease=ease)
    d = np.linalg.norm(P4 - P, axis=1)
    sh = {}
    for lo in np.round(np.arange(0.70, 0.86, 0.005), 3):
        m = (P[used][:, 2] >= lo) & (P[used][:, 2] < lo + 0.005)
        if m.any():
            sh[str(lo)] = [round(float(np.percentile(d[used][m], 50)) * 1000, 1), round(float(d[used][m].max()) * 1000, 1)]
    old = np.linalg.norm(P[e[:, 0]] - P[e[:, 1]], axis=1); new = np.linalg.norm(P4[e[:, 0]] - P4[e[:, 1]], axis=1)
    ok = old > 1e-8
    ratio = np.divide(new, old, out=np.ones_like(old), where=ok)
    mid = 0.5 * (P[e[:, 0]] + P[e[:, 1]])
    st = ok & (ratio > 4) & (mid[:, 2] <= RIM)
    bins = {str(lo): int((st & (mid[:, 2] >= lo) & (mid[:, 2] < lo + 0.005)).sum()) for lo in np.round(np.arange(0.70, 0.86, 0.005), 3) if (st & (mid[:, 2] >= lo) & (mid[:, 2] < lo + 0.005)).any()}
    return {"shift_mm_p50_max_by_5mm": sh, "stretched_edges_by_5mm": bins, "stretched_total_retained": int(st.sum()), "new_gt_12mm": int((st & (new > 0.012)).sum()), "max_shift_mm": round(float(si["max_shift_mm"]), 1)}


rep["2_silhouette1_as_run"] = silhouette1(Wenv)
print("as run", json.dumps(rep["2_silhouette1_as_run"]), flush=True)
params = copy.deepcopy(base)
params.update(dict(z_leg_hi=0.70, z_pel_lo=0.82, leg_fade=(0.62, 0.70), pel_fade=(0.82, 0.90)))
model = PR.build(w[used], bv, parts, params, BF=bf)
P1 = w.copy(); P1[used] = PR.apply(w[used], model)
P2, _ = HY.enforce_standoff(P1, bv, bf, h["off_m"], h["z_full"], h["z_zero"], bo=bo, snap=h.get("snap"), eps=h.get("eps", 0.0))
P3 = cap(P2, bo)
rep["2_silhouette1_legs_fade_0.62_0.70"] = silhouette1(P3)
print("legs fade 0.62-0.70", json.dumps(rep["2_silhouette1_legs_fade_0.62_0.70"]), flush=True)
OUT.write_text(json.dumps(rep, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")
print("wrote", OUT)
