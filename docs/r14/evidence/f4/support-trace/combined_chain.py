"""HOST DIAGNOSTIC (no writer, no Blender, no candidate bytes, no render): the writer's stage order with the corrections the measurements point to, judged by the CURRENT guard and by the candidate criteria, so the question
"does the proposed method address the causes?" has a measured answer.  Stages: profile -> standoff -> envelope -> 3 silhouette passes (lobe flatten not replayed).

  as_proposed_2026-10-25   figure windows (legs 0.70-0.78, pelvis 0.82-0.90), pelvis hug ramp 0.93-0.95, shape stage as is           (the cycle-3 proposal as first written)
  ramp_0.86                + pelvis fit ramp 0.86-0.95
  ramp_0.86_continuous_depth   + the back/front depth target made continuous at the corridor start (alt 2 of back_depth_step.py)

For every stage: edges stretched > 4x on the RETAINED shell (below the planar rim) and on the shell above it, of those the ones whose new length exceeds 4 x the shell's median original edge (a mesh-scale floor: below the mesh's own
resolution a ratio is not strain), collapsed faces and how many of them end on the body-offset surface in the fitted zone (the exemption the corrected guard allows).

python -B docs/r14/evidence/f4/support-trace/combined_chain.py     writes combined-chain.json beside this file."""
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
from tools.phase import s6_hybrid as HY, s6t_envelope as EV, s6t_shape as SHP
import tools.phase.deformation_integrity as DIM

OUT = Path(__file__).with_name("combined-chain.json")
h = r["hybrid"]; env = h["envelope"]
layer = (env["layer_cap"]["T0_m"], env["layer_cap"]["z0"], env["layer_cap"]["z1"])
bo = HY.BodyOffset(bv, bf)
RIM = 1.012
sc, lm, ease = r["shape_cfg"], r["landmarks"], r["shape_cfg"]["ease"]
REAL_GUARD = DIM.require_intact                      # judge() always uses the real guard, even inside the patched region
e = np.unique(np.sort(np.vstack([gk[:, [0, 1]], gk[:, [1, 2]], gk[:, [2, 0]]]), axis=1), axis=0)
SCALE = float(np.median(np.linalg.norm(w[e[:, 0]] - w[e[:, 1]], axis=1)))
rep = {"kind": "HOST_DIAGNOSTIC_NO_CANDIDATE", "median_original_edge_mm": round(SCALE * 1000, 3), "mesh_scale_floor_mm": round(4 * SCALE * 1000, 2)}


def judge(name, P0, P1):
    old = np.linalg.norm(P0[e[:, 0]] - P0[e[:, 1]], axis=1); new = np.linalg.norm(P1[e[:, 0]] - P1[e[:, 1]], axis=1)
    ok = old > 1e-8
    ratio = np.divide(new, old, out=np.ones_like(old), where=ok)
    mid = 0.5 * (P0[e[:, 0]] + P0[e[:, 1]])
    st = ok & (ratio > 4)
    ret = mid[:, 2] <= RIM
    floor = 4 * SCALE
    out = {"stage": name, "retained": {"edges_gt_4x": int((st & ret).sum()), "and_new_gt_mesh_floor": int((st & ret & (new > floor)).sum()), "and_new_gt_12mm": int((st & ret & (new > 0.012)).sum()), "new_mm_max": round(float(new[st & ret].max() * 1000), 1) if (st & ret).any() else None},
           "above_rim": {"edges_gt_4x": int((st & ~ret).sum()), "and_new_gt_mesh_floor": int((st & ~ret & (new > floor)).sum())}}
    a, b = P0[gk], P1[gk]
    oa = np.linalg.norm(np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]), axis=1); na = np.linalg.norm(np.cross(b[:, 1] - b[:, 0], b[:, 2] - b[:, 0]), axis=1)
    okf = oa > 1e-12
    col = okf & (np.divide(na, oa, out=np.ones_like(oa), where=okf) < 0.05)
    cen = a.mean(1)
    colr = col & (cen[:, 2] <= RIM)
    out["collapsed_faces"] = {"retained": int(colr.sum()), "above_rim": int((col & ~colr).sum())}
    try:
        rr = REAL_GUARD(P0, P1, gk[cen[:, 2] <= RIM], stage=name, flatten_zone=(h["z_zero"], 2.0), flatten_surface=bo.standoff)
        out["corrected_guard_retained"] = {"pass": True, "exempt_on_surface": rr["flatten_zone_collapsed_faces"]}
    except DIM.DeformationError as exc:
        out["corrected_guard_retained"] = {"pass": False, "problems": exc.report["problems"], "exempt_on_surface": exc.report.get("flatten_zone_collapsed_faces"), "groups": {k: exc.report["flatten_zone_groups"][k] for k in ("groups", "largest_extent_m", "refused_groups")} if exc.report.get("flatten_zone_groups") else None}
    out["max_shift_mm"] = round(float(np.linalg.norm(P1[used] - P0[used], axis=1).max() * 1000), 1)
    return out


def hw(P, lo):
    far = np.hypot(P[:, 0] - txy[0], P[:, 1] - txy[1]) > 0.09
    m = far & (P[:, 2] >= lo) & (P[:, 2] < lo + 0.01)
    return float(np.abs(P[m, 0]).max() * 1000) if m.sum() > 8 else None


def chain(label, pel_fit, continuous_depth):
    params = copy.deepcopy(base)
    params.update(dict(z_leg_hi=0.78, z_pel_lo=0.82, leg_fade=(0.70, 0.78), pel_fade=(0.82, 0.90)))
    if pel_fit:
        params["pelvis"]["fit"].update(pel_fit)
    model = PR.build(w[used], bv, parts, params, BF=bf)
    P1 = w.copy(); P1[used] = PR.apply(w[used], model)
    out = {"label": label, "stages": [judge("profile", w, P1)]}
    P2, _ = HY.enforce_standoff(P1, bv, bf, h["off_m"], h["z_full"], h["z_zero"], bo=bo, snap=h.get("snap"), eps=h.get("eps", 0.0))
    out["stages"].append(judge("standoff", P1, P2))
    real = DIM.require_intact
    DIM.require_intact = lambda b_, a_, f_, *, stage, **kw: {"pass": True}
    try:
        P3, _ = EV.cap_outer_standoff(P2, bo, env["knots"], layer_cap=layer, faces=gk)
        out["stages"].append(judge("envelope", P2, P3))
        P4 = P3
        SHP.Z_TOL_RAMP = tuple(sc.get("tol_ramp", SHP.Z_TOL_RAMP))
        zs_ = np.round(np.arange(0.24, float(sc["z_out"][1]) + 0.0101, float(ease.get("grid_step_m", 0.002))), 4)
        for k in range(int(ease.get("passes", 1))):
            T_ = SHP.build_targets(zs_, P4, bv, parts, v, lm["z_crotch"], lm["z_cuff"], ease=ease, BF=bf, shell_F=gk)
            if continuous_depth:
                below = zs_ < ease["z0"]
                s = SHP._smooth(None, (zs_ - (ease["z0"] - 0.06)) / 0.06)
                yb, yf = T_["body"][:, 2] + float(ease.get("hug_m", SHP.HUG_M)), T_["body"][:, 3] - float(ease.get("hug_m", SHP.HUG_M))
                ref_b = SHP._moving_mean(np.where(np.isfinite(T_["cur"][:, 2]), T_["cur"][:, 2], yb), zs_, SHP.DEPTH_REF_WINDOW_M)
                ref_f = SHP._moving_mean(np.where(np.isfinite(T_["cur"][:, 3]), T_["cur"][:, 3], yf), zs_, SHP.DEPTH_REF_WINDOW_M)
                T_["tgt"][below, 2] = ((1 - s) * T_["tgt"][:, 2] + s * np.fmax(yb, ref_b))[below]
                T_["tgt"][below, 3] = ((1 - s) * T_["tgt"][:, 3] + s * np.fmin(yf, ref_f))[below]
            prior = P4.copy()
            P4, si = SHP.shape_to_profile(P4, T_, r["y0"], z_in=tuple(sc.get("z_in", (0.235, 0.25))), z_in_depth=tuple(sc.get("z_in_depth", (0.45, 0.55))), z_out=tuple(sc["z_out"]), ease=ease)
            out["stages"].append(judge("silhouette-%d" % (k + 1), prior, P4))
    finally:
        DIM.require_intact = real
    out["halfwidth_mm_final"] = {str(round(float(z + 0.005), 3)): round(hw(P4[used], z), 1) for z in np.round(np.arange(0.86, 0.98, 0.01), 3)}
    back = {}
    for lo in np.round(np.arange(0.66, 0.90, 0.02), 2):
        m = (P4[used][:, 2] >= lo) & (P4[used][:, 2] < lo + 0.02)
        back[str(lo)] = round(float(P4[used][m, 1].max()) * 1000, 1) if m.any() else None
    out["back_extent_mm_final"] = back
    for st_ in out["stages"]:
        print(label, st_["stage"], json.dumps({k: st_[k] for k in ("retained", "above_rim", "collapsed_faces", "corrected_guard_retained")}), flush=True)
    return out


rep["chains"] = [chain("as_proposed_2026-10-25", None, False), chain("ramp_0.86", {"z_zero": 0.86, "z_full": 0.95}, False), chain("ramp_0.86_continuous_depth", {"z_zero": 0.86, "z_full": 0.95}, True)]
OUT.write_text(json.dumps(rep, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")
print("wrote", OUT)
