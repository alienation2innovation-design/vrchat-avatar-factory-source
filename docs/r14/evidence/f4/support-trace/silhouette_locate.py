"""HOST DIAGNOSTIC (no writer, no Blender, no candidate bytes, no render): where the first silhouette pass of the shape stage moves the shell and where it stretches it, and whether the corrected deformation guard (small-fold exemption
tied to the move and group-extent limits) would accept the collapsed fold facets that the hug fit leaves in the profile stage.  Chain = profile -> standoff -> envelope -> silhouette pass 1, the writer's order and production functions, for the
pelvis fit window as run (0.93-0.95) and with the ramp starting at 0.86.

python -B docs/r14/evidence/f4/support-trace/silhouette_locate.py     writes silhouette-locate.json beside this file."""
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

OUT = Path(__file__).with_name("silhouette-locate.json")
h = r["hybrid"]; env = h["envelope"]
layer = (env["layer_cap"]["T0_m"], env["layer_cap"]["z0"], env["layer_cap"]["z1"])
bo = HY.BodyOffset(bv, bf)
RIM = 1.012
sc, lm, ease = r["shape_cfg"], r["landmarks"], r["shape_cfg"]["ease"]
e = np.unique(np.sort(np.vstack([gk[:, [0, 1]], gk[:, [1, 2]], gk[:, [2, 0]]]), axis=1), axis=0)
rep = {"kind": "HOST_DIAGNOSTIC_NO_CANDIDATE"}


def by_z(P0, P1, label):
    d = np.linalg.norm(P1 - P0, axis=1)
    out = {}
    for lo in np.round(np.arange(0.2, 1.02, 0.04), 2):
        m = (P0[used][:, 2] >= lo) & (P0[used][:, 2] < lo + 0.04)
        if m.any():
            out[str(lo)] = [round(float(np.percentile(d[used][m], 95)) * 1000, 1), round(float(d[used][m].max()) * 1000, 1)]
    old = np.linalg.norm(P0[e[:, 0]] - P0[e[:, 1]], axis=1); new = np.linalg.norm(P1[e[:, 0]] - P1[e[:, 1]], axis=1)
    ok = old > 1e-8
    ratio = np.divide(new, old, out=np.ones_like(old), where=ok)
    mid = 0.5 * (P0[e[:, 0]] + P0[e[:, 1]])
    st = ok & (ratio > 4) & (mid[:, 2] <= RIM)
    hist = {str(lo): [int(((mid[:, 2] >= lo) & (mid[:, 2] < lo + 0.04) & st).sum()), int(((mid[:, 2] >= lo) & (mid[:, 2] < lo + 0.04) & st & (new > 0.012)).sum())] for lo in np.round(np.arange(0.2, 1.02, 0.04), 2)
            if ((mid[:, 2] >= lo) & (mid[:, 2] < lo + 0.04) & st).any()}
    return {"shift_mm_p95_max_by_z_0.04": out, "stretched_gt4x_and_gt12mm_by_z_0.04": hist, "stretched_total": int(st.sum()), "new_gt_12mm": int((st & (new > 0.012)).sum())}


def flatten_view(P0, P1, label, zone=(0.93, 2.0)):
    """the collapsed retained faces of a stage, judged by the corrected guard: how many does the small-fold exemption accept?"""
    a, b = P0[gk], P1[gk]
    oa = np.linalg.norm(np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]), axis=1)
    na = np.linalg.norm(np.cross(b[:, 1] - b[:, 0], b[:, 2] - b[:, 0]), axis=1)
    ok = oa > 1e-12
    col = ok & (np.divide(na, oa, out=np.ones_like(oa), where=ok) < 0.05) & (a.mean(1)[:, 2] <= RIM)
    mv = np.linalg.norm(b - a, axis=2).max(1)
    el = np.linalg.norm(a - np.roll(a, -1, axis=1), axis=2).max(1)
    info = {"stage": label, "collapsed_retained": int(col.sum())}
    if col.any():
        info["vertex_move_mm_p50_p90_max"] = [round(float(np.percentile(mv[col], q)) * 1000, 2) for q in (50, 90, 100)]
        info["longest_edge_mm_p50_max"] = [round(float(np.median(el[col])) * 1000, 2), round(float(el[col].max()) * 1000, 2)]
        info["z_range"] = [round(float(a.mean(1)[col, 2].min()), 3), round(float(a.mean(1)[col, 2].max()), 3)]
    try:
        rr = DIM.require_intact(P0, P1, gk[a.mean(1)[:, 2] <= RIM], stage=label, flatten_zone=zone)
        info["guard"] = {"pass": True, "exempt": rr["flatten_zone_collapsed_faces"], "groups": rr["flatten_zone_groups"]}
    except DIM.DeformationError as exc:
        info["guard"] = {"pass": False, "problems": exc.report["problems"], "exempt": exc.report.get("flatten_zone_collapsed_faces"), "groups": exc.report.get("flatten_zone_groups")}
    return info


def chain(label, pel_fit):
    params = copy.deepcopy(base)
    params.update(dict(z_leg_hi=0.78, z_pel_lo=0.82, leg_fade=(0.70, 0.78), pel_fade=(0.82, 0.90)))
    if pel_fit:
        params["pelvis"]["fit"].update(pel_fit)
    model = PR.build(w[used], bv, parts, params, BF=bf)
    P1 = w.copy(); P1[used] = PR.apply(w[used], model)
    P2, _ = HY.enforce_standoff(P1, bv, bf, h["off_m"], h["z_full"], h["z_zero"], bo=bo, snap=h.get("snap"), eps=h.get("eps", 0.0))
    real = DIM.require_intact
    DIM.require_intact = lambda b_, a_, f_, *, stage, **kw: {"pass": True}
    try:
        P3, _ = EV.cap_outer_standoff(P2, bo, env["knots"], layer_cap=layer, faces=gk)
        SHP.Z_TOL_RAMP = tuple(sc.get("tol_ramp", SHP.Z_TOL_RAMP))
        zs_ = np.round(np.arange(0.24, float(sc["z_out"][1]) + 0.0101, float(ease.get("grid_step_m", 0.002))), 4)
        T_ = SHP.build_targets(zs_, P3, bv, parts, v, lm["z_crotch"], lm["z_cuff"], ease=ease, BF=bf, shell_F=gk)
        P4, si = SHP.shape_to_profile(P3, T_, r["y0"], z_in=tuple(sc.get("z_in", (0.235, 0.25))), z_in_depth=tuple(sc.get("z_in_depth", (0.45, 0.55))), z_out=tuple(sc["z_out"]), ease=ease)
    finally:
        DIM.require_intact = real
    out = {"label": label, "pelvis_fit_window": [params["pelvis"]["fit"]["z_zero"], params["pelvis"]["fit"]["z_full"]],
           "profile_fold_view": flatten_view(w, P1, "profile"), "envelope_fold_view": flatten_view(P2, P3, "envelope"), "silhouette_1": by_z(P3, P4, "silhouette-1")}
    print(json.dumps({k: out[k] for k in ("label", "pelvis_fit_window", "profile_fold_view", "envelope_fold_view")}), flush=True)
    print(json.dumps(out["silhouette_1"]["shift_mm_p95_max_by_z_0.04"]), json.dumps(out["silhouette_1"]["stretched_gt4x_and_gt12mm_by_z_0.04"]), flush=True)
    return out


rep["chains"] = [chain("as run (hug ramp 0.93 -> 0.95)", None), chain("ramp 0.86 -> 0.95", {"z_zero": 0.86, "z_full": 0.95})]
OUT.write_text(json.dumps(rep, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")
print("wrote", OUT)
