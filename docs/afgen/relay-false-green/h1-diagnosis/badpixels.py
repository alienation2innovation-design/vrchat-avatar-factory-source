"""H1 diagnosis step 4: what ARE the >30 degree normal-error pixels outside the mask?  Angle histogram (flipped vs oblique), candidate-vs-source depth difference at those pixels (same surface or a
different layer), triangle position relative to the eye (eye-frame mm), and the same split for the depth_defect pixels (|depth diff| > 0.0015 length-scale).  Setup is attribute.py's."""
import json, sys, numpy as np
_src = open(r"C:\Projects\vrchat-avatar-factory\worktrees\relay-fix-b\docs\afgen\relay-false-green\h1-diagnosis\attribute.py", encoding="utf-8").read()
exec(_src.split('res = {"tri_class_share_all"')[0])
EYEF = json.load(open(WT + r"\docs\afgen\relay-baseline\derived-cameras-proposal.json"))["eyes"]
out = {}


def eyeframe(p):
    best = None
    for side, e in EYEF.items():
        c = np.array(e["centre_source_m"]); f = np.array(e["forward"]); u = np.array(e["up"]); rgt = np.cross(u, f)
        d = p - c
        v = np.array([d @ rgt, d @ u, d @ f]) * 1000
        if best is None or np.linalg.norm(v) < np.linalg.norm(best[1]):
            best = (side, v)
    return best


for c in ctx.cams:
    n = c["name"]; cam = ctx.norm[n]
    r = FF.rasterize(hyb, cam)
    carr = {"depth": r["depth"], "normal": r["normal"]}
    s, _ = FF.read_fcap(src.dir / src.geo_img[n]["file"])
    mk = np.asarray(ctx.masks[n], bool)
    joint = ~np.isnan(s["depth"]) & ~np.isnan(carr["depth"]); pop = joint & ~mk
    ang = np.zeros(joint.shape); ang[pop] = FF._angle_deg(carr["normal"][pop].astype(float), s["normal"][pop].astype(float))
    dd = np.zeros(joint.shape); dd[pop] = (carr["depth"][pop].astype(float) - s["depth"][pop].astype(float)) / cam["length_scale"]
    bad = pop & (ang > 30)
    a = ang[bad]; d = dd[bad]; t = r["tri"][bad]
    o = {"bad_px": int(bad.sum()), "angle_hist": {"30-60": round(float(((a >= 30) & (a < 60)).mean()), 3), "60-120": round(float(((a >= 60) & (a < 120)).mean()), 3), "120-180": round(float((a >= 120).mean()), 3)},
         "depth_diff_norm_abs_median": round(float(np.median(np.abs(d))), 5), "frac_same_surface_depth_lt_0.0015": round(float((np.abs(d) < 0.0015).mean()), 3),
         "frac_candidate_behind_source_gt_0.0015": round(float((d > 0.0015).mean()), 3), "frac_candidate_in_front_lt_-0.0015": round(float((d < -0.0015).mean()), 3)}
    ut = np.unique(t)
    arr = np.array([eyeframe(cen[i])[1] for i in ut[:3000]])
    nd = np.linalg.norm(arr, axis=1)
    o["bad_tri_eyeframe_dist_mm_p10_p50_p90"] = [round(float(np.percentile(nd, q)), 1) for q in (10, 50, 90)]
    o["bad_tri_forward_mm_p10_p50_p90"] = [round(float(np.percentile(arr[:, 2], q)), 1) for q in (10, 50, 90)]
    dv = np.asarray(c["target"], float) - np.asarray(c["position"], float); dv /= np.linalg.norm(dv)
    o["bad_tri_backfacing_fraction"] = round(float(((gn[ut] @ dv) > 0).mean()), 3)
    o["bad_tri_reversed_fraction"] = round(float(rev[ut].mean()), 3)
    o["bad_tri_group_eye_patch_fraction"] = round(float((fm[ut] == 1).mean()), 3)
    o["bad_tri_maxedge_mm_median"] = round(float(np.median(maxedge[ut])), 1)
    dbad = pop & (np.abs(dd) > 0.0015)
    o["depth_defect_px_frac"] = round(float(dbad.sum() / pop.sum()), 4)
    td = np.unique(r["tri"][dbad])
    o["depth_defect_tri_class"] = {k: round(v, 3) for k, v in cls(td).items()}
    o["depth_defect_sign"] = {"candidate_behind": round(float((dd[dbad] > 0).mean()), 3), "candidate_in_front": round(float((dd[dbad] < 0).mean()), 3), "median_abs_norm": round(float(np.median(np.abs(dd[dbad]))), 4)}
    out[n] = o
    print(n, json.dumps(o), flush=True)
json.dump(out, open(WT + r"\docs\afgen\relay-false-green\h1-diagnosis\badpixels.json", "w"), indent=1)
