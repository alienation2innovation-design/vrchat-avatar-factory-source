"""H1 diagnosis step 1: where do the boundary normal-jump pairs come from?  Reads the preserved H1 candidate captures (reuse by path/sha), the frozen source captures and masks.  Host only."""
import json, sys, numpy as np
WT = r"C:\Projects\vrchat-avatar-factory\worktrees\relay-fix-b"
sys.path.insert(0, WT)
from factory.qa import face_fidelity as FF
from tools import relay_fidelity_calibrate as C
SP = r"C:\Users\developer\AppData\Local\Temp\claude\C--Projects-vrchat-avatar-factory\75ee7040-6e51-43b5-b2bc-238ecfb61c7d\scratchpad"
R = r"C:\Projects\vrchat-avatar-factory"
D = R + r"\builds\_work\relay-v1\eye-topology-20261007T145716Z"
OUT = SP + r"\wb-out"
H1 = OUT + r"\calibration\synthetic-control\REFERENCE_interface_reconstruction"
ctx, built, prop = C.real_context(WT, R + r"\builds\_vault\generation\meshy\01a1027c-a3c7-727e-bb6a-4287a3b87bbe\model.glb", D + r"\repaired-working-mesh.glb", D + r"\eye-topology.json",
                                  WT + r"\docs\afgen\relay-baseline\registration-record-proposal.json", WT + r"\docs\afgen\relay-baseline\operational-contract-proposal.json", cache_dir=OUT)
src = C.Source(ctx, WT, OUT)
res = {}
for c in ctx.cams:
    n = c["name"]; cam = ctx.norm[n]
    cand, _ = FF.read_fcap(H1 + rf"\geo\{n}.cand.fcap")
    s, _ = FF.read_fcap(src.dir / src.geo_img[n]["file"])
    m = np.asarray(ctx.masks[n], bool)
    cs, cc = ~np.isnan(s["depth"]), ~np.isnan(cand["depth"]); joint = cs & cc
    ls = cam["length_scale"]
    pairs = []
    for a, b in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1, :], np.s_[1:, :])):
        diff = (m[a] != m[b]) & joint[a] & joint[b]
        ys, xs = np.nonzero(diff)
        oa = (ys + (a[0].start or 0), xs + (a[1].start or 0)); ob = (ys + (b[0].start or 0), xs + (b[1].start or 0))
        # make 'inside' the mask-side pixel and 'outside' the other
        ina = m[oa]
        i_in = (np.where(ina, oa[0], ob[0]), np.where(ina, oa[1], ob[1])); i_out = (np.where(ina, ob[0], oa[0]), np.where(ina, ob[1], oa[1]))
        ja = FF._angle_deg(cand["normal"][oa].astype(float), cand["normal"][ob].astype(float)); sa = FF._angle_deg(s["normal"][oa].astype(float), s["normal"][ob].astype(float))
        ex = np.maximum(0, ja - sa)
        sgn_c = (cand["depth"][i_in].astype(float) - cand["depth"][i_out].astype(float)) / ls
        dstep_c = np.abs(sgn_c)
        dstep_s = np.abs(s["depth"][i_in].astype(float) - s["depth"][i_out].astype(float)) / ls
        # view-axis: camera looks along -z? use depth only; front/back facing by sign of the normal's component toward the camera (cam dir from the capture pair of the source)
        pairs.append(np.stack([ex, ja, sa, dstep_c, dstep_s, i_in[0], i_in[1], i_out[0], i_out[1], sgn_c], 1))
    P = np.concatenate(pairs)
    ex = P[:, 0]; p99 = np.percentile(ex, 99); top = ex >= p99
    big = ex > 60
    res[n] = {"pairs": int(len(P)), "excess_p50": round(float(np.percentile(ex, 50)), 2), "excess_p90": round(float(np.percentile(ex, 90)), 2), "excess_p99": round(float(p99), 2),
              "frac_excess_gt60": round(float(big.mean()), 3), "frac_excess_gt20": round(float((ex > 20).mean()), 3),
              "cand_depth_step_norm_p50_all": round(float(np.median(P[:, 3])), 5), "src_depth_step_norm_p50_all": round(float(np.median(P[:, 4])), 5),
              "cand_depth_step_norm_p50_top1pct": round(float(np.median(P[top, 3])), 5), "src_depth_step_norm_p50_top1pct": round(float(np.median(P[top, 4])), 5),
              "frac_pairs_with_cand_depth_step_gt_0.01_among_gt60": round(float((P[big, 3] > 0.01).mean()) if big.any() else 0, 3),
              "frac_pairs_with_cand_depth_step_gt_0.01_among_le20": round(float((P[ex <= 20, 3] > 0.01).mean()), 3),
              "cliff_pairs_gt60": int(big.sum()), "cliff_inside_mask_pixel_behind_outside_fraction": round(float((P[big, 9] > 0).mean()) if big.any() else 0, 3), "cliff_median_depth_step_mm": round(float(np.median(P[big, 3])) * ls * 1000, 1) if big.any() else 0,
              "top1pct_centroid_px": [round(float(P[top, 5].mean())), round(float(P[top, 6].mean()))], "image_px": [cam["H"], cam["W"]]}
    # also: the candidate-only normals inside the mask vs outside near the boundary: face-away test (normal z component sign in view); store sign stats
    print(n, json.dumps(res[n]), flush=True)
json.dump(res, open(WT + r"\docs\afgen\relay-false-green\h1-diagnosis\boundary.json", "w"), indent=1)
