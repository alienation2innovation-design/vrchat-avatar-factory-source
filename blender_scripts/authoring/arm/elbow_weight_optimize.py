"""Fit the spatial-support elbow weight law (elbow_common.ramp_weights) per side. READ ONLY (saves nothing).

The law re-splits the UpperArm/LowerArm pair mass inside the elbow band with a smoothstep whose half-width hw(phi)
and centre shift sh(phi) are periodic fields over NBIN angular knots around the limb (phi = 0 is the INNER/anterior
side, pi the outer/posterior). Coordinate descent on the objective

  J = sum over TRAIN poses [ new_pairs + 0.04 length_mm + 1.5 folded + 0.4 max(0, dev_outer_mm - OUTER_FREE)
                             + 30 max(0, 0.12 - min_area_ratio) ]  +  REG * (knot roughness + drift from law start)

TRAIN = authored flex 60/90/120 of the subject side + Unity angle.elbow_60/90/120. VALIDATION (never optimised) =
authored flex 30, Unity elbow_30 and the Unity ladder 15/45/75/105/135. The objective mentions crossings that are NEW
relative to neutral, so pre-existing rest interpenetration is never chased.

    blender -b --factory-startup --python elbow_weight_optimize.py -- --blend X --out DIR [--sweeps 8] [--tag T]
        [--start-hw-in 80 --start-hw-out 40 --start-sh-in -20 --start-sh-out 0] [--outer-free 6] [--reg 0.5]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import elbow_common as C

argv = sys.argv[sys.argv.index("--") + 1:]
A = {argv[i][2:]: argv[i + 1] for i in range(0, len(argv) - 1, 2)}
blend = Path(A["blend"]).resolve()
out = Path(A["out"]).resolve(); out.mkdir(parents=True, exist_ok=True)
TAG = A.get("tag", "fit")
SWEEPS = int(A.get("sweeps", 8))
OUTER_FREE = float(A.get("outer-free", 6.0))
REG = float(A.get("reg", 0.5))
S_HW = (float(A.get("start-hw-in", 80)), float(A.get("start-hw-out", 40)))
S_SH = (float(A.get("start-sh-in", -20)), float(A.get("start-sh-out", 0)))
BUDGET_S = float(A.get("budget-s", 900))
HW_MAX = float(A.get("hw-max", 105))
SH_MIN = float(A.get("sh-min", -80))

LADDER = ("angle.elbow_ladder_15", "angle.elbow_ladder_45", "angle.elbow_ladder_75", "angle.elbow_ladder_105", "angle.elbow_ladder_135")
rig = C.init(blend, LADDER)
POSES = C.POSES
TRAIN_LABELS = ("flex45", "flex60", "flex75", "flex90", "flex105", "flex120", "angle.elbow_60", "angle.elbow_90", "angle.elbow_120")
VALID_LABELS = ("flex30", "angle.elbow_30") + LADDER


def pose_list(side, labels):
    res = []
    for fam, label, subj, mats in POSES:
        if subj is not None and subj != side:
            continue
        if label.split(".")[0] in labels or label in labels:
            res.append((label, mats))
    return res


def base_pos(side, mats):
    vs = C.ROI[side]["vset"]
    Pb = rig.rest.copy(); Pb[vs] = rig.skin(rig.W0, mats, vs)
    return Pb


def eval_params(side, hw, sh, plist, bases):
    W, _ = C.ramp_weights(side, hw, sh)
    vs = C.ROI[side]["vset"]
    rows = []
    for (label, mats), Pb in zip(plist, bases):
        P = rig.rest.copy(); P[vs] = rig.skin(W, mats, vs)
        rows.append((label, C.metrics(side, P, Pb)))
    return rows


def J(rows):
    tot = 0.0
    for _, m in rows:
        tot += m["seam"] + 0.5 * m["mixed"] + 0.15 * m["contact"] + 0.04 * m["length_mm"] + 1.5 * m["folded"] + 0.4 * max(0.0, m["dev_outer_mm"] - OUTER_FREE) \
            + 30.0 * max(0.0, 0.12 - m["min_area_ratio"])
    return tot


def reg(hw, sh, hw0, sh0):
    r = np.abs(np.diff(np.append(hw, hw[0]))).sum() * 0.05 + np.abs(np.diff(np.append(sh, sh[0]))).sum() * 0.05
    r += np.abs(hw - hw0).sum() * 0.03 + np.abs(sh - sh0).sum() * 0.03
    return REG * r


result = {"schema": "af-elbow-weight-fit/1", "tag": TAG, "blend": str(blend), "nbin": C.NBIN, "outer_free_mm": OUTER_FREE, "reg": REG, "sides": {}}
t_start = time.time()
for side in ("Left", "Right"):
    tr = pose_list(side, TRAIN_LABELS); va = pose_list(side, VALID_LABELS)
    trb = [base_pos(side, m) for _, m in tr]; vab = [base_pos(side, m) for _, m in va]
    knots = np.arange(C.NBIN) * 2 * np.pi / C.NBIN
    wgt = 0.5 * (1 + np.cos(knots))                    # 1 inner (phi 0), 0 outer (phi pi)
    hw0 = S_HW[1] + (S_HW[0] - S_HW[1]) * wgt
    sh0 = S_SH[1] + (S_SH[0] - S_SH[1]) * wgt
    hw, sh = hw0.copy(), sh0.copy()
    base_rows = eval_params_base = None
    # baseline (original weights) for reference
    vs = C.ROI[side]["vset"]
    base_metrics = []
    for (label, mats), Pb in zip(tr + va, trb + vab):
        base_metrics.append((label, C.metrics(side, Pb, Pb)))
    cur = J(eval_params(side, hw, sh, tr, trb)) + reg(hw, sh, hw0, sh0)
    print(side, "start J %.1f (baseline train J %.1f)" % (cur, J(base_metrics[:len(tr)])), flush=True)
    step_hw, step_sh = 16.0, 16.0
    hist = []
    for sweep in range(SWEEPS):
        improved = False
        for k in range(C.NBIN):
            for which in ("hw", "sh"):
                arr = hw if which == "hw" else sh
                st = step_hw if which == "hw" else step_sh
                for sgn in (+1, -1):
                    trial = arr.copy(); trial[k] += sgn * st
                    if which == "hw":
                        trial[k] = min(max(trial[k], 12.0), HW_MAX)
                        h2, s2 = trial, sh
                    else:
                        trial[k] = min(max(trial[k], SH_MIN), 40.0)
                        h2, s2 = hw, trial
                    j = J(eval_params(side, h2, s2, tr, trb)) + reg(h2, s2, hw0, sh0)
                    if j < cur - 1e-9:
                        cur = j; arr[:] = trial; improved = True
                        break
            if time.time() - t_start > BUDGET_S:
                break
        hist.append(round(cur, 2))
        print(side, "sweep", sweep, "J %.2f" % cur, "step", step_hw, "hw", np.round(hw, 0).tolist(), "sh", np.round(sh, 0).tolist(), "t=%.0fs" % (time.time() - t_start), flush=True)
        if not improved:
            step_hw /= 2; step_sh /= 2
            if step_hw < 2.0:
                break
        if time.time() - t_start > BUDGET_S:
            print("budget reached"); break
    final_tr = eval_params(side, hw, sh, tr, trb)
    final_va = eval_params(side, hw, sh, va, vab)
    result["sides"][side] = dict(hw_knots=[round(float(x), 2) for x in hw], sh_knots=[round(float(x), 2) for x in sh],
                                 hw_start=[round(float(x), 2) for x in hw0], sh_start=[round(float(x), 2) for x in sh0],
                                 J_history=hist,
                                 baseline=[{"pose": l, **m} for l, m in base_metrics],
                                 train=[{"pose": l, **m} for l, m in final_tr], validation=[{"pose": l, **m} for l, m in final_va])
    for l, m in final_tr + final_va:
        b = dict(base_metrics)[l]
        print("  %-26s seam/mixed/contact %2d/%2d/%2d -> %2d/%2d/%2d  pairs %3d -> %3d  len %6.1f -> %6.1f  fold %2d -> %2d  minA %.3f -> %.3f  dev_outer %.1f dev_all %.1f" %
              (l, b["seam"], b["mixed"], b["contact"], m["seam"], m["mixed"], m["contact"], b["new_pairs"], m["new_pairs"], b["length_mm"], m["length_mm"], b["folded"], m["folded"], b["min_area_ratio"], m["min_area_ratio"], m["dev_outer_mm"], m["dev_all_mm"]), flush=True)
(out / ("weight_fit_%s.json" % TAG)).write_text(json.dumps(result, indent=1), encoding="utf-8")
print("<<<FIT_OK>>>")
