"""Arm candidate lineage A, OFFLINE: a CHEST HELPER BONE per side for the cross-body reach (hypothesis H1).

Diagnosis (round 4): the upper arm enters the chest when it swings across the body because the chest skin cannot give way; letting the chest follow the arm's WHOLE
rotation fixes that and drags the chest in raises.  H1: the chest near the armpit follows ONLY the arm's swing about the vertical axis (the cross-body component), not its
elevation.  That needs something a skin weight alone cannot do, so it is given its own bone: `<Side>ChestHelper`, child of the chest, pivot at the shoulder joint, pointing
straight up, rotated at run time about its own long axis by a fraction of the upper arm's swing about the vertical.  The bone and its weights export like any other; the
rule that turns it is one rotation constraint (see h01 / the plan), which must be recreated and proven in the runtime.

Weights: the chest's share for the helper is what the rejected chest-follow trial gave to the ARM: f**gamma - f, taken from the torso bones in proportion, on skin that
the torso still mostly carries.  Nothing else changes: joints, arm weights, hands, forearm, garments.
Usage: python -B a12_helper.py <design full npz in> <out tag> [gamma=0.5] [limit_mm=215]"""
import json
import sys

import numpy as np

import arm_common as C

SRC, TAG = sys.argv[1], sys.argv[2]
GAMMA = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
Z = dict(np.load(C.OUT / SRC, allow_pickle=True))
names = [str(n) for n in Z["bone_names"]]
W = Z["body_W_new"].astype(np.float64)
V = Z["body_new"].astype(float)
rep = {"schema": "lead-arm-candidate-chest-helper/1", "source_design": SRC, "tag": TAG, "gamma": GAMMA, "sides": {}}
new_names = names + ["LeftChestHelper", "RightChestHelper"]
Wn = np.concatenate([W, np.zeros((len(W), 2))], 1)
for k, (side, sg) in enumerate((("Left", 1.0), ("Right", -1.0))):
    f = np.clip(Z["%s_f_arm" % side].astype(float), 0, 1)
    chain = [i for i, n in enumerate(names) if n.startswith(side) and any(t in n for t in ("UpperArm", "LowerArm", "Hand", "Thumb", "Index", "Middle", "Ring", "Little"))]
    torso = [i for i in range(len(names)) if i not in chain and not names[i].startswith("Right" if side == "Left" else "Left")] 
    arm_now = W[:, chain].sum(1)
    extra = np.where((f > 1e-4) & (f < 0.999) & (sg * V[:, 0] > 0), f ** GAMMA - f, 0.0)
    tors = Wn[:, torso]; ts = tors.sum(1)                              # the running matrix: the two sides share the central torso bones
    extra = np.minimum(extra, ts * 0.98)                                 # only what the torso bones hold can be handed over
    scale = np.where(ts > 1e-9, (ts - extra) / np.maximum(ts, 1e-9), 1.0)
    Wn[:, torso] = tors * scale[:, None]
    Wn[:, len(names) + k] = extra
    J = Z["%s_new_UpperArm" % side]
    Z["%s_helper_head" % side] = J
    sel = extra > 1e-4
    rep["sides"][side] = {"helper_bone": side + "ChestHelper", "parent": "UpperChest", "head_m (the shoulder joint)": [round(float(x), 4) for x in J], "points": "straight up (its long axis is the vertical)",
                          "vertices_with_helper_weight": int(sel.sum()), "max_helper_weight": round(float(extra.max()), 3), "mean_helper_weight_where_present": round(float(extra[sel].mean()), 3),
                          "farthest_from_the_joint_mm": round(float(np.linalg.norm(V[sel] - J, axis=1).max()) * 1000, 1), "arm_chain_weight_changed": bool(np.abs(Wn[:, chain] - W[:, chain]).max() > 0)}
rep["row_sum_min_max"] = [round(float(Wn.sum(1).min()), 4), round(float(Wn.sum(1).max()), 4)]
assert abs(Wn.sum(1) - W.sum(1)).max() < 1e-6, "weights must stay normalised"
Z["body_W_new"] = Wn.astype(np.float32)
Z["body_W_old"] = np.concatenate([Z["body_W_old"], np.zeros((len(W), 2), np.float32)], 1)
for g in ("garments_W_old", "garments_W_new"):
    Z[g] = np.concatenate([Z[g], np.zeros((len(Z[g]), 2), np.float32)], 1)
Z["bone_names"] = np.array(new_names)
out = C.OUT / ("design_%s_full.npz" % TAG)
assert not out.exists(), "a design file is written once"
np.savez_compressed(out, **Z)
(C.OUT / ("design_%s_helper.json" % TAG)).write_text(json.dumps(rep, indent=1))
print(json.dumps(rep, indent=1))
