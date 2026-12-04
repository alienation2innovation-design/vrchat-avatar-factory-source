"""supersedes: blender_scripts/authoring/lb_rig/g2_weights.py for the ARM region only, as a PORT of the last worn candidate (7f33522a3c39) rather than a re-derivation: its weights are carried onto the new body along LIMB COORDINATES.
(Blender's Data Transfer needs the two bodies in one frame; they are not: the worn shell is a clothed Meshy body with a different pose/proportions, so each new-body point is registered to the worn body through the shoulder-elbow-wrist chains
-- same fraction along the same segment, the offset from the segment axis carried over rotated onto the worn segment axis -- and takes the weights of the nearest worn vertex.)
    python -m tools.phase.a0_port_weights <worn.npz> <new_dump.npz> <joints.json> <out.npz>"""
import json
import sys

import numpy as np
from scipy.spatial import cKDTree


def seg_frame(a, b):
    d = b - a
    L = np.linalg.norm(d)
    return d / L, L


def rot_between(u, v):
    c = np.cross(u, v)
    s, k = np.linalg.norm(c), float(u @ v)
    if s < 1e-9:
        return np.eye(3)
    K = np.array([[0, -c[2], c[1]], [c[2], 0, -c[0]], [-c[1], c[0], 0]]) / s
    return np.eye(3) + K * s + K @ K * (1 - k)


def register(p, chain_new, chain_worn):
    """Map points p (n,3) from the new body into the worn body through the S-E-W chains."""
    out = np.zeros_like(p)
    t_all = np.zeros(len(p))
    dist = np.zeros(len(p))
    S, E, W = chain_new
    S2, E2, W2 = chain_worn
    for (a, b, a2, b2, first) in ((S, E, S2, E2, True), (E, W, E2, W2, False)):
        pass
    u1, L1 = seg_frame(S, E)
    u2, L2 = seg_frame(E, W)
    w1, M1 = seg_frame(S2, E2)
    w2, M2 = seg_frame(E2, W2)
    R1, R2 = rot_between(u1, w1), rot_between(u2, w2)
    s1 = ((p - S) @ u1) / L1                       # fraction along segment 1 (extrapolated below 0)
    s2 = ((p - E) @ u2) / L2
    use1 = s1 < 1.0
    for i in range(len(p)):
        if use1[i]:
            t = s1[i]
            line = S + u1 * (t * L1)
            off = p[i] - line
            out[i] = S2 + w1 * (t * M1) + R1 @ off
            t_all[i] = t * 0.5
        else:
            t = min(s2[i], 1.2)
            line = E + u2 * (t * L2)
            off = p[i] - line
            out[i] = E2 + w2 * (t * M2) + R2 @ off
            t_all[i] = 0.5 + 0.5 * min(t, 1.0)
        dist[i] = np.linalg.norm(p[i] - line)
    return out, t_all, dist


def main(worn_npz, new_npz, joints_json, out_npz):
    w = np.load(worn_npz)
    n = np.load(new_npz)
    J = json.load(open(joints_json))["joints"]
    wn = [str(x) for x in w["names"]]
    wheads = dict(zip([str(x) for x in w["bone_names"]], w["bone_heads"]))
    V = n["V"].astype(float)
    parts = [str(x) for x in n["parts"]]
    pm = n["part_mask"]
    tree = cKDTree(w["V"])
    new_names = None
    res_ids, res_fac, res_rows = [], [], []
    taken = np.zeros(len(V), bool)
    for side, sgn in (("Left", 1), ("Right", -1)):
        chain_new = [np.array(J[f"{side}UpperArm"]), np.array(J[f"{side}LowerArm"]), np.array(J[f"{side}Hand"])]
        chain_worn = [np.array(wheads[f"{side}UpperArm"]), np.array(wheads[f"{side}LowerArm"]), np.array(wheads[f"{side}Hand"])]
        hand_part = parts.index(f"hand-{side.lower()}")
        in_hand = pm[:, hand_part]
        # region: within 0.12 of the arm polyline, or the shoulder zone (torso / neck-shoulders / upper-arms within 0.16 of the shoulder joint, same side)
        pt, tt, dd = register(V, chain_new, chain_worn)
        same = (np.sign(V[:, 0]) == sgn) | (np.abs(V[:, 0]) < 0.02)
        dS = np.linalg.norm(V - chain_new[0], axis=1)
        arm_zone = (dd < 0.15) & (tt > 0.04) & ~in_hand & same
        sh_zone = (dS < 0.16) & same & ~in_hand & (pm[:, [parts.index(p) for p in ("torso", "neck-shoulders", "upper-arms")]].any(axis=1))
        sel = (arm_zone | sh_zone) & ~taken
        sm = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
        f_arm = 1.0 - sm((dd - 0.085) / 0.065) * (tt > 0)          # smooth radial falloff away from the arm axis (a sharp edge at 0.12 m left a notch in the shoulder raise)
        f_sh = 1.0 - sm((dS - 0.10) / 0.06)
        fac = np.where(arm_zone & sh_zone, np.maximum(f_arm, f_sh), np.where(arm_zone, f_arm, f_sh))
        ids = np.flatnonzero(sel)
        _, nn = tree.query(pt[ids])
        taken[ids] = True
        res_ids.append(ids)
        res_fac.append(fac[ids])
        res_rows.append(w["W"][nn])
    ids = np.concatenate(res_ids)
    fac = np.concatenate(res_fac)
    rows = np.vstack(res_rows)
    np.savez(out_npz, ids=ids, factor=fac, rows=rows, names=np.array(wn))
    print("ported vertices", len(ids), "of", len(V), "mean factor", float(fac.mean()))


if __name__ == "__main__":
    main(*sys.argv[1:5])
