"""Connected-arm diagnosis of z4m, BOTH arms, from the rest surface (offline; the archived arrays of blend 2039ce4a).  The rig is used only to pick which vertices belong
to an arm (skin weights); every landmark below is found on the surface and the rig joints are compared AFTERWARDS.  Nothing is mirrored from one side to the other.
Writes d02_connected_arm.json."""
import json

import numpy as np

import arm_common as C

V, T, W, names = C.load()
P = C.P
ix = {n: i for i, n in enumerate(names)}
unit = lambda v: v / np.linalg.norm(v)
S = json.loads((C.DIAG / "shoulder_anatomy_z4m.json").read_text())["sides"]
RIG_L = json.loads((C.DIAG / "setup.json").read_text())["rest_joints_m"]["z4m"]


def bone_centroid(n):
    w = W[:, ix[n]]
    return (V * w[:, None]).sum(0) / w.sum()


def section(pts_axis_origin, a, s_m, radius=0.12):
    """unique mesh-edge crossings of the plane at s_m along axis a through origin, within `radius` of the axis: (points, perimeter, width, depth, centre)"""
    o = pts_axis_origin
    d = (V - o) @ a - s_m
    e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    e = np.unique(np.sort(e, 1), axis=0)
    m = (d[e[:, 0]] * d[e[:, 1]]) < 0
    e = e[m]
    t = d[e[:, 0]] / (d[e[:, 0]] - d[e[:, 1]])
    q = V[e[:, 0]] + (V[e[:, 1]] - V[e[:, 0]]) * t[:, None]
    axis_pt = o + a * s_m
    r = np.linalg.norm(q - axis_pt, axis=1)
    q = q[r < radius]
    if len(q) < 12:
        return None
    c = q.mean(0)
    # in-plane frame
    u = unit(np.cross(a, [0, 1, 0]) if abs(a[1]) < 0.9 else np.cross(a, [1, 0, 0])); v = np.cross(a, u)
    x, y = (q - c) @ u, (q - c) @ v
    th = np.arctan2(y, x); o_ = np.argsort(th)
    poly = np.stack([x[o_], y[o_]], 1)
    per = float(np.linalg.norm(np.diff(np.vstack([poly, poly[:1]]), axis=0), axis=1).sum())
    cov = np.cov(np.stack([x, y]))
    ev, evec = np.linalg.eigh(cov)
    major = evec[:, -1]
    wd = float(np.ptp(poly @ major)); dp = float(np.ptp(poly @ evec[:, 0]))
    return {"c": c, "perimeter": per, "width": wd, "depth": dp, "major3": u * major[0] + v * major[1], "n": len(q)}


def fit_line(pts):
    c = pts.mean(0)
    _u, _s, vt = np.linalg.svd(pts - c)
    return c, vt[0]


def closest_between(c1, d1, c2, d2):
    n = np.cross(d1, d2)
    t1 = np.cross(c2 - c1, d2) @ n / (n @ n); t2 = np.cross(c2 - c1, d1) @ n / (n @ n)
    p1, p2 = c1 + d1 * t1, c2 + d2 * t2
    return (p1 + p2) / 2, float(np.linalg.norm(p1 - p2))


out = {"schema": "lead-connected-arm-diagnosis/1", "candidate_sha256": C.CAND, "frame": "metres; Z up, the avatar faces -Y, anatomical left +X", "method": "rest surface; rig used only to select arm vertices; each side on its own",
       "body": {"height_top_m": float(V[:, 2].max()), "note": "top of the ears"}, "sides": {}}
# body levels from the surface (midline sections)
torso = np.abs(V[:, 0]) < 0.02
out["body"]["crotch_z_m"] = round(float(V[(np.abs(V[:, 0]) < 0.012) & (V[:, 2] < 1.0) & (V[:, 2] > 0.5) & (np.abs(V[:, 1]) < 0.06)][:, 2].min()), 4)
for side, sg in (("Left", 1.0), ("Right", -1.0)):
    arm_b = [n for n in names if n.startswith(side) and any(k in n for k in ("UpperArm", "LowerArm", "Hand", "Thumb", "Index", "Middle", "Ring", "Little"))]
    hand_b = [n for n in arm_b if "Arm" not in n]
    wa = W[:, [ix[n] for n in arm_b]].sum(1)
    sh = S[side]
    shaft_c, shaft_d = np.array(sh["shaft"]["point_m"]), unit(np.array(sh["shaft"]["dir"]))          # upper-arm shaft axis found on the surface on 2026-11-12 (nine mid-shaft sections)
    # forearm shaft: centroids of sections between the (provisional) elbow and wrist, found by walking a provisional axis from the upper-arm shaft end toward the hand centroid
    hand_c = (V * W[:, [ix[n] for n in hand_b]].sum(1)[:, None]).sum(0) / W[:, [ix[n] for n in hand_b]].sum()
    mid_tip = V[np.argmax(W[:, ix[side + "MiddleDistal"]] * ((V - hand_c) @ unit(hand_c - shaft_c)))]
    # provisional forearm axis: from the point on the shaft axis nearest the lower-arm weighted centroid toward the hand centroid
    low_c = bone_centroid(side + "LowerArm")
    a0 = unit(hand_c - low_c)
    cents = []
    for s in np.arange(-0.10, 0.10, 0.01):
        sec = section(low_c, a0, float(s), 0.11)
        if sec:
            cents.append(sec["c"])
    fc, fd = fit_line(np.array(cents))
    fd = fd if fd @ a0 > 0 else -fd
    elbow_c, gap = closest_between(shaft_c, shaft_d, fc, fd)                                         # where the two shaft axes meet: the surface's own elbow centre
    bend = float(np.degrees(np.arccos(np.clip(shaft_d @ fd, -1, 1))))
    # profile along the forearm axis from the elbow centre to the fingertips
    prof = []
    for s in np.arange(-0.06, 0.52, 0.005):
        sec = section(elbow_c, fd, float(s), 0.14)
        if sec:
            prof.append((float(s), sec))
    ss = np.array([p[0] for p in prof]); per = np.array([p[1]["perimeter"] for p in prof]); wid = np.array([p[1]["width"] for p in prof]); dep = np.array([p[1]["depth"] for p in prof])
    # wrist candidates: girth minimum between the forearm's fullest section and the hand's widest
    i_full = int(np.argmax(np.where((ss > 0.0) & (ss < 0.12), per, 0)))
    i_hand = int(np.argmax(np.where(ss > 0.2, wid, 0)))
    i_min = i_full + int(np.argmin(per[i_full:i_hand + 1]))
    tip_s = float((mid_tip - elbow_c) @ fd)
    knuckle = bone_centroid(side + "MiddleProximal")
    # olecranon: the surface point farthest out on the convex side of the bend
    convex = unit(-(fd - shaft_d))
    near = (np.linalg.norm(V - elbow_c, axis=1) < 0.09) & (wa > 0.5)
    ole = V[np.where(near)[0][np.argmax((V[near] - elbow_c) @ convex)]]
    crease = V[np.where(near)[0][np.argmin((V[near] - elbow_c) @ convex)]]
    # shoulder: surface-inferred region midpoint (2026-11-12) and cap; upper-arm length along its own shaft
    reg = np.array(sh["proposed_region"]["midpoint_m"]); cap = np.array(sh["landmarks_m"]["CAP prominence"]); axil = np.array(sh["landmarks_m"]["AXILLA apex"])
    up_len_region = float((elbow_c - reg) @ shaft_d); up_len_axilla = float((elbow_c - axil) @ shaft_d)
    rig = {}
    if side == "Left":
        rig = {k: RIG_L[k] for k in ("LeftShoulder", "LeftUpperArm", "LeftLowerArm", "LeftHand")}
    else:
        rig = {"note": "right-side joints are not in the archived setup; they are read from the Blender file in the candidate session"}
    row = {
        "upper_arm_shaft": {"point_m": shaft_c.round(4).tolist(), "dir": shaft_d.round(4).tolist(), "equivalent_radius_mm": sh["shaft"]["equivalent_radius_mm"]},
        "forearm_shaft": {"point_m": fc.round(4).tolist(), "dir": fd.round(4).tolist()},
        "surface_elbow_centre_m": elbow_c.round(4).tolist(), "shaft_axes_miss_by_mm": round(gap * 1000, 1), "rest_bend_deg": round(bend, 1),
        "olecranon_point_m": ole.round(4).tolist(), "front_crease_point_m": crease.round(4).tolist(),
        "shoulder_region_midpoint_m (inferred 2026-11-12)": reg.round(4).tolist(), "cap_prominence_m": cap.round(4).tolist(), "axilla_apex_m": axil.round(4).tolist(),
        "lengths_mm": {"upper_arm_shoulder_region_to_elbow": round(up_len_region * 1000, 1), "upper_arm_axilla_to_elbow": round(up_len_axilla * 1000, 1),
                       "forearm_elbow_to_girth_minimum": round(float(ss[i_min]) * 1000, 1), "elbow_to_knuckle_centre": round(float((knuckle - elbow_c) @ fd) * 1000, 1),
                       "elbow_to_middle_fingertip": round(tip_s * 1000, 1), "hand_girth_minimum_to_fingertip": round((tip_s - float(ss[i_min])) * 1000, 1)},
        "girth_minimum": {"s_from_elbow_mm": round(float(ss[i_min]) * 1000, 1), "perimeter_mm": round(float(per[i_min]) * 1000, 1), "width_mm": round(float(wid[i_min]) * 1000, 1), "depth_mm": round(float(dep[i_min]) * 1000, 1)},
        "forearm_fullest": {"s_from_elbow_mm": round(float(ss[i_full]) * 1000, 1), "perimeter_mm": round(float(per[i_full]) * 1000, 1), "width_mm": round(float(wid[i_full]) * 1000, 1), "depth_mm": round(float(dep[i_full]) * 1000, 1)},
        "hand_widest": {"s_from_elbow_mm": round(float(ss[i_hand]) * 1000, 1), "width_mm": round(float(wid[i_hand]) * 1000, 1)},
        "profile_every_10mm": [{"s_mm": round(float(s) * 1000), "perimeter_mm": round(float(p) * 1000, 1), "width_mm": round(float(w_) * 1000, 1), "depth_mm": round(float(d_) * 1000, 1)}
                               for s, p, w_, d_ in zip(ss[::2], per[::2], wid[::2], dep[::2])],
        "existing_rig_compared_afterwards": rig}
    if side == "Left":
        E, Wj, U = np.array(RIG_L["LeftLowerArm"]), np.array(RIG_L["LeftHand"]), np.array(RIG_L["LeftUpperArm"])
        row["rig_vs_surface"] = {
            "elbow_joint_to_surface_elbow_centre_mm": round(float(np.linalg.norm(E - elbow_c)) * 1000, 1),
            "elbow_joint_along_forearm_axis_mm (+ = toward the hand)": round(float((E - elbow_c) @ fd) * 1000, 1),
            "elbow_joint_off_forearm_axis_mm": round(float(np.linalg.norm((E - elbow_c) - fd * ((E - elbow_c) @ fd))) * 1000, 1),
            "wrist_joint_s_from_surface_elbow_mm": round(float((Wj - elbow_c) @ fd) * 1000, 1),
            "wrist_joint_to_girth_minimum_mm (+ = the minimum is beyond the joint)": round((float(ss[i_min]) - float((Wj - elbow_c) @ fd)) * 1000, 1),
            "upper_arm_joint_to_shoulder_region_mm": round(float(np.linalg.norm(U - reg)) * 1000, 1),
            "rig_lengths_mm": {"upper_arm": round(float(np.linalg.norm(E - U)) * 1000, 1), "forearm": round(float(np.linalg.norm(Wj - E)) * 1000, 1)}}
    out["sides"][side] = row
    print(side, json.dumps({k: row[k] for k in ("surface_elbow_centre_m", "shaft_axes_miss_by_mm", "rest_bend_deg", "lengths_mm", "girth_minimum", "forearm_fullest", "hand_widest")}, indent=0))
    if side == "Left":
        print(json.dumps(row["rig_vs_surface"], indent=0))
    print("profile s_mm: perimeter width depth")
    for r_ in row["profile_every_10mm"]:
        print("  %4d  %6.1f %6.1f %6.1f" % (r_["s_mm"], r_["perimeter_mm"], r_["width_mm"], r_["depth_mm"]))
(C.OUT / "d02_connected_arm.json").write_text(json.dumps(out, indent=1))
