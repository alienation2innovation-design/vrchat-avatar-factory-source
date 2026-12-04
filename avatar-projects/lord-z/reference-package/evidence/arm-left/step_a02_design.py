"""Arm candidate lineage A, OFFLINE design (numpy only; nothing written to the avatar).  Per side, from that side's own surface landmarks:
  1. joints: upper-arm, elbow and wrist joints moved onto the surface landmarks (fingers keep theirs);
  2. weights: the arm chain's skin weights re-centred on the moved joints (baseline; region corrections are added where a posed view shows a defect);
  3. surface: the forearm's lower part and the wrist neck brought to ONE stated girth profile through an explicitly defined transition zone; the hand beyond it is not edited.
Writes design_<tag>.npz (positions, weights, joints) and design_<tag>.json (what changed and why).  Usage: python -B a02_design.py <tag> [params.json]"""
import json
import sys

import numpy as np

import arm_common as C

TAG = sys.argv[1] if len(sys.argv) > 1 else "a1"
PRM = {"elbow_half_width_mm": 38.0, "wrist_half_width_mm": 22.0, "shoulder_from_mm": -45.0, "shoulder_to_mm": 55.0, "wrist_target_factor": 1.18, "taper_from_mm": 110.0,
       "zone_end_margin_mm": 6.0, "do_surface": True, "shoulder_reach_mm": 215.0, "shoulder_relax_iterations": 600, "shoulder_gamma": 1.0}
if len(sys.argv) > 2:
    PRM.update(json.loads(open(sys.argv[2]).read()))
PA = np.load(C.OUT.parent / "session" / "candidate" / "parent_arrays.npz", allow_pickle=True)          # exported from the opened z4m copy by steps/b02_export.py
V, T, W, names = PA["body_co"].astype(float), PA["body_tri"].astype(int), PA["body_W"].astype(float), [str(n) for n in PA["bone_names"]]
_Va, _Ta, _Wa, _na = C.load()
assert np.abs(_Va - V).max() < 2e-6 and (_Ta == T).all() and sorted(_na) == sorted(names), "the archived arrays the diagnosis used are not this file's body"
print("archive weights against the file (same bones, file order): max difference %.4f" % float(np.abs(_Wa[:, [_na.index(n) for n in names]] - W).max()))
ix = {n: i for i, n in enumerate(names)}
D = json.loads((C.OUT / "d02_connected_arm.json").read_text())
RIG_L = json.loads((C.DIAG / "setup.json").read_text())["rest_joints_m"]["z4m"]
SHA = json.loads((C.DIAG / "shoulder_anatomy_z4m.json").read_text())["sides"]
unit = lambda v: v / np.linalg.norm(v)
smooth = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
MIR = np.array([-1.0, 1.0, 1.0])
Vn, Wn = V.copy(), W.copy().astype(float)
rep = {"schema": "lead-arm-candidate-design/1", "tag": TAG, "candidate_sha256": C.CAND, "parameters": PRM, "sides": {}}
joints = {}
zones = {}
farm = {}


def edges_section(X, o, a, s_m, radius):
    d = (X - o) @ a - s_m
    e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]); e = np.unique(np.sort(e, 1), axis=0)
    e = e[(d[e[:, 0]] * d[e[:, 1]]) < 0]
    t = d[e[:, 0]] / (d[e[:, 0]] - d[e[:, 1]])
    q = X[e[:, 0]] + (X[e[:, 1]] - X[e[:, 0]]) * t[:, None]
    q = q[np.linalg.norm(q - (o + a * s_m), axis=1) < radius]
    if len(q) < 12:
        return None
    c = q.mean(0)
    u = unit(np.cross(a, [0, 1, 0])); v = np.cross(a, u)
    x, y = (q - c) @ u, (q - c) @ v
    o_ = np.argsort(np.arctan2(y, x)); poly = np.stack([x[o_], y[o_]], 1)
    return c, float(np.linalg.norm(np.diff(np.vstack([poly, poly[:1]]), axis=0), axis=1).sum()), float(np.ptp(x)), float(np.ptp(y))


for side, sg in (("Left", 1.0), ("Right", -1.0)):
    s = D["sides"][side]
    ud, fd = np.array(s["upper_arm_shaft"]["dir"]), np.array(s["forearm_shaft"]["dir"])
    centre = np.array(s["surface_elbow_centre_m"])
    dip = 0.010 if side == "Left" else 0.0
    J_s = np.array(s["shoulder_region_midpoint_m (inferred 2026-11-12)"])
    # the shoulder centre is only known to lie on the arm's shaft between the cap-prominence level and the armpit level (a 31 mm segment; this was its midpoint).  A
    # position along that segment may be chosen on motion evidence: + toward the elbow, at most to the armpit level (+15.5 mm)
    assert -15.6 <= float(PRM.get("shoulder_along_shaft_mm", 0.0)) <= 15.6, "outside the surface-supported segment"
    J_s = J_s + ud * (float(PRM.get("shoulder_along_shaft_mm", 0.0)) / 1000.0)
    # ... and sideways: the two surface estimates of the centre disagree by up to 31 mm across the shaft (the region's lateral radius), so a horizontal offset away
    # from the body of at most that much stays inside the supported region.  Unlike a shift along the shaft it changes neither the joint's height nor the arm's length.
    _lat = float(PRM.get("shoulder_outward_mm", 0.0)) / 1000.0
    assert 0.0 <= _lat and np.hypot(_lat, float(PRM.get("shoulder_along_shaft_mm", 0.0)) / 1000.0 * float(np.linalg.norm(np.cross(ud, [sg, 0.0, 0.0])))) <= 0.0311, "outside the surface-supported region"
    J_s = J_s + np.array([sg * _lat, 0.0, 0.0])
    # ... or ACROSS the shaft: away from the body and perpendicular to the upper arm (outward and up for a hanging arm).  This keeps the joint-to-elbow length, so the
    # arm is not shortened and an overhead reach is not lowered; it is the direction the region's 31 mm lateral radius describes.
    _perp = float(PRM.get("shoulder_across_shaft_mm", 0.0)) / 1000.0
    assert 0.0 <= _perp <= 0.031 and (_perp == 0.0 or _lat == 0.0), "outside the surface-supported region (a cylinder of radius 31 mm about the shaft segment)"
    _o = np.array([sg, 0.0, 0.0]); _o = _o - ud * (_o @ ud); _o /= np.linalg.norm(_o)
    J_s = J_s + _o * _perp
    # ISOLATION (round 5, update 103): the shoulder WEIGHTS may be computed about a reference centre at another across-shaft offset than the joint actually used, so that
    # 'joint moved, weights as before' and 'weights recomputed, joint as before' can be built separately.  Absent = the weights follow the joint (unchanged behaviour).
    J_sw = J_s if "shoulder_weights_across_shaft_mm" not in PRM else J_s + _o * (float(PRM["shoulder_weights_across_shaft_mm"]) / 1000.0 - _perp)
    AXILLA = np.array(s["axilla_apex_m"])
    J_e = centre + fd * dip
    s_neck = s["girth_minimum"]["s_from_elbow_mm"] / 1000.0                      # from `centre`, along fd
    J_w = centre + fd * s_neck
    if PRM.get("wrist_hinge_rule", "neck") != "neck":
        # the hinge is where the HAND begins, not where the forearm is thinnest: the first station beyond the neck at which the girth of the unchanged surface has risen by
        # hinge_rise over the neck's (the base of the palm: the proximal carpal row sits there on a hand of this build).  Read on this side's own sections.
        _ss = np.arange(s_neck, s_neck + 0.06, 0.001)
        _pp = np.array([(edges_section(V, centre, fd, float(x), 0.14) or (0, np.nan))[1] for x in _ss])
        _p0 = float(_pp[0])
        _i = int(np.argmax(_pp >= _p0 * (1.0 + PRM["hinge_rise"])))
        s_hinge = float(_ss[_i]) + PRM.get("hinge_extra_mm", 0.0) / 1000.0
        J_w = centre + fd * s_hinge
        hinge_note = {"rule": "first station beyond the neck where girth exceeds the neck's by %.0f %%" % (PRM["hinge_rise"] * 100), "neck_s_mm": round(s_neck * 1000, 1), "hinge_s_mm": round(s_hinge * 1000, 1), "neck_girth_mm": round(_p0 * 1000, 1)}
    else:
        hinge_note = {"rule": "at the neck", "hinge_s_mm": round(s_neck * 1000, 1)}
    old = {k: np.array(RIG_L["Left" + k]) * (MIR if side == "Right" else 1.0) for k in ("Shoulder", "UpperArm", "LowerArm", "Hand")}   # the rig's right side is the exact mirror of its left (shoulder_anatomy_z4m.json)
    if side == "Right":
        chk = SHA["Right"]["existing_rig_compared_afterwards"]
        assert np.abs(np.array(chk["RightLowerArm"]["head_m"]) - old["LowerArm"]).max() < 1e-4 and np.abs(np.array(chk["RightUpperArm"]["head_m"]) - old["UpperArm"]).max() < 1e-4
    joints[side] = {"old": old, "new": {"Shoulder": old["Shoulder"], "UpperArm": J_s, "LowerArm": J_e, "Hand": J_w}, "ud": ud, "fd": fd}
    b = lambda n: ix[side + n]
    digits = [i for n, i in ix.items() if n.startswith(side) and any(k in n for k in ("Thumb", "Index", "Middle", "Ring", "Little"))]
    chain = [b("UpperArm"), b("LowerArm"), b("Hand")] + digits
    w_chain = W[:, chain].sum(1)
    w_dig = W[:, digits].sum(1)
    # ---------------------------------------------------------------- 3. surface: girth profile through the transition zone
    surf = {"done": False}
    if PRM["do_surface"]:
        ss = np.arange(0.0, 0.34, 0.0025)
        prof = [edges_section(V, centre, fd, float(x), 0.14) for x in ss]
        ok = np.array([p is not None for p in prof])
        per = np.array([p[1] if p else np.nan for p in prof])
        cen = np.array([p[0] if p else [np.nan] * 3 for p in prof])
        # the zone ends where the palm's own forms begin: just before the first digit-weighted skin, and never beyond the section where the hand has regained the forearm's last unchanged girth
        sv = (V - centre) @ fd
        near = np.linalg.norm((V - centre) - np.outer(sv, fd), axis=1) < 0.14
        s_digit = float(sv[near & (w_dig > 0.25) & (sv > s_neck)].min())
        s_from = PRM["taper_from_mm"] / 1000.0
        s_end = min(s_digit - PRM["zone_end_margin_mm"] / 1000.0, s_neck + 0.045)
        P_from = float(np.interp(s_from, ss[ok], per[ok])); P_neck = float(np.interp(s_neck, ss[ok], per[ok])); P_end = float(np.interp(s_end, ss[ok], per[ok]))
        slope_from = float((np.interp(s_from + 0.005, ss[ok], per[ok]) - np.interp(s_from - 0.005, ss[ok], per[ok])) / 0.010)
        P_w = P_neck * PRM["wrist_target_factor"]
        s_w = s_neck - 0.004

        def hermite(x, x0, y0, m0, x1, y1, m1):
            h = x1 - x0; t = (x - x0) / h
            return (2 * t ** 3 - 3 * t ** 2 + 1) * y0 + (t ** 3 - 2 * t ** 2 + t) * h * m0 + (-2 * t ** 3 + 3 * t ** 2) * y1 + (t ** 3 - t ** 2) * h * m1

        slope_end = float((np.interp(s_end + 0.004, ss[ok], per[ok]) - np.interp(s_end - 0.004, ss[ok], per[ok])) / 0.008)

        def target(x):
            x = np.asarray(x, float)
            cur = np.interp(x, ss[ok], per[ok])
            a_ = hermite(np.clip(x, s_from, s_w), s_from, P_from, slope_from, s_w, P_w, 0.0)
            b_ = hermite(np.clip(x, s_w, s_end), s_w, P_w, 0.0, s_end, P_end, slope_end)
            return np.where(x <= s_from, cur, np.where(x <= s_w, a_, np.where(x <= s_end, b_, cur)))

        kfac = lambda x: target(x) / np.interp(x, ss[ok], per[ok])
        m = near & (sv > s_from) & (sv < s_end) & (w_chain > 0.5)
        c_at = np.stack([np.interp(sv[m], ss[ok], cen[ok][:, k]) for k in range(3)], 1)
        k_v = kfac(sv[m])
        radial = (V[m] - c_at) - np.outer((V[m] - c_at) @ fd, fd)
        Vn[m] = V[m] + radial * (k_v - 1.0)[:, None]
        moved = np.linalg.norm(Vn[m] - V[m], axis=1)
        tab = [{"s_mm": int(round(x * 1000)), "current_perimeter_mm": round(float(np.interp(x, ss[ok], per[ok])) * 1000, 1), "target_perimeter_mm": round(float(target(x)) * 1000, 1)} for x in np.arange(s_from, s_end + 0.0001, 0.01)]
        zones[side] = {"ss": ss[ok], "k": kfac(ss[ok]), "cen": cen[ok], "centre": centre, "fd": fd, "s_from": s_from, "s_end": s_end, "s_neck": s_neck, "k_neck": float(kfac(np.array([s_neck]))[0])}
        surf = {"done": True, "transition_zone_mm_from_elbow_centre": [round(s_from * 1000, 1), round(s_end * 1000, 1)], "wrist_neck_s_mm": round(s_neck * 1000, 1), "first_digit_weighted_skin_s_mm": round(s_digit * 1000, 1),
                "wrist_perimeter_mm": [round(P_neck * 1000, 1), round(P_w * 1000, 1)], "vertices_moved": int((moved > 1e-7).sum()), "max_mm": round(float(moved.max()) * 1000, 2),
                "hand_design_vertices_moved (digit weight > 0.25)": int(((np.linalg.norm(Vn - V, axis=1) > 1e-9) & (w_dig > 0.25)).sum()), "profile": tab,
                "rule": "each section inside the zone is scaled about its own centre by target girth / current girth: the section keeps its shape, the taper is one curve, and nothing outside the zone moves"}
    # ---------------------------------------------------------------- 2. weights (on the NEW surface)
    X = Vn
    # elbow: split the upper+lower mass by the bisecting plane through the new elbow
    n_e = unit(ud + fd)
    t_e = (X - J_e) @ n_e
    m_ul = W[:, b("UpperArm")] + W[:, b("LowerArm")]
    hw = PRM["elbow_half_width_mm"] / 1000.0
    f_low = smooth((t_e + hw) / (2 * hw))
    arm_near = (np.linalg.norm((X - J_e) - np.outer((X - J_e) @ n_e, n_e), axis=1) < 0.16) | (m_ul > 0)
    sel = (m_ul > 1e-6)
    Wn[sel, b("LowerArm")] = m_ul[sel] * f_low[sel]
    Wn[sel, b("UpperArm")] = m_ul[sel] * (1 - f_low[sel])
    # wrist: split the lower + hand-bone mass by the plane through the new wrist (finger weights are not touched)
    t_w = (X - J_w) @ fd
    m_lh = Wn[:, b("LowerArm")] + Wn[:, b("Hand")]
    hw2 = PRM["wrist_half_width_mm"] / 1000.0
    f_hand = smooth((t_w + hw2) / (2 * hw2))
    selw = (m_lh > 1e-6) & (t_w > -0.08)                                  # only skin from the lower forearm onward; the upper forearm keeps its lower-arm mass
    lowpart = Wn[selw, b("LowerArm")]; handpart = Wn[selw, b("Hand")]
    Wn[selw, b("Hand")] = m_lh[selw] * f_hand[selw]
    Wn[selw, b("LowerArm")] = m_lh[selw] * (1 - f_hand[selw])
    # shoulder: along the upper arm's own shaft from the new shoulder centre, the arm chain takes over between shoulder_from and shoulder_to; what it gives up goes to the
    # bones that already carry that vertex on the torso side (clavicle, chest), or to the clavicle when there are none
    t_s = (X - J_sw) @ ud
    d_s = np.linalg.norm(X - J_sw, axis=1)
    m_all = Wn[:, chain].sum(1)
    side_ok = sg * X[:, 0] > 0.0
    # the skin of the upper arm that FACES THE BODY (toward the armpit) may hand over later than the outside: it then lags behind the arm near the armpit, as the
    # soft inner arm does against the chest, instead of travelling rigidly into the chest when the arm crosses the body
    q_s = (X - J_sw) - np.outer(t_s, ud)
    m_dir = (AXILLA - J_sw) - ud * ((AXILLA - J_sw) @ ud); m_dir /= np.linalg.norm(m_dir)
    medial = smooth(((q_s @ m_dir) / np.maximum(np.linalg.norm(q_s, axis=1), 1e-9) - 0.1) / 0.6)
    to_mm = PRM["shoulder_to_mm"] + medial * (float(PRM.get("shoulder_to_medial_mm", PRM["shoulder_to_mm"])) - PRM["shoulder_to_mm"])
    one = side_ok & (m_all > 0.5) & (t_s > to_mm / 1000.0)                                     # the arm proper, beyond the shoulder cap: follows the arm fully
    free = side_ok & ~one & (d_s < PRM["shoulder_reach_mm"] / 1000.0)                          # the cap, the armpit and the chest and back skin around the joint
    f = np.where(one, 1.0, 0.0)
    f[free] = np.clip((t_s[free] + 0.04) / 0.10, 0, 1) * 0.5                                    # a start value only; the relaxation below decides
    ee = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]); ee = np.unique(np.sort(ee, 1), axis=0)
    deg = np.zeros(len(X)); np.add.at(deg, ee[:, 0], 1); np.add.at(deg, ee[:, 1], 1)
    for _ in range(int(PRM["shoulder_relax_iterations"])):                                      # harmonic relaxation over the skin itself: the arm's share falls off smoothly ACROSS THE SURFACE
        acc = np.zeros(len(X)); np.add.at(acc, ee[:, 0], f[ee[:, 1]]); np.add.at(acc, ee[:, 1], f[ee[:, 0]])
        f[free] = (acc[free] / np.maximum(deg[free], 1))
    f_arm = np.clip(f, 0, 1) ** PRM["shoulder_gamma"]
    # SHOULDER CAP (round 5, trial S1): on the OUTSIDE and TOP of the shoulder the arm's share may rise faster (exponent < 1), so the cap travels with the arm and keeps its
    # round form when the arm crosses the body; the side facing the body (armpit, chest) keeps the exponent above.  Absent = unchanged.
    if "shoulder_gamma_lateral" in PRM:
        _g = PRM["shoulder_gamma"] + (float(PRM["shoulder_gamma_lateral"]) - PRM["shoulder_gamma"]) * (1.0 - medial)
        _cap = smooth((t_s + 0.075) / 0.05)                                                   # only from the cap outward along the arm, not the neck / trapezius side
        if "shoulder_gamma_lateral_floor" in PRM:                                             # ... and only where the arm already carries a real share (not far chest / back skin)
            _fl = float(PRM["shoulder_gamma_lateral_floor"]); _cap = _cap * smooth((np.clip(f, 0, 1) - _fl) / 0.3)
        f_arm = np.clip(f, 0, 1) ** (PRM["shoulder_gamma"] + (_g - PRM["shoulder_gamma"]) * _cap)
    farm[side] = f_arm.copy()
    region = (one & (t_s < 0.20)) | (free & (f_arm > 1e-4)) | (side_ok & (m_all > 1e-6) & (t_s < 0.20))
    torso_cols = [i for i in range(W.shape[1]) if i not in chain]
    idx = np.where(region)[0]
    tors = Wn[idx][:, torso_cols]
    tors_sum = tors.sum(1)
    want_arm = f_arm[idx]
    new_tors_total = 1.0 - want_arm
    share = np.where(tors_sum[:, None] > 1e-6, tors / np.maximum(tors_sum[:, None], 1e-9), 0.0)
    none = tors_sum <= 1e-6
    share[none, torso_cols.index(b("Shoulder"))] = 1.0
    Wn[np.ix_(idx, torso_cols)] = share * new_tors_total[:, None]
    ch = Wn[idx][:, chain]
    ch_sum = ch.sum(1)
    ch_share = np.where(ch_sum[:, None] > 1e-6, ch / np.maximum(ch_sum[:, None], 1e-9), 0.0)
    ch_share[ch_sum <= 1e-6, 0] = 1.0                                     # chain[0] is the upper arm
    Wn[np.ix_(idx, chain)] = ch_share * want_arm[:, None]
    # the other side's bones never get weight here; rows stay normalised
    tot = Wn.sum(1)
    assert np.abs(tot[sel | selw | region] - 1.0).max() <= max(0.03, float(np.abs(W.sum(1) - 1).max()) + 1e-6), float(np.abs(tot - 1).max())   # the parent's own rows are within 1.5 % of 1; the split steps keep each row's sum
    dW = np.abs(Wn - W).sum(1)
    rep["sides"][side] = {
        "joints_m": {k: {"old": joints[side]["old"][k].round(4).tolist(), "new": joints[side]["new"][k].round(4).tolist(), "moved_mm": round(float(np.linalg.norm(joints[side]["new"][k] - joints[side]["old"][k])) * 1000, 1)} for k in ("Shoulder", "UpperArm", "LowerArm", "Hand")},
        "segment_lengths_mm": {"upper_arm": [round(float(np.linalg.norm(old["LowerArm"] - old["UpperArm"])) * 1000, 1), round(float(np.linalg.norm(J_e - J_s)) * 1000, 1)],
                               "forearm": [round(float(np.linalg.norm(old["Hand"] - old["LowerArm"])) * 1000, 1), round(float(np.linalg.norm(J_w - J_e)) * 1000, 1)],
                               "clavicle": [round(float(np.linalg.norm(old["UpperArm"] - old["Shoulder"])) * 1000, 1), round(float(np.linalg.norm(J_s - old["Shoulder"])) * 1000, 1)]},
        "wrist_hinge": hinge_note,
        "weights": {"vertices_reweighted": int((dW > 1e-6).sum()), "digit_weights_changed": float(np.abs(Wn[:, digits] - W[:, digits])[w_dig > 0.25].max()) if (w_dig > 0.25).any() else 0.0},
        "surface": surf}
rep["outside_both_arms_moved_mm"] = float(np.linalg.norm(Vn - V, axis=1)[np.abs(V[:, 0]) < 0.15].max())
assert not (C.OUT / ("design_%s.npz" % TAG)).exists(), "a design file is written once"
np.savez_compressed(C.OUT / ("design_%s.npz" % TAG), V_old=V, V_new=Vn, W_old=W, W_new=Wn.astype(np.float32), names=np.array(names),
                    **{"%s_%s_%s" % (sd, kind, k): joints[sd][kind][k] for sd in joints for kind in ("old", "new") for k in ("Shoulder", "UpperArm", "LowerArm", "Hand")},
                    **{"%s_%s" % (sd, k): joints[sd][k] for sd in joints for k in ("ud", "fd")},
                    **{"%s_zone_%s" % (sd, k): np.asarray(v) for sd in zones for k, v in zones[sd].items()}, **{"%s_f_arm" % sd: farm[sd] for sd in farm})
(C.OUT / ("design_%s.json" % TAG)).write_text(json.dumps(rep, indent=1))
for sd in rep["sides"]:
    r = rep["sides"][sd]
    print(sd, json.dumps({k: r[k] for k in ("joints_m", "segment_lengths_mm", "weights")}))
    print("  surface:", json.dumps({k: v for k, v in r["surface"].items() if k != "profile"}))
    for row in r["surface"].get("profile", []):
        print("    ", row)
print("outside both arms moved mm:", rep["outside_both_arms_moved_mm"])
