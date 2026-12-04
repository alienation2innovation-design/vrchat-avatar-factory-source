"""HAND ORIENTATION AND HANDEDNESS in the pose both figures are in NOW (read-only; nothing is changed).  For the original and the candidate, each side:
  ancestry      the parent chain of the Hand bone and of every finger bone, by NAME (every link up to the Shoulder must carry the same side)
  skin          the hand's skin (rest x on that side, carried > 0.5 by that side's hand and finger bones): any weight on the OTHER side's bones; and (candidate) the
                rigid transform that carries the original's hand skin onto the candidate's, per index: its determinant (+1 = moved, -1 = MIRRORED) and residual
  chirality     det[wide (little -> index knuckle), finger direction (wrist -> middle knuckle), wrist -> thumb base], rest pose, from the bones: a left and a right hand
                have opposite signs; the candidate must have the original's sign on each side
  orientation   posed, in world axes: the palm normal (pointing out of the PALM, sign fixed per side by the rest chirality), the thumb-side direction (little -> index
                knuckle) and the finger direction; the roll of the hand about the forearm relative to the elbow's hinge axis; and candidate against original: the angle
                between their palm normals, thumb directions and finger directions
  skin check    the same palm normal and thumb direction measured from the POSED SKIN (centroids of the skin carried by the index, little, middle and thumb bones), so a
                hand whose skin does not follow its bones would show
ARGS: label=<name>  out=<jsonl under candidate/; one line is appended per call>"""
import numpy as np
OUT = D / "candidate"
dst = OUT / str(ARGS["out"])
dg = bpy.context.evaluated_depsgraph_get()
FIG = {"original": ("Armature", "Lord_Z_Base_Body"), "candidate": ("ARM_A_Armature", "ARM_A_Body")}
FINGERS = ("Thumb", "Index", "Middle", "Ring", "Little")
unit = lambda v: v / max(float(np.linalg.norm(v)), 1e-12)
ang = lambda a, b: round(float(np.degrees(np.arccos(np.clip(unit(a) @ unit(b), -1, 1)))), 1)
rep = {"label": str(ARGS.get("label", "")), "pose": str(STATE.get("pose_label", "neutral")), "figures": {}}
rest_skin = {}
for fig, (an, bn) in FIG.items():
    arm, body = bpy.data.objects.get(an), bpy.data.objects.get(bn)
    if arm is None or body is None:
        continue
    Mw = np.array(arm.matrix_world); off = Mw[:3, 3]
    me = body.data; nv = len(me.vertices)
    idx = {g.index: g.name for g in body.vertex_groups}
    W = {}
    for v in me.vertices:
        for ge in v.groups:
            W.setdefault(idx[ge.group], {})[v.index] = ge.weight
    rest = np.empty(nv * 3, np.float32); (me.shape_keys.key_blocks[0].data if me.shape_keys else me.vertices).foreach_get("co", rest); rest = rest.reshape(-1, 3).astype(float)
    e = body.evaluated_get(dg); em = e.to_mesh(); pos = np.empty(len(em.vertices) * 3, np.float32); em.vertices.foreach_get("co", pos); e.to_mesh_clear()
    pos = pos.reshape(-1, 3).astype(float)                                   # armature space of this figure (the display offset is on the armature object)
    out = {}
    for side, sg in (("Left", 1.0), ("Right", -1.0)):
        other = "Right" if side == "Left" else "Left"
        bones = arm.data.bones; pb = arm.pose.bones
        chain = {}
        for n in ["Hand"] + [f + s for f in FINGERS for s in ("Proximal", "Intermediate", "Distal")]:
            b = bones.get(side + n)
            if b is None:
                chain[n] = "MISSING"; continue
            c = []
            p = b.parent
            while p is not None:
                c.append(p.name); p = p.parent
            chain[n] = c
        upto = lambda c: c[:c.index(side + "Shoulder") + 1] if (side + "Shoulder") in c else c
        bad = {n: c for n, c in chain.items() if c == "MISSING" or (side + "Shoulder") not in c or any(not x.startswith(side) for x in upto(c))}
        hand_names = [side + "Hand"] + [side + f + s for f in FINGERS for s in ("Proximal", "Intermediate", "Distal")]
        own = np.zeros(nv); oth = np.zeros(nv)
        for n, d in W.items():
            if n in hand_names:
                for i, w in d.items():
                    own[i] += w
            elif n.startswith(other):
                for i, w in d.items():
                    oth[i] += w
        hand = (own > 0.5) & (sg * rest[:, 0] > 0)
        wrong_side_hand = int(((own > 0.5) & (sg * rest[:, 0] <= 0)).sum())
        rest_skin[(fig, side)] = (hand, rest)
        hr = lambda n: np.array(bones[side + n].head_local, float)
        wide0 = hr("IndexProximal") - hr("LittleProximal"); f0 = hr("MiddleProximal") - hr("Hand"); t0 = hr("ThumbProximal") - hr("Hand")
        chir = float(np.linalg.det(np.stack([unit(wide0), unit(f0), unit(t0)])))
        psign = 1.0 if chir > 0 else -1.0                                    # so that cross(wide, finger) * psign points to the side the thumb base sits on: the palm
        hp = lambda n: np.array(pb[side + n].head, float)
        wide = hp("IndexProximal") - hp("LittleProximal"); fdir = hp("MiddleProximal") - hp("Hand")
        palm = unit(np.cross(wide, fdir)) * psign
        fore = hp("Hand") - hp("LowerArm"); upper = hp("LowerArm") - hp("UpperArm")
        hinge = unit(np.cross(upper, fore)) if np.linalg.norm(np.cross(unit(upper), unit(fore))) > 0.05 else None
        w_perp = unit(wide - unit(fore) * (wide @ unit(fore)))
        roll = None
        if hinge is not None:
            roll = round(float(np.degrees(np.arctan2(np.cross(hinge, w_perp) @ unit(fore), hinge @ w_perp))), 1)

        def cen(names):
            m = np.zeros(nv)
            for n in names:
                for i, w in W.get(side + n, {}).items():
                    m[i] += w
            sel = m > 0.5
            return pos[sel].mean(0) if sel.any() else None
        ci, cl, cm, ct, ch = cen(["IndexProximal"]), cen(["LittleProximal"]), cen(["MiddleProximal", "MiddleIntermediate"]), cen(["ThumbProximal", "ThumbIntermediate", "ThumbDistal"]), cen(["Hand"])
        skin = None
        if all(x is not None for x in (ci, cl, cm, ct, ch)):
            sw, sf = ci - cl, cm - ch
            sp = unit(np.cross(sw, sf)) * psign
            skin = {"palm_normal": sp.round(3).tolist(), "thumb_side": unit(sw).round(3).tolist(), "angle_to_bone_palm_normal_deg": ang(sp, palm), "angle_to_bone_thumb_side_deg": ang(sw, wide),
                    "thumb_skin_is_on_the_palm_side_of_the_knuckle_line": bool((ct - ch) @ sp > 0)}
        out[side] = {"ancestry_hand": chain["Hand"], "ancestry_problems (a link below the Shoulder that is not this side's)": bad,
                     "hand_skin_vertices": int(hand.sum()), "hand_skin_on_the_wrong_side_of_the_body": wrong_side_hand, "hand_skin_max_weight_on_the_other_sides_bones": round(float(oth[hand].max()) if hand.any() else 0.0, 6),
                     "rest_chirality_det": round(chir, 3), "palm_normal": palm.round(3).tolist(), "thumb_side": unit(wide).round(3).tolist(), "finger_direction": unit(fdir).round(3).tolist(),
                     "forearm_direction": unit(fore).round(3).tolist(), "hand_roll_about_the_forearm_from_the_elbow_hinge_deg": roll, "from_posed_skin": skin,
                     "pose_rotation_wxyz": {k: [round(x, 5) for x in pb[side + k].rotation_quaternion] for k in ("Shoulder", "UpperArm", "LowerArm", "Hand")}}
    rep["figures"][fig] = out
if "original" in rep["figures"] and "candidate" in rep["figures"]:
    cmp_ = {}
    for side in ("Left", "Right"):
        o, c = rep["figures"]["original"][side], rep["figures"]["candidate"][side]
        d = {"palm_normal_angle_deg": ang(np.array(o["palm_normal"]), np.array(c["palm_normal"])), "thumb_side_angle_deg": ang(np.array(o["thumb_side"]), np.array(c["thumb_side"])),
             "finger_direction_angle_deg": ang(np.array(o["finger_direction"]), np.array(c["finger_direction"])), "forearm_direction_angle_deg": ang(np.array(o["forearm_direction"]), np.array(c["forearm_direction"])),
             "same_rest_chirality_sign": bool(o["rest_chirality_det"] * c["rest_chirality_det"] > 0)}
        if o["hand_roll_about_the_forearm_from_the_elbow_hinge_deg"] is not None and c["hand_roll_about_the_forearm_from_the_elbow_hinge_deg"] is not None:
            d["hand_roll_difference_deg"] = round((c["hand_roll_about_the_forearm_from_the_elbow_hinge_deg"] - o["hand_roll_about_the_forearm_from_the_elbow_hinge_deg"] + 180) % 360 - 180, 1)
        (ho, ro), (hc, rc) = rest_skin[("original", side)], rest_skin[("candidate", side)]
        both = ho & hc[:len(ho)] if len(hc) >= len(ho) else None
        if both is not None and both.sum() >= 4:
            A, B = ro[both], rc[:len(ho)][both]
            a0, b0 = A.mean(0), B.mean(0); H = (A - a0).T @ (B - b0); U, S_, Vt = np.linalg.svd(H)
            dsign = float(np.sign(np.linalg.det(Vt.T @ U.T)))
            R = Vt.T @ np.diag([1, 1, dsign]) @ U.T
            res = np.linalg.norm((A - a0) @ R.T + b0 - B, axis=1)
            d["rest_hand_skin_original_to_candidate"] = {"vertices": int(both.sum()), "best_fit_is_a_rotation_not_a_mirror": bool(dsign > 0), "rotation_angle_deg": round(float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))), 2),
                                                         "max_residual_mm": round(float(res.max()) * 1000, 3)}
        cmp_[side] = d
    rep["candidate_against_original"] = cmp_
    L, R_ = rep["figures"]["candidate"]["Left"], rep["figures"]["candidate"]["Right"]
    mir = lambda v: np.array([-v[0], v[1], v[2]])
    rep["candidate_left_against_mirrored_right"] = {"palm_normal_angle_deg": ang(np.array(L["palm_normal"]), mir(R_["palm_normal"])), "thumb_side_angle_deg": ang(np.array(L["thumb_side"]), mir(R_["thumb_side"])),
                                                     "finger_direction_angle_deg": ang(np.array(L["finger_direction"]), mir(R_["finger_direction"])), "opposite_chirality": bool(L["rest_chirality_det"] * R_["rest_chirality_det"] < 0)}
    Lo, Ro = rep["figures"]["original"]["Left"], rep["figures"]["original"]["Right"]
    rep["original_left_against_mirrored_right"] = {"palm_normal_angle_deg": ang(np.array(Lo["palm_normal"]), mir(Ro["palm_normal"])), "thumb_side_angle_deg": ang(np.array(Lo["thumb_side"]), mir(Ro["thumb_side"])),
                                                    "finger_direction_angle_deg": ang(np.array(Lo["finger_direction"]), mir(Ro["finger_direction"])), "opposite_chirality": bool(Lo["rest_chirality_det"] * Ro["rest_chirality_det"] < 0)}
with open(dst, "a", encoding="utf-8") as fh:
    fh.write(json.dumps(rep) + "\n")
