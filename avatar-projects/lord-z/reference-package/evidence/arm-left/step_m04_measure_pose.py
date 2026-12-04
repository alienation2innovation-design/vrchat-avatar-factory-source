"""MEASURE the pose both figures are in NOW (read-only: evaluated meshes are read, nothing is changed).  For the original and the candidate, each side:
  achieved upper-arm elevation from hanging (deg, 0 = straight down, 180 = straight up) and its forward share; shoulder-joint span; wrist and fingertip positions relative
  to the head top and the midline; and CONTACT: the deepest penetration / smallest clearance between the arm's skin (forearm + hand, upper arm separately) and the head,
  the torso and the collar garment (signed distance to the nearest surface point: negative = inside).
m02 adds: the measurement is BOUND to the exact saved candidate (file sha256 + dependency digest from deps/<version>/MANIFEST.json, and a check that the in-session
body equals the saved file's read-back coordinates), records the POSE TRANSFORMS (each arm bone's pose rotation, both figures), and defines the arm's skin two ways so a
weight change cannot hide a contact: by the arm chain's share (>= 0.5) and BY GEOMETRY (rest position along the upper-arm shaft, whatever its weights).
m03: the TARGET (torso, head, other arm) and the arm sets are fixed by the ORIGINAL z4m object's weights for BOTH figures (the candidate keeps the original's vertex
indices; its added forearm vertices are forearm), so re-weighting the candidate cannot move a vertex out of the test.
m04: the binding to a saved version also requires the MOTION STATE (weights by group name, every shape key, rest bones) to equal the saved file; a re-weighted
trial with identical rest coordinates is refused (control: motion_state CONTROL files of handoff update 103).
ARGS: label=<name>  version=<saved version of the candidate shown, e.g. v009>  out=<json under candidate/, new>"""
import hashlib
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
OUT = D / "candidate"
dst = OUT / str(ARGS["out"])
assert not dst.exists()
dg = bpy.context.evaluated_depsgraph_get()
TRIAL = str(ARGS.get("trial", ""))                                    # an UNSAVED in-session trial (a design under test): labelled as such, bound to nothing, never evidence for a saved version
if TRIAL:
    version, same = "TRIAL " + TRIAL, None
    man = {"candidate_sha256": None, "dependency_digest": None}
else:
    version = str(ARGS["version"])
    man = json.loads((OUT / "deps" / version / "MANIFEST.json").read_text())
    rbk = json.loads((OUT / ("readback_lord-z-arm-a-%s.json" % version)).read_text())
    _me = bpy.data.objects["ARM_A_Body"].data
    _b = np.empty(len(_me.vertices) * 3, np.float32); _me.shape_keys.key_blocks[0].data.foreach_get("co", _b)
    same = hashlib.sha256(np.ascontiguousarray(_b.reshape(-1, 3)).tobytes()).hexdigest() == rbk["meshes"]["body"]["coordinates_sha256_float32"]
    assert same, "the candidate shown is not the saved %s" % version
    # m04: REST coordinates cannot see a re-weighted or re-keyed candidate.  The motion state is compared with the SAVED file's own arrays (reference written by
    # x05_motion_state_equals_saved.py from the file on disk): weights joined by vertex-group NAME, every shape key, every bone's rest matrix.
    _ref = OUT / ("motion_state_reference_%s.npz" % version)
    assert _ref.is_file(), "no motion-state reference for %s: run x05_motion_state_equals_saved.py with reference= first" % version
    _R = np.load(_ref); assert str(_R["saved_sha256"]) == man["candidate_sha256"], "the motion-state reference belongs to another file"
    motion = {"reference": _ref.name, "reference_sha256": hashlib.sha256(_ref.read_bytes()).hexdigest()}
    for _k in ("ARM_A_Body", "ARM_A_Garments"):
        _ob = bpy.data.objects[_k]; _g = [g.name for g in _ob.vertex_groups]; _W = np.zeros((len(_ob.data.vertices), len(_g)), np.float32)
        for _v in _ob.data.vertices:
            for _ge in _v.groups:
                _W[_v.index, _ge.group] = _ge.weight
        _o = np.argsort(_g); _okg = sorted(_g) == [str(x) for x in _R[_k + "_groups"]] and _W.shape == _R[_k + "_W"].shape
        _dw = float(np.abs(_W[:, _o].astype(float) - _R[_k + "_W"].astype(float)).max()) if _okg else None
        _kb = _ob.data.shape_keys.key_blocks if _ob.data.shape_keys else []
        _okk = [k.name for k in _kb] == [str(x) for x in _R[_k + "_key_names"]]
        _dk = None
        if _okk:
            _dk = 0.0
            for _i, k in enumerate(_kb):
                _c = np.empty(len(_ob.data.vertices) * 3, np.float32); k.data.foreach_get("co", _c)
                _dk = max(_dk, float(np.abs(_c.reshape(-1, 3).astype(float) - _R[_k + "_keys"][_i].astype(float)).max()))
        motion[_k] = {"vertex_groups_identical_by_name": bool(_okg), "max_weight_difference": _dw, "shape_key_names_identical": bool(_okk), "max_shape_key_difference_mm": None if _dk is None else round(_dk * 1000, 6)}
    _bn = [str(x) for x in _R["bone_names"]]; _ab = bpy.data.objects["ARM_A_Armature"].data.bones
    _okb = sorted(b.name for b in _ab) == _bn
    _db = max(float(np.abs(np.array(_ab[n].matrix_local, float) - _R["bone_matrix"][i]).max()) for i, n in enumerate(_bn)) if _okb else None
    motion["bones"] = {"names_identical": bool(_okb), "max_rest_matrix_difference": _db}
    motion_same = bool(_okb and _db <= 1e-6 and all(motion[k]["vertex_groups_identical_by_name"] and motion[k]["max_weight_difference"] <= 1e-6 and motion[k]["shape_key_names_identical"]
                                                    and motion[k]["max_shape_key_difference_mm"] <= 0.0005 for k in ("ARM_A_Body", "ARM_A_Garments")))
    assert motion_same, "the candidate shown does NOT move like the saved %s (weights / shape keys / bones differ): %s" % (version, json.dumps(motion))
rep = {"schema": "lead-arm-candidate-pose-measure/4", "label": str(ARGS.get("label", "")), "pose": str(STATE.get("pose_label", "neutral")),
       "candidate_binding": {"version": version, "candidate_sha256": man["candidate_sha256"], "dependency_digest": man["dependency_digest"]},
       "in_session_body_equals_the_saved_file (rest coordinates hash against its read-back)": same, "in_session_motion_state_equals_the_saved_file (weights by group name, shape keys, rest bones; against the saved file's arrays)": (None if TRIAL else dict(motion, equal=motion_same)), "original": "byte copy of z4m 2039ce4a, never saved", "figures": {}}


def posed(ob):
    e = ob.evaluated_get(dg); me = e.to_mesh()
    co = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3).astype(float)
    me.calc_loop_triangles()
    tri = np.empty(len(me.loop_triangles) * 3, np.int32); me.loop_triangles.foreach_get("vertices", tri); tri = tri.reshape(-1, 3)
    e.to_mesh_clear()
    return co, tri


def weights(ob, names):
    idx = {g.index: g.name for g in ob.vertex_groups}
    W = {n: np.zeros(len(ob.data.vertices)) for n in names}
    for v in ob.data.vertices:
        for ge in v.groups:
            n = idx.get(ge.group)
            if n in W:
                W[n][v.index] = ge.weight
    return W


RAYS = [Vector(v).normalized() for v in ((0.31, 0.2, 0.93), (-0.4, 0.83, -0.39), (0.77, -0.6, 0.2), (-0.12, -0.5, -0.86), (-0.9, 0.1, 0.42))]


def contact(tco, ttri, region_of_face, pts):
    """pts against a (nearly closed) surface: inside by majority of ray parities; depth / clearance = distance to the nearest surface point; region = that face's region"""
    res = {"tested": int(len(pts))}
    if len(pts) == 0 or len(ttri) == 0:
        return res
    bvh = BVHTree.FromPolygons([Vector(p) for p in tco.tolist()], ttri.tolist())
    by = {}
    for p in pts:
        P = Vector(p.tolist()); votes = 0
        for d in RAYS:
            n = 0; o = P.copy()
            for _ in range(64):
                hit = bvh.ray_cast(o, d)
                if hit[0] is None:
                    break
                n += 1; o = hit[0] + d * 1e-5
            votes += n % 2
        loc, nor, fi, dist = bvh.find_nearest(P)
        reg = region_of_face[fi]
        r = by.setdefault(reg, {"inside": 0, "deepest_mm": 0.0, "min_clearance_mm": None})
        if votes >= 3:
            r["inside"] += 1; r["deepest_mm"] = max(r["deepest_mm"], round(dist * 1000, 1))
        else:
            r["min_clearance_mm"] = round(dist * 1000, 1) if r["min_clearance_mm"] is None else min(r["min_clearance_mm"], round(dist * 1000, 1))
    res["by_nearest_region"] = by
    return res


for fig, an, bn, gn in (("original", "Armature", "Lord_Z_Base_Body", "Lord_Z_Garments"), ("candidate", "ARM_A_Armature", "ARM_A_Body", "ARM_A_Garments")):
    arm, body, gar = bpy.data.objects.get(an), bpy.data.objects.get(bn), bpy.data.objects.get(gn)
    if not arm:
        continue
    rest = np.empty(len(body.data.vertices) * 3, np.float32); body.data.shape_keys.key_blocks[0].data.foreach_get("co", rest); rest = rest.reshape(-1, 3).astype(float)
    co, tri = posed(body)
    co = co                                                              # object space of the figure (the display offset is on the armature object, not in these coordinates)
    names = ["Head", "Neck", "Chest", "UpperChest", "Spine", "Hips"] + [s + k for s in ("Left", "Right") for k in ("UpperArm", "LowerArm", "Hand", "Shoulder")] + [b.name for b in arm.data.bones if any(k in b.name for k in ("Thumb", "Index", "Middle", "Ring", "Little"))]
    rest = np.empty(len(body.data.vertices) * 3, np.float32); body.data.shape_keys.key_blocks[0].data.foreach_get("co", rest); rest = rest.reshape(-1, 3).astype(float)
    W = weights(body, names)
    Wp = weights(bpy.data.objects["Lord_Z_Base_Body"], names)            # set definitions come from the ORIGINAL's weights, for both figures
    npar = len(bpy.data.objects["Lord_Z_Base_Body"].data.vertices)
    if len(body.data.vertices) > npar:                                   # the candidate's added vertices are all on the two forearms
        extra = len(body.data.vertices) - npar
        Wp = {k: np.concatenate([v, np.zeros(extra)]) for k, v in Wp.items()}
        for sd_, sg_ in (("Left", 1.0), ("Right", -1.0)):
            Wp[sd_ + "LowerArm"][npar:] = (sg_ * rest[npar:, 0] > 0).astype(float)
    W = Wp                                                               # from here on every set is defined by the original's weights
    head_v = W["Head"] > 0.6
    torso_w = W["Chest"] + W["UpperChest"] + W["Spine"] + W["Hips"] + W["Neck"]
    torso_v = torso_w > 0.85
    head_tri = tri[head_v[tri].all(1)]; torso_tri = tri[torso_v[tri].all(1)]
    gco, gtri = posed(gar)
    gW = weights(gar, ["Neck", "UpperChest", "Chest", "LeftShoulder", "RightShoulder"])
    collar_v = (gW["Neck"] + gW["UpperChest"] + gW["Chest"] + gW["LeftShoulder"] + gW["RightShoulder"] > 0.6) & (gco[:, 2] > 1.25)
    collar_tri = gtri[collar_v[gtri].all(1)]
    pm = lambda n: np.array(arm.pose.bones[n].matrix.translation)
    pt = lambda n: np.array(arm.pose.bones[n].tail)
    head_top = float(co[head_v][:, 2].max()) if head_v.any() else None
    f = {"head_top_z_m": round(head_top, 4), "shoulder_joint_span_mm": round(float(np.linalg.norm(pm("LeftUpperArm") - pm("RightUpperArm"))) * 1000, 1),
         "rest_shoulder_joint_span_mm": round(float(np.linalg.norm(np.array(arm.data.bones["LeftUpperArm"].head_local) - np.array(arm.data.bones["RightUpperArm"].head_local))) * 1000, 1), "sides": {}}
    for side, sg in (("Left", 1.0), ("Right", -1.0)):
        u = pm(side + "LowerArm") - pm(side + "UpperArm"); u /= np.linalg.norm(u)
        fo = pm(side + "Hand") - pm(side + "LowerArm"); fo /= np.linalg.norm(fo)
        fing = sum(W[n] for n in names if n.startswith(side) and any(k in n for k in ("Thumb", "Index", "Middle", "Ring", "Little")))
        chain_w = W[side + "UpperArm"] + W[side + "LowerArm"] + W[side + "Hand"] + fing
        lower_v = (W[side + "LowerArm"] + W[side + "Hand"] + fing) > 0.9
        upper_v = (chain_w >= 0.5) & (W[side + "UpperArm"] > 0.45)
        # by geometry: skin around the upper-arm shaft at rest (from 70 mm beyond the joint to 30 mm short of the elbow, within 95 mm of the shaft), whatever its weights
        _Js, _Je = np.array(arm.data.bones[side + "UpperArm"].head_local), np.array(arm.data.bones[side + "LowerArm"].head_local)
        _u = (_Je - _Js) / np.linalg.norm(_Je - _Js)
        _ts = (rest - _Js) @ _u
        upper_geo = (_ts > 0.07) & (_ts < np.linalg.norm(_Je - _Js) - 0.03) & (np.linalg.norm((rest - _Js) - np.outer(_ts, _u), axis=1) < 0.095) & (sg * rest[:, 0] > 0.1) & (chain_w > 0.2)
        own = chain_w > 0.2                                               # the target is skin the arm chain barely carries: torso, head, the other arm (the collar bone's skin is torso)
        ttri = tri[~own[tri].any(1)]
        oth = "Right" if side == "Left" else "Left"
        o_arm = W[oth + "UpperArm"] + W[oth + "LowerArm"] + W[oth + "Hand"]
        vreg = np.where(W["Head"] > 0.5, 0, np.where(o_arm > 0.5, 2, 1))
        regname = ["head", "torso_neck_legs", "other_arm"]
        freg = [regname[int(np.bincount(vreg[t], minlength=3).argmax())] for t in ttri]
        c_lower = contact(co, ttri, freg, co[lower_v]); c_upper = contact(co, ttri, freg, co[upper_v]); c_geo = contact(co, ttri, freg, co[upper_geo])
        c_collar = contact(gco, collar_tri, ["collar"] * len(collar_tri), co[lower_v | upper_v]) if len(collar_tri) else {}
        tips = np.array([pt(side + k + "Distal") for k in ("Index", "Middle", "Ring", "Little")])
        f["sides"][side] = {
            "upper_arm_elevation_from_hanging_deg": round(float(np.degrees(np.arccos(np.clip(-u[2], -1, 1)))), 1), "upper_arm_forward_component": round(float(-u[1]), 3), "upper_arm_outward_component": round(float(sg * u[0]), 3),
            "elbow_angle_between_shafts_deg": round(float(np.degrees(np.arccos(np.clip(u @ fo, -1, 1)))), 1),
            "shoulder_joint_xyz_m": [round(float(x), 4) for x in pm(side + "UpperArm")], "wrist_xyz_m": [round(float(x), 4) for x in pm(side + "Hand")],
            "wrist_above_head_top_mm": round(float(pm(side + "Hand")[2] - head_top) * 1000, 1), "wrist_from_midline_mm (positive = own side)": round(float(sg * pm(side + "Hand")[0]) * 1000, 1),
            "fingertips_from_midline_mm (min, positive = own side)": round(float((sg * tips[:, 0]).min()) * 1000, 1),
            "pose_rotations_wxyz": {k: [round(float(x), 6) for x in arm.pose.bones[side + k].rotation_quaternion] for k in ("Shoulder", "UpperArm", "LowerArm", "Hand")},
            "contact_of_forearm_and_hand_with_the_rest_of_the_body": c_lower, "contact_of_upper_arm_with_the_rest_of_the_body": c_upper,
            "contact_of_upper_arm_BY_GEOMETRY_with_the_rest_of_the_body": c_geo,
            "arm_skin_vs_collar_surface (open surface: inside counts are indicative only)": c_collar}
    rep["figures"][fig] = f
dst.write_text(json.dumps(rep, indent=1))
