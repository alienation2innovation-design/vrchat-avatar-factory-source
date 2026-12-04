"""MEASURE the pose both figures are in NOW (read-only: evaluated meshes are read, nothing is changed).  For the original and the candidate, each side:
  achieved upper-arm elevation from hanging (deg, 0 = straight down, 180 = straight up) and its forward share; shoulder-joint span; wrist and fingertip positions relative
  to the head top and the midline; and CONTACT: the deepest penetration / smallest clearance between the arm's skin (forearm + hand, upper arm separately) and the head,
  the torso and the collar garment (signed distance to the nearest surface point: negative = inside).
ARGS: label=<name>  out=<json under candidate/, new>"""
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
OUT = D / "candidate"
dst = OUT / str(ARGS["out"])
assert not dst.exists()
dg = bpy.context.evaluated_depsgraph_get()
rep = {"schema": "lead-arm-candidate-pose-measure/1", "label": str(ARGS.get("label", "")), "pose": str(STATE.get("pose_label", "neutral")), "figures": {}}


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
    co, tri = posed(body)
    co = co                                                              # object space of the figure (the display offset is on the armature object, not in these coordinates)
    names = ["Head", "Neck", "Chest", "UpperChest", "Spine", "Hips"] + [s + k for s in ("Left", "Right") for k in ("UpperArm", "LowerArm", "Hand", "Shoulder")] + [b.name for b in arm.data.bones if any(k in b.name for k in ("Thumb", "Index", "Middle", "Ring", "Little"))]
    W = weights(body, names)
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
        lower_v = (W[side + "LowerArm"] + W[side + "Hand"] + fing) > 0.9
        upper_v = W[side + "UpperArm"] > 0.9
        own = (W[side + "UpperArm"] + W[side + "LowerArm"] + W[side + "Hand"] + fing + W[side + "Shoulder"]) > 0.35
        ttri = tri[~own[tri].any(1)]
        oth = "Right" if side == "Left" else "Left"
        o_arm = W[oth + "UpperArm"] + W[oth + "LowerArm"] + W[oth + "Hand"]
        vreg = np.where(W["Head"] > 0.5, 0, np.where(o_arm > 0.5, 2, 1))
        regname = ["head", "torso_neck_legs", "other_arm"]
        freg = [regname[int(np.bincount(vreg[t], minlength=3).argmax())] for t in ttri]
        c_lower = contact(co, ttri, freg, co[lower_v]); c_upper = contact(co, ttri, freg, co[upper_v])
        c_collar = contact(gco, collar_tri, ["collar"] * len(collar_tri), co[lower_v | upper_v]) if len(collar_tri) else {}
        tips = np.array([pt(side + k + "Distal") for k in ("Index", "Middle", "Ring", "Little")])
        f["sides"][side] = {
            "upper_arm_elevation_from_hanging_deg": round(float(np.degrees(np.arccos(np.clip(-u[2], -1, 1)))), 1), "upper_arm_forward_component": round(float(-u[1]), 3), "upper_arm_outward_component": round(float(sg * u[0]), 3),
            "elbow_angle_between_shafts_deg": round(float(np.degrees(np.arccos(np.clip(u @ fo, -1, 1)))), 1),
            "shoulder_joint_xyz_m": [round(float(x), 4) for x in pm(side + "UpperArm")], "wrist_xyz_m": [round(float(x), 4) for x in pm(side + "Hand")],
            "wrist_above_head_top_mm": round(float(pm(side + "Hand")[2] - head_top) * 1000, 1), "wrist_from_midline_mm (positive = own side)": round(float(sg * pm(side + "Hand")[0]) * 1000, 1),
            "fingertips_from_midline_mm (min, positive = own side)": round(float((sg * tips[:, 0]).min()) * 1000, 1),
            "contact_of_forearm_and_hand_with_the_rest_of_the_body": c_lower, "contact_of_upper_arm_with_the_rest_of_the_body": c_upper,
            "arm_skin_vs_collar_surface (open surface: inside counts are indicative only)": c_collar}
    rep["figures"][fig] = f
dst.write_text(json.dumps(rep, indent=1))
