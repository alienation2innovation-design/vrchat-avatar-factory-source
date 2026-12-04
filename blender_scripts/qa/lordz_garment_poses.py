"""READ-ONLY pose test of rebuilt garments on the ACTUAL body, hands and armature.

    blender -b <candidate.blend> --python blender_scripts/qa/lordz_garment_poses.py -- <spec.json> <out.json> [<render-dir>]

spec: {"garments": {"Garment_Vest": ["arm_raise_front", ...]}, "centre": [0,0,1.2]}

For each pose the armature is posed by world-space rotations about bone heads (never the approved rest data: the file is not saved), the depsgraph is evaluated, and for every listed garment
  * clipping_mm       how far any inner-wall vertex sinks into ITS OWN reference skin face: at rest every inner vertex is anchored to its nearest body face (index + normal); in the pose the vertex is measured against the DEFORMED anchor triangle (never against whichever face happens to be nearest, which flips between the approved body's thin legacy sheets); sink = max(0, signed distance at rest - signed distance in the pose) and never beyond the face's plane (negative signed distance counts in full),
  * stretch_max       the largest edge-length ratio of the posed garment against its rest length (a skinned cloth that tears or collapses shows here),
  * stretch_p99,
  * ok                clipping_mm <= 2.0 and stretch_max <= 1.6.
Optionally a front and a side render of every pose is written to <render-dir>.  Poses are definitions in this file (rotation axis in world space, angle, bones); an unknown pose name is an error."""
import json
import math
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

SPEC = json.load(open(sys.argv[sys.argv.index("--") + 1]))
OUT = sys.argv[sys.argv.index("--") + 2]
RENDER = sys.argv[sys.argv.index("--") + 3] if len(sys.argv) > sys.argv.index("--") + 3 else None
C = Vector(SPEC.get("centre", [0, 0, 1.2]))
arm = bpy.data.objects["Beeruz_Armature"]
body = bpy.data.objects["Beeruz_Body"]
CLIP_MAX_MM, STRETCH_MAX = 2.0, 1.6

X, Y, Z = Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1))


def side_sign(side):
    return 1.0 if side == "Left" else -1.0


def bone_axis(name):
    b = arm.pose.bones[name]
    return (Vector(b.tail) - Vector(b.head)).normalized()


# Standard humanoid ranges (degrees from the A-pose rest): arm raise lateral 60, overhead 110, front 80; elbow flex 90; forearm twist 50; wrist flex / extend 60; hip flex 80; knee flex 80.
# pose name -> list of (bone, world axis, degrees) ; the angle is the rotation about the axis through the bone head
def pose_defs():
    d = {"rest": []}
    for side in ("Left", "Right"):
        s = side_sign(side)
        up, low, hand = f"{side}UpperArm", f"{side}LowerArm", f"{side}Hand"
        d.setdefault("arm_raise_lateral", []).append((up, Y, -60.0 * s))        # the arm points to +/-x and slightly down; raising it about the front-back axis
        d.setdefault("arm_raise_overhead", []).append((up, Y, -110.0 * s))
        d.setdefault("arm_raise_front", []).append((up, Z, -80.0 * s))
        d.setdefault("elbow_flex_90", []).append((low, Z, -90.0 * s))
        d.setdefault("wrist_flexion", []).append((hand, "flex", 60.0))
        d.setdefault("wrist_extension", []).append((hand, "flex", -60.0))
        d.setdefault("forearm_twist", []).append((low, "axis", 50.0))
        for ang in (30.0, 55.0):
            d.setdefault(f"wrist_flexion_{int(ang)}", []).append((hand, "flex", ang))
            d.setdefault(f"wrist_extension_{int(ang)}", []).append((hand, "flex", -ang))
        # fist and spread: the finger bones curl about the hand's own flexion axis (the same axis and sign as wrist flexion); the fingers fan about the palm normal.  Both are viewing/clipping poses (approximate: the curl axis is not re-derived per finger).
        for dg in ("Thumb", "Index", "Middle", "Ring", "Little"):
            for link, ang in (("Proximal", 80.0 if dg != "Thumb" else 30.0), ("Intermediate", 95.0 if dg != "Thumb" else 40.0), ("Distal", 70.0 if dg != "Thumb" else 35.0)):
                d.setdefault("fist", []).append((f"{side}{dg}{link}", "flex", ang))
        for dg, ang in (("Index", -12.0), ("Middle", -4.0), ("Ring", 4.0), ("Little", 12.0)):
            d.setdefault("spread", []).append((f"{side}{dg}Proximal", "palm", ang * s))
        d.setdefault("elbow_bent", []).append((low, Z, -75.0 * s))
        leg, shin = f"{side}UpperLeg", f"{side}LowerLeg"
        d.setdefault("hip_flex", []).append((leg, X, -80.0))
        d.setdefault("knee_flex", []).append((shin, X, 80.0))
    return d


def reset_pose():
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = (1, 0, 0, 0)
        pb.location = (0, 0, 0)
        pb.scale = (1, 1, 1)
    bpy.context.view_layer.update()


def apply_pose(items):
    for bone, axis, deg in items:
        pb = arm.pose.bones[bone]
        head = arm.matrix_world @ Vector(pb.head)
        if isinstance(axis, str):
            a = (arm.matrix_world.to_3x3() @ (Vector(pb.tail) - Vector(pb.head))).normalized()
            if axis == "palm":
                fl = a.cross(Z).normalized()
                axis_v = a.cross(fl).normalized()            # the palm normal (perpendicular to the finger bone and its flexion axis)
            else:
                axis_v = a if axis == "axis" else a.cross(Z).normalized()
        else:
            axis_v = axis
        R = Matrix.Rotation(math.radians(deg * SPEC.get("angle_scale", 1.0)), 4, axis_v)
        T = Matrix.Translation(head)
        pb.matrix = arm.matrix_world.inverted() @ (T @ R @ T.inverted()) @ arm.matrix_world @ pb.matrix
        bpy.context.view_layer.update()


def evaluated_world(obj):
    dg = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(dg)
    me = ev.to_mesh()
    V = np.array([tuple(obj.matrix_world @ v.co) for v in me.vertices])
    me.calc_loop_triangles()
    T = np.array([t.vertices[:] for t in me.loop_triangles])
    return V, T, me, ev


def rest_edges(obj):
    me = obj.data
    E = np.empty(len(me.edges) * 2, np.int64)
    me.edges.foreach_get("vertices", E)
    return E.reshape(-1, 2)


results = {}
poses = pose_defs()
garments = {g: (v["poses"] if isinstance(v, dict) else v) for g, v in SPEC["garments"].items()}
frames = {g: v for g, v in SPEC["garments"].items() if isinstance(v, dict)}      # per-garment inner-wall frame: {"centre": point, "axis": direction} (a tube's inner wall looks at its AXIS LINE, a torso garment's at the torso centre)
# rest geometry and inner-wall classification (faces looking at the torso axis)
rest = {}
V0_rest = {}
for g in garments:
    o = bpy.data.objects[g]
    reset_pose()
    V0, T0, me0, ev0 = evaluated_world(o)
    inner = set()
    gparts = frames.get(g, {}).get("parts")
    for p in me0.polygons:
        c_ = Vector(p.center)
        if gparts:                      # a garment of several parts in one object (the trousers): the inner wall of each part looks at that part's own axis
            pt_ = next((q for q in gparts if q["select"].get("zmin", -9) <= c_.z <= q["select"].get("zmax", 9) and q["select"].get("xmin", -9) <= c_.x <= q["select"].get("xmax", 9)), gparts[0])
            a_ = Vector(pt_["axis"]).normalized()
            o_ = Vector(pt_["centre"])
            ref = o_ + a_ * (c_ - o_).dot(a_)
            if (c_ - ref).dot(Vector(p.normal)) < 0:
                inner.update(p.vertices)
            continue
        if g in frames and frames[g].get("axis"):
            a_ = Vector(frames[g]["axis"]).normalized()
            o_ = Vector(frames[g]["centre"])
            ref = o_ + a_ * (c_ - o_).dot(a_)
        else:
            ref = Vector(frames[g]["centre"]) if g in frames else C
        if (c_ - ref).dot(Vector(p.normal)) < 0:
            inner.update(p.vertices)
    E = rest_edges(o)
    L0 = np.linalg.norm(V0[E[:, 0]] - V0[E[:, 1]], axis=1)
    rest[g] = {"inner": sorted(inner), "E": E, "L0": L0}
    V0_rest[g] = V0
    ev0.to_mesh_clear()
names = sorted({p for ps in garments.values() for p in ps} | {"rest"}, key=lambda x: (x != "rest", x))
anchors = {}
for pname in names:
    if pname not in poses:
        raise SystemExit(f"unknown pose {pname}")
    reset_pose()
    apply_pose(poses[pname])
    bV, bT, bme, bev = evaluated_world(body)
    bvh = BVHTree.FromPolygons([Vector(v) for v in bV], [tuple(t) for t in bT])
    for g, plist in garments.items():
        if pname not in plist and pname != "rest":
            continue
        o = bpy.data.objects[g]
        V, T, me, ev = evaluated_world(o)
        if pname == "rest":
            anchors[g] = {}
            for vi in rest[g]["inner"]:
                loc, nor, idx, dist = bvh.find_nearest(Vector(V[vi]))
                if loc is not None:
                    anchors[g][vi] = (idx, float((Vector(V[vi]) - loc).dot(nor)))
            ag = frames.get(g, {}).get("anchor_groups")
            if ag:
                # a garment is anchored to the body faces it is worn on: for the trousers the faces weighted to the hips and legs (the tail, which passes behind the legs and stays behind them, is not what the cloth lies on)
                wl_ = np.array([sum(gg.weight for gg in v.groups if any(k in body.vertex_groups[gg.group].name for k in ag["contains"])) for v in body.data.vertices])
                keep_t = [i for i, t in enumerate(bT) if float(wl_[list(t)].mean()) >= ag["min_mean"]]
                abvh_ = BVHTree.FromPolygons([Vector(v) for v in bV], [tuple(bT[i]) for i in keep_t])
                anchors[g] = {}
                for vi in rest[g]["inner"]:
                    loc, nor, idx, dist = abvh_.find_nearest(Vector(V[vi]))
                    if loc is not None:
                        anchors[g][vi] = (keep_t[idx], float((Vector(V[vi]) - loc).dot(nor)))
                anchors[g + "#info"] = {"anchor_faces": len(keep_t), "faces": int(len(bT)), "groups": ag["contains"], "min_mean": ag["min_mean"]}
            la = frames.get(g, {}).get("anchor_look_away")
            if la:
                # a tube garment (a cuff) is anchored to the body faces it is worn on: those that look AWAY from its axis line (the census's own definition; the approved body's thin legacy sheets and inward leftovers are not what the cloth lies on)
                Cc_, Ac_ = Vector(la["centre"]), Vector(la["axis"]).normalized()
                keep_t = []
                for ti, t_ in enumerate(bT):
                    a3, b3, c3_ = (Vector(bV[k]) for k in t_)
                    cen3 = (a3 + b3 + c3_) / 3
                    n3 = (b3 - a3).cross(c3_ - a3)
                    ref3 = Cc_ + Ac_ * (cen3 - Cc_).dot(Ac_)
                    if (cen3 - ref3).dot(n3) > 0.0:
                        keep_t.append(ti)
                abvh_ = BVHTree.FromPolygons([Vector(v) for v in bV], [tuple(bT[i]) for i in keep_t])
                anchors[g] = {}
                for vi in rest[g]["inner"]:
                    loc, nor, idx, dist = abvh_.find_nearest(Vector(V[vi]))
                    if loc is not None:
                        anchors[g][vi] = (keep_t[idx], float((Vector(V[vi]) - loc).dot(nor)))
                anchors[g + "#info"] = {"anchor_faces": len(keep_t), "faces": int(len(bT)), "rule": "look away from the garment's axis line"}
            so = frames.get(g, {}).get("skin_only")
            if so:
                # SKIN anchors: the body faces that are not the old clothing the retopology fused into the body.  Such a face is recognised by its weights (more than half to the leg or shoulder bones: old trousers, sash and flap volumes swing with them), the skin under a belt is weighted to hips and spine.
                wl = np.array([sum(gg.weight for gg in v.groups if any(k in body.vertex_groups[gg.group].name for k in so["groups_contain"])) for v in body.data.vertices])
                keep_t = [i for i, t in enumerate(bT) if float(wl[list(t)].mean()) <= so["max_mean"]]
                abvh = BVHTree.FromPolygons([Vector(v) for v in bV], [tuple(bT[i]) for i in keep_t])
                skin_anchors = {}
                for vi in rest[g]["inner"]:
                    loc, nor, idx, dist = abvh.find_nearest(Vector(V[vi]))
                    if loc is not None:
                        skin_anchors[vi] = (keep_t[idx], float((Vector(V[vi]) - loc).dot(nor)))
                anchors[g + "#skin"] = skin_anchors
                anchors[g + "#info"] = {"legacy_faces_excluded": int(len(bT) - len(keep_t)), "faces": int(len(bT))}
        from mathutils.geometry import closest_point_on_tri
        def penetration_of(anchor_set):
            out_ = {}
            for vi, (fidx, s_rest) in anchor_set.items():
                a_, b_, c_ = (Vector(bV[k]) for k in bT[fidx])
                q = Vector(V[vi])
                loc = closest_point_on_tri(q, a_, b_, c_)
                n = (b_ - a_).cross(c_ - a_)
                n = n.normalized() if n.length > 1e-12 else Vector((0, 0, 1))
                s_now = (q - loc).dot(n)
                out_[vi] = (max(0.0, s_rest - s_now) if s_rest < 0 else max(0.0, -s_now)) * 1000
            return out_
        pen_all = penetration_of(anchors[g])
        pen = penetration_of(anchors[g + "#skin"]) if (g + "#skin") in anchors else pen_all
        if (g + "#info") in anchors and (g + "#skin") not in anchors:
            pass
        E = rest[g]["E"]
        L = np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1)
        ratio = L / np.maximum(rest[g]["L0"], 1e-7)
        ok_edges = rest[g]["L0"] > 1.5e-3          # cloth edges only: the sub-millimetre edges of the rim bevel are not cloth (a 0.01 weight difference over 0.15 mm is a ratio, not a tear)
        st = ratio[ok_edges]
        vals = np.array(list(pen.values())) if pen else np.zeros(1)
        entry = {"clipping_mm": float(vals.max()), "clipping_p99_mm": float(np.percentile(vals, 99)), "stretch_max": float(st.max()), "stretch_p99": float(np.percentile(st, 99)), "compress_min": float(st.min())}
        wc = sorted(((v, vi) for vi, v in pen.items()), reverse=True)[:6]
        entry["worst_clipping"] = [{"rest_mm": [round(float(x), 1) for x in V0_rest[g][vi] * 1000], "pose_mm": [round(float(x), 1) for x in V[vi] * 1000], "clip_mm": round(float(c), 1)} for c, vi in wc]
        order = np.argsort(-ratio * ok_edges)[:6]
        entry["worst_edges"] = [{"rest_mm": [round(float(x), 1) for x in (V0_rest[g][E[i, 0]] * 1000)], "ratio": round(float(ratio[i]), 2), "rest_len_mm": round(float(rest[g]["L0"][i]) * 1000, 2),
                                 "groups_a": sorted(((o.vertex_groups[gg.group].name, round(gg.weight, 2)) for gg in o.data.vertices[int(E[i, 0])].groups), key=lambda t: -t[1])[:3],
                                 "groups_b": sorted(((o.vertex_groups[gg.group].name, round(gg.weight, 2)) for gg in o.data.vertices[int(E[i, 1])].groups), key=lambda t: -t[1])[:3]} for i in order]
        if (g + "#info") in anchors and (g + "#skin") not in anchors:
            entry["clipping_basis"] = "anchored to the body faces the garment is worn on: " + json.dumps(anchors[g + "#info"])
        if (g + "#skin") in anchors:
            va = np.array(list(pen_all.values())) if pen_all else np.zeros(1)
            entry["clipping_all_body_faces_mm"] = float(va.max())
            entry["clipping_basis"] = "SKIN anchors (legacy leg/shoulder-weighted body faces excluded: " + json.dumps(anchors[g + "#info"]) + "); the unrestricted figure over every body face is clipping_all_body_faces_mm"
        entry["ok"] = bool(entry["clipping_mm"] <= CLIP_MAX_MM and entry["stretch_max"] <= STRETCH_MAX)
        results.setdefault(g, {})[pname] = entry
        ev.to_mesh_clear()
    if RENDER:
        sc = bpy.context.scene
        sc.render.engine = "BLENDER_WORKBENCH"
        sc.render.resolution_x = sc.render.resolution_y = 900
        sc.display.shading.light = "STUDIO"
        sc.display.shading.color_type = "OBJECT"
        for ob in bpy.data.objects:
            if ob.type == "MESH":
                ob.color = (0.85, 0.25, 0.25, 1) if ob.name in garments else (0.7, 0.7, 0.7, 1)
        cam = bpy.data.objects.get("pose_cam") or bpy.data.objects.new("pose_cam", bpy.data.cameras.new("pose_cam"))
        if cam.name not in sc.collection.objects:
            sc.collection.objects.link(cam)
        sc.camera = cam
        cam.data.type = "ORTHO"
        cam.data.ortho_scale = 2.2
        for vname, loc, rot in (("front", (0, -3, 1.15), (math.pi / 2, 0, 0)), ("side", (3, 0, 1.15), (math.pi / 2, 0, math.pi / 2))):
            cam.location = loc
            cam.rotation_euler = rot
            sc.render.filepath = f"{RENDER}/{pname}_{vname}.png"
            bpy.ops.render.render(write_still=True)
    bev.to_mesh_clear()
reset_pose()
json.dump(results, open(OUT, "w"), indent=1)
print("GARMENT POSES WRITTEN", OUT, json.dumps({g: {p: (round(e["clipping_mm"], 2), round(e["stretch_max"], 2), e["ok"]) for p, e in d.items()} for g, d in results.items()}))
