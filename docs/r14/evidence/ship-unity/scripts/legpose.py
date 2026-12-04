"""Pose both legs of the ship blend to measured angles (hip flexion from vertical, knee flexion; + toward the front, avatar frame) and score the trouser deformation.
spec json: {blend, out_json, weights_npz (optional: W (n, bones) for garment vertices + names), poses: [[name, hip_deg, knee_deg]], render_dir (optional), trouser_verts: N}
metrics per pose (left leg trouser vertices below z 0.62 at rest, i.e. the legs):
  radius_ratio_p95 / p05: posed distance to the posed leg polyline (hip-knee-ankle) / rest distance   (1 = unchanged; p95 high = ballooning, p05 low = collapse)
  area_ratio_p95 / p99 / max: posed face area / rest face area over the leg faces (stretch)
  clip_body_frac: fraction of leg trouser vertices inside the posed body surface (signed distance < 0 via closest-point normal test)
"""
import bpy, sys, json, math, numpy as np, mathutils
from mathutils.bvhtree import BVHTree

spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
bpy.ops.wm.open_mainfile(filepath=spec["blend"])
g = bpy.data.objects["Lord_Z_Garments"]; body = bpy.data.objects["Lord_Z_Base_Body"]; arm = bpy.data.objects["Armature"]
NT = spec.get("trouser_verts", 3466)
arm0 = bpy.data.objects["Armature"]
HELP = spec.get("helpers", [])      # [{name, parent, at (bone whose head is the joint), source, fraction}]
if HELP:
    bpy.context.view_layer.objects.active = arm0
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm0.data.edit_bones
    for hd in HELP:
        b = eb.new(hd["name"]); j = eb[hd["at"]].head.copy(); b.head = j; b.tail = j + mathutils.Vector((0, 0, -0.06)); b.parent = eb[hd["parent"]]; b.use_connect = False
    bpy.ops.object.mode_set(mode="OBJECT")
if spec.get("weights_npz"):
    z = np.load(spec["weights_npz"]); W = z["W"]; names = [str(x) for x in z["names"]]
    for vg in list(g.vertex_groups):
        g.vertex_groups.remove(vg)
    for nme in names:
        g.vertex_groups.new(name=nme)
    for j, nme in enumerate(names):
        col = W[:, j]
        for w in np.unique(np.round(col[col > 1e-5], 4)):
            idx = np.flatnonzero(np.round(col, 4) == w)
            g.vertex_groups[nme].add([int(i) for i in idx], float(w), "REPLACE")
dg = bpy.context.evaluated_depsgraph_get()


def evaluated(obj):
    bpy.context.view_layer.update()
    dg2 = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(dg2)
    me = ev.to_mesh()
    V = np.array([tuple(v.co) for v in me.vertices]); me.calc_loop_triangles(); F = np.array([tuple(t.vertices) for t in me.loop_triangles])
    ev.to_mesh_clear()
    return V, F


for pb in arm.pose.bones:
    pb.rotation_mode = "QUATERNION"; pb.rotation_quaternion = (1, 0, 0, 0); pb.location = (0, 0, 0)
V0, F0 = evaluated(g)
B0, BF0 = evaluated(body)
leg = (np.arange(len(V0)) < NT) & (V0[:, 0] > 0.02) & (V0[:, 2] < 0.62)
hipz = (np.arange(len(V0)) < NT) & (V0[:, 2] >= 0.62) & (V0[:, 2] < 1.0)
hipF = np.all(hipz[F0], axis=1)
legF = np.all(leg[F0[F0.max(1) < NT]] if False else leg[F0], axis=1)
ax_x = mathutils.Vector((1, 0, 0))


def joints(side):
    L = "Left" if side == "L" else "Right"
    h = arm.pose.bones[L + "UpperLeg"].head; k = arm.pose.bones[L + "LowerLeg"].head; a = arm.pose.bones[L + "Foot"].head
    return np.array(h), np.array(k), np.array(a)


def rot_about(pb, point, ang_rad):
    R = mathutils.Matrix.Translation(point) @ mathutils.Matrix.Rotation(ang_rad, 4, "X") @ mathutils.Matrix.Translation(-point)
    pb.matrix = R @ pb.matrix


def thigh_angle(side):
    h, k, a = joints(side)
    v = k - h
    return math.degrees(math.atan2(-v[1], -v[2]))        # front is -Y: flexion + when the knee moves to -Y (toward the front)


def knee_angle(side):
    h, k, a = joints(side)
    u, w = h - k, a - k
    c = np.dot(u, w) / (np.linalg.norm(u) * np.linalg.norm(w))
    return 180.0 - math.degrees(math.acos(max(-1, min(1, c))))


def seg_dist(P, A, B):
    AB = B - A; t = np.clip(((P - A) @ AB) / (AB @ AB), 0, 1); return np.linalg.norm(P - (A + t[:, None] * AB), axis=1)


def polyline_dist(P, h, k, a):
    return np.minimum(seg_dist(P, h, k), seg_dist(P, k, a))


def tri_area(V, F):
    t = V[F]; return np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) / 2


hr0, kr0, ar0 = joints("L")
rest_rad = polyline_dist(V0[leg], hr0, kr0, ar0)
rest_area = tri_area(V0, F0)
dumped = {}
out = {"convention": "hip_flexion = angle of thigh (hip->knee) from down, + toward the front (-Y); knee_flexion = 180 - angle(hip-knee, ankle-knee)", "poses": []}
for pose_row in spec["poses"]:
    name = pose_row[0]
    hipd = {"Left": pose_row[1], "Right": pose_row[1] if len(pose_row) < 5 else pose_row[3]}
    kneed = {"Left": pose_row[2], "Right": pose_row[2] if len(pose_row) < 5 else pose_row[4]}
    for pb in arm.pose.bones:
        pb.rotation_quaternion = (1, 0, 0, 0); pb.location = (0, 0, 0)
    bpy.context.view_layer.update()
    def drive(pb, measure, target):
        d = target - measure()
        rot_about(pb, pb.head.copy(), math.radians(d)); bpy.context.view_layer.update()
        applied = d
        if abs(measure() - target) > 1.0:
            rot_about(pb, pb.head.copy(), math.radians(-2 * d)); bpy.context.view_layer.update(); applied = -d
        return applied
    for L in ("Left", "Right"):
        side = "L" if L == "Left" else "R"
        if hipd[L]:
            aph = drive(arm.pose.bones[L + "UpperLeg"], lambda: thigh_angle(side), hipd[L])
            for hd in HELP:
                if hd["name"].startswith(L) and hd["parent"] == "Hips":
                    hp = arm.pose.bones[hd["name"]]
                    rot_about(hp, hp.head.copy(), math.radians(aph * hd["fraction"])); bpy.context.view_layer.update()
        if kneed[L]:
            ap = drive(arm.pose.bones[L + "LowerLeg"], lambda: knee_angle(side), kneed[L])
            for hd in HELP:
                if hd["name"].startswith(L):
                    hp = arm.pose.bones[hd["name"]]
                    rot_about(hp, hp.head.copy(), math.radians(ap * hd["fraction"])); bpy.context.view_layer.update()
    if spec.get('key_values') is not None:
        kb = g.data.shape_keys.key_blocks
        for k in kb: k.value = 0.0
        for kn, kv in spec['key_values'].get(name, {}).items(): kb[kn].value = kv
        bpy.context.view_layer.update()
    V, F = evaluated(g)
    Bv, Bf = evaluated(body)
    h, k, a = joints("L")
    rad = polyline_dist(V[leg], h, k, a)
    ratio = rad / np.maximum(rest_rad, 1e-4)
    ar = tri_area(V, F)[legF] / np.maximum(rest_area[legF], 1e-12)
    # body clip: ray parity against the posed body is heavy; use BVH nearest + normal sign
    bvh = BVHTree.FromPolygons([tuple(v) for v in Bv], [tuple(p) for p in Bf])
    inside = 0
    for p in V[leg]:
        loc, nrm, idx, dist = bvh.find_nearest(mathutils.Vector(p))
        if loc is not None and (mathutils.Vector(p) - loc).dot(nrm) < -0.0005:
            inside += 1
    ahip = tri_area(V, F)[hipF] / np.maximum(rest_area[hipF], 1e-12)
    inside_h = 0
    for p in V[hipz]:
        loc, nrm, idx, dist = bvh.find_nearest(mathutils.Vector(p))
        if loc is not None and (mathutils.Vector(p) - loc).dot(nrm) < -0.0005:
            inside_h += 1
    out["poses"].append({"hip_area_p95": float(np.percentile(ahip, 95)), "hip_area_p99": float(np.percentile(ahip, 99)), "hip_area_max": float(ahip.max()), "hip_clip_frac": inside_h / max(hipz.sum(), 1), "pose": name, "hip_flexion_left": thigh_angle("L"), "hip_flexion_right": thigh_angle("R"), "knee_flexion_left": knee_angle("L"), "knee_flexion_right": knee_angle("R"),
                         "radius_ratio_p05": float(np.percentile(ratio, 5)), "radius_ratio_p95": float(np.percentile(ratio, 95)), "radius_ratio_max": float(ratio.max()),
                         "area_ratio_p95": float(np.percentile(ar, 95)), "area_ratio_p99": float(np.percentile(ar, 99)), "area_ratio_max": float(ar.max()), "clip_body_frac": inside / max(leg.sum(), 1)})
    if spec.get("render_dir"):
        sc = bpy.context.scene
        sc.render.engine = "BLENDER_WORKBENCH"; sc.render.resolution_x = 520; sc.render.resolution_y = 620
        sc.display.shading.light = "STUDIO"; sc.display.shading.color_type = "TEXTURE"
        for o in bpy.data.objects:
            if o.name in ("Lord_Z_Base_Body", "Lord_Z_Garments"):
                o.hide_render = False
            elif o.type != "CAMERA":
                o.hide_render = True
        if "ReviewCam" not in bpy.data.objects:
            cam = bpy.data.cameras.new("ReviewCam"); cam.type = "ORTHO"; cam.ortho_scale = 1.5
            co = bpy.data.objects.new("ReviewCam", cam); sc.collection.objects.link(co)
        co = bpy.data.objects["ReviewCam"]; sc.camera = co
        for vn, dv in (("side", (1, 0, 0.03)), ("threeq", (0.7, -0.75, 0.15))):
            d = mathutils.Vector(dv).normalized(); t = mathutils.Vector((0, 0, 0.65)); co.location = t + d * 4; co.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
            sc.render.filepath = spec["render_dir"] + "\\" + name + "_" + vn + ".png"; bpy.ops.render.render(write_still=True)
    if spec.get("dump_mats"):
        mats = []
        for b in arm.data.bones:
            pb = arm.pose.bones[b.name]
            mats.append(np.array(pb.matrix @ b.matrix_local.inverted()))
        dumped.setdefault("mats", []).append(np.array(mats)); dumped.setdefault("pose_names", []).append(name)
        dumped.setdefault("BV", []).append(Bv); 
    if spec.get("save_posed"):
        np.savez(spec["save_posed"] % name, V=V, F=F, BV=Bv, BF=Bf)
json.dump(out, open(spec["out_json"], "w"), indent=1)
if spec.get("dump_mats"):
    np.savez(spec["dump_mats"], mats=np.array(dumped["mats"]), pose_names=np.array(dumped["pose_names"]), bone_names=np.array([b.name for b in arm.data.bones]), BV=np.array(dumped["BV"]), BF=Bf, V0=V0, F0=F0, B0=B0)
print("LEGPOSE OK")
