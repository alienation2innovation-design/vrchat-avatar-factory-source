"""WHERE a cross-body contact is (read-only, the pose both figures are in NOW): for the candidate's given side, the upper-arm skin samples (set fixed by the original's
weights) that lie inside the rest of the body, deepest first: where each sits on the arm (distance along the shaft from the shoulder joint, side of the arm), and what
it is inside: the nearest torso vertex, its rest position, its distance from the shoulder joint, and the bones that carry it.  ARGS: side=left|right  out=<json, new>"""
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
OUT = D / "candidate"; dst = OUT / str(ARGS["out"]); assert not dst.exists()
side = "Left" if str(ARGS["side"]).lower() == "left" else "Right"; sg = 1.0 if side == "Left" else -1.0
arm, body, orig = bpy.data.objects["ARM_A_Armature"], bpy.data.objects["ARM_A_Body"], bpy.data.objects["Lord_Z_Base_Body"]
dg = bpy.context.evaluated_depsgraph_get()
e = body.evaluated_get(dg); me = e.to_mesh()
co = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3).astype(float)
me.calc_loop_triangles(); tri = np.empty(len(me.loop_triangles) * 3, np.int32); me.loop_triangles.foreach_get("vertices", tri); tri = tri.reshape(-1, 3); e.to_mesh_clear()
rest = np.empty(len(body.data.vertices) * 3, np.float32); body.data.shape_keys.key_blocks[0].data.foreach_get("co", rest); rest = rest.reshape(-1, 3).astype(float)
npar = len(orig.data.vertices)


def wmat(ob):
    names = [g.name for g in ob.vertex_groups]; W = np.zeros((len(ob.data.vertices), len(names)), np.float32)
    for v in ob.data.vertices:
        for ge in v.groups:
            W[v.index, ge.group] = ge.weight
    return names, W


pn, pW = wmat(orig); cn, cW = wmat(body)
chain_cols = [i for i, n in enumerate(pn) if n.startswith(side) and any(k in n for k in ("UpperArm", "LowerArm", "Hand", "Thumb", "Index", "Middle", "Ring", "Little"))]
chain = np.zeros(len(rest)); chain[:npar] = pW[:, chain_cols].sum(1); chain[npar:] = (sg * rest[npar:, 0] > 0).astype(float)
Js, Je = np.array(arm.data.bones[side + "UpperArm"].head_local), np.array(arm.data.bones[side + "LowerArm"].head_local)
u = (Je - Js) / np.linalg.norm(Je - Js); ts = (rest - Js) @ u
geo = (ts > 0.07) & (ts < np.linalg.norm(Je - Js) - 0.03) & (np.linalg.norm((rest - Js) - np.outer(ts, u), axis=1) < 0.095) & (sg * rest[:, 0] > 0.1) & (chain > 0.2)
if str(ARGS.get("set", "upper")) == "forearm":                       # the forearm and hand instead of the upper arm
    Jw = np.array(arm.data.bones[side + "Hand"].head_local); fdir = (Jw - Je) / np.linalg.norm(Jw - Je)
    geo = (chain > 0.5) & (((rest - Je) @ fdir) > 0.02)
    ts = (rest - Je) @ fdir
ttri = tri[~(chain > 0.2)[tri].any(1)]
bvh = BVHTree.FromPolygons([Vector(p) for p in co.tolist()], ttri.tolist())
RAYS = [Vector(v).normalized() for v in ((0.31, 0.2, 0.93), (-0.4, 0.83, -0.39), (0.77, -0.6, 0.2), (-0.12, -0.5, -0.86), (-0.9, 0.1, 0.42))]
rows = []
for i in np.where(geo)[0]:
    P = Vector(co[i].tolist()); votes = 0
    for d in RAYS:
        n = 0; o = P.copy()
        for _ in range(64):
            hit = bvh.ray_cast(o, d)
            if hit[0] is None:
                break
            n += 1; o = hit[0] + d * 1e-5
        votes += n % 2
    if votes >= 3:
        loc, nor, fi, dist = bvh.find_nearest(P)
        tv = ttri[fi]; j = int(tv[np.argmin(np.linalg.norm(co[tv] - np.array(loc), axis=1))])
        top = sorted(((float(cW[j, k]), cn[k]) for k in np.where(cW[j] > 0.02)[0]), reverse=True)[:4]
        rows.append({"depth_mm": round(dist * 1000, 1), "arm_vertex": int(i), "along_shaft_from_joint_mm": round(float(ts[i]) * 1000, 1), "arm_rest_xyz": [round(float(x), 3) for x in rest[i]],
                     "inside_torso_vertex": j, "torso_rest_xyz": [round(float(x), 3) for x in rest[j]], "torso_vertex_from_the_shoulder_joint_mm": round(float(np.linalg.norm(rest[j] - Js)) * 1000, 1),
                     "torso_vertex_bones": [[n_, round(w_, 3)] for w_, n_ in top]})
rows.sort(key=lambda r: -r["depth_mm"])
d_ = np.array([r["torso_vertex_from_the_shoulder_joint_mm"] for r in rows]) if rows else np.zeros(0)
dst.write_text(json.dumps({"schema": "lead-arm-candidate-contact-location/1", "pose": str(STATE.get("pose_label", "")), "side": side, "samples_inside": len(rows),
                           "torso_contact_distance_from_the_shoulder_joint_mm (min, median, max)": [round(float(x), 1) for x in (d_.min(), np.median(d_), d_.max())] if len(rows) else None,
                           "torso_rest_z_range_m": [round(float(min(r["torso_rest_xyz"][2] for r in rows)), 3), round(float(max(r["torso_rest_xyz"][2] for r in rows)), 3)] if rows else None,
                           "deepest": rows[:8]}, indent=1))
