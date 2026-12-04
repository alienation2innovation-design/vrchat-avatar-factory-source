"""CROSS-BODY CORRECTIVE SHAPE on the separate candidate body only (hypothesis H3).  In the pose the candidate is in NOW (one arm reaching across the chest), the chest
skin that the arm has sunk under is moved inward until the arm lies in front of it, the displacement is smoothed over the surface so the chest yields as a shallow
hollow, not a slot, and the result is stored as ONE new shape key `<name>` (value 0 at rest: the rest form is unchanged).  Only torso skin is moved: no arm vertex, no
hand vertex, nothing the arm chains carry by more than 20 percent, nothing on the head or neck.  Garment vertices are not moved here.
ARGS: side=left|right  name=<shape key name>  margin_mm=<gap left between chest and arm, default 2>  smooth=<passes, default 12>  out=<json, new>"""
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
OUT = D / "candidate"; dst = OUT / str(ARGS["out"]); assert not dst.exists()
side = "Left" if str(ARGS["side"]).lower() == "left" else "Right"; sg = 1.0 if side == "Left" else -1.0
name = str(ARGS["name"]); margin = float(ARGS.get("margin_mm", 2.0)) / 1000.0
MAXD = float(ARGS.get("max_depth_mm", 60.0)) / 1000.0
arm, body, orig = bpy.data.objects["ARM_A_Armature"], bpy.data.objects["ARM_A_Body"], bpy.data.objects["Lord_Z_Base_Body"]
me = body.data
assert me.shape_keys.key_blocks.get(name) is None, "the shape key exists"
dg = bpy.context.evaluated_depsgraph_get()
e = body.evaluated_get(dg); pm = e.to_mesh()
co = np.empty(len(pm.vertices) * 3, np.float32); pm.vertices.foreach_get("co", co); co = co.reshape(-1, 3).astype(float)
nr = np.empty(len(pm.vertices) * 3, np.float32); pm.vertices.foreach_get("normal", nr); nr = nr.reshape(-1, 3).astype(float)
pm.calc_loop_triangles(); tri = np.empty(len(pm.loop_triangles) * 3, np.int32); pm.loop_triangles.foreach_get("vertices", tri); tri = tri.reshape(-1, 3)
ed = np.empty(len(pm.edges) * 2, np.int32); pm.edges.foreach_get("vertices", ed); ed = ed.reshape(-1, 2); e.to_mesh_clear()
rest = np.empty(len(me.vertices) * 3, np.float32); me.shape_keys.key_blocks[0].data.foreach_get("co", rest); rest = rest.reshape(-1, 3).astype(float)
npar = len(orig.data.vertices)
gn = [g.name for g in body.vertex_groups]; W = np.zeros((len(me.vertices), len(gn)), np.float32)
for v in me.vertices:
    for ge in v.groups:
        W[v.index, ge.group] = ge.weight
ARMK = ("UpperArm", "LowerArm", "Hand", "Thumb", "Index", "Middle", "Ring", "Little")
on = lambda s_: [i for i, n in enumerate(gn) if n.startswith(s_) and any(k in n for k in ARMK)]
chain = W[:, on(side)].sum(1); any_arm = W[:, on("Left") + on("Right")].sum(1)
arm_tri = tri[(chain > 0.5)[tri].all(1)]
bvh = BVHTree.FromPolygons([Vector(p) for p in co.tolist()], arm_tri.tolist())
torso = (any_arm < 0.2) & (W[:, [i for i, n in enumerate(gn) if n in ("Head", "Neck")]].sum(1) < 0.2)
arm_pts = co[chain > 0.5]
cand = np.where(torso & (co[:, 2] > arm_pts[:, 2].min() - 0.08) & (co[:, 2] < arm_pts[:, 2].max() + 0.08))[0]
depth = np.zeros(len(co))
for i in cand:
    P = Vector(co[i].tolist()); n = Vector(nr[i].tolist())
    # is the arm UNDER this chest point?  walk inward along the chest surface normal and find where the arm surface is last crossed
    o = P + n * 0.004; t_far = None; hits = 0
    for _ in range(8):
        h = bvh.ray_cast(o, -n, 0.07)
        if h[0] is None or (P - h[0]).dot(n) > MAXD:                  # only an arm lying just under this skin counts (never one seen through the body)
            break
        hits += 1; t_far = (P - h[0]).dot(n); o = h[0] - n * 1e-4
    if hits >= 1 and t_far is not None and t_far > -0.004:
        depth[i] = max(0.0, t_far + margin)
raw = depth.copy()
nb = [[] for _ in range(len(co))]
for a_, b_ in ed:
    nb[a_].append(b_); nb[b_].append(a_)
region = np.where(torso)[0]
d = depth.copy()
for _ in range(int(float(ARGS.get("smooth", 12)))):
    avg = d.copy()
    for i in region:
        if nb[i]:
            avg[i] = 0.5 * d[i] + 0.5 * float(np.mean(d[nb[i]]))
    d = np.where(torso, np.maximum(avg, raw), 0.0)                    # smoothing may only ADD room: every point stays at least as deep as the arm needs
d[d < 0.0004] = 0.0
moved = np.where(d > 0)[0]
delta_posed = -nr * d[:, None]
# back to the rest space: each moved vertex has its own blended bone transform (torso bones are unposed here, so this is the identity except near the shoulder)
PB = {pb.name: (np.array(pb.matrix) @ np.linalg.inv(np.array(arm.data.bones[pb.name].matrix_local)))[:3, :3] for pb in arm.pose.bones if pb.name in gn}
delta_rest = np.zeros_like(delta_posed)
for i in moved:
    Mx = np.zeros((3, 3))
    for k in np.where(W[i] > 1e-4)[0]:
        Mx += W[i, k] * PB.get(gn[k], np.eye(3))
    delta_rest[i] = np.linalg.solve(Mx, delta_posed[i])
kb = body.shape_key_add(name=name, from_mix=False)
b = np.empty(len(me.vertices) * 3, np.float32); me.shape_keys.key_blocks[0].data.foreach_get("co", b); b = b.reshape(-1, 3)
b[moved] += delta_rest[moved].astype(np.float32)
kb.data.foreach_set("co", b.ravel()); kb.value = 0.0; kb.slider_min = 0.0; kb.slider_max = 1.0
me.update()
Js = np.array(arm.data.bones[side + "UpperArm"].head_local)
dist = np.linalg.norm(rest[moved] - Js, axis=1) if len(moved) else np.zeros(1)
dst.write_text(json.dumps({"schema": "lead-arm-candidate-crossbody-corrective/1", "shape_key": name, "side": side, "authored_in_pose": str(STATE.get("pose_label", "")), "margin_mm": margin * 1000,
    "vertices_moved": int(len(moved)), "vertices_needing_it_before_smoothing": int((raw > 0).sum()), "max_inward_mm": round(float(d.max()) * 1000, 2), "mean_inward_mm_where_moved": round(float(d[moved].mean()) * 1000, 2) if len(moved) else 0.0,
    "moved_vertices_arm_chain_weight_max": round(float(any_arm[moved].max()), 4) if len(moved) else 0.0, "moved_vertices_added_by_forearm_subdivision": int((moved >= npar).sum()),
    "moved_rest_bbox_m": [[round(float(x), 3) for x in rest[moved].min(0)], [round(float(x), 3) for x in rest[moved].max(0)]] if len(moved) else None,
    "moved_distance_from_shoulder_joint_mm (min, max)": [round(float(dist.min()) * 1000, 1), round(float(dist.max()) * 1000, 1)],
    "moved_on_the_other_side_of_the_midline": int((sg * rest[moved, 0] < 0).sum()) if len(moved) else 0, "shape_keys_now": len(me.shape_keys.key_blocks)}, indent=1))
