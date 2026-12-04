"""ARM SIDE OF THE CROSS-BODY CORRECTIVE (hypothesis H10), on the separate candidate body only.  The chest part of `ARM_A_CrossBody_<Side>` already exists (k02).
With that chest part ACTIVE as the pose step set it, the inner upper arm may still lie inside the chest at a deep reach, because the chest is not allowed to give
more than its cap.  Real arms give too: the soft inner upper arm flattens where it presses on the chest.
mode=need   In the pose the candidate is in NOW: for each UPPER-ARM skin vertex of the reaching arm that lies inside the torso, the displacement that would bring it to
            the chest surface (plus `margin_mm`), turned back into the arm's rest frame, divided by the shape's activation in this pose.  Kept in STATE as a per-vertex
            maximum length and a summed direction.
mode=make   The lengths are capped at `cap_mm`, widened and smoothed over the arm's surface, faded out toward the shoulder and the elbow, and ADDED to the existing
            shape key along ONE common direction in the arm's rest frame.  Only upper-arm skin moves: nothing beyond 40 mm short of the elbow, no forearm, no hand,
            no torso skin.  Value 0 is still the unchanged rest form.
ARGS: mode=need|make  side=left|right  [key=ARM_A_CrossBody | ARM_A_CrossBodyDeep (the second stage; its value in the pose is the activation)]  [cap_mm=16]  [margin_mm=1]  [out=<json, new, for make>]"""
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
OUT = D / "candidate"
side = "Left" if str(ARGS["side"]).lower() == "left" else "Right"; sg = 1.0 if side == "Left" else -1.0
mode = str(ARGS["mode"]); margin = float(ARGS.get("margin_mm", 1.0)) / 1000.0
arm, body, orig = bpy.data.objects["ARM_A_Armature"], bpy.data.objects["ARM_A_Body"], bpy.data.objects["Lord_Z_Base_Body"]
me = body.data
kb = me.shape_keys.key_blocks.get(str(ARGS.get("key", "ARM_A_CrossBody")) + "_" + side)
assert kb is not None, "the chest part of the corrective must exist first"
gn = [g.name for g in body.vertex_groups]; W = np.zeros((len(me.vertices), len(gn)), np.float32)
for v in me.vertices:
    for ge in v.groups:
        W[v.index, ge.group] = ge.weight
ARMK = ("UpperArm", "LowerArm", "Hand", "Thumb", "Index", "Middle", "Ring", "Little")
col = lambda names: [i for i, n in enumerate(gn) if n in names]
any_arm = W[:, [i for i, n in enumerate(gn) if any(k in n for k in ARMK) and (n.startswith("Left") or n.startswith("Right"))]].sum(1)
upper_w = W[:, col([side + "UpperArm"])].sum(1)
rest = np.empty(len(me.vertices) * 3, np.float32); me.shape_keys.key_blocks[0].data.foreach_get("co", rest); rest = rest.reshape(-1, 3).astype(float)
Js, Je = np.array(arm.data.bones[side + "UpperArm"].head_local), np.array(arm.data.bones[side + "LowerArm"].head_local)
Lu = float(np.linalg.norm(Je - Js)); u = (Je - Js) / Lu
ts = (rest - Js) @ u
radial = np.linalg.norm((rest - Js) - np.outer(ts, u), axis=1)
upper = (upper_w > 0.6) & (ts > 0.05) & (ts < Lu - 0.04) & (radial < 0.10) & (sg * rest[:, 0] > 0.1)      # upper-arm skin only: not the shoulder cap, not the elbow, never the forearm or hand
sm = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
fade = sm((ts - 0.05) / 0.04) * sm((Lu - 0.04 - ts) / 0.04) * sm((upper_w - 0.6) / 0.3)
acc = STATE.setdefault("arm_yield_acc_" + str(ARGS.get("key", "ARM_A_CrossBody")), {}).setdefault(side, {"need": np.zeros(len(me.vertices)), "dir": np.zeros(3), "poses": []})
if mode == "need":
    w = float(kb.value)
    dg = bpy.context.evaluated_depsgraph_get()
    e = body.evaluated_get(dg); pm = e.to_mesh()
    co = np.empty(len(pm.vertices) * 3, np.float32); pm.vertices.foreach_get("co", co); co = co.reshape(-1, 3).astype(float)
    pm.calc_loop_triangles(); tri = np.empty(len(pm.loop_triangles) * 3, np.int32); pm.loop_triangles.foreach_get("vertices", tri); tri = tri.reshape(-1, 3); e.to_mesh_clear()
    ttri = tri[(any_arm < 0.2)[tri].all(1)]                            # the torso as it is NOW, chest part of the shape included
    bvh = BVHTree.FromPolygons([Vector(p) for p in co.tolist()], ttri.tolist())
    RAYS = [Vector(v).normalized() for v in ((0.31, 0.2, 0.93), (-0.4, 0.83, -0.39), (0.77, -0.6, 0.2), (-0.12, -0.5, -0.86), (-0.9, 0.1, 0.42))]
    Rp = (np.array(arm.pose.bones[side + "UpperArm"].matrix) @ np.linalg.inv(np.array(arm.data.bones[side + "UpperArm"].matrix_local)))[:3, :3]
    n_in, mx = 0, 0.0
    if w >= 0.35:
        for i in np.where(upper)[0]:
            P = Vector(co[i].tolist()); votes = 0
            for d in RAYS:
                n = 0; o = P.copy()
                for _ in range(64):
                    h = bvh.ray_cast(o, d)
                    if h[0] is None:
                        break
                    n += 1; o = h[0] + d * 1e-5
                votes += n % 2
            if votes >= 3:
                loc, nor, _, dist = bvh.find_nearest(P)
                if dist < 0.06:
                    disp = (np.array(loc) - co[i]) + np.array(nor) * margin        # to the chest surface, in the pose
                    dr = Rp.T @ disp                                              # in the arm's rest frame (upper-arm skin follows the upper arm)
                    L = float(np.linalg.norm(dr))
                    acc["need"][i] = max(acc["need"][i], L / w)
                    acc["dir"] += dr
                    n_in += 1; mx = max(mx, L)
    acc["poses"].append({"pose": str(STATE.get("pose_label", "")), "activation": round(w, 3), "used": bool(w >= 0.35), "arm_vertices_inside_the_chest": n_in, "deepest_mm": round(mx * 1000, 2)})
else:
    dst = OUT / str(ARGS["out"]); assert not dst.exists()
    CAP = float(ARGS.get("cap_mm", 16.0)) / 1000.0
    raw = acc["need"].copy()
    ne = len(me.edges); ed = np.empty(ne * 2, np.int32); me.edges.foreach_get("vertices", ed); ed = ed.reshape(-1, 2)
    nb = [[] for _ in range(len(me.vertices))]
    for a_, b_ in ed:
        nb[a_].append(b_); nb[b_].append(a_)
    region = np.where(upper)[0]
    d = np.minimum(raw, CAP)
    for _ in range(3):
        grown = d.copy()
        for i in region:
            if nb[i]:
                grown[i] = max(d[i], 0.9 * float(np.max(d[nb[i]])))
        d = np.where(upper, grown, 0.0)
    for _ in range(14):
        avg = d.copy()
        for i in region:
            if nb[i]:
                avg[i] = 0.5 * d[i] + 0.5 * float(np.mean(d[nb[i]]))
        d = np.where(upper, avg, 0.0)
    d = np.minimum(d, CAP) * fade
    d[d < 0.0004] = 0.0
    moved = np.where(d > 0)[0]
    direction = acc["dir"] / np.linalg.norm(acc["dir"]) if np.linalg.norm(acc["dir"]) > 0 else np.zeros(3)
    b = np.empty(len(me.vertices) * 3, np.float32); kb.data.foreach_get("co", b); b = b.reshape(-1, 3)
    b[moved] += (direction[None, :] * d[moved, None]).astype(np.float32)
    kb.data.foreach_set("co", b.ravel()); me.update()
    steps = np.array([abs(d[a_] - d[b_]) for a_, b_ in ed if d[a_] > 0 or d[b_] > 0]) if len(moved) else np.zeros(1)
    npar = len(orig.data.vertices)
    low = W[:, col([side + "LowerArm", side + "Hand"])].sum(1)
    dst.write_text(json.dumps({"schema": "lead-arm-candidate-crossbody-arm-yield/1", "shape_key": kb.name, "side": side, "authored_from_poses": acc["poses"], "cap_mm": CAP * 1000,
        "vertices_moved": int(len(moved)), "arm_vertices_needing_it": int((raw > 0).sum()), "max_mm": round(float(d.max()) * 1000, 2), "mean_mm_where_moved": round(float(d[moved].mean()) * 1000, 2) if len(moved) else 0.0,
        "largest_step_between_neighbouring_vertices_mm": round(float(steps.max()) * 1000, 2), "direction_in_the_arm_rest_frame": [round(float(x), 3) for x in direction],
        "moved_along_the_upper_arm_mm_from_the_joint (min, max)": [round(float(ts[moved].min()) * 1000, 1), round(float(ts[moved].max()) * 1000, 1)] if len(moved) else None, "upper_arm_length_mm": round(Lu * 1000, 1),
        "moved_vertices_forearm_or_hand_weight_max": round(float(low[moved].max()), 4) if len(moved) else 0.0, "moved_vertices_added_by_forearm_subdivision": int((moved >= npar).sum()),
        "rest_form_unchanged": "the key is 0 at rest; the Basis coordinates are not touched"}, indent=1))
    STATE["arm_yield_acc_" + str(ARGS.get("key", "ARM_A_CrossBody"))].pop(side, None)
