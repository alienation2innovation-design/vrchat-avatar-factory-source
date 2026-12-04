"""CROSS-BODY CORRECTIVE SHAPE from SEVERAL poses of one sweep (hypothesis H4), on the separate candidate body only.
mode=need   In the pose the candidate is in NOW: for the chest skin the reaching arm lies just under, how far inward it must move for the arm to lie in front of it
            (plus `margin_mm`), divided by `w`, the activation value the shape will have in this pose.  The per-vertex maximum over all calls is kept in STATE (and
            the call is listed), so that at every recorded pose  activation x shape >= what that pose needs.
mode=make   The accumulated field is smoothed over the torso surface (smoothing may only add room), and stored as ONE new shape key `<name>` along the REST surface
            normals (value 0 at rest: the rest form is unchanged).  Only torso skin moves: nothing the arm chains carry by more than 20 percent, nothing on the head or
            neck, nothing on the other side of the midline beyond `midline_mm`.  Garment vertices are not moved.
ARGS: mode=need|make  side=left|right  [w=<activation in this pose>]  [name=<shape key>]  [margin_mm=2]  [max_depth_mm=60]  [smooth=10]  [midline_mm=25]  [out=<json, new, for make>]"""
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
OUT = D / "candidate"
side = "Left" if str(ARGS["side"]).lower() == "left" else "Right"; sg = 1.0 if side == "Left" else -1.0
mode = str(ARGS["mode"]); margin = float(ARGS.get("margin_mm", 2.0)) / 1000.0; MAXD = float(ARGS.get("max_depth_mm", 60.0)) / 1000.0
arm, body, orig = bpy.data.objects["ARM_A_Armature"], bpy.data.objects["ARM_A_Body"], bpy.data.objects["Lord_Z_Base_Body"]
me = body.data
gn = [g.name for g in body.vertex_groups]; W = np.zeros((len(me.vertices), len(gn)), np.float32)
for v in me.vertices:
    for ge in v.groups:
        W[v.index, ge.group] = ge.weight
ARMK = ("UpperArm", "LowerArm", "Hand", "Thumb", "Index", "Middle", "Ring", "Little")
on = lambda s_: [i for i, n in enumerate(gn) if n.startswith(s_) and any(k in n for k in ARMK)]
chain = W[:, on(side)].sum(1); any_arm = W[:, on("Left") + on("Right")].sum(1)
headneck = W[:, [i for i, n in enumerate(gn) if n in ("Head", "Neck")]].sum(1)
torso = (any_arm < 0.6) & (headneck < 0.5)
rest = np.empty(len(me.vertices) * 3, np.float32); me.shape_keys.key_blocks[0].data.foreach_get("co", rest); rest = rest.reshape(-1, 3).astype(float)
torso &= (sg * rest[:, 0] > -0.045)
_sm = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
# soft limits instead of cut-offs: toward the shoulder (the skin belongs to the arm), toward the neck, and across the midline the shape fades out over a distance
allow = _sm(1.0 - any_arm / 0.6) * _sm(1.0 - headneck / 0.5) * _sm((sg * rest[:, 0] + 0.040) / 0.060)
acc = STATE.setdefault("corrective_acc", {}).setdefault(side, {"need": np.zeros(len(me.vertices)), "poses": []})
if mode == "need":
    if "w" in ARGS:
        w = float(ARGS["w"])
    else:                                                             # the activation this pose will have: from the proximity signal the pose step computed
        p0, p1 = float(ARGS.get("p0", 0.50)), float(ARGS.get("p1", 0.72))
        w = float(np.clip((STATE["proximity"][side] - p0) / (p1 - p0), 0, 1))
    active = w >= float(ARGS.get("min_w", 0.35))                       # a pose in which the shape is barely on may not dictate its depth (dividing a need by a small activation would dig a pit)
    dg = bpy.context.evaluated_depsgraph_get()
    e = body.evaluated_get(dg); pm = e.to_mesh()
    co = np.empty(len(pm.vertices) * 3, np.float32); pm.vertices.foreach_get("co", co); co = co.reshape(-1, 3).astype(float)
    nr = np.empty(len(pm.vertices) * 3, np.float32); pm.vertices.foreach_get("normal", nr); nr = nr.reshape(-1, 3).astype(float)
    pm.calc_loop_triangles(); tri = np.empty(len(pm.loop_triangles) * 3, np.int32); pm.loop_triangles.foreach_get("vertices", tri); tri = tri.reshape(-1, 3); e.to_mesh_clear()
    arm_tri = tri[(chain > 0.5)[tri].all(1)]
    bvh = BVHTree.FromPolygons([Vector(p) for p in co.tolist()], arm_tri.tolist())
    arm_pts = co[chain > 0.5]
    # the NEED is read only on true chest skin (arm share under 20 percent): skin at the shoulder is continuous with the arm, so the arm is always 'just under' it and
    # counting it dug a hollow at the shoulder that no contact asked for (trial h8).  The finished shape may still fade INTO that skin (the taper), it is not measured there.
    cand = np.where(torso & (any_arm < 0.2) & (co[:, 2] > arm_pts[:, 2].min() - 0.08) & (co[:, 2] < arm_pts[:, 2].max() + 0.08))[0]
    need = np.zeros(len(co))
    for i in cand:
        P = Vector(co[i].tolist()); n = Vector(nr[i].tolist())
        o = P + n * 0.004; t_far = None
        for _ in range(8):
            h = bvh.ray_cast(o, -n, 0.07)
            if h[0] is None or (P - h[0]).dot(n) > MAXD:              # only an arm lying just under this skin counts (never one seen through the body)
                break
            t_far = (P - h[0]).dot(n); o = h[0] - n * 1e-4
        if t_far is not None and t_far > -0.004:
            need[i] = max(0.0, t_far + margin)
    if active:
        acc["need"] = np.maximum(acc["need"], need / w)
    acc["poses"].append({"pose": str(STATE.get("pose_label", "")), "proximity": STATE.get("proximity", {}).get(side), "activation": round(w, 3), "used": bool(active),
                         "vertices_needing_room": int((need > 0).sum()), "max_need_mm": round(float(need.max()) * 1000, 2),
                         "uncovered (the shape is not active in this pose)": bool((not active) and need.max() > 0)})
else:
    name = str(ARGS["name"]); dst = OUT / str(ARGS["out"]); assert not dst.exists() and me.shape_keys.key_blocks.get(name) is None
    raw = acc["need"].copy()
    ne = len(me.edges); ed = np.empty(ne * 2, np.int32); me.edges.foreach_get("vertices", ed); ed = ed.reshape(-1, 2)
    nb = [[] for _ in range(len(me.vertices))]
    for a_, b_ in ed:
        nb[a_].append(b_); nb[b_].append(a_)
    CAP = float(ARGS.get("cap_mm", 35.0)) / 1000.0                    # the chest may yield this much and no more: a hollow, not a pit
    region = np.where(torso)[0]
    d = np.minimum(raw, CAP)
    for _ in range(int(float(ARGS.get("dilate", 4)))):                  # widen first (each ring a little shallower), so that smoothing afterwards leaves the core deep enough
        grown = d.copy()
        for i in region:
            if nb[i]:
                grown[i] = max(d[i], 0.92 * float(np.max(d[nb[i]])))
        d = np.where(torso, grown, 0.0)
    for _ in range(int(float(ARGS.get("smooth", 30)))):                 # then a plain surface smoothing: no vertex keeps a step against its neighbours
        avg = d.copy()
        for i in region:
            if nb[i]:
                avg[i] = 0.5 * d[i] + 0.5 * float(np.mean(d[nb[i]]))
        d = np.where(torso, avg, 0.0)
    d = np.minimum(d, CAP) * allow
    for _ in range(int(float(ARGS.get("smooth_after", 6)))):            # and once more after the fades, so the fades themselves leave no edge
        avg = d.copy()
        for i in region:
            if nb[i]:
                avg[i] = 0.5 * d[i] + 0.5 * float(np.mean(d[nb[i]]))
        d = np.where(torso, avg, 0.0)
    d[d < 0.0004] = 0.0
    steps = np.array([abs(d[a_] - d[b_]) for a_, b_ in ed if d[a_] > 0 or d[b_] > 0]) if len(ed) else np.zeros(1)
    moved = np.where(d > 0)[0]
    vn = np.empty(len(me.vertices) * 3, np.float32); me.vertex_normals.foreach_get("vector", vn); vn = vn.reshape(-1, 3).astype(float)   # rest normals (the armature is in rest for `make`)
    kb = body.shape_key_add(name=name, from_mix=False)
    b = np.empty(len(me.vertices) * 3, np.float32); me.shape_keys.key_blocks[0].data.foreach_get("co", b); b = b.reshape(-1, 3)
    # ONE common direction for the whole hollow (the mean inward direction of the skin that needs room), not each vertex's own normal: across the creases between the
    # chest muscles the normals diverge, and moving along them crumpled the surface (trials h7b to h7d)
    core = np.where(raw > 0.005)[0]
    inward = -(vn[core] * raw[core, None]).sum(0); inward /= np.linalg.norm(inward)
    b[moved] += (inward[None, :] * d[moved, None]).astype(np.float32)
    kb.data.foreach_set("co", b.ravel()); kb.value = 0.0; kb.slider_min = 0.0; kb.slider_max = 1.0
    me.update()
    Js = np.array(arm.data.bones[side + "UpperArm"].head_local)
    dist = np.linalg.norm(rest[moved] - Js, axis=1) if len(moved) else np.zeros(1)
    npar = len(orig.data.vertices)
    np.savez_compressed(OUT / (str(ARGS["out"])[:-5] + ".npz"), depth=d.astype(np.float32), raw=raw.astype(np.float32), normals=vn.astype(np.float32))
    dst.write_text(json.dumps({"schema": "lead-arm-candidate-crossbody-corrective/2", "shape_key": name, "side": side, "authored_from_poses": acc["poses"], "margin_mm": margin * 1000, "max_depth_seen_mm": MAXD * 1000,
        "vertices_moved": int(len(moved)), "vertices_needing_room_before_smoothing": int((raw > 0).sum()), "max_inward_mm": round(float(d.max()) * 1000, 2), "mean_inward_mm_where_moved": round(float(d[moved].mean()) * 1000, 2) if len(moved) else 0.0,
        "moved_vertices_arm_chain_weight_max": round(float(any_arm[moved].max()), 4) if len(moved) else 0.0, "moved_vertices_added_by_forearm_subdivision": int((moved >= npar).sum()),
        "moved_rest_bbox_m": [[round(float(x), 3) for x in rest[moved].min(0)], [round(float(x), 3) for x in rest[moved].max(0)]] if len(moved) else None,
        "moved_distance_from_shoulder_joint_mm (min, max)": [round(float(dist.min()) * 1000, 1), round(float(dist.max()) * 1000, 1)],
        "moved_beyond_the_midline": int((sg * rest[moved, 0] < 0).sum()) if len(moved) else 0, "cap_mm": CAP * 1000, "largest_step_between_neighbouring_vertices_mm": round(float(steps.max()) * 1000, 2), "shape_keys_now": len(me.shape_keys.key_blocks),
        "direction": "one common inward direction: " + str([round(float(x), 3) for x in inward]), "rest_form_unchanged": "the key is 0 at rest; the Basis coordinates are not touched"}, indent=1))
    STATE["corrective_acc"].pop(side, None)
