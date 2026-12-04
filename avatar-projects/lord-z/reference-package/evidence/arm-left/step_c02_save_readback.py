"""SAVE the three candidate objects to a NEW versioned file (the session and the opened z4m copy are not saved), then READ THEM BACK from that file and compare the saved
data with the design and with the parent: positions, every skin weight, the arm bones, what moved outside the arms, and the hands in their own local coordinates.
The read-back copies are removed again; the record is candidate/readback_<name>.json.  ARGS: name=<file stem>  design=<npz>"""
import hashlib
import numpy as np
NS = globals()
OUT = D / "candidate"
stem = str(ARGS["name"]); design = str(ARGS.get("design", "design_a3_full.npz"))
p = OUT / (stem + "_NOT_APPLIED.blend")
assert not p.exists(), "never overwrites"
objs = {k: bpy.data.objects[n] for k, n in (("arm", "ARM_A_Armature"), ("body", "ARM_A_Body"), ("garments", "ARM_A_Garments"))}
loc = objs["arm"].location.copy()
objs["arm"].location = (0.0, 0.0, 0.0)                                   # the saved candidate stands at the origin; the sideways offset is only this session's display
for pb in objs["arm"].pose.bones:
    pb.rotation_mode = "QUATERNION"; pb.rotation_quaternion = (1, 0, 0, 0); pb.location = (0, 0, 0); pb.scale = (1, 1, 1)
bpy.context.view_layer.update()
bpy.data.libraries.write(str(p), set(objs.values()), fake_user=True)
objs["arm"].location = loc
file_sha = hashlib.sha256(p.read_bytes()).hexdigest()
Z = np.load(D.parent / "diagnosis" / design, allow_pickle=True)
names = [str(n) for n in Z["bone_names"]]
with bpy.data.libraries.load(str(p), link=False) as (src, dst):
    in_file = sorted(src.objects)
    dst.objects = ["ARM_A_Armature", "ARM_A_Body", "ARM_A_Garments"]
rb = dict(zip(("arm", "body", "garments"), dst.objects))


def basis(o):
    me = o.data; b = np.empty(len(me.vertices) * 3, np.float32)
    (me.shape_keys.key_blocks[0].data if me.shape_keys else me.vertices).foreach_get("co", b)
    return b.reshape(-1, 3)


def weights(o):
    W = np.zeros((len(o.data.vertices), len(names)), np.float32); vg = {g.index: g.name for g in o.vertex_groups}; bi = {n: i for i, n in enumerate(names)}
    for v in o.data.vertices:
        for ge in v.groups:
            if vg.get(ge.group) in bi:
                W[v.index, bi[vg[ge.group]]] = ge.weight
    return W


parent = {"arm": bpy.data.objects["Armature"], "body": bpy.data.objects["Lord_Z_Base_Body"], "garments": bpy.data.objects["Lord_Z_Garments"]}
rep = {"schema": "lead-arm-candidate-readback/1", "file": p.name, "sha256": file_sha, "objects_in_file": in_file, "design": design, "parent_blend_sha256": "2039ce4ac232e1edf621383945b31dd11b3e87a1b8f34220eb3e5b9cc6f435b8", "meshes": {}}
bi = {n: i for i, n in enumerate(names)}
for key in ("body", "garments"):
    co, W = basis(rb[key]), weights(rb[key])
    pco, pW = basis(parent[key]), weights(parent[key])
    moved = np.linalg.norm(co.astype(float) - pco.astype(float), axis=1)
    row = {"vertices": int(len(co)), "polygons": len(rb[key].data.polygons), "same_topology_as_parent": bool(len(co) == len(pco) and len(rb[key].data.polygons) == len(parent[key].data.polygons)),
           "positions_max_difference_from_the_design_mm": round(float(np.abs(co - Z[key + "_new"].astype(np.float32)).max()) * 1000, 6),
           "weights_max_difference_from_the_design": round(float(np.abs(W - Z[key + "_W_new"]).max()), 6),
           "vertices_moved_against_parent": int((moved > 1e-7).sum()), "max_move_mm": round(float(moved.max()) * 1000, 3),
           "vertices_reweighted_against_parent": int((np.abs(W - pW).sum(1) > 1e-5).sum()),
           "coordinates_sha256_float32": hashlib.sha256(np.ascontiguousarray(co).tobytes()).hexdigest(),
           "shape_keys": len(rb[key].data.shape_keys.key_blocks) if rb[key].data.shape_keys else 0, "uv_layers": [l.name for l in rb[key].data.uv_layers], "materials": [m.name if m else None for m in rb[key].data.materials]}
    if key == "body":
        arms = np.zeros(len(co), bool)
        for side in ("Left", "Right"):
            arms |= pW[:, [bi[n] for n in names if n.startswith(side) and any(k in n for k in ("Shoulder", "UpperArm", "LowerArm", "Hand", "Thumb", "Index", "Middle", "Ring", "Little"))]].sum(1) > 0.0
        dig = pW[:, [bi[n] for n in names if any(k in n for k in ("Thumb", "Index", "Middle", "Ring", "Little"))]].sum(1)
        row["outside_the_arm_chains"] = {"vertices": int((~arms).sum()), "max_move_mm": round(float(moved[~arms].max()) * 1000, 6), "max_weight_change": round(float(np.abs(W - pW)[~arms].max()), 6)}
        hand = {}
        for side in ("Left", "Right"):
            hv = np.where(pW[:, [bi[n] for n in names if n.startswith(side) and any(k in n for k in ("Thumb", "Index", "Middle", "Ring", "Little"))]].sum(1) > 0.25)[0]
            # hand-local frame: origin at the middle finger's first joint, axes from the index and little-finger first joints (the candidate's own bones; fingers were not moved)
            def frame(armobj):
                b_ = armobj.data.bones
                o_ = np.array(b_[side + "MiddleProximal"].head_local); x_ = np.array(b_[side + "IndexProximal"].head_local) - np.array(b_[side + "LittleProximal"].head_local); x_ /= np.linalg.norm(x_)
                y_ = np.array(b_[side + "MiddleProximal"].tail_local) - o_; y_ -= x_ * (y_ @ x_); y_ /= np.linalg.norm(y_)
                return o_, np.stack([x_, y_, np.cross(x_, y_)])
            o1, R1 = frame(rb["arm"]); o0, R0 = frame(parent["arm"])
            l1 = (co[hv].astype(float) - o1) @ R1.T; l0 = (pco[hv].astype(float) - o0) @ R0.T
            hand[side] = {"hand_design_vertices (digit weight > 0.25)": int(len(hv)), "max_change_in_hand_local_coordinates_mm": round(float(np.linalg.norm(l1 - l0, axis=1).max()) * 1000, 6),
                          "digit_weight_max_change": round(float(np.abs(W[hv] - pW[hv])[:, [bi[n] for n in names if n.startswith(side) and any(k in n for k in ("Thumb", "Index", "Middle", "Ring", "Little"))]].max()), 6)}
        row["hands_in_local_coordinates"] = hand
    rep["meshes"][key] = row
bones = {}
for b in rb["arm"].data.bones:
    if (b.name.startswith("Left") or b.name.startswith("Right")) and any(k in b.name for k in ("Shoulder", "UpperArm", "LowerArm", "Hand", "Thumb", "Index", "Middle", "Ring", "Little")):
        ob = parent["arm"].data.bones[b.name]
        bones[b.name] = {"head": [round(x, 6) for x in b.head_local], "tail": [round(x, 6) for x in b.tail_local], "length_mm": round(b.length * 1000, 2), "parent_length_mm": round(ob.length * 1000, 2),
                         "head_moved_mm": round(float(np.linalg.norm(np.array(b.head_local) - np.array(ob.head_local))) * 1000, 3),
                         "roll_axis_change_deg": round(float(np.degrees(np.arccos(max(-1.0, min(1.0, float(np.dot(np.array(b.z_axis), np.array(ob.z_axis)))))))), 2)}
rep["arm_bones"] = bones
rep["joints_against_the_design_mm"] = {side: {k: round(float(np.linalg.norm(np.array(rb["arm"].data.bones[side + k].head_local) - Z["%s_new_%s" % (side, k)])) * 1000, 4) for k in ("UpperArm", "LowerArm", "Hand")} for side in ("Left", "Right")}
rep["finger_bones_unchanged"] = bool(max(v["head_moved_mm"] for n, v in bones.items() if any(k in n for k in ("Thumb", "Index", "Middle", "Ring", "Little"))) < 1e-3)
rep["finger_bone_roll_max_change_deg"] = max(v["roll_axis_change_deg"] for n, v in bones.items() if any(k in n for k in ("Thumb", "Index", "Middle", "Ring", "Little")))
rep["other_bones_max_head_move_mm"] = round(max(float(np.linalg.norm(np.array(b.head_local) - np.array(parent["arm"].data.bones[b.name].head_local))) for b in rb["arm"].data.bones if b.name not in bones) * 1000, 6)
rep["armature_object_location"] = list(rb["arm"].location)
(OUT / ("readback_%s.json" % stem)).write_text(json.dumps(rep, indent=1))
for o in rb.values():
    d_ = o.data
    bpy.data.objects.remove(o, do_unlink=True)
    if d_.users == 0:
        (bpy.data.armatures if isinstance(d_, bpy.types.Armature) else bpy.data.meshes).remove(d_)
NS.update(ARM_A_LABEL="%s_NOT_APPLIED.blend  sha256 %s | in-session objects, equal to the saved file (read-back record)" % (stem, file_sha[:16]))
