"""BUILD the separate arm candidate (lineage arm-a) beside the unchanged original.  The original objects are only READ and copied; the opened file is never saved.
Candidate objects: ARM_A_Armature, ARM_A_Body, ARM_A_Garments (full copies with their own data), offset sideways for display, then:
  1. arm-chain joints of both sides moved to the design's positions (fingers keep theirs);  2. positions of body and garments set from the design (every shape key carries
  the same displacement, so a viseme cannot undo the repair);  3. skin weights of the changed vertices replaced by the design's.
ARGS: design=<npz in ../diagnosis>  tag=<label>"""
import hashlib
import numpy as np
from mathutils import Vector
NS = globals()
OUT = D / "candidate"
design = str(ARGS.get("design", "design_a3_full.npz")); tag = str(ARGS.get("tag", "001"))
Z = np.load(D.parent / "diagnosis" / design, allow_pickle=True)
names = [str(n) for n in Z["bone_names"]]
src = {"arm": bpy.data.objects["Armature"], "body": bpy.data.objects["Lord_Z_Base_Body"], "garments": bpy.data.objects["Lord_Z_Garments"]}
for o in [o for o in bpy.data.objects if o.name.startswith("ARM_A_")]:
    bpy.data.objects.remove(o, do_unlink=True)
for coll in (bpy.data.meshes, bpy.data.armatures):
    for d_ in [d_ for d_ in coll if d_.name.startswith("ARM_A_") and d_.users == 0]:
        coll.remove(d_)


def basis(o):
    me = o.data; b = np.empty(len(me.vertices) * 3, np.float32)
    (me.shape_keys.key_blocks[0].data if me.shape_keys else me.vertices).foreach_get("co", b)
    return b.reshape(-1, 3)


assert np.abs(basis(src["body"]) - Z["body_old"]).max() < 2e-6 and np.abs(basis(src["garments"]) - Z["garments_old"]).max() < 2e-6, "the design was not computed from this file"
arm = src["arm"].copy(); arm.data = src["arm"].data.copy(); arm.name = "ARM_A_Armature"; arm.data.name = "ARM_A_Armature_data"
bpy.context.scene.collection.objects.link(arm)
cand = {"arm": arm}
for key, nm in (("body", "ARM_A_Body"), ("garments", "ARM_A_Garments")):
    o = src[key].copy(); o.data = src[key].data.copy(); o.name = nm; o.data.name = nm + "_mesh"
    bpy.context.scene.collection.objects.link(o)
    o.parent = arm
    for m in o.modifiers:
        if m.type == "ARMATURE":
            m.object = arm
    cand[key] = o
# ---- 1. joints (edit bones of the candidate's own armature data)
w_ = win()
area = next(a_ for a_ in w_.screen.areas if a_.type == "VIEW_3D")
region = next(r_ for r_ in area.regions if r_.type == "WINDOW")
for o in bpy.context.view_layer.objects:
    o.select_set(False)
arm.hide_viewport = False
bpy.context.view_layer.objects.active = arm; arm.select_set(True)
joints = {}
with bpy.context.temp_override(window=w_, area=area, region=region, active_object=arm, object=arm, selected_objects=[arm], selected_editable_objects=[arm]):
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm.data.edit_bones
    keep_roll = {e.name: e.z_axis.copy() for e in eb if any(k in e.name for k in ("Thumb", "Index", "Middle", "Ring", "Little"))}   # finger bones are not moved; their roll must not drift either
    for side in ("Left", "Right"):
        Js, Je, Jw = (Vector(Z["%s_new_%s" % (side, k)].tolist()) for k in ("UpperArm", "LowerArm", "Hand"))
        zax = {k: eb[side + k].z_axis.copy() for k in ("Shoulder", "UpperArm", "LowerArm", "Hand")}
        hand_tail = eb[side + "Hand"].tail.copy()
        eb[side + "Shoulder"].tail = Js
        eb[side + "UpperArm"].head = Js; eb[side + "UpperArm"].tail = Je
        eb[side + "LowerArm"].head = Je; eb[side + "LowerArm"].tail = Jw
        eb[side + "Hand"].head = Jw; eb[side + "Hand"].tail = hand_tail
        for k in ("Shoulder", "UpperArm", "LowerArm", "Hand"):
            eb[side + k].align_roll(zax[k])                             # keep each bone's roll as close to what it was as its new direction allows
    for n_, z_ in keep_roll.items():
        eb[n_].align_roll(z_)
    bpy.ops.object.mode_set(mode="OBJECT")
arm.select_set(False)
for b in arm.data.bones:
    if (b.name.startswith("Left") or b.name.startswith("Right")) and any(k in b.name for k in ("Shoulder", "UpperArm", "LowerArm", "Hand", "Thumb", "Index", "Middle", "Ring", "Little")):
        ob = src["arm"].data.bones[b.name]
        joints[b.name] = {"head_before": [round(x, 6) for x in ob.head_local], "head_after": [round(x, 6) for x in b.head_local], "tail_after": [round(x, 6) for x in b.tail_local],
                          "head_moved_mm": round((Vector(b.head_local) - Vector(ob.head_local)).length * 1000, 3), "tail_moved_mm": round((Vector(b.tail_local) - Vector(ob.tail_local)).length * 1000, 3),
                          "roll_axis_change_deg": round(float(np.degrees(np.arccos(max(-1.0, min(1.0, Vector(b.z_axis).dot(Vector(ob.z_axis))))))), 2)}
# ---- 2 + 3. positions and weights
rep_mesh = {}
for key in ("body", "garments"):
    o = cand[key]; me = o.data
    old, new = Z[key + "_old"].astype(np.float64), Z[key + "_new"].astype(np.float64)
    delta = (new - old).astype(np.float32)
    moved = np.where(np.linalg.norm(delta, axis=1) > 1e-9)[0]
    blocks = me.shape_keys.key_blocks if me.shape_keys else []
    for kb in blocks:
        b = np.empty(len(me.vertices) * 3, np.float32); kb.data.foreach_get("co", b); b = b.reshape(-1, 3)
        b[moved] += delta[moved]
        kb.data.foreach_set("co", b.ravel())
    b = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", b); b = b.reshape(-1, 3); b[moved] += delta[moved]; me.vertices.foreach_set("co", b.ravel())
    me.update()
    W0, W1 = Z[key + "_W_old"], Z[key + "_W_new"]
    rows = np.where(np.abs(W1 - W0).sum(1) > 1e-6)[0]
    groups = {n: (o.vertex_groups.get(n) or o.vertex_groups.new(name=n)) for n in names}
    for i in rows:
        i = int(i)
        for j in np.where((W0[i] > 0) | (W1[i] > 0))[0]:
            g = groups[names[j]]
            if W1[i, j] > 1e-6:
                g.add([i], float(W1[i, j]), "REPLACE")
            else:
                g.remove([i])
    got = basis(o)
    rep_mesh[key] = {"object": o.name, "vertices": len(me.vertices), "vertices_moved": int(len(moved)), "max_move_mm": round(float(np.linalg.norm(delta, axis=1).max()) * 1000, 3),
                     "vertices_reweighted": int(len(rows)), "shape_keys_carrying_the_displacement": len(blocks),
                     "basis_max_difference_from_the_design_mm": round(float(np.abs(got - new.astype(np.float32)).max()) * 1000, 6),
                     "basis_sha256_float32": hashlib.sha256(np.ascontiguousarray(got).tobytes()).hexdigest(), "materials": [m.name if m else None for m in me.materials]}
OFFX = 2.8
arm.location = (OFFX, 0.0, 0.0)
(OUT / ("built_%s.json" % tag)).write_text(json.dumps({"schema": "lead-arm-candidate-built/1", "tag": tag, "design": design, "design_sha256": hashlib.sha256((D.parent / "diagnosis" / design).read_bytes()).hexdigest(),
                                                      "parent_blend_sha256": "2039ce4ac232e1edf621383945b31dd11b3e87a1b8f34220eb3e5b9cc6f435b8", "objects": [o.name for o in cand.values()], "display_offset_m": [OFFX, 0, 0],
                                                      "arm_bones": joints, "meshes": rep_mesh,
                                                      "original_objects_after": {k: {"basis_equals_design_parent": bool(np.abs(basis(src[k]) - Z[k + "_old"]).max() < 2e-6)} for k in ("body", "garments")},
                                                      "note": "materials and images are the parent's datablocks, shared and unmodified; no texture was changed"}, indent=1))
NS.update(ARM_A_OFFSET=(OFFX, 0.0, 0.0), ARM_A_LABEL="candidate %s | in-session objects (see the read-back record for the saved file)" % tag, ARM_A_TAG=tag)
