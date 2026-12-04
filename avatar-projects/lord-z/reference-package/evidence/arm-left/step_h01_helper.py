"""CHEST HELPER BONES on the separate candidate's armature (hypothesis H1).  Adds `LeftChestHelper` / `RightChestHelper` to ARM_A_Armature only: children of UpperChest,
head at each shoulder joint, pointing straight up, not connected, deforming.  The skin weights for them come from the design (applied by c01 when the design names
them).  The original armature is not touched.  ARGS: design=<npz in ../diagnosis>"""
import numpy as np
from mathutils import Vector
Z = np.load(D.parent / "diagnosis" / str(ARGS["design"]), allow_pickle=True)
arm = bpy.data.objects["ARM_A_Armature"]
w_ = win(); area = next(a_ for a_ in w_.screen.areas if a_.type == "VIEW_3D"); region = next(r_ for r_ in area.regions if r_.type == "WINDOW")
for o in bpy.context.view_layer.objects:
    o.select_set(False)
arm.hide_viewport = False
bpy.context.view_layer.objects.active = arm; arm.select_set(True)
made = {}
with bpy.context.temp_override(window=w_, area=area, region=region, active_object=arm, object=arm, selected_objects=[arm], selected_editable_objects=[arm]):
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm.data.edit_bones
    for side in ("Left", "Right"):
        n = side + "ChestHelper"
        b = eb.get(n) or eb.new(n)
        h = Vector(Z["%s_helper_head" % side].tolist())
        b.head = h; b.tail = h + Vector((0.0, 0.0, 0.06)); b.roll = 0.0
        b.parent = eb["UpperChest"]; b.use_connect = False; b.use_deform = True
        made[n] = [round(x, 5) for x in h]
    bpy.ops.object.mode_set(mode="OBJECT")
arm.select_set(False)
for n in made:
    arm.pose.bones[n].rotation_mode = "QUATERNION"
body = bpy.data.objects["ARM_A_Body"]
STATE["helpers"] = {"bones": made, "groups_present": {n: (body.vertex_groups.get(n) is not None) for n in made}}
(D / "candidate" / ("helper_built_%s.json" % str(ARGS.get("tag", "x")))).write_text(json.dumps({"schema": "lead-arm-candidate-helper-built/1", "design": str(ARGS["design"]), "bones": made, "parent": "UpperChest",
    "vertex_groups_present_on_the_body": STATE["helpers"]["groups_present"], "armature_bone_count": len(arm.data.bones), "original_armature_bone_count": len(bpy.data.objects["Armature"].data.bones)}, indent=1))
