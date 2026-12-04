"""vrchat-humanoid-basic armature from the computed layout."""

from __future__ import annotations

import bpy

from builder.skeleton import BONE_NAMES

ARMATURE_NAME = "Armature"


def build_armature(layout: dict) -> bpy.types.Object:
    arm_data = bpy.data.armatures.new(ARMATURE_NAME)
    arm_obj = bpy.data.objects.new(ARMATURE_NAME, arm_data)
    bpy.context.collection.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj

    bpy.ops.object.mode_set(mode="EDIT")
    edit_bones: dict[str, bpy.types.EditBone] = {}
    for name in BONE_NAMES:  # parents come before children in this order
        info = layout["bones"][name]
        bone = arm_data.edit_bones.new(name)
        bone.head = info["head"]
        bone.tail = info["tail"]
        if info["parent"] is not None:
            bone.parent = edit_bones[info["parent"]]
        edit_bones[name] = bone
    bpy.ops.object.mode_set(mode="OBJECT")

    # World origin, identity transforms — asserted later by the inspector.
    arm_obj.location = (0.0, 0.0, 0.0)
    arm_obj.rotation_euler = (0.0, 0.0, 0.0)
    arm_obj.scale = (1.0, 1.0, 1.0)
    return arm_obj
