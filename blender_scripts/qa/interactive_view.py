"""GUI startup for an interactive checkpoint (run by tools/af/open_interactive.py).

    blender <checkpoint.blend> --python blender_scripts/qa/interactive_view.py -- --view front

Sets the 3D viewport for inspection ONLY: X-ray on, bones overlay on, an
orthographic front/side/back view centred on the left elbow, the timeline at
frame 1. It changes NOTHING in the scene data (no keyframe, transform, weight or
material is touched) and never saves. Runs from a timer so the UI exists; in
background mode there is no UI and it exits quietly.
"""
from __future__ import annotations

import sys

import bpy
from mathutils import Quaternion, Vector

VIEWS = {   # Blender numpad views: front looks along +Y (a -Y-facing character faces the viewer)
    "front": Quaternion((0.7071068, 0.7071068, 0.0, 0.0)),
    "right": Quaternion((0.5, 0.5, 0.5, 0.5)),
    "left": Quaternion((0.5, 0.5, -0.5, -0.5)),
    "back": Quaternion((0.0, 0.0, 0.7071068, 0.7071068)),
}


def _view():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    return argv[argv.index("--view") + 1] if "--view" in argv else "front"


def _setup():
    if bpy.app.background:
        return None
    arm = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
    target = Vector((0.0, 0.0, 1.1))
    if arm is not None and "LeftLowerArm" in arm.pose.bones:
        target = arm.matrix_world @ arm.pose.bones["LeftLowerArm"].head
    for win in bpy.context.window_manager.windows:
        for area in win.screen.areas:
            if area.type != "VIEW_3D":
                continue
            space = area.spaces.active
            space.shading.show_xray = True
            space.shading.xray_alpha = 0.35
            space.overlay.show_bones = True
            r3d = space.region_3d
            r3d.view_perspective = "ORTHO"
            r3d.view_rotation = VIEWS.get(_view(), VIEWS["front"])
            r3d.view_location = target
            r3d.view_distance = 0.9
            break
    bpy.context.scene.frame_set(1)
    return None      # do not repeat


if not bpy.app.background:
    bpy.app.timers.register(_setup, first_interval=1.0)
