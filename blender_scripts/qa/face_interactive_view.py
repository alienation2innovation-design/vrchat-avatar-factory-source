"""GUI startup for a FACE review checkpoint (run by `tools/af/facial_finish_dev.py open-face`; NOT by open_interactive, whose view always recentres the left elbow).

    blender <face-review.blend> --python blender_scripts/qa/face_interactive_view.py

Reads the sidecar `<blend>.checkpoint.json` `view` block (focus, distance, orientation, shading) and frames the HEAD as a PERSPECTIVE front close-up on the face,
solid shading with texture colours, X-ray and bone overlay OFF, the timeline at frame 1 with its markers (one per face state). It changes NOTHING in the scene data and never saves.
Runs from a timer so the UI exists; in background mode there is no UI and it exits quietly. It never touches the arm and never recentres on a limb.
"""
from __future__ import annotations

import json
from pathlib import Path

import bpy
from mathutils import Quaternion, Vector

FRONT = Quaternion((0.7071068, 0.7071068, 0.0, 0.0))        # numpad front: looks along +Y, so a -Y-facing character faces the viewer


def _view():
    side = Path(bpy.data.filepath).with_suffix(".checkpoint.json")
    if not side.is_file():
        return None
    return json.loads(side.read_text(encoding="utf-8")).get("view")


def _setup():
    if bpy.app.background:
        return None
    view = _view()
    if not view:
        return None
    for win in bpy.context.window_manager.windows:
        for area in win.screen.areas:
            if area.type != "VIEW_3D":
                continue
            space = area.spaces.active
            space.shading.type = view.get("shading", "SOLID")
            space.shading.color_type = view.get("color_type", "TEXTURE")         # MATERIAL shows the review-only attribution tints
            space.shading.show_xray = False
            space.overlay.show_bones = False
            r3d = space.region_3d
            r3d.view_perspective = "PERSP"
            r3d.view_rotation = FRONT
            r3d.view_location = Vector(view["focus_world"])
            r3d.view_distance = float(view["distance_m"])
            break
    bpy.context.scene.frame_set(1)
    return None


if not bpy.app.background:
    bpy.app.timers.register(_setup, first_interval=1.0)
