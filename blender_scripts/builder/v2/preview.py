"""Deterministic Workbench preview renders (bpy). No EEVEE in M1A.

A fixed camera rig, scaled only by spec height so the three presets are
directly comparable: front, side, three-quarter, head/torso close
inspection, and a posed deformation view. The camera is created for the
renders and deleted afterwards — the saved .blend and the structural
fingerprint never see it. Renders are build artifacts (hashed by the
manifest) but are deliberately outside the fingerprint.
"""

from __future__ import annotations

import math

import bpy

from builder.v2 import pose_check

PREVIEW_RESOLUTION = 1024

# name -> (position x/y/z in units of height, euler degrees, lens mm)
_CAMERA_RIG = {
    "preview_front": ((0.0, -2.6, 0.52), (90.0, 0.0, 0.0), 50.0),
    "preview_side": ((2.6, 0.0, 0.52), (90.0, 0.0, 90.0), 50.0),
    "preview_threequarter": ((1.85, -1.85, 0.52), (90.0, 0.0, 45.0), 50.0),
    "preview_close": ((0.0, -1.05, 0.74), (90.0, 0.0, 0.0), 70.0),
}
_POSE_VIEW = ("preview_pose", (1.85, -1.85, 0.52), (90.0, 0.0, 45.0), 50.0)


def _configure_workbench(scene) -> None:
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.light = "STUDIO"
    scene.display.shading.color_type = "MATERIAL"
    scene.display.render_aa = "8"
    scene.render.resolution_x = PREVIEW_RESOLUTION
    scene.render.resolution_y = PREVIEW_RESOLUTION
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"


def render_previews(out_dir: str, height: float, armature_obj, file_prefix: str = "") -> list[str]:
    """Render the standard preview set into out_dir; returns file names."""
    scene = bpy.context.scene
    _configure_workbench(scene)

    camera_data = bpy.data.cameras.new("PreviewCamera")
    camera_obj = bpy.data.objects.new("PreviewCamera", camera_data)
    bpy.context.collection.objects.link(camera_obj)
    scene.camera = camera_obj

    rendered: list[str] = []
    try:
        def shoot(name: str, position, euler_deg, lens) -> None:
            camera_data.lens = lens
            camera_obj.location = tuple(c * height for c in position)
            camera_obj.rotation_euler = tuple(math.radians(a) for a in euler_deg)
            filename = f"{file_prefix}{name}.png"
            scene.render.filepath = str(out_dir) + "/" + filename
            bpy.ops.render.render(write_still=True)
            rendered.append(filename)

        for name in sorted(_CAMERA_RIG):
            position, euler_deg, lens = _CAMERA_RIG[name]
            shoot(name, position, euler_deg, lens)

        pose_name, position, euler_deg, lens = _POSE_VIEW
        pose_check.apply_pose(armature_obj, pose_check.PREVIEW_POSE)
        bpy.context.view_layer.update()
        try:
            shoot(pose_name, position, euler_deg, lens)
        finally:
            pose_check.reset_pose(armature_obj)
            bpy.context.view_layer.update()
    finally:
        scene.camera = None
        bpy.data.objects.remove(camera_obj, do_unlink=True)
        bpy.data.cameras.remove(camera_data)

    return rendered
