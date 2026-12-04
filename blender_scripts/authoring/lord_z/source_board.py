"""Camera rigs and board rows for matched clay / textured source boards.

A board is one image from one named camera in one treatment. Clay is
Workbench with one flat colour and studio light, so form reads without
texture; textured is EEVEE with the source's own material. The SAME
camera renders both, so each reveals what the other hides.

THIS MODULE DRIVES NO OPERATOR. It places cameras and lights through
`bpy.data`, configures the scene, and hands the actual render back to
its caller as a callable, so the census reads it as the helper it is:
the only Lord Z module that renders is the registered one that calls
`render_boards(..., render=...)`. Nothing here moves geometry.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Callable

CLAY_COLOR = (0.72, 0.70, 0.68)
RESOLUTION = 1024
TREATMENTS = (("clay", "BLENDER_WORKBENCH"), ("textured", "BLENDER_EEVEE_NEXT"))
TEXTURED_FALLBACK = "CYCLES"


def _bpy():
    import bpy
    return bpy


def add_camera(name: str, position, look_at, focal_mm: float):
    bpy = _bpy()
    from mathutils import Vector
    cam_data = bpy.data.cameras.new(name)
    cam_data.lens = float(focal_mm)
    cam_data.clip_end = 100.0
    cam = bpy.data.objects.new(name, cam_data)
    bpy.context.scene.collection.objects.link(cam)
    cam.location = Vector(position)
    direction = Vector(look_at) - Vector(position)
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    return cam


def add_sun(name: str = "LordZ_Sun"):
    bpy = _bpy()
    light_data = bpy.data.lights.new(name, "SUN")
    light_data.energy = 3.0
    light = bpy.data.objects.new(name, light_data)
    bpy.context.scene.collection.objects.link(light)
    light.rotation_euler = (math.radians(50), 0.0, math.radians(30))
    return light


def ensure_world():
    bpy = _bpy()
    scene = bpy.context.scene
    if scene.world is None:
        scene.world = bpy.data.worlds.new("LordZ_World")
    scene.world.use_nodes = True
    bg = scene.world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs[0].default_value = (0.35, 0.35, 0.38, 1.0)
        bg.inputs[1].default_value = 1.0


def configure_render(path: Path, engine: str) -> None:
    """Point the scene at one output in one engine. No render happens."""
    bpy = _bpy()
    scene = bpy.context.scene
    scene.render.resolution_x = RESOLUTION
    scene.render.resolution_y = RESOLUTION
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.filepath = str(path)
    scene.render.engine = engine
    if engine == "BLENDER_WORKBENCH":
        shading = scene.display.shading
        shading.light = "STUDIO"
        shading.color_type = "SINGLE"
        shading.single_color = CLAY_COLOR
        shading.show_shadows = True
        shading.show_cavity = True
    elif engine == TEXTURED_FALLBACK:
        scene.cycles.samples = 24
        scene.cycles.device = "CPU"


def body_cameras(review_cameras: dict, scale: float) -> dict:
    """The foundation's review cameras, scaled with the body so the
    framing the foundation chose survives the unit decision."""
    out = {}
    for cam_id, spec in review_cameras.items():
        out[cam_id] = {
            "position_m": [float(v) * scale for v in spec["position_m"]],
            "look_at_m": [float(v) * scale for v in spec["look_at_m"]],
            "focal_mm": float(spec["focal_mm"]),
        }
    return out


def orbit_cameras(centre, extent, *, focal_mm: float = 50.0,
                  distance_factor: float = 2.2) -> dict:
    """Front / back / left / right / top / three-quarter around a box."""
    cx, cy, cz = (float(v) for v in centre)
    d = max(float(v) for v in extent) * distance_factor
    look = [cx, cy, cz]
    return {
        "front": {"position_m": [cx, cy - d, cz], "look_at_m": look, "focal_mm": focal_mm},
        "back": {"position_m": [cx, cy + d, cz], "look_at_m": look, "focal_mm": focal_mm},
        "left": {"position_m": [cx + d, cy, cz], "look_at_m": look, "focal_mm": focal_mm},
        "right": {"position_m": [cx - d, cy, cz], "look_at_m": look, "focal_mm": focal_mm},
        "top": {"position_m": [cx, cy - 1e-3, cz + d], "look_at_m": look, "focal_mm": focal_mm},
        "three-quarter": {"position_m": [cx + d * 0.707, cy - d * 0.707, cz],
                          "look_at_m": look, "focal_mm": focal_mm},
    }


def render_boards(out_dir: Path, cameras: dict, subject: str,
                  visible_names: set, *, render: Callable[[], object],
                  rel_prefix: str = "review") -> list[dict]:
    """One clay and one textured image per camera, same camera both.
    `render` is the caller's operator; this module has none."""
    bpy = _bpy()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scene = bpy.context.scene
    ensure_world()
    if not any(o.type == "LIGHT" for o in scene.objects):
        add_sun()
    for obj in scene.objects:
        if obj.type == "MESH":
            obj.hide_render = obj.name not in visible_names
    boards = []
    for cam_id, spec in cameras.items():
        cam = add_camera(f"LordZ_Cam_{subject}_{cam_id}", spec["position_m"],
                         spec["look_at_m"], spec["focal_mm"])
        scene.camera = cam
        for treatment, engine in TREATMENTS:
            name = f"{subject}-{cam_id}-{treatment}.png"
            path = out_dir / name
            configure_render(path, engine)
            info = {"engine": engine}
            try:
                render()
            except Exception as exc:  # noqa: BLE001 -- fall back, and say so
                if engine != TREATMENTS[1][1]:
                    raise
                configure_render(path, TEXTURED_FALLBACK)
                render()
                info = {"engine": TEXTURED_FALLBACK,
                        "fallback_from": f"{engine}: {exc}"}
            if not path.is_file():
                raise RuntimeError(f"render of {name} produced no file")
            boards.append({"path": f"{rel_prefix}/{name}", "camera_id": cam_id,
                           "treatment": treatment, "subject": subject,
                           "camera": dict(spec),
                           "resolution": [RESOLUTION, RESOLUTION], **info})
        bpy.data.objects.remove(cam, do_unlink=True)
    for obj in scene.objects:
        if obj.type == "MESH":
            obj.hide_render = False
    return boards
