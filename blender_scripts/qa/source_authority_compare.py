"""Render two GLBs from one frozen neutral front camera for authority review."""
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector


def args():
    return json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text("utf-8"))


def clear():
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for datablocks in (bpy.data.meshes, bpy.data.materials, bpy.data.cameras,
                       bpy.data.lights):
        for item in list(datablocks):
            if item.users == 0:
                datablocks.remove(item)


def look_at(obj, point):
    obj.rotation_euler = (Vector(point) - obj.location).to_track_quat("-Z", "Y").to_euler()


def render_one(glb, out, label):
    clear()
    bpy.ops.import_scene.gltf(filepath=str(glb))
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if not meshes:
        raise RuntimeError(f"{glb} imported no mesh objects")

    clay = bpy.data.materials.new("SOURCE_AUTHORITY_NEUTRAL_CLAY")
    clay.diffuse_color = (0.50, 0.32, 0.68, 1.0)
    clay.metallic = 0.0
    clay.roughness = 0.68
    for obj in meshes:
        obj.data.materials.clear()
        obj.data.materials.append(clay)

    corners = []
    for obj in meshes:
        corners.extend(obj.matrix_world @ Vector(c) for c in obj.bound_box)
    lo = Vector((min(v.x for v in corners), min(v.y for v in corners), min(v.z for v in corners)))
    hi = Vector((max(v.x for v in corners), max(v.y for v in corners), max(v.z for v in corners)))
    height = hi.z - lo.z
    if height <= 0:
        raise RuntimeError(f"{glb} has zero height")
    scale = 1.72 / height
    center = (lo + hi) * 0.5
    for obj in meshes:
        obj.scale *= scale
        obj.location = (obj.location - center) * scale + Vector((0, 0, 0.86))

    bpy.ops.object.camera_add(location=(0, -5.5, 0.86))
    camera = bpy.context.object
    camera.name = "FROZEN_FRONT_CAMERA"
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = 2.04
    camera.data.lens = 50
    look_at(camera, (0, 0, 0.86))
    bpy.context.scene.camera = camera

    bpy.ops.object.light_add(type="AREA", location=(-2.3, -3.4, 4.2))
    key = bpy.context.object
    key.data.energy = 900
    key.data.shape = "DISK"
    key.data.size = 4.0
    look_at(key, (0, 0, 0.9))
    bpy.ops.object.light_add(type="AREA", location=(2.8, -1.2, 2.0))
    fill = bpy.context.object
    fill.data.energy = 520
    fill.data.size = 3.0
    look_at(fill, (0, 0, 0.8))
    bpy.ops.object.light_add(type="AREA", location=(0, 2.5, 2.8))
    rim = bpy.context.object
    rim.data.energy = 700
    rim.data.size = 2.5
    look_at(rim, (0, 0, 1.0))

    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE_NEXT"
    scene.render.resolution_x = 900
    scene.render.resolution_y = 1000
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.film_transparent = False
    scene.world.color = (0.035, 0.035, 0.045)
    scene.render.filepath = str(out)
    scene.view_settings.look = "AgX - Medium High Contrast"
    bpy.ops.render.render(write_still=True)
    return {
        "label": label,
        "source_path": str(glb),
        "normalization": {"original_bounds": [list(lo), list(hi)],
                          "uniform_scale": scale, "target_height_m": 1.72},
        "camera": {"matrix_world": [list(row) for row in camera.matrix_world],
                   "type": "ORTHO", "ortho_scale": camera.data.ortho_scale,
                   "resolution": [900, 1000]},
    }


spec = args()
out = Path(spec["out"])
out.mkdir(parents=True, exist_ok=True)
rows = [
    render_one(Path(spec["old_glb"]), out / "old-beeruz-front.png", "OLD ARMORED BEERUZ SOURCE"),
    render_one(Path(spec["new_glb"]), out / "lord-z-body-front.png", "LORD Z BODY GENERATION"),
]
(out / "render-metadata.json").write_text(json.dumps({"rows": rows}, indent=1), "utf-8")
