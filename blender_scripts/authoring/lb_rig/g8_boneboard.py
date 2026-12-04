"""G8 -- draw the armature over the mesh, so placement can be SEEN.

A skeleton that measures well can still sit wrong, and a bone inside a
trouser leg instead of inside a thigh only becomes obvious once it is
drawn. Blender headless renders no armature, so the bones are projected
through the same camera as the shaded pass and rasterised.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

import bpy  # noqa: E402

from blender_scripts.authoring.lb_rig import common, rigboards  # noqa: E402

VIEWS = (
    ("front", (0.0, -1.0, 0.0), None, None, 0.0),
    ("profile", (-1.0, 0.0, 0.0), None, None, 0.0),
    ("three_quarter", (-0.7071, -0.7071, 0.0), None, None, 0.0),
    ("head", (0.0, -1.0, 0.0), 0.845, 0.26, 0.0),
    ("head_profile", (-1.0, 0.0, 0.0), 0.845, 0.26, 0.0),
    ("hand", (0.0, -1.0, 0.0), 0.50, 0.20, 0.62),
    ("hips", (0.0, -1.0, 0.0), 0.52, 0.40, 0.0),
    ("foot", (-1.0, 0.0, 0.0), 0.07, 0.22, 0.0),
)


def main():
    job = common.job_from_argv()
    out_dir = Path(job["out_dir"])
    source = out_dir / "stages" / str(job.get("source",
                                              "g1_armature.blend"))
    label = str(job.get("label", "bones"))
    px = int(job.get("px", 1200))
    started = time.time()

    common.open_stage(source)
    rig = bpy.data.objects[common.ARMATURE_OBJECT]
    meshes = [bpy.data.objects[n] for n in common.MESH_ORDER
              if n in bpy.data.objects]
    bounds = common.world_bounds(meshes)
    common.setup_world()
    common.add_lights(bounds)

    clay = bpy.data.materials.new("lb_clay")
    clay.use_nodes = True
    bsdf = clay.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.13, 0.125, 0.12, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.55
    for obj in meshes:
        obj.data.materials.clear()
        obj.data.materials.append(clay)
        for poly in obj.data.polygons:
            poly.use_smooth = True

    board = out_dir / "boards" / label
    panels, records = [], []
    for view, direction, focus, span, offset in VIEWS:
        cam, extent = common.make_camera(bounds, direction, focus_z=focus,
                                         span=span, offset_x=offset,
                                         name=f"cam_{view}")
        shaded_path = common.render_to(board / f"shaded_{view}.png", cam,
                                       px=px, exposure=-0.9)
        shaded = rigboards.load_png(shaded_path)
        overlay = rigboards.bone_overlay(shaded, rig, cam, extent, px)
        path = rigboards.save_png(board / f"bones_{view}.png", overlay)
        panels.append(overlay[:, :, :3])
        records.append({"view": view, "shaded": shaded_path, "bones": path})
        bpy.data.objects.remove(cam, do_unlink=True)

    sheet = rigboards.save_png(board / f"{label}_sheet.png",
                               rigboards.grid(panels, columns=3))
    common.write_json(out_dir / f"board_{label}.json", {
        "stage": "g8_boneboard", "label": label,
        "source": source.as_posix(), "panels": records, "sheet": sheet,
        "legend": "orange = bones, cyan = joint heads",
        "wall_seconds": round(time.time() - started, 1)})
    common.announce({"stage": "g8_boneboard", "ok": True, "sheet": sheet})


if __name__ == "__main__":
    main()
