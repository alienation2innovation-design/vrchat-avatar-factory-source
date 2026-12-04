"""Q5 -- the PC master and the Quest derivative, side by side.

Every other stage in this pipeline answers a question with a number.
This one answers the only question a number cannot: does he still look
like Lord Zyvrax.

Both columns are rendered through the SAME camera, lighting and
resolution, from the same angles, so the only difference in the image
is the difference in the model. A comparison where the two sides were
photographed differently is not evidence of anything.

MEASURED, AND WORTH KNOWING: Blender's Workbench engine renders a
vertical GRADIENT background rather than a flat colour, so a silhouette
cannot be extracted by luma thresholding. The renders are taken with
`film_transparent` and the alpha channel is what separates subject from
background.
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
from mathutils import Vector  # noqa: E402

from blender_scripts.authoring.lb_quest import common  # noqa: E402

TILE = 640

#: Yaw in degrees about Z. 0 faces the character's front.
VIEWS = {"front": 0.0, "three_quarter": 35.0, "profile": 90.0}

#: Framed on the head, because that is where the reduction is most
#: likely to show and where a viewer looks first.
HEAD_Z = 1.55
HEAD_SPAN = 0.42


def _clear_and_setup(subject_objects) -> None:
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.resolution_x = TILE
    scene.render.resolution_y = TILE
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    shading = scene.display.shading
    shading.light = "STUDIO"
    shading.color_type = "TEXTURE"
    for obj in bpy.data.objects:
        obj.hide_render = obj not in subject_objects


def _camera(yaw_degrees: float):
    import math

    name = "quest_board_camera"
    cam_data = bpy.data.cameras.get(name) or bpy.data.cameras.new(name)
    cam = bpy.data.objects.get(name)
    if cam is None:
        cam = bpy.data.objects.new(name, cam_data)
        bpy.context.scene.collection.objects.link(cam)
    cam.data.type = "ORTHO"
    # ortho_scale sizes the LARGER pixel dimension; the tiles are
    # square, so this is the framed span either way.
    cam.data.ortho_scale = HEAD_SPAN

    yaw = math.radians(yaw_degrees)
    distance = 2.0
    target = Vector((0.0, 0.0, HEAD_Z))
    cam.location = target + Vector(
        (math.sin(yaw) * distance, -math.cos(yaw) * distance, 0.0))
    cam.rotation_euler = (math.radians(90.0), 0.0, yaw)
    bpy.context.scene.camera = cam
    return cam


def _render_set(blend: Path, names, out_dir: Path, tag: str) -> dict:
    bpy.ops.wm.open_mainfile(filepath=str(blend), load_ui=False)
    present = [bpy.data.objects[n] for n in names
               if n in bpy.data.objects]
    if not present:
        raise SystemExit(
            f"none of {list(names)} are in {blend}")
    _clear_and_setup(present)

    written = {}
    for view, yaw in VIEWS.items():
        _camera(yaw)
        path = out_dir / f"board_{tag}_{view}.png"
        bpy.context.scene.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)
        written[view] = str(path)
    return written


def _compose(columns, out_path: Path) -> dict:
    """Two columns, three rows, over a flat dark ground."""
    import numpy

    rows = list(VIEWS)
    width = TILE * len(columns)
    height = TILE * len(rows)
    canvas = numpy.zeros((height, width, 4), dtype=numpy.float32)
    canvas[:, :, 0:3] = 0.08
    canvas[:, :, 3] = 1.0

    for column, (tag, views) in enumerate(columns.items()):
        for row, view in enumerate(rows):
            image = bpy.data.images.load(views[view])
            pixels = numpy.array(image.pixels[:], dtype=numpy.float32)
            pixels = pixels.reshape((image.size[1], image.size[0], 4))
            alpha = pixels[:, :, 3:4]
            # Blender's origin is bottom-left; the canvas is written
            # top-down, so rows are placed from the bottom up.
            y0 = height - (row + 1) * TILE
            x0 = column * TILE
            patch = canvas[y0:y0 + TILE, x0:x0 + TILE, 0:3]
            canvas[y0:y0 + TILE, x0:x0 + TILE, 0:3] = (
                pixels[:, :, 0:3] * alpha + patch * (1.0 - alpha))
            bpy.data.images.remove(image)

    out = bpy.data.images.new("quest_board", width=width,
                              height=height, alpha=True)
    out.pixels = canvas.reshape(-1).tolist()
    out.filepath_raw = str(out_path)
    out.file_format = "PNG"
    out.save()
    return {"path": str(out_path), "size": [width, height],
            "columns": list(columns), "rows": rows}


def main() -> None:
    started = time.time()
    job = common.job_from_argv()
    out_dir = Path(job["out_dir"])
    quest_blend = Path(job.get("quest_blend",
                               out_dir / "q3_textures.blend"))
    if not quest_blend.is_file():
        raise SystemExit(f"q3 output missing: {quest_blend}")
    common.guard_output(out_dir / "q5_board.png")

    pc = _render_set(common.FACE_BLEND, common.MESH_ORDER, out_dir, "pc")
    quest = _render_set(
        quest_blend, (common.BODY_OBJECT, common.MOUTH_OBJECT),
        out_dir, "quest")

    board = _compose({"pc": pc, "quest": quest},
                     out_dir / "q5_board.png")

    payload = {
        "stage": "q5_board",
        "board": board,
        "columns": {"pc": pc, "quest": quest},
        "views": VIEWS,
        "framing": {"head_z": HEAD_Z, "span_m": HEAD_SPAN,
                    "engine": "BLENDER_WORKBENCH",
                    "note": "identical camera, lighting and resolution "
                            "for both columns; the only difference in "
                            "the image is the model"},
        "wall_seconds": round(time.time() - started, 3),
    }
    common.write_json(out_dir / "q5_board.json", payload)
    common.announce({"stage": "q5_board", "ok": True,
                     "board": board["path"], "size": board["size"]})


if __name__ == "__main__":
    main()
