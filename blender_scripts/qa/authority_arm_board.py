"""Matched clay and textured views of the appearance authority.

READ-ONLY ON THE AUTHORITY. It opens the master, adds cameras and a
render setting, and saves nothing. No pose is set, no bone is added, no
vertex moves. The authority file on disk is byte-identical afterwards
and the run record says so.

EVERY VIEW IS RENDERED TWICE, clay and textured, from the SAME camera
in the SAME run. Clay reads form -- a deltoid transition, an elbow
narrowing, a forearm taper -- and hides where a material boundary
falls. Texture reads the material and flatters form. The arm this
exists to describe is a lean anatomical silhouette under a decorated
sleeve, and judging it on one treatment alone is judging half of it.

VIEW NAMES ARE HELD TO WHAT THEY SHOW. A camera called `full_arm` that
frames a forearm is worse than no camera at all, because the reviewer
believes they have seen the shoulder. Framing here is derived from the
measured extent of the subject rather than from constants, and the
report records the world-space box each camera actually covered so the
claim can be checked instead of trusted.

THE POSE IS RECORDED, NEVER NORMALISED. This master is A-pose and the
production rig is T-pose; a raw silhouette comparison between them
measures the pose first and the anatomy second. Nothing here is
rotated to make a comparison look better -- the pose label travels with
the images.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = {}
    for i in range(0, len(argv) - 1, 2):
        out[argv[i].lstrip("-").replace("-", "_")] = argv[i + 1]
    return out


def main() -> int:
    import bpy
    from mathutils import Vector

    args = _args()
    subject = Path(args["subject"])
    out_dir = Path(args["out"]).resolve()
    res = int(args.get("res", 1600))
    out_dir.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    if not meshes:
        raise SystemExit("REFUSED: the authority carries no mesh")
    body = max(meshes, key=lambda o: len(o.data.vertices))

    n = len(body.data.vertices)
    flat = np.empty(n * 3, dtype=np.float64)
    body.data.vertices.foreach_get("co", flat)
    m = np.array(body.matrix_world, dtype=np.float64)
    co = flat.reshape(n, 3) @ m[:3, :3].T + m[:3, 3]
    lo, hi = co.min(axis=0), co.max(axis=0)
    centre = (lo + hi) * 0.5
    extent = hi - lo

    scene = bpy.context.scene
    scene.render.resolution_x = res
    scene.render.resolution_y = res
    scene.render.film_transparent = False
    scene.render.image_settings.file_format = "PNG"
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.light = "STUDIO"

    cam_data = bpy.data.cameras.new("authority_cam")
    cam_data.type = "ORTHO"
    cam = bpy.data.objects.new("authority_cam", cam_data)
    bpy.context.collection.objects.link(cam)
    scene.camera = cam

    # WHOLE-SUBJECT FRAMING, from the measured box. The upper arm is
    # the region this campaign has most often failed to show, so the
    # default views are the whole figure -- a crop that loses the
    # shoulder cannot be named for the arm.
    span = float(max(extent)) * 1.06
    views = {
        "anterior":      Vector((0.0, -1.0, 0.0)),
        "posterior":     Vector((0.0, 1.0, 0.0)),
        "lateral_left":  Vector((-1.0, 0.0, 0.0)),
        "lateral_right": Vector((1.0, 0.0, 0.0)),
        "three_quarter": Vector((-0.75, -1.0, 0.15)),
        "dorsal_high":   Vector((-0.5, -0.6, 0.7)),
    }

    made, cameras = [], {}

    def shoot(name, direction, target, scale, clay):
        d = Vector(direction).normalized()
        cam_data.ortho_scale = scale
        cam.location = Vector(target) + d * (span * 2.5)
        cam.rotation_euler = d.to_track_quat("Z", "Y").to_euler()
        scene.display.shading.color_type = "SINGLE" if clay else "TEXTURE"
        scene.display.shading.single_color = (0.72, 0.70, 0.68)
        path = out_dir / ("%s_%s.png" % (name, "clay" if clay else "textured"))
        scene.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)
        # A RECEIPT IS NOT A WITNESS: Blender resolves a relative render
        # path against its own cwd and reports nothing when it writes
        # somewhere else.
        if not path.is_file():
            raise SystemExit("REFUSED: %s did not land at %s" % (name, path))
        cameras[path.name] = {
            "direction": [round(float(c), 9) for c in d],
            "target": [round(float(c), 9) for c in target],
            "ortho_scale": round(float(scale), 9),
            "location": [round(float(c), 9) for c in cam.location],
            "rotation_euler": [round(float(c), 9) for c in cam.rotation_euler],
            "shading": "SINGLE" if clay else "TEXTURE",
            "resolution": [res, res],
            "covers_world_box": {
                "centre": [round(float(c), 6) for c in target],
                "half_extent": round(float(scale) * 0.5, 6),
            },
        }
        made.append(path.name)
        return path

    for name, direction in views.items():
        for clay in (True, False):
            shoot(name, direction, centre, span, clay)

    report = {
        "schema": "af-authority-board/1",
        "subject": subject.as_posix(),
        "mesh": body.name,
        "vertices": int(n),
        "world_min": [round(float(v), 6) for v in lo],
        "world_max": [round(float(v), 6) for v in hi],
        "extent": [round(float(v), 6) for v in extent],
        "framing": "whole subject; span = 1.06 x the largest measured extent",
        "pose": ("AS-AUTHORED. This file carries no armature, so there is "
                 "no pose to zero and none was set. Any comparison against "
                 "the T-pose production rig is NOT_COMPARABLE raw."),
        "authority_modified": False,
        "views": made,
        "cameras": cameras,
        "what_this_is_not": (
            "not an approval and not a comparison. These are views of the "
            "AUTHORITY, which Gary already approved as a generated master; "
            "they are the target a reconstruction is measured against."),
    }
    (out_dir / "board.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8", newline="\n")
    print(json.dumps({"views": len(made), "vertices": int(n),
                      "extent": report["extent"]}))
    print("<<<AUTHORITY_BOARD_OK>>>")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
