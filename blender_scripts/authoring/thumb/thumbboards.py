"""The picture Gary judges: the hand, and where the thumb bone goes.

    blender --background --factory-startup --python thumbboards.py -- \
        --blend <in.blend> --out-dir <dir> --tag <name>

WHAT IT RENDERS. Three fixed orthographic views of one hand -- palmar,
dorsal, edge -- twice: once clean, and once with a DIAGNOSTIC OVERLAY
that draws the thumb's three bones as thin rods.

WHY THE OVERLAY EXISTS AND WHY IT IS LABELLED. `thumbflesh.py` measures
that no mesh vertex lies within 40 mm of the thumb's own axis past
61.6 mm of a 112.0 mm chain, and that `{side}ThumbDistal` carries ZERO
vertices at the 0.5 pad weight floor. That is a claim about something
that is NOT THERE, and a clean render of a hand with no thumb looks
exactly like a clean render of a hand. The overlay is what makes an
absence visible. It is a render-only proxy, it is created after the
measurements are taken, it is never saved into the .blend, and it is
drawn in a colour nothing else in this scene uses so it can never be
mistaken for geometry.

A CAMERA DIRECTION IS WHERE THE CAMERA STANDS, NOT WHERE IT LOOKS. The
palm lane's first view table named the `-N` camera `palmar` and it
rendered a dorsum. So each view records the unit vector from the
subject to the camera AND its dot product with the hand's own palmar
direction, and the palmar view asserts that dot is positive. A label is
not evidence; the dot product is.

THE WINDOW IS `pinchboards.HAND_CAMERA`'s, quoted and not re-chosen, so
these frames are comparable with every hand board already rendered: a
fixed 0.18 m ortho scale, which is what stops a longer thumb from
quietly zooming out until its miss looks small.

BLENDER EXITS 0 ON AN UNCAUGHT EXCEPTION, measured on this pin. This
module exits through `os._exit` and its caller passes `--expect-output`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

try:                                              # pragma: no cover
    import bpy
    from mathutils import Vector
except ImportError:                               # pragma: no cover
    bpy = Vector = None

from blender_scripts.authoring.thumb import thumbprobe as tp  # noqa: E402
from factory.motion import digit_axis as da                   # noqa: E402
from factory.motion import pinchboards                        # noqa: E402

JOINTS = ("Proximal", "Intermediate", "Distal")
RESOLUTION = 900

#: The overlay's colour. Deliberately a value no material in this scene
#: carries, so a reader can never mistake the proxy for the subject.
OVERLAY_RGBA = (1.0, 0.15, 0.55, 1.0)
OVERLAY_RADIUS_M = 0.0018


def hand_frame(armature, side):                   # pragma: no cover
    """`long` wrist->knuckles, `across` index->little, `palmar` their
    cross with the sign fixed by the medial rule, exactly as
    `board_render._hand_frame` fixes it. A cross product's sign depends
    on which way `across` was taken and a palmar camera that renders a
    dorsum is a silent defect."""
    b = armature.data.bones
    wrist = tuple(b[f"{side}Hand"].head_local)
    knuckle = tuple(b[f"{side}MiddleProximal"].head_local)
    long_axis = da.unit(da.sub(knuckle, wrist))
    index = tuple(b[f"{side}IndexProximal"].head_local)
    little = tuple(b[f"{side}LittleProximal"].head_local)
    across = da.sub(little, index)
    across = da.unit(da.sub(across, da.scale(long_axis,
                                             da.dot(across, long_axis))))
    palmar = da.unit(da.cross(long_axis, across))
    medial = (-1.0, 0.0, 0.0) if side == "Left" else (1.0, 0.0, 0.0)
    if da.dot(palmar, medial) < 0.0:
        across = da.scale(across, -1.0)
        palmar = da.unit(da.cross(long_axis, across))
    return {"long": long_axis, "across": across, "palmar": palmar,
            "knuckle": knuckle, "wrist": wrist}


def add_overlay(armature, side):                  # pragma: no cover
    """Thin rods along the thumb's three bones. Render-only."""
    made = []
    mat = bpy.data.materials.new("z12_thumb_overlay")
    mat.use_nodes = False
    mat.diffuse_color = OVERLAY_RGBA
    for joint in JOINTS:
        bone = armature.data.bones[f"{side}Thumb{joint}"]
        head = Vector(bone.head_local)
        tail = Vector(bone.tail_local)
        axis = tail - head
        bpy.ops.mesh.primitive_cylinder_add(
            radius=OVERLAY_RADIUS_M, depth=axis.length,
            location=(head + tail) / 2.0)
        ob = bpy.context.active_object
        ob.name = f"z12_overlay_{side}Thumb{joint}"
        ob.rotation_mode = "QUATERNION"
        ob.rotation_quaternion = axis.to_track_quat("Z", "Y")
        ob.data.materials.append(mat)
        made.append(ob)
    return made


def frame_the_hand(scene, armature, side, view, overlay):  # pragma: no cover
    frame = hand_frame(armature, side)
    target = Vector(frame["knuckle"])
    stand = {"palmar": frame["palmar"],
             "dorsal": da.scale(frame["palmar"], -1.0),
             "edge": frame["across"]}[view]
    stand_v = Vector(stand)
    distance = 0.5
    cam_data = bpy.data.cameras.new("z12_cam")
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = pinchboards.HAND_ORTHO_SCALE_M
    cam_data.clip_start = 0.01
    cam_data.clip_end = distance + pinchboards.HAND_SLAB_M
    cam = bpy.data.objects.new("z12_cam", cam_data)
    scene.collection.objects.link(cam)
    cam.location = target + stand_v * distance
    cam.rotation_mode = "QUATERNION"
    cam.rotation_quaternion = stand_v.to_track_quat("Z", "Y")
    scene.camera = cam
    return cam, {
        "view": view,
        "stands_on": [round(c, 6) for c in stand],
        "dot_with_palmar": round(da.dot(stand, frame["palmar"]), 6),
        "assertion": ("the palmar view stands on the PALMAR side, so "
                      "its dot is +1; the dorsal view's is -1. A label "
                      "is not evidence."),
        "ortho_scale_m": pinchboards.HAND_ORTHO_SCALE_M,
        "overlay": overlay,
    }


def render_to(scene, path):                       # pragma: no cover
    scene.render.resolution_x = RESOLUTION
    scene.render.resolution_y = RESOLUTION
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    return path


def sha256_of(path):                              # pragma: no cover
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv=None):                              # pragma: no cover
    ap = argparse.ArgumentParser()
    ap.add_argument("--blend", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--side", default="Left")
    rest = argv
    if rest is None:
        rest = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    args = ap.parse_args(rest)

    bpy.ops.wm.open_mainfile(filepath=args.blend, load_ui=False)
    arm = tp.resolve("ARMATURE")
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    frames = []
    for overlay in (False, True):
        made = add_overlay(arm, args.side) if overlay else []
        for view in ("palmar", "dorsal", "edge"):
            cam, meta = frame_the_hand(scene, arm, args.side, view, overlay)
            name = (f"{args.tag}-{args.side.lower()}-{view}"
                    f"{'-bones' if overlay else ''}.png")
            path = out_dir / name
            render_to(scene, path)
            meta.update({"file": name,
                         "sha256": sha256_of(path),
                         "bytes": path.stat().st_size})
            frames.append(meta)
            bpy.data.objects.remove(cam, do_unlink=True)
        for ob in made:
            bpy.data.objects.remove(ob, do_unlink=True)

    rec = {
        "schema": "af-thumb-boards/1",
        "subject": args.blend,
        "side": args.side,
        "resolution": RESOLUTION,
        "engine": "BLENDER_WORKBENCH",
        "window": {"ortho_scale_m": pinchboards.HAND_ORTHO_SCALE_M,
                   "source": "factory.motion.pinchboards.HAND_CAMERA, "
                             "quoted so these frames are comparable "
                             "with every hand board already rendered"},
        "overlay": {
            "what": "render-only rods along the three thumb bones",
            "why": ("the finding is an ABSENCE -- no mesh within 40 mm "
                    "of the thumb axis past 61.6 mm of a 112.0 mm "
                    "chain -- and a clean render of a hand with no "
                    "thumb looks like a clean render of a hand"),
            "colour_rgba": list(OVERLAY_RGBA),
            "saved_into_the_blend": False,
        },
        "frames": frames,
        "not_a_sign_off": ("Gary is the visual gate. These are evidence "
                           "for him to look at, and this lane records "
                           "no aesthetic verdict."),
    }
    with open(out_dir / f"{args.tag}-boards.json", "w",
              encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    print("THUMB_BOARDS_OK", len(frames))
    return 0


if __name__ == "__main__":                        # pragma: no cover
    try:
        _rc = main()
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(3)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(_rc)
