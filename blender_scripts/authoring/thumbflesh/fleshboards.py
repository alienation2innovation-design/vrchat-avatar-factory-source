"""The thumb, close enough to judge the seam.

    blender --background --factory-startup --python fleshboards.py -- \
        --blend <in.blend> --out-dir <dir> --tag <name>

WHY A SECOND WINDOW, when `thumb/thumbboards.py` already renders this
hand. That module quotes `pinchboards.HAND_CAMERA` -- a fixed 0.18 m
ortho scale -- and it must keep quoting it, because a fixed window is
what stops a longer thumb from quietly zooming out until its miss looks
small, and it is what makes these frames comparable with every hand
board already rendered. At 0.18 m the whole hand fills the frame and the
thumb's ATTACHMENT is about eighty pixels across.

This lane's decision is a seam. So this module renders the same subject
at a SECOND, tighter window centred on the thumb chain, and says so in
every record it writes. Both windows are rendered for every subject; the
0.18 m frames are the comparable ones and the tight frames are the ones
that show whether the web creases. Neither replaces the other.

A CAMERA DIRECTION IS WHERE THE CAMERA STANDS, NOT WHERE IT LOOKS. The
palm lane's first view table named the `-N` camera `palmar` and rendered
a dorsum. Every frame here records the unit vector from the subject to
the camera and its dot with the hand's own palmar direction, and the
palmar view ASSERTS that dot is positive rather than trusting its label.

BLENDER EXITS 0 ON AN UNCAUGHT EXCEPTION, measured on this pin. This
module exits through `os._exit` and its caller passes `--expect-output`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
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

from blender_scripts.authoring.thumb import thumbboards as tb  # noqa: E402
from blender_scripts.authoring.thumb import thumbprobe as tp   # noqa: E402
from factory.motion import digit_axis as da                    # noqa: E402

_T0 = time.time()
RESOLUTION = 900

#: The tight window, in metres. The thumb's free length is 54.4 mm and
#: its base ring is about 32 mm across, so 0.09 m puts the whole free
#: digit and its web in frame with room either side. NOT a replacement
#: for `HAND_CAMERA`'s 0.18: both are rendered.
TIGHT_ORTHO_M = 0.09


def _stage(msg):                                  # pragma: no cover
    print("[%8.2fs] %s" % (time.time() - _T0, msg), flush=True)


def thumb_centre(armature, side):                 # pragma: no cover
    """The midpoint of the FREE thumb -- metacarpal head to tip."""
    d = tp.digit_rest(armature.data.bones, side, "Thumb")
    mcp = d.bones[0].tail
    tip = d.bones[-1].tail
    return da.scale(da.add(mcp, tip), 0.5)


def views_for(armature, side):                    # pragma: no cover
    """`{name: unit vector the camera STANDS on}`.

    Built from the hand's own frame, so the names are derived rather
    than asserted. `radial` looks along the thumb's own chain from the
    palm side; it is the view a web crease shows up in.
    """
    #: `thumbboards.hand_frame` returns a DICT, not a triple.
    f = tb.hand_frame(armature, side)
    palmar, across, long_axis = f["palmar"], f["across"], f["long"]
    return {
        "palmar": palmar,
        "dorsal": da.scale(palmar, -1.0),
        #: `across` runs Index -> Little, and on this hand the
        #: THUMB is on the Little side: measured along the Hand
        #: bone the roots go Thumb 86.03, Little 107.69, Middle
        #: 121.47, Index 130.01 mm. So the thumb's own side is
        #: `+across`, tilted toward the palm to catch the web.
        "radial": da.unit(da.add(across, da.scale(palmar, 0.35))),
        "distal": long_axis,
    }


def place_camera(scene, centre, direction, ortho):  # pragma: no cover
    cam = bpy.data.objects.get("AF_FLESH_CAM")
    if cam is None:
        data = bpy.data.cameras.new("AF_FLESH_CAM")
        cam = bpy.data.objects.new("AF_FLESH_CAM", data)
        scene.collection.objects.link(cam)
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = ortho
    d = Vector(da.unit(direction))
    cam.location = Vector(centre) + d * 1.0
    cam.rotation_mode = "QUATERNION"
    cam.rotation_quaternion = (-d).to_track_quat("-Z", "Y")
    scene.camera = cam
    return cam


def main(argv=None):                              # pragma: no cover
    ap = argparse.ArgumentParser()
    ap.add_argument("--blend", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--side", default="Left")
    ap.add_argument("--overlay", action="store_true",
                    help="draw the thumb bones as render-only rods")
    ap.add_argument("--engine", default="BLENDER_WORKBENCH",
                    choices=("BLENDER_WORKBENCH", "BLENDER_EEVEE_NEXT"),
                    help="WORKBENCH is the clay look every hand "
                         "board in this repository already uses, so "
                         "shape is comparable; EEVEE shows the "
                         "MATERIAL, which is how the authored UVs "
                         "were caught striping.")
    rest = argv
    if rest is None:
        rest = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    args = ap.parse_args(rest)

    _stage("open %s" % args.blend)
    bpy.ops.wm.open_mainfile(filepath=args.blend, load_ui=False)
    arm = tp.resolve("ARMATURE")
    scene = bpy.context.scene
    scene.render.engine = args.engine
    scene.render.resolution_x = RESOLUTION
    scene.render.resolution_y = RESOLUTION
    scene.render.image_settings.file_format = "PNG"

    if args.overlay:
        tb.add_overlay(arm, args.side)

    centre = thumb_centre(arm, args.side)
    palmar = tb.hand_frame(arm, args.side)["palmar"]
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    frames = []
    for name, direction in views_for(arm, args.side).items():
        place_camera(scene, centre, direction, TIGHT_ORTHO_M)
        suffix = "-bones" if args.overlay else ""
        if args.engine != "BLENDER_WORKBENCH":
            suffix += "-textured"
        path = out / ("%s-%s-tight-%s%s.png"
                      % (args.tag, args.side.lower(), name, suffix))
        scene.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)
        h = hashlib.sha256(path.read_bytes()).hexdigest()
        frames.append({
            "view": name,
            "file": path.name,
            "sha256": h,
            "camera_stands_on": [round(c, 6) for c in da.unit(direction)],
            "dot_with_palmar": round(da.dot(da.unit(direction), palmar), 6),
        })
        _stage("%s %.3f" % (path.name, frames[-1]["dot_with_palmar"]))

    palmar_row = [f for f in frames if f["view"] == "palmar"][0]
    if palmar_row["dot_with_palmar"] <= 0.0:
        raise SystemExit(
            "REFUSED: the view named 'palmar' stands at dot %.6f with the "
            "hand's palmar direction, so it renders a dorsum"
            % palmar_row["dot_with_palmar"])

    rec = {"schema": "af-thumb-flesh-boards/1",
           "subject": args.blend,
           "tag": args.tag,
           "side": args.side,
           "overlay": bool(args.overlay),
           "ortho_scale_m": TIGHT_ORTHO_M,
           "engine": args.engine,
           "window": ("TIGHT, this lane's own -- NOT "
                      "factory.motion.pinchboards.HAND_CAMERA. The 0.18 m "
                      "comparable frames are rendered separately by "
                      "blender_scripts/authoring/thumb/thumbboards.py and "
                      "both are in this directory."),
           "centre_mm": [round(c * 1e3, 4) for c in centre],
           "frames": frames}
    rp = out / ("%s-tight-boards%s%s.json"
                % (args.tag, "-bones" if args.overlay else "",
                   "" if args.engine == "BLENDER_WORKBENCH"
                   else "-textured"))
    with open(rp, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    _stage("FLESH_BOARDS_OK")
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
