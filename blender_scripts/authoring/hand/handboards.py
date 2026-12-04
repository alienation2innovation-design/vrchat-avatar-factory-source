"""Hand-close boards: BASE beside every candidate, hash-indexed.

    blender --background --factory-startup --python handboards.py -- \
        --blend <file.blend> --label base --out-dir <dir>

The loop the rulings require is AUTHOR -> RENDER -> COMPARE TO THE
CANONICAL REFERENCES -> REJECT/REFINE, and a fingertip 6 mm across is
not visible on a whole-body board. These are hand-close orthographic
views, framed from the RIG rather than from the mesh, so the same
camera frames the base and both candidates and a side-by-side is a
comparison of geometry instead of a comparison of framings.

FOUR VIEWS PER HAND, and the palmar one is the reason this exists:
`ZYVRAX-HAND-TOPOLOGY-PLAN.md` records that the palmar surface appears
in NO artwork, so its only authority is the 3D master -- and an
authority that is never rendered is not an authority, it is an
assumption. So the palm is recorded here, at every candidate, whether
or not anything about it changed.

The lighting rig and the render settings are `lb_retopo.common`'s,
unchanged and deliberately: a side-by-side that changes the lighting is
comparing two lightings.

`builds/` is gitignored, so every frame is sha256-indexed into a
committed JSON. A PNG this lane cannot commit is still evidence if its
digest is.

BLENDER EXITS 0 ON AN UNCAUGHT EXCEPTION. Exits through `os._exit`.
"""
from __future__ import annotations

import argparse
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

from blender_scripts.authoring.hand import handgeom as hg  # noqa: E402
from blender_scripts.authoring.hand import handsurvey as hs  # noqa: E402
from blender_scripts.authoring.lb_retopo import common as cm  # noqa: E402

SIDES = ("Left", "Right")
FINGERS = ("Index", "Middle", "Little")

#: How much of the hand's own span the frame covers. 1.9 keeps the
#: whole hand plus a margin at every candidate, so nothing is cropped
#: differently between two frames that are meant to be compared.
FRAME_SPAN = 1.9
RENDER_PX = 900


def hand_frame(bones, side):                      # pragma: no cover
    """The hand's own axes, from the RIG.

    `f` runs along the middle finger, `s` across the knuckles from
    Little to Index, and `n` is their cross product -- the palm normal.
    Taken from bones rather than from the mesh so the camera does not
    move when the mesh does, which is the whole point of a comparison
    board.
    """
    hand = tuple(bones[f"{side}Hand"].head_local)
    tip = tuple(bones[f"{side}MiddleDistal"].tail_local)
    idx = tuple(bones[f"{side}IndexProximal"].head_local)
    lit = tuple(bones[f"{side}LittleProximal"].head_local)
    f = hg.normalized(hg.sub(tip, hand))
    s_raw = hg.sub(idx, lit)
    s = hg.normalized(hg.sub(s_raw, hg.scale(f, hg.dot(s_raw, f))))
    n = hg.normalized(hg.cross(f, s))
    centre = hg.scale(hg.add(hand, tip), 0.5)
    span = hg.dist(tip, hand)
    return {"f": f, "s": s, "n": n, "centre": centre, "span": span}


def place_camera(frame, direction, name):         # pragma: no cover
    centre = Vector(frame["centre"])
    data = bpy.data.cameras.new(name)
    data.type = "ORTHO"
    data.ortho_scale = frame["span"] * FRAME_SPAN
    cam = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(cam)
    cam.location = centre + Vector(direction).normalized() * (
        frame["span"] * 4.0)
    cam.rotation_euler = (centre - cam.location).to_track_quat(
        "-Z", "Y").to_euler()
    bpy.context.view_layer.update()
    return cam


def views_for(frame):                             # pragma: no cover
    """Palmar, dorsal, lateral and a distal oblique on the fingertips.

    The oblique is `0.55 f + 0.6 n + 0.35 s`, which looks down the
    fingers from in front and slightly above the back of the hand --
    the one angle where a tip's profile and its silhouette are both
    visible at once.
    """
    f, s, n = frame["f"], frame["s"], frame["n"]
    return (
        ("palmar", hg.scale(n, -1.0)),
        ("dorsal", n),
        ("lateral", s),
        ("tip_oblique", hg.add(hg.add(hg.scale(f, 0.55),
                                      hg.scale(n, 0.6)),
                               hg.scale(s, 0.35))),
    )


def main(argv=None):                              # pragma: no cover
    ap = argparse.ArgumentParser()
    ap.add_argument("--blend", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--index", required=True)
    rest = argv
    if rest is None:
        rest = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    args = ap.parse_args(rest)

    bpy.ops.wm.open_mainfile(filepath=args.blend)
    ob = hs._resolve("MESH")[0]
    arm = hs._resolve("ARMATURE")[0]
    bones = arm.data.bones

    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    bounds = cm.world_bounds(meshes)
    cm.setup_world()
    cm.add_lights(bounds, prefix="z11")

    out_dir = Path(args.out_dir)
    frames = []
    for side in SIDES:
        frame = hand_frame(bones, side)
        for vname, direction in views_for(frame):
            cam = place_camera(frame, direction, f"z11_{side}_{vname}")
            path = out_dir / f"{args.label}-{side.lower()}-{vname}.png"
            cm.render_to(str(path), cam, px=RENDER_PX, exposure=-1.0)
            frames.append({
                "label": args.label, "side": side, "view": vname,
                "path": str(path),
                "sha256": cm.sha256_file(path),
                "ortho_scale_m": round(frame["span"] * FRAME_SPAN, 6),
                "camera_direction": [round(c, 6) for c in direction],
            })

    index = Path(args.index)
    index.parent.mkdir(parents=True, exist_ok=True)
    record = {"schema": "af-hand-boards/1", "subject": args.blend,
              "label": args.label, "render_px": RENDER_PX,
              "mesh": ob.name, "frames": frames}
    with open(index, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(record, indent=1, sort_keys=True) + "\n")
    print("HAND_BOARDS_OK", args.label, len(frames))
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
