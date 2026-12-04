"""Palm-close boards: the palmar surface, rendered, because nothing drew it.

    blender --background --factory-startup --python palmboards.py -- \
        --blend <file.blend> --label base --out-dir <dir> --index <json>

`factory/limbref/authority.py#palm_arch_and_depth` says it plainly --
"an arch is a property of the surface nobody drew" -- and
`contracts/hand-topology/lord-zyvrax.json#/features/palm_depth` records
a REFERENCE GAP: *no palmar view exists in any artwork*. Ruling 6 then
fixes what the authority is when the reference cannot supply it:
CANONICAL REFERENCES + ANATOMICAL CONTINUITY + DEFORMATION QUALITY. For
this one surface the first of those three is empty, so the authority can
only ever be the 3D master -- and **an authority that is never rendered
is not an authority, it is an assumption.**

So the palm is rendered at every candidate, whether or not anything
about it changed, and the BEFORE frames are rendered before a vertex
moves.

The frame is built from the RIG and centred on the PALM -- the midpoint
of `Hand.head` and the knuckle centroid -- rather than on the whole hand,
because a board that frames wrist-to-fingertip spends most of its pixels
on the digits and this lane's subject is the 123 mm between them. The
camera therefore does not move when the mesh does, which is what makes
two frames a comparison of geometry instead of a comparison of framings.

Lighting and render settings are `lb_retopo.common`'s, unchanged: a
side-by-side that changes the lighting is comparing two lightings.

`builds/` is gitignored, so every frame is sha256-indexed into a JSON
this lane commits. A PNG that cannot be committed is still evidence if
its digest is -- though a PNG hash is a tamper check on a file and never
a statement about what the picture shows.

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

from blender_scripts.authoring.hand import handsurvey as hs  # noqa: E402
from blender_scripts.authoring.lb_retopo import common as cm  # noqa: E402
from blender_scripts.authoring.palm import palmgeom as pg  # noqa: E402

SIDES = ("Left", "Right")
FINGERS = ("Index", "Middle", "Little")

#: How much of the palm's own span the frame covers. 2.6 keeps the whole
#: palm, the wrist seam and the first third of the digits in view at
#: every candidate, so nothing is cropped differently between two frames
#: that are meant to be compared.
FRAME_SPAN = 2.6
RENDER_PX = 900


def palm_camera_frame(bones, side):               # pragma: no cover
    """The palm's own axes and centre, from the RIG.

    Deliberately the SAME `F`/`S`/`N` construction `limb_shell_probe.
    palm_frame` uses and `palmprobe` measures in, so a feature seen in a
    frame and a number measured in the probe are in one coordinate
    system. The centre is the palm's midpoint and the span is the
    wrist-to-knuckle distance.
    """
    prox = [f"{side}{d}Proximal" for d in FINGERS]
    from blender_scripts.authoring.motion import limb_shell_probe as sp
    f, s, n, centroid = sp.palm_frame(
        [tuple(bones[p].head_local) for p in prox],
        [tuple(bones[p].tail_local) for p in prox],
        tuple(bones[f"{side}Hand"].head_local),
        tuple(bones[f"{side}IndexProximal"].head_local),
        tuple(bones[f"{side}LittleProximal"].head_local))
    wrist = tuple(bones[f"{side}Hand"].head_local)
    centre = pg.scale(pg.add(wrist, centroid), 0.5)
    span = pg.dist(centroid, wrist)
    return {"f": f, "s": s, "n": n, "centre": centre, "span": span}


def views_for(frame):                             # pragma: no cover
    """Five views, and the first two are the ones that did not exist.

    `+N` is VOLAR, so the PALMAR camera stands at `+N` and looks back
    along `-N`; the DORSAL camera is its opposite, and it is where the
    knuckle heads have to read.

    THE FIRST VERSION OF THIS TABLE HAD THOSE TWO LABELS SWAPPED, and the
    render is what caught it: the frame named `dorsal` came back showing
    the palm, the thumb and three claws. `place_camera` puts the camera
    AT `centre + direction`, so a camera on `-N` sees the `-N` face --
    the back of the hand -- and naming that view "palmar" would have put
    a picture of a dorsum under every palm claim in this report. The
    convention is now stated where it is used, and it agrees with the
    contract's own `palm_frame` note that `+N` is volar.

    The two obliques are raking. A 2-4 mm convexity on a matte surface is
    close to invisible to a camera on its own normal and obvious to one
    30 degrees off it, so a knuckle head that reads only on the rake is a
    knuckle head that is too shallow, and the pair of views is what makes
    that judgeable instead of arguable.
    """
    f, s, n = frame["f"], frame["s"], frame["n"]
    return (
        ("palmar", n),
        ("dorsal", pg.scale(n, -1.0)),
        ("radial", pg.scale(s, -1.0)),
        ("dorsal_rake", pg.normalized(pg.add(pg.scale(n, -0.86),
                                             pg.scale(f, -0.50)))),
        ("palmar_rake", pg.normalized(pg.add(pg.scale(n, 0.86),
                                             pg.scale(s, 0.50)))),
    )


def place_camera(frame, direction, name):         # pragma: no cover
    centre = Vector(frame["centre"])
    data = bpy.data.cameras.new(name)
    data.type = "ORTHO"
    data.ortho_scale = frame["span"] * FRAME_SPAN
    cam = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(cam)
    cam.location = centre + Vector(direction).normalized() * (
        frame["span"] * 6.0)
    cam.rotation_euler = (centre - cam.location).to_track_quat(
        "-Z", "Y").to_euler()
    bpy.context.view_layer.update()
    return cam


def main(argv=None):                              # pragma: no cover
    ap = argparse.ArgumentParser()
    ap.add_argument("--blend", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--index", required=True)
    ap.add_argument("--sides", default="Left,Right")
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
    cm.add_lights(bounds, prefix="z11palm")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for side in [x for x in SIDES if x in args.sides.split(",")]:
        frame = palm_camera_frame(bones, side)
        for vname, direction in views_for(frame):
            cam = place_camera(frame, direction, f"z11p_{side}_{vname}")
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
    record = {"schema": "af-palm-boards/1", "subject": args.blend,
              "label": args.label, "render_px": RENDER_PX,
              "frame_span": FRAME_SPAN,
              "mesh": ob.name, "frames": frames}
    with open(index, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(record, indent=1, sort_keys=True) + "\n")
    print("PALM_BOARDS_OK", args.label, len(frames))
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
