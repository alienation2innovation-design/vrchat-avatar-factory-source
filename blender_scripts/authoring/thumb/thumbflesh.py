"""Is there a thumb to author, or only a bone? MEASURED, both ways.

    blender --background --factory-startup --python thumbflesh.py -- \
        --blend <in.blend> --out <flesh.json>

READ-ONLY.

WHY THIS IS A SEPARATE INSTRUMENT. `thumbprobe` reports 47 / 64
vertices weighted to a thumb bone, none of them past `s = 0.10` of a
112 mm chain, and ZERO vertices at all on `{side}ThumbDistal` above the
pad's 0.5 weight floor. That has two completely different causes and
they need opposite work:

  A  THE FLESH EXISTS AND IS MIS-WEIGHTED. A thumb was modelled and its
     vertices are dominated by `{side}Hand`, so the bone rotates and
     the skin stays with the palm. That is a weight-painting job.

  B  THE FLESH DOES NOT EXIST. The bones run out of the hand into empty
     space. Then no roll, no curl table and no weight map produces a
     thumb, and the pinch gate is unreachable until somebody models one.

The difference is not a matter of opinion and it is not visible in a
weight census, because a weight census can only see vertices that HAVE
the weight. So this walks the mesh geometrically: for each station
along the thumb's own rest chain, how many vertices of the WHOLE mesh
lie within a radius of the chain axis, and what are they dominated by.

A station with vertices dominated by `{side}Hand` is case A. A station
with no vertices within any plausible digit radius is case B.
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
except ImportError:                               # pragma: no cover
    bpy = None

from blender_scripts.authoring.thumb import thumbprobe as tp  # noqa: E402
from factory.motion import digit_axis as da                   # noqa: E402

#: Radii to test, in millimetres. The widest is deliberately absurd for
#: a digit -- 40 mm is most of a palm -- so that "nothing within 40 mm"
#: cannot be argued away as too tight a search.
RADII_MM = (5.0, 10.0, 15.0, 20.0, 30.0, 40.0)

#: Stations along the chain, as an arc-length fraction.
STATIONS = tuple(i / 20.0 for i in range(-2, 23))


def census(mesh, bones, side):                    # pragma: no cover
    weights = tp.vertex_weights(mesh)
    thumb = tp.digit_rest(bones, side, "Thumb")
    root = thumb.bones[0].head
    tip = thumb.bones[-1].tail
    axis = da.sub(tip, root)
    span = da.length(axis)
    u = da.unit(axis)

    co = [tuple(v.co) for v in mesh.data.vertices]
    proj, radial = [], []
    for p in co:
        d = da.sub(p, root)
        t = da.dot(d, u)
        proj.append(t / span if span else 0.0)
        radial.append(da.length(da.sub(d, da.scale(u, t))) * 1000.0)

    #: The comparison digit. Index is skinned and its shell is accepted,
    #: so its own radius profile is what "a digit of this hand looks
    #: like" means here, rather than a number this lane invented.
    index = tp.digit_rest(bones, side, "Index")
    iroot, itip = index.bones[0].head, index.bones[-1].tail
    iaxis = da.sub(itip, iroot)
    ispan = da.length(iaxis)
    iu = da.unit(iaxis)
    index_names = {b.name for b in index.bones}
    iradii = []
    for i, p in enumerate(co):
        if sum(v for k, v in weights[i].items() if k in index_names) < 0.05:
            continue
        d = da.sub(p, iroot)
        t = da.dot(d, iu)
        if not (0.0 <= t / ispan <= 1.0):
            continue
        iradii.append(da.length(da.sub(d, da.scale(iu, t))) * 1000.0)
    iradii.sort()

    rows = []
    half = (STATIONS[1] - STATIONS[0]) / 2.0
    for stn in STATIONS:
        lo, hi = stn - half, stn + half
        inside = [i for i in range(len(co)) if lo <= proj[i] < hi]
        row = {"station": round(stn, 4),
               "mm_from_root": round(stn * span * 1000.0, 3),
               "verts_in_slab": len(inside)}
        for r in RADII_MM:
            near = [i for i in inside if radial[i] <= r]
            dom = {}
            for i in near:
                w = weights[i]
                g = max(w.items(), key=lambda kv: kv[1])[0] if w else ""
                dom[g] = dom.get(g, 0) + 1
            row[f"within_{int(r)}mm"] = len(near)
            if r == 20.0:
                row["dominant_within_20mm"] = dict(
                    sorted(dom.items(), key=lambda kv: -kv[1])[:6])
        row["min_radial_mm"] = (round(min((radial[i] for i in inside),
                                          default=float("inf")), 4)
                                if inside else None)
        rows.append(row)

    return {
        "side": side,
        "chain_span_mm": round(span * 1000.0, 4),
        "index_radius_mm": {
            "n": len(iradii),
            "median": round(iradii[len(iradii) // 2], 4) if iradii else None,
            "p90": (round(iradii[int(0.9 * (len(iradii) - 1))], 4)
                    if iradii else None),
            "max": round(iradii[-1], 4) if iradii else None,
            "what_this_is": ("the radial spread of the INDEX's own skin "
                             "about its own chain, on this same mesh. It "
                             "is the scale a thumb's flesh would have to "
                             "occupy, measured on an accepted digit "
                             "rather than chosen by this lane."),
        },
        "stations": rows,
    }


def main(argv=None):                              # pragma: no cover
    ap = argparse.ArgumentParser()
    ap.add_argument("--blend", required=True)
    ap.add_argument("--out", required=True)
    rest = argv
    if rest is None:
        rest = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    args = ap.parse_args(rest)

    bpy.ops.wm.open_mainfile(filepath=args.blend, load_ui=False)
    mesh = tp.resolve("MESH")
    arm = tp.resolve("ARMATURE")
    rec = {"schema": "af-thumb-flesh/1", "subject": args.blend,
           "radii_mm": list(RADII_MM),
           "sides": {s: census(mesh, arm.data.bones, s)
                     for s in ("Left", "Right")}}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    print("THUMB_FLESH_OK")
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
