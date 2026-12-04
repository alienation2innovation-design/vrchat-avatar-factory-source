"""Is the thumb really twice the little finger? Measured LIKE FOR LIKE.

    blender --background --factory-startup --python thumbfree.py -- \
        --blend <in.blend> --out <free.json>

READ-ONLY.

WHY THIS INSTRUMENT EXISTS. The brief, the manifest and
`ZYVRAX-THUMB-SOLVER.md` all quote **Thumb/Little = 1.9569** -- "a thumb
nearly TWICE the little finger" -- as the aesthetic cost of authoring at
the 112.0 mm chain, and the Lead's length decision is stated against it.

That ratio sums three bones on each digit. On a Unity/VRChat humanoid
those three bones are NOT the same three anatomical bones:

    Thumb    ThumbProximal = the METACARPAL, then proximal and distal
             phalanx.  Its root is at the CARPO-metacarpal joint,
             inside the palm.
    Finger   {Digit}Proximal = the PROXIMAL PHALANX.  Its root is the
             METACARPAL HEAD -- the knuckle.  The finger metacarpal is
             not a humanoid bone and is not in the sum.

So `Thumb` counts a bone that `Little` structurally omits, and this
repository's own procedural skeleton says so in as many words:
`blender_scripts/builder/v2/skeleton2.py` roots the fingers at
`knuckle_x` and the thumb at `wrist_x + 0.012`.

This measures both readings on the real rig and reports them side by
side, so a length decision is taken against a comparison that holds.
Nothing here changes a bone, and nothing here is an argument for a
particular length -- it is an argument that the two numbers are not the
same number.
"""
from __future__ import annotations

import argparse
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
except ImportError:                               # pragma: no cover
    bpy = None

from blender_scripts.authoring.thumb import thumbprobe as tp  # noqa: E402
from factory.motion import digit_axis as da                   # noqa: E402

_T0 = time.time()
FINGERS = ("Index", "Middle", "Little")


def _stage(msg):                                  # pragma: no cover
    print("[%8.2fs] %s" % (time.time() - _T0, msg), flush=True)


def free_lengths(bones, side):                    # pragma: no cover
    thumb = tp.digit_rest(bones, side, "Thumb")
    segs = [da.length(da.sub(b.tail, b.head)) * 1e3 for b in thumb.bones]
    whole = sum(segs)
    #: The thumb MINUS its metacarpal: the two phalanges only, which is
    #: the same anatomical span a finger's three humanoid bones cover.
    free = sum(segs[1:])

    #: ARMATURE SPACE, not parent-relative. `bone.head` on an
    #: `armature.data.bones` item is PARENT-RELATIVE, so a first
    #: version of this file projected the digit roots onto a Hand
    #: bone that read head (0,0,0) tail (0,123,0) and produced
    #: -105 to -300 mm "along the hand". `head_local` is the
    #: armature-space one, which is what `thumbprobe.bone_rest`
    #: uses and why the digit chains agreed while the hand did not.
    hand = None
    hb = bones.get("%sHand" % side)
    h_head = h_tail = None
    if hb is not None:
        h_head, h_tail = tuple(hb.head_local), tuple(hb.tail_local)
        hand = {"head": [round(c * 1e3, 4) for c in h_head],
                "tail": [round(c * 1e3, 4) for c in h_tail],
                "length_mm": round(da.length(
                    da.sub(h_tail, h_head)) * 1e3, 4)}

    rows = {}
    for f in FINGERS:
        d = tp.digit_rest(bones, side, f)
        fs = [da.length(da.sub(b.tail, b.head)) * 1e3 for b in d.bones]
        rec = {"bones": [b.name for b in d.bones],
               "segment_lengths_mm": [round(x, 4) for x in fs],
               "whole_mm": round(sum(fs), 4),
               "root": [round(c * 1e3, 4) for c in d.bones[0].head]}
        if hb is not None:
            # How far along the Hand bone does this digit start? A digit
            # rooted at the knuckle starts near the Hand TAIL; a digit
            # rooted at the wrist starts near the Hand HEAD.
            hu = da.unit(da.sub(h_tail, h_head))
            hl = da.length(da.sub(h_tail, h_head))
            t = da.dot(da.sub(d.bones[0].head, h_head), hu)
            rec["along_hand_bone_mm"] = round(t * 1e3, 4)
            rec["along_hand_bone_fraction"] = round(t / hl, 5) if hl else None
        rows[f] = rec

    thumb_rec = {"bones": [b.name for b in thumb.bones],
                 "segment_lengths_mm": [round(x, 4) for x in segs],
                 "whole_mm": round(whole, 4),
                 "free_mm": round(free, 4),
                 "metacarpal_mm": round(segs[0], 4),
                 "root": [round(c * 1e3, 4) for c in thumb.bones[0].head],
                 "mcp": [round(c * 1e3, 4) for c in thumb.bones[0].tail]}
    if hb is not None:
        hu = da.unit(da.sub(h_tail, h_head))
        hl = da.length(da.sub(h_tail, h_head))
        t = da.dot(da.sub(thumb.bones[0].head, h_head), hu)
        thumb_rec["along_hand_bone_mm"] = round(t * 1e3, 4)
        thumb_rec["along_hand_bone_fraction"] = round(t / hl, 5) if hl else None
        t2 = da.dot(da.sub(thumb.bones[0].tail, h_head), hu)
        thumb_rec["mcp_along_hand_bone_mm"] = round(t2 * 1e3, 4)
        thumb_rec["mcp_along_hand_bone_fraction"] = (
            round(t2 / hl, 5) if hl else None)

    ratios = {}
    for f in FINGERS:
        w = rows[f]["whole_mm"]
        ratios[f] = {
            "quoted_whole_over_whole": round(whole / w, 4) if w else None,
            "free_over_whole": round(free / w, 4) if w else None,
        }

    return {"side": side, "hand_bone": hand, "thumb": thumb_rec,
            "fingers": rows, "ratios_thumb_over_finger": ratios}


def main(argv=None):                              # pragma: no cover
    ap = argparse.ArgumentParser()
    ap.add_argument("--blend", required=True)
    ap.add_argument("--out", required=True)
    rest = argv
    if rest is None:
        rest = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    args = ap.parse_args(rest)

    _stage("open %s" % args.blend)
    bpy.ops.wm.open_mainfile(filepath=args.blend, load_ui=False)
    arm = tp.resolve("ARMATURE")
    rec = {"schema": "af-thumb-free/1", "subject": args.blend,
           "sides": {s: free_lengths(arm.data.bones, s)
                     for s in ("Left", "Right")}}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    _stage("THUMB_FREE_OK")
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
