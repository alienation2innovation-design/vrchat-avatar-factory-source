"""Why does Left thumb_opposition read 27.49 and Right 30.98? (READ ONLY)

Stage args: --blend <path> --out <json> [--avatar lord-z]

Reproduces `hand_sweep._rest_opposition_facts` per side, then answers,
by substitution rather than by argument:

  * how far each hand bone (head, tail) is from the mirror image of its
    opposite-side twin (character left/right is the X axis: +X left);
  * O1 with the Left palm frame and the Right thumb bone mirrored onto
    it, and the reverse -- which isolates the THUMB BONE from the PALM
    FRAME (knuckle row + wrist) as the source of the 3.49 degrees.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

import bpy  # noqa: E402

from factory.motion import hand as hand_mod  # noqa: E402


def records(armature, side):
    out = {}
    for bone in armature.data.bones:
        if not bone.name.startswith(side):
            continue
        key = bone.name[len(side):]
        head, tail = bone.head_local, bone.tail_local
        d = tail - head
        length = d.length
        out[key] = {"head": [float(v) for v in head],
                    "tail": [float(v) for v in tail],
                    "direction": ([float(v / length) for v in d]
                                  if length > 0 else [0.0, 0.0, 0.0]),
                    "bend_axis": [float(v) for v in bone.x_axis]}
    return out


def mirror(rec):
    def m(p):
        return [-p[0], p[1], p[2]]
    return {k: {"head": m(v["head"]), "tail": m(v["tail"]),
                "direction": m(v["direction"]),
                "bend_axis": [v["bend_axis"][0], -v["bend_axis"][1],
                              -v["bend_axis"][2]]}
            for k, v in rec.items()}


def o1(bones):
    frame = hand_mod.palm_frame(bones)
    thumb = bones["ThumbProximal"]
    d = hand_mod._unit(thumb["direction"])
    n = frame["N"]
    return {"o1_deg": round(math.degrees(math.asin(
        max(-1, min(1, hand_mod._dot(d, n))))), 4),
        "N": [round(c, 4) for c in n], "F": [round(c, 4) for c in frame["F"]],
        "S": [round(c, 4) for c in frame["S"]],
        "thumb_dir": [round(c, 4) for c in d],
        "thumb_dir_in_FSN": [round(hand_mod._dot(d, frame[k]), 4)
                             for k in ("F", "S", "N")]}


def main(argv=None):
    argv = argv if argv is not None else (
        sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    ap = argparse.ArgumentParser()
    ap.add_argument("--blend", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    bpy.ops.wm.open_mainfile(filepath=a.blend, load_ui=False)
    arm = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
    left, right = records(arm, "Left"), records(arm, "Right")
    rm = mirror(right)
    twin = {}
    for key in sorted(set(left) & set(rm)):
        if "Thumb" not in key and "Hand" not in key and not any(
                f in key for f in ("Index", "Middle", "Ring", "Little")):
            continue
        dh = math.dist(left[key]["head"], rm[key]["head"]) * 1000
        dt = math.dist(left[key]["tail"], rm[key]["tail"]) * 1000
        dd = math.degrees(math.acos(max(-1, min(1, hand_mod._dot(
            left[key]["direction"], rm[key]["direction"])))))
        twin[key] = {"head_mm": round(dh, 3), "tail_mm": round(dt, 3),
                     "dir_deg": round(dd, 3)}
    swap_l = {**left, "ThumbProximal": rm["ThumbProximal"]}
    swap_r = {**rm, "ThumbProximal": left["ThumbProximal"]}
    res = {
        "left": o1(left), "right": o1(right), "right_mirrored": o1(rm),
        "left_palm_with_right_thumb": o1(swap_l),
        "right_palm_with_left_thumb": o1(swap_r),
        "twin_mismatch": twin,
        "thumb_chain": {
            side: {k: {kk: (vv if not isinstance(vv, list)
                            else [round(c * 1000, 3) for c in vv])
                       for kk, vv in v.items()
                       if kk in ("head", "tail")}
                   for k, v in rec.items() if k.startswith("Thumb")}
            for side, rec in (("Left", left), ("Right", right))}}
    Path(a.out).write_text(json.dumps(res, indent=1, sort_keys=True)
                           + "\n", encoding="utf-8")
    print("<<<THUMB>>>" + json.dumps({k: res[k] for k in (
        "left", "right", "left_palm_with_right_thumb",
        "right_palm_with_left_thumb")}) + "<<<END>>>")


if __name__ == "__main__":
    main()
