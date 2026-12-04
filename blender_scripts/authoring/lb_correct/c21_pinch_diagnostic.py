"""WHERE the two tips miss, decomposed in the palm's own frame.

Four hypotheses have now been tested against this hand and all four were
refuted by measurement: thumb direction (three parameters, swept to an
interior optimum), thumb length (swept up AND down, the search prefers
~1.0), the pinch pose (the full 2D grade grid finds its minimum on the
diagonal at full closure), and an earlier palm-proportional lengthening
(made the gap worse). The gap sits at 38.17mm against a 5.0mm
requirement and will not move.

Continuing to sweep would be guessing with extra steps. A scalar
distance cannot say WHY two points fail to meet -- only that they do. So
this stage reports the separation as a VECTOR in the palm frame (F
forward along the palm, S across it, N out of it), at rest and through
the closure, for the thumb and every finger.

The three axes answer three different questions. A miss along F means
one digit is reaching past or short of the other. A miss along S means
they are passing on either side. A miss along N means they are in
different layers -- one in front of the palm and one behind it -- which
no amount of curling in the same planes will ever fix.

This authors nothing.
"""
from __future__ import annotations

import sys
from pathlib import Path

import bpy
from mathutils import Vector

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

from blender_scripts.authoring.lb_correct import common          # noqa: E402
from blender_scripts.authoring.lb_correct import c15_hand_opposition as c15  # noqa: E402
from blender_scripts.authoring.motion import common as motion     # noqa: E402
from blender_scripts.authoring.motion import hand_sweep as hs     # noqa: E402
from factory.motion import hand as hand_mod                       # noqa: E402

STAGE = "c21_pinch_diagnostic"
GRADES = (0.0, 0.5, 0.85, 1.0)


def main() -> None:
    job = common.job_from_argv()
    out_dir = Path(job["out_dir"])
    stem = str(job.get("out_stem") or STAGE)
    json_out = common.guard_output(out_dir / f"{stem}.json")
    avatar_id = str(job.get("avatar_id", "lord-zyvrax"))
    side = str(job.get("side", "Left"))

    source = Path(job["source_blend"])
    bpy.ops.wm.open_mainfile(filepath=str(source), load_ui=False)

    anatomy = motion.Anatomy.load(avatar_id, REPO_ROOT)
    armature = hs._find_armature(job.get("armature"))
    bones = c15.extract_side_bones(armature, side)
    frame = hand_mod.palm_frame(bones)
    F = Vector(frame["F"]).normalized()
    S = Vector(frame["S"]).normalized()
    N = Vector(frame["N"]).normalized()
    origin = Vector(frame["knuckle_centroid"])

    def tip(digit):
        name = anatomy.bone(side, digit, anatomy.joints(digit)[-1])
        return armature.matrix_world @ armature.pose.bones[name].tail

    def head(digit):
        name = anatomy.bone(side, digit, anatomy.joints(digit)[0])
        return armature.matrix_world @ armature.pose.bones[name].head

    def palm_coords(p):
        d = p - origin
        return {"F_mm": round(d.dot(F) * 1000.0, 3),
                "S_mm": round(d.dot(S) * 1000.0, 3),
                "N_mm": round(d.dot(N) * 1000.0, 3)}

    digits = anatomy.digits_on(side)
    fingers = [d for d in digits if d != "Thumb"]

    hs._clear(armature)
    bpy.context.view_layer.update()
    report = {
        "stage": STAGE,
        "avatar_id": avatar_id,
        "side": side,
        "source": common.source_record(source),
        "palm_length_mm": frame.get("palm_length_mm"),
        "reading": {
            "F": "forward along the palm; a miss here is reaching past "
                 "or short",
            "S": "across the palm; a miss here is passing on either side",
            "N": "out of the palm; a miss here means different layers, "
                 "which curling cannot fix",
        },
        "bases": {d: palm_coords(head(d)) for d in digits},
        "closure": [],
    }

    bends = {}
    for d in digits:
        hs._clear(armature)
        bends[d] = hs.measure_bend(anatomy, armature, side, d)
    hs._clear(armature)

    for grade in GRADES:
        hs._clear(armature)
        for d in digits:
            hs._pose_digit(anatomy, armature, side, d, grade, bends[d])
        bpy.context.view_layer.update()
        thumb_tip = tip("Thumb")
        row = {"grade": grade,
               "Thumb_tip": palm_coords(thumb_tip),
               "fingers": {}}
        for f in fingers:
            ft = tip(f)
            sep = thumb_tip - ft
            row["fingers"][f] = {
                "tip": palm_coords(ft),
                "separation_mm": {
                    "F": round(sep.dot(F) * 1000.0, 3),
                    "S": round(sep.dot(S) * 1000.0, 3),
                    "N": round(sep.dot(N) * 1000.0, 3),
                    "total": round(sep.length * 1000.0, 3),
                },
            }
        report["closure"].append(row)

    hs._clear(armature)
    bpy.context.view_layer.update()
    common.write_json(json_out, report)

    last = report["closure"][-1]
    common.announce({
        "stage": STAGE,
        "ok": True,
        "out": str(json_out),
        "palm_length_mm": report["palm_length_mm"],
        "thumb_base": report["bases"].get("Thumb"),
        "at_full_closure": {
            "Thumb_tip": last["Thumb_tip"],
            "separation": {f: blk["separation_mm"]
                           for f, blk in last["fingers"].items()},
        },
    })


if __name__ == "__main__":                          # pragma: no cover
    main()
