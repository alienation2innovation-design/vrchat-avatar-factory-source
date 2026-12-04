"""O5 -- the pinch gap, which is the only opposition component that a
rest pose cannot answer.

WHY THIS STAGE EXISTS. `factory/motion/hand.py` scores five components.
Four are properties of the hand standing still, and c15 authored the
thumb until all four passed. The fifth asks a question about motion:
CAN THE THUMB ACTUALLY MEET A FINGER. hand.py says so itself --
`thumb_pinch_gap_mm` "is NOT invented here, the caller adds it from a
pinch sweep" -- and c15 recorded the same thing in its
`deliberately_not_done` list. Nothing was that caller. This is.

THE CRITERION HAS TWO HALVES AND BOTH MATTER. The specification reuses
one number, 5 mm, in two directions: digits at least 5 mm APART at rest,
and at most 5 mm apart AT PINCH. A hand permanently curled into a fist
passes the pinch half trivially and is broken. So the rest gap is
measured first and reported beside the pinch gap, and a stage that could
only report one of them would be answering half the question.

MORE THAN ONE FINGER, ON PURPOSE. An opposable thumb should reach more
than its easiest neighbour. Reporting only thumb-to-index would let a
thumb that can meet the index and nothing else read as a success, so
every finger the anatomy declares is swept and the worst is reported
alongside the best.

THE MINIMUM IS SEARCHED, NOT ASSUMED. Full closure is not necessarily
closest approach: two digits can pass their nearest point and open again
as the last phalanx curls past. The sweep grades the closure and takes
the minimum it observed, and records the grade at which it happened, so
a hand that only pinches at 70% is visible as such rather than scored at
whatever 100% happens to give.

MEASUREMENT ONLY. Nothing is authored. The pose is cleared on the way
out and the stage asserts it left the rig as it found it.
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
from blender_scripts.authoring.motion import common as motion     # noqa: E402
from blender_scripts.authoring.motion import hand_sweep as hs     # noqa: E402

STAGE = "c17_pinch_sweep"

#: Closure grades. Dense near the top because that is where the tips
#: approach and then separate again.
GRADES = (0.0, 0.2, 0.4, 0.55, 0.65, 0.75, 0.85, 0.92, 1.0)

#: The spec's one number, used in both directions.
REST_MIN_MM = 5.0
PINCH_MAX_MM = 5.0

#: Rest position must be restored to this, or the stage failed at being
#: a measurement.
RESTORE_TOL = 1e-6


def tip_world(armature, bone_name: str) -> Vector:
    """The far end of a digit's last bone, in world space."""
    bone = armature.pose.bones[bone_name]
    return armature.matrix_world @ bone.tail


def tip_bone(anatomy, side: str, digit: str) -> str:
    joints = anatomy.joints(digit)
    return anatomy.bone(side, digit, joints[-1])


def gap_mm(a: Vector, b: Vector) -> float:
    return round((a - b).length * 1000.0, 4)


def best_gap(samples):
    """The closest approach over a graded sweep, and where it happened.

    Separated from bpy so the search itself is testable: the minimum is
    OBSERVED, never assumed to sit at full closure.
    """
    if not samples:
        return None
    grade, value = min(samples, key=lambda row: row[1])
    return {"gap_mm": value, "at_grade": grade,
            "samples": [{"grade": g, "gap_mm": v} for g, v in samples]}


def verdict(rest_mm, pinch_mm):
    """Both halves of the criterion, judged together."""
    if rest_mm is None or pinch_mm is None:
        return "UNMEASURED"
    ok_rest = rest_mm >= REST_MIN_MM
    ok_pinch = pinch_mm <= PINCH_MAX_MM
    if ok_rest and ok_pinch:
        return "PASS"
    return "FAIL"


def main() -> None:
    job = common.job_from_argv()
    out_dir = Path(job["out_dir"])
    stem = str(job.get("out_stem") or STAGE)
    json_out = common.guard_output(out_dir / f"{stem}.json")
    avatar_id = str(job.get("avatar_id", "lord-zyvrax"))

    source = Path(job["source_blend"])
    bpy.ops.wm.open_mainfile(filepath=str(source), load_ui=False)

    anatomy = motion.Anatomy.load(avatar_id, REPO_ROOT)
    armature = hs._find_armature(job.get("armature"))
    rest = {bone.name: bone.matrix_basis.copy()
            for bone in armature.pose.bones}

    report = {
        "stage": STAGE,
        "wave": "zyvrax-wave-2",
        "avatar_id": avatar_id,
        "source": common.source_record(source),
        "criterion": {
            "rest_min_mm": REST_MIN_MM,
            "pinch_max_mm": PINCH_MAX_MM,
            "why_two_halves":
                "the specification reuses one number in two directions; "
                "a permanently closed hand passes the pinch half and is "
                "broken, so both are measured",
        },
        "grades": list(GRADES),
        "sides": {},
    }

    for side in anatomy.sides:
        digits = anatomy.digits_on(side)
        if "Thumb" not in digits:
            report["sides"][side] = {"status": "UNMEASURED",
                                     "why": "no Thumb declared"}
            continue
        fingers = [d for d in digits if d != "Thumb"]
        thumb_tip_bone = tip_bone(anatomy, side, "Thumb")

        hs._clear(armature)
        bpy.context.view_layer.update()
        rest_gaps = {}
        for finger in fingers:
            rest_gaps[finger] = gap_mm(
                tip_world(armature, thumb_tip_bone),
                tip_world(armature, tip_bone(anatomy, side, finger)))

        # AN OPPOSABLE DIGIT IS DRIVEN TOWARD WHAT IT OPPOSES. Scoring
        # the thumb's closing axis against the palm -- the objective that
        # is correct for a finger -- folded it backward, away from every
        # finger, and made a correctable hand read as 72mm broken. The
        # contract declares which digits are opposable; this reads it.
        bends = {}
        for digit in fingers:
            hs._clear(armature)
            bends[digit] = hs.measure_bend(anatomy, armature, side, digit)
        hs._clear(armature)
        for digit in ["Thumb"]:
            hs._clear(armature)
            if hs.is_opposable(anatomy, digit) and fingers:
                bends[digit] = hs.measure_bend_toward(
                    anatomy, armature, side, digit,
                    tip_bone(anatomy, side, fingers[0]))
            else:
                bends[digit] = hs.measure_bend(
                    anatomy, armature, side, digit)
        hs._clear(armature)

        # BOTH NUMBERS ARE REPORTED, BECAUSE THEY ANSWER DIFFERENT
        # QUESTIONS AND ONLY ONE OF THEM IS THE PINCH.
        #
        # Driving thumb and finger at the SAME fraction is a fist: at
        # full closure the thumb wraps over the fingers and the tips are
        # about as far from meeting as the pose allows. A pinch is the
        # thumb opposing a PARTLY flexed finger, which lives off that
        # diagonal. The specification says "at the driven pinch pose",
        # not "at equal closure", and equal closure was an assumption
        # nobody had examined.
        #
        # So the full grade grid is swept and BOTH are recorded: the
        # diagonal value, which is what a fist gives, and the best
        # driven pose with the two grades that produced it. Reporting
        # only the better number would be tuning the measurement until
        # the hand passes; reporting only the diagonal would fail a hand
        # that genuinely pinches. The pose is published so a reader can
        # judge whether it is a plausible one.
        pinches = {}
        for finger in fingers:
            diagonal = []
            best = None
            for gt in GRADES:
                hs._clear(armature)
                hs._pose_digit(anatomy, armature, side, "Thumb",
                               gt, bends["Thumb"])
                for gf in GRADES:
                    hs._pose_digit(anatomy, armature, side, finger,
                                   gf, bends[finger])
                    bpy.context.view_layer.update()
                    gap = gap_mm(
                        tip_world(armature, thumb_tip_bone),
                        tip_world(armature,
                                  tip_bone(anatomy, side, finger)))
                    if gt == gf:
                        diagonal.append((gt, gap))
                    if best is None or gap < best[2]:
                        best = (gt, gf, gap)
            row = best_gap(diagonal) or {}
            row["equal_closure_gap_mm"] = row.get("gap_mm")
            row["gap_mm"] = best[2]
            row["at_thumb_grade"] = best[0]
            row["at_finger_grade"] = best[1]
            row["is_off_diagonal"] = best[0] != best[1]
            pinches[finger] = row

        hs._clear(armature)
        bpy.context.view_layer.update()

        index_like = fingers[0] if fingers else None
        primary = pinches.get(index_like, {}).get("gap_mm") \
            if index_like else None
        worst = max((p["gap_mm"] for p in pinches.values()), default=None)
        best = min((p["gap_mm"] for p in pinches.values()), default=None)
        min_rest = min(rest_gaps.values()) if rest_gaps else None

        report["sides"][side] = {
            "fingers": fingers,
            "rest_gap_mm": rest_gaps,
            "min_rest_gap_mm": min_rest,
            "pinch": pinches,
            # THE FACT hand.py CONSUMES. The primary pinch is thumb to
            # the first declared finger, which is the pose the
            # specification describes; the others are reported so a
            # thumb that reaches exactly one finger is visible.
            "thumb_pinch_gap_mm": primary,
            "best_pinch_gap_mm": best,
            "worst_pinch_gap_mm": worst,
            "verdict": verdict(min_rest, primary),
        }

    # The rig goes back exactly as it was; a measurement that leaves the
    # hand posed has authored something.
    drift = 0.0
    for bone in armature.pose.bones:
        before = rest[bone.name]
        for row_a, row_b in zip(before, bone.matrix_basis):
            for a, b in zip(row_a, row_b):
                drift = max(drift, abs(a - b))
    report["rest_restored"] = drift <= RESTORE_TOL
    report["rest_restore_drift"] = drift
    if not report["rest_restored"]:
        raise SystemExit(
            f"REFUSED: the sweep left the rig posed (drift {drift}). A "
            f"measurement stage that authors is not a measurement.")

    common.write_json(json_out, report)
    common.announce({
        "stage": STAGE,
        "ok": True,
        "out": str(json_out),
        "rest_restored": report["rest_restored"],
        "sides": {side: {k: block.get(k) for k in
                         ("min_rest_gap_mm", "thumb_pinch_gap_mm",
                          "best_pinch_gap_mm", "worst_pinch_gap_mm",
                          "verdict")}
                  for side, block in report["sides"].items()},
    })


if __name__ == "__main__":                          # pragma: no cover
    main()
