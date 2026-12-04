"""ZYVRAX WAVE 2 -- the arm reaches, and the hand does not grow with it.

WHAT THIS STAGE IS FOR. Wave 1 corrected where the arm chain STARTS and
how its length is DISTRIBUTED, and deliberately did not change the total
length: `shoulder_to_wrist_mm` came out of `c12_arm_structure` at exactly
the 431.084mm it went in at, because the smallest lengthening that
clears the commercial envelope can only be computed against the
CORRECTED foundation. That computation has now been done, twice, by two
implementations that share no code path:

  bisection over ik_matrix.build   +141.04  mm   (Wave 1 Lead)
  analytic closed form             +141.031 mm   (factory.motion.reachcheck)

They agree to nine microns. The binding constraint is
`segment-sum-convention` on the shoulder-datum directions (forward,
overhead, cross_body), which want 572.121mm of shoulder-to-wrist against
the candidate's 431.091mm.

THE MOVE IS A UNIFORM SCALE ABOUT THE SHOULDER JOINT, and that choice is
what preserves the thing Wave 1 bought. Scaling every bone from
`UpperArm` outward about the joint multiplies BOTH segments by the same
factor, so `elbow_fraction` is invariant under it -- 0.55 goes in and
0.55 comes out, with no second correction needed and no opportunity to
drift. Distributing the extension by hand into one segment would hit the
total and destroy the fraction; that is the "short humerus + huge
forearm" shape this project has already paid for once, in the opposite
direction.

    scale = 572.115 / 431.084 = 1.32716
    upper  237.096 -> 314.663   (+77.567)
    lower  193.988 -> 257.452   (+63.464)

THE HAND IS NOT GROWN. `c8_reach` established the rule and the mechanism:
the digits are approved geometry and a hand that scales with the arm
stops matching the controller it has to hold. Everything from the wrist
outward is scaled back by 1/scale about the NEW wrist, so `hand_mm` is
preserved to the micron and the four digits keep their proportions.

WHAT MUST NOT MOVE, AND IS CHECKED. The shoulder joint itself is the
scale origin, so `biacromial_mm` is invariant by construction -- Wave 1's
corrected 410.900mm survives untouched, and so does the clavicle. The
eye and the crown are outside the arm chain entirely, so the viewpoint,
the floor placement and the stature datum are unaffected; the stage
refuses if any of them moves at all.

A NOTE ON THE MESH. This stage moves bones and carries the mesh by
linear blend skinning, exactly as `c12` and `c8_reach` do. It does NOT
reshape the arm's silhouette: the deltoid, the forearm taper and the
bracer fit are a separate authoring concern, because a stage that
lengthened the arm AND resculpted it would make neither result
attributable. The measured deformation is reported so the next stage
knows what it is inheriting.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

from blender_scripts.authoring.lb_correct import c1_tpose        # noqa: E402
from blender_scripts.authoring.lb_correct import c12_arm_structure as c12  # noqa: E402
from blender_scripts.authoring.lb_correct import common          # noqa: E402

STAGE = "c13_arm_length"

#: The Wave-1 candidate. This stage chains off it explicitly rather than
#: reading the master pointer, because the pointer still names the
#: PREDECESSOR: the Wave-1 candidate was never promoted, and it is
#: waiting on Gary's visual review. Reading the pointer here would
#: silently lengthen the arm of the avatar Wave 1 already superseded.
DEFAULT_SOURCE = (REPO_ROOT / "builds" / "_work" / "lord-beeruz"
                  / "1.1.0-pc-wave1" / "c12_arm_structure.blend")

#: Measured by factory.motion.reachcheck against the candidate's own
#: sweep, and cross-checked against the Wave-1 bisection.
TARGET_SHOULDER_TO_WRIST_MM = 572.115

#: `UpperArm / (UpperArm + LowerArm)`. Both commercial body profiles
#: declare this. It is preserved BY CONSTRUCTION under a uniform scale;
#: it is asserted anyway, because "invariant by construction" is a claim
#: about the code and the gate reads the geometry.
ELBOW_FRACTION_TARGET = 0.55

#: c8_reach's clamp, reused. A scale outside this is a different
#: character rather than a rebalance, and needs Gary's word rather than
#: this stage's arithmetic.
MAX_SCALE = 1.35
MIN_SCALE = 0.75

TOL_MM = 0.5
TOL_FRACTION = 0.002
TOL_RIGID_MM = 0.01

SIDES = ("Left", "Right")


def main() -> None:
    job = common.job_from_argv()
    out_dir = Path(job["out_dir"])
    stem = str(job.get("out_stem") or STAGE)
    blend_out = common.guard_output(out_dir / f"{stem}.blend")
    json_out = common.guard_output(out_dir / f"{stem}.json")

    source = Path(job.get("source_blend") or DEFAULT_SOURCE)
    if not source.is_file():
        raise SystemExit(
            f"REFUSED: source {source} does not exist. This stage chains "
            f"off the Wave-1 candidate, which is gitignored under builds/ "
            f"-- run c12_arm_structure first.")
    if source.resolve() == blend_out.resolve():
        raise SystemExit(
            "REFUSED: this stage may not read its own output; that is how "
            "a correction compounds silently across runs.")

    target_s2w = float(job.get("target_shoulder_to_wrist_mm")
                       or TARGET_SHOULDER_TO_WRIST_MM)
    do_lengthen = bool(job.get("do_lengthen", True))
    keep_hand = bool(job.get("keep_hand_size", True))
    #: NET hand scale relative to the hand this stage started
    #: with. 1.0 reproduces the original behaviour exactly (the
    #: hand is scaled back by 1/scale and `hand_mm` is
    #: unchanged); `scale` means the hand grows with the arm.
    #: Anything between is a proportion decision, and it is
    #: Gary's to make from renders rather than from numbers.
    hand_scale = float(job.get("hand_scale", 1.0))

    bpy.ops.wm.open_mainfile(filepath=str(source), load_ui=False)
    armature = common.armature_of(bpy.data.objects)

    before = c12._measure(armature)
    scale = target_s2w / before["shoulder_to_wrist_mm"]

    report = {
        "stage": STAGE,
        "wave": "zyvrax-wave-2",
        "source": common.source_record(source),
        "before": before,
        "targets": {
            "shoulder_to_wrist_mm": target_s2w,
            "elbow_fraction": ELBOW_FRACTION_TARGET,
            "scale": round(scale, 6),
            "hand_scale": round(hand_scale, 6),
        },
        "provenance": {
            "extension_mm": round(target_s2w - before["shoulder_to_wrist_mm"], 3),
            "measured_by": [
                "factory.motion.reachcheck.required_extension -- analytic "
                "closed form, per direction, per profile, no search",
                "Wave-1 bisection over factory.motion.ik_matrix.build",
            ],
            "agreement": "the two methods agree to 0.009mm and share no "
                         "code path",
            "binding_constraint": "segment-sum-convention on the "
                                  "shoulder-datum directions",
        },
        "applied": {"lengthen": do_lengthen, "keep_hand_size": keep_hand},
        "deliberately_not_done": [
            "the arm silhouette is NOT resculpted: deltoid volume, forearm "
            "taper and bracer fit are a separate authoring concern, and a "
            "stage that lengthened AND resculpted would make neither "
            "result attributable",
            "the hand is NOT rebuilt: four digits stay four digits and the "
            "defective parallel thumb is untouched by this stage",
            "nothing is promoted; CURRENT-PC-MASTER.json is not written",
        ],
    }

    if not (MIN_SCALE <= scale <= MAX_SCALE):
        common.write_json(json_out, report)
        raise SystemExit(
            f"REFUSED: the measured envelope asks for an arm scale of "
            f"{scale:.5f}, outside {MIN_SCALE}-{MAX_SCALE}. That is a "
            f"different character rather than a rebalance, and it needs "
            f"Gary's word rather than this stage's arithmetic.")

    before_matrices = {b.name: b.matrix_local.copy()
                       for b in armature.data.bones}
    bpy.context.view_layer.objects.active = armature
    bpy.ops.object.mode_set(mode="EDIT")

    edit_bones = armature.data.edit_bones
    moves = {}
    for side in SIDES:
        upper = edit_bones[side + "UpperArm"]
        hand = edit_bones[side + "Hand"]
        joint = Vector(upper.head)
        wrist_before = Vector(hand.head)

        if do_lengthen:
            # UNIFORM SCALE ABOUT THE SHOULDER JOINT. Snapshot every
            # position first and then assign absolute values: Blender
            # glues a CONNECTED child's head to its parent's tail, so a
            # read-modify-write loop moves every connected bone twice.
            # c12 refused itself on exactly that, reporting a hand
            # 51.361mm too long -- one whole delta.
            chain = c12._chain_of(edit_bones, side + "UpperArm")
            placed = {}
            for bone in chain:
                placed[bone.name] = (
                    joint + (Vector(bone.head) - joint) * scale,
                    joint + (Vector(bone.tail) - joint) * scale)
            c12._apply(chain, placed)

        wrist_after = Vector(hand.head)

        if keep_hand:
            # THE HAND IS NOT GROWN. Everything from the wrist outward is
            # scaled back about the NEW wrist, so hand_mm and every digit
            # proportion survive the arm change untouched.
            digits = [hand] + list(hand.children_recursive)
            factor = hand_scale / scale
            placed = {}
            for bone in digits:
                placed[bone.name] = (
                    wrist_after + (Vector(bone.head) - wrist_after) * factor,
                    wrist_after + (Vector(bone.tail) - wrist_after) * factor)
            c12._apply(digits, placed)

        moves[side] = {
            "shoulder_joint_mm": [round(float(c) * 1000.0, 3) for c in joint],
            "wrist_from_mm": [round(float(c) * 1000.0, 3)
                              for c in wrist_before],
            "wrist_to_mm": [round(float(c) * 1000.0, 3) for c in wrist_after],
            "wrist_moved_mm": round(
                (wrist_after - wrist_before).length * 1000.0, 3),
            "scale": round(scale, 6),
        }

    bpy.ops.object.mode_set(mode="OBJECT")
    report["moves"] = moves

    skin = c12._skin_matrices(armature, before_matrices)
    deformed = {}
    for obj in bpy.data.objects:
        if obj.type != "MESH":
            continue
        if not any(m.type == "ARMATURE" and m.object is armature
                   for m in obj.modifiers):
            continue
        deformed[obj.name] = c1_tpose._deform(obj, armature, skin)
    report["deformed"] = deformed

    after = c12._measure(armature)
    report["after"] = after

    problems = []

    def _miss(name, got, want, tol, unit=""):
        if abs(got - want) > tol:
            problems.append(
                f"{name} is {got}{unit}, target {want}{unit} "
                f"(tolerance {tol}{unit})")

    if do_lengthen:
        _miss("shoulder_to_wrist_mm", after["shoulder_to_wrist_mm"],
              round(target_s2w, 3), TOL_MM, "mm")
        _miss("elbow_fraction", after["elbow_fraction"],
              ELBOW_FRACTION_TARGET, TOL_FRACTION)

    # THE THINGS WAVE 1 BOUGHT, WHICH THIS STAGE MUST NOT SPEND.
    _miss("biacromial_mm", after["biacromial_mm"],
          before["biacromial_mm"], TOL_MM, "mm")
    _miss("clavicle_mm", after["clavicle_mm"],
          before["clavicle_mm"], TOL_MM, "mm")
    _miss("clavicle_span_fraction", after["clavicle_span_fraction"],
          before["clavicle_span_fraction"], TOL_FRACTION)
    _miss("wrist_rest_deviation_deg", after["wrist_rest_deviation_deg"],
          before["wrist_rest_deviation_deg"], 0.5, "deg")
    # THE FLOOR-PLACEMENT WIN. A moved eye invalidates the viewpoint, the
    # placement evidence and every reach ratio at once.
    _miss("eye_height_mm", after["eye_height_mm"],
          before["eye_height_mm"], TOL_RIGID_MM, "mm")
    if keep_hand:
        # THE HAND LANDS WHERE IT WAS AIMED. The invariant is not "the
        # hand never changes" -- it is "the hand changed by exactly the
        # factor that was asked for". hand_scale 1.0 is the original
        # assertion unchanged; any other value must hit its own target
        # to the same rigid tolerance, so a proportion experiment is
        # still verified rather than merely permitted.
        _miss("hand_mm", after["hand_mm"],
              round(before["hand_mm"] * hand_scale, 3),
              TOL_RIGID_MM, "mm")
    if after["mirror_worst_mm"] > TOL_RIGID_MM:
        problems.append(
            f"the two sides disagree by {after['mirror_worst_mm']}mm; both "
            f"sides are driven from one plan, so any disagreement is a "
            f"defect rather than a rounding error")

    report["problems"] = problems
    report["gate_expectations"] = {
        "elbow_fraction": {"band": [0.50, 0.60],
                           "measured": after["elbow_fraction"]},
        "min_reach": {"limit": 0.15,
                      "measured": after["segment_difference_fraction"]},
        "clavicle_span": {"limit": 0.75,
                          "measured": after["clavicle_span_fraction"]},
        "wrist_rest_alignment": {"limit": 10.0,
                                 "measured": after["wrist_rest_deviation_deg"]},
        "arm_symmetry": {"limit": 0.01,
                         "measured": after["mirror_worst_mm"]},
    }

    common.write_json(json_out, report)
    if problems:
        raise SystemExit("REFUSED: " + "; ".join(problems))

    bpy.ops.wm.save_as_mainfile(filepath=str(blend_out))
    report["output"] = common.source_record(blend_out)
    common.write_json(json_out, report)
    common.announce({
        "stage": STAGE,
        "ok": True,
        "out": str(blend_out),
        "scale": round(scale, 6),
        "before": {k: before[k] for k in
                   ("shoulder_to_wrist_mm", "upper_arm_mm", "lower_arm_mm",
                    "elbow_fraction", "segment_difference_fraction",
                    "hand_mm", "biacromial_mm", "eye_height_mm")},
        "after": {k: after[k] for k in
                  ("shoulder_to_wrist_mm", "upper_arm_mm", "lower_arm_mm",
                   "elbow_fraction", "segment_difference_fraction",
                   "hand_mm", "biacromial_mm", "eye_height_mm")},
    })


if __name__ == "__main__":
    main()
