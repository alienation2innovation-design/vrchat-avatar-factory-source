"""Measure the thumb-pinch geometry, so a pure solver never has to.

WHY THIS EXISTS. ``factory.motion.thumbsolve`` answers "can this thumb
reach a finger, and if not what is stopping it" with no Blender at all.
It can only do that because this script ran ONCE and froze the answer:
the rest bone chains of all four digits in palm coordinates, the curl
axes, and the posed tip positions Blender itself produced at the
``pinch`` probe. Those numbers live in
``tests/fixtures/motion/zyvrax-thumb-pinch-geometry.json``, and the
solver's whole claim to describe the real rig rests on them.

So this is the provenance half of a two-part instrument. Re-run it when
the rig changes; the fixture is not allowed to drift on its own.

READ-ONLY. It opens a .blend, poses bones in memory, and writes one JSON
file. It never saves, and it never touches ``builds/``.

USAGE (needs the pinned Blender, and the Blender lease):

    blender --background --factory-startup --python \
        blender_scripts/qa/thumb_pinch_geometry_probe.py -- \
        --blend <path.blend> --avatar lord-zyvrax --out <out.json>

WHAT IT DELIBERATELY DOES NOT DO. It does not score anything and it
does not compare against a limit. Producing the fact and judging the
fact are separate jobs here, because a probe that also judges is a
probe that can be tuned until it agrees.

DRIVING A HINGE NOBODY MEASURED, ON PURPOSE
-------------------------------------------
``docs/r14/ZYVRAX-AXIS-OBJECTIVE.md`` pre-registered a refutable
prediction: pointing the thumb driver at ``(0.619696, -0.043028,
-0.783661)`` in the palm frame should make ``thumb_pinch_gap_mm`` read
46.13 +/- 0.2 mm. That is the lane's central quantity and it is an
extrapolation -- the model is validated on the declared axis and on the
brute cardinal, and the pinch-optimal axis is outside that pair.

It could not be run. The driver asks the anatomy contract, and the
contract declares a DERIVATION and no components, on purpose. So this
probe grew ONE way in, on the probe path and NOT on the contract:

    --hinge-override Left:Thumb=0.619696,-0.043028,-0.783661
    --hinge-override-source "z17-axis-objective pinch-optimal, Left"

Both flags are required together, the components are palm-frame (F, S,
N) on the SAME side, and the resulting run is SELF-IDENTIFYING:
``measurement_class`` reads ``OVERRIDDEN-NOT-A-CONTRACT-MEASUREMENT``
at the top of the file and beside every affected bend record, and the
probe REFUSES to write such a run anywhere under ``tests/fixtures/``.
An overridden measurement can never quietly become the frozen answer a
pure solver rests on. See ``factory/motion/hingeoverride.py``.

A ROTATION AXIS IS A PSEUDO-VECTOR. Give each side its own vector;
there is no flag that mirrors one hand onto the other, because
``reflect_S(axis_Right) == -axis_Left`` and this campaign has already
shipped a componentwise mirror once. When both sides are supplied the
report says how far they are from each other's pseudo-mirror and
changes nothing.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

REPO_ROOT = Path(__file__).resolve().parents[2]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

from blender_scripts.authoring.lb_correct import c15_hand_opposition as c15  # noqa: E402
from blender_scripts.authoring.motion import common as motion  # noqa: E402
from blender_scripts.authoring.motion import hand_sweep as hs  # noqa: E402
from factory.motion import hand as hand_mod  # noqa: E402
from factory.motion import hingeoverride  # noqa: E402
from factory.motion import pinchboards  # noqa: E402


def _refuse_fixture_write(out: Path, overrides) -> None:
    """An overridden run may not be written where a fixture lives.

    The frozen fixture is what ``thumbsolve`` rests its whole claim on.
    A file produced by driving a typed-in hinge must never be able to
    land there, and a stamp inside the JSON is not enough on its own --
    somebody has to read it. This refusal does not depend on anybody
    reading anything.
    """
    if not overrides:
        return
    parts = [p.lower() for p in out.resolve().parts]
    if "fixtures" in parts:
        raise SystemExit(
            "REFUSED: this run drives a SUPPLIED hinge and is not a "
            f"contract measurement, so it may not be written to {out} -- "
            "anything under a fixtures directory is what a pure solver "
            "treats as the frozen truth about this rig. Write it beside "
            "the lane evidence instead.")


def main():
    argv = sys.argv[sys.argv.index("--") + 1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--blend", required=True)
    ap.add_argument("--avatar", default="lord-zyvrax")
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--hinge-override", action="append", default=[],
        metavar="Side:Digit=F,S,N",
        help="Drive this digit about an EXPLICIT palm-frame axis instead "
             "of the one the anatomy contract derives. Repeatable, one "
             "spec per side per digit, components in the palm frame "
             "(F,S,N) of factory.motion.hand.palm_frame ON THAT SIDE. "
             "Requires --hinge-override-source. NOT a contract "
             "measurement; see factory/motion/hingeoverride.py.")
    ap.add_argument(
        "--hinge-override-source", default=None, metavar="TEXT",
        help="Where the overridden axis came from. Required whenever "
             "--hinge-override is given: an override with no provenance "
             "is a number somebody typed.")
    args = ap.parse_args(argv)

    # THE OVERRIDE IS PARSED BEFORE BLENDER OPENS ANYTHING, so a
    # malformed axis costs nothing and fails where it can be read.
    if args.hinge_override and not args.hinge_override_source:
        raise SystemExit(
            "REFUSED: --hinge-override requires --hinge-override-source. "
            "An axis the contract does not derive has to say where it "
            "came from, or the run cannot be told from a measurement.")
    if args.hinge_override_source and not args.hinge_override:
        raise SystemExit(
            "REFUSED: --hinge-override-source was given with no "
            "--hinge-override. Nothing would be overridden and the "
            "report would name a provenance for an axis it did not use.")
    try:
        overrides = hingeoverride.parse_all(args.hinge_override,
                                            args.hinge_override_source or "")
    except hingeoverride.HingeOverrideError as exc:
        raise SystemExit(f"REFUSED: {exc}")

    out = Path(args.out)
    _refuse_fixture_write(out, overrides)

    if overrides:
        print("=" * 72)
        print("HINGE OVERRIDE ACTIVE - THIS RUN IS NOT A CONTRACT "
              "MEASUREMENT")
        for override in sorted(overrides.values(),
                               key=lambda o: (o.side, o.digit)):
            print("  " + override.label())
        print("=" * 72)

    bpy.ops.wm.open_mainfile(filepath=args.blend, load_ui=False)
    anatomy = motion.Anatomy.load(args.avatar, REPO_ROOT)
    armature = hs._find_armature(None)

    report = {"blend": args.blend, "sides": {}}
    report.update(hingeoverride.summarise(overrides))

    # THE SIDES THIS SCRIPT ACTUALLY MEASURES. Named once and checked
    # against, rather than written twice: an override naming a side the
    # contract knows about but the loop below does not visit would pass
    # validation and then be silently ignored, and a silently ignored
    # override produces a report indistinguishable from an unoverridden
    # one. Which is the whole failure this check exists to prevent.
    sides = ("Left", "Right")

    for side, digit in sorted(overrides):
        if side not in sides or side not in anatomy.sides:
            raise SystemExit(
                f"REFUSED: --hinge-override names side {side!r}; this probe "
                f"measures {list(sides)} and the rig carries "
                f"{sorted(anatomy.sides)}")
        if digit not in anatomy.digits_on(side):
            raise SystemExit(
                f"REFUSED: --hinge-override names {side}{digit}, and the "
                f"contract declares {sorted(anatomy.digits_on(side))} on "
                f"that side")

    for side in sides:
        bones = c15.extract_side_bones(armature, side)
        frame = hand_mod.palm_frame(bones)
        opp = hand_mod.measure_opposition(bones)
        F = Vector(frame["F"]).normalized()
        S = Vector(frame["S"]).normalized()
        N = Vector(frame["N"]).normalized()
        origin = Vector(frame["knuckle_centroid"])

        def pc(p):
            d = Vector(p) - origin
            return {"F": round(d.dot(F) * 1000, 3),
                    "S": round(d.dot(S) * 1000, 3),
                    "N": round(d.dot(N) * 1000, 3)}

        digits = anatomy.digits_on(side)
        fingers = [d for d in digits if d != "Thumb"]

        def override_bend(digit):
            """The supplied bend for this digit, or None.

            Built from the palm frame THIS SIDE just measured, never
            from the other side's and never from a stored one.
            """
            override = overrides.get((side, digit))
            if override is None:
                return None
            chain = hs._digit_rest(anatomy, armature, side, digit)
            if chain is None:
                raise SystemExit(
                    f"REFUSED: --hinge-override names {side}{digit} but the "
                    "rig has no complete rest chain for it")
            return hingeoverride.bend_record(override, frame, chain)

        # rest bone table
        rest = {}
        for digit in digits:
            joints = anatomy.joints(digit)
            chain = []
            for j in joints:
                name = anatomy.bone(side, digit, j)
                b = armature.data.bones.get(name)
                if b is None:
                    continue
                chain.append({
                    "bone": name,
                    "head_palm": pc(armature.matrix_world @ b.head_local),
                    "tail_palm": pc(armature.matrix_world @ b.tail_local),
                    "length_mm": round(b.length * 1000, 3),
                })
            rest[digit] = chain

        # measured bend axes, both objectives, for the thumb
        hs._clear(armature)
        bends = {}
        for digit in fingers:
            hs._clear(armature)
            supplied = override_bend(digit)
            bends[digit] = (supplied if supplied is not None
                            else hs.measure_bend(anatomy, armature, side,
                                                 digit))
        hs._clear(armature)
        # THE PALM-OBJECTIVE CONTROL IS NEVER OVERRIDDEN. It exists to
        # show what scoring the thumb against the palm elects, and an
        # override there would delete the comparison the field is for.
        thumb_bend_palm = hs.measure_bend(anatomy, armature, side, "Thumb")
        hs._clear(armature)
        thumb_bend_toward = hs.measure_bend_toward(
            anatomy, armature, side, "Thumb",
            hs._tip_bone(anatomy, side, "Index"),
            hinge_override=override_bend("Thumb"))
        hs._clear(armature)
        bpy.context.view_layer.update()

        # drive the pinch pose exactly as the sweep does, and decompose
        spec = pinchboards.resolve_probe("pinch")
        bends["Thumb"] = thumb_bend_toward
        closed = [d for d in spec["closed_fingers"] if d in fingers]
        hs._clear(armature)
        hs._pose_digit_table(anatomy, armature, side, "Thumb",
                             spec["curl"]["thumb"], bends["Thumb"])
        for d in closed:
            hs._pose_digit_table(anatomy, armature, side, d,
                                 spec["curl"]["finger"], bends[d])
        bpy.context.view_layer.update()

        tt = hs._tip_world(armature, hs._tip_bone(anatomy, side, "Thumb"))
        posed = {}
        for d in digits:
            tip = hs._tip_world(armature, hs._tip_bone(anatomy, side, d))
            posed[d] = pc(tip) if tip is not None else None
        miss = {}
        for d in closed:
            tip = hs._tip_world(armature, hs._tip_bone(anatomy, side, d))
            v = tt - tip
            miss[d] = {"F": round(v.dot(F) * 1000, 3),
                       "S": round(v.dot(S) * 1000, 3),
                       "N": round(v.dot(N) * 1000, 3),
                       "mm": round(v.length * 1000, 4)}
        hs._clear(armature)
        bpy.context.view_layer.update()

        # O5 UNDER ITS OWN NAME. `hand_sweep.run_opposition` computes
        # `thumb_pinch_gap_mm` as the thumb-tip-to-first-closed-finger
        # distance at the `pinch` probe, and this probe already has
        # exactly that number in `miss` -- but only under a different
        # key, so a reader comparing this run against the pre-registered
        # prediction had to know they were the same quantity. Same
        # definition, same rounding, written out loud.
        gap = miss[closed[0]]["mm"] if closed and closed[0] in miss else None
        if gap is None and miss:
            gap = min(v["mm"] for v in miss.values())

        overridden_here = sorted(d for (s, d) in overrides if s == side)
        report["sides"][side] = {
            "palm_length_mm": frame["palm_length_mm"],
            "opposition": opp,
            "rest_chain_palm_mm": rest,
            "bend_axes": {k: v for k, v in bends.items()},
            "thumb_bend_toward_palm_objective": thumb_bend_palm,
            "pinch_tip_palm_mm": posed,
            "pinch_miss_palm_mm": miss,
            "thumb_pinch_gap_mm": gap,
            "thumb_pinch_gap_mm_definition": (
                "distance from the thumb tip to the "
                + (closed[0] if closed else "closest closed finger")
                + " tip with the pinch curl table driven, in mm; the same "
                "quantity hand_sweep.run_opposition names "
                "thumb_pinch_gap_mm"),
            "measurement_class": (
                hingeoverride.OVERRIDDEN_MEASUREMENT if overridden_here
                else hingeoverride.CONTRACT_MEASUREMENT),
            "overridden_digits": overridden_here,
        }

    # BOTH SIDES SUPPLIED: report the disagreement, apply nothing. A
    # rotation axis is a pseudo-vector, so the partner of a Left axis is
    # `mirror_pseudo`, not a sign flip -- and an asymmetric rig is a real
    # thing that this number must be able to show rather than hide.
    for digit in sorted({d for (_s, d) in overrides}):
        left = overrides.get(("Left", digit))
        right = overrides.get(("Right", digit))
        if left is None or right is None:
            continue
        report.setdefault("hinge_override_mirror_residual_deg", {})[digit] = (
            round(hingeoverride.mirror_residual_deg(left.components,
                                                    right.components), 9))

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("WROTE", out)
    print("measurement_class:", report["measurement_class"])
    for side in report["sides"]:
        print(f"  {side} thumb_pinch_gap_mm:",
              report["sides"][side]["thumb_pinch_gap_mm"])


if __name__ == "__main__":
    main()
