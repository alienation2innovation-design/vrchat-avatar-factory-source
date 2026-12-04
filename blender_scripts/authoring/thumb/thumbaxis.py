"""STEP 2 of ruling 5: make this rig express its own opposition axis.

    blender --background --factory-startup --python thumbaxis.py -- \
        --blend <in.blend> --out <out.blend> --record <rec.json> \
        --candidate t1-axis

WHAT THIS CHANGES, AND IT IS ONE NUMBER PER BONE: the ROLL of the three
thumb bones. No head moves, no tail moves, no vertex moves, no shape
key block is added or removed. The output's rest mesh is bit-identical
to the input's, and `--record` reports that as a measurement rather
than as a promise.

WHY A ROLL IS THE WHOLE EDIT.

`contracts/anatomy/lord-zyvrax.json` declares the opposition axis as a
TARGET plus a DERIVATION -- aim at `{side}IndexDistal.tail` -- and
`digit_axis.elect_closing_axis` builds a FREE armature-space vector
from it. Two drivers then have to agree with that vector and only one
of them can:

  * `factory.motion.poseexec` applies an OPPOSE axis as an arbitrary
    armature-space axis-angle rotation. It can drive any direction.
  * `hand_sweep._pose_digit_table` -- the driver behind the pinch
    sweep, the opposition boards and every number in the register --
    writes ONE local Euler component per bone. It can only ever drive
    one of six LOCAL CARDINAL axes.

Measured on `8.2.0-pc-palm-shell/p1-minimum.blend`, the declared axis
lies **11.263948 degrees** off the nearest local cardinal of every
thumb bone. So the sweep has been driving a hinge eleven degrees away
from the one the contract declares, on every build in this lineage, and
`thumbsolve` reports the consequence exactly: with the elected cardinal
the pinch target lies **43.9038 mm** off the plane the curl can never
leave, and `curl_only` and `elect_axis` both floor out at 15.4472 mm
against a 5.0 mm limit. With the declared axis the same chain reaches
**0.0000 mm**. That is `curl_and_axis`, the regime
`docs/r14/ZYVRAX-THUMB-PREP.md` names `smallest_sufficient_regime`, and
this module is what reaches it.

THE FLOOR IS MEASURED BEFORE THE EDIT, NOT AFTER. A roll turns a bone's
local X and Z about its own length and leaves the local Y component of
any armature-space direction ALONE. So the best cardinal error any roll
can reach is `asin(|l_y|)`, the declared axis's component along the
bone. On this subject that floor is **3.4e-05 degrees**, which is why a
roll is sufficient here; on the superseded `0.9.0` rig the same
derivation sits 34.150324 degrees off cardinal with the same tiny
floor. A lane that rolled first and measured after would have reported
whatever it achieved and never known whether it was the best available.

NOTHING IS STORED. The roll delta is DERIVED per side at author time
from the declared target, never transcribed. `reflect_X(axis_Right) ==
-axis_Left`, so a literal vector typed once and mirrored drives one
thumb across the palm and the other away from it -- the eyelid failure
this repository has already shipped. The two sides' deltas come out
equal and opposite, and that is CHECKED here rather than assumed,
because a roll is a signed angle about the bone and mirrors with a sign
flip while a displacement does not.

WHAT THIS DOES NOT DO, AND IT IS THE LANE'S HEADLINE. It does not put
skin on the thumb, because a roll cannot and because there is none to
carry: `thumbflesh.py` measures ZERO mesh vertices within 40 mm of the
thumb's own axis past 61.6 mm of a 112.0 mm chain, and ZERO vertices at
all on `{side}ThumbDistal` above the pad's 0.5 weight floor, on every
build in the lineage INCLUDING the 49.34 mm one. See
`docs/r14/ZYVRAX-THUMB-SOLVER.md`. This module makes the hinge correct.
It does not make the thumb visible, and it must not be read as though
it did.

BLENDER EXITS 0 ON AN UNCAUGHT EXCEPTION, measured on this pin. This
module exits through `os._exit` and its caller passes `--expect-output`.
"""
from __future__ import annotations

import argparse
import json
import math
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

from blender_scripts.authoring import stage_report            # noqa: E402
from blender_scripts.authoring.thumb import thumbprobe as tp  # noqa: E402
from factory.motion import digit_axis as da                   # noqa: E402

SIDES = ("Left", "Right")
JOINTS = ("Proximal", "Intermediate", "Distal")

#: A roll delta this small is not worth writing: it would change the
#: file without changing the hinge. Quoted as an angle rather than as a
#: float epsilon so the record can say what it means.
MIN_ROLL_DELTA_DEG = 1.0e-6


def plan_for_side(bones, side):                   # pragma: no cover
    """The three roll deltas this side needs, derived not transcribed."""
    thumb, target, elected = tp.declared_axis(bones, side)
    rows = [tp.roll_analysis(b, elected.axis) for b in thumb.bones]
    return {
        "side": side,
        "target_bone": f"{side}IndexDistal.tail",
        "target": [round(c, 9) for c in target],
        "axis": [round(c, 9) for c in elected.axis],
        "basis": elected.basis,
        "angle_deg": round(elected.angle_deg, 6),
        "bones": rows,
    }


def apply_rolls(armature, plans):                 # pragma: no cover
    """Write the deltas in EDIT mode, which is the only place roll lives.

    Returns the before/after roll of every bone touched, read back out
    of the armature after leaving edit mode rather than echoed from the
    plan -- a value written and a value stored are different claims.
    """
    written = {}
    bpy.context.view_layer.objects.active = armature
    bpy.ops.object.mode_set(mode="EDIT")
    try:
        for plan in plans:
            for row in plan["bones"]:
                delta = row["roll_delta_deg"]
                if delta is None or abs(delta) < MIN_ROLL_DELTA_DEG:
                    continue
                eb = armature.data.edit_bones[row["bone"]]
                before = eb.roll
                eb.roll = before + math.radians(delta)
                written[row["bone"]] = {
                    "roll_before_deg": round(math.degrees(before), 9),
                    "roll_delta_deg": delta,
                    "roll_written_deg": round(math.degrees(eb.roll), 9),
                }
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")

    # Read the roll back out of the OBJECT-mode bone, whose frame is
    # what every downstream elector actually sees. Echoing the value
    # just written would prove only that the assignment ran.
    for name, row in written.items():
        row["roll_readback_deg"] = round(
            math.degrees(_roll_of(armature.data.bones[name])), 9)
    return written


def _roll_of(bone):                               # pragma: no cover
    m = bone.matrix_local
    frame = tuple(tuple(m[r][c] for r in range(3)) for c in range(3))
    return da.roll_of(frame)


def mirror_check(plans):
    """The two sides' deltas must be equal and opposite. MEASURED.

    A roll is a SIGNED ANGLE ABOUT THE BONE, so it is the pseudo-vector
    kind of quantity and its mirror carries a sign flip. A displacement
    is the other kind and does not. This repository has already paid
    once for applying one rule to the other quantity, and the two kinds
    are named here rather than left to a reader.
    """
    left = {r["bone"].replace("Left", ""): r["roll_delta_deg"]
            for r in plans[0]["bones"]}
    right = {r["bone"].replace("Right", ""): r["roll_delta_deg"]
             for r in plans[1]["bones"]}
    rows = {}
    worst = 0.0
    for joint in sorted(set(left) & set(right)):
        lv, rv = left[joint], right[joint]
        if lv is None or rv is None:
            rows[joint] = {"left": lv, "right": rv, "sum_deg": None}
            continue
        rows[joint] = {"left": round(lv, 9), "right": round(rv, 9),
                       "sum_deg": round(lv + rv, 9)}
        worst = max(worst, abs(lv + rv))
    return {
        "per_joint": rows,
        "worst_abs_sum_deg": round(worst, 9),
        "expected": "left + right == 0",
        "quantity_kind": ("a roll is a SIGNED ANGLE ABOUT THE BONE -- "
                          "the PSEUDO-vector kind -- so its mirror "
                          "carries a sign flip. A displacement is a "
                          "TRUE vector and its mirror does not. The "
                          "kind is named because confusing the two is "
                          "how one eyelid opened while the other "
                          "closed."),
    }


def main(argv=None):                              # pragma: no cover
    ap = argparse.ArgumentParser()
    ap.add_argument("--blend", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--record", required=True)
    ap.add_argument("--candidate", required=True)
    rest = argv
    if rest is None:
        rest = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    args = ap.parse_args(rest)

    bpy.ops.wm.open_mainfile(filepath=args.blend, load_ui=False)
    mesh = tp.resolve("MESH")
    arm = tp.resolve("ARMATURE")

    co_before = [tuple(v.co) for v in mesh.data.vertices]
    keys = mesh.data.shape_keys
    blocks_before = list(keys.key_blocks.keys()) if keys else []
    basis_before = ([tuple(c.co) for c in keys.key_blocks[0].data]
                    if keys else [])
    heads_before = {b.name: tuple(b.head_local) for b in arm.data.bones}
    tails_before = {b.name: tuple(b.tail_local) for b in arm.data.bones}

    plans = [plan_for_side(arm.data.bones, side) for side in SIDES]
    mirror = mirror_check(plans)
    written = apply_rolls(arm, plans)

    # Re-derive the axis AFTER the edit and re-measure the cardinal
    # error. This is the acceptance: the number the driver can express
    # against the number the contract declares.
    after = {}
    for side in SIDES:
        thumb, target, elected = tp.declared_axis(arm.data.bones, side)
        after[side] = {
            "axis": [round(c, 9) for c in elected.axis],
            "basis": elected.basis,
            "bones": [tp.roll_analysis(b, elected.axis) for b in thumb.bones],
        }

    co_after = [tuple(v.co) for v in mesh.data.vertices]
    moved = [i for i in range(len(co_after))
             if da.length(da.sub(co_before[i], co_after[i])) * 1000.0 > 0.0]
    worst = max((da.length(da.sub(co_before[i], co_after[i])) * 1000.0
                 for i in moved), default=0.0)
    keys_after = mesh.data.shape_keys
    basis_after = ([tuple(c.co) for c in keys_after.key_blocks[0].data]
                   if keys_after else [])
    basis_worst = max(
        (da.length(da.sub(a, b)) * 1000.0
         for a, b in zip(basis_before, basis_after)), default=0.0)
    base_vs_basis = max(
        (da.length(da.sub(co_after[i], basis_after[i])) * 1000.0
         for i in range(min(len(co_after), len(basis_after)))), default=0.0)

    bone_moved = {}
    for b in arm.data.bones:
        dh = da.length(da.sub(heads_before[b.name],
                              tuple(b.head_local))) * 1000.0
        dt = da.length(da.sub(tails_before[b.name],
                              tuple(b.tail_local))) * 1000.0
        if max(dh, dt) > 0.0:
            bone_moved[b.name] = {"head_mm": round(dh, 9),
                                  "tail_mm": round(dt, 9)}

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out))

    rec = {
        "schema": "af-thumb-axis/1",
        "candidate": args.candidate,
        "subject": args.blend,
        # `"output": str(out)` does not satisfy the export path and does
        # not produce its authored refusal either -- `.get` on a str
        # raises AttributeError. See palm/palmshell.py, same defect.
        "output": stage_report.output_record(out),
        "stage_report": str(stage_report.write_stage_report(
            out, stage="thumb/thumbaxis",
            extra={"schema": "af-thumb-axis/1",
                   "candidate": args.candidate,
                   "subject": args.blend})),
        "what_changed": "the roll of six bones; nothing else",
        "plans": plans,
        "rolls_written": written,
        "mirror": mirror,
        "after": after,
        "acceptance": {
            "cardinal_error_deg_before": {
                p["side"]: [r["cardinal_error_deg"] for r in p["bones"]]
                for p in plans},
            "cardinal_error_deg_after": {
                s: [r["cardinal_error_deg"] for r in v["bones"]]
                for s, v in after.items()},
            "best_reachable_cardinal_error_deg": {
                p["side"]: [r["best_reachable_cardinal_error_deg"]
                            for r in p["bones"]]
                for p in plans},
            "why_a_floor_is_quoted": (
                "a roll leaves the declared axis's component ALONG the "
                "bone alone, so asin(|l_y|) is a hard floor on what any "
                "roll can achieve. Reporting the achieved error without "
                "it would be reporting a number with no scale."),
        },
        "freeze": {
            "vertices_before": len(co_before),
            "vertices_after": len(co_after),
            "moved_vertices": len(moved),
            "worst_move_mm": round(worst, 9),
            "shape_key_blocks_before": len(blocks_before),
            "shape_key_blocks_after": (len(keys_after.key_blocks)
                                       if keys_after else 0),
            "shape_key_block_names_identical": (
                blocks_before == (list(keys_after.key_blocks.keys())
                                  if keys_after else [])),
            "basis_worst_move_mm": round(basis_worst, 9),
            "base_mesh_vs_basis_worst_mm": round(base_vs_basis, 9),
            "bones_whose_head_or_tail_moved": bone_moved,
            "why_this_is_expected_to_be_zero": (
                "roll is a property of a bone's rest FRAME, not of its "
                "head or tail, and at the rest pose the armature "
                "modifier's transform is the identity whatever the "
                "frame is. So a roll-only edit cannot move a rest "
                "vertex. It is measured anyway, because 'cannot' is an "
                "argument and this file is evidence."),
        },
    }
    Path(args.record).parent.mkdir(parents=True, exist_ok=True)
    with open(args.record, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    print("THUMB_AXIS_OK", args.candidate, len(moved),
          rec["acceptance"]["cardinal_error_deg_after"])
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
