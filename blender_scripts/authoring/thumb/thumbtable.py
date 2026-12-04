"""STEP 5: solve the thumb's curl table, IN BLENDER, on the real rig.

    blender --background --factory-startup --python thumbtable.py -- \
        --blend <in.blend> --out <table.json>

READ-ONLY. Poses in memory, measures, restores. Never saves.

WHY IN BLENDER AND NOT IN `thumbsolve`. `factory.motion.thumbsolve` is
a closed-form planar chain and it is the right tool for "is 5 mm even
reachable" -- it answers in milliseconds without a lease and its
regime table is what proved step 5 cannot repair step 2. But it carries
about +/- 1.5 mm of model error by its own docstring, because it drives
ONE axis in the palm frame while the rig drives one LOCAL axis per
bone, and on a chain with real splay that error is not bounded by the
figure measured on a straight one. A curl table is a thing that will be
written into a probe and rendered, so it is solved against the thing
that will execute it.

WHAT IS FREE AND WHAT IS NOT.

  FREE     the three per-joint magnitudes, inside
           `thumbsolve.DEFAULT_THUMB_LIMITS` -- CMC (0, 60), MCP
           (0, 60), IP (0, 80).
  NOT FREE the 5.0 mm limit, the hinge (declared by the contract as a
           target plus a derivation), the Index's side of the pose, and
           the joint bands themselves.

WIDENING A BAND TO MAKE A PLACEMENT FIT IS TUNING THE INSTRUMENT, and
`docs/r14/ZYVRAX-THUMB-PREP.md` step 4 names it as a refusal. The bands
are human-typical and are NOT measured on this rig -- the rig carries
no rotation limits, so there is nothing there to measure -- and that
cuts one way only: widening them can only IMPROVE a reported gap, so
every residual here is an UPPER BOUND on what a real thumb could do and
never a flattering one. The search therefore also reports the
unconstrained optimum beside the constrained one, so a reader can see
what the bands cost.

WHAT THIS SOLVES AND WHAT IT CANNOT. It minimises the BONE-TAIL gap,
because on this subject that is the only pinch quantity that exists:
`{side}ThumbDistal` carries ZERO vertices at the 0.5 pad weight floor,
so the pad-surface gap Gary's ruling is actually about is
UNMEASURABLE. A table solved here brings two bone tails together. It
does not bring two pads together, it is NOT a pass, and generation
`9fae9b36c7b0` is the standing proof of the difference: 1.2773 mm on
the tail number, rolled back 62 minutes later with the digits inside
one another.

THIS LANE DOES NOT WRITE THE TABLE ANYWHERE. `THUMB_PINCH_CURL` lives
in `factory/motion/pinchboards.py`, which this lane does not own.
Step 5's output is a solved table plus its measured gap, reported for
the Lead. Editing the shipped probe from here would also change the
pose every historical board was rendered at, which would silently
invalidate every comparison already taken across it.

BLENDER EXITS 0 ON AN UNCAUGHT EXCEPTION, measured on this pin. This
module exits through `os._exit` and its caller passes `--expect-output`.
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
from blender_scripts.authoring.motion import common as motion_common  # noqa: E402,E501
from factory.motion import digit_axis as da                   # noqa: E402
from factory.motion import pinchboards                        # noqa: E402
from factory.motion import thumbsolve as ts                   # noqa: E402

SIDES = ("Left", "Right")
JOINTS = ("Proximal", "Intermediate", "Distal")


def band_grid(bands, steps):
    """A regular grid inside each joint's band, endpoints included."""
    out = []
    for lo, hi in bands:
        if steps <= 1 or hi <= lo:
            out.append([lo])
        else:
            step = (hi - lo) / (steps - 1)
            out.append([lo + step * i for i in range(steps)])
    return out


def solve_side(armature, side, anatomy, bands, steps,
               refine=3):                         # pragma: no cover
    """Coarse grid then local refinement, on the real driver.

    A grid rather than a gradient method on purpose: the objective is
    evaluated through Blender's depsgraph and is not differentiable in
    any form this code can see, and a deterministic grid is
    reproducible where a seeded random search is only nearly so.
    """
    from blender_scripts.authoring.motion import hand_sweep as hs

    spec = pinchboards.resolve_probe("pinch")
    hs._clear(armature)
    index_bend = hs.measure_bend(anatomy, armature, side, "Index")
    hs._clear(armature)
    thumb_bend = hs.measure_bend_toward(
        anatomy, armature, side, "Thumb",
        hs._tip_bone(anatomy, side, "Index"))
    hs._clear(armature)
    hs._pose_digit_table(anatomy, armature, side, "Index",
                         spec["curl"]["finger"], index_bend)
    bpy.context.view_layer.update()

    thumb_tail = armature.pose.bones[f"{side}ThumbDistal"]
    index_tail = armature.pose.bones[f"{side}IndexDistal"]

    def gap(angles):
        table = dict(zip(JOINTS, angles))
        hs._pose_digit_table(anatomy, armature, side, "Thumb", table,
                             thumb_bend)
        bpy.context.view_layer.update()
        return ((armature.matrix_world @ thumb_tail.tail)
                - (armature.matrix_world @ index_tail.tail)).length * 1000.0

    grid = band_grid(bands, steps)
    best, best_gap, evaluations = None, None, 0
    for a in grid[0]:
        for b in grid[1]:
            for c in grid[2]:
                g = gap((a, b, c))
                evaluations += 1
                if best_gap is None or g < best_gap:
                    best, best_gap = (a, b, c), g

    span = [(hi - lo) / max(steps - 1, 1) for lo, hi in bands]
    for _ in range(refine):
        local = []
        for value, width, (lo, hi) in zip(best, span, bands):
            local.append([min(hi, max(lo, value + width * k / 2.0))
                          for k in (-2, -1, 0, 1, 2)])
        for a in local[0]:
            for b in local[1]:
                for c in local[2]:
                    g = gap((a, b, c))
                    evaluations += 1
                    if g < best_gap:
                        best, best_gap = (a, b, c), g
        span = [w / 2.0 for w in span]

    hs._clear(armature)
    bpy.context.view_layer.update()
    shipped = tuple(spec["curl"]["thumb"][j] for j in JOINTS)
    hs._pose_digit_table(anatomy, armature, side, "Index",
                         spec["curl"]["finger"], index_bend)
    bpy.context.view_layer.update()
    shipped_gap = gap(shipped)
    # THE BINDING CONSTRAINT, in armature space, with no palm-frame
    # round trip. A single-axis curl of a chain rooted at R keeps every
    # posed point in the plane through R with that normal, so the
    # distance from the pinch target to that plane is a LOWER BOUND on
    # the gap that no curl table can argue with.
    #
    # It is measured here rather than converted, because the two hands'
    # palm frames are NOT simple reflections of one another -- `N` is
    # `F x S`, a pseudo-vector, and `palm_frame` then flips it per side
    # until it points volar -- so a bound computed in palm millimetres
    # came out 42.0371 on the left and 11.0815 on the right for a pair
    # of mirrored points. Armature space has no such seam.
    _, thumb_rows = None, None
    thumb_rest = tp.digit_rest(armature.data.bones, side, "Thumb")
    target_rest = tuple(
        armature.data.bones[f"{side}IndexDistal"].tail_local)
    elected = da.elect_closing_axis(thumb_rest, target_rest, normal=None)
    root = thumb_rest.bones[0].head
    hs._pose_digit_table(anatomy, armature, side, "Index",
                         spec["curl"]["finger"], index_bend)
    bpy.context.view_layer.update()
    posed_index = tuple(index_tail.tail)
    plane_bound = abs(da.dot(da.sub(posed_index, root),
                             da.unit(elected.axis))) * 1000.0
    rest_bound = abs(da.dot(da.sub(target_rest, root),
                            da.unit(elected.axis))) * 1000.0
    hs._clear(armature)
    bpy.context.view_layer.update()

    return {
        "side": side,
        "curl_plane": {
            "aim_angle_at_rest_deg": round(elected.angle_deg, 6),
            "rest_target_to_plane_mm": round(rest_bound, 6),
            "posed_pinch_target_to_plane_mm": round(plane_bound, 6),
            "what_this_says": (
                "the contract reads the opposition target in the REST "
                "pose, so the elected hinge carries the thumb exactly "
                "at the Index's REST tail -- that distance is 0. But "
                "O5 is a POSED fact: the pinch drives the Index "
                "35/45/30, which lifts its tip out of the plane the "
                "thumb's curl can never leave. No curl table can cross "
                "a plane, so this is a floor under every table in the "
                "search above."),
        },
        "bands_deg": [list(b) for b in bands],
        "bands_source": ("thumbsolve.DEFAULT_THUMB_LIMITS. Human-typical "
                         "and NOT measured on this rig, which carries no "
                         "rotation limits. Widening them can only improve "
                         "a reported gap, so this residual is an UPPER "
                         "BOUND on what a real thumb could do."),
        "grid_steps": steps,
        "refinements": refine,
        "evaluations": evaluations,
        "thumb_hinge": {"local_axis": thumb_bend["axis"],
                        "sign": thumb_bend["sign"],
                        "objective": thumb_bend.get("objective")},
        "index_hinge": {"local_axis": index_bend["axis"],
                        "sign": index_bend["sign"]},
        "shipped_table_deg": dict(zip(JOINTS, shipped)),
        "shipped_bone_tail_gap_mm": round(shipped_gap, 4),
        "solved_table_deg": {j: round(v, 4) for j, v in zip(JOINTS, best)},
        "solved_bone_tail_gap_mm": round(best_gap, 4),
        "improvement_mm": round(shipped_gap - best_gap, 4),
        "meets_5mm_on_bone_tails": bool(best_gap <= ts.PINCH_GAP_LIMIT_MM),
        "sufficiency": ("NECESSARY, NOT SUFFICIENT. This is a distance "
                        "between two BONE TAILS. The pads are what "
                        "touch, and on this subject the thumb has no "
                        "pad: {side}ThumbDistal carries ZERO vertices "
                        "at the 0.5 weight floor. A pass here would "
                        "certify nothing.").replace("{side}", side),
    }


def main(argv=None):                              # pragma: no cover
    ap = argparse.ArgumentParser()
    ap.add_argument("--blend", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=13)
    rest = argv
    if rest is None:
        rest = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    args = ap.parse_args(rest)

    bpy.ops.wm.open_mainfile(filepath=args.blend, load_ui=False)
    arm = tp.resolve("ARMATURE")
    anatomy = motion_common.Anatomy.load("lord-zyvrax", REPO_ROOT)

    bands = ts.DEFAULT_THUMB_LIMITS.bands
    rows = [solve_side(arm, side, anatomy, bands, args.steps)
            for side in SIDES]

    # THE BANDS ARE NOT RELAXED. This second solve is a DIAGNOSTIC and
    # its result is never the answer: it exists so the report can say
    # what the joint bands cost, rather than leaving a reader to wonder
    # whether the residual is anatomy or arithmetic. If the wide solve
    # also misses, the bands are not what is stopping the pinch and no
    # amount of arguing about them would have helped.
    wide = ((0.0, 180.0), (0.0, 180.0), (0.0, 180.0))
    for row in rows:
        diagnostic = solve_side(arm, row["side"], anatomy, wide,
                                args.steps)
        row["diagnostic_unconstrained"] = {
            "bands_deg": [list(b) for b in wide],
            "solved_table_deg": diagnostic["solved_table_deg"],
            "solved_bone_tail_gap_mm":
                diagnostic["solved_bone_tail_gap_mm"],
            "meets_5mm_on_bone_tails":
                diagnostic["meets_5mm_on_bone_tails"],
            "this_is_not_the_answer": (
                "the joint bands are NOT relaxed and this table is NOT "
                "proposed. It measures what the bands cost. Widening a "
                "band to make a placement fit is tuning the instrument "
                "and ZYVRAX-THUMB-PREP.md step 4 names it a refusal."),
            "band_cost_mm": round(
                row["solved_bone_tail_gap_mm"]
                - diagnostic["solved_bone_tail_gap_mm"], 4),
        }

    rec = {
        "schema": "af-thumb-table/1",
        "subject": args.blend,
        "limit_mm": ts.PINCH_GAP_LIMIT_MM,
        "limit_source": ("Gary's ruling 5. NO WAIVER. This module may "
                         "not scale it and does not."),
        "written_anywhere": False,
        "why_not_written": (
            "THUMB_PINCH_CURL lives in factory/motion/pinchboards.py, "
            "which this lane does not own. Editing it would also change "
            "the pose every historical opposition board was rendered "
            "at, silently invalidating every comparison already taken "
            "across it. Step 5's output is a solved table plus its "
            "measured gap, reported for the Lead."),
        "sides": rows,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    print("THUMB_TABLE_OK", [(r["side"], r["solved_bone_tail_gap_mm"],
                              r["meets_5mm_on_bone_tails"]) for r in rows])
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
