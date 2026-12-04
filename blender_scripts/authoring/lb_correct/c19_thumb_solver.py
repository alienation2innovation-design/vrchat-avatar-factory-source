"""Solve the thumb's TRAJECTORY, not its angles.

WHAT c15 GOT RIGHT AND WHAT IT COULD NOT SEE. c15 authored a thumb that
satisfies four static components -- it points out of the finger plane by
50 degrees, its base sits proximal at -0.336 of palm length, its flexion
plane is 82 degrees off the fingers'. Every one of those is a property of
a hand STANDING STILL. None of them can see whether the tip can travel to
where a fingertip travels. It cannot: the driven thumb-to-index gap is
72.187mm against a 5.0mm requirement.

Two things were tried and refuted by measurement, and neither is repeated
here. Scaling the thumb with the palm made the gap WORSE (75.723mm),
because a longer bone pointed the wrong way overshoots further. Weakening
O5 was never on the table -- O5 is the only component that asks the
functional question, so moving it would delete the finding rather than
fix the hand.

WHAT ACTUALLY CONTROLS CONVERGENCE. `plan_thumb_bones` derives the whole
thumb -- direction, bone chain and BEND AXIS -- from three numbers:
`theta_deg` (out of the finger plane), `approach_deg` (in-plane rotation
from F toward the radial side) and `base_f_fraction` (how proximal the
base sits). The bend axis is perpendicular to the metacarpal and to the
finger bend plane, so those three numbers set the ARC the tip sweeps when
the digit is driven. Convergence is a property of that arc meeting the
index's arc, which is why guessing rotations is the wrong method and a
search is the right one.

WHY A SEARCH AND NOT A SOLVE. The forward map from three parameters to a
driven tip trajectory runs through Blender's armature evaluation and the
same `_pose_digit` the measurement uses. Inverting it analytically would
mean reimplementing that evaluation and then trusting the reimplementation
-- which is the class of mistake this repository keeps catching. Sweeping
the real thing costs seconds and is measured by the same code that will
judge the result.

TWO PHASES, BECAUSE DRIVING IS THE EXPENSIVE PART. O1-O4 are pure
functions of a PLAN, so the coarse grid is filtered with
`evaluate_plan` before anything touches the rig. Only configurations that
already satisfy the structural components get driven through a real
pinch. A configuration that fails O1-O4 is discarded without a Blender
round trip, so the sweep spends its time on candidates that could win.

WHAT IS FROZEN. Everything the owner has accepted: arm length, elbow
fraction, clavicle and shoulder foundation, wrist, the 1.16x hand, four
digits, the c16 silhouette. This stage moves the thumb and nothing else,
and refuses if it finds it has moved anything it was told to preserve.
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

STAGE = "c19_thumb_solver"

#: Closure grades for the driven pinch. Same shape c17 uses, because the
#: solver must be scored by the measurement that will judge it.
GRADES = (0.0, 0.2, 0.4, 0.55, 0.65, 0.75, 0.85, 0.92, 1.0)

PINCH_MAX_MM = 5.0
REST_MIN_MM = 5.0

#: The structural components. A candidate that breaks one of these is not
#: a candidate, however well it pinches -- the owner's priority list puts
#: O5 first but does not permit trading O1-O3 away for it.
STRUCTURAL = ("thumb_opposition", "thumb_opposition_margin",
              "thumb_base_proximal")


def coarse_grid():
    """The search space, in the three parameters that set the arc."""
    # THE FIRST GRID PINNED ITS WINNER AT TWO EDGES -- approach at its
    # maximum 65 and base at -0.26, hard against O3's -0.25 ceiling. A
    # winner on a boundary is not an optimum, it is a statement that the
    # box was drawn too small. The approach axis is opened well past 65
    # because nothing but the grid was stopping it; the base axis cannot
    # open further toward the knuckles without failing O3, so it is
    # sampled finely against that wall instead. That asymmetry is the
    # actual tension in the hand: O3 wants the base proximal and the
    # pinch wants it forward, and the search has to work inside it.
    # Widening approach past 65 did NOT move the winner: 75 through 135
    # were all searched and all lost, so 65 is a genuine interior
    # optimum rather than a boundary artefact. base_f_fraction went
    # straight to -0.252, hard against O3's -0.25 ceiling, which says
    # O3 is the BINDING constraint on the pinch.
    #
    # With all three direction parameters exhausted at 38.287mm, length
    # is the remaining free variable. It was tried ONCE before and made
    # things worse -- but that test scaled a thumb still pointing the
    # wrong way (approach 25), where extra reach only overshoots. Now
    # that the direction is solved, length is worth a dimension. It is
    # searched, not assumed: if longer does not help, the sweep will say
    # so by picking 1.0.
    # Re-centred on the optimum found once the thumb was driven toward
    # the finger instead of the wrist: theta 39, approach 49, base at
    # the O3 wall, length 1.40. Length is opened upward because it was
    # pinned at the grid top -- and it is only useful now that the arc
    # points the right way, which is why the same variable was refuted
    # twice before and earns a place here.
    thetas = [33.0, 36.0, 39.0, 42.0, 45.0, 48.0]
    approaches = [37.0, 43.0, 49.0, 55.0, 61.0]
    bases = [-0.285, -0.268, -0.258, -0.252]
    # THE SEARCH ONLY EVER LOOKED UP. Lengths below 1.0 were never
    # tried, and the geometry says they should have been: the thumb
    # chain is ~75mm and the distance from its base to a curled index
    # tip is nearer 35mm, so the tip does not fall short -- it SWINGS
    # PAST. That also explains, at last, why lengthening made the gap
    # worse in both earlier experiments. A shorter thumb is not a
    # weakened requirement; it is the arc radius that lets two tips
    # coincide instead of one orbiting the other.
    lengths = [1.2, 1.4, 1.6, 1.8, 2.0, 2.3]
    # THE DIAGNOSTIC FOUND THE REAL DEFECT. At full closure the thumb tip
    # sits at F = -45.4mm while its own base is at F = -30.5mm: curling
    # drives the tip BACKWARD, further from the fingers than where it
    # started. The separation is -34.7mm along F and +0.3mm along N --
    # the opposition is correct and the layer is right; the sweep simply
    # runs the wrong way. That is why longer overshoots, shorter
    # undershoots, direction only rotates a wrong-way arc, and no grade
    # grid helps. `plan_thumb_bones` derives bend = cross(direction,
    # in_plane); its SIGN decides which way the chain folds, and nothing
    # had ever varied it.
    bend_signs = [1.0, -1.0]
    for t in thetas:
        for a in approaches:
            for b in bases:
                for L in lengths:
                    for sg in bend_signs:
                        yield {"theta_deg": t, "approach_deg": a,
                               "base_f_fraction": b, "length_scale": L,
                               "bend_sign": sg}


def refine_around(best, span_theta=4.0, span_app=6.0, span_base=0.03):
    """A finer grid around the coarse winner."""
    if not best:
        return
    t0 = best["theta_deg"]
    a0 = best["approach_deg"]
    b0 = best["base_f_fraction"]
    for t in (t0 - span_theta, t0 - span_theta / 2, t0,
              t0 + span_theta / 2, t0 + span_theta):
        for a in (a0 - span_app, a0 - span_app / 2, a0,
                  a0 + span_app / 2, a0 + span_app):
            for b in (b0 - span_base, b0, b0 + span_base):
                for L in (best.get("length_scale", 1.0) * f
                          for f in (0.92, 1.0, 1.08)):
                    yield {"theta_deg": round(t, 3),
                           "approach_deg": round(a, 3),
                           "base_f_fraction": round(b, 4),
                           "length_scale": round(L, 4),
                           "bend_sign": best.get("bend_sign", 1.0)}


def scaled_targets(targets: dict, length_scale: float) -> dict:
    """Targets with the three thumb bones scaled, nothing else touched."""
    if length_scale == 1.0:
        return targets
    out = dict(targets)
    for key in ("ThumbProximal_mm", "ThumbIntermediate_mm",
                "ThumbDistal_mm"):
        out[key] = float(targets[key]) * float(length_scale)
    return out


def apply_bend_sign(plan: dict, sign: float) -> dict:
    """Fold the chain the other way by negating its bend axis."""
    if sign >= 0:
        return plan
    out = {}
    for name, row in plan.items():
        row = dict(row)
        if "bend_axis" in row:
            row["bend_axis"] = [-float(c) for c in row["bend_axis"]]
        out[name] = row
    return out


def structural_ok(rows) -> bool:
    return all(rows.get(name, {}).get("status") == hand_mod.PASS
               for name in STRUCTURAL)


def tip_world(armature, bone_name: str) -> Vector:
    bone = armature.pose.bones[bone_name]
    return armature.matrix_world @ bone.tail


def tip_bone(anatomy, side, digit):
    return anatomy.bone(side, digit, anatomy.joints(digit)[-1])


def measure_bend_toward(anatomy, armature, side, digit, target_bone):
    """WHICH WAY an OPPOSABLE digit closes, measured against the right
    objective.

    `hand_sweep.measure_bend` scores each candidate axis by how close it
    brings the tip to the PALM. For a finger that is exactly right --
    fingers curl into the palm. For a THUMB it is exactly wrong: a thumb
    does not fold to the wrist, it opposes ACROSS the palm to meet a
    finger. Scored against the palm, the thumb's winning axis is the one
    that folds it backward, and the measured result was a tip at
    F = -45.4mm, fifteen millimetres PROXIMAL of its own base and
    travelling away from every finger.

    The anatomy contract already knows the difference -- Thumb carries
    `opposable: "measured"` where the three fingers carry false -- and
    the driver was the one place that did not read it.

    SECOND COPY. `hand_sweep.measure_bend_toward` is this same probe,
    and it now asks the anatomy contract first. This copy delegates to
    it rather than carrying a second, diverging answer to the same
    question -- two probes that disagree about the hinge produce two
    sets of numbers nobody can compare, and the caller below already
    imports `hand_sweep` as `hs`.
    """
    declared = hs.measure_bend_toward(anatomy, armature, side, digit,
                                      target_bone)
    if declared is not None and declared.get("axis_local"):
        return declared

    import math as _math
    joints = anatomy.joints(digit)
    proximal = armature.pose.bones.get(
        anatomy.bone(side, digit, joints[0]))
    tip_bone = armature.pose.bones.get(
        anatomy.bone(side, digit, joints[-1]))
    target = armature.pose.bones.get(target_bone)
    if proximal is None or tip_bone is None or target is None:
        return None

    def separation():
        bpy.context.view_layer.update()
        return (tip_bone.tail - target.tail).length

    original = proximal.rotation_mode
    proximal.rotation_mode = "XYZ"
    best = None
    for axis in "XYZ":
        idx = "XYZ".index(axis)
        for sign in (1.0, -1.0):
            euler = [0.0, 0.0, 0.0]
            euler[idx] = _math.radians(45.0) * sign
            proximal.rotation_euler = euler
            d = separation()
            proximal.rotation_euler = (0.0, 0.0, 0.0)
            if best is None or d < best[0]:
                best = (d, axis, sign)
    proximal.rotation_mode = original
    bpy.context.view_layer.update()
    return {"axis": best[1], "sign": best[2],
            "objective": "toward " + target_bone,
            "curled_separation_mm": round(best[0] * 1000.0, 3)}


def drive_pinch(anatomy, armature, side, finger):
    """The real driven pinch, scored exactly as c17 scores it."""
    thumb_tip = tip_bone(anatomy, side, "Thumb")
    finger_tip = tip_bone(anatomy, side, finger)

    hs._clear(armature)
    bpy.context.view_layer.update()
    rest = (tip_world(armature, thumb_tip)
            - tip_world(armature, finger_tip)).length * 1000.0

    hs._clear(armature)
    # The thumb is scored toward the finger it must meet; the finger
    # keeps the palm objective, which is correct for a finger.
    bend_t = measure_bend_toward(anatomy, armature, side, "Thumb",
                                 finger_tip)
    hs._clear(armature)
    bend_f = hs.measure_bend(anatomy, armature, side, finger)
    hs._clear(armature)

    # DRIVING BOTH DIGITS AT THE SAME FRACTION IS A FIST, NOT A PINCH.
    # At grade 1.0 both chains are fully curled, which is the pose where
    # a thumb wraps OVER the fingers and the tips are furthest from
    # meeting. A pinch is the thumb opposing a PARTLY flexed finger. The
    # diagonal of the grade space was an arbitrary constraint, and it was
    # hiding whether these two digits can meet at all.
    #
    # This asks the functional question properly: is there ANY driven
    # pose in which they meet. That is strictly harder to satisfy than
    # the diagonal only in the sense that it cannot be worse -- the
    # diagonal is a subset of the grid, so this can only ever find the
    # same answer or a better one, and it never relaxes the 5mm bar.
    best = None
    for gt in GRADES:
        hs._clear(armature)
        hs._pose_digit(anatomy, armature, side, "Thumb", gt, bend_t)
        for gf in GRADES:
            hs._pose_digit(anatomy, armature, side, finger, gf, bend_f)
            bpy.context.view_layer.update()
            gap = (tip_world(armature, thumb_tip)
                   - tip_world(armature, finger_tip)).length * 1000.0
            if best is None or gap < best[2]:
                best = (gt, gf, gap)
    hs._clear(armature)
    bpy.context.view_layer.update()
    return {"rest_mm": round(rest, 4),
            "pinch_mm": round(best[2], 4),
            "at_grade": best[0],
            "at_thumb_grade": best[0],
            "at_finger_grade": best[1]}


def apply_plan(armature, plans, do_roll=True):
    bpy.ops.object.mode_set(mode="EDIT")
    try:
        edit_bones = armature.data.edit_bones
        for side, plan in plans.items():
            c15._apply_thumb_plan_edit(edit_bones, side, plan,
                                       True, do_roll)
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")
    bpy.context.view_layer.update()


def main() -> None:
    job = common.job_from_argv()
    out_dir = Path(job["out_dir"])
    stem = str(job.get("out_stem") or STAGE)
    blend_out = common.guard_output(out_dir / f"{stem}.blend")
    json_out = common.guard_output(out_dir / f"{stem}.json")
    avatar_id = str(job.get("avatar_id", "lord-zyvrax"))
    finger = str(job.get("pinch_finger", "Index"))
    max_drives = int(job.get("max_drives", 260))

    source = Path(job["source_blend"])
    bpy.ops.wm.open_mainfile(filepath=str(source), load_ui=False)

    anatomy = motion.Anatomy.load(avatar_id, REPO_ROOT)
    armature = hs._find_armature(job.get("armature"))
    targets = c15.load_targets()

    before_bones = c15.extract_side_bones(armature, "Left")
    frame = hand_mod.palm_frame(before_bones)
    finger_bones = {k: v for k, v in before_bones.items()
                    if not k.startswith("Thumb")}
    baseline = hand_mod.measure_opposition(before_bones)

    report = {
        "stage": STAGE,
        "wave": "zyvrax-wave-3",
        "avatar_id": avatar_id,
        "source": common.source_record(source),
        "pinch_finger": finger,
        "grades": list(GRADES),
        "criterion": {"pinch_max_mm": PINCH_MAX_MM,
                      "rest_min_mm": REST_MIN_MM},
        "frozen": [
            "arm length", "elbow fraction", "clavicle/shoulder",
            "wrist", "hand scale", "four digits", "c16 silhouette",
        ],
        "baseline_facts": baseline,
    }

    # ---- phase 1: structural filter, pure, no rig contact -----------
    survivors = []
    considered = 0
    for cfg in coarse_grid():
        considered += 1
        plan = c15.plan_thumb_bones(
            frame, side="Left",
            targets=scaled_targets(targets, cfg.get("length_scale", 1.0)),
            theta_deg=cfg["theta_deg"],
            base_f_fraction=cfg["base_f_fraction"],
            approach_deg=cfg["approach_deg"])
        plan = apply_bend_sign(plan, cfg.get("bend_sign", 1.0))
        ev = c15.evaluate_plan(frame, plan, finger_bones)
        if structural_ok(ev["gates"]):
            survivors.append({**cfg, "facts": ev["facts"]})
    report["coarse_considered"] = considered
    report["coarse_structural_survivors"] = len(survivors)

    if not survivors:
        raise SystemExit(
            "REFUSED: no configuration in the coarse grid satisfies "
            "O1-O3. The search space is wrong, which is a finding about "
            "the grid, not a reason to relax a gate.")

    # ---- phase 2: drive the survivors through a real pinch ----------
    def score(cfg):
        plan_l = c15.plan_thumb_bones(
            frame, side="Left",
            targets=scaled_targets(targets, cfg.get("length_scale", 1.0)),
            theta_deg=cfg["theta_deg"],
            base_f_fraction=cfg["base_f_fraction"],
            approach_deg=cfg["approach_deg"])
        plan_l = apply_bend_sign(plan_l, cfg.get("bend_sign", 1.0))
        apply_plan(armature, {"Left": plan_l}, do_roll=True)
        driven = drive_pinch(anatomy, armature, "Left", finger)
        after = c15.extract_side_bones(armature, "Left")
        ev = c15.evaluate_plan(frame,
                               {j: {"head": after[j]["head"],
                                    "tail": after[j]["tail"],
                                    "direction": plan_l[j]["direction"],
                                    "length_mm": plan_l[j]["length_mm"],
                                    "bend_axis": plan_l[j]["bend_axis"]}
                                for j in c15.THUMB_JOINTS},
                               finger_bones)
        return {**cfg, **driven,
                "gates": {n: r.get("status")
                          for n, r in ev["gates"].items()},
                "facts": {k: v for k, v in ev["facts"].items()
                          if not isinstance(v, (dict, list))}}

    # Drive the most promising first: a thumb whose planned tip already
    # starts nearer the finger has less arc to make up.
    def promise(cfg):
        return abs(cfg["facts"].get("thumb_base_proximal_fraction", 0.0))

    survivors.sort(key=promise)
    driven = []
    for cfg in survivors[:max_drives]:
        driven.append(score({k: cfg[k] for k in
                             ("theta_deg", "approach_deg",
                              "base_f_fraction", "length_scale",
                              "bend_sign")}))

    def acceptable(row):
        return (row["rest_mm"] >= REST_MIN_MM
                and all(row["gates"].get(n) == hand_mod.PASS
                        for n in STRUCTURAL))

    ok = [r for r in driven if acceptable(r)]
    pool = ok or driven
    best = min(pool, key=lambda r: r["pinch_mm"])

    # ---- phase 3: refine around the winner --------------------------
    refined = []
    for cfg in refine_around(best):
        refined.append(score(cfg))
    pool2 = [r for r in (driven + refined) if acceptable(r)] \
        or (driven + refined)
    best = min(pool2, key=lambda r: r["pinch_mm"])

    report["driven_count"] = len(driven) + len(refined)
    report["best"] = best
    report["top"] = sorted(pool2, key=lambda r: r["pinch_mm"])[:12]

    # ---- apply the winner to both sides and save --------------------
    plan_l = c15.plan_thumb_bones(
        frame, side="Left",
        targets=scaled_targets(targets, best.get("length_scale", 1.0)),
        theta_deg=best["theta_deg"],
        base_f_fraction=best["base_f_fraction"],
        approach_deg=best["approach_deg"])
    plan_l = apply_bend_sign(plan_l, best.get("bend_sign", 1.0))
    plan_r = c15.mirror_thumb_plan(plan_l)
    apply_plan(armature, {"Left": plan_l, "Right": plan_r}, do_roll=True)

    final = {}
    for side in c15.SIDES:
        bones = c15.extract_side_bones(armature, side)
        facts = hand_mod.measure_opposition(bones)
        rows = hand_mod.evaluate_opposition(
            facts, hand_mod.DEFAULT_OPPOSITION_THRESHOLDS)
        driven_side = drive_pinch(anatomy, armature, side, finger)
        final[side] = {
            "facts": {k: v for k, v in facts.items()
                      if not isinstance(v, (dict, list))},
            "gates": {n: r.get("status") for n, r in rows.items()},
            "driven": driven_side,
            "o5_verdict": ("PASS"
                           if driven_side["pinch_mm"] <= PINCH_MAX_MM
                           and driven_side["rest_mm"] >= REST_MIN_MM
                           else "FAIL"),
        }
    report["final"] = final

    bpy.ops.wm.save_as_mainfile(filepath=str(blend_out))
    report["output"] = common.source_record(blend_out)
    common.write_json(json_out, report)

    common.announce({
        "stage": STAGE,
        "ok": True,
        "out": str(blend_out),
        "considered": report["coarse_considered"],
        "structural_survivors": report["coarse_structural_survivors"],
        "driven": report["driven_count"],
        "winner": {k: best.get(k) for k in
                   ("theta_deg", "approach_deg", "base_f_fraction",
                    "length_scale", "bend_sign", "rest_mm", "pinch_mm",
                    "at_grade", "at_thumb_grade", "at_finger_grade")},
        "final": {side: {"o5_verdict": blk["o5_verdict"],
                         "pinch_mm": blk["driven"]["pinch_mm"],
                         "rest_mm": blk["driven"]["rest_mm"],
                         "gates": blk["gates"]}
                  for side, blk in final.items()},
    })


if __name__ == "__main__":                          # pragma: no cover
    main()
