"""`rig.humanoid_reference`: which pose the Humanoid Avatar's skeleton described.

    modelled        (default) every transform's LIVE local pose, as imported.
                    On an A-posed rig Unity takes the A-pose as its T-pose
                    muscle reference (RigPose.cs; e98e90a6: rest_is_t_pose
                    false, rest_twist_worst 1.361).
    computed_tpose  the arm and leg chains' rotations in the description are
                    a T-pose computed from the modelled bone directions
                    (unity/bridge/TPoseSolver.cs): arms on the lateral axis,
                    elbows straight, palms down, legs straight down. The
                    scene transforms and the skinned bind are NOT changed.

THIS MODULE IS THE READER of what the Editor bridge wrote to
`assemble-report.json#/humanoid_reference` (unity/bridge/TPoseReference.cs),
and the manifest rules the schema cannot state.

RECORD != LIVE. A manifest that DECLARES computed_tpose says nothing about
what an assemble report was built with; the report's own block says that,
and only the current report. `check()` therefore joins the two and answers
MATCH / MISMATCH / UNMEASURED: a report with no block is UNMEASURED (it
predates the field, or built no Humanoid), never assumed modelled and never
assumed computed; a block whose mode differs from the manifest is a
MISMATCH; a computed block is MATCH only when it says `applied`, the live
transforms measured unchanged, and the T-pose skeleton's WORLD POSITIONS --
recomputed here in Python from the positions the bridge recorded, with the
same palm rule -- put every arm on the lateral axis and every palm down.
The C# figures are cross-checked, not believed.

`rig_pose.*` is measured on the LIVE transforms (RigPose.cs) and is not a
measurement of the reference skeleton; `factory.motion.rigpose_facts` files
the mode beside those facts so nobody reads one as the other.

THE STATES, NAMED APART (R3 section 3, "Distinct pose states"):

    imported bind          the live transforms as imported; the skin's bind.
                           `rig_pose.rest_arm_from_horizontal_deg`,
                           `rig_pose.rest_arm_muscles` (RigPose.cs).
    supplied reference     the HumanDescription.skeleton handed to
                           BuildHumanAvatar. modelled: the imported bind.
                           computed_*: `solver.tpose_world_positions_m`,
                           verified here by `verify_tpose_geometry` and
                           joined by `check`. Its arm angles are
                           `reference_arms_from_horizontal`; the twist
                           muscles Unity reads WITH THE SCENE POSED TO IT are
                           `reference_muscle_readback` (TPoseReference.cs
                           `ReferenceMuscleReadback`), and are UNMEASURED on
                           every report older than that measurement.
    preserved round trip   SetHumanPose(GetHumanPose(bind)) -- motion probe.
    zero-muscle neutral    every muscle 0; Unity's RELAXED pose, not a
                           T-pose, so a T-pose is never required to read 0.
    driven poses           the sweeps.
"""
from __future__ import annotations

import math

MODELLED = "modelled"
COMPUTED_TPOSE = "computed_tpose"
#: reference-3: the elbow hinge carried by the humerus's minimal swing, so
#: the bind keeps its humerus roll (TPoseSolver.Solve humerusSwing)
COMPUTED_TPOSE_SWING = "computed_tpose_swing"
#: EXPERIMENT (package B, 2026-09-29): reference-3 with the modelled elbow
#: bend KEPT -- the forearm rides the humerus swing. One variable against
#: reference-3; not a T-pose at the elbow, so its expected elbow figures are
#: the modelled flexion (`expected_arm_figures`)
COMPUTED_TPOSE_SWING_BENT = "computed_tpose_swing_bent"
#: EXPERIMENT B4: reference-3 with the hand carried rigidly by the forearm
#: (its bind roll kept) instead of palm-down; its hand figures are checked as
#: a RIGID CARRY (`_rigid_hand_failures`), not against palm-down
COMPUTED_TPOSE_SWING_HANDCARRIED = "computed_tpose_swing_handcarried"
#: EXPERIMENT (hinge lane, 2026-09-29): reference-3 with the elbow bent at the
#: modelled flexion in the plane PERPENDICULAR TO THE AUTHORED HINGE
#: (`rig.humanoid_reference_hinge`), the bind's carrying component removed from
#: the REFERENCE only. Checked like the bent mode (modelled flexion is its ideal).
COMPUTED_TPOSE_SWING_PLANAR = "computed_tpose_swing_planar"
COMPUTED = (COMPUTED_TPOSE, COMPUTED_TPOSE_SWING, COMPUTED_TPOSE_SWING_BENT,
            COMPUTED_TPOSE_SWING_HANDCARRIED, COMPUTED_TPOSE_SWING_PLANAR)
MODES = (MODELLED,) + COMPUTED
#: the figures a hand-carried reference does not hold to the T-pose ideal
HAND_KEYS = ("hand_from_lateral_deg", "palm_normal_from_down_deg")
#: the figures a bent reference keeps at the modelled elbow flexion
BENT_ELBOW_KEYS = ("lower_arm_from_lateral_deg", "elbow_flexion_deg")
DEFAULT = MODELLED
REPORT_KEY = "humanoid_reference"

#: the humanoid slots the solver needs per side, `HumanBodyBones` spelling
ARM_SLOTS = ("UpperArm", "LowerArm", "Hand")
LEG_SLOTS = ("UpperLeg", "LowerLeg")
ROW_DIGITS = ("Index", "Middle", "Ring", "Little")
SIDES = ("Left", "Right")
MIN_ROW_DIGITS = 2

#: how far the recomputed T-pose may sit from the ideal, degrees. Single
#: precision in the bridge resolves ~1e-4 deg; this is generous to that and
#: a thousand times tighter than the 5 deg RigPose gate.
GEOMETRY_TOLERANCE_DEG = 0.05
#: how far the bridge's own claim may sit from the Python recomputation
CLAIM_TOLERANCE_DEG = 0.01


class HumanoidReferenceError(Exception):
    """A block that cannot be read at all."""


# --------------------------------------------------------------------
# the manifest side
# --------------------------------------------------------------------

def declared_mode(manifest: dict) -> str:
    """The manifest's mode, defaulted; the raw value when it is not a mode
    (the schema refuses it, this just does not hide it)."""
    rig = (manifest or {}).get("rig") or {}
    value = rig.get("humanoid_reference")
    if value is None:
        return DEFAULT
    return value


def manifest_problems(manifest: dict) -> list:
    """The rules `computed_tpose` needs beyond the schema's enum: a Humanoid
    rig with both arm chains, both leg chains and at least two non-thumb
    digits per hand mapped -- the palm normal is derived from the MCP row,
    and a hand with one digit has no row. Absent or modelled: no rules."""
    rig = (manifest or {}).get("rig") or {}
    mode = rig.get("humanoid_reference")
    if mode is None or mode not in COMPUTED:
        if rig.get("humanoid_reference_hinge") is not None:
            return ["rig.humanoid_reference_hinge is only meaningful with humanoid_reference "
                    "computed_tpose_swing_planar"]
        return []
    problems = []
    if mode == COMPUTED_TPOSE_SWING_PLANAR:
        hinge = rig.get("humanoid_reference_hinge")
        for side in SIDES:
            v = (hinge or {}).get(side) if isinstance(hinge, dict) else None
            if not (isinstance(v, list) and len(v) == 3 and all(isinstance(x, (int, float)) and not isinstance(x, bool)
                                                              and math.isfinite(x) for x in v)
                    and math.sqrt(sum(x * x for x in v)) > 1e-9):
                problems.append(f"rig.humanoid_reference computed_tpose_swing_planar needs a finite, non-zero "
                                f"rig.humanoid_reference_hinge.{side}")
    elif rig.get("humanoid_reference_hinge") is not None:
        problems.append("rig.humanoid_reference_hinge is only meaningful with humanoid_reference "
                        "computed_tpose_swing_planar")
    if rig.get("animation_type") != "Humanoid":
        problems.append("rig.humanoid_reference computed_tpose needs "
                        "rig.animation_type Humanoid")
    mapped = {b.get("human") for b in rig.get("human_bones") or []
              if isinstance(b, dict)}
    unmapped = set(rig.get("unmapped_bones") or [])
    for side in SIDES:
        for slot in ARM_SLOTS + LEG_SLOTS:
            if side + slot not in mapped:
                problems.append(f"rig.humanoid_reference computed_tpose needs "
                                f"{side}{slot} mapped in rig.human_bones")
        digits = [d for d in ROW_DIGITS if side + d + "Proximal" in mapped]
        if len(digits) < MIN_ROW_DIGITS:
            problems.append(
                f"rig.humanoid_reference computed_tpose needs at least "
                f"{MIN_ROW_DIGITS} of {side}{{Index,Middle,Ring,Little}}Proximal "
                f"mapped for the palm normal; found {digits}")
        for d in ROW_DIGITS:
            slot = side + d + "Proximal"
            if slot in unmapped and slot in mapped:
                problems.append(f"{slot} is both mapped and declared unmapped")
    return problems


# --------------------------------------------------------------------
# geometry, from the recorded positions
# --------------------------------------------------------------------

def _v(o):
    if not isinstance(o, dict):
        raise HumanoidReferenceError(f"not a vector: {o!r}")
    try:
        return (float(o["x"]), float(o["y"]), float(o["z"]))
    except (KeyError, TypeError, ValueError) as exc:
        raise HumanoidReferenceError(f"not a vector: {o!r}") from exc


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _mul(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def _len(a):
    return math.sqrt(_dot(a, a))


def _unit(a):
    n = _len(a)
    if n < 1e-12:
        return None
    return _mul(a, 1.0 / n)


def angle_deg(a, b) -> float:
    """Degrees between two vectors, atan2 form (exact near 0 and 180)."""
    ua, ub = _unit(a), _unit(b)
    if ua is None or ub is None:
        raise HumanoidReferenceError("a direction has no length")
    return math.degrees(math.atan2(_len(_cross(ua, ub)), _dot(ua, ub)))


def principal_direction(points):
    """First principal direction of a few points by power iteration on the
    scatter matrix, oriented first -> last. `TPoseSolver.PrincipalDirection`."""
    n = len(points)
    c = _mul(tuple(sum(p[i] for p in points) for i in range(3)), 1.0 / n)
    span = _sub(points[-1], points[0])
    v = _unit(span)
    if v is None:
        return None
    rel = [_sub(p, c) for p in points]
    m = [[sum(r[i] * r[j] for r in rel) for j in range(3)] for i in range(3)]
    for _ in range(64):
        mv = tuple(sum(m[i][j] * v[j] for j in range(3)) for i in range(3))
        nv = _unit(mv)
        if nv is None:
            break
        v = nv
    if _dot(v, span) < 0:
        v = _mul(v, -1.0)
    return v


def left_sign(positions: dict) -> float:
    """+1 when the avatar's left is +X, -1 when it is -X, from the MODELLED
    UpperArm positions (TPoseSolver.LeftSign, reference-2). Reference-1 and
    this reader both hard-coded +1; Lord Z imports at -1, and the first
    computed_tpose run folded both arms across the chest while this checker
    agreed (verify-365a8304-20260929T004513Z)."""
    try:
        dx = _v(positions["LeftUpperArm"])[0] - _v(positions["RightUpperArm"])[0]
    except KeyError as exc:
        raise HumanoidReferenceError(f"no position recorded for {exc.args[0]}") from exc
    if abs(dx) < 1e-4:
        raise HumanoidReferenceError("LeftUpperArm and RightUpperArm sit at the same x; "
                                     "which way is left cannot be measured")
    return 1.0 if dx > 0 else -1.0


def chirality(side: str, sign: float = 1.0) -> float:
    return (-1.0 if side == "Left" else 1.0) * sign


def lateral(side: str, sign: float = 1.0):
    return ((1.0 if side == "Left" else -1.0) * sign, 0.0, 0.0)


def palm_normal(side: str, wrist, mcp, sign: float = 1.0):
    """`chirality * cross(hand axis, MCP row)`, the solver's palm rule
    (frames.py hand_frame_from_rig, oriented Index -> Little). Returns
    (axis, normal) or raises when the frame is degenerate."""
    if len(mcp) < MIN_ROW_DIGITS:
        raise HumanoidReferenceError(
            f"{side} hand: a palm frame needs at least {MIN_ROW_DIGITS} MCP "
            f"heads, got {len(mcp)}")
    centroid = _mul(tuple(sum(p[i] for p in mcp) for i in range(3)), 1.0 / len(mcp))
    axis = _unit(_sub(centroid, wrist))
    if axis is None:
        raise HumanoidReferenceError(f"{side} hand: MCP centroid coincides with the wrist")
    row = principal_direction(mcp)
    if row is None:
        raise HumanoidReferenceError(f"{side} hand: the MCP heads coincide")
    raw = _unit(_cross(axis, row))
    if raw is None or _len(_cross(axis, row)) < 1e-3:
        raise HumanoidReferenceError(f"{side} hand: the MCP row is parallel to the axis")
    return axis, _mul(raw, chirality(side, sign))


def measure_arms(positions: dict, sign: float | None = None) -> dict:
    """Arm figures per side from a `{slot: {x,y,z}}` table: angle of
    UpperArm, LowerArm and hand axis from the lateral axis, elbow flexion,
    palm normal's angle from straight down. Raises on a missing slot."""
    if sign is None:
        sign = left_sign(positions)
    out = {}
    for side in SIDES:
        try:
            u0 = _v(positions[side + "UpperArm"])
            f0 = _v(positions[side + "LowerArm"])
            h0 = _v(positions[side + "Hand"])
        except KeyError as exc:
            raise HumanoidReferenceError(f"no position recorded for {exc.args[0]}") from exc
        lat = lateral(side, sign)
        down = (0.0, -1.0, 0.0)
        u = _sub(f0, u0)
        f = _sub(h0, f0)
        mcp = [_v(positions[side + d + "Proximal"]) for d in ROW_DIGITS
               if side + d + "Proximal" in positions]
        axis, normal = palm_normal(side, h0, mcp, sign)
        centroid = _mul(tuple(sum(p[i] for p in mcp) for i in range(3)), 1.0 / len(mcp))
        thumb = next((positions[side + "Thumb" + part] for part in ("Distal", "Intermediate", "Proximal")
                      if side + "Thumb" + part in positions), None)
        out[side] = {
            "upper_arm_from_lateral_deg": angle_deg(u, lat),
            "lower_arm_from_lateral_deg": angle_deg(f, lat),
            "hand_from_lateral_deg": angle_deg(axis, lat),
            "thumb_on_palm_side": (None if thumb is None
                                   else _dot(_sub(_v(thumb), centroid), normal)),
            "elbow_flexion_deg": angle_deg(u, f),
            "palm_normal_from_down_deg": angle_deg(normal, down),
            "palm_normal": {"x": normal[0], "y": normal[1], "z": normal[2]},
            "mcp_digits": [d for d in ROW_DIGITS if side + d + "Proximal" in positions],
            # raw directions for rotation-invariant comparisons (_rigid_hand_failures)
            "vectors": {"forearm": _unit(f), "hand_axis": _unit(axis), "palm_normal": _unit(normal)},
        }
    return out


def verify_tpose_geometry(block: dict, *, tolerance_deg: float = GEOMETRY_TOLERANCE_DEG,
                          claim_tolerance_deg: float = CLAIM_TOLERANCE_DEG) -> dict:
    """Recompute the T-pose from `solver.tpose_world_positions_m` and hold
    it to the ideal AND to the bridge's own `tpose_measured` claims.

    Returns `{"ok": bool, "per_side": {...}, "failures": [...]}`. A block
    without positions fails: there is nothing to check, and "nothing to
    check" is not a pass.
    """
    failures = []
    solver = block.get("solver") if isinstance(block, dict) else None
    positions = (solver or {}).get("tpose_world_positions_m")
    if not isinstance(positions, dict):
        return {"ok": False, "per_side": {},
                "failures": ["the block records no solver.tpose_world_positions_m"]}
    # WHICH WAY IS LEFT comes from the MODELLED positions the bridge
    # recorded, recomputed here -- never from the T-pose it produced (a
    # solve that folded the arms across would confirm itself) and never
    # from the bridge's own left_sign claim, which is cross-checked below
    modelled = (solver or {}).get("modelled_world_positions_m")
    try:
        sign = left_sign(modelled if isinstance(modelled, dict) else {})
        measured = measure_arms(positions, sign)
    except HumanoidReferenceError as exc:
        return {"ok": False, "per_side": {}, "failures": [str(exc)]}
    claimed_sign = (solver or {}).get("left_sign")
    if claimed_sign is None:
        failures.append("the bridge recorded no left_sign (a reference-1 solve assumed +X is left)")
    elif float(claimed_sign) != sign:
        failures.append(f"the bridge claims left_sign {claimed_sign} but the recorded modelled "
                        f"UpperArm positions measure {sign:+.0f}")
    for side, row in measured.items():
        if row["thumb_on_palm_side"] is not None and row["thumb_on_palm_side"] <= 0:
            failures.append(f"{side} palm normal puts the thumb on the BACK of the hand "
                            f"on the recorded T-pose positions")
    claims = (solver or {}).get("tpose_measured") or {}
    bent = block.get("mode") in (COMPUTED_TPOSE_SWING_BENT, COMPUTED_TPOSE_SWING_PLANAR)
    carried = block.get("mode") == COMPUTED_TPOSE_SWING_HANDCARRIED
    if carried:
        failures.extend(_rigid_hand_failures(modelled, positions, sign, tolerance_deg))
    for side, row in measured.items():
        for key in ("upper_arm_from_lateral_deg", "lower_arm_from_lateral_deg",
                    "hand_from_lateral_deg", "elbow_flexion_deg",
                    "palm_normal_from_down_deg"):
            if carried and key in HAND_KEYS:
                continue
            ideal = 0.0
            if bent and key in BENT_ELBOW_KEYS:
                # the bent reference keeps the MODELLED flexion, recomputed
                # here from the recorded modelled positions, not the claim
                ideal = measure_arms(modelled, sign)[side]["elbow_flexion_deg"]
            if abs(row[key] - ideal) > tolerance_deg:
                failures.append(f"{side} {key} = {row[key]:.4f} deg exceeds "
                                f"{tolerance_deg} deg from its ideal {ideal:.4f} deg on the "
                                f"recorded T-pose positions")
            claim = (claims.get(side) or {}).get(key)
            if isinstance(claim, (int, float)) and not isinstance(claim, bool):
                if abs(float(claim) - row[key]) > claim_tolerance_deg:
                    failures.append(
                        f"{side} {key}: the bridge claims {claim} but its own "
                        f"recorded positions measure {row[key]:.4f}")
            else:
                failures.append(f"{side} {key}: the bridge recorded no claim to cross-check")
    return {"ok": not failures, "per_side": measured, "failures": failures}


def _rigid_hand_failures(modelled, positions, sign, tolerance_deg):
    """A hand CARRIED by the forearm keeps every angle among forearm
    direction, hand axis and palm normal, and their handedness (triple
    product sign), from the modelled pose -- rotation-invariant, so no
    recomputed quaternion is trusted."""
    out = []
    try:
        m = measure_arms(modelled if isinstance(modelled, dict) else {}, sign)
        t = measure_arms(positions, sign)
    except HumanoidReferenceError as exc:
        return [str(exc)]
    for side in SIDES:
        a, b = m.get(side), t.get(side)
        if not a or not b:
            out.append(f"{side}: no arm to compare for the carried hand")
            continue
        va = tuple(a["vectors"][k] for k in ("forearm", "hand_axis", "palm_normal"))
        vb = tuple(b["vectors"][k] for k in ("forearm", "hand_axis", "palm_normal"))
        for (i, j), name in (((0, 1), "forearm/hand-axis"), ((0, 2), "forearm/palm-normal"),
                             ((1, 2), "hand-axis/palm-normal")):
            d = abs(angle_deg(va[i], va[j]) - angle_deg(vb[i], vb[j]))
            if d > tolerance_deg:
                out.append(f"{side} carried hand: {name} angle changed {d:.4f} deg from the modelled pose")
        if _dot(_cross(va[0], va[1]), va[2]) * _dot(_cross(vb[0], vb[1]), vb[2]) < 0:
            out.append(f"{side} carried hand: handedness flipped")
    return out


# --------------------------------------------------------------------
# the report side
# --------------------------------------------------------------------

def read_block(report: dict) -> dict:
    """The block as a flat summary. `present` False when the report has no
    block; the mode is then None -- never defaulted, because a report that
    predates the field is not a report that says modelled."""
    block = (report or {}).get(REPORT_KEY) if isinstance(report, dict) else None
    if not isinstance(block, dict):
        return {"present": False, "mode": None, "applied": None,
                "note": "the assemble report carries no humanoid_reference "
                        "block: it predates the field or built no Humanoid; "
                        "which pose its skeleton described is UNRECORDED"}
    solver = block.get("solver") if isinstance(block.get("solver"), dict) else {}
    after_solve = block.get("live_transforms_after_solve") or {}
    after_build = block.get("live_transforms_after_build") or {}
    return {
        "present": True,
        "mode": block.get("mode"),
        "declared": block.get("declared"),
        "applied": block.get("applied"),
        "skeleton_supplied": block.get("skeleton_supplied"),
        "solver_ok": solver.get("ok"),
        "solver_version": solver.get("solver_version"),
        "refusals": list(solver.get("refusals") or []),
        "solver_exception": block.get("solver_exception"),
        "live_transforms_changed_after_solve": after_solve.get("changed"),
        "live_transforms_changed_after_build": after_build.get("changed"),
        "tpose_worst_arm_from_lateral_deg": solver.get("tpose_worst_arm_from_lateral_deg"),
        "tpose_worst_palm_from_down_deg": solver.get("tpose_worst_palm_from_down_deg"),
        "modelled": {side: ((solver.get("arms") or {}).get(side) or {}).get("modelled")
                     for side in SIDES},
        "rig_pose_measures": block.get("rig_pose_measures"),
    }


def check(report: dict, manifest: dict) -> dict:
    """Join the manifest's declaration against what the report says was
    built. Never raises; the answer is in `result`:

    MATCH       the report's mode is the manifest's; for computed_tpose it
                also applied, moved nothing, and its recorded T-pose
                positions verify in Python
    MISMATCH    the modes differ, or computed_tpose did not apply, moved
                something, or its geometry does not verify
    UNMEASURED  the report carries no block (or no report at all)
    """
    wanted = declared_mode(manifest)
    summary = read_block(report)
    out = {"schema": "af-humanoid-reference-check/1",
           "manifest_mode": wanted, "report": summary, "reasons": []}
    if not summary["present"]:
        out["result"] = "UNMEASURED"
        out["reasons"].append(summary["note"])
        return out
    if summary["mode"] != wanted:
        out["reasons"].append(
            f"the manifest declares {wanted!r} but the report was built with "
            f"{summary['mode']!r}")
    if wanted in COMPUTED:
        if summary["applied"] is not True:
            out["reasons"].append(
                "the report says the computed T-pose was NOT applied"
                + (": " + " | ".join(summary["refusals"]) if summary["refusals"] else ""))
        for key in ("live_transforms_changed_after_solve",
                    "live_transforms_changed_after_build"):
            if summary[key] is not False:
                out["reasons"].append(
                    f"{key} is {summary[key]!r}, not false: the scene was not "
                    "measured unchanged")
        geometry = verify_tpose_geometry(report[REPORT_KEY])
        out["geometry"] = geometry
        out["reasons"].extend(geometry["failures"])
    out["result"] = "MATCH" if not out["reasons"] else "MISMATCH"
    return out


#: the four arm bones `rest_is_t_pose` covers, `RigPose.ArmBones` order
REFERENCE_ARM_BONES = ("LeftUpperArm", "RightUpperArm", "LeftLowerArm", "RightLowerArm")
#: each bone's segment: from its own slot to the next slot down the chain
_ARM_SEGMENT = {"UpperArm": "LowerArm", "LowerArm": "Hand"}
#: the Unity muscle spellings `twist_consumed_at_rest` reads
TWIST_MUSCLES = ("Left Arm Twist In-Out", "Right Arm Twist In-Out",
                 "Left Forearm Twist In-Out", "Right Forearm Twist In-Out")
READBACK_KEY = "reference_muscle_readback"


def reference_arms_from_horizontal(block: dict) -> dict:
    """Signed degrees from the horizontal plane (+Y up, the solver's frame)
    of each arm bone's SEGMENT on the SUPPLIED reference skeleton, from
    `solver.tpose_world_positions_m`: UpperArm -> LowerArm and LowerArm ->
    Hand. The same quantity RigPose.cs `BoneFromHorizontal` takes on the
    live bind, on the other pose. Raises on a missing slot or a zero-length
    segment -- a bone that cannot be measured is never 0."""
    solver = block.get("solver") if isinstance(block, dict) else None
    positions = (solver or {}).get("tpose_world_positions_m")
    if not isinstance(positions, dict):
        raise HumanoidReferenceError("the block records no solver.tpose_world_positions_m")
    out = {}
    for bone in REFERENCE_ARM_BONES:
        side = "Left" if bone.startswith("Left") else "Right"
        slot = bone[len(side):]
        try:
            a = _v(positions[bone])
            b = _v(positions[side + _ARM_SEGMENT[slot]])
        except KeyError as exc:
            raise HumanoidReferenceError(f"no reference position recorded for {exc.args[0]}") from exc
        seg = _sub(b, a)
        n = _len(seg)
        if n < 1e-9:
            raise HumanoidReferenceError(f"{bone}'s reference segment has no length")
        out[bone] = math.degrees(math.asin(max(-1.0, min(1.0, seg[1] / n))))
    return out


def reference_muscle_readback(report: dict) -> dict:
    """The twist muscles Unity read with the live transforms posed to the
    supplied skeleton (TPoseReference.cs `ReferenceMuscleReadback`).

    Returns `{"ok": bool, "twist": {muscle: value} | None, "why": str,
    "restore_bit_exact": bool | None}`. ok only when the block says it
    measured, every twist muscle is numeric, and the restore of the live
    transforms was proved bit-exact. Every other shape -- absent (every
    report before the measurement existed), unmeasured, partial, or a
    restore that was not exact -- is not ok, and says why."""
    block = (report or {}).get(REPORT_KEY) if isinstance(report, dict) else None
    rb = block.get(READBACK_KEY) if isinstance(block, dict) else None
    if not isinstance(rb, dict):
        return {"ok": False, "twist": None, "restore_bit_exact": None,
                "why": (f"the report's humanoid_reference carries no {READBACK_KEY}: "
                        "the twist muscles at the supplied reference skeleton were "
                        "never measured (it predates TPoseReference.cs "
                        "ReferenceMuscleReadback)")}
    if rb.get("measured") is not True:
        return {"ok": False, "twist": None, "restore_bit_exact": None,
                "why": f"{READBACK_KEY}.measured is {rb.get('measured')!r}: "
                       f"{rb.get('reason') or 'no reason recorded'}"}
    restore = rb.get("restore") if isinstance(rb.get("restore"), dict) else {}
    exact = restore.get("bit_exact")
    muscles = rb.get("muscles") if isinstance(rb.get("muscles"), dict) else {}
    missing = [m for m in TWIST_MUSCLES
               if not isinstance(muscles.get(m), (int, float)) or isinstance(muscles.get(m), bool)]
    if missing:
        return {"ok": False, "twist": None, "restore_bit_exact": exact,
                "why": f"{READBACK_KEY}.muscles lacks a numeric value for {missing}"}
    if exact is not True:
        return {"ok": False, "twist": None, "restore_bit_exact": exact,
                "why": (f"{READBACK_KEY}.restore.bit_exact is {exact!r}, not true: the "
                        "live transforms were not proved restored after the "
                        "readback, so the scene every later measurement read is "
                        "not known to be the imported bind")}
    return {"ok": True, "twist": {m: float(muscles[m]) for m in TWIST_MUSCLES},
            "restore_bit_exact": True, "why": "measured"}


def provenance(report: dict) -> dict:
    """What `rigpose_facts` files beside the rest facts: the mode the
    skeleton was built with and that rig_pose is not a reading of it."""
    summary = read_block(report)
    return {
        "mode": summary["mode"],
        "present": summary["present"],
        "applied": summary["applied"],
        "note": ("rig_pose is measured on the LIVE scene transforms (the "
                 "imported bind); the HumanDescription.skeleton reference is "
                 "reported under humanoid_reference and, in a computed mode, is "
                 "a different pose. The gated rest facts "
                 "(rest_worst_from_horizontal_deg, rest_twist_consumed_fraction) "
                 "read the SUPPLIED REFERENCE: the live bind only in modelled "
                 "mode, where the two are the same pose; the bind's own "
                 "readings are filed as bind_* diagnostics and gated by "
                 "nothing."),
    }


def reference_hinge_block(hinge: dict) -> dict:
    """`rig.humanoid_reference_hinge` from a process record's `hinge` block
    (armprocess `af-arm-hinge/1`): each side's AUTHORED hinge mapped by the
    record's DECLARED frame (`frame.authored_to_unity`) into the avatar-root
    Unity frame the bridge reads. The frame is the record's, never assumed here;
    a malformed map or hinge raises."""
    from factory.motion import achieved
    matrix = achieved.hinge_frame_matrix(hinge)
    out = {}
    for side in SIDES:
        v = ((hinge.get("sides") or {}).get(side) or {}).get("hinge")
        if not (isinstance(v, list) and len(v) == 3):
            raise HumanoidReferenceError(f"hinge.sides.{side}.hinge missing")
        u = [sum(matrix[i][j] * float(v[j]) for j in range(3)) for i in range(3)]
        n = math.sqrt(sum(x * x for x in u))
        if not n > 1e-9:
            raise HumanoidReferenceError(f"hinge.sides.{side}.hinge has no direction")
        out[side] = [round(x / n, 9) for x in u]
    return out
