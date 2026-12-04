"""Pose sweeps: what is measured, and what the measurements mean.

WHY THE MATHS IS HERE AND NOT IN THE BLENDER SCRIPT. A rule that only
exists inside a 3D application is a rule nobody can test. The Blender
harness in `blender_scripts/authoring/motion/` poses the rig and reads
numbers off it; everything that turns those numbers into a verdict
lives here, as pure functions over dicts, so the unit suite exercises
every branch in milliseconds.

WHAT A SWEEP IS. One named pose or graded motion, sampled per side and
per digit, with the measurements taken at each sample. The motion
contract lists which sweeps must run; a sweep that did not run is
never a pass, and the certificate records each one's report hash so
"it ran" is checkable rather than asserted.

FOUR MEASUREMENTS THAT EXIST BECAUSE SOMETHING WAS GOT WRONG.

  * ELBOW BEND IS A SIGN, NOT A MAGNITUDE. An elbow that bends
    backwards is a category error, not a large number, and a
    tolerance on |angle| cannot see it. So the sweep records the
    direction against the axis the anatomy contract declares, and the
    gate is on how far the WRONG way it went.

  * THE RETURN LEG. A graded curl runs rest -> 25 -> 50 -> 75 -> full
    -> 75 -> 50 -> 25 -> rest. Going out only would miss deformation
    that does not restore, which is a real defect and an invisible one
    in any still frame at full curl.

  * REST TWIST IS CONSUMED BUDGET. Unity takes the supplied rest pose
    as its muscle reference, so twist already spent at rest is twist
    no animation can use. The published rig had spent 0.5268 of it.

  * SYMMETRY IS MEASURED UNDER LOAD, not only at rest. The rest-pose
    mirror check has always passed at 0.00000 on this rig, which is
    what proved the asymmetric spike could not be the skeleton. It
    proves nothing about what happens when the arms move.
"""
from __future__ import annotations

import hashlib
import json
import math

#: The canonical sweep ids. A motion contract may require any of them;
#: it may also require one not on this list, and the certificate will
#: then say that sweep never ran rather than silently ignoring it.
ARM_SWEEPS = (
    "arm.rest", "arm.tpose", "arm.forward", "arm.lateral",
    "arm.overhead", "arm.cross_body",
    "arm.elbow_15", "arm.elbow_45", "arm.elbow_90", "arm.elbow_135",
    "arm.pronation", "arm.supination",
)
WRIST_SWEEPS = ("wrist.flex", "wrist.extend", "wrist.lateral",
                "wrist.rotate")
#: `hand.opposition` is the pinch / grip / object-hold probe set. It
#: was a sweep id the board renderer already used and nothing
#: measured: the pinch was rendered to twenty-seven PNGs and never
#: scored, which is how a hand that folds through itself at that exact
#: pose reached a certificate with every gate green.
HAND_SWEEPS = ("hand.curl_graded", "hand.gestures",
               "hand.opposition", "hand.individual_curls")
UNITY_SWEEPS = ("unity.humanoid_sweep", "unity.reach_parity")
#: Not a POSE sweep. The eyes are measured at rest and against the
#: descriptor's own gaze limits, because VRChat's Eye Look rotates
#: FROM the rest pose and does not correct it -- so the worst gaze an
#: avatar can strike is a property of the rest divergence and the
#: published limits together, and neither of them is a pose this
#: harness gets to choose.
EYE_SWEEPS = ("eye.rest_and_limits",)

ALL_SWEEPS = (ARM_SWEEPS + WRIST_SWEEPS + HAND_SWEEPS + EYE_SWEEPS
              + UNITY_SWEEPS)

#: The graded curl, both legs. The return leg is what catches
#: deformation that does not restore.
CURL_GRADES_OUT = (0.0, 0.25, 0.50, 0.75, 1.0)
CURL_GRADES_BACK = (0.75, 0.50, 0.25, 0.0)

#: VRChat's eight gesture poses, which `c4_hand_pose_probe` already
#: drives. Named here so the contract can require them by name.
VRCHAT_GESTURES = ("neutral", "fist", "open", "point", "peace",
                   "rock_n_roll", "gun", "thumbs_up")


def canonical(data) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def report_digest(report) -> str:
    """The hash a certificate records so "this sweep ran" is
    checkable. Over the canonical form, so incidental formatting
    cannot move it."""
    return hashlib.sha256(canonical(report).encode("utf-8")).hexdigest()


def _distance(a, b) -> float:
    return math.sqrt(sum((float(x) - float(y)) ** 2
                         for x, y in zip(a, b)))


def _mirror(point, axis_index: int):
    out = [float(v) for v in point]
    out[axis_index] = -out[axis_index]
    return out


# --------------------------------------------------------------------
# Posing the second side: the mirror, DERIVED from the rest skeleton
# --------------------------------------------------------------------
#
# WHY THIS EXISTS. `arm_sweep` posed both sides by rotating the same
# LOCAL axis by the same angle, and then measured how far the two
# wrists were from being mirror images. On this rig that reported
# 862.167mm and 832.789mm at `arm.overhead` and `arm.cross_body` --
# and 0.000mm at every other pose, including the rest pose, on a
# skeleton whose two chains mirror to five decimal places.
#
# The rig was not asymmetric. The POSE was. A rotation is a
# PSEUDOVECTOR: reflecting a rotation R across a plane with matrix M
# gives M R M, which is a rotation about the axis M·a by the angle
# MINUS theta. So the mirror of "+90 degrees about local Z" is "-90
# degrees about local Z", and driving both sides with +90 swings one
# arm forward and the other back. Fourteen poses hid it because they
# turn about an axis whose mirror image happens to come back with the
# sign already flipped, or because they turn a bone about its own
# length and move no endpoint at all.
#
# DERIVED, NEVER CALIBRATED. The correspondence is computed from the
# two bones' REST matrices and nothing else. Fitting the sign to
# whatever makes the two wrists agree would make `sweep_symmetry`
# measure its own calibration; taking it from the rest skeleton leaves
# the gate free to find a chain that stops mirroring under load.

def _inverse3(matrix):
    """The inverse of a 3x3, as nested lists. General rather than a
    transpose: a bone matrix is orthonormal in every rig anyone should
    ship, and assuming it silently returns nonsense in one that is
    not."""
    (a, b, c), (d, e, f), (g, h, i) = matrix
    cof = [[e * i - f * h, c * h - b * i, b * f - c * e],
           [f * g - d * i, a * i - c * g, c * d - a * f],
           [d * h - e * g, b * g - a * h, a * e - b * d]]
    det = a * cof[0][0] + b * cof[1][0] + c * cof[2][0]
    if abs(det) < 1e-12:
        return None
    return [[value / det for value in row] for row in cof]


def _matmul3(left, right):
    return [[sum(left[row][k] * right[k][col] for k in range(3))
             for col in range(3)] for row in range(3)]


def mirror_correspondence(left_rest, right_rest, mirror_axis=0):
    """How a LEFT-local rotation axis appears in RIGHT-local space.

    `left_rest` and `right_rest` are the two bones' rest matrices in
    ARMATURE space, as 3x3 nested lists. Returns the 3x3 matrix
    ``C = right^-1 . M . left``, whose column k is the mirror of the
    left bone's local axis k expressed in the right bone's local
    frame, or None when the matrices are not invertible.

    On a cleanly mirrored rig C is diagonal with entries of magnitude
    1; anything else is a rig whose two chains are built differently,
    and `mirror_pose` will still produce the correct geometric mirror
    for it.
    """
    reflect = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    reflect[mirror_axis][mirror_axis] = -1.0
    inverse = _inverse3([[float(value) for value in row]
                         for row in right_rest])
    if inverse is None:
        return None
    return _matmul3(inverse, _matmul3(
        reflect, [[float(value) for value in row]
                  for row in left_rest]))


def mirror_pose(left_rest, right_rest, axis_index, degrees,
                mirror_axis=0):
    """The mirror of one authored rotation, for the opposite side.

    Returns ``(axis vector in right-local coords, degrees)``. The
    angle comes back NEGATED because a rotation reflects to a rotation
    about the reflected axis by the opposite angle; the axis vector
    carries its own sign, so the caller applies both verbatim and does
    no sign reasoning of its own.
    """
    correspondence = mirror_correspondence(left_rest, right_rest,
                                           mirror_axis)
    if correspondence is None:
        return None
    axis = [correspondence[row][axis_index] for row in range(3)]
    return axis, -float(degrees)


def is_cleanly_mirrored(correspondence, tolerance=1e-4) -> bool:
    """Is this correspondence diagonal with unit entries?

    Recorded as a FACT rather than enforced. A rig that is not
    cleanly mirrored still gets a correct mirrored pose; what it does
    not get is the reassurance that its two chains were built the same
    way, and the report says so instead of implying it.
    """
    if correspondence is None:
        return False
    for row in range(3):
        for col in range(3):
            want = 1.0 if row == col else 0.0
            if abs(abs(correspondence[row][col]) - want) > tolerance:
                return False
    return True


# --------------------------------------------------------------------
# Arms
# --------------------------------------------------------------------

def analyse_arm_sweep(samples, side_axis_index: int = 0,
                      eye_height_m=None, crown_m=None) -> dict:
    """Facts about the arms, from every arm-sweep sample.

    `samples` are dicts with at least `pose`, `side`, `wrist`, and
    whichever of the optional measurements the harness took. A missing
    measurement produces a MISSING fact -- never a zero -- so the gate
    that reads it reports UNMEASURED rather than passing on a default.
    """
    facts = {}
    poses = sorted({str(s["pose"]) for s in samples})
    facts["poses_measured"] = poses
    facts["sample_count"] = len(samples)

    # -- elbow direction: a SIGN, and how far the wrong way ----------
    backward = [s for s in samples
                if s.get("elbow_bend_sign") is not None
                and float(s["elbow_bend_sign"]) < 0]
    if any(s.get("elbow_bend_sign") is not None for s in samples):
        # FULL PRECISION: this is the gate's computational value. Rounding it to 5 dp turned a true -2e-6 degree reverse (sign -1, above the sign epsilon) into
        # 0.0 and a false green. Samples that were rounded when recorded (the legacy mode) pass through unchanged; presentation rounding belongs to reports.
        facts["worst_backward_elbow_deg"] = max(
            [abs(float(s.get("elbow_bend_deg") or 0.0))
             for s in backward] or [0.0])
        facts["backward_elbow_poses"] = sorted(
            {f"{s['pose']}:{s['side']}" for s in backward})

    # -- twist consumed, at rest and at worst ------------------------
    twists = [(s, float(s["twist_fraction"])) for s in samples
              if s.get("twist_fraction") is not None]
    if twists:
        rest = [value for sample, value in twists
                if sample["pose"] in ("arm.rest", "arm.tpose")]
        if rest:
            facts["rest_twist_consumed_fraction"] = round(
                max(abs(v) for v in rest), 5)
        facts["worst_twist_consumed_fraction"] = round(
            max(abs(v) for _, v in twists), 5)

    # -- symmetry UNDER LOAD ------------------------------------------
    mirror_worst = _mirror_worst(samples, side_axis_index)
    if mirror_worst is not None:
        facts["sweep_mirror_worst_mm"] = round(mirror_worst, 5)

    # -- deformation ---------------------------------------------------
    stretches = [float(s["worst_edge_stretch"]) for s in samples
                 if s.get("worst_edge_stretch") is not None]
    if stretches:
        facts["worst_edge_stretch"] = round(max(stretches), 5)
    spikes = [float(s["worst_displacement_mm"]) for s in samples
              if s.get("worst_displacement_mm") is not None]
    if spikes:
        facts["worst_posed_displacement_mm"] = round(max(spikes), 5)

    # -- chain integrity -----------------------------------------------
    intact = [s for s in samples if s.get("chain_intact") is not None]
    if intact:
        facts["chain_breaks"] = sum(
            1 for s in intact if not s["chain_intact"])

    # -- reach, per DIRECTION, never pooled ---------------------------
    reach = directional_reach(samples, eye_height_m, side_axis_index,
                              crown_m)
    if reach:
        facts["reach"] = reach
    return facts


def _mirror_worst(samples, axis_index: int):
    """Worst distance between a pose's left endpoint and the mirror of
    its right one. Compared PER POSE: mirroring across the whole sweep
    would let a left forward reach be scored against a right overhead
    one."""
    by_key = {}
    for sample in samples:
        wrist = sample.get("wrist")
        if wrist is None or sample.get("side") is None:
            continue
        by_key.setdefault(str(sample["pose"]), {})[
            str(sample["side"])] = wrist
    worst = None
    for _, sides in by_key.items():
        if len(sides) != 2:
            continue
        (left, right) = [sides[name] for name in sorted(sides)]
        delta = _distance(left, _mirror(right, axis_index)) * 1000.0
        worst = delta if worst is None else max(worst, delta)
    return worst


#: Which sweep answers which direction. Scored SEPARATELY and never
#: pooled: a pooled reach score is exactly how 25%-wide shoulders hid
#: a short arm chain.
DIRECTION_SWEEPS = {
    "lateral": "arm.lateral",
    "forward": "arm.forward",
    "overhead": "arm.overhead",
    "cross_body": "arm.cross_body",
    "to_chest": "arm.elbow_135",
}


def minimum_reach(upper_mm, lower_mm, eye_height_m=None) -> dict:
    """How close a two-bone chain can bring its wrist to its shoulder.

    THIS IS GEOMETRY, NOT A POSE. A two-bone IK chain folded as far as
    it goes leaves |upper - lower| between its ends, and no amount of
    further flexion closes that gap -- it is the minimum reach the
    solver has to live with, and it is what the `to_chest`
    requirement is DERIVED from in both body profiles: "0.15 of the
    chain ... the avatar's two segments differ by 0.18775 of the
    chain, so its wrist stops 81.2mm out".

    WHAT IT REPLACES. `DIRECTION_SWEEPS` mapped `to_chest` to
    `arm.elbow_135` and took the wrist there -- 154.586mm on this rig,
    against the 81.174mm the segment lengths actually allow. The two
    numbers answer different questions: one is where the wrist got to
    at the deepest pose the sweep happens to strike, the other is
    where it can never get past. Scored against a requirement derived
    from the second, the first is not a stricter reading or a looser
    one, it is the wrong measurement -- and it moves when somebody
    adds a pose to the table.
    """
    if not upper_mm or not lower_mm:
        return {}
    floor_m = abs(float(upper_mm) - float(lower_mm)) / 1000.0
    row = {"pose": "geometry", "achieved_m": round(floor_m, 6),
           "datum_shoulder_m": round(floor_m, 6),
           "why": "|upper - lower|: the gap a folded two-bone chain "
                  "cannot close, which is what the requirement is "
                  "derived from"}
    if eye_height_m:
        row["over_eye_height"] = round(floor_m / float(eye_height_m), 5)
    return row


def directional_reach(samples, eye_height_m=None,
                      side_axis_index=0, crown_m=None) -> dict:
    """How far the wrist actually gets, per direction.

    NORMALISED AGAINST EYE HEIGHT, because that is what VRChat scales
    an avatar on. Skeleton height is carried alongside for diagnosis
    but is not the denominator: the viewpoint is what the platform
    uses, so the viewpoint is what reach has to be expressed against.

    MEASURED FROM BOTH DATUMS, because the conventions differ and
    converting between them silently adds half a shoulder width.
    Lateral reach is conventionally measured from the MIDLINE and
    forward reach from the SHOULDER, so both are recorded and the body
    profile says which one its requirement means. The midline is taken
    as the mean of the two shoulders, which is what the avatar
    actually has rather than an assumed x = 0 -- a rig authored off
    origin would otherwise read as reaching further on one side.

    THE WORST SIDE IS THE ACHIEVED FIGURE. A requirement is a promise
    about BOTH arms, and this used to score the better one: on arm-v4
    the Left chain is 2.4mm shorter than the Right and the cell read
    the Right. The better side stays visible under `best_side_*` and
    every side is under `per_side`, so nothing is hidden -- but the
    number a gate compares is the one the weaker arm can actually
    deliver.
    """
    out = {}
    centre = _midline(samples, side_axis_index)
    for direction, pose in DIRECTION_SWEEPS.items():
        rows = [s for s in samples if s.get("pose") == pose
                and s.get("shoulder") is not None
                and s.get("wrist") is not None]
        if not rows:
            continue
        per_side = {}
        for s in rows:
            entry = {"achieved_m": round(
                _distance(s["shoulder"], s["wrist"]), 6)}
            if centre is not None:
                entry["from_centre_m"] = round(abs(
                    float(s["wrist"][side_axis_index]) - centre), 6)
            entry["wrist_z_m"] = round(float(s["wrist"][2]), 6)
            tip = s.get("digit_tip")
            if tip is not None:
                entry["tip_achieved_m"] = round(
                    _distance(s["shoulder"], tip), 6)
                entry["tip_z_m"] = round(float(tip[2]), 6)
                if centre is not None:
                    entry["tip_from_centre_m"] = round(abs(
                        float(tip[side_axis_index]) - centre), 6)
            per_side[str(s.get("side"))] = entry
        worst = min(e["achieved_m"] for e in per_side.values())
        best = max(e["achieved_m"] for e in per_side.values())
        row = {"pose": pose, "achieved_m": round(worst, 6),
               "datum_shoulder_m": round(worst, 6),
               "best_side_shoulder_m": round(best, 6),
               "basis": "worst_side", "per_side": per_side}
        if centre is not None:
            from_centre = min(e["from_centre_m"]
                              for e in per_side.values())
            row["from_centre_m"] = round(from_centre, 6)
            if eye_height_m:
                row["from_centre_over_eye_height"] = round(
                    from_centre / float(eye_height_m), 5)
        if eye_height_m:
            row["over_eye_height"] = round(
                worst / float(eye_height_m), 5)
        if crown_m:
            row["over_crown"] = round(worst / float(crown_m), 5)
            if centre is not None:
                row["from_centre_over_crown"] = round(
                    row["from_centre_m"] / float(crown_m), 5)
        tips = [e for e in per_side.values() if "tip_achieved_m" in e]
        if tips and len(tips) == len(per_side):
            row["tip_achieved_m"] = round(
                min(e["tip_achieved_m"] for e in tips), 6)
            if eye_height_m:
                row["tip_over_eye_height"] = round(
                    row["tip_achieved_m"] / float(eye_height_m), 5)
            if crown_m:
                row["tip_over_crown"] = round(
                    row["tip_achieved_m"] / float(crown_m), 5)
            tip_centre = [e["tip_from_centre_m"] for e in tips
                          if "tip_from_centre_m" in e]
            if tip_centre and len(tip_centre) == len(tips):
                row["tip_from_centre_m"] = round(min(tip_centre), 6)
                if eye_height_m:
                    row["tip_from_centre_over_eye_height"] = round(
                        row["tip_from_centre_m"] / float(eye_height_m),
                        5)
        out[direction] = row
    return out


def _midline(samples, side_axis_index: int):
    """The avatar's own midline, from its two shoulders.

    Not an assumed x = 0: a rig authored off origin would read as
    reaching further on one side than the other, and the asymmetry
    would be entirely in the datum.
    """
    by_side = {}
    for sample in samples:
        shoulder = sample.get("shoulder")
        side = sample.get("side")
        if shoulder is None or side is None:
            continue
        by_side.setdefault(str(side), []).append(
            float(shoulder[side_axis_index]))
    if len(by_side) < 2:
        return None
    means = [sum(values) / len(values) for values in by_side.values()]
    return sum(means) / len(means)


# --------------------------------------------------------------------
# True arm poses, and reach to concrete targets
# --------------------------------------------------------------------

class SweepConfigError(ValueError):
    """The sweep was asked to run on a configuration that does not
    describe one candidate. Always fatal; never defaulted around."""


#: The directions the aimed arm poses point the WHOLE straight chain in.
#: Declared as data, in the character's own frame, so the pose table is
#: a list of names and the geometry lives in one tested place.
#:
#:   lateral     horizontal, straight out to the arm's own side (T-pose)
#:   forward     horizontal, along the character's forward axis
#:   overhead    vertical, along the up axis
#:   cross_body  horizontal, toward the OPPOSITE shoulder
AIM_DIRECTIONS = ("lateral", "forward", "overhead", "cross_body")

#: Which sweep aims where. `arm.tpose` and `arm.lateral` are the same
#: geometry on purpose: a T-pose IS both arms straight out level, and
#: the two ids exist because the contract names both.
AIM_POSES = {
    "arm.tpose": "lateral",
    "arm.lateral": "lateral",
    "arm.forward": "forward",
    "arm.overhead": "overhead",
    "arm.cross_body": "cross_body",
}


def _unit(vector):
    length = math.sqrt(sum(float(v) * float(v) for v in vector))
    if length == 0.0:
        raise SweepConfigError("cannot normalise a zero vector")
    return [float(v) / length for v in vector]


def _sub(a, b):
    return [float(x) - float(y) for x, y in zip(a, b)]


def _add(a, b):
    return [float(x) + float(y) for x, y in zip(a, b)]


def _scale(a, k):
    return [float(x) * k for x in a]


def _dot(a, b):
    return sum(float(x) * float(y) for x, y in zip(a, b))


def axis_vector(token) -> list:
    """`"-Y"` -> [0, -1, 0]. The anatomy contract writes forward and up
    this way; a token that is not one of them is a contract error."""
    text = str(token or "").strip().upper()
    sign = -1.0 if text.startswith("-") else 1.0
    name = text.lstrip("+-")
    if name not in ("X", "Y", "Z"):
        raise SweepConfigError(
            f"{token!r} is not an axis token (+/-X, +/-Y, +/-Z)")
    vector = [0.0, 0.0, 0.0]
    vector["XYZ".index(name)] = sign
    return vector


def side_signs(shoulders, side_axis_index: int) -> dict:
    """+1 / -1 per side, MEASURED from where the shoulders are.

    Relative to the avatar's own midline (the mean of the shoulders),
    not from a side's name and not from an assumed origin: "Left is +X"
    is a convention this rig happens to follow, and a pose aimed
    outward with the wrong sign puts both arms across the chest and
    reads as a reach failure.
    """
    if len(shoulders) < 2:
        raise SweepConfigError(
            "a side sign needs two shoulders to define a midline")
    centre = sum(float(p[side_axis_index])
                 for p in shoulders.values()) / len(shoulders)
    out = {}
    for side, point in shoulders.items():
        delta = float(point[side_axis_index]) - centre
        if delta == 0.0:
            raise SweepConfigError(
                f"{side} shoulder lies on the midline; it has no outward")
        out[side] = 1.0 if delta > 0 else -1.0
    return out


def aim_direction(name: str, side_sign: float, side_axis_index: int,
                  forward, up) -> list:
    """The unit vector a straight arm points along for an aimed pose."""
    if name not in AIM_DIRECTIONS:
        raise SweepConfigError(
            f"no aimed pose named {name!r}; known: {list(AIM_DIRECTIONS)}")
    outward = [0.0, 0.0, 0.0]
    outward[side_axis_index] = float(side_sign)
    if name == "lateral":
        return outward
    if name == "cross_body":
        return _scale(outward, -1.0)
    if name == "forward":
        return _unit(forward)
    return _unit(up)


def solve_reach(shoulder, target, upper_m, reach_m, pole=None) -> dict:
    """Two-segment reach of a POINT, analytically, gap included.

    `upper_m` is shoulder->elbow, `reach_m` is elbow->the thing that
    must touch (the wrist for a wrist reach, the fingertip when the
    hand is held straight with the forearm). The elbow sits on the
    circle the law of cosines leaves, on the side of `pole`. The
    returned `gap_m` is 0.0 when reachable, otherwise how far short
    (too far) or how far inside the fold (too near) the end stays.

    The gap depends only on distances, never on the pole, so the choice
    of pole cannot help or hurt a verdict: it only decides where the
    elbow goes.
    """
    a, b = float(upper_m), float(reach_m)
    to_target = _sub(target, shoulder)
    d = math.sqrt(_dot(to_target, to_target))
    if d == 0.0:
        raise SweepConfigError("the target is at the shoulder joint")
    u = _scale(to_target, 1.0 / d)
    lo, hi = abs(a - b), a + b
    if d >= hi:
        elbow = _add(shoulder, _scale(u, a))
        end = _add(shoulder, _scale(u, hi))
        return {"elbow": elbow, "end": end, "gap_m": d - hi,
                "reachable": d == hi, "why": "beyond straight reach",
                "distance_m": d, "range_m": [lo, hi]}
    if d <= lo:
        # Folded flat: the end cannot come nearer than |a - b|.
        sign = 1.0 if a >= b else -1.0
        elbow = _add(shoulder, _scale(u, a * sign))
        end = _add(elbow, _scale(u, -b * sign))
        return {"elbow": elbow, "end": end, "gap_m": lo - d,
                "reachable": lo - d == 0.0,
                "why": "inside the minimum fold",
                "distance_m": d, "range_m": [lo, hi]}
    cos_alpha = (a * a + d * d - b * b) / (2.0 * a * d)
    cos_alpha = max(-1.0, min(1.0, cos_alpha))
    sin_alpha = math.sqrt(max(0.0, 1.0 - cos_alpha * cos_alpha))
    pole = list(pole) if pole is not None else [0.0, 0.0, -1.0]
    perp = _sub(pole, _scale(u, _dot(pole, u)))
    if math.sqrt(_dot(perp, perp)) < 1e-9:
        perp = _sub([1.0, 0.0, 0.0], _scale(u, u[0]))
        if math.sqrt(_dot(perp, perp)) < 1e-9:
            perp = _sub([0.0, 1.0, 0.0], _scale(u, u[1]))
    p = _unit(perp)
    elbow = _add(shoulder, _scale(
        _add(_scale(u, cos_alpha), _scale(p, sin_alpha)), a))
    return {"elbow": elbow, "end": list(target), "gap_m": 0.0,
            "reachable": True, "why": "within the annulus",
            "distance_m": d, "range_m": [lo, hi]}


def target_row(target_name, point, shoulder, wrist, tip, reference_m,
               planned_gap_m=None, eye_height_m=None, crown_m=None,
               mode=None) -> dict:
    """One posed measurement against one target, in metres and as a
    fraction of the avatar's own heights. `wrist` and `tip` are where
    the POSED bones actually are -- not where the solver meant them to
    be -- so the gap is measured, never planned."""
    row = {
        "target": target_name, "mode": mode,
        "point_m": [round(float(v), 6) for v in point],
        "distance_from_shoulder_m": round(_distance(shoulder, point), 6),
        "wrist_gap_m": round(_distance(wrist, point), 6),
        "chain_reference_m": round(float(reference_m), 6),
    }
    if tip is not None:
        row["tip_gap_m"] = round(_distance(tip, point), 6)
    if planned_gap_m is not None:
        row["planned_gap_m"] = round(float(planned_gap_m), 6)
    if eye_height_m:
        row["distance_over_eye_height"] = round(
            row["distance_from_shoulder_m"] / float(eye_height_m), 5)
        row["wrist_gap_over_eye_height"] = round(
            row["wrist_gap_m"] / float(eye_height_m), 5)
        if "tip_gap_m" in row:
            row["tip_gap_over_eye_height"] = round(
                row["tip_gap_m"] / float(eye_height_m), 5)
    if crown_m:
        row["distance_over_crown"] = round(
            row["distance_from_shoulder_m"] / float(crown_m), 5)
        if "tip_gap_m" in row:
            row["tip_gap_over_crown"] = round(
                row["tip_gap_m"] / float(crown_m), 5)
    return row


#: A target is a BONE-CENTRE landmark, not a surface, so touching it is
#: reported as a gap in millimetres and `reached` only says the gap is
#: inside this contact tolerance. It is a reporting threshold of the
#: harness, not a gate and not a requirement.
TARGET_CONTACT_MM = 10.0


def analyse_targets(rows) -> dict:
    """Reach to concrete runtime targets, per target, mode and side.

    `rows` are `target_row` dicts each carrying `side` and `mode`.
    Nothing is pooled: a mode reaches a target only if BOTH sides do,
    and the WORST side's gap is the figure reported.
    """
    grouped = {}
    for row in rows:
        grouped.setdefault(row["target"], {}).setdefault(
            row.get("mode") or "wrist", {})[row["side"]] = row
    out = {}
    for name, modes in sorted(grouped.items()):
        entry = {"contact_tolerance_mm": TARGET_CONTACT_MM, "modes": {}}
        for mode, sides in sorted(modes.items()):
            key = "tip_gap_m" if mode == "tip" else "wrist_gap_m"
            gaps = [row.get(key, row["wrist_gap_m"])
                    for row in sides.values()]
            worst_mm = max(gaps) * 1000.0
            entry["modes"][mode] = {
                "sides": {side: sides[side] for side in sorted(sides)},
                "worst_gap_mm": round(worst_mm, 3),
                "reached_on_all_sides": worst_mm <= TARGET_CONTACT_MM,
                "sides_measured": sorted(sides)}
        out[name] = entry
    return out


# --------------------------------------------------------------------
# One candidate, one configuration
# --------------------------------------------------------------------

def check_sweep_identity(manifest: dict, lineage: str,
                         anatomy_avatar: str, anatomy_path=None,
                         anatomy_contract=None,
                         declared_anatomy_path=None) -> dict:
    """Refuse a sweep whose pieces do not describe ONE candidate.

    Three things travel separately and must agree, because the launcher
    used to hand the anatomy's avatar id to everything and the eye sweep
    then read the ANATOMY AVATAR'S manifest as though it were the
    candidate's:

      * the CANDIDATE MANIFEST's own `avatar.id` must be the lineage;
      * the ANATOMY CONTRACT loaded must be the one the manifest
        DECLARES under `rig.anatomy_contract` (when it declares one);
      * that contract's own `avatar_id` must be the anatomy avatar the
        sweep was told to use.

    Returns what was checked; raises `SweepConfigError` on the first
    disagreement, naming both sides.
    """
    manifest_id = ((manifest or {}).get("avatar") or {}).get("id")
    if manifest_id != lineage:
        raise SweepConfigError(
            f"REFUSED: the candidate manifest declares avatar.id "
            f"{manifest_id!r} but this run is for lineage {lineage!r}. "
            f"Measuring one lineage against another's descriptor would "
            f"stamp the wrong eye_look on the evidence.")
    declared = declared_anatomy_path or (
        ((manifest or {}).get("rig") or {}).get("anatomy_contract"))
    if declared and anatomy_path is not None:
        want = str(declared).replace("\\", "/").rstrip("/")
        have = str(anatomy_path).replace("\\", "/")
        if not (have == want or have.endswith("/" + want)):
            raise SweepConfigError(
                f"REFUSED: the manifest declares anatomy contract "
                f"{declared!r} but the sweep loaded {str(anatomy_path)!r}. "
                f"The anatomy must be the declared one.")
    if anatomy_contract is not None:
        contract_avatar = anatomy_contract.get("avatar_id")
        if contract_avatar != anatomy_avatar:
            raise SweepConfigError(
                f"REFUSED: the anatomy contract belongs to "
                f"{contract_avatar!r}, not to {anatomy_avatar!r}.")
    return {"lineage": lineage, "manifest_avatar_id": manifest_id,
            "anatomy_avatar": anatomy_avatar,
            "declared_anatomy_contract": declared,
            "anatomy_path": str(anatomy_path) if anatomy_path else None}


def descriptor_from_manifest(manifest: dict, platform="pc") -> dict:
    """The descriptor of THIS manifest, for THIS platform: the top level
    with the `platform_builds.<platform>.descriptor` override merged in,
    one level deep."""
    builds = (manifest or {}).get("platform_builds") or {}
    override = builds.get(platform) or {}
    descriptor = dict((manifest or {}).get("descriptor") or {})
    for key, value in (override.get("descriptor") or {}).items():
        if isinstance(value, dict) and isinstance(
                descriptor.get(key), dict):
            merged = dict(descriptor[key])
            merged.update(value)
            descriptor[key] = merged
        else:
            descriptor[key] = value
    return descriptor


#: WHICH EYE GATES READ THE DESCRIPTOR, traced through
#: `analyse_eye_survey` and `c6_eye_probe.survey` (2026-09-29):
#:
#:   independent of eye_look.limits:
#:     eye_rest_divergence   bone aim at rest            (rest_gaze)
#:     eye_recession         ray cast, eyeball vs aperture
#:     eye_pivot_on_centre   bone head vs eyeball centroid
#:     eye_symmetry          bone heads and rest angles
#:   depend on the limits, and only through them:
#:     eye_worst_gaze        rest_outward + limits.outer
#:     eye_convergence       rest_outward - limits.inner
#:     lid_follow            shape travel / (r * sin(limits.up|down)),
#:                           over the shapes the descriptor names
#:
#: The four geometry gates measure the ARTEFACT and are unaffected by
#: whether Eye Look ships; they are never reported as descriptor
#: dependent.
EYE_GATES_DESCRIPTOR_INDEPENDENT = (
    "eye_rest_divergence", "eye_recession", "eye_pivot_on_centre",
    "eye_symmetry")
EYE_GATES_DESCRIPTOR_LIMITS = (
    "eye_worst_gaze", "eye_convergence", "lid_follow")
#: fact key -> the gate that reads it, for the limit-dependent facts.
EYE_LIMIT_FACTS = {
    "worst_outward_deg": "eye_worst_gaze",
    "inner_gaze_deg": "eye_convergence",
    "min_lid_follow_fraction": "lid_follow",
}


def eye_plan(descriptor: dict, fallback_shell=None) -> dict:
    """What the eye sweep may measure, from THE CANDIDATE'S descriptor.

    * enabled with limits  -> every eye fact.
    * enabled WITHOUT limits -> refused; the survey's own default is a
      DIFFERENT avatar's limits, and falling back to it is how a wrong
      configuration stays green.
    * disabled (or no eye_look block) -> the geometry facts are measured
      and the limit-dependent facts are withheld. Nothing is invented
      for them and no gate is declared not-applicable here: that is the
      contract's decision, and this only says what was and was not
      measurable.
    """
    eye_look = (descriptor or {}).get("eye_look") or {}
    enabled = bool(eye_look.get("enabled"))
    limits = eye_look.get("limits")
    shell = eye_look.get("eyelids_mesh")
    source = "descriptor.eye_look.eyelids_mesh" if shell else None
    if not shell:
        lip = ((descriptor or {}).get("lip_sync") or {}).get("mesh")
        if lip:
            shell, source = lip, "descriptor.lip_sync.mesh"
    if not shell and fallback_shell:
        shell, source = fallback_shell, "body mesh of the measured blend"
    if enabled:
        needed = ("up", "down", "inner", "outer")
        if not isinstance(limits, dict) or any(
                limits.get(key) is None for key in needed):
            raise SweepConfigError(
                "REFUSED: eye_look is enabled but declares no complete "
                f"limits {list(needed)}; refusing to borrow another "
                "avatar's.")
    return {"enabled": enabled,
            "limits": dict(limits) if enabled else None,
            "shell": shell, "shell_source": source,
            "withheld_gates": [] if enabled
            else list(EYE_GATES_DESCRIPTOR_LIMITS)}


def withhold_limit_facts(facts: dict, plan: dict) -> dict:
    """Drop the facts that only mean something under shipped limits,
    and say so. A no-op when eye look is enabled."""
    if plan["enabled"]:
        return facts
    kept = {k: v for k, v in facts.items() if k not in EYE_LIMIT_FACTS}
    kept["limit_dependent_facts_withheld"] = {
        fact: gate for fact, gate in EYE_LIMIT_FACTS.items()
        if fact in facts}
    kept["withheld_why"] = (
        "the candidate's descriptor ships eye_look enabled=false, so "
        "there are no gaze limits to add to the rest divergence and no "
        "descriptor-driven lid shapes; these gates report UNMEASURED. "
        "Whether they are NOT_APPLICABLE for such a candidate is the "
        "motion contract's decision (its `not_applicable` list), not "
        "this harness's.")
    return kept


# --------------------------------------------------------------------
# Hands
# --------------------------------------------------------------------

def analyse_hand_sweep(samples, digits=()) -> dict:
    """Facts about the hands, from every graded and gesture sample.

    `digits` comes from the ANATOMY CONTRACT. Nothing here iterates a
    hardcoded finger list, and a digit the contract does not declare
    is reported as an intruder rather than measured: a sample naming a
    digit that is not in the contract means the harness and the
    contract disagree about the body, and that has to be loud.
    """
    facts = {}
    declared = set(digits)
    # A GESTURE MOVES SEVERAL DIGITS AT ONCE, and a sample can only
    # name one in `digit`. Reading that alone reported this hand's
    # gestures as measuring Thumb, Index and Middle and NOT Little --
    # on a fist, which closes all four. `digits` carries the whole set
    # when a pose drove more than one, so `declared_digits_not_measured`
    # says what it means.
    seen = {str(s["digit"]) for s in samples if s.get("digit")}
    for sample in samples:
        for digit in (sample.get("digits") or ()):
            seen.add(str(digit))
    facts["digits_measured"] = sorted(seen)
    if declared:
        facts["undeclared_digits_measured"] = sorted(seen - declared)
        facts["declared_digits_not_measured"] = sorted(declared - seen)

    hysteresis = curl_hysteresis(samples)
    if hysteresis is not None:
        facts["curl_hysteresis_mm"] = round(hysteresis, 5)

    numeric = {
        "worst_posed_spike_mm": "spike_mm",
        "worst_posed_edge_stretch": "worst_edge_stretch",
        "fist_worst_cross_digit_aspect": "worst_cross_digit_aspect",
        "max_cross_digit_weight": "cross_digit_weight",
        "worst_cross_hand_weight": "cross_hand_weight",
    }
    for fact, key in numeric.items():
        values = [float(s[key]) for s in samples if s.get(key) is not None]
        if values:
            facts[fact] = round(max(values), 5)

    # O5 AND THE GRIP APERTURE COME OUT OF `hand.opposition`, and
    # nowhere else. `hand.py` says of the pinch gap that it "is NOT
    # invented here -- the caller adds it from a pinch sweep", and
    # c17_pinch_sweep's own header records that nothing was that
    # caller. The opposition sweep is, so the fact reaches the
    # certificate instead of reporting UNMEASURED forever.
    minima = {"min_distal_gap_mm": "distal_gap_mm",
              "thumb_pinch_gap_mm": "thumb_pinch_gap_mm",
              "grip_aperture_mm": "grip_aperture_mm",
              "min_normalised_weight_sum": "normalised_weight_sum"}
    for fact, key in minima.items():
        values = [float(s[key]) for s in samples if s.get(key) is not None]
        if values:
            facts[fact] = round(min(values), 5)

    counts = {"unexpected_bridges": "unexpected_bridges",
              "non_manifold_edges": "non_manifold_edges",
              "degenerate_faces": "degenerate_faces",
              # THREE COUNTS, NOT ONE, AND THEY ARE NOT THE SAME
              # QUESTION. `self_intersections` is every crossing the
              # posed hand region makes with itself, the crotch and
              # the knuckle creases included; it is REPORTED and is
              # not a pass mark, because measured on this rig a
              # correct hand makes 21 of them at a fist.
              # `distal_cross_digit_self_intersections` is two
              # DIFFERENT digits occupying the same space ABOVE the
              # crotch, which is the defect and has no benign reading.
              "self_intersections": "self_intersections",
              "cross_digit_self_intersections":
                  "cross_digit_self_intersections",
              "distal_cross_digit_self_intersections":
                  "distal_cross_digit_self_intersections",
              "creased_edges": "creased_edges",
              "collapsed_faces": "collapsed_faces"}
    for fact, key in counts.items():
        values = [int(s[key]) for s in samples if s.get(key) is not None]
        if values:
            facts[fact] = max(values)

    worst = {"worst_distal_cross_digit_overlap_mm":
                 "worst_distal_cross_digit_overlap_mm",
             "worst_self_intersection_overlap_mm":
                 "worst_self_intersection_overlap_mm",
             "worst_crease_growth_deg": "worst_crease_growth_deg"}
    for fact, key in worst.items():
        values = [float(s[key]) for s in samples
                  if s.get(key) is not None]
        if values:
            facts[fact] = round(max(values), 5)

    ratios = {"worst_face_area_ratio": "worst_face_area_ratio"}
    for fact, key in ratios.items():
        values = [float(s[key]) for s in samples
                  if s.get(key) is not None]
        if values:
            facts[fact] = round(min(values), 5)

    # SIGNED, and that sign is the whole measurement. Unsigned, this
    # rig read as webbed at 0.428 when every bridging face is in fact
    # BEHIND the finger roots. Negative is behind the root; positive
    # is up the finger and is a web.
    signed = [float(s["bridge_signed_fraction"]) for s in samples
              if s.get("bridge_signed_fraction") is not None]
    if signed:
        facts["worst_bridge_signed_fraction"] = round(max(signed), 5)
    # THE COUNTED ZERO. A hand with no face bridging two digits has no
    # fraction to report, and `no_webbing` used to be UNMEASURED for
    # exactly that reason -- absence of a bridge read as absence of a
    # measurement. `bridge_faces` (worst over the samples) over
    # `bridge_triangles_measured` (the SMALLEST triangle set any sample
    # scanned) is what the gate reads instead: it passes a zero only
    # when the scan demonstrably covered hand triangles.
    counted = [int(s["bridge_faces"]) for s in samples
               if s.get("bridge_faces") is not None]
    scanned = [int(s["bridge_triangles_measured"]) for s in samples
               if s.get("bridge_triangles_measured") is not None]
    if counted and scanned:
        facts["bridge_faces"] = max(counted)
        facts["bridge_triangles_measured"] = min(scanned)
    return facts


def curl_hysteresis(samples):
    """How far a digit fails to come back.

    The out leg and the return leg are compared AT MATCHING GRADE, per
    digit and per side. A rig whose 50%-curl-going-out and
    50%-curl-coming-back do not agree is a rig that does not restore,
    and no still frame at full curl would show it.
    """
    by_key = {}
    for sample in samples:
        if sample.get("grade") is None or sample.get("leg") is None:
            continue
        position = sample.get("fingertip")
        if position is None:
            continue
        key = (str(sample.get("side")), str(sample.get("digit")),
               round(float(sample["grade"]), 4))
        by_key.setdefault(key, {})[str(sample["leg"])] = position
    worst = None
    for legs in by_key.values():
        if "out" not in legs or "back" not in legs:
            continue
        delta = _distance(legs["out"], legs["back"]) * 1000.0
        worst = delta if worst is None else max(worst, delta)
    return worst


def graded_plan(digits, sides, joints_per_digit=None) -> list:
    """The poses a graded curl sweep must visit, from the contract.

    Out and back, per digit, per side. Nothing here knows how many
    digits a hand has.
    """
    plan = []
    for side in sides:
        for digit in digits:
            for grade in CURL_GRADES_OUT:
                plan.append({"side": side, "digit": digit,
                             "grade": grade, "leg": "out"})
            for grade in CURL_GRADES_BACK:
                plan.append({"side": side, "digit": digit,
                             "grade": grade, "leg": "back"})
    return plan


#: Which digits each VRChat gesture CLOSES, addressed by POSITION in
#: the anatomy contract's declared digit order rather than by name.
#:
#: BY POSITION ON PURPOSE. `c4_hand_pose_probe.POSES` names the four
#: digits Lord Zyvrax happens to have, with a comment saying no pose
#: invents a fifth. That is right about this avatar and useless about
#: the next one: a three-digit clawed hand has no digit called
#: `Little`, and a table keyed on that name would silently drive
#: nothing for half these gestures. What VRChat's gestures actually
#: mean is positional -- a "point" extends the digit next to the
#: thumb, whatever it is called -- so the position is what is
#: recorded here.
#:
#: Index 0 is the thumb-position digit and -1 the outermost. A hand
#: with fewer digits than a gesture names resolves to the digits it
#: has; nothing here invents one, and `gesture_plan` records which
#: digits a gesture could not address.
GESTURE_CLOSED_POSITIONS = {
    "neutral": (),
    "open": (),
    "fist": "ALL",
    "point": ("ALL_EXCEPT", (1,)),
    "peace": ("ALL_EXCEPT", (1, 2)),
    "rock_n_roll": ("ALL_EXCEPT", (1, -1)),
    "gun": ("ALL_EXCEPT", (0, 1)),
    "thumbs_up": ("ALL_EXCEPT", (0,)),
}


def gesture_closed(gesture: str, digits) -> list:
    """Which of THIS hand's digits a gesture closes."""
    digits = list(digits)
    spec = GESTURE_CLOSED_POSITIONS.get(gesture, ())
    if spec == "ALL":
        return list(digits)
    if isinstance(spec, tuple) and spec and spec[0] == "ALL_EXCEPT":
        extended = {index % len(digits) for index in spec[1]
                    if -len(digits) <= index < len(digits)}
        return [digit for position, digit in enumerate(digits)
                if position not in extended]
    return []


def gesture_plan(digits, sides, gestures=VRCHAT_GESTURES) -> list:
    """The eight gestures VRChat drives, per side, from the contract.

    Each row carries the digits it closes AND the ones it leaves
    extended, because a gesture is a statement about both.
    """
    digits = list(digits)
    plan = []
    for side in sides:
        for gesture in gestures:
            closed = gesture_closed(gesture, digits)
            plan.append({"side": side, "gesture": gesture,
                         "closed": closed,
                         "extended": [digit for digit in digits
                                      if digit not in closed]})
    return plan


# --------------------------------------------------------------------
# Viewpoint -- a motion input, not only a placement one
# --------------------------------------------------------------------

#: Wide on purpose. This refuses the IMPOSSIBLE, not the unusual: an
#: eye below the avatar's own root, or above three metres, is not a
#: standing humanoid. `Descriptor.cs` bounds the same range on the
#: Unity side and this is the source-side half of the same rule.
VIEWPOINT_MIN_Y = 0.2
VIEWPOINT_MAX_Y = 3.0


def analyse_viewpoint(value, space, skull_top_m=None) -> dict:
    """What the descriptor's viewpoint means once it is in Unity axes.

    THE DEFECT THIS ENCODES. `view_position` `[0, -0.106327,
    1.613712]` is a perfectly good BLENDER triple and an eye 106mm
    BELOW the avatar root when read as Unity. `Descriptor.cs` converts
    `unity(x, y, z) = blender(x, z, -y)` and the 02:22Z bundle
    predates that conversion. Because VRChat scales a wearer from the
    viewpoint, this is an input to REACH as well as to floor
    placement, which is why it is measured here and not only in the
    placement report.
    """
    facts = {"declared": value is not None,
             "space_declared": bool(space)}
    if value is None or len(value) != 3:
        return facts
    raw = [float(v) for v in value]
    facts["raw"] = raw
    facts["space"] = space
    if space == "unity":
        unity = raw
    elif space == "blender":
        unity = [raw[0], raw[2], -raw[1]]
    else:
        facts["unconverted_eye_height_m"] = round(raw[1], 6)
        return facts
    facts["unity_view_position"] = [round(v, 6) for v in unity]
    facts["eye_height_m"] = round(unity[1], 6)
    facts["plausible"] = bool(
        VIEWPOINT_MIN_Y <= unity[1] <= VIEWPOINT_MAX_Y)
    # What the SAME triple would mean if the space were ignored. This
    # is the number that put the avatar under the floor, and carrying
    # it makes the negative control measurable rather than narrative.
    facts["unconverted_eye_height_m"] = round(raw[1], 6)
    facts["unconverted_plausible"] = bool(
        VIEWPOINT_MIN_Y <= raw[1] <= VIEWPOINT_MAX_Y)
    if skull_top_m:
        facts["eye_over_skull_top"] = round(
            unity[1] / float(skull_top_m), 5)
    return facts


# --------------------------------------------------------------------
# Assembling a sweep report
# --------------------------------------------------------------------

def sweep_report(sweep_id: str, samples, facts=None,
                 measured_by=None) -> dict:
    """One sweep's evidence, in the shape a certificate binds to."""
    report = {
        "schema": "af-motion-sweep/1",
        "sweep": sweep_id,
        "samples": list(samples),
        "sample_count": len(list(samples)),
        "facts": facts or {},
        "measured_by": measured_by,
    }
    report["report_sha256"] = report_digest(
        {key: value for key, value in report.items()
         if key != "report_sha256"})
    return report


def analyse_eye_survey(survey: dict) -> dict:
    """The eight `eyes.*` facts the gates read, from an eye survey.

    THE ARITHMETIC IS HERE and the ray-casting is not, for the same
    reason every other analyser is here: a rule that only exists
    inside a 3D application is a rule nobody can test. The survey is
    the measurement; this is what turns it into the facts a gate can
    read, and it is the same reduction `c9_verify._eye_facts` makes,
    lifted so the motion harness and the correction stage cannot
    drift into reporting two different numbers for one eye.

    A quantity nothing measured comes back ABSENT, never zero. An eye
    with no lid-follow evidence reports no `min_lid_follow_fraction`,
    the gate reports UNMEASURED, and the certificate refuses -- which
    is the true state and not a pass.
    """
    sides = (survey or {}).get("sides") or {}
    envelope = (survey or {}).get("gaze_envelope") or {}
    symmetry = (survey or {}).get("symmetry") or {}

    def collected(rows, *path):
        out = []
        for row in rows:
            node = row
            for key in path:
                node = (node or {}).get(key) if isinstance(node, dict) \
                    else None
            if node is not None:
                out.append(float(node))
        return out

    rest = collected(sides.values(), "rest_gaze", "outward_deg")
    worst_out = collected(envelope.values(),
                          "outward_at_outer_limit_deg")
    inner = collected(envelope.values(), "outward_at_inner_limit_deg")
    recession = collected(sides.values(), "recession_mm")
    # THE BALL'S CENTROID, NOT THE OBJECT'S ORIGIN. Skinning rotates
    # the vertices about the bone; the origin is a transform the
    # exporter folds away, and reading it reported a 0.526mm pivot
    # error on eyeballs whose centres sit exactly on their bones.
    pivot = collected(sides.values(), "eyeball", "centre_off_pivot_mm")

    follow = []
    for row in sides.values():
        for _name, facts in ((row or {}).get("lid_follow") or {}).items():
            if not (facts.get("driven_by_descriptor")
                    and facts.get("present")):
                continue
            value = facts.get("fraction_of_required")
            if value is not None:
                follow.append(float(value))

    facts = {}
    if rest:
        facts["max_rest_outward_deg"] = round(max(rest), 4)
        if len(rest) == 2:
            facts["rest_outward_delta_deg"] = round(
                abs(rest[0] - rest[1]), 5)
    if worst_out:
        facts["worst_outward_deg"] = round(max(worst_out), 4)
    if inner:
        facts["inner_gaze_deg"] = round(max(inner), 4)
    if recession:
        facts["worst_recession_mm"] = round(max(recession), 4)
    if pivot:
        facts["max_pivot_off_centre_mm"] = round(max(pivot), 4)
    if follow:
        facts["min_lid_follow_fraction"] = round(min(follow), 4)
    if symmetry.get("bone_head_mirror_mm") is not None:
        facts["bone_head_mirror_mm"] = symmetry["bone_head_mirror_mm"]
    facts["eyeball_triangles"] = {
        side: ((row or {}).get("eyeball") or {}).get("triangles")
        for side, row in sides.items()}
    facts["sides_measured"] = sorted(sides)
    return facts


def compare_to_reference(artefact: dict, reference: dict) -> dict:
    """What a pipeline PRESERVED, artefact against reference.

    Four of the contract's required gates ask the same question in
    four ways: did whatever produced this artefact keep the digits,
    the protected geometry, the visemes and the topology the master
    had? All four divide by a number that belongs to the MASTER, so
    all four need a reference, and none of them can be answered by
    looking at one file alone.

    THE MASTER IS ITS OWN REFERENCE, and the result says so. Scored
    against itself a master reads 1.0, 1.0, its own viseme count and
    zero new bridges -- true statements, and weak ones. `reference_is`
    travels with them so a reader is never left to assume a master
    self-comparison was a derivative check. What it is NOT is
    UNMEASURED: the counts exist, the division is real, and inventing
    a reason not to do it would leave the same four gates dark on
    every platform derivative too, because this is the only code that
    answers them.

    A digit, a region or a viseme the REFERENCE does not have is not
    scored -- there is nothing to have preserved -- and is listed so
    that a reference and an artefact describing different bodies is
    visible rather than silently favourable.
    """
    artefact = artefact or {}
    reference = reference or {}
    out = {}

    ref_digits = reference.get("digit_vertex_counts") or {}
    got_digits = artefact.get("digit_vertex_counts") or {}
    fractions, absent = {}, []
    for digit, count in sorted(ref_digits.items()):
        if not count:
            continue
        if digit not in got_digits:
            absent.append(digit)
            continue
        fractions[digit] = round(got_digits[digit] / float(count), 5)
    if fractions:
        out["min_digit_vertex_fraction"] = min(fractions.values())
        out["digit_vertex_fractions"] = fractions
    if absent:
        out["digits_absent_from_artefact"] = sorted(absent)

    ref_protected = ((reference.get("protected_region_triangles")
                      or {}).get("all"))
    got_protected = ((artefact.get("protected_region_triangles")
                      or {}).get("all"))
    if ref_protected:
        out["protected_triangles_kept_fraction"] = round(
            (got_protected or 0) / float(ref_protected), 5)
        out["protected_triangles"] = {"reference": ref_protected,
                                      "artefact": got_protected}

    if artefact.get("visemes") is not None:
        out["visemes"] = int(artefact["visemes"])
    if reference.get("visemes") is not None:
        out["reference_visemes"] = int(reference["visemes"])
    return out


def new_bridges(artefact_pairs, reference_pairs) -> dict:
    """Cross-digit connections this artefact has and the master did not.

    A decimator that welds two fingers together creates a bridge the
    wearer sees, and no measurement of one file can find it: the
    question is entirely about what changed.
    """
    got = {tuple(sorted(pair)) for pair in (artefact_pairs or [])}
    had = {tuple(sorted(pair)) for pair in (reference_pairs or [])}
    added = sorted(list(pair) for pair in (got - had))
    return {"unexpected_bridges": len(added),
            "unexpected_bridge_pairs": added,
            "reference_bridge_count": len(had),
            "artefact_bridge_count": len(got)}


def outcomes(reports) -> dict:
    """Per sweep, the scalars a master and a derivative are compared on.

    BEHAVIOURAL PARITY IS NOT A BYTE COMPARISON -- their bytes are
    supposed to differ. It asks whether the derivative MOVES like the
    master under the same sweep, so what it needs is a small set of
    scalars per sweep, each one a quantity a tolerance can score.

    EVERY VALUE IS A DISTANCE OR AN ANGLE, never a coordinate. A world
    position is not comparable across two artefacts in any way a
    tolerance can express; the distance from the joint that drives it
    is, and it is what changes when a decimation moves a fingertip.

    A metric no sweep produced is OMITTED, and `compare_behaviour`
    reads an omission on either side as UNMEASURED rather than as
    agreement.
    """
    def distance(a, b):
        if a is None or b is None:
            return None
        return _distance(a, b) * 1000.0

    out = {}
    for report in reports or []:
        name = report.get("sweep")
        samples = report.get("samples") or []
        facts = report.get("facts") or {}
        # Facts arrive namespaced by section; the metrics below are
        # scalars wherever they were measured.
        flat = {}
        for value in facts.values():
            if isinstance(value, dict):
                flat.update(value)
        row = {}

        wrists = [distance(s.get("shoulder"), s.get("wrist"))
                  for s in samples]
        wrists = [v for v in wrists if v is not None]
        if wrists:
            row["wrist_endpoint_mm"] = round(max(wrists), 4)

        tips = [distance(s.get("palm"), s.get("fingertip"))
                for s in samples]
        tips = [v for v in tips if v is not None]
        if tips:
            row["fingertip_endpoint_mm"] = round(max(tips), 4)

        bends = [abs(float(s["elbow_bend_deg"])) for s in samples
                 if s.get("elbow_bend_deg") is not None]
        if bends:
            row["elbow_bend_deg"] = round(max(bends), 4)

        twists = [abs(float(s["twist_fraction"])) for s in samples
                  if s.get("twist_fraction") is not None]
        if twists:
            row["twist_consumed_fraction"] = round(max(twists), 6)

        for metric, key in (("worst_edge_stretch",
                             "worst_posed_edge_stretch"),
                            ("worst_edge_stretch", "worst_edge_stretch"),
                            ("curl_hysteresis_mm",
                             "curl_hysteresis_mm")):
            if flat.get(key) is not None:
                row[metric] = round(float(flat[key]), 5)

        if flat.get("reach_over_eye_height") is not None:
            row["reach_over_eye_height"] = round(
                float(flat["reach_over_eye_height"]), 5)

        if row and name:
            out[name] = row
    return out


def which_ran(reports, required) -> dict:
    """Which required sweeps produced a report, and which did not.

    A sweep with no report NEVER counts. This is the function that
    stops a certificate being issued on the sweeps somebody remembered
    to run.
    """
    have = {report["sweep"]: report["report_sha256"]
            for report in reports}
    missing = [name for name in required if name not in have]
    empty = [report["sweep"] for report in reports
             if not report.get("samples")]
    return {"required": list(required),
            "ran": sorted(name for name in required if name in have),
            "missing": missing,
            "ran_but_empty": sorted(set(empty) & set(required)),
            "report_hashes": {name: have[name] for name in have},
            "complete": not missing and not (set(empty) & set(required))}
