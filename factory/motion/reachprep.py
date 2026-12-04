"""Reach preparation: the preconditions, not the verdict.

THIS MODULE CANNOT SAY AN AVATAR REACHES. It has no `PASS`, no `FAIL`
and no `MARGINAL` in its vocabulary, and `_verdict` raises on any word
outside `VERDICTS`. That is deliberate and it is the point of the lane:
reach is the LAST thing solved on this avatar, the geometry it will be
solved against does not exist yet, and a module written now that could
emit a green cell would be read as one the moment somebody was in a
hurry. What it does instead is decide whether a reach run would MEAN
anything, and refuse until it would.

WHY THE OLD PASS IS NOT EVIDENCE ABOUT THE CURRENT BUILD

The recorded margin was 3.0mm -- 0.67838 achieved against 0.6754
required, lateral -- and `c8_reach` says in terms that the margin was
"bought entirely with a biacromial width 25% wider than the body it is
being matched to". Since it was recorded, two committed measurements
moved the geometry underneath it:

    joint separation    410.900 -> 340.0221    (-70.878mm)
    shoulder-to-wrist   572.115 -> 494.9996    (-77.115mm)

both readable host-side out of `docs/r14/evidence/z-blender-1/`
(`p0_inventory.json` for the first state, `verify_candidate.json` for
the second). A 3.0mm margin against a 70.878mm change is a drift-to-
margin ratio of 23.6, and there is no reading of that under which the
old cell describes the current body. `evidence_currency` reports the
ratio and REFUSES; it never scales, adjusts or carries the number
forward.

AND RE-RUNNING IT TODAY WOULD PRODUCE A SECOND INVALID PASS. That is
the finding this module exists to make unmissable, and it is not about
geometry at all:

  * `arm_sweep.POSES` drives `arm.forward` at local X -90, `arm.overhead`
    at local Z +90 and `arm.cross_body` at local Z -75. Those are three
    hard-coded local axes on a bone whose local frame is a property of
    how the armature was built. `docs/r8/ZYVRAX-VISUAL-QA-2.md` measured
    the consequence: **`arm.overhead` raises the wrist 0.0mm** and
    strikes a rearward horizontal swing at shoulder height. The elbow
    rows were already given the cure -- `FLEXION` resolves through the
    anatomy contract's measured `elbow_bend_axis`, and a contract that
    declares none leaves the bone at rest and says so. The three
    shoulder rows never were. `pose_validity` is that same discipline
    applied to the shoulder, and it fails closed on an undeclared axis
    for the reason `arm_sweep` gives itself: a harness that falls back
    to an axis nobody declared is the hard-coded table again with an
    extra step.

  * THE BANDS AND THE MEASUREMENTS ARE ON DIFFERENT LANDMARKS.
    `docs/r10/ZYVRAX-ARM-ANATOMY-SPEC.md` records it plainly: the
    profile ratios are ACROMION-referenced, while `biacromial_mm` and
    `shoulder_to_wrist_mm` are measured from `UpperArm.head`, the
    JOINT, and the ~76mm the two conventions "disagree" by IS that
    offset rather than a disagreement about the arm. `ik_matrix`
    matches the DATUM -- shoulder against centre -- carefully and
    explicitly, and never looks at the LANDMARK at all, so a
    joint-measured reach is compared to an acromion-derived
    requirement with nothing in the path to notice.
    `landmark_compatibility` is that missing check.

  * THE DENOMINATOR IS NOT THE QUANTITY ITS OWN RATIONALE NAMES.
    `envelope` normalises against eye height and says why: "VRChat
    scales a wearer from the VIEWPOINT, not from skeleton height".
    `arm_sweep.proportions` then sets `eye_height_m` to the **LeftEye
    bone head z**, 1.612702m, while the declared viewpoint at
    `manifests/lord-zyvrax.json#/descriptor/view_position` is
    1.613712m. They are 1.010mm apart. That is 0.0626% -- small, and a
    third of the 3.0mm margin the whole argument turned on, and free to
    settle before anything is re-measured rather than after.
    `reach_inputs` carries both and `viewpoint_denominator` says which
    one a run used.

WHAT THIS MODULE DELIBERATELY DOES NOT DO

It does not extrapolate reach. `docs/r10` states the constraint and the
reason: the recorded 678.38mm is an IK PROBE RESULT, not
`joint_x + chain`, so it cannot be arithmetically extended to a new
skeleton. `ratio_readiness` therefore compares only the declared SCALAR
RATIOS -- which are arithmetic over measured lengths, and are
diagnostic bands rather than gates, as `ik_matrix` already says -- and
every one of the five DIRECTIONS stays `UNMEASURABLE` until a sweep
runs on the geometry that ships.

It also never proposes lengthening the arm. `classify_remedy` refuses a
uniform chain stretch by MEASUREMENT rather than by name, so renaming
`c13_arm_length` does not evade it. The detector fires only on
lengthening: the R12 redesign scaled both segments by 0.86520, and a
uniform SHORTENING toward an approved silhouette is not the forbidden
move.
"""

from __future__ import annotations

import hashlib
import json
import math

#: Every verdict this module may emit. There is no `PASS` and no
#: `FAIL`, because both are reach verdicts and this module does not
#: issue one. `_verdict` enforces the set at runtime rather than by
#: convention, so a future edit cannot quietly add a green word.
BLOCKED = "BLOCKED"
READY = "READY"
UNMEASURABLE = "UNMEASURABLE"
REFUSED = "REFUSED"
FORBIDDEN = "FORBIDDEN"
PERMITTED = "PERMITTED"
NOT_POSE_DERIVED = "NOT_POSE_DERIVED"

VERDICTS = frozenset({
    BLOCKED, READY, UNMEASURABLE, REFUSED, FORBIDDEN, PERMITTED,
    NOT_POSE_DERIVED,
})

#: Words that would make an output readable as a reach result. Asserted
#: against every verdict, so "it cannot say PASS" is checkable rather
#: than promised in a docstring.
VERDICT_WORDS_REFUSED = frozenset({
    "PASS", "FAIL", "MARGINAL", "CERTIFIED", "MOTION_CERTIFIED",
    "MOTION_REFUSED", "HUMAN_TEST_READY", "OK", "GREEN",
})

SCHEMA = "af-reach-preflight/1"

#: Stamped onto every structure this module returns. A reader who finds
#: one of these dicts in a build directory with no surrounding prose
#: still cannot mistake it for a reach result.
NOT_A_VERDICT = (
    "PREPARATION ONLY. This structure states whether a reach run would "
    "mean anything. It is not a reach result, it contains no reach "
    "cell, and no value in it may be quoted as evidence that this "
    "avatar reaches or does not reach.")


def _verdict(value: str) -> str:
    """Refuse a verdict outside the closed set, loudly and at runtime."""
    if value not in VERDICTS:
        raise ValueError(
            f"{value!r} is not a verdict this module may emit. The set "
            f"is {sorted(VERDICTS)} and it deliberately excludes every "
            f"word that would read as a reach result: a preparation "
            f"module that can say PASS is a preparation module that "
            f"will be quoted as one.")
    return value


def _stamp(payload: dict) -> dict:
    payload.setdefault("not_a_reach_verdict", NOT_A_VERDICT)
    return payload


def canonical(data) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


# --------------------------------------------------------------------
# 1. The inputs a reach verdict actually depends on
# --------------------------------------------------------------------

#: The micron, expressed in millimetres, so this module and
#: `fingerprint.POSITION_QUANTUM` quantise to the same physical size in
#: two different units rather than to two different sizes.
INPUT_QUANTUM_MM = 1e-3
INPUT_QUANTUM_M = 1e-6

#: The scalars a reach cell is a function of. Narrow ON PURPOSE.
#: `fingerprint.motion_fingerprint` is the right instrument for "did
#: articulation change", and it needs bone matrices and per-vertex
#: weights that no reach record carries -- so it cannot judge a reach
#: record at all. This is the small set that a sweep summary and a
#: manifest between them actually hold.
REACH_INPUTS_MM = (
    "biacromial_mm", "shoulder_to_wrist_mm", "upper_arm_mm",
    "lower_arm_mm", "hand_mm", "chain_mm",
)
REACH_INPUTS_M = ("eye_height_m", "crown_m", "viewpoint_z_m")
REACH_INPUTS_SCALAR = ("elbow_fraction",)

#: Which landmark supplied the eye-height denominator for a run.
DENOM_EYE_BONE = "eye_bone"
DENOM_VIEWPOINT = "viewpoint"


def _q(value, quantum):
    if value is None:
        return None
    return round(round(float(value) / quantum) * quantum, 12) + 0.0


def reach_inputs(facts: dict, *, viewpoint=None,
                 denominator=DENOM_EYE_BONE, source=None) -> dict:
    """The reach-relevant description of ONE geometry state.

    `viewpoint` is the descriptor triple in the space the anatomy
    contract declares, and it is carried SEPARATELY from the eye bone
    because they are different landmarks that happen to be close. On
    this avatar they are 1.010mm apart, and quietly folding one into
    the other is how a 3.0mm margin was argued about for two waves.
    """
    facts = facts or {}
    out = {"schema": SCHEMA, "kind": "reach-inputs"}
    for key in REACH_INPUTS_MM:
        out[key] = _q(facts.get(key), INPUT_QUANTUM_MM)
    for key in REACH_INPUTS_M:
        out[key] = _q(facts.get(key), INPUT_QUANTUM_M)
    for key in REACH_INPUTS_SCALAR:
        value = facts.get(key)
        out[key] = None if value is None else round(float(value), 6)

    if viewpoint is not None:
        triple = [_q(v, INPUT_QUANTUM_M) for v in viewpoint]
        out["viewpoint"] = triple
        # The viewpoint's own height, kept under its own name so it can
        # never be read as the eye bone's.
        if out.get("viewpoint_z_m") is None and len(triple) == 3:
            out["viewpoint_z_m"] = triple[2]
    else:
        out["viewpoint"] = None

    out["denominator"] = denominator
    out["source"] = source
    return out


def viewpoint_denominator(inputs: dict) -> dict:
    """Which landmark normalised this state, and what the other one is.

    Reported as a measurement rather than a complaint. The eye bone and
    the viewpoint are both legitimate numbers; what is not legitimate is
    a requirement derived under one and an achievement measured under
    the other.
    """
    inputs = inputs or {}
    eye = inputs.get("eye_height_m")
    view = inputs.get("viewpoint_z_m")
    delta_mm = (None if eye is None or view is None
                else round((float(view) - float(eye)) * 1000.0, 6))
    used = inputs.get("denominator")
    row = {
        "denominator_used": used,
        "eye_bone_height_m": eye,
        "viewpoint_height_m": view,
        "delta_mm": delta_mm,
        "why": (
            "`factory.motion.envelope` justifies eye-height "
            "normalisation by saying VRChat scales a wearer from the "
            "VIEWPOINT, and `arm_sweep.proportions` then sets "
            "eye_height_m to the LeftEye BONE head z. Those are two "
            "landmarks. Whichever a run uses, the profile requirement "
            "must have been derived under the same one."),
    }
    if delta_mm is None:
        row["verdict"] = _verdict(UNMEASURABLE)
        row["why_verdict"] = (
            "one of the two heights is absent, so the run cannot show "
            "which landmark normalised it")
    elif used == DENOM_VIEWPOINT or delta_mm == 0.0:
        row["verdict"] = _verdict(PERMITTED)
        row["why_verdict"] = (
            "the denominator is the viewpoint, which is the landmark "
            "the platform scales from and the one the rationale names")
    else:
        row["verdict"] = _verdict(BLOCKED)
        row["why_verdict"] = (
            f"this run normalised against the {used}, which sits "
            f"{abs(delta_mm)}mm from the declared viewpoint. Settle "
            f"which landmark the envelope is expressed in BEFORE "
            f"re-measuring: afterwards the two numbers are no longer "
            f"comparable and the difference is indistinguishable from "
            f"a change in the avatar.")
    return _stamp(row)


def reach_input_digest(inputs: dict) -> str:
    """sha256 over the reach inputs, and nothing else.

    Excludes `source`, which records where the state was read from and
    is not part of the state. Two identical bodies measured out of two
    different files must digest identically, or the digest is a
    filename hash wearing a geometry hash's name.
    """
    body = {k: v for k, v in (inputs or {}).items() if k != "source"}
    return hashlib.sha256(
        canonical(body).encode("utf-8")).hexdigest()


# --------------------------------------------------------------------
# 2. Currency: drift measured against the margin it has to survive
# --------------------------------------------------------------------

def input_drift(recorded: dict, current: dict) -> dict:
    """Every reach input that moved between two states, in millimetres.

    Metres are converted so the whole report is in one unit. A drift
    table that mixes 0.001 with 70.878 invites exactly the reading that
    lost the last two waves.
    """
    rows = []
    for key in REACH_INPUTS_MM:
        rows.append(_drift_row(key, (recorded or {}).get(key),
                               (current or {}).get(key), 1.0, "mm"))
    for key in REACH_INPUTS_M:
        rows.append(_drift_row(key, (recorded or {}).get(key),
                               (current or {}).get(key), 1000.0, "m"))
    for key in REACH_INPUTS_SCALAR:
        rows.append(_drift_row(key, (recorded or {}).get(key),
                               (current or {}).get(key), None,
                               "fraction"))

    moved = [r for r in rows if r["moved"]]
    unknown = [r for r in rows if r["comparable"] is False]
    worst = max((r for r in moved if r["drift_mm"] is not None),
                key=lambda r: r["drift_mm"], default=None)
    return _stamp({
        "schema": SCHEMA,
        "rows": rows,
        "moved": [r["input"] for r in moved],
        "not_comparable": [r["input"] for r in unknown],
        "worst_drift_mm": worst["drift_mm"] if worst else 0.0,
        "worst_input": worst["input"] if worst else None,
        "any_movement": bool(moved),
    })


def _drift_row(key, before, after, to_mm, unit) -> dict:
    row = {"input": key, "unit": unit, "recorded": before,
           "current": after}
    if before is None or after is None:
        row.update(moved=False, comparable=False, drift_mm=None,
                   why="one side is absent, so nothing can be shown to "
                       "be unchanged; an input nobody measured is not "
                       "an input that held still")
        return row
    delta = float(after) - float(before)
    row["delta"] = round(delta, 6)
    row["comparable"] = True
    row["drift_mm"] = (None if to_mm is None
                       else round(abs(delta) * to_mm, 6))
    row["moved"] = abs(delta) > (
        INPUT_QUANTUM_MM if unit == "mm" else
        INPUT_QUANTUM_M if unit == "m" else 1e-9)
    return row


def evidence_currency(recorded_inputs: dict, current_inputs: dict, *,
                      cells=()) -> dict:
    """May a recorded reach cell be read as evidence about this body?

    THE RULE IS IDENTITY, NOT TOLERANCE, and it is stated that way on
    purpose. An old cell carries forward only when the reach-input
    digest is byte-identical. Anything else re-measures.

    There is no "the drift was small enough" branch, and adding one
    would be the whole defect back: the reason a 3.0mm margin was
    quoted across a 70.878mm change is that nobody was required to put
    the two numbers next to each other. `drift_over_margin` exists so
    that comparison is unavoidable in the report, NOT so that a small
    ratio can wave a cell through.
    """
    before = reach_input_digest(recorded_inputs)
    after = reach_input_digest(current_inputs)
    identical = before == after
    drift = input_drift(recorded_inputs, current_inputs)

    cell_rows = []
    for cell in cells or ():
        margin_mm = cell.get("margin_mm")
        row = {"cell": cell.get("cell"), "margin_mm": margin_mm,
               "worst_drift_mm": drift["worst_drift_mm"],
               "worst_input": drift["worst_input"]}
        if margin_mm in (None, 0) or drift["worst_drift_mm"] is None:
            row["drift_over_margin"] = None
            row["why"] = ("no margin was recorded for this cell, so "
                          "the drift cannot be put beside it. A cell "
                          "with no recorded margin is not a cell that "
                          "passed comfortably.")
        else:
            row["drift_over_margin"] = round(
                drift["worst_drift_mm"] / abs(float(margin_mm)), 3)
            row["why"] = (
                f"the geometry moved {drift['worst_drift_mm']}mm "
                f"({drift['worst_input']}) under a cell whose whole "
                f"margin was {margin_mm}mm")
        row["verdict"] = _verdict(PERMITTED if identical else REFUSED)
        cell_rows.append(row)

    return _stamp({
        "schema": SCHEMA,
        "recorded_digest": before,
        "current_digest": after,
        "digest_identical": identical,
        "drift": drift,
        "cells": cell_rows,
        "verdict": _verdict(PERMITTED if identical else REFUSED),
        "rule": (
            "a recorded reach cell carries forward ONLY when the "
            "reach-input digest is byte-identical. There is no "
            "tolerance branch and there must not be one."),
        "why": (
            "the reach inputs are unchanged, so a cell measured on "
            "them still describes this body"
            if identical else
            "the geometry a cell was measured on is not the geometry "
            "in front of you; the cell describes a body that no "
            "longer exists"),
    })


# --------------------------------------------------------------------
# 3. Landmark compatibility
# --------------------------------------------------------------------

ACROMION = "acromion"
JOINT = "joint"

#: The ratios whose profile bands `docs/r10/ZYVRAX-ARM-ANATOMY-SPEC.md`
#: identifies as ACROMION-referenced, against measurements the factory
#: takes from `UpperArm.head`, which is the JOINT.
LANDMARK_SENSITIVE = (
    "shoulder_to_wrist_over_eye_height",
    "shoulder_width_over_stature",
    "shoulder_width_over_eye_height",
)


def landmark_compatibility(ratio: str, *, profile_landmark: str,
                           measured_landmark: str,
                           offset_mm=None) -> dict:
    """May this measured ratio be compared to this profile band?

    `ik_matrix` matches the DATUM -- shoulder against centre -- with
    great care, and says why: handing a shoulder-datum measurement to a
    midline requirement silently adds half a shoulder width. The same
    argument applies one level down and nothing makes it: the acromion
    and the shoulder JOINT are different landmarks, roughly 40mm medial
    and 60mm inferior of each other per side at this stature, and
    `docs/r10` argues the ~76mm the two conventions preserve as
    disagreement IS that offset rather than a disagreement about arms.
    """
    row = {"ratio": ratio, "profile_landmark": profile_landmark,
           "measured_landmark": measured_landmark,
           "offset_mm": offset_mm,
           "landmark_sensitive": ratio in LANDMARK_SENSITIVE}
    if profile_landmark == measured_landmark:
        row["verdict"] = _verdict(PERMITTED)
        row["why"] = ("both sides are on the same landmark, so the "
                      "comparison is like for like")
        return _stamp(row)
    if offset_mm is not None:
        row["verdict"] = _verdict(PERMITTED)
        row["why"] = (
            f"the landmarks differ but a {offset_mm}mm "
            f"{measured_landmark}-to-{profile_landmark} offset is "
            f"declared, so the comparison is stated rather than "
            f"assumed. The offset must be MEASURED on this rig; a "
            f"figure carried from a table is the guess this repository "
            f"already refused once.")
        return _stamp(row)
    row["verdict"] = _verdict(BLOCKED)
    row["why"] = (
        f"the band for {ratio!r} is {profile_landmark}-referenced and "
        f"the avatar's value is measured from the {measured_landmark}. "
        f"Nothing in `ik_matrix` looks at the landmark -- it matches "
        f"the DATUM only -- so this comparison would be made silently "
        f"and would be wrong by the acromion-to-joint offset. Declare "
        f"the offset, measured on this rig, or express the band on the "
        f"landmark the factory actually measures.")
    return _stamp(row)


# --------------------------------------------------------------------
# 4. Pose validity: did the pose move the wrist the way it claims?
# --------------------------------------------------------------------

#: What each direction's pose must DO to the wrist, in anatomical
#: terms. Anatomical, never local-axis: which local axis produces "up"
#: is a property of how the armature was built, and a table of local
#: axes is exactly what raised the wrist 0.0mm at `arm.overhead`.
DIRECTION_INTENT = {
    "overhead": ("superior", "the wrist must RISE"),
    "forward": ("anterior", "the wrist must ADVANCE"),
    "cross_body": ("medial", "the wrist must cross TOWARD the midline"),
    "lateral": ("lateral", "the wrist must move AWAY from the midline"),
}

#: Presence, not adequacy. Below this the pose has not moved the wrist
#: at all. It is NOT a quality threshold and must never be read as one
#: or tuned to make a pose qualify: a pose that clears it has been
#: shown to point the right way and nothing more.
MIN_DISPLACEMENT_MM = 1.0


def anatomical_axes(coordinate_system: dict, side: str) -> dict:
    """Resolve `superior` / `anterior` / `lateral` / `medial` into signed
    axis indices, FROM THE CONTRACT.

    Fails closed. `arm_sweep` states the rule for the elbow and it is
    the same rule here: a harness that falls back to an axis nobody
    declared is the hard-coded table again with an extra step.
    """
    cs = coordinate_system or {}
    missing = [k for k in ("up", "forward", "side_sign") if not cs.get(k)]
    if missing:
        return _stamp({
            "verdict": _verdict(BLOCKED),
            "missing": missing,
            "why": (f"the anatomy contract's `coordinate_system` "
                    f"declares no {missing}. This module will not "
                    f"guess an axis: guessing one is what produced an "
                    f"`arm.overhead` that raises the wrist 0.0mm.")})

    index = {"X": 0, "Y": 1, "Z": 2}

    def signed(token):
        token = str(token).strip()
        sign = -1.0 if token.startswith("-") else 1.0
        letter = token.lstrip("+-").upper()
        if letter not in index:
            return None
        return (index[letter], sign)

    up = signed(cs["up"])
    forward = signed(cs["forward"])
    side_sign = cs["side_sign"] or {}
    side_axis = signed(side_sign.get("axis", ""))
    if up is None or forward is None or side_axis is None:
        return _stamp({
            "verdict": _verdict(BLOCKED),
            "why": "an axis token in `coordinate_system` is not one of "
                   "X, Y or Z with an optional sign"})

    left_positive = bool(side_sign.get("left_is_positive"))
    if side not in ("Left", "Right"):
        return _stamp({
            "verdict": _verdict(BLOCKED),
            "why": f"side {side!r} is neither 'Left' nor 'Right', and "
                   f"which way is lateral depends on which arm it is"})
    outward = 1.0 if (side == "Left") == left_positive else -1.0

    return _stamp({
        "verdict": _verdict(PERMITTED),
        "side": side,
        "superior": [up[0], up[1]],
        "anterior": [forward[0], forward[1]],
        "lateral": [side_axis[0], side_axis[1] * outward],
        "medial": [side_axis[0], -side_axis[1] * outward],
        "declared_by":
            "contracts/anatomy/<avatar>.json#/coordinate_system",
    })


def pose_validity(direction: str, rest_wrist, posed_wrist, *,
                  coordinate_system: dict, side: str,
                  min_displacement_mm=MIN_DISPLACEMENT_MM,
                  units="m") -> dict:
    """Did the pose that produces this direction move the wrist that way?

    Positions are in metres by default, because that is what the
    inventories and sweeps carry; everything reported is millimetres.

    `to_chest` is not scored here. `arm_sweep` replaced the posed
    approach with the GEOMETRIC FLOOR |upper - lower| for a stated
    reason -- both profiles derive the requirement that way, and a
    sweep pose answers a different question, one that moves when
    somebody adds a row to the table -- so a pose check on it would be
    scoring a number nothing consumes.
    """
    row = {"direction": direction, "side": side}
    if direction == "to_chest":
        row["verdict"] = _verdict(NOT_POSE_DERIVED)
        row["why"] = (
            "`to_chest` is the geometric floor |upper_arm - lower_arm|, "
            "not a struck pose. Both profiles derive the requirement "
            "that way and `arm_sweep` keeps the posed approach beside "
            "it rather than as it, so there is no pose here to "
            "validate.")
        return _stamp(row)

    intent = DIRECTION_INTENT.get(direction)
    if intent is None:
        row["verdict"] = _verdict(BLOCKED)
        row["why"] = (f"no anatomical intent is declared for "
                      f"{direction!r}, so there is nothing to check "
                      f"the pose against")
        return _stamp(row)
    axis_name, sentence = intent
    row["intent"] = axis_name
    row["requirement"] = sentence

    axes = anatomical_axes(coordinate_system, side)
    if axes["verdict"] != PERMITTED:
        row["verdict"] = _verdict(BLOCKED)
        row["why"] = axes["why"]
        row["axes"] = axes
        return _stamp(row)

    if rest_wrist is None or posed_wrist is None:
        row["verdict"] = _verdict(UNMEASURABLE)
        row["why"] = ("the sweep carries no rest and posed wrist for "
                      "this direction, so what the pose did to the "
                      "wrist is unknown. Missing evidence is not a "
                      "valid pose.")
        return _stamp(row)

    scale = 1000.0 if units == "m" else 1.0
    delta = [(float(p) - float(r)) * scale
             for p, r in zip(posed_wrist, rest_wrist)]
    index, sign = axes[axis_name]
    along = delta[index] * sign
    magnitude = math.sqrt(sum(d * d for d in delta))
    dominant_index = max(range(len(delta)), key=lambda i: abs(delta[i]))

    row.update({
        "displacement_mm": [round(d, 4) for d in delta],
        "moved_mm": round(magnitude, 4),
        "along_intent_mm": round(along, 4),
        "dominant_axis_index": dominant_index,
        "intent_axis_index": index,
        "intent_is_dominant": dominant_index == index,
        "min_displacement_mm": min_displacement_mm,
        "min_displacement_note": (
            "presence, not adequacy: clearing it shows the pose points "
            "the right way and shows nothing about whether the reach "
            "is enough"),
    })

    if along < min_displacement_mm:
        row["verdict"] = _verdict(BLOCKED)
        row["why"] = (
            f"{sentence}, and this pose moved it {round(along, 4)}mm "
            f"along {axis_name}. A cell scored from this pose measured "
            f"something that is not {direction!r}. This is the measured "
            f"state of `arm.overhead`, which raises the wrist 0.0mm and "
            f"strikes a rearward horizontal swing at shoulder height.")
        return _stamp(row)
    if dominant_index != index:
        row["verdict"] = _verdict(BLOCKED)
        row["why"] = (
            f"the wrist moved further along axis {dominant_index} than "
            f"along the {axis_name} axis {index} this direction is "
            f"about. The pose is doing something else and incidentally "
            f"moving the right way.")
        return _stamp(row)
    row["verdict"] = _verdict(PERMITTED)
    row["why"] = (
        f"{sentence}, and it did, by {round(along, 4)}mm along "
        f"{axis_name}, which is also the dominant component. This says "
        f"the pose is the right pose. It says nothing about whether the "
        f"reach clears any requirement.")
    return _stamp(row)


def pose_axis_declaration(direction: str, pose_rows,
                          resolved_tokens=("FLEXION",)) -> dict:
    """Is this direction's pose driven by a MEASURED axis or a literal?

    The elbow rows were cured by making the table say `FLEXION` and
    resolving it through the anatomy contract's measured
    `elbow_bend_axis`. The three shoulder rows still carry literal local
    axes. This reports which kind a row is, without opening Blender and
    without needing a sweep to have run.
    """
    rows = [list(r) for r in (pose_rows or [])]
    resolved = {str(t).upper() for t in resolved_tokens}
    literals = [r for r in rows
                if len(r) >= 2 and str(r[1]).upper() not in resolved]
    out = {"direction": direction, "pose_rows": rows,
           "literal_axis_rows": literals}
    if not rows:
        out["verdict"] = _verdict(BLOCKED)
        out["why"] = (
            "this direction strikes no pose at all, so whatever it "
            "reports is the REST posture under another name. Three "
            "sweep ids sharing one empty pose are one measurement "
            "wearing three labels.")
        return _stamp(out)
    if literals:
        out["verdict"] = _verdict(BLOCKED)
        out["why"] = (
            f"{len(literals)} row(s) drive a literal local axis "
            f"{[r[1] for r in literals]}. Which local axis produces an "
            f"anatomical direction is a property of how the armature "
            f"was built, and this is the same defect `FLEXION` was "
            f"introduced to cure on the elbow. Resolve the axis through "
            f"the anatomy contract, measured on this rig, or leave the "
            f"bone at rest and say so.")
        return _stamp(out)
    out["verdict"] = _verdict(PERMITTED)
    out["why"] = ("every row resolves its axis through the anatomy "
                  "contract rather than naming a local axis")
    return _stamp(out)


# --------------------------------------------------------------------
# 5. Binding order
# --------------------------------------------------------------------

#: Reach is solved LAST. Not a preference: a reach number measured on
#: anatomy that has not been approved is a number about a body that is
#: still going to change, and this campaign has now produced two of
#: them.
BINDING_ORDER = ("anatomy", "topology", "rig_weights", "visual_qa",
                 "deformation", "reach")


def binding_order_status(cleared: dict) -> dict:
    """The first unmet stage, and therefore whether reach may run."""
    cleared = cleared or {}
    stages = []
    first_unmet = None
    for stage in BINDING_ORDER:
        if stage == "reach":
            continue
        ok = bool(cleared.get(stage))
        stages.append({"stage": stage, "cleared": ok})
        if not ok and first_unmet is None:
            first_unmet = stage
    return _stamp({
        "schema": SCHEMA,
        "order": list(BINDING_ORDER),
        "stages": stages,
        "first_unmet": first_unmet,
        "verdict": _verdict(BLOCKED if first_unmet else PERMITTED),
        "why": (
            f"{first_unmet!r} has not cleared, and reach is solved "
            f"last. Measuring it now measures a body that is still "
            f"going to move."
            if first_unmet else
            "every stage before reach has cleared, so a reach "
            "measurement would be about the body that ships"),
    })


# --------------------------------------------------------------------
# 6. Remedies: the forbidden move, detected by measurement
# --------------------------------------------------------------------

#: How far two segment scale factors may differ and still be one uniform
#: scale. Well inside the 0.86520 / 0.86521 the R12 redesign produced.
UNIFORM_SCALE_TOLERANCE = 1e-3

#: Names the forbidden move has travelled under. The NAME is not the
#: discriminator -- `detect_uniform_stretch` is -- but a proposal that
#: calls itself one of these has already said what it is.
FORBIDDEN_REMEDY_NAMES = ("uniform_chain_scale", "c13_arm_length",
                          "arm_stretch", "lengthen_arm")


def detect_uniform_stretch(before: dict, after: dict, *,
                           tolerance=UNIFORM_SCALE_TOLERANCE) -> dict:
    """Is this change a uniform LENGTHENING of the arm chain?

    Detected from the segment lengths, so renaming `c13_arm_length` does
    not evade it.

    ONLY LENGTHENING. A uniform SHORTENING is not the forbidden move and
    must not be reported as one: the R12 redesign scaled both segments
    by 0.86520 to bring the arm in toward the approved silhouette, and a
    detector that fired on it would be refusing the fix rather than the
    defect.
    """
    upper_before = (before or {}).get("upper_arm_mm")
    lower_before = (before or {}).get("lower_arm_mm")
    upper_after = (after or {}).get("upper_arm_mm")
    lower_after = (after or {}).get("lower_arm_mm")
    row = {"upper_before": upper_before, "upper_after": upper_after,
           "lower_before": lower_before, "lower_after": lower_after}
    if any(v in (None, 0) for v in
           (upper_before, lower_before, upper_after, lower_after)):
        row.update(uniform=False, lengthening=False, scale=None,
                   why="a segment length is absent on one side, so no "
                       "scale factor can be computed")
        return _stamp(row)
    upper_scale = float(upper_after) / float(upper_before)
    lower_scale = float(lower_after) / float(lower_before)
    uniform = abs(upper_scale - lower_scale) <= tolerance
    row.update({
        "upper_scale": round(upper_scale, 6),
        "lower_scale": round(lower_scale, 6),
        "scale": round((upper_scale + lower_scale) / 2.0, 6),
        "uniform": uniform,
        "lengthening": uniform and upper_scale > 1.0 and lower_scale > 1.0,
    })
    row["why"] = (
        "both segments scale by the same factor and the factor is "
        "greater than one: this is a uniform arm stretch"
        if row["lengthening"] else
        "both segments scale by the same factor and the factor is less "
        "than one: a uniform shortening, which is not the forbidden move"
        if uniform else
        "the segments scale by different factors, so this redistributes "
        "the chain rather than scaling it uniformly")
    return _stamp(row)


def classify_remedy(remedy: dict) -> dict:
    """May a proposed reach fix be considered at all?

    Refuses exactly one thing, and refuses it by measurement: a uniform
    lengthening of the arm chain. That is the `c13_arm_length` move that
    produced the tube arms, and this campaign exists because of it.

    Everything else is `PERMITTED` in the narrow sense that this module
    has no objection -- which is not approval, and is nobody's approval
    but Gary's.
    """
    remedy = remedy or {}
    kind = remedy.get("kind")
    stretch = detect_uniform_stretch(remedy.get("before"),
                                     remedy.get("after"))
    row = {"kind": kind, "stretch": stretch}
    named = kind in FORBIDDEN_REMEDY_NAMES
    if stretch.get("lengthening") or named:
        row["verdict"] = _verdict(FORBIDDEN)
        row["why"] = (
            "a uniform lengthening of the arm chain is the "
            "`c13_arm_length` move that produced the tube arms. If "
            "reach fails, solve the tracking, the rig or the proportion "
            "while protecting the approved character -- do not grow the "
            "arm back."
            + (" Detected from the segment lengths, not from the name."
               if stretch.get("lengthening") else
               " Refused on the declared kind; no segment lengths were "
               "supplied to check it against."))
        return _stamp(row)
    row["verdict"] = _verdict(PERMITTED)
    row["why"] = (
        "this module has no objection to considering this remedy. That "
        "is not approval: whether it is the right change is a visual "
        "and product decision, and Gary is the visual gate.")
    return _stamp(row)


# --------------------------------------------------------------------
# 7. What CAN be checked arithmetically, and what cannot
# --------------------------------------------------------------------

def ratio_readiness(ratios: dict, profiles: dict) -> dict:
    """The declared SCALAR ratios against the profile bands.

    Reuses `BodyProfile.within`, which returns WITHIN / ABOVE / BELOW.
    None of those is a reach verdict and none of them is a gate --
    `ik_matrix` says so in terms: the bands describe a human body, an
    avatar is allowed to be shaped unlike a person, and what is gated is
    whether a person can reach with it, which is the cells.

    THE CELLS ARE NOT HERE AND CANNOT BE. `docs/r10` records the
    constraint: the recorded 678.38mm lateral is an IK PROBE RESULT, not
    `joint_x + chain`, so it cannot be arithmetically extended to a new
    skeleton. Anything that looked like a projected direction would be
    that extrapolation with a disclaimer attached.
    """
    rows = {}
    for profile_id in sorted(profiles or {}):
        profile = profiles[profile_id]
        declared = sorted((profile.data.get("ratios") or {}))
        rows[profile_id] = {
            name: profile.within(name, (ratios or {}).get(name))
            for name in declared}
    return _stamp({
        "schema": SCHEMA,
        "ratios": rows,
        "directions": {
            name: {"verdict": _verdict(UNMEASURABLE),
                   "why": "no sweep has measured this direction on the "
                          "geometry that ships, and reach is not "
                          "arithmetic over segment lengths"}
            for name in ("lateral", "forward", "overhead", "cross_body",
                         "to_chest")},
        "ratios_are_diagnostic": (
            "WITHIN / ABOVE / BELOW describe how this body compares to a "
            "human one. They are not gates, they are not reach cells, "
            "and a body out of band is not a body that fails to reach."),
    })


# --------------------------------------------------------------------
# 8. Loaders: reach inputs out of the committed, host-readable record
# --------------------------------------------------------------------

def inputs_from_verify_record(record: dict, *, side="Left",
                              viewpoint=None, source=None,
                              **kwargs) -> dict:
    """Reach inputs from a `verify_candidate.json`-shaped record.

    Host-side, no Blender. `joint_separation_mm` is the biacromial the
    factory measures -- from `UpperArm.head`, which is the JOINT -- and
    it is carried under that name so `landmark_compatibility` has
    something true to check.
    """
    record = record or {}
    row = (record.get("sides") or {}).get(side) or {}
    facts = {
        "biacromial_mm": record.get("joint_separation_mm"),
        "shoulder_to_wrist_mm": row.get("shoulder_to_wrist_mm"),
        "upper_arm_mm": row.get("upper_arm_mm"),
        "lower_arm_mm": row.get("lower_arm_mm"),
        "hand_mm": row.get("hand_bone_mm"),
        "elbow_fraction": row.get("elbow_fraction"),
    }
    if facts["upper_arm_mm"] and facts["lower_arm_mm"]:
        facts["chain_mm"] = round(float(facts["upper_arm_mm"])
                                  + float(facts["lower_arm_mm"]), 4)
    return reach_inputs(facts, viewpoint=viewpoint,
                        source=source or record.get("source"),
                        **kwargs)


def inputs_from_inventory(inventory: dict, *, side="Left",
                          viewpoint=None, source=None, bones=None,
                          **kwargs) -> dict:
    """Reach inputs from a `p0_inventory.json`-shaped bone dump.

    The chain is measured as the STRAIGHT LINE from `UpperArm.head` to
    `Hand.head`, which is what `shoulder_to_wrist_mm` means everywhere
    else in this repository -- not the sum of the two bone lengths. On a
    rig with any carrying angle those differ, and quietly summing would
    make this loader disagree with the sweep about the same body.
    """
    names = {"upper": f"{side}UpperArm", "lower": f"{side}LowerArm",
             "hand": f"{side}Hand", "eye": f"{side}Eye"}
    names.update(bones or {})
    dump = (((inventory or {}).get("armature") or {}).get("bones")) or {}

    def head(key):
        bone = dump.get(names[key])
        return bone.get("head") if bone else None

    def length(key):
        bone = dump.get(names[key])
        return bone.get("length_mm") if bone else None

    def separation_mm(left, right):
        return round(math.sqrt(sum(
            (float(a) - float(b)) ** 2
            for a, b in zip(left, right))) * 1000.0, 4)

    upper_head, hand_head = head("upper"), head("hand")
    facts = {"upper_arm_mm": length("upper"),
             "lower_arm_mm": length("lower"),
             "hand_mm": length("hand")}

    other = "Right" if side == "Left" else "Left"
    other_head = (dump.get(f"{other}UpperArm") or {}).get("head")
    if upper_head and other_head:
        facts["biacromial_mm"] = separation_mm(upper_head, other_head)
    if upper_head and hand_head:
        facts["shoulder_to_wrist_mm"] = separation_mm(upper_head,
                                                      hand_head)
    if facts.get("upper_arm_mm") and facts.get("lower_arm_mm"):
        facts["chain_mm"] = round(float(facts["upper_arm_mm"])
                                  + float(facts["lower_arm_mm"]), 4)
        facts["elbow_fraction"] = round(
            float(facts["upper_arm_mm"]) / facts["chain_mm"], 5)
    eye_head = head("eye")
    if eye_head:
        facts["eye_height_m"] = round(float(eye_head[2]), 6)
    return reach_inputs(facts, viewpoint=viewpoint,
                        source=source or (inventory or {}).get("source"),
                        **kwargs)


# --------------------------------------------------------------------
# 9. The preflight
# --------------------------------------------------------------------

def preflight(*, cleared_stages=None, current_inputs=None,
              recorded_inputs=None, recorded_cells=(),
              coordinate_system=None, pose_table=None, landmarks=None,
              wrist_samples=None, sides=("Left",)) -> dict:
    """Would a reach run, executed right now, mean anything?

    Returns BLOCKED with every unmet precondition named, or READY. It
    never returns a reach result, because it never has one: READY says
    the instrument is fit to be pointed at the avatar, and that is all
    it has ever said.
    """
    checks = {}
    blockers = []

    checks["binding_order"] = binding_order_status(cleared_stages)
    if checks["binding_order"]["verdict"] != PERMITTED:
        blockers.append({"check": "binding_order",
                         "why": checks["binding_order"]["why"]})

    if current_inputs is not None:
        checks["denominator"] = viewpoint_denominator(current_inputs)
        if checks["denominator"]["verdict"] != PERMITTED:
            blockers.append({"check": "denominator",
                             "why": checks["denominator"]["why_verdict"]})

    if recorded_inputs is not None and current_inputs is not None:
        currency = evidence_currency(recorded_inputs, current_inputs,
                                     cells=recorded_cells)
        checks["evidence_currency"] = currency
        if currency["verdict"] == REFUSED:
            blockers.append({
                "check": "evidence_currency",
                "why": ("recorded reach evidence may not be carried "
                        "forward: " + currency["why"])})

    landmark_rows = {}
    for ratio, pair in sorted((landmarks or {}).items()):
        landmark_rows[ratio] = landmark_compatibility(
            ratio, profile_landmark=(pair or {}).get("profile"),
            measured_landmark=(pair or {}).get("measured"),
            offset_mm=(pair or {}).get("offset_mm"))
        if landmark_rows[ratio]["verdict"] == BLOCKED:
            blockers.append({"check": f"landmark/{ratio}",
                             "why": landmark_rows[ratio]["why"]})
    if landmark_rows:
        checks["landmarks"] = landmark_rows

    pose_rows = {}
    for direction in sorted(DIRECTION_INTENT):
        declaration = pose_axis_declaration(
            direction, (pose_table or {}).get(direction))
        entry = {"declaration": declaration, "validity": {}}
        if declaration["verdict"] == BLOCKED:
            blockers.append({"check": f"pose_axis/{direction}",
                             "why": declaration["why"]})
        for side in sides:
            sample = ((wrist_samples or {}).get(direction) or {}).get(side)
            validity = pose_validity(
                direction, (sample or {}).get("rest"),
                (sample or {}).get("posed"),
                coordinate_system=coordinate_system, side=side)
            entry["validity"][side] = validity
            if validity["verdict"] in (BLOCKED, UNMEASURABLE):
                blockers.append({
                    "check": f"pose_validity/{direction}/{side}",
                    "why": validity["why"]})
        pose_rows[direction] = entry
    checks["poses"] = pose_rows

    return _stamp({
        "schema": SCHEMA,
        "verdict": _verdict(BLOCKED if blockers else READY),
        "blockers": blockers,
        "blocker_count": len(blockers),
        "checks": checks,
        "what_ready_means": (
            "READY says a reach run would measure what it claims to "
            "measure. It is not a reach result, it is not a prediction "
            "of one, and the run still has to happen."),
    })


def human(report: dict) -> list:
    """The preflight an operator reads."""
    out = ["", "  REACH PREFLIGHT -- PREPARATION, NOT A VERDICT", "",
           f"    verdict   {(report or {}).get('verdict')}",
           f"    blockers  {(report or {}).get('blocker_count')}", ""]
    for blocker in (report or {}).get("blockers") or []:
        out.append(f"    BLOCKED  {blocker['check']}")
        out += [f"      {line}" for line in _wrap(blocker["why"])]
        out.append("")
    out += [f"    {NOT_A_VERDICT}", ""]
    return out


def _wrap(text, width=64):
    words, line, lines = str(text).split(), "", []
    for word in words:
        if len(line) + len(word) + 1 > width:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    if line:
        lines.append(line)
    return lines
