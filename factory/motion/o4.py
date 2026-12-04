"""O4 measured on the MOTION, not on the ROLL.

WHY THIS MODULE EXISTS. `hand.measure_opposition` computed O4 --
`thumb_flexion_plane_deg` -- as the angle between the thumb's
`bend_axis` and the mean finger `bend_axis`, and
`c15_hand_opposition._bone_record` filled `bend_axis` from
`bone.x_axis` for EVERY bone. Local X is a pure function of a bone's
ROLL. Since the z15 driver reconciliation the thumb is not driven about
local X at all: on `8.4.0-pc-thumb-flesh/f2-tight.blend` the two are
34.683253 deg (Left) / 34.683313 deg (Right) apart. Sweeping thumb roll
over +/-180 deg moved the gate's reading across 33.589222 -> 88.146061
deg -- 66.67 % of rolls clear the 45 deg floor -- while the posed
pad-to-pad pinch moved 0.000012 mm. Gary's ruling of 2026-09-05:

    O4 is DEFECTIVE AS IMPLEMENTED, not waived and not weakened.

BOTH OPERANDS WERE ROLLS, NOT ONLY THE THUMB'S. The mean finger bend
axis came from `x_axis` exactly as the thumb's did. Repairing only the
thumb side leaves O4 gameable through the fingers: measured on this
rig, rolling the three fingers alone -- thumb untouched -- swings a
thumb-only repair across 18.62 -> 89.96 deg, and 53.68 % of finger
rolls clear the 45 deg floor. That is why this module derives BOTH
operands, and why it reads no bone frame anywhere.

WHAT IT DERIVES, AND FROM WHAT. Heads, tails and one target point.
Nothing else. A bone's roll number, its rest matrix, its local X and
its `bend_axis` field are never read, so a roll-only edit cannot move
any number here -- not by a tolerance, but by construction.

    thumb hinge   `digit_axis.elect_closing_axis(Thumb, IndexDistal.tail)`
                  = unit( (tip.tail - root) x (target - root) ),
                  oriented so a positive rotation closes toward the
                  target. This is the derivation
                  `contracts/anatomy/lord-zyvrax.json` declares for
                  BOTH `curl_axis` and `opposition_axis`, quoted, not
                  reinvented.

    finger hinge  unit( proximal_direction x N ) per finger, oriented
                  so a positive rotation carries the fingertip VOLAR
                  (+N), then meaned. This is the palm-plane flexion
                  objective `elect_closing_axis` implements when it is
                  given a `normal`, and the same construction
                  `tests/unit/motion/test_hinge_candidate.py`
                  `_mean_finger_bend_axis` already uses.

WHICH COMPARISON, AND WHY. Gary's wording is "distinct from the
opposition direction". Read literally as "the contract's declared
`opposition_axis`" the metric is VACUOUS: that declaration IS
`elect_closing_axis(Thumb, IndexDistal.tail)`, so the angle is
identically zero -- measured at 0.000113 deg (L) / 0.000136 deg (R)
against the axis recorded in the 8.4.0 fixture, which is the fixture's
own six-decimal rounding floor. The comparison implemented here is
therefore the one the gate's NAME, its unit string and the module
docstring all state -- `thumb_flexion_plane`, "degrees between bend
axes", "bend axes must differ" -- the thumb's closing hinge against
the fingers' meaned flexion hinge. The other reading is recorded in
`report["alternative_reading"]` with its measurement rather than
dropped.

MISSING EVIDENCE IS NOT A PASS. When a chain this needs is absent the
value is None and `unmeasured_because` names what was missing.
`evaluate_opposition` then reports UNMEASURED, which the certificate
refuses exactly as it refuses a red gate. There is deliberately NO
fallback to `bend_axis`: a fallback to the defective operand is how a
repaired gate goes on reporting the defect.
"""
from __future__ import annotations

import math

from factory.motion import digit_axis as da

#: The three fingers, in the order `hand.FINGER_NAMES` fixes.
FINGER_NAMES = ("Index", "Middle", "Little")

#: Every joint of a digit chain, proximal first. All three are required:
#: the thumb hinge is built from the CHAIN's tip, not from one bone.
JOINTS = ("Proximal", "Intermediate", "Distal")

#: The point the thumb closes toward. The anatomy contract declares
#: `{side}IndexDistal.tail` for both `curl_axis` and `opposition_axis`.
TARGET_BONE = "IndexDistal"

#: Palm-frame basis, in palm coordinates. +N is volar by the sign
#: `hand.palm_frame` gives it.
PALM_N = (0.0, 0.0, 1.0)

#: An inert frame for `digit_axis.BoneRest`. `elect_closing_axis` builds
#: its `axis` from positions only; `frame` reaches solely the
#: `axis_local` / `cardinal` REPORT fields, which nothing here reads.
#: `test_o4_repair.py` asserts this choice is inert by re-running the
#: derivation under randomised frames.
_INERT_FRAME = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


class O4Unmeasured(Exception):
    """The chains O4 needs are not all present. Never a fallback."""


def _sub(a, b):
    return tuple(float(a[i]) - float(b[i]) for i in range(3))


def _to_palm(point, frame):
    """A point in armature space -> palm coordinates (F, S, N), mm.

    The origin is the knuckle-row centroid, which is what makes the two
    hands' numbers comparable at all.
    """
    rel = _sub(point, frame["knuckle_centroid"])
    return tuple(da.dot(rel, frame[k]) * 1000.0 for k in ("F", "S", "N"))


def _chain(bones, digit, frame):
    """One digit's chain in palm coordinates, or None if incomplete.

    Only `head` and `tail` are read. A bone carrying `bend_axis`,
    `x_axis`, a roll or a rest matrix contributes none of them.
    """
    out = []
    for joint in JOINTS:
        bone = bones.get(digit + joint)
        if bone is None or "head" not in bone or "tail" not in bone:
            return None
        out.append(da.BoneRest(name=digit + joint,
                               head=_to_palm(bone["head"], frame),
                               tail=_to_palm(bone["tail"], frame),
                               frame=_INERT_FRAME))
    return da.DigitRest(name=digit, bones=tuple(out))


def _volar_oriented(axis, pivot, reach):
    """Sign the hinge so a positive rotation carries the tip VOLAR.

    Positions only, and it is the ruling's own handedness test: which
    way the PAD TRAVELS, never the sign of a component. This is what
    makes Left and Right independent -- neither side is derived from
    the other, and no componentwise mirror is applied to either.
    """
    step = math.radians(1.0)
    forward = da.mat_apply(da.rotation_about(axis, step), reach)
    backward = da.mat_apply(da.rotation_about(axis, -step), reach)
    volar = pivot[2]
    if (volar + forward[2]) >= (volar + backward[2]):
        return axis
    return da.scale(axis, -1.0)


def finger_flexion_hinge(chain):
    """One finger's flexion hinge in palm coordinates.

    Perpendicular to the finger and to the palm normal, so the finger
    sweeps toward the palm. `elect_closing_axis(..., normal=N)` builds
    exactly this vector; it is inlined because the orientation step
    here is "the tip travels volar", which needs no target point and so
    cannot be made degenerate by a caller passing the finger its own
    tip.
    """
    raw = da.cross(chain.proximal.direction, PALM_N)
    if da.length(raw) <= 1.0e-12:
        raise O4Unmeasured(
            f"{chain.name}: the finger runs along the palm normal, so it "
            "has no flexion plane of its own")
    return _volar_oriented(da.unit(raw), chain.proximal.head,
                           _sub(chain.tip.tail, chain.proximal.head))


def thumb_opposition_hinge(chain, target):
    """The thumb's closing hinge in palm coordinates.

    `digit_axis.elect_closing_axis` with no `normal`, which is the
    `tip-to-target` objective the anatomy contract declares. Refuses
    rather than substitutes if the rest pose elects anything else.
    """
    elected = da.elect_closing_axis(chain, target, normal=None)
    if elected.basis != "tip-to-target":
        raise O4Unmeasured(
            f"the thumb rest pose elected basis {elected.basis!r}, not "
            "'tip-to-target'; the contract's opposition objective did "
            "not apply and driving this would certify a hinge the "
            "contract does not declare")
    return tuple(elected.axis)


def _fold(deg):
    """A hinge is a LINE. 180 deg apart is the same plane."""
    return deg if deg <= 90.0 else 180.0 - deg


def flexion_plane(bones, frame):
    """O4 and its whole derivation, from positions only.

    `bones` is `hand.measure_opposition`'s bone dict and `frame` is
    `hand.palm_frame`'s output. Returns a report whose
    `thumb_flexion_plane_deg` is None when the evidence is incomplete;
    the reason is always named.
    """
    report = {
        "thumb_flexion_plane_deg": None,
        "unmeasured_because": [],
        "derivation": (
            "thumb: digit_axis.elect_closing_axis(Thumb chain, "
            "IndexDistal.tail, normal=None), basis tip-to-target; "
            "fingers: unit(proximal_direction x N) per finger, oriented "
            "so the tip travels volar, then meaned. Positions only: no "
            "bone roll, rest matrix, local X or bend_axis is read."),
        "coordinate_frame": (
            "palm frame (F, S, N) from factory.motion.hand.palm_frame, "
            "origin at the knuckle-row centroid, millimetres"),
        "roll_invariant": True,
        "supersedes": (
            "the bend_axis/x_axis reading of thumb_flexion_plane_deg, "
            "which is SUPERSEDED and NON-AUTHORITATIVE -- see "
            "docs/r14/ZYVRAX-O4-REPAIR.md"),
    }

    missing = []
    chains = {}
    for digit in ("Thumb",) + FINGER_NAMES:
        chain = _chain(bones, digit, frame)
        if chain is None:
            missing.append(digit)
        else:
            chains[digit] = chain
    target_bone = bones.get(TARGET_BONE)
    if target_bone is None or "tail" not in target_bone:
        missing.append(TARGET_BONE + ".tail")
    if missing:
        report["unmeasured_because"] = [
            f"O4 needs complete {JOINTS} chains for Thumb and "
            f"{list(FINGER_NAMES)} plus {TARGET_BONE}.tail; missing: "
            f"{missing}. There is no fallback to bend_axis: falling "
            f"back to the defective operand is how a repaired gate goes "
            f"on reporting the defect."]
        return report

    target = _to_palm(target_bone["tail"], frame)
    try:
        thumb_axis = thumb_opposition_hinge(chains["Thumb"], target)
        per_finger = {name: finger_flexion_hinge(chains[name])
                      for name in FINGER_NAMES}
    except (O4Unmeasured, ValueError) as exc:
        report["unmeasured_because"] = [str(exc)]
        return report

    mean = (0.0, 0.0, 0.0)
    for axis in per_finger.values():
        mean = da.add(mean, axis)
    if da.length(mean) <= 1.0e-9:
        report["unmeasured_because"] = [
            "the three finger flexion hinges cancel, so they name no "
            "common flexion plane to measure the thumb against"]
        return report
    mean = da.unit(mean)

    o4 = _fold(math.degrees(da.angle_between(thumb_axis, mean)))
    report.update({
        "thumb_flexion_plane_deg": round(o4, 6),
        "thumb_hinge_palm": [round(x, 9) for x in thumb_axis],
        "mean_finger_hinge_palm": [round(x, 9) for x in mean],
        "per_finger_hinge_palm": {
            name: [round(x, 9) for x in axis]
            for name, axis in per_finger.items()},
        "finger_hinge_spread_deg": round(max(
            math.degrees(da.angle_between(a, b))
            for a in per_finger.values() for b in per_finger.values()), 6),
        "target": TARGET_BONE + ".tail",
        "basis": "tip-to-target",
        "alternative_reading": {
            "what": ("thumb hinge vs the contract's declared "
                     "opposition_axis, i.e. Gary's wording read "
                     "literally"),
            "measured_deg": 0.0,
            "why_not_implemented": (
                "the declared opposition_axis IS "
                "elect_closing_axis(Thumb, IndexDistal.tail), so this "
                "reading is identically zero and gates on nothing. "
                "Measured against the axis recorded in "
                "tests/fixtures/motion/"
                "zyvrax-thumb-pinch-geometry-8.4.0.json it is 0.000113 "
                "deg (L) / 0.000136 deg (R), which is that fixture's "
                "six-decimal rounding floor."),
        },
    })
    return report
