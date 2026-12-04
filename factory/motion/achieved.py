"""The angles a pose ACHIEVED, measured from the bones -- never from the label.

WHY. Every limb step the probe drives is named for an angle ("arm.elbow_90",
"elbow_90+twist_0"), and the name is a muscle value turned into degrees by an
ASSUMED range (`handprobe.FOREARM_STRETCH_UNIT_DEG`). The first measured run
put `arm.elbow_90` (Forearm Stretch = -1) at about 142 degrees of flexion,
and every report quoted it as 90. A label is not a measurement.

This module reads a `<report>-pose-transforms.json` dump
(`af-unity-pose-transforms/1`, Unity world metres, rows px,py,pz,qx,qy,qz,qw
aligned with `bones[]`) and computes, per pose per side, RELATIVE TO THE
DUMP'S `rest` ROW (the imported bind, so bind = 0):

  elbow_flexion_deg         angle(UpperArm->LowerArm, LowerArm->Hand) minus
                            the bind's; `elbow_flexion_abs_deg` is the angle
                            itself (0 = straight)
  elbow_flexion_signed_deg  the same rotation measured ABOUT THE BIND'S HINGE
                            h = unit(cross(u, f)) carried with the upper arm:
                            positive is flexion toward the anatomical front
                            (the way the bind already bends), negative bends
                            backward. `elbow_bend_sign` is +1 / -1 / 0 (inside
                            BEND_SIGN_DEADBAND_DEG) and `elbow_backward_bend_deg`
                            is how far past straight the forearm went BACKWARD.
                            A bind with a straight elbow has no hinge: these
                            three are UNMEASURED, never guessed.
  forearm_roll_deg          swing-twist: the twist of the Hand relative to the
                            UpperArm about the bind forearm axis, relative to
                            the bind. Positive = PRONATION on either side.
  upperarm_roll_deg         the twist of the UpperArm about its own axis in its
                            parent's frame, relative to the bind. Positive =
                            INTERNAL rotation on either side.
  wrist_flex_deg            the hand axis (Hand -> MiddleProximal) in the
                            LowerArm frame, rotated toward the PALM (positive)
                            or the back of the hand (negative) from the bind.
  wrist_dev_deg             the same toward the index side (radial, positive)
                            or the little-finger side (ulnar, negative).

HANDEDNESS. Signs that name anatomy (pronation, internal rotation, palm) need
the data's chirality: the same algebraic twist is pronation on the Right arm
and supination on the Left, and flips again in a right-handed frame. Unity is
LEFT-handed, which is the default; `left_handed=False` is for a right-handed
source. The side factor is s = (+1 Right, -1 Left) x (+1 left-handed, -1
right-handed); the palm normal is s * cross(hand axis, index - little).

`core()` is the whole geometry on plain lists and is ported LINE FOR LINE into
`unity/bridge/MotionProbe.cs` (the `achieved-angles` region), which the probe's
angle-targeted steps bisect against; `tests/csharp/twist_helpers` compiles the
C# verbatim and checks it against this module on shared fixtures.

`label_check()` is the "mislabelled achieved angle" regression: it parses the
nominal angles out of a label and flags every one the pose did not reach
within a tolerance.

THREE ELBOW DEFINITIONS, NEVER ONE NUMBER (Codex B6 review, 2026-09-29).
`elbow_flexion_abs_deg` is GEOMETRIC (0 = straight), `elbow_flexion_deg` is
BIND-RELATIVE (abs minus the bind's abs), and `elbow_flexion_signed_deg` is a
CONVENTION (rotation about the bind hinge, bind = 0). On a bind already bent
19.8 deg a pose commanded to "elbow_90" reads 109.8 / 90.0 / 90.0 -- and a
report once quoted the signed value as the geometric elbow. Every emitted
document therefore carries a machine-readable `definitions` map, and every
pose side a `validity` map (`validate()`): a signed or twist reading that is
UNDEFINED (no hinge; a singular swing-twist), INVALID (off-axis bend; the
independent decomposition disagrees) or AMBIGUOUS (on the +/-180 branch; the
hinge magnitude disagrees with the geometric angle) is emitted as None with
its raw number kept only inside `validity` -- never a number that reads as a
success. `core()` itself is unchanged (it is the C# parity surface); the
validity layer is Python-side, and the twist check uses the INDEPENDENT
decomposition `factory.limbs.mechoracle.decompose` with its UNDEFINED rule.
"""
from __future__ import annotations

import math
import re

POSE_TRANSFORMS_SCHEMA = "af-unity-pose-transforms/1"
SCHEMA = "af-achieved-angles/1"
SIDES = ("Left", "Right")

#: the core's input slots, in order (index 0 is the UpperArm's PARENT, whose
#: rotation is the frame upperarm_roll is measured in; 4-7 are the digit
#: proximals, whose POSITIONS give the hand axis and the palm)
SLOTS = ("UpperArmParent", "UpperArm", "LowerArm", "Hand",
         "IndexProximal", "MiddleProximal", "RingProximal", "LittleProximal")
#: the core's outputs, in order (NaN = unmeasured)
OUTPUTS = ("elbow_flexion_deg", "elbow_flexion_abs_deg", "elbow_flexion_signed_deg",
           "elbow_bend_sign", "elbow_backward_bend_deg", "forearm_roll_deg",
           "upperarm_roll_deg", "wrist_flex_deg", "wrist_dev_deg")
#: a bind whose |cross(u, f)| is below sin(this) * |u| |f| has no usable hinge
HINGE_MIN_DEG = 1.0
#: |signed flexion| inside this is sign 0
BEND_SIGN_DEADBAND_DEG = 0.5
DEFAULT_TOLERANCE_DEG = 10.0

# --- validity thresholds (validate()); each declared with its reason -------
#: the bend plane cross(u, f) of the POSE may lie at most this far (about the
#: upper arm) from the carried bind hinge before the signed value -- a
#: projection onto that hinge -- stops naming the bend. Within 10 deg the
#: projection moves the magnitude by < 1 deg for any flexion in 5..175 deg;
#: the B6 baseline's angle.elbow_90 sat ~60 deg off and read 105.8 for 109.8.
OFF_AXIS_TOL_DEG = 10.0
#: |signed| (or |the hinge rotation itself|) within this of 180 is on the
#: atan2 branch cut: signed and signed -/+ 360 name the same geometry, so the
#: sign (forward fold vs backward bend) is not measured. 20 deg = twice the
#: off-axis tolerance, the hinge error the reading already admits.
BRANCH_MARGIN_DEG = 20.0
#: on-axis, |signed + bind abs| equals the geometric angle exactly; a larger
#: gap means the hinge projection is not the bend (bound = the off-axis
#: tolerance's worst magnitude error, ~0.8 deg, rounded up)
SIGNED_ABS_TOL_DEG = 1.0
#: the independent swing-twist decomposition's singularity guard -- the same
#: value as factory.limbs.mechruntime.MAX_VALID_SWING_DEG (a test pins it)
TWIST_MAX_VALID_SWING_DEG = 170.0
#: core() twist vs the independent decomposition: both are exact swing-twist
#: on the same transforms, so anything past float noise is a real disagreement
TWIST_AGREE_TOL_DEG = 0.5

VALID, UNMEASURED, UNDEFINED, INVALID, AMBIGUOUS = (
    "VALID", "UNMEASURED", "UNDEFINED", "INVALID", "AMBIGUOUS")
SIGNED_KEYS = ("elbow_flexion_signed_deg", "elbow_bend_sign", "elbow_backward_bend_deg")
TWIST_KEYS = ("forearm_roll_deg", "upperarm_roll_deg")

#: the machine-readable definition of every output, emitted with every document
DEFINITIONS = {
    "elbow_flexion_abs_deg": {
        "kind": "geometric", "zero": "a straight elbow",
        "quantity": "angle(UpperArm->LowerArm, LowerArm->Hand), unsigned, [0, 180]",
        "note": "the elbow's actual angle; the ONLY definition that is 'N deg from straight'"},
    "elbow_flexion_deg": {
        "kind": "bind_relative", "zero": "the bind (the dump's `rest` row)",
        "quantity": "elbow_flexion_abs_deg minus the bind's elbow_flexion_abs_deg",
        "note": "what an `elbow_N` label and the probe's elbow targets mean; on a bent bind it is NOT "
                "the geometric angle (bind 19.8 + 90 relative = 109.8 geometric)"},
    "elbow_flexion_signed_deg": {
        "kind": "convention", "zero": "the bind",
        "quantity": "rotation of the forearm about the BIND hinge unit(cross(u, f)) carried with the upper arm, "
                    "minus the bind's; positive = toward the way the bind bends",
        "note": "a sign convention, not a geometric angle; emitted only when validity is VALID",
        "validity": ["UNDEFINED: bind straight within HINGE_MIN_DEG (no hinge) or a rotation missing",
                     "INVALID: the pose's bend plane is more than OFF_AXIS_TOL_DEG off the bind hinge",
                     "AMBIGUOUS: |signed| or |hinge rotation| within BRANCH_MARGIN_DEG of 180 (branch), or "
                     "| |signed + bind abs| - abs | > SIGNED_ABS_TOL_DEG"]},
    "elbow_bend_sign": {"kind": "convention", "zero": "inside BEND_SIGN_DEADBAND_DEG",
                        "quantity": "sign of elbow_flexion_signed_deg", "validity": "that of the signed value"},
    "elbow_backward_bend_deg": {"kind": "convention", "zero": "not past straight backward",
                                "quantity": "max(0, -(signed rotation about the bind hinge))",
                                "validity": "that of the signed value"},
    "forearm_roll_deg": {
        "kind": "bind_relative_twist", "zero": "the bind",
        "quantity": "swing-twist of LowerArm-in-UpperArm plus Hand-in-LowerArm about the bind forearm axis; "
                    "positive = PRONATION on either side",
        "validity": ["UNDEFINED: the independent decomposition (mechoracle.decompose) of either joint swings "
                     "past TWIST_MAX_VALID_SWING_DEG, or its axis is zero",
                     "INVALID: core and the independent decomposition disagree by > TWIST_AGREE_TOL_DEG"]},
    "upperarm_roll_deg": {
        "kind": "bind_relative_twist", "zero": "the bind",
        "quantity": "swing-twist of UpperArm-in-parent about the bind upper-arm axis; positive = INTERNAL",
        "validity": "as forearm_roll_deg, one joint"},
    "wrist_flex_deg": {"kind": "bind_relative", "zero": "the bind",
                       "quantity": "hand axis toward the palm (+) / back of hand (-) in the LowerArm frame"},
    "wrist_dev_deg": {"kind": "bind_relative", "zero": "the bind",
                      "quantity": "hand axis toward the index (+, radial) / little finger (-, ulnar)"},
}
THRESHOLDS = {"HINGE_MIN_DEG": HINGE_MIN_DEG, "BEND_SIGN_DEADBAND_DEG": BEND_SIGN_DEADBAND_DEG,
              "OFF_AXIS_TOL_DEG": OFF_AXIS_TOL_DEG, "BRANCH_MARGIN_DEG": BRANCH_MARGIN_DEG,
              "SIGNED_ABS_TOL_DEG": SIGNED_ABS_TOL_DEG,
              "TWIST_MAX_VALID_SWING_DEG": TWIST_MAX_VALID_SWING_DEG,
              "TWIST_AGREE_TOL_DEG": TWIST_AGREE_TOL_DEG}
#: the definition an `elbow_N` label is judged against, stated in every check
ELBOW_LABEL_DEFINITION = "elbow_flexion_deg"

NAN = float("nan")


class AchievedError(ValueError):
    pass


# --------------------------------------------------------------------------
# the core -- ported line for line to MotionProbe.cs (achieved-angles region)
# --------------------------------------------------------------------------

def _sub(a, b):
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def _norm(a):
    return math.sqrt(_dot(a, a))


def _unit(a):
    n = _norm(a)
    if not n > 1e-12:
        return None
    return [a[0] / n, a[1] / n, a[2] / n]


def _qnorm(q):
    n = math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
    if not n > 1e-12:
        return None
    return [q[0] / n, q[1] / n, q[2] / n, q[3] / n]


def _qconj(q):
    return [-q[0], -q[1], -q[2], q[3]]


def _qmul(a, b):
    return [a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
            a[3] * b[1] + a[1] * b[3] + a[2] * b[0] - a[0] * b[2],
            a[3] * b[2] + a[2] * b[3] + a[0] * b[1] - a[1] * b[0],
            a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]]


def _rot(q, v):
    """v rotated by the unit quaternion q (Unity's `q * v`)."""
    x, y, z, w = q[0], q[1], q[2], q[3]
    tx = 2.0 * (y * v[2] - z * v[1])
    ty = 2.0 * (z * v[0] - x * v[2])
    tz = 2.0 * (x * v[1] - y * v[0])
    return [v[0] + w * tx + (y * tz - z * ty),
            v[1] + w * ty + (z * tx - x * tz),
            v[2] + w * tz + (x * ty - y * tx)]


def _invrot(q, v):
    return _rot(_qconj(q), v)


def _angle_deg(a, b):
    na, nb = _norm(a), _norm(b)
    if not (na > 1e-12 and nb > 1e-12):
        return NAN
    return math.degrees(math.atan2(_norm(_cross(a, b)), _dot(a, b)))


def _twist_deg(q, axis):
    """Signed twist of q about the unit `axis` (swing-twist), in (-180, 180]."""
    p = q[0] * axis[0] + q[1] * axis[1] + q[2] * axis[2]
    w = q[3]
    if w < 0.0:
        p, w = -p, -w
    return math.degrees(2.0 * math.atan2(p, w))


def _twist_q(q, axis):
    """The twist part of q about the unit `axis`, as a unit quaternion
    (identity when q has no twist component to normalise)."""
    p = q[0] * axis[0] + q[1] * axis[1] + q[2] * axis[2]
    n = math.sqrt(p * p + q[3] * q[3])
    if not n > 1e-12:
        return [0.0, 0.0, 0.0, 1.0]
    return [axis[0] * p / n, axis[1] * p / n, axis[2] * p / n, q[3] / n]


def _hand_point(pos):
    """The hand-axis target: MiddleProximal, else the centroid of the digit
    proximals present (a caller passes the SAME availability for bind and now)."""
    if pos[5] is not None:
        return pos[5]
    got = [pos[i] for i in (4, 6, 7) if pos[i] is not None]
    if not got:
        return None
    return [sum(p[0] for p in got) / len(got), sum(p[1] for p in got) / len(got),
            sum(p[2] for p in got) / len(got)]


def core(bind_pos, bind_rot, now_pos, now_rot, side_sign, handed):
    """The nine OUTPUTS for one side. Every argument list is indexed by SLOTS;
    a missing entry is None. `side_sign` is +1 Right / -1 Left, `handed` +1
    for left-handed (Unity) data, -1 for right-handed. NaN = unmeasured."""
    out = [NAN] * 9
    s = side_sign * handed
    br = [None if q is None else _qnorm(q) for q in bind_rot]
    nr = [None if q is None else _qnorm(q) for q in now_rot]
    have = (bind_pos[1] is not None and bind_pos[2] is not None and bind_pos[3] is not None
            and now_pos[1] is not None and now_pos[2] is not None and now_pos[3] is not None)
    ub = fb = None
    if have:
        ub = _sub(bind_pos[2], bind_pos[1])
        fb = _sub(bind_pos[3], bind_pos[2])
        un = _sub(now_pos[2], now_pos[1])
        fn = _sub(now_pos[3], now_pos[2])
        ab = _angle_deg(ub, fb)
        an = _angle_deg(un, fn)
        if not (math.isnan(ab) or math.isnan(an)):
            out[1] = an
            out[0] = an - ab
            hb = _cross(ub, fb)
            if (br[1] is not None and nr[1] is not None
                    and _norm(hb) >= math.sin(math.radians(HINGE_MIN_DEG)) * _norm(ub) * _norm(fb)
                    and _norm(hb) > 1e-12):
                hn = _rot(nr[1], _invrot(br[1], _unit(hb)))
                sn = math.degrees(math.atan2(_dot(_cross(un, fn), hn), _dot(un, fn)))
                out[2] = sn - ab
                out[3] = 1.0 if out[2] > BEND_SIGN_DEADBAND_DEG else (
                    -1.0 if out[2] < -BEND_SIGN_DEADBAND_DEG else 0.0)
                out[4] = max(0.0, -sn)
    # forearm roll: the Hand relative to the UpperArm about the forearm axis,
    # summed along the chain -- the LowerArm's twist in the UpperArm frame plus
    # the Hand's twist in the LowerArm frame -- so an elbow flexion composed
    # with a wrist flexion does not manufacture a twist neither joint made
    if (fb is not None and br[1] is not None and br[2] is not None and br[3] is not None
            and nr[1] is not None and nr[2] is not None and nr[3] is not None):
        au = _unit(_invrot(br[1], fb))
        al = _unit(_invrot(br[2], fb))
        if au is not None and al is not None:
            dlu = _qmul(_qmul(_qconj(nr[1]), nr[2]), _qconj(_qmul(_qconj(br[1]), br[2])))
            dhl = _qmul(_qmul(_qconj(nr[2]), nr[3]), _qconj(_qmul(_qconj(br[2]), br[3])))
            out[5] = s * (_twist_deg(dlu, au) + _twist_deg(dhl, al))
    # upper-arm roll: the UpperArm relative to its parent, twist about the
    # bind upper-arm axis in the parent's frame
    if ub is not None and br[0] is not None and br[1] is not None and nr[0] is not None and nr[1] is not None:
        a0 = _unit(_invrot(br[0], ub))
        if a0 is not None:
            d = _qmul(_qmul(_qconj(nr[0]), nr[1]), _qconj(_qmul(_qconj(br[0]), br[1])))
            out[6] = s * _twist_deg(d, a0)
    # wrist: the hand axis in the LowerArm's frame against the bind's palm
    # normal (flex) and index-side direction (deviation), both carried by the
    # Hand's own twist about its bind axis (the twist is the forearm roll's,
    # and a palm left behind by it would read pronation as flexion)
    if (br[2] is not None and nr[2] is not None and br[3] is not None and nr[3] is not None
            and bind_pos[3] is not None and now_pos[3] is not None):
        bp = list(bind_pos)
        np_ = list(now_pos)
        for i in (4, 5, 6, 7):
            if bp[i] is None or np_[i] is None:
                bp[i] = None
                np_[i] = None
        mb, mn = _hand_point(bp), _hand_point(np_)
        ib = bp[4]
        kb = bp[7] if bp[7] is not None else bp[6]
        if mb is not None and mn is not None and ib is not None and kb is not None:
            wb = _unit(_sub(mb, bind_pos[3]))
            wn = _unit(_sub(mn, now_pos[3]))
            c = _sub(ib, kb)
            if wb is not None and wn is not None:
                cd = _dot(c, wb)
                cp = _unit([c[0] - cd * wb[0], c[1] - cd * wb[1], c[2] - cd * wb[2]])
                if cp is not None:
                    pc = _cross(wb, cp)
                    pb = [s * pc[0], s * pc[1], s * pc[2]]
                    wbl = _invrot(br[2], wb)
                    dh = _qmul(_qmul(_qconj(nr[2]), nr[3]), _qconj(_qmul(_qconj(br[2]), br[3])))
                    tq = _twist_q(dh, wbl)
                    cbl = _rot(tq, _invrot(br[2], cp))
                    pbl = _rot(tq, _invrot(br[2], pb))
                    wnl = _invrot(nr[2], wn)
                    out[7] = math.degrees(math.atan2(_dot(wnl, pbl), _dot(wnl, wbl)))
                    out[8] = math.degrees(math.atan2(_dot(wnl, cbl), _dot(wnl, wbl)))
    return out


# --------------------------------------------------------------------------
# reading a pose-transforms dump
# --------------------------------------------------------------------------

def _names(doc: dict) -> dict:
    """{humanoid slot: transform name}. The probe writes `humanoid_slots`
    (every mapped slot); an older dump carries `arm_chain_slots` on its
    rest_matrix rows; otherwise the slot name is taken as the bone name."""
    m = doc.get("humanoid_slots")
    if isinstance(m, dict) and m:
        return dict(m)
    for r in doc.get("poses") or []:
        if isinstance(r, dict) and isinstance(r.get("arm_chain_slots"), dict) and r["arm_chain_slots"]:
            return dict(r["arm_chain_slots"])
    return {}


def _index(doc: dict):
    idx, paths = {}, {}
    for i, b in enumerate(doc.get("bones") or []):
        if isinstance(b, dict) and isinstance(b.get("name"), str) and b["name"] not in idx:
            idx[b["name"]] = i
            paths[b["name"]] = b.get("path")
    return idx, paths


def side_names(doc: dict, side: str) -> dict:
    """{SLOTS key: transform name or None} for one side. The UpperArm's parent
    is the parent segment of its recorded path."""
    names = _names(doc)
    idx, paths = _index(doc)
    out = {}
    for key in SLOTS[1:]:
        slot = side + key
        out[key] = names.get(slot, slot)
    parent = None
    path = paths.get(out["UpperArm"])
    if isinstance(path, str) and "/" in path:
        parent = path.split("/")[-2]
    out["UpperArmParent"] = parent
    return {k: (v if v in idx else None) for k, v in out.items()}


def _row_inputs(row: dict, names: dict, idx: dict):
    T = row.get("transforms") or []
    pos, rot = [], []
    for key in SLOTS:
        name = names.get(key)
        i = idx.get(name) if name else None
        if i is None or i >= len(T):
            pos.append(None)
            rot.append(None)
            continue
        t = [float(v) for v in T[i]]
        pos.append(t[0:3])
        rot.append(t[3:7])
    return pos, rot


def _why_unmeasured(key: str, names: dict) -> str:
    need = {"elbow_flexion_deg": ("UpperArm", "LowerArm", "Hand"),
            "elbow_flexion_abs_deg": ("UpperArm", "LowerArm", "Hand"),
            "forearm_roll_deg": ("UpperArm", "LowerArm", "Hand"),
            "upperarm_roll_deg": ("UpperArmParent", "UpperArm", "LowerArm"),
            "wrist_flex_deg": ("LowerArm", "Hand", "IndexProximal"),
            "wrist_dev_deg": ("LowerArm", "Hand", "IndexProximal")}.get(key)
    if key in ("elbow_flexion_signed_deg", "elbow_bend_sign", "elbow_backward_bend_deg"):
        return ("the bind elbow is straight to within %.1f deg (or a rotation is missing), so "
                "it has no hinge to sign the flexion against" % HINGE_MIN_DEG)
    missing = [k for k in (need or ()) if names.get(k) is None]
    if missing:
        return "not in the dump: " + ", ".join(missing)
    if key.startswith("wrist"):
        return "no index/little (or ring) proximal pair to give the palm, or a degenerate hand axis"
    return "degenerate geometry"


# --------------------------------------------------------------------------
# validity -- Python-side only (core() stays the C# parity surface)
# --------------------------------------------------------------------------

def _elbow_validity(bind_pos, bind_rot, now_pos, now_rot, vals) -> dict:
    """The signed-flexion validity (shared by the three SIGNED_KEYS)."""
    abs_now, signed = vals[1], vals[2]
    if math.isnan(abs_now):
        return {"status": UNMEASURED, "reason": "the elbow angle itself is unmeasured"}
    if math.isnan(signed):
        return {"status": UNDEFINED,
                "reason": "the bind elbow is straight to within %.1f deg (or a rotation is missing): there is "
                          "no hinge to sign the flexion against" % HINGE_MIN_DEG}
    ub = _sub(bind_pos[2], bind_pos[1])
    fb = _sub(bind_pos[3], bind_pos[2])
    un = _sub(now_pos[2], now_pos[1])
    fn = _sub(now_pos[3], now_pos[2])
    ab = _angle_deg(ub, fb)
    hb = _unit(_cross(ub, fb))
    hn = _rot(_qnorm(now_rot[1]), _invrot(_qnorm(bind_rot[1]), hb))
    hinge_rot = signed + ab              # the rotation about the bind hinge, pose itself
    rec = {"raw_signed_deg": round(signed, 4), "hinge_rotation_deg": round(hinge_rot, 4),
           "bind_abs_deg": round(ab, 4), "off_axis_deg": None}
    n = _cross(un, fn)
    if _norm(n) >= math.sin(math.radians(HINGE_MIN_DEG)) * _norm(un) * _norm(fn) and _norm(n) > 1e-12:
        c = min(1.0, abs(_dot(n, hn)) / _norm(n))
        rec["off_axis_deg"] = round(math.degrees(math.acos(c)), 4)
        if rec["off_axis_deg"] > OFF_AXIS_TOL_DEG:
            rec.update(status=INVALID,
                       reason="off-axis bend: the pose's bend plane is %.2f deg from the bind hinge (tolerance "
                              "%.1f); the signed value is a projection, not the bend" % (rec["off_axis_deg"],
                                                                                         OFF_AXIS_TOL_DEG))
            return rec
    if abs(signed) > 180.0 - BRANCH_MARGIN_DEG or abs(hinge_rot) > 180.0 - BRANCH_MARGIN_DEG:
        rec.update(status=AMBIGUOUS,
                   reason="branch: signed %.2f (hinge rotation %.2f) is within %.1f deg of 180, where %.2f names "
                          "the same geometry; forward fold vs backward bend is not measured"
                          % (signed, hinge_rot, BRANCH_MARGIN_DEG, signed - math.copysign(360.0, signed)))
        return rec
    if abs(abs(hinge_rot) - abs_now) > SIGNED_ABS_TOL_DEG:
        rec.update(status=AMBIGUOUS,
                   reason="the hinge rotation |%.2f| disagrees with the geometric angle %.2f by more than %.1f deg"
                          % (hinge_rot, abs_now, SIGNED_ABS_TOL_DEG))
        return rec
    rec.update(status=VALID, reason=None)
    return rec


def _q_wxyz(q):
    import numpy as np
    v = np.array([q[3], q[0], q[1], q[2]], float)
    return v / np.linalg.norm(v)


def _twist_validity(core_value, joints, axis_world, s) -> dict:
    """Validate a core() twist against mechoracle.decompose, joint by joint.
    `joints` is [(parent_bind, child_bind, parent_now, child_now)] (x,y,z,w)."""
    import numpy as np
    from factory.limbs import mechoracle as O
    if math.isnan(core_value):
        return {"status": UNMEASURED, "reason": "unmeasured by core()"}
    if any(q is None for j in joints for q in j) or axis_world is None:
        return {"status": UNMEASURED, "reason": "a rotation the independent decomposition needs is missing"}
    total, parts = 0.0, []
    for pb, cb, pn, cn in joints:
        cb_ = _q_wxyz(cb)
        axis = O.qrot(O.qconj(cb_), np.asarray(axis_world, float))
        d = O.decompose(O.relative(_q_wxyz(pb), cb_, _q_wxyz(pn), _q_wxyz(cn)), axis, TWIST_MAX_VALID_SWING_DEG)
        parts.append({"valid": d["valid"], "twist_deg": None if d["twist_deg"] is None else round(d["twist_deg"], 4),
                      "swing_deg": None if d["swing_deg"] is None else round(d["swing_deg"], 4)})
        if not d["valid"]:
            return {"status": UNDEFINED, "raw_deg": round(core_value, 4), "independent": parts,
                    "reason": "independent swing-twist decomposition " + str(d["reason"])}
        total += d["twist_deg"]
    indep = s * total
    gap = O.wrap(indep - core_value)
    rec = {"raw_deg": round(core_value, 4), "independent_deg": round(O.wrap(indep), 4),
           "independent": parts, "disagreement_deg": round(gap, 4)}
    if abs(gap) > TWIST_AGREE_TOL_DEG:
        rec.update(status=INVALID, reason="core %.3f vs independent decomposition %.3f: %.3f deg apart (tolerance "
                                          "%.2f)" % (core_value, indep, gap, TWIST_AGREE_TOL_DEG))
    else:
        rec.update(status=VALID, reason=None)
    return rec


def validate(bind_pos, bind_rot, now_pos, now_rot, side_sign, handed, vals=None) -> dict:
    """{output key: {"status", "reason", ...}} for one side's core() values.
    VALID means the number names what DEFINITIONS says; anything else is not
    a measurement of it and is emitted as None by side_angles()."""
    if vals is None:
        vals = core(bind_pos, bind_rot, now_pos, now_rot, side_sign, handed)
    s = side_sign * handed
    out = {}
    for key, v in zip(OUTPUTS, vals):
        if key in ("elbow_flexion_deg", "elbow_flexion_abs_deg", "wrist_flex_deg", "wrist_dev_deg"):
            out[key] = ({"status": UNMEASURED, "reason": "unmeasured by core()"} if math.isnan(v)
                        else {"status": VALID, "reason": None})
    elbow = _elbow_validity(bind_pos, bind_rot, now_pos, now_rot, vals)
    for key in SIGNED_KEYS:
        out[key] = dict(elbow)
    br = [None if q is None else list(q) for q in bind_rot]
    nr = [None if q is None else list(q) for q in now_rot]
    fore_axis = (None if bind_pos[2] is None or bind_pos[3] is None else _sub(bind_pos[3], bind_pos[2]))
    up_axis = (None if bind_pos[1] is None or bind_pos[2] is None else _sub(bind_pos[2], bind_pos[1]))
    out["forearm_roll_deg"] = _twist_validity(
        vals[5], [(br[1], br[2], nr[1], nr[2]), (br[2], br[3], nr[2], nr[3])], fore_axis, s)
    out["upperarm_roll_deg"] = _twist_validity(
        vals[6], [(br[0], br[1], nr[0], nr[1])], up_axis, s)
    return out


def side_angles(bind_pos, bind_rot, now_pos, now_rot, side: str, *, left_handed: bool = True,
                names: dict | None = None) -> dict:
    ss, hh = 1 if side == "Right" else -1, 1 if left_handed else -1
    vals = core(bind_pos, bind_rot, now_pos, now_rot, ss, hh)
    validity = validate(bind_pos, bind_rot, now_pos, now_rot, ss, hh, vals)
    out, why = {}, {}
    for key, v in zip(OUTPUTS, vals):
        st = validity.get(key, {}).get("status", VALID)
        if math.isnan(v):
            out[key] = None
            why[key] = _why_unmeasured(key, names or {})
        elif st in (UNDEFINED, INVALID, AMBIGUOUS):
            # the raw number stays inside `validity` -- never as the value
            out[key] = None
            why[key] = "%s: %s" % (st, validity[key]["reason"])
        elif key == "elbow_bend_sign":
            out[key] = int(v)
        else:
            out[key] = round(v, 4)
    if why:
        out["unmeasured"] = why
    out["validity"] = validity
    return out


def achieved(doc: dict, *, left_handed: bool = True) -> dict:
    """Every pose row of a pose-transforms dump, both sides, against its
    single `rest` row."""
    if not isinstance(doc, dict) or doc.get("schema") != POSE_TRANSFORMS_SCHEMA:
        raise AchievedError("not a %s dump" % POSE_TRANSFORMS_SCHEMA)
    rows = [r for r in doc.get("poses") or [] if isinstance(r, dict)]
    rest = [r for r in rows if r.get("source") == "rest"]
    if len(rest) != 1:
        raise AchievedError("the dump holds %d `rest` rows; the bind needs exactly one" % len(rest))
    idx, _ = _index(doc)
    names = {side: side_names(doc, side) for side in SIDES}
    bind = {side: _row_inputs(rest[0], names[side], idx) for side in SIDES}
    poses = []
    for r in rows:
        sides = {}
        for side in SIDES:
            np_, nr = _row_inputs(r, names[side], idx)
            sides[side] = side_angles(bind[side][0], bind[side][1], np_, nr, side,
                                      left_handed=left_handed, names=names[side])
        label = r.get("sweep") if r.get("source") == "sweep" else (r.get("case") or r.get("source"))
        poses.append({"source": r.get("source"), "sweep": r.get("sweep"), "case": r.get("case"),
                      "label": label, "sides": sides})
    return {"schema": SCHEMA, "probe_version": doc.get("probe_version"),
            "relative_to": "the dump's `rest` row (bind.imported): bind = 0",
            "handedness": "left" if left_handed else "right",
            "definitions": DEFINITIONS, "validity_thresholds": THRESHOLDS,
            "elbow_label_definition": ELBOW_LABEL_DEFINITION,
            "bones": names, "poses": poses}


# --------------------------------------------------------------------------
# the label check
# --------------------------------------------------------------------------

_NUM = r"(\d+(?:\.\d+)?)"
_LABEL_RULES = (
    (re.compile(r"^elbow_%s$" % _NUM), "elbow_flexion_deg", 1.0),
    (re.compile(r"^pronate_%s$" % _NUM), "forearm_roll_deg", 1.0),
    (re.compile(r"^supinate_%s$" % _NUM), "forearm_roll_deg", -1.0),
    (re.compile(r"^wrist_flex_%s$" % _NUM), "wrist_flex_deg", 1.0),
    (re.compile(r"^wrist_extend_%s$" % _NUM), "wrist_flex_deg", -1.0),
    (re.compile(r"^wrist_radial_%s$" % _NUM), "wrist_dev_deg", 1.0),
    (re.compile(r"^wrist_ulnar_%s$" % _NUM), "wrist_dev_deg", -1.0),
    (re.compile(r"^upperarm_twist_in_%s$" % _NUM), "upperarm_roll_deg", 1.0),
    (re.compile(r"^upperarm_twist_out_%s$" % _NUM), "upperarm_roll_deg", -1.0),
)


def nominal_angles(pose_label: str) -> dict:
    """{achieved key: nominal degrees} parsed from a label. `twist_-1` and the
    like are MUSCLE values, not angles, and are listed as not angles."""
    nominal, ignored = {}, []
    for token in str(pose_label or "").split("+"):
        # strip namespace prefixes ("angle.", "arm.", "wrist."), keep decimals
        tail = re.match(r"^(?:[a-z]+\.)*(.*)$", token.strip()).group(1)
        matched = False
        for rx, key, sign in _LABEL_RULES:
            m = rx.match(tail)
            if m:
                nominal[key] = sign * float(m.group(1))
                matched = True
                break
        if not matched and tail:
            ignored.append(tail)
    return {"nominal": nominal, "not_angles": ignored}


def label_check(pose_label: str, achieved_sides: dict,
                tolerance_deg: float = DEFAULT_TOLERANCE_DEG) -> dict:
    """Does the pose reach what its label says? `achieved_sides` is
    {side: side_angles(...)} (one pose of `achieved()`), or a single side's
    dict. A nominal whose achieved value differs by more than
    `tolerance_deg` is FLAGGED; an unmeasured one is UNMEASURED, never OK.

    Each check names the DEFINITION it judged (`judged_definition`, from
    DEFINITIONS) and reports the other elbow definitions beside it. A twist
    target (pronate/supinate/upperarm_twist) is judged only on a VALID
    measurement: INVALID/UNDEFINED/AMBIGUOUS -- or no validity record at all,
    since a bare number cannot show it was checked -- is UNMEASURED, never
    reached and never mislabelled. An `elbow_N` whose VALID signed reading
    says the elbow bent BACKWARD is MISLABELLED whatever its magnitude."""
    parsed = nominal_angles(pose_label)
    sides = achieved_sides
    if isinstance(achieved_sides, dict) and any(k in achieved_sides for k in OUTPUTS):
        sides = {"-": achieved_sides}
    checks, flagged, unmeasured = [], [], []
    for side, vals in sorted((sides or {}).items()):
        vals = vals or {}
        validity = vals.get("validity") if isinstance(vals.get("validity"), dict) else {}
        for key, nominal in sorted(parsed["nominal"].items()):
            got = vals.get(key)
            row = {"side": side, "key": key, "judged_definition": key,
                   "definition_kind": DEFINITIONS.get(key, {}).get("kind"),
                   "nominal_deg": nominal, "achieved_deg": got}
            v = validity.get(key) or {}
            if v:
                row["validity"] = v.get("status")
            if key == "elbow_flexion_deg":
                sv = validity.get("elbow_flexion_signed_deg") or {}
                row["other_definitions"] = {
                    "elbow_flexion_abs_deg": vals.get("elbow_flexion_abs_deg"),
                    "elbow_flexion_signed_deg": vals.get("elbow_flexion_signed_deg"),
                    "elbow_flexion_signed_validity": sv.get("status", UNMEASURED),
                    "elbow_flexion_signed_reason": sv.get("reason")}
            if key in TWIST_KEYS and (v.get("status") != VALID):
                row["status"] = "UNMEASURED"
                row["achieved_deg"] = None
                row["reason"] = ("%s: %s" % (v["status"], v.get("reason")) if v
                                 else "no validity record: a twist is judged only on a validated measurement")
                unmeasured.append(row)
            elif got is None:
                row["status"] = "UNMEASURED"
                if v.get("reason"):
                    row["reason"] = v["reason"]
                unmeasured.append(row)
            else:
                row["difference_deg"] = round(got - nominal, 4)
                row["status"] = "OK" if abs(got - nominal) <= tolerance_deg else "MISLABELLED"
                if (key == "elbow_flexion_deg" and nominal > 0
                        and row["other_definitions"]["elbow_flexion_signed_validity"] == VALID
                        and vals.get("elbow_bend_sign") == -1):
                    row["status"] = "MISLABELLED"
                    row["reason"] = ("the VALID signed reading %.2f says the elbow bent BACKWARD"
                                     % vals.get("elbow_flexion_signed_deg"))
                if row["status"] == "MISLABELLED":
                    flagged.append(row)
            checks.append(row)
    status = ("NO_ANGLE_IN_LABEL" if not parsed["nominal"] else
              "MISLABELLED" if flagged else "UNMEASURED" if unmeasured else "OK")
    return {"label": pose_label, "tolerance_deg": tolerance_deg, "nominal": parsed["nominal"],
            "not_angles": parsed["not_angles"], "checks": checks, "flagged": flagged,
            "unmeasured": unmeasured, "status": status,
            "elbow_label_definition": ELBOW_LABEL_DEFINITION}


def label_report(doc: dict, *, tolerance_deg: float = DEFAULT_TOLERANCE_DEG,
                 left_handed: bool = True) -> dict:
    """`label_check` over every sweep row of a dump; MISLABELLED rows listed."""
    a = achieved(doc, left_handed=left_handed)
    rows = [label_check(p["label"], p["sides"], tolerance_deg) for p in a["poses"]
            if p["source"] == "sweep"]
    return {"schema": "af-achieved-label-check/1", "tolerance_deg": tolerance_deg,
            "elbow_label_definition": ELBOW_LABEL_DEFINITION,
            "definitions": {k: DEFINITIONS[k] for k in sorted({r[1] for r in _LABEL_RULES})},
            "rows": rows, "mislabelled": [r["label"] for r in rows if r["status"] == "MISLABELLED"],
            "unmeasured": [r["label"] for r in rows if r["status"] == "UNMEASURED"]}


# --------------------------------------------------------------------------
# the AUTHORED HINGE, scored (not the rest triangle, not Unity's own axis)
# --------------------------------------------------------------------------
#
# The arm process authors ONE hinge per arm (armprocess `hinge` block: the
# unit of `cross(upper direction, authored forward)`, its frame declared, its
# source file hash-bound). Unity's Mecanim derives its OWN elbow axis. This
# section scores what Unity actually did AGAINST THE AUTHORED HINGE and does
# not redefine the expected hinge to whatever Unity produced.
#
# CONSISTENT FRAME, UPPER ARM SEPARATED FROM ELBOW. Every pose is measured in
# the UpperArm's OWN frame: the forearm vector and the upper-arm vector are
# rotated by the inverse of that pose's UpperArm world rotation. Whatever the
# shoulder did -- swing, twist, or both -- cancels; what remains is the elbow.
# The authored hinge lives in that same frame (it is rigid with the upper arm
# at the bind: `hinge_local = qUpperArm_bind^-1 * hinge_unity_bind`).
#
# EQUAL ABSOLUTE FLEXION. The prediction rotates the BIND forearm about the
# authored hinge until its absolute angle to the upper arm equals the pose's
# MEASURED absolute flexion (bones, never the label), keeping the bind's
# out-of-plane carrying component under the one hinge; the forward-going
# solution is the one taken. Unity's measured forearm is compared with that
# prediction: wrist residual in mm at the pose's own forearm length, and the
# angle between the two bend-plane normals. The thresholds are declared below
# and returned with every report; a pose Unity could not reach is reported,
# never dropped, and a missing pose keeps the verdict UNMEASURED.

HINGE_SCHEMA = "af-arm-hinge/1"
HINGE_REPORT_SCHEMA = "af-unity-hinge-report/1"
#: Unity's bend plane may differ from the authored plane by at most this
#: (degrees). At a 300 mm forearm 2 deg is ~10 mm of wrist path.
HINGE_PLANE_TOL_DEG = 2.0
#: wrist path residual against the authored-hinge prediction (mm). 6 mm on a
#: ~300 mm forearm is ~1.1 deg. PROPOSED (an authoring decision, not Gary-ratified).
HINGE_WRIST_TOL_MM = 6.0
#: the authored upper-arm direction mapped into the Unity frame must equal the
#: Unity bind's own (degrees): the check that the DECLARED FRAME is the real one.
HINGE_FRAME_TOL_DEG = 0.5
#: below this the bend plane is not defined well enough to be scored
HINGE_MIN_FLEXION_DEG = 10.0
#: the ladder targets (flexion FROM THE BIND, the probe's label definition), and the labels the
#: probe gives them (angle-targeted: the probe bisects to the ACHIEVED angle, so the label is
#: near the truth). The prediction itself is made at the pose's measured ABSOLUTE flexion.
HINGE_LADDER = {30: "angle.elbow_30", 60: "angle.elbow_60", 90: "angle.elbow_90", 120: "angle.elbow_120"}
HINGE_COMBINED = ("arm.overhead+elbow_90", "wrist.flex+elbow_90", "angle.elbow_90+pronate_90",
                  "angle.elbow_90+supinate_90", "hand.fist+elbow_90")
HINGE_LADDER_TOL_DEG = 3.0
#: THE NEUTRAL MUST BE THE APPROVED NEUTRAL. The hinge is scored in the UpperArm's own
#: frame, which hides a rolled upper arm; so the pose that reproduces the imported bind
#: (`roundtrip.preserved`) is measured too: the UpperArm may not have rolled or swung away
#: from the bind by more than this (degrees), and the wrist may not have moved by more than
#: `HINGE_WRIST_TOL_MM` (joint placement). A hinge aligned in the bone frame only because
#: the upper arm was rolled off its bind is a trade, not a match.
HINGE_NEUTRAL_TOL_DEG = 1.0
HINGE_NEUTRAL_LABEL = "roundtrip.preserved"


class HingeRecordError(AchievedError):
    """The hinge record cannot be scored (malformed, or its frame is not the data's)."""


def _matvec(m, v):
    return [_dot(m[0], v), _dot(m[1], v), _dot(m[2], v)]


def _det3(m):
    return _dot(m[0], _cross(m[1], m[2]))


def hinge_frame_matrix(hinge: dict):
    """The declared authored-frame -> Unity avatar-root frame matrix, checked to
    be a finite orthonormal 3x3 (a reflection when a right-handed authoring frame
    is mapped into Unity's left-handed one). Anything else is refused, never
    repaired."""
    frame = (hinge or {}).get("frame")
    m = frame.get("authored_to_unity") if isinstance(frame, dict) else None
    ok = (isinstance(m, list) and len(m) == 3 and all(isinstance(r, list) and len(r) == 3 for r in m)
          and all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
                  for r in m for x in r))
    if not ok:
        raise HingeRecordError("hinge.frame.authored_to_unity must be a finite 3x3 matrix")
    for i in range(3):
        for j in range(3):
            if abs(_dot(m[i], m[j]) - (1.0 if i == j else 0.0)) > 1e-6:
                raise HingeRecordError("hinge.frame.authored_to_unity is not orthonormal")
    return [[float(x) for x in r] for r in m]


def _hinge_vec(side_rec, key, side):
    v = (side_rec or {}).get(key)
    if not (isinstance(v, list) and len(v) == 3 and all(isinstance(x, (int, float)) and not isinstance(x, bool)
                                                        and math.isfinite(x) for x in v)):
        raise HingeRecordError("hinge.sides.%s.%s must be a finite 3-vector" % (side, key))
    u = _unit([float(x) for x in v])
    if u is None:
        raise HingeRecordError("hinge.sides.%s.%s has no direction" % (side, key))
    return u


def _plane_normal(points):
    """Unit normal of the least-squares plane through `points` (smallest
    eigenvector of the scatter matrix; numpy)."""
    import numpy as np
    p = np.asarray(points, dtype=float)
    c = p - p.mean(axis=0)
    w, v = np.linalg.eigh(c.T @ c)
    return [float(x) for x in v[:, 0]], float(math.sqrt(max(w[0], 0.0) / len(p)))


def _axis_gap(a, b):
    """Unsigned angle between two AXES (degrees)."""
    d = abs(_dot(a, b))
    return math.degrees(math.acos(max(-1.0, min(1.0, d))))


def _roll_between(a, b, about):
    """Signed roll (degrees, in (-90, 90]) about the unit `about` that carries axis `a`
    onto axis `b` (both taken as AXES, so the smaller of the two equivalent rolls),
    measured in the numerics of the frame the vectors are in. Zero = coincident."""
    def flat(v):
        d = _dot(v, about)
        return [v[i] - d * about[i] for i in range(3)]
    pa, pb = flat(a), flat(b)
    if _dot(pa, pb) < 0:
        pa = [-x for x in pa]
    return math.degrees(math.atan2(_dot(_cross(pa, pb), about), _dot(pa, pb)))


def secant_reference_roll(trial_a, trial_b):
    """The reference UpperArm roll (degrees) that closes the measured hinge gap,
    from TWO Unity runs on the same candidate. Each trial is `(reference_roll_deg,
    roll_to_hinge_deg)` for one side (`hinge_report(...)["sides"][side]
    ["ladder_path_plane"]["roll_to_hinge_deg"]`). The relation is measured, not
    assumed: no per-side sign convention enters, only the two observations. Returns
    (roll, slope); refuses a flat or sign-inconsistent pair (the run did not move the
    hinge, so nothing was learned)."""
    (r0, g0), (r1, g1) = trial_a, trial_b
    if abs(r1 - r0) < 1e-6 or abs(g1 - g0) < 1e-3:
        raise AchievedError("the two trials did not move the hinge: no reference roll can be inferred")
    slope = (g1 - g0) / (r1 - r0)
    return r0 - g0 / slope, slope


def _rodrigues(v, axis, radians):
    c, s = math.cos(radians), math.sin(radians)
    k = _cross(axis, v)
    d = _dot(axis, v)
    return [v[i] * c + k[i] * s + axis[i] * d * (1 - c) for i in range(3)]


def _predict_forearm(u, f, h, fwd, phi_deg):
    """Rotate the bind forearm `f` about the hinge `h` (perpendicular to the upper
    arm `u`) until angle(u, f') == phi_deg, taking the forward-going solution
    (larger component along `fwd`). Returns (f', delta_deg, reachable)."""
    a, b = _dot(u, f), _dot(u, _cross(h, f))
    amp = math.hypot(a, b)
    if amp <= 1e-9:
        return list(f), 0.0, False
    want = math.cos(math.radians(phi_deg))
    reachable = abs(want) <= amp + 1e-9
    base = math.atan2(b, a)
    spread = math.acos(max(-1.0, min(1.0, want / amp)))
    cands = []
    for d in (base + spread, base - spread):
        d = (d + math.pi) % (2 * math.pi) - math.pi
        cands.append((d, _rodrigues(f, h, d)))
    cands.sort(key=lambda c: -_dot(c[1], fwd))
    return cands[0][1], math.degrees(cands[0][0]), reachable


def hinge_report(doc: dict, hinge: dict) -> dict:
    """Score every pose of a pose-transforms dump against the AUTHORED hinge.
    `hinge` is the process record's `hinge` block (`HINGE_SCHEMA`). Raises
    HingeRecordError when the declared frame is not the dump's frame."""
    if not isinstance(doc, dict) or doc.get("schema") != POSE_TRANSFORMS_SCHEMA:
        raise AchievedError("not a %s dump" % POSE_TRANSFORMS_SCHEMA)
    if not isinstance(hinge, dict) or hinge.get("schema") != HINGE_SCHEMA:
        raise HingeRecordError("hinge record missing or not %s" % HINGE_SCHEMA)
    M = hinge_frame_matrix(hinge)
    rows = [r for r in doc.get("poses") or [] if isinstance(r, dict)]
    rest = [r for r in rows if r.get("source") == "rest"]
    if len(rest) != 1:
        raise AchievedError("the dump holds %d `rest` rows; the bind needs exactly one" % len(rest))
    idx, _ = _index(doc)
    out_sides = {}
    for side in SIDES:
        nm = side_names(doc, side)
        if not all(nm.get(k) for k in ("UpperArm", "LowerArm", "Hand")):
            raise HingeRecordError("%s arm chain is not in the dump" % side)
        rec = (hinge.get("sides") or {}).get(side)
        h_auth = _hinge_vec(rec, "hinge", side)
        u_auth = _hinge_vec(rec, "upper_direction", side)
        fwd_auth = _hinge_vec(rec, "forward", side)
        h_b, u_authU, fwd_b = (_unit(_matvec(M, v)) for v in (h_auth, u_auth, fwd_auth))
        # A mapping that only agrees on the upper arm could still differ by a roll about it or by a
        # mirror. The declared frame's own up and forward must land on Unity's +Y and +Z, and the
        # matrix must be the reflection the declaration says (determinant -1 for a RH -> LH change).
        fr = hinge.get("frame") or {}
        for name, want in (("up", [0.0, 1.0, 0.0]), ("forward", [0.0, 0.0, 1.0])):
            if isinstance(fr.get(name), (list, tuple)) and len(fr[name]) == 3:
                got = _unit(_matvec(M, [float(c) for c in fr[name]]))
                if _angle_deg(got, want) > HINGE_FRAME_TOL_DEG:
                    raise HingeRecordError(
                        "%s: the declared frame's %s maps to %s, not Unity %s: the declared matrix is not this "
                        "data's frame (a mapping that agrees on the upper arm alone can differ by a roll or a mirror)"
                        % (side, name, [round(c, 4) for c in got], want))
        det = (M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1])
               - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
               + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0]))
        if fr.get("handedness") == "right" and det > 0:
            raise HingeRecordError("%s: a right-handed authored frame mapped into Unity (left-handed) must be a "
                                   "reflection; the declared matrix has determinant %+.0f" % (side, det))

        def chain(row, nm=nm):
            T = row["transforms"]
            g = lambda k: [float(x) for x in T[idx[nm[k]]]]
            U, L, H = g("UpperArm"), g("LowerArm"), g("Hand")
            return U[0:3], U[3:7], L[0:3], H[0:3]
        pS, qU, pE, pW = chain(rest[0])
        u_b = _unit(_sub(pE, pS))
        frame_gap = _angle_deg(u_authU, u_b)
        if not frame_gap <= HINGE_FRAME_TOL_DEG:
            raise HingeRecordError(
                "%s: the authored upper direction mapped by the declared frame is %.3f deg from the "
                "Unity bind's upper arm (limit %.1f): the declared frame is not this data's frame"
                % (side, frame_gap, HINGE_FRAME_TOL_DEG))
        if abs(_dot(h_b, u_b)) > math.sin(math.radians(HINGE_FRAME_TOL_DEG)) + 1e-9:
            raise HingeRecordError("%s: the authored hinge is not perpendicular to the upper arm" % side)
        h_loc = _invrot(qU, h_b)
        fwd_loc = _invrot(qU, fwd_b)
        u_loc = _invrot(qU, u_b)
        f_loc = _invrot(qU, _sub(pW, pE))
        f_len0 = _norm(f_loc)
        f_unit0 = [c / f_len0 for c in f_loc]
        bind_abs = _angle_deg(u_loc, f_loc)
        f_fwd0 = _dot(f_unit0, fwd_loc)
        poses, ladder_pts = [], []
        neutral_row = None
        for r in rows:
            if r.get("case") == HINGE_NEUTRAL_LABEL and r.get("source") == "rest_matrix":
                neutral_row = r
            if r.get("source") == "rest" and r is not rest[0]:
                continue
            try:
                pS2, qU2, pE2, pW2 = chain(r)
            except (KeyError, IndexError, TypeError, ValueError):
                continue
            uu = _invrot(qU2, _sub(pE2, pS2))
            ff = _invrot(qU2, _sub(pW2, pE2))
            phi = _angle_deg(uu, ff)
            label = r.get("sweep") if r.get("source") == "sweep" else (r.get("case") or r.get("source"))
            row = {"label": label, "source": r.get("source"), "measured_abs_flexion_deg": phi,
                   # the probe's angle labels name flexion RELATIVE TO THE BIND (achieved.ELBOW_LABEL_DEFINITION)
                   "measured_flexion_from_bind_deg": phi - bind_abs}
            if not (phi == phi) or _norm(uu) < 1e-9 or _norm(ff) < 1e-9:
                row["status"] = "UNMEASURED"
                poses.append(row)
                continue
            uh, fh = _unit(uu), _unit(ff)
            pred, delta, reachable = _predict_forearm(u_loc, f_unit0, h_loc, fwd_loc, phi)
            pred = [c * _norm(ff) for c in pred]
            resid = _sub(ff, pred)
            n_meas = _unit(_cross(uh, fh))
            n_pred = _unit(_cross(u_loc, _unit(pred)))
            scored = phi >= HINGE_MIN_FLEXION_DEG and n_meas is not None and n_pred is not None
            # the best ANY hinge-only elbow about this hinge can do at this flexion: the forearm
            # confined to the plane perpendicular to the hinge (the bind's carrying component
            # cannot be carried by a single hinge muscle)
            w_ax = _unit(_cross(h_loc, u_loc))
            planar = [[math.cos(math.radians(phi)) * u_loc[i] + sg * math.sin(math.radians(phi)) * w_ax[i]
                       for i in range(3)] for sg in (1.0, -1.0)]
            planar.sort(key=lambda c: -_dot(c, fwd_loc))
            best = [c * _norm(ff) for c in planar[0]]
            row.update({
                "status": "SCORED" if scored else "BELOW_MIN_FLEXION",
                "predicted_hinge_rotation_deg": delta, "flexion_reachable_with_carrying": reachable,
                "wrist_residual_mm": _norm(resid) * 1000.0,
                # split along / across the authored hinge: the along-hinge part is what a hinge-only
                # elbow cannot make (the bind forearm's carrying component), the rest is the path itself
                "hinge_only_floor_mm": _norm(_sub(pred, best)) * 1000.0,
                "beyond_floor_mm": _norm(_sub(ff, best)) * 1000.0,
                "wrist_residual_along_hinge_mm": _dot(resid, h_loc) * 1000.0,
                "wrist_residual_in_plane_mm": _norm([resid[i] - _dot(resid, h_loc) * h_loc[i] for i in range(3)]) * 1000.0,
                "plane_vs_authored_prediction_deg": _axis_gap(n_meas, n_pred) if n_meas and n_pred else None,
                "plane_vs_hinge_deg": _axis_gap(n_meas, h_loc) if n_meas else None,
                "forearm_direction_gap_deg": _angle_deg(ff, pred),
                # the forearm moves toward the authored front (or not) exactly as predicted
                "forward_sense_ok": (_dot(fh, fwd_loc) - f_fwd0) * (_dot(_unit(pred), fwd_loc) - f_fwd0) >= 0.0,
                "upper_arm_shift_mm": _norm(_sub(uu, u_loc)) * 1000.0,
                "forearm_local_unit": fh})
            poses.append(row)
            if scored and r.get("source") == "sweep" and str(label).startswith("angle.elbow"):
                ladder_pts.append(fh)
        plane = None
        if len(ladder_pts) >= 4:
            n, rms = _plane_normal(ladder_pts)
            plane = {"points": len(ladder_pts), "normal_upper_local": n, "rms": rms,
                     "angle_to_hinge_deg": _axis_gap(n, h_loc),
                     "roll_to_hinge_deg": _roll_between(n, h_loc, _unit(u_loc))}
        neutral = None
        if neutral_row is not None:
            try:
                _pS3, qU3, _pE3, pW3 = chain(neutral_row)
                q_loc = _qnorm(_qmul(_qconj(qU), qU3))
                w_abs = abs(q_loc[3])
                swing_twist = _twist_deg(q_loc, _unit(u_loc))
                total = math.degrees(2.0 * math.acos(max(-1.0, min(1.0, w_abs))))
                neutral = {
                    "label": HINGE_NEUTRAL_LABEL,
                    "upper_arm_roll_deg": swing_twist,
                    "upper_arm_total_rotation_deg": total,
                    "wrist_shift_mm": _norm(_sub(pW3, pW)) * 1000.0,
                    "elbow_shift_mm": _norm(_sub(_pE3, pE)) * 1000.0,
                    "world_plane_vs_authored_deg": (
                        _axis_gap(_rot(qU3, plane["normal_upper_local"]), h_b) if plane else None)}
            except (KeyError, IndexError, TypeError, ValueError):
                neutral = None
        carrying = math.degrees(math.asin(max(-1.0, min(1.0, _dot(f_unit0, h_loc)))))
        out_sides[side] = {"authored_hinge_unity_bind": h_b, "authored_hinge_upper_local": h_loc,
                           "bind_abs_flexion_deg": bind_abs, "frame_check_deg": frame_gap,
                           "neutral": neutral,
                           "bind_carrying_angle_deg": carrying,
                           "bind_carrying_offset_mm": f_len0 * 1000.0 * math.sin(math.radians(abs(carrying))),
                           "forearm_length_mm": f_len0 * 1000.0, "poses": poses, "ladder_path_plane": plane}
    return {"schema": HINGE_REPORT_SCHEMA, "hinge_source": hinge.get("source"),
            "hinge_candidate_sha256": hinge.get("candidate_sha256"),
            "frame": hinge.get("frame"),
            "method": "every pose measured in its own UpperArm frame (shoulder swing and twist cancel); "
                      "prediction = bind forearm rotated about the AUTHORED hinge to the pose's MEASURED "
                      "absolute flexion, carrying component kept, forward solution",
            "tolerances": {"plane_deg": HINGE_PLANE_TOL_DEG, "wrist_mm": HINGE_WRIST_TOL_MM,
                           "frame_deg": HINGE_FRAME_TOL_DEG, "min_flexion_deg": HINGE_MIN_FLEXION_DEG,
                           "neutral_deg": HINGE_NEUTRAL_TOL_DEG,
                           "ladder_flexion_tol_deg": HINGE_LADDER_TOL_DEG},
            "sides": out_sides}


def hinge_verdict(report: dict) -> dict:
    """PASS / FAIL / UNMEASURED for a `hinge_report`; never PASS on a subset.

    Four requirements, all of which must hold. NOTE the world-plane part of `neutral` is a
    function of the bone-frame gap and the rest roll (world angle = gap - roll, verified
    against the raw dump), so it corroborates them but is NOT an independent gate; the
    wrist path is the independent measurement:
      axis        the fitted plane of each side's angle ladder lies within
                  `plane_deg` of the AUTHORED hinge (roll about the upper arm);
      path        every scored pose's wrist is within `wrist_mm` of the
                  authored-hinge prediction at the pose's measured flexion;
      neutral     the pose that reproduces the imported bind keeps the UpperArm and
                  the wrist where the approved model has them, and its world bend
                  plane is the authored one;
      sense       every bend goes toward the authored front.
    A FAIL is classified, never softened: FAIL_AXIS (Unity's hinge is not the
    authored one), FAIL_NEUTRAL (the hinge is only aligned in the bone frame, or the
    bind-reproducing rest is not the approved neutral -- upper arm rolled, wrist
    moved, or the world plane still off), FAIL_CARRYING_LIMITED (the axis matches and Unity sits within
    `wrist_mm` of the best any single-hinge elbow can do -- `beyond_floor_mm` --
    but the authored bind's carrying component puts that best beyond tolerance),
    FAIL_PATH (anything else). Carrying-limited is still a FAIL: the authored
    motion is not reproduced."""
    tol = report["tolerances"]
    failures, missing, scored, axis = [], [], [], {}
    for side in SIDES:
        sd = report["sides"][side]
        by = {}
        for p in sd["poses"]:
            by.setdefault(p["label"], p)
        neutral = sd.get("neutral")
        if neutral is None:
            missing.append("%s %s" % (side, HINGE_NEUTRAL_LABEL))
        else:
            bad = []
            if abs(neutral["upper_arm_roll_deg"]) > tol["neutral_deg"]:
                bad.append("the bind-reproducing rest has the UpperArm rolled %.1f deg off the approved neutral (> %.1f)"
                           % (neutral["upper_arm_roll_deg"], tol["neutral_deg"]))
            if neutral["upper_arm_total_rotation_deg"] > tol["neutral_deg"] and not bad:
                bad.append("the bind-reproducing rest has the UpperArm %.1f deg off the approved neutral (> %.1f)"
                           % (neutral["upper_arm_total_rotation_deg"], tol["neutral_deg"]))
            if neutral["wrist_shift_mm"] > tol["wrist_mm"]:
                bad.append("the bind-reproducing rest moves the wrist %.1f mm (> %.1f)"
                           % (neutral["wrist_shift_mm"], tol["wrist_mm"]))
            if neutral.get("world_plane_vs_authored_deg") is not None and neutral["world_plane_vs_authored_deg"] > tol["plane_deg"]:
                bad.append("at that rest the bend plane is %.1f deg from the authored hinge in the world frame (> %.1f)"
                           % (neutral["world_plane_vs_authored_deg"], tol["plane_deg"]))
            if bad:
                failures.append({"side": side, "label": HINGE_NEUTRAL_LABEL, "why": bad, "kind": "neutral"})
        plane = sd.get("ladder_path_plane")
        if plane is None:
            missing.append("%s ladder plane" % side)
        else:
            axis[side] = plane["roll_to_hinge_deg"]
            if abs(plane["roll_to_hinge_deg"]) > tol["plane_deg"]:
                failures.append({"side": side, "label": "ladder plane",
                                 "why": ["bend axis %.2f deg from the authored hinge > %.1f"
                                         % (abs(plane["roll_to_hinge_deg"]), tol["plane_deg"])], "kind": "axis"})
        for tgt, label in HINGE_LADDER.items():
            p = by.get(label)
            if (p is None or p.get("status") != "SCORED"
                    or abs(p["measured_flexion_from_bind_deg"] - tgt) > tol["ladder_flexion_tol_deg"]):
                missing.append("%s %s (target %d)" % (side, label, tgt))
                continue
            scored.append((side, label, p))
        for label in HINGE_COMBINED:
            p = by.get(label)
            if p is None or p.get("status") != "SCORED":
                missing.append("%s %s" % (side, label))
                continue
            scored.append((side, label, p))
    for side, label, p in scored:
        bad = []
        if p["wrist_residual_mm"] > tol["wrist_mm"]:
            bad.append("wrist %.1f mm > %.1f (along hinge %.1f, in plane %.1f; best single-hinge floor %.1f, "
                       "beyond floor %.1f)" % (p["wrist_residual_mm"], tol["wrist_mm"],
                                               p["wrist_residual_along_hinge_mm"], p["wrist_residual_in_plane_mm"],
                                               p["hinge_only_floor_mm"], p["beyond_floor_mm"]))
        if not p["forward_sense_ok"]:
            bad.append("bends the wrong way")
        if bad:
            failures.append({"side": side, "label": label, "why": bad, "kind": "path"})
    if failures:
        status = "FAIL"
    elif missing:
        status = "UNMEASURED"
    else:
        status = "PASS"
    klass = "PASS" if status == "PASS" else "UNMEASURED" if status == "UNMEASURED" else None
    if status == "FAIL":
        if any(f["kind"] == "axis" for f in failures):
            klass = "FAIL_AXIS"
        elif any(f["kind"] == "neutral" for f in failures):
            klass = "FAIL_NEUTRAL"
        else:
            limited = all(p["beyond_floor_mm"] <= tol["wrist_mm"] for _, l, p in scored
                          if any(f["side"] == _ and f["label"] == l for f in failures))
            klass = "FAIL_CARRYING_LIMITED" if limited else "FAIL_PATH"
    return {"status": status, "class": klass, "failures": failures, "unmeasured": missing, "scored": len(scored),
            "ladder_axis_roll_to_hinge_deg": axis,
            "worst_plane_vs_prediction_deg": max((p["plane_vs_authored_prediction_deg"] for _, _, p in scored
                                                  if p["plane_vs_authored_prediction_deg"] is not None), default=None),
            "worst_wrist_mm": max((p["wrist_residual_mm"] for _, _, p in scored), default=None),
            "worst_beyond_floor_mm": max((p["beyond_floor_mm"] for _, _, p in scored), default=None),
            "worst_hinge_only_floor_mm": max((p["hinge_only_floor_mm"] for _, _, p in scored), default=None),
            # Even a PERFECT axis and neutral cannot pass while the bind's carrying component alone
            # exceeds the wrist tolerance: reported apart from the class, which names the FIRST failure.
            "structural_floor": {
                "wrist_tolerance_mm": tol["wrist_mm"],
                "worst_hinge_only_floor_mm": max((p["hinge_only_floor_mm"] for _, _, p in scored), default=None),
                "authored_motion_reproducible_by_one_planar_hinge": all(p["hinge_only_floor_mm"] <= tol["wrist_mm"] for _, _, p in scored)
                                               if scored else None}}


# --------------------------------------------------------------------------
# PLATFORM-STATE SCORING (proposal, additive; `hinge_report` / `hinge_verdict` are untouched)
#
# Measured on lord-z-arm-v4-audit (builds/_work/arm-v4-lanes/hinge-state/run1): the Mecanim elbow
# axis, in the UpperArm frame, is a function of the Arm Twist muscle ALONE,
#     roll_to_hinge = base + sign * ArmTwist * 45 deg      (fit residual 0.000 deg over 15 states)
# so a ladder driven from the imported bind's own muscle readback (Arm Twist 0.558 L / 0.666 R: the
# A-pose bind roll expressed in muscle space) measures the BIND TWIST, not the elbow. VRChat's own
# clips set absolute muscle values (proxy_tpose / proxy_ikpose Arm Twist 0.112), so the state that
# matters in the platform is the animated, twist-defined one. `hinge_verdict_platform` scores the axis
# and the path from a DECLARED twist state and keeps the bind-state result as a reported diagnostic.
# Nothing here relaxes a bind-state check: the neutral requirement is inherited unchanged, the axis
# tolerance is the existing HINGE_PLANE_TOL_DEG, and the carrying offset stays a reported structural
# component instead of a pass/fail on absolute wrist error.
# --------------------------------------------------------------------------

#: degrees of UpperArm-frame bend-axis roll per unit of Arm Twist muscle (MEASURED on lord-z-arm-v4-audit;
#: 45 = 0.5 (Humanoid upperArmTwist share) x 90 deg (Arm Twist range); it is identical on the stock robot, so it is the platform's constant and only the base is the avatar's)
HINGE_ARM_TWIST_DEG_PER_MUSCLE = 45.0
#: the platform state scored for the axis must have Arm Twist this close to zero (muscle units)
HINGE_PLATFORM_TWIST_TOL = 0.02
#: wrist distance BEYOND the best single planar hinge at the same flexion (mm). PROPOSED: measured 4.1-5.8 mm
#: at Arm Twist 0 (a 1.13-1.16 deg axis offset x a 300 mm forearm); the old 6 mm sat 0.2 mm above that.
HINGE_BEYOND_FLOOR_TOL_MM = 8.0
ARM_TWIST_MUSCLE = "Arm Twist In-Out"


def hinge_axis_gap_from_twist(base_roll_deg: float, arm_twist_muscle: float, side_sign: float,
                              deg_per_muscle: float = HINGE_ARM_TWIST_DEG_PER_MUSCLE) -> float:
    """Predicted signed bend-axis roll to the authored hinge (degrees) for a given Arm Twist muscle:
    `base_roll_deg` is the roll measured at Arm Twist 0; `side_sign` is the measured slope sign (-1 for
    Left, +1 for Right on lord-z-arm-v4-audit). A model for explaining a measurement, never a
    substitute for one."""
    return float(base_roll_deg) + float(side_sign) * float(arm_twist_muscle) * float(deg_per_muscle)


def hinge_verdict_platform(platform_report: dict, *, platform_state: dict, bind_report: dict | None = None,
                           plane_tol_deg: float = HINGE_PLANE_TOL_DEG,
                           beyond_floor_tol_mm: float = HINGE_BEYOND_FLOOR_TOL_MM,
                           twist_tol: float = HINGE_PLATFORM_TWIST_TOL, sampled_states=None, sampled_combined=None,
                           sampled_base_roll_deg=None) -> dict:
    """PASS / FAIL / UNMEASURED for a `hinge_report` whose ladder was driven from a DECLARED platform state.

    `platform_state` = {"Left": {"Arm Twist In-Out": v, ...}, "Right": {...}}: the muscle values the
    ladder started from. A missing declaration raises; a state whose Arm Twist is not within
    `twist_tol` of zero is UNMEASURED (it is not the twist-zero state this verdict is defined for), never
    scored as if it were.

    Requirements, each reported separately:
      axis       fitted ladder plane within `plane_tol_deg` of the AUTHORED hinge (unchanged tolerance);
      path       every scored ladder rung within `beyond_floor_tol_mm` of the best single planar hinge at
                 the rung's measured flexion, and every bend toward the authored front;
      neutral    inherited UNCHANGED from `hinge_verdict` (the bind-reproducing rest must be the approved one).
    NOT a pass/fail: `structural_component` -- the bind carrying offset (`hinge_only_floor_mm`), which no
    hinge-only elbow can carry; it is measured and reported in mm per side.
    `bind_state_diagnostic` retains the bind-state verdict when a bind-state report is supplied."""
    if not isinstance(platform_state, dict):
        raise AchievedError("platform_state must declare the muscle values the ladder started from")
    for side in SIDES:
        if not isinstance((platform_state.get(side) or {}).get(ARM_TWIST_MUSCLE), (int, float)):
            raise AchievedError("platform_state.%s must declare %r" % (side, ARM_TWIST_MUSCLE))
    base = hinge_verdict(platform_report)
    failures = [f for f in base["failures"] if f["kind"] == "neutral"]
    unmeasured = [m for m in base["unmeasured"] if HINGE_NEUTRAL_LABEL in m or "ladder plane" in m
                  or any(lbl in m for lbl in HINGE_LADDER.values())]
    not_zero = [s for s in SIDES if abs(platform_state[s][ARM_TWIST_MUSCLE]) > twist_tol]
    for s in not_zero:
        unmeasured.append("%s Arm Twist %+.3f is not the twist-zero platform state (|x| > %.3f)"
                          % (s, platform_state[s][ARM_TWIST_MUSCLE], twist_tol))
    axis, structural, worst_beyond = {}, {}, None
    for side in SIDES:
        sd = platform_report["sides"][side]
        plane = sd.get("ladder_path_plane")
        rungs = [p for p in sd["poses"] if p["label"] in HINGE_LADDER.values() and p.get("status") == "SCORED"]
        if plane is not None:
            axis[side] = plane["roll_to_hinge_deg"]
            if abs(plane["roll_to_hinge_deg"]) > plane_tol_deg and not not_zero:
                failures.append({"side": side, "label": "ladder plane", "kind": "axis",
                                 "why": ["bend axis %.2f deg from the authored hinge > %.1f at Arm Twist %+.3f"
                                         % (abs(plane["roll_to_hinge_deg"]), plane_tol_deg,
                                            platform_state[side][ARM_TWIST_MUSCLE])]})
        for p in rungs:
            worst_beyond = p["beyond_floor_mm"] if worst_beyond is None else max(worst_beyond, p["beyond_floor_mm"])
            bad = []
            if p["beyond_floor_mm"] > beyond_floor_tol_mm and not not_zero:
                bad.append("wrist %.1f mm beyond the best single planar hinge > %.1f"
                           % (p["beyond_floor_mm"], beyond_floor_tol_mm))
            if not p["forward_sense_ok"]:
                bad.append("bends the wrong way")
            if bad:
                failures.append({"side": side, "label": p["label"], "why": bad, "kind": "path"})
        structural[side] = {"bind_carrying_angle_deg": sd["bind_carrying_angle_deg"],
                            "bind_carrying_offset_mm": sd["bind_carrying_offset_mm"],
                            "worst_hinge_only_floor_mm": max((p["hinge_only_floor_mm"] for p in rungs), default=None),
                            "worst_wrist_residual_vs_authored_mm": max((p["wrist_residual_mm"] for p in rungs), default=None)}
    if failures:
        status = "FAIL"
    elif unmeasured or not_zero:
        status = "UNMEASURED"
    else:
        status = "PASS"
    kinds = {f["kind"] for f in failures}
    klass = status if status != "FAIL" else ("FAIL_AXIS" if "axis" in kinds else "FAIL_NEUTRAL" if "neutral" in kinds else "FAIL_PATH")
    out = {"status": status, "class": klass, "failures": failures, "unmeasured": unmeasured,
           "platform_state": {s: dict(platform_state[s]) for s in SIDES},
           "tolerances": {"plane_deg": plane_tol_deg, "beyond_floor_mm": beyond_floor_tol_mm, "platform_twist": twist_tol},
           "ladder_axis_roll_to_hinge_deg": axis, "worst_beyond_floor_mm": worst_beyond,
           "structural_component": structural,
           "structural_component_note": "the bind carrying offset: reported, never a pass/fail on absolute wrist error"}
    if bind_report is not None:
        bv = hinge_verdict(bind_report)
        out["bind_state_diagnostic"] = {"status": bv["status"], "class": bv["class"],
                                        "ladder_axis_roll_to_hinge_deg": bv["ladder_axis_roll_to_hinge_deg"],
                                        "worst_wrist_mm": bv["worst_wrist_mm"], "worst_beyond_floor_mm": bv["worst_beyond_floor_mm"]}
    if sampled_states is not None:
        # EXPERIMENTAL and ADDITIVE: the strict twist-zero verdict above is unchanged; the sampled-clip states are scored beside it
        # (never merged into `status`), each labelled, with the runtime-only remainder named.
        out["sampled_state"] = hinge_verdict_sampled(sampled_states, base_roll_deg=sampled_base_roll_deg, combined=sampled_combined,
                                                     twist_zero_verdict=out)
        out["experimental"] = EXPERIMENTAL_LABEL
    return out


# --------------------------------------------------------------------------
# EXPERIMENTAL -- SAMPLED-STATE SCORING (added 2026-09-30; NOT independently reviewed)
#
# Three states are kept apart on purpose and every output carries the label:
#   ZERO_TWIST_DIAGNOSTIC  an idealisation (Arm Twist and Forearm Twist forced to 0): shows the model's OWN
#                          elbow axis matches the authored hinge once the bind twist offset is removed. It is not a
#                          state the platform plays.
#   SAMPLED_VRCHAT_CLIP    the SDK's own default clips evaluated as Humanoid muscles on the isolated model
#                          (Arm Twist in the clips is NOT zero: proxy_tpose / proxy_ikpose read 0.112). Local Unity
#                          evidence about what the platform's animation feeds the rig.
#   ACTUAL_RUNTIME_IK      what only the VRChat client can prove (tracking, IK solve, layer weights, avatar-scale
#                          and in-client Humanoid retarget). Never simulated here; RUNTIME_ONLY_UNMEASURED.
# --------------------------------------------------------------------------

STATE_ZERO_TWIST_DIAGNOSTIC = "ZERO_TWIST_DIAGNOSTIC"
STATE_SAMPLED_CLIP = "SAMPLED_VRCHAT_CLIP"
STATE_RUNTIME_IK = "ACTUAL_RUNTIME_IK"
EXPERIMENTAL_LABEL = "EXPERIMENTAL_UNREVIEWED"
#: the wrist-tolerance derivation is in `sampled_wrist_bound_mm`; the value below is what it returns for the
#: measured lever data (see docs/ARM-MECHANICS-PROCESS.md, "Sampled-state hinge scoring")
SAMPLED_CONTACT_TOL_MM = 10.0


def hinge_bind_local_frame(doc: dict, hinge: dict) -> dict:
    """Per side, the AUTHORED hinge and the bind chain in the bind UpperArm frame:
    {side: {h, u, f0 (unit bind forearm), fwd, forearm_len_m}} -- the inputs `_predict_forearm` needs, computed
    exactly as `hinge_report` does (declared frame checked the same way). Used to hand the authored-carrying
    model to a probe; refuses what `hinge_report` refuses."""
    if not isinstance(doc, dict) or doc.get("schema") != POSE_TRANSFORMS_SCHEMA:
        raise AchievedError("not a %s dump" % POSE_TRANSFORMS_SCHEMA)
    M = hinge_frame_matrix(hinge)
    rest = [r for r in doc.get("poses") or [] if isinstance(r, dict) and r.get("source") == "rest"]
    if len(rest) != 1:
        raise AchievedError("the dump holds %d `rest` rows; the bind needs exactly one" % len(rest))
    idx, _ = _index(doc)
    out = {}
    for side in SIDES:
        nm = side_names(doc, side)
        rec = (hinge.get("sides") or {}).get(side)
        h_b = _unit(_matvec(M, _hinge_vec(rec, "hinge", side)))
        u_a = _unit(_matvec(M, _hinge_vec(rec, "upper_direction", side)))
        fw_b = _unit(_matvec(M, _hinge_vec(rec, "forward", side)))
        T = rest[0]["transforms"]
        g = lambda k: [float(x) for x in T[idx[nm[k]]]]
        U, L, H = g("UpperArm"), g("LowerArm"), g("Hand")
        u_b = _unit(_sub(L[0:3], U[0:3]))
        gap = _angle_deg(u_a, u_b)
        if not gap <= HINGE_FRAME_TOL_DEG:
            raise HingeRecordError("%s: declared frame is %.3f deg from the bind's upper arm" % (side, gap))
        qU = U[3:7]
        f_loc = _invrot(qU, _sub(H[0:3], L[0:3]))
        n = _norm(f_loc)
        out[side] = {"h": _invrot(qU, h_b), "u": _invrot(qU, u_b), "fwd": _invrot(qU, fw_b),
                     "f0": [c / n for c in f_loc], "forearm_len_m": n}
    return out


def predict_authored_forearm(frame: dict, phi_deg: float):
    """The forearm direction (UpperArm-local unit vector) the AUTHORED hinge (carrying angle kept) gives at
    absolute flexion `phi_deg`. `frame` is one side of `hinge_bind_local_frame`."""
    f, _delta, reachable = _predict_forearm(frame["u"], frame["f0"], frame["h"], frame["fwd"], phi_deg)
    return f, reachable


#: MEASURED (builds/_work/arm-v4-lanes/platform-clips/run1, 674 side-frames of the SDK clips and their blends): the fingertip
#: (MiddleDistal + half a distal segment) sits `lever` times as far from the elbow as the wrist does, and a rotation of the
#: forearm about the elbow moves both rigidly, so a WRIST deviation of d is a FINGERTIP deviation of lever * d. Median 1.62,
#: p95 1.69, max 1.72 (an open hand; a curled hand is as low as 1.15).
SAMPLED_FINGERTIP_LEVER_P95 = 1.69
#: the smallest fingertip displacement that changes a practical contact outcome is the chest lane's own 10 mm contact tolerance
#: (`chest_contact.contact_mm`); the 2 mm body-penetration tolerance is a mesh-interpenetration bound, not a pose-fidelity one.
#: The wrist bound is that tolerance divided by the lever, to the nearest 0.5 mm (10 / 1.69 = 5.92 -> 6.0). The proposed 8 mm would
#: allow 8 x 1.69 = 13.5 mm at the fingertip: NOT defensible against a 10 mm contact tolerance.
SAMPLED_WRIST_BOUND_MM = 6.0
#: the bound is a rounded derived number (the lever alone spans 1.62 median .. 1.72 max, i.e. 5.8 .. 6.2 mm), so a state is not
#: failed for exceeding it by less than this. Twist-zero itself sits at 5.94 (Left) / 6.01 (Right) mm at 90 deg: ON the bound, no margin.
SAMPLED_BOUND_RESOLUTION_MM = 0.1
#: the state's axis governs every later bend, and a wrist chord is longest at 90 deg, so a sampled state is scored at this flexion
#: (the deviation AT THE FRAME'S OWN flexion is reported beside it: a straight arm has ~0 deviation only because nothing has bent yet)
SAMPLED_REFERENCE_FLEXION_DEG = 90.0
#: the law axis_roll = base + sign * ArmTwist * 45 was exact to <1e-3 deg on 337 sampled frames x 2 sides; a frame whose own
#: measured axis departs from it by more than this is a state the law does not explain (the model or the state is not what was assumed).
SAMPLED_LAW_TOL_DEG = 0.25
#: combined-motion coverage: the elbow must be independent of shoulder/wrist/pronation to within these
SAMPLED_COMBINED_AXIS_TOL_DEG = 0.25
SAMPLED_COMBINED_WRIST_TOL_MM = 0.5
SAMPLED_REQUIRED_COMBINED = ("raise", "lateral", "forward", "cross", "wristflex", "wristext", "pronate", "supinate")
#: what only the VRChat client can prove; never simulated by this scorer
SAMPLED_RUNTIME_ONLY = (
    "the animation VRChat actually plays: the SDK's proxy_* clips are static single-key stand-ins (75 of 79 have zero length) and, "
    "per VRChat's documentation (recalled, not verified here), the client substitutes its own animations at runtime",
    "the IK solve for tracked users (full-body/hand tracking): the client's own solver and its per-avatar retarget",
    "layer weights, masks, additive Idle layer, blend-tree parameter values and gesture/emote weights actually reached in play",
    "avatar-scale / view-ball and world effects (seats, stations) on the pose",
    "any Unity-runtime difference between the editor HumanPoseHandler and the client's Animator (same Humanoid definition assumed)")


def sampled_wrist_bound_mm(contact_tol_mm: float = SAMPLED_CONTACT_TOL_MM,
                           lever: float = SAMPLED_FINGERTIP_LEVER_P95) -> float:
    """The wrist deviation (mm) that keeps the FINGERTIP within `contact_tol_mm`: tolerance / lever, to 0.5 mm."""
    if not (contact_tol_mm > 0 and lever >= 1.0):
        raise AchievedError("contact tolerance must be positive and the fingertip lever >= 1")
    return round(2.0 * contact_tol_mm / lever) / 2.0


def hinge_axis_wrist_deviation_mm(forearm_len_mm: float, flexion_deg: float, axis_roll_deg: float) -> float:
    """Wrist distance (mm) between a bend about the authored hinge and a bend about an axis rolled `axis_roll_deg` about
    the upper arm, at absolute flexion `flexion_deg`: wrist = L (cos(phi) u + sin(phi) w), so the two differ by
    2 L sin(phi) sin(|roll| / 2). Verified against Unity's own `beyond_floor_mm` on 663 sampled poses (max abs diff 0.0005 mm)."""
    return 2.0 * float(forearm_len_mm) * abs(math.sin(math.radians(float(flexion_deg)))) * math.sin(math.radians(abs(float(axis_roll_deg))) / 2.0)


def ladder_axis_roll_deg(frame_side: dict, forearm_local_units, *, min_flexion_deg: float = HINGE_MIN_FLEXION_DEG):
    """Roll (degrees, about the upper arm) of the bend plane fitted through a ladder of forearm directions (UpperArm-local
    unit vectors, Forearm Stretch swept in the SAME muscle state) to the authored hinge. `frame_side` is one side of
    `hinge_bind_local_frame`. Returns None below three usable rungs: nothing is fitted from less."""
    pts = []
    for v in forearm_local_units:
        u = _unit([float(c) for c in v])
        if u is None:
            continue
        if _angle_deg(frame_side["u"], u) >= min_flexion_deg:
            pts.append(u)
    if len(pts) < 3:
        return None
    n, _rms = _plane_normal(pts)
    return _roll_between(n, frame_side["h"], _unit(frame_side["u"]))


def summarize_combined(rows) -> dict:
    """{state: {combo: {"max_d_axis_roll_deg", "max_d_wrist_mm"}}} from rows
    {"state": "twist_zero"|"sampled", "combo": label, "d_axis_roll_deg": x, "d_wrist_mm": y} (each the change against the
    same base with no combo). Worst case over bases and sides."""
    out = {}
    for r in rows:
        c = out.setdefault(r["state"], {}).setdefault(r["combo"], {"max_d_axis_roll_deg": 0.0, "max_d_wrist_mm": 0.0})
        c["max_d_axis_roll_deg"] = max(c["max_d_axis_roll_deg"], abs(float(r["d_axis_roll_deg"])))
        c["max_d_wrist_mm"] = max(c["max_d_wrist_mm"], abs(float(r["d_wrist_mm"])))
    return out


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def hinge_verdict_sampled(samples, *, base_roll_deg: dict, combined: dict | None,
                          wrist_bound_mm: float = SAMPLED_WRIST_BOUND_MM, law_tol_deg: float = SAMPLED_LAW_TOL_DEG,
                          reference_flexion_deg: float = SAMPLED_REFERENCE_FLEXION_DEG,
                          resolution_mm: float = SAMPLED_BOUND_RESOLUTION_MM, deg_per_muscle: float = HINGE_ARM_TWIST_DEG_PER_MUSCLE,
                          twist_zero_verdict: dict | None = None) -> dict:
    """EXPERIMENTAL (unreviewed) scorer for SAMPLED-STATE elbow-hinge fidelity. Keeps three states apart:

      ZERO_TWIST_DIAGNOSTIC  (optional `twist_zero_verdict`, a `hinge_verdict_platform` result) -- an idealisation, reported only;
      SAMPLED_VRCHAT_CLIP    the `samples` -- each a state the SDK's clips actually set, scored HERE, with the state's own
                             MEASURED Arm Twist (a twist that is missing or not a number is UNMEASURED, never taken as zero,
                             and never silently accepted because it is small OR because it is what a clip uses);
      ACTUAL_RUNTIME_IK      never scored: `three_way` lists what only the VRChat client can prove.

    Each sample = {"label", "family", "side", "arm_twist", "flex_deg", "roll_to_hinge_deg" (the sample's OWN measured bend-axis
    roll, from a Forearm Stretch ladder in that state), "forearm_len_mm"}. Per sample:
      law        measured roll must equal `base + sign * ArmTwist * 45` to `law_tol_deg` (the per-frame law, VERIFIED, not assumed);
      deviation  the wrist deviation that measured roll implies at `reference_flexion_deg` (90: the state's axis governs every
                 later bend, and the chord is longest there) must be <= `wrist_bound_mm` + `resolution_mm` (default
                 `SAMPLED_WRIST_BOUND_MM`, derived from the fingertip contact tolerance in `sampled_wrist_bound_mm`). The
                 deviation at the sample's OWN flexion is reported beside it, never used to excuse it.
    `combined` must cover every `SAMPLED_REQUIRED_COMBINED` motion for BOTH the twist-zero and the sampled state and show the
    elbow independent of it (axis within `SAMPLED_COMBINED_AXIS_TOL_DEG`, wrist within `SAMPLED_COMBINED_WRIST_TOL_MM`); missing
    coverage is UNMEASURED. PASS never speaks for the runtime: `runtime_certified` is always False."""
    if not isinstance(base_roll_deg, dict) or not all(_num(base_roll_deg.get(s)) for s in SIDES):
        raise AchievedError("base_roll_deg must declare the measured axis roll at Arm Twist 0 for each side")
    failures, unmeasured, per_family = [], [], {}
    scored = 0
    if not samples:
        unmeasured.append("no sampled states supplied")
    for smp in samples or []:
        label = "%s %s" % (smp.get("side"), smp.get("label"))
        side = smp.get("side")
        if side not in SIDES:
            unmeasured.append("%s: side is not Left/Right" % label)
            continue
        if not _num(smp.get("arm_twist")):
            unmeasured.append("%s: Arm Twist was not measured for this state (never assumed zero)" % label)
            continue
        if not (_num(smp.get("roll_to_hinge_deg")) and _num(smp.get("flex_deg")) and _num(smp.get("forearm_len_mm"))):
            unmeasured.append("%s: bend-axis roll / flexion / forearm length not measured" % label)
            continue
        scored += 1
        sign = -1.0 if side == "Left" else 1.0
        pred = hinge_axis_gap_from_twist(base_roll_deg[side], smp["arm_twist"], sign, deg_per_muscle)
        resid = smp["roll_to_hinge_deg"] - pred
        dev = hinge_axis_wrist_deviation_mm(smp["forearm_len_mm"], reference_flexion_deg, smp["roll_to_hinge_deg"])
        dev_frame = hinge_axis_wrist_deviation_mm(smp["forearm_len_mm"], smp["flex_deg"], smp["roll_to_hinge_deg"])
        fam = per_family.setdefault(smp.get("family") or "unlabelled",
                                    {"samples": 0, "within_bound": 0, "worst_deviation_mm": 0.0, "worst_abs_law_residual_deg": 0.0,
                                     "worst_deviation_at_own_flexion_mm": 0.0, "deviations_mm": []})
        fam["samples"] += 1
        fam["deviations_mm"].append(dev)
        fam["worst_deviation_mm"] = max(fam["worst_deviation_mm"], dev)
        fam["worst_deviation_at_own_flexion_mm"] = max(fam["worst_deviation_at_own_flexion_mm"], dev_frame)
        fam["worst_abs_law_residual_deg"] = max(fam["worst_abs_law_residual_deg"], abs(resid))
        if abs(resid) > law_tol_deg:
            failures.append({"label": label, "kind": "law", "why": ["measured axis roll %.3f deg differs from the Arm Twist law %.3f deg by %.3f > %.2f"
                                                                     % (smp["roll_to_hinge_deg"], pred, abs(resid), law_tol_deg)]})
        if dev > wrist_bound_mm + resolution_mm:
            failures.append({"label": label, "kind": "deviation", "family": smp.get("family"),
                             "why": ["axis-implied wrist deviation %.1f mm at %.0f deg flexion (%.1f mm at this state's own %.1f deg; Arm Twist %+.3f, "
                                     "axis %.2f deg off the authored hinge) > %.1f"
                                     % (dev, reference_flexion_deg, dev_frame, smp["flex_deg"], smp["arm_twist"], abs(smp["roll_to_hinge_deg"]),
                                        wrist_bound_mm)]})
        else:
            fam["within_bound"] += 1
    for fam in per_family.values():
        d = sorted(fam.pop("deviations_mm"))
        fam["deviation_mm"] = {"median": d[len(d) // 2], "p95": d[min(len(d) - 1, int(math.ceil(0.95 * len(d))) - 1)], "max": d[-1]}
    comb_report = {}
    for state in ("twist_zero", "sampled"):
        got = ((combined or {}).get(state)) or {}
        for label in SAMPLED_REQUIRED_COMBINED:
            c = got.get(label)
            if not (isinstance(c, dict) and _num(c.get("max_d_axis_roll_deg")) and _num(c.get("max_d_wrist_mm"))):
                unmeasured.append("combined %s + elbow 90 not measured in the %s state" % (label, state))
                continue
            comb_report.setdefault(state, {})[label] = dict(c)
            if c["max_d_axis_roll_deg"] > SAMPLED_COMBINED_AXIS_TOL_DEG or c["max_d_wrist_mm"] > SAMPLED_COMBINED_WRIST_TOL_MM:
                failures.append({"label": "%s+%s" % (state, label), "kind": "combined",
                                 "why": ["the elbow is not independent of %s: axis moved %.3f deg, wrist %.3f mm" % (label, c["max_d_axis_roll_deg"], c["max_d_wrist_mm"])]})
    if failures:
        status = "FAIL"
    elif unmeasured:
        status = "UNMEASURED"
    else:
        status = "PASS"
    kinds = {f["kind"] for f in failures}
    klass = status if status != "FAIL" else ("FAIL_LAW" if "law" in kinds else "FAIL_COMBINED" if "combined" in kinds else "FAIL_SAMPLED_DEVIATION")
    return {"experimental": True, "label": EXPERIMENTAL_LABEL, "status": status, "class": klass, "scored_samples": scored,
            "failure_count": len(failures), "failures": failures[:50], "unmeasured": unmeasured,
            "tolerances": {"wrist_bound_mm": wrist_bound_mm, "resolution_mm": resolution_mm, "reference_flexion_deg": reference_flexion_deg,
                           "law_deg": law_tol_deg,
                           "combined_axis_deg": SAMPLED_COMBINED_AXIS_TOL_DEG, "combined_wrist_mm": SAMPLED_COMBINED_WRIST_TOL_MM,
                           "contact_tolerance_mm": SAMPLED_CONTACT_TOL_MM, "fingertip_lever_p95": SAMPLED_FINGERTIP_LEVER_P95},
            "per_family": per_family, "combined": comb_report,
            "three_way": {
                STATE_ZERO_TWIST_DIAGNOSTIC: (None if twist_zero_verdict is None else
                                              {"status": twist_zero_verdict.get("status"), "class": twist_zero_verdict.get("class"),
                                               "note": "an idealisation (Arm/Forearm Twist forced to 0), not a state the platform plays"}),
                STATE_SAMPLED_CLIP: {"status": status, "class": klass, "note": "SDK clips evaluated as Humanoid muscles on the isolated model"},
                STATE_RUNTIME_IK: {"status": "UNMEASURED_RUNTIME_ONLY", "unknowable_locally": list(SAMPLED_RUNTIME_ONLY)}},
            "runtime_certified": False}


# --------------------------------------------------------------------------
# CONTROL-RELATIVE hinge verdict (EXPERIMENTAL_UNREVIEWED)
# --------------------------------------------------------------------------
#
# The sampled-state deviation check (`hinge_verdict_sampled`) cannot be an acceptance gate: the stock VRChat
# sample robot, scored on the SAME 674 sampled clip side-frames, fails it as well (0.7% of frames within the
# 6.0 mm bound against Lord Z's 5.8%) with the IDENTICAL law slope, 45.0000 deg per unit Arm Twist, because the
# elbow axis follows the twist by Unity's own mechanism (evidence: builds/_work/arm-v4-lanes/robot-control/run1).
# So the acceptance criterion is built from TWIST-INDEPENDENT quantities, each measured on the candidate and,
# where it is a Mecanim property, on the stock control:
#
#   law          every sampled state obeys roll = base +- 45 x ArmTwist (verifies the rig is a normal Mecanim
#                elbow; the slope is the platform's, only the base is the avatar's);
#   base offset  the axis offset AT ZERO TWIST, an ANGLE (so it does not scale with limb length), within the
#                axis tolerance AND no worse than the stock control's base offset plus the resolution;
#   neutral +    the strict verdict's neutral and forward-sense requirements (supplied, unchanged, never relaxed);
#   sense
#   carrying     the structural floor (forearm out of the bend plane at bind), REPORTED with the control's value
#                and NOT judged unless a limit is supplied: whether the approved carrying angle is acceptable is
#                an authoring ruling, not a platform property.
# The sampled-clip deviation stays a REPORTED diagnostic next to the control's figure for the same frames.
CONTROL_AXIS_TOL_DEG = 2.0
CONTROL_RESOLUTION_DEG = 0.1
#: a state counts as the zero-twist anchor at |Arm Twist| <= this; the slope is exercised only over a real span
CONTROL_ZERO_TWIST_TOL = 0.02
CONTROL_MIN_TWIST_SPAN = 0.25
#: words that mark a forward-sense failure in a strict verdict's reasons (plus kind == "sense")
CONTROL_SENSE_WORDS = ("wrong way", "backward", "backwards", "inverted", "reversed")


def hinge_verdict_control(samples, *, base_roll_deg: dict, control: dict, strict_verdict: dict | None = None,
                          carrying_floor_mm: dict | None = None, control_carrying_floor_mm: float | None = None,
                          carrying_floor_limit_mm: float | None = None, axis_tol_deg: float = CONTROL_AXIS_TOL_DEG,
                          resolution_deg: float = CONTROL_RESOLUTION_DEG, law_tol_deg: float = SAMPLED_LAW_TOL_DEG,
                          deg_per_muscle: float = HINGE_ARM_TWIST_DEG_PER_MUSCLE) -> dict:
    """EXPERIMENTAL (unreviewed) control-relative hinge verdict; see the block comment above.

    `control` = {"label", "base_roll_deg": {"Left", "Right"}} measured with the SAME protocol on a stock Humanoid;
    a missing control is UNMEASURED (there is nothing to be 'no worse than'), never PASS. `strict_verdict` is a
    `hinge_verdict` / `hinge_verdict_platform` result whose `neutral` and `sense` failures are carried unchanged."""
    if not isinstance(base_roll_deg, dict) or not all(_num(base_roll_deg.get(s)) for s in SIDES):
        raise AchievedError("base_roll_deg must declare the measured axis roll at Arm Twist 0 for each side")
    failures, unmeasured = [], []
    ctl = control.get("base_roll_deg") if isinstance(control, dict) else None
    if not (isinstance(ctl, dict) and all(_num(ctl.get(s)) for s in SIDES)):
        unmeasured.append("no stock-control base offset supplied: 'no worse than the control' cannot be scored")
        ctl = None
    elif not (isinstance(control.get("label"), str) and control["label"].strip()):
        unmeasured.append("the control is unlabelled: an anonymous control is not a provenance")
        ctl = None
    elif abs(ctl["Left"] + ctl["Right"]) > 3 * resolution_deg:
        unmeasured.append("the control's Left/Right bases (%.2f / %.2f) are not mirror images: the control is suspect"
                          % (ctl["Left"], ctl["Right"]))
        ctl = None
    # 1. law conformity over the sampled states
    worst_resid, checked = 0.0, 0
    for smp in samples or []:
        side = smp.get("side")
        if side not in SIDES or not (_num(smp.get("arm_twist")) and _num(smp.get("roll_to_hinge_deg"))):
            unmeasured.append("%s %s: Arm Twist or measured roll missing" % (side, smp.get("label")))
            continue
        checked += 1
        sign = -1.0 if side == "Left" else 1.0
        resid = abs(smp["roll_to_hinge_deg"]
                    - hinge_axis_gap_from_twist(base_roll_deg[side], smp["arm_twist"], sign, deg_per_muscle))
        worst_resid = max(worst_resid, resid)
        if resid > law_tol_deg:
            failures.append({"kind": "law", "label": "%s %s" % (side, smp.get("label")),
                             "why": ["axis roll departs the Arm Twist law by %.3f deg > %.2f" % (resid, law_tol_deg)]})
    if not checked:
        unmeasured.append("no sampled states supplied: the law is unverified")
    # the slope is only verified if it was EXERCISED: both sides, a zero-twist anchor and a real twist span
    for side in SIDES:
        tw = [smp["arm_twist"] for smp in samples or []
              if smp.get("side") == side and _num(smp.get("arm_twist")) and _num(smp.get("roll_to_hinge_deg"))]
        if not tw:
            unmeasured.append("%s: no sampled states, the law is unverified for this side" % side)
            continue
        if min(abs(t) for t in tw) > CONTROL_ZERO_TWIST_TOL:
            unmeasured.append("%s: no zero-twist sample (|Arm Twist| <= %.2f) anchors the declared base" % (side, CONTROL_ZERO_TWIST_TOL))
        if max(tw) - min(tw) < CONTROL_MIN_TWIST_SPAN:
            unmeasured.append("%s: sampled Arm Twist spans only %.2f (< %.2f): the slope was never exercised"
                              % (side, max(tw) - min(tw), CONTROL_MIN_TWIST_SPAN))
    # 2. base offset at zero twist, as an angle, vs the axis tolerance and the stock control
    offsets = {}
    for side in SIDES:
        off = abs(base_roll_deg[side])
        offsets[side] = {"candidate_deg": off, "control_deg": (abs(ctl[side]) if ctl else None)}
        if off > axis_tol_deg:
            failures.append({"kind": "axis", "label": side,
                             "why": ["zero-twist axis offset %.2f deg > %.1f" % (off, axis_tol_deg)]})
        if ctl and off > abs(ctl[side]) + resolution_deg:
            failures.append({"kind": "axis_vs_control", "label": side,
                             "why": ["zero-twist axis offset %.2f deg is worse than the stock control's %.2f deg (+%.1f resolution)"
                                     % (off, abs(ctl[side]), resolution_deg)]})
    # 3. neutral + forward sense, carried unchanged from the strict verdict
    strict = None
    if strict_verdict is None:
        unmeasured.append("no strict verdict supplied: neutral pose and forward sense are unscored")
    else:
        st = strict_verdict.get("status")
        strict = {"status": st, "class": strict_verdict.get("class")}
        fl = strict_verdict.get("failures") or []
        # only bind-state axis/path failures are set aside (they are the artefact this criterion replaces, and are
        # reported); anything else -- neutral, sense, an unrecognised or missing kind -- is carried, never dropped
        set_aside = []
        for f in fl:
            kind = f.get("kind") if isinstance(f, dict) else None
            why = [str(w) for w in (f.get("why", []) if isinstance(f, dict) else [])]
            sense = kind == "sense" or any(w_ in w.lower() for w in why for w_ in CONTROL_SENSE_WORDS)
            label = "%s %s" % ((f or {}).get("side"), (f or {}).get("label")) if isinstance(f, dict) else "?"
            if sense:
                failures.append({"kind": "sense", "label": label, "why": why})
            elif kind == "neutral":
                failures.append({"kind": "neutral", "label": label, "why": why})
            elif kind in ("axis", "path"):
                set_aside.append({"kind": kind, "label": label})
            else:
                failures.append({"kind": "strict_unclassified", "label": label,
                                 "why": ["strict verdict failure of unrecognised kind %r carried unchanged: %s" % (kind, "; ".join(why))]})
        strict["set_aside_bind_state_failures"] = set_aside
        if st == "FAIL" and not fl:
            failures.append({"kind": "strict_unclassified", "label": "strict verdict",
                             "why": ["the strict verdict says FAIL and lists no failures: an unexplained failure is not a pass"]})
        elif st == "UNMEASURED":
            unmeasured.append("strict verdict is UNMEASURED")
        elif st not in ("PASS", "FAIL"):
            unmeasured.append("strict verdict status %r is not PASS/FAIL/UNMEASURED" % (st,))
        for u in strict_verdict.get("unmeasured") or []:
            unmeasured.append("strict: " + str(u))
    # 4. carrying floor: reported; judged only against an explicit limit
    carrying = {"candidate_mm": carrying_floor_mm, "control_mm": control_carrying_floor_mm,
                "limit_mm": carrying_floor_limit_mm, "judged": carrying_floor_limit_mm is not None,
                "note": "an authoring ruling, not a platform property: the approved carrying angle cannot be held "
                        "by a planar Mecanim elbow"}
    if carrying_floor_limit_mm is None:
        # the strict gate FAILED the carrying floor; dropping it silently would be a relaxation, so the absence of a
        # ruling holds the verdict at UNMEASURED until an explicit limit (or a documented ruling) is supplied
        unmeasured.append("carrying-floor limit not ruled: the strict gate failed the carrying floor, so an authoring "
                          "ruling is required before this criterion can PASS")
    if carrying_floor_limit_mm is not None:
        if not (isinstance(carrying_floor_mm, dict) and all(_num(carrying_floor_mm.get(s)) for s in SIDES)):
            unmeasured.append("carrying floor not measured")
        else:
            for s in SIDES:
                if carrying_floor_mm[s] > carrying_floor_limit_mm:
                    failures.append({"kind": "carrying", "label": s,
                                     "why": ["carrying floor %.1f mm > %.1f" % (carrying_floor_mm[s], carrying_floor_limit_mm)]})
    status = "FAIL" if failures else ("UNMEASURED" if unmeasured else "PASS")
    klass = None
    if status == "FAIL":
        order = ("law", "axis", "axis_vs_control", "neutral", "sense", "carrying", "strict_unclassified")
        klass = "FAIL_" + next(k for k in order if any(f["kind"] == k for f in failures)).upper()
    return {"status": status, "class": klass, "label": EXPERIMENTAL_LABEL, "acceptance_gate": False,
            "failures": failures, "unmeasured": unmeasured, "control_count": 1 if ctl else 0,
            "control_sensitivity": "one control avatar: 'no worse than the control' is only as strong as that control",
            "law": {"states_checked": checked, "worst_abs_residual_deg": worst_resid, "tol_deg": law_tol_deg},
            "zero_twist_axis_offset": offsets, "strict": strict, "carrying_floor": carrying,
            "control": {"label": control.get("label") if isinstance(control, dict) else None},
            "runtime_certified": False,
            "not_scored": "actual VRChat IK, layer blending and gesture weights are runtime-only; the sampled-clip "
                          "deviation is a reported diagnostic (hinge_verdict_sampled), not an acceptance criterion"}
