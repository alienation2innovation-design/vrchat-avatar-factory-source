"""Curl every digit the contract declares, out and back, and measure.

EXTENDS `c4_hand_pose_probe` RATHER THAN REPLACING IT. That probe
already drives VRChat's eight gestures, already has a `FULL_CURL` per
joint, and already measures per-digit skinning, aspect and stray
weights. Two things are added, and both of them are the difference
between a still frame and a motion:

  * GRADED. rest -> 25 -> 50 -> 75 -> full, and then BACK. The return
    leg is compared to the out leg AT MATCHING GRADE, which is the
    only way to see deformation that does not restore -- a defect no
    frame at full curl can show.

  * FROM THE CONTRACT. `c4` takes its digits from
    `lb_correct.common.DIGITS`, a four-name tuple with a comment
    saying no correction adds a fifth. Right about Lord Zyvrax,
    useless about the next avatar. Here the digits, their joints and
    their sides come from `contracts/anatomy/<id>.json`, so a
    three-digit clawed hand and a five-finger human hand run the same
    code.

WHAT IS MEASURED AT EVERY SAMPLE, per the standing rules: chain
continuity, weights and normalised weight sums, cross-digit and
cross-hand influence, vertex displacement, edge stretch, triangle
aspect, spike formation, SIGNED webbing fraction, unexpected bridges,
degenerate faces and non-manifold edges.

THE WEBBING FRACTION IS SIGNED, and that sign is the whole
measurement. Unsigned, this rig read as webbed "0.428 of the way up
both digits" when every bridging face is in fact BEHIND the finger
roots. Negative is behind the root; positive is up the finger and is a
web.

PALM VERTICES CARRY NO DIGIT LABEL. q10's insight, kept: a vertex
dominated by the palm bone the contract names belongs to no digit, so
it can never raise a cross-digit false positive.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

from blender_scripts.authoring.motion import common as motion_common
from factory.motion import digit_axis as da
from factory.motion import hingeoverride
from factory.motion import pinchboards
from factory.motion import sweep as sweep_mod

try:                                              # pragma: no cover
    import bpy
    from mathutils import Quaternion, Vector
except ImportError:                               # pragma: no cover
    bpy = None

#: Degrees of curl at FULL, per joint position along the digit.
#: COPIED EXACTLY from `c4_hand_pose_probe.FULL_CURL`, and a test
#: asserts they still agree: two probes that disagree about what
#: "closed" means produce two sets of numbers nobody can compare.
#:
#: MAGNITUDES, NOT SIGNED ANGLES. c4 resolves the bend DIRECTION per
#: bone by measuring the rig rather than assuming it, because which
#: local axis closes a finger is a property of how the armature was
#: built. This harness does the same and applies the sign at pose
#: time; a hard-coded sign here would curl half the digits backwards
#: on the next avatar.
FULL_CURL = {"Proximal": 60.0, "Intermediate": 80.0, "Distal": 55.0}
DEFAULT_CURL = 60.0

#: The opposition sweep's id. WHICH DIGIT OPPOSES IS NOT NAMED HERE.
#: The anatomy contract declares `opposable` per digit and
#: `is_opposable` already reads it, so a hand whose opposable digit is
#: not called Thumb -- or which has none -- is handled by asking the
#: contract rather than by a string in this module.
SWEEP_OPPOSITION = "hand.opposition"

#: A weight below this is not driving anything, and counting it would
#: make every hand read as cross-weighted.
WEIGHT_FLOOR = 0.05


def curl_degrees(joint: str, grade: float) -> float:
    return FULL_CURL.get(joint, DEFAULT_CURL) * float(grade)


def _clear(armature):
    for bone in armature.pose.bones:
        bone.rotation_mode = "XYZ"
        bone.rotation_euler = (0.0, 0.0, 0.0)


#: WHICH FINGER-CURL DRIVER a run uses, and the one place that says so.
#:
#: `distance_to_wrist` is the ORIGINAL election: whichever local axis of
#: the proximal bone brings the fingertip closest to the palm bone's head.
#: MEASURED on arm-v4 (28fc7569) it elects local Z for Index and Little,
#: 74-85 degrees off the flexion hinge, and those fingers curl SIDEWAYS
#: (lateral fraction ~0.8): a sideways swing toward the wrist's centre line
#: also shortens the distance to the wrist, and it wins. It is kept as an
#: explicitly named mode so an old measurement can be reproduced and
#: compared, never as a silent fallback.
#:
#: `anatomical_flexion` elects by what a finger curl IS: the fingertip
#: moves predominantly along the PALM NORMAL (palmar), and the lateral
#: (abduction, along the knuckle row) share of its motion is bounded. If no
#: candidate qualifies the digit is UNMEASURED with the reason recorded --
#: it is never curled about an axis that failed the test.
DRIVER_LEGACY = "distance_to_wrist"
DRIVER_ANATOMICAL = "anatomical_flexion"
#: `native_flexion` (hand-curl-driver/3) is `anatomical_flexion`'s election
#: PLUS two measured corrections, both derived from the platform's own
#: gestures (see the NATIVE_* block below): the finger hinge is the elected
#: axis with its palm-normal component removed (a free per-bone hinge), the
#: thumb's intermediate/distal joints turn about the palm normal, and the curl
#: tables come from the SDK HandsLayer's muscle values instead of a hand-picked
#: 60/80/55. `anatomical_flexion` (v2) and the legacy mode are unchanged so an
#: old run stays reproducible.
DRIVER_NATIVE = "native_flexion"
DRIVERS = (DRIVER_LEGACY, DRIVER_ANATOMICAL, DRIVER_NATIVE)
DRIVER_VERSION = "hand-curl-driver/2"
DRIVER_VERSION_NATIVE = "hand-curl-driver/3"
DRIVER_VERSIONS = {DRIVER_LEGACY: DRIVER_VERSION,
                   DRIVER_ANATOMICAL: DRIVER_VERSION,
                   DRIVER_NATIVE: DRIVER_VERSION_NATIVE}
#: The env var that names the driver for a run launched through
#: `tools.lb_motion measure` (which passes no driver argument). Unset means
#: DEFAULT_DRIVER. An unknown value is REFUSED, not ignored.
DRIVER_ENV = "LB_HAND_CURL_DRIVER"
DEFAULT_DRIVER = DRIVER_ANATOMICAL
#: A flexion's lateral (across-the-knuckles) share of tip displacement must
#: not exceed this. THE NUMBER IS MEASURED, NOT ROUND: a cardinal axis that
#: is `d` degrees off the anatomical hinge moves the tip laterally by
#: ~sin(d), and this rig's bone rolls sit 5-16 degrees off (arm-v4 28fc7569,
#: every finger both hands: flexion candidates read 0.014-0.317, the Left
#: Index being 0.317 at 15.5 deg). 0.35 is sin(20 deg), the roll tolerance.
#: The sideways elections it exists to refuse read 0.82-0.97, and no
#: candidate on that rig lies between 0.32 and 0.50, so the bound separates
#: the two populations without being tuned to pass a particular digit.
MAX_LATERAL_FRACTION = 0.35
#: A flexion must actually MOVE the tip: at least this fraction of the chord
#: a 45 degree turn of the whole digit would sweep (2 L sin(22.5 deg)). A
#: twist about the finger's own axis (local Y) is "palmar" by a fluke of a 2
#: mm displacement and must not be elected on that.
MIN_MOTION_FRACTION = 0.5
#: ...and at least this share of the motion must be along the palm normal.
MIN_PALMAR_FRACTION = 0.5
#: The palm normal's SIGN comes from which side the wrist sits on relative
#: to the knuckle row (`factory.motion.hand.palm_frame`'s rule). A margin
#: under this cannot fix a sign, so the election refuses.
MIN_PALMAR_MARGIN_MM = 1.0
PROBE_DEG = 45.0

#: THE THUMB'S OWN ELECTION (`opposition_flexion`). A thumb does not curl
#: into the palm like a finger and is not judged by distance to the wrist:
#: MEASURED on arm-v4 (28fc7569) that legacy election picked local Z and
#: moved the thumb tip DORSALLY (into-palm -26 mm Left / -18 mm Right) and
#: SIDEWAYS (lateral fraction 0.86 / 0.93), so the fist thumb was not a
#: thumb. Its closing motion is a flexion/opposition: the tip travels
#: toward the palm's face (palmar, +N) AND across the palm toward the
#: fingers' side (from the thumb base toward the knuckle row's centre).
#: Both signed components must be positive and each must carry at least this
#: share of the tip's displacement; a candidate that moves the thumb away
#: from the fingers, or off the palm, is never elected however short it
#: brings the tip to the wrist. None qualifying -> UNMEASURED with the reason.
DRIVER_THUMB = "opposition_flexion"
MIN_THUMB_PALMAR_FRACTION = 0.35
MIN_THUMB_FINGER_SIDE_FRACTION = 0.25

# ---------------------------------------------------------------------------
# NATIVE CURL TABLES (driver `native_flexion`, hand-curl-driver/3).
#
# SOURCE. The Unity audit run of the SDK's own HandsLayer controller on
# 28fc7569 (builds/_work/arm-v4-lanes/native-gestures/run1/unity_out/
# gestures.json, Gestures.cs sha256 c4579497..., controller sha256 8be5629b...):
# `rest_muscles_finger` (the bind pose's muscle values) and the `Fist` state's
# `finger_muscles`, each averaged over the Left and Right hand (the two hands'
# gesture states differ by up to 0.17 in a distal muscle; the mean is used and
# the spread is recorded here, not hidden).
#
# MAPPING (fingers). A Humanoid "N Stretched" muscle value m in [-1, 1]
# spans the limit range (`muscle_default_limits_deg`: 50 / 45 / 45 for
# Proximal / Intermediate / Distal, -limit at -1, +limit at +1). Positive is
# extension, negative is flexion, and the bind pose is NOT at zero (rest
# muscles ~ +0.67 / +0.81 / +0.81), so the flexion the platform applies at a
# gesture is measured FROM REST:
#
#     flexion_deg(joint) = (m_rest - m_gesture) * limit_deg(joint)
#
# CHECK: for the Left hand this reproduces the swing angles measured directly
# off the Unity skeleton (native_table.json: Index 50.5/48.9/41.7) to within
# ~1.3 degrees on every finger joint. The graded sweep scales the table
# linearly with `grade` (the platform's weight is linear in muscle value).
#
# MAXIMUM. A finger's native reach is the muscle going to -1:
# `(1 + m_rest) * limit` (83.4 / 81.5 / 81.5 for the Index), measured swings
# 83.0 / 82.2 / 82.4. The driver never poses beyond it.
NATIVE_FINGER_LIMIT_DEG = {"Proximal": 50.0, "Intermediate": 45.0,
                           "Distal": 45.0}
#: digit -> {"rest": (m1, m2, m3), "fist": (m1, m2, m3)}, mean of L and R.
NATIVE_FINGER_MUSCLES = {
    "Index": {"rest": (0.66828, 0.80976, 0.80976),
              "fist": (-0.32664, -0.29733, -0.17517)},
    "Middle": {"rest": (0.66723, 0.81136, 0.81136),
               "fist": (-0.48827, -0.41081, -0.23981)},
    "Ring": {"rest": (0.66839, 0.80738, 0.80738),
             "fist": (-0.51513, -0.45325, -0.25886)},
    "Little": {"rest": (0.66296, 0.7952, 0.7952),
               "fist": (-0.57533, -0.47147, -0.31981)},
}
NATIVE_JOINT_ORDER = ("Proximal", "Intermediate", "Distal")


def native_flexion_deg(rest, gesture, limit):
    """PURE. `(m_rest - m_gesture) * limit` degrees, never negative (a
    muscle value beyond rest towards extension is not a curl)."""
    return max(0.0, (float(rest) - float(gesture)) * float(limit))


def native_finger_tables(digit):
    """PURE. `(full_deg, cap_deg)` per joint for a native finger, or None for
    a digit the platform table does not name (REFUSED by the caller: no
    generic 60/80/55 is substituted)."""
    rec = NATIVE_FINGER_MUSCLES.get(digit)
    if rec is None:
        return None
    full, cap = {}, {}
    for i, joint in enumerate(NATIVE_JOINT_ORDER):
        lim = NATIVE_FINGER_LIMIT_DEG[joint]
        full[joint] = round(native_flexion_deg(
            rec["rest"][i], rec["fist"][i], lim), 3)
        cap[joint] = round((1.0 + rec["rest"][i]) * lim, 3)
    return full, cap


#: THUMB. The thumb's muscles do not map one to one onto the three bones
#: (Thumb 1 Stretched and Thumb Spread both swing the proximal bone, about
#: different axes), so the native SEGMENT SWINGS below are recorded but are NOT
#: the pose table: measured off the native skeleton (native_table.json, mean of
#: Left and Right) the Fist gives 34.2 / 12.15 / 0.25 degrees, of which most of
#: the proximal swing is ABDUCTION (Spread -0.9) that this driver has no
#: channel for. Posing those angles about the opposition hinge overshoots: the
#: tip lands 83-87 mm above the palm against the native 70-73 (23-30 mm off).
#: DATA SETTLED IT (driver-v2/tools/thumbgrid.py, a 10 x 11 x 7 grid on both
#: hands): the joint angles that put THIS rig's thumb tip on the NATIVE fist tip
#: position (palm frame N, S, F) are Proximal 24, Intermediate + Distal
#: summing ~42 (a redundant pair: 24/42/0, 24/36/10 and 24/30/20 all sit within
#: 3.2-3.6 mm mean, 4.7-5.0 max, over both hands). The distal is pinned at the
#: native ~0. The tip position, not the segment-angle numbers, is the platform
#: truth that transfers across a different hinge geometry. THE TABLE IS
#: MEASURED ON 28fc7569's THUMB BONES; a re-seated thumb (thumb-fix candT) must
#: be re-fitted, not assumed.
#:
#: THE OPPOSITION PROBES ARE NOT NATIVE. pinch / grip / object_hold are
#: capability probes (`pinchboards`: "Not VRChat gestures"), the platform has
#: no such pose to agree with, and their tables are pinned byte-identical to
#: `opposition_sweep`. Under `native_flexion` the opposition sweep therefore
#: keeps its own thumb election (`measure_bend_toward`) and its absolute tables
#: exactly as before; only the FINGER hinge changes (palm-normal-free axis).
#: Measured on 28fc7569, giving the probe thumb the native palm-normal IP/DIP
#: hinge and a native-fraction table made the pinch gap WORSE (46.8 -> 85.3 mm)
#: because a pinch needs the thumb to reach the index, which a fist thumb need
#: not; that was measured, reverted, and is why the probes stay as they were.
NATIVE_THUMB_SWING_DEG = {"Proximal": 34.2, "Intermediate": 12.15,
                          "Distal": 0.25}
NATIVE_THUMB_FIST_DEG = {"Proximal": 24.0, "Intermediate": 42.0,
                         "Distal": 0.25}
#: Native limits of the thumb segments: the full-deflection swing of the
#: native single-muscle ladders (Left/Right minimum): Thumb 1 flexed 3.2 + the
#: Spread ladder 35.4 for the proximal segment (38.6), and Thumb 2 / Thumb 3
#: at -1.0: 59.8 / 60.0.
NATIVE_THUMB_LIMIT_DEG = {"Proximal": 38.6, "Intermediate": 59.8,
                          "Distal": 60.0}
#: The hinge's palm-normal component above which the elected axis is not a
#: knuckle-plane flexion hinge at all (sin 30 degrees): refuse, never "fix".
MAX_HINGE_NORMAL_COMPONENT = 0.5
NATIVE_TABLE_SOURCE = (
    "SDK HandsLayer muscles (unity_out/gestures.json, controller sha256 "
    "8be5629b433b271f10c8f2e42c13160c03eef1a777145cd0fdcd7b01eae9a2be): "
    "finger flexion_deg = (m_rest - m_fist) * muscle_limit_deg, mean of L/R; "
    "thumb fist = the angles that put this rig's thumb tip on the native fist "
    "tip (24/42/0.25, fitted on 28fc7569; native segment swings 34.2/12.15/"
    "0.25 are recorded, not posed), limits = single-muscle ladder swings; "
    "opposition probes (pinch/grip/object_hold) are not native and keep their "
    "own tables")


def curl_driver_mode(explicit=None) -> str:
    """The driver for this run: `explicit`, else `LB_HAND_CURL_DRIVER`,
    else the default. Anything unnamed is refused."""
    import os
    mode = explicit or os.environ.get(DRIVER_ENV) or DEFAULT_DRIVER
    if mode not in DRIVERS:
        raise ValueError(
            f"unknown hand curl driver {mode!r}; one of {DRIVERS}")
    return mode


def _unit3(v):
    n = math.sqrt(sum(float(c) * float(c) for c in v))
    if n <= 1e-12:
        return None
    return tuple(float(c) / n for c in v)


def _dot3(a, b):
    return sum(float(x) * float(y) for x, y in zip(a, b))


def _cross3(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def palm_frame_from_bones(fingers, wrist):
    """(F, S, N) in whatever space the inputs share, from BONES ONLY.

    `fingers` is a list of `(head, direction)` for each non-opposable
    digit's proximal bone, in contract order; `wrist` is the palm bone's
    head. F is the mean finger direction (along the hand), S the knuckle
    row (first finger head minus last) orthogonalised against F (across
    the hand), N = F x S signed so the wrist sits on +N. Returns
    `(frame, margin_mm)` or `(None, reason)`. Same construction as
    `factory.motion.hand.palm_frame`, generalised from the fixed
    Index/Middle/Little names to the digits the contract declares.
    """
    if len(fingers) < 2:
        return None, "fewer than two non-opposable digits to span a palm"
    total = [0.0, 0.0, 0.0]
    for _, direction in fingers:
        u = _unit3(direction)
        if u is None:
            return None, "a finger proximal bone has zero length"
        total = [a + b for a, b in zip(total, u)]
    F = _unit3(total)
    if F is None:
        return None, "finger directions cancel"
    row = [a - b for a, b in zip(fingers[0][0], fingers[-1][0])]
    row = [r - F[i] * _dot3(row, F) for i, r in enumerate(row)]
    S = _unit3(row)
    if S is None:
        return None, "knuckle row is degenerate"
    N = _unit3(_cross3(F, S))
    centroid = [sum(float(h[i]) for h, _ in fingers) / len(fingers)
                for i in range(3)]
    to_wrist = [float(w) - c for w, c in zip(wrist, centroid)]
    margin = _dot3(to_wrist, N)
    if margin < 0.0:
        N = tuple(-c for c in N)
        S = tuple(-c for c in S)
    return {"F": F, "S": S, "N": N}, abs(margin) * 1000.0


def decompose_motion(displacement, frame):
    """A tip displacement split into palmar / lateral / along-hand parts.

    Components in mm and fractions of the total length. `lateral` is along
    the knuckle row S (abduction); `palmar` along +N (into the palm).
    """
    total = math.sqrt(_dot3(displacement, displacement))
    into = _dot3(displacement, frame["N"])
    lat = _dot3(displacement, frame["S"])
    along = _dot3(displacement, frame["F"])
    live = total > 1e-12
    return {"into_palm_mm": into * 1000.0, "lateral_mm": lat * 1000.0,
            "along_hand_mm": along * 1000.0,
            "total_mm": total * 1000.0,
            "palmar_fraction": (into / total) if live else 0.0,
            "lateral_fraction": (abs(lat) / total) if live else 1.0}


def elect_flexion(candidates, frame, *,
                  max_lateral=MAX_LATERAL_FRACTION,
                  min_palmar=MIN_PALMAR_FRACTION,
                  reach=None, min_motion=MIN_MOTION_FRACTION,
                  probe_deg=PROBE_DEG):
    """PURE. Elect the (axis, sign) whose tip motion is a FLEXION.

    `candidates` is a list of `{"axis","sign","displacement"}` (metres,
    the fingertip's displacement for a PROBE_DEG turn of the proximal
    bone about that local axis). A candidate QUALIFIES when its motion is
    palmar (into > 0, palmar fraction >= `min_palmar`) and its lateral
    fraction is <= `max_lateral`, and (when `reach`, the tip's distance
    from the proximal pivot in metres, is given) it moves the tip at least
    `min_motion` of the chord a `probe_deg` swing of the digit sweeps; the
    qualifying candidate that moves the tip furthest into the palm wins. None qualifying -> `elected` is None
    and `reason` says why (the closest miss is reported); nothing is
    elected by a weaker rule.
    """
    table = []
    floor_mm = (min_motion * 2.0 * reach * 1000.0
                * math.sin(math.radians(probe_deg) / 2.0)
                if reach else 0.0)
    for cand in candidates:
        row = {"axis": cand["axis"], "sign": cand["sign"]}
        row.update({k: round(v, 4) for k, v in
                    decompose_motion(cand["displacement"], frame).items()})
        row["qualifies"] = bool(
            row["into_palm_mm"] > 0.0
            and row["palmar_fraction"] >= min_palmar
            and row["lateral_fraction"] <= max_lateral
            and row["total_mm"] >= floor_mm)
        table.append(row)
    ok = [r for r in table if r["qualifies"]]
    if not ok:
        best = min(table, key=lambda r: r["lateral_fraction"]
                   - r["palmar_fraction"]) if table else None
        return {"elected": None, "candidates": table,
                "reason": (
                    "no local axis of the proximal bone moves the "
                    f"fingertip as a flexion (palmar fraction >= "
                    f"{min_palmar}, lateral fraction <= {max_lateral}, "
                    f"into > 0, motion >= {floor_mm:.2f} mm); "
                    f"closest: {best}")}
    win = max(ok, key=lambda r: r["into_palm_mm"])
    return {"elected": win, "candidates": table, "reason": None}


def finger_side_direction(thumb_base, finger_heads, frame):
    """PURE. The unit vector ACROSS the palm from the thumb's base toward the
    knuckle row's centre, with the palm-normal and along-hand components
    removed, or None when they are degenerate. Read off the rig's own bones,
    never from a left/right name: it is 'the fingers' side' by construction
    on either hand."""
    if not finger_heads:
        return None
    centre = [sum(float(h[i]) for h in finger_heads) / len(finger_heads)
              for i in range(3)]
    u = [c - float(b) for c, b in zip(centre, thumb_base)]
    for axis in (frame["N"], frame["F"]):
        d = _dot3(u, axis)
        u = [x - d * a for x, a in zip(u, axis)]
    return _unit3(u)


def decompose_thumb_motion(displacement, frame, finger_dir):
    """A thumb-tip displacement (metres) as signed palmar / finger-side /
    along-hand millimetres and the palmar and finger-side fractions of the
    total length."""
    total = math.sqrt(_dot3(displacement, displacement))
    pal = _dot3(displacement, frame["N"])
    side = _dot3(displacement, finger_dir)
    along = _dot3(displacement, frame["F"])
    live = total > 1e-12
    return {"into_palm_mm": pal * 1000.0, "finger_side_mm": side * 1000.0,
            "along_hand_mm": along * 1000.0, "total_mm": total * 1000.0,
            "palmar_fraction": (pal / total) if live else 0.0,
            "finger_side_fraction": (side / total) if live else 0.0}


def elect_opposition_flexion(candidates, frame, finger_dir, *,
                             min_palmar=MIN_THUMB_PALMAR_FRACTION,
                             min_finger_side=MIN_THUMB_FINGER_SIDE_FRACTION,
                             reach=None, min_motion=MIN_MOTION_FRACTION,
                             probe_deg=PROBE_DEG):
    """PURE. Elect the (axis, sign) whose thumb-tip motion is an opposition
    flexion: palmar (into > 0) AND toward the fingers' side (> 0), each with
    at least its minimum share of the displacement, and at least
    `min_motion` of the chord a `probe_deg` swing of the thumb sweeps. The
    qualifying candidate with the largest geometric mean of the two
    components wins. None qualifying -> `elected` None with the closest miss
    reported; nothing is elected by a weaker rule and no fallback exists.

    `candidates` is `[{"axis","sign","displacement", ...}]` (metres).
    """
    floor_mm = (min_motion * 2.0 * reach * 1000.0
                * math.sin(math.radians(probe_deg) / 2.0)
                if reach else 0.0)
    table = []
    for cand in candidates:
        row = {"axis": cand["axis"], "sign": cand["sign"]}
        if cand.get("declared"):
            row["declared"] = True
        row.update({k: round(v, 4) for k, v in decompose_thumb_motion(
            cand["displacement"], frame, finger_dir).items()})
        row["qualifies"] = bool(
            row["into_palm_mm"] > 0.0 and row["finger_side_mm"] > 0.0
            and row["palmar_fraction"] >= min_palmar
            and row["finger_side_fraction"] >= min_finger_side
            and row["total_mm"] >= floor_mm)
        table.append(row)
    ok = [r for r in table if r["qualifies"]]
    if not ok:
        best = max(table, key=lambda r: min(r["palmar_fraction"],
                                            r["finger_side_fraction"])
                   ) if table else None
        return {"elected": None, "candidates": table,
                "reason": (
                    "no hinge moves the thumb tip as an opposition flexion "
                    f"(palmar fraction >= {min_palmar} and into > 0, "
                    f"finger-side fraction >= {min_finger_side} and toward "
                    f"the fingers, motion >= {floor_mm:.2f} mm); closest: "
                    f"{best}")}
    win = max(ok, key=lambda r: math.sqrt(
        r["into_palm_mm"] * r["finger_side_mm"]))
    return {"elected": win, "candidates": table, "reason": None}


def _thumb_rest_points(anatomy, armature, side, digit):  # pragma: no cover
    """World rest position of the thumb's base and of every non-opposable
    digit's proximal head, or `(None, None)` when a bone is missing."""
    world = armature.matrix_world
    base = armature.data.bones.get(
        anatomy.bone(side, digit, anatomy.joints(digit)[0]))
    if base is None:
        return None, None
    heads = []
    for other in anatomy.digits_on(side):
        if is_opposable(anatomy, other):
            continue
        bone = armature.data.bones.get(
            anatomy.bone(side, other, anatomy.joints(other)[0]))
        if bone is None:
            return None, None
        heads.append(tuple(world @ bone.head_local))
    return tuple(world @ base.head_local), heads


def _probe_declared(anatomy, armature, side, digit, bend):  # pragma: no cover
    """Tip displacement (world) for a PROBE_DEG turn of the proximal bone
    about a DECLARED free hinge. Leaves the pose cleared."""
    joints = anatomy.joints(digit)
    proximal = armature.pose.bones.get(
        anatomy.bone(side, digit, joints[0]))
    tip_bone = armature.pose.bones.get(
        anatomy.bone(side, digit, joints[-1]))
    if proximal is None or tip_bone is None:
        return None
    _clear(armature)
    bpy.context.view_layer.update()
    rest = tuple(armature.matrix_world @ tip_bone.tail)
    _drive(proximal, bend, PROBE_DEG)
    bpy.context.view_layer.update()
    moved = tuple(armature.matrix_world @ tip_bone.tail)
    _clear(armature)
    bpy.context.view_layer.update()
    return tuple(m - r for m, r in zip(moved, rest))


def _posed_full_curl(anatomy, armature, side, digit, bend, frame,
                     finger_dir):                        # pragma: no cover
    """WHAT THE SWEEP ACTUALLY POSES: the thumb tip's motion at grade 1.0
    (FULL_CURL on every joint) about the elected hinge, decomposed. Recorded,
    not used to elect (the election is a one-joint probe, like the fingers');
    it is what says whether the whole-chain fist thumb overshoots."""
    joints = anatomy.joints(digit)
    tip_bone = armature.pose.bones.get(
        anatomy.bone(side, digit, joints[-1]))
    if tip_bone is None:
        return None
    _clear(armature)
    bpy.context.view_layer.update()
    rest = tuple(armature.matrix_world @ tip_bone.tail)
    _pose_digit(anatomy, armature, side, digit, 1.0, bend)
    bpy.context.view_layer.update()
    moved = tuple(armature.matrix_world @ tip_bone.tail)
    _clear(armature)
    bpy.context.view_layer.update()
    d = decompose_thumb_motion(tuple(m - r for m, r in zip(moved, rest)),
                               frame, finger_dir)
    return {k: round(v, 3) for k, v in d.items()}


def _measure_thumb(anatomy, armature, side, digit, probed, frame_info,
                   frame_err, base):                      # pragma: no cover
    """The anatomical driver's election for an OPPOSABLE digit.

    If the contract declares this digit's hinge (`opposition_axis`, else
    `curl_axis`), THAT hinge is the only candidate and is tested against the
    same opposition criteria: a declaration that does not oppose is
    UNMEASURED, never replaced by a search. With no declaration the six local
    cardinals are the candidates, exactly as for a finger. Every refusal
    carries its reason; nothing falls back to the distance-to-wrist rule.
    """
    def refuse(reason):
        return dict(base, unmeasured=True, driver_applies=True,
                    election=DRIVER_THUMB, reason=reason)

    if frame_info is None:
        return refuse(f"no palm frame: {frame_err}")
    if frame_info["margin_mm"] < MIN_PALMAR_MARGIN_MM:
        return refuse(f"palmar side is not determined: the wrist sits "
                      f"{frame_info['margin_mm']:.3f} mm off the knuckle "
                      f"plane (< {MIN_PALMAR_MARGIN_MM})")
    thumb_base, finger_heads = _thumb_rest_points(anatomy, armature, side,
                                                  digit)
    if thumb_base is None:
        return refuse("a thumb or finger proximal bone is missing")
    frame = frame_info["frame"]
    finger_dir = finger_side_direction(thumb_base, finger_heads, frame)
    if finger_dir is None:
        return refuse("the finger-side direction across the palm is "
                      "degenerate")
    try:
        declared = (_declared_bend(anatomy, armature, side, digit,
                                   "opposition_axis")
                    or _declared_bend(anatomy, armature, side, digit,
                                      "curl_axis"))
    except ValueError as exc:
        return refuse(f"the declared hinge was refused: {exc}")
    if declared is not None:
        disp = _probe_declared(anatomy, armature, side, digit, declared)
        if disp is None:
            return refuse("a thumb bone is missing")
        candidates = [{"axis": declared["axis"], "sign": declared["sign"],
                       "displacement": disp, "declared": True}]
    else:
        candidates = probed["candidates"]
    result = elect_opposition_flexion(candidates, frame, finger_dir,
                                      reach=probed["reach"])
    if result["elected"] is None:
        return refuse(result["reason"])
    win = result["elected"]
    cand = next(c for c in candidates if c["axis"] == win["axis"]
                and c["sign"] == win["sign"])
    if declared is not None:
        bend = dict(declared)
        bend.update(base)
    else:
        bend = dict(base, axis=win["axis"], sign=win["sign"])
    bend.update(
        curled_tip_to_palm_mm=(round(cand["tip_to_palm"] * 1000.0, 3)
                               if "tip_to_palm" in cand else None),
        driver_applies=True, election=DRIVER_THUMB,
        hinge_source=("contract:opposition_axis/curl_axis"
                      if declared is not None else "search:local cardinals"),
        into_palm_mm=round(win["into_palm_mm"], 3),
        finger_side_mm=round(win["finger_side_mm"], 3),
        along_hand_mm=round(win["along_hand_mm"], 3),
        palmar_fraction=round(win["palmar_fraction"], 4),
        finger_side_fraction=round(win["finger_side_fraction"], 4),
        finger_side_dir=[round(c, 4) for c in finger_dir],
        min_palmar_fraction=MIN_THUMB_PALMAR_FRACTION,
        min_finger_side_fraction=MIN_THUMB_FINGER_SIDE_FRACTION,
        candidates_considered=len(candidates))
    bend["posed_full_curl"] = _posed_full_curl(
        anatomy, armature, side, digit, bend, frame, finger_dir)
    return bend


def hinge_without_normal(cols_world, index, sign, normal):
    """PURE. The elected hinge for one bone with its palm-normal component
    removed, expressed in that bone's OWN rest frame.

    `cols_world` are the bone's three rest-frame axes (its local X, Y, Z) in
    world space (each may carry the armature's uniform scale); `index` and
    `sign` name the elected cardinal; `normal` is the unit palm normal. The
    world hinge is `sign * unit(cols[index])`; its component along `normal`
    is what the bone's roll tilts OUT of the knuckle plane (measured on
    28fc7569: +0.25 Left / -0.11 Right against a native ~0) and it is removed,
    leaving the hinge in the knuckle plane. Returns
    `{"local", "component", "tilt_deg"}` where `local` is the unit axis in the
    bone's frame (what `_drive` writes as an axis-angle rotation),
    `component` the SIGNED removed component and `tilt_deg` its angle. Raises
    ValueError when the hinge is more than 30 degrees out of the plane
    (`MAX_HINGE_NORMAL_COMPONENT`): that is not a flexion hinge and is refused,
    never repaired.
    """
    a = _unit3(cols_world[index])
    if a is None:
        raise ValueError("a bone rest axis has zero length")
    a = tuple(float(sign) * c for c in a)
    comp = _dot3(a, normal)
    if abs(comp) > MAX_HINGE_NORMAL_COMPONENT:
        tilt = math.degrees(math.asin(min(1.0, abs(comp))))
        raise ValueError(
            f"the elected hinge lies {tilt:.1f} degrees out of the knuckle "
            f"plane (palm-normal component {comp:.3f} > "
            f"{MAX_HINGE_NORMAL_COMPONENT}); not a flexion hinge")
    flat = _unit3(tuple(x - comp * n for x, n in zip(a, normal)))
    return {"local": world_axis_to_local(cols_world, flat),
            "component": comp,
            "tilt_deg": math.degrees(math.asin(max(-1.0, min(1.0, comp))))}


def world_axis_to_local(cols_world, axis_world):
    """PURE. Components of a world unit axis in a bone frame whose axes are
    `cols_world` (orthogonal, common uniform scale k: each column has length
    k), renormalised to a unit local axis."""
    local = []
    for col in cols_world:
        n2 = _dot3(col, col)
        local.append(_dot3(col, axis_world) / n2 if n2 > 1e-24 else 0.0)
    return _unit3(local)


def sign_toward(axis, pivot, tip, direction):
    """PURE. +1.0 when a positive turn about `axis` (through `pivot`) carries
    `tip` towards `direction`, else -1.0; raises ValueError when the turn
    does not move the tip along `direction` at all (nothing to decide)."""
    r = tuple(t - p for t, p in zip(tip, pivot))
    move = _dot3(_cross3(axis, r), direction)
    if abs(move) <= 1e-12:
        raise ValueError("the hinge does not carry the tip along the "
                         "requested direction")
    return 1.0 if move > 0.0 else -1.0


def full_curl_deg(bend, joint, grade):
    """PURE. Degrees for `joint` at `grade` of full: the bend's own native
    table (capped at its native maximum) when it carries one, else the v1
    `FULL_CURL`."""
    full = (bend or {}).get("curl_full_deg")
    if full is None:
        return curl_degrees(joint, grade)
    deg = float(full.get(joint, 0.0)) * float(grade)
    cap = ((bend.get("curl_caps_deg") or {}).get(joint))
    return min(deg, cap) if cap is not None else deg


def _bone_frame_world(armature, name):
    """A bone's rest-frame axes (local X, Y, Z) in WORLD space, as three
    tuples. Columns of `matrix_local`, read column-wise (see `_bone_rest`)."""
    bone = armature.data.bones.get(name)
    if bone is None:
        raise KeyError(f"bone {name} is missing")
    m = bone.matrix_local
    m3 = armature.matrix_world.to_3x3()
    return [tuple(m3 @ Vector(tuple(m[r][c] for r in range(3))))
            for c in range(3)]


def _native_finger(anatomy, armature, side, digit, bend,
                   frame_info):
    """`native_flexion` for a FINGER: the elected (axis, sign) becomes a free
    per-bone hinge with its palm-normal component removed, and the curl comes
    from the native table. Refuses (unmeasured, reason) instead of falling
    back to the cardinal hinge or the generic table."""
    def refuse(reason):
        return dict(bend, unmeasured=True, reason=reason)

    tables = native_finger_tables(digit)
    if tables is None:
        return refuse(f"no native curl table for digit {digit!r} (platform "
                      f"table names {sorted(NATIVE_FINGER_MUSCLES)}); the "
                      "generic curl is not substituted")
    full, cap = tables
    index = "XYZ".index(bend["axis"])
    normal = tuple(frame_info["frame"]["N"])
    axis_local, removed = {}, {}
    for joint in anatomy.joints(digit):
        name = anatomy.bone(side, digit, joint)
        try:
            hinge = hinge_without_normal(
                _bone_frame_world(armature, name), index, bend["sign"],
                normal)
        except (ValueError, KeyError) as exc:
            return refuse(f"{name}: {exc}")
        axis_local[name] = tuple(hinge["local"])
        removed[name] = {"palm_normal_component": round(hinge["component"], 4),
                         "tilt_deg": round(hinge["tilt_deg"], 3)}
    out = dict(bend)
    out.update(axis_local=axis_local, hinge_model="elected axis, palm-normal "
               "component removed (free per-bone hinge)",
               palm_normal_removed=removed, curl_full_deg=full,
               curl_caps_deg=cap, curl_table_source=NATIVE_TABLE_SOURCE)
    return out


def _native_thumb(anatomy, armature, side, digit, bend,
                  frame_info):
    """`native_flexion` for the THUMB: proximal keeps the elected opposition
    hinge, intermediate and distal turn about the PALM NORMAL (sign chosen so a
    positive turn carries the tip towards the fingers' side), and the tables are
    the native ones, capped at the native limits."""
    def refuse(reason):
        return dict(bend, unmeasured=True, reason=reason)

    normal = tuple(frame_info["frame"]["N"])
    direction = bend.get("finger_side_dir")
    if direction is None:
        return refuse("no finger-side direction recorded by the election")
    joints = list(anatomy.joints(digit))
    tip_bone = armature.data.bones.get(anatomy.bone(side, digit, joints[-1]))
    if tip_bone is None:
        return refuse("a thumb bone is missing")
    world = armature.matrix_world
    tip = tuple(world @ tip_bone.tail_local)
    axis_local = dict(bend.get("axis_local") or {})
    axes = {joints[0]: "opposition (elected/declared hinge)"}
    for joint in joints[1:]:
        name = anatomy.bone(side, digit, joint)
        bone = armature.data.bones.get(name)
        if bone is None:
            return refuse(f"thumb bone {name} is missing")
        try:
            sign = sign_toward(normal, tuple(world @ bone.head_local), tip,
                               tuple(direction))
        except ValueError as exc:
            return refuse(f"{name}: {exc}")
        axis = tuple(sign * c for c in normal)
        axis_local[name] = tuple(world_axis_to_local(
            _bone_frame_world(armature, name), axis))
        axes[joint] = "palm normal"
    fist = {j: min(float(NATIVE_THUMB_FIST_DEG.get(j, 0.0)),
                   NATIVE_THUMB_LIMIT_DEG[j]) for j in joints}
    out = dict(bend)
    out.update(axis_local=axis_local, thumb_joint_axes=axes,
               hinge_model="proximal: opposition hinge; intermediate/distal: "
               "palm normal",
               curl_full_deg=fist,
               curl_caps_deg={j: NATIVE_THUMB_LIMIT_DEG[j] for j in joints},
               curl_table_source=NATIVE_TABLE_SOURCE)
    return out


def _probe_candidates(anatomy, armature, side, digit):    # pragma: no cover
    """Turn the proximal bone PROBE_DEG about each local cardinal, both
    ways, and record the tip's distance to the palm head (armature space,
    exactly as the original election measured it) and its world
    displacement. Leaves the pose cleared. None when a bone is missing."""
    joints = anatomy.joints(digit)
    proximal = armature.pose.bones.get(
        anatomy.bone(side, digit, joints[0]))
    tip_bone = armature.pose.bones.get(
        anatomy.bone(side, digit, joints[-1]))
    palm_name = (anatomy.contract.data["hands"].get("palm_bone")
                 or "{side}Hand").format(side=side)
    palm = armature.pose.bones.get(palm_name)
    if proximal is None or tip_bone is None or palm is None:
        return None
    world = armature.matrix_world

    def state():
        bpy.context.view_layer.update()
        return ((tip_bone.tail - palm.head).length,
                tuple(world @ tip_bone.tail))

    original = proximal.rotation_mode
    proximal.rotation_mode = "XYZ"
    proximal.rotation_euler = (0.0, 0.0, 0.0)
    rest_dist, rest_world = state()
    out = []
    for axis in "XYZ":
        index = "XYZ".index(axis)
        for sign in (1.0, -1.0):
            euler = [0.0, 0.0, 0.0]
            euler[index] = math.radians(PROBE_DEG) * sign
            proximal.rotation_euler = euler
            dist, pos = state()
            proximal.rotation_euler = (0.0, 0.0, 0.0)
            out.append({"axis": axis, "sign": sign, "tip_to_palm": dist,
                        "displacement": tuple(
                            p - r for p, r in zip(pos, rest_world))})
    proximal.rotation_mode = original
    bpy.context.view_layer.update()
    return {"rest_tip_to_palm": rest_dist, "candidates": out,
            "reach": float((tip_bone.tail - proximal.head).length)}


def _palm_frame_world(anatomy, armature, side):           # pragma: no cover
    """The palm frame from this rig's REST bones, rotated into world.
    Returns `(info, None)` or `(None, reason)`."""
    fingers = []
    for digit in anatomy.digits_on(side):
        if is_opposable(anatomy, digit):
            continue
        bone = armature.data.bones.get(
            anatomy.bone(side, digit, anatomy.joints(digit)[0]))
        if bone is None:
            return None, f"{side}{digit} proximal bone is missing"
        fingers.append((tuple(bone.head_local),
                        tuple(bone.tail_local - bone.head_local)))
    palm_name = (anatomy.contract.data["hands"].get("palm_bone")
                 or "{side}Hand").format(side=side)
    wrist = armature.data.bones.get(palm_name)
    if wrist is None:
        return None, f"palm bone {palm_name} is missing"
    frame, margin = palm_frame_from_bones(fingers, tuple(wrist.head_local))
    if frame is None:
        return None, margin
    m3 = armature.matrix_world.to_3x3()
    world = {key: _unit3(tuple(m3 @ Vector(vec)))
             for key, vec in frame.items()}
    return {"frame": world, "margin_mm": margin,
            "frame_armature": frame}, None


def measure_bend(anatomy, armature, side, digit, driver=None):
    """WHICH WAY this digit closes, MEASURED on this rig.

    Three drivers (DRIVER_LEGACY / DRIVER_ANATOMICAL / DRIVER_NATIVE above);
    `native_flexion` runs the anatomical election and then extends its result
    (`_native_finger` / `_native_thumb`: palm-normal-free hinge, native
    curl tables), refusing rather than falling back. Chosen by
    `driver`, else `LB_HAND_CURL_DRIVER`, else the default. Every result
    names its driver and carries the tip motion the election implies
    (`into_palm_mm`, `lateral_mm`, `lateral_fraction`) so a certificate can
    say exactly what pose was measured. An OPPOSABLE digit is not a finger
    flexion (it opposes across the palm): under the anatomical driver it
    gets its own `opposition_flexion` election (`_measure_thumb`: palmar AND
    toward the fingers' side; refused if none qualifies). A
    digit no axis of which flexes is returned as
    `{"unmeasured": True, "reason": ...}`, never driven.
    """
    requested = curl_driver_mode(driver)
    if requested != DRIVER_NATIVE:
        return _measure_bend(anatomy, armature, side, digit, requested,
                             requested)
    bend = _measure_bend(anatomy, armature, side, digit, DRIVER_ANATOMICAL,
                         DRIVER_NATIVE)
    if bend is None or is_unmeasured(bend):
        return bend
    frame_info, frame_err = _palm_frame_world(anatomy, armature, side)
    if frame_info is None:                    # cannot happen after an election
        return dict(bend, unmeasured=True,
                    reason=f"no palm frame: {frame_err}")
    if is_opposable(anatomy, digit):
        out = _native_thumb(anatomy, armature, side, digit, bend, frame_info)
        if not is_unmeasured(out):
            out["posed_full_curl"] = _posed_full_curl(
                anatomy, armature, side, digit, out, frame_info["frame"],
                tuple(out["finger_side_dir"]))
        return out
    return _native_finger(anatomy, armature, side, digit, bend, frame_info)


def _measure_bend(anatomy, armature, side, digit, mode, label):
    """The election. `mode` is the ELECTION rule (legacy / anatomical);
    `label` the driver the record is filed under (native runs the anatomical
    election, so the two differ there)."""
    probed = _probe_candidates(anatomy, armature, side, digit)
    if probed is None:
        return None
    frame_info, frame_err = _palm_frame_world(anatomy, armature, side)

    def motion(cand):
        if frame_info is None:
            return {}
        d = decompose_motion(cand["displacement"], frame_info["frame"])
        return {"into_palm_mm": round(d["into_palm_mm"], 3),
                "lateral_mm": round(d["lateral_mm"], 3),
                "lateral_fraction": round(d["lateral_fraction"], 4),
                "palmar_fraction": round(d["palmar_fraction"], 4)}

    base = {"driver": label, "driver_version": DRIVER_VERSIONS[label],
            "rest_tip_to_palm_mm": round(
                probed["rest_tip_to_palm"] * 1000.0, 3)}
    if frame_info is not None:
        base["palmar_sign_margin_mm"] = round(frame_info["margin_mm"], 3)
    if mode == DRIVER_ANATOMICAL and is_opposable(anatomy, digit):
        # A THUMB IS NOT A FINGER FLEXION: it gets its own election
        # (opposition flexion), refused rather than defaulted.
        return _measure_thumb(anatomy, armature, side, digit, probed,
                              frame_info, frame_err, base)
    applies = mode == DRIVER_ANATOMICAL and not is_opposable(
        anatomy, digit)
    if not applies:
        best = legacy_election(probed["candidates"])
        rec = dict(base, axis=best["axis"], sign=best["sign"],
                   curled_tip_to_palm_mm=round(
                       best["tip_to_palm"] * 1000.0, 3),
                   driver_applies=(mode == DRIVER_LEGACY),
                   **motion(best))
        rec["election"] = (DRIVER_LEGACY if mode == DRIVER_LEGACY else
                           DRIVER_LEGACY + " (opposable digit: flexion "
                           "election not applicable)")
        if frame_info is None:
            rec["palm_frame_unavailable"] = frame_err
        return rec

    if frame_info is None:
        return dict(base, unmeasured=True, driver_applies=True,
                    reason=f"no palm frame: {frame_err}")
    if frame_info["margin_mm"] < MIN_PALMAR_MARGIN_MM:
        return dict(base, unmeasured=True, driver_applies=True,
                    reason=(f"palmar side is not determined: the wrist sits "
                            f"{frame_info['margin_mm']:.3f} mm off the "
                            f"knuckle plane (< {MIN_PALMAR_MARGIN_MM}); the "
                            "sign of the palm normal is a coin flip"))
    result = elect_flexion(probed["candidates"], frame_info["frame"],
                           reach=probed["reach"])
    if result["elected"] is None:
        return dict(base, unmeasured=True, driver_applies=True,
                    reason=result["reason"])
    win = result["elected"]
    cand = next(c for c in probed["candidates"]
                if c["axis"] == win["axis"] and c["sign"] == win["sign"])
    return dict(base, axis=win["axis"], sign=win["sign"],
                curled_tip_to_palm_mm=round(cand["tip_to_palm"] * 1000.0, 3),
                driver_applies=True, election=DRIVER_ANATOMICAL,
                max_lateral_fraction=MAX_LATERAL_FRACTION,
                **motion(cand))


def legacy_election(candidates):
    """PURE. The original rule, byte for byte: the FIRST candidate (axis
    X,Y,Z; sign +,-) with the strictly smallest tip-to-palm distance."""
    best = None
    for cand in candidates:
        if best is None or cand["tip_to_palm"] < best["tip_to_palm"]:
            best = cand
    return best


def is_unmeasured(bend) -> bool:
    """A bend the driver refused to elect (see `measure_bend`)."""
    return bool(bend) and bool(bend.get("unmeasured"))


def driver_summary(bends, sweep_id, previous=None):
    """The facts block that says WHICH DRIVER posed WHICH DIGIT, for the
    sweep's report (and so the certificate). `bends` maps
    `(side, digit) -> bend`. Merges over `previous` so the three hand
    sweeps each contribute under their own id."""
    digits, unmeasured = {}, {}
    for (side, digit), bend in sorted(bends.items()):
        key = f"{side}.{digit}"
        if not bend:
            unmeasured[key] = "a required bone is missing"
            continue
        if is_unmeasured(bend):
            unmeasured[key] = bend.get("reason")
            continue
        digits[key] = {k: bend[k] for k in (
            "axis", "sign", "election", "driver_applies", "into_palm_mm",
            "lateral_mm", "lateral_fraction", "palmar_fraction",
            "palmar_sign_margin_mm", "finger_side_mm",
            "finger_side_fraction", "along_hand_mm", "finger_side_dir",
            "hinge_source", "posed_full_curl", "hinge_model",
            "palm_normal_removed", "thumb_joint_axes", "curl_full_deg",
            "curl_caps_deg") if k in bend}
    out = dict(previous or {})
    mode = curl_driver_mode()
    out["version"] = DRIVER_VERSIONS[mode]
    out["mode"] = mode
    if mode == DRIVER_NATIVE:
        out["curl_table_source"] = NATIVE_TABLE_SOURCE
    sweeps = dict(out.get("sweeps") or {})
    sweeps[sweep_id] = digits
    out["sweeps"] = sweeps
    if unmeasured:
        out["unmeasured"] = dict(out.get("unmeasured") or {}, **unmeasured)
    return out


def _bone_rest(armature, name):                    # pragma: no cover
    """`digit_axis.BoneRest` for one bone, in armature space.

    `matrix_local`'s upper-left 3x3 holds the rest frame's COLUMNS, and
    column 1 runs head->tail. Read out column-wise on purpose: reading
    it row-wise transposes the frame, which turns every local axis
    question into a plausible wrong answer. Same construction as
    `blender_scripts/authoring/thumb/thumbprobe.py:bone_rest`, which
    already does this correctly; quoted rather than imported so this
    module keeps no dependency on a one-shot authoring script.
    """
    bone = armature.data.bones[name]
    m = bone.matrix_local
    frame = tuple(tuple(m[r][c] for r in range(3)) for c in range(3))
    return da.BoneRest(name=name, head=tuple(bone.head_local),
                       tail=tuple(bone.tail_local), frame=frame)


def _digit_rest(anatomy, armature, side, digit):   # pragma: no cover
    names = [anatomy.bone(side, digit, j) for j in anatomy.joints(digit)]
    if any(n not in armature.data.bones for n in names):
        return None
    return da.DigitRest(name=f"{side}{digit}",
                        bones=tuple(_bone_rest(armature, n) for n in names))


def _axis_declaration(anatomy, digit, key):
    """The contract block that declares this digit's hinge, or None.

    NEVER decided from an axis NAME and never from the digit's name.
    `factory/motion/deformharness.py` records what that cost: the
    refusal used to be driven by testing a channel's axis string and
    printed "no contract declares that axis" long after one did.
    """
    try:
        spec = anatomy.contract.digit_spec(digit)
    except Exception:                                      # noqa: BLE001
        return None
    block = (spec or {}).get(key)
    if not isinstance(block, dict):
        return None
    target = block.get("target")
    if not isinstance(target, dict) or not target.get("point"):
        return None
    return block


def _declared_point(armature, side, point):
    """Resolve a declared `{side}BoneName.tail` into armature space."""
    name, _, attribute = str(point).format(side=side).rpartition(".")
    bone = armature.data.bones.get(name)
    if bone is None or attribute not in ("head", "tail"):
        return None
    return tuple(getattr(bone, attribute + "_local"))


def _declared_bend(anatomy, armature, side, digit, key, normal=None):
    """The hinge the CONTRACT declares, as a bend record the posers can
    drive. Returns None when this digit carries no declaration.

    THE AUTHORITY IS `axis_local`: the declared armature-space hinge
    resolved into each joint's OWN rest frame, which is what a poser
    writes. `axis` and `sign` are kept because `axes_*.json` and the
    boards read them, and they are now a REPORT of the nearest cardinal
    rather than the thing that gets driven -- `cardinal_error_deg` says
    how wrong driving them would have been.

    The sign is already carried by the vector. `digit_axis`'s
    `_oriented_toward` orients the hinge so a POSITIVE rotation closes
    the digit, so a poser must NOT multiply by `sign` again.
    """
    block = _axis_declaration(anatomy, digit, key)
    if block is None:
        return None
    chain = _digit_rest(anatomy, armature, side, digit)
    if chain is None:
        return None
    target = _declared_point(armature, side, block["target"]["point"])
    if target is None:
        return None

    elected = da.elect_closing_axis(chain, target, normal)

    required = block.get("objective") or block.get("required_basis")
    if required and elected.basis != required:
        # An axis produced under a different objective must not be
        # driven under this declaration. Refuse rather than fall back.
        raise ValueError(
            f"{side}{digit}: contract {key} requires basis {required!r} "
            f"but the rest pose elected {elected.basis!r}; the declared "
            "objective did not apply and driving this would certify a "
            "hinge the contract does not declare")

    return {"axis": elected.cardinal, "sign": elected.sign,
            "axis_local": {name: tuple(vec)
                           for name, vec in elected.axis_local.items()},
            "axis_world": tuple(elected.axis),
            "basis": elected.basis,
            "cardinal_error_deg": round(elected.cardinal_error_deg, 6),
            "source": f"contract:{key}",
            "objective": "toward " + str(block["target"]["point"])}


def measure_bend_toward(anatomy, armature, side, digit, target_bone,
                        *, hinge_override=None):
    """WHICH WAY an OPPOSABLE digit closes, against the right objective.

    `measure_bend` above scores each candidate axis by how close it
    brings the tip to the PALM, and for a finger that is exactly right:
    fingers curl into the palm. For a THUMB it is exactly wrong. A thumb
    does not fold to the wrist, it opposes ACROSS the palm to meet a
    finger, and scored against the palm the winning axis is the one that
    folds it backward.

    That is not hypothetical. Measured on the Zyvrax hand, the thumb tip
    at full closure sat at F = -45.4mm while its own base was at
    F = -30.5mm -- fifteen millimetres PROXIMAL of where it started,
    travelling away from every finger. The separation decomposed as
    -34.7mm along the palm and +0.3mm out of it, so the opposition angle
    was right and the sweep was backwards. The pinch gap read 72.187mm
    against a 5mm requirement, and four separate anatomy hypotheses were
    tested and refuted before the driver itself was suspected.

    The anatomy contract already carries the distinction: Thumb is
    declared `opposable: "measured"` where the three fingers are false.
    This function is the one place that reads it.

    THE SEARCH IS NO LONGER THE FIRST ANSWER. `contracts/anatomy/
    lord-zyvrax.json` declares this hinge as a TARGET plus a DERIVATION
    (`hands.digits[Thumb].opposition_axis`, and `curl_axis` declares the
    same target), and `digit_axis.elect_closing_axis` builds a FREE
    armature-space vector from it. This search can only ever return one
    of SIX local cardinals, and the declared hinge is not one of them:
    measured on the recorded rest table it lies 34.1507 deg (Left) /
    34.1494 (Right) off the nearest cardinal on the 0.9.0 master and
    11.2639 / 11.2642 on c15_solved, and `thumbaxis.py` reads the same
    11.263948 on 8.2.0-pc-palm-shell. Agreeing about which cardinal is
    NEAREST -- which this search does, on every thumb joint of both
    hands -- is not agreeing about the axis.

    So the declaration is asked first and the search is the FALLBACK,
    for a rig whose contract declares nothing. It is not deleted,
    because what it exists for is still right: the closing direction
    must be READ OFF THE RIG rather than hard-coded, or the next avatar
    curls half its digits backwards. What was wrong was the candidate
    set, not the objective -- and the six cardinals are read off a rest
    frame that has a roll, which is how a wrist rotation that moved no
    anatomy re-elected Little from Z to X.

    Same axes, same signs, same 45-degree probe -- when it runs at all.

    AN EXPLICIT `hinge_override` OUTRANKS BOTH, and nothing else does.
    `docs/r14/ZYVRAX-AXIS-OBJECTIVE.md` pre-registered a prediction
    about a hinge that is neither declared nor searchable -- the
    pinch-optimal axis is 33.734 degrees off the declared one and is
    not one of the six local cardinals -- and there was no way to point
    the driver at it, which made the prediction unfalsifiable. The
    override is that way, and it is deliberately awkward: keyword-only,
    a self-identifying record built by `factory.motion.hingeoverride`,
    carrying its own provenance, refused if it does not name this exact
    side and digit. A hinge nobody measured must never be able to
    become the default; see that module's header.
    """
    if hinge_override is not None:
        # AN EXPLICIT AXIS, AND ONLY WHEN ONE WAS PASSED. Keyword-only
        # and defaulted to None, so no existing caller can reach this
        # and no future one can reach it by position. `accept` refuses
        # any record that does not identify itself as an override for
        # THIS side and THIS digit, so an ordinary measured bend handed
        # to this parameter raises rather than being driven as though
        # the contract had declared it.
        #
        # The contract is NOT consulted below this line. That is the
        # point: the run is answering "what would this hinge do", and
        # falling back to the declaration would answer a different
        # question under the same field name.
        return hingeoverride.accept(hinge_override, side, digit)

    declared = _declared_bend(anatomy, armature, side, digit,
                              "opposition_axis")
    if declared is None:
        declared = _declared_bend(anatomy, armature, side, digit,
                                  "curl_axis")
    if declared is not None:
        return declared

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
        index = "XYZ".index(axis)
        for sign in (1.0, -1.0):
            euler = [0.0, 0.0, 0.0]
            euler[index] = math.radians(45.0) * sign
            proximal.rotation_euler = euler
            distance = separation()
            proximal.rotation_euler = (0.0, 0.0, 0.0)
            if best is None or distance < best[0]:
                best = (distance, axis, sign)
    proximal.rotation_mode = original
    bpy.context.view_layer.update()
    return {"axis": best[1], "sign": best[2],
            "objective": "toward " + target_bone,
            "curled_separation_mm": round(best[0] * 1000.0, 3)}


def is_opposable(anatomy, digit) -> bool:
    """Whether the contract declares this digit opposable."""
    try:
        spec = anatomy.contract.digit_spec(digit)
    except Exception:                                      # noqa: BLE001
        return False
    return bool(spec.get("opposable")) and spec.get("opposable") is not False


def _drive(bone, bend, degrees):                   # pragma: no cover
    """Turn one bone `degrees` about the hinge `bend` names.

    A bend carrying `axis_local` names a FREE direction in this bone's
    own rest frame, and it is driven as an axis-angle quaternion. That
    is the whole point of the reconciliation: one Euler component can
    only express six directions and the declared hinge is never one of
    them.

    The sign is ALREADY IN THE VECTOR (`digit_axis._oriented_toward`
    orients it so a positive rotation closes), so `bend["sign"]` is not
    applied here. Applying it as well would negate the hinge on exactly
    the digits whose nearest cardinal happens to be negative.

    Without `axis_local` this is the original Euler path, unchanged, so
    a rig whose contract declares no axis behaves exactly as before.
    """
    local = (bend.get("axis_local") or {}).get(bone.name)
    if local is None:
        index = "XYZ".index(bend["axis"])
        bone.rotation_mode = "XYZ"
        euler = [0.0, 0.0, 0.0]
        euler[index] = math.radians(degrees) * bend["sign"]
        bone.rotation_euler = euler
        return
    bone.rotation_mode = "QUATERNION"
    bone.rotation_quaternion = Quaternion(Vector(local),
                                          math.radians(degrees))


def _pose_digit(anatomy, armature, side, digit, grade, bend):
    """Curl one digit to `grade` of full, about the DECLARED axis where
    the contract declares one and the measured axis where it does not."""
    if not bend or is_unmeasured(bend):
        return
    for joint in anatomy.joints(digit):
        bone = armature.pose.bones.get(
            anatomy.bone(side, digit, joint))
        if bone is None:
            continue
        _drive(bone, bend, full_curl_deg(bend, joint, grade))


def _fingertip(anatomy, armature, side, digit):
    joints = anatomy.joints(digit)
    bone = armature.pose.bones.get(
        anatomy.bone(side, digit, joints[-1]))
    if bone is None:
        return None
    return [round(v, 6) for v in (armature.matrix_world @ bone.tail)]


def digit_of_vertex(anatomy, groups, weights):
    """Which digit owns a vertex, or None for the palm.

    PALM VERTICES CARRY NO LABEL. A vertex dominated by the bone the
    contract names as the palm belongs to no digit, so it cannot raise
    a cross-digit false positive -- which is what q10 established and
    what makes the cross-digit measurement usable at all.
    """
    if not weights:
        return None
    best_name, best_weight = max(weights.items(), key=lambda kv: kv[1])
    for side in anatomy.sides:
        palm = (anatomy.contract.data["hands"].get("palm_bone")
                or "{side}Hand").format(side=side)
        if best_name == palm:
            return None
        for digit in anatomy.digits_on(side):
            for joint in anatomy.joints(digit):
                if best_name == anatomy.bone(side, digit, joint):
                    return (side, digit)
    return None


def cross_digit_weight(anatomy, owner, weights) -> float:
    """The largest weight this vertex carries from ANOTHER digit."""
    if owner is None:
        return 0.0
    side, digit = owner
    worst = 0.0
    for name, weight in (weights or {}).items():
        if weight < WEIGHT_FLOOR:
            continue
        found = None
        for other_side in anatomy.sides:
            for other in anatomy.digits_on(other_side):
                for joint in anatomy.joints(other):
                    if name == anatomy.bone(other_side, other, joint):
                        found = (other_side, other)
        if found and found != owner and found[0] == side:
            worst = max(worst, float(weight))
    return worst


def cross_hand_weight(anatomy, owner, weights) -> float:
    """A weight from the OTHER hand entirely.

    Rarer than cross-digit weighting and far more visible: it moves
    one hand when the wearer moves the other.
    """
    if owner is None:
        return 0.0
    side, _ = owner
    worst = 0.0
    for name, weight in (weights or {}).items():
        if weight < WEIGHT_FLOOR:
            continue
        for other_side in anatomy.sides:
            if other_side == side:
                continue
            for other in anatomy.digits_on(other_side):
                for joint in anatomy.joints(other):
                    if name == anatomy.bone(other_side, other, joint):
                        worst = max(worst, float(weight))
    return worst


def sample(anatomy, armature, side, digit, grade, leg,
           mesh_facts=None):
    """One graded sample. `mesh_facts` is whatever the deformation
    pass measured for this pose; absent keys stay absent so the gate
    that reads them reports UNMEASURED rather than passing on a
    default."""
    row = {"pose": "hand.curl_graded", "side": side, "digit": digit,
           "grade": float(grade), "leg": leg,
           "fingertip": _fingertip(anatomy, armature, side, digit),
           # THE PALM, so a fingertip has a datum. A world position on
           # its own is not comparable between a master and a
           # derivative in any way a tolerance can score; the distance
           # from the palm that drives it is.
           "palm": _palm(anatomy, armature, side)}
    row.update(mesh_facts or {})
    return row


def _palm(anatomy, armature, side):
    name = (anatomy.contract.data["hands"].get("palm_bone")
            or "{side}Hand").format(side=side)
    bone = armature.pose.bones.get(name)
    if bone is None:
        return None
    return [round(v, 6) for v in (armature.matrix_world @ bone.head)]


def run(avatar_id, out_dir, generation=None, armature_name=None,
        repo_root=None, measure=None):
    """The graded curl for every declared digit, out and back.

    `measure` is a callable taking (side, digit, grade, leg) and
    returning the mesh measurements for that pose. It is injected so
    the deformation pass can be swapped or omitted, and so this
    harness stays testable without a mesh.
    """
    anatomy = motion_common.Anatomy.load(avatar_id, repo_root)
    armature = _find_armature(armature_name)
    before = {bone.name: bone.matrix_basis.copy()
              for bone in armature.pose.bones}

    samples = []
    bends = {}
    try:
        for step in sweep_mod.graded_plan(anatomy.digits,
                                          anatomy.sides):
            side, digit = step["side"], step["digit"]
            if digit not in anatomy.digits_on(side):
                # A digit the contract declares on one side only. Not
                # a fault: `Spur` exists on the right hand of the
                # three-digit archetype and nowhere else.
                continue
            _clear(armature)
            if (side, digit) not in bends:
                bends[(side, digit)] = measure_bend(
                    anatomy, armature, side, digit)
                _clear(armature)
            if is_unmeasured(bends[(side, digit)]):
                # THE DRIVER REFUSED TO ELECT A FLEXION: no sample, so the
                # digit stays in `declared_digits_not_measured` and its
                # reason is in `curl_driver.unmeasured`. Never posed on a
                # weaker axis.
                continue
            _pose_digit(anatomy, armature, side, digit, step["grade"],
                        bends[(side, digit)])
            bpy.context.view_layer.update()
            mesh_facts = (measure(side, digit, step["grade"],
                                  step["leg"])
                          if measure else None)
            samples.append(sample(anatomy, armature, side, digit,
                                  step["grade"], step["leg"],
                                  mesh_facts))
    finally:
        for bone in armature.pose.bones:
            bone.matrix_basis = before[bone.name]
        bpy.context.view_layer.update()

    facts = sweep_mod.analyse_hand_sweep(samples, anatomy.digits)
    facts["curl_driver"] = driver_summary(bends, "hand.curl_graded")
    report = motion_common.sweep_report(
        "hand.curl_graded", samples, facts,
        measured_by="blender_scripts/authoring/motion/hand_sweep.py",
        generation=generation, section="hands")
    motion_common.write_report(
        Path(out_dir) / "hand_curl_graded.json", report)
    return {"report": report, "facts": {"hands": facts}}


def run_gestures(avatar_id, out_dir, generation=None,
                 armature_name=None, repo_root=None, measure=None):
    """VRChat's eight gestures, driven and measured.

    WHY THE GESTURES ARE A SEPARATE SWEEP FROM THE GRADED CURL. The
    curl moves ONE digit at a time, which is what isolates a
    cross-digit defect to the digit that caused it. A gesture closes
    several at once, which is the only way to see what happens BETWEEN
    two closed digits -- the sliver in a fist crotch is not visible in
    any pose where one finger moves alone.

    WHICH DIGITS EACH GESTURE CLOSES COMES FROM `factory.motion.sweep`
    BY POSITION, not by name. A hand whose digits are not called
    Thumb/Index/Middle/Little still gets a fist.
    """
    anatomy = motion_common.Anatomy.load(avatar_id, repo_root)
    armature = _find_armature(armature_name)
    before = {bone.name: bone.matrix_basis.copy()
              for bone in armature.pose.bones}

    samples = []
    bends = {}
    try:
        for step in sweep_mod.gesture_plan(anatomy.digits,
                                           anatomy.sides):
            side, gesture = step["side"], step["gesture"]
            closed = [digit for digit in step["closed"]
                      if digit in anatomy.digits_on(side)]
            _clear(armature)
            for digit in closed:
                if (side, digit) not in bends:
                    bends[(side, digit)] = measure_bend(
                        anatomy, armature, side, digit)
                    _clear(armature)
            if any(is_unmeasured(bends.get((side, digit)))
                   for digit in closed):
                # A FIST MISSING A FINGER IS A DIFFERENT POSE. Skip the
                # gesture whole rather than measure a lesser one under
                # its name; the reasons are in `curl_driver.unmeasured`.
                continue
            for digit in closed:
                _pose_digit(anatomy, armature, side, digit, 1.0,
                            bends[(side, digit)])
            bpy.context.view_layer.update()
            mesh_facts = measure(side, gesture, closed) if measure \
                else None
            row = {"pose": "hand.gestures", "side": side,
                   "gesture": gesture, "closed": closed,
                   "extended": step["extended"],
                   # The digit key is what `analyse_hand_sweep`
                   # reports as measured. A gesture closes several, so
                   # the row names the one whose fingertip is
                   # recorded, and `closed` carries the rest.
                   "digit": closed[0] if closed else None,
                   # Every digit this gesture drove, not just the one
                   # whose fingertip the row records.
                   "digits": list(closed),
                   "fingertip": _fingertip(anatomy, armature, side,
                                           closed[0]) if closed
                   else None,
                   "palm": _palm(anatomy, armature, side)}
            row.update(mesh_facts or {})
            samples.append(row)
    finally:
        for bone in armature.pose.bones:
            bone.matrix_basis = before[bone.name]
        bpy.context.view_layer.update()

    facts = sweep_mod.analyse_hand_sweep(samples, anatomy.digits)
    facts["curl_driver"] = driver_summary(bends, "hand.gestures")
    report = motion_common.sweep_report(
        "hand.gestures", samples, facts,
        measured_by="blender_scripts/authoring/motion/hand_sweep.py",
        generation=generation, section="hands")
    motion_common.write_report(
        Path(out_dir) / "hand_gestures.json", report)
    return {"report": report, "facts": {"hands": facts}}




def _pose_digit_table(anatomy, armature, side, digit, table, bend):
    """Curl one digit to the ABSOLUTE angles a probe table names.

    `_pose_digit` above scales `FULL_CURL` by a grade, which is what a
    graded curl and a gesture want. An opposition probe is not a
    fraction of a fist -- `pinchboards.PROBE_CURL_TABLES` names the
    degrees per joint directly, and those are the numbers the boards
    were rendered at. Reading them rather than re-deriving them is
    what makes this sweep a measurement OF THE POSE THAT WAS SEEN.
    """
    if not bend or is_unmeasured(bend):
        return
    # The table is ABSOLUTE and is posed as named under every driver: the
    # opposition probes are capability probes, not platform gestures, and
    # `pinchboards` pins their numbers. `native_flexion` changes the hinge a
    # finger turns about (a free per-bone axis, via `bend["axis_local"]`),
    # never these degrees.
    for joint in anatomy.joints(digit):
        bone = armature.pose.bones.get(
            anatomy.bone(side, digit, joint))
        if bone is None:
            continue
        _drive(bone, bend, float(table.get(joint, DEFAULT_CURL)))


def _tip_world(armature, bone_name):
    bone = armature.pose.bones.get(bone_name)
    if bone is None:
        return None
    return armature.matrix_world @ bone.tail


def _tip_bone(anatomy, side, digit):
    joints = anatomy.joints(digit)
    return anatomy.bone(side, digit, joints[-1])


#: Probes that close the WHOLE hand. `pinchboards.PROBE_VOCABULARY`
#: names "Index, Middle, Little" for these because it was written for a
#: four-digit hand; on a hand that declares a Ring finger that list left
#: Ring standing open in a power grip and `declared_digits_not_measured`
#: reporting it. The vocabulary is left alone (the boards render from it)
#: and the sweep closes every declared non-thumb finger instead.
WHOLE_HAND_PROBES = ("grip", "object_hold")


def closed_digits(probe, spec, fingers):
    """Which fingers a probe closes on THIS hand.

    A four-digit hand gets exactly the set the vocabulary names; a hand
    with a Ring finger also closes Ring in the whole-hand probes. The
    pinch still closes only what the vocabulary names (Index).
    """
    if probe in WHOLE_HAND_PROBES:
        return list(fingers)
    named = [d for d in spec["closed_fingers"] if d in fingers]
    return named or list(fingers[:1])


def run_opposition(avatar_id, out_dir, generation=None,
                   armature_name=None, repo_root=None, measure=None,
                   probes=pinchboards.OPPOSITION_PROBES):
    """The pinch, the grip and the object hold -- MEASURED.

    WHY THIS SWEEP HAD TO EXIST. `contracts/motion/
    vrchat-humanoid-paw-4.json` required `hand.curl_graded` and
    `hand.gestures` and nothing else about the hand, so the one pose
    where the promoted build's defect is plainly visible -- the pinch
    -- was RENDERED to `pinch_boards/` and never measured. Twenty-seven
    PNGs of a hand folding through itself, beside a certificate that
    said every gate passed. A picture is not evidence if nothing reads
    it.

    THE POSES COME FROM `factory.motion.pinchboards`, which is the
    board renderer's own vocabulary, so the numbers this sweep
    produces describe the poses those boards show and not a second
    approximation of them. A gesture-curl stand-in would be a fist
    approximation, which is what `pinchboards` says in its header
    about `posed_boards` and is exactly the mistake that leaves a
    theta change invisible.

    WHAT IS DELIBERATELY NOT PRODUCED HERE. The contract's
    `object_hold` criterion reads `thumb_side_of_held_axis` and
    `finger_side_of_held_axis`. There is no held object in this scene
    and no axis anybody has defined for one, so those facts stay
    ABSENT and the probe reports UNMEASURED. Inventing an axis to
    produce a signed number would be inventing the evidence.
    """
    anatomy = motion_common.Anatomy.load(avatar_id, repo_root)
    armature = _find_armature(armature_name)
    before = {bone.name: bone.matrix_basis.copy()
              for bone in armature.pose.bones}

    samples = []
    all_bends = {}
    try:
        for side in anatomy.sides:
            digits = anatomy.digits_on(side)
            opposed = [d for d in digits if is_opposable(anatomy, d)]
            thumb = opposed[0] if opposed else None
            fingers = [d for d in digits if d != thumb]
            if thumb is None or not fingers:
                # A NON-OPPOSABLE ARCHETYPE HAS NO OPPOSITION PROBE,
                # and that is not a fault. The paw contract argues
                # `thumb_opposition` NOT_APPLICABLE at length for
                # exactly this reason; driving a pinch on a hand whose
                # digits lie parallel would measure a pose nobody
                # claims it can strike.
                continue

            # AN OPPOSABLE DIGIT IS DRIVEN TOWARD WHAT IT OPPOSES.
            # Scored against the palm -- correct for a finger -- the
            # thumb's winning axis folds it backward, away from every
            # finger, and a correctable hand read as 72mm broken.
            bends = {}
            for digit in fingers:
                _clear(armature)
                bends[digit] = measure_bend(anatomy, armature, side,
                                            digit)
            _clear(armature)
            if is_opposable(anatomy, thumb):
                bends[thumb] = measure_bend_toward(
                    anatomy, armature, side, thumb,
                    _tip_bone(anatomy, side, fingers[0]))
                if bends[thumb]:
                    bends[thumb].setdefault(
                        "election", "opposition: declared axis or "
                        "measure_bend_toward (not a finger flexion)")
            else:
                bends[thumb] = measure_bend(anatomy, armature, side,
                                            thumb)
            _clear(armature)
            for digit, bend in bends.items():
                all_bends[(side, digit)] = bend
            if any(is_unmeasured(bends[d]) for d in fingers):
                # The finger driver refused a flexion for this hand: no
                # opposition probe is posed on it (reasons recorded in
                # `curl_driver.unmeasured`).
                continue

            for probe in probes:
                spec = pinchboards.resolve_probe(probe)
                closed = closed_digits(probe, spec, fingers)
                _clear(armature)
                _pose_digit_table(anatomy, armature, side, thumb,
                                  spec["curl"]["thumb"], bends[thumb])
                for digit in closed:
                    _pose_digit_table(anatomy, armature, side, digit,
                                      spec["curl"]["finger"],
                                      bends[digit])
                bpy.context.view_layer.update()

                thumb_tip = _tip_world(armature,
                                       _tip_bone(anatomy, side, thumb))
                gaps = {}
                for digit in closed:
                    tip = _tip_world(armature,
                                     _tip_bone(anatomy, side, digit))
                    if thumb_tip is not None and tip is not None:
                        gaps[digit] = round(
                            (thumb_tip - tip).length * 1000.0, 4)

                row = {"pose": SWEEP_OPPOSITION, "side": side,
                       "probe": probe, "gesture": probe,
                       "digit": thumb, "digits": [thumb] + closed,
                       "closed": closed,
                       "thumb_to_finger_gap_mm": gaps,
                       "fingertip": _fingertip(anatomy, armature,
                                               side, thumb),
                       "palm": _palm(anatomy, armature, side)}
                # THE TWO FACTS THE CONTRACT NAMES, and only where the
                # probe is the one that defines them. A grip aperture
                # taken from the pinch pose would be a different
                # measurement wearing the same name.
                if probe == "pinch" and gaps:
                    row["thumb_pinch_gap_mm"] = gaps.get(
                        closed[0], min(gaps.values()))
                if probe == "grip" and gaps:
                    row["grip_aperture_mm"] = min(gaps.values())
                row.update(measure(side, probe, closed) if measure
                           else {})
                samples.append(row)
    finally:
        for bone in armature.pose.bones:
            bone.matrix_basis = before[bone.name]
        bpy.context.view_layer.update()

    facts = sweep_mod.analyse_hand_sweep(samples, anatomy.digits)
    facts["curl_driver"] = driver_summary(all_bends, SWEEP_OPPOSITION)
    # THE REST-POSE OPPOSITION FACT THE GATE READS. `thumb_opposition`
    # reads `hands.thumb_opposition_deg` (factory.motion.hand O1: the
    # thumb metacarpal's angle out of the finger plane), and until now
    # no sweep produced it -- it lived in the lb_correct writers and
    # the pinch probe, so a hand-4/hand-5 certificate reported it
    # UNMEASURED forever. Measured here on the REST bones of every
    # side that declares an opposable digit, worst side kept, each
    # side's reading recorded beside it.
    facts.update(_rest_opposition_facts(anatomy, armature))
    report = motion_common.sweep_report(
        SWEEP_OPPOSITION, samples, facts,
        measured_by="blender_scripts/authoring/motion/hand_sweep.py",
        generation=generation, section="hands")
    motion_common.write_report(
        Path(out_dir) / "hand_opposition.json", report)
    return {"report": report, "facts": {"hands": facts}}


def _rest_opposition_facts(anatomy, armature) -> dict:
    """factory.motion.hand.measure_opposition on each side's rest bones.

    The bone records are shaped as `lb_correct.c15_hand_opposition.
    extract_side_bones` shapes them (head, tail, unit direction, the
    bone's local X as `bend_axis`), un-prefixed by side. A side whose
    thumb is not declared opposable, or whose bones the measurement
    needs are missing, contributes nothing and is named.
    """
    from factory.motion import hand as hand_mod

    per_side, skipped = {}, {}
    for side in anatomy.sides:
        opposed = [d for d in anatomy.digits_on(side)
                   if is_opposable(anatomy, d)]
        if not opposed:
            skipped[side] = "no opposable digit declared"
            continue
        records = {}
        for bone in armature.data.bones:
            if not bone.name.startswith(side):
                continue
            key = bone.name[len(side):]
            head, tail = bone.head_local, bone.tail_local
            direction = tail - head
            length = direction.length
            records[key] = {
                "head": [float(v) for v in head],
                "tail": [float(v) for v in tail],
                "direction": ([float(v / length) for v in direction]
                              if length > 0 else [0.0, 0.0, 0.0]),
                "bend_axis": [float(v) for v in bone.x_axis],
            }
        try:
            per_side[side] = hand_mod.measure_opposition(records)
        except hand_mod.HandContractError as exc:
            skipped[side] = str(exc)
    out = {"thumb_opposition_per_side": per_side,
           "thumb_opposition_not_measured": skipped}
    if per_side:
        worst = min(per_side.values(), key=lambda r: r["thumb_opposition_deg"])
        out["thumb_opposition_deg"] = worst["thumb_opposition_deg"]
        out["thumb_opposition_signed_deg"] = worst["thumb_opposition_signed_deg"]
        out["thumb_base_proximal_fraction"] = worst["thumb_base_proximal_fraction"]
    return out

def _find_armature(name=None):
    if name:
        found = bpy.data.objects.get(name)
        if found is None:
            raise SystemExit(f"REFUSED: no armature named {name!r}")
        return found
    armatures = [obj for obj in bpy.data.objects
                 if obj.type == "ARMATURE"]
    if len(armatures) != 1:
        raise SystemExit(
            f"REFUSED: {len(armatures)} armatures in this scene; name "
            f"the one to sweep with --armature")
    return armatures[0]


def main(argv=None):                              # pragma: no cover
    argv = argv if argv is not None else (
        sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    parser = argparse.ArgumentParser(prog="hand_sweep")
    parser.add_argument("--avatar", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--generation")
    parser.add_argument("--armature")
    args = parser.parse_args(argv)
    run(args.avatar, args.out, args.generation, args.armature)


if __name__ == "__main__":                        # pragma: no cover
    main()
