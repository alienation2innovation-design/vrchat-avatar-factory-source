"""The bone table, and the rules that keep it symmetric.

Names are Unity Mecanim's, spelled exactly, because a humanoid avatar is
mapped by name and a rig that needs hand-remapping in Unity is a rig
that will be remapped wrong once.

SYMMETRY IS CONSTRUCTED, NOT HOPED FOR. Every paired joint is the mean
of the left measurement and the mirrored right one, and the right side
is then the exact mirror of the left. The retopology's own left/right
asymmetry is a remesh artefact of 0.67 mm median, and a skeleton that
inherits it produces animation that reads as a limp.
"""
from __future__ import annotations

import numpy as np

#: Fingers, in Unity's slot order. Ring is deliberately absent -- this
#: character has three non-thumb digits and Gary has accepted that as
#: character-faithful.
FINGER_SLOTS = ("Thumb", "Index", "Middle", "Little")
FINGER_SEGMENTS = ("Proximal", "Intermediate", "Distal")
#: Proportions of a digit's length given to each segment.
FINGER_SPLIT = (0.42, 0.33, 0.25)

#: Joints that exist as a left/right pair and must be symmetrised.
PAIRED = (
    "Shoulder", "UpperArm", "LowerArm", "Hand",
    "UpperLeg", "LowerLeg", "Foot", "Toes", "ToeTip",
    "Ear1", "Ear2", "Ear3",
)


def mirror(point):
    out = np.array(point, dtype=np.float64).copy()
    out[0] = -out[0]
    return out


def symmetrise(joints):
    """Average each pair with its mirror; centre the midline bones."""
    out = {}
    report = {}
    for name, value in joints.items():
        if value is None:
            continue
        out[name] = np.array(value, dtype=np.float64)

    for suffix in PAIRED:
        left, right = f"Left{suffix}", f"Right{suffix}"
        if left in out and right in out:
            before = float(np.linalg.norm(out[left] - mirror(out[right])))
            mean = (out[left] + mirror(out[right])) / 2.0
            out[left] = mean
            out[right] = mirror(mean)
            report[suffix] = {"asymmetry_before_mm": round(before * 1000, 3),
                              "asymmetry_after_mm": 0.0}

    for name in ("Hips", "Spine", "Chest", "UpperChest", "Neck", "Head",
                 "HeadTop", "Jaw", "JawTip"):
        if name in out:
            report.setdefault("midline", {})[name] = round(
                float(out[name][0]) * 1000, 3)
            out[name][0] = 0.0
    return out, report


def eye_pair(joints):
    """Eyes symmetrised about x = 0, keeping their measured depth."""
    left = joints.get("LeftEye")
    right = joints.get("RightEye")
    if left is None or right is None:
        return joints, {}
    mean = (np.array(left) + mirror(right)) / 2.0
    before = float(np.linalg.norm(np.array(left) - mirror(right)))
    joints = dict(joints)
    joints["LeftEye"] = mean
    joints["RightEye"] = mirror(mean)
    return joints, {"asymmetry_before_mm": round(before * 1000, 3)}


def chain(joints, names):
    """Consecutive joints into (head, tail) pairs, skipping gaps."""
    points = [joints.get(n) for n in names]
    bones = []
    for index in range(len(points) - 1):
        head, tail = points[index], points[index + 1]
        if head is None or tail is None:
            continue
        bones.append((names[index], np.array(head), np.array(tail)))
    return bones


def finger_bones(side, digits):
    """Three Unity-named bones per digit, split along its own length."""
    bones = []
    for digit in digits:
        slot = digit["slot"]
        base = np.array(digit["base"], dtype=np.float64)
        direction = np.array(digit["direction"], dtype=np.float64)
        # g0 writes millimetres for readability; accept either.
        length = float(digit["length_m"]) if "length_m" in digit \
            else float(digit["length_mm"]) / 1000.0
        cursor = base
        travelled = 0.0
        for index, segment in enumerate(FINGER_SEGMENTS):
            span = length * FINGER_SPLIT[index]
            tip = base + direction * (travelled + span)
            bones.append((f"{side}{slot}{segment}", cursor.copy(),
                          tip.copy()))
            cursor = tip
            travelled += span
    return bones


def roll_reference(head, tail):
    """A stable up-reference for a bone's roll.

    Bones aligned with the reference would have an undefined roll, so
    near-vertical bones take world -Y and everything else takes world
    +Z. Applied identically on both sides and then negated for the
    mirror, which is what keeps left and right animating the same way.
    """
    direction = np.array(tail) - np.array(head)
    norm = np.linalg.norm(direction)
    if norm < 1e-9:
        return np.array([0.0, -1.0, 0.0])
    direction = direction / norm
    if abs(float(direction[2])) > 0.85:
        return np.array([0.0, -1.0, 0.0])
    return np.array([0.0, 0.0, 1.0])
