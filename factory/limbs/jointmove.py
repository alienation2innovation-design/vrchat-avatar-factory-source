"""Move a joint to where the anatomy says it is, without touching the surface.

THE DEFECT (b328e382, 2026-09-28, `blender_scripts/qa/wrist_pivot_audit.py`).
The replacement hand was placed by sliding it along its own bone axis
(`hand_attach --place station`), so the hand's OWN designed joint -- its
source rig's hand bone, carried through the recorded part->body matrix --
landed at the elected anatomical wrist (within 0.5-0.7 mm). The body's rig
was never moved with it: the hand bone kept its old head 67-69 mm distal,
inside the palm, and the skin weights kept splitting there, so the palm's
proximal third was weighted to the forearm and the hand bent mid-palm.

THE CORRECTION, and why it is the smallest source-aligned one:

  * the bone is TRANSLATED onto the designed joint -- head and tail by the
    same vector, so its orientation (roll included) is unchanged; the
    measured direction difference is 0.0 deg, which is what licenses a
    translation instead of a new frame;
  * only the (proximal, distal) weight PAIR is re-split, per vertex, with
    the pair's own mass preserved and every other group untouched: the hand
    fraction becomes a smoothstep over a band around the new joint;
  * the mesh, its shape keys, UVs and materials do not move. A mesh in its
    rest pose under its own bind matrices is not deformed, so the neutral
    appearance is unchanged by construction -- and the driver PROVES it on
    the evaluated surface rather than asserting it.

Blender-free; the driver is `blender_scripts/authoring/limb/joint_relocate.py`.
"""
from __future__ import annotations

import numpy as np


class JointMoveError(ValueError):
    pass


def smoothstep(x):
    x = np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def distal_fraction(stations, lo: float, hi: float):
    """0 proximal of `lo`, 1 distal of `hi`, smoothstep between."""
    if not hi > lo:
        raise JointMoveError("the band needs hi > lo")
    return smoothstep((np.asarray(stations, dtype=np.float64) - lo) / (hi - lo))


def resplit_pair(w_proximal, w_distal, stations, lo: float, hi: float, *, only=None):
    """New (proximal, distal) weights: the pair's mass per vertex is kept and
    re-divided by `distal_fraction`. Vertices with no pair mass, or outside
    `only` (a boolean mask), are returned unchanged."""
    wp = np.asarray(w_proximal, dtype=np.float64)
    wd = np.asarray(w_distal, dtype=np.float64)
    mass = wp + wd
    f = distal_fraction(stations, lo, hi)
    new_d = mass * f
    new_p = mass - new_d
    keep = mass <= 0.0
    if only is not None:
        keep = keep | ~np.asarray(only, dtype=bool)
    new_p = np.where(keep, wp, new_p)
    new_d = np.where(keep, wd, new_d)
    return new_p, new_d


def translation_onto(head, tail, target_head, *, max_angle_deg: float, target_tail=None):
    """The vector that moves a bone's head onto `target_head` WITHOUT
    rotating it. Refuses when a target tail is given and the two directions
    differ by more than `max_angle_deg` -- a rotated frame is not a
    translation, and pretending it is would quietly re-roll the joint."""
    head = np.asarray(head, dtype=np.float64)
    tail = np.asarray(tail, dtype=np.float64)
    t_head = np.asarray(target_head, dtype=np.float64)
    if target_tail is not None:
        a = (tail - head) / np.linalg.norm(tail - head)
        b = np.asarray(target_tail, dtype=np.float64) - t_head
        b = b / np.linalg.norm(b)
        ang = float(np.degrees(np.arccos(np.clip(a @ b, -1.0, 1.0))))
        if ang > max_angle_deg:
            raise JointMoveError("the target frame is rotated %.3f deg from the bone; a translation "
                                 "would misstate it" % ang)
    return t_head - head


def pivot_problems(rig_joint_mm: float, designed_joint_mm: float, elected_mm: float,
                   weight_split_mm: float | None, *, tolerance_mm: float) -> list:
    """Why a rig's joint is NOT where the part it moves was designed to bend.

    b328e382 (2026-09-28): a hand placed by sliding it along its own bone
    left the rig's hand joint 68.8 / 67.0 mm distal of the hand's designed
    joint, and the skin weights split at the rig joint -- every certified
    gate passed. `tolerance_mm` is the caller's anatomical uncertainty
    (joints.anatomical_uncertainty on the source), never a mesh edge length.
    """
    out = []
    if abs(rig_joint_mm - designed_joint_mm) > tolerance_mm:
        out.append("the rig joint sits %.1f mm from the part's designed joint" % (rig_joint_mm - designed_joint_mm))
    if abs(designed_joint_mm - elected_mm) > tolerance_mm:
        out.append("the part's designed joint sits %.1f mm from the elected anatomical joint"
                   % (designed_joint_mm - elected_mm))
    if weight_split_mm is not None and abs(weight_split_mm - designed_joint_mm) > tolerance_mm:
        out.append("the skin weights split %.1f mm from the designed joint" % (weight_split_mm - designed_joint_mm))
    return out
