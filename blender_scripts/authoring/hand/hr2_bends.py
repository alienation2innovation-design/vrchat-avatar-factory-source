"""The ANATOMICAL finger curl driver (needs Blender).

`hand_sweep.measure_bend` elects the cardinal local axis that brings the
fingertip closest to the palm bone's HEAD (the wrist). For a finger that
sits off the wrist's centre line, a SIDEWAYS motion toward that centre line
also shortens the distance, and it wins: on arm-v4 (28fc7569) Index and
Little are elected on local Z, 74-85 degrees away from the flexion hinge,
and curl sideways (lateral fraction 0.83/0.79) while Middle and Ring, elected
on X (6-15 degrees off the hinge), curl into the palm.

This module elects by the question a finger curl is actually about: which
cardinal local axis and sign moves the fingertip furthest along the PALM
NORMAL (into the palm). Same Euler drive as `hand_sweep._drive`, so every
pose function downstream is unchanged; only the (axis, sign) differs.
"""
from __future__ import annotations

import math

import bpy
import numpy as np

from blender_scripts.authoring.hand.hr_thumb_probe import records
from blender_scripts.authoring.motion import hand_sweep as hs
from factory.motion import hand as hand_mod


def palm_normal_world(armature, side):
    fr = hand_mod.palm_frame(records(armature, side))
    n = np.array(armature.matrix_world.to_3x3()) @ np.array(fr["N"], float)
    return n / np.linalg.norm(n)


def anatomical_bend(anatomy, armature, side, digit):
    """{'axis','sign'} for `digit`: the cardinal local axis (and sign) whose
    45 degree turn of the proximal bone moves the fingertip furthest INTO
    the palm (along the palm normal), lateral motion ignored."""
    joints = anatomy.joints(digit)
    proximal = armature.pose.bones.get(anatomy.bone(side, digit, joints[0]))
    tip_name = anatomy.bone(side, digit, joints[-1])
    N = palm_normal_world(armature, side)
    hs._clear(armature)
    bpy.context.view_layer.update()
    rest = np.array(hs._tip_world(armature, tip_name))
    best = None
    for axis in "XYZ":
        for sign in (1.0, -1.0):
            euler = [0.0, 0.0, 0.0]
            euler["XYZ".index(axis)] = math.radians(45.0) * sign
            proximal.rotation_mode = "XYZ"
            proximal.rotation_euler = euler
            bpy.context.view_layer.update()
            into = float((np.array(hs._tip_world(armature, tip_name)) - rest)
                         @ N)
            proximal.rotation_euler = (0.0, 0.0, 0.0)
            if best is None or into > best[0]:
                best = (into, axis, sign)
    hs._clear(armature)
    bpy.context.view_layer.update()
    return {"axis": best[1], "sign": best[2],
            "objective": "tip displacement along the palm normal",
            "into_palm_45deg_mm": round(best[0] * 1000.0, 2)}
