"""Synthetic arms with KNOWN angles, as `af-unity-pose-transforms/1` dumps.

Shared by tests/unit/motion/test_achieved_angles.py and the C# harness
tests/csharp/twist_helpers (which compiles MotionProbe.cs's achieved-angles
region verbatim and checks it against factory.motion.achieved on these).

Unity world, LEFT-handed: +x is the avatar's right, +y up, +z forward. The
Right arm hangs at x = +0.2 with the palm forward and the thumb lateral (+x);
the bind elbow is bent 5 degrees toward the front, so it has a hinge. Local
rotations are composed forward-kinematically:

    parent   = P
    upper    = P * Qu            head at the shoulder
    lower    = upper * Qbind * Ql    head at upper + upper * (0, -0.30, 0)
    hand     = lower * Qh        head at lower + lower * (0, -0.25, 0)
    digits   = hand heads + hand * offsets

A pose names Qu (roll about its own axis), elbow flexion (about the bind
hinge, -x), forearm pronation (about the forearm's own axis), and wrist
flex/deviation; the Left arm is the exact mirror (x -> -x; quaternion
(x, y, z, w) -> (x, -y, -z, w)), so every anatomical angle must read the
same on both sides.
"""
from __future__ import annotations

import math

BIND_BEND_DEG = 5.0
SHOULDER = (0.2, 1.4, 0.0)
UPPER = (0.0, -0.30, 0.0)
FORE = (0.0, -0.25, 0.0)
DIGITS = {"IndexProximal": (0.02, -0.08, 0.0), "MiddleProximal": (0.0, -0.085, 0.0),
          "RingProximal": (-0.012, -0.08, 0.0), "LittleProximal": (-0.022, -0.075, 0.0)}
DOWN = (0.0, -1.0, 0.0)


def aa(deg, axis):
    n = math.sqrt(sum(a * a for a in axis))
    h = math.radians(deg) / 2.0
    s = math.sin(h) / n
    return (axis[0] * s, axis[1] * s, axis[2] * s, math.cos(h))


def mul(a, b):
    return (a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
            a[3] * b[1] + a[1] * b[3] + a[2] * b[0] - a[0] * b[2],
            a[3] * b[2] + a[2] * b[3] + a[0] * b[1] - a[1] * b[0],
            a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2])


def rot(q, v):
    x, y, z, w = q
    tx, ty, tz = 2 * (y * v[2] - z * v[1]), 2 * (z * v[0] - x * v[2]), 2 * (x * v[1] - y * v[0])
    return (v[0] + w * tx + (y * tz - z * ty), v[1] + w * ty + (z * tx - x * tz),
            v[2] + w * tz + (x * ty - y * tx))


def add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


I = (0.0, 0.0, 0.0, 1.0)


def right_arm(elbow=0.0, pronate=0.0, upper_roll=0.0, wrist_flex=0.0, wrist_dev=0.0,
              parent=I, lower_twist=0.0, bend_plane_deg=0.0):
    """{bone: (pos, quat)} for the Right arm. `elbow` flexes past the bind's
    5 degrees toward the front (negative bends back), `pronate` twists the
    HAND about the forearm axis, `upper_roll` rolls the upper arm internally.
    `bend_plane_deg` (default 0 = the bind hinge, output unchanged) turns the
    axis the `elbow` flexion is applied about by that much around the upper
    arm: an OFF-AXIS bend (tests/unit/motion/test_achieved_definitions.py)."""
    # right arm: pronation and internal rotation are +twist about the distal
    # axis (0,-1,0) in left-handed Unity; flexion is about -x (toward +z)
    qu = mul(parent, aa(upper_roll, DOWN))
    if bend_plane_deg:
        axis = rot(aa(bend_plane_deg, DOWN), (-1.0, 0.0, 0.0))
        ql = mul(mul(qu, mul(aa(elbow, axis), aa(BIND_BEND_DEG, (-1.0, 0.0, 0.0)))), aa(lower_twist, DOWN))
    else:
        ql = mul(mul(qu, aa(BIND_BEND_DEG + elbow, (-1.0, 0.0, 0.0))), aa(lower_twist, DOWN))
    qh = mul(ql, mul(aa(pronate, DOWN), mul(aa(wrist_flex, (-1.0, 0.0, 0.0)),
                                            aa(wrist_dev, (0.0, 0.0, 1.0)))))
    pu = SHOULDER
    pl = add(pu, rot(qu, UPPER))
    ph = add(pl, rot(ql, FORE))
    out = {"Shoulder": (SHOULDER, parent), "UpperArm": (pu, qu), "LowerArm": (pl, ql), "Hand": (ph, qh)}
    for name, off in DIGITS.items():
        out[name] = (add(ph, rot(qh, off)), qh)
    return out


def mirror(bones):
    return {k: ((-p[0], p[1], p[2]), (q[0], -q[1], -q[2], q[3])) for k, (p, q) in bones.items()}


BONE_ORDER = ("Shoulder", "UpperArm", "LowerArm", "Hand", "IndexProximal", "MiddleProximal",
              "RingProximal", "LittleProximal")


def dump(poses, *, drop=()):
    """A pose-transforms dump: `poses` is [(source, sweep, right_arm kwargs)],
    the first of which should be ("rest", None, {}). Both sides, mirrored.
    `drop` removes bone names (e.g. a missing digit)."""
    names = [side + b for side in ("Left", "Right") for b in BONE_ORDER if side + b not in drop]
    bones = [{"name": n} for n in names]
    # paths: Armature/Hips/Chest/Shoulder/UpperArm/LowerArm/Hand/<digit>
    for b in bones:
        n = b["name"]
        side = "Left" if n.startswith("Left") else "Right"
        chain = ["Armature", "Hips", "Chest", side + "Shoulder"]
        tail = n[len(side):]
        if tail != "Shoulder":
            chain.append(side + "UpperArm")
            if tail not in ("UpperArm",):
                chain.append(side + "LowerArm")
                if tail not in ("LowerArm",):
                    chain.append(side + "Hand")
                    if tail != "Hand":
                        chain.append(n)
        b["path"] = "/".join(chain)
    rows = []
    for source, sweep, kw in poses:
        r = right_arm(**kw)
        both = {"Right": r, "Left": mirror(r)}
        T = []
        for n in names:
            side = "Left" if n.startswith("Left") else "Right"
            p, q = both[side][n[len(side):]]
            T.append([round(v, 9) for v in (*p, *q)])
        row = {"source": source, "transforms": T}
        if sweep is not None:
            row["sweep"] = sweep
        rows.append(row)
    return {"schema": "af-unity-pose-transforms/1", "probe_version": "synthetic",
            "bones": bones, "poses": rows}
