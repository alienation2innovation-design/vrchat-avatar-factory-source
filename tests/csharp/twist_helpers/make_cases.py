"""Shared fixtures for the C# achieved-angle port: every case's INPUTS and the
Python module's OUTPUTS (factory.motion.achieved.core), written as text the
harness reads. The C# must reproduce every output within 1e-6 degrees and
every NaN exactly -- the two implementations are one definition.

    python make_cases.py OUT_FILE

Cases: the synthetic arm of tests/unit/motion/achieved_synthetic.py at known
angles (both sides, mirrored), random compound poses, random bind bends,
right-handed data, a straight bind (no hinge), and missing slots.
"""
from __future__ import annotations

import math
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO), str(REPO / "tests" / "unit" / "motion")]

import achieved_synthetic as S  # noqa: E402
from factory.motion import achieved as A  # noqa: E402

KEYS = ("Shoulder",) + A.SLOTS[1:]


def side_arrays(bones):
    pos = [list(bones[k][0]) for k in KEYS]
    rot = [list(bones[k][1]) for k in KEYS]
    return pos, rot


def fmt(v):
    return "NaN" if (isinstance(v, float) and math.isnan(v)) else repr(float(v))


def emit(lines, name, bp, br, np_, nr, side_sign, handed):
    exp = A.core(bp, br, np_, nr, side_sign, handed)
    lines.append("CASE %s %d %d" % (name, side_sign, handed))
    for tag, pos, rot in (("B", bp, br), ("N", np_, nr)):
        for i in range(8):
            p = "- - -" if pos[i] is None else " ".join(fmt(x) for x in pos[i])
            q = "- - - -" if rot[i] is None else " ".join(fmt(x) for x in rot[i])
            lines.append("%s %d %s %s" % (tag, i, p, q))
    lines.append("E " + " ".join(fmt(v) for v in exp))


def main(argv):
    out = Path(argv[0])
    rng = random.Random(20260928)
    lines = ["SLOTS " + " ".join(A.SLOTS), "OUTPUTS " + " ".join(A.OUTPUTS),
             "CONST %r %r" % (A.HINGE_MIN_DEG, A.BEND_SIGN_DEADBAND_DEG)]
    bind = S.right_arm()
    known = [dict(elbow=90.0), dict(elbow=-20.0), dict(elbow=142.0), dict(pronate=60.0),
             dict(pronate=-90.0), dict(upper_roll=30.0, elbow=40.0), dict(wrist_flex=50.0),
             dict(wrist_dev=-20.0),
             dict(elbow=70.0, pronate=-45.0, upper_roll=-20.0, wrist_flex=-30.0, wrist_dev=-10.0),
             dict(lower_twist=40.0, pronate=20.0), dict(elbow=90.0, lower_twist=-60.0)]
    for k, kw in enumerate(known):
        now = S.right_arm(**kw)
        for side, sign, conv in (("R", 1, lambda b: b), ("L", -1, S.mirror)):
            bp, br = side_arrays(conv(bind))
            np_, nr = side_arrays(conv(now))
            emit(lines, "known%d%s" % (k, side), bp, br, np_, nr, sign, 1)
    for k in range(40):
        kw = dict(elbow=rng.uniform(-30, 150), pronate=rng.uniform(-100, 100),
                  upper_roll=rng.uniform(-80, 80), wrist_flex=rng.uniform(-70, 70),
                  wrist_dev=rng.uniform(-30, 30), lower_twist=rng.uniform(-60, 60))
        parent = S.aa(rng.uniform(-40, 40), (rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(0.1, 1)))
        now = S.right_arm(parent=parent, **kw)
        sign = rng.choice((1, -1))
        handed = rng.choice((1, -1))
        conv = (lambda b: b) if sign == 1 else S.mirror
        # every fourth case binds from a posed arm, not the modelled one
        b = bind if k % 4 else S.right_arm(elbow=rng.uniform(0, 30), upper_roll=rng.uniform(-20, 20),
                                           parent=S.aa(rng.uniform(-20, 20), (0.3, 0.2, 1.0)))
        bp, br = side_arrays(conv(b))
        np_, nr = side_arrays(conv(now))
        emit(lines, "random%d" % k, bp, br, np_, nr, sign, handed)
    # a straight bind: no hinge, the signed trio NaN
    old = S.BIND_BEND_DEG
    S.BIND_BEND_DEG = 0.0
    try:
        bp, br = side_arrays(S.right_arm())
        np_, nr = side_arrays(S.right_arm(elbow=45.0))
        emit(lines, "straight_bind", bp, br, np_, nr, 1, 1)
    finally:
        S.BIND_BEND_DEG = old
    # missing slots
    bp, br = side_arrays(bind)
    np_, nr = side_arrays(S.right_arm(elbow=30.0, wrist_flex=20.0))
    for k, drop in enumerate(((0,), (4,), (5,), (4, 7), (5, 6, 7), (3,), (1,))):
        b2, r2, n2, q2 = list(bp), list(br), list(np_), list(nr)
        for i in drop:
            b2[i] = r2[i] = n2[i] = q2[i] = None
        emit(lines, "missing%d" % k, b2, r2, n2, q2, 1, 1)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote %d cases to %s" % (sum(1 for l in lines if l.startswith("CASE")), out))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
