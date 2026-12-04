"""th3 deformation metrics under the PROPOSED thumb drive (READ ONLY).

Same fixed, independent vertex/triangle sets and the same pose plan as
`hr2_metrics`; the only difference is the thumb drive, which is patched in
memory (hand_sweep.py is not edited):

  * hinge   the cardinal that brings the tip nearest the Index distal tail
            (`hand_sweep.measure_bend_toward`) instead of the official
            palmar+finger-side election, which folds the thumb backward;
  * table   a thumb-specific full-curl table instead of FULL_CURL 60/80/55.

Stage args: as hr2_metrics, plus --thumb-table P,I,D (default 20,25,30).
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

from blender_scripts.authoring.hand import hr2_metrics as hm  # noqa: E402
from blender_scripts.authoring.motion import hand_sweep as hs  # noqa: E402


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    table = (20.0, 25.0, 30.0)
    if "--thumb-table" in argv:
        i = argv.index("--thumb-table")
        table = tuple(float(x) for x in argv[i + 1].split(","))
        del argv[i:i + 2]
    orig_bend, orig_pose = hs.measure_bend, hs._pose_digit

    def bend(anatomy, armature, side, digit, driver=None):
        if hs.is_opposable(anatomy, digit):
            fingers = [d for d in anatomy.digits_on(side) if d != digit]
            return hs.measure_bend_toward(anatomy, armature, side, digit,
                                          hs._tip_bone(anatomy, side, fingers[0]))
        return orig_bend(anatomy, armature, side, digit, driver)

    def pose(anatomy, armature, side, digit, grade, bnd):
        if hs.is_opposable(anatomy, digit):
            js = anatomy.joints(digit)
            hs._pose_digit_table(anatomy, armature, side, digit,
                                 {j: v * float(grade) for j, v in zip(js, table)}, bnd)
            return
        return orig_pose(anatomy, armature, side, digit, grade, bnd)

    hs.measure_bend, hs._pose_digit = bend, pose
    hm.main(argv)


if __name__ == "__main__":
    main()
