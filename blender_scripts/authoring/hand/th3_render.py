"""th3 matched hand renders under the PROPOSED thumb drive (READ ONLY).

Same cameras, poses and shading as `hr2_render`; the thumb drive is patched
in memory as in `th3_metrics` (toward-Index hinge; thumb-specific tables) so
the candidate is photographed the way the proposal would drive it.

Stage args: as hr2_render, plus --drive proposed|official (default proposed).
Proposed thumb tables (degrees, Proximal/Intermediate/Distal):
  fist      20,25,30   (scaled by grade)
  pinch     30,10,0
  grip      20,25,30   (also object_hold)
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

from blender_scripts.authoring.hand import hr2_render as hr  # noqa: E402
from blender_scripts.authoring.motion import hand_sweep as hs  # noqa: E402
from factory.motion import pinchboards  # noqa: E402

FIST = (20.0, 25.0, 30.0)
TABLES = {"pinch": (30.0, 10.0, 0.0), "grip": FIST, "object_hold": FIST}


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    drive = "proposed"
    if "--drive" in argv:
        i = argv.index("--drive")
        drive = argv[i + 1]
        del argv[i:i + 2]
    if drive == "proposed":
        orig_bend, orig_pose = hs.measure_bend, hs._pose_digit
        orig_resolve = pinchboards.resolve_probe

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
                                     {j: v * float(grade) for j, v in zip(js, FIST)}, bnd)
                return
            return orig_pose(anatomy, armature, side, digit, grade, bnd)

        def resolve(name, *a, **k):
            spec = orig_resolve(name, *a, **k)
            if name in TABLES:
                spec = dict(spec)
                spec["curl"] = dict(spec["curl"])
                spec["curl"]["thumb"] = dict(zip(("Proximal", "Intermediate", "Distal"), TABLES[name]))
            return spec

        hs.measure_bend, hs._pose_digit = bend, pose
        pinchboards.resolve_probe = resolve
    hr.main(argv)


if __name__ == "__main__":
    main()
