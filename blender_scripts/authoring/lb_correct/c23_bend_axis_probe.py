"""Which axis does each digit close about, and does a wrist rotation
change the answer?

c12's fourth correction rotates the hand rigidly about the wrist by
15.462 degrees to bring `wrist_rest_deviation_deg` to zero. A rigid
rotation cannot make digits intersect one another -- yet
`posed_cross_digit_aspect` goes from 10.389 (PASS) to 28.901 (FAIL)
across exactly that correction, and disabling it restores the old number
to the digit.

So the crowding is not in the geometry. It is in how the geometry is
DRIVEN. `hand_sweep.measure_bend` chooses each digit's closing axis
empirically: it tries every local axis in both directions and keeps
whichever brings the fingertip closest to the palm. That search reads
the rest orientation, and the rest orientation is what the wrist
correction changes.

This probe reports the chosen axis and sign per digit so the two blends
can be compared directly. If the axes flip, the mesh is innocent and the
driver is the thing to fix -- which matters, because VRChat does not use
this heuristic at all: it drives Unity humanoid muscles from the rest
pose, and the wrist correction is what makes that rest pose correct.

Measurement only.
"""
from __future__ import annotations

import sys
from pathlib import Path

import bpy

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

from blender_scripts.authoring.lb_correct import common          # noqa: E402
from blender_scripts.authoring.motion import common as motion     # noqa: E402
from blender_scripts.authoring.motion import hand_sweep as hs     # noqa: E402

STAGE = "c23_bend_axis_probe"


def main() -> None:
    job = common.job_from_argv()
    out_dir = Path(job["out_dir"])
    stem = str(job.get("out_stem") or STAGE)
    json_out = common.guard_output(out_dir / f"{stem}.json")
    avatar_id = str(job.get("avatar_id", "lord-zyvrax"))

    source = Path(job["source_blend"])
    bpy.ops.wm.open_mainfile(filepath=str(source), load_ui=False)

    anatomy = motion.Anatomy.load(avatar_id, REPO_ROOT)
    armature = hs._find_armature(job.get("armature"))

    sides = {}
    for side in anatomy.sides:
        digits = {}
        for digit in anatomy.digits_on(side):
            hs._clear(armature)
            bend = hs.measure_bend(anatomy, armature, side, digit)
            digits[digit] = bend
        hs._clear(armature)
        sides[side] = digits
    bpy.context.view_layer.update()

    report = {
        "stage": STAGE,
        "avatar_id": avatar_id,
        "source": common.source_record(source),
        "sides": sides,
        "reading": (
            "axis and sign are chosen by search, not declared. Two blends "
            "whose digits close about different axes will pose "
            "differently even if their geometry is identical, and "
            "`posed_cross_digit_aspect` measures the posed result."),
    }
    common.write_json(json_out, report)
    common.announce({
        "stage": STAGE,
        "ok": True,
        "out": str(json_out),
        "axes": {side: {d: (b or {}).get("axis", "?")
                        + ("+" if (b or {}).get("sign", 0) > 0 else "-")
                        for d, b in digits.items()}
                 for side, digits in sides.items()},
    })


if __name__ == "__main__":                          # pragma: no cover
    main()
