"""th3 probe (READ ONLY): the declared thumb hinge and the thumb tip's path in
each hand's palm frame, against the finger pads it should reach.

Stage args: --blend <path> --out <json> [--avatar lord-z]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

import bpy  # noqa: E402
import numpy as np  # noqa: E402

from blender_scripts.authoring.hand import hr2_bends  # noqa: E402
from blender_scripts.authoring.hand import hr2_thumb as h2t  # noqa: E402
from blender_scripts.authoring.hand.hr_probe import load  # noqa: E402
from blender_scripts.authoring.motion import hand_sweep as hs  # noqa: E402
from factory.motion import pinchboards  # noqa: E402

FINGERS = ("Index", "Middle", "Ring", "Little")


def main(argv=None):
    argv = argv if argv is not None else (
        sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    ap = argparse.ArgumentParser()
    ap.add_argument("--blend", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--avatar", default="lord-z")
    a = ap.parse_args(argv)
    anatomy, armature, mesh, skin = load(a.blend, a.avatar)
    W3 = np.array(armature.matrix_world.to_3x3())
    _t, finger_pinch = pinchboards.probe_curl_table("pinch")
    out = {}
    for side in anatomy.sides:
        fr, raw = h2t.frame_of(armature, side)
        wrist = np.array(raw["wrist"]) * 1000.0
        thumb = next(d for d in anatomy.digits_on(side) if hs.is_opposable(anatomy, d))
        joints = anatomy.joints(thumb)
        tip_t = hs._tip_bone(anatomy, side, thumb)

        def pc(p_world_m):
            # world metres -> armature local mm -> palm frame
            loc = np.array(armature.matrix_world.inverted() @ __import__("mathutils").Vector(p_world_m))
            d = loc * 1000.0 - wrist
            return [round(float(d @ fr[k]), 1) for k in ("F", "S", "N")]

        hs._clear(armature)
        fb = {d: hr2_bends.anatomical_bend(anatomy, armature, side, d) for d in FINGERS}
        hs._clear(armature)
        tb = hs.measure_bend_toward(anatomy, armature, side, thumb,
                                    hs._tip_bone(anatomy, side, "Index"))
        hs._clear(armature)
        official = hs.measure_bend(anatomy, armature, side, thumb)
        hs._clear(armature)
        rec = {"official_election": {k: v for k, v in (official or {}).items() if k not in ("axis_local",)},
               "declared_or_toward": {k: v for k, v in tb.items() if k != "axis_local"},
               "thumb_bend_keys": sorted(tb), "hinge_local": {
            k: [round(x, 3) for x in v] for k, v in (tb.get("axis_local") or {}).items()}}
        # hinge of the first bone in the palm frame
        b0 = armature.pose.bones[anatomy.bone(side, thumb, joints[0])]
        v = np.array((tb.get("axis_local") or {}).get(b0.name, [0, 0, 0]), float)
        wv = np.array((armature.matrix_world @ b0.bone.matrix_local).to_3x3()) @ v
        rec["hinge_palmframe_FSN"] = [round(float(wv @ (W3 @ fr[k])) if False else float(
            np.array(armature.matrix_world.to_3x3() @ (b0.bone.matrix_local.to_3x3() @ __import__("mathutils").Vector(v))) @ (W3 @ fr[k])), 3)
            for k in ("F", "S", "N")]
        rec["rest_tip"] = pc(list(hs._tip_world(armature, tip_t)))
        rec["rest_joint_heads"] = {j: pc(list(armature.matrix_world @ armature.pose.bones[anatomy.bone(side, thumb, j)].head)) for j in joints}
        # pinch-pose finger tip positions
        tips = {}
        for tgt in FINGERS:
            hs._clear(armature)
            hs._pose_digit_table(anatomy, armature, side, tgt, finger_pinch, fb[tgt])
            bpy.context.view_layer.update()
            tips[tgt] = pc(list(hs._tip_world(armature, hs._tip_bone(anatomy, side, tgt))))
        hs._clear(armature)
        rec["finger_tips_pinch"] = tips
        rec["finger_tips_rest"] = {t: pc(list(hs._tip_world(armature, hs._tip_bone(anatomy, side, t)))) for t in FINGERS}
        path = {}
        for P in range(0, 91, 15):
            hs._clear(armature)
            hs._pose_digit_table(anatomy, armature, side, thumb, {joints[0]: P, joints[1]: 0, joints[2]: 0}, tb)
            bpy.context.view_layer.update()
            path[f"P{P}"] = pc(list(hs._tip_world(armature, tip_t)))
        for P in range(0, 91, 15):
            hs._clear(armature)
            hs._pose_digit_table(anatomy, armature, side, thumb, {joints[0]: P, joints[1]: P, joints[2]: P}, tb)
            bpy.context.view_layer.update()
            path[f"PID{P}"] = pc(list(hs._tip_world(armature, tip_t)))
        hs._clear(armature)
        rec["tip_path"] = path
        ax = {}
        for d in anatomy.digits_on(side):
            xs = []
            for j in anatomy.joints(d):
                m = np.array(armature.data.bones[anatomy.bone(side, d, j)].matrix_local)[:3, :3]
                xs.append(m[:, 0])
            ang = lambda u, v: round(float(np.degrees(np.arccos(np.clip(u @ v, -1, 1)))), 1)
            ax[d] = {"X_angle_P_I": ang(xs[0], xs[1]), "X_angle_I_D": ang(xs[1], xs[2]),
                     "X_angle_P_D": ang(xs[0], xs[2])}
        rec["local_X_angles_deg"] = ax
        rec["thumb_local_axes_palmframe_FSN"] = {}
        for j in joints:
            m = np.array(armature.data.bones[anatomy.bone(side, thumb, j)].matrix_local)[:3, :3]
            rec["thumb_local_axes_palmframe_FSN"][j] = {
                ax_: [round(float(m[:, i] @ np.array(fr[k])), 3) for k in ("F", "S", "N")]
                for i, ax_ in enumerate("XYZ")}
        out[side] = rec
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=1, sort_keys=True, default=str)
        f.write("\n")
    print("<<<TH3PROBE>>>ok<<<END>>>")


if __name__ == "__main__":
    main()
