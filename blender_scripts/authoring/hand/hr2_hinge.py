"""Finger hinge orientation vs the palm (READ ONLY).

Stage args: --blend <path> --out <json> [--avatar lord-z]

For each finger proximal bone: the local axis the harness elects to curl it
about (`hand_sweep.measure_bend`), expressed in armature space, against the
ANATOMICAL hinge (the normal of the plane spanned by the finger and the
palm normal). A digit whose elected axis is far from the anatomical hinge
curls sideways, whatever the weights are. Also the half-curl fingertip
displacement of BOTH the elected axis and the anatomical hinge in the palm
frame, and the bone roll about its own axis that would align them.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

import bpy  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import Quaternion, Vector  # noqa: E402

from blender_scripts.authoring.hand.hr_probe import load  # noqa: E402
from blender_scripts.authoring.hand.hr_thumb_probe import records  # noqa: E402
from blender_scripts.authoring.motion import hand_sweep as hs  # noqa: E402
from factory.motion import hand as hand_mod  # noqa: E402


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def ang(a, b):
    return math.degrees(math.acos(max(-1.0, min(1.0, float(unit(a) @ unit(b))))))


def main(argv=None):
    argv = argv if argv is not None else (
        sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    ap = argparse.ArgumentParser()
    ap.add_argument("--blend", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--avatar", default="lord-z")
    a = ap.parse_args(argv)
    anatomy, armature, mesh, skin = load(a.blend, a.avatar)
    out = {"blend": a.blend, "sides": {}}
    for side in anatomy.sides:
        fr = hand_mod.palm_frame(records(armature, side))
        N = unit(fr["N"])
        res = {}
        for digit in anatomy.digits_on(side):
            joints = anatomy.joints(digit)
            bone = armature.data.bones[anatomy.bone(side, digit, joints[0])]
            m = np.array(bone.matrix_local)
            axes = {"X": m[:3, 0], "Y": m[:3, 1], "Z": m[:3, 2]}
            d = unit(np.array(bone.tail_local) - np.array(bone.head_local))
            ideal = unit(np.cross(d, N))
            hs._clear(armature)
            bend = hs.measure_bend(anatomy, armature, side, digit) \
                if digit != "Thumb" else None
            hs._clear(armature)
            row = {"bone_dir": [round(float(x), 3) for x in d],
                   "dir_out_of_palm_deg": round(90 - ang(d, N), 2),
                   "angle_local_axes_to_ideal_hinge_deg": {
                       k: round(min(ang(v, ideal), ang(-v, ideal)), 1)
                       for k, v in axes.items()}}
            if bend:
                v = axes[bend["axis"]] * bend["sign"]
                row["elected_axis"] = f'{"+" if bend["sign"] > 0 else "-"}{bend["axis"]}'
                row["elected_axis_to_ideal_hinge_deg"] = round(
                    min(ang(v, ideal), ang(-v, ideal)), 1)
                # tip displacement, half curl, elected vs ideal, palm frame
                tip = hs._tip_bone(anatomy, side, digit)
                rest_tip = np.array(hs._tip_world(armature, tip))
                W3 = np.array(armature.matrix_world.to_3x3())
                F, S = unit(fr["F"]), unit(fr["S"])

                def comp(delta):
                    dw = delta
                    return [round(float(dw @ (W3 @ k)) * 1000, 1)
                            for k in (F, S, N)]
                hs._pose_digit(anatomy, armature, side, digit, 0.5, bend)
                bpy.context.view_layer.update()
                elected = np.array(hs._tip_world(armature, tip)) - rest_tip
                hs._clear(armature)
                row["half_curl_tip_FSN_mm_elected"] = comp(elected)
                # ideal hinge: rotate each joint about the anatomical hinge
                # expressed in that bone's own rest frame
                for j in joints:
                    pb = armature.pose.bones[anatomy.bone(side, digit, j)]
                    b = pb.bone
                    local = np.array(b.matrix_local.to_3x3().inverted()) @ ideal
                    # sign so positive rotation closes toward the palm (+N)
                    test = np.cross(local, [0, 1, 0])
                    pb.rotation_mode = "QUATERNION"
                    pb.rotation_quaternion = Quaternion(
                        Vector(local * (1.0 if True else -1.0)),
                        math.radians(hs.curl_degrees(j, 0.5)))
                bpy.context.view_layer.update()
                ideal_disp = np.array(hs._tip_world(armature, tip)) - rest_tip
                n_comp = comp(ideal_disp)
                if n_comp[2] < 0:       # wrong sign: closes away from palm
                    for j in joints:
                        pb = armature.pose.bones[anatomy.bone(side, digit, j)]
                        b = pb.bone
                        local = np.array(b.matrix_local.to_3x3().inverted()) @ ideal
                        pb.rotation_quaternion = Quaternion(
                            Vector(-local),
                            math.radians(hs.curl_degrees(j, 0.5)))
                    bpy.context.view_layer.update()
                    ideal_disp = np.array(hs._tip_world(armature, tip)) - rest_tip
                row["half_curl_tip_FSN_mm_anatomical_hinge"] = comp(ideal_disp)
                hs._clear(armature)
            res[digit] = row
        out["sides"][side] = res
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=1, sort_keys=True)
        f.write("\n")
    print("<<<HR2HINGE>>>" + json.dumps({s: {d: {k: r.get(k) for k in (
        "elected_axis", "elected_axis_to_ideal_hinge_deg",
        "half_curl_tip_FSN_mm_elected",
        "half_curl_tip_FSN_mm_anatomical_hinge")} for d, r in v.items()}
        for s, v in out["sides"].items()}) + "<<<END>>>")


if __name__ == "__main__":
    main()
