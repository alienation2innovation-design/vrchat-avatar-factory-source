"""G0 -- measure every joint on the frozen retopology. Builds nothing.

A skeleton placed from proportions lands inside a generic humanoid. This
stage reads the joints off Lord Beeruz's own vertices and writes them
out, so that the armature stage is an application of measurements rather
than a fresh set of guesses, and so that anything that looks wrong in
the rig can be traced to a number.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

import bpy  # noqa: E402
import numpy as np  # noqa: E402

from blender_scripts.authoring.lb_rig import common, landmarks  # noqa: E402


def as_list(vector):
    return None if vector is None else [round(float(v), 6) for v in vector]


def main():
    job = common.job_from_argv()
    out_dir = Path(job["out_dir"])
    started = time.time()

    objects = common.open_frozen()
    shell = objects[common.SHELL]
    points = common.verts_array(shell)
    region = common.get_int_attribute(shell, "lb_region")
    if region is None:
        raise SystemExit("the frozen shell carries no lb_region attribute")
    mask = landmarks.masks(points, region)

    report = {
        "stage": "g0_measure",
        "frozen": common.frozen_manifest()["files"],
        "bounds": common.world_bounds([shell]),
        "region_counts": {name: int(m.sum()) for name, m in mask.items()
                          if m.any()},
    }
    bounds = report["bounds"]
    floor, ceiling = bounds["min"][2], bounds["max"][2]

    # --- trunk ---------------------------------------------------------
    curve, trunk_lo, trunk_hi = landmarks.spine_curve(
        points, mask["torso"], mask["neck"])
    report["spine_curve"] = {"samples": len(curve), "z_range":
                             [round(trunk_lo, 5), round(trunk_hi, 5)]}

    crotch = landmarks.crotch_z(points, mask["leg_left"], mask["leg_right"],
                                floor, trunk_hi)
    report["crotch_z_m"] = None if crotch is None else round(crotch, 5)

    def trunk_at(z):
        return landmarks.band_centroid(points, mask["torso"] | mask["neck"],
                                       2, z, 0.02)

    hips_z = (crotch if crotch is not None else floor + 0.5) + 0.055
    neck_lo = float(points[mask["neck"]][:, 2].min())
    neck_hi = float(points[mask["neck"]][:, 2].max())
    head_lo = float(points[mask["head"]][:, 2].min())
    head_hi = float(points[mask["head"]][:, 2].max())

    trunk_span = neck_lo - hips_z
    joints = {}
    for name, frac in (("Hips", 0.0), ("Spine", 0.28), ("Chest", 0.56),
                       ("UpperChest", 0.82)):
        joints[name] = trunk_at(hips_z + trunk_span * frac)
    joints["Neck"] = trunk_at(neck_lo + (neck_hi - neck_lo) * 0.15)
    # The HEAD bone's origin comes from the neck's own top, not from
    # the trunk mask: the trunk at that height also contains the chin
    # and the jaw front, which dragged the origin 104 mm forward of the
    # skull -- a head that rotates about a point in front of its face.
    # ...and not from the neck region's own top either, which contains
    # the CHIN: the chin sits at z 1.526-1.534, inside the neck band, at
    # y = -0.138, and it dragged the head origin 105 mm forward just as
    # the trunk mask had. The head pivots on the neck's axis, so the
    # origin is the neck's own centre carried up to the neck's top.
    neck_axis = landmarks.band_centroid(points, mask["neck"], 2,
                                        neck_lo + 0.010, 0.014)
    joints["Head"] = (None if neck_axis is None else
                      np.array([neck_axis[0], neck_axis[1], neck_hi]))
    skull = landmarks.band_centroid(points, mask["head"], 2,
                                    head_hi - 0.02, 0.03)
    joints["HeadTop"] = None if skull is None else np.array(
        [skull[0], skull[1], head_hi])

    report["trunk"] = {
        "hips_z_m": round(float(hips_z), 5),
        "neck_z_range": [round(neck_lo, 5), round(neck_hi, 5)],
        "head_z_range": [round(head_lo, 5), round(head_hi, 5)],
        "trunk_span_m": round(float(trunk_span), 5),
    }

    # --- arms ----------------------------------------------------------
    arms = {}
    for side_name, sign in (("Left", 1.0), ("Right", -1.0)):
        arm = mask[f"arm_{side_name.lower()}"]
        hand = mask[f"hand_{side_name.lower()}"]
        if not arm.any():
            continue
        arm_x = np.abs(points[arm][:, 0])
        hand_x = np.abs(points[hand][:, 0])
        shoulder_abs = float(np.percentile(arm_x, 1.0))
        wrist_abs = float(np.percentile(hand_x, 1.0))
        elbow_abs = (shoulder_abs + wrist_abs) / 2.0
        chain = landmarks.limb_chain_x(
            points, arm | hand, sign, shoulder_abs, wrist_abs,
            (0.02, 0.5, 0.98))
        joints[f"{side_name}UpperArm"] = chain[0]
        joints[f"{side_name}LowerArm"] = chain[1]
        joints[f"{side_name}Hand"] = chain[2]
        shoulder_root = trunk_at(float(chain[0][2])) if chain[0] is not None \
            else None
        joints[f"{side_name}Shoulder"] = shoulder_root
        arms[side_name] = {
            "shoulder_abs_x_m": round(shoulder_abs, 5),
            "elbow_abs_x_m": round(elbow_abs, 5),
            "wrist_abs_x_m": round(wrist_abs, 5),
            "upper_arm": as_list(chain[0]),
            "elbow": as_list(chain[1]),
            "wrist": as_list(chain[2]),
        }
    report["arms"] = arms

    # --- digits --------------------------------------------------------
    mesh = shell.data
    mesh.calc_loop_triangles()
    tri_count = len(mesh.loop_triangles)
    triangles = np.empty(tri_count * 3, dtype=np.int32)
    mesh.loop_triangles.foreach_get("vertices", triangles)
    triangles = triangles.reshape(tri_count, 3)
    edges = np.empty(len(mesh.edges) * 2, dtype=np.int32)
    mesh.edges.foreach_get("vertices", edges)
    edges = edges.reshape(-1, 2)

    fingers = {}
    for side_name in ("Left", "Right"):
        hand = mask[f"hand_{side_name.lower()}"]
        wrist = joints.get(f"{side_name}Hand")
        if not hand.any() or wrist is None:
            continue
        found, info = landmarks.digits(points, hand, triangles, edges,
                                       np.array(wrist))
        named, naming = landmarks.name_digits(found, side_name)
        fingers[side_name] = {
            "search": info,
            "naming": naming,
            "digits": [{
                "slot": d["slot"],
                "base": as_list(d["base"]),
                "tip": as_list(d["tip_on_axis"]),
                "direction": [round(float(v), 4) for v in d["direction"]],
                "length_mm": round(d["length_m"] * 1000, 2),
                "vertices": d["vertices"],
                "off_axis_mm": d["off_axis_mm"],
                "flood_fill_ok": d["flood_fill_ok"],
                "substituted": bool(d.get("substituted")),
            } for d in named],
        }
    report["fingers"] = fingers

    # --- legs ----------------------------------------------------------
    legs = {}
    for side_name in ("Left", "Right"):
        leg = mask[f"leg_{side_name.lower()}"]
        foot = mask[f"foot_{side_name.lower()}"]
        if not leg.any():
            continue
        ankle_z = float(np.percentile(points[foot][:, 2], 97.0)) \
            if foot.any() else floor + 0.12
        # The leg REGION stops below the hip line: S0 cut it at 52% of
        # height and the pelvis sits above that, so sampling the leg at
        # hips_z finds nothing at all and the femur head comes back None.
        # The bone is placed at the highest slab the leg region actually
        # occupies, and the gap up to Hips is spanned by the Hips bone.
        leg_top = float(np.percentile(points[leg][:, 2], 99.0))
        hip_z = float(min(hips_z, leg_top - 0.015))
        knee_z = (hip_z + ankle_z) / 2.0
        for name, level in ((f"{side_name}UpperLeg", hip_z),
                            (f"{side_name}LowerLeg", knee_z),
                            (f"{side_name}Foot", ankle_z)):
            joints[name] = landmarks.band_centroid(points, leg, 2, level,
                                                   0.02)
        if foot.any():
            sole = points[foot]
            toe_y = float(np.percentile(sole[:, 1], 2.0))
            ball_y = float(np.percentile(sole[:, 1], 22.0))
            heel_y = float(np.percentile(sole[:, 1], 98.0))
            side_x = float(sole[:, 0].mean())
            joints[f"{side_name}Toes"] = np.array(
                [side_x, ball_y, floor + 0.020])
            joints[f"{side_name}ToeTip"] = np.array(
                [side_x, toe_y, floor + 0.018])
            legs[side_name] = {
                "ankle_z_m": round(ankle_z, 5),
                "knee_z_m": round(knee_z, 5),
                "hip_z_m": round(hip_z, 5),
                "toe_y_m": round(toe_y, 5), "ball_y_m": round(ball_y, 5),
                "heel_y_m": round(heel_y, 5),
                "foot_length_m": round(heel_y - toe_y, 5),
            }
    report["legs"] = legs

    # --- tail ----------------------------------------------------------
    if mask["tail"].any():
        chain, tail_lo, tail_hi = landmarks.arc_chain(
            points, mask["tail"], int(job.get("tail_bones", 6)) + 1)
        for index, position in enumerate(chain):
            joints[f"Tail{index + 1}"] = position
        report["tail"] = {
            "z_range": [round(tail_lo, 5), round(tail_hi, 5)],
            "chain": [as_list(p) for p in chain],
            "bones": len(chain) - 1,
        }

    # --- ears ----------------------------------------------------------
    ears = {}
    ear_windows = []
    for side_name in ("Left", "Right"):
        ear = mask[f"ear_{side_name.lower()}"]
        if ear.any():
            ear_windows.append((float(points[ear][:, 2].min()),
                                float(points[ear][:, 2].max())))
    shared_window = None
    if len(ear_windows) == 2:
        shared_window = (max(w[0] for w in ear_windows),
                         min(w[1] for w in ear_windows))
    for side_name in ("Left", "Right"):
        ear = mask[f"ear_{side_name.lower()}"]
        if not ear.any():
            continue
        chain, ear_lo, ear_hi = landmarks.arc_chain(
            points, ear, int(job.get("ear_bones", 2)) + 1, descending=False,
            window=shared_window)
        for index, position in enumerate(chain):
            joints[f"{side_name}Ear{index + 1}"] = position
        ears[side_name] = {"z_range": [round(ear_lo, 5), round(ear_hi, 5)],
                           "shared_window": (None if shared_window is None
                                             else [round(v, 5) for v
                                                   in shared_window]),
                           "chain": [as_list(p) for p in chain]}
    report["ears"] = ears

    # --- eyes and jaw ---------------------------------------------------
    eye_origins = {}
    for name in (common.EYE_L, common.EYE_R):
        obj = objects[name]
        eye_origins[name] = [round(float(v), 6) for v in obj.location]
        joints[name] = np.array(obj.location)
    report["eyes"] = {
        "origins": eye_origins,
        "note": "taken verbatim from the eyeball objects' own origins, "
                "which S5 deliberately left at the centres of rotation",
    }

    # The jaw hinge is placed from the EYES and the back of the skull,
    # not from the ear root. Taking it from the ear root put the hinge
    # at z = 1.704, ABOVE the eyes at 1.612 -- on a cat the ears sit on
    # the crown, so the ear root says nothing about where a jaw hinges.
    # A mammalian jaw hinges roughly level with the eye and well behind
    # it, which is what this measures.
    head_points = points[mask["head"]]
    chin_z = float(np.percentile(head_points[:, 2], 1.0))
    front = head_points[head_points[:, 1] <
                        np.percentile(head_points[:, 1], 12.0)]
    chin = np.array([0.0, float(np.percentile(front[:, 1], 20.0)),
                     chin_z + 0.008])
    eye_z = float(np.mean([bpy.data.objects[n].location[2]
                           for n in (common.EYE_L, common.EYE_R)]))
    back_y = float(np.percentile(head_points[:, 1], 82.0))
    hinge = np.array([0.0, back_y - 0.018, eye_z - 0.004])
    joints["Jaw"] = hinge
    joints["JawTip"] = chin
    report["jaw"] = {"hinge": as_list(hinge), "chin": as_list(chin),
                     "chin_z_m": round(chin_z, 5),
                     "eye_z_m": round(eye_z, 5),
                     "head_back_y_m": round(back_y, 5),
                     "rule": "level with the eye and 18 mm inside the "
                             "back of the skull"}

    report["joints"] = {name: as_list(value)
                        for name, value in sorted(joints.items())}
    report["joints_missing"] = sorted(n for n, v in joints.items()
                                      if v is None)
    report["wall_seconds"] = round(time.time() - started, 1)
    common.write_json(out_dir / "g0_measure.json", report)
    common.announce({"stage": "g0_measure", "ok": True,
                     "joints": len(report["joints"]),
                     "missing": report["joints_missing"],
                     "digits": {k: [d["slot"] for d in v["digits"]]
                                for k, v in fingers.items()}})


if __name__ == "__main__":
    main()
