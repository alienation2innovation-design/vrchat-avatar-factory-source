"""F0 -- find the face's controllable landmarks. Builds nothing.

The lip line and both eyelid margins are read straight off the
``lb_interior`` flags the retopology left behind, so they are exact
rather than searched for. Everything else -- the eye axes, the jaw
hinge, the mouth corners -- comes from the frozen rig's own bones.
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

from blender_scripts.authoring.lb_face import common, faceops  # noqa: E402


def as_list(vector):
    return [round(float(v), 6) for v in vector]


def main():
    job = common.job_from_argv()
    out_dir = Path(job["out_dir"])
    started = time.time()

    objects = common.open_rig()
    shell = objects[common.SHELL]
    rig = bpy.data.objects[common.ARMATURE]
    points = common.verts_array(shell)
    report = {"stage": "f0_landmarks",
              "frozen": common.frozen_manifests()}

    groups, flags = faceops.interior_rims(shell, points)
    report["interior_faces"] = int((flags > 0).sum())
    report["rims"] = {name: len(indices) for name, indices in groups.items()}

    # --- eyes, from the rig's own bones ---------------------------------
    eyes = {}
    for side, bone_name, rim_key in (("Left", "LeftEye", "eye_left"),
                                     ("Right", "RightEye", "eye_right")):
        bone = rig.data.bones[bone_name]
        centre = np.array(rig.matrix_world @ bone.head_local)
        forward = np.array(rig.matrix_world @ bone.tail_local) - centre
        forward = forward / np.linalg.norm(forward)
        indices = groups[rim_key]
        rim_centre, extent = faceops.rim_frame(points, indices)
        upper, lower = faceops.split_rim(points, indices,
                                         float(rim_centre[2]))
        radius = float(np.linalg.norm(points[indices] - centre,
                                      axis=1).mean())
        eyes[side] = {
            "bone": bone_name,
            "centre": as_list(centre),
            "forward": as_list(forward),
            "rim_vertices": len(indices),
            "upper_lid_vertices": len(upper),
            "lower_lid_vertices": len(lower),
            "rim_centre": as_list(rim_centre),
            "rim_extent_mm": [round(float(v) * 1000, 2) for v in extent],
            "mean_rim_radius_mm": round(radius * 1000, 3),
        }
    report["eyes"] = eyes

    # --- jaw and mouth ----------------------------------------------------
    jaw = rig.data.bones["Jaw"]
    hinge = np.array(rig.matrix_world @ jaw.head_local)
    chin = np.array(rig.matrix_world @ jaw.tail_local)
    mouth = groups["mouth"]
    mouth_centre, mouth_extent = faceops.rim_frame(points, mouth)
    upper_lip, lower_lip = faceops.split_rim(points, mouth,
                                             float(mouth_centre[2]))
    left_corner, right_corner = faceops.corners(points, mouth)
    report["jaw"] = {
        "hinge": as_list(hinge), "chin": as_list(chin),
        "length_mm": round(float(np.linalg.norm(chin - hinge)) * 1000, 2),
    }
    report["mouth"] = {
        "rim_vertices": len(mouth),
        "upper_lip_vertices": len(upper_lip),
        "lower_lip_vertices": len(lower_lip),
        "centre": as_list(mouth_centre),
        "extent_mm": [round(float(v) * 1000, 2) for v in mouth_extent],
        "left_corner": as_list(points[left_corner].mean(axis=0)),
        "right_corner": as_list(points[right_corner].mean(axis=0)),
        "corner_span_mm": round(float(np.linalg.norm(
            points[left_corner].mean(axis=0)
            - points[right_corner].mean(axis=0))) * 1000, 2),
    }

    # --- reachability: does a geodesic falloff stay on the right lip? ------
    table = faceops.neighbour_table(shell.data)
    # Seeded on the CENTRE of the upper lip and sampled on the CENTRE of
    # the lower one. The corners are excluded on purpose: there the two
    # lips genuinely join, one edge apart, and a control that moves the
    # upper lip is supposed to carry the corner with it. Testing the
    # whole chain instead reports a 0.98 "leak" that is anatomy.
    half_span = float(np.abs(points[mouth][:, 0]).max())
    centre_band = 0.55 * half_span
    upper_mid = [i for i in upper_lip if abs(points[i][0]) < centre_band]
    lower_mid = [i for i in lower_lip if abs(points[i][0]) < centre_band]
    weight_upper, _ = faceops.falloff_from(points, table, upper_mid, 0.020)
    bleed = float(weight_upper[lower_mid].max()) if lower_mid else 0.0
    straight = float(np.linalg.norm(
        points[upper_mid][:, None, :] - points[lower_mid][None, :, :],
        axis=2).min()) if (upper_mid and lower_mid) else 0.0
    report["geodesic_check"] = {
        "what": "a 20 mm falloff seeded on the CENTRE of the upper lip, "
                "sampled on the centre of the lower lip. Euclidean "
                "falloff bleeds straight across a mouth that is closed "
                "to 1.8 mm; geodesic has to travel round the corner.",
        "centre_band_half_width_mm": round(centre_band * 1000, 2),
        "upper_centre_vertices": len(upper_mid),
        "lower_centre_vertices": len(lower_mid),
        "closest_upper_to_lower_mm": round(straight * 1000, 3),
        "max_weight_leaked_to_lower_lip": round(bleed, 5),
        "acceptable": bleed < 0.35,
    }

    # --- region coverage ---------------------------------------------------
    region = common.get_int_attribute(shell, "lb_region")
    head_mask = region == common.REGION_ID["head"]
    report["head_region_vertices"] = int(head_mask.sum())
    report["bounds"] = common.world_bounds([shell])

    report["wall_seconds"] = round(time.time() - started, 1)
    common.write_json(out_dir / "f0_landmarks.json", report)
    common.announce({"stage": "f0_landmarks", "ok": True,
                     "rims": report["rims"],
                     "geodesic_ok": report["geodesic_check"]["acceptable"]})


if __name__ == "__main__":
    main()
