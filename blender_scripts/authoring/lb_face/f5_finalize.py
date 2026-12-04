"""F5 -- the delivered facial system, and the numbers Unity will need.

Three things happen here that are not just a save.

EYE LOOK LIMITS COME FROM THE EYELID APERTURE, NOT FROM A SWEEP.
VRChat's Avatar Descriptor asks for four rotation limits, and the usual
answer is to type in the defaults. The first attempt here swept each
eye bone a degree at a time looking for the angle at which the eyeball
broke through the lid; it returned its ceiling in all four directions,
because an eyeball is a sphere turning about its own centre and no
vertex moves. The aperture the iris has to look through is measured
instead -- see ``eye_limits`` -- and the recommendation is derived from
it with a stated judgement. Nothing is configured in Unity; the numbers
are written down for whoever does.

THE SHAPE KEY ORDER IS RECORDED. VRChat matches visemes by name, but
a rigger reading a list needs to know which of the 61 keys are the
atomic face-tracking layer and which are the baked ones, so both lists
are written out separately.

REST MUST STILL BE REST. Every value is zeroed and the result compared
against the frozen rig's own vertices. A facial system that has quietly
moved the neutral face is not a facial system, it is a new character.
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
from blender_scripts.authoring.lb_face import (common, f2_qa,  # noqa: E402
                                               faceops, shapelib)

DELIVERABLE = "lord-beeruz-0.4.0-pc-face.blend"

#: Held back from the measured aperture so the iris stays whole rather
#: than half-covered. A judgement, not a measurement -- see the report.
EYE_MARGIN_DEG = 5.0

#: A comfortable human-ish gaze range. The eyelid aperture on this
#: character is far wider than this sideways, so the aperture is not the
#: binding constraint horizontally -- looking natural is.
NATURAL_GAZE_DEG = {"up": 16, "down": 14, "inner": 20, "outer": 22}


def eye_limits(objects, shell, rig, rims, rest_points):
    """The eyelid aperture, in degrees about each eye's own centre.

    THE OBVIOUS TEST DOES NOT WORK, and it is worth saying why. The
    first version of this swept each eye bone a degree at a time and
    asked whether any eyeball vertex had pushed through the eyelid. It
    returned the sweep ceiling, 40 degrees, in all four directions for
    both eyes -- because an eyeball is a sphere and its rotation origin
    is its own centre, so rotating it moves not one vertex. That is the
    same fact that makes "rigid eyeball geometry" trivially true here,
    and it means NO geometric test can bound a gaze angle. What the iris
    does is a texture property.

    What can be measured is the hole it has to look through. Every rim
    vertex is converted to an angle about the eye centre in the bone's
    own frame -- up/down against the bone's vertical, inner/outer
    against its horizontal -- and the extremes of those angles are the
    aperture. A gaze beyond the aperture is an iris behind an eyelid.
    """
    results = {}
    for side, bone_name, rim_key in (("Left", "LeftEye", "eye_left"),
                                     ("Right", "RightEye", "eye_right")):
        bone = rig.data.bones[bone_name]
        centre = np.array(rig.matrix_world @ bone.head_local)
        forward = np.array(rig.matrix_world @ bone.tail_local) - centre
        forward = forward / np.linalg.norm(forward)
        side_axis = np.cross(np.array([0.0, 0.0, 1.0]), forward)
        side_axis = side_axis / np.linalg.norm(side_axis)
        up_axis = np.cross(forward, side_axis)
        up_axis = up_axis / np.linalg.norm(up_axis)

        rim = rest_points[rims[rim_key]] - centre
        rim = rim / np.linalg.norm(rim, axis=1)[:, None]
        vertical = np.degrees(np.arctan2(rim @ up_axis, rim @ forward))
        horizontal = np.degrees(np.arctan2(rim @ side_axis,
                                           rim @ forward))
        inward = 1.0 if side == "Left" else -1.0
        results[side] = {
            "up": round(float(vertical.max()), 2),
            "down": round(float(-vertical.min()), 2),
            "inner": round(float((horizontal * inward).max()), 2),
            "outer": round(float((-horizontal * inward).max()), 2),
            "eye_centre": [round(float(v), 6) for v in centre],
            "bone_forward_world": [round(float(v), 6) for v in forward],
        }
    del objects, shell
    return results


def main():
    job = common.job_from_argv()
    out_dir = Path(job["out_dir"])
    started = time.time()

    common.open_stage(out_dir / "stages" / "f1_shapes.blend")
    objects = {name: bpy.data.objects[name] for name in common.MESH_ORDER}
    shell = objects[common.SHELL]
    rig = bpy.data.objects[common.ARMATURE]
    report = {"stage": "f5_finalize", "frozen": common.frozen_manifests()}

    f2_qa.set_values(objects, {})
    for bone in rig.pose.bones:
        bone.rotation_mode = "XYZ"
        bone.rotation_euler = (0.0, 0.0, 0.0)
        bone.location = (0.0, 0.0, 0.0)
        bone.scale = (1.0, 1.0, 1.0)
    bpy.context.view_layer.update()

    # --- rest is still rest --------------------------------------------
    drift = {}
    for name, obj in objects.items():
        posed = f2_qa.evaluate(obj)
        matrix = np.array(obj.matrix_world, dtype=np.float64)
        base = common.verts_array(obj)
        del matrix
        drift[name] = round(float(np.linalg.norm(posed - base,
                                                 axis=1).max() * 1000), 9)
    report["rest_drift_mm"] = drift
    report["rest_is_identity"] = all(v < 1e-3 for v in drift.values())

    # --- what the FX layer will drive ----------------------------------
    baked = ([f"vrc.v_{v}" for v in shapelib.VISEME_ORDER]
             + list(shapelib.EYE_LOOK) + list(shapelib.EXPRESSIONS))
    keys = [b.name for b in shell.data.shape_keys.key_blocks[1:]]
    report["shape_layers"] = {
        "atomic_unified_expressions": [k for k in keys if k not in baked],
        "baked_visemes": [k for k in keys if k.startswith("vrc.v_")],
        "baked_eye_look": [k for k in keys if k in shapelib.EYE_LOOK],
        "baked_expressions": [k for k in keys
                              if k in shapelib.EXPRESSIONS],
        "why_two_layers":
            "blend shapes sum linearly, so a baked viseme is numerically "
            "identical to driving its atomics at those weights. VRChat's "
            "viseme lip sync drives the baked names today; a face "
            "tracking runtime drives the atomic Unified Expressions "
            "names later. Neither needs the face rebuilt.",
    }
    report["shape_keys_per_object"] = {
        name: [b.name for b in obj.data.shape_keys.key_blocks[1:]]
        if obj.data.shape_keys else []
        for name, obj in objects.items()}

    # --- VRChat wiring, documented not configured ------------------------
    report["vrchat_readiness"] = {
        "viseme_detection": {
            "mode": "Viseme Blend Shape",
            "mesh": common.SHELL,
            "names": [f"vrc.v_{v}" for v in shapelib.VISEME_ORDER],
            "index_order": list(shapelib.VISEME_ORDER),
            "note": "VRChat auto-detects a viseme set from the "
                    "'vrc.v_<name>' spelling on the face mesh; the "
                    "fifteen names are present and in Oculus order.",
        },
        "eyelids": {
            "type": "Blendshapes",
            "mesh": common.SHELL,
            "blink": "Blink",
            "looking_up": "LookUp",
            "looking_down": "LookDown",
        },
        "eye_bones": {
            "left": "LeftEye", "right": "RightEye",
            "parent": "Head",
            "rotation_convention":
                "each eye bone's local Y is its direction and its local "
                "Z is world up. A POSITIVE rotation about local X "
                "RAISES the gaze and a positive rotation about local Z "
                "turns it toward the CHARACTER's left. Measured, not "
                "assumed: labelled the intuitive way round the probe "
                "reported look_up moving the iris 0.326 down in world Z.",
            "both_eyes_track_together": True,
        },
        "not_done_here": [
            "no Unity project was created or modified",
            "no Avatar Descriptor was configured",
            "no FX controller, animator layer or expression menu exists",
            "no PhysBones were added",
            "no Quest derivative was built",
            "nothing was uploaded",
        ],
    }

    # --- face-tracking architecture -------------------------------------
    report["face_tracking_readiness"] = {
        "naming": "VRCFaceTracking Unified Expressions",
        "drivable_atomics": sorted(
            report["shape_layers"]["atomic_unified_expressions"]),
        "companion_rule":
            "teeth and tongue carry identically-named companion shapes, "
            "so one parameter drives all three meshes together",
        "what_is_still_needed":
            "an FX layer and the VRCFaceTracking parameter set. No "
            "unofficial Unity package has been added, and none is needed "
            "to author the shapes.",
        "quest_note":
            "Quest 3 does not provide eye or face tracking to VRChat "
            "avatars; this layer is for PC hardware that does.",
    }

    # --- eye look limits, measured ---------------------------------------
    rest_points = common.verts_array(shell)
    rims, _ = faceops.interior_rims(shell, rest_points)
    limits = eye_limits(objects, shell, rig, rims, rest_points)
    aperture = {
        key: min(float(limits["Left"][key]), float(limits["Right"][key]))
        for key in ("up", "down", "inner", "outer")}
    report["eye_look_limits"] = {
        "eyelid_aperture_degrees_per_eye": limits,
        "aperture_tighter_eye": {k: round(v, 2)
                                 for k, v in aperture.items()},
        "method":
            "every eye-rim vertex converted to an angle about that eye's "
            "own centre in its bone's frame; the extremes are the "
            "aperture. A sweep of the bone itself measures nothing -- an "
            "eyeball is a sphere rotating about its own centre, so not "
            "one vertex moves, and the first version of this test "
            "returned its 40-degree ceiling in all four directions.",
        "recommended_descriptor_values": {
            k: int(min(max(0.0, v - EYE_MARGIN_DEG), NATURAL_GAZE_DEG[k]))
            for k, v in aperture.items()},
        "how_the_recommendation_is_derived":
            f"the tighter of the two eyes in each direction, less "
            f"{EYE_MARGIN_DEG:.0f} degrees, then capped at a natural "
            f"gaze range. Both steps are JUDGEMENTS, not measurements. "
            f"The margin exists because the iris is painted into the "
            f"baked texture -- its angular radius is not derivable from "
            f"geometry, and the aperture is where the iris CENTRE would "
            f"reach the eyelid. The cap exists because this is an almond "
            f"cat eye whose aperture runs past 50 degrees sideways; "
            f"driving gaze that far would read as wall-eyed long before "
            f"anything clipped. Set these by eye in Unity -- they are a "
            f"starting point, not a result.",
        "natural_gaze_cap_degrees": dict(NATURAL_GAZE_DEG),
    }

    # --- counts, against the frozen rig -----------------------------------
    report["totals"] = {
        "objects": len(objects) + 1,
        "mesh_objects": len(objects),
        "armature_bones": len(rig.data.bones),
        "triangles": sum(common.triangle_count(o) for o in objects.values()),
        "vertices": sum(len(o.data.vertices) for o in objects.values()),
        "materials": sorted({m.name for o in objects.values()
                             for m in o.data.materials if m}),
        "shell_shape_keys": len(shell.data.shape_keys.key_blocks) - 1,
        "companion_shape_keys": {
            name: (len(obj.data.shape_keys.key_blocks) - 1
                   if obj.data.shape_keys else 0)
            for name, obj in objects.items() if name != common.SHELL},
    }

    blend = out_dir / DELIVERABLE
    common.save_as(blend)
    report["blend"] = blend.as_posix()
    report["wall_seconds"] = round(time.time() - started, 1)
    common.write_json(out_dir / "f5_finalize.json", report)
    common.announce({"stage": "f5_finalize", "ok": True,
                     "blend": blend.as_posix(),
                     "rest_is_identity": report["rest_is_identity"],
                     "eye_look": report["eye_look_limits"]
                     ["recommended_descriptor_values"],
                     "triangles": report["totals"]["triangles"]})


if __name__ == "__main__":
    main()
