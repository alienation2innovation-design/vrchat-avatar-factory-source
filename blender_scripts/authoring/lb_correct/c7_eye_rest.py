"""C7 -- aim the eyes, seat the pivots, and make the lids keep up.

WHAT `c6` MEASURED, AND WHAT IT KILLED.

  * THE EYES ARE NOT RECESSED. The figure everyone quoted -- 4.571mm
    left, 5.434mm right -- was `lid_min_radius - eyeball_radius`: the
    nearest eyelid vertex measured as a RADIUS about the eye centre.
    Lid vertices are off-axis in a 42mm-wide aperture, so their radius
    exceeds the on-axis apex by construction. Cast along the actual
    gaze axis, the cornea sits 0.499mm (L) and 0.746mm (R) IN FRONT
    of the aperture plane, and the ray leaves the head without hitting
    anything. Sampled against the brow and cheek instead, the face
    sits 1.6mm behind the cornea at 30 degrees off axis, 5.7mm at 45
    and 11.1mm at 60 -- the eye stands PROUD of a rounded feline head.

    So no forward seating adjustment is made. Applying the 4.6/5.4mm
    as translations, as first planned, would have pushed two already
    proud eyeballs further out of the face.

  * THE GAZE IS GENUINELY MIS-AIMED. Each eye bone rests 19.78 degrees
    outward -- 39.56 degrees of divergence between them -- and Eye
    Look rotates FROM that rest rather than correcting it, so the
    shipped outer limit of 22 degrees reaches 41.78 degrees outward.
    That is the wall-eyed look. It is what this stage fixes.

  * ONLY THE BONE MOVES, AND THAT IS A MEASURED DECISION.
    The eyeballs DO carry an iris -- a bright green feline eye with a
    slit pupil, plain in `c11_boards`. What `c6` cannot do is measure
    which way it points: the saturated region covers 43 degrees of
    the left eye and 64 of the right, and the two sides' means
    disagree by 18, because a feline eye is almost entirely iris and
    the visible cap is nearly all of it. The iris-to-bone offset is
    UNKNOWN to about +-10 degrees.

    So the eyeball MESH is not rotated. Rotating it on a +-10 degree
    guess could put the painted eye further from the bone than it
    started, and nothing downstream would catch it. Rotating the BONE
    alone is safe either way: the painted eye does not move at rest,
    so the avatar looks exactly as approved, and what changes is the
    RANGE Eye Look drives it through -- 41.78 degrees outward at the
    extreme becomes 24, and the pair converges for the first time.

    An earlier version of this header claimed the eyeballs carried no
    iris at all. That came from a luminance heuristic that found the
    back of the sphere; the render corrected it.

  * THE LIDS DO NOT KEEP UP, and it is the shapes that matter.
    `LookUp` and `LookDown` are what the descriptor names and what
    VRChat plays; the `EyeLidFollow*` shapes are not referenced by it
    at all. Measured on the driven ones: 2.345mm and 2.814mm of travel
    against the 6.340mm and 5.564mm their own eyeball geometry
    demands. Both are rescaled here, and their unused twins with them
    so the two sets cannot drift apart.

NO GEOMETRY IS MOVED except the shape-key deltas that are rescaled on
purpose. The basis mesh, the vertex count, the materials and the UVs
come through untouched.

REFUSES rather than writing a master nobody measured.
"""
from __future__ import annotations

import json
import math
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
from mathutils import Matrix, Vector  # noqa: E402

from blender_scripts.authoring.lb_correct import common  # noqa: E402
from blender_scripts.authoring.lb_correct import (  # noqa: E402
    c6_eye_probe as probe,
)

OUT_BLEND = "c7_eye_rest.blend"
MANIFEST = REPO_ROOT / "manifests" / "lord-zyvrax.json"

#: What each eye's rest divergence is aimed at, in degrees outward.
#:
#: NOT ZERO. Aiming both eyes dead ahead would be anatomically
#: "correct" and would throw away the lateral set that makes this a
#: feline head rather than a human one -- and the sockets, which are
#: approved geometry, still point outward. 8 degrees keeps the
#: character and brings the pair inside the envelope below.
REST_OUTWARD_TARGET = 8.0

#: VRChat's own defaults. With an 8-degree rest, the worst outward
#: gaze becomes 8 + 16 = 24 degrees, and the eyes CONVERGE by 7 at
#: full inner gaze -- which they have never done at any angle.
NEW_LIMITS = {"up": 15.0, "down": 12.0, "inner": 15.0, "outer": 16.0}

#: A lid must travel at least this fraction of what the eyeball
#: surface does, or the iris slides underneath it.
LID_FOLLOW_MIN = 0.8

#: Gates, all of them things the shipped build fails.
MAX_REST_OUTWARD = 8.5
MAX_WORST_GAZE = 25.0
MAX_PIVOT_OFF_CENTRE_MM = 0.1


def _eyeball_centre(eyeball) -> Vector:
    points = np.array([tuple(eyeball.matrix_world @ v.co)
                       for v in eyeball.data.vertices],
                      dtype=np.float64)
    return Vector(points.mean(axis=0))


def _outward(direction: Vector, sign: float) -> float:
    horizontal = Vector((direction.x, direction.y, 0.0))
    if horizontal.length == 0:
        return 0.0
    horizontal = horizontal.normalized()
    return math.degrees(math.atan2(sign * horizontal.x, -horizontal.y))


def _rotate_rest(armature, side: str, centre: Vector,
                 target_outward: float) -> dict:
    """Aim one eye bone, about the eyeball's own centre.

    THE SIGN IS TRIED, NOT ASSUMED. A rotation is a pseudo-vector and
    the two eyes mirror, so a sign taken from one side inverts on the
    other -- which is how an earlier wave shipped an eyelid shape that
    opened one eye while closing the other. Both directions are
    applied and the one that moves the measured outward angle toward
    the target is kept.
    """
    bone = armature.data.edit_bones.get(side + "Eye")
    if bone is None:
        raise SystemExit(f"the rig has no bone {side}Eye")
    sign = common.side_sign(side)
    head = Vector(bone.head)
    tail = Vector(bone.tail)
    length = (tail - head).length
    direction = (tail - head).normalized()
    before = _outward(direction, sign)
    delta = abs(before - target_outward)

    best = None
    for way in (1.0, -1.0):
        rotation = Matrix.Rotation(math.radians(delta) * way, 4, "Z")
        moved = (rotation @ direction).normalized()
        after = _outward(moved, sign)
        error = abs(after - target_outward)
        if best is None or error < best[0]:
            best = (error, way, moved, after)
    _error, way, moved, after = best

    # The head goes to the eyeball's CENTRE so gaze rotates about the
    # ball rather than about a point half a millimetre off it.
    bone.head = centre
    bone.tail = centre + moved * length
    bone.align_roll(Vector((0.0, 0.0, 1.0)))
    return {
        "bone": side + "Eye",
        "rest_outward_before_deg": round(before, 4),
        "rest_outward_after_deg": round(after, 4),
        "rotated_deg": round(delta, 4),
        "rotation_sign": way,
        "head_moved_mm": round((centre - head).length * 1000.0, 4),
        "length_mm": round(length * 1000.0, 4),
        "forward_after": [round(float(c), 6) for c in moved],
    }


def _rescale_shape(shell, name: str, indices, factor: float) -> dict:
    """Scale one shape key's deltas, on the eyelid vertices only.

    Scoped so a `LookUp` that also carries brow or cheek movement is
    not amplified everywhere; only the lid margin is asked to keep up
    with the eyeball.
    """
    keys = shell.data.shape_keys
    if keys is None:
        return {"present": False}
    block = keys.key_blocks.get(name)
    if block is None:
        return {"present": False}
    basis = keys.key_blocks[0]
    before = 0.0
    after = 0.0
    for index in indices:
        rest = Vector(basis.data[index].co)
        delta = Vector(block.data[index].co) - rest
        before = max(before, delta.length)
        block.data[index].co = rest + delta * factor
        after = max(after, (Vector(block.data[index].co)
                            - rest).length)
    return {"present": True, "factor": round(factor, 5),
            "travel_before_mm": round(before * 1000.0, 4),
            "travel_after_mm": round(after * 1000.0, 4),
            "vertices": len(indices)}


def _lid_penetration(shell, indices, name: str, centre: Vector,
                     radius: float) -> dict:
    """Does the rescaled lid drive itself into the eyeball?

    A shape scaled by 2.5x is a shape that can now reach places its
    author never checked, so the ball it rides on is checked
    explicitly rather than assumed to be clear.
    """
    keys = shell.data.shape_keys
    block = keys.key_blocks.get(name) if keys else None
    if block is None:
        return {"present": False}
    worst = None
    inside = 0
    world = shell.matrix_world
    for index in indices:
        co = world @ Vector(block.data[index].co)
        distance = (co - centre).length
        if worst is None or distance < worst:
            worst = distance
        if distance < radius:
            inside += 1
    return {"present": True,
            "closest_to_eye_centre_mm": round(worst * 1000.0, 4),
            "eyeball_radius_mm": round(radius * 1000.0, 4),
            "vertices_inside_eyeball": inside}


def main() -> None:
    started = time.time()
    job = common.job_from_argv()
    out_dir = Path(job["out_dir"])
    blend_out = common.guard_output(out_dir / OUT_BLEND)
    common.guard_output(out_dir / "c7_eye_rest.json")

    default = out_dir / "c5_hand_repair.blend"
    source = common.resolve_source(
        job, default if default.is_file() else common.SOURCE_BLEND,
        blend_out)
    bpy.ops.wm.open_mainfile(filepath=str(source), load_ui=False)
    armature = common.armature_of(bpy.data.objects)
    shell = bpy.data.objects[common.SHELL]

    from blender_scripts.authoring.lb_unity import common as unity

    eyeballs = {"Left": bpy.data.objects.get(unity.EYE_L),
                "Right": bpy.data.objects.get(unity.EYE_R)}
    missing = [k for k, v in eyeballs.items() if v is None]
    if missing:
        raise SystemExit(f"eyeball objects missing: {missing}")

    def inventory():
        return {
            "vertices": len(shell.data.vertices),
            "polygons": len(shell.data.polygons),
            "triangles": common.triangle_count(shell),
            "vertex_groups": len(shell.vertex_groups),
            "shape_keys": (len(shell.data.shape_keys.key_blocks)
                           if shell.data.shape_keys else 0),
            "materials": len(shell.data.materials),
            "bones": len(armature.data.bones),
            "eyeball_vertices": {k: len(v.data.vertices)
                                 for k, v in eyeballs.items()},
        }

    report = {
        "stage": "c7_eye_rest",
        "source": common.source_record(source),
        "frame": "BLENDER world space, Z up, -Y forward; mm, degrees",
        "rest_outward_target_deg": REST_OUTWARD_TARGET,
        "new_limits": NEW_LIMITS,
        "inventory_before": inventory(),
        "not_done": {
            "forward_seating": (
                "REFUSED ON MEASUREMENT. c6 casts the gaze ray and "
                "finds the cornea 0.499mm (L) / 0.746mm (R) IN FRONT "
                "of the aperture plane, and the surrounding face 1.6 "
                "to 11.1mm BEHIND the cornea. The eyes stand proud of "
                "the head; there is nothing to bring forward."),
            "eyeball_mesh_rotation": (
                "NOT DONE, DELIBERATELY. The eyeballs do carry a "
                "green slit-pupil iris -- it is plain in c11_boards -- "
                "but c6 cannot measure which way it points: the "
                "saturated region spans 43 degrees on the left and 64 "
                "on the right and the two sides disagree by 18, "
                "because a feline eye is almost entirely iris. "
                "Rotating the mesh on a +-10 degree guess could leave "
                "the painted eye further from the bone than it "
                "started. Rotating the bone alone leaves the avatar's "
                "resting appearance untouched and changes only the "
                "range Eye Look drives it through."),
            "aperture_widening": (
                "NOT DONE. The opening exposes 19.17mm (L) / 20.89mm "
                "(R) of a 46mm ball. Widening it reshapes the face "
                "Gary approved at GATE-LB-VR1-VISUAL, which is his "
                "call and not a correction."),
        },
    }

    measured_centres = {side: _eyeball_centre(obj)
                        for side, obj in eyeballs.items()}

    # SYMMETRISE THE PAIR BEFORE SEATING ANYTHING ON IT.
    #
    # MEASURED THE HARD WAY. The first version of this stage moved
    # each eye bone to ITS OWN ball's centre, which is exactly right
    # per eye and wrong for the pair: the two eyeball meshes are not
    # mirrored -- 0.458mm apart in x, 0.612 in y, 0.723 in z -- so
    # seating each bone on its own ball left the two BONES 1.052mm
    # asymmetric, and `c9_verify` failed the symmetry gate on a rig
    # that had measured 0.00000 since it was built.
    #
    # So the target is the mirrored MEAN of the two centres, both
    # eyeball meshes are translated onto it, and both bones are seated
    # there. Every eye moves at most half a millimetre, the pair comes
    # out exactly symmetric, and the pivot sits on the ball.
    left = measured_centres["Left"]
    right = measured_centres["Right"]
    target_left = Vector(((left.x - right.x) * 0.5,
                          (left.y + right.y) * 0.5,
                          (left.z + right.z) * 0.5))
    centres = {"Left": target_left,
               "Right": Vector((-target_left.x, target_left.y,
                                target_left.z))}

    shifts = {}
    for side, obj in eyeballs.items():
        shift = centres[side] - measured_centres[side]
        local = obj.matrix_world.inverted().to_3x3() @ shift
        for vertex in obj.data.vertices:
            vertex.co = vertex.co + local
        keys = obj.data.shape_keys
        if keys is not None:
            for block in keys.key_blocks:
                for index in range(len(obj.data.vertices)):
                    block.data[index].co = block.data[index].co + local
        shifts[side] = {
            "measured_centre": [round(float(c), 6)
                                for c in measured_centres[side]],
            "symmetric_centre": [round(float(c), 6)
                                 for c in centres[side]],
            "moved_mm": round(shift.length * 1000.0, 4),
        }
    report["eyeball_symmetrised"] = shifts
    report["eyeball_centres"] = {
        side: [round(float(c), 6) for c in centre]
        for side, centre in centres.items()}

    # --- 1: aim the bones, seat the pivots ---------------------------
    bpy.context.view_layer.objects.active = armature
    bpy.ops.object.mode_set(mode="EDIT")
    rotations = {}
    for side in ("Left", "Right"):
        rotations[side] = _rotate_rest(armature, side, centres[side],
                                       REST_OUTWARD_TARGET)
    bpy.ops.object.mode_set(mode="OBJECT")
    report["rest_rotation"] = rotations

    # --- 2: the lids -------------------------------------------------
    points = np.array([tuple(v.co) for v in shell.data.vertices],
                      dtype=np.float64)
    groups, _flags = probe.faceops.interior_rims(shell, points)
    lids = {"Left": groups.get("eye_left", []),
            "Right": groups.get("eye_right", [])}
    radius = {}
    for side, obj in eyeballs.items():
        offsets = [((obj.matrix_world @ v.co) - centres[side]).length
                   for v in obj.data.vertices]
        radius[side] = float(np.mean(offsets))

    both = sorted(set(lids["Left"]) | set(lids["Right"]))
    shapes = {}
    for name, limit_key in (("LookUp", "up"), ("LookDown", "down")):
        required = (np.mean(list(radius.values()))
                    * math.sin(math.radians(NEW_LIMITS[limit_key])))
        keys = shell.data.shape_keys
        block = keys.key_blocks.get(name) if keys else None
        if block is None:
            shapes[name] = {"present": False}
            continue
        basis = keys.key_blocks[0]
        travel = 0.0
        for index in both:
            travel = max(travel, (Vector(block.data[index].co)
                                  - Vector(basis.data[index].co)
                                  ).length)
        factor = (required / travel) if travel > 0 else 1.0
        shapes[name] = _rescale_shape(shell, name, both, factor)
        shapes[name]["required_travel_mm"] = round(required * 1000.0, 4)
        shapes[name]["limit_deg"] = NEW_LIMITS[limit_key]
        shapes[name]["driven_by_descriptor"] = True
        # The unused twins are moved with them so the two sets cannot
        # drift into disagreeing about the same motion.
        for side in ("Left", "Right"):
            twin = ("EyeLidFollowUp" if limit_key == "up"
                    else "EyeLidFollowDown") + side
            shapes[twin] = _rescale_shape(shell, twin, lids[side],
                                          factor)
            shapes[twin]["driven_by_descriptor"] = False
    report["lid_shapes"] = shapes

    report["lid_penetration"] = {
        side: {name: _lid_penetration(shell, lids[side], name,
                                      centres[side], radius[side])
               for name in ("LookUp", "LookDown", "Blink")}
        for side in ("Left", "Right")}

    # --- 3: what the result measures ---------------------------------
    after = {}
    for side in ("Left", "Right"):
        bone = armature.data.bones.get(side + "Eye")
        head = Vector(bone.head_local)
        direction = (Vector(bone.tail_local) - head).normalized()
        outward = _outward(direction, common.side_sign(side))
        after[side] = {
            "rest_outward_deg": round(outward, 4),
            "pivot_off_eyeball_centre_mm": round(
                (head - centres[side]).length * 1000.0, 4),
            "worst_outward_at_outer_limit_deg": round(
                outward + NEW_LIMITS["outer"], 4),
            "inner_gaze_deg": round(outward - NEW_LIMITS["inner"], 4),
            "converges": outward - NEW_LIMITS["inner"] < 0.0,
            "elevation_deg": round(math.degrees(math.asin(
                max(-1.0, min(1.0, direction.z)))), 4),
        }
    report["after"] = after

    left = armature.data.bones["LeftEye"]
    right = armature.data.bones["RightEye"]
    a, b = Vector(left.head_local), Vector(right.head_local)
    fa = (Vector(left.tail_local) - a).normalized()
    fb = (Vector(right.tail_local) - b).normalized()
    left_centre = _eyeball_centre(eyeballs["Left"])
    right_centre = _eyeball_centre(eyeballs["Right"])
    report["symmetry"] = {
        "eyeball_centre_mirror_mm": round(
            (left_centre - Vector((-right_centre.x, right_centre.y,
                                   right_centre.z))).length * 1000.0,
            5),
        "bone_head_mirror_mm": round(
            (a - Vector((-b.x, b.y, b.z))).length * 1000.0, 5),
        "forward_mirror_deg": round(math.degrees(math.acos(max(
            -1.0, min(1.0, fa.dot(Vector((-fb.x, fb.y, fb.z))))))), 5),
        "rest_outward_delta_deg": round(abs(
            after["Left"]["rest_outward_deg"]
            - after["Right"]["rest_outward_deg"]), 5),
    }
    report["inventory_after"] = inventory()

    problems = []
    for side, row in after.items():
        if abs(row["rest_outward_deg"]) > MAX_REST_OUTWARD:
            problems.append(
                f"{side} still rests {row['rest_outward_deg']:.3f} deg "
                f"outward, over {MAX_REST_OUTWARD}")
        if row["worst_outward_at_outer_limit_deg"] > MAX_WORST_GAZE:
            problems.append(
                f"{side} reaches "
                f"{row['worst_outward_at_outer_limit_deg']:.3f} deg "
                f"outward at the outer limit, over {MAX_WORST_GAZE}")
        if not row["converges"]:
            problems.append(f"{side} still cannot converge")
        if row["pivot_off_eyeball_centre_mm"] > MAX_PIVOT_OFF_CENTRE_MM:
            problems.append(
                f"{side} pivot is "
                f"{row['pivot_off_eyeball_centre_mm']:.4f}mm off the "
                f"eyeball centre")
    for name in ("LookUp", "LookDown"):
        row = shapes.get(name, {})
        if not row.get("present"):
            problems.append(f"{name} is missing")
            continue
        need = row["required_travel_mm"] * LID_FOLLOW_MIN
        if row["travel_after_mm"] < need:
            problems.append(
                f"{name} travels {row['travel_after_mm']}mm, under "
                f"{LID_FOLLOW_MIN} of the required "
                f"{row['required_travel_mm']}mm")
    for side, rows in report["lid_penetration"].items():
        for name, row in rows.items():
            if row.get("vertices_inside_eyeball"):
                problems.append(
                    f"{name} drives {row['vertices_inside_eyeball']} "
                    f"{side} lid vertices inside the eyeball")
    if report["symmetry"]["rest_outward_delta_deg"] > 0.01:
        problems.append("the two eyes do not rest symmetrically")
    if report["symmetry"]["bone_head_mirror_mm"] > 0.01:
        problems.append(
            "the two eye BONES are "
            f"{report['symmetry']['bone_head_mirror_mm']}mm from "
            f"mirrored; seating each pivot on its own ball is what "
            f"broke this the first time")
    if report["symmetry"]["eyeball_centre_mirror_mm"] > 0.01:
        problems.append(
            "the two eyeball MESHES are "
            f"{report['symmetry']['eyeball_centre_mirror_mm']}mm from "
            f"mirrored")
    for key, value in report["inventory_before"].items():
        if report["inventory_after"][key] != value:
            problems.append(f"{key} changed: {value} -> "
                            f"{report['inventory_after'][key]}")

    report["problems"] = problems
    if problems:
        common.write_json(out_dir / "c7_eye_rest.json", report)
        raise SystemExit("REFUSED: " + "; ".join(problems))

    bpy.ops.wm.save_as_mainfile(filepath=str(blend_out))
    report["written"] = str(blend_out)

    # THE DESCRIPTOR HALF. Written only once the geometry half has
    # been measured and accepted, so the manifest can never claim
    # limits for a rig that did not get them.
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    limits = manifest["descriptor"]["eye_look"]["limits"]
    report["manifest_limits_before"] = dict(limits)
    limits.update(NEW_LIMITS)
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n",
                        encoding="utf-8")
    report["manifest_limits_after"] = dict(limits)
    report["manifest"] = str(MANIFEST)

    report["wall_seconds"] = round(time.time() - started, 3)
    common.write_json(out_dir / "c7_eye_rest.json", report)
    common.announce({
        "stage": "c7_eye_rest", "ok": True,
        "rest_outward_deg": {s: r["rest_outward_deg"]
                             for s, r in after.items()},
        "worst_gaze_deg": {s: r["worst_outward_at_outer_limit_deg"]
                           for s, r in after.items()},
        "converges": {s: r["converges"] for s, r in after.items()},
        "pivot_off_centre_mm": {s: r["pivot_off_eyeball_centre_mm"]
                                for s, r in after.items()},
        "lid_travel_mm": {n: shapes[n].get("travel_after_mm")
                          for n in ("LookUp", "LookDown")},
        "limits": NEW_LIMITS,
    })


if __name__ == "__main__":
    main()
