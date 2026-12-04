"""F2 -- validate every shape, every pair, and every combination.

Four things this measures that a look at a render cannot:

  CONTAINMENT   every delta must stay inside the head and neck regions.
                A facial shape that moves a shoulder is a bug that will
                only show up in game.
  SYMMETRY      each Left shape mirrored must equal its Right shape,
                vertex for vertex through a mirror map. "Looks
                symmetric" is not a measurement.
  CLEARANCE     teeth and tongue tested against the EXTERIOR surface
                only. Testing against the whole shell is meaningless
                once the mouth is open, because the cavity walls' own
                normals point into the void.
  NORMAL FLIP   faces whose normal reverses against rest. That is what
                lip inversion and corner tearing actually are.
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
from mathutils import Vector  # noqa: E402
from mathutils.bvhtree import BVHTree  # noqa: E402

from blender_scripts.authoring.lb_face import (common, faceops,  # noqa: E402
                                               shapelib)

PAIR_SUFFIXES = ("Left", "Right")

#: What each eye shape must DO to the lid aperture, and by at least how
#: many millimetres. Without this the sign of a lid rotation is
#: unchecked, and it was wrong: EyeWide narrowed the eye by 5.75 mm and
#: EyeSquint widened it by 3.12 mm, which no renders caught because a
#: narrower eye is still a plausible-looking eye.
APERTURE_EXPECTED = {
    "EyeClosed": ("close", 8.0),
    "EyeWide": ("open", 2.0),
    "EyeSquint": ("close", 1.0),
    "EyeLidFollowUp": ("open", 0.3),
    "EyeLidFollowDown": ("close", 0.3),
}


def shape_deltas(obj):
    keys = obj.data.shape_keys
    if keys is None:
        return {}, None
    basis = np.empty(len(obj.data.vertices) * 3, dtype=np.float64)
    keys.key_blocks[0].data.foreach_get("co", basis)
    basis = basis.reshape(-1, 3)
    out = {}
    for block in keys.key_blocks[1:]:
        coords = np.empty(len(obj.data.vertices) * 3, dtype=np.float64)
        block.data.foreach_get("co", coords)
        out[block.name] = coords.reshape(-1, 3) - basis
    return out, basis


def mirror_map(points):
    """For each vertex, the index of its mirror across x = 0."""
    import mathutils

    tree = mathutils.kdtree.KDTree(len(points))
    for index, point in enumerate(points):
        tree.insert(mathutils.Vector(point), index)
    tree.balance()
    mapping = np.arange(len(points))
    distance = np.zeros(len(points))
    for index, point in enumerate(points):
        mirrored = mathutils.Vector((-point[0], point[1], point[2]))
        _, near, gap = tree.find(mirrored)
        mapping[index] = near
        distance[index] = gap
    return mapping, distance


def exterior_bvh(obj, coords):
    mesh = obj.data
    attribute = mesh.attributes.get("lb_interior")
    flags = np.zeros(len(mesh.polygons), dtype=np.int32)
    if attribute is not None:
        attribute.data.foreach_get("value", flags)
    verts = [Vector([float(v) for v in c]) for c in coords]
    polys = [tuple(p.vertices) for index, p in enumerate(mesh.polygons)
             if not flags[index]]
    return BVHTree.FromPolygons(verts, polys, all_triangles=False,
                                epsilon=0.0)


def face_normals(coords, triangles):
    a = coords[triangles[:, 0]]
    b = coords[triangles[:, 1]]
    c = coords[triangles[:, 2]]
    normal = np.cross(b - a, c - a)
    length = np.linalg.norm(normal, axis=1)
    good = length > 1e-12
    normal[good] = normal[good] / length[good][:, None]
    return normal, good


def locate_flips(basis, coords, triangles, rest_normal, valid, rims,
                 interior_face):
    """WHERE the reversed faces are, and how much surface they cover.

    A count on its own cannot tell a folding eyelid crease -- which is
    what closing an eye physically is -- from a lip turning inside out,
    which is the defect the brief forbids. This reports the nearest
    named rim to each reversed face and the area they cover, so the two
    can be told apart.
    """
    normal, _ = face_normals(coords, triangles)
    flipped = np.zeros(len(triangles), dtype=bool)
    flipped[valid] = (normal * rest_normal).sum(axis=1)[valid] < 0
    if not flipped.any():
        return None
    a, b, c = (coords[triangles[:, i]] for i in range(3))
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    centre = (a + b + c) / 3.0
    hit = centre[flipped]
    label = {}
    best = np.full(len(hit), np.inf)
    which = np.full(len(hit), -1)
    for index, (name, group) in enumerate(rims.items()):
        seeds = basis[group]
        gap = np.linalg.norm(hit[:, None, :] - seeds[None, :, :],
                             axis=2).min(axis=1)
        closer = gap < best
        best[closer] = gap[closer]
        which[closer] = index
        label[index] = name
    near = {}
    for index, name in label.items():
        count = int((which == index).sum())
        if count:
            near[name] = {
                "faces": count,
                "median_distance_mm": round(float(np.median(
                    best[which == index]) * 1000), 2)}
    return {
        "faces": int(flipped.sum()),
        "area_mm2": round(float(area[flipped].sum() * 1e6), 2),
        "area_pct_of_shell": round(float(area[flipped].sum()
                                         / area.sum() * 100), 4),
        "interior_faces": int(interior_face[flipped].sum()),
        "nearest_rim": near,
    }


def aperture_targets(shell, basis, rims):
    """The centre-line vertices of each eyelid opening.

    Only the centre third: the corners of an eye never open, so
    including them washes the measurement out.
    """
    targets = {}
    for side, key in (("Left", "eye_left"), ("Right", "eye_right")):
        indices = rims[key]
        centre, _ = faceops.rim_frame(basis, indices)
        upper, lower = faceops.split_rim(basis, indices,
                                         float(centre[2]))
        span = float(np.abs(basis[indices][:, 0] - centre[0]).max())
        near_upper = [i for i in upper
                      if abs(basis[i][0] - centre[0]) < 0.35 * span]
        near_lower = [i for i in lower
                      if abs(basis[i][0] - centre[0]) < 0.35 * span]
        targets[side] = (near_upper or upper, near_lower or lower)
    del shell
    return targets


def aperture(coords, targets, side):
    upper, lower = targets[side]
    return float((coords[upper][:, 2].mean()
                  - coords[lower][:, 2].mean()) * 1000)


def evaluate(obj):
    depsgraph = bpy.context.evaluated_depsgraph_get()
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    count = len(mesh.vertices)
    flat = np.empty(count * 3, dtype=np.float64)
    mesh.vertices.foreach_get("co", flat)
    coords = flat.reshape(count, 3)
    matrix = np.array(evaluated.matrix_world, dtype=np.float64)
    coords = coords @ matrix[:3, :3].T + matrix[:3, 3]
    evaluated.to_mesh_clear()
    return coords


def set_values(objects, values):
    for obj in objects.values():
        keys = obj.data.shape_keys
        if keys is None:
            continue
        for block in keys.key_blocks[1:]:
            block.value = float(values.get(block.name, 0.0))
    bpy.context.view_layer.update()


def clearance(shell, objects, label):
    coords = evaluate(shell)
    bvh = exterior_bvh(shell, coords)
    rows = {}
    for name in (common.TEETH_UP, common.TEETH_LO, common.TONGUE):
        obj = objects[name]
        points = evaluate(obj)
        outside, worst = 0, -1e9
        for point in points:
            location, normal, _, _ = bvh.find_nearest(
                Vector([float(v) for v in point]))
            if location is None:
                continue
            signed = float(np.dot(np.array(point) - np.array(location),
                                  np.array(normal)))
            if signed > 0:
                outside += 1
            worst = max(worst, signed)
        rows[name] = {"points": len(points), "protruding": outside,
                      "max_protrusion_mm": round(worst * 1000, 3),
                      "clear": outside == 0}
    return {"pose": label, "parts": rows}


def main():
    job = common.job_from_argv()
    out_dir = Path(job["out_dir"])
    started = time.time()

    common.open_stage(out_dir / "stages" / "f1_shapes.blend")
    objects = {name: bpy.data.objects[name] for name in common.MESH_ORDER}
    shell = objects[common.SHELL]
    rig = bpy.data.objects[common.ARMATURE]
    report = {"stage": "f2_qa", "frozen": common.frozen_manifests()}

    region = common.get_int_attribute(shell, "lb_region")
    allowed = np.isin(region, [common.REGION_ID[r]
                               for r in shapelib.FACE_REGIONS])
    deltas, basis = shape_deltas(shell)
    report["shell_shape_count"] = len(deltas)

    shell.data.calc_loop_triangles()
    count = len(shell.data.loop_triangles)
    triangles = np.empty(count * 3, dtype=np.int32)
    shell.data.loop_triangles.foreach_get("vertices", triangles)
    triangles = triangles.reshape(count, 3)
    rest_normal, valid = face_normals(basis, triangles)

    rims, interior_flags = faceops.interior_rims(shell, basis)
    interior_face = np.zeros(len(triangles), dtype=bool)
    triangle_poly = np.empty(count, dtype=np.int32)
    shell.data.loop_triangles.foreach_get("polygon_index", triangle_poly)
    interior_face = interior_flags[triangle_poly].astype(bool)

    # --- every shape, individually -----------------------------------------
    per_shape = {}
    for name, delta in deltas.items():
        magnitude = np.linalg.norm(delta, axis=1)
        moved = magnitude > 1e-7
        outside = int((moved & ~allowed).sum())
        coords = basis + delta
        normal, _ = face_normals(coords, triangles)
        flipped = int(((normal * rest_normal).sum(axis=1)[valid] < 0).sum())
        per_shape[name] = {
            "vertices_moved": int(moved.sum()),
            "max_delta_mm": round(float(magnitude.max() * 1000), 4),
            "mean_delta_mm": round(float(magnitude[moved].mean() * 1000), 4)
            if moved.any() else 0.0,
            "moved_outside_face_region": outside,
            "contained": outside == 0,
            "normal_flips": flipped,
            "is_zero": bool(magnitude.max() < 1e-9),
        }
        if flipped:
            per_shape[name]["flip_detail"] = locate_flips(
                basis, coords, triangles, rest_normal, valid, rims,
                interior_face)
    report["per_shape"] = per_shape
    report["zero_shapes"] = [n for n, r in per_shape.items() if r["is_zero"]]
    report["uncontained_shapes"] = [n for n, r in per_shape.items()
                                    if not r["contained"]]
    report["shapes_with_normal_flips"] = {
        n: r["normal_flips"] for n, r in per_shape.items()
        if r["normal_flips"] > 0}
    report["flip_area_worst_pct"] = round(max(
        (r["flip_detail"]["area_pct_of_shell"] for r in per_shape.values()
         if r.get("flip_detail")), default=0.0), 4)

    # --- eyelid aperture, and the DIRECTION each shape moves it -------
    rims, _ = faceops.interior_rims(shell, basis)
    targets = aperture_targets(shell, basis, rims)
    rest_aperture = {side: aperture(basis, targets, side)
                     for side in PAIR_SUFFIXES}
    aperture_rows, aperture_failures = {}, []
    for stem, (want, least) in APERTURE_EXPECTED.items():
        for side in PAIR_SUFFIXES:
            name = f"{stem}{side}"
            if name not in deltas:
                continue
            change = (aperture(basis + deltas[name], targets, side)
                      - rest_aperture[side])
            ok = (change >= least) if want == "open" else \
                 (change <= -least)
            aperture_rows[name] = {
                "rest_mm": round(rest_aperture[side], 3),
                "change_mm": round(change, 3),
                "must": want, "at_least_mm": least, "ok": ok}
            if not ok:
                aperture_failures.append(name)
    report["eyelid_aperture"] = {
        "rest_mm": {k: round(v, 3) for k, v in rest_aperture.items()},
        "per_shape": aperture_rows,
        "failures": aperture_failures,
        "why": "the sign of a lid rotation is not visible in a still: a "
               "narrowed eye is still a plausible eye. This asserts the "
               "direction against the rest aperture instead.",
    }

    # --- symmetry -----------------------------------------------------------
    mapping, mirror_gap = mirror_map(basis)
    report["mirror_map"] = {
        "max_pair_gap_mm": round(float(mirror_gap.max() * 1000), 3),
        "mean_pair_gap_mm": round(float(mirror_gap.mean() * 1000), 4),
        "note": "the retopology is not bit-symmetric, so a mirrored "
                "vertex is the NEAREST vertex to the mirrored position; "
                "the residual below is measured against that map",
    }
    # Only vertices with a GENUINE mirror partner are compared. The
    # retopology is not bit-symmetric -- its nearest-mirror map is 4.2 mm
    # out on average and 37 mm out at worst -- so a residual measured
    # over every vertex measures the map, not the shape.
    reliable = mirror_gap < 0.002
    report["mirror_map"]["reliable_vertices"] = int(reliable.sum())
    report["mirror_map"]["reliable_pct"] = round(
        float(reliable.mean() * 100), 2)

    pairs = {}
    for name in sorted(deltas):
        if not name.endswith("Left"):
            continue
        other = name[:-4] + "Right"
        if other not in deltas:
            continue
        left = deltas[name]
        right = deltas[other][mapping]
        right = right * np.array([-1.0, 1.0, 1.0])
        residual = np.linalg.norm(left - right, axis=1)[reliable]
        pairs[name] = {
            "against": other,
            "max_residual_mm": round(float(residual.max() * 1000), 4),
            "mean_residual_mm": round(float(residual.mean() * 1000), 5),
            "compared_vertices": int(reliable.sum()),
        }
    report["symmetry_pairs"] = pairs
    report["symmetry_worst_mm"] = round(
        max((p["max_residual_mm"] for p in pairs.values()), default=0.0), 4)

    # --- eyelid seating ------------------------------------------------------
    seating = {}
    for side, bone_name in (("Left", "LeftEye"), ("Right", "RightEye")):
        bone = rig.data.bones[bone_name]
        centre = np.array(rig.matrix_world @ bone.head_local)
        eye = objects[common.EYE_L if side == "Left" else common.EYE_R]
        eye_points = common.verts_array(eye)
        radius = float(np.linalg.norm(eye_points - centre, axis=1).mean())
        closed = basis + deltas[f"EyeClosed{side}"]
        moved = np.linalg.norm(deltas[f"EyeClosed{side}"], axis=1) > 1e-6
        distance = np.linalg.norm(closed[moved] - centre, axis=1)
        seating[side] = {
            "eyeball_radius_mm": round(radius * 1000, 3),
            "lid_min_radius_mm": round(float(distance.min() * 1000), 3),
            "lid_max_radius_mm": round(float(distance.max() * 1000), 3),
            "clearance_min_mm": round(float((distance.min() - radius)
                                            * 1000), 3),
            "seated": bool(distance.min() >= radius - 0.0002),
        }
    report["eyelid_seating"] = seating

    # --- eye bone axes ---
    axes = {}
    for side, bone_name in (("Left", "LeftEye"), ("Right", "RightEye")):
        bone = rig.data.bones[bone_name]
        matrix = np.array(bone.matrix_local)
        head = np.array(rig.matrix_world @ bone.head_local)
        tail = np.array(rig.matrix_world @ bone.tail_local)
        forward = tail - head
        forward = forward / np.linalg.norm(forward)
        axes[side] = {
            "bone": bone_name,
            "head": [round(float(v), 6) for v in head],
            "forward_world": [round(float(v), 6) for v in forward],
            "local_x": [round(float(v), 6) for v in matrix[:3, 0]],
            "local_y_is_bone_direction": [round(float(v), 6)
                                          for v in matrix[:3, 1]],
            "local_z": [round(float(v), 6) for v in matrix[:3, 2]],
            "length_mm": round(float(bone.length) * 1000, 3),
            "parent": bone.parent.name if bone.parent else None,
        }
    report["eye_bone_axes"] = axes

    # --- posed eye rotation, measured ---
    import math
    gaze = {}
    # THE VERTICAL SIGN IS THE OTHER WAY ROUND. The bone's local Y is
    # its direction and its local Z is world up, so a POSITIVE rotation
    # about local X swings the forward axis toward up. Labelled the
    # intuitive way round, this probe reported look_up moving the iris
    # 0.326 DOWN in world Z and look_down moving it 0.292 up.
    for label, axis, degrees in (("look_up", "X", 18.0),
                                 ("look_down", "X", -18.0),
                                 ("look_left", "Z", 22.0),
                                 ("look_right", "Z", -22.0)):
        for bone in rig.pose.bones:
            bone.rotation_mode = "XYZ"
            bone.rotation_euler = (0.0, 0.0, 0.0)
        for bone_name in ("LeftEye", "RightEye"):
            bone = rig.pose.bones[bone_name]
            euler = [0.0, 0.0, 0.0]
            euler["XYZ".index(axis)] = math.radians(degrees)
            bone.rotation_euler = euler
        bpy.context.view_layer.update()
        row = {}
        for side, name in (("Left", common.EYE_L), ("Right", common.EYE_R)):
            eye = objects[name]
            posed = evaluate(eye)
            centre = np.array(rig.matrix_world
                              @ rig.data.bones[f"{side}Eye"].head_local)
            rest = common.verts_array(eye)
            index = int(np.argmax((rest - centre)
                                  @ (np.array(axes[side]["forward_world"]))))
            before = rest[index] - centre
            after = posed[index] - centre
            before = before / np.linalg.norm(before)
            after = after / np.linalg.norm(after)
            row[side] = {
                "iris_swing_deg": round(float(math.degrees(math.acos(
                    np.clip(np.dot(before, after), -1.0, 1.0)))), 3),
                "direction_after": [round(float(v), 4) for v in after],
            }
        gaze[label] = {"axis": axis, "degrees": degrees, "eyes": row}
    for bone in rig.pose.bones:
        bone.rotation_euler = (0.0, 0.0, 0.0)
    bpy.context.view_layer.update()
    report["gaze_probe"] = gaze

    # --- combinations ---
    combos = {}
    set_values(objects, {})
    combos["rest"] = clearance(shell, objects, "rest")
    for name, recipe in shapelib.COMBINATIONS.items():
        set_values(objects, recipe)
        result = clearance(shell, objects, name)
        coords = evaluate(shell)
        normal, _ = face_normals(coords, triangles)
        result["normal_flips"] = int(
            ((normal * rest_normal).sum(axis=1)[valid] < 0).sum())
        magnitude = np.linalg.norm(coords - basis, axis=1)
        result["max_delta_mm"] = round(float(magnitude.max() * 1000), 3)
        result["moved_outside_face_region"] = int(
            ((magnitude > 1e-7) & ~allowed).sum())
        combos[name] = result
    set_values(objects, {})

    for name in list(shapelib.VISEMES) + list(shapelib.EXPRESSIONS):
        key = f"vrc.v_{name}" if name in shapelib.VISEMES else name
        set_values(objects, {key: 1.0})
        combos[key] = clearance(shell, objects, key)
    set_values(objects, {})

    report["combinations"] = combos
    # TH is allowed a visible tongue tip: "tongue between the teeth" is
    # the phoneme, so a small protrusion there is the shape working, not
    # failing. Everything else must be clear.
    allowances = {("vrc.v_th", common.TONGUE): 2.0}
    report["clearance_allowances"] = {
        f"{pose}/{part}": {"max_protrusion_mm": limit,
                           "why": "the tongue tip between the teeth is "
                                  "what TH is"}
        for (pose, part), limit in allowances.items()}
    report["clearance_failures"] = [
        {"pose": row["pose"], "part": part, **stats}
        for row in combos.values()
        for part, stats in row["parts"].items()
        if not stats["clear"]
        and stats["max_protrusion_mm"] > allowances.get(
            (row["pose"], part), 0.0)]

    # --- counts unchanged ---
    report["counts"] = {
        "objects": len(objects) + 1,
        "mesh_objects": len(objects),
        "triangles": sum(common.triangle_count(o) for o in objects.values()),
        "vertices": sum(len(o.data.vertices) for o in objects.values()),
        "materials": sorted({m.name for o in objects.values()
                             for m in o.data.materials if m}),
        "shape_keys": {name: (len(o.data.shape_keys.key_blocks) - 1
                              if o.data.shape_keys else 0)
                       for name, o in objects.items()},
        "armature_bones": len(rig.data.bones),
    }

    report["wall_seconds"] = round(time.time() - started, 1)
    common.write_json(out_dir / "f2_qa.json", report)
    common.announce({"stage": "f2_qa", "ok": True,
                     "shapes": len(deltas),
                     "uncontained": report["uncontained_shapes"],
                     "zero": report["zero_shapes"],
                     "symmetry_worst_mm": report["symmetry_worst_mm"],
                     "clearance_failures": len(report["clearance_failures"]),
                     "aperture_failures": aperture_failures})


if __name__ == "__main__":
    main()
