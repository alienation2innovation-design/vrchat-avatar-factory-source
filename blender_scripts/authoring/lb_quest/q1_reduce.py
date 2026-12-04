"""Q1 -- reduce the body, and carry all 62 shape keys across.

THE PROBLEM THIS STAGE EXISTS TO SOLVE

Blender refuses to apply a Decimate modifier to a mesh that has shape
keys, and the body has 62 of them -- including all 15 `vrc.v_*` visemes
and every facial expression LB-FACE1 built. Deleting them to decimate
would produce a Quest avatar with a face that cannot move, which is not
a Quest avatar anybody wants to wear.

So the keys are rebuilt rather than preserved:

  1. every key's per-vertex DELTA from the basis is recorded, along
     with the basis geometry itself;
  2. the keys are cleared and the basis is decimated;
  3. each new vertex is located on the ORIGINAL surface, and its delta
     is barycentrically interpolated from the original triangle that
     contains it;
  4. the keys are written back onto the reduced mesh.

Collapse-decimation leaves vertices on or very near the original
surface, which is exactly the condition that makes step 3 accurate.
The stage measures the error it actually incurred rather than assuming
it is small -- see `shape_key_error` in the report.

WHAT IS NOT REDUCED: the eyes, teeth and tongue. Together they are
1,800 triangles out of 58,514 -- reducing them would buy almost nothing
and cost the two features a face is read by.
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

import bmesh  # noqa: E402
import bpy  # noqa: E402
from mathutils import Vector  # noqa: E402
from mathutils.bvhtree import BVHTree  # noqa: E402
from mathutils.geometry import barycentric_transform  # noqa: E402

from blender_scripts.authoring.lb_quest import common  # noqa: E402

#: Decimate works on FACES, and the relationship between a face ratio
#: and a triangle count is not exact on a mixed-topology mesh. Rather
#: than trust one guess, the stage converges on the budget.
MAX_PASSES = 6
CLOSE_ENOUGH = 0.005


def _snapshot(obj):
    """Basis geometry and every key's delta, before anything changes."""
    mesh = obj.data
    basis = [v.co.copy() for v in mesh.vertices]
    triangles = []
    mesh.calc_loop_triangles()
    for tri in mesh.loop_triangles:
        triangles.append(tuple(tri.vertices))

    keys = []
    if mesh.shape_keys is not None:
        blocks = mesh.shape_keys.key_blocks
        reference = blocks[0]
        for block in blocks:
            if block == reference:
                continue
            deltas = [block.data[i].co - reference.data[i].co
                      for i in range(len(mesh.vertices))]
            keys.append({
                "name": block.name,
                "value": block.value,
                "slider_min": block.slider_min,
                "slider_max": block.slider_max,
                "deltas": deltas,
            })
    return {"basis": basis, "triangles": triangles, "keys": keys,
            "reference_name": (mesh.shape_keys.key_blocks[0].name
                               if mesh.shape_keys else "Basis")}


def _decimate_to(obj, target_triangles: int, protect_group=None,
                 use_symmetry: bool = False,
                 symmetry_axis: str = "X") -> dict:
    """Collapse-decimate until the triangle budget is met.

    `protect_group` names a vertex group whose weight says how much a
    vertex must SURVIVE. That is the inverted sense of Blender's own
    argument -- measured, `vertex_group` alone names what collapses
    hardest -- so `invert_vertex_group` is set here rather than left
    to the caller to remember. See `common.build_protect_group`.

    The two options exist because their absence is the measured
    difference between the source mesh and the shipped one: without a
    protect group the hands lose 5.8x their vertices while the torso
    loses 4x, and without symmetry the two hands are free to collapse
    differently -- which is how a defect present on both hands
    surfaced as a spike on only the left.
    """
    passes = []
    options = {"protect_group": protect_group,
               "use_symmetry": bool(use_symmetry),
               "symmetry_axis": symmetry_axis if use_symmetry else None}
    if protect_group is not None \
            and obj.vertex_groups.get(protect_group) is None:
        raise SystemExit(
            f"{obj.name} has no vertex group {protect_group!r} to "
            f"protect; build it before decimating")
    for attempt in range(MAX_PASSES):
        current = common.triangle_count(obj)
        if current <= target_triangles:
            break
        ratio = target_triangles / float(current)
        # Never let one pass ask for more than it can sanely deliver;
        # a ratio this small in a single step is where collapse starts
        # producing spikes.
        ratio = max(ratio, 0.05)
        modifier = obj.modifiers.new(name="quest_decimate",
                                     type="DECIMATE")
        modifier.decimate_type = "COLLAPSE"
        modifier.ratio = ratio
        modifier.use_collapse_triangulate = True
        if protect_group is not None:
            modifier.vertex_group = protect_group
            modifier.invert_vertex_group = True
            modifier.vertex_group_factor = 1.0
        if use_symmetry:
            modifier.use_symmetry = True
            modifier.symmetry_axis = symmetry_axis
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.modifier_apply(modifier=modifier.name)
        after = common.triangle_count(obj)
        passes.append({"pass": attempt + 1, "ratio": round(ratio, 6),
                       "before": current, "after": after})
        if abs(after - target_triangles) / target_triangles < CLOSE_ENOUGH:
            break
    return {"passes": passes, "options": options,
            "final_triangles": common.triangle_count(obj)}


def _decimate_region_to(obj, protect_group, bone_names,
                        target_region: int) -> dict:
    """Reduce ONE region to its own budget, leaving the rest alone.

    WHY THIS EXISTS, MEASURED. `_decimate_to` with a protect group is
    all-or-nothing: `q11_protect_probe` swept the protect weight from
    0.25 to 1.0 and every value gave the identical result, because the
    region is 9.5% of the mesh and even a small cost penalty makes
    every edge outside it cheaper. Fully protected, the hands and eyes
    took 5,396 of the Good tier's 9,148 triangles -- 59% of the avatar
    for two hands and two eyes, leaving 3,752 for the head, torso,
    legs and tail against a baseline 8,350.

    So the region is given a BUDGET instead of a veto. The group is
    used the other way up here -- not inverted, so the collapse is
    concentrated INSIDE it -- with a whole-mesh ratio chosen to remove
    exactly the surplus. Afterwards `_decimate_to` protects what is
    left, and the two together put a measured number of triangles in
    the hands rather than all of them or none.
    """
    before = common.measure_region(obj, bone_names)
    row = {"region_before": before, "region_target": target_region,
           "passes": []}
    if target_region >= before:
        row["region_after"] = before
        row["skipped"] = "the region is already inside its budget"
        return row

    for attempt in range(MAX_PASSES):
        current_region = common.measure_region(obj, bone_names)
        if current_region <= target_region:
            break
        total = common.triangle_count(obj)
        surplus = current_region - target_region
        ratio = max(0.05, (total - surplus) / float(total))
        common.build_protect_group(obj, bone_names, strength=1.0)
        modifier = obj.modifiers.new(name="quest_region_decimate",
                                     type="DECIMATE")
        modifier.decimate_type = "COLLAPSE"
        modifier.ratio = ratio
        modifier.use_collapse_triangulate = True
        modifier.vertex_group = protect_group
        # NOT inverted: here the group names what should collapse.
        modifier.invert_vertex_group = False
        modifier.vertex_group_factor = 1.0
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.modifier_apply(modifier=modifier.name)
        common.strip_protect_group(obj)
        after_region = common.measure_region(obj, bone_names)
        row["passes"].append({
            "pass": attempt + 1, "ratio": round(ratio, 6),
            "mesh_before": total, "mesh_after": common.triangle_count(obj),
            "region_before": current_region, "region_after": after_region})
        if after_region >= current_region:
            row["stalled"] = ("the collapse stopped removing region "
                              "triangles; the budget below this is "
                              "not reachable by collapse")
            break
    row["region_after"] = common.measure_region(obj, bone_names)
    return row


def _rebuild_keys(obj, snap) -> dict:
    """Project every recorded delta onto the reduced mesh."""
    basis = snap["basis"]
    triangles = snap["triangles"]
    if not snap["keys"]:
        return {"rebuilt": 0}

    tree = BVHTree.FromPolygons(
        [tuple(co) for co in basis], triangles, all_triangles=True)

    mesh = obj.data
    reduced = [v.co.copy() for v in mesh.vertices]

    # One nearest-surface lookup per reduced vertex, reused by every
    # key. Doing it per key would repeat 61 identical searches.
    mapping = []
    distances = []
    for co in reduced:
        location, _normal, index, distance = tree.find_nearest(co)
        if index is None:
            mapping.append(None)
            distances.append(None)
            continue
        mapping.append((index, location.copy()))
        distances.append(distance)

    obj.shape_key_add(name=snap["reference_name"], from_mix=False)
    rebuilt = 0
    worst = 0.0
    for key in snap["keys"]:
        block = obj.shape_key_add(name=key["name"], from_mix=False)
        block.value = key["value"]
        block.slider_min = key["slider_min"]
        block.slider_max = key["slider_max"]
        deltas = key["deltas"]
        for i, entry in enumerate(mapping):
            if entry is None:
                continue
            index, location = entry
            a, b, c = triangles[index]
            delta = barycentric_transform(
                location, basis[a], basis[b], basis[c],
                deltas[a], deltas[b], deltas[c])
            block.data[i].co = reduced[i] + delta
            worst = max(worst, delta.length)
        rebuilt += 1

    clean = [d for d in distances if d is not None]
    return {
        "rebuilt": rebuilt,
        "unmapped_vertices": sum(1 for m in mapping if m is None),
        "surface_distance_mm": {
            "max": round(max(clean) * 1000.0, 4) if clean else None,
            "mean": round(sum(clean) / len(clean) * 1000.0, 4)
            if clean else None,
        },
        "largest_delta_mm": round(worst * 1000.0, 4),
    }


def main() -> None:
    started = time.time()
    job = common.job_from_argv()
    out_dir = Path(job["out_dir"])
    common.guard_output(out_dir / "q1_reduce.blend")

    tier = common.budget(job.get("tier", common.TARGET_TIER))
    objects = common.open_face()
    body = objects[common.SHELL]

    protected = [objects[n] for n in
                 (common.EYE_L, common.EYE_R, common.TEETH_UP,
                  common.TEETH_LO, common.TONGUE)]
    protected_triangles = sum(common.triangle_count(o) for o in protected)

    allowance = int(tier["triangles"] * common.TRIANGLE_SAFETY)
    body_target = allowance - protected_triangles
    if body_target < 1000:
        raise SystemExit(
            f"the protected meshes alone are {protected_triangles} "
            f"triangles against a {allowance} allowance")

    before = common.triangle_count(body)
    snap = _snapshot(body)

    bpy.ops.object.select_all(action="DESELECT")
    body.select_set(True)
    bpy.context.view_layer.objects.active = body
    body.shape_key_clear()

    # WHAT COLLAPSE IS NOT ALLOWED TO FLATTEN. Without this the digits
    # came out at 344 triangles against the source's 1,890, and the
    # two hands came out DIFFERENT -- which is how a defect present on
    # both surfaced as a spike on one. See `common.protect_bone_names`
    # for the measurement that chose the digits over the whole hand.
    protect_bones = common.protect_bone_names()
    region_before = common.measure_region(body, protect_bones)
    crotch = common.crotch_vertices(body)
    group = common.build_protect_group(body, protect_bones,
                                       extra_indices=crotch)
    decimation = _decimate_to(body, body_target,
                              protect_group=common.PROTECT_GROUP)
    # The instrument comes off before anything else reads the mesh: a
    # `quest_protect` weight outranks every finger bone, so leaving it
    # on would erase the digit labels every downstream forensic uses,
    # and would export as a 60th vertex group.
    common.strip_protect_group(body)
    keys = _rebuild_keys(body, snap)

    region_after = common.measure_region(body, protect_bones)
    after = common.triangle_count(body)
    total = after + protected_triangles

    blend_out = common.guard_output(out_dir / "q1_reduce.blend")
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_out),
                                compress=False)

    payload = {
        "stage": "q1_reduce",
        "source_blend": str(common.FACE_BLEND),
        "target_tier": job.get("tier", common.TARGET_TIER),
        "triangle_allowance": allowance,
        "protected": {
            "objects": [o.name for o in protected],
            "triangles": protected_triangles,
            "why": "1,800 triangles of eyes, teeth and tongue; "
                   "reducing them buys almost nothing and costs the "
                   "features a face is read by",
        },
        "protect_region": {
            "bones": sorted(protect_bones),
            "crotch_vertices": len(crotch),
            "group": group,
            "triangles_before": region_before,
            "triangles_after": region_after,
            "kept_fraction": (round(region_after / region_before, 6)
                              if region_before else None),
            "group_removed": common.PROTECT_GROUP not in
                             {g.name for g in body.vertex_groups},
        },
        "body": {
            "object": body.name,
            "target_triangles": body_target,
            "before": before,
            "after": after,
            "kept_fraction": round(after / before, 6),
            "decimation": decimation,
        },
        "shape_keys": keys,
        "shape_key_count": (len(body.data.shape_keys.key_blocks)
                            if body.data.shape_keys else 0),
        "vertex_groups": len(body.vertex_groups),
        "totals": {"triangles": total},
        "within_triangle_budget": total <= tier["triangles"],
        "blend": str(blend_out),
        "wall_seconds": round(time.time() - started, 3),
    }
    common.write_json(out_dir / "q1_reduce.json", payload)
    common.announce({"stage": "q1_reduce", "ok": True,
                     "body_before": before, "body_after": after,
                     "total_triangles": total,
                     "protect_region": payload["protect_region"][
                         "triangles_after"],
                     "protect_region_before": region_before,
                     "shape_keys": payload["shape_key_count"],
                     "within_budget": payload["within_triangle_budget"]})


if __name__ == "__main__":
    main()
