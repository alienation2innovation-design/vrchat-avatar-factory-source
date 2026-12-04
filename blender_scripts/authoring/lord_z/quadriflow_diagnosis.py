"""Why does QuadriFlow decline this head? One bounded fault-localisation.

AUTHORS NOTHING. Every mesh this stage makes is disposable and is deleted
before the next one; no production geometry is written, no .blend is
saved, and the isolated head is rebuilt from the approved GLB each run.

THE CLAIM THIS EXISTS TO RETIRE: "one shell, zero boundary edges, zero
non-manifold edges, therefore the input is not defective." Those three
numbers are a tiny slice of what a mesh can be wrong about, and I used
them to rule out the input and then went looking elsewhere. This stage
measures the rest of it.

FOUR PARTS, in order, and each answers a different question:

  1. CONTROLS AT THE HEAD'S OWN SCALE. A 768-face cube proves the
     operator can run and nothing else. A closed 60k sphere, a noisy
     organic 60k sphere and a closed 220k sphere -- at the head's
     transform, scale and target face count -- separate "this operator
     cannot do 220,000 faces" from "this operator cannot do THIS head".

  2. THE FULL CENSUS of the exact rejected head, before anything touches
     it: degenerate faces and edges, duplicates, loose geometry, ngons,
     winding, non-finite coordinates, edge-length and aspect-ratio
     percentiles, self-intersections, transforms, custom data layers,
     and what `Mesh.validate` finds on a throwaway copy.

  3. ONE VARIABLE PER VARIANT, each from the same immutable isolated
     head, none stacked. The first single-variable variant that succeeds
     names the failure class. Stacking fixes is how a cause stays
     unknown while the symptom disappears.

  4. SPATIAL BISECTION, only if every single-variable variant fails:
     skull/face, each ear, muzzle/mouth, rear skull, each capped and
     disposable. One region cancelling alone localises the fault to
     geometry that can then be named.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from blender_scripts.authoring.lord_z import common
from blender_scripts.authoring.lord_z import retopo_head

RECEIPT_SCHEMA = "af-quadriflow-diagnosis/1"
INSTRUMENT = "quadriflow_diagnosis"
INSTRUMENT_VERSION = "1"

#: The same ask the head gets, so a control is comparable to it.
TARGET_FACES = (retopo_head.HEAD_TRIANGLE_TARGET
                - retopo_head.FUNCTIONAL_TRIANGLE_RESERVE) // 2

#: A face below this is degenerate in anything but name. 1e-12 m^2 is a
#: square a micron on a side.
NEAR_ZERO_AREA_M2 = 1e-12
NEAR_ZERO_EDGE_M = 1e-9

#: Percentiles reported for edge length and triangle aspect ratio. A mean
#: hides exactly the tail that breaks a remesher.
PERCENTILES = (1, 5, 50, 95, 99, 99.9)

#: Self-intersection is O(n log n) through a BVH but the PAIR LIST can be
#: enormous; only the count and a sample are kept.
SELF_INTERSECTION_SAMPLE = 20


# --- resources -----------------------------------------------------------

def peak_memory_mb():
    """Windows peak working set, or None. Never invented."""
    try:
        import ctypes
        from ctypes import wintypes

        class COUNTERS(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD),
                        ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t)]

        counters = COUNTERS()
        counters.cb = ctypes.sizeof(COUNTERS)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        # psapi.dll is not always the right door; modern Windows exports
        # the same call from kernel32 as K32GetProcessMemoryInfo, and the
        # first run reported None for every row because only one was
        # tried.
        call = None
        for library, name in ((ctypes.windll.kernel32,
                               "K32GetProcessMemoryInfo"),
                              (ctypes.windll.psapi, "GetProcessMemoryInfo")):
            call = getattr(library, name, None)
            if call is not None:
                break
        if call is None or not call(handle, ctypes.byref(counters),
                                    counters.cb):
            return None
        return round(counters.PeakWorkingSetSize / (1024.0 * 1024.0), 1)
    except Exception:
        return None


# --- the census ----------------------------------------------------------

def _percentiles(values):
    if not values:
        return {}
    arr = np.asarray(values, dtype=np.float64)
    return {f"p{p}": round(float(np.percentile(arr, p)), 9)
            for p in PERCENTILES}


def census(obj, *, label="mesh", self_intersect=True) -> dict:
    """Everything this module knows how to be wrong about a mesh."""
    import bmesh
    from mathutils.bvhtree import BVHTree

    mesh = bmesh.new()
    mesh.from_mesh(obj.data)
    mesh.verts.ensure_lookup_table()
    mesh.faces.ensure_lookup_table()
    mesh.edges.ensure_lookup_table()

    areas = [f.calc_area() for f in mesh.faces]
    lengths = [e.calc_length() for e in mesh.edges]
    sizes = {}
    for face in mesh.faces:
        sizes[len(face.verts)] = sizes.get(len(face.verts), 0) + 1

    # duplicates
    face_keys, dup_faces = set(), 0
    for face in mesh.faces:
        key = tuple(sorted(v.index for v in face.verts))
        if key in face_keys:
            dup_faces += 1
        else:
            face_keys.add(key)
    edge_keys, dup_edges = set(), 0
    for edge in mesh.edges:
        key = tuple(sorted(v.index for v in edge.verts))
        if key in edge_keys:
            dup_edges += 1
        else:
            edge_keys.add(key)

    # winding: on a manifold edge the two loops must traverse it in
    # OPPOSITE directions. Same direction is a flipped neighbour.
    inconsistent = 0
    for edge in mesh.edges:
        if len(edge.link_faces) != 2:
            continue
        directions = []
        for face in edge.link_faces:
            for loop in face.loops:
                if loop.edge is edge:
                    directions.append(loop.vert is edge.verts[0])
                    break
        if len(directions) == 2 and directions[0] == directions[1]:
            inconsistent += 1

    # aspect ratio, triangles only (quads are reported by their sizes)
    aspects = []
    for face in mesh.faces:
        if len(face.verts) != 3:
            continue
        a, b, c = [v.co for v in face.verts]
        sides = sorted([(a - b).length, (b - c).length, (c - a).length])
        if sides[0] > 0:
            aspects.append(sides[2] / sides[0])

    non_finite = sum(
        1 for v in mesh.verts
        if not all(math.isfinite(c) for c in (v.co.x, v.co.y, v.co.z)))

    overlaps = None
    if self_intersect:
        try:
            tree = BVHTree.FromBMesh(mesh)
            pairs = tree.overlap(tree)
            real = [(a, b) for a, b in pairs if a != b]
            overlaps = {"pairs": len(real),
                        "sample": [list(p) for p in real[
                            :SELF_INTERSECTION_SAMPLE]]}
        except Exception as exc:                       # pragma: no cover
            overlaps = {"status": "UNMEASURED", "why": str(exc)[:160]}

    out = {
        "label": label,
        "vertices": len(mesh.verts),
        "edges": len(mesh.edges),
        "faces": len(mesh.faces),
        "triangles": retopo_head.triangle_count(obj),
        "shells": _shells(mesh),
        "boundary_edges": sum(1 for e in mesh.edges if len(e.link_faces) < 2),
        "non_manifold_edges": sum(1 for e in mesh.edges
                                  if len(e.link_faces) > 2),
        "non_manifold_verts": sum(1 for v in mesh.verts
                                  if not v.is_manifold),
        "zero_area_faces": sum(1 for a in areas if a == 0.0),
        "near_zero_area_faces": sum(1 for a in areas
                                    if a < NEAR_ZERO_AREA_M2),
        "zero_length_edges": sum(1 for x in lengths if x == 0.0),
        "near_zero_length_edges": sum(1 for x in lengths
                                      if x < NEAR_ZERO_EDGE_M),
        "duplicate_faces": dup_faces,
        "duplicate_edges": dup_edges,
        "loose_vertices": sum(1 for v in mesh.verts if not v.link_edges),
        "loose_edges": sum(1 for e in mesh.edges if not e.link_faces),
        "polygon_sizes": {str(k): v for k, v in sorted(sizes.items())},
        "max_polygon_size": max(sizes) if sizes else 0,
        "ngons": sum(v for k, v in sizes.items() if k > 4),
        "inconsistent_winding_edges": inconsistent,
        "non_finite_vertices": non_finite,
        "edge_length_m": _percentiles(lengths),
        "triangle_aspect_ratio": _percentiles(aspects),
        "face_area_m2": _percentiles(areas),
        "self_intersection": overlaps,
        "object": _object_census(obj),
        "custom_data": _custom_data_census(obj),
    }
    mesh.free()
    out["validate"] = _validate_on_a_copy(obj)
    return out


def _shells(mesh) -> int:
    seen, count = set(), 0
    for vert in mesh.verts:
        if vert.index in seen:
            continue
        count += 1
        stack = [vert]
        while stack:
            v = stack.pop()
            if v.index in seen:
                continue
            seen.add(v.index)
            for edge in v.link_edges:
                stack.append(edge.other_vert(v))
    return count


def _object_census(obj) -> dict:
    loc, rot, scale = obj.matrix_world.decompose()
    sx, sy, sz = scale
    return {
        "location": [round(float(v), 9) for v in loc],
        "rotation_quaternion": [round(float(v), 9) for v in rot],
        "scale": [round(float(v), 9) for v in (sx, sy, sz)],
        "transform_is_identity": bool(obj.matrix_world.is_identity),
        "scale_is_uniform": bool(
            abs(sx - sy) < 1e-9 and abs(sy - sz) < 1e-9),
        "scale_is_one": bool(abs(sx - 1) < 1e-9 and abs(sy - 1) < 1e-9
                             and abs(sz - 1) < 1e-9),
        "parent": obj.parent.name if obj.parent else None,
        "modifiers": [m.type for m in obj.modifiers],
    }


def _custom_data_census(obj) -> dict:
    mesh = obj.data
    return {
        "uv_layers": [layer.name for layer in mesh.uv_layers],
        "color_attributes": [a.name for a in mesh.color_attributes],
        "attributes": sorted({a.name for a in mesh.attributes}),
        "has_custom_normals": bool(
            getattr(mesh, "has_custom_normals", False)),
        "materials": [m.name if m else None for m in mesh.materials],
        "shape_keys": (len(mesh.shape_keys.key_blocks)
                       if mesh.shape_keys else 0),
        "polygon_count": len(mesh.polygons),
    }


def _validate_on_a_copy(obj) -> dict:
    """`Mesh.validate` MUTATES, so it runs on a throwaway duplicate."""
    import bpy

    copy = obj.data.copy()
    before = (len(copy.vertices), len(copy.edges), len(copy.polygons))
    changed = bool(copy.validate(verbose=False, clean_customdata=False))
    after = (len(copy.vertices), len(copy.edges), len(copy.polygons))
    bpy.data.meshes.remove(copy)
    return {"reported_changes": changed,
            "before": {"verts": before[0], "edges": before[1],
                       "polys": before[2]},
            "after": {"verts": after[0], "edges": after[1],
                      "polys": after[2]},
            "delta": {"verts": after[0] - before[0],
                      "edges": after[1] - before[1],
                      "polys": after[2] - before[2]},
            "note": "run on a disposable copy; the subject is untouched"}


# --- the operator, measured ---------------------------------------------

def attempt(obj, *, target_faces=TARGET_FACES, label="attempt") -> dict:
    """One QuadriFlow call, with everything measurable about it."""
    import bpy

    before_tris = retopo_head.triangle_count(obj)
    before_verts = len(obj.data.vertices)
    before_co = np.empty(before_verts * 3, dtype=np.float64)
    obj.data.vertices.foreach_get("co", before_co)

    bpy.context.view_layer.objects.active = obj
    for other in list(bpy.context.selected_objects):
        other.select_set(False)
    obj.select_set(True)

    started = time.time()
    try:
        status = bpy.ops.object.quadriflow_remesh(
            target_faces=int(target_faces), use_preserve_sharp=False,
            use_preserve_boundary=True, use_mesh_symmetry=False,
            smooth_normals=False)
        status = sorted(status)
        raised = None
    except Exception as exc:
        status, raised = ["RAISED"], f"{type(exc).__name__}: {exc}"[:240]
    seconds = round(time.time() - started, 3)

    after_tris = retopo_head.triangle_count(obj)
    after_verts = len(obj.data.vertices)
    if after_verts == before_verts:
        after_co = np.empty(after_verts * 3, dtype=np.float64)
        obj.data.vertices.foreach_get("co", after_co)
        moved = bool(not np.array_equal(before_co, after_co))
    else:
        moved = True

    return {
        "label": label,
        "status": status,
        "raised": raised,
        "target_faces": int(target_faces),
        "triangles_in": before_tris,
        "triangles_out": after_tris,
        "vertices_in": before_verts,
        "vertices_out": after_verts,
        "topology_changed": after_tris != before_tris,
        "coordinates_changed": moved,
        "seconds": seconds,
        "peak_memory_mb": peak_memory_mb(),
        "worked": "FINISHED" in status and after_tris != before_tris,
    }


# --- part 1: controls at the head's own scale ---------------------------

def _sphere(name, segments, rings, *, noise=0.0, matrix=None):
    import bpy
    from mathutils import Vector

    bpy.ops.mesh.primitive_uv_sphere_add(segments=segments, ring_count=rings,
                                         radius=0.1)
    obj = bpy.context.active_object
    obj.name = name
    if noise:
        rng = np.random.default_rng(20260918)
        count = len(obj.data.vertices)
        raw = np.empty(count * 3, dtype=np.float64)
        obj.data.vertices.foreach_get("co", raw)
        points = raw.reshape(-1, 3)
        radial = points / np.linalg.norm(points, axis=1, keepdims=True)
        points += radial * rng.normal(0.0, noise, (count, 1))
        obj.data.vertices.foreach_set("co", points.reshape(-1))
        obj.data.update()
    if matrix is not None:
        obj.matrix_world = matrix
    return obj


#: THE CONTROLS ALREADY SAID IT IS NOT LORD Z: a pristine closed 60k UV
#: sphere cancels exactly as the head does, in 0.00 s. These two sweeps
#: name the ceiling instead of merely asserting one -- density at a fixed
#: target, and target at a fixed density.
DENSITY_SWEEP = ((32, 16), (64, 32), (96, 48), (128, 64), (160, 80),
                 (192, 96), (224, 136))
TARGET_SWEEP = (500, 2000, 8250, 15000, 30000)

#: MEASURED: FINISHED at 25,280 triangles, CANCELLED at 36,480, in 0.00 s
#: -- a precondition refusing instantly, not a computation running out of
#: room. And every target from 500 to 30,000 cancels on a 60,480 input,
#: so it is the INPUT SIZE and not the reduction ratio. This narrows the
#: band.
FINE_SWEEP = ((168, 84), (176, 88), (180, 90), (184, 92), (188, 94))

#: If the ceiling is real, the head has to arrive under it. These are the
#: counts a collapse pass would have to reach BEFORE the quad remesh --
#: and the 60,000 I tried in c7336182 was above the ceiling, which is why
#: that attempt failed too.
UNDER_CEILING = (25000, 20000, 12000)


def sweep_density(head_matrix) -> list:
    """Same target, rising input density. Where does it stop working?"""
    import bpy

    rows = []
    for segments, rings in DENSITY_SWEEP:
        name = f"sweep-density-{segments}x{rings}"
        obj = _sphere(name, segments, rings, matrix=head_matrix)
        rows.append({"segments": segments, "rings": rings,
                     "attempt": attempt(obj, label=name)})
        bpy.data.objects.remove(obj, do_unlink=True)
    return rows


def sweep_target(head_matrix) -> list:
    """Same 60k input, rising target. Is it the RATIO that is refused?"""
    import bpy

    rows = []
    for target in TARGET_SWEEP:
        name = f"sweep-target-{target}"
        obj = _sphere(name, 224, 136, matrix=head_matrix)
        rows.append({"target_faces": target,
                     "attempt": attempt(obj, target_faces=target,
                                        label=name)})
        bpy.data.objects.remove(obj, do_unlink=True)
    return rows


def sweep_fine(head_matrix) -> list:
    """Narrow the band between the last FINISHED and the first CANCELLED."""
    import bpy

    rows = []
    for segments, rings in FINE_SWEEP:
        name = f"fine-{segments}x{rings}"
        obj = _sphere(name, segments, rings, matrix=head_matrix)
        rows.append({"segments": segments, "rings": rings,
                     "attempt": attempt(obj, label=name)})
        bpy.data.objects.remove(obj, do_unlink=True)
    return rows


def under_ceiling(source) -> list:
    """Collapse the head BELOW the ceiling, then ask for the quad remesh.

    This is diagnosis, not a production route: it asks whether the
    measured ceiling explains everything. A collapse pass changes the
    surface before the budget does, so if it works, the result has to be
    SEEN before anyone calls it the route.
    """
    import bpy

    rows = []
    for faces in UNDER_CEILING:
        obj = _disposable(source, f"af_under_{faces}")
        before = retopo_head.triangle_count(obj)
        mod = obj.modifiers.new(name="af_collapse", type="DECIMATE")
        mod.decimate_type = "COLLAPSE"
        mod.ratio = float(faces) / float(before)
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.modifier_apply(modifier=mod.name)
        collapsed = retopo_head.triangle_count(obj)
        row = {"requested_faces": faces, "collapsed_to": collapsed,
               "census": census(obj, label=f"under-{faces}",
                                self_intersect=False),
               "attempt": attempt(obj, label=f"under-{faces}")}
        rows.append(row)
        bpy.data.objects.remove(obj, do_unlink=True)
    return rows


def controls(head_matrix) -> list:
    """Closed manifold spheres at the head's scale, transform and target.

    A 768-face cube proves the operator can run. These ask whether it can
    run on something the SIZE of the head, so that a failure here is a
    density or resource ceiling rather than a fact about Lord Z.
    """
    import bpy

    plans = [
        ("control-cube-768", 0, 0, 0.0),
        ("control-sphere-60k", 224, 136, 0.0),
        ("control-sphere-noisy-60k", 224, 136, 0.004),
        ("control-sphere-220k", 430, 258, 0.0),
    ]
    rows = []
    for name, segments, rings, noise in plans:
        if segments == 0:
            bpy.ops.mesh.primitive_cube_add(size=1.0)
            obj = bpy.context.active_object
            obj.name = name
            mod = obj.modifiers.new(name="sub", type="SUBSURF")
            mod.levels = 3
            bpy.context.view_layer.objects.active = obj
            bpy.ops.object.modifier_apply(modifier=mod.name)
        else:
            obj = _sphere(name, segments, rings, noise=noise,
                          matrix=head_matrix)
        row = census(obj, label=name, self_intersect=False)
        row["attempt"] = attempt(obj, label=name)
        rows.append(row)
        bpy.data.objects.remove(obj, do_unlink=True)
    return rows


# --- part 3: one variable per disposable variant ------------------------

def _disposable(source, name):
    import bpy

    obj = source.copy()
    obj.data = source.data.copy()
    obj.name = name
    obj.data.name = name
    bpy.context.scene.collection.objects.link(obj)
    return obj


def variant_a_strip_custom_data(obj) -> dict:
    """Geometry untouched; UVs, materials, colours, custom normals gone."""
    mesh = obj.data
    removed = {"uv_layers": [], "color_attributes": [], "materials": 0,
               "custom_normals": False}
    while mesh.uv_layers:
        removed["uv_layers"].append(mesh.uv_layers[0].name)
        mesh.uv_layers.remove(mesh.uv_layers[0])
    while mesh.color_attributes:
        removed["color_attributes"].append(mesh.color_attributes[0].name)
        mesh.color_attributes.remove(mesh.color_attributes[0])
    if getattr(mesh, "has_custom_normals", False):
        try:
            mesh.free_normals_split()
            removed["custom_normals"] = True
        except Exception:
            pass
    removed["materials"] = len(mesh.materials)
    mesh.materials.clear()
    return removed


def variant_b_triangulate_ngons(obj) -> dict:
    import bmesh

    mesh = bmesh.new()
    mesh.from_mesh(obj.data)
    ngons = [f for f in mesh.faces if len(f.verts) > 4]
    result = bmesh.ops.triangulate(mesh, faces=ngons) if ngons else {}
    mesh.to_mesh(obj.data)
    mesh.free()
    obj.data.update()
    return {"ngons_triangulated": len(ngons),
            "faces_created": len(result.get("faces", []))}


def variant_c_dissolve_degenerate(obj) -> dict:
    import bmesh

    mesh = bmesh.new()
    mesh.from_mesh(obj.data)
    before = (len(mesh.verts), len(mesh.edges), len(mesh.faces))
    bmesh.ops.dissolve_degenerate(
        mesh, dist=NEAR_ZERO_EDGE_M, edges=list(mesh.edges))
    after = (len(mesh.verts), len(mesh.edges), len(mesh.faces))
    mesh.to_mesh(obj.data)
    mesh.free()
    obj.data.update()
    return {"verts_removed": before[0] - after[0],
            "edges_removed": before[1] - after[1],
            "faces_removed": before[2] - after[2],
            "distance_m": NEAR_ZERO_EDGE_M}


def variant_d_recalc_normals(obj) -> dict:
    import bmesh

    mesh = bmesh.new()
    mesh.from_mesh(obj.data)
    before = [f.normal.copy() for f in mesh.faces]
    bmesh.ops.recalc_face_normals(mesh, faces=list(mesh.faces))
    mesh.faces.ensure_lookup_table()
    flipped = sum(1 for i, f in enumerate(mesh.faces)
                  if before[i].dot(f.normal) < 0)
    mesh.to_mesh(obj.data)
    mesh.free()
    obj.data.update()
    return {"faces_flipped": flipped}


def variant_e_apply_transform(obj) -> dict:
    import bpy

    before = [round(float(v), 9) for v in obj.matrix_world.to_scale()]
    bpy.context.view_layer.objects.active = obj
    for other in list(bpy.context.selected_objects):
        other.select_set(False)
    obj.select_set(True)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    return {"scale_before": before,
            "identity_after": bool(obj.matrix_world.is_identity)}


def variant_f_validate(obj) -> dict:
    mesh = obj.data
    before = (len(mesh.vertices), len(mesh.edges), len(mesh.polygons))
    changed = bool(mesh.validate(verbose=False, clean_customdata=False))
    after = (len(mesh.vertices), len(mesh.edges), len(mesh.polygons))
    return {"reported_changes": changed,
            "delta": {"verts": after[0] - before[0],
                      "edges": after[1] - before[1],
                      "polys": after[2] - before[2]}}


VARIANTS = (
    ("A", "strip UVs, materials, colour attributes and custom normals",
     variant_a_strip_custom_data),
    ("B", "triangulate the neck cap and every ngon",
     variant_b_triangulate_ngons),
    ("C", "dissolve degenerate geometry only", variant_c_dissolve_degenerate),
    ("D", "recalculate winding and normals only", variant_d_recalc_normals),
    ("E", "apply object transforms only", variant_e_apply_transform),
    ("F", "Mesh.validate(clean_customdata=False) only", variant_f_validate),
)


def run_variants(source) -> list:
    """Each variant starts from the SAME immutable head. None are stacked."""
    import bpy

    rows = []
    for key, describe, apply in VARIANTS:
        obj = _disposable(source, f"af_variant_{key}")
        try:
            changed = apply(obj)
            row = census(obj, label=f"variant-{key}", self_intersect=False)
            row.update(variant=key, describes=describe,
                       what_it_changed=changed)
            row["attempt"] = attempt(obj, label=f"variant-{key}")
        except Exception as exc:
            row = {"variant": key, "describes": describe,
                   "error": f"{type(exc).__name__}: {exc}"[:240]}
        rows.append(row)
        if obj.name in bpy.data.objects:
            bpy.data.objects.remove(obj, do_unlink=True)
    return rows


# --- part 4: spatial bisection ------------------------------------------

REGION_CUTS = (
    ("skull-face", (0.0, 0.0, 1.0), 0.45),
    ("rear-skull", (0.0, 1.0, 0.0), 0.55),
    ("muzzle-mouth", (0.0, -1.0, 0.0), 0.35),
    ("ear-left", (1.0, 0.0, 0.0), 0.62),
    ("ear-right", (-1.0, 0.0, 0.0), 0.62),
)


def _region(source, name, direction, fraction):
    """A capped disposable slab of the head along one axis."""
    import bmesh
    import bpy
    from mathutils import Vector

    obj = _disposable(source, f"af_region_{name}")
    points = retopo_head.world_points(obj)
    lo, hi = points.min(axis=0), points.max(axis=0)
    axis = np.array(direction, dtype=np.float64)
    extent = hi - lo
    centre = (lo + hi) / 2.0
    offset = axis * (extent * np.abs(axis)).sum() * (fraction - 0.5)
    plane_co = centre + offset

    mesh = bmesh.new()
    mesh.from_mesh(obj.data)
    bmesh.ops.bisect_plane(
        mesh, geom=list(mesh.verts) + list(mesh.edges) + list(mesh.faces),
        plane_co=Vector([float(v) for v in plane_co]),
        plane_no=Vector([float(v) for v in axis]),
        clear_inner=True, clear_outer=False)
    boundary = [e for e in mesh.edges if len(e.link_faces) < 2]
    if boundary:
        bmesh.ops.holes_fill(mesh, edges=boundary, sides=0)
    mesh.to_mesh(obj.data)
    mesh.free()
    obj.data.update()
    return obj


def run_regions(source, ratio) -> list:
    import bpy

    rows = []
    for name, direction, fraction in REGION_CUTS:
        obj = _region(source, name, direction, fraction)
        tris = retopo_head.triangle_count(obj)
        if tris < 64:
            rows.append({"region": name, "skipped": "the cut left no surface",
                         "triangles": tris})
            bpy.data.objects.remove(obj, do_unlink=True)
            continue
        row = census(obj, label=f"region-{name}", self_intersect=False)
        row["region"] = name
        row["attempt"] = attempt(obj, target_faces=max(64, int(tris * ratio)),
                                 label=f"region-{name}")
        rows.append(row)
        bpy.data.objects.remove(obj, do_unlink=True)
    return rows


# --- the stage -----------------------------------------------------------

def run(job: dict) -> dict:
    """The registered `diagnose-quadriflow` action. Authors nothing."""
    import bpy
    from factory.qa import writerprovenance

    owner = common.transaction_owner("lord_z quadriflow_diagnosis")
    snapshots = common.require_snapshots(job)
    glb = next((s for s in snapshots if s.role == "approved_glb"), None)
    if glb is None:
        raise common.JobError("job lacks an approved_glb snapshot")
    glb_sha, glb_bytes = common.sha256_file(Path(glb.path))
    if glb_sha != glb.sha256:
        raise common.JobError(
            f"the approved GLB hashes {glb_sha}; the job binds {glb.sha256}")

    contract = retopo_head.load_contract(job["repo_root"])
    point, normal, _neck = retopo_head.neck_plane(contract)
    started = time.time()

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(glb.path))
    source_name = next(o.name for o in bpy.data.objects if o.type == "MESH")

    # THE EXACT REJECTED HEAD, built the way T4 builds it and then left
    # alone. Every variant and every region copies from this.
    head = retopo_head.isolate_head(source_name, point, normal,
                                    name="af_head_immutable")
    head_census = census(head, label="rejected-head")
    baseline = attempt(_disposable(head, "af_head_baseline"),
                       label="rejected-head")
    if "af_head_baseline" in bpy.data.objects:
        bpy.data.objects.remove(bpy.data.objects["af_head_baseline"],
                                do_unlink=True)

    control_rows = controls(head.matrix_world.copy())
    density_rows = sweep_density(head.matrix_world.copy())
    target_rows = sweep_target(head.matrix_world.copy())
    fine_rows = sweep_fine(head.matrix_world.copy())
    under_rows = under_ceiling(head)
    variant_rows = run_variants(head)
    any_variant_worked = any(
        row.get("attempt", {}).get("worked") for row in variant_rows)
    region_rows = ([] if any_variant_worked
                   else run_regions(head, TARGET_FACES
                                    / max(1, head_census["triangles"])))

    receipt = {
        "schema": RECEIPT_SCHEMA,
        "avatar_id": job["avatar_id"],
        "lineage_id": job["lineage_id"],
        "action": job["action"],
        "component": job["component"],
        "instrument": INSTRUMENT,
        "instrument_version": INSTRUMENT_VERSION,
        "operation_id": job.get("operation_id"),
        "blender_version": common.blender_version(),
        "transaction_owner_sha256": common.hashlib.sha256(
            owner.encode("utf-8")).hexdigest(),
        "writer_provenance": writerprovenance.survey(job["repo_root"]),
        "appearance_authority": {"path": str(glb.path), "sha256": glb_sha,
                                 "bytes": glb_bytes},
        "target_faces": TARGET_FACES,
        "rejected_head": {"census": head_census, "attempt": baseline},
        "controls": control_rows,
        "sweep_density": density_rows,
        "sweep_target": target_rows,
        "sweep_fine": fine_rows,
        "head_under_ceiling": under_rows,
        "variants": variant_rows,
        "regions": region_rows,
        "regions_ran": not any_variant_worked,
        "authored_geometry": False,
        "wrote_blend": False,
        "mutated_sources": False,
        "seconds": round(time.time() - started, 3),
        "peak_memory_mb": peak_memory_mb(),
        "approves": "NOTHING.",
    }
    common.write_json_lf(job["receipt"], receipt, exclusive=True)
    return receipt
