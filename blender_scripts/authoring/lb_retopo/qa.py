"""Measurement for the Lord Beeruz retopology. No repairs live here.

The rules this module exists to enforce:

BOTH DIRECTIONS, ALWAYS. A one-directional surface deviation is blind
and reassuring -- an earlier wave measured -0.41 mm forward and +33.57 mm
reverse on the SAME pair of meshes. Retopo->source misses nothing the
retopo invented; source->retopo misses nothing the retopo dropped. Only
the pair is a measurement.

PER REGION, NEVER ONE GLOBAL NUMBER. A ruined ear hides inside a good
torso in any whole-figure Hausdorff. Every deviation is bucketed by the
anatomy regions S0 measured.

AREA-WEIGHTED SURFACE SAMPLES, NOT VERTICES. Vertex sampling weights a
mesh by where its topology happens to be dense, which on a retopology is
precisely the variable under test.

THE PROXY STANDS IN FOR THE MASTER, and the substitution is measured
rather than asserted: the proxy differs from the approved master only by
a 2e-5 m weld, so no vertex can have moved further than that, and
``proxy_vs_master`` re-checks it every run.
"""
from __future__ import annotations

import numpy as np


def surface_samples(obj, count, seed=0):
    """Area-weighted random points on a mesh's triangles, plus normals."""
    import bmesh

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    matrix = np.array(obj.matrix_world, dtype=np.float64)

    tri = np.empty((len(bm.faces), 3, 3), dtype=np.float64)
    for index, face in enumerate(bm.faces):
        for corner in range(3):
            tri[index, corner] = face.verts[corner].co
    bm.free()
    tri = tri @ matrix[:3, :3].T + matrix[:3, 3]

    e1 = tri[:, 1] - tri[:, 0]
    e2 = tri[:, 2] - tri[:, 0]
    cross = np.cross(e1, e2)
    area = 0.5 * np.linalg.norm(cross, axis=1)
    total = area.sum()
    if total <= 0:
        raise RuntimeError("mesh has no area")

    rng = np.random.default_rng(seed)
    pick = rng.choice(len(area), size=count, p=area / total)
    u = rng.random(count)
    v = rng.random(count)
    flip = u + v > 1.0
    u[flip] = 1.0 - u[flip]
    v[flip] = 1.0 - v[flip]
    points = (tri[pick, 0] + e1[pick] * u[:, None] + e2[pick] * v[:, None])
    normals = cross[pick] / np.maximum(
        np.linalg.norm(cross[pick], axis=1), 1e-12)[:, None]
    return points, normals, pick


def exterior_copy(obj, name="lb_exterior_probe"):
    """A throwaway copy with the flagged interior faces removed.

    Measurement is not repair: the delivered mesh keeps its sockets and
    its mouth bag. This copy exists only so the surface match can be
    reported without a 37 mm-deep pocket in the numerator.
    """
    import bmesh
    import bpy

    mesh = obj.data.copy()
    mesh.name = name
    probe = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(probe)
    probe.matrix_world = obj.matrix_world.copy()

    bm = bmesh.new()
    bm.from_mesh(mesh)
    layer = bm.faces.layers.int.get("lb_interior")
    removed = 0
    if layer is not None:
        doomed = [f for f in bm.faces if f[layer]]
        removed = len(doomed)
        if doomed:
            bmesh.ops.delete(bm, geom=doomed, context="FACES")
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    return probe, {"interior_faces_removed": removed,
                   "faces_remaining": len(mesh.polygons),
                   "flagged": layer is not None}


def build_bvh(obj):
    """A world-space BVH built from the mesh's own polygons.

    ``BVHTree.FromObject`` needs a depsgraph and evaluates modifiers,
    which is the wrong contract here: QA must measure the mesh that was
    saved, in world space, with nothing evaluated on top of it.
    """
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    mesh = obj.data
    count = len(mesh.vertices)
    co = np.empty(count * 3, dtype=np.float64)
    mesh.vertices.foreach_get("co", co)
    co = co.reshape(count, 3)
    matrix = np.array(obj.matrix_world, dtype=np.float64)
    world = co @ matrix[:3, :3].T + matrix[:3, 3]
    verts = [Vector(p) for p in world]
    polys = [tuple(p.vertices) for p in mesh.polygons]
    return BVHTree.FromPolygons(verts, polys, all_triangles=False, epsilon=0.0)


def nearest_distances(bvh, points):
    """Signed distance to the nearest surface point (+ = outside)."""
    from mathutils import Vector

    out = np.full(len(points), np.nan)
    for index, point in enumerate(points):
        location, normal, _, _ = bvh.find_nearest(Vector(point))
        if location is None:
            continue
        delta = np.array(point) - np.array(location)
        magnitude = float(np.linalg.norm(delta))
        sign = 1.0 if float(np.dot(delta, np.array(normal))) >= 0 else -1.0
        out[index] = sign * magnitude
    return out


def summarise(values, label):
    values = values[np.isfinite(values)]
    if not len(values):
        return {"label": label, "samples": 0}
    absolute = np.abs(values)
    return {
        "label": label,
        "samples": int(len(values)),
        "mean_abs_mm": round(float(absolute.mean() * 1000), 4),
        "median_abs_mm": round(float(np.median(absolute) * 1000), 4),
        "p95_abs_mm": round(float(np.percentile(absolute, 95) * 1000), 4),
        "p99_abs_mm": round(float(np.percentile(absolute, 99) * 1000), 4),
        "max_abs_mm": round(float(absolute.max() * 1000), 4),
        "mean_signed_mm": round(float(values.mean() * 1000), 4),
        "over_2mm_pct": round(float((absolute > 0.002).mean() * 100), 3),
        "over_5mm_pct": round(float((absolute > 0.005).mean() * 100), 3),
    }


def regional(values, region_of_sample, regions_map):
    out = {}
    for code in np.unique(region_of_sample):
        sel = region_of_sample == code
        out[regions_map[int(code)]] = summarise(values[sel],
                                                regions_map[int(code)])
    return out


def region_of_points(points, source_points, source_region):
    """Nearest source vertex's region for each sample point."""
    import mathutils

    tree = mathutils.kdtree.KDTree(len(source_points))
    for index, point in enumerate(source_points):
        tree.insert(mathutils.Vector(point), index)
    tree.balance()
    out = np.zeros(len(points), dtype=np.int32)
    for index, point in enumerate(points):
        _, near, _ = tree.find(mathutils.Vector(point))
        out[index] = source_region[near]
    return out


def mesh_report(obj):
    import bmesh

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    quads = sum(1 for f in bm.faces if len(f.verts) == 4)
    tris = sum(1 for f in bm.faces if len(f.verts) == 3)
    ngons = sum(1 for f in bm.faces if len(f.verts) > 4)

    probe = bm.copy()
    probe.faces.ensure_lookup_table()
    before = [tuple(round(c, 5) for c in f.normal) for f in probe.faces]
    bmesh.ops.recalc_face_normals(probe, faces=probe.faces[:])
    probe.faces.ensure_lookup_table()
    after = [tuple(round(c, 5) for c in f.normal) for f in probe.faces]
    flips = sum(1 for a, b in zip(before, after) if a != b)
    probe.free()

    probe = bm.copy()
    doubles = bmesh.ops.find_doubles(probe, verts=probe.verts[:], dist=1e-5)
    duplicates = len(doubles["targetmap"])
    probe.free()

    boundary = [e for e in bm.edges if e.is_boundary]
    non_manifold = [e for e in bm.edges if not e.is_manifold]
    holes = []
    seen = set()
    for edge in boundary:
        if edge.index in seen:
            continue
        loop, stack = [], [edge]
        seen.add(edge.index)
        while stack:
            current = stack.pop()
            loop.append(current)
            for vert in current.verts:
                for other in vert.link_edges:
                    if other.is_boundary and other.index not in seen:
                        seen.add(other.index)
                        stack.append(other)
        centre = np.mean([[c for c in v.co] for e in loop for v in e.verts],
                         axis=0)
        holes.append({"edges": len(loop),
                      "centre": [round(float(v), 5) for v in centre]})
    holes.sort(key=lambda h: -h["edges"])

    out = {
        "vertices": len(bm.verts),
        "faces": len(bm.faces),
        "quads": quads, "tris": tris, "ngons": ngons,
        "triangles": sum(max(0, len(f.verts) - 2) for f in bm.faces),
        "area_m2": round(sum(f.calc_area() for f in bm.faces), 6),
        "boundary_edges": len(boundary),
        "boundary_loops": holes[:20],
        "boundary_loop_count": len(holes),
        "non_manifold_edges": len(non_manifold),
        "non_manifold_locations": [
            [round(float(c), 5) for c in
             ((e.verts[0].co + e.verts[1].co) / 2)]
            for e in non_manifold[:20]],
        "loose_vertices": sum(1 for v in bm.verts if not v.link_edges),
        "loose_edges": sum(1 for e in bm.edges if not e.link_faces),
        "duplicate_vertices_within_1e-5m": duplicates,
        "faces_a_recalc_would_flip": flips,
        "normals_consistent": flips == 0,
        "poles_valence_6_plus": sum(1 for v in bm.verts
                                    if len(v.link_edges) >= 6),
        "uv_layers": [uv.name for uv in obj.data.uv_layers],
        "materials": [m.name if m else None for m in obj.data.materials],
        "shape_keys": ([k.name for k in obj.data.shape_keys.key_blocks]
                       if obj.data.shape_keys else []),
        "vertex_groups": [g.name for g in obj.vertex_groups],
    }
    bm.free()
    return out


def uv_report(obj):
    mesh = obj.data
    layer = mesh.uv_layers.active
    if layer is None:
        return {"has_uv": False}
    count = len(mesh.loops)
    uv = np.empty(count * 2, dtype=np.float64)
    layer.data.foreach_get("uv", uv)
    uv = uv.reshape(count, 2)

    loops = np.empty(count, dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", loops)

    # Per-face UV area vs 3-D area: overlap and stretch.
    poly_starts = np.empty(len(mesh.polygons), dtype=np.int32)
    poly_counts = np.empty(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("loop_start", poly_starts)
    mesh.polygons.foreach_get("loop_total", poly_counts)

    uv_area = 0.0
    degenerate = 0
    for start, total in zip(poly_starts, poly_counts):
        pts = uv[start:start + total]
        area = 0.0
        for i in range(1, total - 1):
            a, b, c = pts[0], pts[i], pts[i + 1]
            area += abs((b[0] - a[0]) * (c[1] - a[1])
                        - (c[0] - a[0]) * (b[1] - a[1])) / 2.0
        uv_area += area
        if area < 1e-12:
            degenerate += 1
    return {
        "has_uv": True,
        "layer": layer.name,
        "uv_min": [round(float(uv[:, 0].min()), 5),
                   round(float(uv[:, 1].min()), 5)],
        "uv_max": [round(float(uv[:, 0].max()), 5),
                   round(float(uv[:, 1].max()), 5)],
        "inside_0_1": bool(uv.min() >= -1e-6 and uv.max() <= 1.0 + 1e-6),
        "uv_area_coverage": round(float(uv_area), 5),
        "degenerate_uv_faces": int(degenerate),
    }


def symmetry(obj, samples=40000, seed=1):
    """Mirror each sample about x=0 and ask how far the real surface is."""
    points, _, _ = surface_samples(obj, samples, seed=seed)
    bvh = build_bvh(obj)
    mirrored = points.copy()
    mirrored[:, 0] *= -1.0
    distance = np.abs(nearest_distances(bvh, mirrored))
    distance = distance[np.isfinite(distance)]
    return {
        "samples": int(len(distance)),
        "mirror_plane": "x = 0",
        "median_mm": round(float(np.median(distance) * 1000), 4),
        "p90_mm": round(float(np.percentile(distance, 90) * 1000), 4),
        "p99_mm": round(float(np.percentile(distance, 99) * 1000), 4),
        "max_mm": round(float(distance.max() * 1000), 4),
    }


def silhouette_difference(mask_a, mask_b):
    both = np.logical_and(mask_a, mask_b).sum()
    either = np.logical_or(mask_a, mask_b).sum()
    only_a = np.logical_and(mask_a, ~mask_b).sum()
    only_b = np.logical_and(mask_b, ~mask_a).sum()
    return {
        "master_pixels": int(mask_a.sum()),
        "candidate_pixels": int(mask_b.sum()),
        "intersection_over_union": round(float(both / max(either, 1)), 5),
        "master_only_pct_of_master": round(
            float(only_a / max(mask_a.sum(), 1) * 100), 4),
        "candidate_only_pct_of_master": round(
            float(only_b / max(mask_a.sum(), 1) * 100), 4),
        "symmetric_difference_pct_of_master": round(
            float((only_a + only_b) / max(mask_a.sum(), 1) * 100), 4),
    }
