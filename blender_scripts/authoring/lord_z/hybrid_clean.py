# -*- coding: utf-8 -*-
"""HYBRID_FEATURE_LAYER, ROUTE C -- one bounded CLEAN-TOPOLOGY attempt
(Gary's F3 ruling, 2026-09-20).

Two things changed from F3, both structural:

  CANONICAL INTERFACES. The 2-4 mm bridge strips are gone. On each side
  of the neck and both wrists the terminal row is removed back to a
  station 5 mm from the contracted ring plane, and both sides are closed
  onto the SAME vertices: the contract's own ordered ring points (32 at
  the neck, 24 at each wrist), shared one-to-one in one mesh. There is
  no seam pair to weld and nothing to span.

  STRUCTURED FEATURES. Nothing is built by reducing extracted mask
  triangles. The approved masks are footprints only. Every feature is a
  closed shell of authored, predictable topology -- theta x station
  grids for the rings (cuff rims, arm bands, boot rings, choker), a
  radial grid for the collar plate, a polar grid for the medallion, a
  small radial grid for the pendant, a strip grid for the chain loop --
  whose OUTER surface is sampled from the target and whose INNER wall
  sits a fixed positive clearance outside the assembled body. The body
  is never sunk. Triangle counts follow from the grid sizes, so the
  ledger is exact BEFORE anything is built.

Route C keeps: pectoral (plate, medallion+rim, chain loop, pendant),
choker, cuff-rim bands, upper-arm bands, boot/anklet rings. Vest piping,
belt buckle/band/filigree and all other trim are bake-only.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from factory.supervisor.lease import assert_inherited_transaction

from blender_scripts.authoring.lord_z import common
from blender_scripts.authoring.lord_z import fast_preview
from blender_scripts.authoring.lord_z import hybrid_feature as hf
from blender_scripts.authoring.lord_z import hybrid_retopo as hr
from blender_scripts.authoring.lord_z import render_common
from blender_scripts.authoring.lord_z import retopo_head
from blender_scripts.authoring.lord_z import t4_donor

RECEIPT_SCHEMA = "af-lord-z-hybrid-clean/1"
INSTRUMENT = "hybrid_clean"
INSTRUMENT_VERSION = "1"

CEILING = 70000
RESERVE = 1505
FIXED_TRIANGLES = {"body": 27161, "head": 20980, "hands": 10327, "functional": 1800}
FEATURE_ALLOWANCE = CEILING - RESERVE - sum(FIXED_TRIANGLES.values())   # 8,227 per the ruling

CONNECTOR_STATION_M = 0.005        # each side steps back this far from the ring plane before closing onto it
CLEARANCE_M = 0.002                # inner wall to body, everywhere, measured on a 3x3 stencil
MIN_THICKNESS_M = 0.0012
CHOKER_AXIS_XY = (0.0, -0.095)

#: Structured feature set. Grid sizes are the ledger.
RING_FEATURES = {
    "cuff-rim-proximal-left": {"axis": "LeftLowerArm", "t": [0.060, 0.077], "n_theta": 24, "n_s": 3, "mirror": "cuff-rim-proximal-right"},
    "cuff-rim-middle-left": {"axis": "LeftLowerArm", "t": [0.114, 0.128], "n_theta": 24, "n_s": 3, "mirror": "cuff-rim-middle-right"},
    "cuff-rim-distal-left": {"axis": "LeftLowerArm", "t": [0.164, 0.184], "n_theta": 24, "n_s": 3, "mirror": "cuff-rim-distal-right"},
    "upper-arm-band-left": {"axis": "LeftUpperArm", "t": [0.088, 0.128], "n_theta": 28, "n_s": 4, "mirror": "upper-arm-band-right"},
    "boot-ring-upper-left": {"axis": "LeftLowerLeg:vertical", "z": [-0.767, -0.749], "n_theta": 24, "n_s": 3, "mirror": "boot-ring-upper-right"},
    "boot-ring-anklets-left": {"axis": "LeftLowerLeg:vertical", "z": [-0.822, -0.786], "n_theta": 24, "n_s": 4, "mirror": "boot-ring-anklets-right"},
    "collar-choker": {"axis": "neck:vertical", "z": [0.512, 0.551], "n_theta": 40, "n_s": 4},
}
PLATE = {"centre_xz": [0.0, 0.56], "theta_deg": [-58.0, 58.0], "n_theta": 36, "n_r": 8,
         "polygon_xz": [[-0.104, 0.505], [-0.07, 0.495], [-0.035, 0.472], [0.0, 0.462],
                        [0.035, 0.472], [0.07, 0.495], [0.104, 0.505], [0.104, 0.44],
                        [0.095, 0.395], [0.08, 0.365], [0.06, 0.354], [0.03, 0.350],
                        [0.0, 0.348], [-0.03, 0.350], [-0.06, 0.354], [-0.08, 0.365],
                        [-0.095, 0.395], [-0.104, 0.44]],
         "hole_centre_xz": [0.0, 0.3875], "hole_radius": 0.0465}
MEDALLION = {"centre_xz": [0.0, 0.3875], "radius": 0.0445, "n_theta": 24, "n_r": 5}
PENDANT = {"centre_xz": [0.0, 0.3875], "theta_deg": [-16.0, 16.0], "r": [0.0455, None], "n_theta": 6, "n_r": 6,
           "polygon_xz": [[-0.016, 0.3425], [0.016, 0.3425], [0.018, 0.325], [0.012, 0.305], [0.0, 0.283],
                          [-0.012, 0.305], [-0.018, 0.325]]}
CHAIN = {"points_xz": [[-0.060, 0.340], [-0.057, 0.325], [-0.048, 0.308], [-0.032, 0.296], [-0.012, 0.290],
                       [0.0, 0.289], [0.012, 0.290], [0.032, 0.296], [0.048, 0.308], [0.057, 0.325], [0.060, 0.340]],
         "half_width": 0.005, "n_s": 22, "n_w": 3}
BAKE_ONLY = ["vest-piping", "belt-buckle", "belt-band-and-filigree", "secondary-bead-texture", "shallow-engraving", "other-trim"]

CLEAN_VIEWS = ("front", "three-quarter-front-left", "back", "face", "hand-left", "hand-right", "jewellery",
               "cuff-wrist", "boot-rings", "cuff-upper-arm")


# ---------------------------------------------------------------------
# ledger from the grids, before anything is built
# ---------------------------------------------------------------------
def ring_triangles(n_theta, n_s):
    # outer + inner strips: 2 * n_theta*(n_s-1) quads ; two rims: 2 * n_theta quads ; 2 tris per quad
    return 2 * (2 * n_theta * (n_s - 1) + 2 * n_theta)


def grid_shell_triangles(n_a, n_b):
    # an open grid (n_a x n_b nodes) outer + inner: 2*(n_a-1)*(n_b-1) quads each; rims around: 2*((n_a-1)+(n_b-1)) quads
    return 2 * (2 * (n_a - 1) * (n_b - 1) + 2 * ((n_a - 1) + (n_b - 1)))


def polar_shell_triangles(n_theta, n_r):
    # disc: fan n_theta tris + n_theta*(n_r-2) quads, x2 for inner; rim n_theta quads
    fan = n_theta
    quads = n_theta * (n_r - 2)
    return 2 * (fan + 2 * quads) + 2 * n_theta


def ledger(connector_triangles):
    rows = {}
    for name, spec in RING_FEATURES.items():
        rows[name] = ring_triangles(spec["n_theta"], spec["n_s"])
        if spec.get("mirror"):
            rows[spec["mirror"]] = rows[name]
    rows["pectoral-plate"] = grid_shell_triangles(PLATE["n_theta"], PLATE["n_r"])
    rows["medallion"] = polar_shell_triangles(MEDALLION["n_theta"], MEDALLION["n_r"])
    rows["pendant"] = grid_shell_triangles(PENDANT["n_theta"], PENDANT["n_r"])
    rows["chain-loop"] = grid_shell_triangles(CHAIN["n_s"], CHAIN["n_w"])
    features = sum(rows.values())
    total = features + connector_triangles
    return {"fixed": FIXED_TRIANGLES, "fixed_total": sum(FIXED_TRIANGLES.values()), "reserve": RESERVE, "ceiling": CEILING,
            "feature_allowance": FEATURE_ALLOWANCE, "connectors": connector_triangles, "features": rows,
            "features_total": features, "connectors_plus_features": total,
            "within_allowance": total < FEATURE_ALLOWANCE,
            "planned_whole": sum(FIXED_TRIANGLES.values()) + total}


# ---------------------------------------------------------------------
# canonical interfaces
# ---------------------------------------------------------------------
def strip_boundary_row(obj, c, radius):
    """Delete the one row of faces touching the open loop near `c`."""
    import bmesh
    from mathutils import Vector

    bm = hf._bm(obj)
    cv = Vector(c)
    loops = [l for l in hf.boundary_loops(bm) if (hf.loop_centroid(l) - cv).length <= radius]
    verts = {v for l in loops for e in l for v in e.verts}
    faces = {f for v in verts for f in v.link_faces}
    bmesh.ops.delete(bm, geom=list(faces), context="FACES")
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
    hf._write(bm, obj)
    return len(faces)


def canonical_join(body, parts, rings, planes):
    """Merge head and hands into the body across the contract rings.

    For each ring: the body is severed at plane - 5 mm and the part at
    plane + 5 mm (their old cut rows go), the contract's ordered ring
    points become shared vertices, and each side is bridged onto them.
    """
    import bmesh
    import bpy
    from mathutils import Vector

    report = {}
    # step both sides back from the plane
    for ring, pname in (("neck", "head"), ("wrist-left", "hand-left"), ("wrist-right", "hand-right")):
        c, n = planes[ring]
        hf.sever(body, c - n * CONNECTOR_STATION_M, n, hf.CUT_RADIUS[ring], keep_negative=True, what="body back from " + ring)
        # the PART steps back TOPOLOGICALLY -- one face row off its ring
        # loop -- not by a second plane: a plane 5 mm above the neck also
        # slices the jaw underside (a 54-edge second loop, second F4 launch)
        # or, cut narrowly, fails to sever the nape (first F4 launch)
        strip_boundary_row(parts[pname], c, hf.CUT_RADIUS[ring])
    bm = hf._bm(body)
    for ring, pname in (("neck", "head"), ("wrist-left", "hand-left"), ("wrist-right", "hand-right")):
        c, n = planes[ring]
        cv = Vector(c)
        pm = hf._bm(parts[pname])
        vmap = {v.index: bm.verts.new(v.co) for v in pm.verts}
        for f in pm.faces:
            try:
                bm.faces.new([vmap[v.index] for v in f.verts])
            except ValueError:
                pass
        pm.free()
        bm.verts.ensure_lookup_table(); bm.edges.ensure_lookup_table(); bm.faces.ensure_lookup_table()
        loops = [l for l in hf.boundary_loops(bm) if (hf.loop_centroid(l) - cv).length <= hf.CUT_RADIUS[ring] + CONNECTOR_STATION_M]
        if len(loops) != 2:
            report[ring] = {"error": "expected 2 loops near the ring, found %d" % len(loops)}
            continue
        side = [float((hf.loop_centroid(l) - cv).dot(Vector(n))) for l in loops]
        body_loop = loops[int(np.argmin(side))]
        part_loop = loops[int(np.argmax(side))]
        pts = rings[ring]["loop"]["ordered_points_m"]
        ring_verts = [bm.verts.new(Vector(p)) for p in pts]
        ring_edges = []
        for i in range(len(ring_verts)):
            a, b = ring_verts[i], ring_verts[(i + 1) % len(ring_verts)]
            ring_edges.append(bm.edges.get((a, b)) or bm.edges.new((a, b)))
        made = 0
        errors = []
        for loop, tag in ((body_loop, "body"), (part_loop, "part")):
            try:
                res = bmesh.ops.bridge_loops(bm, edges=list(loop) + list(ring_edges))
                faces = res.get("faces", [])
                ngons = [f for f in faces if len(f.verts) > 3]
                if ngons:
                    bmesh.ops.triangulate(bm, faces=ngons)
                made += len(faces)
            except Exception as problem:
                errors.append("%s: %s" % (tag, str(problem)[:120]))
        bm.verts.ensure_lookup_table(); bm.edges.ensure_lookup_table(); bm.faces.ensure_lookup_table()
        report[ring] = {"ring_points": len(pts), "body_loop_edges": len(body_loop), "part_loop_edges": len(part_loop),
                        "connector_faces": made, "errors": errors,
                        "station_m": CONNECTOR_STATION_M}
        bpy.data.objects.remove(parts[pname], do_unlink=True)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    # connector triangle count = faces touching a ring vertex band
    hf._write(bm, body)
    return report


# ---------------------------------------------------------------------
# structured shells
# ---------------------------------------------------------------------
def _frame(axis):
    axis = axis / np.linalg.norm(axis)
    ref = np.array([0.0, 0.0, 1.0]) if abs(axis[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(axis, ref); u /= np.linalg.norm(u)
    w = np.cross(axis, u)
    return axis, u, w


def _ray(tree, origin, direction, limit=0.4):
    from mathutils import Vector

    hit = tree.ray_cast(Vector(origin), Vector(direction), limit)
    return None if hit[0] is None else float(hit[3])


def _closed_from_grid(name, outer, inner, wrap_theta, material=None):
    """Outer/inner node grids (n_a x n_b x 3) -> one closed manifold mesh.
    wrap_theta: the a-axis is periodic (rings). Otherwise rims close all
    four sides."""
    import bmesh
    import bpy

    n_a, n_b = outer.shape[0], outer.shape[1]
    bm = bmesh.new()
    vo = [[bm.verts.new(outer[i, j]) for j in range(n_b)] for i in range(n_a)]
    vi = [[bm.verts.new(inner[i, j]) for j in range(n_b)] for i in range(n_a)]
    a_range = range(n_a) if wrap_theta else range(n_a - 1)
    for i in a_range:
        i2 = (i + 1) % n_a
        for j in range(n_b - 1):
            bm.faces.new([vo[i][j], vo[i2][j], vo[i2][j + 1], vo[i][j + 1]])
            bm.faces.new([vi[i][j + 1], vi[i2][j + 1], vi[i2][j], vi[i][j]])
    # rims along the b-ends
    for i in a_range:
        i2 = (i + 1) % n_a
        bm.faces.new([vi[i][0], vi[i2][0], vo[i2][0], vo[i][0]])
        bm.faces.new([vo[i][n_b - 1], vo[i2][n_b - 1], vi[i2][n_b - 1], vi[i][n_b - 1]])
    if not wrap_theta:
        for j in range(n_b - 1):
            bm.faces.new([vo[0][j], vo[0][j + 1], vi[0][j + 1], vi[0][j]])
            bm.faces.new([vi[n_a - 1][j], vi[n_a - 1][j + 1], vo[n_a - 1][j + 1], vo[n_a - 1][j]])
    bmesh.ops.triangulate(bm, faces=list(bm.faces))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh); bm.free()
    mesh.update(); mesh.calc_loop_triangles()
    if material is not None:
        mesh.materials.append(material)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def _polar_closed(name, centre_o, centre_i, outer, inner, material=None):
    """Disc grids (n_theta x n_r-1 rings) plus a centre vertex each."""
    import bmesh
    import bpy

    n_t, n_r1 = outer.shape[0], outer.shape[1]
    bm = bmesh.new()
    co = bm.verts.new(centre_o); ci = bm.verts.new(centre_i)
    vo = [[bm.verts.new(outer[i, j]) for j in range(n_r1)] for i in range(n_t)]
    vi = [[bm.verts.new(inner[i, j]) for j in range(n_r1)] for i in range(n_t)]
    for i in range(n_t):
        i2 = (i + 1) % n_t
        bm.faces.new([co, vo[i][0], vo[i2][0]])
        bm.faces.new([ci, vi[i2][0], vi[i][0]])
        for j in range(n_r1 - 1):
            bm.faces.new([vo[i][j], vo[i2][j], vo[i2][j + 1], vo[i][j + 1]])
            bm.faces.new([vi[i][j + 1], vi[i2][j + 1], vi[i2][j], vi[i][j]])
        bm.faces.new([vo[i][n_r1 - 1], vo[i2][n_r1 - 1], vi[i2][n_r1 - 1], vi[i][n_r1 - 1]])
    bmesh.ops.triangulate(bm, faces=list(bm.faces))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh); bm.free()
    mesh.update(); mesh.calc_loop_triangles()
    if material is not None:
        mesh.materials.append(material)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def build_ring(name, spec, bones, master_tree, body_tree, material):
    """theta x station torus: outer radius from the target, inner radius =
    body radius (3-ray stencil max) + clearance; outer >= inner + min thickness."""
    axis_name = spec["axis"]
    if axis_name == "neck:vertical":
        origin0 = np.array([CHOKER_AXIS_XY[0], CHOKER_AXIS_XY[1], 0.0]); axis = np.array([0.0, 0.0, 1.0])
        stations = np.linspace(spec["z"][0], spec["z"][1], spec["n_s"])
        def origin_at(s):
            return origin0 + axis * s
    elif axis_name.endswith(":vertical"):
        bone = axis_name.split(":")[0]
        tail = bones[bone][1]
        origin0 = np.array([tail[0], tail[1], 0.0]); axis = np.array([0.0, 0.0, 1.0])
        stations = np.linspace(spec["z"][0], spec["z"][1], spec["n_s"])
        def origin_at(s):
            return origin0 + axis * s
    else:
        head, tail = bones[axis_name]
        axis = tail - head
        origin0 = head
        stations = np.linspace(spec["t"][0], spec["t"][1], spec["n_s"])
        axis = axis / np.linalg.norm(axis)
        def origin_at(s):
            return origin0 + axis * s
    axis, u, w = _frame(axis)
    n_t, n_s = spec["n_theta"], spec["n_s"]
    outer = np.zeros((n_t, n_s, 3)); inner = np.zeros((n_t, n_s, 3))
    misses, raised = 0, 0
    dtheta = 2 * math.pi / n_t
    for j, s in enumerate(stations):
        o = origin_at(s)
        for i in range(n_t):
            th = i * dtheta
            d = math.cos(th) * u + math.sin(th) * w
            r_m = _ray(master_tree, o, d)
            # body radius: max over a stencil of +-half a step in theta and station
            r_b = 0.0
            for dth in (-0.5 * dtheta, 0.0, 0.5 * dtheta):
                dd = math.cos(th + dth) * u + math.sin(th + dth) * w
                for ds in (-0.5, 0.0, 0.5):
                    oo = origin_at(s + ds * (stations[1] - stations[0]) if n_s > 1 else s)
                    rb = _ray(body_tree, oo, dd)
                    if rb is not None:
                        r_b = max(r_b, rb)
            if r_b <= 0.0:
                raise common.JobError("%s: no body surface on the ray at theta %d station %d" % (name, i, j))
            if r_m is None:
                misses += 1
                r_m = r_b + CLEARANCE_M + MIN_THICKNESS_M
            r_i = r_b + CLEARANCE_M
            r_o = r_m
            if r_o < r_i + MIN_THICKNESS_M:
                r_o = r_i + MIN_THICKNESS_M; raised += 1
            outer[i, j] = o + d * r_o
            inner[i, j] = o + d * r_i
    obj = _closed_from_grid(name, outer, inner, wrap_theta=True, material=material)
    return obj, {"kind": "ring", "n_theta": n_t, "n_s": n_s, "target_misses": misses, "nodes_raised_for_clearance": raised,
                 "triangles": len(obj.data.loop_triangles)}


def _poly_ray_hits(cx, cz, dx, dz, poly):
    """Distances along the 2D ray (cx,cz)+t*(dx,dz) where it crosses polygon edges."""
    hits = []
    n = len(poly)
    for k in range(n):
        x1, z1 = poly[k]; x2, z2 = poly[(k + 1) % n]
        ex, ez = x2 - x1, z2 - z1
        den = dx * ez - dz * ex
        if abs(den) < 1e-12:
            continue
        t = ((x1 - cx) * ez - (z1 - cz) * ex) / den
        s = ((x1 - cx) * dz - (z1 - cz) * dx) / den
        if t > 0 and 0.0 <= s <= 1.0:
            hits.append(t)
    return sorted(hits)


def _circle_ray_hits(cx, cz, dx, dz, hx, hz, r):
    fx, fz = cx - hx, cz - hz
    b = 2 * (fx * dx + fz * dz); c = fx * fx + fz * fz - r * r
    disc = b * b - 4 * c
    if disc < 0:
        return []
    sq = math.sqrt(disc)
    return sorted(t for t in ((-b - sq) / 2, (-b + sq) / 2) if t > 0)


def _front_pair(x, z, master_tree, body_tree, stencil):
    """Front-most target depth and the SHALLOWEST body depth on a stencil
    (front is -y). Returns (y_target, y_body) or None."""
    y_m = _ray(master_tree, (x, -0.8, z), (0, 1, 0), 1.6)
    if y_m is None:
        return None
    y_b = None
    for dx, dz in stencil:
        yb = _ray(body_tree, (x + dx, -0.8, z + dz), (0, 1, 0), 1.6)
        if yb is not None:
            y_b = yb if y_b is None else min(y_b, yb)
    if y_b is None:
        return None
    return -0.8 + y_m, -0.8 + y_b


def _depths(y_t, y_b):
    """Outer/inner y for a front-facing heightfield node: inner sits
    CLEARANCE in front of the body, outer at the target unless that is
    not thick enough in front of the inner wall."""
    y_i = y_b - CLEARANCE_M
    y_o = min(y_t, y_i - MIN_THICKNESS_M)
    return y_o, y_i, (y_t > y_i - MIN_THICKNESS_M)


def build_plate(master_tree, body_tree, material):
    cx, cz = PLATE["centre_xz"]
    th0, th1 = (math.radians(t) for t in PLATE["theta_deg"])
    n_t, n_r = PLATE["n_theta"], PLATE["n_r"]
    outer = np.zeros((n_t, n_r, 3)); inner = np.zeros((n_t, n_r, 3))
    raised, spacing = 0, 0.004
    stencil = [(dx, dz) for dx in (-spacing, 0, spacing) for dz in (-spacing, 0, spacing)]
    hx, hz = PLATE["hole_centre_xz"]
    for i in range(n_t):
        th = th0 + (th1 - th0) * i / (n_t - 1)
        dx, dz = math.sin(th), -math.cos(th)      # 0 = straight down
        hits = _poly_ray_hits(cx, cz, dx, dz, PLATE["polygon_xz"])
        if len(hits) < 2:
            raise common.JobError("plate ray %d misses the outline" % i)
        r_top, r_bot = hits[0], hits[-1]
        circ = _circle_ray_hits(cx, cz, dx, dz, hx, hz, PLATE["hole_radius"])
        if circ and circ[0] < r_bot:
            r_bot = circ[0]
        for j in range(n_r):
            r = r_top + (r_bot - r_top) * j / (n_r - 1)
            x, z = cx + dx * r, cz + dz * r
            pair = _front_pair(x, z, master_tree, body_tree, stencil)
            if pair is None:
                raise common.JobError("plate node (%d,%d) found no surface" % (i, j))
            y_o, y_i, up = _depths(*pair)
            raised += int(up)
            outer[i, j] = (x, y_o, z); inner[i, j] = (x, y_i, z)
    obj = _closed_from_grid("af_comp_pectoral-plate", outer, inner, wrap_theta=False, material=material)
    return obj, {"kind": "radial-grid", "n_theta": n_t, "n_r": n_r, "nodes_raised_for_clearance": raised,
                 "triangles": len(obj.data.loop_triangles)}


def build_medallion(master_tree, body_tree, material):
    cx, cz = MEDALLION["centre_xz"]; R = MEDALLION["radius"]
    n_t, n_r = MEDALLION["n_theta"], MEDALLION["n_r"]
    spacing = 0.003
    stencil = [(dx, dz) for dx in (-spacing, 0, spacing) for dz in (-spacing, 0, spacing)]
    pair = _front_pair(cx, cz, master_tree, body_tree, stencil)
    y_o, y_i, up = _depths(*pair)
    centre_o, centre_i = (cx, y_o, cz), (cx, y_i, cz)
    outer = np.zeros((n_t, n_r - 1, 3)); inner = np.zeros((n_t, n_r - 1, 3))
    raised = int(up)
    for i in range(n_t):
        th = 2 * math.pi * i / n_t
        for j in range(1, n_r):
            r = R * j / (n_r - 1)
            x, z = cx + r * math.cos(th), cz + r * math.sin(th)
            pair = _front_pair(x, z, master_tree, body_tree, stencil)
            if pair is None:
                raise common.JobError("medallion node (%d,%d) found no surface" % (i, j))
            y_o, y_i, up = _depths(*pair)
            raised += int(up)
            outer[i, j - 1] = (x, y_o, z); inner[i, j - 1] = (x, y_i, z)
    obj = _polar_closed("af_comp_medallion", centre_o, centre_i, outer, inner, material=material)
    return obj, {"kind": "polar-grid", "n_theta": n_t, "n_r": n_r, "nodes_raised_for_clearance": raised,
                 "triangles": len(obj.data.loop_triangles)}


def build_pendant(master_tree, body_tree, material):
    cx, cz = PENDANT["centre_xz"]
    th0, th1 = (math.radians(t) for t in PENDANT["theta_deg"])
    n_t, n_r = PENDANT["n_theta"], PENDANT["n_r"]
    spacing = 0.002
    stencil = [(dx, dz) for dx in (-spacing, 0, spacing) for dz in (-spacing, 0, spacing)]
    outer = np.zeros((n_t, n_r, 3)); inner = np.zeros((n_t, n_r, 3))
    raised = 0
    for i in range(n_t):
        th = th0 + (th1 - th0) * i / (n_t - 1)
        dx, dz = math.sin(th), -math.cos(th)
        hits = _poly_ray_hits(cx, cz, dx, dz, PENDANT["polygon_xz"])
        r_a = PENDANT["r"][0]
        r_b = hits[-1] if hits else r_a + 0.02
        for j in range(n_r):
            r = r_a + (r_b - r_a) * j / (n_r - 1)
            x, z = cx + dx * r, cz + dz * r
            pair = _front_pair(x, z, master_tree, body_tree, stencil)
            if pair is None:
                raise common.JobError("pendant node (%d,%d) found no surface" % (i, j))
            y_o, y_i, up = _depths(*pair)
            raised += int(up)
            outer[i, j] = (x, y_o, z); inner[i, j] = (x, y_i, z)
    obj = _closed_from_grid("af_comp_pendant", outer, inner, wrap_theta=False, material=material)
    return obj, {"kind": "radial-grid", "n_theta": n_t, "n_r": n_r, "nodes_raised_for_clearance": raised,
                 "triangles": len(obj.data.loop_triangles)}


def build_chain(master_tree, body_tree, material):
    pts = np.array(CHAIN["points_xz"])
    # resample the polyline evenly in s
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    n_s, n_w = CHAIN["n_s"], CHAIN["n_w"]
    ss = np.linspace(0.0, cum[-1], n_s)
    xz = np.stack([np.interp(ss, cum, pts[:, 0]), np.interp(ss, cum, pts[:, 1])], axis=1)
    tang = np.gradient(xz, axis=0); tang /= np.linalg.norm(tang, axis=1)[:, None]
    normal2 = np.stack([-tang[:, 1], tang[:, 0]], axis=1)
    hw = CHAIN["half_width"]
    spacing = 0.002
    stencil = [(dx, dz) for dx in (-spacing, 0, spacing) for dz in (-spacing, 0, spacing)]
    outer = np.zeros((n_s, n_w, 3)); inner = np.zeros((n_s, n_w, 3))
    raised = 0
    for i in range(n_s):
        for j in range(n_w):
            off = -hw + 2 * hw * j / (n_w - 1)
            x, z = xz[i] + normal2[i] * off
            pair = _front_pair(x, z, master_tree, body_tree, stencil)
            if pair is None:
                raise common.JobError("chain node (%d,%d) found no surface" % (i, j))
            y_o, y_i, up = _depths(*pair)
            raised += int(up)
            outer[i, j] = (x, y_o, z); inner[i, j] = (x, y_i, z)
    obj = _closed_from_grid("af_comp_chain-loop", outer, inner, wrap_theta=False, material=material)
    return obj, {"kind": "strip-grid", "n_s": n_s, "n_w": n_w, "nodes_raised_for_clearance": raised,
                 "triangles": len(obj.data.loop_triangles)}


def shell_checks(obj, body_tree, master_tree):
    bm = hf._bm(obj)
    boundary = sum(1 for e in bm.edges if len(e.link_faces) == 1)
    nonman = sum(1 for e in bm.edges if len(e.link_faces) > 2)
    comps = len(hf.components_of(bm))
    bm.free()
    pairs = len(hf.overlap_pairs(obj)[0])
    tree = hf._tree(obj)
    crossings = len(tree.overlap(body_tree))
    # clearance: every vertex to the body; deviation of the OUTER surface from the target
    dmin, dev = None, []
    for v in obj.data.vertices:
        loc, _n, _i, d = body_tree.find_nearest(v.co, 0.05)
        if loc is not None:
            dmin = d if dmin is None else min(dmin, d)
    return {"triangles": len(obj.data.loop_triangles), "components": comps, "boundary_edges": boundary,
            "non_manifold_edges": nonman, "self_intersecting_pairs": pairs, "body_crossings": crossings,
            "min_vertex_to_body_mm": round(dmin * 1000, 3) if dmin is not None else None}


# ---------------------------------------------------------------------
# boards
# ---------------------------------------------------------------------
def _shoot(out_dir, operation, tag, obj_names, cameras, boards, treatments=("clay", "wireframe"), tile="body"):
    import bpy

    subject_of = {n: "candidate" for n in obj_names}
    for treatment in treatments:
        render_common.configure_scene(treatment="clay", resolution=render_common.BOARD_RESOLUTION)
        extra = (render_common.wireframe_modifier() if treatment == "wireframe" else [])
        for vname, cam in cameras.items():
            image = out_dir / f"{tag}-{vname}-{treatment}-{operation}.png"
            boards[f"{tag}|{vname}|{treatment}"] = {
                "path": str(image), "subject": "candidate", "treatment": treatment,
                "block": render_common.render_to(image, cam, treatment="clay", allow_list=list(obj_names),
                                                 subject="candidate", tile=tile, subject_of=subject_of)}
        for o, mod in extra:
            o.modifiers.remove(mod)


def choker_section_board(body, choker, out_dir, operation):
    """A REAL section: copies of body and choker bisected at x=0, the x<0
    half discarded, rendered orthographically from -x."""
    import bmesh
    import bpy
    from mathutils import Vector

    halves = []
    for src in (body, choker):
        cp = src.copy(); cp.data = src.data.copy(); cp.name = src.name + "_section"
        bpy.context.scene.collection.objects.link(cp)
        bm = hf._bm(cp)
        bmesh.ops.bisect_plane(bm, geom=list(bm.verts) + list(bm.edges) + list(bm.faces), dist=1e-6,
                               plane_co=Vector((0, 0, 0)), plane_no=Vector((1, 0, 0)), clear_inner=True, clear_outer=False)
        hf._write(bm, cp)
        halves.append(cp)
    cam_data = bpy.data.cameras.new("af_section_cam"); cam_data.type = "ORTHO"; cam_data.ortho_scale = 0.22
    cam_data.clip_start = 0.01; cam_data.clip_end = 3.0
    cam = bpy.data.objects.new("af_section_cam", cam_data); bpy.context.scene.collection.objects.link(cam)
    cam.location = Vector((-1.0, -0.10, 0.53))
    cam.rotation_euler = Vector((-1.0, 0.0, 0.0)).to_track_quat("Z", "Y").to_euler()
    render_common.configure_scene(treatment="clay", resolution=render_common.BOARD_RESOLUTION)
    image = out_dir / f"choker-section-{operation}.png"
    block = render_common.render_to(image, cam, treatment="clay", allow_list=[h.name for h in halves], subject="candidate",
                                    tile="body", subject_of={h.name: "candidate" for h in halves})
    # measured clearance ON the section plane: choker section vertices to the body section
    btree = hf._tree(halves[0])
    ds = []
    for v in halves[1].data.vertices:
        if abs(v.co.x) < 0.002:
            loc, _n, _i, d = btree.find_nearest(v.co, 0.05)
            if loc is not None:
                ds.append(d)
    for h in halves:
        bpy.data.objects.remove(h, do_unlink=True)
    return {"path": str(image), "block": block, "section_plane": "x = 0, x<0 discarded, orthographic from -x",
            "section_clearance_mm": {"min": round(min(ds) * 1000, 3) if ds else None, "vertices": len(ds)}}


# ---------------------------------------------------------------------
# the stage
# ---------------------------------------------------------------------
def run_feature_clean(job: dict) -> dict:
    import bmesh
    import bpy
    from mathutils import Vector
    from blender_scripts.authoring import stage_report
    from factory.qa import writerprovenance

    owner = assert_inherited_transaction("lord_z hybrid_clean")
    started = time.time()
    operation = str(job.get("operation_id") or "unset")
    out_dir = Path(job["staging"]) / "stage-f4-clean"
    out_dir.mkdir(parents=True, exist_ok=True)
    timeline, problems, boards = [], [], {}

    def mark(what):
        timeline.append({"t_s": round(time.time() - started, 1), "step": what})

    prepared = Path(job["prepared_blend"])
    prepared_sha, _ = common.sha256_file(prepared)
    snapshots = common.require_snapshots(job)
    glb = next((s for s in snapshots if "model.glb" in str(s.path)), None)
    glb_sha, _ = common.sha256_file(Path(glb.path))
    contract = retopo_head.load_contract(job["repo_root"])
    offset = np.array(contract["interfaces"]["frame"]["candidate_to_master_offset_m"], dtype=np.float64)
    rings = {"neck": contract["interfaces"]["neck"], "wrist-left": contract["interfaces"]["wrist-left"],
             "wrist-right": contract["interfaces"]["wrist-right"]}
    planes = {k: hf.plane_of(v) for k, v in rings.items()}
    with bpy.data.libraries.load(str(prepared), link=False) as (src, dst):
        dst.objects = [n for n in src.objects if n in ("af_master", "af_body_B", "af_head", "af_hand-left", "af_hand-right")]
    loaded = {o.name: o for o in dst.objects if o is not None}
    for o in loaded.values():
        bpy.context.scene.collection.objects.link(o)
    bpy.context.view_layer.update()
    master = loaded["af_master"]; body = loaded["af_body_B"]
    parts = {"head": loaded["af_head"], "hand-left": loaded["af_hand-left"], "hand-right": loaded["af_hand-right"]}
    rig = fast_preview.candidate_armature(job["candidate"]["path"])
    segments = [(n, r, h - offset, t - offset) for n, r, h, t in t4_donor.bone_segments(rig)]
    bones = {n: (h, t) for n, _r, h, t in segments}
    for ring, bone in (("neck", "Head"), ("wrist-left", "LeftHand"), ("wrist-right", "RightHand")):
        c, n = planes[ring]
        if float((bones[bone][0] - c) @ n) < 0:
            planes[ring] = (c, -n)
    src_pairs, _sc = hf.overlap_pairs(master)
    pre_pairs = len(hf.overlap_pairs(body)[0])
    before_triangles = len(body.data.loop_triangles) + sum(len(p.data.loop_triangles) for p in parts.values())
    mark("prepared state loaded; body+parts %d tris; body self-intersections %d; master %d" % (before_triangles, pre_pairs, len(src_pairs)))

    # ---- 1. canonical interfaces ------------------------------------------
    joins = canonical_join(body, parts, rings, planes)
    body.name = "af_lord_z_body"
    bare_checks = hf.mesh_checks(body)
    bare_pairs, bare_pair_centres = hf.overlap_pairs(body)
    connector_triangles = len(body.data.loop_triangles) - before_triangles + 0   # net change = connectors minus the two 5 mm rows
    body_triangles = len(body.data.loop_triangles)
    bare = {"joins": joins, "checks": bare_checks, "self_intersecting_pairs": len(bare_pairs),
            "added_vs_master": len(bare_pairs) - len(src_pairs),
            "pair_centres": [list(np.round(bare_pair_centres[a], 4)) for a, _b in bare_pairs[:40]],
            "triangles": body_triangles, "triangles_before_join": before_triangles,
            "net_connector_triangles": connector_triangles}
    for ring, j in joins.items():
        if j.get("error") or j.get("errors"):
            problems.append("join %s: %s" % (ring, j.get("error") or j.get("errors")))
    if bare_checks["disconnected_shards"]["components"] != 1:
        problems.append("bare body is %d components" % bare_checks["disconnected_shards"]["components"])
    if bare_checks["open_borders"]["boundary_edges"]:
        problems.append("bare body has %d boundary edges" % bare_checks["open_borders"]["boundary_edges"])
    if bare_checks["non_manifold"]["edges"]:
        problems.append("bare body has %d non-manifold edges" % bare_checks["non_manifold"]["edges"])
    if len(bare_pairs) > len(src_pairs):
        problems.append("bare body: %d self-intersecting pairs vs the master's %d" % (len(bare_pairs), len(src_pairs)))
    mark("canonical join: %s; pairs %d" % (json.dumps(bare_checks), len(bare_pairs)))

    # bare assembly boards
    cams = {}
    cams["neck-front"] = hf._place_camera("bare-neck-front", (0.0, -0.10, 0.54), (0.0, -1.0, 0.15), 0.26, focal=85.0)
    cams["neck-side"] = hf._place_camera("bare-neck-side", (0.0, -0.10, 0.54), (1.0, -0.2, 0.1), 0.26, focal=85.0)
    cams["neck-back"] = hf._place_camera("bare-neck-back", (0.0, -0.08, 0.54), (0.0, 1.0, 0.15), 0.26, focal=85.0)
    cams["wrist-left"] = hf._place_camera("bare-wrist-left", tuple(planes["wrist-left"][0]), (0.3, -0.9, 0.3), 0.16, focal=85.0)
    cams["wrist-right"] = hf._place_camera("bare-wrist-right", tuple(planes["wrist-right"][0]), (-0.3, -0.9, 0.3), 0.16, focal=85.0)
    lo = np.array(body.bound_box).min(axis=0); hi = np.array(body.bound_box).max(axis=0)
    cams["front"] = hf._place_camera("bare-front", tuple((lo + hi) / 2), (0.0, -1.0, 0.0), float((hi - lo).max()) * 1.05, focal=50.0)
    _shoot(out_dir, operation, "bare", [body.name], cams, boards)
    mark("bare boards rendered")

    body_tree = hf._tree(body)
    master_tree = hf._tree(master)
    # ---- 2. ledger BEFORE features --------------------------------------------
    led = ledger(max(0, connector_triangles))
    led["measured_body_after_join"] = body_triangles
    led["planned_whole_measured"] = body_triangles + FIXED_TRIANGLES["functional"] + led["features_total"]
    common.write_json_lf(out_dir / f"ledger-{operation}.json", led, exclusive=True)
    if not led["within_allowance"] or led["planned_whole_measured"] > CEILING - RESERVE:
        problems.append("ledger: connectors + features %d against an allowance of %d (planned whole %d)"
                        % (led["connectors_plus_features"], FEATURE_ALLOWANCE, led["planned_whole_measured"]))
    mark("ledger: %d features + %d connectors of %d" % (led["features_total"], led["connectors"], FEATURE_ALLOWANCE))

    bare_passes = not problems
    comps, comp_reports, choker_section = {}, {}, None
    if bare_passes:
        # ---- 3. structured features -----------------------------------------------
        material = master.data.materials[0] if master.data.materials else None
        specs = {}
        for name, spec in RING_FEATURES.items():
            specs[name] = spec
            if spec.get("mirror"):
                m = dict(spec); m["mirror"] = None
                m["axis"] = spec["axis"].replace("Left", "Right")
                specs[spec["mirror"]] = m
        for name, spec in specs.items():
            obj, rep_ = build_ring("af_comp_" + name, spec, bones, master_tree, body_tree, material)
            comps[name] = obj; comp_reports[name] = rep_
        for name, fn in (("pectoral-plate", build_plate), ("medallion", build_medallion), ("pendant", build_pendant),
                         ("chain-loop", build_chain)):
            obj, rep_ = fn(master_tree, body_tree, material)
            comps[name] = obj; comp_reports[name] = rep_
        mark("features built: %d" % len(comps))
        for name, obj in comps.items():
            chk = shell_checks(obj, body_tree, master_tree)
            comp_reports[name]["checks"] = chk
            if chk["components"] != 1 or chk["boundary_edges"] or chk["non_manifold_edges"]:
                problems.append("%s: components %d, boundary %d, non-manifold %d" % (name, chk["components"], chk["boundary_edges"], chk["non_manifold_edges"]))
            if chk["self_intersecting_pairs"]:
                problems.append("%s: %d self-intersecting pairs" % (name, chk["self_intersecting_pairs"]))
            if chk["body_crossings"]:
                problems.append("%s crosses the body in %d face pairs" % (name, chk["body_crossings"]))
            if chk["min_vertex_to_body_mm"] is not None and chk["min_vertex_to_body_mm"] < CLEARANCE_M * 1000 * 0.9:
                problems.append("%s: minimum clearance %.3f mm" % (name, chk["min_vertex_to_body_mm"]))
        trees = {k: hf._tree(o) for k, o in comps.items()}
        comp_vs_comp = {}
        names = sorted(trees)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                k = len(trees[a].overlap(trees[b]))
                if k:
                    comp_vs_comp[a + "|" + b] = k
                    problems.append("%s and %s cross in %d face pairs" % (a, b, k))
        mark("feature gates evaluated")
        # feature-isolation boards + choker section
        iso_cams = {"front": cams["front"], "jewellery": hf._place_camera("iso-jewellery", (0.0, -0.15, 0.42), (0.0, -1.0, 0.1), 0.34, focal=85.0),
                    "arm-left": hf._place_camera("iso-arm-left", (0.47, -0.12, 0.12), (0.0, -1.0, 0.0), 0.36, focal=85.0),
                    "boots": hf._place_camera("iso-boots", (0.0, -0.08, -0.79), (0.0, -1.0, 0.0), 0.44, focal=85.0)}
        _shoot(out_dir, operation, "features", [o.name for o in comps.values()], iso_cams, boards)
        choker_section = choker_section_board(body, comps["collar-choker"], out_dir, operation)
        boards["choker-section"] = choker_section
        mark("isolation boards + section rendered")
    else:
        comp_vs_comp = {}

    # ---- functional objects, totals, full boards ------------------------------------------
    working, frames = hf.functional_objects_master_frame(job["candidate"]["path"], offset)
    functional = sum(len(o.data.loop_triangles) for o in working.values())
    comp_triangles = sum(len(c.data.loop_triangles) for c in comps.values())
    whole = body_triangles + comp_triangles + functional
    if whole > CEILING - RESERVE:
        problems.append("whole %d exceeds %d (ceiling minus reserve)" % (whole, CEILING - RESERVE))
    display = hr.assembled_copy("af_clean_display", [body] + list(comps.values()) + list(working.values()))
    cameras = fast_preview.frame_cameras(display, segments, np.zeros(3))
    cameras = {k: v for k, v in cameras.items() if k in CLEAN_VIEWS}
    for treatment in ("textured", "clay", "wireframe"):
        engine_treatment = "textured" if treatment == "textured" else "clay"
        render_common.configure_scene(treatment=engine_treatment, resolution=render_common.BOARD_RESOLUTION)
        extra = (render_common.wireframe_modifier() if treatment == "wireframe" else [])
        for name in cameras:
            subjects = (("candidate", display, "candidate"), ("meshy-target", master, "target"))
            if treatment == "textured":
                subjects = (("meshy-target", master, "target"),)
            for subject, obj, tag in subjects:
                image = out_dir / f"{tag}-{name}-{treatment}-{operation}.png"
                boards[f"{tag}|{name}|{treatment}"] = {
                    "path": str(image), "subject": subject, "treatment": treatment,
                    "block": render_common.render_to(image, cameras[name], treatment=engine_treatment,
                                                     allow_list=[obj.name], subject=subject,
                                                     tile="whole-character", subject_of={obj.name: subject})}
        for obj, mod in extra:
            obj.modifiers.remove(mod)
    bpy.data.objects.remove(display, do_unlink=True)
    mark("full boards rendered")

    blend = Path(job["staging"]) / "candidate.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend), copy=False, compress=True)
    report_path = stage_report.write_stage_report(blend, "lord_z hybrid_clean",
                                                  extra={"operation_id": operation, "verdict": "REFUSED" if problems else "BUILT"})
    blend_sha, blend_bytes = common.sha256_file(blend)
    receipt = {
        "schema": RECEIPT_SCHEMA, "action": "feature-clean", "route": "HYBRID_FEATURE_LAYER / ROUTE C",
        "stage": "F4 -- canonical interfaces + structured feature shells, one bounded clean-topology attempt",
        "instrument": INSTRUMENT, "instrument_version": INSTRUMENT_VERSION,
        "operation_id": operation, "avatar_id": job.get("avatar_id"),
        "blender_version": common.blender_version(), "transaction_owner_sha256": owner,
        "writer_provenance": writerprovenance.survey(job["repo_root"]),
        "prepared_from": {"operation": job.get("prepared_operation"), "blend": str(prepared), "sha256": prepared_sha},
        "appearance_authority": {"path": str(glb.path), "sha256": glb_sha},
        "rig_authority": {"path": str(job["candidate"]["path"]), "sha256": job["candidate"]["sha256"]},
        "interfaces": {k: {"ring_points": len(rings[k]["loop"]["ordered_points_m"]), "digest": rings[k]["loop"]["digest"]} for k in rings},
        "bare_assembly": bare, "bare_passes": bare_passes,
        "ledger": led, "features": comp_reports, "component_vs_component_crossings": comp_vs_comp,
        "choker_section": choker_section, "bake_only": BAKE_ONLY,
        "functional_objects": {n: len(o.data.loop_triangles) for n, o in working.items()},
        "triangles": {"body_with_head_hands_connectors": body_triangles, "features": comp_triangles, "functional": functional,
                      "whole": whole, "ceiling": CEILING, "reserve_untouched": RESERVE},
        "boards": boards,
        "candidate_blend": {"path": str(blend), "sha256": blend_sha, "bytes": blend_bytes, "stage_report": str(report_path)},
        "timeline": timeline, "problems": problems,
        "verdict": "REFUSED" if problems else "CLEAN_CANDIDATE_BUILT",
        "approves": "NOTHING. Gary judges the visible form from the boards.",
        "seconds": round(time.time() - started, 3), "wrote_blend": True, "mutated_sources": False,
    }
    common.write_json_lf(job["receipt"], receipt, exclusive=True)
    return receipt
