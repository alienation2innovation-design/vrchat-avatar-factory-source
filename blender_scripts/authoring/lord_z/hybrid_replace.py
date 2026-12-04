# -*- coding: utf-8 -*-
"""HYBRID_FEATURE_LAYER -- one bounded SURFACE_REPLACEMENT pass
(Gary's Route C ruling, 2026-09-20).

Two constructions, both stitched into ONE continuous surface:

  CANONICAL CONNECTORS v2. Each terminal side loop (body and part) is
  rebuilt to the contract count -- neck 32, wrists 24 -- by shortest-
  edge collapse on the loop, redistributed to equal arc length, phase-
  and winding-matched to the contract ring, and joined to the ring by a
  structured QUAD annulus. Only the two adjacent rows are relaxed; the
  ring coordinates are the contract's. The gate compares intersection
  PAIR IDENTITY before and after the join: any new pair refuses.

  SURFACE REPLACEMENT. Where the F4 evidence proved clearance impossible
  (pectoral assembly, choker, upper boot rings, anklets) the body faces
  inside a conservative inset of the approved footprint are DELETED, the
  opening loop is rebuilt to the feature grid's perimeter count, and
  the feature is built as the new exterior surface whose boundary IS
  the opening loop -- shared vertices, no hidden layer, no inner wall,
  no cap. Cuff rims and upper-arm bands, which proved positive clearance
  and zero crossings in F4, stay separate shells built the same way.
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
from blender_scripts.authoring.lord_z import hybrid_clean as hc
from blender_scripts.authoring.lord_z import hybrid_feature as hf
from blender_scripts.authoring.lord_z import hybrid_retopo as hr
from blender_scripts.authoring.lord_z import render_common
from blender_scripts.authoring.lord_z import retopo_head
from blender_scripts.authoring.lord_z import t4_donor

RECEIPT_SCHEMA = "af-lord-z-hybrid-replace/1"
INSTRUMENT = "hybrid_replace"
INSTRUMENT_VERSION = "1"

CEILING_ESTIMATE = 66918      # Gary: keep the written estimate
RESERVE = 1505
CEILING = 70000
FEATURE_LEDGER_MAX = 6540     # replacements may not exceed the existing feature ledger
STATION_M = 0.005
RELAX_ROWS = 2
FOOTPRINT_INSET_M = 0.005

#: replacement footprints (master frame). The pectoral outline is one
#: closed polygon: the plate's top arc and sides, the chain's outer edge
#: and the pendant tip -- the chest skin the chain encloses is replaced
#: by target-sampled skin at grid resolution.
PECTORAL = {
    "centre_xz": [0.0, 0.56], "theta_deg": [-58.0, 58.0], "n_theta": 44, "n_r": 20,
    "polygon_xz": [[-0.104, 0.505], [-0.07, 0.495], [-0.035, 0.472], [0.0, 0.462], [0.035, 0.472], [0.07, 0.495], [0.104, 0.505],
                   [0.104, 0.44], [0.095, 0.395], [0.08, 0.365], [0.07, 0.345], [0.062, 0.322], [0.054, 0.302], [0.038, 0.288],
                   [0.02, 0.280], [0.008, 0.276], [0.0, 0.275], [-0.008, 0.276], [-0.02, 0.280], [-0.038, 0.288], [-0.054, 0.302],
                   [-0.062, 0.322], [-0.07, 0.345], [-0.08, 0.365], [-0.095, 0.395], [-0.104, 0.44]],
    "front_y_max": -0.05,
}
RING_REPLACEMENTS = {
    "collar-choker": {"axis": "neck:vertical", "z": [0.512, 0.551], "n_theta": 40, "n_s": 5, "r_max": 0.12},
    "boot-ring-upper-left": {"axis": "LeftLowerLeg:vertical", "z": [-0.767, -0.749], "n_theta": 24, "n_s": 4, "r_max": 0.16,
                             "mirror": "boot-ring-upper-right"},
    "boot-ring-anklets-left": {"axis": "LeftLowerLeg:vertical", "z": [-0.822, -0.786], "n_theta": 24, "n_s": 5, "r_max": 0.16,
                               "mirror": "boot-ring-anklets-right"},
}
SEPARATE_SHELLS = {k: v for k, v in hc.RING_FEATURES.items() if k.startswith("cuff-rim") or k.startswith("upper-arm")}
BAKE_ONLY = hc.BAKE_ONLY


# ---------------------------------------------------------------------
# loop tools
# ---------------------------------------------------------------------
def ordered_loop_verts(loop_edges):
    """Edges of one closed boundary loop -> ordered vertex list."""
    adj = {}
    for e in loop_edges:
        a, b = e.verts
        adj.setdefault(a, []).append(b); adj.setdefault(b, []).append(a)
    start = loop_edges[0].verts[0]
    out = [start]
    prev, cur = None, start
    while True:
        nxts = [v for v in adj[cur] if v is not prev]
        if not nxts:
            break
        nxt = nxts[0]
        if nxt is start:
            break
        out.append(nxt); prev, cur = cur, nxt
        if len(out) > len(loop_edges) + 2:
            break
    return out


def resample_loop(bm, verts, count):
    """Collapse (or split) a closed vertex loop IN PLACE to exactly
    `count` vertices, then slide them to equal arc length."""
    import bmesh
    from mathutils import Vector

    verts = list(verts)
    guard = 0
    while len(verts) > count and guard < 10000:
        guard += 1
        n = len(verts)
        lengths = [(verts[i].co - verts[(i + 1) % n].co).length for i in range(n)]
        i = int(np.argmin(lengths))
        a, b = verts[i], verts[(i + 1) % n]
        mid = (a.co + b.co) * 0.5
        bmesh.ops.pointmerge(bm, verts=[a, b], merge_co=mid)
        # one of them survives; find which is still valid
        survivor = a if a.is_valid else b
        verts[i] = survivor
        del verts[(i + 1) % n if (i + 1) % n != i else i]
        verts = [v for v in verts if v.is_valid]
    if len(verts) < count:
        raise common.JobError("loop has %d vertices, fewer than the %d asked; callers size their grids to the opening"
                              % (len(verts), count))
    # equal arc length along the current polygon
    n = len(verts)
    pts = np.array([tuple(v.co) for v in verts])
    seg = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)
    total = float(seg.sum())
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    targets = np.linspace(0.0, total, n, endpoint=False)
    new_pos = []
    for s in targets:
        k = int(np.searchsorted(cum, s, side="right") - 1)
        k = min(max(k, 0), n - 1)
        t = (s - cum[k]) / max(seg[k], 1e-12)
        new_pos.append(pts[k] + (pts[(k + 1) % n] - pts[k]) * t)
    for v, p in zip(verts, new_pos):
        v.co = Vector(p)
    return verts


def best_phase(loop_pts, ring_pts):
    """Cyclic shift and direction that best aligns two equal-count loops."""
    n = len(ring_pts)
    best = None
    for direction in (1, -1):
        seq = loop_pts if direction == 1 else loop_pts[::-1]
        for shift in range(n):
            d = sum(float(np.linalg.norm(np.array(seq[(k + shift) % n]) - np.array(ring_pts[k]))) for k in range(n))
            if best is None or d < best[0]:
                best = (d, direction, shift)
    return best


def aligned(loop_verts, ring_pts):
    d, direction, shift = best_phase([tuple(v.co) for v in loop_verts], ring_pts)
    seq = loop_verts if direction == 1 else loop_verts[::-1]
    n = len(seq)
    return [seq[(k + shift) % n] for k in range(n)], {"total_distance_mm": round(d * 1000, 2), "reversed": direction == -1, "shift": shift}


def quad_annulus(bm, loop_a, loop_b):
    """Structured quads between two equal-count aligned loops."""
    import bmesh

    n = len(loop_a)
    faces = []
    for k in range(n):
        try:
            faces.append(bm.faces.new([loop_a[k], loop_a[(k + 1) % n], loop_b[(k + 1) % n], loop_b[k]]))
        except ValueError:
            pass
    bmesh.ops.triangulate(bm, faces=faces)
    return len(faces)


def relax_rows(bm, seed_verts, fixed, master_tree, rows=RELAX_ROWS, iterations=3):
    """Laplacian relax of `rows` rings of vertices out from `seed_verts`,
    never touching `fixed`; each pass re-projects to the nearest master
    point within 3 mm."""
    from mathutils import Vector

    ring, allv = set(seed_verts), set(seed_verts)
    for _ in range(rows - 1):
        nxt = {o for v in ring for e in v.link_edges for o in e.verts if o not in allv and o not in fixed}
        allv |= nxt; ring = nxt
    movable = [v for v in allv if v not in fixed]
    for _ in range(iterations):
        new = {}
        for v in movable:
            nb = [e.other_vert(v) for e in v.link_edges]
            if nb:
                mean = sum((o.co for o in nb), Vector()) / len(nb)
                new[v] = v.co * 0.5 + mean * 0.5
        for v, p in new.items():
            loc, _n, _i, d = master_tree.find_nearest(p, 0.003)
            v.co = loc if loc is not None else p
    return len(movable)


def pair_keys(pairs, centres):
    return {tuple(sorted((tuple(np.round(centres[a], 5)), tuple(np.round(centres[b], 5))))) for a, b in pairs}


# ---------------------------------------------------------------------
# connectors v2
# ---------------------------------------------------------------------
def remove_flaps(bm):
    """A collapse can leave a sliver triangle hanging off ONE edge (two of
    its edges open, the third shared by three faces): 1.4 mm2 at the nape
    in the first F5 run. Delete such flaps until none remain."""
    import bmesh

    removed = 0
    for _ in range(10):
        flaps = [f for f in bm.faces
                 if sum(1 for e in f.edges if len(e.link_faces) == 1) >= 2
                 and any(len(e.link_faces) > 2 for e in f.edges)]
        if not flaps:
            break
        bmesh.ops.delete(bm, geom=flaps, context="FACES")
        removed += len(flaps)
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
    bm.verts.ensure_lookup_table(); bm.edges.ensure_lookup_table(); bm.faces.ensure_lookup_table()
    return removed


def canonical_connectors_v2(body, parts, rings, planes, master_tree):
    import bmesh
    import bpy
    from mathutils import Vector

    report = {}
    for ring, pname in (("neck", "head"), ("wrist-left", "hand-left"), ("wrist-right", "hand-right")):
        c, n = planes[ring]
        hf.sever(body, c - n * STATION_M, n, hf.CUT_RADIUS[ring], keep_negative=True, what="body back from " + ring)
        hc.strip_boundary_row(parts[pname], c, hf.CUT_RADIUS[ring])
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
        loops = [l for l in hf.boundary_loops(bm) if (hf.loop_centroid(l) - cv).length <= hf.CUT_RADIUS[ring] + 0.02]
        if len(loops) != 2:
            report[ring] = {"error": "expected 2 loops near the ring, found %d" % len(loops)}
            continue
        side = [float((hf.loop_centroid(l) - cv).dot(Vector(n))) for l in loops]
        body_loop = ordered_loop_verts(loops[int(np.argmin(side))])
        part_loop = ordered_loop_verts(loops[int(np.argmax(side))])
        pts = [tuple(p) for p in rings[ring]["loop"]["ordered_points_m"]]
        N = len(pts)
        before = {"body": len(body_loop), "part": len(part_loop)}
        body_loop = resample_loop(bm, body_loop, N)
        part_loop = resample_loop(bm, part_loop, N)
        ring_verts = [bm.verts.new(Vector(p)) for p in pts]
        body_al, ph_b = aligned(body_loop, pts)
        part_al, ph_p = aligned(part_loop, pts)
        fa = quad_annulus(bm, body_al, ring_verts)
        fb = quad_annulus(bm, ring_verts, part_al)
        fixed = set(ring_verts)
        relaxed = relax_rows(bm, body_al + part_al, fixed, master_tree)
        bm.verts.ensure_lookup_table(); bm.edges.ensure_lookup_table(); bm.faces.ensure_lookup_table()
        report[ring] = {"ring_points": N, "loop_vertices_before": before, "loop_vertices_after": {"body": len(body_al), "part": len(part_al)},
                        "phase": {"body": ph_b, "part": ph_p}, "annulus_quads": [fa, fb], "relaxed_vertices": relaxed}
        bpy.data.objects.remove(parts[pname], do_unlink=True)
    flaps = remove_flaps(bm)
    report["_flaps_removed"] = flaps
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    hf._write(bm, body)
    return report


# ---------------------------------------------------------------------
# surface replacement
# ---------------------------------------------------------------------
def _inside_polygon_inset(x, z, poly, inset):
    if not hf._point_in_polygon(np.array([x]), np.array([z]), poly)[0]:
        return False
    n = len(poly)
    for k in range(n):
        ax, az = poly[k]; bx, bz = poly[(k + 1) % n]
        ex, ez = bx - ax, bz - az
        L2 = ex * ex + ez * ez
        t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((x - ax) * ex + (z - az) * ez) / L2))
        px, pz = ax + ex * t, az + ez * t
        if math.hypot(x - px, z - pz) < inset:
            return False
    return True


def replace_pectoral(bm, master_tree, spec):
    """Delete body faces inside the inset pectoral footprint, rebuild the
    opening to the grid perimeter count, build the radial grid with the
    opening as its perimeter and target-sampled interior."""
    import bmesh
    from mathutils import Vector

    poly = spec["polygon_xz"]; cx, cz = spec["centre_xz"]
    n_t, n_r = spec["n_theta"], spec["n_r"]
    doomed = [f for f in bm.faces
              if f.calc_center_median().y < spec["front_y_max"]
              and _inside_polygon_inset(f.calc_center_median().x, f.calc_center_median().z, poly, FOOTPRINT_INSET_M)]
    removed = len(doomed)
    bmesh.ops.delete(bm, geom=doomed, context="FACES")
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
    bm.verts.ensure_lookup_table(); bm.edges.ensure_lookup_table(); bm.faces.ensure_lookup_table()
    centre_guess = Vector((0.0, -0.2, 0.40))
    loops = [l for l in hf.boundary_loops(bm) if (hf.loop_centroid(l) - centre_guess).length < 0.2]
    if len(loops) != 1:
        return {"error": "pectoral opening has %d loops" % len(loops), "removed_faces": removed}
    opening = ordered_loop_verts(loops[0])
    # size the grid to the opening: P = 2*n_t + 2*n_r - 4 <= M, n_r fixed
    M = len(opening)
    if M < 2 * n_r + 20:
        return {"error": "pectoral opening has only %d vertices" % M, "removed_faces": removed}
    n_t = min(n_t, (M - 2 * n_r + 4) // 2)
    P = 2 * n_t + 2 * (n_r - 2)
    opening = resample_loop(bm, opening, P)
    # ideal perimeter slots in xz from the radial parametrisation
    th0, th1 = (math.radians(t) for t in spec["theta_deg"])

    def ray_range(i):
        th = th0 + (th1 - th0) * i / (n_t - 1)
        dx, dz = math.sin(th), -math.cos(th)
        hits = hc._poly_ray_hits(cx, cz, dx, dz, poly)
        if len(hits) < 2:
            raise common.JobError("pectoral ray %d misses the outline" % i)
        return dx, dz, hits[0], hits[-1]
    ideal = {}
    for i in range(n_t):
        dx, dz, r_top, r_bot = ray_range(i)
        for j in range(n_r):
            r = r_top + (r_bot - r_top) * j / (n_r - 1)
            ideal[(i, j)] = (cx + dx * r, cz + dz * r)
    perimeter_slots = [(i, 0) for i in range(n_t)] + [(n_t - 1, j) for j in range(1, n_r - 1)] + \
                      [(i, n_r - 1) for i in range(n_t - 1, -1, -1)] + [(0, j) for j in range(n_r - 2, 0, -1)]
    # map the opening onto the perimeter SLOTS by arc-length parameter: a
    # uniform resample put 30/22/34/22 vertices on arcs that hold
    # 36/18/36/18 slots and the correspondence drifted 49 mm (first run)
    slot_xz = np.array([ideal[s_] for s_ in perimeter_slots])
    pts = np.array([(v.co.x, v.co.z) for v in opening])
    seg = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(cum[-1])
    params = []
    for sx, sz in slot_xz:
        best_t, best_d = 0.0, None
        for k in range(P):
            a = pts[k]; b = pts[(k + 1) % P]; ab = b - a
            L2 = float(ab @ ab)
            t = 0.0 if L2 == 0 else float(np.clip(((np.array([sx, sz]) - a) @ ab) / L2, 0.0, 1.0))
            q = a + ab * t
            dd = float(np.hypot(q[0] - sx, q[1] - sz))
            if best_d is None or dd < best_d:
                best_d, best_t = dd, cum[k] + t * seg[k]
        params.append(best_t)
    params = np.array(params)
    # direction: the slot sequence must run monotonically around the loop
    diffs = np.diff(np.unwrap(params / total * 2 * np.pi))
    if np.sum(diffs < 0) > np.sum(diffs > 0):
        params = -params % total
        pts = pts[::-1]; opening = opening[::-1]
        seg = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1); cum = np.concatenate([[0.0], np.cumsum(seg)])
    # sort by parameter starting from slot 0 and place the P loop vertices there, in order
    start = params[0]
    rel = (params - start) % total
    order = np.argsort(rel)
    # vertex k of the (rotated) opening sits at parameter rel_sorted[k]
    k0 = int(np.argmin(np.abs(cum[:-1] - start)))
    rotated = opening[k0:] + opening[:k0]
    positions = np.sort(rel) + start
    grid = {}
    from mathutils import Vector as _V
    for k, s_par in enumerate(positions):
        s_par = s_par % total
        seg_i = int(np.searchsorted(cum, s_par, side="right") - 1); seg_i = min(max(seg_i, 0), P - 1)
        t = (s_par - cum[seg_i]) / max(seg[seg_i], 1e-12)
        q = pts[seg_i] + (pts[(seg_i + 1) % P] - pts[seg_i]) * t
        v = rotated[k]
        yv = v.co.y
        v.co = _V((float(q[0]), yv, float(q[1])))
        grid[perimeter_slots[int(order[k])]] = v
    d = float(np.mean(np.abs(np.diff(np.sort(rel)))))
    direction = 1
    # interior nodes by a Coons patch over the ACTUAL perimeter (the
    # opening is a jagged 5-15 mm inside the outline; ideal radial
    # positions could fall outside it and fold the first row)
    def at(slot):
        v = grid[slot]
        return np.array([v.co.x, v.co.z])
    c00, c10, c01, c11 = at((0, 0)), at((n_t - 1, 0)), at((0, n_r - 1)), at((n_t - 1, n_r - 1))
    for i in range(1, n_t - 1):
        u = i / (n_t - 1)
        for j in range(1, n_r - 1):
            v = j / (n_r - 1)
            top, bot, left, right = at((i, 0)), at((i, n_r - 1)), at((0, j)), at((n_t - 1, j))
            xz = ((1 - v) * top + v * bot + (1 - u) * left + u * right
                  - ((1 - u) * (1 - v) * c00 + u * (1 - v) * c10 + (1 - u) * v * c01 + u * v * c11))
            x, z = float(xz[0]), float(xz[1])
            y = hc._ray(master_tree, (x, -0.8, z), (0, 1, 0), 1.6)
            if y is None:
                raise common.JobError("pectoral node (%d,%d) has no target" % (i, j))
            grid[(i, j)] = bm.verts.new(Vector((x, -0.8 + y, z)))
    faces = []
    for i in range(n_t - 1):
        for j in range(n_r - 1):
            try:
                faces.append(bm.faces.new([grid[(i, j)], grid[(i + 1, j)], grid[(i + 1, j + 1)], grid[(i, j + 1)]]))
            except ValueError:
                pass
    bmesh.ops.triangulate(bm, faces=faces)
    bm.verts.ensure_lookup_table(); bm.edges.ensure_lookup_table(); bm.faces.ensure_lookup_table()
    return {"removed_faces": removed, "perimeter_count": P, "mean_slot_spacing_mm": round(d * 1000, 2),
            "grid": [n_t, n_r], "added_quads": len(faces)}


def replace_ring(bm, master_tree, name, spec, bones):
    import bmesh
    from mathutils import Vector

    axis_name = spec["axis"]
    if axis_name == "neck:vertical":
        ax, ay = hc.CHOKER_AXIS_XY
    else:
        bone = axis_name.split(":")[0]
        ax, ay = bones[bone][1][:2]
    z0, z1 = spec["z"]
    n_t, n_s = spec["n_theta"], spec["n_s"]
    inset = 0.003
    doomed = [f for f in bm.faces
              if z0 + inset <= f.calc_center_median().z <= z1 - inset
              and math.hypot(f.calc_center_median().x - ax, f.calc_center_median().y - ay) <= spec["r_max"]]
    removed = len(doomed)
    bmesh.ops.delete(bm, geom=doomed, context="FACES")
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
    bm.verts.ensure_lookup_table(); bm.edges.ensure_lookup_table(); bm.faces.ensure_lookup_table()
    centre = Vector((ax, ay, (z0 + z1) / 2))
    loops = [l for l in hf.boundary_loops(bm) if (hf.loop_centroid(l) - centre).length < spec["r_max"] + 0.03]
    if len(loops) != 2:
        return {"error": "%s opening has %d loops" % (name, len(loops)), "removed_faces": removed}
    zs = [hf.loop_centroid(l).z for l in loops]
    low = ordered_loop_verts(loops[int(np.argmin(zs))]); high = ordered_loop_verts(loops[int(np.argmax(zs))])
    n_t = min(n_t, len(low), len(high))
    if n_t < 12:
        return {"error": "%s opening loops too small (%d / %d)" % (name, len(low), len(high)), "removed_faces": removed}
    low = resample_loop(bm, low, n_t); high = resample_loop(bm, high, n_t)
    # angular frame: slot k at theta_k, ideal xz at the target radius
    def ideal_ring(zc):
        pts = []
        for k in range(n_t):
            th = 2 * math.pi * k / n_t
            d = (math.cos(th), math.sin(th), 0.0)
            r = hc._ray(master_tree, (ax, ay, zc), d)
            if r is None:
                r = 0.08
            pts.append((ax + d[0] * r, ay + d[1] * r, zc))
        return pts
    low_al, ph_l = aligned(low, ideal_ring(z0)); high_al, ph_h = aligned(high, ideal_ring(z1))
    rows = [low_al]
    stations = np.linspace(z0, z1, n_s)
    for j in range(1, n_s - 1):
        row = [bm.verts.new(Vector(p)) for p in ideal_ring(float(stations[j]))]
        rows.append(row)
    rows.append(high_al)
    made = 0
    for j in range(n_s - 1):
        made += quad_annulus(bm, rows[j], rows[j + 1])
    bm.verts.ensure_lookup_table(); bm.edges.ensure_lookup_table(); bm.faces.ensure_lookup_table()
    return {"removed_faces": removed, "n_theta": n_t, "n_s": n_s, "phase": {"low": ph_l, "high": ph_h}, "added_quads": made}


def body_state(body, tag):
    checks = hf.mesh_checks(body)
    pairs, centres = hf.overlap_pairs(body)
    return {"tag": tag, "checks": checks, "pairs": pairs, "keys": pair_keys(pairs, centres),
            "triangles": len(body.data.loop_triangles)}


def new_pairs(before_keys, after_state):
    return [k for k in after_state["keys"] if k not in before_keys]


# ---------------------------------------------------------------------
# boards
# ---------------------------------------------------------------------
def slab_section_board(body, out_dir, operation, x0=0.0, half=0.004):
    """A thin slab |x - x0| < half of the body, orthographic from -x: the
    stitched surface through the choker as a line section."""
    import bmesh
    import bpy
    from mathutils import Vector

    cp = body.copy(); cp.data = body.data.copy(); cp.name = "af_slab_section"
    bpy.context.scene.collection.objects.link(cp)
    bm = hf._bm(cp)
    bmesh.ops.bisect_plane(bm, geom=list(bm.verts) + list(bm.edges) + list(bm.faces), dist=1e-6,
                           plane_co=Vector((x0 - half, 0, 0)), plane_no=Vector((1, 0, 0)), clear_inner=True)
    bm.verts.ensure_lookup_table(); bm.edges.ensure_lookup_table(); bm.faces.ensure_lookup_table()
    bmesh.ops.bisect_plane(bm, geom=list(bm.verts) + list(bm.edges) + list(bm.faces), dist=1e-6,
                           plane_co=Vector((x0 + half, 0, 0)), plane_no=Vector((1, 0, 0)), clear_outer=True)
    hf._write(bm, cp)
    cam_data = bpy.data.cameras.new("af_slab_cam"); cam_data.type = "ORTHO"; cam_data.ortho_scale = 0.24
    cam_data.clip_start = 0.01; cam_data.clip_end = 3.0
    cam = bpy.data.objects.new("af_slab_cam", cam_data); bpy.context.scene.collection.objects.link(cam)
    cam.location = Vector((-1.0, -0.10, 0.53))
    cam.rotation_euler = Vector((-1.0, 0.0, 0.0)).to_track_quat("Z", "Y").to_euler()
    render_common.configure_scene(treatment="clay", resolution=render_common.BOARD_RESOLUTION)
    image = out_dir / f"choker-slab-section-{operation}.png"
    block = render_common.render_to(image, cam, treatment="clay", allow_list=[cp.name], subject="candidate", tile="body",
                                    subject_of={cp.name: "candidate"})
    tris = len(cp.data.loop_triangles)
    bpy.data.objects.remove(cp, do_unlink=True)
    return {"path": str(image), "block": block, "slab": "|x| < %.1f mm, orthographic from -x" % (half * 1000), "slab_triangles": tris}


# ---------------------------------------------------------------------
# the stage
# ---------------------------------------------------------------------
def run_feature_replace(job: dict) -> dict:
    import bmesh
    import bpy
    from mathutils import Vector
    from blender_scripts.authoring import stage_report
    from factory.qa import writerprovenance

    owner = assert_inherited_transaction("lord_z hybrid_replace")
    started = time.time()
    operation = str(job.get("operation_id") or "unset")
    out_dir = Path(job["staging"]) / "stage-f5-replace"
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
    master_tree = hf._tree(master)
    src_pairs, _sc = hf.overlap_pairs(master)

    # pre-join intersection identity: body + parts
    pre_keys = set()
    for o in [body] + list(parts.values()):
        p, c = hf.overlap_pairs(o); pre_keys |= pair_keys(p, c)
    before_triangles = len(body.data.loop_triangles) + sum(len(p.data.loop_triangles) for p in parts.values())
    mark("loaded; pre-join pairs %d; body+parts %d tris" % (len(pre_keys), before_triangles))

    # before boards (bare parts as prepared)
    cams = {"neck-front": hf._place_camera("neck-front", (0.0, -0.10, 0.54), (0.0, -1.0, 0.15), 0.26, focal=85.0),
            "neck-side": hf._place_camera("neck-side", (0.0, -0.10, 0.54), (1.0, -0.2, 0.1), 0.26, focal=85.0),
            "neck-back": hf._place_camera("neck-back", (0.0, -0.08, 0.54), (0.0, 1.0, 0.15), 0.26, focal=85.0),
            "wrist-left": hf._place_camera("wrist-left", tuple(planes["wrist-left"][0]), (0.3, -0.9, 0.3), 0.16, focal=85.0),
            "wrist-right": hf._place_camera("wrist-right", tuple(planes["wrist-right"][0]), (-0.3, -0.9, 0.3), 0.16, focal=85.0)}
    hc._shoot(out_dir, operation, "connectors-before", [body.name] + [p.name for p in parts.values()], cams, boards)

    # ---- 1. connectors v2 ----------------------------------------------------
    joins = canonical_connectors_v2(body, parts, rings, planes, master_tree)
    body.name = "af_lord_z_body"
    bare = body_state(body, "bare")
    bare_new = new_pairs(pre_keys, bare)
    bare_report = {"joins": joins, "checks": bare["checks"], "self_intersecting_pairs": len(bare["pairs"]),
                   "new_pairs_vs_pre_join": len(bare_new), "new_pair_centres": [list(k[0]) for k in bare_new[:20]],
                   "triangles": bare["triangles"], "net_connector_triangles": bare["triangles"] - before_triangles}
    for ring, j in joins.items():
        if isinstance(j, dict) and j.get("error"):
            problems.append("join %s: %s" % (ring, j["error"]))
    ck = bare["checks"]
    if ck["disconnected_shards"]["components"] != 1:
        problems.append("bare body is %d components" % ck["disconnected_shards"]["components"])
    if ck["open_borders"]["boundary_edges"]:
        problems.append("bare body has %d boundary edges" % ck["open_borders"]["boundary_edges"])
    if ck["non_manifold"]["edges"]:
        problems.append("bare body has %d non-manifold edges" % ck["non_manifold"]["edges"])
    if bare_new:
        problems.append("connectors introduced %d NEW self-intersecting pairs" % len(bare_new))
    hc._shoot(out_dir, operation, "connectors-after", [body.name], cams, boards)
    mark("connectors v2: %s; new pairs %d" % (json.dumps(ck), len(bare_new)))
    bare_passes = not problems

    replacements, shells, shell_reports = {}, {}, {}
    ledger = None
    if bare_passes:
        # ---- 2. surface replacement --------------------------------------------
        bm = hf._bm(body)
        state_keys = set(bare["keys"])
        specs = {}
        for name, spec in RING_REPLACEMENTS.items():
            specs[name] = spec
            if spec.get("mirror"):
                m = dict(spec); m["mirror"] = None; m["axis"] = spec["axis"].replace("Left", "Right")
                specs[spec["mirror"]] = m
        r = replace_pectoral(bm, master_tree, PECTORAL)
        replacements["pectoral"] = r
        if r.get("error"):
            problems.append("pectoral: " + r["error"])
        for name, spec in specs.items():
            if problems:
                break
            r = replace_ring(bm, master_tree, name, spec, bones)
            replacements[name] = r
            if r.get("error"):
                problems.append("%s: %s" % (name, r["error"]))
        replacements["_flaps_removed"] = remove_flaps(bm)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        hf._write(bm, body)
        after = body_state(body, "replaced")
        rep_new = new_pairs(state_keys, after)
        ck2 = after["checks"]
        replacements["_after"] = {"checks": ck2, "self_intersecting_pairs": len(after["pairs"]), "new_pairs": len(rep_new),
                                  "new_pair_centres": [list(k[0]) for k in rep_new[:20]], "triangles": after["triangles"],
                                  "net_replacement_triangles": after["triangles"] - bare["triangles"]}
        if ck2["disconnected_shards"]["components"] != 1:
            problems.append("replaced body is %d components" % ck2["disconnected_shards"]["components"])
        if ck2["open_borders"]["boundary_edges"]:
            problems.append("replacement left %d boundary edges" % ck2["open_borders"]["boundary_edges"])
        if ck2["non_manifold"]["edges"]:
            problems.append("replacement left %d non-manifold edges" % ck2["non_manifold"]["edges"])
        if rep_new:
            problems.append("replacement introduced %d NEW self-intersecting pairs" % len(rep_new))
        mark("replacement: %s; new pairs %d" % (json.dumps(ck2), len(rep_new)))

        # ---- 3. separate shells that proved clean in F4 ---------------------------
        body_tree = hf._tree(body)
        material = master.data.materials[0] if master.data.materials else None
        sspecs = {}
        for name, spec in SEPARATE_SHELLS.items():
            sspecs[name] = spec
            if spec.get("mirror"):
                m = dict(spec); m["mirror"] = None; m["axis"] = spec["axis"].replace("Left", "Right")
                sspecs[spec["mirror"]] = m
        for name, spec in sspecs.items():
            obj, rep_ = hc.build_ring("af_comp_" + name, spec, bones, master_tree, body_tree, material)
            chk = hc.shell_checks(obj, body_tree, master_tree)
            rep_["checks"] = chk
            shells[name] = obj; shell_reports[name] = rep_
            if chk["components"] != 1 or chk["boundary_edges"] or chk["non_manifold_edges"] or chk["self_intersecting_pairs"]:
                problems.append("%s: components %d boundary %d non-manifold %d pairs %d" % (name, chk["components"], chk["boundary_edges"], chk["non_manifold_edges"], chk["self_intersecting_pairs"]))
            if chk["body_crossings"]:
                problems.append("%s crosses the body in %d face pairs" % (name, chk["body_crossings"]))
            if chk["min_vertex_to_body_mm"] is not None and chk["min_vertex_to_body_mm"] < hc.CLEARANCE_M * 1000 * 0.85:
                problems.append("%s: minimum clearance %.3f mm" % (name, chk["min_vertex_to_body_mm"]))
        trees = {k: hf._tree(o) for k, o in shells.items()}
        names = sorted(trees)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                k = len(trees[a].overlap(trees[b]))
                if k:
                    problems.append("%s and %s cross in %d face pairs" % (a, b, k))
        mark("separate shells: %d" % len(shells))

        # ---- 4. ledger against the written estimate -----------------------------------
        shell_tris = sum(len(o.data.loop_triangles) for o in shells.values())
        net_features = (after["triangles"] - bare["triangles"]) + shell_tris
        ledger = {"bare_body_with_head_hands": bare["triangles"], "net_replacement_triangles": after["triangles"] - bare["triangles"],
                  "separate_shells": shell_tris, "net_features": net_features, "feature_ledger_max": FEATURE_LEDGER_MAX,
                  "functional": 1800, "planned_whole": after["triangles"] + shell_tris + 1800,
                  "ceiling_estimate": CEILING_ESTIMATE, "reserve_untouched": RESERVE}
        if net_features > FEATURE_LEDGER_MAX:
            problems.append("features %d exceed the feature ledger %d" % (net_features, FEATURE_LEDGER_MAX))
        if ledger["planned_whole"] > CEILING_ESTIMATE:
            problems.append("planned whole %d exceeds the written estimate %d" % (ledger["planned_whole"], CEILING_ESTIMATE))

        # ---- 5. boards: replacement topology, section --------------------------------
        iso = {"jewellery": hf._place_camera("iso-jewellery", (0.0, -0.15, 0.42), (0.0, -1.0, 0.1), 0.34, focal=85.0),
               "choker-side": hf._place_camera("iso-choker", (0.0, -0.10, 0.53), (1.0, -0.3, 0.15), 0.24, focal=85.0),
               "boots": hf._place_camera("iso-boots", (0.0, -0.08, -0.79), (0.0, -1.0, 0.0), 0.44, focal=85.0),
               "cuffs": hf._place_camera("iso-cuffs", (0.47, -0.12, 0.12), (0.0, -1.0, 0.0), 0.36, focal=85.0)}
        hc._shoot(out_dir, operation, "replaced", [body.name] + [o.name for o in shells.values()], iso, boards)
        boards["choker-slab-section"] = slab_section_board(body, out_dir, operation)
        mark("replacement boards + slab section rendered")

    # ---- functional objects + full boards ----------------------------------------------
    working, frames = hf.functional_objects_master_frame(job["candidate"]["path"], offset)
    functional = sum(len(o.data.loop_triangles) for o in working.values())
    whole = len(body.data.loop_triangles) + sum(len(o.data.loop_triangles) for o in shells.values()) + functional
    display = hr.assembled_copy("af_replace_display", [body] + list(shells.values()) + list(working.values()))
    cameras = fast_preview.frame_cameras(display, segments, np.zeros(3))
    cameras = {k: v for k, v in cameras.items() if k in hc.CLEAN_VIEWS}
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
    report_path = stage_report.write_stage_report(blend, "lord_z hybrid_replace",
                                                  extra={"operation_id": operation, "verdict": "REFUSED" if problems else "BUILT"})
    blend_sha, blend_bytes = common.sha256_file(blend)
    receipt = {
        "schema": RECEIPT_SCHEMA, "action": "feature-replace", "route": "HYBRID_FEATURE_LAYER / SURFACE_REPLACEMENT",
        "stage": "F5 -- canonical connectors v2 + surface replacement, one bounded pass",
        "instrument": INSTRUMENT, "instrument_version": INSTRUMENT_VERSION,
        "operation_id": operation, "avatar_id": job.get("avatar_id"),
        "blender_version": common.blender_version(), "transaction_owner_sha256": owner,
        "writer_provenance": writerprovenance.survey(job["repo_root"]),
        "prepared_from": {"operation": job.get("prepared_operation"), "blend": str(prepared), "sha256": prepared_sha},
        "appearance_authority": {"path": str(glb.path), "sha256": glb_sha},
        "rig_authority": {"path": str(job["candidate"]["path"]), "sha256": job["candidate"]["sha256"]},
        "master_self_intersections": len(src_pairs),
        "bare_assembly": bare_report, "bare_passes": bare_passes,
        "replacements": replacements, "separate_shells": shell_reports, "ledger": ledger, "bake_only": BAKE_ONLY,
        "functional_objects": {n: len(o.data.loop_triangles) for n, o in working.items()},
        "triangles": {"body_surface": len(body.data.loop_triangles), "separate_shells": sum(len(o.data.loop_triangles) for o in shells.values()),
                      "functional": functional, "whole": whole, "ceiling": CEILING, "ceiling_estimate": CEILING_ESTIMATE, "reserve_untouched": RESERVE},
        "boards": boards,
        "candidate_blend": {"path": str(blend), "sha256": blend_sha, "bytes": blend_bytes, "stage_report": str(report_path)},
        "timeline": timeline, "problems": problems,
        "verdict": "REFUSED" if problems else "SURFACE_REPLACEMENT_BUILT",
        "approves": "NOTHING. Gary judges the visible form from the boards.",
        "seconds": round(time.time() - started, 3), "wrote_blend": True, "mutated_sources": False,
    }
    common.write_json_lf(job["receipt"], receipt, exclusive=True)
    return receipt
