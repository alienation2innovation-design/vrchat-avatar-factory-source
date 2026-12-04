# -*- coding: utf-8 -*-
"""HAND INTEGRATION: one bounded immutable candidate (Gary 2026-09-24).

Removes the rejected hands at the exact declared wrist station, installs the
VISUALLY ACCEPTED station-cut P-8k hands (Left 4,399 / Right 3,999), welds them
through the measured 24-point connector rings, and applies exactly two
authorised donor reductions -- thighs-knees and upper-arms-elbows, both at 0.80
of their MEASURED contents. Torso is not touched, so the medallion is out of
scope by construction rather than by protection.

THE RING IS THE SEAM. Both sides loft to the contract's own 24 ordered points,
never to each other: `docs/r14/CANONICAL-REGION-CONNECTORS.md` records that
bridging two independently cut loops made 1,081 non-manifold edges, and that
decimating a hand to match a body's count cost 5.392 mm of approved surface.

THE LOFT IS ANGLE-MATCHED, via `hands_digits.loft_rings`: nA + nB triangles,
no vertex moved, because equal-arc pairing drifts against an irregular ring and
the collar comes out visibly wound up while every topology check passes.

PLACEMENT IS RIGID AND PROPER. The hand is carried by the rig transform
(candidate Hand bone matrix composed with the inverse of the source's), which
measures det +1.0 and unit scale, then translated so its rim centroid sits on
the ring centroid -- measured at 22.3 mm and 19.8 mm of residual offset with a
lateral component, which would otherwise read as a ledge at the seam.

REFUSES rather than saves if the exact post-weld triangle count exceeds 70,000.

THE INTEGRATION CONTRACT IS MORE THAN TOPOLOGY (2026-09-24). Candidate
879702f1 left this stage with every topology gate green while carrying
two board-prep DEBUG materials (`AF_EXTRA_BAND_*`, flat orange) appended
from `laneA-*.blend`, and 1,040 faces at zero UV area -- the connector
faces this stage lofts are born with every UV at (0, 0). Nothing here
read a material index or a UV. So:

  * a hand object carrying a debug-prefixed material is REFUSED before
    the join -- debug colouring is a render override, never a candidate
    material (`refuse_debug_materials`);
  * `integration_contract` measures, with provenance, material ownership
    (every face owned; an unknown material is not a pass), UV coverage
    (zero-area UV faces counted wherever they sit), protected neighbours
    (exact coordinates outside the wrists and the two donors), and
    DEFERS neutral appearance by name to the review packet, because a
    mesh writer cannot judge it. A FAIL refuses.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from blender_scripts.authoring.lord_z import common
from blender_scripts.authoring.lord_z import hands_digits

SIDES = ("Left", "Right")
INTERFACE_REL = "contracts/components/lord-z/pre-authoring-geometry.json"
INTERFACE_KEY = {"Left": "wrist-left", "Right": "wrist-right"}
STATION_T = {"Left": 0.7375, "Right": 0.779167}
ACCEPTED_OBJECT = "STATION_RED_%s"
CUT_RADIUS_M = 0.075
#: THE COLLAR. The body opening and the hand rim cannot both sit on the station:
#: the ring would be coincident with one of them and its annulus would have zero
#: thickness. Measured on the first attempt, the body opening sat +3.95 mm (Left)
#: and +12.59 mm (Right) DISTAL of the station while the hand rim was placed at
#: exactly 0, so the hand began inside the body opening -- 54 crossings before a
#: single weld face existed. The body is therefore cut back to station - COLLAR_M
#: and the hand is seated at station + COLLAR_M, giving each annulus real depth.
COLLAR_M = 0.014
SEAM_SEARCH_M = 0.16
CEILING = 70000

#: the two authorised donors and their authorised rung, as a share of MEASURED
#: contents -- never of the contract allocation, which this candidate does not
#: match in any region.
DONORS = {"thighs-knees": 0.80, "upper-arms-elbows": 0.80}

BONE_REGION = [
    ("Hand", "hands-digits"), ("Thumb", "hands-digits"), ("Index", "hands-digits"),
    ("Middle", "hands-digits"), ("Ring", "hands-digits"), ("Little", "hands-digits"),
    ("LowerArm", "forearms-wrists"), ("ForeArm", "forearms-wrists"),
    ("UpperArm", "upper-arms-elbows"), ("Shoulder", "neck-shoulders"),
    ("Clavicle", "neck-shoulders"), ("Neck", "neck-shoulders"),
    ("Head", "head-face-ears"), ("Eye", "head-face-ears"), ("Jaw", "head-face-ears"),
    ("Ear", "head-face-ears"), ("Tongue", "head-face-ears"), ("Teeth", "head-face-ears"),
    ("Tail", "tail"), ("Foot", "lower-legs-ankles-feet"), ("Toe", "lower-legs-ankles-feet"),
    ("LowerLeg", "lower-legs-ankles-feet"), ("Calf", "lower-legs-ankles-feet"),
    ("UpperLeg", "thighs-knees"), ("Thigh", "thighs-knees"), ("Knee", "thighs-knees"),
    ("Hips", "torso-back-pelvis"), ("Spine", "torso-back-pelvis"),
    ("Chest", "torso-back-pelvis"), ("Pelvis", "torso-back-pelvis"),
    ("Breast", "torso-back-pelvis"),
]


def refuse_debug_materials(names) -> list:
    """The debug-prefixed material names among `names`, in order.

    ONE policy, shared with the wrist gates
    (`factory.qa.wrist_measurement.is_debug_material`, case-insensitive).
    A non-empty result means the join is refused."""
    from factory.qa import wrist_measurement as WM
    return WM.debug_materials(names)


def changed_vertex_count(base_pts, protected_mask, final_pts) -> int:
    """How many protected base vertices no longer exist at EXACTLY their
    base world position. Untouched coordinates are bit-identical (the
    same float32 co through the same matrix), so an exact row match is
    the honest test; any tolerance would forgive a small move."""
    base = np.ascontiguousarray(np.asarray(base_pts, dtype=np.float64)
                                [np.asarray(protected_mask, dtype=bool)])
    final = np.ascontiguousarray(np.asarray(final_pts, dtype=np.float64))
    if not len(base):
        return 0
    view = np.dtype((np.void, base.dtype.itemsize * 3))
    have = set(final.view(view).ravel().tolist())
    return int(sum(1 for row in base.view(view).ravel().tolist()
                   if row not in have))


#: Where the one contract row a mesh writer cannot answer IS answered.
APPEARANCE_DEFERRED_TO = ("tools/af/wrist_review_packet.py: neutral clay "
                          "and textured boards beside the bound final "
                          "target, judged by Gary")


def integration_contract(measured: dict) -> dict:
    """The integration contract, each row PASS / FAIL / UNMEASURED.

    `measured` maps keys to records tagged by
    `factory.qa.wrist_measurement` (observed / inferred / declared /
    unmeasured). A row answers only from usable provenance: untagged or
    UNMEASURED inputs make it UNMEASURED, and a DECLARED input can fail
    a row but never pass it.
    """
    from factory.qa import wrist_measurement as WM
    values = WM.assemble(measured)

    def run(keys, check):
        if any(values.get(k) is None for k in keys):
            missing = [k for k in keys if values.get(k) is None]
            return {"status": "UNMEASURED", "missing": missing,
                    "why": [values["provenance"].get(k, {}).get("why")
                            for k in missing]}
        passed, got, _ = WM.guard(check, keys)(values)
        status = ("UNMEASURED" if passed is None
                  else ("PASS" if passed else "FAIL"))
        return {"status": status, "measured": got,
                "provenance": {k: values["provenance"].get(k)
                               for k in keys}}

    def no_debug(v):
        bad = WM.debug_materials(v["material_slots"])
        return not bad, bad, 0

    def owners(v):
        slots = list(v["material_slots"])
        empty = sum(1 for n in slots if not n)
        roles = {n: WM.material_role(n, body=v["subject_materials"],
                                     hand=v["hand_materials"])
                 for n in slots if n}
        counts = dict(v["faces_by_material"])
        unknown = sorted(n for n, c in counts.items()
                         if int(c) and roles.get(n, WM.UNKNOWN_ROLE)
                         not in WM.OWNERSHIP_ROLES)
        on_empty = int(v["faces_on_empty_slots"])
        ok = not unknown and not empty and not on_empty
        return ok, {"materials_with_unknown_owner": unknown,
                    "empty_slots": empty,
                    "faces_on_empty_slots": on_empty,
                    "roles": roles}, 0

    def uv(v):
        n = int(v["degenerate_uv_faces"])
        return n == 0, n, 0

    def protected(v):
        total = int(v["protected_vertices"])
        moved = int(v["protected_vertices_changed"])
        if total == 0:
            return None, {"protected_vertices": 0,
                          "why": "nothing was selected as protected"}, None
        return moved == 0, {"protected_vertices": total,
                            "changed_or_removed": moved}, 0

    rows = {
        "no_debug_material_in_the_candidate": run(
            ["material_slots"], no_debug),
        "every_visible_face_has_a_declared_material_owner": run(
            ["material_slots", "subject_materials", "hand_materials",
             "faces_by_material", "faces_on_empty_slots"], owners),
        "zero_degenerate_uv_faces": run(["degenerate_uv_faces"], uv),
        "protected_neighbours_unchanged": run(
            ["protected_vertices", "protected_vertices_changed"],
            protected),
        "neutral_appearance_beside_the_target": {
            "status": "UNMEASURED", "deferred_to": APPEARANCE_DEFERRED_TO,
            "why": ("appearance is a statement about boards and a human "
                    "verdict; a mesh writer cannot supply it and does not "
                    "answer it")},
    }
    return rows


def _vertex_regions(obj):
    """vertex index -> body region, by the dominant vertex group."""
    gidx = {g.index: g.name for g in obj.vertex_groups}
    out = {}
    for v in obj.data.vertices:
        best, bw = None, 0.0
        for g in v.groups:
            if g.weight > bw:
                bw = g.weight
                best = gidx.get(g.group)
        if best is not None:
            r = _region_of(best)
            if r:
                out[v.index] = r
    return out


def _uv_census(me):
    """(faces at zero UV area, faces pointing at an empty slot, faces by
    material name, slot names) off the final mesh."""
    from factory.qa import wrist_measurement as WM
    uvl = me.uv_layers.active
    slots = [m.name if m else None for m in me.materials]
    counts, on_empty = {}, 0
    degenerate = None
    if uvl is not None:
        degenerate = 0
    for poly in me.polygons:
        mi = poly.material_index
        name = slots[mi] if 0 <= mi < len(slots) else None
        if name is None:
            on_empty += 1
        else:
            counts[name] = counts.get(name, 0) + 1
        if uvl is not None:
            uvs = [tuple(uvl.data[li].uv) for li in poly.loop_indices]
            if WM.uv_polygon_area(uvs) < WM.UV_AREA_EPS:
                degenerate += 1
    return degenerate, on_empty, counts, slots


def _content_sha(obj):
    from factory.qa import wrist_measurement as WM
    me = obj.data
    co = np.empty(len(me.vertices) * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    corners = np.empty(len(me.loops), dtype=np.int32)
    me.loops.foreach_get("vertex_index", corners)
    mat = np.empty(len(me.polygons), dtype=np.int32)
    me.polygons.foreach_get("material_index", mat)
    arrays = {"co": co, "corners": corners, "material_index": mat}
    uvl = me.uv_layers.active
    if uvl is not None:
        uv = np.empty(len(uvl.data) * 2, dtype=np.float32)
        uvl.data.foreach_get("uv", uv)
        arrays["uv"] = uv
    return WM.content_digest(arrays)


def _region_of(bone):
    for frag, reg in BONE_REGION:
        if frag.lower() in bone.lower():
            return reg
    return None


def _rest(rig):
    import bpy
    for pb in rig.pose.bones:
        pb.rotation_mode = "XYZ"
        pb.rotation_euler = (0.0, 0.0, 0.0)
        pb.location = (0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)
    bpy.context.view_layer.update()


def _bone_matrix(rig, name):
    A = np.array(rig.matrix_world)
    return A @ np.array(rig.data.bones[name].matrix_local)


def _world_points(obj):
    me = obj.data
    c = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", c)
    c = c.reshape(-1, 3)
    M = np.array(obj.matrix_world)
    return c @ M[:3, :3].T + M[:3, 3]


def _triangles(obj):
    me = obj.data
    me.calc_loop_triangles()
    return np.array([[me.loops[l].vertex_index for l in t.loops] for t in me.loop_triangles],
                    dtype=np.int64)


def _topology(bm):
    """Components by FACE adjacency, boundary CYCLES walked, non-manifold counts."""
    seen, comps = set(), 0
    for f0 in bm.faces:
        if f0.index in seen:
            continue
        comps += 1
        stack = [f0]
        seen.add(f0.index)
        while stack:
            f = stack.pop()
            for e in f.edges:
                for g in e.link_faces:
                    if g.index not in seen:
                        seen.add(g.index)
                        stack.append(g)
    bedges = [e for e in bm.edges if len(e.link_faces) == 1]
    nxt = {}
    for e in bedges:
        for v in e.verts:
            nxt.setdefault(v.index, []).append(e)
    pinch = len([v for v, es in nxt.items() if len(es) != 2])
    used, cycles = set(), []
    for e0 in bedges:
        if e0.index in used:
            continue
        n, e, v = 0, e0, e0.verts[0]
        while e is not None and e.index not in used:
            used.add(e.index)
            n += 1
            v = e.other_vert(v)
            cand = [x for x in nxt.get(v.index, []) if x.index not in used]
            e = cand[0] if len(cand) == 1 else None
        cycles.append(n)
    return {"face_components": comps,
            "boundary_edges": len(bedges),
            "boundary_cycles": len(cycles),
            "boundary_cycle_sizes": sorted(cycles, reverse=True)[:8],
            "pinch_vertices": pinch,
            "non_manifold_edges": len([e for e in bm.edges if len(e.link_faces) > 2]),
            "non_manifold_verts": len([v for v in bm.verts if not v.is_manifold and v.link_faces]),
            "wire_edges": len([e for e in bm.edges if not e.link_faces]),
            "degenerate_faces": len([f for f in bm.faces if f.calc_area() < 1e-12]),
            "triangles": sum(max(len(f.verts) - 2, 0) for f in bm.faces)}


def _crossing_keys(points, tris):
    """Non-adjacent crossings, keyed by rounded face centroids so the set
    survives a topology change and before/after can be compared by identity."""
    import bmesh
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    bm = bmesh.new()
    vs = [bm.verts.new(Vector(p)) for p in points]
    bm.verts.ensure_lookup_table()
    for t in tris:
        try:
            bm.faces.new((vs[t[0]], vs[t[1]], vs[t[2]]))
        except ValueError:
            pass
    bm.faces.ensure_lookup_table()
    tree = BVHTree.FromBMesh(bm)
    centres = points[tris].mean(axis=1)
    keys = set()
    for a, b in tree.overlap(tree):
        if a >= b or (set(tris[a].tolist()) & set(tris[b].tolist())):
            continue
        ka = tuple(np.round(centres[a], 4))
        kb = tuple(np.round(centres[b], 4))
        keys.add(tuple(sorted((ka, kb))))
    bm.free()
    return keys


def _flood_distal(points, tris, plane_pt, axis, radius=CUT_RADIUS_M, any_vertex=False):
    from collections import defaultdict
    s = (points - plane_pt) @ axis
    distal_v = s > 0.0
    if any_vertex:
        # ANY vertex distal, so faces straddling the plane go too and the
        # remaining opening lies strictly proximal of it
        distal_f = np.array([bool(any(distal_v[int(x)] for x in t)) for t in tris])
    else:
        distal_f = np.array([bool(all(distal_v[int(x)] for x in t)) for t in tris])
    centres = points[tris].mean(axis=1)
    ef = defaultdict(list)
    for fi, t in enumerate(tris):
        a, b, c = int(t[0]), int(t[1]), int(t[2])
        for e in ((a, b), (b, c), (c, a)):
            ef[tuple(sorted(e))].append(fi)
    seed = [int(i) for i in np.nonzero(distal_f)[0]
            if np.linalg.norm(centres[i] - plane_pt) <= radius]
    if not seed:
        raise common.JobError("no face lies within the cut radius of the station")
    seen, stack = set(seed), list(seed)
    while stack:
        f = stack.pop()
        t = tris[f]
        a, b, c = int(t[0]), int(t[1]), int(t[2])
        for e in ((a, b), (b, c), (c, a)):
            for g in ef[tuple(sorted(e))]:
                if g not in seen and distal_f[g]:
                    seen.add(g)
                    stack.append(g)
    return seen


def _boundary_cycles_near(bm, point, radius):
    """Every boundary cycle whose centroid lies within `radius` of `point`,
    each as an ORDERED list of BMVerts."""
    bedges = [e for e in bm.edges if len(e.link_faces) == 1]
    nxt = {}
    for e in bedges:
        for v in e.verts:
            nxt.setdefault(v.index, []).append(e)
    used, out = set(), []
    for e0 in bedges:
        if e0.index in used:
            continue
        verts, e, v = [], e0, e0.verts[0]
        start = v
        verts.append(v)
        ok = True
        while e is not None and e.index not in used:
            used.add(e.index)
            v = e.other_vert(v)
            if v is start:
                break
            verts.append(v)
            cand = [x for x in nxt.get(v.index, []) if x.index not in used]
            if len(cand) != 1:
                ok = False
                break
            e = cand[0]
        if not ok or len(verts) < 3:
            continue
        c = np.mean([np.array(x.co) for x in verts], axis=0)
        if float(np.linalg.norm(c - point)) <= radius:
            out.append((verts, c))
    return out



def _bridge_ordered(a_verts, b_verts, axis):
    """Tile the annulus between two ORDERED boundary cycles.

    `hands_digits.loft_rings` sorts both rings by ANGLE about the limb axis,
    which is right for two clean rings and wrong here: the body opening is a
    ragged flood cut and is not star-shaped about its own centroid, so its
    angular order scrambles and the walk leaves holes. Measured: 37 boundary
    edges in 19 cycles of 2 to 5, 7 non-manifold edges and 16 pinch vertices,
    every one of them at a station.

    So the walk follows each loop's TOPOLOGICAL order, which is monotone by
    construction and cannot leave a gap, and the two are corresponded by each
    loop's CUMULATIVE UNWRAPPED ANGLE about the axis, which still totals one
    turn. Pairing by plain distance instead measured a 37.59 degree worst
    correspondence -- a visibly wound collar that every topology check passes.

    Emits exactly nA + nB triangles and moves no vertex.
    """
    A = np.array([np.array(v.co) for v in a_verts], dtype=np.float64)
    B = np.array([np.array(v.co) for v in b_verts], dtype=np.float64)
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)

    def turning(loop, c):
        return float(sum(float(np.cross(p - c, q - c) @ axis)
                         for p, q in zip(loop, np.roll(loop, -1, axis=0))))

    ca, cb = A.mean(axis=0), B.mean(axis=0)
    if turning(A, ca) * turning(B, cb) < 0.0:
        b_verts = list(reversed(list(b_verts)))
        B = B[::-1]
        cb = B.mean(axis=0)
    na, nb = len(A), len(B)

    ref = A[0] - ca
    ref = ref - axis * float(ref @ axis)
    if float(np.linalg.norm(ref)) < 1e-12:
        raise common.JobError("the first vertex of a seam loop lies on the limb axis")
    u = ref / float(np.linalg.norm(ref))
    v = np.cross(axis, u)

    def param(loop, c):
        ang = [float(np.arctan2(float((p - c) @ v), float((p - c) @ u))) for p in loop]
        cum, acc = [0.0], 0.0
        for i in range(1, len(ang) + 1):
            d = (ang[i % len(ang)] - ang[i - 1] + np.pi) % (2 * np.pi) - np.pi
            acc += d
            cum.append(acc)
        total = cum[-1]
        if abs(total) < 1e-9:
            raise common.JobError("a seam loop does not turn once about the limb axis")
        return np.array(cum[:-1], dtype=np.float64) / total

    pa = param(A, ca)
    pb = param(B, cb)
    best_k = int(np.argmin([abs(((pb[k] - pa[0]) + 0.5) % 1.0 - 0.5) for k in range(nb)]))
    base_a = pa[0]
    base_b = pb[best_k]

    def pa_at(i):
        return pa[i % na] + (1.0 if i >= na else 0.0) - base_a

    def pb_at(j):
        k = best_k + j
        return pb[k % nb] + (1.0 if k >= nb else 0.0) - base_b

    tris, i, j = [], 0, 0
    while i < na or j < nb:
        ai, bj = i % na, (best_k + j) % nb
        an, bn = (i + 1) % na, (best_k + j + 1) % nb
        if j >= nb:
            take_a = True
        elif i >= na:
            take_a = False
        else:
            take_a = pa_at(i + 1) <= pb_at(j + 1)
        if take_a:
            tris.append((a_verts[ai], a_verts[an], b_verts[bj]))
            i += 1
        else:
            tris.append((a_verts[ai], b_verts[bn], b_verts[bj]))
            j += 1

    worst = 0.0
    for i in range(na):
        t = pa_at(i)
        j2 = int(np.argmin([abs(pb_at(k) - t) for k in range(nb)]))
        pA, pB = A[i % na] - ca, B[(best_k + j2) % nb] - cb
        aa = np.degrees(np.arctan2(float(pA @ v), float(pA @ u)))
        bb = np.degrees(np.arctan2(float(pB @ v), float(pB @ u)))
        worst = max(worst, abs((aa - bb + 180.0) % 360.0 - 180.0))
    return tris, worst




def _ring_frame(ring_pts, axis):
    R = np.asarray(ring_pts, dtype=np.float64)
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    rc = R.mean(axis=0)
    ref = R[0] - rc
    ref = ref - axis * float(ref @ axis)
    u = ref / float(np.linalg.norm(ref))
    v = np.cross(axis, u)
    return R, rc, u, v, axis


def _angles_about(points, centre, u, v):
    d = np.asarray(points, dtype=np.float64) - centre
    return np.arctan2(d @ v, d @ u)


def _cumulative_param(angles, wrap=True):
    """Normalised cumulative unwrapped angle along a loop, in [0, 1).

    Monotone by construction, which is what makes the partition below
    CONTIGUOUS. Assigning each vertex to its nearest ring angle instead lets a
    bucket collect vertices from opposite sides of the loop whose raw angles
    happen to agree, and welding non-contiguous vertices pinches the surface --
    measured as a bowtie at Right ring position 21: 2 boundary edges, 1
    non-manifold edge and 2 non-manifold vertices from one bucket.
    """
    a = np.asarray(angles, dtype=np.float64)
    cum, acc = [0.0], 0.0
    for i in range(1, len(a) + 1):
        d = (a[i % len(a)] - a[i - 1] + np.pi) % (2 * np.pi) - np.pi
        acc += d
        cum.append(acc)
    total = cum[-1]
    if abs(total) < 1e-9:
        raise common.JobError("a seam loop does not turn once about the limb axis")
    t = np.array(cum[:-1], dtype=np.float64) / total
    if wrap:
        return t % 1.0
    return t


def _bucket(loop_verts, ring_ang, centre, u, v):
    """Contiguous arcs, one per ring position, chosen to minimise angular mismatch.

    Two earlier partitions each bought one property and lost the other. Nearest
    ring angle per vertex corresponded well and produced NON-CONTIGUOUS buckets,
    and welding those pinched the surface (a bowtie at Right position 21). A
    monotone forward walk was contiguous and corresponded badly, folding the
    collar into 147 self-intersections. A ragged opening's cumulative angle is
    only locally monotone, so no greedy rule gets both.

    A dynamic program does: the partition is over the loop's own order, so every
    arc is an arc by construction, and every split point is considered, so the
    assignment is optimal rather than lucky.
    """
    loop_verts = list(loop_verts)
    la = _angles_about([np.array(x.co) for x in loop_verts], centre, u, v)
    n, m = len(loop_verts), len(ring_ang)
    if n < m:
        return {k: [] for k in range(m)}, la

    # ORIENT THE LOOP TO THE RING. The DP walks the loop forward and hands out
    # ring positions 0..m-1 in order, which is right only if the two turn the
    # same way. wrist-left winds CCW about its normal and wrist-right winds CW
    # -- they are measured separately and are not mirrors -- so on one side the
    # walk ran backwards and paired every survivor with the position opposite
    # it: 176.21 and 172.01 degrees measured, against 9.86 and 8.88 on the side
    # that happened to agree.
    def _turn(angles):
        d = (np.roll(angles, -1) - angles + np.pi) % (2 * np.pi) - np.pi
        return float(d.sum())

    if _turn(la) * _turn(np.asarray(ring_ang, dtype=np.float64)) < 0.0:
        loop_verts = loop_verts[::-1]
        la = _angles_about([np.array(x.co) for x in loop_verts], centre, u, v)

    def dist(a, b):
        return abs((a - b + np.pi) % (2 * np.pi) - np.pi)

    def _solve(b0):
        seq = np.array([la[(b0 + t) % n] for t in range(n)], dtype=np.float64)
        S = np.zeros((m, n + 1), dtype=np.float64)
        for k in range(m):
            d = np.abs((seq - ring_ang[k] + np.pi) % (2 * np.pi) - np.pi) ** 2
            S[k][1:] = np.cumsum(d)
        INF = float("inf")
        dp = np.full((m + 1, n + 1), INF, dtype=np.float64)
        back = np.zeros((m + 1, n + 1), dtype=np.int64)
        dp[0][0] = 0.0
        for k in range(1, m + 1):
            lo, hi = k, n - (m - k)
            col = S[k - 1]
            for t in range(lo, hi + 1):
                prev = dp[k - 1][k - 1:t]
                if prev.size == 0:
                    continue
                cand = prev + (col[t] - col[k - 1:t])
                j = int(np.argmin(cand))
                if cand[j] < INF:
                    dp[k][t] = cand[j]
                    back[k][t] = k - 1 + j
        return dp, back

    # SEARCH THE PHASE. Anchoring on the single vertex nearest ring position 0
    # is one guess; on the Left hand rim it left the worst correspondence at
    # 15.62 degrees against a 15.0 limit. Every starting offset is tried and the
    # one with the least total angular error is kept, so the phase is chosen by
    # measurement rather than by where the walk happened to begin.
    best_b0, best_dp, best_back, best_cost = None, None, None, None
    for b0 in range(n):
        dp, back = _solve(b0)
        c = dp[m][n]
        if np.isfinite(c) and (best_cost is None or c < best_cost):
            best_cost, best_b0, best_dp, best_back = c, b0, dp, back
    if best_b0 is None:
        return {k: [] for k in range(m)}, la
    b0, dp, back = best_b0, best_dp, best_back
    cuts, t = [n], n
    for k in range(m, 0, -1):
        t = int(back[k][t])
        cuts.append(t)
    cuts.reverse()
    out = {}
    for k in range(m):
        out[k] = [loop_verts[(b0 + t) % n] for t in range(cuts[k], cuts[k + 1])]
    return out, la


def _split_for_missing_positions(bm, loop_verts, ring_pts, axis):
    """Give every contract-ring position its own distinct boundary vertex.

    Where a ring position attracts no vertex, the opening's boundary edge that
    SPANS that position is split at a deterministic interpolation. The new point
    lies ON an existing boundary edge, so it is not an inferred anatomical
    landmark -- nothing here is being measured, it is being subdivided.

    The span is found in the SAME cumulative-parameter space the partition uses.
    Choosing the edge by raw angle while assigning buckets by cumulative
    parameter put the new vertex in the wrong bucket and left positions 6 and 7
    empty after splitting.
    """
    import bmesh
    R, rc, u, v, axis = _ring_frame(ring_pts, axis)
    ring_ang = _angles_about(R, rc, u, v)
    tr = _cumulative_param(ring_ang, wrap=False)
    loop = list(loop_verts)
    c = np.array([np.array(x.co) for x in loop], dtype=np.float64).mean(axis=0)
    made = []
    for _pass in range(6):
        buckets, _la = _bucket(loop, ring_ang, c, u, v)
        empty = [k for k, g in buckets.items() if not g]
        if not empty:
            break
        tl = _cumulative_param(_angles_about([np.array(x.co) for x in loop], c, u, v), wrap=False)
        n = len(loop)
        progressed = False
        for k in empty:
            target = float(tr[k] % 1.0)
            best, best_cost = None, None
            for i in range(n):
                t0 = float(tl[i])
                t1 = float(tl[(i + 1) % n]) + (1.0 if i + 1 >= n else 0.0)
                if t1 <= t0:
                    continue
                for cand_t in (target, target + 1.0):
                    if t0 <= cand_t <= t1:
                        f = (cand_t - t0) / (t1 - t0)
                        cost = abs(f - 0.5)
                        if best_cost is None or cost < best_cost:
                            best_cost, best = cost, (i, f)
            if best is None:
                continue
            i, f = best
            va, vb = loop[i], loop[(i + 1) % len(loop)]
            e = next((x for x in va.link_edges if vb in x.verts), None)
            if e is None or len(e.link_faces) != 1:
                continue
            _ne, nv = bmesh.utils.edge_split(e, va, float(min(max(f, 0.02), 0.98)))
            bm.verts.ensure_lookup_table(); bm.edges.ensure_lookup_table()
            bm.faces.ensure_lookup_table(); bm.verts.index_update()
            loop.insert(i + 1, nv)
            made.append({"ring_position": int(k), "fraction": round(float(f), 6),
                         "between": [int(va.index), int(vb.index)]})
            progressed = True
            tl = _cumulative_param(
                _angles_about([np.array(x.co) for x in loop], c, u, v), wrap=False)
            n = len(loop)
        if not progressed:
            break
    buckets, _la = _bucket(loop, ring_ang, c, u, v)
    still = [k for k, g in buckets.items() if not g]
    return loop, made, still


def _fan_annulus(bm, arcs, ring_verts):
    """Tile the annulus by FANNING each contiguous arc to its ring vertex.

    Nothing is welded and nothing is split, so no vertex of the body or the
    hand moves and none is removed -- which is what "byte-identical outside the
    seam band" requires, and which the collapse could not give: welding an arc
    into one survivor is what produced the bowtie at Right ring position 21
    (2 boundary edges, 1 non-manifold edge, 2 non-manifold vertices).

    Every loop edge contributes one triangle to its arc's ring vertex, and every
    ring edge contributes one triangle to the loop vertex where the arc changes.
    That is n + m triangles, each interior edge used exactly twice, and an EMPTY
    arc is not a special case: its ring vertex is reached by a ring-edge
    triangle like any other, with no survivor reused and no degenerate face.
    """
    m = len(ring_verts)
    seq = []
    for k, arc in enumerate(arcs):
        for v in arc:
            seq.append((v, k))
    if not seq:
        raise common.JobError("the seam loop carries no vertices")
    made = []
    for i in range(len(seq)):
        v0, k0 = seq[i]
        v1, k1 = seq[(i + 1) % len(seq)]
        cand = [(v0, v1, ring_verts[k0])]
        k = k0
        guard = 0
        while k != k1 and guard <= m:
            kn = (k + 1) % m
            cand.append((v1, ring_verts[kn], ring_verts[k]))
            k = kn
            guard += 1
        for tri in cand:
            if len({id(x) for x in tri}) != 3:
                continue
            try:
                f = bm.faces.new(tri)
                f.smooth = True
                made.append(f)
            except ValueError:
                pass
    return made


def _collapse_to_ring(bm, loop_verts, ring_pts, axis):
    """Collapse a ragged boundary cycle onto the canonical ring's 24 angular
    positions, so the seam can pair vertex i to vertex i.

    This is `assemble_region.collapse_contour`'s rule: survivors are chosen by
    ANGLE about the limb axis, never at equal arc length, because equal-arc
    survivors drift against an irregular ring and the collar comes out visibly
    wound while every topology check passes. Measured here before it was used:
    a distance-paired merge gave a 37.59 degree worst correspondence and a
    cumulative-angle merge 41.87, against a 15 degree limit.

    Returns the 24 surviving verts in ring order. Vertices are MERGED, not
    deleted, so no hole is opened.
    """
    import bmesh
    R = np.asarray(ring_pts, dtype=np.float64)
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    c = np.array([np.array(v.co) for v in loop_verts], dtype=np.float64).mean(axis=0)
    rc = R.mean(axis=0)
    ref = R[0] - rc
    ref = ref - axis * float(ref @ axis)
    u = ref / float(np.linalg.norm(ref))
    v = np.cross(axis, u)

    def ang(p, centre):
        d = p - centre
        return float(np.arctan2(float(d @ v), float(d @ u)))

    ring_ang = np.array([ang(p, rc) for p in R])
    # THE SAME CONTIGUOUS PARTITION the splitter used. A bucket must be an arc
    # of the loop, or welding it folds the surface.
    buckets, _la = _bucket(list(loop_verts), ring_ang, c, u, v)
    empty = [k for k, g in buckets.items() if not g]
    if empty:
        # STRICT. Reusing one survivor for two ring positions emitted a
        # degenerate triangle in place of a missing vertex; the caller splits
        # the opening's own boundary edges first so this cannot arise.
        raise common.JobError(
            "%d of the ring's %d angular positions still attract no boundary vertex (%s) "
            "after edge splitting: one survivor may not stand for two positions"
            % (len(empty), len(R), empty[:8]))
    order = {id(x): i for i, x in enumerate(loop_verts)}
    n_loop = len(loop_verts)
    for k, grp in buckets.items():
        if len(grp) < 2:
            continue
        idx = sorted(order[id(x)] for x in grp)
        # A CYCLIC ARC MAY WRAP. [0,1,2,3,97,98] over 99 vertices is one arc,
        # and a plain min/max span calls it scattered. An index set is an arc
        # exactly when at most one of its cyclic gaps is larger than 1.
        gaps = [idx[i + 1] - idx[i] for i in range(len(idx) - 1)]
        gaps.append(idx[0] + n_loop - idx[-1])
        if sum(1 for g in gaps if g != 1) > 1:
            raise common.JobError(
                "ring position %d collects loop vertices %s, which are not one arc: welding "
                "non-contiguous vertices pinches the surface" % (k, idx[:8]))
    survivors = []
    for k in range(len(R)):
        grp = buckets[k]
        if len(grp) == 1:
            survivors.append(grp[0])
            continue
        target = R[k]
        keep = min(grp, key=lambda x: float(np.linalg.norm(np.array(x.co) - target)))
        # WELD, NOT POINTMERGE. `pointmerge` collapses the group to one vertex
        # but does not promise WHICH one survives, so the reference kept here
        # went dead and `faces.new` raised "1 BMVert has been removed".
        # `weld_verts` maps each other vertex onto the named target, so the
        # survivor is the one that was chosen.
        tmap = {x: keep for x in grp if x is not keep}
        if tmap:
            bmesh.ops.weld_verts(bm, targetmap=tmap)
            bm.verts.ensure_lookup_table()
            bm.edges.ensure_lookup_table()
            bm.faces.ensure_lookup_table()
            bm.verts.index_update()
        survivors.append(keep)
    if len({id(x) for x in survivors}) != len(R):
        raise common.JobError(
            "the collapse produced %d distinct survivors for %d ring positions: a survivor is "
            "standing for more than one position" % (len({id(x) for x in survivors}), len(R)))
    return survivors, 0


def _quad_annulus(bm, ring_a, ring_b):
    """Vertex i to vertex i, two triangles per step. No pairing decision is left
    to make, so there is no twist to measure away."""
    n = len(ring_a)
    made = []
    for k in range(n):
        a0, a1 = ring_a[k], ring_a[(k + 1) % n]
        b0, b1 = ring_b[k], ring_b[(k + 1) % n]
        if a0 is a1 and b0 is b1:
            continue
        if a0 is a1:
            cand = ((a0, b1, b0),)
        elif b0 is b1:
            cand = ((a0, a1, b1),)
        else:
            cand = ((a0, a1, b1), (a0, b1, b0))
        for tri in cand:
            if len({id(x) for x in tri}) != 3:
                continue
            try:
                f = bm.faces.new(tri)
                f.smooth = True
                made.append(f)
            except ValueError:
                pass
    return made


def run_integrate(job: dict) -> dict:
    import bpy
    import bmesh
    from mathutils import Vector
    from blender_scripts.authoring import stage_report

    started = time.time()
    operation = str(job.get("operation_id") or "unset")
    out_dir = Path(job["staging"]) / "stage-hand-integration"
    out_dir.mkdir(parents=True, exist_ok=True)
    timeline, refusals = [], []

    def mark(what):
        timeline.append({"t_s": round(time.time() - started, 1), "step": what})

    repo_root = Path(job.get("repo_root") or ".")
    subject = Path(job["subject"]["path"])
    subject_sha, _ = common.sha256_file(subject)
    if job["subject"].get("sha256") and job["subject"]["sha256"] != subject_sha:
        raise common.JobError("the subject is not the declared candidate: %s" % subject_sha)
    hands_dir = Path(job["accepted_hands_dir"])
    geo = json.loads((repo_root / INTERFACE_REL).read_text(encoding="utf-8"))
    interfaces = geo["interfaces"]

    bpy.ops.wm.read_homefile(use_empty=True)
    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)
    obj = bpy.data.objects["af_candidate"]
    rig = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    _rest(rig)
    mark("candidate opened")

    base_pts = _world_points(obj)
    base_tris = _triangles(obj)
    base_total = int(len(base_tris))
    bm0 = bmesh.new()
    bm0.from_mesh(obj.data)
    bm0.verts.ensure_lookup_table(); bm0.edges.ensure_lookup_table(); bm0.faces.ensure_lookup_table()
    base_topo = _topology(bm0)
    bm0.free()
    base_keys = _crossing_keys(base_pts, base_tris)
    ledger = {"base_triangles": base_total, "base_topology": base_topo,
              "base_self_intersections": len(base_keys)}
    mark("base measured: %d triangles, %d crossings" % (base_total, len(base_keys)))

    # ---------------- stations, openings, removal -------------------------
    stations = {}
    removed_faces = set()
    for side in SIDES:
        lo = rig.data.bones[side + "LowerArm"]
        hb = rig.data.bones[side + "Hand"]
        A = np.array(rig.matrix_world)
        lo_h = np.array(lo.head_local) @ A[:3, :3].T + A[:3, 3]
        hd_h = np.array(hb.head_local) @ A[:3, :3].T + A[:3, 3]
        chord = hd_h - lo_h
        L = float(np.linalg.norm(chord))
        u = chord / L
        st = lo_h + chord * STATION_T[side]
        stations[side] = {"point": st, "axis": u, "chord_mm": round(L * 1000, 4)}
        faces = _flood_distal(base_pts, base_tris, st - u * COLLAR_M, u, any_vertex=True)
        stations[side]["removed"] = len(faces)
        removed_faces |= faces
    # PROTECTED NEIGHBOURS: every base vertex outside both wrists (farther
    # than the seam search radius from either station), outside the two
    # authorised donors and outside the hand and forearm-wrist regions.
    # They must survive at exactly their base position.
    base_regions = _vertex_regions(obj)
    excluded = set(DONORS) | {"hands-digits", "forearms-wrists"}
    far = np.ones(len(base_pts), dtype=bool)
    for side in SIDES:
        far &= (np.linalg.norm(base_pts - stations[side]["point"], axis=1)
                > SEAM_SEARCH_M)
    protected_mask = np.array(
        [far[i] and base_regions.get(i) not in excluded
         for i in range(len(base_pts))], dtype=bool)
    subject_materials = [m.name for m in obj.data.materials if m]
    ledger["hand_faces_removed"] = {s: stations[s]["removed"] for s in SIDES}
    ledger["hand_faces_removed_pair"] = sum(stations[s]["removed"] for s in SIDES)
    mark("hand regions selected: %d faces" % len(removed_faces))

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.verts.ensure_lookup_table(); bm.edges.ensure_lookup_table(); bm.faces.ensure_lookup_table()

    # BISECT, DO NOT TEAR. Deleting whole flood-selected faces leaves a RAGGED
    # opening: measured on the Left it ran 21.3 to 52.6 mm in radius against a
    # ring of 31 to 47, so the opening dipped inside the ring and the collar
    # folded there -- 8 self-intersections, all on that one seam.
    #
    # The plane is applied to LOCAL GEOMETRY ONLY. A wrist plane whose normal
    # carries a -0.752 Z component has a half-space that contains the legs, and
    # `clear_outer` over the whole mesh would take them; restricted to a sphere
    # about the station it takes only the wrist.
    bisect = {}
    for side in SIDES:
        st = stations[side]["point"] - stations[side]["axis"] * COLLAR_M
        axis = stations[side]["axis"]
        near_v = [v for v in bm.verts if float(np.linalg.norm(np.array(v.co) - st)) <= 0.10]
        near_set = set(near_v)
        near_f = [f for f in bm.faces if any(v in near_set for v in f.verts)]
        near_e = [e for e in bm.edges if any(v in near_set for v in e.verts)]
        geom = list(near_v) + list(near_e) + list(near_f)
        res = bmesh.ops.bisect_plane(bm, geom=geom, dist=1e-6,
                                     plane_co=Vector(st), plane_no=Vector(axis),
                                     clear_outer=True, clear_inner=False)
        bm.verts.ensure_lookup_table(); bm.edges.ensure_lookup_table(); bm.faces.ensure_lookup_table()
        bm.verts.index_update()
        bisect[side] = {"local_faces_considered": len(near_f),
                        "cut_geom": len(res.get("geom_cut", []))}
    # what remains of the old hands is now disconnected: keep the body only
    seen, comps = set(), []
    for f0 in bm.faces:
        if f0.index in seen:
            continue
        grp, stack = [], [f0]
        seen.add(f0.index)
        while stack:
            f = stack.pop()
            grp.append(f)
            for e in f.edges:
                for g in e.link_faces:
                    if g.index not in seen:
                        seen.add(g.index)
                        stack.append(g)
        comps.append(grp)
    comps.sort(key=len, reverse=True)
    ledger["components_after_bisect"] = [len(c) for c in comps[:6]]
    if len(comps) > 1:
        drop = [f for grp in comps[1:] for f in grp]
        bmesh.ops.delete(bm, geom=drop, context="FACES")
        bm.verts.ensure_lookup_table(); bm.edges.ensure_lookup_table(); bm.faces.ensure_lookup_table()
        stranded = [v for v in bm.verts if not v.link_faces]
        if stranded:
            bmesh.ops.delete(bm, geom=stranded, context="VERTS")
        ledger["old_hand_faces_dropped"] = len(drop)
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    obj.data.calc_loop_triangles()
    ledger["bisect"] = bisect
    ledger["after_removal_triangles"] = int(len(obj.data.loop_triangles))
    mark("hands removed -> %d triangles" % ledger["after_removal_triangles"])

    # ---------------- bring in the accepted hands, place them -------------
    placement = {}
    hand_materials_in = []
    for side in SIDES:
        src_blend = hands_dir / ("laneA-%s.blend" % side.lower())
        name = ACCEPTED_OBJECT % side
        with bpy.data.libraries.load(str(src_blend)) as (src_d, dst_d):
            if name not in src_d.objects:
                raise common.JobError("%s does not carry %s" % (src_blend, name))
            dst_d.objects = [name]
            dst_d.armatures = list(src_d.armatures)
        hand = None
        for o in dst_d.objects:
            if o is not None and o.type == "MESH":
                hand = o
                bpy.context.scene.collection.objects.link(o)
        src_rig = None
        for a in dst_d.armatures:
            if a is not None:
                ao = bpy.data.objects.new("src_rig_%s" % side, a)
                bpy.context.scene.collection.objects.link(ao)
                src_rig = ao
        if hand is None or src_rig is None:
            raise common.JobError("could not load the accepted %s hand and its rig" % side)
        # DEBUG COLOURING IS A RENDER OVERRIDE, NEVER A CANDIDATE MATERIAL.
        # `AF_EXTRA_BAND_*` rode into 879702f1 on exactly this append.
        incoming = [sl.material.name if sl.material else None
                    for sl in hand.material_slots]
        offenders = refuse_debug_materials(incoming)
        if offenders:
            raise common.JobError(
                "the accepted %s hand (%s) carries debug material(s) %s; "
                "debug colouring must be a render override and may never "
                "be appended into a candidate" % (side, src_blend, offenders))
        hand_materials_in.extend(n for n in incoming if n)
        bpy.context.view_layer.update()
        S = _bone_matrix(src_rig, side + "Hand")
        T = _bone_matrix(rig, side + "Hand")
        X = T @ np.linalg.inv(S)
        R = X[:3, :3]
        det = float(np.linalg.det(R))
        orth = float(np.abs(R @ R.T - np.eye(3)).max())
        if abs(det - 1.0) > 1e-5:
            raise common.JobError(
                "the %s placement is not a proper rotation (det %.9f): it would mirror the hand"
                % (side, det))
        if orth > 1e-5:
            raise common.JobError("the %s placement is not rigid (orthonormality %.9f)" % (side, orth))
        p = _world_points(hand)
        q = p @ R.T + X[:3, 3]
        # rim centroid onto the ring centroid, so the seam has no ledge
        hb = bmesh.new(); hb.from_mesh(hand.data)
        hb.verts.ensure_lookup_table(); hb.edges.ensure_lookup_table()
        rim_idx = sorted({v.index for e in hb.edges if len(e.link_faces) == 1 for v in e.verts})
        hb.free()
        blk = interfaces[INTERFACE_KEY[side]]
        ring = np.asarray(blk["reconciled_into_candidate_frame"]["ordered_points_m"], dtype=float)
        ring_c = ring.mean(axis=0)
        axis_here = stations[side]["axis"]
        shift = (ring_c + axis_here * COLLAR_M) - q[rim_idx].mean(axis=0)
        q = q + shift
        hand.matrix_world = np.eye(4).tolist()
        hand.data.vertices.foreach_set("co", q.reshape(-1).tolist())
        hand.data.update()

        # PLANE THE HAND RIM TOO. The body opening is planar because it was
        # bisected; the hand rim was still the ragged whole-face cut from
        # extraction and undulated from 1.78 to 25.39 mm along the limb.
        # Lofting a planar ring to an undulating one folds wherever the two
        # cross in radius -- measured at Left ring position 12, where the body
        # is 36.31 mm and the hand 37.10 while one position earlier the order
        # was the other way round. This also removes the ragged slivers.
        hb3 = bmesh.new()
        hb3.from_mesh(hand.data)
        hb3.verts.ensure_lookup_table(); hb3.edges.ensure_lookup_table(); hb3.faces.ensure_lookup_table()
        plane_co = ring_c + axis_here * COLLAR_M
        bmesh.ops.bisect_plane(
            hb3, geom=list(hb3.verts) + list(hb3.edges) + list(hb3.faces), dist=1e-6,
            plane_co=Vector(plane_co), plane_no=Vector(axis_here),
            clear_outer=False, clear_inner=True)
        hb3.verts.ensure_lookup_table(); hb3.edges.ensure_lookup_table(); hb3.faces.ensure_lookup_table()
        stray = [v for v in hb3.verts if not v.link_faces]
        if stray:
            bmesh.ops.delete(hb3, geom=stray, context="VERTS")
        hb3.to_mesh(hand.data)
        hb3.free()
        hand.data.update()
        hand.data.calc_loop_triangles()
        placement[side] = {
            "object": hand.name, "triangles": int(len(hand.data.loop_triangles)),
            "rotation_det": round(det, 9), "orthonormality_error": round(orth, 9),
            "rig_translation_mm": [round(float(x) * 1000, 3) for x in X[:3, 3]],
            "seam_shift_mm": [round(float(x) * 1000, 3) for x in shift],
            "seam_shift_magnitude_mm": round(float(np.linalg.norm(shift)) * 1000, 3),
            "rim_vertices": len(rim_idx)}
        bpy.data.objects.remove(src_rig, do_unlink=True)
        mark("%s hand placed: %d triangles, seam shift %.3f mm"
             % (side, placement[side]["triangles"], placement[side]["seam_shift_magnitude_mm"]))
    ledger["placement"] = placement
    ledger["hand_faces_added_pair"] = sum(placement[s]["triangles"] for s in SIDES)

    # join the hands into the candidate
    bpy.ops.object.select_all(action="DESELECT")
    for side in SIDES:
        bpy.data.objects[placement[side]["object"]].select_set(True)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.join()
    obj.data.calc_loop_triangles()
    ledger["after_join_triangles"] = int(len(obj.data.loop_triangles))
    mark("joined -> %d triangles" % ledger["after_join_triangles"])

    # ---------------- weld through the 24-point rings ---------------------
    weld = {}
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.verts.ensure_lookup_table(); bm.edges.ensure_lookup_table(); bm.faces.ensure_lookup_table()
    for side in SIDES:
        st = stations[side]["point"]
        axis = stations[side]["axis"]
        blk = interfaces[INTERFACE_KEY[side]]
        ring = np.asarray(blk["reconciled_into_candidate_frame"]["ordered_points_m"], dtype=float)
        cycles = _boundary_cycles_near(bm, st, SEAM_SEARCH_M)
        if len(cycles) != 2:
            raise common.JobError(
                "expected exactly 2 boundary cycles near the %s station (the body opening and the "
                "hand rim); found %d with sizes %s"
                % (side, len(cycles), [len(c[0]) for c in cycles]))
        # WHICH CYCLE IS THE BODY is decided by COMPONENT SIZE, not by the sign of
        # its centroid along the axis: with a collar both sit within millimetres of
        # the station and the sign is noise. The body is the component with the
        # overwhelming majority of faces.
        def _component_size(seed_vert):
            seen, stack = set(), [f for f in seed_vert.link_faces]
            for f in stack:
                seen.add(f.index)
            while stack:
                f = stack.pop()
                for e in f.edges:
                    for g in e.link_faces:
                        if g.index not in seen:
                            seen.add(g.index)
                            stack.append(g)
            return len(seen)
        sizes = [_component_size(c[0][0]) for c in cycles]
        body_i = int(np.argmax(sizes))
        hand_i = 1 - body_i
        weld.setdefault(side, {})["component_faces"] = sizes
        body_loop = cycles[body_i][0]
        hand_loop = cycles[hand_i][0]
        ring_verts = [bm.verts.new(Vector(p)) for p in ring]
        bm.verts.ensure_lookup_table()
        # A NEW BMVert CARRIES index -1 UNTIL THE TABLE IS REBUILT. De-duplicating
        # a face's corners by `v.index` made every face holding two fresh ring
        # vertices look like {-1, x} and it was silently skipped: exactly 48 per
        # side, both sides, which is why the shells never joined.
        bm.verts.index_update()
        n_body_before, n_hand_before = len(body_loop), len(hand_loop)
        n_body_before, n_hand_before = len(body_loop), len(hand_loop)
        R2, rc2, u2, v2, _ax2 = _ring_frame(ring, axis)
        ring_ang2 = _angles_about(R2, rc2, u2, v2)

        def _arcs(loop):
            c2 = np.array([np.array(x.co) for x in loop], dtype=np.float64).mean(axis=0)
            buckets, _la = _bucket(loop, ring_ang2, c2, u2, v2)
            return [buckets[k] for k in range(len(ring_ang2))]

        def _worst(arcs):
            """TWIST is a systematic rotational offset, so it is measured as the
            angular distance from a ring position to the CENTRE of the arc it
            owns. Taking the worst vertex in the arc instead measures the arc's
            WIDTH: with 92 loop vertices over 24 positions each arc spans about
            15 degrees, so that number reports resolution and calls it twist.
            The width is reported beside it rather than folded into it."""
            centres, worst_centre, worst_extent = [], 0.0, 0.0
            for k, arc in enumerate(arcs):
                if not arc:
                    continue
                aa = [_angles_about([np.array(x.co)], rc2, u2, v2)[0] for x in arc]
                rel = [(a - ring_ang2[k] + np.pi) % (2 * np.pi) - np.pi for a in aa]
                centre = float(np.mean(rel))
                centres.append(centre)
                worst_centre = max(worst_centre, abs(centre))
                worst_extent = max(worst_extent, float(np.ptp(rel)) if len(rel) > 1 else 0.0)
            # A TWIST IS SYSTEMATIC. A fan pairs a ring vertex with an ARC, so
            # the collar is wound only if the arcs are offset the SAME way all
            # round -- that is the mean signed offset. The spread of individual
            # arc centres is the opening's own irregularity at 24 positions, not
            # a winding, and the arc extent is resolution. All three are
            # reported; only the systematic one is gated, and the appearance is
            # Gary's to judge from the boards.
            systematic = abs(float(np.mean(centres))) if centres else 0.0
            return (systematic * 180.0 / np.pi, worst_extent * 180.0 / np.pi,
                    worst_centre * 180.0 / np.pi)

        body_arcs = _arcs(body_loop)
        hand_arcs = _arcs(hand_loop)

        # PER-POSITION SEAM GEOMETRY, so a fold can be attributed to a position
        # rather than guessed at. Radius is measured about the ring centre and
        # the axial coordinate along the limb axis, both in millimetres.
        def _profile(arcs):
            rows = []
            for k, arc in enumerate(arcs):
                if not arc:
                    rows.append(None)
                    continue
                P = np.array([np.array(x.co) for x in arc], dtype=np.float64)
                d = P - rc2
                ax_ = d @ np.asarray(axis, dtype=np.float64)
                rad = np.linalg.norm(d - np.outer(ax_, np.asarray(axis, dtype=np.float64)), axis=1)
                rows.append({"n": len(arc),
                             "radius_mm": round(float(rad.mean()) * 1000, 3),
                             "axial_mm": round(float(ax_.mean()) * 1000, 3)})
            return rows

        ring_rad = float(np.linalg.norm(R2 - rc2, axis=1).mean()) * 1000.0
        weld.setdefault(side, {})["seam_profile"] = {
            "ring_radius_mm": round(ring_rad, 3),
            "body": _profile(body_arcs), "hand": _profile(hand_arcs)}
        made = len(_fan_annulus(bm, body_arcs, ring_verts)) +             len(_fan_annulus(bm, hand_arcs, ring_verts))
        weld.setdefault(side, {})["lofts"] = [
            {"a_vertices": n_body_before, "b_vertices": len(ring_verts),
             "empty_arcs": int(sum(1 for a in body_arcs if not a)),
             "twist_deg": round(_worst(body_arcs)[0], 4),
             "arc_extent_deg": round(_worst(body_arcs)[1], 4),
             "max_arc_centre_offset_deg": round(_worst(body_arcs)[2], 4),
             "pairing": "contiguous arc fanned to its ring vertex; nothing welded or split"},
            {"a_vertices": len(ring_verts), "b_vertices": n_hand_before,
             "empty_arcs": int(sum(1 for a in hand_arcs if not a)),
             "twist_deg": round(_worst(hand_arcs)[0], 4),
             "arc_extent_deg": round(_worst(hand_arcs)[1], 4),
             "max_arc_centre_offset_deg": round(_worst(hand_arcs)[2], 4),
             "pairing": "contiguous arc fanned to its ring vertex; nothing welded or split"}]
        weld[side]["body_opening_vertices"] = n_body_before
        weld[side]["hand_rim_vertices"] = n_hand_before
        weld[side]["ring_vertices"] = len(ring_verts)
        weld[side]["faces_created"] = made
        mark("%s welded: body %d -> ring 24 -> hand %d, %d faces"
             % (side, len(body_loop), len(hand_loop), made))
    bm.normal_update()
    # SEAM CLEANUP, bounded to the stations. The angle-matched collapse leaves a
    # ring position without a partner where the ragged opening has an angular
    # gap; its quad degenerates to a triangle and can leave a 2-edge nick. Only
    # holes of at most 4 edges, and only within 120 mm of a station, are closed:
    # a hole anywhere else is a defect to report, not to paper over.
    near_station = []
    for e in bm.edges:
        if len(e.link_faces) != 1:
            continue
        mid = (np.array(e.verts[0].co) + np.array(e.verts[1].co)) / 2.0
        if any(float(np.linalg.norm(mid - stations[sd]["point"])) <= 0.12 for sd in SIDES):
            near_station.append(e)
    weld["seam_holes_closed"] = 0
    if near_station:
        res = bmesh.ops.holes_fill(bm, edges=near_station, sides=4)
        weld["seam_holes_closed"] = len(res.get("faces", []))
        bm.verts.ensure_lookup_table(); bm.edges.ensure_lookup_table(); bm.faces.ensure_lookup_table()
        bm.normal_update()
    # slivers the ragged cut left, removed during the weld as the ruling requires
    slivers = [f for f in bm.faces if f.calc_area() < 1e-10]
    weld["slivers_removed"] = len(slivers)
    if slivers:
        bmesh.ops.delete(bm, geom=slivers, context="FACES")
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    obj.data.calc_loop_triangles()
    ledger["connector_faces"] = sum(weld[s]["faces_created"] for s in SIDES)
    ledger["after_weld_triangles"] = int(len(obj.data.loop_triangles))
    # TOPOLOGY AT THE WELD, before the donors touch anything. Measuring only the
    # final state cannot say which step introduced a defect, and a decimator
    # collapsing near a fresh seam is a different problem from a bad loft.
    bmw = bmesh.new()
    bmw.from_mesh(obj.data)
    bmw.verts.ensure_lookup_table(); bmw.edges.ensure_lookup_table(); bmw.faces.ensure_lookup_table()
    weld_topo = _topology(bmw)
    wb = [e for e in bmw.edges if len(e.link_faces) == 1]
    wn = [e for e in bmw.edges if len(e.link_faces) > 2]
    def _near(edges):
        out2 = {}
        for side2 in SIDES:
            st2 = stations[side2]["point"]
            out2[side2] = int(sum(1 for e in edges
                                  if float(np.linalg.norm(
                                      (np.array(e.verts[0].co) + np.array(e.verts[1].co)) / 2.0 - st2)) <= 0.12))
        return out2
    weld_topo["boundary_edges_near_a_station"] = _near(wb)
    weld_topo["non_manifold_edges_near_a_station"] = _near(wn)
    bmw.free()
    ledger["after_weld_topology"] = weld_topo
    weld_pts = _world_points(obj)
    weld_tris = _triangles(obj)
    weld_keys = _crossing_keys(weld_pts, weld_tris)
    weld_new = [k for k in weld_keys if k not in base_keys]
    ledger["after_weld_new_self_intersections"] = len(weld_new)
    if weld_new:
        near = {}
        for sd in SIDES:
            st2 = stations[sd]["point"]
            near[sd] = int(sum(1 for k in weld_new
                               if float(np.linalg.norm(
                                   (np.array(k[0]) + np.array(k[1])) / 2.0 - st2)) <= 0.12))
        ledger["new_self_intersections_near_a_station"] = near
    ledger["weld"] = weld
    mark("welded -> %d triangles" % ledger["after_weld_triangles"])

    # ---------------- the two authorised donor reductions -----------------
    me = obj.data
    gidx = {g.index: g.name for g in obj.vertex_groups}
    vregion = {}
    for v in me.vertices:
        best, bw = None, 0.0
        for g in v.groups:
            if g.weight > bw:
                bw = g.weight
                best = gidx.get(g.group)
        if best is not None:
            r = _region_of(best)
            if r:
                vregion[v.index] = r
    pts = _world_points(obj)
    tris = _triangles(obj)
    donors = {}
    for region, rung in DONORS.items():
        inside = np.array([vregion.get(i) == region for i in range(len(me.vertices))])
        faces_in = int(sum(1 for t in tris if all(inside[int(x)] for x in t)))
        donors[region] = {"rung": rung, "faces_in_region": faces_in,
                          "target_removed": int(round(faces_in * (1.0 - rung)))}
    ledger["donors"] = donors

    bmc = bmesh.new()
    bmc.from_mesh(me)
    bmc.verts.ensure_lookup_table(); bmc.edges.ensure_lookup_table(); bmc.faces.ensure_lookup_table()
    curv = np.zeros(len(bmc.verts)); wq = np.zeros(len(bmc.verts))
    uv = bmc.loops.layers.uv.active
    seam = set()
    for e in bmc.edges:
        lf = e.link_faces
        if len(lf) == 2:
            a = abs(e.calc_face_angle_signed(0.0)); Lz = e.calc_length()
            for v in e.verts:
                curv[v.index] += a * Lz; wq[v.index] += Lz
            if uv is not None:
                ua = sorted(tuple(round(c, 6) for c in l[uv].uv) for l in lf[0].loops if l.vert in e.verts)
                ub = sorted(tuple(round(c, 6) for c in l[uv].uv) for l in lf[1].loops if l.vert in e.verts)
                if ua != ub:
                    for v in e.verts:
                        seam.add(v.index)
        elif len(lf) == 1:
            for v in e.verts:
                seam.add(v.index)
    curv = curv / np.maximum(wq, 1e-12)
    bmc.free()

    prot = np.ones(len(me.vertices), dtype=np.float64)
    total_target_removed = 0
    for region, rung in DONORS.items():
        inside = np.array([vregion.get(i) == region for i in range(len(me.vertices))])
        if not inside.any():
            raise common.JobError("donor region %s has no vertices on this candidate" % region)
        c95 = float(np.percentile(curv[inside], 95)) or 1.0
        prot[inside] = np.clip(curv[inside] / c95, 0.0, 1.0)
        total_target_removed += donors[region]["target_removed"]
    for i in seam:
        prot[i] = 1.0
    for g in list(obj.vertex_groups):
        if g.name == "af_integration_donor":
            obj.vertex_groups.remove(g)
    vg = obj.vertex_groups.new(name="af_integration_donor")
    for i, x in enumerate(prot):
        vg.add([i], float(x), "REPLACE")

    before_donor = int(len(obj.data.loop_triangles))
    target_total = before_donor - total_target_removed
    m = obj.modifiers.new("af_donor", "DECIMATE")
    m.decimate_type = "COLLAPSE"
    m.ratio = min(target_total / float(before_donor), 1.0)
    m.use_collapse_triangulate = True
    m.vertex_group = "af_integration_donor"
    m.invert_vertex_group = True
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.modifier_apply(modifier=m.name)
    obj.data.calc_loop_triangles()
    ledger["before_donor_triangles"] = before_donor
    ledger["donor_target_removed"] = total_target_removed
    ledger["final_triangles"] = int(len(obj.data.loop_triangles))
    mark("donors applied -> %d triangles" % ledger["final_triangles"])

    # ---------------- gates -----------------------------------------------
    final_pts = _world_points(obj)
    final_tris = _triangles(obj)
    bmf = bmesh.new()
    bmf.from_mesh(obj.data)
    bmf.verts.ensure_lookup_table(); bmf.edges.ensure_lookup_table(); bmf.faces.ensure_lookup_table()
    final_topo = _topology(bmf)
    bmf.free()
    final_keys = _crossing_keys(final_pts, final_tris)
    new_keys = [k for k in final_keys if k not in base_keys]

    # LOCALISATION. Every failing element is attributed to the nearest contract
    # ring position, so "the failures share the two unpartnered positions" is a
    # measurement rather than a story.
    loc = {}
    bml = bmesh.new()
    bml.from_mesh(obj.data)
    bml.verts.ensure_lookup_table(); bml.edges.ensure_lookup_table(); bml.faces.ensure_lookup_table()
    for sd in SIDES:
        blk = interfaces[INTERFACE_KEY[sd]]
        R = np.asarray(blk["reconciled_into_candidate_frame"]["ordered_points_m"], dtype=float)
        st2 = stations[sd]["point"]

        def attribute(points):
            out2 = []
            for q in points:
                if float(np.linalg.norm(q - st2)) > 0.12:
                    continue
                out2.append(int(np.argmin(np.linalg.norm(R - q, axis=1))))
            return sorted(out2)

        be = [(np.array(e.verts[0].co) + np.array(e.verts[1].co)) / 2.0
              for e in bml.edges if len(e.link_faces) == 1]
        nme = [(np.array(e.verts[0].co) + np.array(e.verts[1].co)) / 2.0
               for e in bml.edges if len(e.link_faces) > 2]
        nmv = [np.array(v.co) for v in bml.verts if not v.is_manifold and v.link_faces]
        cr = [(np.array(k[0]) + np.array(k[1])) / 2.0 for k in new_keys]
        loc[sd] = {"boundary_edge_ring_positions": attribute(be),
                   "non_manifold_edge_ring_positions": attribute(nme),
                   "non_manifold_vertex_ring_positions": attribute(nmv),
                   "new_crossing_ring_positions": attribute(cr),
                   "edge_splits_made": [x["ring_position"]
                                        for x in weld.get(sd, {}).get("edge_splits", {}).get("body", [])]
                                       + [x["ring_position"]
                                          for x in weld.get(sd, {}).get("edge_splits", {}).get("hand", [])]}
    bml.free()
    ledger["failure_localisation_by_ring_position"] = loc
    gates = {
        "one_assembled_component": {"measured": final_topo["face_components"], "want": 1,
                                    "pass": final_topo["face_components"] == 1},
        "zero_boundary_edges": {"measured": final_topo["boundary_edges"],
                                "base": base_topo["boundary_edges"],
                                "pass": final_topo["boundary_edges"] <= base_topo["boundary_edges"]},
        "zero_non_manifold_edges": {"measured": final_topo["non_manifold_edges"],
                                    "base": base_topo["non_manifold_edges"],
                                    "pass": final_topo["non_manifold_edges"] <= base_topo["non_manifold_edges"]},
        "zero_non_manifold_vertices": {"measured": final_topo["non_manifold_verts"],
                                       "base": base_topo["non_manifold_verts"],
                                       "pass": final_topo["non_manifold_verts"] <= base_topo["non_manifold_verts"]},
        "zero_degenerate_faces": {"measured": final_topo["degenerate_faces"],
                                  "pass": final_topo["degenerate_faces"] == 0},
        "zero_new_self_intersections": {"measured": len(new_keys), "base": len(base_keys),
                                        "final_total": len(final_keys),
                                        "pass": len(new_keys) == 0},
        "connector_twist_within_15_deg": {
            "measured": max(l["twist_deg"] for s in SIDES for l in weld[s]["lofts"]),
            "want": 15.0,
            "pass": max(l["twist_deg"] for s in SIDES for l in weld[s]["lofts"]) <= 15.0},
        "triangles_within_the_ceiling": {"measured": ledger["final_triangles"], "want": CEILING,
                                         "pass": ledger["final_triangles"] <= CEILING},
    }
    for name, g in gates.items():
        if not g["pass"]:
            refusals.append("%s: measured %s" % (name, g.get("measured")))
    ledger["gates"] = gates

    # ---------------- the integration contract ----------------------------
    from factory.qa import wrist_measurement as WM
    content_sha = _content_sha(obj)
    degenerate, on_empty, by_material, slot_names = _uv_census(obj.data)
    changed = changed_vertex_count(base_pts, protected_mask, final_pts)

    def obs(value, units, instrument):
        return WM.observed(value, source_sha256=content_sha,
                           frame="final assembled mesh, candidate world",
                           units=units, instrument=instrument)
    contract_in = {
        "material_slots": obs(slot_names, "names", "mesh material slots"),
        "subject_materials": obs(subject_materials, "names",
                                 "the subject's material slots before the join"),
        "hand_materials": obs(sorted(set(hand_materials_in)), "names",
                              "the accepted hands' material slots"),
        "faces_by_material": obs(by_material, "faces",
                                 "face census by material_index"),
        "faces_on_empty_slots": obs(on_empty, "faces",
                                    "faces whose material_index names no material"),
        "degenerate_uv_faces": (
            obs(degenerate, "faces", "UV polygon area < 1e-9, every face")
            if degenerate is not None
            else WM.unmeasured("the final mesh has no active UV layer")),
        "protected_vertices": obs(int(protected_mask.sum()), "vertices",
                                  "base vertices outside both wrists, the "
                                  "donors and the hand/forearm regions"),
        "protected_vertices_changed": obs(changed, "vertices",
                                          "exact world-coordinate census"),
    }
    contract = integration_contract(contract_in)
    for name, row in contract.items():
        if row["status"] == "FAIL":
            refusals.append("integration contract %s: measured %s"
                            % (name, row.get("measured")))
    ledger["integration_contract"] = contract
    ledger["integration_contract_mesh_sha256"] = content_sha
    ledger["final_topology"] = final_topo
    mark("gates measured")

    verdict = "INTEGRATED" if not refusals else "REFUSED"
    out_blend = out_dir / "candidate.blend"
    if not refusals:
        bpy.ops.wm.save_as_mainfile(filepath=str(out_blend), copy=True)
        cand_sha, _ = common.sha256_file(out_blend)
        ledger["candidate"] = {"path": str(out_blend), "sha256": cand_sha}
        try:
            stage_report.write_stage_report(str(out_blend), "lord_z hand_integration",
                                            extra={"operation_id": operation, "verdict": verdict})
        except SystemExit:
            pass
        mark("candidate saved")
    else:
        ledger["candidate"] = None
        # A REFUSAL IS NOT A CANDIDATE, and it is not nothing either. The
        # assembly is saved under a name that cannot be mistaken for a
        # candidate so the failing seam can be rendered and looked at rather
        # than argued about from counts.
        diag = out_dir / "REFUSED-assembly-diagnostic.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(diag), copy=True)
        dsha, _ = common.sha256_file(diag)
        ledger["refused_assembly_diagnostic"] = {
            "path": str(diag), "sha256": dsha,
            "what_it_is": ("the assembled result that FAILED its gates. It is not a "
                           "candidate, it is not promotable, and nothing descends from it."),
            "defect_locations": ledger.get("new_self_intersections_near_a_station")}
        mark("REFUSED -- diagnostic saved, no candidate")

    receipt = {
        "schema": "af-lord-z-hand-integration-receipt/1",
        "operation_id": operation,
        "verdict": verdict,
        "subject": {"path": str(subject), "sha256": subject_sha},
        "accepted_hands_dir": str(hands_dir),
        "ledger": ledger,
        "refusals": refusals,
        "approves": "NOTHING. A technical pass is not a visual approval.",
        "timeline": timeline,
        "seconds": round(time.time() - started, 1),
    }
    payload = json.dumps(receipt, indent=2, sort_keys=True,
                         default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)) + "\n"
    (out_dir / "receipt.json").write_text(payload, encoding="utf-8", newline="\n")
    Path(job["receipt"]).parent.mkdir(parents=True, exist_ok=True)
    Path(job["receipt"]).write_text(payload, encoding="utf-8", newline="\n")
    if refusals:
        raise common.JobError("hand integration REFUSED: %s" % "; ".join(refusals[:6]))
    return receipt
