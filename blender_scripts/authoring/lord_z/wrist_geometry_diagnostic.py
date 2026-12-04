"""STEP 2 -- the GEOMETRY-ONLY diagnostic. It is not a repair either.

From the SAME unchanged source lineage as STEP 1 -- the refused
candidate, not STEP 1's output -- so the two diagnostics are
independent and their defects can be attributed separately. This stage
changes shape and NOTHING about the final materials: every material is
replaced by one flat neutral grey, on purpose, so the form is judged
without colour.

WHAT IT CORRECTS. The constructed band between the bracer and the P-8k
hand is a swollen tube: 63.689 mm and 63.843 mm maximum radius against
a bound wrist loop whose own maximum is 46.778 mm and 49.780 mm, with
the narrowest section at s = +76 mm and +72 mm -- distal of the
station, inside the hand. This stage replaces its radial profile with
a smooth transition that passes through THE BOUND RING'S OWN SHAPE at
the station, narrowing into the wrist and widening into the hand, and
then removes the cuff-border slivers.

THE PROFILE IS THE APPROVED SURFACE'S, NOT THIS FILE'S. `r_ring(theta)`
is interpolated from the 24 ordered points of
`interfaces.wrist-<side>` -- `shape_source: "approved_glb"`, eccentricity
1.507 Left and 1.644 Right. The wrist is elliptical and a circular
target would have been a redesign wearing a measurement's clothes.

WHAT IS FROZEN IS FROZEN BY TOPOLOGY, NOT BY A NUMBER. A vertex is
writable only when EVERY face it touches lies inside the window and
none of them belongs to a hand material. So the P-8k hand, its digits
and its claws are not "mostly preserved" -- they are untouched, and the
frozen boundary ring is what the new profile blends into.

A CONFLICT IN THE RULING, NAMED RATHER THAN SILENTLY RESOLVED. The
order says "place the anatomical narrow point beneath the distal bracer
edge" and "conceal the structural connector beneath the bracer". STEP 1
measured the bracer's distal edge at s = -14 mm, PROXIMAL of the wrist
station, so nothing at the station can be under it as the garment
currently stands. Geometry cannot satisfy that clause; extending the
bracer's distal border can, and the ruling separately authorises
exactly that ("rebuild only the distal border or local cuff structure
required to conceal the seam"). This stage therefore puts the narrow
point at the BOUND STATION, which is where the approved surface's own
narrowest section is, and reports the concealment gap as STEP 4 work.
It does not move the wrist to chase a gate.
"""
from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from blender_scripts.authoring.lord_z import common
from blender_scripts.authoring.lord_z import render_common
from blender_scripts.authoring.lord_z import wrist_material_diagnostic as MD

SIDES = ("Left", "Right")
INTERFACE_REL = "contracts/components/lord-z/pre-authoring-geometry.json"
INTERFACE_KEY = {"Left": "wrist-left", "Right": "wrist-right"}
STATION_T = {"Left": 0.7375, "Right": 0.779167}

#: The hand materials. Faces owning these are the P-8k hand and are
#: frozen; the window is everything between the bracer and them.
HAND_MATERIALS = ("Material_0", "Material_0.001")

#: The authorised wrist transition, in mm along the limb axis about the
#: bound station. MEASURED by STEP 1: the bracer's distal edge sits at
#: s = -14 and the P-8k hand owns everything from about s = +76. These
#: are the outer limits of what may move; the topology rule narrows it
#: further and is what actually decides.
WINDOW_MM = (-14.0, 76.0)

#: A face is a sliver when its longest edge is this many times its
#: shortest, or its area is below the floor. Identical to the audit's
#: definition so the counts are comparable.
SLIVER_ASPECT = 8.0
SLIVER_AREA_M2 = 2e-8

NEUTRAL_MATERIAL = "AF_DIAG_neutral"
CEILING = 70000


def _rest(rig):
    for pb in rig.pose.bones:
        pb.rotation_mode = "XYZ"
        pb.rotation_euler = (0.0, 0.0, 0.0)
        pb.location = (0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)


def _world_points(obj) -> np.ndarray:
    me = obj.data
    co = np.empty(len(me.vertices) * 3, dtype=np.float64)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    M = np.array(obj.matrix_world, dtype=np.float64)
    return co @ M[:3, :3].T + M[:3, 3]


def _frame(axis):
    """A stable orthonormal frame about the limb axis."""
    axis = axis / np.linalg.norm(axis)
    seed = np.array([0.0, 0.0, 1.0])
    if abs(float(seed @ axis)) > 0.9:
        seed = np.array([0.0, 1.0, 0.0])
    u = seed - axis * float(seed @ axis)
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    return u, v


def _ring_radius_function(ring_pts, centre, axis, u, v):
    """r(theta) for the BOUND ring, about ITS OWN CENTROID.

    THE CENTRE IS THE WHOLE POINT. `loop.radius_max_m` in the contract
    is measured about the ring's own centroid -- recomputing it that
    way reproduces 46.778 / 31.032 / 38.792 mm exactly. The ring
    centroid sits 14.601 mm (Left) and 13.839 mm (Right) OFF the limb
    axis, so the same ring measured about the axis reports a maximum of
    61.3 / 63.6 mm instead.

    That is how "the connector is 63.7 mm against a 46.8 mm bound" came
    to be stated: the connector figure was measured about the limb axis
    and the bound about the ring centroid. Two different quantities.
    Everything here measures about a CENTRELINE through the section
    centroids, and the bound ring is sampled about its own.

    The wrist is elliptical -- eccentricity 1.507 Left, 1.644 Right --
    so a single radius would be a redesign wearing a measurement's
    clothes. These are the approved surface's own 24 points.
    """
    d = ring_pts - centre
    s = d @ axis
    radial = d - np.outer(s, axis)
    theta = np.arctan2(radial @ v, radial @ u)
    r = np.linalg.norm(radial, axis=1)
    order = np.argsort(theta)
    theta, r = theta[order], r[order]
    # close the period so interpolation wraps
    theta_w = np.concatenate([theta - 2 * np.pi, theta, theta + 2 * np.pi])
    r_w = np.concatenate([r, r, r])

    def f(query):
        return np.interp(query, theta_w, r_w)

    return f, float(r.mean()), float(r.max())


def _section_centroid(points, sel, station, axis, at_mm, band_mm=6.0):
    """The centroid of one cross-section, and how many vertices made it.

    A limb's centreline is not its bone chord. Measuring radius about
    the chord folds the offset between the two into every radius, which
    is exactly the error this module's docstring describes.
    """
    d = points - station
    s = (d @ axis) * 1000.0
    near = sel & (np.abs(s - at_mm) <= band_mm)
    n = int(near.sum())
    if n < 8:
        return None, n
    return points[near].mean(axis=0), n


def _boundary_radius_function(points, sel, station, centre, axis, u, v,
                              at_mm, band_mm=6.0):
    """r(theta) sampled from the EXISTING mesh at one station.

    This is how the new profile meets what it is not allowed to move:
    the frozen ring's own shape becomes the endpoint of the blend, so
    the join is continuous by construction rather than by tolerance.
    Radii are about `centre` -- the section's own centroid -- never
    about the bone chord.
    """
    d = points - station
    s = (d @ axis) * 1000.0
    near = sel & (np.abs(s - at_mm) <= band_mm)
    if int(near.sum()) < 8:
        return None, None
    dc = points[near] - centre
    radial = dc - np.outer(dc @ axis, axis)
    theta = np.arctan2(radial @ v, radial @ u)
    r = np.linalg.norm(radial, axis=1)
    # bin by angle so a dense patch cannot dominate
    nb = 24
    idx = np.clip(((theta + np.pi) / (2 * np.pi) * nb).astype(int), 0, nb - 1)
    centres, values = [], []
    for b in range(nb):
        m = idx == b
        if not m.any():
            continue
        centres.append(-np.pi + (b + 0.5) * 2 * np.pi / nb)
        values.append(float(np.median(r[m])))
    if len(centres) < 6:
        return None, None
    centres = np.asarray(centres)
    values = np.asarray(values)
    theta_w = np.concatenate([centres - 2 * np.pi, centres,
                              centres + 2 * np.pi])
    r_w = np.concatenate([values, values, values])

    def f(query):
        return np.interp(query, theta_w, r_w)

    return f, float(values.mean())


def _smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _topology(bm):
    shells = 0
    seen = set()
    for face in bm.faces:
        if face.index in seen:
            continue
        shells += 1
        stack = [face]
        seen.add(face.index)
        while stack:
            f = stack.pop()
            for edge in f.edges:
                for nb in edge.link_faces:
                    if nb.index not in seen:
                        seen.add(nb.index)
                        stack.append(nb)
    return {
        "components": shells,
        "boundary_edges": sum(1 for e in bm.edges if len(e.link_faces) == 1),
        "non_manifold_edges": sum(1 for e in bm.edges
                                  if len(e.link_faces) > 2),
        "non_manifold_verts": sum(1 for v in bm.verts if not v.is_manifold),
    }


def _triangles(obj):
    me = obj.data
    me.calc_loop_triangles()
    return np.array([list(t.vertices) for t in me.loop_triangles],
                    dtype=np.int64)


def _crossing_keys(points, tris):
    """Self-intersecting triangle pairs, keyed by POSITION.

    Not by triangle index. The dissolve renumbers every triangle after
    the ones it removes, so an index-pair set taken before and one
    taken after describe different triangles with the same labels: the
    first run of this stage reported 26 crossings before, 26 after, and
    "26 introduced", which is arithmetically impossible and was purely
    the renumbering. Keying on the rounded centroids of the two
    triangles survives a topology change, at 0.1 mm resolution.
    """
    from mathutils.bvhtree import BVHTree
    tree = BVHTree.FromPolygons([tuple(p) for p in points],
                                [tuple(t) for t in tris.tolist()],
                                all_triangles=True, epsilon=0.0)
    centroids = points[tris].mean(axis=1)

    def key(i):
        return tuple(np.round(centroids[i], 4))

    out = set()
    for a, b in tree.overlap(tree):
        if a == b:
            continue
        out.add(tuple(sorted((key(a), key(b)))))
    return out


def _sliver_faces(bm, s_of_face, window):
    out = []
    lo, hi = window
    for face in bm.faces:
        s = s_of_face.get(face.index)
        if s is None or not (lo - 8.0 <= s <= hi + 8.0):
            continue
        lengths = sorted(e.calc_length() for e in face.edges)
        if lengths[0] <= 1e-12:
            out.append(face.index)
            continue
        if (lengths[-1] / lengths[0] >= SLIVER_ASPECT
                or face.calc_area() < SLIVER_AREA_M2):
            out.append(face.index)
    return out


def run_geometry_only(job: dict) -> dict:
    import bpy
    import bmesh
    common.transaction_owner("lord_z wrist geometry-only diagnostic")

    started = time.time()
    operation = str(job.get("operation_id") or "unset")
    out_dir = Path(job["staging"]) / "stage-wrist-geometry-diagnostic"
    out_dir.mkdir(parents=True, exist_ok=True)
    timeline, refusals = [], []

    def mark(what):
        timeline.append({"t_s": round(time.time() - started, 1),
                         "step": what})

    repo_root = Path(job.get("repo_root") or ".")
    subject = Path(job["subject"]["path"])
    subject_sha, _ = common.sha256_file(subject)
    declared = job["subject"].get("sha256")
    if declared and declared != subject_sha:
        raise common.JobError(
            "the subject is not the declared candidate: %s" % subject_sha)
    geo = json.loads((repo_root / INTERFACE_REL).read_text(encoding="utf-8"))
    interfaces = geo["interfaces"]

    bpy.ops.wm.read_homefile(use_empty=True)
    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)
    obj = bpy.data.objects["af_candidate"]
    rig = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    _rest(rig)
    bpy.context.view_layer.update()
    me = obj.data
    mark("candidate opened: %d polygons" % len(me.polygons))

    base_pts = _world_points(obj)
    base_tris = _triangles(obj)
    bm0 = bmesh.new()
    bm0.from_mesh(me)
    bm0.verts.ensure_lookup_table()
    bm0.edges.ensure_lookup_table()
    bm0.faces.ensure_lookup_table()
    base_topo = _topology(bm0)
    bm0.free()
    base_keys = _crossing_keys(base_pts, base_tris)
    ledger = {"base": {"triangles": int(len(base_tris)),
                       "topology": base_topo,
                       "self_intersections": len(base_keys)}}
    mark("base: %d tris, %s, %d crossings"
         % (len(base_tris), base_topo, len(base_keys)))

    slots = [s.material.name if s.material else None
             for s in obj.material_slots]
    face_mat = np.empty(len(me.polygons), dtype=np.int32)
    me.polygons.foreach_get("material_index", face_mat)
    hand_face = np.array(
        [0 <= m < len(slots) and slots[m] in HAND_MATERIALS
         for m in face_mat], dtype=bool)

    M = np.array(obj.matrix_world, dtype=np.float64)
    A = np.array(rig.matrix_world, dtype=np.float64)
    verts_local = np.empty(len(me.vertices) * 3, dtype=np.float64)
    me.vertices.foreach_get("co", verts_local)
    verts_local = verts_local.reshape(-1, 3)
    Minv = np.linalg.inv(M)

    side_report = {}
    moved_total = 0
    for side in SIDES:
        lo_b = rig.data.bones[side + "LowerArm"]
        hb = rig.data.bones[side + "Hand"]
        lo_h = (np.array(lo_b.head_local, dtype=np.float64)
                @ A[:3, :3].T + A[:3, 3])
        hd_h = (np.array(hb.head_local, dtype=np.float64)
                @ A[:3, :3].T + A[:3, 3])
        chord = hd_h - lo_h
        axis = chord / float(np.linalg.norm(chord))
        station = lo_h + chord * STATION_T[side]
        u, v = _frame(axis)
        ring = np.asarray(
            interfaces[INTERFACE_KEY[side]]
            ["reconciled_into_candidate_frame"]["ordered_points_m"],
            dtype=np.float64)
        ring_centre = ring.mean(axis=0)
        r_ring, ring_mean, ring_max = _ring_radius_function(
            ring, ring_centre, axis, u, v)
        sgn = 1.0 if side == "Left" else -1.0

        pts = _world_points(obj)
        d = pts - station
        s_mm = (d @ axis) * 1000.0
        mine = sgn * pts[:, 0] > abs(hd_h[0]) * 0.55

        # --- which vertices may move: a TOPOLOGY rule ----------------
        lo_w, hi_w = WINDOW_MM
        in_window = mine & (s_mm > lo_w) & (s_mm < hi_w)
        blocked = np.zeros(len(pts), dtype=bool)
        for poly in me.polygons:
            outside = False
            if hand_face[poly.index]:
                outside = True
            else:
                for vi in poly.vertices:
                    if not in_window[vi]:
                        outside = True
                        break
            if outside:
                for vi in poly.vertices:
                    blocked[vi] = True
        writable = in_window & ~blocked

        # --- THE CENTRELINE: three measured section centroids --------
        # Never the bone chord. The bound ring's own centroid sits
        # 14.601 mm (Left) / 13.839 mm (Right) off it, and folding that
        # offset into every radius is the error this module corrects.
        c_lo, n_lo = _section_centroid(pts, mine, station, axis, lo_w - 3.0)
        c_hi, n_hi = _section_centroid(pts, mine, station, axis, hi_w + 3.0)
        if c_lo is None or c_hi is None:
            refusals.append(
                "%s: cannot sample a frozen boundary section "
                "(proximal n=%s, distal n=%s)" % (side, n_lo, n_hi))
            continue

        def centre_at(s):
            """c(s): proximal centroid -> bound ring centroid -> distal.

            Smoothstepped on each half so the sweep is C1 at the wrist
            and meets both frozen rings without a kink.
            """
            if s <= 0.0:
                t = _smoothstep((s - lo_w) / (0.0 - lo_w))
                base = c_lo * (1.0 - t) + ring_centre * t
            else:
                t = _smoothstep(s / hi_w)
                base = ring_centre * (1.0 - t) + c_hi * t
            # keep the section exactly where it was along the axis
            off = base - station
            return station + (off - (off @ axis) * axis)

        f_lo, mean_lo = _boundary_radius_function(
            pts, mine, station, c_lo, axis, u, v, lo_w - 3.0)
        f_hi, mean_hi = _boundary_radius_function(
            pts, mine, station, c_hi, axis, u, v, hi_w + 3.0)
        if f_lo is None or f_hi is None:
            refusals.append(
                "%s: cannot sample a frozen boundary ring (lo=%s hi=%s)"
                % (side, mean_lo, mean_hi))
            continue

        idx = np.nonzero(writable)[0]
        # BEFORE, measured the same way the target will be: about the
        # centreline, so the two numbers are comparable.
        before = []
        new_pts = np.array(pts, copy=True)
        after = []
        for i in idx:
            s = float(s_mm[i])
            c = centre_at(s)
            along = float((pts[i] - c) @ axis)
            radial = (pts[i] - c) - along * axis
            r_now = float(np.linalg.norm(radial))
            if r_now < 1e-9:
                continue
            th = float(np.arctan2(radial @ v, radial @ u))
            r_w = float(r_ring(th))
            if s <= 0.0:
                t = _smoothstep((s - lo_w) / (0.0 - lo_w))
                r_target = float(f_lo(th)) * (1.0 - t) + r_w * t
            else:
                t = _smoothstep(s / hi_w)
                r_target = r_w * (1.0 - t) + float(f_hi(th)) * t
            before.append(r_now)
            after.append(r_target)
            # station and angle preserved exactly; radius only
            new_pts[i] = c + along * axis + (radial / r_now) * r_target
        before_max = float(np.max(before)) * 1000.0 if before else None
        local = (new_pts - M[:3, 3]) @ Minv[:3, :3].T
        for i in idx:
            verts_local[i] = local[i]
        moved_total += len(idx)

        side_report[side] = {
            "window_mm": [lo_w, hi_w],
            "vertices_in_window": int(in_window.sum()),
            "vertices_frozen_by_topology": int((in_window & blocked).sum()),
            "vertices_moved": int(len(idx)),
            "measured_about": (
                "a CENTRELINE through the section centroids, NOT the bone "
                "chord. The bound ring centroid is %.3f mm off the chord."
                % (float(np.linalg.norm(
                    (ring_centre - station)
                    - ((ring_centre - station) @ axis) * axis)) * 1000.0)),
            "bound_ring": {"mean_radius_mm": round(ring_mean * 1000, 4),
                           "max_radius_mm": round(ring_max * 1000, 4),
                           "source": ("approved_glb, 24 ordered points, "
                                      "about its own centroid")},
            "frozen_boundary_mean_radius_mm": {
                "proximal": round(mean_lo * 1000, 4),
                "distal": round(mean_hi * 1000, 4)},
            "max_radius_in_window_mm": {
                "before": round(before_max, 4) if before_max else None,
                "after": round(float(np.max(after)) * 1000, 4)
                if after else None},
        }
        mark("%s: %d vertices moved, max radius %s -> %s mm"
             % (side, len(idx),
                side_report[side]["max_radius_in_window_mm"]["before"],
                side_report[side]["max_radius_in_window_mm"]["after"]))

    if refusals:
        return _refuse(job, out_dir, operation, subject, subject_sha,
                       refusals, timeline, started, ledger)

    me.vertices.foreach_set("co", verts_local.reshape(-1))
    me.update()
    ledger["sides"] = side_report
    ledger["vertices_moved"] = moved_total

    # ---------------- slivers ----------------------------------------
    sliver_report = {}
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    pts_after = _world_points(obj)
    s_of_face = {}
    for side in SIDES:
        lo_b = rig.data.bones[side + "LowerArm"]
        hb = rig.data.bones[side + "Hand"]
        lo_h = (np.array(lo_b.head_local, dtype=np.float64)
                @ A[:3, :3].T + A[:3, 3])
        hd_h = (np.array(hb.head_local, dtype=np.float64)
                @ A[:3, :3].T + A[:3, 3])
        chord = hd_h - lo_h
        axis = chord / float(np.linalg.norm(chord))
        station = lo_h + chord * STATION_T[side]
        sgn = 1.0 if side == "Left" else -1.0
        for face in bm.faces:
            c = np.array(face.calc_center_median())
            cw = c @ M[:3, :3].T + M[:3, 3]
            if sgn * cw[0] <= abs(hd_h[0]) * 0.55:
                continue
            s_of_face[face.index] = float((cw - station) @ axis) * 1000.0

    before_slivers = _sliver_faces(bm, s_of_face, WINDOW_MM)
    # SCOPE THE DISSOLVE TO THE SLIVERS' OWN EDGES.
    #
    # The first attempt passed `edges=list(bm.edges)` with a tolerance
    # taken from the 95th percentile of the slivers' short edges --
    # 1.86 mm applied to the WHOLE MESH. It removed 2,462 triangles and
    # left 2 components, 28 boundary edges, 19 non-manifold edges and
    # 11 new self-intersections. A tolerance derived from a defect is
    # not a licence to apply it everywhere.
    #
    # Now: only the edges of the sliver faces are offered, and only the
    # SHORT ones -- the median short edge of the population, which is
    # the edge that makes a sliver a sliver, not the long one that
    # gives it its aspect.
    shortest = [min(e.calc_length() for e in bm.faces[fi].edges)
                for fi in before_slivers]
    dist = float(np.median(shortest)) * 1.05 if shortest else 0.0
    candidate_edges = set()
    for fi in before_slivers:
        for edge in bm.faces[fi].edges:
            if edge.calc_length() <= dist:
                candidate_edges.add(edge)
    if candidate_edges:
        bmesh.ops.dissolve_degenerate(bm, dist=dist,
                                      edges=list(candidate_edges))
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        bm.to_mesh(me)
        me.update()
    sliver_report = {
        "definition": ("longest edge >= %.0fx shortest, or area < %.3f mm2"
                       % (SLIVER_ASPECT, SLIVER_AREA_M2 * 1e6)),
        "before": len(before_slivers),
        "edges_offered": len(candidate_edges),
        "collapse_tolerance_mm": round(dist * 1000, 5),
        "scope": ("the sliver faces' own short edges only; the first "
                  "attempt offered every edge in the mesh at 1.86 mm and "
                  "split the body into two components"),
    }
    bm.free()
    mark("slivers: %d found, %d edges offered, dissolve at %.4f mm"
         % (len(before_slivers), len(candidate_edges), dist * 1000))

    # re-measure after the dissolve
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    pts_final = _world_points(obj)
    s_of_face2 = {}
    for side in SIDES:
        lo_b = rig.data.bones[side + "LowerArm"]
        hb = rig.data.bones[side + "Hand"]
        lo_h = (np.array(lo_b.head_local, dtype=np.float64)
                @ A[:3, :3].T + A[:3, 3])
        hd_h = (np.array(hb.head_local, dtype=np.float64)
                @ A[:3, :3].T + A[:3, 3])
        chord = hd_h - lo_h
        axis = chord / float(np.linalg.norm(chord))
        station = lo_h + chord * STATION_T[side]
        sgn = 1.0 if side == "Left" else -1.0
        for face in bm.faces:
            c = np.array(face.calc_center_median())
            cw = c @ M[:3, :3].T + M[:3, 3]
            if sgn * cw[0] <= abs(hd_h[0]) * 0.55:
                continue
            s_of_face2[face.index] = float((cw - station) @ axis) * 1000.0
    sliver_report["after"] = len(_sliver_faces(bm, s_of_face2, WINDOW_MM))
    final_topo = _topology(bm)
    bm.free()

    final_tris = _triangles(obj)
    final_keys = _crossing_keys(_world_points(obj), final_tris)
    introduced = sorted(final_keys - base_keys)
    ledger["slivers"] = sliver_report
    ledger["final"] = {"triangles": int(len(final_tris)),
                       "topology": final_topo,
                       "self_intersections": len(final_keys),
                       "introduced_self_intersections": len(introduced)}

    # ---------------- the narrow point, re-measured ------------------
    narrow = {}
    for side in SIDES:
        lo_b = rig.data.bones[side + "LowerArm"]
        hb = rig.data.bones[side + "Hand"]
        lo_h = (np.array(lo_b.head_local, dtype=np.float64)
                @ A[:3, :3].T + A[:3, 3])
        hd_h = (np.array(hb.head_local, dtype=np.float64)
                @ A[:3, :3].T + A[:3, 3])
        chord = hd_h - lo_h
        axis = chord / float(np.linalg.norm(chord))
        station = lo_h + chord * STATION_T[side]
        sgn = 1.0 if side == "Left" else -1.0
        pts = _world_points(obj)
        d = pts - station
        s_mm = (d @ axis) * 1000.0
        mine = sgn * pts[:, 0] > abs(hd_h[0]) * 0.55
        profile = []
        for t in np.arange(-60.0, 100.0, 2.0):
            sel = mine & (np.abs(s_mm - t) <= 2.0)
            if int(sel.sum()) < 8:
                continue
            # about the SECTION'S OWN CENTROID, the same convention the
            # contract's radius_max_m uses and the one the reshaping
            # targeted. A radius about the bone chord is a different
            # number and the two must never be compared.
            P = pts[sel]
            c = P.mean(axis=0)
            dc = P - c
            r = np.linalg.norm(dc - np.outer(dc @ axis, axis), axis=1) * 1000.0
            profile.append({"s_mm": round(float(t), 1),
                            "r_mean_mm": round(float(r.mean()), 4),
                            "r_max_mm": round(float(r.max()), 4),
                            "n": int(sel.sum())})
        best = min(profile, key=lambda row: row["r_mean_mm"]) if profile \
            else None
        narrow[side] = {"narrowest_section": best, "profile": profile}
    ledger["narrow_point"] = {
        side: narrow[side]["narrowest_section"] for side in SIDES}
    ledger["radial_profile"] = {side: narrow[side]["profile"]
                                for side in SIDES}
    mark("narrow point now: %s"
         % {s: ledger["narrow_point"][s]["s_mm"] for s in SIDES})

    # ---------------- gates ------------------------------------------
    gates = {
        "one_assembled_component": {
            "measured": final_topo["components"], "pass":
            final_topo["components"] == base_topo["components"]},
        "zero_boundary_edges": {
            "measured": final_topo["boundary_edges"],
            "pass": final_topo["boundary_edges"] == 0},
        "zero_non_manifold_edges": {
            "measured": final_topo["non_manifold_edges"],
            "pass": final_topo["non_manifold_edges"] == 0},
        "zero_non_manifold_vertices": {
            "measured": final_topo["non_manifold_verts"],
            "pass": final_topo["non_manifold_verts"] == 0},
        "zero_new_self_intersections": {
            "measured": len(introduced), "pass": not introduced},
        "triangles_within_the_ceiling": {
            "measured": int(len(final_tris)), "limit": CEILING,
            "pass": len(final_tris) <= CEILING},
        "zero_cuff_border_sliver_or_spike_faces": {
            "measured": sliver_report["after"],
            "pass": sliver_report["after"] == 0},
        "connector_max_radius_within_its_reference_bound": {
            "measured": {s: side_report[s]["max_radius_in_window_mm"]["after"]
                         for s in SIDES},
            "limit": {s: side_report[s]["bound_ring"]["max_radius_mm"]
                      for s in SIDES},
            "pass": all(
                side_report[s]["max_radius_in_window_mm"]["after"]
                <= side_report[s]["bound_ring"]["max_radius_mm"] + 1e-6
                for s in SIDES)},
    }
    for name, row in gates.items():
        if not row["pass"]:
            refusals.append("%s: measured %s" % (name, row["measured"]))
    ledger["gates"] = gates
    mark("gates measured")

    # ---------------- neutral materials, then save -------------------
    # LAST, so every measurement above was made on the real thing.
    neutral = bpy.data.materials.new(NEUTRAL_MATERIAL)
    neutral.use_nodes = True
    tree = neutral.node_tree
    tree.nodes.clear()
    bsdf = tree.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.62, 0.60, 0.60, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Roughness"].default_value = 0.62
    out_node = tree.nodes.new("ShaderNodeOutputMaterial")
    tree.links.new(bsdf.outputs[0], out_node.inputs[0])
    while obj.data.materials:
        obj.data.materials.pop()
    obj.data.materials.append(neutral)
    for poly in me.polygons:
        poly.material_index = 0
    ledger["materials"] = {
        "replaced_with": NEUTRAL_MATERIAL,
        "why": ("the ruling asks for neutral diagnostic materials so the "
                "FORM is judged without colour. Applied after every "
                "measurement, so nothing above was measured on a repaint."),
        "this_is_not_a_material_decision": True}

    out_blend = out_dir / "GEOMETRY-ONLY-diagnostic.blend"
    if refusals:
        # A GEOMETRY DIAGNOSTIC THAT REFUSES STILL HAS TO BE LOOKED AT.
        # The whole point of STEP 2 is to show what the shape does on
        # its own; a refusal that renders nothing hands back a number
        # and hides the form the number is about.
        diag = out_dir / "REFUSED-geometry-diagnostic.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(diag), copy=True)
        dsha, _ = common.sha256_file(diag)
        ledger["refused_diagnostic"] = {
            "path": str(diag), "sha256": dsha,
            "what_it_is": ("the reshaped form that FAILED its gates. It is "
                           "not a candidate and nothing descends from it, "
                           "and it is rendered so the failure can be seen "
                           "rather than argued about from counts.")}
        try:
            ledger["boards"] = _render_boards(job, out_dir, interfaces,
                                              rig, A)
            mark("REFUSED -- boards rendered anyway: %d"
                 % ledger["boards"].get("count", 0))
        except Exception as exc:                       # pragma: no cover
            ledger["boards"] = {"UNRENDERED": str(exc)}
        return _refuse(job, out_dir, operation, subject, subject_sha,
                       refusals, timeline, started, ledger)

    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend), copy=True)
    diag_sha, _ = common.sha256_file(out_blend)
    ledger["diagnostic"] = {
        "path": str(out_blend), "sha256": diag_sha,
        "what_it_is": ("STEP 2 of the correction order. It is NOT a "
                       "candidate and NOT a completed repair: its "
                       "materials are deliberately neutral and its UVs "
                       "are untouched, so it shows the FORM only.")}
    mark("diagnostic saved %s" % diag_sha[:12])

    boards = _render_boards(job, out_dir, interfaces, rig, A)
    ledger["boards"] = boards
    mark("boards rendered: %d" % boards.get("count", 0))

    receipt = {
        "schema": "af-lord-z-wrist-geometry-diagnostic-receipt/1",
        "operation_id": operation,
        "verdict": "GEOMETRY_DIAGNOSTIC_COMPLETE",
        "is_a_repair": False,
        "subject": {"path": str(subject), "sha256": subject_sha},
        "ledger": ledger,
        "refusals": [],
        "approves": ("NOTHING. STEP 2 of four. The materials are neutral "
                     "by instruction and the UV defect STEP 1 found is "
                     "untouched here by design."),
        "timeline": timeline,
        "seconds": round(time.time() - started, 1),
    }
    MD._write_receipt(job, out_dir, receipt)
    return receipt


def _refuse(job, out_dir, operation, subject, subject_sha, refusals,
            timeline, started, ledger):
    receipt = {
        "schema": "af-lord-z-wrist-geometry-diagnostic-receipt/1",
        "operation_id": operation,
        "verdict": "REFUSED",
        "is_a_repair": False,
        "subject": {"path": str(subject), "sha256": subject_sha},
        "ledger": ledger,
        "refusals": refusals,
        "approves": "NOTHING.",
        "timeline": timeline,
        "seconds": round(time.time() - started, 1),
    }
    MD._write_receipt(job, out_dir, receipt)
    raise common.JobError(
        "wrist geometry diagnostic REFUSED: %s" % "; ".join(refusals[:6]))


def _render_boards(job, out_dir, interfaces, rig, A):
    """IDENTICAL cameras to STEP 1, in clay and wireframe.

    Same framing constants, same focal length, same aim points, so the
    two diagnostics can be laid side by side and the difference is the
    subject rather than the camera.
    """
    import bpy
    board_dir = Path(job.get("boards_dir") or (out_dir / "boards"))
    board_dir.mkdir(parents=True, exist_ok=True)
    stations = {}
    for side in SIDES:
        ring = np.asarray(
            interfaces[INTERFACE_KEY[side]]
            ["reconciled_into_candidate_frame"]["centroid_m"],
            dtype=np.float64)
        stations[side] = {"ring_centroid_m": [float(x) for x in ring]}
    cameras = MD._wrist_cameras(stations, interfaces)
    rows = {}
    for treatment in ("clay", "wireframe"):
        render_common.configure_scene(
            treatment=treatment, resolution=render_common.BOARD_RESOLUTION)
        render_common.colour_management(bpy.context.scene)
        extra = (render_common.wireframe_modifier(0.00035)
                 if treatment == "wireframe" else [])
        for name, aim, direction, size in cameras:
            eye = direction / float(np.linalg.norm(direction))
            cam = render_common.place_camera(
                "gd_%s_%s" % (treatment, name),
                {"position_m": (aim + eye * (size * 85.0 / 36.0)).tolist(),
                 "look_at_m": [float(x) for x in aim], "focal_mm": 85.0})
            path = board_dir / ("geometry-only-%s-%s.png" % (name, treatment))
            rows[path.name] = render_common.render_to(
                path, cam, treatment=treatment,
                allow_list=["af_candidate"], subject="candidate",
                tile="whole-character",
                subject_of={"af_candidate": "candidate"})
        for o, mod in extra:
            o.modifiers.remove(mod)
    return {"dir": str(board_dir), "count": len(rows),
            "cameras_identical_to_step_1": True, "rows": rows}
