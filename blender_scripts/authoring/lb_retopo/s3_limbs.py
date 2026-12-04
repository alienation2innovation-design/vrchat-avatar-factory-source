"""S3 / checkpoint R3 -- is this topology actually deformable?

The brief lists fourteen places that have to bend: neck, shoulders,
armpits, chest, elbows, wrists, palms, finger bases, hips, crotch,
knees, ankles, feet, tail base, tail, ear bases. QuadriFlow does not
know any of them by name, so this stage does not take its word for it:
each joint is located from the S0 anatomy, and the mesh is asked two
questions there.

  RING RESOLUTION -- how many edges CROSS the joint plane. It is a
  crossing count and nothing more. It was described here as "how many
  quads go around the limb", and that reading is true only if every
  counted edge lies on ONE closed ring, which this stage never checks.
  `quads_around_the_limb` is a REFUSED reading now, named in
  `UNMEASURED_QUANTITIES`. Under about eight crossings a bend creases
  into a polygon, so the number is still worth having -- as what it is.

  LOOPS IN THE BEND ZONE -- an ESTIMATE. Twice the half-zone divided by
  the MEDIAN projected edge length, rounded: one spacing standing in for
  the whole zone. No ring is traversed. Under three, the bend has
  nowhere to distribute itself and the surface pinches.

  NEITHER BENDS ANYTHING. The often-quoted wrist "74/66 rings" are
  crossing counts; the estimated loops at those same joints were 13 and
  14. `QUANTITY_METHODS` carries the method beside each number and
  `joint_quantity()` makes a caller NAME what it thinks it is reading.

Where a joint fails, the band around it is subdivided and the joint is
re-measured, so the report always states the AFTER figure next to the
threshold it had to clear.

The hands get a third question, because the approved master's own hands
have partly fused fingers: how many separate tubes does a cut across
the fingers actually find?
"""
from __future__ import annotations

import json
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
import numpy as np  # noqa: E402

from blender_scripts.authoring.lb_retopo import anatomy, common  # noqa: E402

MIN_RING_RESOLUTION = 8
MIN_LOOPS_IN_ZONE = 3

#: WHAT THE TWO JOINT NUMBERS ACTUALLY ARE, carried in every joint row
#: so a number cannot travel without its method.
#:
#: The often-quoted wrist "74/66 rings" are CROSSING-EDGE COUNTS. The
#: estimated loop counts at those same two joints were 13 and 14.
#: Neither quantity traverses a closed ring, neither one knows whether
#: the edges it counted belong to the same ring, and neither one bends
#: anything. The docstring at the top of this file says "how many quads
#: go around the limb", which is the reading this annotation exists to
#: stop: it is true only if every crossing edge lies on one closed ring,
#: and nothing here checks that.
QUANTITY_METHODS = {
    "ring_resolution": {
        "counts": "edges that cross the joint plane within the sample "
                  "radius",
        "how": "the signed distance to the plane is taken at both ends of "
               "each edge and a sign change is counted; no ring is walked "
               "and no two edges are ever shown to share a ring",
        "traverses_a_closed_ring": False,
        "is_a_loop_count": False,
        "estimated": False,
        "tests_bending": False,
        "unit": "edges",
    },
    "loops_in_zone": {
        "counts": "an ESTIMATE of how many edge rings sit inside the bend "
                  "zone",
        "how": "twice the half-zone divided by the MEDIAN projected edge "
               "length, rounded to an integer; a single spacing stands in "
               "for the whole zone and no ring is identified",
        "traverses_a_closed_ring": False,
        "is_a_loop_count": False,
        "estimated": True,
        "tests_bending": False,
        "unit": "loops (estimated)",
    },
}

#: Readings this stage cannot supply at all. Asking for one is a caller
#: error, not a number -- and each of these is a reading the two counts
#: above have actually been given.
UNMEASURED_QUANTITIES = {
    "traversed_loops": "nothing here walks a ring; ring_resolution counts "
                       "crossing edges and loops_in_zone divides a span by "
                       "a median edge length",
    "traversed_rings": "same -- no ring is ever closed or identified",
    "quads_around_the_limb": "that is ring_resolution's crossing-edge count "
                             "only if every crossing edge lies on one closed "
                             "ring, which is never checked",
    "bend_quality": "this stage measures REST topology and never poses the "
                    "mesh; g3_poses is what bends the rig",
    "deformation_pass": "a topology count is not a deformation verdict",
}

FACE_PARTS = (common.EYE_L_OBJECT, common.EYE_R_OBJECT,
              common.TEETH_UP_OBJECT, common.TEETH_LO_OBJECT,
              common.TONGUE_OBJECT)


def joint_quantity(row, quantity):
    """Read ONE measured quantity out of a joint row, BY NAME.

    A caller has to say what it thinks it is reading, because the
    misreading this guards against is silent and produced a real number:
    `ring_resolution` was quoted as a traversed ring count for the wrist
    and it is a count of edges crossing a plane. Asking this row for a
    quantity the stage never measured raises instead of handing back a
    number that would be read as the wrong thing.
    """
    if quantity in UNMEASURED_QUANTITIES:
        raise ValueError(
            f"s3_limbs does not measure {quantity!r}: "
            f"{UNMEASURED_QUANTITIES[quantity]}")
    if quantity not in QUANTITY_METHODS:
        raise ValueError(
            f"s3_limbs reports no quantity named {quantity!r}; it reports "
            f"{sorted(QUANTITY_METHODS)}")
    if quantity not in row:
        raise KeyError(f"this joint row carries no {quantity!r}")
    return row[quantity]


def audit_joint_row(row) -> list:
    """Complaints about a joint row whose numbers could still be misread.

    Empty means the row states its own method. This is a check on how a
    row REPORTS, not on whether the joint passed.
    """
    problems = []
    method = row.get("measurement_method")
    if not isinstance(method, dict):
        return ["the row carries no measurement_method, so its numbers "
                "travel without saying what they are"]
    for quantity, truth in QUANTITY_METHODS.items():
        if quantity not in row:
            continue
        declared = method.get(quantity)
        if not isinstance(declared, dict):
            problems.append(
                f"{quantity} is reported with no method beside it")
            continue
        for claim in ("traverses_a_closed_ring", "is_a_loop_count",
                      "tests_bending"):
            if declared.get(claim):
                problems.append(
                    f"{quantity} is annotated {claim}=True, which nothing "
                    f"in this stage measures")
        if declared.get("estimated") != truth["estimated"]:
            problems.append(
                f"{quantity} is annotated estimated="
                f"{declared.get('estimated')!r} but this stage computes it "
                f"estimated={truth['estimated']!r}")
    for unmeasured in UNMEASURED_QUANTITIES:
        if unmeasured in row:
            problems.append(
                f"the row reports {unmeasured!r}, which this stage cannot "
                f"measure: {UNMEASURED_QUANTITIES[unmeasured]}")
    return problems


def region_points(points, region, name):
    sel = region == common.REGION_ID[name]
    return points[sel] if sel.any() else None


def joint_sites(points, region, s0):
    """Every joint the brief names, located from measured anatomy."""
    sites = {}
    lo_z = s0["bounds"]["min"][2]
    neck_z = float(s0["neck"]["neck_z_m"])
    crotch_z = s0["lower_body"].get("crotch_z_m")
    sites["neck"] = {"point": np.array([0.0, 0.0, neck_z]),
                     "axis": np.array([0.0, 0.0, 1.0]), "half_zone": 0.045}

    for side, sign in (("left", 1.0), ("right", -1.0)):
        arm = region_points(points, region, f"arm_{side}")
        hand = region_points(points, region, f"hand_{side}")
        if arm is None or hand is None:
            continue
        shoulder_x = float(np.percentile(np.abs(arm[:, 0]), 2.0)) * sign
        wrist_x = float(np.percentile(np.abs(hand[:, 0]), 2.0)) * sign
        elbow_x = (shoulder_x + wrist_x) / 2.0
        axis = np.array([sign, 0.0, 0.0])
        for name, x, zone in (("shoulder", shoulder_x, 0.055),
                              ("elbow", elbow_x, 0.045),
                              ("wrist", wrist_x, 0.030)):
            band = np.abs(arm[:, 0] - x) < 0.02
            if not band.any():
                band = np.abs(np.concatenate([arm[:, 0], hand[:, 0]]) - x) < 0.03
                pool = np.vstack([arm, hand])
            else:
                pool = arm
            centre = pool[band].mean(axis=0) if band.any() else None
            if centre is None:
                continue
            centre[0] = x
            sites[f"{name}_{side}"] = {"point": centre, "axis": axis,
                                       "half_zone": zone}
        # armpit: where the arm meets the torso, one shoulder-radius in
        armpit = arm[np.abs(arm[:, 0] - shoulder_x) < 0.03]
        if len(armpit):
            point = armpit.mean(axis=0)
            point[2] = float(np.percentile(armpit[:, 2], 12.0))
            sites[f"armpit_{side}"] = {"point": point, "axis": axis,
                                       "half_zone": 0.040}

        leg = region_points(points, region, f"leg_{side}")
        foot = region_points(points, region, f"foot_{side}")
        if leg is None or foot is None:
            continue
        ankle_z = float(s0["ankles"][f"foot_{side}"]["ankle_z_m"])
        hip_z = float(crotch_z) if crotch_z is not None else lo_z + 0.9
        knee_z = (hip_z + ankle_z) / 2.0
        axis_z = np.array([0.0, 0.0, 1.0])
        for name, z, zone in (("hip", hip_z, 0.060),
                              ("knee", knee_z, 0.055),
                              ("ankle", ankle_z, 0.030)):
            band = np.abs(leg[:, 2] - z) < 0.025
            if not band.any():
                continue
            centre = leg[band].mean(axis=0)
            centre[2] = z
            sites[f"{name}_{side}"] = {"point": centre, "axis": axis_z,
                                       "half_zone": zone}

        ear = region_points(points, region, f"ear_{side}")
        if ear is not None:
            base_z = float(np.percentile(ear[:, 2], 3.0))
            band = np.abs(ear[:, 2] - base_z) < 0.02
            centre = ear[band].mean(axis=0) if band.any() else ear.mean(axis=0)
            centre[2] = base_z
            sites[f"ear_base_{side}"] = {"point": centre,
                                         "axis": np.array([0.0, 0.0, 1.0]),
                                         "half_zone": 0.030}

    if crotch_z is not None:
        sites["crotch"] = {"point": np.array([0.0, 0.0, float(crotch_z)]),
                           "axis": np.array([0.0, 0.0, 1.0]),
                           "half_zone": 0.050}

    tail = region_points(points, region, "tail")
    if tail is not None:
        base_z = float(np.percentile(tail[:, 2], 97.0))
        band = np.abs(tail[:, 2] - base_z) < 0.03
        centre = tail[band].mean(axis=0) if band.any() else tail.mean(axis=0)
        centre[2] = base_z
        sites["tail_base"] = {"point": centre,
                              "axis": np.array([0.0, 0.0, 1.0]),
                              "half_zone": 0.050}
        mid_z = float(np.median(tail[:, 2]))
        band = np.abs(tail[:, 2] - mid_z) < 0.03
        centre = tail[band].mean(axis=0)
        centre[2] = mid_z
        sites["tail_mid"] = {"point": centre,
                             "axis": np.array([0.0, 0.0, 1.0]),
                             "half_zone": 0.060}
    return sites


def measure_joint(bm, site, radius=0.10):
    """Ring resolution and loop count at one joint."""
    point = np.asarray(site["point"], dtype=np.float64)
    axis = np.asarray(site["axis"], dtype=np.float64)
    axis = axis / max(np.linalg.norm(axis), 1e-12)
    half = float(site["half_zone"])

    crossing = 0
    lengths = []
    zone_verts = 0
    for edge in bm.edges:
        a = np.array(edge.verts[0].co)
        b = np.array(edge.verts[1].co)
        mid = (a + b) / 2.0
        if np.linalg.norm(mid - point) > radius:
            continue
        sa = float(np.dot(a - point, axis))
        sb = float(np.dot(b - point, axis))
        if abs(sa) < half or abs(sb) < half:
            lengths.append(abs(sa - sb))
        if sa == 0.0 or sb == 0.0 or (sa > 0) != (sb > 0):
            crossing += 1
    for vert in bm.verts:
        p = np.array(vert.co)
        if np.linalg.norm(p - point) > radius:
            continue
        if abs(float(np.dot(p - point, axis))) < half:
            zone_verts += 1

    along = [length for length in lengths if length > 1e-5]
    step = float(np.median(along)) if along else 0.0
    loops = int(round(2 * half / step)) if step > 1e-6 else 0
    return {
        "point": [round(float(v), 5) for v in point],
        "axis": [round(float(v), 4) for v in axis],
        "half_zone_m": half,
        "ring_resolution": crossing,
        "loops_in_zone": loops,
        "median_step_mm": round(step * 1000, 3),
        "vertices_in_zone": zone_verts,
        "ring_ok": crossing >= MIN_RING_RESOLUTION,
        "loops_ok": loops >= MIN_LOOPS_IN_ZONE,
        # The method travels WITH the number, in the same row, because
        # a row is what gets quoted on its own.
        "measurement_method": QUANTITY_METHODS,
        "ring_ok_gates": "ring_resolution, a crossing-edge count",
        "loops_ok_gates": "loops_in_zone, an ESTIMATED loop count",
    }


def triangles_of(obj):
    """(T,3) vertex indices, triangulated by Blender itself."""
    mesh = obj.data
    mesh.calc_loop_triangles()
    count = len(mesh.loop_triangles)
    flat = np.empty(count * 3, dtype=np.int32)
    mesh.loop_triangles.foreach_get("vertices", flat)
    return flat.reshape(count, 3)


def finger_separation(obj, points, region, side):
    """How many separate digits a plane cut across the hand finds.

    Reported for the retopology AND for the approved master, because the
    master's own hands have partly fused digits: a low count here can be
    a property of what Gary approved rather than a retopology fault, and
    only the pair distinguishes those.
    """
    mask = region == common.REGION_ID[f"hand_{side}"]
    hand = points[mask]
    if len(hand) < 40:
        return {"measured": False, "why": "hand region too small"}

    centred = hand - hand.mean(axis=0)
    _, _, vectors = np.linalg.svd(centred, full_matrices=False)
    axis = vectors[0]
    projection = centred @ axis
    # The fingertip end is the one further from the body midline.
    if abs(hand[projection.argmax(), 0]) < abs(hand[projection.argmin(), 0]):
        axis = -axis
        projection = -projection
    base = float(projection.min())
    span = float(projection.max() - base)

    triangles = triangles_of(obj)
    keep = mask[triangles].all(axis=1)
    triangles = triangles[keep]

    cuts = []
    # A fine sweep, not five spot checks: the digits splay, so no single
    # plane crosses all of them at once and a coarse sweep can miss the
    # one height where they are all separate.
    for frac in np.round(np.arange(0.40, 0.99, 0.03), 3).tolist():
        origin = hand.mean(axis=0) + axis * (base + span * frac)
        contours, faces = anatomy.cross_section_contours(
            points, triangles, origin, axis)
        cuts.append({"frac": frac, "contours": contours,
                     "triangles_cut": faces})
    found = [c["contours"] for c in cuts]
    return {
        "measured": True,
        "hand_span_along_axis_m": round(span, 5),
        "axis": [round(float(v), 4) for v in axis],
        "cuts": cuts,
        "max_separate_digits": max(found) if found else 0,
        "method": "closed contours of a plane cut through the hand's own "
                  "principal axis; union-find over shared cut edges",
    }


def densify_band(bm, site, radius=0.09):
    point = np.asarray(site["point"], dtype=np.float64)
    axis = np.asarray(site["axis"], dtype=np.float64)
    axis = axis / max(np.linalg.norm(axis), 1e-12)
    half = float(site["half_zone"])
    faces = []
    for face in bm.faces:
        centre = np.array(face.calc_center_median())
        if np.linalg.norm(centre - point) > radius:
            continue
        if abs(float(np.dot(centre - point, axis))) < half:
            faces.append(face)
    if not faces:
        return 0
    edges = {e for f in faces for e in f.edges}
    bmesh.ops.subdivide_edges(bm, edges=list(edges), cuts=1,
                              use_grid_fill=True)
    bm.faces.ensure_lookup_table()
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    return len(faces)


def main():
    job = common.job_from_argv()
    out_dir = Path(job["out_dir"])
    started = time.time()
    s0 = json.loads((out_dir / "s0_proxy.json").read_text(encoding="utf-8"))

    common.open_stage(out_dir / "stages" / "r2_face.blend")
    shell = bpy.data.objects[common.SHELL_OBJECT]
    proxy = bpy.data.objects[common.PROXY_OBJECT]

    proxy_points = common.verts_array(proxy)
    proxy_region = common.get_int_attribute(proxy, "lb_region")
    shell_region = common.get_int_attribute(shell, "lb_region")
    shell_points = common.verts_array(shell)

    sites = joint_sites(proxy_points, proxy_region, s0)
    ring_method = QUANTITY_METHODS["ring_resolution"]
    loop_method = QUANTITY_METHODS["loops_in_zone"]
    report = {"stage": "s3_limbs",
              # The old integer-valued keys are UNCHANGED, so every
              # historical reader of `thresholds` keeps working. What
              # each comparison is actually gating is added beside them
              # rather than folded into them.
              "thresholds": {"ring_resolution": MIN_RING_RESOLUTION,
                             "loops_in_zone": MIN_LOOPS_IN_ZONE},
              "threshold_meanings": {
                  "ring_resolution": {
                      "minimum": MIN_RING_RESOLUTION,
                      "gates_the_quantity": "ring_resolution",
                      "which_is": ring_method["counts"],
                      "compared_as": "crossing-edge count >= minimum",
                      "reported_as": "ring_ok"},
                  "loops_in_zone": {
                      "minimum": MIN_LOOPS_IN_ZONE,
                      "gates_the_quantity": "loops_in_zone",
                      "which_is": loop_method["counts"],
                      "compared_as": "ESTIMATED loop count >= minimum",
                      "reported_as": "loops_ok"}},
              "quantity_methods": QUANTITY_METHODS,
              "unmeasured_quantities": UNMEASURED_QUANTITIES,
              "joint_count": len(sites)}

    bm = bmesh.new()
    bm.from_mesh(shell.data)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    before = {name: measure_joint(bm, site) for name, site in sites.items()}
    failing = [name for name, row in before.items()
               if not (row["ring_ok"] and row["loops_ok"])]
    report["joints_before"] = before
    report["failing_before"] = failing

    densified = {}
    if bool(job.get("densify", True)):
        for name in failing:
            count = densify_band(bm, sites[name])
            if count:
                densified[name] = count
    report["densified_faces"] = densified

    after = {name: measure_joint(bm, site) for name, site in sites.items()}
    report["joints_after"] = after
    report["failing_after"] = [
        name for name, row in after.items()
        if not (row["ring_ok"] and row["loops_ok"])]

    bm.to_mesh(shell.data)
    shell.data.update()
    bm.free()

    # region tags have to be re-derived: subdivision made new vertices
    import mathutils
    tree = mathutils.kdtree.KDTree(len(proxy_points))
    for index, point in enumerate(proxy_points):
        tree.insert(mathutils.Vector(point), index)
    tree.balance()
    new_points = common.verts_array(shell)
    tags = np.zeros(len(new_points), dtype=np.int32)
    for index, point in enumerate(new_points):
        _, near, _ = tree.find(mathutils.Vector(point))
        tags[index] = proxy_region[near]
    common.set_int_attribute(shell, "lb_region", tags)

    report["fingers"] = {
        f"retopo_{side}": finger_separation(shell, new_points, tags, side)
        for side in ("left", "right")}
    report["fingers_on_approved_master"] = {
        f"proxy_{side}": finger_separation(proxy, proxy_points, proxy_region,
                                           side)
        for side in ("left", "right")}

    bm = bmesh.new()
    bm.from_mesh(shell.data)
    report["shell"] = {
        "vertices": len(bm.verts),
        "faces": len(bm.faces),
        "quads": sum(1 for f in bm.faces if len(f.verts) == 4),
        "tris": sum(1 for f in bm.faces if len(f.verts) == 3),
        "ngons": sum(1 for f in bm.faces if len(f.verts) > 4),
        "triangles": sum(max(0, len(f.verts) - 2) for f in bm.faces),
        "boundary_edges": sum(1 for e in bm.edges if e.is_boundary),
        "non_manifold_edges": sum(1 for e in bm.edges if not e.is_manifold),
    }
    bm.free()
    parts = [bpy.data.objects[n] for n in FACE_PARTS if n in bpy.data.objects]
    report["triangles_total"] = (report["shell"]["triangles"]
                                 + sum(common.triangle_count(o)
                                       for o in parts))

    proxy.hide_render = True
    blend = out_dir / "stages" / "r3_limbs.blend"
    common.save_as(blend)
    report["blend"] = blend.as_posix()
    report["wall_seconds"] = round(time.time() - started, 1)
    common.write_json(out_dir / "s3_limbs.json", report)
    # `ok` WAS A LITERAL True, announced beside a populated
    # `failing_joints` list -- the same defect this wave fixed in
    # g3_poses. It is derived now. The driver never read this field
    # (it builds its own `ok` from the return code alone), so nothing
    # downstream changes behaviour; what changes is that the announced
    # claim stops contradicting the list printed next to it.
    common.announce({"stage": "s3_limbs",
                     "ok": not report["failing_after"],
                     "ok_is_derived_from": "failing_joints",
                     "ok_means": "every located joint cleared both declared "
                                 "thresholds; this is NOT a QA verdict and "
                                 "NOT a visual approval",
                     "blend": blend.as_posix(),
                     "triangles_total": report["triangles_total"],
                     "failing_joints": report["failing_after"]})


# Guarded. Blender runs a --python script as __main__, so this still
# fires for a stage run -- but an unguarded call meant that merely
# IMPORTING a stage module executed it. s10_review imported one
# constant from s4_uvbake and re-ran the entire bake as a side effect.
if __name__ == "__main__":
    main()
