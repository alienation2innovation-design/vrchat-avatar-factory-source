"""What uniform scale hand4-a must take to mate with the body's wrist.

READ-ONLY. `assemble_region --scale` defaults to 145.493 mm/unit, and
that constant was inherited, not measured against THIS body. A wrong
uniform scale silently resizes an approved sculpt, so it is derived
here from the connector's own measured seam and reported beside the
consequences for the hand's reach.

THE TWO NUMBERS THAT COMPETE, and they cannot both be satisfied by one
uniform scale unless the part happens to share the old hand's
wrist-to-length ratio:

  MATE    the part's own wrist contour, scaled, must equal the body's
          measured seam circumference, because the collar lofts from
          one to the other and a mismatch is a visible pinch or flare.

  REACH   the assembled hand must extend about as far past the seam as
          the old hand did, because arm length and silhouette are
          preserved properties of the approved body.

The collar occupies the transition mask, so the part's contour lands at
the mask's DISTAL end and the part contributes only from there:

  reach_mm = collar_depth_mm + scale * (hand length from wrist to tip)

Both are reported. Neither is chosen here -- this prints the trade so
the choice is made against numbers.

    blender -b --factory-startup --python blender_scripts/qa/hand_scale_probe.py -- \
        --blend <hand4a-retopo.blend> --conn_left <json> --conn_right <json> \
        --removed_span_left_mm 221.96 --removed_span_right_mm 220.78 --out <dir>

Prints HAND_SCALE_PROBE_OK. Blender exits 0 on an uncaught exception,
so grep for the sentinel and never for the exit code.
"""
import json
import os
import sys

import numpy as np

import bmesh
import bpy
from mathutils import Vector

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from blender_scripts.authoring.connector import partaxis  # noqa: E402


CUT_TOL_M = 1e-6


def old_hand_profile(body_blend, conn, mesh_name="Beeruz_Body"):
    """The hand being REPLACED, measured with the same instrument.

    Isolated by the extractor's own rule -- bisect at the connector
    plane, then flood-fill the connected piece the child bone's tail
    sits in -- because an infinite plane along a hanging forearm also
    contains a foot, and a half-space is not a region.

    Reported along the CONNECTOR's axis, not a fresh PCA, so the
    stations mean the same thing as the connector's own -60 mm.
    """
    bpy.ops.wm.open_mainfile(filepath=body_blend, load_ui=False)
    body = bpy.data.objects.get(mesh_name)
    arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    origin = np.asarray(conn["frame"]["origin"], dtype=np.float64)
    axis = np.asarray(conn["frame"]["normal"], dtype=np.float64)
    child = conn["bones"]["child"]

    # ONE SPACE. bm.from_mesh reads LOCAL coordinates while the
    # connector frame is world, so a non-identity object matrix would
    # silently measure in two different spaces.
    if max(abs(body.matrix_world[r][c] - (1.0 if r == c else 0.0))
           for r in range(4) for c in range(4)) > 1e-9:
        raise SystemExit("the body object carries a non-identity matrix; "
                         "bake it before measuring against a world frame")

    bm = bmesh.new()
    bm.from_mesh(body.data)
    bmesh.ops.bisect_plane(bm, geom=list(bm.verts) + list(bm.edges)
                           + list(bm.faces), dist=1e-7,
                           plane_co=Vector(origin), plane_no=Vector(axis),
                           clear_outer=False, clear_inner=False)
    bm.verts.ensure_lookup_table()
    tail = np.asarray(arm.matrix_world @ arm.data.bones[child].tail_local)

    def signed(v):
        return float(np.dot(np.asarray(v.co, dtype=np.float64) - origin, axis))

    distal = {v for v in bm.verts if signed(v) > CUT_TOL_M}
    seed = min(distal, key=lambda v: float(np.linalg.norm(
        np.asarray(v.co, dtype=np.float64) - tail)))
    seen, stack = {seed}, [seed]
    while stack:
        vert = stack.pop()
        for edge in vert.link_edges:
            other = edge.other_vert(vert)
            if other in distal and other not in seen:
                seen.add(other)
                stack.append(other)
    on_plane = {v for v in bm.verts if abs(signed(v)) <= CUT_TOL_M}
    keep = seen | on_plane
    doomed = [f for f in bm.faces if not all(v in keep for v in f.verts)]
    bmesh.ops.delete(bm, geom=doomed, context="FACES")
    bm.verts.ensure_lookup_table()
    loose = [v for v in bm.verts if not v.link_faces]
    if loose:
        bmesh.ops.delete(bm, geom=loose, context="VERTS")

    mesh = bpy.data.meshes.new("old_hand")
    bm.to_mesh(mesh)
    bm.free()
    hand = bpy.data.objects.new("old_hand", mesh)
    bpy.context.scene.collection.objects.link(hand)

    pts = np.array([tuple(v.co) for v in mesh.vertices], dtype=np.float64)
    station = (pts - origin) @ axis
    lo, hi = float(station.min()), float(station.max())

    # Sections along the CONNECTOR axis. The hand ring is picked by
    # LOCATION -- the contour whose centroid is nearest the running
    # hand axis -- never by rank, because rank is what made an infinite
    # plane look like a region.
    stations = partaxis.sweep([hand], axis, origin, lo, hi, 61)
    tip = pts[int(np.argmax(station))]
    line_a, line_b = origin + axis * lo, tip

    rows = []
    for st in stations:
        best = None
        for r in st["rows"]:
            c = np.asarray(r["centroid"], dtype=np.float64)
            t = float(np.dot(c - line_a, axis))
            d = float(np.linalg.norm(c - (line_a + axis * t)))
            if best is None or d < best[0]:
                best = (d, r["perimeter"])
        rows.append({"station_mm": (lo + (hi - lo) * st["t"]) * 1000.0,
                     "contours": st["contours"],
                     "nearest_axis_perimeter_mm": (best[1] * 1000.0
                                                   if best else None)})

    distal_rows = [r for r in rows if r["nearest_axis_perimeter_mm"]]
    widest = max(distal_rows, key=lambda r: r["nearest_axis_perimeter_mm"])
    return {
        "vertices": len(mesh.vertices),
        "span_past_seam_mm": (hi - lo) * 1000.0,
        "proximal_station_mm": lo * 1000.0,
        "widest_single_ring_mm": widest["nearest_axis_perimeter_mm"],
        "widest_at_station_mm": widest["station_mm"],
        "sections": rows,
    }


def args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = {}
    for i in range(0, len(argv) - 1, 2):
        out[argv[i].lstrip("-").replace("-", "_")] = argv[i + 1]
    return out


def main():
    a = args()
    bpy.ops.wm.open_mainfile(filepath=a["blend"], load_ui=False)
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    if len(meshes) != 1:
        raise SystemExit("expected one mesh, found %d" % len(meshes))
    obj = meshes[0]

    axis, centre, lo, hi, wrist_t, evidence = partaxis.orient_and_find_wrist(meshes)
    stations = partaxis.sweep(meshes, axis, centre, lo, hi, 41)

    span_units = float(hi - lo)
    # The part contributes everything DISTAL of its own wrist contour;
    # its proximal stub is discarded by the collapse and the collar.
    wrist_to_tip_units = span_units * (1.0 - float(wrist_t))

    at_wrist = min(stations, key=lambda s: abs(s["t"] - wrist_t))
    if at_wrist["contours"] != 1:
        raise SystemExit(
            "the wrist station opens %d contours, not 1: partaxis did not "
            "land on a wrist" % at_wrist["contours"])
    wrist_perimeter_units = float(at_wrist["perimeter"])

    # The widest SINGLE ring distal of the wrist is the palm; summing
    # the rings would add four fingers together and report a number no
    # cross-section has.
    distal = [s for s in stations if s["t"] >= wrist_t and s["perimeter"]]
    palm = max(distal, key=lambda s: s["perimeter"])
    widest_units = float(palm["perimeter"])

    report = {
        "schema": "af-hand-scale-probe/1",
        "subject": a["blend"],
        "axis": [float(x) for x in axis],
        "wrist_t": float(wrist_t),
        "span_units": span_units,
        "wrist_to_tip_units": wrist_to_tip_units,
        "wrist_perimeter_units": wrist_perimeter_units,
        "widest_single_ring_units": widest_units,
        "widest_single_ring_t": float(palm["t"]),
        "stations": [{"t": x["t"], "contours": x["contours"],
                      "perimeter_units": x["perimeter"]} for x in stations],
        "sides": {},
        "rule": ("MATE scale = seam_circumference_mm / wrist_perimeter_units; "
                 "REACH scale = (removed_span_mm - collar_depth_mm) / "
                 "wrist_to_tip_units"),
    }

    for side in ("left", "right"):
        conn = json.load(open(a["conn_%s" % side], encoding="utf-8"))
        old_hand = old_hand_profile(a["body"], conn)
        seam_mm = float(conn["dimensions"]["circumference_mm"])
        collar_mm = float(conn["collar"]["overlap_depth_mm"])
        removed_mm = float(a["removed_span_%s_mm" % side])

        mate = seam_mm / wrist_perimeter_units
        reach = (removed_mm - collar_mm) / wrist_to_tip_units
        default = 145.493

        rows = {}
        for name, scale in (("mate", mate), ("reach", reach),
                            ("inherited_default", default)):
            rows[name] = {
                "mm_per_unit": scale,
                "part_wrist_circumference_mm": scale * wrist_perimeter_units,
                "part_palm_circumference_mm": scale * widest_units,
                "wrist_error_vs_seam_mm": scale * wrist_perimeter_units - seam_mm,
                "wrist_error_pct": 100.0 * (scale * wrist_perimeter_units
                                            - seam_mm) / seam_mm,
                "assembled_reach_past_seam_mm": collar_mm + scale * wrist_to_tip_units,
                "reach_error_vs_old_hand_mm": (collar_mm + scale * wrist_to_tip_units
                                               - removed_mm),
                "reach_error_pct": 100.0 * (collar_mm + scale * wrist_to_tip_units
                                            - removed_mm) / removed_mm,
            }
        # A fourth candidate, measured rather than argued: the scale
        # at which the NEW hand's widest section equals the OLD hand's.
        # Bulk is what reads as hand size in silhouette, and the seam
        # sits beneath the cuff, so the seam circumference is a GARMENT
        # measurement and mating to it inflates a bare wrist.
        bulk = old_hand["widest_single_ring_mm"] / widest_units
        rows["bulk"] = {
            "mm_per_unit": bulk,
            "part_wrist_circumference_mm": bulk * wrist_perimeter_units,
            "part_palm_circumference_mm": bulk * widest_units,
            "wrist_error_vs_seam_mm": bulk * wrist_perimeter_units - seam_mm,
            "wrist_error_pct": 100.0 * (bulk * wrist_perimeter_units
                                        - seam_mm) / seam_mm,
            "assembled_reach_past_seam_mm": collar_mm + bulk * wrist_to_tip_units,
            "reach_error_vs_old_hand_mm": (collar_mm + bulk * wrist_to_tip_units
                                           - removed_mm),
            "reach_error_pct": 100.0 * (collar_mm + bulk * wrist_to_tip_units
                                        - removed_mm) / removed_mm,
        }
        report["sides"][side] = {
            "old_hand": old_hand,
            "seam_circumference_mm": seam_mm,
            "collar_depth_mm": collar_mm,
            "old_hand_span_past_seam_mm": removed_mm,
            "candidates": rows,
        }

    out_dir = a["out"]
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "scale.json")
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(report, fh, indent=2, sort_keys=True)
    print(json.dumps(report, indent=2, sort_keys=True))
    print("HAND_SCALE_PROBE_OK", path)


main()
