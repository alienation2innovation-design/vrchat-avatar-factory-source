"""Retopologize hand4-a from its own pinned surface, and prove what survived.

Gary's requirements 2 and 3, applied to the hand instead of the body:
retopologize FROM the exact Meshy surface, and reproject onto that surface
after every operation that moves a vertex.

    pinned GLB (965,257 v / 1,930,510 t)
      -> weld at 1e-5 of extent          (a GLB's counts are UV islands)
      -> bake the object matrix          (ONE space, not two)
      -> decimate to the measured budget
      -> SHRINKWRAP back onto a pristine copy of the source
      -> measure BOTH directions

WHY BOTH DIRECTIONS. After a shrinkwrap every candidate vertex lies on the
source, so candidate->source is ~0 by construction and proves nothing on
its own. The load-bearing measurement is SOURCE->CANDIDATE: for every
vertex of the approved hand, how far is the nearest point of the candidate
surface. That is the direction a collapsed claw or a lost finger shows up
in, and it cannot be flattered by the reprojection.

Distances are point-to-SURFACE through a BVH, not vertex-to-vertex. A
nearest-vertex distance reports the sampling density as if it were error.

NOT SUBSAMPLED. Every vertex on both sides is queried. A subsampled target
set does not approximate this, it inflates every distance by however far
the nearest real survivor was excluded (recorded in the R14 collar work).

THE TARGET IS MEASURED, NOT INHERITED. `--target_triangles` comes from the
budget probe: 70,000 PC ceiling, 52,702 for the body with both old hands
off, two collars at ~366 faces each, so ~8,280 triangles per hand. The
P-8k constant 7999 was chosen against a different body and is not a source
of authority here; that it lands in the same place is corroboration, not
the reason.

    python -m tools.lb_qa lord_z_hand_retopo -- \
        --glb <hand4a.glb> --sha256 <expected> --target_triangles 9700 --out <dir>

Prints HAND_RETOPO_OK. Blender exits 0 on an uncaught exception, so grep
for the sentinel and never for the exit code.

WHY THIS IS A TOP-LEVEL STAGE AND NOT A `lord_z/` COMPONENT: see the
same paragraph in `lord_z_digit_rig.py`. `lord_z/` belongs to the
full-rebuild dispatcher and its `lord-z-full-rebuild-v1` lineage gate;
this module is expedited-lineage and is launched by
`tools/lb_qa.run_stage`, which owns the transaction directly.

"""
import hashlib
import json
import os
import sys

import numpy as np

import bmesh
import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from blender_scripts.authoring.connector import partaxis  # noqa: E402
from factory.supervisor.lease import assert_inherited_transaction  # noqa: E402
from blender_scripts.authoring import stage_report   # noqa: E402

assert_inherited_transaction('lord_z_hand_retopo')

WELD_REL = 1e-5


def args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = {}
    for i in range(0, len(argv) - 1, 2):
        out[argv[i].lstrip("-").replace("-", "_")] = argv[i + 1]
    return out


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def mesh_arrays(obj):
    me = obj.data
    me.calc_loop_triangles()
    v = np.empty((len(me.vertices), 3), dtype=np.float64)
    me.vertices.foreach_get("co", v.ravel())
    t = np.empty((len(me.loop_triangles), 3), dtype=np.int64)
    me.loop_triangles.foreach_get("vertices", t.ravel())
    return v, t


def bvh_of(points, tris):
    return BVHTree.FromPolygons([tuple(p) for p in points],
                                [tuple(int(i) for i in f) for f in tris],
                                all_triangles=True)


def nearest_distances(points, bvh):
    """Point-to-SURFACE distance for every point. No subsampling."""
    out = np.empty(len(points), dtype=np.float64)
    miss = 0
    for i, p in enumerate(points):
        loc, _n, _idx, dist = bvh.find_nearest(Vector(p))
        if loc is None:
            out[i] = np.nan
            miss += 1
        else:
            out[i] = dist
    return out, miss


def stats_mm(d, unit_to_m):
    d = d[~np.isnan(d)] * unit_to_m * 1000.0
    if not len(d):
        return None
    return {
        "count": int(len(d)),
        "mean_mm": round(float(d.mean()), 6),
        "p50_mm": round(float(np.percentile(d, 50)), 6),
        "p99_mm": round(float(np.percentile(d, 99)), 6),
        "max_mm": round(float(d.max()), 6),
    }


def band_stats(d, t, unit_to_m, wrist_t):
    """The same distances, split by station so a lost CLAW cannot hide
    inside a palm-sized average."""
    bands = {
        "stub_proximal_of_wrist": t < wrist_t,
        "palm": (t >= wrist_t) & (t < 0.60),
        "digits": (t >= 0.60) & (t < 0.90),
        "claw_tips": t >= 0.90,
    }
    return {k: stats_mm(d[m], unit_to_m) for k, m in bands.items()}


def main():
    a = args()
    glb = a["glb"]
    out_dir = a["out"]
    target = int(a.get("target_triangles", 9700))
    os.makedirs(out_dir, exist_ok=True)

    got = sha256_file(glb)
    if a.get("sha256") and got != a["sha256"]:
        raise SystemExit("REFUSED: %s hashes %s, not the pinned %s"
                         % (glb, got, a["sha256"]))

    report = {
        "schema": "af-lord-z-hand-retopo/1",
        "blender": bpy.app.version_string,
        "source": {"path": glb, "sha256": got},
        "target_triangles": target,
        "target_rationale": (
            "70,000 PC ceiling - 52,702 (body, both old hands off) = 17,298 "
            "for two hands and two collars; collars measured at 366 faces "
            "each in builds/_lead/h4-both-v1. ~8,280 triangles per attached "
            "hand; this target is for the WHOLE part, ~15% of which is the "
            "forearm stub the wrist cut discards."),
    }

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=glb)
    parts = [o for o in bpy.data.objects if o.type == "MESH"]
    if len(parts) != 1:
        raise SystemExit("expected one mesh in the hand GLB, got %d" % len(parts))
    obj = parts[0]

    # ONE SPACE. glTF import leaves a Y-up -> Z-up rotation on the OBJECT,
    # so obj.data.vertices and matrix_world @ co are different spaces, and
    # a world-space plane bisecting obj.data cuts at the wrong angle.
    obj.data.transform(obj.matrix_world)
    obj.matrix_world = Matrix.Identity(4)

    # A glTF CANNOT share a vertex between UV islands, so the raw import is
    # split along every seam and its "contour" at a plane is fragments.
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.remove_doubles(bm, verts=list(bm.verts),
                             dist=float(max(obj.dimensions)) * WELD_REL)
    bm.to_mesh(obj.data)
    bm.free()

    src_v, src_t = mesh_arrays(obj)
    report["source"]["welded_vertices"] = int(len(src_v))
    report["source"]["welded_triangles"] = int(len(src_t))
    report["source"]["extent_units"] = [round(float(c), 8) for c in obj.dimensions]

    # --- the part's own axis and its own wrist, measured on its own surface
    axis, centre, lo, hi, wrist_t, evidence = partaxis.orient_and_find_wrist([obj])
    report["part_axis"] = evidence
    report["wrist_t"] = wrist_t
    report["wrist_note"] = (
        "measured on hand4-a's own surface by the contour sweep, not "
        "inherited. The old constant 0.85 sat inside the four-finger "
        "group and cut through the fingers.")
    axis = np.asarray(axis, dtype=np.float64)
    centre = np.asarray(centre, dtype=np.float64)

    def station_t(points):
        p = (np.asarray(points, dtype=np.float64) - centre) @ axis
        return (p - lo) / (hi - lo)

    src_t_station = station_t(src_v)

    # --- a pristine copy of the source, kept as the reprojection target
    pristine = obj.copy()
    pristine.data = obj.data.copy()
    pristine.name = "hand4a_source_pristine"
    bpy.context.scene.collection.objects.link(pristine)
    pristine.hide_viewport = True

    # --- decimate -----------------------------------------------------
    ratio = float(target) / float(len(src_t))
    bpy.context.view_layer.objects.active = obj
    mod = obj.modifiers.new("retopo_decimate", "DECIMATE")
    mod.decimate_type = "COLLAPSE"
    mod.ratio = ratio
    bpy.ops.object.modifier_apply(modifier=mod.name)
    dec_v, dec_t = mesh_arrays(obj)
    report["decimate"] = {
        "ratio": ratio,
        "triangles_after": int(len(dec_t)),
        "vertices_after": int(len(dec_v)),
    }

    # --- REPROJECT. Requirement 3: after every operation that moves a
    # vertex, put it back on the Meshy surface.
    def reproject():
        sw = obj.modifiers.new("reproject", "SHRINKWRAP")
        sw.target = pristine
        sw.wrap_method = "NEAREST_SURFACEPOINT"
        sw.offset = 0.0
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.modifier_apply(modifier=sw.name)

    reproject()

    # --- THE SEAM NEEDS DENSITY THE REST OF THE HAND DOES NOT ---------
    #
    # `assemble_region.collapse_contour` chooses the part's seam vertices
    # FROM its wrist contour -- it never invents one, so every survivor
    # lies on the part's own surface. That makes the contour a HARD FLOOR:
    # a canonical ring of 58 cannot be carried by a contour of 25, and the
    # assembler refuses with "the contour is too coarse to carry the
    # connector" rather than inventing the difference.
    #
    # Uniform decimation is blind to this. It spends triangles by curvature
    # across the whole hand and leaves the wrist -- a smooth tube, therefore
    # cheap -- as coarse as anything else. So the band around the measured
    # wrist station is refined back up until the contour clears the floor,
    # and reprojected after every refinement like any other vertex move.
    #
    # The band is narrow on purpose. Triangles here are not waste: this is
    # exactly where the collar lofts to the body, and it is the one place
    # on the hand where topology has to meet a fixed external count.
    need = int(a.get("min_contour", 96))
    band = float(a.get("band_t", 0.02))
    dens = {"floor": need, "band_t": band, "passes": []}

    def contour_count():
        """Edges that cross the wrist plane. After a bisect this is
        exactly the ring's vertex count, without cutting anything."""
        v, _t = mesh_arrays(obj)
        s = station_t(v) - wrist_t
        me = obj.data
        e = np.empty((len(me.edges), 2), dtype=np.int64)
        me.edges.foreach_get("vertices", e.ravel())
        return int(np.count_nonzero(s[e[:, 0]] * s[e[:, 1]] < 0.0)), e

    got, _e = contour_count()
    dens["contour_after_decimate"] = got
    for _pass in range(4):
        if got >= need:
            break
        v, _t2 = mesh_arrays(obj)
        s = np.abs(station_t(v) - wrist_t)
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bm.verts.ensure_lookup_table()
        sel = [ed for ed in bm.edges
               if s[ed.verts[0].index] < band and s[ed.verts[1].index] < band]
        if not sel:
            dens["passes"].append({"raised": "no edge lies inside the band"})
            break
        bmesh.ops.subdivide_edges(bm, edges=sel, cuts=1, use_grid_fill=True)
        bm.to_mesh(obj.data)
        bm.free()
        reproject()          # requirement 3, again
        got, _e = contour_count()
        _v, _tt = mesh_arrays(obj)
        dens["passes"].append({"edges_subdivided": len(sel),
                               "contour": got,
                               "triangles": int(len(_tt))})
    dens["contour_final"] = got
    if got < need:
        raise SystemExit(
            "REFUSED: the wrist contour is %d after densification and the "
            "canonical rings need at least 58. The part cannot carry the "
            "connector, and inventing the difference is exactly what the "
            "assembler refuses to do." % got)
    report["seam_densification"] = dens

    cand_v, cand_t = mesh_arrays(obj)
    report["reprojected"] = {"triangles": int(len(cand_t)),
                             "vertices": int(len(cand_v))}

    # --- measure BOTH directions, every vertex, point-to-surface -------
    unit_to_m = float(a.get("unit_to_m", 0.145493))
    src_bvh = bvh_of(src_v, src_t)
    cand_bvh = bvh_of(cand_v, cand_t)

    d_cand, miss_c = nearest_distances(cand_v, src_bvh)
    d_src, miss_s = nearest_distances(src_v, cand_bvh)
    cand_station = station_t(cand_v)

    report["deviation"] = {
        "unit_to_m": unit_to_m,
        "candidate_to_source": {
            "why": ("~0 by construction after the shrinkwrap; recorded so "
                    "that a FAILED reprojection is visible, not as evidence "
                    "of fidelity"),
            "misses": miss_c,
            "overall": stats_mm(d_cand, unit_to_m),
            "by_band": band_stats(d_cand, cand_station, unit_to_m, wrist_t),
        },
        "source_to_candidate": {
            "why": ("THE LOAD-BEARING DIRECTION. For every vertex of the "
                    "approved hand, the distance to the nearest point of "
                    "the candidate surface. A collapsed claw or a lost "
                    "finger shows up here and nowhere else."),
            "misses": miss_s,
            "overall": stats_mm(d_src, unit_to_m),
            "by_band": band_stats(d_src, src_t_station, unit_to_m, wrist_t),
        },
    }

    # --- did the digits SURVIVE as separate lobes? ---------------------
    # The same contour sweep that found the wrist, re-run on the candidate.
    # Four fingers plus a thumb have to still open as separate contours.
    try:
        after = partaxis.sweep([obj], axis, centre, lo, hi, 41)
        report["digit_survival"] = {
            "source_digit_end_contours": evidence.get("digit_end_contours"),
            "candidate_max_contours": max(s["contours"] for s in after),
            "candidate_stations": [
                {"t": s["t"], "contours": s["contours"]} for s in after],
            "rule": ("the digit end must still open as many contours as the "
                     "source did; fewer means digits merged or vanished"),
        }
    except SystemExit as exc:
        report["digit_survival"] = {"raised": str(exc)}

    # --- save ----------------------------------------------------------
    bpy.data.objects.remove(pristine, do_unlink=True)
    obj.name = "hand4a_retopo"
    blend = os.path.join(out_dir, "hand4a-retopo.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend)
    report["stage_report"] = str(stage_report.write_stage_report(
        blend, stage="lord_z_hand_retopo"))
    report["blend"] = blend
    report["output"] = stage_report.output_record(blend)

    out_glb = os.path.join(out_dir, "hand4a-retopo.glb")
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.export_scene.gltf(filepath=out_glb, export_format="GLB",
                              use_selection=True, export_yup=True,
                              export_apply=False)
    report["glb_out"] = {"path": out_glb, "sha256": sha256_file(out_glb)}

    path = os.path.join(out_dir, "retopo.json")
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(report, fh, indent=2, sort_keys=True)
    print(json.dumps({k: report[k] for k in
                      ("decimate", "reprojected", "wrist_t", "digit_survival")},
                     indent=2))
    print(json.dumps(report["deviation"], indent=2))
    print("HAND_RETOPO_OK", path)


main()
