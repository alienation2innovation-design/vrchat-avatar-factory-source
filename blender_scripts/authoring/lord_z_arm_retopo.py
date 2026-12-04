"""RETOPOLOGISE ONE ARM FROM ITS OWN MESHY SURFACE, and prove what survived.

The hand's method (`lord_z_hand_retopo.py`), applied to each arm
independently: the exact Meshy arm patch (`MeshyArm_<side>` from
`lord_z_arm_extract`) is the sculpt authority; the candidate is cut
down to a declared triangle budget and then put BACK ON that surface
after every operation that moves a vertex, so no vertex of the result
is anywhere the master is not.

    MeshyArm_<side> (123k tris, two boundary loops)
      -> decimate (collapse) to --target-triangles     [or QuadriFlow, --method]
      -> shrinkwrap onto a pristine copy of the source
      -> refine the two seam bands until each boundary loop can carry
         its canonical ring (--min-contour), reprojecting each time
      -> measure BOTH directions, unsubsampled, and per feature

WHAT "SURVIVED" MEANS HERE, so the budget is chosen by evidence and
not by dividing what is left: the master's own relief is located as
its top-decile vertices by local normal variation (the muscle edges,
the elbow crease, the tendon lines), and the source->candidate
distance is reported for those separately from the bulk. A budget at
which the bulk reads 0.3 mm while the relief reads 3 mm has kept the
tube and lost the arm. The reconstructed skin under the garments is
excluded from every source-side figure: it is not source.

Both seams are kept dense enough to be collapsed onto the socket's
rings later (`lord_z_arm_assemble`): the boundary loop must have at
least --min-contour vertices, and the bands beside the loops are
subdivided and reprojected until it does.

    python -m tools.lb_qa lord_z_arm_retopo -- \
        --source <1.2.2-arm-extract/arm-source.blend> \
        --connectors <1.1.2-arm-region-cut/arm-connectors.json> \
        --target-triangles 4000 --out <dir> \
        [--method decimate|quadriflow] [--min-contour-factor 1.6] [--band-mm 12] \
        [--relief-decile 0.10] [--max-edge-mm 30] [--pre-ratio 1.0] \
        [--garment-triangles 900,900] [--tuck-mm 0.5]

The band and the cuff are reduced the same way, each onto its own
Meshy shell, to --garment-triangles (band,cuff); their rim vertices
are then put onto the skin candidate's surface, --tuck-mm inside it
(`tuck_rim`), so no daylight shows between a rim and the arm.

Every candidate's shading normals are transferred from its source
(`transfer_normals`): the faceting Gary saw was shading, not geometry
-- see the function for the measurement.

THE COLLAPSE LEAVES SLIVERS. Decimation spends triangles by curvature
and runs 70-90 mm edges down the smooth parts of a tube; those are
split (--max-edge-mm) and reprojected; the collapse is aimed at the
target once and the splits are reported on top of it (re-aiming it
lower diverges; see `reduce_onto`). No edge is flipped afterwards:
see `reduce_onto` for the measurement that forbids that too.

QuadriFlow is offered and, on this patch, REFUSED BY BLENDER: its
manifold check rejects any open boundary, and an arm cut at two seams
has two. The refusal is recorded, not worked around, because closing
the seams and re-cutting them would put the seam where the remesh
happened to land rather than where the socket has it.

Prints ARM_RETOPO_OK. It approves nothing.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import bmesh                                             # noqa: E402
import bpy                                               # noqa: E402
import numpy as np                                       # noqa: E402
from mathutils import Vector                             # noqa: E402
from mathutils.bvhtree import BVHTree                    # noqa: E402

import math                                              # noqa: E402

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from blender_scripts.authoring import stage_report       # noqa: E402
from factory.supervisor.lease import assert_inherited_transaction  # noqa: E402

assert_inherited_transaction("lord_z_arm_retopo")

SCHEMA = "af-arm-retopo/1"
RIM_TOL = [0.001]         # metres, set from --rim-mm in main; read by reduce_onto
RIM_KEEP = [120]          # per boundary loop, set in main from the seam floors
STAGE = "lord_z_arm_retopo"
NEWLINE = chr(10)
SIDES = ("Left", "Right")


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = {}
    for i in range(0, len(argv) - 1, 2):
        out[argv[i].lstrip("-").replace("-", "_")] = argv[i + 1]
    return out


def _refuse(message):
    raise SystemExit("REFUSED: %s" % message)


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
                                [tuple(int(i) for i in f) for f in tris], all_triangles=True)


def nearest_distances(points, bvh):
    out = np.empty(len(points), dtype=np.float64)
    for i, p in enumerate(points):
        loc, _n, _idx, dist = bvh.find_nearest(Vector(p))
        out[i] = np.nan if loc is None else dist
    return out


def stats_mm(d):
    d = d[~np.isnan(d)] * 1000.0
    if not len(d):
        return None
    return {"count": int(len(d)), "mean_mm": round(float(d.mean()), 4),
            "p50_mm": round(float(np.percentile(d, 50)), 4), "p95_mm": round(float(np.percentile(d, 95)), 4),
            "p99_mm": round(float(np.percentile(d, 99)), 4), "max_mm": round(float(d.max()), 4)}


def boundary_loops(obj):
    """Boundary loops of a mesh as lists of vertex indices (unordered)."""
    me = obj.data
    count = {}
    for p in me.polygons:
        for e in p.edge_keys:
            count[e] = count.get(e, 0) + 1
    nbr = {}
    for (a, b), c in count.items():
        if c == 1:
            nbr.setdefault(a, []).append(b)
            nbr.setdefault(b, []).append(a)
    loops, seen = [], set()
    for start in nbr:
        if start in seen:
            continue
        comp, stack = [], [start]
        seen.add(start)
        while stack:
            x = stack.pop()
            comp.append(x)
            for y in nbr[x]:
                if y not in seen:
                    seen.add(y)
                    stack.append(y)
        loops.append(comp)
    loops.sort(key=len, reverse=True)
    return loops


def relief_mask(me, decile):
    """Top-`decile` vertices by local normal variation: where the relief is."""
    n = len(me.vertices)
    normals = np.empty((n, 3), dtype=np.float64)
    me.vertices.foreach_get("normal", normals.ravel())
    edges = np.empty((len(me.edges), 2), dtype=np.int64)
    me.edges.foreach_get("vertices", edges.ravel())
    dots = np.einsum("ij,ij->i", normals[edges[:, 0]], normals[edges[:, 1]])
    dev = 1.0 - np.clip(dots, -1.0, 1.0)
    acc = np.zeros(n)
    cnt = np.zeros(n)
    np.add.at(acc, edges[:, 0], dev)
    np.add.at(acc, edges[:, 1], dev)
    np.add.at(cnt, edges[:, 0], 1)
    np.add.at(cnt, edges[:, 1], 1)
    score = acc / np.maximum(cnt, 1)
    threshold = np.quantile(score, 1.0 - decile)
    return score >= threshold, score


def repair_boundary(me):
    """A collapse can leave two faces on the same corners (an edge with
    three faces) and a boundary vertex where the contour pinches through
    itself (four boundary edges at one vertex). Neither is degenerate,
    so nothing else removes them, and both break the seam walk later.
    Duplicates are deleted; at a pinch the boundary faces meeting there
    are deleted and the boundary re-measured, bounded and reported."""
    out = {"duplicate_faces_removed": 0, "pinch_faces_removed": 0, "passes": []}
    for _pass in range(4):
        bm = bmesh.new()
        bm.from_mesh(me)
        seen, dup = {}, []
        for f in bm.faces:
            key = tuple(sorted(v.index for v in f.verts))
            if key in seen:
                dup.append(f)
            else:
                seen[key] = f
        if dup:
            bmesh.ops.delete(bm, geom=dup, context="FACES")
            out["duplicate_faces_removed"] += len(dup)
        degree = {}
        for e in bm.edges:
            if len(e.link_faces) == 1:
                for v in e.verts:
                    degree[v] = degree.get(v, 0) + 1
        pinch = [v for v, d in degree.items() if d != 2]
        out["passes"].append({"boundary_vertices": len(degree), "off_degree": len(pinch), "duplicates": len(dup)})
        if not pinch and not dup:
            bm.free()
            break
        doomed = set()
        for v in pinch:
            for e in v.link_edges:
                if len(e.link_faces) == 1:
                    doomed.update(e.link_faces)
        if doomed:
            bmesh.ops.delete(bm, geom=list(doomed), context="FACES")
            out["pinch_faces_removed"] += len(doomed)
        loose = [v for v in bm.verts if not v.link_faces]
        if loose:
            bmesh.ops.delete(bm, geom=loose, context="VERTS")
        bm.to_mesh(me)
        bm.free()
    return out


def _rim_loops(bm):
    """Boundary loops of a bmesh as sets of BMVerts (unordered)."""
    nbr = {}
    for e in bm.edges:
        if len(e.link_faces) == 1:
            a, b = e.verts
            nbr.setdefault(a, []).append(b)
            nbr.setdefault(b, []).append(a)
    loops, seen = [], set()
    for v in nbr:
        if v in seen:
            continue
        comp, stack = set(), [v]
        seen.add(v)
        while stack:
            x = stack.pop()
            comp.add(x)
            for y in nbr[x]:
                if y not in seen:
                    seen.add(y)
                    stack.append(y)
        loops.append(comp)
    return loops


def simplify_rims(me, tol_m, min_keep, passes=8):
    """Dissolve boundary vertices that lie within `tol_m` of the chord
    between their two rim neighbours (a Douglas-Peucker pass, repeated;
    never two neighbours in one pass). The Meshy rim zigzags at the
    2 mm scale, so an angle test keeps almost all of it; a chord
    distance keeps the rim's shape to the tolerance and nothing else."""
    n_before = None
    total = 0
    for _ in range(passes):
        bm = bmesh.new()
        bm.from_mesh(me)
        bm.verts.ensure_lookup_table()
        loops = _rim_loops(bm)
        rim_verts = {v for lp in loops for v in lp}
        if n_before is None:
            n_before = len(rim_verts)
        uv_lay = bm.loops.layers.uv.active

        def on_uv_seam(v):
            # a vertex whose corners disagree on UV sits on an island
            # border; dissolving it merges faces across two islands and
            # the merged face spans the atlas (measured: one triangle
            # took half the square and the packer scaled everything
            # else into slivers)
            if uv_lay is None:
                return False
            uvs = [tuple(l[uv_lay].uv) for l in v.link_loops]
            return any(abs(u[0] - uvs[0][0]) > 1e-5 or abs(u[1] - uvs[0][1]) > 1e-5 for u in uvs)

        chosen, taken = [], set()
        for lp in loops:
            room = len(lp) - min_keep              # never below the seam's floor
            if room <= 0:
                continue
            scored = []
            for v in lp:
                be = [e for e in v.link_edges if len(e.link_faces) == 1]
                if len(be) != 2 or on_uv_seam(v):
                    continue
                a, b = be[0].other_vert(v), be[1].other_vert(v)
                ab = b.co - a.co
                if ab.length < 1e-9:
                    continue
                d = (v.co - a.co).cross(ab).length / ab.length
                if d <= tol_m:
                    scored.append((d, v))
            scored.sort(key=lambda t: t[0])
            for _d, v in scored:
                if room <= 0:
                    break
                be = [e for e in v.link_edges if len(e.link_faces) == 1]
                a, b = be[0].other_vert(v), be[1].other_vert(v)
                if a in taken or b in taken or v in taken:
                    continue
                chosen.append(v)
                taken.add(v)
                room -= 1
        if not chosen:
            bm.free()
            break
        bmesh.ops.dissolve_verts(bm, verts=chosen)
        fat = [f for f in bm.faces if len(f.verts) > 3]
        if fat:
            bmesh.ops.triangulate(bm, faces=fat)
        bm.to_mesh(me)
        bm.free()
        total += len(chosen)
    bm = bmesh.new()
    bm.from_mesh(me)
    n_after = len({v for e in bm.edges if len(e.link_faces) == 1 for v in e.verts})
    bm.free()
    return {"rim_vertices_before": n_before, "rim_vertices_after": int(n_after), "dissolved": total,
            "chord_tolerance_mm": tol_m * 1000.0, "min_keep_per_loop": min_keep}


def smoothed_copy(src, name, iterations, factor=0.5):
    """A copy of `src` run through Blender's Smooth modifier: the
    decimation target for a garment whose relief is a 2 mm ridge. A
    collapse to a thousand triangles turns such a ridge into a
    saw-tooth (2.5.1-2.5.3, band close-ups); decimated from and
    reprojected onto the smoothed surface, the shell carries the strap's
    form and the ridge comes back from the normal map, which is baked
    from the sharp master. The copy is deleted after use; fidelity is
    still measured against the sharp source."""
    cand = src.copy()
    cand.data = src.data.copy()
    cand.name = name
    bpy.context.scene.collection.objects.link(cand)
    bpy.context.view_layer.objects.active = cand
    for ob in bpy.data.objects:
        ob.select_set(ob is cand)
    mod = cand.modifiers.new("smooth", "SMOOTH")
    mod.factor = factor
    mod.iterations = iterations
    bpy.ops.object.modifier_apply(modifier=mod.name)
    return cand


def reduce_onto(src, name, target, method, max_edge_m, pre_ratio):
    """Cut `src` down to about `target` triangles as a new object `name`,
    every vertex reprojected onto `src`.

    Long edges the collapse leaves (it spends triangles by curvature and
    runs slivers down a smooth tube) are split and reprojected; the
    split points land on the source like every other vertex. The
    triangulation is NOT beautified: a flip moves no vertex but it does
    move the surface between vertices, and on this arm angle-optimal
    flips cut through the ridges the collapse had aligned its edges
    with (relief p95 0.89 -> 2.07 mm, measured). The collapse ratio is
    re-aimed so the count AFTER the splits lands on the target.
    """
    _v, src_t = mesh_arrays(src)
    facts = {"target": target, "method": method, "attempts": []}
    ratio_scale = pre_ratio
    cand = None
    for attempt in range(1):
        if cand is not None:
            bpy.data.objects.remove(cand, do_unlink=True)
        cand = src.copy()
        cand.data = src.data.copy()
        cand.name = name
        cand.data.name = name
        bpy.context.scene.collection.objects.link(cand)
        for attr_name in ("af_master_face", "af_class", "af_reconstructed"):
            attr = cand.data.attributes.get(attr_name)
            if attr is not None:
                cand.data.attributes.remove(attr)
        bpy.context.view_layer.objects.active = cand
        for ob in bpy.data.objects:
            ob.select_set(ob is cand)
        if method == "decimate":
            mod = cand.modifiers.new("retopo_decimate", "DECIMATE")
            mod.decimate_type = "COLLAPSE"
            mod.ratio = float(target) * ratio_scale / float(len(src_t))
            mod.use_collapse_triangulate = True
            bpy.ops.object.modifier_apply(modifier=mod.name)
        else:
            result = bpy.ops.object.quadriflow_remesh(mode="FACES", target_faces=max(1, target // 2),
                                                      use_preserve_boundary=True, use_preserve_sharp=False,
                                                      smooth_normals=False, seed=0)
            if "FINISHED" not in result:
                raise SystemExit("REFUSED: QuadriFlow refused %s (%s)" % (src.name, result))
            bm = bmesh.new()
            bm.from_mesh(cand.data)
            bmesh.ops.triangulate(bm, faces=bm.faces[:])
            bm.to_mesh(cand.data)
            bm.free()

        def reproject(cand=cand):
            sw = cand.modifiers.new("reproject", "SHRINKWRAP")
            sw.target = src
            sw.wrap_method = "NEAREST_SURFACEPOINT"
            sw.offset = 0.0
            bpy.context.view_layer.objects.active = cand
            bpy.ops.object.modifier_apply(modifier=sw.name)

        reproject()
        after_reduction = int(len(mesh_arrays(cand)[1]))
        splits = []
        for _pass in range(3):
            bm = bmesh.new()
            bm.from_mesh(cand.data)
            bm.verts.ensure_lookup_table()
            long_edges = [e for e in bm.edges if (e.verts[0].co - e.verts[1].co).length > max_edge_m]
            if not long_edges:
                bm.free()
                break
            bmesh.ops.subdivide_edges(bm, edges=long_edges, cuts=1, use_grid_fill=True)
            bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3])
            bm.to_mesh(cand.data)
            bm.free()
            reproject()
            splits.append({"edges_split": len(long_edges), "triangles": int(len(mesh_arrays(cand)[1]))})
        repair = repair_boundary(cand.data)
        if repair["pinch_faces_removed"] or repair["duplicate_faces_removed"]:
            reproject()
        # THE RIMS ARE WHERE THE COLLAPSE HOARDS TRIANGLES. Decimate keeps
        # boundary vertices almost untouched, so a 920-triangle band had
        # 438 of its vertices on its two rims and a 3,500-triangle arm
        # kept a 390-vertex shoulder contour it needs 103 of. Boundary
        # vertices within --rim-mm of the chord between their rim
        # neighbours are dissolved (boundary only, nothing interior), the
        # faces re-triangulated, everything reprojected.
        rim = simplify_rims(cand.data, RIM_TOL[0], RIM_KEEP[0])
        if rim["dissolved"]:
            reproject()
        repair2 = repair_boundary(cand.data)
        if repair2["pinch_faces_removed"] or repair2["duplicate_faces_removed"]:
            reproject()
        rim["repair_after"] = repair2
        final = int(len(mesh_arrays(cand)[1]))
        facts["attempts"].append({"ratio_scale": round(ratio_scale, 4), "after_reduction": after_reduction,
                                  "long_edge_splits": splits, "repair": repair, "rims": rim, "final": final})
        # NO RE-AIM DOWNWARD. Aiming the collapse lower so the splits land
        # on the target diverges: a harder collapse leaves longer edges,
        # which split into more triangles, and the relief the collapse
        # threw away to get there does not come back (target 1900 ->
        # 4908 after four attempts, relief p95 0.89 -> 3.02 mm). The
        # collapse is aimed at the target once; the splits are the price
        # of not shipping 70 mm slivers, and they are reported.
        break
    facts["after_reduction"] = {"triangles": facts["attempts"][-1]["after_reduction"]}
    facts["long_edge_splits"] = facts["attempts"][-1]["long_edge_splits"]
    facts["repair"] = facts["attempts"][-1]["repair"]
    facts["custom_normals"] = transfer_normals(cand, src)
    return cand, facts, reproject


def transfer_normals(cand, src):
    """The candidate's shading normals come from the source surface.

    Gary asked whether the faceting is geometry, normals or the
    renderer. Measured on 1.4.2: every candidate vertex lies ON the
    source (candidate->source 0.0001 mm), so the geometry between
    vertices is a chord at most 1.4 mm inside the master; what the eye
    sees as facets is the SHADING -- vertex normals averaged from
    irregular fans of 10-30 mm triangles, interpolated across slivers.
    A Data Transfer of custom split normals from the source (nearest
    face, interpolated) gives every corner the master's own normal, so
    the surface shades like the master between the vertices it shares
    with it; the normal-map bake then carries the relief inside each
    triangle. Nothing moves.
    """
    bpy.context.view_layer.objects.active = cand
    for ob in bpy.data.objects:
        ob.select_set(ob is cand)
    mod = cand.modifiers.new("source_normals", "DATA_TRANSFER")
    mod.object = src
    mod.use_loop_data = True
    mod.data_types_loops = {"CUSTOM_NORMAL"}
    mod.loop_mapping = "POLYINTERP_NEAREST"
    bpy.ops.object.modifier_apply(modifier=mod.name)
    n = len(cand.data.loops)
    return {"loops": n, "mapping": "POLYINTERP_NEAREST from the Meshy patch",
            "custom_normal_attribute": bool(cand.data.attributes.get("custom_normal") is not None)}


def tuck_rim(garment, skin, tuck_m):
    """Every boundary vertex of the garment shell is SUNK `tuck_m` along
    its own vertex normal, into the arm. The garment and the skin were
    decimated separately, so their rims were two polylines with daylight
    between them from above (1.4.2, the cuff). The first fix put the rim
    vertices onto the skin candidate's surface by nearest point; that
    moved them up to 4.7 mm sideways and folded the lip into spikes
    (2.5.0, measured in the close-ups). A move along the normal moves
    nothing sideways: the lip keeps its shape and its edge ends inside
    the arm, where nothing can see under it. `skin` is kept for the
    record of how far the sunk rim sits from the skin surface."""
    me = garment.data
    count = {}
    for poly in me.polygons:
        for e in poly.edge_keys:
            count[e] = count.get(e, 0) + 1
    rim = sorted({v for e, c in count.items() if c == 1 for v in e})
    before = np.array([tuple(me.vertices[i].co) for i in rim])
    for i in rim:
        v = me.vertices[i]
        v.co = v.co - v.normal * abs(tuck_m)
    me.update()
    after = np.array([tuple(me.vertices[i].co) for i in rim])
    sv, st = mesh_arrays(skin)
    tree = bvh_of(sv, st)
    d_after = nearest_distances(after, tree) * 1000.0 if len(rim) else np.zeros(1)
    d_before = nearest_distances(before, tree) * 1000.0 if len(rim) else np.zeros(1)
    return {"rim_vertices": len(rim), "sunk_mm": abs(tuck_m) * 1000.0,
            "rim_to_skin_mm_before_p50_p95_max": [round(float(x), 3) for x in np.percentile(d_before, [50, 95, 100])],
            "rim_to_skin_mm_after_p50_p95_max": [round(float(x), 3) for x in np.percentile(d_after, [50, 95, 100])]}


def main():
    t0 = time.time()
    a = _args()
    for k in ("source", "connectors", "target_triangles", "out"):
        if not a.get(k):
            _refuse("--%s is required" % k)
    source = Path(a["source"]).resolve()
    out_dir = Path(a["out"]).resolve()
    out_blend = out_dir / "arm-retopo.blend"
    if out_blend.exists():
        _refuse("%s already exists; a stage directory is written once" % out_blend)
    target = int(a["target_triangles"])
    method = a.get("method", "decimate")
    if method not in ("decimate", "quadriflow"):
        _refuse("--method must be decimate or quadriflow")
    contour_factor = float(a.get("min_contour_factor", 1.6))
    band_m = float(a.get("band_mm", 12.0)) / 1000.0
    relief_decile = float(a.get("relief_decile", 0.10))
    max_edge_m = float(a.get("max_edge_mm", 30.0)) / 1000.0
    tuck_m = float(a.get("tuck_mm", 0.0)) / 1000.0
    rim_mm = float(a.get("rim_mm", 1.0))
    garment_rim_keep = int(a.get("garment_rim_keep", 48))
    garment_rim_mm = float(a.get("garment_rim_mm", 1.5))
    garment_smooth = int(a.get("garment_smooth", 10))
    RIM_TOL[0] = rim_mm / 1000.0
    pre_ratio = float(a.get("pre_ratio", 1.0))
    garment_targets = [int(x) for x in str(a.get("garment_triangles", "900,900")).split(",")]
    if len(garment_targets) != 2:
        _refuse("--garment-triangles takes two counts: band,cuff")
    connectors = json.loads(Path(a["connectors"]).read_text(encoding="utf-8"))
    elbow_band_m = float(a.get("elbow_band_mm", 0.0)) / 1000.0
    elbow_edge_m = float(a.get("elbow_edge_mm", 12.0)) / 1000.0
    elbow_centres = {}
    if a.get("landmarks") and a.get("centreline"):
        landmarks = json.loads(Path(a["landmarks"]).read_text(encoding="utf-8"))
        centreline = json.loads(Path(a["centreline"]).read_text(encoding="utf-8"))
        offset_mm = np.array(centreline["registration"]["offset_mm"], dtype=np.float64)
        for side in SIDES:
            row = landmarks[side]["elbow_waist"]
            station = next((st for st in centreline["sides"][side]["stations"]
                            if tuple(st["centre_mm"]) == tuple(row["centre_mm"])), None)
            tangent = np.array(station["tangent"], dtype=np.float64) if station else None
            elbow_centres[side] = {"centre": (np.array(row["centre_mm"]) - offset_mm) / 1000.0,
                                   "tangent": tangent / np.linalg.norm(tangent) if tangent is not None else None,
                                   "radius": float(row["eq_radius_mm"]) / 1000.0}
    source_sha = sha256_of(source)
    report = {"schema": SCHEMA, "stage": STAGE,
              "source": {"path": str(source), "sha256": source_sha},
              "connectors": {"path": str(Path(a["connectors"])), "sha256": sha256_of(a["connectors"])},
              "parameters": {"target_triangles_per_arm": target, "method": method,
                             "elbow_band_mm": elbow_band_m * 1000.0, "elbow_edge_mm": elbow_edge_m * 1000.0,
                             "min_contour_factor": contour_factor, "band_mm": band_m * 1000.0,
                             "relief_decile": relief_decile, "max_edge_mm": max_edge_m * 1000.0,
                             "tuck_mm": tuck_m * 1000.0, "rim_mm": rim_mm, "garment_rim_keep": garment_rim_keep, "garment_rim_mm": garment_rim_mm, "garment_smooth": garment_smooth,
                             "pre_ratio": pre_ratio,
                             "garment_triangles": {"band": garment_targets[0], "cuff": garment_targets[1]}},
              "sides": {}, "refusals": []}

    bpy.ops.wm.open_mainfile(filepath=str(source), load_ui=False)
    keep = []
    for side in SIDES:
        src = bpy.data.objects.get("MeshyArm_%s" % side)
        if src is None:
            _refuse("the source lacks MeshyArm_%s" % side)
        rec = {}
        src_v, src_t = mesh_arrays(src)
        recon_attr = src.data.attributes.get("af_reconstructed")
        recon_face = np.zeros(len(src.data.polygons), dtype=np.int32)
        if recon_attr is not None:
            recon_attr.data.foreach_get("value", recon_face)
        # a source vertex is "source" if it touches no reconstructed face
        recon_vert = np.zeros(len(src_v), dtype=bool)
        for p in src.data.polygons:
            if recon_face[p.index]:
                for i in p.vertices:
                    recon_vert[i] = True
        rings = {"shoulder": connectors["sides"][side]["shoulder"]["vertex_count"],
                 "wrist": connectors["sides"][side]["wrist"]["vertex_count"]}
        need = {k: int(np.ceil(v * contour_factor)) for k, v in rings.items()}
        rec["source"] = {"triangles": int(len(src_t)), "vertices": int(len(src_v)),
                         "reconstructed_vertices_excluded": int(recon_vert.sum())}
        rec["canonical_rings"] = rings
        rec["contour_floor"] = need

        RIM_KEEP[0] = int(max(need.values()))
        RIM_TOL[0] = rim_mm / 1000.0
        cand, facts, reproject = reduce_onto(src, "ArmRetopo_%s" % side, target, method, max_edge_m, pre_ratio)
        rec["reduction"] = facts

        # ---- the elbow band: the crease needs edges the collapse did not leave ----
        # At rest the inner elbow is smooth, so the collapse spends
        # nothing there and leaves 30-40 mm slivers spanning what
        # becomes the crease; bent to 90-120 degrees those slivers
        # tear (3-4 x rest length) and fold into flaps (2.6.x, measured).
        # Edges within --elbow-band-mm of the source elbow landmark and
        # longer than --elbow-edge-mm are split and reprojected.
        rec["elbow_refinement"] = None
        if elbow_centres.get(side) is not None and elbow_band_m > 0 and elbow_centres[side]["tangent"] is not None:
            centre = elbow_centres[side]["centre"]
            tangent = elbow_centres[side]["tangent"]
            r_el = elbow_centres[side]["radius"]
            passes = []
            for _pass in range(4):
                v_now, _t = mesh_arrays(cand)
                rel = v_now - centre
                along = rel @ tangent
                perp = np.linalg.norm(rel - along[:, None] * tangent, axis=1)
                near_v = (np.abs(along) < elbow_band_m) & (perp < 2.5 * r_el)
                bm = bmesh.new()
                bm.from_mesh(cand.data)
                bm.verts.ensure_lookup_table()
                sel = [ed for ed in bm.edges
                       if near_v[ed.verts[0].index] and near_v[ed.verts[1].index]
                       and (ed.verts[0].co - ed.verts[1].co).length > elbow_edge_m]
                if not sel:
                    bm.free()
                    break
                bmesh.ops.subdivide_edges(bm, edges=sel, cuts=1, use_grid_fill=True)
                bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3])
                bm.to_mesh(cand.data)
                bm.free()
                reproject()
                passes.append({"edges_split": len(sel), "triangles": int(len(mesh_arrays(cand)[1]))})
            transfer_normals(cand, src)
            rec["elbow_refinement"] = {"centre_mm": [round(float(x) * 1000, 2) for x in centre],
                                       "band_mm": elbow_band_m * 1000.0, "edge_mm": elbow_edge_m * 1000.0,
                                       "passes": passes}

        # ---- the seams: refine until each loop can carry its ring ----------
        src_loops = boundary_loops(src)
        src_loop_pts = [src_v[np.array(lp)] for lp in src_loops[:2]]
        # which source loop is the wrist: the one nearer the wrist connector's origin
        w_origin = np.array(connectors["sides"][side]["wrist"]["frame"]["origin_m"], dtype=np.float64)
        wrist_first = (np.linalg.norm(src_loop_pts[0].mean(axis=0) - w_origin)
                       < np.linalg.norm(src_loop_pts[1].mean(axis=0) - w_origin))
        names = ["wrist", "shoulder"] if wrist_first else ["shoulder", "wrist"]
        loop_bvh = {}
        for name, pts in zip(names, src_loop_pts):
            # a "surface" of degenerate triangles along the loop is a fine distance field for a band test
            order = np.arange(len(pts))
            tris = [(int(i), int((i + 1) % len(pts)), int(i)) for i in order]
            loop_bvh[name] = (pts, tris)

        def loop_counts():
            loops = boundary_loops(cand)
            if len(loops) != 2:
                return None, loops
            pts = [np.array([tuple(cand.data.vertices[i].co) for i in lp]) for lp in loops]
            wf = (np.linalg.norm(pts[0].mean(axis=0) - w_origin) < np.linalg.norm(pts[1].mean(axis=0) - w_origin))
            got = {"wrist": len(loops[0]) if wf else len(loops[1]),
                   "shoulder": len(loops[1]) if wf else len(loops[0])}
            return got, loops

        got, loops = loop_counts()
        if got is None:
            report["refusals"].append("%s: the reduced arm has %d boundary loops, not 2" % (side, len(loops)))
            report["sides"][side] = rec
            continue
        passes = [{"contour": dict(got)}]
        for _pass in range(6):
            if all(got[k] >= need[k] for k in need):
                break
            v_now, _ = mesh_arrays(cand)
            near = np.zeros(len(v_now), dtype=bool)
            for name in need:
                if got[name] >= need[name]:
                    continue
                pts, _tris = loop_bvh[name]
                # distance to the loop polyline, vertex-to-vertex is enough at Meshy density
                d = np.min(np.linalg.norm(v_now[:, None, :] - pts[None, ::4, :], axis=2), axis=1)
                near |= d < band_m
            bm = bmesh.new()
            bm.from_mesh(cand.data)
            bm.verts.ensure_lookup_table()
            sel = [ed for ed in bm.edges if near[ed.verts[0].index] and near[ed.verts[1].index]]
            if not sel:
                passes.append({"raised": "no edge lies inside the band"})
                bm.free()
                break
            bmesh.ops.subdivide_edges(bm, edges=sel, cuts=1, use_grid_fill=True)
            bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3])
            bm.to_mesh(cand.data)
            bm.free()
            reproject()
            got, loops = loop_counts()
            if got is None:
                report["refusals"].append("%s: seam refinement broke the boundary into %d loops"
                                          % (side, len(loops)))
                break
            passes.append({"edges_subdivided": len(sel), "contour": dict(got),
                           "triangles": int(len(mesh_arrays(cand)[1]))})
        rec["seam_refinement"] = {"passes": passes, "final_contour": got,
                                  "floor_met": bool(got and all(got[k] >= need[k] for k in need))}
        if got and not all(got[k] >= need[k] for k in need):
            report["refusals"].append("%s: a seam loop cannot carry its ring after refinement (%s < %s)"
                                      % (side, got, need))

        # ---- fidelity, both directions, unsubsampled -------------------------
        cand_v, cand_t = mesh_arrays(cand)
        bvh_src = bvh_of(src_v, src_t)
        bvh_cand = bvh_of(cand_v, cand_t)
        c2s = nearest_distances(cand_v, bvh_src)
        s2c = nearest_distances(src_v, bvh_cand)
        relief, score = relief_mask(src.data, relief_decile)
        is_src = ~recon_vert
        rec["fidelity"] = {
            "candidate_to_source": stats_mm(c2s),
            "source_to_candidate": stats_mm(s2c[is_src]),
            "source_to_candidate_relief_top_decile": stats_mm(s2c[is_src & relief]),
            "source_to_candidate_bulk": stats_mm(s2c[is_src & ~relief]),
            "source_to_candidate_reconstructed_skin_diagnostic": stats_mm(s2c[recon_vert]),
            "relief_score_threshold": round(float(np.quantile(score, 1.0 - relief_decile)), 6),
        }
        edges = np.empty((len(cand.data.edges), 2), dtype=np.int64)
        cand.data.edges.foreach_get("vertices", edges.ravel())
        elen = np.linalg.norm(cand_v[edges[:, 0]] - cand_v[edges[:, 1]], axis=1) * 1000.0
        rec["candidate"] = {"triangles": int(len(cand_t)), "vertices": int(len(cand_v)),
                            "edge_mm_p50_p95_max": [round(float(x), 3) for x in np.percentile(elen, [50, 95, 100])]}
        keep.append(cand)

        # ---- the garments, each onto its own Meshy shell ---------------------
        rec["garments"] = {}
        for which, g_target in (("Band", garment_targets[0]), ("Cuff", garment_targets[1])):
            g_src = bpy.data.objects.get("Meshy%s_%s" % (which, side))
            if g_src is None:
                report["refusals"].append("%s: the source lacks Meshy%s_%s" % (side, which, side))
                continue
            RIM_KEEP[0] = garment_rim_keep
            RIM_TOL[0] = garment_rim_mm / 1000.0
            g_base = smoothed_copy(g_src, "Smooth%s_%s" % (which, side), garment_smooth) if garment_smooth > 0 else g_src
            g_cand, g_facts, _rp = reduce_onto(g_base, "%sRetopo_%s" % (which, side), g_target, "decimate",
                                               max_edge_m, pre_ratio)
            g_facts["decimated_from"] = ("the source smoothed %d iterations" % garment_smooth
                                         if garment_smooth > 0 else "the source")
            if g_base is not g_src:
                bpy.data.objects.remove(g_base, do_unlink=True)
            g_facts["rim"] = tuck_rim(g_cand, cand, tuck_m) if tuck_m > 0 else {"sunk_mm": 0.0,
                                                                                  "note": "the shell carries a skin apron; nothing to tuck"}
            gs_v, gs_t = mesh_arrays(g_src)
            gc_v, gc_t = mesh_arrays(g_cand)
            g_s2c = nearest_distances(gs_v, bvh_of(gc_v, gc_t))
            g_c2s = nearest_distances(gc_v, bvh_of(gs_v, gs_t))
            g_edges = np.empty((len(g_cand.data.edges), 2), dtype=np.int64)
            g_cand.data.edges.foreach_get("vertices", g_edges.ravel())
            g_elen = np.linalg.norm(gc_v[g_edges[:, 0]] - gc_v[g_edges[:, 1]], axis=1) * 1000.0
            rec["garments"][which.lower()] = {
                "source_triangles": int(len(gs_t)), "reduction": g_facts,
                "candidate": {"triangles": int(len(gc_t)), "vertices": int(len(gc_v)),
                              "edge_mm_p50_p95_max": [round(float(x), 3) for x in np.percentile(g_elen, [50, 95, 100])]},
                "fidelity": {"source_to_candidate": stats_mm(g_s2c), "candidate_to_source": stats_mm(g_c2s)},
            }
            keep.append(g_cand)
        report["sides"][side] = rec
        print("%s done at %.1fs" % (side, time.time() - t0))

    report["triangles_both_arms"] = int(sum(r["candidate"]["triangles"] for r in report["sides"].values()
                                           if "candidate" in r))
    report["triangles_both_arms_with_garments"] = int(report["triangles_both_arms"] + sum(
        g["candidate"]["triangles"] for r in report["sides"].values() for g in r.get("garments", {}).values()))
    report["seconds"] = round(time.time() - t0, 1)
    out_dir.mkdir(parents=True, exist_ok=True)
    if report["refusals"]:
        (out_dir / "arm_retopo.REFUSED.json").write_text(
            json.dumps(report, indent=2, sort_keys=True, default=float) + NEWLINE,
            encoding="utf-8", newline="\n")
        _refuse("; ".join(report["refusals"]))
    # the source objects stay in the file (the fidelity target), hidden
    for ob in bpy.data.objects:
        if ob not in keep and ob.type == "MESH":
            ob.hide_render = True
            ob.hide_viewport = True
    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend))
    report["output"] = stage_report.output_record(out_blend)
    report["stage_report"] = str(stage_report.write_stage_report(
        out_blend, stage=STAGE,
        extra={"schema": SCHEMA, "source": report["source"], "parameters": report["parameters"],
               "sides": report["sides"], "triangles_both_arms": report["triangles_both_arms"]}))
    (out_dir / "arm_retopo.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, default=float) + NEWLINE,
        encoding="utf-8", newline="\n")
    print(json.dumps({"sides": report["sides"], "triangles_both_arms": report["triangles_both_arms"]},
                     indent=1, sort_keys=True, default=float))
    print("<<<ARM_RETOPO_OK>>>")


if __name__ == "__main__":
    main()
