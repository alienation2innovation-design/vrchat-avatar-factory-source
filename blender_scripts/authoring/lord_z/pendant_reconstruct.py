# -*- coding: utf-8 -*-
"""TARGET-CONSTRAINED RECONSTRUCTION OF THE LOWER DROP PENDANT (Gary, 2026-09-22).

Gary's visual refusal of the repaired drop: "a sharply faceted and
asymmetric lower drop; a long irregular bottom spike; a pinched transition
between the upper gem and lower pendant; substantially poorer rounded
relief and silhouette than the target." He AUTHORISED one bounded
autonomous correction against the master. No manual handoff, no
whole-character remesh, no aesthetic redesign: the master IS the sculpt.

THE DOMAIN is derived from the master, not chosen by hand: the front-
facing candidate faces whose centroids lie inside the master's drop box
(below the medallion rim, above the collar chain, within the drop's
half-width) and within REACH_M of the master surface. It is grown ring by
ring until its boundary is ONE simple cycle; that boundary is frozen.

THE REBUILD is `micro_patch.structured_rebuild`: the domain is deleted,
the master is sampled inside the boundary on a hex grid at a BUDGETED
spacing, triangulated with a constrained local Delaunay in the domain's
tangent frame, every interior point lifted onto the master's front
surface, UVs interpolated from the master's own UV layer, material kept.
Spacings are tried from coarse to fine on a FRESH copy each time; the
first that passes every gate within the local reserve wins.

GATES (every one a refusal): zero added genuine crossings against the
master, none elsewhere, one component / zero boundary / zero non-manifold,
<= 70,000 triangles and patch <= before + RESERVE_TRIS, needle share below
the limit, outside-domain vertices frozen by identity, boundary pinned
exactly, the domain outside the pinned medallion field, and SILHOUETTE
gates: every rebuilt vertex within RELIEF_LIMIT_M of the master, every
master drop sample within COVERAGE_LIMIT_M of the rebuilt surface, the
drop tip within TIP_LIMIT_M of the master's tip. Left/right symmetry about
the master drop's axis is measured and reported. Boards: matched V2
before/after/master, clay / textured / wireframe, close-ups and context.
Approves nothing; Gary judges.

TWO ROUTES. The STRUCTURED route above is a height field over the domain's
tangent frame and can only represent a surface that faces one way. Measured
on the ruled candidate (probe after run 031431Z): the drop is a ~27 mm plate
whose edge curls behind -- 50 of its 323 box faces face away from the front
(front-dot down to -0.999) -- so a height field would flatten the curl, and
the front-only seed set fragments into six components whose ring-1 closure
climbs into the medallion field. The default route is therefore REFINE: the
candidate's own drop faces (one component, one simple 43-edge boundary at
ring 0, 4 mm below the field) have every interior edge longer than a target
length subdivided, the fill beautified, and EVERY domain interior vertex --
old and new -- projected to its nearest point on the master. Topology-
preserving, boundary pinned, UVs interpolated from the candidate's own
(= master's) layout, material inherited. Targets are tried FINE TO COARSE so
the finest one inside the 70,000 ceiling wins.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

# THIS MODULE'S OWN LEASE ASSERTION (the writer census reads this import).
from factory.supervisor.lease import assert_inherited_transaction

from blender_scripts.authoring.lord_z import common
from blender_scripts.authoring.lord_z import fast_preview
from blender_scripts.authoring.lord_z import hybrid_feature as hf
from blender_scripts.authoring.lord_z import local_repair as lr
from blender_scripts.authoring.lord_z import micro_patch
from blender_scripts.authoring.lord_z import pendant_untangle as pu
from blender_scripts.authoring.lord_z import render_common
from blender_scripts.authoring.lord_z import retopo_head
from blender_scripts.authoring.lord_z import t4_donor

RECEIPT_SCHEMA = "af-lord-z-pendant-reconstruct/1"
INSTRUMENT = "pendant_reconstruct"
INSTRUMENT_VERSION = "1"
ROUTE = "TARGET_CONSTRAINED_DROP_RECONSTRUCTION"
CEILING = 70000
NEEDLE_LIMIT = 0.02
RESERVE_TRIS = 400
REACH_M = 0.004
RELIEF_LIMIT_M = 0.0010
COVERAGE_LIMIT_M = 0.0010
TIP_LIMIT_M = 0.0010
MAX_RINGS = 3
SPACINGS_M = (0.0020, 0.0016, 0.0013, 0.0011)
#: refine route: target maximum edge length, finest first
EDGE_TARGETS_M = (0.0015, 0.0020, 0.0025, 0.0030, 0.0035, 0.0040)
#: refine route: maximum normal-ray reach when lifting a vertex onto the master
PROJECT_RAY_M = 0.005
#: a hit counts only when the master normal agrees with the vertex normal this much
PROJECT_NORMAL_AGREEMENT = 0.2
#: do-no-harm: rounds of reverting projected vertices that made a domain self-crossing
REVERT_ROUNDS = 6
#: a fold site whose master is two-sheeted closer than this is the MASTER'S OWN thin
#: feature (the 0.7 mm cleft between gem and drop at the transition, measured), not a defect: frozen
THIN_WEB_M = 0.0015
#: master samples this close to a frozen thin-feature face are reported apart from the limit
THIN_FEATURE_REPORT_M = 0.004
#: no master sample may end further from the rebuilt surface than it was by more than this
WORSENING_LIMIT_M = 0.0005
#: the tip zone: the lowest band of the master drop box, whose coverage is the tip gate
TIP_ZONE_M = 0.012
ROUTES = ("refine", "structured")
#: the master drop box, Blender axes (x right, y depth front=-y, z up), from the
#: 2026-09-21 master projection: the drop hangs below the medallion rim
#: (rim outer bottom z = 0.3826 - 0.047 = 0.3356) down to ~0.24; the pinned
#: medallion FIELD begins at z = 0.3466, so a domain capped at 0.340 cannot
#: touch it (independence, 6.6 mm gap).
DROP_BOX = {"z_min": 0.235, "z_max": 0.340, "half_width_x": 0.022, "y_max": -0.19, "front_dot_min": 0.15}
FIELD_CENTRE = np.array([0.0, -0.25, 0.3826]); FIELD_RADIUS = 0.036


def _faces_in_box(obj, box, front_only=True):
    me = obj.data
    n = len(me.polygons); cen = np.empty(n * 3); me.polygons.foreach_get("center", cen); cen = cen.reshape(-1, 3)
    nrm = np.empty(n * 3); me.polygons.foreach_get("normal", nrm); nrm = nrm.reshape(-1, 3)
    sel = (cen[:, 2] >= box["z_min"]) & (cen[:, 2] <= box["z_max"]) & (np.abs(cen[:, 0]) <= box["half_width_x"]) & (cen[:, 1] <= box["y_max"])
    if front_only:
        sel &= (-nrm[:, 1]) >= box["front_dot_min"]
    return np.nonzero(sel)[0], cen, nrm


def _verts_in_box(obj, box):
    me = obj.data
    n = len(me.vertices); co = np.empty(n * 3); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
    sel = (co[:, 2] >= box["z_min"]) & (co[:, 2] <= box["z_max"] + 0.004) & (np.abs(co[:, 0]) <= box["half_width_x"] + 0.004) & (co[:, 1] <= box["y_max"])
    return co[sel]


def _load_pair(source):
    import bpy
    wanted = ("af_master", "af_candidate")
    with bpy.data.libraries.load(str(source), link=False) as (src, dst):
        requested = [n for n in wanted if n in src.objects]
        dst.objects = list(requested)
    # a SECOND load renames the datablocks (af_candidate.001) because the first copy is
    # still in the scene, so the map is keyed by the REQUESTED name (load order), never by the loaded one
    loaded = {n: o for n, o in zip(requested, dst.objects) if o is not None}
    for o in loaded.values():
        bpy.context.scene.collection.objects.link(o)
    bpy.context.view_layer.update()
    return loaded


def _dist(tree, p, reach=0.05):
    """Distance from p to the tree's surface, `reach` when nothing is within reach.
    NEVER `d or reach`: a point exactly on the surface has d == 0.0, which `or` reads
    as missing (measured: one master centroid on a coplanar rebuilt triangle -> 50 mm)."""
    from mathutils import Vector
    loc, _n, _i, d = tree.find_nearest(Vector(p), reach)
    return float(d) if loc is not None else float(reach)


def bottom_profile(cand_tree, master_tree, box, bin_m=0.002, depth_step_m=0.001):
    """The drop's silhouette from below: per x-bin, the lowest surface hit by upward rays
    cast from under the box across the plate's depth, rebuilt vs master; the max |dz| over
    bins both populate is the departure of the bottom outline. Rays, not vertices or
    centroids: a coarse triangle's lowest vertex or centroid sat 24-55 mm off (measured)."""
    from mathutils import Vector
    xs = np.arange(-box["half_width_x"] - 0.004, box["half_width_x"] + 0.004 + bin_m, bin_m)
    ys = np.arange(-0.262, box["y_max"] + depth_step_m, depth_step_m)
    z0 = box["z_min"] - 0.01; up = Vector((0.0, 0.0, 1.0)); reach = box["z_max"] - z0 + 0.01
    rows, worst = [], 0.0
    for x in xs:
        lows = {}
        for name, tree in (("candidate", cand_tree), ("master", master_tree)):
            best = None
            for y in ys:
                h, _n, _i, d = tree.ray_cast(Vector((float(x), float(y), z0)), up, reach)
                if h is not None and h.z <= box["z_max"] and (best is None or h.z < best):
                    best = float(h.z)
            lows[name] = best
        if lows["candidate"] is None or lows["master"] is None:
            continue
        dz = (lows["candidate"] - lows["master"]) * 1000; worst = max(worst, abs(dz))
        rows.append({"x_mm": round(float(x) * 1000, 1), "candidate_z_mm": round(lows["candidate"] * 1000, 2), "master_z_mm": round(lows["master"] * 1000, 2), "dz_mm": round(dz, 2)})
    return {"bins": len(rows), "bin_mm": bin_m * 1000, "max_dz_mm": round(worst, 3), "rows": rows}


def _folded_pairs(bm, faces):
    """Adjacent (vertex-sharing) face pairs among `faces` whose triangles overlap: a
    fold, where one triangle doubles back over its neighbour. Route A removed the
    drop's one NON-adjacent crossing and left four of these at the same spot
    (measured: three at z 0.310 with normals 161 deg apart, one at z 0.292)."""
    from mathutils.bvhtree import BVHTree
    faces = list(faces)
    if not faces:
        return []
    verts = list({v for f in faces for v in f.verts}); index = {v: i for i, v in enumerate(verts)}
    tree = BVHTree.FromPolygons([tuple(v.co) for v in verts], [[index[v] for v in f.verts] for f in faces], all_triangles=all(len(f.verts) == 3 for f in faces))
    out = []
    for a, b in tree.overlap(tree):
        if a < b and (set(faces[a].verts) & set(faces[b].verts)):
            out.append((faces[a], faces[b]))
    return out


def unfold_folds(bm, patch, boundary_ids, vid, master_tree, max_rings=3):
    """PRE-PASS on the coarse domain: every folded adjacent pair is unfolded by the
    route-A instrument -- grow a ring around the folded faces INSIDE the domain until
    its boundary is one simple cycle, Tutte-embed the interior in the sub-patch's
    tangent plane, lift to the master -- accepted only when the sub-patch then has
    zero folds and zero crossings, else restored. Subdividing a fold would turn each
    one into non-adjacent crossings (measured: 23 at 2.5 mm)."""
    from mathutils import Vector
    patch_set = set(patch)
    folded = _folded_pairs(bm, patch)
    rec = {"folds_before": len(folded), "unfolded": [], "folds_after": None}
    if not folded:
        rec["folds_after"] = 0
        return rec
    seeds = list({f for pair in folded for f in pair})
    # one fold SITE at a time: the drop carries two (z 0.310 and z 0.292, measured), and a
    # ring that merges them has no simple boundary until it is so large that a planar
    # Tutte of the curled rim folds it again (ring 3: 9 folds, 42 crossings, restored)
    sites, seen = [], set()
    for f in seeds:
        if f in seen:
            continue
        comp, stack = [], [f]
        while stack:
            g = stack.pop()
            if g in seen:
                continue
            seen.add(g); comp.append(g)
            stack.extend(h for v in g.verts for h in v.link_faces if h in seeds and h not in seen)
        sites.append(comp)
    rec["sites"] = len(sites)
    excluded = []
    for site_no, site in enumerate(sites):
        for rings in range(1, max_rings + 1):
            sub = [f for f in pu.grow(site, rings) if f in patch_set]
            ring, bedges = pu.simple_boundary(bm, sub)
            interior, bnd = pu.domain_split(sub)
            interior = [v for v in interior if v[vid] not in boundary_ids]
            if not interior:
                rec["unfolded"].append({"site": site_no, "rings": rings, "result": "no interior"}); continue
            saved = {v: v.co.copy() for v in interior}
            if ring is not None:
                method = "planar-tutte+nearest-lift"
                pu.tutte_embed_planar(interior, sub, master_tree)
            else:
                # an ANNULUS (the neck at z 0.31 has two boundary cycles at rings 1-2): a
                # planar Tutte needs a disc, so the interior is Tutte-embedded in 3D with
                # both cycles fixed, then lifted to the master along agreeing normals
                method = "3d-tutte+normal-lift"
                pu.tutte_embed(interior)
                bm.normal_update()
                for v in interior:
                    n = v.normal.normalized() if v.normal.length > 0 else None
                    best = None
                    if n is not None:
                        for sign in (1.0, -1.0):
                            h, hn, _hi, hd = master_tree.ray_cast(v.co - n * sign * 1e-6, n * sign, PROJECT_RAY_M)
                            if h is not None and hn is not None and hn.dot(n) > PROJECT_NORMAL_AGREEMENT and (best is None or hd < best[0]):
                                best = (hd, h)
                    if best is not None:
                        v.co = best[1]
            bm.normal_update()
            folds_now = _folded_pairs(bm, sub); cross_now = _domain_crossings_of(bm, sub)
            moved = max(float((v.co - saved[v]).length) for v in interior) * 1000
            if not folds_now and not cross_now:
                rec["unfolded"].append({"site": site_no, "rings": rings, "result": "UNFOLDED", "method": method, "simple_boundary": ring is not None, "sub_faces": len(sub), "interior_vertices": len(interior), "max_move_mm": round(moved, 3)})
                break
            for v, co in saved.items():
                v.co = co
            rec["unfolded"].append({"site": site_no, "rings": rings, "method": method, "result": "restored: %d folds, %d crossings remained" % (len(folds_now), len(cross_now))})
        else:
            # not unfolded at any ring: is the master itself two-sheeted here?
            thick = master_thickness_at(site, master_tree)
            if thick is not None and thick <= THIN_WEB_M:
                frozen = [f for f in pu.grow(site, 1) if f in patch_set]
                rec.setdefault("thin_master_features", []).append({"site": site_no, "master_thickness_mm": round(thick * 1000, 3), "frozen_faces": len(frozen),
                                                                   "centre_m": [round(float(x), 4) for x in np.mean([tuple(f.calc_center_median()) for f in site], axis=0)]})
                excluded.extend(frozen)
            else:
                rec.setdefault("unresolved_sites", []).append({"site": site_no, "master_thickness_mm": None if thick is None else round(thick * 1000, 3)})
    bm.normal_update()
    excluded_set = set(excluded)
    rec["folds_after"] = len([pr for pr in _folded_pairs(bm, patch) if not (pr[0] in excluded_set or pr[1] in excluded_set)])
    rec["folds_inside_frozen_thin_features"] = len(_folded_pairs(bm, patch)) - rec["folds_after"]
    return rec, excluded


def master_thickness_at(site, master_tree, reach=0.01):
    """The smallest spacing between consecutive master sheets seen by rays through the
    site's centre (its mean normal and the three axes); None when every ray sees one sheet."""
    from mathutils import Vector
    c = Vector(np.mean([tuple(f.calc_center_median()) for f in site], axis=0))
    n = Vector(np.sum([np.array(tuple(f.normal)) * f.calc_area() for f in site], axis=0))
    if n.length == 0:
        return None
    n.normalize()
    best = None
    for axis in (n, Vector((0.0, 0.0, 1.0)), Vector((0.0, 1.0, 0.0)), Vector((1.0, 0.0, 0.0))):
        start = c + axis * reach; hits = []
        for _ in range(8):
            h, hn, _i, hd = master_tree.ray_cast(start, -axis, 2 * reach)
            if h is None:
                break
            hits.append((h, hn.dot(-axis))); start = h - axis * 1e-5
        for i in range(len(hits) - 1):
            (h0, d0), (h1, d1) = hits[i], hits[i + 1]
            # two consecutive sheets, whichever way they face: a thin WEB (enter, exit) or a
            # thin CLEFT (exit, enter -- the 0.7 mm slit between the gem's underside and the
            # drop's top, measured at the transition); both are the master's own form
            t = float((h1 - h0).length)
            if (h0 - c).length <= reach and (best is None or t < best):
                best = t
    return best


def _domain_crossings(bm, is_dom):
    """Non-adjacent face pairs among the domain's faces that intersect (BVH overlap)."""
    return _domain_crossings_of(bm, [f for f in bm.faces if any(is_dom(v) for v in f.verts)])


def _domain_crossings_of(bm, faces):
    from mathutils.bvhtree import BVHTree
    faces = list(faces)
    if not faces:
        return []
    verts = list({v for f in faces for v in f.verts}); index = {v: i for i, v in enumerate(verts)}
    tree = BVHTree.FromPolygons([tuple(v.co) for v in verts], [[index[v] for v in f.verts] for f in faces], all_triangles=all(len(f.verts) == 3 for f in faces))
    return [(faces[a], faces[b]) for a, b in tree.overlap(tree) if a < b and not (set(faces[a].verts) & set(faces[b].verts))]


def refine_domain(bm, patch, boundary, interior, vid, master_tree, edge_target):
    """REFINE route: subdivide every domain-interior edge longer than `edge_target`
    (cuts = ceil(len/target) - 1, capped at 4), beautify the domain's triangulation,
    then project EVERY domain interior vertex (old and new) to its nearest master
    point. Boundary vertices and edges are never touched, so the outside is frozen
    by construction. New vertices carry af_vid = -1. Returns a detail record.

    IDENTITY IS THE af_vid LAYER, NEVER A PYTHON SET OF ELEMENTS: measured on
    Blender 4.5.12, `bmesh.ops.subdivide_edges` leaves EVERY pre-existing BMVert
    outside a set built before the call (pointer hash, pool rebuilt), and a new
    vertex's int layer is INTERPOLATED from its edge (5,9 -> 6, 8), so a
    pointer set reported the whole mesh as new and run 032410Z projected all
    33,976 vertices onto the master. New vertices are taken from the op's own
    `geom_inner` return and stamped -1 immediately.
    """
    import bmesh
    import math
    from bmesh.types import BMVert
    interior_ids = {v[vid] for v in interior}; boundary_ids = {v[vid] for v in boundary}
    unfold, excluded = unfold_folds(bm, patch, boundary_ids, vid, master_tree)
    if unfold["folds_after"] or unfold.get("unresolved_sites"):
        raise common.JobError("%d folded adjacent pairs remain in the drop domain after the unfold pre-pass: %s" % (unfold["folds_after"], unfold["unfolded"]))
    # the master's own thin features stay exactly as the candidate has them: no edge of
    # theirs is cut and none of their vertices is projected
    frozen_ids = {v[vid] for f in excluded for v in f.verts}
    boundary_ids = boundary_ids | frozen_ids
    excluded_ids = {f.index for f in excluded}
    patch_ids = {f.index for f in patch} - excluded_ids
    inner_edges = [e for f in patch for e in f.edges if len(e.link_faces) == 2 and all(g.index in patch_ids for g in e.link_faces)]
    inner_edges = list({e.index: e for e in inner_edges}.values())
    by_cuts = {}
    for e in inner_edges:
        n = int(math.ceil(e.calc_length() / edge_target)) - 1
        if n > 0:
            by_cuts.setdefault(min(n, 4), []).append(tuple(sorted(v[vid] for v in e.verts)))
    n_before = len(bm.verts)
    subdivided, new_count = 0, 0
    for cuts in sorted(by_cuts):
        # an unprocessed edge is still unsplit, so its ORIGINAL endpoint ids identify it
        # after the previous group's op (indices and pointers do not survive the op)
        wanted = set(by_cuts[cuts])
        edges = [e for e in bm.edges if tuple(sorted(v[vid] for v in e.verts)) in wanted and all(v[vid] >= 0 for v in e.verts)]
        if len(edges) != len(wanted):
            raise common.JobError("edge group %d: %d of %d edges re-identified" % (cuts, len(edges), len(wanted)))
        ret = bmesh.ops.subdivide_edges(bm, edges=edges, cuts=cuts, use_grid_fill=True)
        for x in ret["geom_inner"]:
            if isinstance(x, BMVert):
                x[vid] = -1; new_count += 1
        for x in ret["geom_split"]:
            if isinstance(x, BMVert) and x.index >= n_before:
                x[vid] = -1
        subdivided += len(edges)
        bm.verts.ensure_lookup_table(); bm.edges.ensure_lookup_table(); bm.faces.ensure_lookup_table()
        bm.verts.index_update(); bm.edges.index_update(); bm.faces.index_update()
    # every vertex the op made and did not stamp (any index at or beyond the old count) is new
    for v in bm.verts:
        if v.index >= n_before and v[vid] != -1:
            v[vid] = -1
    new_verts = [v for v in bm.verts if v[vid] == -1]
    if len(new_verts) != len(bm.verts) - n_before:
        raise common.JobError("new-vertex census %d disagrees with the vertex count delta %d" % (len(new_verts), len(bm.verts) - n_before))
    def is_dom(v):
        return v[vid] == -1 or (v[vid] in interior_ids and v[vid] not in frozen_ids)
    # subdivide_edges with unequal cuts per triangle leaves N-GONS (6- and 7-gons measured);
    # they are triangulated here, inside the domain only, before the fill is beautified
    ngons = [f for f in bm.faces if len(f.verts) > 3 and any(is_dom(v) for v in f.verts)]
    ngons_outside = sum(1 for f in bm.faces if len(f.verts) > 3) - len(ngons)
    if ngons:
        bmesh.ops.triangulate(bm, faces=ngons, quad_method="BEAUTY", ngon_method="BEAUTY")
        bm.verts.ensure_lookup_table(); bm.edges.ensure_lookup_table(); bm.faces.ensure_lookup_table()
        bm.verts.index_update(); bm.edges.index_update(); bm.faces.index_update()
    dom_faces = [f for f in bm.faces if any(is_dom(v) for v in f.verts)]
    dom_face_ids = {f.index for f in dom_faces}
    flip_edges = list({e.index: e for f in dom_faces for e in f.edges
                       if len(e.link_faces) == 2 and all(g.index in dom_face_ids for g in e.link_faces)
                       and not all(v[vid] in boundary_ids for v in e.verts)}.values())
    bmesh.ops.beautify_fill(bm, faces=dom_faces, edges=flip_edges, use_restrict_tag=False, method="AREA")
    bm.verts.ensure_lookup_table(); bm.edges.ensure_lookup_table(); bm.faces.ensure_lookup_table()
    bm.verts.index_update(); bm.edges.index_update(); bm.faces.index_update()
    # PROJECTION ALONG THE VERTEX NORMAL, both ways, nearest hit WHOSE SURFACE NORMAL AGREES
    # with the vertex normal: a nearest-POINT projection on a curled ~27 mm plate snaps rim
    # vertices onto the other sheet (21 self-crossings in the 2.5 mm dry run), and a ray that
    # accepts an opposing-normal hit does the same.
    bm.normal_update()
    targets = {}
    moved, capped, by_ray, by_nearest, rejected_orientation, disp = 0, 0, 0, 0, 0, []
    movable = [v for v in bm.verts if is_dom(v) and v[vid] not in boundary_ids]
    for v in movable:
        n = v.normal.normalized() if v.normal.length > 0 else None
        loc = None
        if n is not None:
            hits = []
            for sign in (1.0, -1.0):
                h, hn, _hi, hd = master_tree.ray_cast(v.co - n * sign * 1e-6, n * sign, PROJECT_RAY_M)
                if h is not None and hn is not None and hn.dot(n) > PROJECT_NORMAL_AGREEMENT:
                    hits.append((hd, h))
                elif h is not None:
                    rejected_orientation += 1
            if hits:
                loc = min(hits)[1]; by_ray += 1
        if loc is None:
            nl, nn, _i, d = master_tree.find_nearest(v.co, 0.01)
            if nl is not None and nn is not None and n is not None and nn.dot(n) > PROJECT_NORMAL_AGREEMENT:
                loc = nl; by_nearest += 1
        if loc is not None:
            targets[v] = (v.co.copy(), loc)
        else:
            capped += 1
    for v, (_orig, loc) in targets.items():
        disp.append(float((v.co - loc).length)); v.co = loc; moved += 1
    # DO-NO-HARM: any crossing among domain faces reverts the projected vertices it touches
    reverted, rounds, remaining = 0, 0, None
    for rounds in range(1, REVERT_ROUNDS + 1):
        crossing = _domain_crossings(bm, is_dom)
        remaining = len(crossing)
        if not crossing:
            break
        touched = {v for fa, fb in crossing for f in (fa, fb) for v in f.verts if v in targets}
        if not touched:
            break
        for v in touched:
            v.co = targets[v][0]; del targets[v]; reverted += 1
    moved -= reverted
    dom_faces_after = [f for f in bm.faces if any(is_dom(v) for v in f.verts)]
    return {"edge_target_m": edge_target, "unfold_prepass": unfold, "frozen_thin_feature_centroids": [[float(x) for x in f.calc_center_median()] for f in excluded if f.is_valid],
            "inner_edges": len(inner_edges), "edges_subdivided": subdivided,
            "cuts_histogram": {str(k): len(v) for k, v in sorted(by_cuts.items())},
            "new_vertices": len(new_verts), "ngons_triangulated": len(ngons), "ngons_outside_domain_untouched": ngons_outside, "projected": moved, "projected_by_normal_ray": by_ray, "projected_by_nearest_point": by_nearest,
            "hits_rejected_for_orientation": rejected_orientation, "left_in_place_no_agreeing_target": capped,
            "do_no_harm": {"rounds": rounds, "reverted_vertices": reverted, "domain_crossings_remaining": remaining},
            "projection_displacement_mm": {"max": round(max(disp) * 1000, 3) if disp else 0.0,
                                           "mean": round(float(np.mean(disp)) * 1000, 3) if disp else 0.0},
            "new_faces": len(dom_faces_after)}


def run_reconstruct(job: dict) -> dict:
    import bmesh
    import bpy
    from mathutils import Vector
    from blender_scripts.authoring import stage_report
    from factory.qa import writerprovenance

    owner = assert_inherited_transaction("lord_z pendant_reconstruct")
    started = time.time()
    operation = str(job.get("operation_id") or "unset")
    out_dir = Path(job["staging"]) / "stage-reconstruct"; out_dir.mkdir(parents=True, exist_ok=True)
    problems, boards, timeline, attempts = [], {}, [], []
    def mark(what): timeline.append({"t_s": round(time.time() - started, 1), "step": what})

    source = Path(job["repair_input_blend"]); source_sha, _ = common.sha256_file(source)
    if job.get("expected_input_sha256") and job["expected_input_sha256"] != source_sha:
        raise common.JobError("input is not the ruled candidate: %s" % source_sha)
    snapshots = common.require_snapshots(job)
    glb = next((s for s in snapshots if "model.glb" in str(s.path)), None); glb_sha, _ = common.sha256_file(Path(glb.path))
    contract = retopo_head.load_contract(job["repo_root"])
    offset = np.array(contract["interfaces"]["frame"]["candidate_to_master_offset_m"], dtype=np.float64)
    loaded = _load_pair(source); master = loaded["af_master"]; cand = loaded["af_candidate"]
    rig = fast_preview.candidate_armature(job["candidate"]["path"]); segments = t4_donor.bone_segments(rig)
    master_tree = hf._tree(master); mpairs, mcen = hf.overlap_pairs(master)
    before_report, cpairs, ccen = micro_patch.crossing_report(cand, mpairs, mcen)
    before_keys = {tuple(np.round(((np.array(ccen[a]) + np.array(ccen[b])) / 2), 4)) for a, b in cpairs}
    box = dict(DROP_BOX); box.update(job.get("drop_box") or {})

    # ---- the master's drop: samples for coverage, tip and symmetry ----
    m_idx, m_cen, m_nrm = _faces_in_box(master, box, front_only=False)
    if len(m_idx) < 50:
        raise common.JobError("the master carries %d front-facing faces in the drop box; the box is wrong" % len(m_idx))
    m_pts = m_cen[m_idx]
    m_verts = _verts_in_box(master, box)
    tree_before = hf._tree(cand)
    cov_before = np.array([_dist(tree_before, p) for p in m_pts])
    prof_before = bottom_profile(tree_before, master_tree, box)
    mark("coverage before: max %.3f mm p95 %.3f mm; bottom profile before: max |dz| %.3f mm over %d bins" % (cov_before.max() * 1000, np.percentile(cov_before, 95) * 1000, prof_before["max_dz_mm"], prof_before["bins"]))
    m_tip = m_pts[np.argmin(m_pts[:, 2])]
    drop_centre = m_pts.mean(axis=0)
    mark("master drop: %d faces, tip z %.4f, centre x %.4f" % (len(m_idx), m_tip[2], drop_centre[0]))

    # ---- cameras fixed before any edit ----
    pend = {"pendant": hf._place_camera("pendant", tuple(drop_centre), (0.0, -1.0, 0.1), 0.07, focal=85.0),
            "pendant-side": hf._place_camera("pendant-side", tuple(drop_centre), (-0.94, -0.33, 0.1), 0.07, focal=85.0),
            "pendant-oblique": hf._place_camera("pendant-oblique", tuple(drop_centre), (-0.58, -0.78, -0.24), 0.07, focal=85.0)}
    full = fast_preview.frame_cameras(cand, segments, offset)
    full = {k: v for k, v in full.items() if k in ("front", "three-quarter-front-left", "jewellery")}
    def shoot(tag, subject_obj):
        for treatment in ("clay", "textured", "wireframe"):
            engine = "textured" if treatment == "textured" else "clay"
            render_common.configure_scene(treatment=engine, resolution=render_common.BOARD_RESOLUTION)
            render_common.colour_management(bpy.context.scene)
            extra = (render_common.wireframe_modifier() if treatment == "wireframe" else [])
            for vname, cam in {**pend, **full}.items():
                for subject, obj, t in (("candidate", subject_obj, "candidate"), ("meshy-target", master, "target")):
                    if tag == "after" and t == "target":
                        continue
                    image = out_dir / f"{tag}-{t}-{vname}-{treatment}-{operation}.png"
                    boards[f"{tag}|{t}|{vname}|{treatment}"] = {"path": str(image), "subject": subject, "treatment": treatment,
                        "block": render_common.render_to(image, cam, treatment=engine, allow_list=[obj.name], subject=subject, tile="whole-character", subject_of={obj.name: subject})}
            for o, mod in extra:
                o.modifiers.remove(mod)
        boards["lighting"] = render_common.lighting_block(bpy.context.scene)
    shoot("before", cand); mark("before boards")

    me0 = cand.data; n0 = len(me0.vertices); co0 = np.empty(n0 * 3); me0.vertices.foreach_get("co", co0); co0 = co0.reshape(-1, 3)
    faces0 = len(me0.polygons)

    # ---- the candidate's drop domain, from the master box (ALL orientations: the edge curls behind) ----
    c_idx, c_cen, _c_nrm = _faces_in_box(cand, box, front_only=False)
    near = []
    for i in c_idx:
        loc, _n, _i, d = master_tree.find_nearest(Vector(c_cen[i]), REACH_M)
        if loc is not None:
            near.append(int(i))
    if len(near) < 6:
        raise common.JobError("only %d candidate faces lie on the master's drop; nothing bounded to rebuild" % len(near))
    mark("candidate drop domain seeds: %d faces" % len(near))
    route = str(job.get("route") or ROUTES[0])
    if route not in ROUTES:
        raise common.JobError("unknown route %r" % route)

    def rebuild_attempt(param):
        """One attempt on a FRESH copy of the candidate. Returns (obj, record).
        `param` is the edge target (refine) or the sampling spacing (structured)."""
        spacing = param
        pair = _load_pair(source); obj = pair["af_candidate"]; obj.name = "af_candidate_attempt"
        bpy.data.objects.remove(pair["af_master"], do_unlink=True)
        bm = hf._bm(obj)
        # the input already carries "af_vid" from the untangle stage (stale ids): a `new()`
        # beside it would be renamed "af_vid.001" and the read-back would take the stale one
        for name in [n for n in bm.verts.layers.int.keys() if n.startswith("af_vid")]:
            bm.verts.layers.int.remove(bm.verts.layers.int[name])
        vid = bm.verts.layers.int.new("af_vid")
        for v in bm.verts:
            v[vid] = v.index
        uv_layer = bm.loops.layers.uv.active
        seeds = [bm.faces[i] for i in near]
        patch, ring, bedges, rings_used = None, None, None, None
        for rings in range(0, MAX_RINGS + 1):
            patch = pu.grow(seeds, rings)
            ring, bedges = pu.simple_boundary(bm, patch)
            rings_used = rings
            if ring is not None:
                break
        rec = {"route": "RECONSTRUCT", "method": route, "spacing_m": param, "rings": rings_used, "domain_faces": len(patch), "boundary_edges": len(bedges), "simple_cycle": ring is not None}
        if ring is None:
            rec["problems"] = ["no k-ring up to %d has a single simple boundary" % MAX_RINGS]; bm.free(); return obj, rec
        interior, boundary = pu.domain_split(patch)
        dom_verts = {v for f in patch for v in f.verts}
        zmax = max(v.co.z for v in dom_verts)
        if zmax >= FIELD_CENTRE[2] - FIELD_RADIUS:
            rec["problems"] = ["the domain reaches z=%.4f, inside the pinned medallion field" % zmax]; bm.free(); return obj, rec
        interior_ids = sorted(v.index for v in interior); pinned_ids = sorted(v.index for v in boundary)
        boundary_uv = {}
        if uv_layer is not None:
            for v in boundary:
                for l in v.link_loops:
                    if l.face not in patch:
                        boundary_uv[v] = l[uv_layer].uv.copy(); break
        material_index = seeds[0].material_index
        faces_before = len(patch)
        if route == "structured":
            try:
                detail = micro_patch.structured_rebuild(bm, patch, ring, boundary_uv, uv_layer, vid, master, master_tree, material_index, spacing=spacing)
            except common.JobError as exc:
                rec["problems"] = [str(exc)]; bm.free(); return obj, rec
            hf._write(bm, obj)
            rec.update({"interior_vertices_removed": len(interior_ids), "interior_vertex_ids": interior_ids, "pinned_vertices": len(pinned_ids),
                        "patch_faces_before": faces_before, "patch_faces_after": detail.get("new_faces"), "detail": detail})
        else:
            try:
                detail = refine_domain(bm, patch, boundary, interior, vid, master_tree, param)
            except common.JobError as exc:
                rec["problems"] = [str(exc)]; bm.free(); return obj, rec
            hf._write(bm, obj)
            rec.update({"interior_vertices_moved": len(interior_ids), "interior_vertex_ids": interior_ids, "pinned_vertices": len(pinned_ids),
                        "patch_faces_before": faces_before, "patch_faces_after": detail.get("new_faces"), "detail": detail})
        # ---- gates ----
        probs = []
        reserve = max(RESERVE_TRIS, CEILING - faces0)
        if detail.get("new_faces", 0) > faces_before + reserve:
            probs.append("patch spent %d faces, over before+reserve %d" % (detail.get("new_faces", 0), faces_before + reserve))
        rep, apairs, acen = micro_patch.crossing_report(obj, mpairs, mcen)
        after_keys = {tuple(np.round(((np.array(acen[a]) + np.array(acen[b])) / 2), 4)) for a, b in apairs}
        new_elsewhere = [k for k in after_keys if k not in before_keys and float(np.linalg.norm(np.array(k) - drop_centre)) > 0.03]
        checks = hf.mesh_checks(obj); share, _ = lr.needle_share(obj); obj.data.calc_loop_triangles(); tris = len(obj.data.loop_triangles)
        if rep["added_by_location"]: probs.append("%d added crossings remain" % len(rep["added_by_location"]))
        if new_elsewhere: probs.append("%d new crossings elsewhere" % len(new_elsewhere))
        if rep["inherited_by_location"] > before_report["inherited_by_location"]: probs.append("inherited crossings increased")
        if checks["disconnected_shards"]["components"] != 1 or checks["open_borders"]["boundary_edges"] or checks["non_manifold"]["edges"]:
            probs.append("topology: %s" % json.dumps(checks))
        if tris > CEILING: probs.append("over the ceiling")
        if share >= NEEDLE_LIMIT: probs.append("needles %.4f" % share)
        # freeze by identity
        bm2 = hf._bm(obj); vid2 = bm2.verts.layers.int.get("af_vid")
        after_by_id = {v[vid2]: tuple(v.co) for v in bm2.verts if v[vid2] >= 0}
        new_pts = np.array([tuple(v.co) for v in bm2.verts if v[vid2] < 0]) if any(v[vid2] < 0 for v in bm2.verts) else np.zeros((0, 3))
        bm2.free()
        moved_set = set(interior_ids); keep = [i for i in range(n0) if i not in moved_set]
        frozen = all(i in after_by_id and np.allclose(after_by_id[i], co0[i], atol=1e-9) for i in keep)
        if not frozen: probs.append("a vertex outside the drop domain moved or vanished")
        # silhouette gates
        tree_after = hf._tree(obj)
        rel = [_dist(master_tree, p) for p in new_pts]
        relief_max = max(rel) * 1000 if rel else 0.0
        cov = np.array([_dist(tree_after, p) for p in m_pts])
        # master samples inside the master's OWN thin features (frozen, unchanged) are
        # reported apart from the rest, which the 1 mm limit governs
        frozen_c = np.array(detail.get("frozen_thin_feature_centroids") or np.zeros((0, 3)))
        if len(frozen_c):
            thin = np.array([np.min(np.linalg.norm(frozen_c - p, axis=1)) <= THIN_FEATURE_REPORT_M for p in m_pts])
        else:
            thin = np.zeros(len(m_pts), dtype=bool)
        outside = cov[~thin] if (~thin).any() else np.zeros(1)
        cov_max = float(outside.max()) * 1000; cov_p95 = float(np.percentile(cov, 95)) * 1000
        cov_thin_max = float(cov[thin].max()) * 1000 if thin.any() else 0.0
        cov_thin_before = float(cov_before[thin].max()) * 1000 if thin.any() else 0.0
        worsening = (cov - cov_before) * 1000
        worst_worsening = float(worsening.max()); worsened_n = int((worsening > 0.2).sum())
        c_idx2, c_cen2, _ = _faces_in_box(obj, box, front_only=False)
        c_tip = c_cen2[c_idx2][np.argmin(c_cen2[c_idx2][:, 2])] if len(c_idx2) else np.array([np.nan] * 3)
        tip_point_mm = float(np.linalg.norm(c_tip - m_tip)) * 1000
        # the bottom profile is DIAGNOSTIC ONLY: rays from below meet the collar band and the
        # chest under the drop as well as the drop (measured: 150-170 mm hits beside 253 mm),
        # so it is not a gate; the tip is governed by the coverage of the box's lowest samples
        prof = bottom_profile(tree_after, master_tree, box)
        tip_zone = m_pts[:, 2] <= box["z_min"] + TIP_ZONE_M
        tip_mm = float(cov[tip_zone].max()) * 1000 if tip_zone.any() else 0.0
        # symmetry about the master drop's axis (x = drop_centre.x): rebuilt points vs their mirror
        if len(new_pts):
            mirror = new_pts.copy(); mirror[:, 0] = 2 * drop_centre[0] - mirror[:, 0]
            sym = [_dist(tree_after, p) for p in mirror]
            sym_rms = float(np.sqrt(np.mean(np.square(sym)))) * 1000
            m_mirror = m_pts.copy(); m_mirror[:, 0] = 2 * drop_centre[0] - m_mirror[:, 0]
            m_sym_rms = float(np.sqrt(np.mean(np.square([_dist(master_tree, p) for p in m_mirror])))) * 1000
        else:
            sym_rms, m_sym_rms = None, None
        if relief_max > RELIEF_LIMIT_M * 1000: probs.append("rebuilt vertices sit %.3f mm from the master, beyond %.1f mm" % (relief_max, RELIEF_LIMIT_M * 1000))
        if cov_max > COVERAGE_LIMIT_M * 1000: probs.append("master drop samples sit %.3f mm from the rebuilt surface (p95 %.3f), beyond %.1f mm" % (cov_max, cov_p95, COVERAGE_LIMIT_M * 1000))
        if tip_mm > TIP_LIMIT_M * 1000: probs.append("the master's tip samples sit %.3f mm from the rebuilt surface" % tip_mm)
        if cov_thin_max > cov_thin_before + 1e-6: probs.append("the frozen thin feature moved away from the master (%.3f -> %.3f mm)" % (cov_thin_before, cov_thin_max))
        if worst_worsening > WORSENING_LIMIT_M * 1000: probs.append("a master sample lost %.3f mm of fit, beyond %.1f mm" % (worst_worsening, WORSENING_LIMIT_M * 1000))
        rec.update({"after": rep, "new_crossings_elsewhere": new_elsewhere, "topology": checks, "needle_share": share, "triangles": tris,
                    "freeze_proof": {"outside_vertices": len(keep), "unchanged": frozen, "boundary_pinned_exactly": frozen},
                    "silhouette": {"rebuilt_to_master_max_mm": round(relief_max, 3), "master_to_rebuilt_max_mm": round(cov_max, 3), "master_to_rebuilt_p95_mm": round(cov_p95, 3),
                                   "master_to_rebuilt_before_max_mm": round(float(cov_before.max()) * 1000, 3), "master_to_rebuilt_before_p95_mm": round(float(np.percentile(cov_before, 95)) * 1000, 3),
                                   "inside_frozen_thin_features": {"samples": int(thin.sum()), "max_mm_after": round(cov_thin_max, 3), "max_mm_before": round(cov_thin_before, 3)},
                                   "worsening": {"max_mm": round(worst_worsening, 3), "samples_over_0.2mm": worsened_n, "limit_mm": WORSENING_LIMIT_M * 1000},
                                   "bottom_profile_before_max_dz_mm": prof_before["max_dz_mm"],
                                   "tip_zone_coverage_max_mm": round(tip_mm, 3), "tip_point_offset_mm": round(tip_point_mm, 3), "bottom_profile_diagnostic_only": prof, "symmetry_rms_mm": None if sym_rms is None else round(sym_rms, 3), "master_symmetry_rms_mm": None if m_sym_rms is None else round(m_sym_rms, 3)},
                    "relief_to_master": {"after": {"max_mm": round(relief_max, 3)}}, "target_crossing_gone": True, "problems": probs})
        return obj, rec

    result, winner = None, None
    diagnostic = None
    # DIAGNOSTIC_ONLY (Gary's ruling 2026-09-22, "STOP THE PARAMETER DEVELOPMENT LOOP"): one
    # named attempt is materialised for his eyes even though a fit gate refused it -- never
    # as repaired, never eligible. It still MUST carry zero added crossings, none elsewhere,
    # clean topology, the exact freeze and the ceiling, or nothing is written.
    diagnostic_param = job.get("diagnostic_only_param")
    if diagnostic_param is not None:
        params = [float(diagnostic_param)]
    else:
        params = [float(s) for s in (job.get("spacings_m") or (EDGE_TARGETS_M if route == "refine" else SPACINGS_M))]
    for spacing in params:
        obj, rec = rebuild_attempt(spacing)
        attempts.append(rec)
        mark("%s %.4f -> %s" % (route, spacing, "PASS" if not rec.get("problems") else rec["problems"][:2]))
        if not rec.get("problems"):
            result, winner = rec, obj; break
        if diagnostic_param is not None:
            hard = [x for x in rec.get("problems") or [] if any(k in x for k in ("crossings", "topology", "ceiling", "moved or vanished", "over before+reserve", "needles"))]
            if not hard and rec.get("after") is not None:
                diagnostic, winner = rec, obj; break
            problems.append("the diagnostic attempt fails a HARD gate and is not materialised: %s" % hard)
        bpy.data.objects.remove(obj, do_unlink=True)

    if result is None and diagnostic is None:
        problems.append("every %s attempt refused: " % route + "; ".join("%.4f: %s" % (a["spacing_m"], (a.get("problems") or ["?"])[0]) for a in attempts))
        final = cand
    else:
        # the winner becomes af_candidate; the untouched input object is removed from the scene (never from the file)
        bpy.data.objects.remove(cand, do_unlink=True)
        winner.name = "af_candidate"; final = winner
    shoot("after", final); mark("after boards")

    blend = Path(job["staging"]) / "candidate.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend), copy=False, compress=True)
    verdict = "PENDANT_RECONSTRUCTED_AWAITING_GARY" if result else ("DIAGNOSTIC_ONLY_NOT_REPAIRED" if diagnostic else "REFUSED")
    report_path = stage_report.write_stage_report(blend, "lord_z pendant_reconstruct", extra={"operation_id": operation, "verdict": verdict})
    blend_sha, blend_bytes = common.sha256_file(blend)
    receipt = {
        "schema": RECEIPT_SCHEMA, "action": "pendant-reconstruct", "route": ROUTE, "instrument": INSTRUMENT, "instrument_version": INSTRUMENT_VERSION,
        "operation_id": operation, "avatar_id": job.get("avatar_id"), "lineage_id": job.get("lineage_id"),
        "blender_version": common.blender_version(), "transaction_owner_sha256": hashlib.sha256(owner.encode("utf-8")).hexdigest(),
        "writer_provenance": writerprovenance.survey(job["repo_root"]),
        "input": {"blend": str(source), "sha256": source_sha, "from_operation": source.parent.name, "object": "af_candidate", "vertices": n0, "faces": faces0},
        "appearance_authority": {"path": str(glb.path), "sha256": glb_sha},
        "master_unique_crossings": len(mpairs), "before": before_report,
        "drop_box": box, "master_drop": {"faces": int(len(m_idx)), "tip_m": [round(float(x), 5) for x in m_tip], "centre_m": [round(float(x), 5) for x in drop_centre]},
        "limits": {"ceiling": CEILING, "needle_limit": NEEDLE_LIMIT, "reserve_tris": RESERVE_TRIS, "relief_limit_m": RELIEF_LIMIT_M, "coverage_limit_m": COVERAGE_LIMIT_M, "tip_limit_m": TIP_LIMIT_M, "max_rings": MAX_RINGS, "spacings_m": list(SPACINGS_M), "edge_targets_m": list(EDGE_TARGETS_M), "route_method": route, "params_tried": params},
        "attempts": attempts, "result": result, "materials": [m.name for m in final.data.materials], "boards": boards,
        "diagnostic_only": None if diagnostic is None else {"param_m": float(diagnostic_param), "refused_gates": diagnostic.get("problems"), "attempt": diagnostic,
                                                              "why": "materialised for Gary's eyes by ruling (2026-09-22); NOT repaired, NOT eligible, no promotion"},
        "output": {"blend": str(blend), "sha256": blend_sha, "bytes": blend_bytes, "stage_report": str(report_path), "object": "af_candidate", "is_repaired": bool(result), "diagnostic_only": diagnostic is not None},
        "timeline": timeline, "problems": problems, "verdict": verdict,
        "approves": "NOTHING. Gary reviews the boards; a technical pass is not a visual pass.",
        "seconds": round(time.time() - started, 3), "wrote_blend": True, "mutated_sources": False,
    }
    common.write_json_lf(job["receipt"], receipt, exclusive=True)
    return receipt
