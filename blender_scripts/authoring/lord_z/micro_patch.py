# -*- coding: utf-8 -*-
"""MANUAL MICRO-RETOPOLOGY PATCH (Gary's ruling, 2026-09-20).

One authored local rebuild for the single remaining added crossing on
the materialized panels1 candidate -- faces 31948 and 32186 at the
pendant below the medallion. Not attempt 3 of relax/project/refill.

  1. the patch = the two crossing faces plus the smallest complete
     surrounding ring that gives ONE clean closed boundary;
  2. that boundary is pinned exactly (ids and coordinates recorded);
  3. only the interior faces are deleted;
  4. the patch is rebuilt by hand as a fan of well-shaped triangles from
     one centre vertex placed on the intact master's local surface, with
     the winding taken from the surviving neighbours and UVs carried
     from the boundary loops;
  5. nothing outside the patch moves -- proven by vertex identity and a
     coordinate hash over every outside vertex;
  6. one attempt only.

The intersection instrument used here is the corrected one: a
self-intersection is a DEDUPLICATED crossing between two NON-ADJACENT
faces; pairs sharing a vertex or an edge are folded-neighbour
diagnostics and are reported separately, never gated; raw BVH totals
are reported, never gated; different topologies are compared by
location attribution against the master's own crossings.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from factory.supervisor.lease import assert_inherited_transaction

from blender_scripts.authoring.lord_z import common
from blender_scripts.authoring.lord_z import fast_preview
from blender_scripts.authoring.lord_z import hybrid_feature as hf
from blender_scripts.authoring.lord_z import local_repair as lr
from blender_scripts.authoring.lord_z import render_common
from blender_scripts.authoring.lord_z import retopo_head
from blender_scripts.authoring.lord_z import t4_donor

RECEIPT_SCHEMA = "af-lord-z-micro-patch/1"
INSTRUMENT = "micro_patch"
INSTRUMENT_VERSION = "1"
CEILING = 70000
RESERVE = 1505
NEEDLE_LIMIT = 0.02
MAX_RINGS = 2
STRUCTURED_SPACING_M = 0.003      # interior sample spacing for the structured patch
STRUCTURED_MARGIN_M = 0.0018      # keep interior samples this far inside the boundary


# ---------------------------------------------------------------------
# constrained local Delaunay (Bowyer-Watson + boundary recovery by splitting)
# ---------------------------------------------------------------------
def _circumcircle(a, b, c):
    ax, ay = a; bx, by = b; cx, cy = c
    d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) < 1e-18:
        return None
    ux = ((ax * ax + ay * ay) * (by - cy) + (bx * bx + by * by) * (cy - ay) + (cx * cx + cy * cy) * (ay - by)) / d
    uy = ((ax * ax + ay * ay) * (cx - bx) + (bx * bx + by * by) * (ax - cx) + (cx * cx + cy * cy) * (bx - ax)) / d
    r2 = (ax - ux) ** 2 + (ay - uy) ** 2
    return ux, uy, r2


def delaunay_2d(points):
    """Bowyer-Watson. points: (n,2). Returns triangles as index triples (CCW)."""
    pts = [tuple(map(float, p)) for p in points]
    n = len(pts)
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    minx, maxx, miny, maxy = min(xs), max(xs), min(ys), max(ys)
    dm = max(maxx - minx, maxy - miny) * 20.0 + 1e-6
    midx, midy = (minx + maxx) / 2, (miny + maxy) / 2
    sup = [(midx - dm, midy - dm), (midx + dm, midy - dm), (midx, midy + dm)]
    allp = pts + sup
    tris = [(n, n + 1, n + 2)]
    cc = {tris[0]: _circumcircle(*[allp[i] for i in tris[0]])}
    for i in range(n):
        px, py = allp[i]
        bad = []
        for t in tris:
            c = cc[t]
            if c is not None and (px - c[0]) ** 2 + (py - c[1]) ** 2 <= c[2] * (1 + 1e-12):
                bad.append(t)
        edges = {}
        for t in bad:
            for k in range(3):
                e = tuple(sorted((t[k], t[(k + 1) % 3])))
                edges[e] = edges.get(e, 0) + 1
        boundary = [e for e, k in edges.items() if k == 1]
        for t in bad:
            tris.remove(t); cc.pop(t, None)
        for a, b in boundary:
            t = (a, b, i)
            tris.append(t); cc[t] = _circumcircle(allp[a], allp[b], allp[i])
    out = []
    for t in tris:
        if any(k >= n for k in t):
            continue
        a, b, c = t
        ax, ay = pts[a]; bx, by = pts[b]; cx, cy = pts[c]
        area2 = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        if abs(area2) < 1e-18:
            continue
        out.append((a, b, c) if area2 > 0 else (a, c, b))
    return out


def _inside_polygon(px, py, poly):
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]; x2, y2 = poly[(i + 1) % n]
        if (y1 > py) != (y2 > py):
            xint = (x2 - x1) * (py - y1) / (y2 - y1) + x1
            if px < xint:
                inside = not inside
    return inside


def _dist_to_polygon(px, py, poly):
    best = float("inf")
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]; x2, y2 = poly[(i + 1) % n]
        ex, ey = x2 - x1, y2 - y1
        L2 = ex * ex + ey * ey
        t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((px - x1) * ex + (py - y1) * ey) / L2))
        best = min(best, ((x1 + ex * t - px) ** 2 + (y1 + ey * t - py) ** 2) ** 0.5)
    return best


def constrained_patch_triangulation(boundary_2d, interior_2d, max_rounds=6):
    """Delaunay of boundary + interior points, clipped to the polygon,
    with every boundary edge recovered by midpoint insertion. Returns
    (points_2d, triangles, added_boundary_points) where triangles index
    into points_2d; the first len(boundary_2d) points are the boundary
    in order; recovered midpoints are appended and flagged."""
    boundary = [tuple(p) for p in boundary_2d]
    interior = [tuple(p) for p in interior_2d]
    nb = len(boundary)
    ring = list(range(nb))                       # polygon vertex indices in order (may grow)
    pts = boundary + interior
    extra = []
    for _ in range(max_rounds):
        tris = delaunay_2d(pts)
        poly = [pts[i] for i in ring]
        tris = [t for t in tris if _inside_polygon(*((sum(pts[i][0] for i in t) / 3, sum(pts[i][1] for i in t) / 3)), poly)]
        present = {tuple(sorted((t[k], t[(k + 1) % 3]))) for t in tris for k in range(3)}
        missing = [(ring[i], ring[(i + 1) % len(ring)]) for i in range(len(ring))
                   if tuple(sorted((ring[i], ring[(i + 1) % len(ring)]))) not in present]
        if not missing:
            return pts, tris, extra, ring
        # split every missing boundary edge at its midpoint (the midpoint lies ON the boundary)
        new_ring = []
        for i in range(len(ring)):
            a, b = ring[i], ring[(i + 1) % len(ring)]
            new_ring.append(a)
            if (a, b) in missing:
                m = ((pts[a][0] + pts[b][0]) / 2, (pts[a][1] + pts[b][1]) / 2)
                pts.append(m); extra.append((len(pts) - 1, a, b)); new_ring.append(len(pts) - 1)
        ring = new_ring
    raise common.JobError("constrained triangulation could not recover the boundary in %d rounds" % max_rounds)


def crossing_report(obj, master_pairs, master_centres):
    """The corrected instrument, all three figures side by side."""
    import bmesh
    from mathutils.bvhtree import BVHTree

    bm = hf._bm(obj)
    tree = BVHTree.FromBMesh(bm)
    raw = tree.overlap(tree)
    shared, distinct = 0, set()
    for a, b in raw:
        if a == b:
            continue
        fa, fb = bm.faces[a], bm.faces[b]
        if set(fa.verts) & set(fb.verts):
            shared += 1
        else:
            distinct.add((min(a, b), max(a, b)))
    centres = {i: tuple(bm.faces[i].calc_center_median()) for p in distinct for i in p}
    bm.free()
    pairs = sorted(distinct)
    added, inherited = lr.added_pairs(pairs, centres, master_pairs, master_centres)
    return {"raw_overlap_total": len(raw), "folded_neighbour_pairs_sharing_vertex_or_edge": shared,
            "unique_nonadjacent_crossings": len(pairs),
            "added_by_location": [{"faces": [a, b], "centre_m": [round(float(x), 4) for x in
                                   ((np.array(centres[a]) + np.array(centres[b])) / 2)], "nearest_master_mm": d} for a, b, d in added],
            "inherited_by_location": len(inherited)}, pairs, centres


def run_pendant_patch(job: dict) -> dict:
    import bmesh
    import bpy
    from mathutils import Vector
    from blender_scripts.authoring import stage_report
    from factory.qa import writerprovenance

    owner = assert_inherited_transaction("lord_z micro_patch")
    started = time.time()
    operation = str(job.get("operation_id") or "unset")
    out_dir = Path(job["staging"]) / "stage-patch"
    out_dir.mkdir(parents=True, exist_ok=True)
    problems, boards, timeline = [], {}, []

    def mark(what):
        timeline.append({"t_s": round(time.time() - started, 1), "step": what})

    source = Path(job["repair_input_blend"])
    source_sha, _ = common.sha256_file(source)
    if job.get("repair_input_sha256") and job["repair_input_sha256"] != source_sha:
        raise common.JobError("input sha mismatch")
    if job.get("expected_input_sha256") and job["expected_input_sha256"] != source_sha:
        raise common.JobError("input is not the ruled candidate: %s" % source_sha)
    snapshots = common.require_snapshots(job)
    glb = next((s for s in snapshots if "model.glb" in str(s.path)), None)
    glb_sha, _ = common.sha256_file(Path(glb.path))
    contract = retopo_head.load_contract(job["repo_root"])
    offset = np.array(contract["interfaces"]["frame"]["candidate_to_master_offset_m"], dtype=np.float64)
    with bpy.data.libraries.load(str(source), link=False) as (src, dst):
        dst.objects = [n for n in src.objects if n in ("af_master", "af_candidate")]
    loaded = {o.name: o for o in dst.objects if o is not None}
    for o in loaded.values():
        bpy.context.scene.collection.objects.link(o)
    bpy.context.view_layer.update()
    master = loaded["af_master"]; cand = loaded["af_candidate"]
    rig = fast_preview.candidate_armature(job["candidate"]["path"])
    segments = t4_donor.bone_segments(rig)
    master_tree = hf._tree(master)
    mpairs, mcen = hf.overlap_pairs(master)
    before_report, cpairs, ccen = crossing_report(cand, mpairs, mcen)
    target_faces = tuple(int(x) for x in job.get("target_faces", [31948, 32186]))
    if not any(set(p) == set(target_faces) for p in cpairs):
        raise common.JobError("faces %s are not a crossing on this candidate; refusing to patch" % (target_faces,))
    before_keys = {tuple(np.round(((np.array(ccen[a]) + np.array(ccen[b])) / 2), 4)) for a, b in cpairs}
    mark("before: %s" % json.dumps({k: v for k, v in before_report.items() if k != "added_by_location"}))

    # cameras fixed BEFORE any edit, reused after
    centre_before = (np.array(ccen[target_faces[0]]) + np.array(ccen[target_faces[1]])) / 2
    pend_cam = hf._place_camera("pendant", tuple(centre_before), (0.0, -1.0, 0.1), 0.09, focal=85.0)
    full = fast_preview.frame_cameras(cand, segments, offset)
    full = {k: v for k, v in full.items() if k in ("front", "three-quarter-front-left", "jewellery")}

    def shoot(tag):
        for treatment in ("clay", "textured", "wireframe"):
            engine = "textured" if treatment == "textured" else "clay"
            render_common.configure_scene(treatment=engine, resolution=render_common.BOARD_RESOLUTION)
            extra = (render_common.wireframe_modifier() if treatment == "wireframe" else [])
            for vname, cam in {"pendant": pend_cam, **full}.items():
                for subject, obj, t in (("candidate", cand, "candidate"), ("meshy-target", master, "target")):
                    image = out_dir / f"{tag}-{t}-{vname}-{treatment}-{operation}.png"
                    boards[f"{tag}|{t}|{vname}|{treatment}"] = {
                        "path": str(image), "subject": subject, "treatment": treatment,
                        "block": render_common.render_to(image, cam, treatment=engine, allow_list=[obj.name], subject=subject,
                                                         tile="whole-character", subject_of={obj.name: subject})}
            for o, mod in extra:
                o.modifiers.remove(mod)
    shoot("before")
    mark("before boards")

    # ---- the patch ------------------------------------------------------------
    bm = hf._bm(cand)
    vid = bm.verts.layers.int.new("af_vid")
    for v in bm.verts:
        v[vid] = v.index
    uv_layer = bm.loops.layers.uv.active
    seeds = [bm.faces[i] for i in target_faces]
    patch = set(seeds)
    rings_used = 0
    loops = None
    max_rings = int(job.get("rings", MAX_RINGS))
    for rings_used in range(1, max_rings + 1):
        grown = set(patch)
        for f in list(patch):
            for v in f.verts:
                grown |= set(v.link_faces)
        patch = grown
        # boundary of the patch
        edges = {}
        for f in patch:
            for e in f.edges:
                edges[e] = edges.get(e, 0) + 1
        boundary_edges = [e for e, k in edges.items() if k == 1]
        # a clean closed boundary = as many boundary vertices as boundary
        # edges and no vertex on more than two boundary edges (the walk
        # used before mis-counted rings 1 and 2 as two loops -- corrected
        # 2026-09-20, see pendant-micro-patch-f7b)
        bverts = {}
        for e in boundary_edges:
            for v in e.verts:
                bverts[v] = bverts.get(v, 0) + 1
        pinches = sum(1 for k in bverts.values() if k > 2)
        nloops = 1 if (len(bverts) == len(boundary_edges) and pinches == 0 and boundary_edges) else 2
        interior_verts = {v for f in patch for v in f.verts} - set(bverts)
        if nloops == 1 and rings_used >= int(job.get("min_rings", 1)):
            break
    if nloops != 1:
        problems.append("patch boundary is %d loops after %d rings; refusing" % (nloops, rings_used))
    patch_faces = sorted(f.index for f in patch)
    boundary_verts = list({v for e in boundary_edges for v in e.verts})
    material_index = seeds[0].material_index
    # ordered boundary loop: walk the boundary edges as an UNDIRECTED cycle
    # (every boundary vertex has exactly two boundary edges on a simple
    # loop), then take the winding from the outside faces by MAJORITY --
    # a decimated fold has flipped neighbours, and chaining the outside
    # faces' own directions covered 4 of 9 vertices (first ring-1 run)
    adj = {}
    for e in boundary_edges:
        a, b = e.verts
        adj.setdefault(a, []).append(b); adj.setdefault(b, []).append(a)
    start = boundary_verts[0]
    ring = [start]; prev = None; cur = start
    while True:
        nxts = [v for v in adj.get(cur, []) if v is not prev]
        if not nxts:
            break
        nxt = nxts[0]
        if nxt is start:
            break
        ring.append(nxt); prev, cur = cur, nxt
        if len(ring) > len(boundary_verts) + 1:
            break
    ring_ok = len(ring) == len(boundary_verts)
    if not ring_ok:
        problems.append("boundary walk covered %d of %d vertices" % (len(ring), len(boundary_verts)))
    # majority vote: how many outside faces walk the ring edges in ring order?
    same, opposite = 0, 0
    for i in range(len(ring)):
        a, b = ring[i], ring[(i + 1) % len(ring)]
        e = bm.edges.get((a, b))
        if e is None:
            continue
        outer = next((f for f in e.link_faces if f not in patch), None)
        if outer is None:
            continue
        loop = next(l for l in outer.loops if l.edge == e)
        if loop.vert is a and loop.link_loop_next.vert is b:
            same += 1
        else:
            opposite += 1
    # `ring` must run the way the OUTSIDE faces walk it, so the patch (built opposite) faces outward
    if opposite > same:
        ring = [ring[0]] + ring[:0:-1]
    winding_vote = {"outside_faces_walking_ring_order": same, "opposite": opposite, "ring_reversed_to_match_majority": opposite > same}
    # uvs of boundary vertices from surviving outside loops
    boundary_uv = {}
    if uv_layer is not None:
        for v in boundary_verts:
            for l in v.link_loops:
                if l.face not in patch:
                    boundary_uv[v] = l[uv_layer].uv.copy(); break
    pin = {v[vid]: tuple(v.co) for v in boundary_verts}
    interior_ids = sorted(v[vid] for v in interior_verts)
    patch_report = {"seed_faces": list(target_faces), "rings": rings_used, "patch_faces": len(patch_faces),
                    "boundary_vertices": len(boundary_verts), "boundary_loops": nloops, "interior_vertices": len(interior_ids),
                    "interior_vertex_ids": interior_ids, "winding_walk_complete": ring_ok, "winding_vote": winding_vote}
    structured = bool(job.get("structured"))
    if structured and not problems:
        exp_faces, exp_boundary = int(job.get("expected_patch_faces", 94)), int(job.get("expected_boundary_edges", 30))
        if len(patch_faces) != exp_faces or len(boundary_edges) != exp_boundary:
            problems.append("patch domain is %d faces / %d boundary edges, not the ruled %d / %d"
                            % (len(patch_faces), len(boundary_edges), exp_faces, exp_boundary))
    if structured and not problems:
        report_s = structured_rebuild(bm, patch, ring, boundary_uv, uv_layer, vid, master, master_tree, material_index)
        patch_report.update(report_s)
    elif not problems:
        # delete interior faces (and the interior vertices they own)
        bmesh.ops.delete(bm, geom=list(patch), context="FACES")
        bm.verts.ensure_lookup_table(); bm.edges.ensure_lookup_table(); bm.faces.ensure_lookup_table()
        # centre on the intact master
        centroid = sum((v.co for v in ring), Vector()) / len(ring)
        loc, _n, _i, d = master_tree.find_nearest(centroid, 0.02)
        centre_co = loc if loc is not None else centroid
        centre = bm.verts.new(centre_co)
        centre[vid] = -1
        new_faces = []
        for k in range(len(ring)):
            a, b = ring[k], ring[(k + 1) % len(ring)]
            try:
                f = bm.faces.new([b, a, centre])     # opposite to the outside walk a -> b
                f.material_index = material_index
                new_faces.append(f)
            except ValueError:
                pass
        if uv_layer is not None and boundary_uv:
            cuv = sum((boundary_uv[v] for v in ring if v in boundary_uv), Vector((0.0, 0.0))) / max(1, sum(1 for v in ring if v in boundary_uv))
            for f in new_faces:
                for l in f.loops:
                    l[uv_layer].uv = cuv if l.vert is centre else boundary_uv.get(l.vert, cuv)
        bm.verts.ensure_lookup_table(); bm.edges.ensure_lookup_table(); bm.faces.ensure_lookup_table()
        bm.verts.index_update(); bm.edges.index_update(); bm.faces.index_update()
        patch_report.update({"new_faces": len(new_faces), "centre_on_master_m": [round(float(x), 5) for x in centre_co],
                             "centre_to_master_mm": round(float(d) * 1000, 4) if loc is not None else None,
                             "fan_triangle_quality": {"min_angle_deg": round(min(
                                 (min(np.degrees(a) for a in _angles(f)) for f in new_faces), default=0.0), 2)}})
    hf._write(bm, cand)
    mark("patch built: %s" % json.dumps({k: v for k, v in patch_report.items() if k != "interior_vertex_ids"}))

    # ---- proofs ------------------------------------------------------------------------
    bm = hf._bm(cand)
    vid = bm.verts.layers.int.get("af_vid")
    outside_after = {v[vid]: tuple(v.co) for v in bm.verts if v[vid] >= 0 and v[vid] not in set(interior_ids)}
    bm.free()
    # outside = every original vertex that was not an interior patch vertex; the boundary is included and must be exact
    bm0 = None
    # rebuild the "before" outside set from the saved input for an independent hash
    with bpy.data.libraries.load(str(source), link=False) as (src, dst):
        dst.objects = ["af_candidate"]
    orig = dst.objects[0]
    me0 = orig.data
    n0 = len(me0.vertices)
    co0 = np.empty(n0 * 3); me0.vertices.foreach_get("co", co0); co0 = co0.reshape(-1, 3)
    keep_ids = np.array([i for i in range(n0) if i not in set(interior_ids)], dtype=np.int64)
    before_hash = hashlib.sha256(np.round(co0[keep_ids], 7).tobytes()).hexdigest()
    after_ids = np.array(sorted(outside_after), dtype=np.int64)
    same_ids = bool(np.array_equal(after_ids, keep_ids))
    after_co = np.array([outside_after[i] for i in after_ids]) if len(after_ids) else np.zeros((0, 3))
    after_hash = hashlib.sha256(np.round(after_co, 7).tobytes()).hexdigest()
    max_delta = float(np.abs(after_co - co0[after_ids]).max()) if same_ids and len(after_ids) else float("nan")
    boundary_exact = all(np.allclose(outside_after.get(i, (9, 9, 9)), pin[i], atol=1e-9) for i in pin)
    bpy.data.objects.remove(orig, do_unlink=True)
    freeze = {"outside_vertices": int(len(keep_ids)), "same_vertex_identity": same_ids, "hash_before": before_hash,
              "hash_after": after_hash, "unchanged": same_ids and before_hash == after_hash,
              "max_delta_outside_mm": round(max_delta * 1000, 6) if same_ids else None, "boundary_pinned_exactly": boundary_exact}
    if not freeze["unchanged"] or not boundary_exact:
        problems.append("outside vertices or the pinned boundary changed")

    after_report, apairs, acen = crossing_report(cand, mpairs, mcen)
    after_keys = {tuple(np.round(((np.array(acen[a]) + np.array(acen[b])) / 2), 4)) for a, b in apairs}
    new_elsewhere = [k for k in after_keys if k not in before_keys and float(np.linalg.norm(np.array(k) - centre_before)) > 0.02]
    checks = hf.mesh_checks(cand)
    share, chk = lr.needle_share(cand)
    if after_report["added_by_location"]:
        problems.append("%d added crossings remain" % len(after_report["added_by_location"]))
    if new_elsewhere:
        problems.append("%d new crossings appeared elsewhere" % len(new_elsewhere))
    if after_report["inherited_by_location"] > before_report["inherited_by_location"]:
        problems.append("inherited crossings increased")
    if checks["disconnected_shards"]["components"] != 1 or checks["open_borders"]["boundary_edges"] or checks["non_manifold"]["edges"]:
        problems.append("topology: %s" % json.dumps(checks))
    if len(cand.data.loop_triangles) > CEILING:
        problems.append("over the ceiling")
    if share >= NEEDLE_LIMIT:
        problems.append("needles %.4f" % share)
    mark("after: %s" % json.dumps({k: v for k, v in after_report.items() if k != "added_by_location"}))
    shoot("after")
    mark("after boards")

    blend = Path(job["staging"]) / "candidate.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend), copy=False, compress=True)
    report_path = stage_report.write_stage_report(blend, "lord_z micro_patch", extra={"operation_id": operation, "verdict": "REFUSED" if problems else "PATCHED"})
    blend_sha, blend_bytes = common.sha256_file(blend)
    receipt = {
        "schema": RECEIPT_SCHEMA, "action": "pendant-patch", "route": "MANUAL_MICRO_RETOPOLOGY_PATCH",
        "instrument": INSTRUMENT, "instrument_version": INSTRUMENT_VERSION,
        "operation_id": operation, "avatar_id": job.get("avatar_id"),
        "blender_version": common.blender_version(), "transaction_owner_sha256": owner,
        "writer_provenance": writerprovenance.survey(job["repo_root"]),
        "input": {"blend": str(source), "sha256": source_sha, "from_operation": source.parent.name},
        "appearance_authority": {"path": str(glb.path), "sha256": glb_sha},
        "instrument_definition": ("self-intersection = deduplicated crossing between two NON-ADJACENT faces; vertex/edge-sharing pairs are "
                                  "folded-neighbour diagnostics (reported, not gated); raw BVH totals reported, not gated; comparison "
                                  "to the master by location attribution (6 mm)"),
        "master_unique_crossings": len(mpairs),
        "before": before_report, "patch": patch_report, "freeze_proof": freeze, "after": after_report,
        "new_crossings_elsewhere": new_elsewhere,
        "topology": checks, "needle_share": share, "triangles": len(cand.data.loop_triangles),
        "materials": [m.name for m in cand.data.materials], "ceiling": CEILING, "reserve_untouched": RESERVE,
        "boards": boards,
        "candidate_blend": {"path": str(blend), "sha256": blend_sha, "bytes": blend_bytes, "stage_report": str(report_path)},
        "timeline": timeline, "problems": problems,
        "verdict": "REFUSED" if problems else "PENDANT_PATCHED",
        "approves": "NOTHING. Gary reviews the boards.",
        "seconds": round(time.time() - started, 3), "wrote_blend": True, "mutated_sources": False,
    }
    common.write_json_lf(job["receipt"], receipt, exclusive=True)
    return receipt


def structured_rebuild(bm, patch, ring, boundary_uv, uv_layer, vid, master, master_tree, material_index,
                       spacing=None, margin=None):
    """Delete the patch faces, sample the master inside the boundary,
    triangulate with a constrained local Delaunay, orient from the
    neighbours, interpolate UVs from the master's own UV layer."""
    import bmesh
    from mathutils import Vector
    from mathutils.geometry import barycentric_transform

    # local frame from the boundary ring: origin = centroid, normal = outward mean of the patch faces
    ring_co = np.array([tuple(v.co) for v in ring])
    origin = ring_co.mean(axis=0)
    normal = np.zeros(3)
    for f in patch:
        normal += np.array(tuple(f.normal)) * f.calc_area()
    normal /= max(np.linalg.norm(normal), 1e-12)
    # in-plane axes
    ref = np.array([0.0, 0.0, 1.0]) if abs(normal[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(normal, ref); u /= np.linalg.norm(u); w = np.cross(normal, u)

    def to2d(p):
        d = np.asarray(p) - origin
        return (float(d @ u), float(d @ w))
    boundary_2d = [to2d(v.co) for v in ring]
    # the outside faces walk a->b along `ring` order; in 2D, is that CW or CCW?
    area2 = sum(boundary_2d[i][0] * boundary_2d[(i + 1) % len(ring)][1] - boundary_2d[(i + 1) % len(ring)][0] * boundary_2d[i][1]
                for i in range(len(ring)))
    ring_is_ccw = area2 > 0
    # interior samples: regular grid, inside the polygon, away from the boundary.
    # `spacing`/`margin` default to the module constants (the ruled pendant-patch
    # values); pendant_reconstruct passes a budgeted spacing instead.
    spacing = STRUCTURED_SPACING_M if spacing is None else float(spacing)
    margin = STRUCTURED_MARGIN_M if margin is None else float(margin)
    xs = [p[0] for p in boundary_2d]; ys = [p[1] for p in boundary_2d]
    interior_2d = []
    x = min(xs)
    row = 0
    while x <= max(xs):
        y = min(ys) + (spacing / 2 if row % 2 else 0.0)
        while y <= max(ys):
            if _inside_polygon(x, y, boundary_2d) and _dist_to_polygon(x, y, boundary_2d) >= margin:
                interior_2d.append((x, y))
            y += spacing
        x += spacing * 0.866
        row += 1
    pts2d, tris, extra, ring_idx = constrained_patch_triangulation(boundary_2d, interior_2d)
    # lift: interior points -> the master's FRONT surface along the patch normal
    me_m = master.data
    uv_m = me_m.uv_layers.active
    def lift(p2):
        p3 = origin + u * p2[0] + w * p2[1]
        start = Vector(p3 + normal * 0.03)
        hit = master_tree.ray_cast(start, Vector(-normal), 0.06)
        if hit[0] is None:
            loc, _n, idx, _d = master_tree.find_nearest(Vector(p3), 0.02)
            if loc is None:
                raise common.JobError("interior sample found no master surface")
            return loc, idx
        return hit[0], hit[2]
    def master_uv(loc, idx):
        poly = me_m.polygons[idx]
        vs = [me_m.vertices[i].co for i in poly.vertices]
        uvs = [uv_m.data[l].uv for l in poly.loop_indices]
        if len(vs) != 3:
            return uvs[0].copy()
        out = barycentric_transform(loc, vs[0], vs[1], vs[2], Vector((uvs[0].x, uvs[0].y, 0.0)),
                                    Vector((uvs[1].x, uvs[1].y, 0.0)), Vector((uvs[2].x, uvs[2].y, 0.0)))
        return Vector((out.x, out.y))
    # delete the patch
    bmesh.ops.delete(bm, geom=list(patch), context="FACES")
    bm.verts.ensure_lookup_table(); bm.edges.ensure_lookup_table(); bm.faces.ensure_lookup_table()
    # vertices: boundary in order (existing), recovered midpoints (new, ON the boundary -- they split a boundary edge,
    # which would change the outside faces; refuse if any were needed), interior (new, on the master)
    if extra:
        raise common.JobError("boundary recovery needed %d midpoints; the boundary must stay exact" % len(extra))
    verts = list(ring)
    new_uv = {}
    for p2 in pts2d[len(ring):]:
        loc, idx = lift(p2)
        v = bm.verts.new(loc); v[vid] = -1
        verts.append(v)
        new_uv[v] = master_uv(loc, idx) if uv_m is not None else None
    faces = []
    for a, b, c in tris:
        order = (a, b, c) if ring_is_ccw else (a, c, b)
        # the outside faces walk the boundary a->b in ring order; the patch must walk it b->a,
        # i.e. the patch's boundary traversal must run OPPOSITE to ring order
        try:
            f = bm.faces.new([verts[i] for i in order])
        except ValueError:
            continue
        f.material_index = material_index
        faces.append(f)
    # check the winding against one boundary edge and flip all if needed
    flip = False
    for f in faces:
        vs = list(f.verts)
        for k in range(3):
            a, b = vs[k], vs[(k + 1) % 3]
            if a in ring and b in ring:
                ia, ib = ring.index(a), ring.index(b)
                if (ia + 1) % len(ring) == ib:      # traverses a->b like the outside: wrong
                    flip = True
                elif (ib + 1) % len(ring) == ia:
                    flip = False
                else:
                    continue
                break
        else:
            continue
        break
    if flip:
        bmesh.ops.reverse_faces(bm, faces=faces)
    if uv_layer is not None:
        for f in faces:
            for l in f.loops:
                if l.vert in new_uv and new_uv[l.vert] is not None:
                    l[uv_layer].uv = new_uv[l.vert]
                elif l.vert in boundary_uv:
                    l[uv_layer].uv = boundary_uv[l.vert]
    bm.verts.ensure_lookup_table(); bm.edges.ensure_lookup_table(); bm.faces.ensure_lookup_table()
    bm.verts.index_update(); bm.edges.index_update(); bm.faces.index_update()
    angles = [min(_angles(f)) for f in faces]
    return {"method": "structured: constrained local Delaunay over master-sampled interior points",
            "interior_points": len(pts2d) - len(ring), "spacing_m": spacing, "margin_m": margin, "new_faces": len(faces),
            "flipped_to_match_neighbours": flip, "min_triangle_angle_deg": round(float(np.degrees(min(angles))), 2) if angles else None,
            "boundary_midpoints_needed": len(extra)}


def _angles(face):
    vs = [v.co for v in face.verts]
    out = []
    for i in range(3):
        a, b, c = vs[i], vs[(i + 1) % 3], vs[(i + 2) % 3]
        u, w = (b - a), (c - a)
        cosang = u.dot(w) / max(u.length * w.length, 1e-12)
        out.append(float(np.arccos(np.clip(cosang, -1.0, 1.0))))
    return out
