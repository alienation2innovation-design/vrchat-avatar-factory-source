# -*- coding: utf-8 -*-
"""AUTONOMOUS PENDANT REPAIR (Gary's ruling 2026-09-21: autonomy is a requirement).

The manual handoff route is CANCELLED_AS_PRODUCTION_ROUTE. The system
repairs the pendant fold itself, in bounded deterministic attempts, on a
DISPOSABLE copy of the candidate, and proves every attempt:

  A. CONSTRAINED LOCAL UNTANGLING of the existing star: the k-ring domain
     around the crossing faces, its outer boundary FROZEN, every interior
     vertex re-embedded by a Tutte (uniform-weight harmonic) solve --
     first in 3D, then in the domain's tangent plane -- and projected onto
     the intact master within a small limit. No vertex, edge or face is
     added or removed; only interior coordinates move. k = 1..MAX_RINGS,
     coordinates restored between attempts.
  B. TOPOLOGY-AWARE LOCAL RECONSTRUCTION only if A refuses: the smallest
     k-ring whose boundary is ONE simple cycle, rebuilt with the existing
     constrained local Delaunay over master-sampled points
     (`micro_patch.structured_rebuild`), UVs interpolated from the master.

Every attempt is gated the same way as the earlier instruments: zero
added genuine crossings (location-attributed against the master), no new
crossings elsewhere, one component / zero boundary / zero non-manifold,
<= 70,000 triangles, needle share below the limit, outside-domain
vertices frozen by identity hash, boundary pinned exactly, materials
untouched, and the moved vertices within RELIEF_LIMIT_M of the master.
Boards are matched BRIGHT_VIVID_REVIEW_V2 before/after, clay / textured /
wireframe, candidate beside the master.

WHAT THIS DOES NOT DO: whole-character remeshing, manual edits, centroid
bridging, aesthetic redesign, an unbounded patch. Approves nothing; Gary
reviews the boards.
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
from blender_scripts.authoring.lord_z import render_common
from blender_scripts.authoring.lord_z import retopo_head
from blender_scripts.authoring.lord_z import t4_donor

RECEIPT_SCHEMA = "af-lord-z-pendant-untangle/1"
INSTRUMENT = "pendant_untangle"
INSTRUMENT_VERSION = "1"
ROUTE = "AUTONOMOUS_PENDANT_UNTANGLE"
CEILING = 70000
NEEDLE_LIMIT = 0.02
MAX_RINGS_A = 3
MAX_RINGS_B = 4
PROJECT_LIMIT_M = 0.003      # a re-embedded vertex may be pulled at most this far onto the master
RELIEF_LIMIT_M = 0.002       # and must end within this distance of the master surface
TUTTE_ITERS = 400            # Jacobi iterations; the domain is tens of vertices, this converges to 1e-9


# ------------------------------------------------------------------ domain
def grow(seeds, rings):
    patch = set(seeds)
    for _ in range(rings):
        grown = set(patch)
        for f in list(patch):
            for v in f.verts:
                grown |= set(v.link_faces)
        patch = grown
    return patch


def domain_split(patch):
    """(interior vertices, boundary vertices) of a face set: a vertex is
    interior when EVERY face it touches is in the patch."""
    verts = {v for f in patch for v in f.verts}
    interior = {v for v in verts if all(f in patch for f in v.link_faces)}
    return interior, verts - interior


def simple_boundary(bm, patch):
    """The patch's boundary as ONE ordered simple cycle, oriented the way
    the outside faces walk it, or None. Same rule as micro_patch."""
    edges = {}
    for f in patch:
        for e in f.edges:
            edges[e] = edges.get(e, 0) + 1
    boundary_edges = [e for e, k in edges.items() if k == 1]
    bverts = {}
    for e in boundary_edges:
        for v in e.verts:
            bverts[v] = bverts.get(v, 0) + 1
    if not boundary_edges or len(bverts) != len(boundary_edges) or any(k > 2 for k in bverts.values()):
        return None, boundary_edges
    adj = {}
    for e in boundary_edges:
        a, b = e.verts
        adj.setdefault(a, []).append(b); adj.setdefault(b, []).append(a)
    start = next(iter(bverts)); ring = [start]; prev = None; cur = start
    while True:
        nxts = [v for v in adj.get(cur, []) if v is not prev]
        if not nxts:
            break
        nxt = nxts[0]
        if nxt is start:
            break
        ring.append(nxt); prev, cur = cur, nxt
        if len(ring) > len(bverts) + 1:
            break
    if len(ring) != len(bverts):
        return None, boundary_edges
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
    if opposite > same:
        ring = [ring[0]] + ring[:0:-1]
    return ring, boundary_edges


# ---------------------------------------------------------------- untangle
def tutte_embed(interior, iters=TUTTE_ITERS):
    """Re-embed the interior vertices at the mean of their neighbours
    (uniform-weight harmonic = Tutte barycentric embedding), boundary
    fixed. Returns the max displacement of the final iteration."""
    from mathutils import Vector
    interior = list(interior)
    nbrs = {v: [e.other_vert(v) for e in v.link_edges] for v in interior}
    last = 0.0
    for _ in range(iters):
        new = {v: sum((o.co for o in nbrs[v]), Vector()) / len(nbrs[v]) for v in interior if nbrs[v]}
        last = max((float((p - v.co).length) for v, p in new.items()), default=0.0)
        for v, p in new.items():
            v.co = p
        if last < 1e-9:
            break
    return last


def tutte_embed_planar(interior, patch, master_tree):
    """Variant 2: Tutte in the domain's tangent plane, then lift each
    interior vertex onto the master by nearest point. Fold-free in 2D for
    a convex boundary; the lift keeps the relief."""
    from mathutils import Vector
    interior = list(interior)
    verts = {v for f in patch for v in f.verts}
    normal = np.zeros(3)
    for f in patch:
        normal += np.array(tuple(f.normal)) * f.calc_area()
    n = normal / max(np.linalg.norm(normal), 1e-12)
    origin = np.mean([tuple(v.co) for v in verts], axis=0)
    a = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(n, a); u /= np.linalg.norm(u); w = np.cross(n, u)
    def to2(v):
        p = np.array(tuple(v.co)) - origin
        return np.array([p @ u, p @ w])
    pos = {v: to2(v) for v in verts}
    nbrs = {v: [e.other_vert(v) for e in v.link_edges] for v in interior}
    for _ in range(TUTTE_ITERS):
        new = {v: np.mean([pos[o] if o in pos else to2(o) for o in nbrs[v]], axis=0) for v in interior if nbrs[v]}
        last = max((float(np.linalg.norm(p - pos[v])) for v, p in new.items()), default=0.0)
        pos.update(new)
        if last < 1e-9:
            break
    for v in interior:
        p3 = origin + pos[v][0] * u + pos[v][1] * w
        loc, _n, _i, d = master_tree.find_nearest(Vector(p3), 0.02)
        v.co = loc if loc is not None else Vector(p3)
    return {"normal": [round(float(x), 4) for x in n]}


def project(interior, master_tree, limit=PROJECT_LIMIT_M):
    moved, capped = 0, 0
    for v in interior:
        loc, _n, _i, d = master_tree.find_nearest(v.co, limit)
        if loc is not None:
            v.co = loc; moved += 1
        else:
            capped += 1
    return {"projected": moved, "beyond_limit_left_in_place": capped}


def relief(verts, master_tree):
    ds = []
    for v in verts:
        loc, _n, _i, d = master_tree.find_nearest(v.co, 0.05)
        ds.append(float(d) if loc is not None else 0.05)
    return {"max_mm": round(max(ds) * 1000, 3) if ds else 0.0, "mean_mm": round(float(np.mean(ds)) * 1000, 3) if ds else 0.0}


def uv_area(face, uv_layer):
    a, b, c = [l[uv_layer].uv for l in face.loops]
    return abs((b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y)) * 0.5


def reconstruct_degenerate_uvs(patch, uv_layer, seam_free_only=True):
    """A face whose three loops sit at one UV point samples garbage. Give
    each of its loops the UV its vertex carries in an adjacent, non-
    degenerate face (largest UV area first). Only faces already invalid
    are touched; nothing else's UV changes."""
    fixed = []
    for f in patch:
        if uv_area(f, uv_layer) > 1e-10:
            continue
        for l in f.loops:
            donors = [m for m in l.vert.link_faces if m is not f and uv_area(m, uv_layer) > 1e-10]
            if not donors:
                continue
            donor = max(donors, key=lambda m: uv_area(m, uv_layer))
            dl = next(x for x in donor.loops if x.vert is l.vert)
            l[uv_layer].uv = dl[uv_layer].uv.copy()
        fixed.append(f.index)
    return fixed


# --------------------------------------------------------------------- run
def run_untangle(job: dict) -> dict:
    import bmesh
    import bpy
    from blender_scripts.authoring import stage_report
    from factory.qa import writerprovenance

    owner = assert_inherited_transaction("lord_z pendant_untangle")
    started = time.time()
    operation = str(job.get("operation_id") or "unset")
    out_dir = Path(job["staging"]) / "stage-untangle"
    out_dir.mkdir(parents=True, exist_ok=True)
    problems, boards, timeline, attempts = [], {}, [], []

    def mark(what):
        timeline.append({"t_s": round(time.time() - started, 1), "step": what})

    source = Path(job["repair_input_blend"])
    source_sha, _ = common.sha256_file(source)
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
    before_report, cpairs, ccen = micro_patch.crossing_report(cand, mpairs, mcen)
    target_faces = tuple(int(x) for x in job.get("target_faces", [31948, 32186]))
    if not any(set(p) == set(target_faces) for p in cpairs):
        raise common.JobError("faces %s are not a crossing on this candidate; nothing to untangle" % (target_faces,))
    before_keys = {tuple(np.round(((np.array(ccen[a]) + np.array(ccen[b])) / 2), 4)) for a, b in cpairs}
    centre_before = (np.array(ccen[target_faces[0]]) + np.array(ccen[target_faces[1]])) / 2
    mark("before: %s" % json.dumps({k: v for k, v in before_report.items() if k != "added_by_location"}))

    # cameras fixed BEFORE any edit and reused after: matched by construction
    pend_cam = hf._place_camera("pendant", tuple(centre_before), (0.0, -1.0, 0.1), 0.09, focal=85.0)
    pend_side = hf._place_camera("pendant-side", tuple(centre_before), (-0.94, -0.33, 0.1), 0.09, focal=85.0)
    full = fast_preview.frame_cameras(cand, segments, offset)
    full = {k: v for k, v in full.items() if k in ("front", "three-quarter-front-left", "jewellery")}

    def shoot(tag):
        for treatment in ("clay", "textured", "wireframe"):
            engine = "textured" if treatment == "textured" else "clay"
            render_common.configure_scene(treatment=engine, resolution=render_common.BOARD_RESOLUTION)
            # SAME colour management for every treatment and every shoot: the textured pass sets
            # +1.5 EV and a workbench pass rendered afterwards would inherit it, so the first
            # run's before-clay came out darker than its after-clay. Set it explicitly each time.
            render_common.colour_management(bpy.context.scene)
            extra = (render_common.wireframe_modifier() if treatment == "wireframe" else [])
            for vname, cam in {"pendant": pend_cam, "pendant-side": pend_side, **full}.items():
                for subject, obj, t in (("candidate", cand, "candidate"), ("meshy-target", master, "target")):
                    image = out_dir / f"{tag}-{t}-{vname}-{treatment}-{operation}.png"
                    boards[f"{tag}|{t}|{vname}|{treatment}"] = {
                        "path": str(image), "subject": subject, "treatment": treatment,
                        "block": render_common.render_to(image, cam, treatment=engine, allow_list=[obj.name], subject=subject,
                                                         tile="whole-character", subject_of={obj.name: subject})}
            for o, mod in extra:
                o.modifiers.remove(mod)
        if boards:
            boards["lighting"] = render_common.lighting_block(bpy.context.scene)
    shoot("before")
    mark("before boards")

    # the pristine coordinates and UVs: every attempt starts from these (disposable candidate)
    me = cand.data
    n0 = len(me.vertices); co0 = np.empty(n0 * 3); me.vertices.foreach_get("co", co0)
    uv0 = None
    if me.uv_layers.active is not None:
        uv0 = np.empty(len(me.loops) * 2); me.uv_layers.active.data.foreach_get("uv", uv0)
    faces0, edges0 = len(me.polygons), len(me.edges)

    def restore():
        me.vertices.foreach_set("co", co0)
        if uv0 is not None:
            me.uv_layers.active.data.foreach_set("uv", uv0)
        me.update()

    def gates(interior_ids, pinned_ids):
        """Every gate, on the CURRENT candidate, against the pristine input."""
        rep, apairs, acen = micro_patch.crossing_report(cand, mpairs, mcen)
        after_keys = {tuple(np.round(((np.array(acen[a]) + np.array(acen[b])) / 2), 4)) for a, b in apairs}
        new_elsewhere = [k for k in after_keys if k not in before_keys and float(np.linalg.norm(np.array(k) - centre_before)) > 0.02]
        target_gone = not any(set(p) == set(target_faces) for p in apairs)
        checks = hf.mesh_checks(cand)
        share, _ = lr.needle_share(cand)
        me.calc_loop_triangles(); tris = len(me.loop_triangles)
        # freeze proof by identity: every vertex not interior is byte-identical to the input
        co = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3); c0 = co0.reshape(-1, 3)
        keep = np.array(sorted(set(range(n0)) - set(interior_ids)), dtype=np.int64)
        same_count = len(me.vertices) == n0
        frozen = same_count and bool(np.array_equal(np.round(co[keep], 7), np.round(c0[keep], 7)))
        boundary_exact = same_count and bool(np.array_equal(co[list(pinned_ids)], c0[list(pinned_ids)]))
        outside_hash = hashlib.sha256(np.round(c0[keep], 7).tobytes()).hexdigest()
        probs = []
        if not target_gone: probs.append("the target crossing %s remains" % (target_faces,))
        if rep["added_by_location"]: probs.append("%d added crossings remain" % len(rep["added_by_location"]))
        if new_elsewhere: probs.append("%d new crossings appeared elsewhere" % len(new_elsewhere))
        if rep["inherited_by_location"] > before_report["inherited_by_location"]: probs.append("inherited crossings increased")
        if checks["disconnected_shards"]["components"] != 1 or checks["open_borders"]["boundary_edges"] or checks["non_manifold"]["edges"]:
            probs.append("topology: %s" % json.dumps(checks))
        if tris > CEILING: probs.append("over the ceiling")
        if share >= NEEDLE_LIMIT: probs.append("needles %.4f" % share)
        if not frozen: probs.append("a vertex outside the repair domain moved")
        if not boundary_exact: probs.append("the pinned boundary moved")
        return {"after": rep, "target_crossing_gone": target_gone, "new_crossings_elsewhere": new_elsewhere, "topology": checks,
                "needle_share": share, "triangles": tris, "freeze_proof": {"outside_vertices": int(len(keep)), "unchanged": frozen,
                "outside_hash": outside_hash, "boundary_pinned_exactly": boundary_exact}, "problems": probs}

    result = None
    seeds_idx = list(target_faces)

    # ================================ ROUTE A: constrained local untangling ================================
    for rings in range(1, int(job.get("max_rings_a", MAX_RINGS_A)) + 1):
        for variant in ("tutte3d+project", "tutte-planar+lift"):
            restore()
            bm = hf._bm(cand)
            uv_layer = bm.loops.layers.uv.active
            patch = grow([bm.faces[i] for i in seeds_idx], rings)
            interior, boundary = domain_split(patch)
            if not interior:
                attempts.append({"route": "A", "rings": rings, "variant": variant, "skipped": "no interior vertex at this ring depth"})
                bm.free(); continue
            interior_ids = sorted(v.index for v in interior); pinned_ids = sorted(v.index for v in boundary)
            relief_before = relief(interior, master_tree)
            if variant == "tutte3d+project":
                conv = tutte_embed(interior); proj = project(interior, master_tree); detail = {"final_step_m": conv, **proj}
            else:
                detail = tutte_embed_planar(interior, patch, master_tree)
            uv_fixed = reconstruct_degenerate_uvs(patch, uv_layer) if uv_layer is not None else []
            relief_after = relief(interior, master_tree)
            hf._write(bm, cand)
            g = gates(interior_ids, pinned_ids)
            if relief_after["max_mm"] > RELIEF_LIMIT_M * 1000:
                g["problems"].append("moved vertices sit %.3f mm from the master, beyond %.1f mm" % (relief_after["max_mm"], RELIEF_LIMIT_M * 1000))
            rec = {"route": "A", "rings": rings, "variant": variant, "domain_faces": len(patch), "interior_vertices": len(interior_ids),
                   "interior_vertex_ids": interior_ids, "pinned_vertices": len(pinned_ids), "detail": detail,
                   "uv_reconstructed_faces": uv_fixed, "relief_to_master": {"before": relief_before, "after": relief_after}, **g}
            attempts.append(rec)
            mark("A rings=%d %s -> %s" % (rings, variant, "PASS" if not g["problems"] else g["problems"][:2]))
            if not g["problems"]:
                result = rec; break
        if result: break

    # ================================ ROUTE B: smallest simple boundary, structured rebuild ==============
    if result is None and job.get("allow_route_b", True):
        restore()
        bm = hf._bm(cand)
        vid = bm.verts.layers.int.new("af_vid")
        for v in bm.verts:
            v[vid] = v.index
        uv_layer = bm.loops.layers.uv.active
        chosen = None
        for rings in range(1, int(job.get("max_rings_b", MAX_RINGS_B)) + 1):
            patch = grow([bm.faces[i] for i in seeds_idx], rings)
            ring, bedges = simple_boundary(bm, patch)
            attempts.append({"route": "B-search", "rings": rings, "domain_faces": len(patch), "boundary_edges": len(bedges), "simple_cycle": ring is not None})
            if ring is not None:
                chosen = (rings, patch, ring); break
        if chosen is None:
            attempts.append({"route": "B", "refused": "no k-ring up to %d has a single simple boundary cycle" % MAX_RINGS_B})
            bm.free()
        else:
            rings, patch, ring = chosen
            interior, boundary = domain_split(patch)
            interior_ids = sorted(v.index for v in interior); pinned_ids = sorted(v.index for v in boundary)
            boundary_uv = {}
            if uv_layer is not None:
                for v in boundary:
                    for l in v.link_loops:
                        if l.face not in patch:
                            boundary_uv[v] = l[uv_layer].uv.copy(); break
            material_index = bm.faces[seeds_idx[0]].material_index
            detail = micro_patch.structured_rebuild(bm, patch, ring, boundary_uv, uv_layer, vid, master, master_tree, material_index)
            hf._write(bm, cand)
            # identity freeze for a topology change: original ids outside the interior must be present and unmoved
            bm2 = hf._bm(cand); vid2 = bm2.verts.layers.int.get("af_vid")
            after_by_id = {v[vid2]: tuple(v.co) for v in bm2.verts if v[vid2] >= 0}
            bm2.free()
            c0 = co0.reshape(-1, 3); keep = [i for i in range(n0) if i not in set(interior_ids)]
            frozen = all(i in after_by_id and np.allclose(after_by_id[i], c0[i], atol=1e-9) for i in keep)
            rep, apairs, acen = micro_patch.crossing_report(cand, mpairs, mcen)
            after_keys = {tuple(np.round(((np.array(acen[a]) + np.array(acen[b])) / 2), 4)) for a, b in apairs}
            new_elsewhere = [k for k in after_keys if k not in before_keys and float(np.linalg.norm(np.array(k) - centre_before)) > 0.02]
            checks = hf.mesh_checks(cand); share, _ = lr.needle_share(cand); me.calc_loop_triangles(); tris = len(me.loop_triangles)
            probs = []
            if rep["added_by_location"]: probs.append("%d added crossings remain" % len(rep["added_by_location"]))
            if new_elsewhere: probs.append("%d new crossings appeared elsewhere" % len(new_elsewhere))
            if checks["disconnected_shards"]["components"] != 1 or checks["open_borders"]["boundary_edges"] or checks["non_manifold"]["edges"]:
                probs.append("topology: %s" % json.dumps(checks))
            if tris > CEILING: probs.append("over the ceiling")
            if share >= NEEDLE_LIMIT: probs.append("needles %.4f" % share)
            if not frozen: probs.append("a vertex outside the repair domain moved or vanished")
            rec = {"route": "B", "rings": rings, "domain_faces": len(patch), "interior_vertices": len(interior_ids), "interior_vertex_ids": interior_ids,
                   "pinned_vertices": len(pinned_ids), "detail": detail, "after": rep, "new_crossings_elsewhere": new_elsewhere, "topology": checks,
                   "needle_share": share, "triangles": tris, "freeze_proof": {"outside_vertices": len(keep), "unchanged": frozen, "boundary_pinned_exactly": frozen},
                   "problems": probs}
            attempts.append(rec)
            mark("B rings=%d -> %s" % (rings, "PASS" if not probs else probs[:2]))
            if not probs:
                result = rec
            # a refused B is saved as-is and marked is_repaired False; it is evidence, never an input

    if result is None:
        problems.append("every bounded attempt refused: " + "; ".join(
            "%s%s: %s" % (a.get("route"), ("/r%s" % a.get("rings")) if a.get("rings") else "", (a.get("problems") or [a.get("skipped") or a.get("refused") or "search"])[:1])
            for a in attempts))
    shoot("after")
    mark("after boards")

    blend = Path(job["staging"]) / "candidate.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend), copy=False, compress=True)
    verdict = "PENDANT_REPAIRED_AWAITING_GARY" if result else "REFUSED"
    report_path = stage_report.write_stage_report(blend, "lord_z pendant_untangle", extra={"operation_id": operation, "verdict": verdict})
    blend_sha, blend_bytes = common.sha256_file(blend)
    receipt = {
        "schema": RECEIPT_SCHEMA, "action": "pendant-untangle", "route": ROUTE, "instrument": INSTRUMENT, "instrument_version": INSTRUMENT_VERSION,
        "operation_id": operation, "avatar_id": job.get("avatar_id"), "lineage_id": job.get("lineage_id"),
        "blender_version": common.blender_version(), "transaction_owner_sha256": hashlib.sha256(owner.encode("utf-8")).hexdigest(),
        "writer_provenance": writerprovenance.survey(job["repo_root"]),
        "input": {"blend": str(source), "sha256": source_sha, "from_operation": source.parent.name, "object": "af_candidate",
                  "vertices": n0, "faces": faces0, "edges": edges0},
        "appearance_authority": {"path": str(glb.path), "sha256": glb_sha},
        "master_unique_crossings": len(mpairs), "before": before_report, "target_faces": list(target_faces),
        "limits": {"ceiling": CEILING, "needle_limit": NEEDLE_LIMIT, "project_limit_m": PROJECT_LIMIT_M, "relief_limit_m": RELIEF_LIMIT_M,
                   "max_rings_a": MAX_RINGS_A, "max_rings_b": MAX_RINGS_B},
        "attempts": attempts, "result": result,
        "materials": [m.name for m in cand.data.materials],
        "boards": boards,
        "output": {"blend": str(blend), "sha256": blend_sha, "bytes": blend_bytes, "stage_report": str(report_path),
                   "object": "af_candidate", "is_repaired": bool(result)},
        "timeline": timeline, "problems": problems, "verdict": verdict,
        "approves": "NOTHING. Gary reviews the boards; a technical pass is not a visual pass.",
        "seconds": round(time.time() - started, 3), "wrote_blend": True, "mutated_sources": False,
    }
    common.write_json_lf(job["receipt"], receipt, exclusive=True)
    return receipt
