# -*- coding: utf-8 -*-
"""LOCAL_INTERSECTION_REPAIR (Gary's ruling, 2026-09-20).

Input: the recipe-exact materialization of the weighted-decimation
attempt-2 candidate (a NEW reconstruction identity, never claimed
byte-identical to the unsaved lord-z-panels1-20260919T035403Z).

The contract, verbatim in code:
  * localize the added self-intersecting pairs (candidate pairs the
    intact master does not carry) into connected face ISLANDS;
  * render distinct-colour localization overlays plus full-character
    context;
  * repair ONLY those islands plus at most one transition ring, every
    other coordinate frozen and PROVEN unchanged by hash and max delta;
  * pin each island boundary; replace folded local faces with clean
    topology projected to the intact master;
  * no global decimate / remesh / smooth / reshape; materials, UV
    inventory, object identity and functional objects untouched;
  * any added triangles reclaimed inside the same island; ceiling
    70,000; reserve untouched;
  * at most TWO repair attempts in total.
Acceptance: 1 component, 0 boundary, 0 non-manifold, zero added pairs
relative to the master's recorded count, <= 70,000 triangles, needle
share < 2 %, no changed coordinates outside the islands, matched bright
target/candidate boards plus focused before/after per island.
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
from blender_scripts.authoring.lord_z import render_common
from blender_scripts.authoring.lord_z import retopo_head
from blender_scripts.authoring.lord_z import t4_donor

RECEIPT_SCHEMA = "af-lord-z-local-repair/1"
INSTRUMENT = "local_repair"
INSTRUMENT_VERSION = "1"
CEILING = 70000
NEEDLE_LIMIT = 0.02
INHERITED_RADIUS_M = 0.006      # a candidate pair this close to a master pair is the master's own
TRANSITION_RINGS = 1
MAX_ATTEMPTS = 2
PROJECT_LIMIT_M = 0.004
CONTEXT_VIEWS = ("front", "three-quarter-front-left", "back", "face", "jewellery", "cuff-wrist",
                 "cuff-upper-arm", "boot-rings", "hand-left", "hand-right")
PALETTE = [(0.95, 0.2, 0.2), (0.2, 0.9, 0.3), (0.25, 0.45, 1.0), (1.0, 0.85, 0.1), (0.95, 0.3, 0.95),
           (0.2, 0.95, 0.95), (1.0, 0.55, 0.1), (0.6, 0.3, 1.0), (0.5, 0.9, 0.6), (0.9, 0.6, 0.6)]


# ---------------------------------------------------------------------
# measurement
# ---------------------------------------------------------------------
def raw_overlap_count(obj):
    """The ORIGINAL control metric: len(BVHTree.overlap(self))."""
    return fast_preview.self_intersections(obj)


def unique_pairs(obj):
    """Unique non-adjacent overlapping face pairs with centres."""
    return hf.overlap_pairs(obj)


def added_pairs(cand_pairs, cand_centres, master_pairs, master_centres):
    """Candidate pairs not within INHERITED_RADIUS_M of any master pair."""
    mpts = np.array([(np.array(master_centres[a]) + np.array(master_centres[b])) / 2 for a, b in master_pairs]) if master_pairs else np.zeros((0, 3))
    added, inherited = [], []
    for a, b in cand_pairs:
        c = (np.array(cand_centres[a]) + np.array(cand_centres[b])) / 2
        d = float(np.linalg.norm(mpts - c, axis=1).min()) if len(mpts) else 1e9
        (inherited if d <= INHERITED_RADIUS_M else added).append((a, b, round(d * 1000, 2)))
    return added, inherited


def islands_of(bm, faces_idx):
    """Connected islands among the given face indices (edge adjacency)."""
    wanted = set(faces_idx)
    seen, islands = set(), []
    for fi in faces_idx:
        if fi in seen:
            continue
        stack, member = [bm.faces[fi]], []
        seen.add(fi)
        while stack:
            f = stack.pop(); member.append(f.index)
            for e in f.edges:
                for g in e.link_faces:
                    if g.index in wanted and g.index not in seen:
                        seen.add(g.index); stack.append(g)
        islands.append(sorted(member))
    islands.sort(key=len, reverse=True)
    return islands


def dilate(bm, faces_idx, rings):
    out = set(faces_idx)
    for _ in range(rings):
        nxt = set()
        for fi in out:
            for v in bm.faces[fi].verts:
                for g in v.link_faces:
                    nxt.add(g.index)
        out |= nxt
    return out


def frozen_state(obj, authorized_vids):
    """Coordinates of every vertex whose ORIGINAL id (vertex int layer
    `af_vid`, written at localization) is outside the authorised set,
    ordered by that id -- robust to index shifts from a refill."""
    bm = hf._bm(obj)
    layer = bm.verts.layers.int.get("af_vid")
    rows = sorted((v[layer], tuple(v.co)) for v in bm.verts if v[layer] >= 0 and v[layer] not in authorized_vids)
    bm.free()
    ids = np.array([r[0] for r in rows], dtype=np.int64)
    co = np.array([r[1] for r in rows], dtype=np.float64) if rows else np.zeros((0, 3))
    return hashlib.sha256(np.round(co, 7).tobytes()).hexdigest(), ids, co


def needle_share(obj):
    """fast_preview's needle criterion (smallest angle < NEEDLE_MIN_ANGLE_DEG),
    read from the mesh data -- reduction_checks also builds a depsgraph
    BVH, which fails on a library-loaded object after a sibling removal."""
    bm = hf._bm(obj)
    needles = counted = 0
    for face in bm.faces:
        pts = [v.co for v in face.verts]
        if len(pts) < 3:
            continue
        counted += 1
        smallest = 180.0
        for i in range(len(pts)):
            a = pts[(i - 1) % len(pts)] - pts[i]; b = pts[(i + 1) % len(pts)] - pts[i]
            if a.length <= 1e-12 or b.length <= 1e-12:
                smallest = 0.0; break
            smallest = min(smallest, float(np.degrees(a.angle(b))))
        if smallest < fast_preview.NEEDLE_MIN_ANGLE_DEG:
            needles += 1
    bm.free()
    share = needles / float(max(counted, 1))
    return share, {"needle_triangles": {"count": needles, "of": counted, "share": round(share, 5),
                                        "limit_share": fast_preview.NEEDLE_SHARE_LIMIT}}


# ---------------------------------------------------------------------
# repair
# ---------------------------------------------------------------------
def repair_relax(bm, island_faces, ring_faces, master_tree, iterations=4):
    """Attempt 1: Laplacian relax of the island's interior vertices (the
    ring's outer boundary pinned), each pass projected onto the master
    within PROJECT_LIMIT_M. Unfolds flipped collapse triangles without
    changing topology."""
    from mathutils import Vector

    region = set(island_faces) | set(ring_faces)
    verts = {v for fi in region for v in bm.faces[fi].verts}
    pinned = {v for v in verts if any(g.index not in region for g in v.link_faces)}
    movable = [v for v in verts if v not in pinned]
    for _ in range(iterations):
        new = {}
        for v in movable:
            nb = [e.other_vert(v) for e in v.link_edges]
            if nb:
                new[v] = v.co * 0.4 + (sum((o.co for o in nb), Vector()) / len(nb)) * 0.6
        for v, p in new.items():
            loc, _n, _i, d = master_tree.find_nearest(p, PROJECT_LIMIT_M)
            v.co = loc if loc is not None else p
    return {"method": "relax+project", "movable_vertices": len(movable), "pinned": len(pinned)}


def repair_refill(bm, island_faces, master_tree):
    """Attempt 2: delete the island's faces (ring kept), fill the hole
    with a beautified triangulation of its boundary, then project any
    interior vertex the fill introduces (it introduces none)."""
    import bmesh

    auth = bm.faces.layers.int.get("af_auth")
    faces = [bm.faces[fi] for fi in island_faces]
    island_set = set(faces)
    boundary_edges = set()
    for f in faces:
        for e in f.edges:
            if any(g not in island_set for g in e.link_faces) or len(e.link_faces) == 1:
                boundary_edges.add(e)
    before = len(faces)
    bmesh.ops.delete(bm, geom=faces, context="FACES")
    bm.faces.ensure_lookup_table(); bm.edges.ensure_lookup_table(); bm.verts.ensure_lookup_table()
    live = [e for e in boundary_edges if e.is_valid and len(e.link_faces) == 1]
    res = bmesh.ops.triangle_fill(bm, use_beauty=True, use_dissolve=False, edges=live)
    new_faces = [g for g in res.get("geom", []) if isinstance(g, bmesh.types.BMFace)]
    for f in new_faces:
        f[auth] = 1
    bm.verts.ensure_lookup_table(); bm.edges.ensure_lookup_table(); bm.faces.ensure_lookup_table()
    bm.verts.index_update(); bm.edges.index_update(); bm.faces.index_update()
    return {"method": "refill", "faces_before": before, "faces_after": len(new_faces),
            "boundary_edges": len(live)}, [f.index for f in new_faces if f.is_valid]


# ---------------------------------------------------------------------
# boards
# ---------------------------------------------------------------------
def overlay_boards(obj, islands, out_dir, operation, tag, cameras, boards):
    """Vertex-colour overlay: each island a distinct colour."""
    import bpy

    ov = obj.copy(); ov.data = obj.data.copy(); ov.name = "af_overlay_" + tag
    bpy.context.scene.collection.objects.link(ov)
    me = ov.data
    attr = me.color_attributes.new("af_islands", "FLOAT_COLOR", "CORNER")
    cols = np.empty((len(me.loops), 4)); cols[:] = (0.80, 0.80, 0.82, 1.0)
    loop_start = np.empty(len(me.polygons), dtype=np.int64); me.polygons.foreach_get("loop_start", loop_start)
    loop_total = np.empty(len(me.polygons), dtype=np.int64); me.polygons.foreach_get("loop_total", loop_total)
    for k, faces in enumerate(islands):
        c = PALETTE[k % len(PALETTE)]
        for fi in faces:
            for off in range(int(loop_total[fi])):
                cols[loop_start[fi] + off] = (c[0], c[1], c[2], 1.0)
    attr.data.foreach_set("color", cols.ravel())
    me.color_attributes.active_color = attr
    render_common.configure_scene(treatment="clay", resolution=render_common.BOARD_RESOLUTION)
    shading = bpy.context.scene.display.shading
    shading.color_type = "VERTEX"
    for vname, cam in cameras.items():
        image = out_dir / f"{tag}-{vname}-{operation}.png"
        boards[f"{tag}|{vname}"] = {"path": str(image), "subject": "candidate", "treatment": "island-overlay",
                                    "block": render_common.render_to(image, cam, treatment="clay", allow_list=[ov.name],
                                                                     subject="candidate", tile="whole-character",
                                                                     subject_of={ov.name: "candidate"})}
    shading.color_type = "SINGLE"
    bpy.data.objects.remove(ov, do_unlink=True)


def island_cameras(obj, islands, prefix):
    cams = {}
    for k, faces in enumerate(islands):
        pts = np.array([tuple(obj.data.polygons[fi].center) for fi in faces])
        centre = pts.mean(axis=0)
        normal = np.mean([tuple(obj.data.polygons[fi].normal) for fi in faces], axis=0)
        if np.linalg.norm(normal) < 1e-6:
            normal = np.array([0.0, -1.0, 0.0])
        normal = normal / np.linalg.norm(normal)
        size = max(0.06, float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0))) * 3.0)
        cams[f"island-{k:02d}"] = hf._place_camera(f"{prefix}-island-{k:02d}", tuple(centre), tuple(normal), size, focal=85.0)
    return cams


# ---------------------------------------------------------------------
# the stage
# ---------------------------------------------------------------------
def run_local_repair(job: dict) -> dict:
    import bmesh
    import bpy
    from blender_scripts.authoring import stage_report
    from factory.qa import writerprovenance

    owner = assert_inherited_transaction("lord_z local_repair")
    started = time.time()
    operation = str(job.get("operation_id") or "unset")
    out_dir = Path(job["staging"]) / "stage-repair"
    out_dir.mkdir(parents=True, exist_ok=True)
    timeline, problems, boards = [], [], {}

    def mark(what):
        timeline.append({"t_s": round(time.time() - started, 1), "step": what})

    source = Path(job["repair_input_blend"])
    source_sha, _ = common.sha256_file(source)
    if job.get("repair_input_sha256") and job["repair_input_sha256"] != source_sha:
        raise common.JobError("repair input sha mismatch: %s vs %s" % (source_sha, job["repair_input_sha256"]))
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

    # ---- controls on the input, re-measured -------------------------------
    raw_cand, raw_master = raw_overlap_count(cand), raw_overlap_count(master)
    cpairs, ccen = unique_pairs(cand); mpairs, mcen = unique_pairs(master)
    added, inherited = added_pairs(cpairs, ccen, mpairs, mcen)
    share0, checks0 = needle_share(cand)
    controls = {"triangles": len(cand.data.loop_triangles), "raw_overlap": {"candidate": raw_cand, "master": raw_master, "added": raw_cand - raw_master},
                "unique_nonadjacent_pairs": {"candidate": len(cpairs), "master": len(mpairs), "added_by_location": len(added), "inherited_by_location": len(inherited)},
                "needle_share": share0, "checks": checks0}
    mark("controls: raw %d/%d, unique %d/%d, added %d" % (raw_cand, raw_master, len(cpairs), len(mpairs), len(added)))

    # ---- localize -----------------------------------------------------------------
    bm = hf._bm(cand)
    involved = sorted({fi for a, b, _d in added for fi in (a, b)})
    islands = islands_of(bm, involved)
    island_report = []
    for k, faces in enumerate(islands):
        pts = np.array([tuple(bm.faces[fi].calc_center_median()) for fi in faces])
        ring = dilate(bm, faces, TRANSITION_RINGS) - set(faces)
        island_report.append({"island": k, "faces": len(faces), "transition_ring_faces": len(ring),
                              "centre_m": [round(float(x), 4) for x in pts.mean(axis=0)],
                              "extent_mm": round(float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0))) * 1000, 1),
                              "pairs": sum(1 for a, b, _d in added if a in set(faces) or b in set(faces))})
    bounded = all(r["faces"] <= 80 for r in island_report) and len(islands) <= 40
    mark("islands: %d (%s)" % (len(islands), [r["faces"] for r in island_report]))

    lo = np.array(cand.bound_box).min(axis=0); hi = np.array(cand.bound_box).max(axis=0)
    ctx_cams = {"front": hf._place_camera("ctx-front", tuple((lo + hi) / 2), (0.0, -1.0, 0.0), float((hi - lo).max()) * 1.05, focal=50.0),
                "back": hf._place_camera("ctx-back", tuple((lo + hi) / 2), (0.0, 1.0, 0.0), float((hi - lo).max()) * 1.05, focal=50.0)}
    isl_cams = island_cameras(cand, islands, "before")
    overlay_boards(cand, islands, out_dir, operation, "localize", {**ctx_cams, **isl_cams}, boards)
    hf._write(bm, cand)
    # before close-ups (clay + wireframe) per island
    for treatment in ("clay", "wireframe"):
        render_common.configure_scene(treatment="clay", resolution=render_common.BOARD_RESOLUTION)
        extra = (render_common.wireframe_modifier() if treatment == "wireframe" else [])
        for vname, cam in isl_cams.items():
            image = out_dir / f"before-{vname}-{treatment}-{operation}.png"
            boards[f"before|{vname}|{treatment}"] = {"path": str(image), "subject": "candidate", "treatment": treatment,
                                                    "block": render_common.render_to(image, cam, treatment="clay", allow_list=[cand.name],
                                                                                     subject="candidate", tile="body", subject_of={cand.name: "candidate"})}
        for o, mod in extra:
            o.modifiers.remove(mod)
    mark("localization boards rendered")

    if not bounded:
        problems.append("islands are not bounded: %d islands, largest %d faces" % (len(islands), max((r["faces"] for r in island_report), default=0)))

    attempts = []
    bm = hf._bm(cand)
    authorized_faces = set()
    for faces in islands:
        authorized_faces |= dilate(bm, faces, TRANSITION_RINGS)
    auth = bm.faces.layers.int.new("af_auth")
    for f in bm.faces:
        f[auth] = 1 if f.index in authorized_faces else 0
    vid = bm.verts.layers.int.new("af_vid")
    for v in bm.verts:
        v[vid] = v.index
    authorized_verts = {v.index for fi in authorized_faces for v in bm.faces[fi].verts}
    hf._write(bm, cand)
    frozen_hash_before, ids_before, co_before = frozen_state(cand, authorized_verts)

    final_added = len(added)
    if bounded:
        for attempt in range(1, MAX_ATTEMPTS + 1):
            bm = hf._bm(cand)
            # current islands (recomputed each attempt from the live added pairs)
            cpairs, ccen = unique_pairs(cand)
            added, _inh = added_pairs(cpairs, ccen, mpairs, mcen)
            involved = sorted({fi for a, b, _d in added for fi in (a, b)})
            live_islands = islands_of(bm, involved) if involved else []
            log = {"attempt": attempt, "added_before": len(added), "islands": len(live_islands), "per_island": []}
            for faces in live_islands:
                fset = set(faces)
                # every face touched must lie inside the authorised set
                ring = dilate(bm, faces, TRANSITION_RINGS) - fset
                auth = bm.faces.layers.int.get("af_auth")
                if not all(bm.faces[fi][auth] == 1 for fi in (fset | ring)):
                    log["per_island"].append({"faces": len(faces), "skipped": "would touch faces outside the authorised islands"})
                    continue
                if attempt == 1:
                    log["per_island"].append({"faces": len(faces), **repair_relax(bm, faces, ring, master_tree)})
                else:
                    rep, new_faces = repair_refill(bm, faces, master_tree)
                    log["per_island"].append({"faces": len(faces), **rep})
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
            hf._write(bm, cand)
            cpairs, ccen = unique_pairs(cand)
            added, _inh = added_pairs(cpairs, ccen, mpairs, mcen)
            log["added_after"] = len(added); log["raw_after"] = raw_overlap_count(cand)
            log["triangles_after"] = len(cand.data.loop_triangles)
            attempts.append(log)
            mark("attempt %d: added %d -> %d" % (attempt, log["added_before"], log["added_after"]))
            final_added = len(added)
            if final_added == 0:
                break

    # ---- freeze proof + acceptance ----------------------------------------------------
    frozen_hash_after, ids_after, co_after = frozen_state(cand, authorized_verts)
    same_ids = len(ids_before) == len(ids_after) and bool(np.array_equal(ids_before, ids_after))
    delta_outside = float(np.abs(co_after - co_before).max()) if same_ids and len(co_before) else float("nan")
    freeze = {"authorized_faces": len(authorized_faces), "authorized_vertices": len(authorized_verts),
              "frozen_vertices": int(len(ids_before)), "same_vertex_set": same_ids,
              "hash_before": frozen_hash_before, "hash_after": frozen_hash_after, "unchanged": frozen_hash_before == frozen_hash_after,
              "max_delta_outside_mm": round(delta_outside * 1000, 6) if same_ids else None}
    if not freeze["unchanged"]:
        problems.append("coordinates outside the authorised islands changed (max %.6f mm)" % (delta_outside * 1000))
    checks = hf.mesh_checks(cand)
    share, chk = needle_share(cand)
    raw_final = raw_overlap_count(cand)
    if checks["disconnected_shards"]["components"] != 1:
        problems.append("body is %d components" % checks["disconnected_shards"]["components"])
    if checks["open_borders"]["boundary_edges"]:
        problems.append("%d boundary edges" % checks["open_borders"]["boundary_edges"])
    if checks["non_manifold"]["edges"]:
        problems.append("%d non-manifold edges" % checks["non_manifold"]["edges"])
    if final_added > 0:
        problems.append("%d added self-intersecting pairs remain" % final_added)
    if len(cand.data.loop_triangles) > CEILING:
        problems.append("%d triangles over %d" % (len(cand.data.loop_triangles), CEILING))
    if share >= NEEDLE_LIMIT:
        problems.append("needle share %.4f" % share)
    mark("acceptance evaluated")

    # ---- boards: after close-ups, full matched set -----------------------------------
    isl_cams_after = {k: v for k, v in isl_cams.items()}
    for treatment in ("clay", "wireframe"):
        render_common.configure_scene(treatment="clay", resolution=render_common.BOARD_RESOLUTION)
        extra = (render_common.wireframe_modifier() if treatment == "wireframe" else [])
        for vname, cam in isl_cams_after.items():
            image = out_dir / f"after-{vname}-{treatment}-{operation}.png"
            boards[f"after|{vname}|{treatment}"] = {"path": str(image), "subject": "candidate", "treatment": treatment,
                                                   "block": render_common.render_to(image, cam, treatment="clay", allow_list=[cand.name],
                                                                                    subject="candidate", tile="body", subject_of={cand.name: "candidate"})}
        for o, mod in extra:
            o.modifiers.remove(mod)
    cameras = fast_preview.frame_cameras(cand, segments, offset)
    cameras = {k: v for k, v in cameras.items() if k in CONTEXT_VIEWS}
    for treatment in ("clay", "textured", "wireframe"):
        engine = "clay" if treatment != "textured" else "textured"
        render_common.configure_scene(treatment=engine, resolution=render_common.BOARD_RESOLUTION)
        extra = (render_common.wireframe_modifier() if treatment == "wireframe" else [])
        for name in cameras:
            for subject, obj, tag in (("candidate", cand, "candidate"), ("meshy-target", master, "target")):
                image = out_dir / f"{tag}-{name}-{treatment}-{operation}.png"
                boards[f"{tag}|{name}|{treatment}"] = {"path": str(image), "subject": subject, "treatment": treatment,
                                                       "block": render_common.render_to(image, cameras[name], treatment=engine, allow_list=[obj.name],
                                                                                        subject=subject, tile="whole-character", subject_of={obj.name: subject})}
        for o, mod in extra:
            o.modifiers.remove(mod)
    mark("boards rendered")

    blend = Path(job["staging"]) / "candidate.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend), copy=False, compress=True)
    report_path = stage_report.write_stage_report(blend, "lord_z local_repair", extra={"operation_id": operation, "verdict": "REFUSED" if problems else "REPAIRED"})
    blend_sha, blend_bytes = common.sha256_file(blend)
    receipt = {
        "schema": RECEIPT_SCHEMA, "action": "local-repair", "route": "LOCAL_INTERSECTION_REPAIR",
        "instrument": INSTRUMENT, "instrument_version": INSTRUMENT_VERSION,
        "operation_id": operation, "avatar_id": job.get("avatar_id"),
        "blender_version": common.blender_version(), "transaction_owner_sha256": owner,
        "writer_provenance": writerprovenance.survey(job["repo_root"]),
        "repair_input": {"blend": str(source), "sha256": source_sha, "reconstruction_of": job.get("reconstruction_of"),
                         "materialization_operation": job.get("materialization_operation")},
        "appearance_authority": {"path": str(glb.path), "sha256": glb_sha},
        "rig_authority": {"path": str(job["candidate"]["path"]), "sha256": job["candidate"]["sha256"]},
        "controls_on_input": controls, "islands": island_report, "bounded": bounded,
        "attempts": attempts, "freeze_proof": freeze,
        "final": {"triangles": len(cand.data.loop_triangles), "checks": checks, "needle_share": share,
                  "raw_overlap": {"candidate": raw_final, "master": raw_master, "added": raw_final - raw_master},
                  "unique_added_by_location": final_added},
        "boards": boards,
        "candidate_blend": {"path": str(blend), "sha256": blend_sha, "bytes": blend_bytes, "stage_report": str(report_path)},
        "timeline": timeline, "problems": problems,
        "verdict": "REFUSED" if problems else "LOCALLY_REPAIRED",
        "approves": "NOTHING. Gary judges the visible form from the boards.",
        "seconds": round(time.time() - started, 3), "wrote_blend": True, "mutated_sources": False,
    }
    common.write_json_lf(job["receipt"], receipt, exclusive=True)
    return receipt
