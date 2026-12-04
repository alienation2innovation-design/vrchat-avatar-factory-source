# -*- coding: utf-8 -*-
"""INTERACTIVE RETOPOLOGY HANDOFF for the pendant fold (Gary's ruling, 2026-09-20).

Automated repair of the last added crossing on the panels1 repair
candidate (`ecee8dfc…`, faces 31948 / 32186) is EXHAUSTED: two
procedural attempts, three structured patches and the sliver
edge-collapse all refused without mutation, and the eligibility result
at 995808a7 is final. What remains is a human in Blender.

`run_prepare` builds the operator's package WITHOUT touching geometry:

  1. the exact candidate is kept as a locked, hidden ROLLBACK object;
  2. one editable duplicate carries a new declared identity;
  3. the two crossing faces, their immediate vertex stars and the four
     named vertices are selected, grouped and isolated (everything
     farther than ISOLATE_RADIUS_M from the fold is hidden in Edit Mode;
     Alt+H reveals it);
  4. the intact master is displayed as a contrasting wireframe reference
     that cannot be selected;
  5. the UV-island boundaries inside the isolated region are marked as
     seams and drawn on a UV board; one area of the saved layout is a
     UV Editor;
  6. pendant-front, pendant-side and jewellery cameras are saved in the
     file and rendered as readable boards;
  7. the prepared .blend is saved, hashed and described in a worksheet.

`run_verify` runs on the RETURNED file: crossing attribution against the
master, topology / degenerate / needle checks, UV continuity and material
inventory, an outside-star coordinate freeze proof by vertex identity,
the rollback's integrity, and matched boards. It approves nothing --
Gary reviews the boards.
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
from blender_scripts.authoring.lord_z import micro_patch
from blender_scripts.authoring.lord_z import render_common
from blender_scripts.authoring.lord_z import retopo_head
from blender_scripts.authoring.lord_z import t4_donor

PREPARE_SCHEMA = "af-lord-z-interactive-handoff-prepare/1"
VERIFY_SCHEMA = "af-lord-z-interactive-handoff-verify/1"
ROLLBACK_NAME = "af_candidate_rollback_LOCKED"
INTERACTIVE_NAME = "af_pendant_interactive"
MASTER_NAME = "af_master"
VID_ATTR = "af_handoff_vid"          # index + 1 on the prepared duplicate; 0 marks a vertex the operator created
FID_ATTR = "af_handoff_fid"          # index + 1 on the prepared duplicate; 0 marks a face the operator created
ISOLATE_RADIUS_M = 0.050
UV_CONTINUITY_TOL = 1e-4
CEILING = 70000
NEEDLE_LIMIT = 0.02
DEFAULT_TARGET_FACES = (31948, 32186)
DEFAULT_NAMED_VERTICES = (16021, 16189, 16316, 16542)


# ---------------------------------------------------------------------
# shared measurements
# ---------------------------------------------------------------------
def _coord_hash(co: np.ndarray) -> str:
    return hashlib.sha256(np.round(np.asarray(co, dtype=np.float64), 7).tobytes()).hexdigest()


def _mesh_coords(me) -> np.ndarray:
    n = len(me.vertices)
    co = np.empty(n * 3)
    me.vertices.foreach_get("co", co)
    return co.reshape(-1, 3)


def star_of(bm, target_faces):
    """The two faces, every face sharing a vertex with them, and all their vertices."""
    seeds = [bm.faces[i] for i in target_faces]
    faces = set(seeds)
    for f in seeds:
        for v in f.verts:
            faces |= set(v.link_faces)
    verts = {v for f in faces for v in f.verts}
    return faces, verts


def uv_boundary_edges(bm, faces, uv):
    """Edges of `faces` whose two faces disagree on a vertex UV -- island boundaries."""
    out = []
    for e in {e for f in faces for e in f.edges}:
        link = list(e.link_faces)
        if len(link) != 2 or uv is None:
            continue
        for v in e.verts:
            us = np.array([tuple(l[uv].uv) for f in link for l in f.loops if l.vert is v], dtype=np.float64)
            if len(us) > 1 and float(np.linalg.norm(us.max(axis=0) - us.min(axis=0))) > UV_CONTINUITY_TOL:
                out.append(e); break
    return out


def material_inventory(obj):
    me = obj.data
    counts = {}
    for p in me.polygons:
        counts[p.material_index] = counts.get(p.material_index, 0) + 1
    return {"slots": [m.name if m else None for m in me.materials],
            "faces_per_slot": {str(k): v for k, v in sorted(counts.items())}}


def degenerate_faces(obj, area_floor=1e-12):
    bm = hf._bm(obj)
    n = sum(1 for f in bm.faces if f.calc_area() < area_floor)
    bm.free()
    return n


def uv_clusters(faces, seam_edges):
    """Star faces grouped by UV continuity: faces joined by a non-seam shared edge share an island piece."""
    seam_set = set(seam_edges)
    faces = list(faces)
    parent = {f: f for f in faces}

    def find(x):
        while parent[x] is not x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x

    for f in faces:
        for e in f.edges:
            if e in seam_set:
                continue
            for g in e.link_faces:
                if g in parent and g is not f:
                    parent[find(f)] = find(g)
    groups = {}
    for f in faces:
        groups.setdefault(find(f), []).append(f)
    return sorted(groups.values(), key=lambda g: -len(g))


def _uv_board(path, bm, faces, seam_edges, uv, target_faces=(), tile=768):
    """One tile per UV-island piece of the star (the pieces sit far apart in
    UV space -- a single window drew three dots on the first run), plus an
    overview tile. Grey = star edges, RED = island boundaries (the marked
    seams), YELLOW = the two crossing faces."""
    import bpy

    clusters = uv_clusters(faces, seam_edges)
    tiles = [list(faces)] + clusters
    W, H = tile * len(tiles), tile
    img = np.zeros((H, W, 4), dtype=np.float32)
    img[..., 3] = 1.0
    img[..., :3] = 0.08
    seam_set = set(seam_edges)
    targets = set(target_faces)
    windows = []
    for t, group in enumerate(tiles):
        pts = np.array([tuple(l[uv].uv) for f in group for l in f.loops], dtype=np.float64)
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        span = max(float((hi - lo).max()), 1e-6) * 1.2
        origin = (lo + hi) / 2 - span / 2
        x_off = t * tile
        img[:, x_off:x_off + 2, :3] = 0.35                                  # tile border

        def px(u, origin=origin, span=span, x_off=x_off):
            p = (np.asarray(u, dtype=np.float64) - origin) / span * (tile - 1)
            return int(np.clip(p[0], 0, tile - 1)) + x_off, int(np.clip(p[1], 0, tile - 1))

        def line(a, b, colour, width=1):
            (x0, y0), (x1, y1) = px(a), px(b)
            n = max(abs(x1 - x0), abs(y1 - y0), 1)
            for s in np.linspace(0.0, 1.0, n + 1):
                x, y = int(round(x0 + (x1 - x0) * s)), int(round(y0 + (y1 - y0) * s))
                img[max(0, y - width):y + width + 1, max(0, x - width):x + width + 1, :3] = colour

        for f in group:
            loops = list(f.loops)
            for i, l in enumerate(loops):
                nxt = loops[(i + 1) % len(loops)]
                if f.index in targets:
                    colour, width = (1.0, 0.9, 0.1), 3
                elif l.edge in seam_set:
                    colour, width = (0.95, 0.15, 0.15), 2
                else:
                    colour, width = (0.75, 0.75, 0.75), 1
                line(l[uv].uv, nxt[uv].uv, colour, width)
        windows.append({"tile": t, "what": "overview" if t == 0 else "island piece %d" % t, "faces": sorted(f.index for f in group),
                        "uv_origin": origin.tolist(), "uv_span": span, "contains_target_face": bool(targets & {f.index for f in group})})
    image = bpy.data.images.new("af_uv_board", W, H, alpha=True, float_buffer=False)
    image.pixels.foreach_set(img.ravel())
    image.filepath_raw = str(path)
    image.file_format = "PNG"
    image.save()
    bpy.data.images.remove(image)
    return {"tiles": windows, "island_pieces_in_star": len(clusters), "star_faces": len(faces), "seam_edges": len(seam_edges),
            "legend": "grey star edges; RED island boundaries (marked seams); YELLOW the two crossing faces"}


def _pendant_cameras(centre, size=0.09):
    return {
        "pendant-front": hf._place_camera("handoff_front", tuple(centre), (0.0, -1.0, 0.10), size, focal=85.0),
        "pendant-side": hf._place_camera("handoff_side", tuple(centre), (1.0, -0.35, 0.10), size, focal=85.0),
        "pendant-oblique": hf._place_camera("handoff_oblique", tuple(centre), (0.6, -0.8, 0.25), size * 1.6, focal=85.0),
    }


CLOSEUP_WIRE_M = 0.00025            # a 1.2 mm replacing wire is unreadable at a 90 mm frame (first preparation run)


def _closeup_wire(obj):
    """Thin wire ON the surface, this object only: the operator reads topology AND form."""
    mod = obj.modifiers.new(name="af_closeup_wire", type="WIREFRAME")
    mod.thickness = CLOSEUP_WIRE_M
    mod.use_replace = False
    mod.use_boundary = True
    mod.use_even_offset = False
    return [(obj, mod)]


def _shoot(out_dir, tag, operation, cameras, subjects, boards, treatments=("clay", "textured", "wireframe")):
    """`subjects` = [(subject_label, object, short)]; every camera x subject x treatment.
    Pendant close-ups get a thin surface-preserving wire on the subject only."""
    for treatment in treatments:
        engine = "textured" if treatment == "textured" else "clay"
        render_common.configure_scene(treatment=engine, resolution=render_common.BOARD_RESOLUTION)
        for vname, cam in cameras.items():
            closeup = vname.startswith("pendant")
            extra = []
            if treatment == "wireframe" and not closeup:
                extra = render_common.wireframe_modifier()
            for subject, obj, short in subjects:
                own = _closeup_wire(obj) if (treatment == "wireframe" and closeup) else []
                image = out_dir / f"{tag}-{short}-{vname}-{treatment}-{operation}.png"
                boards[f"{tag}|{short}|{vname}|{treatment}"] = {
                    "path": str(image), "subject": subject, "treatment": treatment,
                    "block": render_common.render_to(image, cam, treatment=engine, allow_list=[obj.name], subject=subject,
                                                     tile="whole-character", subject_of={obj.name: subject})}
                for o, mod in own:
                    o.modifiers.remove(mod)
            for o, mod in extra:
                o.modifiers.remove(mod)


# ---------------------------------------------------------------------
# PREPARE
# ---------------------------------------------------------------------
def run_prepare(job: dict) -> dict:
    import bmesh
    import bpy
    from blender_scripts.authoring import stage_report
    from factory.qa import writerprovenance

    owner = assert_inherited_transaction("lord_z interactive_handoff prepare")
    started = time.time()
    operation = str(job.get("operation_id") or "unset")
    staging = Path(job["staging"])
    out_dir = staging / "handoff"
    out_dir.mkdir(parents=True, exist_ok=True)
    boards, timeline, notes = {}, [], []

    def mark(what):
        timeline.append({"t_s": round(time.time() - started, 1), "step": what})

    source = Path(job["source_blend"])
    source_sha, _ = common.sha256_file(source)
    if job.get("expected_source_sha256") and job["expected_source_sha256"] != source_sha:
        raise common.JobError("input is not the ruled candidate: %s" % source_sha)
    snapshots = common.require_snapshots(job)
    glb = next((s for s in snapshots if "model.glb" in str(s.path)), None)
    glb_sha, _ = common.sha256_file(Path(glb.path))
    contract = retopo_head.load_contract(job["repo_root"])
    offset = np.array(contract["interfaces"]["frame"]["candidate_to_master_offset_m"], dtype=np.float64)
    target_faces = tuple(int(x) for x in job.get("target_faces", DEFAULT_TARGET_FACES))
    named = tuple(int(x) for x in job.get("named_vertices", DEFAULT_NAMED_VERTICES))

    # the whole candidate file, UI included, so the saved layout is the operator's
    bpy.ops.wm.open_mainfile(filepath=str(source), load_ui=True)
    objects_in_file = sorted(o.name for o in bpy.data.objects)
    cand = bpy.data.objects["af_candidate"]
    master = bpy.data.objects[MASTER_NAME]
    co_source = _mesh_coords(cand.data)
    source_hash = _coord_hash(co_source)
    mark("opened %s (%d objects)" % (source.name, len(objects_in_file)))

    # crossings on the source, so the worksheet states what the operator is removing
    mpairs, mcen = hf.overlap_pairs(master)
    before_report, cpairs, ccen = micro_patch.crossing_report(cand, mpairs, mcen)
    if not any(set(p) == set(target_faces) for p in cpairs):
        raise common.JobError("faces %s are not a crossing on this candidate" % (target_faces,))
    centre = (np.array(ccen[target_faces[0]]) + np.array(ccen[target_faces[1]])) / 2

    # ---- 1. rollback: exact bytes of the candidate mesh, locked and hidden ----
    rollback = cand
    rollback.name = ROLLBACK_NAME
    rollback.data.name = ROLLBACK_NAME + "_mesh"
    rollback["af_role"] = "ROLLBACK_LOCKED"
    rollback["af_source_sha256"] = source_sha
    rollback["af_coord_sha256"] = source_hash
    rollback["af_note"] = "the exact ecee8dfc candidate; never edit; rollback source"
    rollback.hide_select = True
    rollback.hide_render = True
    rollback.hide_viewport = True
    rollback.lock_location = rollback.lock_rotation = rollback.lock_scale = (True, True, True)
    coll = bpy.data.collections.new("AF_ROLLBACK_LOCKED")
    bpy.context.scene.collection.children.link(coll)
    for c in list(rollback.users_collection):
        c.objects.unlink(rollback)
    coll.objects.link(rollback)
    coll.hide_viewport = True
    coll.hide_render = True
    coll.hide_select = True

    # ---- 2. the editable duplicate with its own declared identity ----
    work = rollback.copy()
    work.data = rollback.data.copy()
    work.name = INTERACTIVE_NAME
    work.data.name = INTERACTIVE_NAME + "_mesh"
    work["af_role"] = "INTERACTIVE_EDIT"
    work["af_identity"] = f"{INTERACTIVE_NAME}:{operation}"
    work["af_derived_from"] = source_sha
    work["af_operation"] = operation
    work["af_purpose"] = ("manually dissolve/rebuild the folded pendant-front topology at faces %s; preserve silhouette, relief and "
                          "the two UV-island boundaries; change nothing outside the prepared local star" % (list(target_faces),))
    work.hide_select = False; work.hide_viewport = False; work.hide_render = False
    work.lock_location = work.lock_rotation = work.lock_scale = (False, False, False)
    work.show_wire = True
    work.show_all_edges = True
    work.color = (0.82, 0.82, 0.82, 1.0)
    edit_coll = bpy.data.collections.new("AF_INTERACTIVE_EDIT")
    bpy.context.scene.collection.children.link(edit_coll)
    edit_coll.objects.link(work)
    me = work.data
    n_v, n_f = len(me.vertices), len(me.polygons)
    vid = me.attributes.new(VID_ATTR, "INT", "POINT")
    vid.data.foreach_set("value", np.arange(1, n_v + 1, dtype=np.int32))
    fid = me.attributes.new(FID_ATTR, "INT", "FACE")
    fid.data.foreach_set("value", np.arange(1, n_f + 1, dtype=np.int32))

    # ---- 3. select, group, isolate ----
    bm = hf._bm(work)
    uv = bm.loops.layers.uv.active
    star_faces, star_verts = star_of(bm, target_faces)
    star_face_ids = sorted(f.index for f in star_faces)
    star_vert_ids = sorted(v.index for v in star_verts)
    named_ok = all(i in set(star_vert_ids) for i in named)
    # the isolated region: everything within ISOLATE_RADIUS_M of the fold stays visible
    fcen = np.empty(n_f * 3); me.polygons.foreach_get("center", fcen); fcen = fcen.reshape(-1, 3)
    visible = np.linalg.norm(fcen - centre, axis=1) <= ISOLATE_RADIUS_M
    visible[list(star_face_ids)] = True
    seams = uv_boundary_edges(bm, [bm.faces[i] for i in np.flatnonzero(visible)], uv)
    seam_ids = sorted(e.index for e in seams)
    star_seams = [e.index for e in uv_boundary_edges(bm, star_faces, uv)]
    uv_board = _uv_board(out_dir / f"uv-islands-star-{operation}.png", bm, star_faces, seams, uv, target_faces) if uv is not None else None
    bm.free()
    # flags on the mesh data (selection + seams + edit-mode hide); no coordinate is touched
    me.polygons.foreach_set("hide", (~visible).astype(bool))
    vis_verts = np.zeros(n_v, dtype=bool)
    for p in np.flatnonzero(visible):
        vis_verts[list(me.polygons[int(p)].vertices)] = True
    me.vertices.foreach_set("hide", (~vis_verts).astype(bool))
    ev = np.empty(len(me.edges) * 2, dtype=np.int32); me.edges.foreach_get("vertices", ev); ev = ev.reshape(-1, 2)
    hide_e = ~(vis_verts[ev[:, 0]] & vis_verts[ev[:, 1]])
    me.edges.foreach_set("hide", hide_e.astype(bool))
    sel_f = np.zeros(n_f, dtype=bool); sel_f[star_face_ids] = True
    sel_v = np.zeros(n_v, dtype=bool); sel_v[star_vert_ids] = True; sel_v[list(named)] = True
    sel_e = (sel_v[ev[:, 0]] & sel_v[ev[:, 1]]).astype(bool)
    me.polygons.foreach_set("select", sel_f); me.vertices.foreach_set("select", sel_v); me.edges.foreach_set("select", sel_e)
    seam_flags = np.zeros(len(me.edges), dtype=bool); seam_flags[seam_ids] = True
    me.edges.foreach_set("use_seam", seam_flags)
    me.update()
    # vertex groups the operator can re-select with one click
    for gname, ids in (("af_star_vertices", star_vert_ids), ("af_named_vertices", list(named)),
                       ("af_target_face_vertices", sorted({v for i in target_faces for v in me.polygons[i].vertices}))):
        g = work.vertex_groups.new(name=gname)
        g.add([int(i) for i in ids], 1.0, "REPLACE")
    tf = me.attributes.new("af_target_face", "BOOLEAN", "FACE")
    tfa = np.zeros(n_f, dtype=bool); tfa[list(target_faces)] = True; tf.data.foreach_set("value", tfa)
    sf = me.attributes.new("af_star_face", "BOOLEAN", "FACE")
    sfa = np.zeros(n_f, dtype=bool); sfa[star_face_ids] = True; sf.data.foreach_set("value", sfa)
    work["af_star_vertex_ids"] = json.dumps(star_vert_ids)
    work["af_star_face_ids"] = json.dumps(star_face_ids)
    work["af_target_faces"] = json.dumps(list(target_faces))
    work["af_named_vertices"] = json.dumps(list(named))
    mark("selection: %d star faces, %d star vertices, %d seams marked in the isolated region" % (len(star_face_ids), len(star_vert_ids), len(seam_ids)))

    # everything else the source file carries (rig, old cameras, lights, scaffolding) goes out of the operator's way:
    # hidden and unselectable, never deleted
    other = bpy.data.collections.new("AF_OTHER_HIDDEN")
    bpy.context.scene.collection.children.link(other)
    hidden_others = []
    for o in list(bpy.data.objects):
        if o.name in (ROLLBACK_NAME, INTERACTIVE_NAME, MASTER_NAME):
            continue
        for c in list(o.users_collection):
            c.objects.unlink(o)
        other.objects.link(o)
        o.hide_select = True
        hidden_others.append(o.name)
    other.hide_viewport = True
    other.hide_render = True
    other.hide_select = True

    # ---- 4. master as a contrasting, unselectable wireframe ----
    master.display_type = "WIRE"
    master.hide_select = True
    master.hide_render = False
    master.color = (0.0, 0.85, 1.0, 1.0)
    master.show_in_front = False
    master["af_role"] = "INTACT_MASTER_REFERENCE"

    # ---- 5./6. cameras + layout ----
    rig = fast_preview.candidate_armature(job["candidate"]["path"])
    segments = t4_donor.bone_segments(rig)
    loaded_for_rig = [o for o in bpy.data.objects if o.name not in objects_in_file and o.name not in (ROLLBACK_NAME, INTERACTIVE_NAME)]
    full = fast_preview.frame_cameras(work, segments, offset)
    cams = {"jewellery": full["jewellery"], "front": full["front"], "three-quarter-front-left": full["three-quarter-front-left"]}
    cams.update(_pendant_cameras(centre))
    for name, cam in cams.items():
        cam.name = f"cam_{name}"
        cam["af_view"] = name
    bpy.context.scene.camera = cams["pendant-front"]
    for o in loaded_for_rig:
        if o.type != "CAMERA":
            bpy.data.objects.remove(o, do_unlink=True)
    layout = {"uv_editor_area": False, "viewport_framed": False, "object_colour_shading": False}
    try:
        screen = (bpy.context.window.screen if bpy.context.window else None) or bpy.data.screens.get("Layout") or bpy.data.screens[0]
        areas = list(screen.areas)
        view3d = [a for a in areas if a.type == "VIEW_3D"]
        others = [a for a in areas if a.type not in ("VIEW_3D", "OUTLINER", "PROPERTIES")]
        if others:
            others[0].ui_type = "UV"                      # Blender 4.x: the UV Editor is an Area ui_type
            layout["uv_editor_area"] = True
        for a in view3d:
            sp = a.spaces[0]
            sp.shading.color_type = "OBJECT"
            sp.overlay.show_wireframes = True
            sp.clip_start = 0.001
            r3d = sp.region_3d
            r3d.view_location = tuple(float(x) for x in centre)
            r3d.view_distance = 0.16
            r3d.view_perspective = "PERSP"
            layout["viewport_framed"] = True
            layout["object_colour_shading"] = True
    except Exception as exc:          # cosmetics never fail the preparation; the worksheet says what to do by hand
        notes.append("layout: %s" % exc)
    bpy.context.view_layer.objects.active = work
    for o in bpy.context.view_layer.objects:
        try:
            o.select_set(o is work)
        except RuntimeError:
            pass
    mark("cameras + layout")

    # ---- boards for the worksheet ----
    _shoot(out_dir, "prepared", operation, cams, [("candidate", work, "interactive"), ("meshy-target", master, "master")], boards)
    mark("boards")

    # ---- 8. geometry untouched: prove it before saving ----
    work_hash = _coord_hash(_mesh_coords(work.data))
    rb_hash = _coord_hash(_mesh_coords(rollback.data))
    geometry_unchanged = (work_hash == source_hash == rb_hash and len(work.data.vertices) == len(co_source)
                          and len(work.data.polygons) == n_f)
    if not geometry_unchanged:
        raise common.JobError("preparation changed geometry; refusing to save")

    # ---- 7. save, hash, worksheet ----
    master.hide_viewport = False
    blend = out_dir / f"lord-z-pendant-interactive-{operation}.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend), copy=False, compress=True)
    report_path = stage_report.write_stage_report(blend, "lord_z interactive_handoff prepare", extra={"operation_id": operation})
    blend_sha, blend_bytes = common.sha256_file(blend)
    returned = out_dir / "returned.blend"
    verify_cmd = ("python -m tools.af.lord_z_components verify-handoff --census contracts/source/lord-z-full-rebuild-v1.json "
                  "--evidence-root . --staging builds/_work/lord-z-phase2/<verify-op> --receipt builds/_work/lord-z-phase2/<verify-op>/receipt.json "
                  "--operation-id <verify-op> --candidate builds/_work/lord-z-expedited/0.8.1-hand-texture-bind/rigged.blend "
                  f"--prepared \"{blend}\" --prepared-sha {blend_sha} --returned \"{returned}\" --source \"{source}\" --source-sha {source_sha} --mask-version v2")
    worksheet = out_dir / f"WORKSHEET-{operation}.md"
    worksheet.write_text(_worksheet_text(
        operation=operation, blend=blend, blend_sha=blend_sha, source=source, source_sha=source_sha, target_faces=target_faces,
        named=named, star_faces=len(star_face_ids), star_verts=len(star_vert_ids), seams=len(seam_ids), star_seams=len(star_seams),
        centre=centre, before=before_report, cams=list(cams), layout=layout, returned=returned, verify_cmd=verify_cmd,
        uv_board=str(out_dir / f"uv-islands-star-{operation}.png"), boards=boards, uv_tiles=(uv_board or {}).get("tiles", []),
        hidden_others=len(hidden_others)), encoding="utf-8", newline="\n")
    receipt = {
        "schema": PREPARE_SCHEMA, "action": "prepare-handoff", "route": "INTERACTIVE_RETOPOLOGY_HANDOFF",
        "operation_id": operation, "avatar_id": job.get("avatar_id"),
        "blender_version": common.blender_version(), "transaction_owner_sha256": owner,
        "writer_provenance": writerprovenance.survey(job["repo_root"]),
        "source": {"blend": str(source), "sha256": source_sha, "coord_sha256": source_hash, "objects_in_file": objects_in_file},
        "appearance_authority": {"path": str(glb.path), "sha256": glb_sha},
        "master_unique_crossings": len(mpairs), "source_crossings": before_report,
        "fold_centre_m": [round(float(x), 5) for x in centre],
        "rollback": {"object": ROLLBACK_NAME, "collection": "AF_ROLLBACK_LOCKED", "hidden": True, "unselectable": True,
                     "transforms_locked": True, "coord_sha256": rb_hash},
        "interactive": {"object": INTERACTIVE_NAME, "identity": work["af_identity"], "collection": "AF_INTERACTIVE_EDIT",
                        "vertex_identity_attribute": VID_ATTR, "face_identity_attribute": FID_ATTR,
                        "vertex_groups": ["af_star_vertices", "af_named_vertices", "af_target_face_vertices"],
                        "face_attributes": ["af_target_face", "af_star_face"], "coord_sha256": work_hash},
        "selection": {"target_faces": list(target_faces), "named_vertices": list(named), "named_vertices_in_star": named_ok,
                      "star_faces": len(star_face_ids), "star_vertices": len(star_vert_ids), "star_face_ids": star_face_ids,
                      "star_vertex_ids": star_vert_ids, "isolate_radius_m": ISOLATE_RADIUS_M,
                      "visible_faces": int(visible.sum()), "hidden_faces": int((~visible).sum())},
        "uv": {"seams_marked_in_isolated_region": len(seam_ids), "island_boundary_edges_in_star": star_seams, "uv_board": uv_board,
               "uv_board_path": str(out_dir / f"uv-islands-star-{operation}.png")},
        "master_reference": {"object": MASTER_NAME, "display": "WIRE", "colour": [0.0, 0.85, 1.0], "unselectable": True},
        "other_objects_hidden": hidden_others,
        "cameras": list(cams), "layout": layout, "notes": notes,
        "geometry_unchanged": geometry_unchanged,
        "boards": boards,
        "prepared_blend": {"path": str(blend), "sha256": blend_sha, "bytes": blend_bytes, "stage_report": str(report_path)},
        "worksheet": str(worksheet), "returned_blend_expected_at": str(returned), "verify_command": verify_cmd,
        "timeline": timeline, "verdict": "PREPARED",
        "approves": "NOTHING. Preparation only; no geometry changed; the operator edits, then verify-handoff runs.",
        "seconds": round(time.time() - started, 3), "wrote_blend": True, "mutated_sources": False,
    }
    common.write_json_lf(job["receipt"], receipt, exclusive=True)
    return receipt


def _worksheet_text(**k) -> str:
    b = k["before"]
    lines = [
        f"# Lord Z pendant fold -- interactive retopology worksheet ({k['operation']})",
        "",
        "Automated repair is EXHAUSTED (Gary's ruling 2026-09-20; eligibility result 995808a7 is final).",
        "This is a bounded HUMAN edit. Nothing here approves anything; Gary reviews the boards afterwards.",
        "",
        "## Files",
        f"- OPEN: `{k['blend']}`",
        f"  sha256 `{k['blend_sha']}`",
        f"- source candidate (rollback): `{k['source']}` sha256 `{k['source_sha']}`",
        f"- SAVE THE RESULT AS A NEW FILE: `{k['returned']}` (File > Save As; never overwrite the prepared file)",
        "",
        "## What is in the file",
        f"- `{INTERACTIVE_NAME}` (collection AF_INTERACTIVE_EDIT) -- the ONLY object to edit; light grey, wire overlay on.",
        f"- `{ROLLBACK_NAME}` (collection AF_ROLLBACK_LOCKED) -- the exact candidate, hidden, unselectable, transforms locked. Do not touch.",
        f"- `{MASTER_NAME}` -- the intact Meshy master as a CYAN WIREFRAME reference; unselectable. Match its surface, do not edit it.",
        f"- cameras: {', '.join('cam_' + c for c in k['cams'])} (select one, Numpad 0). The 3D view is framed on the fold.",
        "",
        "## The defect",
        f"- one added non-adjacent crossing: faces {list(k['target_faces'])}, a stacked FOLD centred at {[round(float(x), 4) for x in k['centre']]} m (candidate frame).",
        f"- named vertices: {list(k['named'])} -- 16316-16542 is the 1.214 mm sliver edge; 16189 is the third common neighbour that makes any collapse non-manifold.",
        f"- crossings on this candidate now: unique {b['unique_nonadjacent_crossings']} (added {len(b['added_by_location'])}, inherited {b['inherited_by_location']}); raw {b['raw_overlap_total']}, folded-neighbour {b['folded_neighbour_pairs_sharing_vertex_or_edge']} (reported, not gated).",
        "",
        "## Prepared selection (Tab into Edit Mode)",
        f"- SELECTED: the two crossing faces + their immediate vertex stars = {k['star_faces']} faces / {k['star_verts']} vertices, plus the four named vertices.",
        f"- ISOLATED: faces farther than {int(ISOLATE_RADIUS_M * 1000)} mm from the fold are hidden (Alt+H reveals them; H hides again).",
        "- vertex groups: `af_star_vertices`, `af_named_vertices`, `af_target_face_vertices` (Object Data > Vertex Groups > Select).",
        "- face attributes: `af_target_face`, `af_star_face`.",
        f"- UV: {k['seams']} UV-island boundary edges inside the isolated region are marked as SEAMS (red); {k['star_seams']} of them are inside the star.",
        f"  UV board of the star: `{k['uv_board']}` (tile 0 overview, then one tile per island piece; YELLOW = the two crossing faces).",
        f"  The star spans {max(0, len(k['uv_tiles']) - 1)} island pieces: "
        + "; ".join(f"piece {t['tile']}: {len(t['faces'])} faces, UV span {t['uv_span']:.2e}{', holds a crossing face' if t['contains_target_face'] else ''}"
                    for t in k['uv_tiles'] if t['tile'] > 0) + ".",
        "  NOTE: face 32186 is UV-DEGENERATE -- its three loops sit within 1e-6 of one UV point (its own island piece). Its UV must be reconstructed, not preserved.",
        f"  One area of the saved layout is a UV Editor (uv_editor_area={k['layout'].get('uv_editor_area')}); if not, switch any area to UV Editor.",
        f"- {k['hidden_others']} unrelated objects from the source file (rig, old cameras, lights, scaffolding) sit in collection AF_OTHER_HIDDEN: hidden, unselectable, not deleted. Leave them.",
        "",
        "## Objective (narrow)",
        "1. Manually dissolve / rebuild the folded pendant-front topology inside the selected star so the two sheets no longer cross.",
        "2. Preserve the visible pendant silhouette and relief -- the cyan master wireframe is the target surface.",
        "3. Preserve, or locally reconstruct, the two UV-island boundaries (the red seams) so the texture does not tear.",
        "4. Change NOTHING outside the prepared local star: no vertex outside it may move (this is proven by hash on return).",
        "5. Keep it manifold: one component, no boundary edges, no non-manifold edges, no zero-area or needle triangles; stay at or under 70,000 triangles.",
        "6. Do not add modifiers, do not apply transforms, do not rename objects, do not edit the rollback or the master.",
        "",
        "## Return",
        f"- Save As `{k['returned']}`.",
        "- Verification then runs automatically: crossing attribution vs the master, topology / degenerate / needle checks, UV continuity and material inventory, outside-star freeze proof by vertex identity, rollback integrity, matched boards. Required: ZERO added genuine crossings.",
        "",
        "```",
        k["verify_cmd"],
        "```",
        "",
        "## Prepared boards",
    ]
    for key in sorted(k["boards"]):
        lines.append(f"- {key}: `{k['boards'][key]['path']}`")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------
# VERIFY (after the operator returns the file)
# ---------------------------------------------------------------------
def run_verify(job: dict) -> dict:
    import bpy
    from blender_scripts.authoring import stage_report
    from factory.qa import writerprovenance

    owner = assert_inherited_transaction("lord_z interactive_handoff verify")
    started = time.time()
    operation = str(job.get("operation_id") or "unset")
    out_dir = Path(job["staging"]) / "verify"
    out_dir.mkdir(parents=True, exist_ok=True)
    problems, boards, timeline = [], {}, []

    def mark(what):
        timeline.append({"t_s": round(time.time() - started, 1), "step": what})

    prepared = Path(job["prepared_blend"]); returned = Path(job["returned_blend"]); source = Path(job["source_blend"])
    for p in (prepared, returned, source):
        if not p.is_file():
            raise common.JobError("missing %s" % p)
    prepared_sha, _ = common.sha256_file(prepared)
    if job.get("prepared_sha256") and job["prepared_sha256"] != prepared_sha:
        raise common.JobError("prepared file is not the one handed off: %s" % prepared_sha)
    source_sha, _ = common.sha256_file(source)
    if job.get("source_sha256") and job["source_sha256"] != source_sha:
        raise common.JobError("source is not the ruled candidate: %s" % source_sha)
    returned_sha, returned_bytes = common.sha256_file(returned)
    snapshots = common.require_snapshots(job)
    glb = next((s for s in snapshots if "model.glb" in str(s.path)), None)
    glb_sha, _ = common.sha256_file(Path(glb.path))
    contract = retopo_head.load_contract(job["repo_root"])
    offset = np.array(contract["interfaces"]["frame"]["candidate_to_master_offset_m"], dtype=np.float64)

    # the prepared file gives the star definition, the seams and the identity maps
    with bpy.data.libraries.load(str(prepared), link=False) as (src, dst):
        dst.objects = [INTERACTIVE_NAME]
    prep = dst.objects[0]
    star_vert_ids = set(json.loads(prep["af_star_vertex_ids"]))
    star_face_ids = set(json.loads(prep["af_star_face_ids"]))
    target_faces = tuple(json.loads(prep["af_target_faces"]))
    prep_me = prep.data
    prep_co = _mesh_coords(prep_me)
    prep_vid = np.empty(len(prep_me.vertices), dtype=np.int32); prep_me.attributes[VID_ATTR].data.foreach_get("value", prep_vid)
    prep_seams = int(sum(1 for e in prep_me.edges if e.use_seam))
    fold_centre = prep_co[sorted(star_vert_ids)].mean(axis=0)
    prep_materials = material_inventory(prep)
    # UVs of loops whose face lies wholly outside the star, keyed by (vid, fid), for the outside-UV freeze
    prep_fid = np.empty(len(prep_me.polygons), dtype=np.int32); prep_me.attributes[FID_ATTR].data.foreach_get("value", prep_fid)
    uvl = prep_me.uv_layers.active
    outside_uv_before = {}
    if uvl is not None:
        for p in prep_me.polygons:
            if p.index in star_face_ids:
                continue
            for li in p.loop_indices:
                l = prep_me.loops[li]
                outside_uv_before[(int(prep_vid[l.vertex_index]), int(prep_fid[p.index]))] = tuple(np.round(uvl.data[li].uv, 6))
    bpy.data.objects.remove(prep, do_unlink=True)

    # the returned file: interactive object, rollback, master
    with bpy.data.libraries.load(str(returned), link=False) as (src, dst):
        dst.objects = [n for n in src.objects if n in (INTERACTIVE_NAME, ROLLBACK_NAME, MASTER_NAME)]
    got = {o.name: o for o in dst.objects if o is not None}
    for o in got.values():
        bpy.context.scene.collection.objects.link(o)
    bpy.context.view_layer.update()
    for need in (INTERACTIVE_NAME, ROLLBACK_NAME, MASTER_NAME):
        if need not in got:
            raise common.JobError("returned file lacks %s" % need)
    work, rollback, master = got[INTERACTIVE_NAME], got[ROLLBACK_NAME], got[MASTER_NAME]
    for o in (work, rollback, master):
        o.hide_viewport = False; o.hide_render = False; o.hide_select = False
    mark("loaded returned file (%s)" % returned_sha[:12])

    # ---- rollback integrity ----
    with bpy.data.libraries.load(str(source), link=False) as (src, dst):
        dst.objects = ["af_candidate"]
    orig = dst.objects[0]
    co_source = _mesh_coords(orig.data)
    src_hash = _coord_hash(co_source)
    n_src_faces = len(orig.data.polygons)
    bpy.data.objects.remove(orig, do_unlink=True)
    rb_hash = _coord_hash(_mesh_coords(rollback.data))
    rollback_ok = (rb_hash == src_hash and len(rollback.data.polygons) == n_src_faces)
    if not rollback_ok:
        problems.append("the rollback object no longer matches the source candidate")

    # ---- outside-star freeze proof by vertex identity ----
    me = work.data
    if VID_ATTR not in me.attributes:
        raise common.JobError("returned object lost its %s attribute" % VID_ATTR)
    vid = np.empty(len(me.vertices), dtype=np.int32); me.attributes[VID_ATTR].data.foreach_get("value", vid)
    co = _mesh_coords(me)
    outside_ids = np.array(sorted(set(range(len(prep_co))) - star_vert_ids), dtype=np.int64)        # prepared indices
    expected = {int(prep_vid[i]): prep_co[i] for i in outside_ids}                                     # by identity
    present = {}
    dup_ids = 0
    for i, v in enumerate(vid):
        if int(v) in expected:
            if int(v) in present:
                dup_ids += 1
            present[int(v)] = co[i]
    missing = sorted(set(expected) - set(present))
    moved = []
    for k, exp in expected.items():
        if k in present:
            d = float(np.linalg.norm(present[k] - exp))
            if d > 1e-7:
                moved.append({"vid": k, "delta_mm": round(d * 1000, 5)})
    star_now = int(sum(1 for v in vid if int(v) == 0 or (int(v) - 1) in star_vert_ids))
    new_vertices = int((vid == 0).sum())
    fidn = np.empty(len(me.polygons), dtype=np.int32)
    if FID_ATTR in me.attributes:
        me.attributes[FID_ATTR].data.foreach_get("value", fidn)
    new_faces = int((fidn == 0).sum())
    surviving_star_faces = int(sum(1 for f in fidn if f > 0 and (int(f) - 1) in star_face_ids))
    freeze = {"outside_vertices_expected": int(len(expected)), "outside_vertices_found": int(len(present)),
              "missing": len(missing), "duplicated_identity": dup_ids, "moved": len(moved), "moved_examples": moved[:10],
              "hash_before": _coord_hash(np.array([expected[k] for k in sorted(expected)])),
              "hash_after": _coord_hash(np.array([present[k] for k in sorted(expected) if k in present])),
              "unchanged": not missing and not moved and not dup_ids,
              "star_vertices_now": star_now, "new_vertices": new_vertices, "new_faces": new_faces,
              "surviving_original_star_faces": surviving_star_faces}
    if not freeze["unchanged"]:
        problems.append("outside-star vertices changed: %d missing, %d moved, %d duplicated ids" % (len(missing), len(moved), dup_ids))

    # ---- crossings ----
    mpairs, mcen = hf.overlap_pairs(master)
    report, pairs, cen = micro_patch.crossing_report(work, mpairs, mcen)
    if report["added_by_location"]:
        problems.append("%d added genuine crossings" % len(report["added_by_location"]))
    src_inherited = int(job.get("source_inherited", 1))
    if report["inherited_by_location"] > src_inherited:
        problems.append("inherited crossings increased (%d > %d)" % (report["inherited_by_location"], src_inherited))

    # ---- topology / degenerate / needle / budget ----
    checks = hf.mesh_checks(work)
    degenerate = degenerate_faces(work)
    share, _ = lr.needle_share(work)
    work.data.calc_loop_triangles(); tris = len(work.data.loop_triangles)
    if checks["disconnected_shards"]["components"] != 1 or checks["open_borders"]["boundary_edges"] or checks["non_manifold"]["edges"]:
        problems.append("topology: %s" % json.dumps(checks))
    if degenerate:
        problems.append("%d degenerate faces" % degenerate)
    if share >= NEEDLE_LIMIT:
        problems.append("needles %.4f" % share)
    if tris > CEILING:
        problems.append("%d triangles over the ceiling" % tris)
    non_tri = int(sum(1 for p in me.polygons if len(p.vertices) != 3))

    # ---- UV continuity + material inventory ----
    uv_after = me.uv_layers.active
    outside_uv_after, changed_uv = {}, 0
    if uv_after is not None:
        for p in me.polygons:
            f_id = int(fidn[p.index]) if len(fidn) else 0
            for li in p.loop_indices:
                l = me.loops[li]
                key = (int(vid[l.vertex_index]), f_id)
                if key in outside_uv_before:
                    if tuple(np.round(uv_after.data[li].uv, 6)) != outside_uv_before[key]:
                        changed_uv += 1
                    outside_uv_after[key] = True
    bm = hf._bm(work)
    uvb = bm.loops.layers.uv.active
    star_faces_now = [f for f in bm.faces if fidn[f.index] == 0 or (int(fidn[f.index]) - 1) in star_face_ids]
    island_edges_star = len(uv_boundary_edges(bm, star_faces_now, uvb)) if uvb else None
    seams_now = int(sum(1 for e in bm.edges if e.seam))
    bm.free()
    materials = material_inventory(work)
    # library-loading the same mesh twice renames its material Material_0 -> Material_0.001; compare base names
    import re as _re
    _base = lambda names: [(_re.sub(r"\.\d{3}$", "", n) if n else None) for n in names]
    if _base(materials["slots"]) != _base(prep_materials["slots"]) or materials["faces_per_slot"] != prep_materials["faces_per_slot"]:
        problems.append("material slots or per-slot face counts changed")
    if changed_uv:
        problems.append("%d outside-star loop UVs changed" % changed_uv)
    uv_report = {"outside_star_loops_checked": len(outside_uv_before), "outside_star_loops_changed": changed_uv,
                 "island_boundary_edges_in_star_now": island_edges_star, "seams_prepared": prep_seams, "seams_now": seams_now,
                 "uv_layer_present": uv_after is not None}
    if uv_after is None:
        problems.append("UV layer missing")
    mark("checks: %s" % json.dumps({"crossings": {k: v for k, v in report.items() if k != "added_by_location"}, "tris": tris}))

    # ---- boards: matched before (prepared) / after (returned) ----
    centre = fold_centre                     # the same framing before and after: the prepared star's centroid
    rig = fast_preview.candidate_armature(job["candidate"]["path"])
    segments = t4_donor.bone_segments(rig)
    full = fast_preview.frame_cameras(work, segments, offset)
    cams = {"jewellery": full["jewellery"], "front": full["front"], "three-quarter-front-left": full["three-quarter-front-left"]}
    cams.update(_pendant_cameras(centre))
    _shoot(out_dir, "after", operation, cams, [("candidate", work, "returned"), ("meshy-target", master, "master")], boards)
    rollback.hide_render = False
    _shoot(out_dir, "before", operation, cams, [("candidate", rollback, "rollback")], boards)
    mark("boards")

    verdict = "REFUSED" if problems else "VERIFIED_AWAITING_GARY"
    blend = Path(job["staging"]) / "verified.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend), copy=False, compress=True)
    report_path = stage_report.write_stage_report(blend, "lord_z interactive_handoff verify", extra={"operation_id": operation, "verdict": verdict})
    blend_sha, blend_bytes = common.sha256_file(blend)
    receipt = {
        "schema": VERIFY_SCHEMA, "action": "verify-handoff", "route": "INTERACTIVE_RETOPOLOGY_HANDOFF",
        "operation_id": operation, "avatar_id": job.get("avatar_id"),
        "blender_version": common.blender_version(), "transaction_owner_sha256": owner,
        "writer_provenance": writerprovenance.survey(job["repo_root"]),
        "prepared": {"blend": str(prepared), "sha256": prepared_sha},
        "returned": {"blend": str(returned), "sha256": returned_sha, "bytes": returned_bytes},
        "source": {"blend": str(source), "sha256": source_sha},
        "appearance_authority": {"path": str(glb.path), "sha256": glb_sha},
        "rollback_integrity": {"ok": rollback_ok, "coord_sha256": rb_hash, "source_coord_sha256": src_hash},
        "freeze_proof": freeze, "master_unique_crossings": len(mpairs), "crossings": report,
        "topology": checks, "degenerate_faces": degenerate, "needle_share": share, "triangles": tris, "non_triangles": non_tri,
        "uv": uv_report, "materials": {"prepared": prep_materials, "returned": materials},
        "boards": boards, "verified_blend": {"path": str(blend), "sha256": blend_sha, "bytes": blend_bytes, "stage_report": str(report_path)},
        "timeline": timeline, "problems": problems, "verdict": verdict,
        "approves": "NOTHING. Gary reviews the boards; no UV bake, rig, Unity, promotion or human test follows from this.",
        "seconds": round(time.time() - started, 3), "wrote_blend": True, "mutated_sources": False,
    }
    common.write_json_lf(job["receipt"], receipt, exclusive=True)
    return receipt
