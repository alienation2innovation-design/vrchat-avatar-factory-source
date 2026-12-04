# -*- coding: utf-8 -*-
"""MESHY CUFF SURVEY -- read-only. Gary 2026-09-25 refused the procedural
separate cuff (v11 9c825312) and named the approved Meshy master as the
construction source:

    master blend  builds/_work/lord-beeruz/0.1.0-meshy-master/...blend   7f6fdab0...
    source GLB    builds/_vault/generation/meshy/01a051c4-.../model.glb  54cde75e...

Its cuff was already taken off the master, face for face, by
`lord_z_arm_extract` (`MeshyCuff_<side>`, `MeshyBand_<side>`,
`MeshyArm_<side>`, each face carrying `af_master_face`). Before anything is
written this stage LOOKS at that cuff next to the current parent d45:

  * binds the master, the GLB and the arm-source blend by hash;
  * measures frame agreement (Meshy arm/cuff vertices to d45's surface);
  * measures each Meshy cuff along d45's own limb frame: axial extent,
    angle-binned radius profile, boundary loops, and the same profile of
    d45's body over the same stations;
  * names the materials, images and atlas UV regions that govern the cuff
    faces;
  * renders the SAME camera plan three ways -- Meshy source (arm + band +
    cuff as extracted), d45 parent, and an overlay (d45 clay + Meshy cuff
    textured) -- in textured, clay and wireframe.

Writes images and a receipt. Writes no .blend. Approves nothing.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

from blender_scripts.authoring.lord_z import common
from blender_scripts.authoring.lord_z import render_common
from blender_scripts.authoring.lord_z import wrist_corrected_candidate as CC
from blender_scripts.authoring.lord_z import wrist_clay_silhouette as W

SCHEMA = "af-lord-z-meshy-cuff-survey/1"
SIDES = ("Left", "Right")
MESHY_OBJECTS = ["MeshyArm_%s", "MeshyBand_%s", "MeshyCuff_%s"]


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def run_survey(job: dict) -> dict:
    import bpy
    import bmesh
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    started = time.time()
    timeline = []
    out_dir = Path(job["staging"]) / "stage-meshy-cuff-survey"
    out_dir.mkdir(parents=True, exist_ok=True)

    def mark(w):
        row = {"t_s": round(time.time() - started, 1), "step": w}
        timeline.append(row)
        with open(out_dir / "progress.log", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, default=str) + chr(10))

    subject = Path(job["subject"]["path"])
    subject_sha = _sha(subject)
    if job["subject"].get("sha256") and job["subject"]["sha256"] != subject_sha:
        raise common.JobError("the subject is not the named candidate")
    bind = {}
    for key in ("master", "glb", "arm_source"):
        spec = job[key]
        got = _sha(spec["path"])
        if got != spec["sha256"]:
            raise common.JobError("%s hash mismatch: %s != %s" % (key, got, spec["sha256"]))
        bind[key] = {"path": spec["path"], "sha256": got}
    plan = json.loads(Path(job["camera_plan"]).read_text(encoding="utf-8"))
    if isinstance(plan, dict):
        plan = plan.get("camera_plan") or plan
    mark("bound %s" % sorted(bind))

    bpy.ops.wm.read_homefile(use_empty=True)
    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)
    obj = bpy.data.objects["af_candidate"]
    rig = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    CC._rest(rig)
    bpy.context.view_layer.update()
    names = [n % s for s in SIDES for n in MESHY_OBJECTS]
    with bpy.data.libraries.load(bind["arm_source"]["path"], link=False) as (src, dst):
        dst.objects = [n for n in src.objects if n in names]
    meshy = {}
    for o in dst.objects:
        if o is None:
            continue
        bpy.context.scene.collection.objects.link(o)
        meshy[o.name] = o
    missing = [n for n in names if n not in meshy]
    if missing:
        raise common.JobError("arm-source lacks %s" % missing)
    # the extracted objects carry the master's UVs but no material: the
    # appearance is the MASTER's own material, appended from the bound blend
    with bpy.data.libraries.load(bind["master"]["path"], link=False) as (msrc, mdst):
        master_mats = list(msrc.materials)
        master_objs = list(msrc.objects)
        mdst.materials = list(msrc.materials)
        mdst.objects = [n for n in msrc.objects if n == "Mesh_0"]
    mats_in = [m for m in mdst.materials if m is not None]
    master_material = None
    for m in mats_in:
        if m.node_tree and any(getattr(n, "image", None) is not None for n in m.node_tree.nodes):
            master_material = m
            break
    if master_material is None:
        raise common.JobError("the master carries no image-textured material: %s" % master_mats)
    for o in meshy.values():
        o.data.materials.clear()
        o.data.materials.append(master_material)
    # the WHOLE master, registered into the candidate frame (master minus the
    # recorded registration offset), for the source's own wrist and hand
    from mathutils import Matrix
    master_obj = next((o for o in mdst.objects if o is not None), None)
    if master_obj is None:
        raise common.JobError("the master has no Mesh_0")
    bpy.context.scene.collection.objects.link(master_obj)
    off = np.array(job["registration_offset_mm"], dtype=np.float64) / 1000.0
    master_obj.matrix_world = Matrix.Translation(Vector((-off).tolist())) @ master_obj.matrix_world
    master_obj.name = "af_master_source"
    master_obj.data.materials.clear()
    master_obj.data.materials.append(master_material)
    bpy.context.view_layer.update()
    master_info = {"materials": master_mats, "objects": master_objs, "used": master_material.name,
                   "images": [{"image": n.image.name, "size": list(n.image.size),
                               "feeds": [l.to_socket.name for l in master_material.node_tree.links
                                         if l.from_node == n]}
                              for n in master_material.node_tree.nodes if getattr(n, "image", None) is not None]}
    mark("appended %s; master material %s" % (sorted(meshy), master_info))

    pts_body = CC._world_points(obj)
    me = obj.data
    me.calc_loop_triangles()
    tri_body = np.array([t.vertices[:] for t in me.loop_triangles], dtype=np.int64)
    bvh_body = BVHTree.FromPolygons([tuple(p) for p in pts_body], [tuple(t) for t in tri_body.tolist()],
                                    all_triangles=True, epsilon=0.0)

    def world(o):
        return CC._world_points(o)

    rng = np.random.default_rng(7)
    frame_check = {}
    for n, o in sorted(meshy.items()):
        p = world(o)
        idx = rng.choice(len(p), size=min(4000, len(p)), replace=False)
        d = []
        for i in idx:
            hit = bvh_body.find_nearest(Vector(p[i].tolist()))
            d.append(hit[3] * 1000.0 if hit[0] is not None else np.nan)
        d = np.array(d)
        frame_check[n] = {"samples": int(len(idx)),
                          "to_d45_surface_mm_p50_p90_max": [round(float(np.nanpercentile(d, 50)), 3),
                                                            round(float(np.nanpercentile(d, 90)), 3),
                                                            round(float(np.nanmax(d)), 3)]}
    mark("frame check %s" % {k: v["to_d45_surface_mm_p50_p90_max"] for k, v in frame_check.items()})

    # ---- measurements along d45's own limb frame ------------------------
    frames = {s: W._side_frame(rig, s) for s in SIDES}
    hand_mask = np.zeros(len(me.vertices), dtype=bool)
    names_b = [obj.material_slots[p.material_index].material.name if obj.material_slots[p.material_index].material else "?"
               for p in me.polygons]
    for poly in me.polygons:
        if names_b[poly.index] in W.HAND_MATERIALS:
            hand_mask[list(poly.vertices)] = True
    cuffs = {}
    for side in SIDES:
        fr = frames[side]
        cuff = meshy["MeshyCuff_%s" % side]
        pc = world(cuff)
        s = (pc - fr["station"]) @ fr["axis"] * 1000.0
        lo, hi = float(np.percentile(s, 0.5)), float(np.percentile(s, 99.5))
        allc = np.ones(len(pc), dtype=bool)
        sgn = 1.0 if side == "Left" else -1.0
        mine = (sgn * pts_body[:, 0] > abs(fr["hand_head"][0]) * 0.55) & ~hand_mask
        prof = []
        for st in np.arange(math.floor(lo) - 10.0, math.ceil(hi) + 12.0, 4.0):
            rc, _ = W.binned_radius(pc, allc, fr, float(st), 2.5)
            rb, _ = W.binned_radius(pts_body, mine, fr, float(st), 3.0)
            prof.append({"s_mm": round(float(st), 1),
                         "meshy_cuff_r_mm": round(rc * 1000.0, 2) if rc else None,
                         "d45_body_r_mm": round(rb * 1000.0, 2) if rb else None})
        bm = bmesh.new()
        bm.from_mesh(cuff.data)
        bm.verts.ensure_lookup_table()
        bm.edges.index_update()
        loops = []
        seen = set()
        for e in bm.edges:
            if not e.is_boundary or e.index in seen:
                continue
            # walk one boundary cycle
            cyc, cur, v = [], e, e.verts[0]
            while True:
                seen.add(cur.index)
                cyc.append(v.index)
                v = cur.other_vert(v)
                nxt = [x for x in v.link_edges if x.is_boundary and x.index not in seen]
                if not nxt:
                    break
                cur = nxt[0]
            M = np.array(cuff.matrix_world)
            P = np.array([tuple(bm.verts[i].co) for i in cyc]) @ M[:3, :3].T + M[:3, 3]
            sp = (P - fr["station"]) @ fr["axis"] * 1000.0
            loops.append({"vertices": len(cyc), "s_mm_min_max": [round(float(sp.min()), 1), round(float(sp.max()), 1)]})
        n_boundary = sum(1 for e in bm.edges if e.is_boundary)
        bm.free()
        mats = {}
        cme = cuff.data
        uv = np.empty(len(cme.loops) * 2)
        cme.uv_layers.active.data.foreach_get("uv", uv)
        uv = uv.reshape(-1, 2)
        for poly in cme.polygons:
            m = cuff.material_slots[poly.material_index].material if cuff.material_slots else None
            key = m.name if m else "?"
            row = mats.setdefault(key, {"faces": 0, "uv_min": [9, 9], "uv_max": [-9, -9], "images": []})
            row["faces"] += 1
            q = uv[list(poly.loop_indices)]
            row["uv_min"] = [min(row["uv_min"][0], float(q[:, 0].min())), min(row["uv_min"][1], float(q[:, 1].min()))]
            row["uv_max"] = [max(row["uv_max"][0], float(q[:, 0].max())), max(row["uv_max"][1], float(q[:, 1].max()))]
        for key, row in mats.items():
            m = bpy.data.materials.get(key)
            if m and m.node_tree:
                for n_ in m.node_tree.nodes:
                    if getattr(n_, "image", None) is not None:
                        img = n_.image
                        links = [l.to_socket.name for l in m.node_tree.links if l.from_node == n_]
                        row["images"].append({"image": img.name, "size": list(img.size), "feeds": links})
            row["uv_min"] = [round(x, 4) for x in row["uv_min"]]
            row["uv_max"] = [round(x, 4) for x in row["uv_max"]]
        attrs = [a.name for a in cme.attributes if not a.name.startswith(".")]
        cuffs[side] = {"object": cuff.name, "faces": len(cme.polygons), "vertices": len(cme.vertices),
                       "s_extent_mm_p0_5_p99_5": [round(lo, 2), round(hi, 2)],
                       "axial_length_mm": round(hi - lo, 2),
                       "boundary_edges": n_boundary, "boundary_loops": loops,
                       "materials": mats, "attributes": attrs, "profile": prof}
    mark("measured %s" % {s: c["axial_length_mm"] for s, c in cuffs.items()})

    # ---- the master DISTAL of its cuff: radius and paint class per station --
    img = next(n.image for n in master_material.node_tree.nodes
               if getattr(n, "image", None) is not None
               and any(l.to_socket.name == "Base Color" for l in master_material.node_tree.links if l.from_node == n))
    arr = np.empty(img.size[0] * img.size[1] * img.channels, dtype=np.float32)
    img.pixels.foreach_get(arr)
    arr = arr.reshape(img.size[1], img.size[0], img.channels)
    mm = master_obj.data
    pm = CC._world_points(master_obj)
    muv = np.empty(len(mm.loops) * 2); mm.uv_layers.active.data.foreach_get("uv", muv); muv = muv.reshape(-1, 2)
    fcent = np.empty(len(mm.polygons) * 3); mm.polygons.foreach_get("center", fcent)
    Mw = np.array(master_obj.matrix_world)
    fcent = fcent.reshape(-1, 3) @ Mw[:3, :3].T + Mw[:3, 3]
    loop_start = np.empty(len(mm.polygons), dtype=np.int64); mm.polygons.foreach_get("loop_start", loop_start)
    master_distal = {}
    for side in SIDES:
        fr = frames[side]
        sgn = 1.0 if side == "Left" else -1.0
        fs = (fcent - fr["station"]) @ fr["axis"] * 1000.0
        on = sgn * fcent[:, 0] > abs(fr["hand_head"][0]) * 0.55
        rows_ = []
        for st in np.arange(-150.0, 150.0, 6.0):
            sel = np.nonzero(on & (np.abs(fs - st) <= 3.0))[0]
            if len(sel) < 20:
                continue
            u_ = muv[loop_start[sel]]
            px = arr[(u_[:, 1] % 1 * (arr.shape[0] - 1)).astype(int), (u_[:, 0] % 1 * (arr.shape[1] - 1)).astype(int), :3]
            r_, g_, b_ = px[:, 0], px[:, 1], px[:, 2]
            lum = px.mean(axis=1)
            purple = (b_ > g_ * 1.08) & (r_ > g_ * 1.02)
            pale = (lum > 0.62) & ~purple
            gold = (r_ > 0.45) & (g_ > 0.3) & (b_ < 0.6 * r_)
            dark = lum < 0.12
            pv = np.ones(len(pm), dtype=bool)
            rb, _ = W.binned_radius(pm, (sgn * pm[:, 0] > abs(fr["hand_head"][0]) * 0.55), fr, float(st), 3.0)
            rows_.append({"s_mm": round(float(st), 1), "faces": int(len(sel)),
                          "radius_mm": round(rb * 1000.0, 2) if rb else None,
                          "purple": round(float(purple.mean()), 3), "pale": round(float(pale.mean()), 3),
                          "gold": round(float(gold.mean()), 3), "dark": round(float(dark.mean()), 3)})
        master_distal[side] = rows_
    mark("master distal profile %s" % {s: len(v) for s, v in master_distal.items()})

    # ---- boards: one camera plan, three subjects -------------------------
    board_root = out_dir / "boards"
    meshy_names = sorted(meshy)
    rows = {}
    rows["meshy"] = W.render_set(plan, board_root / "meshy", "meshy", allow=meshy_names)
    rows["d45"] = W.render_set(plan, board_root / "d45", "d45", allow=["af_candidate"])
    rows["master"] = W.render_set(plan, board_root / "master", "master", allow=["af_master_source"])
    # overlay: d45 in a flat grey material, the Meshy cuffs and bands textured
    grey = bpy.data.materials.new("af_survey_grey")
    grey.use_nodes = True
    p_ = next(n for n in grey.node_tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
    p_.inputs["Base Color"].default_value = (0.55, 0.55, 0.58, 1.0)
    saved = [s_.material for s_ in obj.material_slots]
    for s_ in obj.material_slots:
        s_.material = grey
    ov = [p for p in plan if "textured" in p["treatments"]]
    ov = [dict(p, treatments=["textured"]) for p in ov]
    rows["overlay"] = W.render_set(ov, board_root / "overlay", "overlay",
                                   allow=["af_candidate"] + ["MeshyCuff_%s" % s for s in SIDES]
                                   + ["MeshyBand_%s" % s for s in SIDES])
    for s_, m in zip(obj.material_slots, saved):
        s_.material = m
    mark("boards %s" % {k: len(v) for k, v in rows.items()})

    receipt = {
        "schema": SCHEMA, "action": "meshy-cuff-survey", "read_only": True,
        "operation_id": str(job.get("operation_id") or "unset"),
        "subject": {"path": str(subject), "sha256": subject_sha}, "bind": bind,
        "frame_check": frame_check, "cuffs": cuffs, "images": rows, "master_material": master_info,
        "master_distal_profile": master_distal, "registration_offset_mm": job["registration_offset_mm"],
        "camera_plan": plan, "verdict": "SURVEYED", "problems": [],
        "output": {"candidate_written": False, "read_only": True},
        "approves": "NOTHING", "timeline": timeline, "seconds": round(time.time() - started, 1),
    }
    common.write_json_lf(job["receipt"], receipt, exclusive=True)
    return receipt
