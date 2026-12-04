# -*- coding: utf-8 -*-
"""MESHY CUFF TRANSFER -- the approved Meshy master's own cuff, carried onto d45.

Gary 2026-09-25 refused the procedural separate cuff (v11 9c825312) and named
the Meshy master as the construction source (blend 7f6fdab0..., GLB
54cde75e...). The survey (meshy_cuff_survey) showed d45's forearm to be the
master's own retopology in the same frame (Meshy cuff to d45 surface p50
2.5 mm) and the cuff to occupy exactly its source span. So the cuff is
transferred AT ITS SOURCE POSITION, and nothing about it is invented:

  * GEOMETRY. A separate closed garment whose OUTER vertices lie ON the
    master surface: rays from fitted section centres, perpendicular to the
    limb axis, hit the registered master; rows sit at every ridge and valley
    of the master's own cuff profile plus a <= ROW_MAX_MM grid; a thin inner
    shell closes it. The cuff's edges are where the master's paint stops
    being garment (gold / dark cloth) -- measured, not chosen.
  * APPEARANCE. Baked from the master onto the cuff's own UVs (u around,
    v along): base colour as EMISSION (a diffuse bake returns
    albedo x (1 - metallic)), metallic and roughness through the master's
    own channel wiring, and a tangent-space NORMAL map from the full
    1.9 M-face master so the trims keep their relief. The lips take the
    edge rows; the hidden inner shell is flat dark.
  * THE BODY UNDER IT. Every EXPOSED d45 coordinate is unchanged. Only
    vertices covered by the garment move: pushed inward to sit under the
    inner shell, re-weighted to LowerArm, and the fully hidden interior is
    simplified to pay for the garment's triangles. No visible region is
    reclaimed.
  * THE WRIST. d45's hand-integration connector (cuff edge to the P-8k
    hand) takes one straight-edged material: a narrow pale wrap, then the
    hand's purple; the cream hand-texel faces are recoloured.

Proves: exposed coordinates unchanged, body and garments closed, no
intersections at rest and in five poses, bake coverage, textures read
back, and the garment's distance to the master surface. Renders the SAME
camera plan for the master, d45 and the candidate.

Approves nothing. Gary judges appearance.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

from blender_scripts.authoring.lord_z import common
from blender_scripts.authoring.lord_z import wrist_material_diagnostic as MD
from blender_scripts.authoring.lord_z import wrist_corrected_candidate as CC
from blender_scripts.authoring.lord_z import wrist_clay_silhouette as W
from blender_scripts.authoring.lord_z.wrist_cuff_rebuild import zip_by_angle, ordered_boundary_cycles

SCHEMA = "af-lord-z-meshy-cuff-transfer/1"
SIDES = ("Left", "Right")
CEILING = 70000
HAND_MATERIALS = W.HAND_MATERIALS
WRAP_MATERIAL = "af_wrist_wrap"
SKIN_MATERIAL = "af_wrist_skin"

M_AROUND = 32
ROW_MAX_MM = 8.0
ROW_MERGE_MM = 1.2
RIDGE_PROMINENCE_MM = 0.3
RIDGE_FLANK_MM = 1.5
EDGE_BAND_MM = 2.0
TUBE_AROUND = 24
TUBE_INSET_MM = 0.6
THICKNESS_MM = 1.6
CLEARANCE_MM = 0.8
EDGE_GARMENT_FRACTION = 0.5
HIDDEN_MARGIN_MM = 3.0            # body vertices this far inside a cuff edge may move
DECIMATE_MARGIN_MM = 4.0          # only the fully hidden interior is simplified
TEX_W, TEX_H = 2048, 1024     # per cuff, Left then Right stacked in one 2048 x 2048
BAKE_EXTRUSION_MM = 4.0
BAKE_MAX_RAY_MM = 8.0
WRAP_EDGE_SOFT_MM = 0.8

POSES = {
    "rest": {},
    "wrist_bend_30": {"LeftHand": ("Z", 30.0), "RightHand": ("Z", -30.0)},
    "wrist_bend_55": {"LeftHand": ("Z", 55.0), "RightHand": ("Z", -55.0)},
    "fist": {f"{s}{d}{g}": ("Z", -70.0 if s == "Left" else 70.0)
             for s in SIDES for d in ("Index", "Middle", "Ring", "Little")
             for g in ("Proximal", "Intermediate", "Distal")},
    "spread": {**{f"{s}IndexProximal": ("X", 12.0) for s in SIDES},
               **{f"{s}LittleProximal": ("X", -12.0) for s in SIDES}},
    "elbow_bend": {"LeftLowerArm": ("Z", 95.0), "RightLowerArm": ("Z", -95.0)},
}
AXIS_INDEX = {"X": 0, "Y": 1, "Z": 2}


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def choose_rows(s_grid, profile, s_top, s_bot, prominence=RIDGE_PROMINENCE_MM,
                row_max=ROW_MAX_MM, merge=ROW_MERGE_MM):
    """Stations for the garment's rings: both edges, every local extremum of
    the master's own (angle-averaged) profile whose prominence over its
    neighbours within 2 mm exceeds `prominence`, and a fill so no gap
    exceeds `row_max`; stations closer than `merge` collapse."""
    rows = [s_top, s_bot]
    step = float(np.median(np.diff(s_grid)))
    w = max(1, int(round(2.0 / step)))
    for i in range(w, len(profile) - w):
        seg = profile[i - w:i + w + 1]
        if profile[i] == seg.max() and profile[i] - seg.min() > prominence:
            rows.append(float(s_grid[i]))
        elif profile[i] == seg.min() and seg.max() - profile[i] > prominence:
            rows.append(float(s_grid[i]))
    ridges = list(rows[2:])
    rows += [r + d for r in ridges for d in (-RIDGE_FLANK_MM, RIDGE_FLANK_MM)]
    rows = sorted(r for r in rows if s_top <= r <= s_bot)
    filled = [rows[0]]
    for r in rows[1:]:
        gap = r - filled[-1]
        if gap > row_max:
            n = int(math.ceil(gap / row_max))
            filled += [filled[-1] + gap * k / n for k in range(1, n)]
        filled.append(r)
    out = [filled[0]]
    for r in filled[1:]:
        if r - out[-1] >= merge or r == filled[-1]:
            if r == filled[-1] and r - out[-1] < merge:
                out[-1] = r
            else:
                out.append(r)
    return out


def garment_edges(s_bins, garment_fraction, threshold=EDGE_GARMENT_FRACTION):
    """The contiguous run of stations whose paint is mostly garment, the
    longest one: (s_top, s_bot)."""
    on = np.asarray(garment_fraction) >= threshold
    best, cur = None, None
    for i, flag in enumerate(on):
        if flag:
            cur = [i, i] if cur is None else [cur[0], i]
            if best is None or (cur[1] - cur[0]) > (best[1] - best[0]):
                best = list(cur)
        else:
            cur = None
    if best is None:
        return None
    return float(s_bins[best[0]]), float(s_bins[best[1]])


def wrist_band_texture(v_wrap_end, soft, cream, purple, height=512):
    v = (np.arange(height) + 0.5) / height
    t = np.clip((v - (v_wrap_end - soft)) / max(2 * soft, 1e-6), 0.0, 1.0)
    t = t * t * (3 - 2 * t)
    col = np.asarray(cream)[None, :] * (1 - t[:, None]) + np.asarray(purple)[None, :] * t[:, None]
    return np.repeat(col[:, None, :], 4, axis=1)


def is_purple(rgb):
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    return (b > g * 1.08) & (r > g * 1.02)


def run_transfer(job: dict) -> dict:
    import bpy
    import bmesh
    from mathutils import Vector, Matrix
    from mathutils.bvhtree import BVHTree
    common.transaction_owner("lord_z meshy cuff transfer")
    started = time.time()
    timeline = []
    repo_root = Path(job.get("repo_root") or ".")
    out_dir = Path(job["staging"]) / "stage-meshy-cuff-transfer"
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
    for key in ("master", "glb"):
        got = _sha(job[key]["path"])
        if got != job[key]["sha256"]:
            raise common.JobError("%s hash mismatch" % key)
        bind[key] = {"path": job[key]["path"], "sha256": got}
    plan = json.loads(Path(job["camera_plan"]).read_text(encoding="utf-8"))
    off_m = np.array(job["registration_offset_mm"], dtype=np.float64) / 1000.0
    props = W.target_proportions(repo_root)
    refusals = []

    bpy.ops.wm.read_homefile(use_empty=True)
    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)
    obj = bpy.data.objects["af_candidate"]
    rig = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    rig_name = rig.name
    CC._rest(rig)
    me = obj.data
    slot_index = {s.material.name: i for i, s in enumerate(obj.material_slots) if s.material}
    names0 = MD._face_material_names(obj)
    pts0 = CC._world_points(obj)
    hand_mask = np.zeros(len(me.vertices), dtype=bool)
    for poly in me.polygons:
        if names0[poly.index] in HAND_MATERIALS:
            hand_mask[list(poly.vertices)] = True
    tris_before = sum(len(p.vertices) - 2 for p in me.polygons)
    mark("opened %s (%d tris)" % (subject_sha[:12], tris_before))

    # ---- the master, registered, with its own material -------------------
    with bpy.data.libraries.load(bind["master"]["path"], link=False) as (msrc, mdst):
        mdst.materials = list(msrc.materials)
        mdst.objects = [n for n in msrc.objects if n == "Mesh_0"]
    master = next(o for o in mdst.objects if o is not None)
    master_mat = next(m for m in mdst.materials if m is not None and m.node_tree and
                      any(getattr(n, "image", None) is not None for n in m.node_tree.nodes))
    for col in obj.users_collection:
        col.objects.link(master)
    master.matrix_world = Matrix.Translation(Vector((-off_m).tolist())) @ master.matrix_world
    master.name = "af_master_source"
    master.data.materials.clear()
    master.data.materials.append(master_mat)
    bpy.context.view_layer.update()
    Mw = np.array(master.matrix_world)
    Mw_inv = np.linalg.inv(Mw)
    dg = bpy.context.evaluated_depsgraph_get()
    bvh_m = BVHTree.FromObject(master, dg)          # master-local coordinates
    graph = []
    for l in master_mat.node_tree.links:
        graph.append([l.from_node.bl_idname, getattr(l.from_node, "image", None) and l.from_node.image.name,
                      l.from_socket.name, l.to_node.bl_idname, l.to_socket.name])
    mark("master registered; material %s graph %s" % (master_mat.name, graph))

    base_img = None
    for l in master_mat.node_tree.links:
        if l.to_socket.name == "Base Color" and getattr(l.from_node, "image", None) is not None:
            base_img = l.from_node.image
    arr = np.empty(base_img.size[0] * base_img.size[1] * base_img.channels, dtype=np.float32)
    base_img.pixels.foreach_get(arr)
    atlas = arr.reshape(base_img.size[1], base_img.size[0], base_img.channels)[..., :3]

    def ray_master(origin, direction):
        o = Mw_inv[:3, :3] @ origin + Mw_inv[:3, 3]
        d = Mw_inv[:3, :3] @ direction
        nd = float(np.linalg.norm(d))
        hit = bvh_m.ray_cast(Vector(o.tolist()), Vector((d / nd).tolist()), 0.3)
        if hit[0] is None:
            return None
        p = Mw[:3, :3] @ np.array(hit[0]) + Mw[:3, 3]
        return p, int(hit[2])

    muv = np.empty(len(master.data.loops) * 2)
    master.data.uv_layers.active.data.foreach_get("uv", muv)
    muv = muv.reshape(-1, 2)
    mls = np.empty(len(master.data.polygons), dtype=np.int64)
    master.data.polygons.foreach_get("loop_start", mls)

    def paint_at(face_index):
        u_, v_ = muv[mls[face_index]]
        return atlas[int((v_ % 1) * (atlas.shape[0] - 1)), int((u_ % 1) * (atlas.shape[1] - 1))]

    def is_garment_paint(px):
        # everything that is not the skin's purple is garment: the cuff's own
        # pale ornament read as 'not garment' and cut 33 mm off the Left cuff
        r_, g_, b_ = px
        skin = b_ > g_ * 1.08 and r_ > g_ * 1.02 and (r_ + g_ + b_) / 3.0 > 0.2
        return not skin

    # ---- measure each master cuff: edges, centres, radius field -----------
    frames = {s: W._side_frame(rig, s) for s in SIDES}
    layouts = {}
    for side in SIDES:
        fr = frames[side]
        sgn = 1.0 if side == "Left" else -1.0
        mine = sgn * pts0[:, 0] > abs(fr["hand_head"][0]) * 0.55
        L, problem = W.plan_side(side, fr, pts0, mine, hand_mask & mine, props,
                                 W.CUFF_SHORTENING * float(np.mean([W.CUFF_NOW[s][1] - W.CUFF_NOW[s][0]
                                                                     for s in SIDES])))
        if L is None:
            refusals.append(problem)
            continue
        layouts[side] = (L, mine)

    thetas = np.array([-math.pi + 2 * math.pi * (j + 0.5) / M_AROUND for j in range(M_AROUND)])
    cuffs = {}
    for side, (L, mine) in layouts.items():
        fr = frames[side]
        axis, u, v = fr["axis"], fr["u"], fr["v"]
        s_all = (pts0 - fr["station"]) @ axis * 1000.0

        def centre_body(s_mm, mine=mine, s_all=s_all, fr=fr):
            for slab in (3.0, 6.0, 10.0):
                sec = CC._section(pts0, mine & ~hand_mask, fr["station"], fr["axis"], s_mm, band_mm=slab)
                if sec is not None:
                    c = np.asarray(sec["centroid"])
                    off = c - fr["station"]
                    return fr["station"] + (off - fr["axis"] * float(off @ fr["axis"])) + fr["axis"] * (s_mm / 1000.0)
            return None

        # a coarse centre line from the preserved body (the master's retopology)
        s_grid = np.arange(W.CUFF_NOW[side][0] - 25.0, W.CUFF_NOW[side][1] + 25.0, 0.5)
        cs = {}
        for st in np.arange(s_grid[0], s_grid[-1] + 4.0, 4.0):
            c = centre_body(float(st))
            if c is not None:
                cs[float(st)] = c
        ks = np.array(sorted(cs)); cv = np.array([cs[k] for k in ks])

        def centre_at(s_mm, ks=ks, cv=cv, fr=fr):
            c = np.array([np.interp(s_mm, ks, cv[:, i]) for i in range(3)])
            off = c - fr["station"]
            return fr["station"] + (off - fr["axis"] * float(off @ fr["axis"])) + fr["axis"] * (s_mm / 1000.0)

        # rays at every 0.5 mm, 40 angles: radius and paint class
        R = np.full((len(s_grid), M_AROUND), np.nan)
        gfrac = np.zeros(len(s_grid))
        for i, st in enumerate(s_grid):
            c = centre_at(float(st))
            g = 0
            for j, th in enumerate(thetas):
                d = math.cos(th) * u + math.sin(th) * v
                hit = ray_master(c, d)
                if hit is None:
                    continue
                R[i, j] = float(np.linalg.norm(hit[0] - c)) * 1000.0
                g += 1 if is_garment_paint(paint_at(hit[1])) else 0
            gfrac[i] = g / M_AROUND
        edges = garment_edges(s_grid, gfrac)
        if edges is None:
            refusals.append("%s: no garment run in the master's paint" % side)
            continue
        s_top, s_bot = edges
        prof = np.nanmean(R, axis=1)
        rows = choose_rows(s_grid, prof, s_top, s_bot)
        cuffs[side] = {"L": L, "mine": mine, "s_top": s_top, "s_bot": s_bot, "rows": rows,
                       "centre_at": centre_at, "R_grid": R, "s_grid": s_grid, "gfrac": gfrac}
        mark("%s cuff %.1f..%.1f mm, %d rows" % (side, s_top, s_bot, len(rows)))

    _env_cache = {}

    def body_env(side, st, j):
        """The live body's largest radius at station st (+-3 mm) in angle bin
        j and its neighbours, about the cuff's own centre line (mm)."""
        cf = cuffs[side]
        fr = frames[side]
        key = (side, int(round(st * 2)))
        if key not in _env_cache:
            s_all = (pts0 - fr["station"]) @ fr["axis"] * 1000.0
            idx = np.nonzero(cf["mine"] & ~hand_mask & (np.abs(s_all - st) <= 3.0))[0]
            c = cf["centre_at"](st)
            d = pts0[idx] - c
            d = d - np.outer(d @ fr["axis"], fr["axis"])
            th = np.arctan2(d @ fr["v"], d @ fr["u"])
            jb = (((th + math.pi) / (2 * math.pi)) * M_AROUND).astype(int) % M_AROUND
            r = np.linalg.norm(d, axis=1) * 1000.0
            env = np.zeros(M_AROUND)
            for jj in range(M_AROUND):
                sel = r[(jb == jj) | (jb == (jj + 1) % M_AROUND) | (jb == (jj - 1) % M_AROUND)]
                env[jj] = float(sel.max()) if len(sel) else 0.0
            _env_cache[key] = env
        return _env_cache[key][j]

    # ---- build each garment: outer ON the master, inner shell, lips -------
    garment_names, garment_report = [], {}
    for side, cf in cuffs.items():
        fr = frames[side]
        axis, u, v = fr["axis"], fr["u"], fr["v"]
        rows = cf["rows"]
        span = cf["s_bot"] - cf["s_top"]
        outer, outer_r, misses = [], [], 0
        lifted, max_lift = 0, 0.0
        lift_flags = []
        for st in rows:
            c = cf["centre_at"](st)
            ring, rr = [], []
            for j, th in enumerate(thetas):
                d = math.cos(th) * u + math.sin(th) * v
                hit = ray_master(c, d)
                if hit is None:
                    misses += 1
                    rmm = float(np.nanmean(cf["R_grid"][np.argmin(np.abs(cf["s_grid"] - st))]))
                    p = c + d * (rmm / 1000.0)
                else:
                    p = hit[0]
                r_mm = float(np.linalg.norm(p - c)) * 1000.0
                flag = False
                if min(st - cf["s_top"], cf["s_bot"] - st) <= EDGE_BAND_MM + 1.0:
                    # the unmoved edge band of the body must stay under the garment
                    need = body_env(side, st, j) + CLEARANCE_MM + THICKNESS_MM
                    if need > r_mm:
                        lifted += 1
                        max_lift = max(max_lift, need - r_mm)
                        r_mm = need
                        p = c + d * (r_mm / 1000.0)
                        flag = True
                lift_flags.append(flag)
                ring.append(p)
                rr.append(r_mm)
            outer.append(ring)
            outer_r.append(rr)
        # inner shell: THICKNESS_MM inside the outer, at a few stations
        inner_rows = [rows[0]] + [rows[0] + span * k / 3.0 for k in range(1, 3)] + [rows[-1]]

        def outer_radius_at(st, j):
            k = int(np.clip(np.searchsorted(rows, st), 1, len(rows) - 1))
            t = (st - rows[k - 1]) / max(rows[k] - rows[k - 1], 1e-9)
            return outer_r[k - 1][j] * (1 - t) + outer_r[k][j] * t

        inner = []
        for st in inner_rows:
            c = cf["centre_at"](st)
            ring = []
            for j, th in enumerate(thetas):
                d = math.cos(th) * u + math.sin(th) * v
                # never above the outer at any row within the span it covers
                lo = min(outer_r[k][j] for k in range(len(rows)) if abs(rows[k] - st) <= span / 3.0 + 1e-6)
                ring.append(c + d * ((min(outer_radius_at(st, j), lo) - THICKNESS_MM) / 1000.0))
            inner.append(ring)
        # one closed loop of rings: outer proximal->distal, inner distal->proximal
        loop = [(outer[k], "outer", (rows[k] - cf["s_top"]) / span) for k in range(len(rows))]
        loop += [(inner[k], "inner", None) for k in range(len(inner) - 1, -1, -1)]
        gm = bpy.data.meshes.new("af_meshy_cuff_%s" % side)
        bm = bmesh.new()
        uvl = bm.loops.layers.uv.new("UVMap")
        verts = [[bm.verts.new(Vector(p.tolist())) for p in ring] for ring, _k, _v in loop]
        n = len(loop)
        kinds = []
        for k in range(n):
            k2 = (k + 1) % n
            A, B = verts[k], verts[k2]
            ka, kb = loop[k][1], loop[k2][1]
            kind = "outer" if ka == "outer" and kb == "outer" else ("inner" if ka == "inner" and kb == "inner" else "lip")
            for j in range(M_AROUND):
                j2 = (j + 1) % M_AROUND
                for tri in (((k, j), (k2, j), (k2, j2)), ((k, j), (k2, j2), (k, j2))):
                    f = bm.faces.new([verts[a][b] for a, b in tri])
                    f.material_index = 0 if kind != "inner" else 1
                    kinds.append(kind)
                    for lp, (a, b) in zip(f.loops, tri):
                        uu = ((b if not (b == 0 and j == M_AROUND - 1) else M_AROUND) + 0.5) / M_AROUND
                        vv = loop[a][2]
                        if vv is None:
                            # inner rings: the distal one (first inner in the loop) and
                            # the proximal one (last) carry their edge's row, so the
                            # lips repeat the trim; interior inner rings sit in a
                            # thin strip below the band (flat material, never seen)
                            vv = 1.0 if a == len(rows) else (0.0 if a == n - 1 else None)
                        band0 = 0.0 if side == "Left" else 0.5
                        lp[uvl].uv = (uu, band0 + (0.005 if vv is None else 0.02 + 0.46 * vv))
        bm.normal_update()
        if bm.calc_volume(signed=True) < 0:
            bmesh.ops.reverse_faces(bm, faces=list(bm.faces))
        bm.to_mesh(gm)
        bm.free()
        go = bpy.data.objects.new("af_meshy_cuff_%s" % side, gm)
        for col in obj.users_collection:
            col.objects.link(go)
        for poly in gm.polygons:
            poly.use_smooth = True
        cf["object"] = go
        cf["outer_rows_r"] = outer_r
        cf["lift_flags"] = lift_flags
        cf["face_kind"] = kinds
        cf["loop_s"] = [cf["s_top"] + (lv[2] * span if lv[2] is not None else 0.0) for lv in loop]
        cf["inner_rows"] = inner_rows
        garment_names.append(go.name)
        garment_report[side] = {"object": go.name, "triangles": len(gm.polygons),
                                "rows": [round(r, 2) for r in rows], "around": M_AROUND,
                                "s_top_bot_mm": [round(cf["s_top"], 2), round(cf["s_bot"], 2)],
                                "length_mm": round(span, 2), "ray_misses": misses,
                                "edge_vertices_lifted_over_the_body": lifted, "max_lift_mm": round(max_lift, 3)}
    mark("garments %s" % {s: g["triangles"] for s, g in garment_report.items()})

    # ---- the body under each garment: push, simplify, re-weight -----------
    gname = {g.index: g.name for g in obj.vertex_groups}
    deform_bones = {b.name for b in rig.data.bones if b.use_deform}
    hidden_report = {}

    def inner_radius(cf, s, j):
        rows = cf["inner_rows"]
        k = int(np.clip(np.searchsorted(rows, s), 1, len(rows) - 1))
        t = (s - rows[k - 1]) / max(rows[k] - rows[k - 1], 1e-9)
        # inner radius = outer at the inner stations - thickness (as built)
        ro = [min(cf["outer_rows_r"][q][j] for q in range(len(cf["rows"]))
                  if abs(cf["rows"][q] - r_) <= (cf["s_bot"] - cf["s_top"]) / 3.0 + 1e-6) - THICKNESS_MM
              for r_ in (rows[k - 1], rows[k])]
        return ro[0] * (1 - t) + ro[1] * t

    # The body UNDER each garment (method 2: the collapse-decimation of run
    # 183455Z distorted the covered interior up to 20 mm and pierced the
    # garment). Cut the body with two planes EDGE_BAND_MM inside the cuff's
    # edges, delete only the faces between them -- all covered -- and bridge
    # the two cut loops with a coarse tube lying under the inner shell. Every
    # vertex outside the cuff span is untouched; the edge band between each
    # edge and its cut stays, and the garment lifts over it.
    pts1 = CC._world_points(obj)
    exposed = np.ones(len(pts1), dtype=bool)
    for side, cf in cuffs.items():
        fr = frames[side]
        s_all = (pts1 - fr["station"]) @ fr["axis"] * 1000.0
        exposed[np.nonzero(cf["mine"] & ~hand_mask & (s_all > cf["s_top"]) & (s_all < cf["s_bot"]))[0]] = False

    def exposed_digest(pts, mask):
        rows_ = np.round(pts[mask], 6)
        order = np.lexsort(rows_.T[::-1])
        return {"vertices": int(mask.sum()), "positions_sha256": hashlib.sha256(rows_[order].tobytes()).hexdigest()}

    exposed_before = exposed_digest(pts1, exposed)
    exposed_keyset = set(map(tuple, np.round(pts1[exposed], 6)))
    M_b = np.array(obj.matrix_world)
    Minv_b = np.linalg.inv(M_b)
    hand_slots = {i for i, s_ in enumerate(obj.material_slots) if s_.material and s_.material.name in HAND_MATERIALS}
    bm = bmesh.new()
    bm.from_mesh(me)
    deform_l = bm.verts.layers.deform.verify()
    tris_before_cut = sum(len(f.verts) - 2 for f in bm.faces)

    def wpos(bv):
        return M_b[:3, :3] @ np.array(bv.co) + M_b[:3, 3]

    hidden_report = {}
    new_faces_all = []
    for side, cf in cuffs.items():
        fr = frames[side]
        sgn = 1.0 if side == "Left" else -1.0
        axis = fr["axis"]
        cuts = (cf["s_top"] + EDGE_BAND_MM, cf["s_bot"] - EDGE_BAND_MM)

        def s_of(p):
            return float((p - fr["station"]) @ axis * 1000.0)

        def on_side(p):
            return sgn * p[0] > abs(fr["hand_head"][0]) * 0.55

        for st in cuts:
            slab = [f for f in bm.faces if f.material_index not in hand_slots
                    and all(on_side(wpos(v_)) for v_ in f.verts)
                    and min(s_of(wpos(v_)) for v_ in f.verts) < st < max(s_of(wpos(v_)) for v_ in f.verts)]
            geom = list({x for f in slab for x in list(f.verts) + list(f.edges)}) + slab
            pw = fr["station"] + axis * (st / 1000.0)
            co_l = Minv_b[:3, :3] @ pw + Minv_b[:3, 3]
            no_l = M_b[:3, :3].T @ axis
            bmesh.ops.bisect_plane(bm, geom=geom, dist=1e-7, plane_co=Vector(co_l.tolist()),
                                   plane_no=Vector(no_l.tolist()))
        dele = []
        for f in bm.faces:
            if f.material_index in hand_slots:
                continue
            ps = [wpos(v_) for v_ in f.verts]
            if not all(on_side(p_) for p_ in ps):
                continue
            c = sum(ps) / len(ps)
            if cuts[0] < s_of(c) < cuts[1]:
                dele.append(f)
        removed = sum(len(f.verts) - 2 for f in dele)
        bmesh.ops.delete(bm, geom=dele, context="FACES_ONLY")
        bmesh.ops.delete(bm, geom=[v_ for v_ in bm.verts if not v_.link_faces], context="VERTS")
        bmesh.ops.delete(bm, geom=[e for e in bm.edges if not e.link_faces], context="EDGES")
        cycles, why = ordered_boundary_cycles(bm)
        if cycles is None:
            refusals.append("%s: after the cut: %s" % (side, why))
            continue
        mine_c = [cy for cy in cycles if on_side(np.mean([wpos(v_) for v_ in cy], axis=0))]
        if len(mine_c) != 2:
            refusals.append("%s: expected 2 cut loops, found %d" % (side, len(mine_c)))
            continue
        mine_c.sort(key=lambda cy: np.mean([s_of(wpos(v_)) for v_ in cy]))

        def thetas_of(cy):
            out = []
            for v_ in cy:
                p = wpos(v_)
                c = cf["centre_at"](s_of(p))
                d = p - c
                d = d - axis * float(d @ axis)
                out.append(math.atan2(float(d @ fr["v"]), float(d @ fr["u"])))
            return out

        def ordered(cy):
            th = thetas_of(cy)
            steps = [((th[(k + 1) % len(th)] - th[k] + math.pi) % (2 * math.pi)) - math.pi for k in range(len(th))]
            if sum(steps) < 0:
                cy = list(reversed(cy))
                th = thetas_of(cy)
            return cy, th

        loopP, thP = ordered(mine_c[0])
        loopH, thH = ordered(mine_c[1])
        g_low = obj.vertex_groups.get(side + "LowerArm").index
        tube_st = list(np.linspace(cuts[0] + 3.0, cuts[1] - 3.0, 4))
        tube_th = [-math.pi + 2 * math.pi * (k + 0.5) / TUBE_AROUND for k in range(TUBE_AROUND)]
        rings = []
        for st in tube_st:
            c = cf["centre_at"](st)
            ring = []
            for th in tube_th:
                j = int(((th + math.pi) / (2 * math.pi)) * M_AROUND) % M_AROUND
                r = inner_radius(cf, st, j) - CLEARANCE_MM - TUBE_INSET_MM
                d = math.cos(th) * fr["u"] + math.sin(th) * fr["v"]
                pw = c + d * (r / 1000.0)
                bv = bm.verts.new(Vector((Minv_b[:3, :3] @ pw + Minv_b[:3, 3]).tolist()))
                bv[deform_l][g_low] = 1.0
                ring.append(bv)
            rings.append(ring)

        def add_tri(vs):
            if len({id(x) for x in vs}) != 3:
                return None
            p = [wpos(x) for x in vs]
            n_ = np.cross(p[1] - p[0], p[2] - p[0])
            c = sum(p) / 3.0
            out_dir = c - cf["centre_at"](s_of(c))
            out_dir = out_dir - axis * float(out_dir @ axis)
            if float(n_ @ out_dir) < 0:
                vs = [vs[0], vs[2], vs[1]]
            try:
                f = bm.faces.new(vs)
            except ValueError:
                return None
            f.smooth = True
            new_faces_all.append(f)
            return f

        worst = []
        for loop_v, loop_th, ring in ((loopP, thP, rings[0]), (loopH, thH, rings[-1])):
            tris_, w_ = zip_by_angle(loop_th, tube_th)
            worst.append(round(w_, 2))
            for t_ in tris_:
                add_tri([(loop_v if tag == "a" else ring)[k] for tag, k in t_])
        for k in range(len(rings) - 1):
            A, B = rings[k], rings[k + 1]
            for j in range(TUBE_AROUND):
                j2 = (j + 1) % TUBE_AROUND
                add_tri([A[j], B[j], B[j2]])
                add_tri([A[j], B[j2], A[j2]])
        # the edge band (between each edge and its cut) is covered: LowerArm
        band_n = 0
        for v_ in bm.verts:
            p = wpos(v_)
            if not on_side(p):
                continue
            s_v = s_of(p)
            if cf["s_top"] < s_v < cf["s_bot"]:
                w_now = v_[deform_l]
                for g_ in list(w_now.keys()):
                    if gname.get(g_) in deform_bones:
                        del w_now[g_]
                w_now[g_low] = 1.0
                band_n += 1
        hidden_report[side] = {"cut_stations_mm": [round(x, 2) for x in cuts], "triangles_removed": removed,
                               "tube_rings": len(rings), "tube_around": TUBE_AROUND,
                               "zipper_worst_deg": worst, "covered_vertices_reweighted": band_n,
                               "loop_vertices": [len(loopP), len(loopH)]}
    # winding agreement between each new face and its neighbours (bounded)
    disagree = 0
    for f in new_faces_all:
        if not f.is_valid:
            continue
        vs = list(f.verts)
        for k in range(3):
            x, y = vs[k], vs[(k + 1) % 3]
            e_ = bm.edges.get((x, y))
            if e_ is None:
                continue
            for g_ in e_.link_faces:
                if g_ is f:
                    continue
                gv = list(g_.verts)
                i_ = gv.index(x)
                if gv[(i_ + 1) % len(gv)] == y:
                    disagree += 1
    bm.to_mesh(me)
    bm.free()
    me.update()
    tris_after_cut = sum(len(p.vertices) - 2 for p in me.polygons)
    reclaim = {"body_triangles_before": tris_before_cut, "after": tris_after_cut,
               "garment_triangles": sum(g["triangles"] for g in garment_report.values()),
               "new_faces_winding_disagreements": disagree}
    if disagree:
        refusals.append("%d shared edges of the hidden tube run the same way in both faces" % disagree)
    mark("hidden body %s reclaim %s" % (hidden_report, reclaim))



    # ---- the master's appearance, SAMPLED texel by texel -------------------
    # A Cycles selected-to-active bake streaked along the arm and left holes
    # (run 182559Z): a closed shell is not ray-baked from an open master
    # surface. Every texel of the outer band is a known (angle, station); a
    # ray from the centre line at that angle and station hits the master, and
    # the master's own UV at the hit gives base colour, metallic and
    # roughness; the master's interpolated normal, expressed in the cuff's
    # tangent frame (T around, B along, N out), is the normal map.
    bake_report, bake_images = {}, {}
    try:
        def image_pixels(img):
            a_ = np.empty(img.size[0] * img.size[1] * img.channels, dtype=np.float32)
            img.pixels.foreach_get(a_)
            return a_.reshape(img.size[1], img.size[0], img.channels)

        links = master_mat.node_tree.links
        base_px = atlas
        mr_img = None
        mr_ch = {}
        for l in links:
            if l.to_socket.name in ("Metallic", "Roughness") and l.from_node.bl_idname == "ShaderNodeSeparateColor":
                up = next((x for x in links if x.to_node == l.from_node and getattr(x.from_node, "image", None) is not None), None)
                if up is not None:
                    mr_img = up.from_node.image
                    mr_ch[l.to_socket.name] = {"Red": 0, "Green": 1, "Blue": 2}[l.from_socket.name]
        mr_px = image_pixels(mr_img)[..., :3] if mr_img is not None else None
        bake_report["sources"] = {"base": base_img.name, "metallic_roughness": getattr(mr_img, "name", None),
                                  "channels": mr_ch}
        mv = np.empty(len(master.data.vertices) * 3); master.data.vertices.foreach_get("co", mv); mv = mv.reshape(-1, 3)
        mn = np.empty(len(master.data.vertices) * 3); master.data.vertices.foreach_get("normal", mn); mn = mn.reshape(-1, 3)
        mpv = np.empty(len(master.data.polygons) * 3, dtype=np.int64)
        master.data.polygons.foreach_get("vertices", mpv)
        mpv = mpv.reshape(-1, 3)
        R3 = Mw[:3, :3]

        def sample(img_px, uv):
            h_, w_ = img_px.shape[:2]
            x = (uv[:, 0] % 1.0) * (w_ - 1)
            y = (uv[:, 1] % 1.0) * (h_ - 1)
            x0 = np.floor(x).astype(int); y0 = np.floor(y).astype(int)
            x1 = np.minimum(x0 + 1, w_ - 1); y1 = np.minimum(y0 + 1, h_ - 1)
            fx = (x - x0)[:, None]; fy = (y - y0)[:, None]
            return (img_px[y0, x0] * (1 - fx) * (1 - fy) + img_px[y0, x1] * fx * (1 - fy)
                    + img_px[y1, x0] * (1 - fx) * fy + img_px[y1, x1] * fx * fy)

        out_c = np.zeros((2 * TEX_H, TEX_W, 3), dtype=np.float32)
        out_m = np.zeros((2 * TEX_H, TEX_W), dtype=np.float32)
        out_r = np.full((2 * TEX_H, TEX_W), 0.5, dtype=np.float32)
        out_n = np.zeros((2 * TEX_H, TEX_W, 3), dtype=np.float32)
        out_n[..., 2] = 1.0
        misses_tex = {}
        for side, cf in cuffs.items():
            fr = frames[side]
            axis_, u_, v_ = fr["axis"], fr["u"], fr["v"]
            band0 = 0 if side == "Left" else TEX_H
            span = cf["s_bot"] - cf["s_top"]
            rows_v = np.arange(TEX_H)
            # texel row -> v in [0,1] of the texture half -> garment v
            vv = (rows_v + 0.5) / TEX_H                      # 0..1 in this half
            gv = (vv - 0.04) / 0.92                          # band is 0.02..0.48 of the full image
            uvs, faces, hits_uvw, tex_idx, frames_tbn = [], [], [], [], []
            miss = 0
            for ri in range(TEX_H):
                if not (0.0 <= gv[ri] <= 1.0):
                    continue
                st = cf["s_top"] + gv[ri] * span
                c = cf["centre_at"](st)
                c_l = Mw_inv[:3, :3] @ c + Mw_inv[:3, 3]
                for ci in range(TEX_W):
                    th = -math.pi + 2 * math.pi * ((ci + 0.5) / TEX_W) * 1.0
                    # u in the garment was (j + 0.5) / M at th_j = -pi + 2 pi (j + 0.5) / M
                    d = math.cos(th) * u_ + math.sin(th) * v_
                    d_l = Mw_inv[:3, :3] @ d
                    hit = bvh_m.ray_cast(Vector(c_l.tolist()), Vector((d_l / np.linalg.norm(d_l)).tolist()), 0.3)
                    if hit[0] is None:
                        miss += 1
                        continue
                    fi = int(hit[2])
                    tri = mpv[fi]
                    P = np.array(hit[0])
                    A_, B_, C_ = mv[tri[0]], mv[tri[1]], mv[tri[2]]
                    v0, v1, v2 = B_ - A_, C_ - A_, P - A_
                    d00, d01, d11 = v0 @ v0, v0 @ v1, v1 @ v1
                    d20, d21 = v2 @ v0, v2 @ v1
                    den = d00 * d11 - d01 * d01
                    if abs(den) < 1e-20:
                        wb = np.array([1.0, 0.0, 0.0])
                    else:
                        bv_ = (d11 * d20 - d01 * d21) / den
                        bw_ = (d00 * d21 - d01 * d20) / den
                        wb = np.array([1 - bv_ - bw_, bv_, bw_])
                    ls = mls[fi]
                    uv = wb[0] * muv[ls] + wb[1] * muv[ls + 1] + wb[2] * muv[ls + 2]
                    nrm = wb[0] * mn[tri[0]] + wb[1] * mn[tri[1]] + wb[2] * mn[tri[2]]
                    nrm = R3 @ nrm
                    nrm = nrm / max(np.linalg.norm(nrm), 1e-12)
                    T = -math.sin(th) * u_ + math.cos(th) * v_
                    N = d
                    B = np.cross(N, T)
                    uvs.append(uv)
                    tex_idx.append((band0 + ri, ci))
                    frames_tbn.append((float(nrm @ T), float(nrm @ B), float(nrm @ N)))
            misses_tex[side] = miss
            uvs = np.array(uvs)
            ti = np.array(tex_idx)
            col = sample(base_px, uvs)
            out_c[ti[:, 0], ti[:, 1]] = col[:, :3]
            if mr_px is not None:
                mr = sample(mr_px, uvs)
                if "Metallic" in mr_ch:
                    out_m[ti[:, 0], ti[:, 1]] = mr[:, mr_ch["Metallic"]]
                if "Roughness" in mr_ch:
                    out_r[ti[:, 0], ti[:, 1]] = mr[:, mr_ch["Roughness"]]
            tbn = np.array(frames_tbn)
            out_n[ti[:, 0], ti[:, 1]] = tbn
            # the lips and edge rows: replicate the first/last band rows outward
            first = int(band0 + np.argmax((gv >= 0.0)))
            last = int(band0 + TEX_H - 1 - np.argmax((gv[::-1] <= 1.0)))
            out_c[band0:first] = out_c[first]; out_c[last + 1:band0 + TEX_H] = out_c[last]
            out_m[band0:first] = out_m[first]; out_m[last + 1:band0 + TEX_H] = out_m[last]
            out_r[band0:first] = out_r[first]; out_r[last + 1:band0 + TEX_H] = out_r[last]
            out_n[band0:first] = out_n[first]; out_n[last + 1:band0 + TEX_H] = out_n[last]
        bake_report["texel_misses"] = misses_tex
        bake_report["outer_band_unbaked_fraction"] = round(
            float(sum(misses_tex.values())) / float(2 * TEX_W * TEX_H * 0.92), 6)
        enc_n = np.clip(out_n * 0.5 + 0.5, 0.0, 1.0)

        def write_image(name, arr, colorspace):
            h_, w_ = arr.shape[:2]
            img = bpy.data.images.new(name, w_, h_, alpha=False)
            img.colorspace_settings.name = colorspace
            rgba = np.ones((h_, w_, 4), dtype=np.float32)
            rgba[..., :3] = arr if arr.ndim == 3 else arr[..., None]
            img.pixels.foreach_set(rgba.ravel())
            img.update()
            path = out_dir / ("%s.png" % name)
            img.filepath_raw = str(path); img.file_format = "PNG"; img.save()
            img.source = "FILE"; img.reload(); img.pack()
            back = np.empty(w_ * h_ * 4, dtype=np.float32); img.pixels.foreach_get(back)
            bake_images[name] = {"path": str(path), "sha256": _sha(path),
                                 "written_mean": round(float(rgba[..., :3].mean()), 4),
                                 "read_back_mean": round(float(back.reshape(h_, w_, 4)[..., :3].mean()), 4)}
            return img

        # base colour texels come from an sRGB image read as linear floats by
        # Blender; write them back through an sRGB image unchanged
        img_c = write_image("af_meshy_cuff_base", out_c, "sRGB")
        img_m = write_image("af_meshy_cuff_metallic", out_m, "Non-Color")
        img_r = write_image("af_meshy_cuff_roughness", out_r, "Non-Color")
        img_n = write_image("af_meshy_cuff_normal", enc_n, "Non-Color")
        garments = [cuffs[s_]["object"] for s_ in cuffs]
        target_mat = bpy.data.materials.new("af_meshy_cuff")
        target_mat.use_nodes = True
        tnt = target_mat.node_tree
        for n_ in list(tnt.nodes):
            tnt.nodes.remove(n_)
        out = tnt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = tnt.nodes.new("ShaderNodeBsdfPrincipled")
        tc = tnt.nodes.new("ShaderNodeTexImage"); tc.image = img_c
        tm = tnt.nodes.new("ShaderNodeTexImage"); tm.image = img_m
        tr = tnt.nodes.new("ShaderNodeTexImage"); tr.image = img_r
        tn = tnt.nodes.new("ShaderNodeTexImage"); tn.image = img_n
        nm = tnt.nodes.new("ShaderNodeNormalMap")
        tnt.links.new(tc.outputs["Color"], bsdf.inputs["Base Color"])
        tnt.links.new(tm.outputs["Color"], bsdf.inputs["Metallic"])
        tnt.links.new(tr.outputs["Color"], bsdf.inputs["Roughness"])
        tnt.links.new(tn.outputs["Color"], nm.inputs["Color"])
        tnt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
        tnt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
        inner_mat = bpy.data.materials.new("af_meshy_cuff_inner")
        inner_mat.use_nodes = True
        ip = next(n_ for n_ in inner_mat.node_tree.nodes if n_.bl_idname == "ShaderNodeBsdfPrincipled")
        ip.inputs["Base Color"].default_value = (0.01, 0.01, 0.012, 1.0)
        for go in garments:
            go.data.materials.clear()
            go.data.materials.append(target_mat)
            go.data.materials.append(inner_mat)
    except Exception:                                            # pragma: no cover
        import traceback
        bake_report["error"] = traceback.format_exc()
        refusals.append("appearance sampling failed")
    mark("bake %s" % {k: v for k, v in bake_report.items() if k != "error"})

    # ---- the wrist connector: narrow pale wrap, then the hand's purple -----
    pts3 = CC._world_points(obj)
    names3 = MD._face_material_names(obj)
    uv_layer = me.uv_layers["UVMap"]
    uv3 = np.empty(len(me.loops) * 2); uv_layer.data.foreach_get("uv", uv3); uv3 = uv3.reshape(-1, 2)
    pix = {}

    def texel(mname, uvc):
        m = bpy.data.materials.get(mname)
        img = next((n_.image for n_ in m.node_tree.nodes if getattr(n_, "image", None) is not None), None) \
            if m and m.node_tree else None
        if img is None or not img.size[0]:
            return None
        if img.name not in pix:
            a_ = np.empty(img.size[0] * img.size[1] * img.channels, dtype=np.float32)
            img.pixels.foreach_get(a_)
            pix[img.name] = a_.reshape(img.size[1], img.size[0], img.channels)
        a_ = pix[img.name]
        return a_[int((uvc[1] % 1) * (a_.shape[0] - 1)), int((uvc[0] % 1) * (a_.shape[1] - 1)), :3]

    def side_s(p):
        for side, cf in cuffs.items():
            fr = frames[side]
            sgn = 1.0 if side == "Left" else -1.0
            if sgn * p[0] > abs(fr["hand_head"][0]) * 0.55:
                return side, float((p - fr["station"]) @ fr["axis"] * 1000.0)
        return None, None

    hand_rgb = []
    for poly in me.polygons:
        if names3[poly.index] not in HAND_MATERIALS:
            continue
        sd, s = side_s(pts3[list(poly.vertices)].mean(axis=0))
        if sd and cuffs[sd]["L"]["hand_root_s_mm"] + 8.0 < s < cuffs[sd]["L"]["hand_root_s_mm"] + 30.0:
            t = texel(names3[poly.index], uv3[list(poly.loop_indices)].mean(axis=0))
            if t is not None and is_purple(np.asarray(t)[None])[0]:
                hand_rgb.append(t)
    purple = np.median(np.array(hand_rgb), axis=0) if hand_rgb else np.array([0.72, 0.45, 0.85])
    cream = np.array([0.93, 0.89, 0.76])
    wrist_report = {}
    for side, cf in cuffs.items():
        L = cf["L"]
        s_lo, s_hi = cf["s_bot"] - 6.0, L["hand_root_s_mm"] + 6.0
        v_wrap = (L["wrap_distal_mm"] - s_lo) / (s_hi - s_lo)
        arr_ = wrist_band_texture(v_wrap, WRAP_EDGE_SOFT_MM / (s_hi - s_lo), cream, purple)
        img = bpy.data.images.new("af_wrist_band_%s" % side, 4, 512, alpha=False)
        img.colorspace_settings.name = "sRGB"
        rgba = np.ones((512, 4, 4), dtype=np.float32); rgba[..., :3] = arr_
        img.pixels.foreach_set(rgba.ravel())
        img.update()
        path = out_dir / ("af_wrist_band_%s.png" % side)
        img.filepath_raw = str(path); img.file_format = "PNG"; img.save(); img.source = "FILE"; img.reload(); img.pack()
        m = bpy.data.materials.new("af_wrist_band_%s" % side)
        m.use_nodes = True
        p_ = next(n_ for n_ in m.node_tree.nodes if n_.bl_idname == "ShaderNodeBsdfPrincipled")
        tx = m.node_tree.nodes.new("ShaderNodeTexImage"); tx.image = img
        m.node_tree.links.new(tx.outputs["Color"], p_.inputs["Base Color"])
        p_.inputs["Roughness"].default_value = 0.6
        me.materials.append(m)
        slot = len(me.materials) - 1
        faces = cream_faces = 0
        for poly in me.polygons:
            nm = names3[poly.index]
            vs = list(poly.vertices)
            sd, s = side_s(pts3[vs].mean(axis=0))
            if sd != side or not (s_lo < s < s_hi):
                continue
            take = nm in (WRAP_MATERIAL, SKIN_MATERIAL) or nm.startswith("Material_0.medallion") or nm.startswith("LB_")
            if nm in HAND_MATERIALS:
                t = texel(nm, uv3[list(poly.loop_indices)].mean(axis=0))
                take = t is not None and not is_purple(np.asarray(t)[None])[0] and s < L["hand_root_s_mm"] + 6.0
                cream_faces += 1 if take else 0
            if take:
                poly.material_index = slot
                for vi, li in zip(vs, poly.loop_indices):
                    _sd, sv = side_s(pts3[vi])
                    uv_layer.data[li].uv = (0.5, min(max((sv - s_lo) / (s_hi - s_lo), 0.0), 1.0))
                faces += 1
        wrist_report[side] = {"faces": faces, "cream_hand_faces": cream_faces,
                              "wrap_s_mm": [round(cf["s_bot"], 2), round(L["wrap_distal_mm"], 2)],
                              "purple_srgb": [round(float(x), 4) for x in purple]}
    me.update()
    mark("wrist %s" % wrist_report)

    # ---- garments: rigid to LowerArm --------------------------------------
    for side, cf in cuffs.items():
        go = cf["object"]
        go.parent = rig
        go.matrix_parent_inverse = rig.matrix_world.inverted()
        vg = go.vertex_groups.new(name=side + "LowerArm")
        vg.add(list(range(len(go.data.vertices))), 1.0, "REPLACE")
        am = go.modifiers.new("Armature", "ARMATURE")
        am.object = rig

    # ---- proofs ------------------------------------------------------------
    def eval_mesh(o):
        dg_ = bpy.context.evaluated_depsgraph_get()
        ev = o.evaluated_get(dg_)
        m_ = ev.to_mesh()
        c_ = np.empty(len(m_.vertices) * 3); m_.vertices.foreach_get("co", c_)
        mw = np.array(ev.matrix_world)
        p = c_.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3]
        m_.calc_loop_triangles()
        t = np.array([tt.vertices[:] for tt in m_.loop_triangles], dtype=np.int64)
        ev.to_mesh_clear()
        return p, t

    def tree(p, t):
        return BVHTree.FromPolygons([tuple(x) for x in p], [tuple(x) for x in t.tolist()], all_triangles=True)

    def apply_pose(name):
        for pb in rig.pose.bones:
            pb.rotation_mode = "XYZ"
            pb.rotation_euler = (0.0, 0.0, 0.0); pb.location = (0.0, 0.0, 0.0); pb.scale = (1.0, 1.0, 1.0)
        for bn, (ax, deg) in POSES[name].items():
            pb = rig.pose.bones.get(bn)
            if pb is not None:
                e = list(pb.rotation_euler); e[AXIS_INDEX[ax]] = math.radians(deg); pb.rotation_euler = e
        bpy.context.view_layer.update()

    master.hide_viewport = True
    pose_report = {}
    for pname in POSES:
        apply_pose(pname)
        bp, bt = eval_mesh(obj)
        btree = tree(bp, bt)
        row = {}
        for gn in garment_names:
            gp, gt = eval_mesh(bpy.data.objects[gn])
            gtr = tree(gp, gt)
            selfp = [1 for a_, b_ in gtr.overlap(gtr) if a_ < b_ and not (set(gt[a_]) & set(gt[b_]))]
            pairs = gtr.overlap(btree)
            row[gn] = {"garment_x_body": len(pairs), "garment_self": len(selfp)}
            if pname == "rest" and pairs:
                sd_ = gn.rsplit("_", 1)[-1]
                kinds_ = cuffs[sd_]["face_kind"]
                by = {}
                for fa, _fb in pairs:
                    k_ = kinds_[fa] if fa < len(kinds_) else "?"
                    ring_k = fa // (2 * M_AROUND)
                    s_k = round(cuffs[sd_]["loop_s"][ring_k], 1) if ring_k < len(cuffs[sd_]["loop_s"]) else None
                    key_ = "%s@%s" % (k_, s_k)
                    by[key_] = by.get(key_, 0) + 1
                row[gn]["where"] = dict(sorted(by.items(), key=lambda kv: -kv[1])[:12])
        pose_report[pname] = row
    apply_pose("rest")
    master.hide_viewport = False
    mark("poses %s" % {p: {g: r["garment_x_body"] for g, r in v.items()} for p, v in pose_report.items()})

    def topology(mesh):
        bm_ = bmesh.new(); bm_.from_mesh(mesh)
        out = {"boundary_edges": sum(1 for e in bm_.edges if e.is_boundary),
               "non_manifold_edges": sum(1 for e in bm_.edges if not e.is_manifold and not e.is_boundary),
               "signed_volume_m3": round(float(bm_.calc_volume(signed=True)), 9)}
        bm_.free()
        return out

    pts4 = CC._world_points(obj)
    # exposed digest AFTER: the same exposed set is identified by position
    now_keys = np.array([tuple(r) in exposed_keyset for r in np.round(pts4, 6)])
    exposed_after = exposed_digest(pts4, now_keys)
    fidelity = {}
    for side, cf in cuffs.items():
        go = cf["object"]
        gp = CC._world_points(go)
        d = []
        for p, lf in zip(gp[: M_AROUND * len(cf["rows"])], cf["lift_flags"]):
            if lf:
                continue                  # lifted over the live body on purpose; reported separately
            o = Mw_inv[:3, :3] @ p + Mw_inv[:3, 3]
            loc, _n, _i, dist = bvh_m.find_nearest(Vector(o.tolist()))
            d.append(dist * 1000.0 if loc is not None else np.nan)
        fidelity[side] = {"outer_vertex_to_master_mm_p50_p99_max": [round(float(np.nanpercentile(d, 50)), 4),
                                                                   round(float(np.nanpercentile(d, 99)), 4),
                                                                   round(float(np.nanmax(d)), 4)]}
    tris_after = sum(len(p.vertices) - 2 for p in me.polygons) + sum(len(bpy.data.objects[g].data.polygons)
                                                                    for g in garment_names)
    gates = []

    def gate(name, ok, detail):
        gates.append({"gate": name, "status": "PASS" if ok else "FAIL", "measured": detail})

    gate("triangle_ceiling", tris_after <= CEILING, {"triangles": tris_after})
    gate("every_exposed_body_coordinate_unchanged", exposed_after == exposed_before,
         {"before": exposed_before, "after": exposed_after})
    tb = topology(me)
    gate("body_closed_manifold", tb["boundary_edges"] == 0 and tb["non_manifold_edges"] == 0, tb)
    for gn in garment_names:
        tg = topology(bpy.data.objects[gn].data)
        gate("%s_closed_manifold_outward" % gn,
             tg["boundary_edges"] == 0 and tg["non_manifold_edges"] == 0 and tg["signed_volume_m3"] > 0, tg)
    for pname, row in pose_report.items():
        gate("no_garment_intersections_%s" % pname,
             all(r["garment_x_body"] == 0 and r["garment_self"] == 0 for r in row.values()), row)
    for side, f in fidelity.items():
        pass
    for side, f in fidelity.items():
        gate("%s_outer_on_the_master_surface" % side, f["outer_vertex_to_master_mm_p50_p99_max"][1] <= 0.5, f)
    gate("bake_covered_the_outer_band", bake_report.get("outer_band_unbaked_fraction", 1.0) <= 0.01,
         {"unbaked": bake_report.get("outer_band_unbaked_fraction")})
    gate("sampled_textures_written_and_read_back",
         len(bake_images) == 4 and all(v_["read_back_mean"] > 0.01 and abs(v_["read_back_mean"] - v_["written_mean"]) < 0.02
                                       for v_ in bake_images.values()), bake_images)
    fails = [g["gate"] for g in gates if g["status"] == "FAIL"]
    mark("gates %d FAIL %s" % (len(fails), fails))

    verdict = "MESHY_CUFF_CANDIDATE_BUILT" if not (fails or refusals) else "REFUSED"
    master.hide_render = True
    stem = "candidate" if verdict != "REFUSED" else "REFUSED-meshy-cuff"
    # the registered master is scaffolding: it never ships
    bpy.data.objects.remove(master, do_unlink=True)
    out_blend = out_dir / ("%s.blend" % stem)
    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend), copy=True)
    cand_sha = _sha(out_blend)
    mark("saved %s" % cand_sha[:12])

    rows_new, rows_d45, rows_master, render_error = {}, {}, {}, None
    scene = bpy.context.scene
    try:
        scene.render.engine = "BLENDER_EEVEE_NEXT"
        rows_new = W.render_set(plan, out_dir / "boards" / "candidate", "new", allow=["af_candidate"] + garment_names)
        bpy.ops.wm.read_homefile(use_empty=True)
        bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)
        CC._rest(next(o for o in bpy.data.objects if o.type == "ARMATURE"))
        rows_d45 = W.render_set(plan, out_dir / "boards" / "d45", "d45")
        with bpy.data.libraries.load(bind["master"]["path"], link=False) as (msrc, mdst):
            mdst.materials = list(msrc.materials)
            mdst.objects = [n_ for n_ in msrc.objects if n_ == "Mesh_0"]
        mo = next(o for o in mdst.objects if o is not None)
        mm_ = next(m for m in mdst.materials if m is not None and m.node_tree and
                   any(getattr(n_, "image", None) is not None for n_ in m.node_tree.nodes))
        bpy.context.scene.collection.objects.link(mo)
        mo.matrix_world = Matrix.Translation(Vector((-off_m).tolist())) @ mo.matrix_world
        mo.name = "af_master_source"
        mo.data.materials.clear(); mo.data.materials.append(mm_)
        rows_master = W.render_set(plan, out_dir / "boards" / "master", "master", allow=["af_master_source"])
        mark("boards new %d d45 %d master %d" % (len(rows_new), len(rows_d45), len(rows_master)))
    except Exception:                                            # pragma: no cover
        import traceback
        render_error = traceback.format_exc()
        refusals.append("rendering failed")

    receipt = {
        "schema": SCHEMA, "operation_id": str(job.get("operation_id") or "unset"),
        "verdict": verdict if not refusals else "REFUSED",
        "subject": {"path": str(subject), "sha256": subject_sha}, "bind": bind,
        "candidate": {"path": str(out_blend), "sha256": cand_sha, "approves": "NOTHING"},
        "output": ({"path": str(out_blend), "sha256": cand_sha, "armature": rig_name, "mesh": "af_candidate",
                    "garments": garment_names} if verdict != "REFUSED" and not refusals else None),
        "images": rows_new, "parent_images": rows_d45, "master_images": rows_master,
        "camera_plan": plan, "render_error": render_error,
        "ledger": {"garments": garment_report, "hidden_body": hidden_report, "reclaim": reclaim,
                   "bake": bake_report, "bake_images": bake_images, "wrist": wrist_report,
                   "fidelity": fidelity, "poses": pose_report, "gates": gates, "failed_gates": fails,
                   "master_material_graph": graph,
                   "cuff_edges_from_paint": {s: [round(c["s_top"], 2), round(c["s_bot"], 2)] for s, c in cuffs.items()}},
        "refusals": refusals, "failed_gates": fails,
        "approves": "NOTHING. Gary judges appearance.",
        "timeline": timeline, "seconds": round(time.time() - started, 1),
    }
    MD._write_receipt(job, out_dir, receipt)
    return receipt
