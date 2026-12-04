# -*- coding: utf-8 -*-
"""LORD Z SEPARATE CUFF -- each black-and-gold cuff is its own closed garment.

Gary 2026-09-25 reset the wrist line (briefs/lord-z-wrist-cuff-reset-2026-09-25.md):
the ring-tube rebuild deleted the approved forearm and forced forearm, cuff,
wrap, wrist and hand connection into ONE procedural tube for a single-shell
gate. It is SUPERSEDED, not deleted. His v3 review then fixed the rules this
stage follows:

  * EVERY BODY COORDINATE IS PRESERVED (outside the trouser donor region the
    positions digest must be byte-identical). The garment is fitted to the
    LIVE arm; the arm is never narrowed to meet a pixel-derived radius.
  * Each cuff is a SEPARATE closed shell whose INNER surface follows the live
    arm's per-station / per-angle envelope plus a practical clearance, so its
    outside is close-fitting: no cylinder, cone, cup or lampshade.
  * The cuff is SHORTENED FROM ITS PROXIMAL EDGE (CUFF_KEEP of the target
    layout's length) and stays around the distal forearm / wrist.
  * The cuff is rigid to its LowerArm, and the HIDDEN body vertices under it
    are re-weighted locally to that LowerArm (coordinates untouched), so the
    skin cannot slide out through a rigid garment.
  * The cuff carries an AUTHORED appearance (cuff_ornament): dark green-black
    band, beaded gold trims at both edges, gold rosettes and green cannabis
    leaves in gold cartouches. d45's stretched cuff paint is not reused.
  * The wrist is ONE material on the preserved surface: a pale wrap that ends
    on a straight texture line (never a face-by-face zigzag) and the purple
    anatomical wrist in the hand's own colour. The cream hand-texel faces and
    the old painted-cuff remnants above the new cuff are superseded paint and
    are removed (material/UV only).
  * VISUAL-FIDELITY REFUSAL CHECKS (Gary's list): wider than the local arm
    by more than clearance + trim, flare/cup/cone, plain cuff, jagged or
    leftover wrap, old cuff paint on skin, wrist bulge. Any one fails the
    candidate, whatever the topology says.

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
from blender_scripts.authoring.lord_z import cuff_ornament as ORN
from blender_scripts.authoring.lord_z import wrist_material_diagnostic as MD
from blender_scripts.authoring.lord_z import wrist_corrected_candidate as CC
from blender_scripts.authoring.lord_z import wrist_clay_silhouette as W

SCHEMA = "af-lord-z-separate-cuff-receipt/2"
SIDES = ("Left", "Right")
CEILING = 70000
MARGIN = 0.20
DONORS = (("thighs-knees", ("LeftUpperLeg", "RightUpperLeg"), 0.22),
          ("lower-legs", ("LeftLowerLeg", "RightLowerLeg"), 0.14))
DONOR_GROUP = "_af_donor"
DONOR_CENTRE_KEEPOUT_M = 0.12

BODY_MATERIAL = "Material_0.medallion-field.001"
WRAP_MATERIAL = "af_wrist_wrap"
SKIN_MATERIAL = "af_wrist_skin"
HAND_MATERIALS = W.HAND_MATERIALS
CUFF_MATERIAL = "af_cuff_ornament"
WRIST_MATERIAL = "af_wrist_band"

#: garment construction (mm)
CUFF_KEEP = 0.74           # of the target layout's cuff length, cut from the PROXIMAL edge
M_AROUND = 28
CLEARANCE_MM = 0.6 + 0.35         # inner face above the live arm's envelope
THICKNESS_MM = 1.0         # band shell thickness
TRIM_HEIGHT_MM = 1.0       # gold roll above the band
TRIM_FRAC = 0.085          # gold trim width / cuff length (target crop)
STATION_MM = 9.0           # fitting stations and band/inner rows
MAX_SLOPE = 0.15           # mm of radius per mm of length the inner surface may change
SMOOTH_BINS = 2
ENVELOPE_MARGIN_MM = 4.0
HIDDEN_EDGE_MM = 1.5       # body vertices this far inside a cuff edge are hidden
HIDDEN_BLEND_MM = 4.0      # ... and blend to LowerArm-only over this span
FOREARM_MIRROR_RATE = 0.8
PAINT_OVERREACH_MM = 16.0  # d45's painted rim reaches this far above CUFF_NOW's top
WRAP_EDGE_SOFT_MM = 0.8
UV_STRADDLE = 0.03         # atlas units: corners farther apart straddle islands
TEX_W, TEX_H = 2048, 436

#: visual-fidelity refusal thresholds
MAX_OUTER_OVER_FOREARM = 1.15      # cuff outside diameter / live forearm just above it
MAX_DISTAL_FLARE_MM = 1.0          # outer radius at the distal edge minus the proximal edge
MAX_STANDOFF_MM = 7.0              # mean outer radius over the live arm's median, per station
MAX_OLD_PAINT_FRACTION = 0.01
WRIST_BULGE_MM = 1.5

POSES = {
    "rest": {},
    "wrist_bend_30": {"LeftHand": ("Z", 30.0), "RightHand": ("Z", -30.0)},
    "wrist_bend_55": {"LeftHand": ("Z", 55.0), "RightHand": ("Z", -55.0)},
    "fist": {f"{s}{d}{g}": ("Z", -70.0 if s == "Left" else 70.0)
             for s in SIDES for d in ("Index", "Middle", "Ring", "Little")
             for g in ("Proximal", "Intermediate", "Distal")},
    "spread": {**{f"{s}IndexProximal": ("X", 12.0) for s in SIDES},
               **{f"{s}LittleProximal": ("X", -12.0) for s in SIDES},
               **{f"{s}RingProximal": ("X", -5.0) for s in SIDES}},
    "elbow_bend": {"LeftLowerArm": ("Z", 95.0), "RightLowerArm": ("Z", -95.0)},
}
AXIS_INDEX = {"X": 0, "Y": 1, "Z": 2}


def cuff_profile(L_mm, T=THICKNESS_MM, trim_h=TRIM_HEIGHT_MM, trim_frac=TRIM_FRAC,
                 step=STATION_MM):
    """The closed cross-section of one cuff as (s from the proximal edge mm,
    height above the fitted inner radius mm): outer face with a rounded gold
    roll at each edge, band rows every `step`, lips, inner rows every `step`."""
    tw = trim_frac * L_mm
    rows = [(0.0, 0.5 * T), (0.15, T + 0.55 * trim_h)]
    for x, h in ((0.3 * tw, 1.0), (0.65 * tw, 0.9), (0.9 * tw, 0.35)):
        rows.append((x, T + trim_h * h))
    rows.append((tw, T))
    band = L_mm - 2.0 * tw
    n = max(2, int(math.ceil(band / step)))
    for k in range(1, n):
        rows.append((tw + band * k / n, T))
    rows.append((L_mm - tw, T))
    for x, h in ((0.9 * tw, 0.35), (0.65 * tw, 0.9), (0.3 * tw, 1.0)):
        rows.append((L_mm - x, T + trim_h * h))
    rows += [(L_mm - 0.15, T + 0.55 * trim_h), (L_mm, 0.5 * T), (L_mm - 0.3, 0.05)]
    ni = max(2, int(math.ceil(L_mm / step)))
    for k in range(ni - 1, 0, -1):
        rows.append((L_mm * k / ni, 0.0))
    rows.append((0.3, 0.05))
    return rows


def smooth_circular_upper(a, bins=SMOOTH_BINS):
    """A smooth closed curve that never dips below `a`."""
    n = len(a)
    mx = np.array([max(a[(i + k) % n] for k in range(-bins, bins + 1)) for i in range(n)])
    w = np.exp(-0.5 * (np.arange(-2 * bins, 2 * bins + 1) / max(bins, 1)) ** 2)
    w /= w.sum()
    sm = np.array([sum(w[k + 2 * bins] * mx[(i + k) % n] for k in range(-2 * bins, 2 * bins + 1))
                   for i in range(n)])
    return sm + max(0.0, float(np.max(a - sm)))


def fit_surface(E, stations, window=None, max_slope=MAX_SLOPE):
    """Per angular bin and station, a SMOOTH upper envelope of the live arm:
    max of samples within +-window, gaps interpolated, upper-smoothed along
    s, lifted over every sample, slope-limited by raising only, then smoothed
    around. Returns R[j, k] (mm) with R >= every sample it covers."""
    window = window or (0.5 * float(np.mean(np.diff(stations))) + 1.0)
    m, K = len(E), len(stations)
    R = np.full((m, K), np.nan)
    for j, rows in enumerate(E):
        for k, st in enumerate(stations):
            if len(rows):
                near = rows[np.abs(rows[:, 0] - st) <= window]
                if len(near):
                    R[j, k] = float(np.max(near[:, 1]))
        ok = ~np.isnan(R[j])
        if ok.any():
            R[j] = np.interp(np.arange(K), np.nonzero(ok)[0], R[j, ok])
    R = np.where(np.isnan(R), np.nanmean(R), R)
    out = np.empty_like(R)
    ds = np.diff(stations)
    for j in range(m):
        r = R[j]
        mx = np.array([r[max(0, k - 1):k + 2].max() for k in range(K)])
        sm = np.array([mx[max(0, k - 1):k + 2].mean() for k in range(K)])
        sm = sm + max(0.0, float(np.max(r - sm)))
        for _ in range(2):
            for k in range(1, K):
                sm[k] = max(sm[k], sm[k - 1] - max_slope * ds[k - 1])
            for k in range(K - 2, -1, -1):
                sm[k] = max(sm[k], sm[k + 1] - max_slope * ds[k])
        out[j] = sm
    for k in range(K):
        out[:, k] = smooth_circular_upper(out[:, k])
    return out


def wrist_band_texture(v_wrap_end, soft, cream, purple, height=512):
    """A 4-wide strip: cream for v < v_wrap_end, purple after, a soft edge.
    The wrap therefore ends on a STRAIGHT line in texture space whatever the
    preserved triangles do (face-by-face assignment made a zigzag)."""
    v = (np.arange(height) + 0.5) / height
    t = np.clip((v - (v_wrap_end - soft)) / max(2 * soft, 1e-6), 0.0, 1.0)
    t = t * t * (3 - 2 * t)
    col = np.asarray(cream)[None, :] * (1 - t[:, None]) + np.asarray(purple)[None, :] * t[:, None]
    return np.repeat(col[:, None, :], 4, axis=1)


def is_purple(rgb):
    """The skin's purple has red and blue both above green; gold, cream and
    black-green paint do not."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    return (b > g * 1.08) & (r > g * 1.02)


def run_separate_cuff(job: dict) -> dict:
    import bpy
    import bmesh
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    common.transaction_owner("lord_z wrist separate cuff")
    started = time.time()
    timeline = []
    repo_root = Path(job.get("repo_root") or ".")
    out_dir = Path(job["staging"]) / "stage-wrist-separate-cuff"
    out_dir.mkdir(parents=True, exist_ok=True)

    def mark(w):
        row = {"t_s": round(time.time() - started, 1), "step": w}
        timeline.append(row)
        with open(out_dir / "progress.log", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, default=str) + chr(10))

    board_root = Path(job.get("boards_dir") or (out_dir / "boards"))
    subject = Path(job["subject"]["path"])
    subject_sha, _ = common.sha256_file(subject)
    if job["subject"].get("sha256") and job["subject"]["sha256"] != subject_sha:
        raise common.JobError("subject is not the declared file: %s" % subject_sha)
    compare = job.get("compare") or None
    props = W.target_proportions(repo_root)
    geo = json.loads((repo_root / W.INTERFACE_REL).read_text(encoding="utf-8"))
    tq = json.loads((repo_root / W.TARGET_QUANTITIES_REL).read_text(encoding="utf-8"))
    refusals = []

    bpy.ops.wm.read_homefile(use_empty=True)
    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)
    obj = bpy.data.objects["af_candidate"]
    rig = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    rig_name, mesh_name = rig.name, obj.name
    me = obj.data
    mark("opened parent %s" % subject_sha[:12])
    snap_before = W.snapshot(obj, rig)
    slot_index = {s.material.name: i for i, s in enumerate(obj.material_slots) if s.material}
    for need in (BODY_MATERIAL, WRAP_MATERIAL, SKIN_MATERIAL):
        if need not in slot_index:
            raise common.JobError("material slot %r missing on the parent" % need)

    pts0 = CC._world_points(obj)
    names0 = MD._face_material_names(obj)
    me.calc_loop_triangles()
    lt_verts = np.array([t.vertices[:] for t in me.loop_triangles], dtype=np.int64)
    lt_loops = np.array([t.loops[:] for t in me.loop_triangles], dtype=np.int64)
    lt_name = [names0[t.polygon_index] for t in me.loop_triangles]
    uv0 = np.empty(len(me.loops) * 2)
    me.uv_layers["UVMap"].data.foreach_get("uv", uv0)
    uv0 = uv0.reshape(-1, 2)
    bvh0 = BVHTree.FromPolygons([tuple(p) for p in pts0], [tuple(t) for t in lt_verts.tolist()],
                                all_triangles=True, epsilon=0.0)
    hand_mask = np.zeros(len(me.vertices), dtype=bool)
    for poly in me.polygons:
        if names0[poly.index] in HAND_MATERIALS:
            hand_mask[list(poly.vertices)] = True
    tris_before = len(lt_verts)
    deform_bones = {b.name for b in rig.data.bones if b.use_deform}

    # ---- layout: target-derived stations, the cuff shortened proximally ----
    cuff_now_mean = float(np.mean([W.CUFF_NOW[s][1] - W.CUFF_NOW[s][0] for s in SIDES]))
    cuff_len_layout = W.CUFF_SHORTENING * cuff_now_mean
    frames, layouts, stations_centre = {}, {}, {}
    for side in SIDES:
        ring = np.asarray(geo["interfaces"]["wrist-" + side.lower()]
                          ["reconciled_into_candidate_frame"]["ordered_points_m"], dtype=np.float64)
        stations_centre[side] = ring.mean(axis=0).tolist()
        fr = W._side_frame(rig, side)
        frames[side] = fr
        sgn = 1.0 if side == "Left" else -1.0
        mine = sgn * pts0[:, 0] > abs(fr["hand_head"][0]) * 0.55
        L, problem = W.plan_side(side, fr, pts0, mine, hand_mask & mine, props, cuff_len_layout)
        if L is None or problem:
            refusals.append(problem or "%s: no layout" % side)
            continue
        layouts[side] = (L, mine)
    mark("layouts %s" % sorted(layouts))

    donor_gi = {obj.vertex_groups[b_].index for _, bones, _ in DONORS
                for b_ in bones if b_ in obj.vertex_groups}

    def donor_mask(mesh):
        return np.array([sum(g.weight for g in v.groups if g.group in donor_gi) >= 0.3
                         for v in mesh.vertices])

    def positions_digest(mesh, pts):
        keep = np.nonzero(~donor_mask(mesh))[0]
        rows = np.round(pts[keep], 6)
        order = np.lexsort(rows.T[::-1])
        return {"vertices": int(len(keep)),
                "positions_sha256": hashlib.sha256(rows[order].tobytes()).hexdigest()}

    def weights_digest(mesh, pts, exclude):
        keep = [i for i in np.nonzero(~donor_mask(mesh))[0] if tuple(np.round(pts[i], 6)) not in exclude]
        w = sorted((tuple(np.round(pts[i], 6)),
                    tuple(sorted((g.group, round(float(g.weight), 6)) for g in mesh.vertices[int(i)].groups)))
                   for i in keep)
        return {"vertices": len(keep), "weights_sha256": hashlib.sha256(repr(w).encode()).hexdigest()}

    def topology(mesh):
        bm_ = bmesh.new(); bm_.from_mesh(mesh)
        boundary = sum(1 for e in bm_.edges if e.is_boundary)
        nonman = sum(1 for e in bm_.edges if not e.is_manifold and not e.is_boundary)
        seen, comps = set(), 0
        for v in bm_.verts:
            if v.index in seen:
                continue
            comps += 1
            stack = [v]; seen.add(v.index)
            while stack:
                x = stack.pop()
                for e in x.link_edges:
                    y = e.other_vert(x)
                    if y.index not in seen:
                        seen.add(y.index); stack.append(y)
        vol = bm_.calc_volume(signed=True)
        bm_.free()
        return {"boundary_edges": boundary, "non_manifold_edges": nonman, "components": comps,
                "signed_volume_m3": round(float(vol), 9)}

    pos_before = positions_digest(me, pts0)
    topo_before = topology(me)

    # ---- fit each cuff to the LIVE arm ----------------------------------
    cuffs, body_profile = {}, {}
    for side, (L, mine) in layouts.items():
        fr = frames[side]
        axis, u, v = fr["axis"], fr["u"], fr["v"]
        s_all = (pts0 - fr["station"]) @ axis * 1000.0
        sD = L["cuff_distal_mm"]
        sP = sD - CUFF_KEEP * (sD - L["cuff_proximal_mm"])

        def section(at):
            for slab in (4.0, 8.0, 12.0, 16.0):
                sec = CC._section(pts0, mine & ~hand_mask, fr["station"], axis, at, band_mm=slab)
                if sec is not None:
                    return sec
            return None
        secP, secD = section(sP), section(sD)
        if secP is None or secD is None:
            refusals.append("%s: cannot fit the cuff-end sections" % side)
            continue
        cP, cD = np.asarray(secP["centroid"]), np.asarray(secD["centroid"])

        def centre_at(s_mm, cP=cP, cD=cD, sP=sP, sD=sD, fr=fr):
            t = (s_mm - sP) / (sD - sP)
            c = cP * (1 - t) + cD * t
            off = c - fr["station"]
            return fr["station"] + (off - fr["axis"] * float(off @ fr["axis"])) + fr["axis"] * (s_mm / 1000.0)

        def polar(i, centre_at=centre_at, fr=fr, s_all=s_all):
            c = centre_at(float(s_all[i]))
            d = pts0[i] - c
            d = d - fr["axis"] * float(d @ fr["axis"])
            return math.atan2(float(d @ fr["v"]), float(d @ fr["u"])), float(np.linalg.norm(d)) * 1000.0

        sel = np.nonzero(mine & ~hand_mask & (s_all > sP - ENVELOPE_MARGIN_MM)
                         & (s_all < sD + ENVELOPE_MARGIN_MM))[0]
        E = [[] for _ in range(M_AROUND)]
        for i in sel:
            th, r = polar(i)
            j = int(((th + math.pi) / (2 * math.pi)) * M_AROUND) % M_AROUND
            E[j].append((float(s_all[i]), r))
        E = [np.array(x) if x else np.zeros((0, 2)) for x in E]
        stations = np.linspace(sP - 1.0, sD + 1.0, max(4, int(round((sD - sP) / STATION_MM)) + 1))
        surf = fit_surface(E, stations)

        def median_radius(at, halfw=3.0, centre_at=centre_at, fr=fr, s_all=s_all, mine=mine):
            near = np.nonzero(mine & ~hand_mask & (np.abs(s_all - at) <= halfw))[0]
            if len(near) < 6:
                return None
            c = centre_at(float(at))
            d = pts0[near] - c
            d = d - np.outer(d @ fr["axis"], fr["axis"])
            return float(np.median(np.linalg.norm(d, axis=1))) * 1000.0

        # the wrist profile as ANGLE-BINNED radii with a running median: a
        # vertex median on this sparse mesh jumped 2-3 mm between adjacent
        # stations and reported a 2.49 mm "bulge" the clay does not show
        # (lessons 28 and 30)
        raw = []
        for st in np.arange(sP - 30.0, L["hand_root_s_mm"] + 4.0, 3.0):
            rb, _sec = W.binned_radius(pts0, mine & ~hand_mask, fr, float(st), 3.0)
            if rb is not None:
                raw.append((round(float(st), 1), rb * 1000.0))
        med = W.running_median([r for _s, r in raw], 3) if raw else []
        body_profile[side] = [(s_, round(m_, 2), round(r_, 2)) for (s_, r_), m_ in zip(raw, med)]
        cuffs[side] = {"L": L, "sP": sP, "sD": sD, "surf": surf, "stations": stations,
                       "centre_at": centre_at, "median_radius": median_radius,
                       "envelope_samples": int(len(sel))}
    mark("fitted %s" % {s: round(float(c["surf"].mean()), 2) for s, c in cuffs.items()})

    # ---- budget from the trousers -----------------------------------------
    profile = {s: cuff_profile(c["sD"] - c["sP"]) for s, c in cuffs.items()}
    need = sum(2 * M_AROUND * len(p) for p in profile.values())
    available = CEILING - tris_before
    deficit = int(math.ceil(need * (1.0 + MARGIN) - available))
    reclaim = {"need": need, "available_before": available, "deficit": deficit, "taken": {}}
    if deficit > 0 and not refusals:
        remaining = deficit
        for name, bones, cap in DONORS:
            if remaining <= 0:
                break
            gi = [obj.vertex_groups[b_].index for b_ in bones if b_ in obj.vertex_groups]
            wv = np.array([sum(g.weight for g in vv.groups if g.group in gi) for vv in me.vertices])
            ptsn = CC._world_points(obj)
            idx = [int(i) for i in np.nonzero((wv >= 0.6) & (np.abs(ptsn[:, 0]) >= DONOR_CENTRE_KEEPOUT_M))[0]]
            me.calc_loop_triangles()
            ltn = np.array([t.vertices[:] for t in me.loop_triangles], dtype=np.int64)
            donor_tris = int(np.sum((wv[ltn] >= 0.6).all(axis=1)))
            take = min(remaining, int(donor_tris * cap))
            vg = obj.vertex_groups.new(name=DONOR_GROUP)
            vg.add(idx, 1.0, "REPLACE")
            t_before = sum(len(p.vertices) - 2 for p in me.polygons)
            mod = obj.modifiers.new("_af_reclaim", "DECIMATE")
            mod.decimate_type = "COLLAPSE"
            mod.vertex_group = DONOR_GROUP
            mod.vertex_group_factor = 1.0
            mod.use_symmetry = True
            mod.symmetry_axis = "X"
            mod.use_collapse_triangulate = True
            mod.ratio = (t_before - take) / t_before
            with bpy.context.temp_override(object=obj, active_object=obj):
                bpy.ops.object.modifier_move_to_index(modifier=mod.name, index=0)
                bpy.ops.object.modifier_apply(modifier=mod.name)
            obj.vertex_groups.remove(obj.vertex_groups[DONOR_GROUP])
            t_after = sum(len(p.vertices) - 2 for p in me.polygons)
            reclaim["taken"][name] = {"asked": take, "removed": t_before - t_after,
                                      "donor_vertices": len(idx), "donor_triangles": donor_tris}
            remaining -= (t_before - t_after)
        reclaim["short_by"] = max(remaining, 0)
        if remaining > 0:
            refusals.append("donor reclaim fell %d triangles short" % remaining)
    mark("reclaim %s" % {k: v for k, v in reclaim.items() if k != "taken"})

    pts1 = CC._world_points(obj)
    names1 = MD._face_material_names(obj)
    uv_layer = me.uv_layers["UVMap"]
    uv1 = np.empty(len(me.loops) * 2)
    uv_layer.data.foreach_get("uv", uv1)
    uv1 = uv1.reshape(-1, 2)

    def side_s(p):
        for side, cf in cuffs.items():
            fr = frames[side]
            sgn = 1.0 if side == "Left" else -1.0
            if sgn * p[0] > abs(fr["hand_head"][0]) * 0.55:
                return side, float((p - fr["station"]) @ fr["axis"] * 1000.0)
        return None, None

    # ---- the hand's colour (for the purple wrist) ---------------------
    pix = {}

    def texel(mname, uvc):
        mat = bpy.data.materials.get(mname)
        img = next((n.image for n in mat.node_tree.nodes if getattr(n, "image", None) is not None), None) \
            if mat and mat.node_tree else None
        if img is None or not img.size[0]:
            return None
        if img.name not in pix:
            arr = np.empty(img.size[0] * img.size[1] * img.channels, dtype=np.float32)
            img.pixels.foreach_get(arr)
            pix[img.name] = arr.reshape(img.size[1], img.size[0], img.channels)
        a_ = pix[img.name]
        return a_[int((uvc[1] % 1) * (a_.shape[0] - 1)), int((uvc[0] % 1) * (a_.shape[1] - 1)), :3]

    hand_rgb = []
    for poly in me.polygons:
        if names1[poly.index] not in HAND_MATERIALS:
            continue
        side, s = side_s(pts1[list(poly.vertices)].mean(axis=0))
        if side and cuffs[side]["L"]["hand_root_s_mm"] + 8.0 < s < cuffs[side]["L"]["hand_root_s_mm"] + 30.0:
            t = texel(names1[poly.index], uv1[list(poly.loop_indices)].mean(axis=0))
            if t is not None and is_purple(np.asarray(t)[None])[0]:
                hand_rgb.append(t)
    hand_purple = np.median(np.array(hand_rgb), axis=0) if hand_rgb else np.array([0.72, 0.45, 0.85])
    cream = np.array([0.93, 0.89, 0.76])

    # ---- the wrist band material: one straight-edged texture -----------
    def lin(c):
        c = np.asarray(c, dtype=np.float64)
        return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)

    def make_image(name, arr, colorspace="sRGB"):
        h, w_ = arr.shape[:2]
        img = bpy.data.images.get(name) or bpy.data.images.new(name, w_, h, alpha=True)
        if tuple(img.size) != (w_, h):
            img.scale(w_, h)
        rgba = np.ones((h, w_, 4), dtype=np.float32)
        if arr.ndim == 2:
            rgba[..., :3] = arr[..., None]
        else:
            rgba[..., :3] = arr
        # colour space FIRST: changing it after the write regenerated a
        # generated image as blank, and v4's textures all saved black
        img.colorspace_settings.name = colorspace
        img.pixels.foreach_set(rgba.ravel())
        img.update()
        path = out_dir / ("%s.png" % name)
        img.filepath_raw = str(path)
        img.file_format = "PNG"
        img.save()
        img.source = "FILE"
        img.reload()
        img.pack()
        back = np.empty(w_ * h * 4, dtype=np.float32)
        img.pixels.foreach_get(back)
        back = back.reshape(h, w_, 4)[..., :3]
        image_checks[name] = {"written_mean": round(float(rgba[..., :3].mean()), 4),
                              "read_back_mean": round(float(back.mean()), 4)}
        return img, path

    def textured_material(name, img_color, img_metal=None, rough=0.5):
        mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
        mat.use_nodes = True
        nt = mat.node_tree
        for n in list(nt.nodes):
            nt.nodes.remove(n)
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        tex = nt.nodes.new("ShaderNodeTexImage"); tex.image = img_color
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        bsdf.inputs["Roughness"].default_value = rough
        if img_metal is not None:
            mt = nt.nodes.new("ShaderNodeTexImage"); mt.image = img_metal
            nt.links.new(mt.outputs["Color"], bsdf.inputs["Metallic"])
            # the band is matte velvet, the gold is polished: v5's single
            # roughness 0.38 made the dark band read grey and silvery
            ma = nt.nodes.new("ShaderNodeMath"); ma.operation = "MULTIPLY_ADD"
            ma.inputs[1].default_value = -0.42
            ma.inputs[2].default_value = 0.72
            nt.links.new(mt.outputs["Color"], ma.inputs[0])
            nt.links.new(ma.outputs["Value"], bsdf.inputs["Roughness"])
            # a dielectric band with the default specular read grey at grazing
            # angles under the review light (v6); metals ignore this input
            if "Specular IOR Level" in bsdf.inputs:
                bsdf.inputs["Specular IOR Level"].default_value = 0.2
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
        return mat

    image_checks = {}
    wrist_reports, wrist_images = {}, []
    band_mat = None
    for side, cf in cuffs.items():
        L = cf["L"]
        s_lo, s_hi = cf["sD"] - 6.0, L["hand_root_s_mm"] + 6.0
        v_wrap = (L["wrap_distal_mm"] - s_lo) / (s_hi - s_lo)
        cf["wrist_v"] = (s_lo, s_hi)
        arr = wrist_band_texture(v_wrap, WRAP_EDGE_SOFT_MM / (s_hi - s_lo), cream, hand_purple)
        img, path = make_image("af_wrist_band_%s" % side, arr)
        wrist_images.append(str(path))
        m_ = textured_material("%s_%s" % (WRIST_MATERIAL, side), img, rough=0.6)
        me.materials.append(m_)
        cf["band_slot"] = len(me.materials) - 1
        wrist_reports[side] = {"s_range_mm": [round(s_lo, 2), round(s_hi, 2)],
                               "wrap_ends_at_s_mm": round(L["wrap_distal_mm"], 2), "faces": 0,
                               "cream_hand_faces": 0}
        band_mat = m_

    forearm_faces = {}
    for poly in me.polygons:
        nm = names1[poly.index]
        vs = list(poly.vertices)
        side, s = side_s(pts1[vs].mean(axis=0))
        if side is None:
            continue
        cf = cuffs[side]
        s_lo, s_hi = cf["wrist_v"]
        if s_lo < s < s_hi or (nm in (WRAP_MATERIAL, SKIN_MATERIAL) and s > s_lo):
            take = nm in (WRAP_MATERIAL, SKIN_MATERIAL, BODY_MATERIAL)
            if nm in HAND_MATERIALS:
                t = texel(nm, uv1[list(poly.loop_indices)].mean(axis=0))
                take = t is not None and not is_purple(np.asarray(t)[None])[0] and s < cf["L"]["hand_root_s_mm"] + 6.0
                if take:
                    wrist_reports[side]["cream_hand_faces"] += 1
            if take:
                poly.material_index = cf["band_slot"]
                for vi, li in zip(vs, poly.loop_indices):
                    _sd, sv = side_s(pts1[vi])
                    uv_layer.data[li].uv = (0.5, min(max((sv - s_lo) / (s_hi - s_lo), 0.0), 1.0))
                wrist_reports[side]["faces"] += 1
        elif (nm not in HAND_MATERIALS and not nm.startswith(WRIST_MATERIAL)
              and W.CUFF_NOW[side][0] - PAINT_OVERREACH_MM < s < cf["sP"] + 6.0):
            # every non-hand material, not only the main body atlas: the
            # LB_Beeruz_Body slots carried the green streak above the Right
            # cuff in v8, and the remap had never looked at them
            # +6 mm under the cuff lip: faces whose centroid sat just under the
            # edge kept old paint on vertices that peek out (v6, Right)
            forearm_faces.setdefault(side, []).append(poly.index)

    def tri_uv(tri, p):
        a_, b_, c_ = pts0[lt_verts[tri]]
        v0, v1, v2 = b_ - a_, c_ - a_, p - a_
        d00, d01, d11 = v0 @ v0, v0 @ v1, v1 @ v1
        d20, d21 = v2 @ v0, v2 @ v1
        den = d00 * d11 - d01 * d01
        if abs(den) < 1e-18:
            return uv0[lt_loops[tri][0]]
        bv = (d11 * d20 - d01 * d21) / den
        bw = (d00 * d21 - d01 * d20) / den
        return (1 - bv - bw) * uv0[lt_loops[tri][0]] + bv * uv0[lt_loops[tri][1]] + bw * uv0[lt_loops[tri][2]]

    # forearm skin where d45's longer cuff was painted: one UV per vertex,
    # mirrored about the painted rim's top on the untouched forearm
    vert_uv, misses, remapped = {}, 0, 0
    straddle, straddle_unfixed = [0], [0]
    src_centre = {}

    def centre_of_section(side, s_mm):
        """A FITTED section centre at the source station: the cuff line
        extrapolated up the arm drifted off-axis near the elbow, rays started
        outside the arm and painted vest chevrons onto skin (v9, Right)."""
        key = (side, int(round(s_mm / 3.0)))
        if key not in src_centre:
            fr_ = frames[side]
            mine_ = layouts[side][1]
            sec = None
            for slab in (4.0, 8.0, 12.0):
                sec = CC._section(pts0, mine_ & ~hand_mask, fr_["station"], fr_["axis"], s_mm, band_mm=slab)
                if sec is not None:
                    break
            src_centre[key] = None if sec is None else np.asarray(sec["centroid"])
        return src_centre[key]
    for side, faces in forearm_faces.items():
        fr = frames[side]; axis = fr["axis"]; cf = cuffs[side]
        top = W.CUFF_NOW[side][0] - PAINT_OVERREACH_MM
        for fi in faces:
            poly = me.polygons[fi]
            for vi, li in zip(poly.vertices, poly.loop_indices):
                if vi not in vert_uv:
                    p = pts1[vi]
                    s = float((p - fr["station"]) @ axis * 1000.0)
                    s_src = top - max(0.0, s - top) * FOREARM_MIRROR_RATE
                    c_here = centre_of_section(side, s)
                    c = c_here if c_here is not None else cf["centre_at"](s)
                    d = p - c
                    d = d - axis * float(d @ axis)
                    nd = float(np.linalg.norm(d))
                    c_src = centre_of_section(side, s_src)
                    if c_src is None:
                        c_src = c
                    off = c_src - fr["station"]
                    origin = fr["station"] + axis * (s_src / 1000.0) + (off - axis * float(off @ axis))
                    hit = bvh0.ray_cast(Vector(origin.tolist()), Vector((d / max(nd, 1e-12)).tolist()), 0.3)
                    if hit[2] is not None and lt_name[hit[2]] != BODY_MATERIAL:
                        hit = (None, None, None, None)   # a UV only means something in its own atlas
                    if hit[2] is None:
                        misses += 1
                        vert_uv[vi] = tuple(uv1[li])
                    else:
                        vert_uv[vi] = tuple(tri_uv(hit[2], np.array(hit[0])))
                uv_layer.data[li].uv = vert_uv[vi]
            # a face whose corners landed on DIFFERENT atlas islands renders a
            # miniature of the atlas between them (the v10 'hexagon' above
            # both cuffs, invisible to a per-corner colour test): give such a
            # face one UV, sampled at its own centroid
            q = np.array([vert_uv[vi] for vi in poly.vertices])
            span = float(np.max(np.linalg.norm(q[:, None, :] - q[None, :, :], axis=2)))
            if span > UV_STRADDLE:
                straddle[0] += 1
                pc = pts1[list(poly.vertices)].mean(axis=0)
                sc = float((pc - fr["station"]) @ axis * 1000.0)
                sc_src = top - max(0.0, sc - top) * FOREARM_MIRROR_RATE
                c_here = centre_of_section(side, sc)
                c = c_here if c_here is not None else cf["centre_at"](sc)
                d = pc - c
                d = d - axis * float(d @ axis)
                c_src = centre_of_section(side, sc_src)
                c_src = c if c_src is None else c_src
                off = c_src - fr["station"]
                origin = fr["station"] + axis * (sc_src / 1000.0) + (off - axis * float(off @ axis))
                hit = bvh0.ray_cast(Vector(origin.tolist()),
                                    Vector((d / max(float(np.linalg.norm(d)), 1e-12)).tolist()), 0.3)
                if hit[2] is not None and lt_name[hit[2]] == BODY_MATERIAL:
                    one = tuple(tri_uv(hit[2], np.array(hit[0])))
                    for li in poly.loop_indices:
                        uv_layer.data[li].uv = one
                else:
                    straddle_unfixed[0] += 1
            poly.material_index = slot_index[BODY_MATERIAL]
            remapped += 1
    me.update()
    mark("wrist %s; forearm remapped %d, misses %d" % (wrist_reports, remapped, misses))

    # ---- the garments -------------------------------------------------------
    rgb_t, metal_t, orn_report = ORN.make_cuff_texture(TEX_W, TEX_H, TRIM_FRAC)
    img_c, path_c = make_image("af_cuff_ornament_color", rgb_t)
    img_m, path_m = make_image("af_cuff_ornament_metal", metal_t, colorspace="Non-Color")
    cuff_mat = textured_material(CUFF_MATERIAL, img_c, img_m, rough=0.38)
    def build_cuff(side, cf):
        fr = frames[side]; axis, u, v = fr["axis"], fr["u"], fr["v"]
        rows = profile[side]
        span = cf["sD"] - cf["sP"]
        gm = bpy.data.meshes.new("af_cuff_%s" % side)
        bm = bmesh.new()
        uvl = bm.loops.layers.uv.new("UVMap")
        grid, outer_r = [], []
        for (ds, extra) in rows:
            s = cf["sP"] + ds
            c = cf["centre_at"](s)
            ring, rr = [], []
            for j in range(M_AROUND):
                th = -math.pi + 2 * math.pi * (j + 0.5) / M_AROUND
                r_mm = float(np.interp(s, cf["stations"], cf["surf"][j])) + CLEARANCE_MM + extra
                pw = c + (math.cos(th) * u + math.sin(th) * v) * (r_mm / 1000.0)
                ring.append(bm.verts.new(Vector(pw.tolist())))
                rr.append(r_mm)
            grid.append(ring)
            outer_r.append((s, extra, rr))
        n = len(rows)
        for k in range(n):
            k2 = (k + 1) % n
            for j in range(M_AROUND):
                j2 = (j + 1) % M_AROUND
                cs = {("a", 0): (grid[k][j], j / M_AROUND, rows[k][0] / span),
                      ("a", 1): (grid[k][j2], (j + 1) / M_AROUND, rows[k][0] / span),
                      ("b", 0): (grid[k2][j], j / M_AROUND, rows[k2][0] / span),
                      ("b", 1): (grid[k2][j2], (j + 1) / M_AROUND, rows[k2][0] / span)}
                for tri in ((("a", 0), ("b", 0), ("b", 1)), (("a", 0), ("b", 1), ("a", 1))):
                    f = bm.faces.new([cs[c][0] for c in tri])
                    for loop, c in zip(f.loops, tri):
                        loop[uvl].uv = (cs[c][1], cs[c][2])
        bm.normal_update()
        if bm.calc_volume(signed=True) < 0:
            bmesh.ops.reverse_faces(bm, faces=list(bm.faces))
        bm.to_mesh(gm)
        bm.free()
        go = bpy.data.objects.new("af_cuff_%s" % side, gm)
        for col in obj.users_collection:
            col.objects.link(go)
        gm.materials.append(cuff_mat)
        for poly in gm.polygons:
            poly.use_smooth = True
        go.parent = rig
        go.matrix_parent_inverse = rig.matrix_world.inverted()
        vg = go.vertex_groups.new(name=side + "LowerArm")
        vg.add(list(range(len(gm.vertices))), 1.0, "REPLACE")
        am = go.modifiers.new("Armature", "ARMATURE")
        am.object = rig
        cf["outer_rows"] = outer_r
        garment_report[side] = {"object": go.name, "triangles": len(gm.polygons), "profile_rows": n,
                                "around": M_AROUND, "length_mm": round(span, 3),
                                "stations_mm": [round(cf["sP"], 3), round(cf["sD"], 3)],
                                "layout_length_mm": round(cf["sD"] - cf["L"]["cuff_proximal_mm"], 3),
                                "inner_radius_by_station_mm": [round(float(x) + CLEARANCE_MM, 2)
                                                               for x in cf["surf"].mean(axis=0)],
                                "weights": {side + "LowerArm": 1.0}}
        return go
    garment_report, garment_names, lift_log = {}, [], {}
    bodytree = BVHTree.FromPolygons([tuple(x) for x in pts1],
                                    [tuple(p.vertices) for p in me.polygons], epsilon=0.0)
    for side, cf in cuffs.items():
        lift_log[side] = []
        for attempt in range(6):
            go = build_cuff(side, cf)
            gp = np.array([tuple(v_.co) for v_ in go.data.vertices])
            gtr = BVHTree.FromPolygons([tuple(x) for x in gp], [tuple(p.vertices) for p in go.data.polygons],
                                       epsilon=0.0)
            pairs = gtr.overlap(bodytree)
            lift_log[side].append(len(pairs))
            if not pairs or attempt == 5:
                break
            # lift the fitted surface locally where the shell cut the body
            for fa, _fb in pairs:
                for vi in go.data.polygons[fa].vertices:
                    row, j = divmod(int(vi), M_AROUND)
                    s_row = cf["sP"] + profile[side][row][0]
                    k = int(np.argmin(np.abs(cf["stations"] - s_row)))
                    for jj in (j - 1, j, j + 1):
                        for kk in (k - 1, k, k + 1):
                            if 0 <= kk < cf["surf"].shape[1]:
                                cf["surf"][jj % M_AROUND, kk] += 0.25
            me_ = go.data
            bpy.data.objects.remove(go, do_unlink=True)
            bpy.data.meshes.remove(me_)
        garment_names.append(go.name)
    mark("rest-fit lifts %s" % lift_log)
    mark("garments %s" % {s: g["triangles"] for s, g in garment_report.items()})

    # ---- HIDDEN under-cuff body vertices: LowerArm, coordinates untouched ---
    hidden_keys, hidden_report = set(), {}
    gi_lower = {s: (obj.vertex_groups.get(s + "LowerArm") or obj.vertex_groups.new(name=s + "LowerArm")).index
                for s in cuffs}
    gname = {g.index: g.name for g in obj.vertex_groups}
    for side, cf in cuffs.items():
        fr = frames[side]
        n_h = n_b = 0
        for vv in me.vertices:
            p = pts1[vv.index]
            sd_, s = side_s(p)
            if sd_ != side or not (cf["sP"] + HIDDEN_EDGE_MM < s < cf["sD"] - HIDDEN_EDGE_MM):
                continue
            c = cf["centre_at"](s)
            d = p - c
            d = d - fr["axis"] * float(d @ fr["axis"])
            th = math.atan2(float(d @ fr["v"]), float(d @ fr["u"]))
            j = int(((th + math.pi) / (2 * math.pi)) * M_AROUND) % M_AROUND
            inner = float(np.interp(s, cf["stations"], cf["surf"][j])) + CLEARANCE_MM
            if float(np.linalg.norm(d)) * 1000.0 >= inner:
                continue            # not covered: an exposed vertex keeps its weights
            edge = min(s - cf["sP"], cf["sD"] - s) - HIDDEN_EDGE_MM
            t = min(1.0, edge / HIDDEN_BLEND_MM)
            old = {g.group: g.weight for g in vv.groups if gname.get(g.group) in deform_bones}
            tot = sum(old.values()) or 1.0
            new = {g_: w_ / tot * (1 - t) for g_, w_ in old.items()}
            new[gi_lower[side]] = new.get(gi_lower[side], 0.0) + t
            for g_ in old:
                obj.vertex_groups[gname[g_]].remove([vv.index])
            for g_, w_ in new.items():
                if w_ > 1e-5:
                    obj.vertex_groups[gname.get(g_, side + "LowerArm")].add([vv.index], w_, "REPLACE")
            hidden_keys.add(tuple(np.round(p, 6)))
            n_h += 1
            n_b += 1 if t < 1.0 else 0
        hidden_report[side] = {"hidden_vertices_reweighted": n_h, "of_which_edge_blended": n_b}
    mark("hidden reweight %s" % hidden_report)

    # ---- intersections at rest and in poses (no pose renders: rest form first) --
    def eval_mesh(o):
        dg = bpy.context.evaluated_depsgraph_get()
        ev = o.evaluated_get(dg)
        m_ = ev.to_mesh()
        co = np.empty(len(m_.vertices) * 3); m_.vertices.foreach_get("co", co)
        mw = np.array(ev.matrix_world)
        p = co.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3]
        m_.calc_loop_triangles()
        t = np.array([tt.vertices[:] for tt in m_.loop_triangles], dtype=np.int64)
        ev.to_mesh_clear()
        return p, t

    def tree(p, t):
        return BVHTree.FromPolygons([tuple(x) for x in p], [tuple(x) for x in t.tolist()],
                                    all_triangles=True, epsilon=0.0)

    def apply_pose(name):
        for pb in rig.pose.bones:
            pb.rotation_mode = "XYZ"
            pb.rotation_euler = (0.0, 0.0, 0.0); pb.location = (0.0, 0.0, 0.0); pb.scale = (1.0, 1.0, 1.0)
        for bn, (ax, deg) in POSES[name].items():
            pb = rig.pose.bones.get(bn)
            if pb is None:
                continue
            e = list(pb.rotation_euler); e[AXIS_INDEX[ax]] = math.radians(deg); pb.rotation_euler = e
        bpy.context.view_layer.update()

    dom = [gname.get(max(v_.groups, key=lambda x: x.weight).group, "?") if v_.groups else "?"
           for v_ in me.vertices]
    pose_report = {}
    for pname in POSES:
        apply_pose(pname)
        bp, bt = eval_mesh(obj)
        btree = tree(bp, bt)
        row, gtrees = {}, {}
        for gn in garment_names:
            gp, gt = eval_mesh(bpy.data.objects[gn])
            gtr = tree(gp, gt)
            gtrees[gn] = gtr
            pairs = gtr.overlap(btree)
            by = {}
            for _a, b_ in pairs:
                k_ = dom[int(bt[b_][0])]
                by[k_] = by.get(k_, 0) + 1
            selfp = [(a_, b_) for a_, b_ in gtr.overlap(gtr) if a_ < b_ and not (set(gt[a_]) & set(gt[b_]))]
            row[gn] = {"garment_x_body": len(pairs), "by_dominant_bone": by, "garment_self": len(selfp)}
        if len(gtrees) == 2:
            a_, b_ = list(gtrees.values())
            row["garment_x_garment"] = len(a_.overlap(b_))
        pose_report[pname] = row
    apply_pose("rest")
    mark("poses %s" % {p: {g: r["garment_x_body"] for g, r in v.items() if isinstance(r, dict)}
                       for p, v in pose_report.items()})

    # ---- proofs and the visual-fidelity refusal checks ------------------
    pts2 = CC._world_points(obj)
    pos_after = positions_digest(me, pts2)
    topo_after = topology(me)
    garment_topo = {g: topology(bpy.data.objects[g].data) for g in garment_names}
    tris_after = sum(len(p.vertices) - 2 for p in me.polygons) + sum(
        len(bpy.data.objects[g].data.polygons) for g in garment_names)
    snap_after = W.snapshot(obj, rig)
    gates = []

    def gate(name, ok, detail, kind="technical"):
        gates.append({"gate": name, "kind": kind, "status": "PASS" if ok else "FAIL", "measured": detail})

    gate("triangle_ceiling", tris_after <= CEILING, {"triangles": tris_after, "ceiling": CEILING})
    gate("every_body_coordinate_unchanged_outside_the_donors", pos_after == pos_before,
         {"before": pos_before, "after": pos_after})
    gate("body_remains_one_closed_manifold",
         topo_after["boundary_edges"] == 0 and topo_after["non_manifold_edges"] == 0
         and topo_after["components"] == topo_before["components"],
         {"before": topo_before, "after": topo_after})
    for g, t in garment_topo.items():
        gate("%s_closed_manifold_outward" % g,
             t["boundary_edges"] == 0 and t["non_manifold_edges"] == 0 and t["components"] == 1
             and t["signed_volume_m3"] > 0, t)
    for pname, row in pose_report.items():
        bad = {g: r for g, r in row.items() if isinstance(r, dict) and (r["garment_x_body"] or r["garment_self"])}
        gate("no_garment_intersections_%s" % pname, not bad and not row.get("garment_x_garment", 0),
             {"per_garment": row})
    gate("forearm_skin_uv_sampling_hit_the_source", misses == 0, {"misses": misses})
    gate("visual_no_remapped_face_straddles_atlas_islands", straddle_unfixed[0] == 0,
         {"flattened": straddle[0], "unfixed": straddle_unfixed[0], "threshold_uv": UV_STRADDLE}, "visual")
    gate("both_sides_built", set(garment_report) == set(SIDES), {"built": sorted(garment_report)})

    # visual fidelity, measured against the LIVE arm
    ratios = {}
    for side, cf in cuffs.items():
        L = cf["L"]
        fore = cf["median_radius"](cf["sP"] - 12.0, 4.0)
        wrist_r = min((r for s, r, _raw in body_profile[side] if L["wrap_distal_mm"] <= s <= L["hand_root_s_mm"]),
                      default=None)
        outer_mid = [r for s, e, r in cf["outer_rows"] if abs(e - THICKNESS_MM) < 1e-6]
        outer_mean = float(np.mean([np.mean(r) for r in outer_mid])) if outer_mid else None
        o_prox = float(np.mean(cf["outer_rows"][len(cf["outer_rows"]) // 8][2]))
        mids = [r for s, e, r in cf["outer_rows"] if abs(e - THICKNESS_MM) < 1e-6]
        o_first, o_last = float(np.mean(mids[0])), float(np.mean(mids[-1]))
        standoff = []
        for s, e, r in cf["outer_rows"]:
            if abs(e - THICKNESS_MM) < 1e-6:
                mr = cf["median_radius"](s, 3.0)
                if mr is not None:
                    standoff.append(float(np.mean(r)) - mr)
        prof = [r for s, r, _raw in body_profile[side] if L["wrap_distal_mm"] - 3 <= s <= L["hand_root_s_mm"]]
        bulge = max((prof[i] - max(prof[i - 1], prof[i + 1]) for i in range(1, len(prof) - 1)), default=0.0)
        tgt = tq["arms"]["viewer_left" if side == "Right" else "viewer_right"]["QUANTITIES"]
        ratios[side] = {
            "cuff_length_mm": round(cf["sD"] - cf["sP"], 2),
            "live_forearm_diameter_above_cuff_mm": round(2 * fore, 2) if fore else None,
            "live_wrist_diameter_mm": round(2 * wrist_r, 2) if wrist_r else None,
            "cuff_length_over_forearm_diameter": round((cf["sD"] - cf["sP"]) / (2 * fore), 3) if fore else None,
            "cuff_length_over_wrist_diameter": round((cf["sD"] - cf["sP"]) / (2 * wrist_r), 3) if wrist_r else None,
            "target_cuff_length_over_wrist_diameter": tgt["a_cuff_axial_over_limb_diameter"],
            "cuff_outside_over_forearm_diameter": round(outer_mean / fore, 3) if (fore and outer_mean) else None,
            "target_cuff_width_over_adjacent_forearm": tgt["f_cuff_max_width_over_adjacent_forearm_width"],
            "wrap_length_over_wrist_diameter": round((L["wrap_distal_mm"] - cf["sD"]) / (2 * wrist_r), 3) if wrist_r else None,
            "target_wrap_over_wrist_diameter": tgt["d_wrap_axial_over_limb_diameter"],
            "distal_edge_to_hand_root_over_wrist_diameter": round((L["hand_root_s_mm"] - cf["sD"]) / (2 * wrist_r), 3) if wrist_r else None,
            "target_gap_over_wrist_diameter": tgt["c_cuff_to_hand_gap_over_limb_diameter"],
            "trim_width_over_cuff_length": TRIM_FRAC,
            "outer_radius_distal_minus_proximal_mm": round(o_last - o_first, 2),
            "mean_standoff_mm": round(float(np.mean(standoff)), 2) if standoff else None,
            "max_standoff_mm": round(float(np.max(standoff)), 2) if standoff else None,
            "purple_wrist_bulge_mm": round(float(bulge), 2),
        }
        del o_prox
        rr = ratios[side]
        gate("%s_visual_cuff_not_wider_than_local_arm_plus_garment" % side,
             rr["cuff_outside_over_forearm_diameter"] is not None
             and rr["cuff_outside_over_forearm_diameter"] <= MAX_OUTER_OVER_FOREARM,
             {"ratio": rr["cuff_outside_over_forearm_diameter"], "max": MAX_OUTER_OVER_FOREARM}, "visual")
        gate("%s_visual_no_flare_cup_or_cone" % side,
             rr["outer_radius_distal_minus_proximal_mm"] <= MAX_DISTAL_FLARE_MM,
             {"distal_minus_proximal_mm": rr["outer_radius_distal_minus_proximal_mm"],
              "max": MAX_DISTAL_FLARE_MM}, "visual")
        gate("%s_visual_close_fitting" % side,
             rr["mean_standoff_mm"] is not None and rr["mean_standoff_mm"] <= MAX_STANDOFF_MM,
             {"mean_standoff_mm": rr["mean_standoff_mm"], "max_standoff_mm": rr["max_standoff_mm"],
              "limit": MAX_STANDOFF_MM}, "visual")
        gate("%s_visual_no_wrist_bulge" % side, rr["purple_wrist_bulge_mm"] <= WRIST_BULGE_MM,
             {"bulge_mm": rr["purple_wrist_bulge_mm"], "max": WRIST_BULGE_MM,
              "note": "the body is preserved: a bulge here is a preserved-anatomy defect"}, "visual")
    gate("textures_written_and_read_back_nonblack",
         all(v_["read_back_mean"] > 0.05 and abs(v_["read_back_mean"] - v_["written_mean"]) < 0.02
             for v_ in image_checks.values()), image_checks)
    gate("visual_cuff_is_ornamented",
         orn_report["gold_fraction"] >= 0.15 and orn_report["leaf_fraction"] >= 0.01, orn_report, "visual")
    # old paint and leftover wrap on the exposed skin, sampled AFTER the remap
    names3 = MD._face_material_names(obj)
    uv3 = np.empty(len(me.loops) * 2); uv_layer.data.foreach_get("uv", uv3); uv3 = uv3.reshape(-1, 2)
    old_paint, sampled, leftover_wrap, where_paint = 0, 0, 0, []
    for poly in me.polygons:
        nm = names3[poly.index]
        side, s = side_s(pts2[list(poly.vertices)].mean(axis=0))
        if side is None:
            continue
        cf = cuffs[side]
        if nm in (WRAP_MATERIAL, SKIN_MATERIAL) and not (cf["sP"] + 1.0 < s < cf["sD"] - 1.0):
            leftover_wrap += 1
        if (nm not in HAND_MATERIALS and not nm.startswith(WRIST_MATERIAL)
                and cf["sP"] - 90.0 < s < cf["sP"] + 6.0):
            # every corner, not only the centroid: a remnant is a sliver
            ok_all = True
            for li in poly.loop_indices:
                t = texel(nm, uv3[li])
                if t is not None and not is_purple(np.asarray(t)[None])[0]:
                    ok_all = False
            sampled += 1
            if not ok_all:
                old_paint += 1
                if len(where_paint) < 40:
                    fr = frames[side]
                    c = pts2[list(poly.vertices)].mean(axis=0) - cf["centre_at"](s)
                    where_paint.append((side, round(s, 1), round(math.degrees(math.atan2(
                        float(c @ fr["v"]), float(c @ fr["u"]))))))
    frac = old_paint / max(sampled, 1)
    gate("visual_no_old_cuff_paint_on_exposed_skin", frac <= MAX_OLD_PAINT_FRACTION,
         {"non_purple_faces": old_paint, "sampled": sampled, "fraction": round(frac, 4),
          "where_side_s_deg": where_paint}, "visual")
    gate("visual_no_jagged_or_leftover_wrap", leftover_wrap == 0,
         {"exposed_old_wrap_or_skin_faces": leftover_wrap,
          "wrap_boundary": "a straight texture line at wrap_distal on af_wrist_band_*"}, "visual")
    fails = [g["gate"] for g in gates if g["status"] == "FAIL"]
    visual_fails = [g["gate"] for g in gates if g["status"] == "FAIL" and g["kind"] == "visual"]
    mark("gates: %d FAIL %s" % (len(fails), fails))

    verdict = "SEPARATE_CUFF_CANDIDATE_BUILT" if not (refusals or fails) else "REFUSED"
    stem = "candidate" if verdict != "REFUSED" else "REFUSED-separate-cuff"
    out_blend = out_dir / ("%s.blend" % stem)
    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend), copy=True)
    cand_sha, cand_size = common.sha256_file(out_blend)
    mark("saved %s" % cand_sha[:12])

    # ---- rest boards (the plan uses the TARGET layout, so cameras match d45's) --
    allow = ["af_candidate"] + garment_names
    plan, rows_new, rows_parent, rows_cmp, render_error = None, {}, {}, {}, None
    try:
        CC._rest(rig)
        centre = CC._world_points(obj).mean(axis=0).tolist()
        plan = W.camera_plan(stations_centre, centre, frames, {s: c["L"] for s, c in cuffs.items()})
        rows_new = W.render_set(plan, board_root / "candidate", "new", allow=allow)
        for label, path in (("d45", subject), ("ringtube", compare)):
            if not path:
                continue
            bpy.ops.wm.read_homefile(use_empty=True)
            bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False)
            CC._rest(next(o for o in bpy.data.objects if o.type == "ARMATURE"))
            got = W.render_set(plan, board_root / label, label)
            if label == "d45":
                rows_parent = got
            else:
                rows_cmp = got
        mark("boards new %d d45 %d ringtube %d" % (len(rows_new), len(rows_parent), len(rows_cmp)))
    except Exception:                                           # pragma: no cover
        import traceback
        render_error = traceback.format_exc()
        refusals.append("rendering failed")

    receipt = {
        "schema": SCHEMA, "operation_id": str(job.get("operation_id") or "unset"),
        "verdict": verdict if not refusals else "REFUSED",
        "subject": {"path": str(subject), "sha256": subject_sha},
        "compare": ({"path": str(compare), "sha256": common.sha256_file(Path(compare))[0]} if compare else None),
        "candidate": {"path": str(out_blend), "sha256": cand_sha, "bytes": cand_size, "approves": "NOTHING"},
        "output": ({"path": str(out_blend), "sha256": cand_sha, "armature": rig_name, "mesh": mesh_name,
                    "garments": garment_names} if verdict != "REFUSED" and not refusals else None),
        "images": rows_new, "parent_images": rows_parent, "compare_images": rows_cmp, "pose_images": {},
        "camera_plan": plan, "render_error": render_error,
        "textures": {"cuff_color": str(path_c), "cuff_metal": str(path_m), "wrist_bands": wrist_images},
        "ledger": {
            "architecture": "separate closed cuff garments over the PRESERVED d45 arm; wrist as one straight-edged material on the preserved surface",
            "layouts": {s: {k: (round(v_, 4) if isinstance(v_, float) else v_) for k, v_ in c["L"].items()
                            if not k.startswith("_")} for s, c in cuffs.items()},
            "frames": {sd: {"station": fr_["station"].tolist(), "axis": fr_["axis"].tolist()}
                       for sd, fr_ in frames.items()},
            "garments": garment_report, "ratios_against_the_live_arm": ratios,
            "body_median_radius_profile": body_profile,
            "construction": {"cuff_keep": CUFF_KEEP, "around": M_AROUND, "clearance_mm": CLEARANCE_MM,
                             "thickness_mm": THICKNESS_MM, "trim_height_mm": TRIM_HEIGHT_MM,
                             "trim_frac": TRIM_FRAC, "max_slope": MAX_SLOPE},
            "ornament": orn_report, "wrist": wrist_reports,
            "hand_purple_srgb": [round(float(x), 4) for x in hand_purple],
            "forearm_skin_remap": {"faces": remapped, "misses": misses,
                                   "island_straddling_faces_flattened": straddle[0],
                                   "island_straddling_faces_unfixed": straddle_unfixed[0]},
            "hidden_under_cuff_weights": hidden_report, "rest_fit_lifts": lift_log,
            "image_checks": image_checks,
            "budget": {"triangles_before": tris_before, "after": tris_after, "reclaim": reclaim},
            "poses": pose_report, "gates": gates, "failed_gates": fails, "visual_failed_gates": visual_fails,
            "global_changes": [k for k in ("bones", "pose") if snap_before.get(k) != snap_after.get(k)],
            "target_proportions": props,
            "unmeasured": {"visual_appearance": "Gary judges"}},
        "refusals": refusals, "failed_gates": fails,
        "approves": "NOTHING. A technical pass is not a visual approval.",
        "timeline": timeline, "seconds": round(time.time() - started, 1),
    }
    MD._write_receipt(job, out_dir, receipt)
    return receipt
