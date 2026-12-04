"""Rebuild ONLY the reconstructed forearm skin. The garment is frozen.

Gary provisionally accepted the garment's placement, single-shell
construction and appearance, and rejected the candidate on the skin.
This starts from that candidate, deletes exactly the faces the previous
reconstruction created, and lofts the skin again. It never touches the
garment objects, and it verifies their digests before and after.

What was wrong with the first loft, measured rather than guessed:

* the rings were not rings. Station was interpolated per sector between
  the two rims, so each rim's sawtooth was copied along all 44 rings --
  a spread of 8 to 30 mm WITHIN one ring. Here the rings sit at even
  stations and each rim's deviation decays over ~14 mm;
* the zipper walked the rim by arc length while the ring advanced by
  angle. Where the rim wanders longitudinally the two diverge, the
  correspondence skews and triangles fold: the dihedral at the rims was
  51 deg median and 179 deg at worst. Here both sides are walked on the
  same monotone unwrapped angle;
* every reconstructed face had ZERO uv area, because the fix for
  garment texels gave each face a single texel. Here the loft is
  unwrapped cylindrically into the largest all-skin rectangle of its
  own atlas, so the faces have real texel area, real skin detail and
  no garment texels.

    blender --background --python \\
        blender_scripts/qa/forearm_skin_rebuild.py -- \\
        --candidate <accepted.blend> --frozen <diagnose.json> \\
        --out <dir>
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "authoring"))

from matclass import classes_per_material, GARMENT_CLASSES, _image_of  # noqa
from ornament_recover import mesh_arrays  # noqa
from lb_retopo.common import classify_colours, MAT_CLASS_ID  # noqa
from forearm_garment_build import (limb_frame, cyl, split_loops,  # noqa
                                   order_loop, ring_profile)
from forearm_skin_diagnose import object_digest  # noqa
from stage_report import write_stage_report  # noqa

RING_PITCH_MM = 3.5
SECTORS = 96
CLEARANCE_MM = 1.2
#: how fast a rim's own sawtooth stops being copied along the loft
RIM_DECAY_MM = 5.0
#: circumferential low-pass on each rim profile
PROFILE_SMOOTH_ROUNDS = 3
#: a clearance limit below this fraction of the local radius is a graze, not a fit
CLAMP_FLOOR_FRACTION = 0.65
#: the least a ring may advance on the one before it, at any sector
MIN_RING_STEP_MM = 0.8
SMOOTH_ROUNDS = 10
SMOOTH_MID = 0.15
#: atlas block size for finding a clean skin rectangle
BLOCK = 2
SKIN_PURITY = 0.95
SKIN_CLASSES = (MAT_CLASS_ID["skin"],) if "skin" in MAT_CLASS_ID else ()


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = {}
    for i in range(0, len(argv) - 1, 2):
        out[argv[i].lstrip("-").replace("-", "_")] = argv[i + 1]
    return out


def largest_true_square(mask):
    """Largest axis-aligned all-True square, as (y0, x0, y1, x1).

    A square, not the largest rectangle: on this atlas the biggest
    all-skin rectangle is an 80-pixel strip, and mapping a 280 mm
    circumference across 80 pixels is a texel density no skin survives.
    """
    h, w = mask.shape
    dp = np.zeros((h, w), dtype=np.int32)
    best = (0, 0, 0)
    for y in range(h):
        for x in range(w):
            if not mask[y, x]:
                continue
            dp[y, x] = 1 if (y == 0 or x == 0) else 1 + min(
                dp[y - 1, x], dp[y, x - 1], dp[y - 1, x - 1])
            if dp[y, x] > best[0]:
                best = (int(dp[y, x]), y, x)
    k, y, x = best
    return y - k + 1, x - k + 1, y + 1, x + 1


def largest_true_rectangle(mask):
    """Largest axis-aligned all-True rectangle, as (y0, x0, y1, x1)."""
    h, w = mask.shape
    heights = np.zeros(w, dtype=np.int32)
    best = (0, 0, 0, 0, 0)
    for y in range(h):
        heights = np.where(mask[y], heights + 1, 0)
        stack = []
        for x in range(w + 1):
            cur = heights[x] if x < w else 0
            start = x
            while stack and stack[-1][1] >= cur:
                sx, sh = stack.pop()
                area = sh * (x - sx)
                if area > best[0]:
                    best = (area, y - sh + 1, sx, y + 1, x)
                start = sx
            stack.append((start, cur))
    return best[1], best[2], best[3], best[4]


def skin_rectangle(img):
    """A square of this atlas that is skin, in uv space.

    Classified per TEXEL and then pooled, not from a block's mean
    colour: averaging a detailed skin patch moves it off the palette
    that classifies it.
    """
    w, h = img.size
    px = np.array(img.pixels[:], dtype=np.float32).reshape(h, w, 4)[:, :, :3]
    q = px[::4, ::4]
    cls = classify_colours(q.reshape(-1, 3))[0].reshape(q.shape[:2])
    isk = np.isin(cls, list(SKIN_CLASSES)).astype(np.float32)
    bh, bw = isk.shape[0] // BLOCK, isk.shape[1] // BLOCK
    frac = isk[:bh * BLOCK, :bw * BLOCK].reshape(
        bh, BLOCK, bw, BLOCK).mean(axis=(1, 3))
    good = frac >= SKIN_PURITY
    y0, x0, y1, x1 = largest_true_square(good)
    inset = max(1, int(round((y1 - y0) * 0.04)))
    y0, x0, y1, x1 = y0 + inset, x0 + inset, y1 - inset, x1 - inset
    return {"u0": x0 / bw, "u1": x1 / bw, "v0": y0 / bh, "v1": y1 / bh,
            "blocks": [int(x0), int(y0), int(x1), int(y1)],
            "block_grid": [int(bw), int(bh)],
            "block_px": int(w / bw),
            "side_px": int((y1 - y0) * (w / bw)),
            "image": img.name, "size": [int(w), int(h)],
            "min_skin_fraction_in_it": round(
                float(frac[y0:y1, x0:x1].min()), 4),
            "all_skin": bool(good[y0:y1, x0:x1].all())}


def monotone_angle(t):
    """Cumulative unwrapped angle along a cycle, strictly increasing.

    Merely non-decreasing is not enough: a rim that backtracks gives
    two vertices the same parameter, the zipper pairs them with one
    ring vertex, and the triangle's UVs collapse to zero area.
    """
    step = ((np.roll(t, -1) - t + np.pi) % (2 * np.pi)) - np.pi
    step = np.maximum(step, 0.0)
    step = step + (2 * np.pi) * 1e-4 / max(len(t), 1)
    c = np.concatenate([[0.0], np.cumsum(step)])
    return c / c[-1]


def zipper(a_ids, a_par, b_ids, b_par):
    n, m = len(a_ids), len(b_ids)
    i = j = 0
    tris = []
    while i < n or j < m:
        pa = a_par[i + 1] if i < n else 2.0
        pb = b_par[j + 1] if j < m else 2.0
        if pa <= pb:
            tris.append((a_ids[i % n], a_ids[(i + 1) % n], b_ids[j % m]))
            i += 1
        else:
            tris.append((a_ids[i % n], b_ids[(j + 1) % m], b_ids[j % m]))
            j += 1
    return tris


def main() -> int:  # noqa: C901
    import bpy
    import bmesh
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    from mathutils.kdtree import KDTree

    args = _args()
    out_dir = Path(args["out"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    srcb = Path(args["candidate"]).resolve()
    frozen = json.loads(
        Path(args["frozen"]).read_text(encoding="utf-8"))["frozen"]

    cand = out_dir / "forearm-skin-corrected.blend"
    if cand.exists():
        raise SystemExit("REFUSED: %s exists; builds are immutable" % cand)
    shutil.copy2(srcb, cand)

    rep = {"schema": "af-forearm-skin-rebuild/1",
           "source_candidate": srcb.parent.name,
           "scope": "reconstructed forearm skin only",
           "garment": {"rule": "FROZEN", "before": {}, "after": {}},
           "sides": {}, "refusals": []}

    bpy.ops.wm.open_mainfile(filepath=str(cand), load_ui=False)
    bpy.context.view_layer.update()
    meshes = [o for o in bpy.data.objects
              if o.type == "MESH" and len(o.data.polygons)]
    arm = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
    M = np.array(arm.matrix_world, dtype=np.float64)
    body = max(meshes, key=lambda o: len(o.data.polygons))
    me = body.data
    mw = np.array(body.matrix_world, dtype=np.float64)
    mwi = np.linalg.inv(mw)

    garments = {}
    for o in meshes:
        if not o.name.startswith("ForearmGarment_"):
            continue
        d = object_digest(o)
        rep["garment"]["before"][o.name] = d
        if frozen.get(o.name, {}).get("digest_sha256") != d:
            raise SystemExit("REFUSED: %s does not match its frozen digest"
                             % o.name)
        side = "Left" if o.name.endswith("_L") else "Right"
        gn = len(o.data.vertices)
        gb = np.empty(gn * 3, dtype=np.float64)
        o.data.vertices.foreach_get("co", gb)
        gw = gb.reshape(gn, 3) @ np.array(o.matrix_world)[:3, :3].T \
            + np.array(o.matrix_world)[:3, 3]
        tri = []
        for p in o.data.polygons:
            vs = list(p.vertices)
            for k in range(1, len(vs) - 1):
                tri.append((vs[0], vs[k], vs[k + 1]))
        hh, prox, e1, e2 = limb_frame(arm, M, side)
        gs, _gr, _gt = cyl(gw, hh, prox, e1, e2)
        garments[side] = {
            "object": o,
            "bvh": BVHTree.FromPolygons([tuple(x) for x in gw], tri,
                                        all_triangles=True),
            "station_mm": [float(gs.min()), float(gs.max())]}

    # ---- pre-state -----------------------------------------------------
    kbs = me.shape_keys.key_blocks
    key_names = [kb.name for kb in kbs]
    pre_n = len(me.vertices)
    pre_f = len(me.polygons)
    pre_keys = np.empty((len(kbs), pre_n, 3), dtype=np.float64)
    for i, kb in enumerate(kbs):
        buf = np.empty(pre_n * 3, dtype=np.float64)
        kb.data.foreach_get("co", buf)
        pre_keys[i] = buf.reshape(pre_n, 3)
    pre_verts = np.empty(pre_n * 3, dtype=np.float64)
    me.vertices.foreach_get("co", pre_verts)
    pre_verts = pre_verts.reshape(pre_n, 3)
    vg_names = [g.name for g in body.vertex_groups]
    pre_w = {}
    for v in me.vertices:
        pre_w[v.index] = {vg_names[g.group]: g.weight for g in v.groups
                          if g.weight > 0.0}
    pre_basis_w = pre_keys[0] @ mw[:3, :3].T + mw[:3, 3]
    kd = KDTree(pre_n)
    for i, p in enumerate(pre_basis_w):
        kd.insert(Vector(p), i)
    kd.balance()

    srca = me.attributes["af_source_face"]
    src0 = np.array([int(d.value) - 1 for d in srca.data], dtype=np.int64)
    origa = me.attributes["af_orig_index"]
    orig0 = np.array([int(d.value) - 1 for d in origa.data], dtype=np.int64)
    doomed = [int(i) for i in np.where(src0 == -1)[0]]
    rep["removed_previous_reconstruction_faces"] = len(doomed)

    pre_mi = np.empty(pre_f, dtype=np.int32)
    me.polygons.foreach_get("material_index", pre_mi)
    # Which atlas can actually host skin. LB_Beeruz_Body is 44% garment
    # and its biggest pure-skin square is 168 px; LB_Beeruz_Hands is 94%
    # skin and offers 312 px -- and the wrist is already on that
    # material. The slot is chosen by that measurement, not inherited
    # from whichever faces happened to dominate the removed set.
    cands = []
    for slot, mat in enumerate(me.materials):
        im = _image_of(mat)
        if im is None:
            continue
        r = skin_rectangle(im)
        r["material_slot"] = slot
        r["material"] = mat.name
        cands.append(r)
    rep["atlas_candidates"] = [
        {k: c[k] for k in ("material", "material_slot", "image",
                           "side_px", "all_skin", "u0", "u1", "v0", "v1")}
        for c in cands]
    usable = [c for c in cands if c["all_skin"]]
    if not usable:
        raise SystemExit("REFUSED: no all-skin square on any atlas")
    rect = max(usable, key=lambda c: c["side_px"])
    skin_slot = rect["material_slot"]
    rep["skin_uv_rectangle"] = rect

    # ---- delete the old reconstruction ---------------------------------
    bm = bmesh.new()
    bm.from_mesh(me)
    for seq in (bm.verts, bm.edges, bm.faces):
        seq.ensure_lookup_table()
        seq.index_update()
    oi = bm.verts.layers.int.get("af_orig_index") \
        or bm.verts.layers.int.new("af_orig_index")
    for v in bm.verts:
        v[oi] = int(orig0[v.index]) + 1
    sfl = bm.faces.layers.int.get("af_source_face") \
        or bm.faces.layers.int.new("af_source_face")
    for f in bm.faces:
        f[sfl] = int(src0[f.index]) + 1
    me.vertices.foreach_set("co", pre_keys[0].reshape(-1))
    me.update()
    bm.free()
    bm = bmesh.new()
    bm.from_mesh(me)
    for seq in (bm.verts, bm.edges, bm.faces):
        seq.ensure_lookup_table()
        seq.index_update()
    oi = bm.verts.layers.int["af_orig_index"]
    sfl = bm.faces.layers.int["af_source_face"]
    bmesh.ops.delete(bm, geom=[bm.faces[i] for i in doomed],
                     context="FACES")
    for seq in (bm.verts, bm.edges, bm.faces):
        seq.ensure_lookup_table()
        seq.index_update()

    new_faces = []
    for side in ("Left", "Right"):
        hh, prox, e1, e2 = limb_frame(arm, M, side)
        gs_lo, gs_hi = garments[side]["station_mm"]
        bedges = []
        for e in bm.edges:
            if len(e.link_faces) != 1:
                continue
            mid = (np.array(e.verts[0].co) + np.array(e.verts[1].co)) * 0.5
            midw = mid @ mw[:3, :3].T + mw[:3, 3]
            s, r, _t = cyl(midw, hh, prox, e1, e2)
            if 20.0 <= s[0] <= 250.0 and r[0] <= 90.0:
                bedges.append((e.verts[0].index, e.verts[1].index))
        groups = split_loops(bedges)
        if len(groups) != 2:
            rep["refusals"].append("%s: %d boundary loops, expected 2"
                                   % (side, len(groups)))
            continue
        cycles = [order_loop(g) for g in groups]
        if any(c is None for c in cycles):
            rep["refusals"].append("%s: a boundary loop is not simple"
                                   % side)
            continue
        vobj = {v.index: v for v in bm.verts}
        info = []
        for c in cycles:
            pts = np.array([vobj[i].co for i in c], dtype=np.float64)
            s, r, t = cyl(pts @ mw[:3, :3].T + mw[:3, 3],
                          hh, prox, e1, e2)
            info.append({"cycle": c, "s": s, "r": r, "t": t,
                         "mid": float(np.median(s))})
        info.sort(key=lambda d: d["mid"])
        dist, prx = info[0], info[1]
        s0m, s1m = dist["mid"], prx["mid"]
        length = s1m - s0m
        rings = max(6, int(round(length / RING_PITCH_MM)))
        th = np.linspace(-np.pi, np.pi, SECTORS, endpoint=False)

        r_d = ring_profile(th, dist["t"], dist["r"])
        r_p = ring_profile(th, prx["t"], prx["r"])
        s_d = ring_profile(th, dist["t"], dist["s"])
        s_p = ring_profile(th, prx["t"], prx["s"])

        def circsmooth(a, rounds=PROFILE_SMOOTH_ROUNDS):
            """Low-pass a rim profile around the limb.

            Where the rim runs longitudinally two vertices sit at almost
            the same angle and very different stations. Sampled straight
            onto the sectors that is a cliff, and the ring row built on
            it folds. The zipper still reaches the rim's real vertices,
            so nothing is lost by letting the RINGS see a smooth rim.
            """
            for _ in range(rounds):
                a = (np.roll(a, 1) + 2.0 * a + np.roll(a, -1)) * 0.25
            return a

        r_d = circsmooth(r_d)
        r_p = circsmooth(r_p)
        s_d = circsmooth(s_d)
        s_p = circsmooth(s_p)
        # each rim's deviation from its own median, decaying along the arm
        ds = s_d - s0m
        dp = s_p - s1m

        # The loft is a RADIUS FIELD over an exact (ring x sector)
        # grid. Station and angle are never touched after they are
        # chosen, so the rings stay ordered and the sector phase stays
        # exact; only the radius is clamped and relaxed. Moving the
        # vertices themselves -- along a garment normal, or toward a
        # neighbour average -- drags them in station and angle too,
        # which is what made the rings wander and the faces fold.
        us = ([0.20 / rings] + [i / float(rings) for i in range(1, rings)]
              + [1.0 - 0.20 / rings])
        ST = np.empty((len(us), SECTORS))
        RR = np.empty((len(us), SECTORS))
        for i, u in enumerate(us):
            base = s0m + (s1m - s0m) * u
            wd = np.exp(-(base - s0m) / RIM_DECAY_MM)
            wp = np.exp(-(s1m - base) / RIM_DECAY_MM)
            ST[i] = base + ds * wd + dp * wp
            RR[i] = ((r_d * (1 - u) + r_p * u) * (1 - wd - wp)
                     + r_d * wd + r_p * wp)

        # TRIED AND REJECTED: giving rows 0 and -1 the rim's raw
        # profile, to lay the zipper flat against it. It moves the
        # break rather than removing it -- the rim dihedral went from
        # 44 to 96 deg at p90 and the interior from 36 to 110 at p99,
        # because a raw rim profile resampled onto 96 sectors is a
        # sawtooth and every ring quad next to it inherits the teeth.
        # The rims are reached through the ZIPPER, not through a ring.
        # A rim vertex well below its own median makes the decay term
        # fall faster than the base rises, so two rings CROSS at that
        # sector: a 0.018 mm edge, an aspect of 165 and a 162 deg fold.
        # Station must advance along the arm at every sector.
        for i in range(1, ST.shape[0]):
            ST[i] = np.maximum(ST[i], ST[i - 1] + MIN_RING_STEP_MM)

        # The ceiling the garment imposes, measured once. Smoothing and
        # then clamping again just puts the roughness back; the field is
        # relaxed UNDER a fixed ceiling instead, which converges to the
        # smoothest surface that still clears the garment.
        LIM = np.full_like(RR, np.inf)
        rejected = 0
        for i in range(ST.shape[0]):
            for j in range(SECTORS):
                if not (gs_lo <= ST[i, j] <= gs_hi):
                    continue
                axis_p = hh + prox * (ST[i, j] / 1000.0)
                rad = e1 * np.cos(th[j]) + e2 * np.sin(th[j])
                hit = garments[side]["bvh"].ray_cast(
                    Vector(axis_p), Vector(rad), 0.30)
                if hit[0] is None:
                    continue
                lim = hit[3] * 1000.0 - CLEARANCE_MM
                # A ray from the axis can graze an inward fold of the
                # garment and come back with a few millimetres. Pulling
                # one sector of skin to r=4 mm while its neighbours sit
                # at 45 leaves a spike, and that spike is both the 165
                # aspect and the 162 deg fold. A clearance limit that
                # would take more than a third of the local radius is
                # not a clearance limit.
                if lim > CLAMP_FLOOR_FRACTION * RR[i, j]:
                    LIM[i, j] = lim
                else:
                    rejected += 1
        # a ceiling that is itself rough -- the garment's inner relief --
        # is lowered to its own local minimum first, so following it
        # cannot corrugate the skin
        LIM = np.minimum(LIM, np.minimum(np.roll(LIM, 1, axis=1),
                                         np.roll(LIM, -1, axis=1)))
        clamped = int(np.isfinite(LIM).sum())
        rep.setdefault("clamp_limits_rejected", {})[side] = rejected
        RR = np.minimum(RR, LIM)
        for _ in range(SMOOTH_ROUNDS * 3):
            nxt = RR.copy()
            for i in range(2, RR.shape[0] - 2):
                avg = (np.roll(RR[i], 1) + np.roll(RR[i], -1)
                       + RR[i - 1] + RR[i + 1]) * 0.25
                nxt[i] = RR[i] * (1 - SMOOTH_MID) + avg * SMOOTH_MID
            RR = np.minimum(nxt, LIM)

        ring_ids, ring_st = [], []
        for i in range(ST.shape[0]):
            ids = []
            for j in range(SECTORS):
                axis_p = hh + prox * (ST[i, j] / 1000.0)
                rad = e1 * np.cos(th[j]) + e2 * np.sin(th[j])
                p = axis_p + rad * (RR[i, j] / 1000.0)
                v = bm.verts.new(
                    Vector((p @ mwi[:3, :3].T + mwi[:3, 3]).tolist()))
                v[oi] = 0
                ids.append(v)
            ring_ids.append(ids)
            ring_st.append(float(np.median(ST[i])))
        bm.verts.ensure_lookup_table()
        bm.verts.index_update()

        # uv: cylinder -> the all-skin rectangle, seam handled per face
        u0, u1 = rect["u0"], rect["u1"]
        v0, v1 = rect["v0"], rect["v1"]

        nrow = len(ring_ids)
        lo_pad = (ring_st[0] - s0m) / max(s1m - s0m, 1e-6)
        hi_pad = (s1m - ring_st[-1]) / max(s1m - s0m, 1e-6)
        del nrow

        def uv_row(i):
            """v for ring i, from its REAL station.

            The rims own v0 and v1. Spacing the rows by ring index
            instead stretches the texture wherever the rings bunch up,
            which is exactly at the rims.
            """
            f = (ring_st[i] - s0m) / max(s1m - s0m, 1e-6)
            return v0 + (v1 - v0) * min(max(f, lo_pad * 0.5),
                                        1.0 - hi_pad * 0.5)

        def uv_of(ring_i, j):
            a = j / float(SECTORS)
            return np.array([u0 + (u1 - u0) * a, uv_row(ring_i)])

        def mk(vs, uvs):
            if len({id(v) for v in vs}) != len(vs):
                return
            try:
                f = bm.faces.new(vs)
            except ValueError:
                return
            f[sfl] = 0
            new_faces.append((f, uvs))

        for i in range(len(ring_ids) - 1):
            a, b2 = ring_ids[i], ring_ids[i + 1]
            for j in range(SECTORS):
                k = (j + 1) % SECTORS
                ja = j + 1 if k == 0 else k
                mk((a[j], a[k], b2[k], b2[j]),
                   (uv_of(i, j), uv_of(i, ja), uv_of(i + 1, ja),
                    uv_of(i + 1, j)))
        for d, ring, ri, rim_is_distal in (
                (dist, ring_ids[0], 0, True),
                (prx, ring_ids[-1], len(ring_ids) - 1, False)):
            cyc = list(d["cycle"])
            tt = np.array(d["t"], dtype=np.float64)
            step = ((np.roll(tt, -1) - tt + np.pi) % (2 * np.pi)) - np.pi
            if step.sum() < 0:
                cyc = cyc[::-1]
                tt = tt[::-1]
            k0 = int(np.argmin(np.abs(((tt - th[0] + np.pi)
                                       % (2 * np.pi)) - np.pi)))
            cyc = cyc[k0:] + cyc[:k0]
            tt = np.concatenate([tt[k0:], tt[:k0]])
            rim = [vobj[i] for i in cyc]
            a_par = monotone_angle(tt)
            b_par = np.linspace(0.0, 1.0, len(ring) + 1)
            uvof = {}
            rim_v = v0 if rim_is_distal else v1
            for idx2, v in enumerate(rim):
                uvof[id(v)] = np.array(
                    [u0 + (u1 - u0) * a_par[idx2], rim_v])
            for j, v in enumerate(ring):
                uvof[id(v)] = uv_of(ri, j)
            # The quads run distal -> proximal. The distal band goes
            # rim -> ring and the proximal band ring -> rim; feeding
            # both in the same order winds one of them backwards, and
            # every face in it renders folded against its neighbour.
            pair = ((rim, a_par, ring, b_par) if rim_is_distal
                    else (ring, b_par, rim, a_par))
            for tri in zipper(*pair):
                mk(tri, tuple(uvof[id(v)] for v in tri))

        rep["sides"][side] = {
            "rings": len(ring_ids), "sectors": SECTORS,
            "length_mm": round(float(length), 2),
            "ring_pitch_mm": round(float(length / rings), 2),
            "rim_decay_mm": RIM_DECAY_MM,
            "clamped_for_clearance": clamped,
            "rim_vertices": {"distal": len(dist["cycle"]),
                             "proximal": len(prx["cycle"])}}

    # one orientation for the whole reconstruction
    bm.normal_update()
    bm.faces.index_update()
    bm.verts.index_update()
    frames = {s2: limb_frame(arm, M, s2) for s2 in ("Left", "Right")}
    flipped = 0
    for f, _uv in new_faces:
        c = np.array(f.calc_center_median()) @ mw[:3, :3].T + mw[:3, 3]
        n = np.array(f.normal) @ mw[:3, :3].T
        near = min(("Left", "Right"),
                   key=lambda s2: abs(cyl(c, *frames[s2])[1][0]))
        hh, prox, e1, e2 = frames[near]
        d = c - hh
        radial = d - (d @ prox) * prox
        if np.linalg.norm(radial) > 1e-9 and float(n @ radial) < 0:
            f.normal_flip()
            flipped += 1
    rep["faces_oriented_outward"] = flipped
    bm.normal_update()
    bm.faces.index_update()
    uv_plan = {f.index: uvs for f, uvs in new_faces}
    new_face_ids = sorted(uv_plan)
    new_vert_ids = [v.index for v in bm.verts if v[oi] == 0]
    orig_of = np.array([v[oi] - 1 for v in bm.verts], dtype=np.int64)
    bm.to_mesh(me)
    bm.free()
    me.update()

    # ---- keys, weights, uvs, materials ---------------------------------
    post_n = len(me.vertices)
    post_f = len(me.polygons)
    post_co = np.empty(post_n * 3, dtype=np.float64)
    me.vertices.foreach_get("co", post_co)
    post_co = post_co.reshape(post_n, 3)
    post_w = post_co @ mw[:3, :3].T + mw[:3, 3]
    nbrs = {}
    for vi in new_vert_ids:
        hits = kd.find_n(Vector(post_w[vi]), 4)
        tot = sum(1.0 / max(d, 1e-5) for _c, _i, d in hits)
        nbrs[vi] = [(i, (1.0 / max(d, 1e-5)) / tot) for _c, i, d in hits]
    final = post_co.copy()
    basis = post_co.copy()
    for vi in range(post_n):
        o = orig_of[vi]
        if o >= 0:
            final[vi] = pre_verts[o]
            basis[vi] = pre_keys[0][o]
    me.vertices.foreach_set("co", final.reshape(-1))
    me.shape_keys.key_blocks[0].data.foreach_set("co", basis.reshape(-1))
    for ki, name in enumerate(key_names):
        if ki == 0:
            continue
        kb = me.shape_keys.key_blocks.get(name)
        if kb is None:
            kb = body.shape_key_add(name=name, from_mix=False)
        a = basis.copy()
        for vi in range(post_n):
            o = orig_of[vi]
            if o >= 0:
                a[vi] = pre_keys[ki][o]
        for vi in new_vert_ids:
            delta = np.zeros(3)
            for oidx, wt in nbrs[vi]:
                delta += (pre_keys[ki][oidx] - pre_keys[0][oidx]) * wt
            a[vi] = basis[vi] + delta
        kb.data.foreach_set("co", a.reshape(-1))
    me.update()

    for vi in new_vert_ids:
        acc = {}
        for oidx, wt in nbrs[vi]:
            for nm2, val in pre_w.get(int(oidx), {}).items():
                acc[nm2] = acc.get(nm2, 0.0) + val * wt
        for nm2, val in acc.items():
            vgp = body.vertex_groups.get(nm2)
            if vgp is not None and val > 1e-4:
                vgp.add([vi], min(1.0, val), "REPLACE")

    uvl = me.uv_layers.active
    pls = np.empty(post_f, dtype=np.int32)
    plt = np.empty(post_f, dtype=np.int32)
    me.polygons.foreach_get("loop_start", pls)
    me.polygons.foreach_get("loop_total", plt)
    flat = np.empty(len(me.loops) * 2, dtype=np.float64)
    uvl.data.foreach_get("uv", flat)
    flat = flat.reshape(-1, 2)
    post_mi = np.empty(post_f, dtype=np.int32)
    me.polygons.foreach_get("material_index", post_mi)
    for fi in new_face_ids:
        uvs = uv_plan[fi]
        s0, t0 = int(pls[fi]), int(plt[fi])
        for k in range(min(t0, len(uvs))):
            flat[s0 + k] = uvs[k]
        post_mi[fi] = skin_slot
    uvl.data.foreach_set("uv", flat.reshape(-1))
    me.polygons.foreach_set("material_index", post_mi)
    me.update()

    A2 = mesh_arrays(body)
    cls2 = classes_per_material(bpy, body, A2, 2)
    rep["reconstruction"] = {
        "faces": len(new_face_ids), "vertices": len(new_vert_ids),
        "faces_reading_garment_texels": int(
            np.isin(cls2[np.array(new_face_ids)],
                    list(GARMENT_CLASSES)).sum()),
        "material_slot": skin_slot,
        "shape_keys": len(me.shape_keys.key_blocks)}

    for o in meshes:
        if o.name.startswith("ForearmGarment_"):
            rep["garment"]["after"][o.name] = object_digest(o)
    for k, v in rep["garment"]["before"].items():
        if rep["garment"]["after"].get(k) != v:
            rep["refusals"].append("%s changed during the skin rebuild" % k)

    (out_dir / "skin-rebuild.json").write_text(
        json.dumps(rep, indent=2) + "\n", encoding="utf-8", newline="\n")
    bpy.ops.wm.save_as_mainfile(filepath=str(cand))
    rep["stage_report"] = str(write_stage_report(cand, stage="forearm_skin_rebuild"))
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
