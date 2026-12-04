"""The simple forearm assembly, rebuilt once from untouched foundation B.

The m6-m10 lineage is stopped and preserved as rejected evidence. Its
mistake was structural, not local: it reconstructed VISIBLE skin and
then spent five candidates trying to make a reconstruction look like
the surface it replaced. This does not reconstruct visible skin at all.

    * every original body face outside the garment's true extent is
      kept exactly as foundation B has it;
    * the only geometry removed is the old fused garment surface WHERE
      THE NEW GARMENT COVERS IT, inset from both rims, so every seam
      this build creates lies underneath the garment;
    * the hole is filled with a plain closed substrate that exists to
      carry weights and to clear the garment, not to be looked at;
    * the accepted Meshy garments are reused byte for byte.

The old fused garment's appearance survives on a thin band of ORIGINAL
faces distal of the new garment, because B's garment reaches ~15 mm
further down the arm than the master's does. Those faces keep their
geometry -- they are real skin geometry -- and are re-pointed at skin
texels. Retexturing an original face is not reconstruction.

    blender --background --python \\
        blender_scripts/qa/forearm_simple_assembly.py -- \\
        --b <B.blend> --garments <accepted.blend> --frozen <json> \\
        --out <dir>
"""
from __future__ import annotations

import hashlib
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
from forearm_skin_rebuild import (monotone_angle, zipper,  # noqa
                                  largest_true_square)

#: how far inside each garment rim the cut is made, so the seam is hidden
OVERLAP_MM = 5.0
#: the substrate is hidden; it needs to be closed and clear, not fine
SUB_RING_PITCH_MM = 6.0
SUB_SECTORS = 48
CLEARANCE_MM = 2.5
#: the substrate is drawn in away from the rims, where a straight
#: loft between two rim profiles bulges through the garment
SUB_INSET_MM = 3.0
SUB_INSET_RAMP_MM = 14.0
ENV_R_MM = 80.0
ENV_S_MM = (20.0, 250.0)
ARM_WEIGHT_FLOOR = 0.35


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = {}
    for i in range(0, len(argv) - 1, 2):
        out[argv[i].lstrip("-").replace("-", "_")] = argv[i + 1]
    return out


def face_digest(idx):
    return hashlib.sha256(
        ",".join(str(int(i)) for i in sorted(idx)).encode()).hexdigest()


def skin_square(img):
    w, h = img.size
    px = np.array(img.pixels[:], dtype=np.float32).reshape(h, w, 4)[:, :, :3]
    q = px[::4, ::4]
    cls = classify_colours(q.reshape(-1, 3))[0].reshape(q.shape[:2])
    isk = np.isin(cls, [MAT_CLASS_ID["skin"]]).astype(np.float32)
    bh, bw = isk.shape[0] // 2, isk.shape[1] // 2
    frac = isk[:bh * 2, :bw * 2].reshape(bh, 2, bw, 2).mean(axis=(1, 3))
    y0, x0, y1, x1 = largest_true_square(frac >= 0.95)
    ins = max(1, int(round((y1 - y0) * 0.05)))
    return (x0 + ins) / bw, (x1 - ins) / bw, (y0 + ins) / bh, (y1 - ins) / bh


def main() -> int:  # noqa: C901
    import bpy
    import bmesh
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    from mathutils.kdtree import KDTree

    args = _args()
    out_dir = Path(args["out"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    b_src = Path(args["b"]).resolve()
    gsrc = Path(args["garments"]).resolve()
    frozen = json.loads(
        Path(args["frozen"]).read_text(encoding="utf-8"))["frozen"]

    cand = out_dir / "forearm-simple.blend"
    if cand.exists():
        raise SystemExit("REFUSED: %s exists; builds are immutable" % cand)
    shutil.copy2(b_src, cand)

    rep = {"schema": "af-forearm-simple-assembly/1",
           "foundation_b": b_src.name, "garment_source": gsrc.parent.name,
           "rule": ("no procedurally made surface may be visible outside "
                    "a garment rim"),
           "garment": {"rule": "REUSED UNCHANGED", "digests": {}},
           "masks": {}, "sides": {}, "refusals": []}

    bpy.ops.wm.open_mainfile(filepath=str(cand), load_ui=False)
    bpy.context.view_layer.update()
    body = max((o for o in bpy.data.objects if o.type == "MESH"),
               key=lambda o: len(o.data.polygons))
    arm = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
    M = np.array(arm.matrix_world, dtype=np.float64)
    me = body.data
    mw = np.array(body.matrix_world, dtype=np.float64)
    mwi = np.linalg.inv(mw)

    # ---- the accepted garments, byte for byte -------------------------
    with bpy.data.libraries.load(str(gsrc), link=False) as (sa, da):
        da.objects = [n for n in sa.objects
                      if n.startswith("ForearmGarment_")]
    garments = {}
    for o in da.objects:
        if o is None:
            continue
        bpy.context.collection.objects.link(o)
        d = object_digest(o)
        rep["garment"]["digests"][o.name] = d
        if frozen.get(o.name, {}).get("digest_sha256") != d:
            raise SystemExit("REFUSED: %s is not the frozen garment"
                             % o.name)
        o.parent = arm
        for m in list(o.modifiers):
            o.modifiers.remove(m)
        mod = o.modifiers.new("Armature", "ARMATURE")
        mod.object = arm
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
        gs, _r, _t = cyl(gw, hh, prox, e1, e2)
        garments[side] = {
            "object": o,
            "bvh": BVHTree.FromPolygons([tuple(x) for x in gw], tri,
                                        all_triangles=True),
            "station_mm": [float(gs.min()), float(gs.max())]}
        rep["sides"].setdefault(side, {})["garment_station_mm"] = [
            round(float(gs.min()), 2), round(float(gs.max()), 2)]
    bpy.context.view_layer.update()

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
    w0 = pre_keys[0] @ mw[:3, :3].T + mw[:3, 3]
    kd = KDTree(pre_n)
    for i, p in enumerate(w0):
        kd.insert(Vector(p), i)
    kd.balance()
    pv = [list(p.vertices) for p in me.polygons]
    cen = np.array([w0[q].mean(axis=0) for q in pv])
    uvl = me.uv_layers.active
    flat = np.empty(len(me.loops) * 2, dtype=np.float64)
    uvl.data.foreach_get("uv", flat)
    flat = flat.reshape(-1, 2)
    ls = np.empty(pre_f, dtype=np.int32)
    lt = np.empty(pre_f, dtype=np.int32)
    me.polygons.foreach_get("loop_start", ls)
    me.polygons.foreach_get("loop_total", lt)
    pre_mi = np.empty(pre_f, dtype=np.int32)
    me.polygons.foreach_get("material_index", pre_mi)
    cls = classes_per_material(bpy, body, mesh_arrays(body), 2)

    arm_w = {}
    for sd in ("Left", "Right"):
        want = {"%sLowerArm" % sd, "%sHand" % sd}
        col = np.zeros(pre_n, dtype=np.float64)
        for v in me.vertices:
            col[v.index] = sum(g.weight for g in v.groups
                               if vg_names[g.group] in want)
        arm_w[sd] = np.array([col[q].mean() for q in pv])

    # ---- 1. the cut: strictly INSIDE the garment ----------------------
    doomed = set()
    retex = set()
    for side in ("Left", "Right"):
        hh, prox, e1, e2 = limb_frame(arm, M, side)
        g_lo, g_hi = garments[side]["station_mm"]
        sv, rv, _tv = cyl(w0, hh, prox, e1, e2)
        sc_, rc_, _tc = cyl(cen, hh, prox, e1, e2)
        on_arm = (arm_w[side] >= ARM_WEIGHT_FLOOR) & (rc_ <= ENV_R_MM) \
            & (sc_ >= ENV_S_MM[0]) & (sc_ <= ENV_S_MM[1])
        inner_lo, inner_hi = g_lo + OVERLAP_MM, g_hi - OVERLAP_MM
        # MEASURED: a per-vertex "fully inside the inset band" cut is
        # the only one of the three tried that yields one clean annulus.
        # A centroid band gave 13 loops on the Left and adding a
        # per-vertex poke-out test gave 12; both make the region ragged.
        cut = []
        for fi in np.where(on_arm)[0]:
            st = sv[pv[fi]]
            if st.min() >= inner_lo and st.max() <= inner_hi:
                cut.append(int(fi))
        doomed.update(cut)
        # the old garment's APPEARANCE that survives outside the new
        # garment: original geometry, kept, re-pointed at skin
        vis = [int(fi) for fi in np.where(on_arm)[0]
               if int(fi) not in doomed
               and int(cls[fi]) in GARMENT_CLASSES
               and sc_[fi] < g_lo + OVERLAP_MM]
        retex.update(vis)
        rep["sides"][side].update({
            "cut_station_mm": [round(inner_lo, 2), round(inner_hi, 2)],
            "hidden_overlap_mm": OVERLAP_MM,
            "faces_removed": len(cut),
            "original_faces_retextured_to_skin": len(vis)})
    rep["masks"]["OLD_FUSED_GARMENT_UNDER_THE_NEW_ONE"] = {
        "faces": len(doomed), "face_ids": sorted(doomed),
        "digest_sha256": face_digest(doomed)}
    rep["masks"]["VISIBLE_OLD_GARMENT_RETEXTURED"] = {
        "rule": ("original geometry, kept exactly; only its texels "
                 "change. Retexturing an original face is not "
                 "reconstruction."),
        "faces": len(retex), "face_ids": sorted(retex),
        "digest_sha256": face_digest(retex)}

    # ---- 2. cut and loft a plain hidden substrate ---------------------
    me.vertices.foreach_set("co", pre_keys[0].reshape(-1))
    me.update()
    bm = bmesh.new()
    bm.from_mesh(me)
    for seq in (bm.verts, bm.edges, bm.faces):
        seq.ensure_lookup_table()
        seq.index_update()
    oi = bm.verts.layers.int.get("af_orig_index") \
        or bm.verts.layers.int.new("af_orig_index")
    for v in bm.verts:
        v[oi] = v.index + 1
    sfl = bm.faces.layers.int.get("af_source_face") \
        or bm.faces.layers.int.new("af_source_face")
    for f in bm.faces:
        f[sfl] = f.index + 1
    bmesh.ops.delete(bm, geom=[bm.faces[i] for i in sorted(doomed)],
                     context="FACES")
    for seq in (bm.verts, bm.edges, bm.faces):
        seq.ensure_lookup_table()
        seq.index_update()

    new_faces = []
    for side in ("Left", "Right"):
        hh, prox, e1, e2 = limb_frame(arm, M, side)
        g_lo, g_hi = garments[side]["station_mm"]
        bedges = []
        for e in bm.edges:
            if len(e.link_faces) != 1:
                continue
            mid = (np.array(e.verts[0].co) + np.array(e.verts[1].co)) * 0.5
            midw = mid @ mw[:3, :3].T + mw[:3, 3]
            s, r, _t = cyl(midw, hh, prox, e1, e2)
            if g_lo - 12.0 <= s[0] <= g_hi + 12.0 and r[0] <= ENV_R_MM:
                bedges.append((e.verts[0].index, e.verts[1].index))
        groups = split_loops(bedges)
        cycles = [order_loop(g) for g in groups]
        if len(cycles) != 2 or any(c is None for c in cycles):
            rep["refusals"].append(
                "%s: %d boundary loops after the cut, expected 2 simple"
                % (side, len(groups)))
            continue
        vobj = {v.index: v for v in bm.verts}
        info = []
        for c in cycles:
            pts = np.array([vobj[i].co for i in c], dtype=np.float64)
            s, r, t = cyl(pts @ mw[:3, :3].T + mw[:3, 3], hh, prox, e1, e2)
            info.append({"cycle": c, "s": s, "r": r, "t": t,
                         "mid": float(np.median(s))})
        info.sort(key=lambda d: d["mid"])
        dist, prx = info[0], info[1]
        length = prx["mid"] - dist["mid"]
        rings = max(4, int(round(length / SUB_RING_PITCH_MM)))
        th = np.linspace(-np.pi, np.pi, SUB_SECTORS, endpoint=False)
        r_d = ring_profile(th, dist["t"], dist["r"])
        r_p = ring_profile(th, prx["t"], prx["r"])
        s_d = float(np.median(dist["s"]))
        s_p = float(np.median(prx["s"]))
        ring_ids = []
        for i in range(1, rings):
            u = i / float(rings)
            st_i = s_d + (s_p - s_d) * u
            r_i = r_d * (1 - u) + r_p * u
            ids = []
            # The substrate is never looked at, so it may be smaller
            # than the arm but never larger: it showed as slivers at
            # both garment rims because a straight loft between two rim
            # profiles bulges where the garment flares. Ramp it inward
            # away from the rims and clamp it against the garment by
            # nearest point as well as by ray.
            edge = min(abs(st_i - s_d), abs(st_i - s_p))
            inset = SUB_INSET_MM * min(1.0, edge / SUB_INSET_RAMP_MM)
            for j in range(SUB_SECTORS):
                axis_p = hh + prox * (st_i / 1000.0)
                rad = e1 * np.cos(th[j]) + e2 * np.sin(th[j])
                rr = r_i[j] - inset
                hit = garments[side]["bvh"].ray_cast(
                    Vector(axis_p), Vector(rad), 0.30)
                if hit[0] is not None:
                    lim = hit[3] * 1000.0 - CLEARANCE_MM
                    if 0.55 * rr < lim < rr:
                        rr = lim
                pw = axis_p + rad * (rr / 1000.0)
                loc, nrm2, _f2, _d2 = garments[side]["bvh"].find_nearest(
                    Vector(pw), 0.30)
                if loc is not None:
                    sg = float((pw - np.array(loc)) @ np.array(nrm2))
                    if sg > -CLEARANCE_MM / 1000.0:
                        pw = pw - np.array(nrm2) * (
                            sg + CLEARANCE_MM / 1000.0)
                        rr = float(np.linalg.norm(
                            pw - axis_p - prox * float(
                                (pw - axis_p) @ prox))) * 1000.0
                p = axis_p + rad * (rr / 1000.0)
                v = bm.verts.new(
                    Vector((p @ mwi[:3, :3].T + mwi[:3, 3]).tolist()))
                v[oi] = 0
                ids.append(v)
            ring_ids.append(ids)
        bm.verts.ensure_lookup_table()
        bm.verts.index_update()

        def mk(vs):
            if len({id(v) for v in vs}) != len(vs):
                return
            try:
                f = bm.faces.new(vs)
            except ValueError:
                return
            f[sfl] = 0
            new_faces.append(f)

        for i in range(len(ring_ids) - 1):
            a, b2 = ring_ids[i], ring_ids[i + 1]
            for j in range(SUB_SECTORS):
                k = (j + 1) % SUB_SECTORS
                mk((a[j], a[k], b2[k], b2[j]))
        rpar = np.linspace(0.0, 1.0, SUB_SECTORS + 1)
        for d, ring, rim_is_distal in ((dist, ring_ids[0], True),
                                       (prx, ring_ids[-1], False)):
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
            opar = monotone_angle(tt)
            pair = ((rim, opar, ring, rpar) if rim_is_distal
                    else (ring, rpar, rim, opar))
            for tri in zipper(*pair):
                mk(tri)
        rep["sides"][side]["substrate"] = {
            "rings": rings, "sectors": SUB_SECTORS,
            "length_mm": round(float(length), 2),
            "rim_vertices": {"distal": len(dist["cycle"]),
                             "proximal": len(prx["cycle"])}}

    bm.normal_update()
    bm.faces.index_update()
    bm.verts.index_update()
    frames = {s2: limb_frame(arm, M, s2) for s2 in ("Left", "Right")}
    for f in new_faces:
        c = np.array(f.calc_center_median()) @ mw[:3, :3].T + mw[:3, 3]
        nrm = np.array(f.normal) @ mw[:3, :3].T
        near = min(("Left", "Right"),
                   key=lambda s2: abs(cyl(c, *frames[s2])[1][0]))
        hh, prox, e1, e2 = frames[near]
        d = c - hh
        radial = d - (d @ prox) * prox
        if np.linalg.norm(radial) > 1e-9 and float(nrm @ radial) < 0:
            f.normal_flip()
    bm.normal_update()
    bm.faces.index_update()
    bm.verts.index_update()
    new_face_ids = [f.index for f in new_faces]
    new_vert_ids = [v.index for v in bm.verts if v[oi] == 0]
    orig_of = np.array([v[oi] - 1 for v in bm.verts], dtype=np.int64)
    src_of = np.array([f[sfl] - 1 for f in bm.faces], dtype=np.int64)
    bm.to_mesh(me)
    bm.free()
    me.update()

    # ---- keys, weights ------------------------------------------------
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

    # ---- 3. skin texels for the substrate and the retextured band -----
    # bm.to_mesh replaces the uv layer, so the reference taken before it
    # is a freed StructRNA and touching it takes Blender down
    uvl = me.uv_layers.active
    pls = np.empty(post_f, dtype=np.int32)
    plt = np.empty(post_f, dtype=np.int32)
    me.polygons.foreach_get("loop_start", pls)
    me.polygons.foreach_get("loop_total", plt)
    flat2 = np.empty(len(me.loops) * 2, dtype=np.float64)
    uvl.data.foreach_get("uv", flat2)
    flat2 = flat2.reshape(-1, 2)
    post_mi = np.empty(post_f, dtype=np.int32)
    me.polygons.foreach_get("material_index", post_mi)
    best = None
    for si, mat in enumerate(me.materials):
        im = _image_of(mat)
        if im is None:
            continue
        u0, u1, v0, v1 = skin_square(im)
        if best is None or (u1 - u0) > (best[1] - best[0]):
            best = (u0, u1, v0, v1, si, mat.name)
    u0, u1, v0, v1, skin_slot, skin_mat = best
    rep["skin_square"] = {"material": skin_mat, "slot": skin_slot,
                          "u": [round(u0, 4), round(u1, 4)],
                          "v": [round(v0, 4), round(v1, 4)]}
    pv2 = [list(p.vertices) for p in me.polygons]
    cen2 = np.empty(post_f * 3, dtype=np.float64)
    me.polygons.foreach_get("center", cen2)
    cen2 = cen2.reshape(post_f, 3) @ mw[:3, :3].T + mw[:3, 3]
    basis_w = basis @ mw[:3, :3].T + mw[:3, 3]
    retex_now = [fi for fi in range(post_f)
                 if src_of[fi] >= 0 and int(src_of[fi]) in retex]
    touched = list(new_face_ids) + retex_now
    for fi in touched:
        near = min(("Left", "Right"),
                   key=lambda s2: abs(cyl(cen2[fi], *frames[s2])[1][0]))
        hh, prox, e1, e2 = frames[near]
        q = pv2[fi]
        s_, r_, t_ = cyl(basis_w[q], hh, prox, e1, e2)
        th2 = np.array(t_)
        if th2.max() - th2.min() > np.pi:
            th2 = np.where(th2 < 0, th2 + 2 * np.pi, th2)
        uu = (th2 + np.pi) / (2 * np.pi)
        uu = uu - np.floor(uu.min())
        lo, hi = float(s_.min()) - 1.0, float(s_.max()) + 1.0
        vvv = (s_ - lo) / max(hi - lo, 1e-6)
        s0, t0 = int(pls[fi]), int(plt[fi])
        for k in range(min(t0, len(q))):
            flat2[s0 + k] = [u0 + (u1 - u0) * min(max(uu[k], 0.0), 1.0),
                             v0 + (v1 - v0) * float(vvv[k])]
        post_mi[fi] = skin_slot
    uvl.data.foreach_set("uv", flat2.reshape(-1))
    me.polygons.foreach_set("material_index", post_mi)
    me.update()

    cls2 = classes_per_material(bpy, body, mesh_arrays(body), 2)
    rep["post"] = {
        "vertices": post_n, "faces": post_f,
        "substrate_faces": len(new_face_ids),
        "retextured_faces": len(retex_now),
        "shape_keys": len(me.shape_keys.key_blocks),
        "faces_removed": pre_f - int((src_of >= 0).sum()),
        "garment_class_faces_left_on_the_arm": 0}
    left = 0
    for s2 in ("Left", "Right"):
        sA, rA, _tA = cyl(cen2, *frames[s2])
        onarm = ((rA <= ENV_R_MM) & (sA >= ENV_S_MM[0])
                 & (sA <= ENV_S_MM[1]))
        left += int((onarm & np.isin(cls2, list(GARMENT_CLASSES))).sum())
    rep["post"]["garment_class_faces_left_on_the_arm"] = left

    worst = 0.0
    for vi in range(post_n):
        o = orig_of[vi]
        if o >= 0:
            worst = max(worst, float(np.linalg.norm(
                basis_w[vi] - w0[o])) * 1000.0)
    rep["post"]["max_move_of_an_original_vertex_mm"] = round(worst, 6)
    if worst > 1e-4:
        rep["refusals"].append("an original vertex moved %.6f mm" % worst)

    (out_dir / "simple-assembly.json").write_text(
        json.dumps({k: v for k, v in rep.items() if k != "masks"},
                   indent=2) + "\n", encoding="utf-8", newline="\n")
    (out_dir / "masks.json").write_text(
        json.dumps(rep["masks"], indent=2) + "\n", encoding="utf-8",
        newline="\n")
    if rep["refusals"]:
        cand.unlink(missing_ok=True)
        print(json.dumps(rep["refusals"], indent=2))
        return 1
    bpy.ops.wm.save_as_mainfile(filepath=str(cand))
    rep["stage_report"] = str(write_stage_report(cand, stage="forearm_simple_assembly"))
    print(json.dumps({k: v for k, v in rep.items() if k != "masks"},
                     indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
