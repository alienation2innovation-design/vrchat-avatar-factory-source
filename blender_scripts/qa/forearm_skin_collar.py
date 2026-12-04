"""Rebuild ONLY the two skin transition collars. Everything else frozen.

Gary accepted the corrected interior ring grid and both garment objects
and scoped this run to the collars, because the refusing edges are all
at them: 39 of 44 are visible on a review camera, and they sit at
stations 60-70 mm and 210-220 mm -- the distal and proximal rims.

Why the old transition failed: the loft met B's jagged rim through one
zipper band whose ring followed a SMOOTHED rim profile. The triangles
therefore leaned across the difference between the smooth ring and the
real rim, and that lean is the dihedral. A hinge in one row cannot be
anything else.

The collar replaces it with a Hermite blend over several rows that is
fixed in POSITION and FIRST DERIVATIVE at both ends:

    t=0   the corrected grid's boundary ring, and the grid's own
          ring-to-ring direction
    t=1   the outermost intact-skin boundary, and the direction the
          intact surface arrives from

so the row next to the rim lies along the intact surface instead of
leaning at it, and no row is a hinge.

    blender --background --python \\
        blender_scripts/qa/forearm_skin_collar.py -- \\
        --candidate <corrected.blend> --frozen <diagnose.json> \\
        --rings <N> --rows <M> --out <dir>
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

from matclass import classes_per_material, GARMENT_CLASSES  # noqa
from ornament_recover import mesh_arrays  # noqa
from forearm_garment_build import (limb_frame, cyl, split_loops,  # noqa
                                   order_loop, ring_profile)
from forearm_skin_diagnose import object_digest  # noqa
from stage_report import write_stage_report  # noqa
from forearm_skin_rebuild import monotone_angle, zipper  # noqa

SECTORS = 96
CLEARANCE_MM = 1.2
ENV_R_MM = 90.0
ENV_S_MM = (20.0, 250.0)
#: how far from a rim a collar face may ever be
COLLAR_WINDOW_MM = 22.0
#: the collar may not push its outer boundary into the elbow,
#: where B's faces are wild. Measured: with no cap the Left
#: proximal collar reached 241.7 mm and every refusing edge
#: that survived was at 230-250 mm -- the new boundary, not
#: the rim the collar was built to fix.
COLLAR_MAX_STATION_MM = 226.0
#: how much of the intact uv step the collar continues per row
UV_STEP = 1.0


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = {}
    for i in range(0, len(argv) - 1, 2):
        out[argv[i].lstrip("-").replace("-", "_")] = argv[i + 1]
    return out


def face_digest(idx):
    return hashlib.sha256(
        ",".join(str(int(i)) for i in sorted(idx)).encode()).hexdigest()


def hermite(t, p0, m0, p1, m1):
    t2, t3 = t * t, t * t * t
    return ((2 * t3 - 3 * t2 + 1) * p0 + (t3 - 2 * t2 + t) * m0
            + (-2 * t3 + 3 * t2) * p1 + (t3 - t2) * m1)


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
    n_intact = int(args.get("rings", 2))
    n_rows = int(args.get("rows", 4))

    cand = out_dir / "forearm-collar-corrected.blend"
    if cand.exists():
        raise SystemExit("REFUSED: %s exists; builds are immutable" % cand)
    shutil.copy2(srcb, cand)

    rep = {"schema": "af-forearm-skin-collar/1",
           "source_candidate": srcb.parent.name,
           "scope": "the two skin transition collars only",
           "collar": {"intact_rings_taken": n_intact,
                      "blend_rows": n_rows, "sectors": SECTORS},
           "garment": {"rule": "FROZEN", "before": {}, "after": {}},
           "interior_grid": {}, "masks": {}, "sides": {}, "refusals": []}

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
            raise SystemExit("REFUSED: %s is not the frozen garment"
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
        gs, _r, _t = cyl(gw, hh, prox, e1, e2)
        garments[side] = {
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
    w0 = pre_keys[0] @ mw[:3, :3].T + mw[:3, 3]
    kd = KDTree(pre_n)
    for i, p in enumerate(w0):
        kd.insert(Vector(p), i)
    kd.balance()

    pv = [list(p.vertices) for p in me.polygons]
    src0 = np.array([int(d.value) - 1
                     for d in me.attributes["af_source_face"].data],
                    dtype=np.int64)
    orig0 = np.array([int(d.value) - 1
                      for d in me.attributes["af_orig_index"].data],
                     dtype=np.int64)
    newv0 = set(int(i) for i in np.where(orig0 < 0)[0])
    recon = set(int(i) for i in np.where(src0 == -1)[0])
    zip_faces = {fi for fi in recon
                 if any(v not in newv0 for v in pv[fi])}
    grid_faces = recon - zip_faces
    rep["interior_grid"]["faces_before"] = len(grid_faces)
    gverts = sorted({v for fi in grid_faces for v in pv[fi]})
    rep["interior_grid"]["digest_before"] = hashlib.sha256(
        np.round(w0[gverts], 6).tobytes()).hexdigest()

    uvl = me.uv_layers.active
    uvb = np.empty(len(me.loops) * 2, dtype=np.float64)
    uvl.data.foreach_get("uv", uvb)
    uvb = uvb.reshape(-1, 2)
    ls = np.empty(pre_f, dtype=np.int32)
    lt = np.empty(pre_f, dtype=np.int32)
    me.polygons.foreach_get("loop_start", ls)
    me.polygons.foreach_get("loop_total", lt)
    pre_mi = np.empty(pre_f, dtype=np.int32)
    me.polygons.foreach_get("material_index", pre_mi)
    vuv = np.zeros((pre_n, 2), dtype=np.float64)
    vuvn = np.zeros(pre_n, dtype=np.int32)
    for fi in range(pre_f):
        s0, t0 = int(ls[fi]), int(lt[fi])
        for k in range(t0):
            v = pv[fi][k]
            vuv[v] += uvb[s0 + k]
            vuvn[v] += 1
    vuv[vuvn > 0] /= vuvn[vuvn > 0][:, None]

    # ---- the collar mask: N rings of intact skin out from the zipper ---
    vert_faces = {}
    for fi, q in enumerate(pv):
        for v in q:
            vert_faces.setdefault(v, []).append(fi)
    cen = np.array([w0[q].mean(axis=0) for q in pv])
    env = np.zeros(pre_f, dtype=bool)
    for side in ("Left", "Right"):
        hh, prox, e1, e2 = limb_frame(arm, M, side)
        s, r, _t = cyl(cen, hh, prox, e1, e2)
        env |= ((r <= ENV_R_MM) & (s >= ENV_S_MM[0]) & (s <= ENV_S_MM[1]))

    # Candidates are bounded to a window around each rim BEFORE any
    # growth. An unbounded absorption pass walked all the way to the
    # elbow and left twelve ragged holes at stations 238-256.
    st_all = {}
    for side in ("Left", "Right"):
        hh, prox, e1, e2 = limb_frame(arm, M, side)
        st_all[side] = cyl(cen, hh, prox, e1, e2)[0]
    rim_meta = []
    for side in ("Left", "Right"):
        hh, prox, e1, e2 = limb_frame(arm, M, side)
        zf = [fi for fi in zip_faces
              if abs(cyl(cen[fi], hh, prox, e1, e2)[1][0]) <= ENV_R_MM]
        if not zf:
            continue
        sv = np.array([st_all[side][fi] for fi in zf])
        cut = float(np.median(sv))
        for name, sel in (("distal", sv < cut), ("proximal", sv >= cut)):
            fs = [zf[k] for k in np.where(sel)[0]]
            rv = {v for fi in fs for v in pv[fi] if v not in newv0}
            if not rv:
                continue
            med = float(np.median([st_all[side][fi] for fi in fs]))
            rim_meta.append({"side": side, "name": name, "med": med,
                             "verts": rv})

    collar = set()
    rm_med_of = {(r["side"], r["name"]): r["med"] for r in rim_meta}
    collar_slot = {}
    edge_faces = {}
    for fi, q in enumerate(pv):
        for k in range(len(q)):
            a, b = q[k], q[(k + 1) % len(q)]
            e = (a, b) if a < b else (b, a)
            edge_faces.setdefault(e, []).append(fi)
    for rm in rim_meta:
        side = rm["side"]
        # NOT `cand`: that is the output path, and shadowing it
        # sent save_as_mainfile to a file named after this set.
        window = {fi for fi in range(pre_f)
                  if src0[fi] >= 0 and env[fi]
                  and abs(st_all[side][fi] - rm["med"])
                  <= COLLAR_WINDOW_MM
                  and st_all[side][fi] <= COLLAR_MAX_STATION_MM}
        local = set()
        frontier = set(rm["verts"])
        for _ring in range(n_intact):
            add = set()
            for v in frontier:
                for fi in vert_faces.get(v, ()):
                    if fi in window and fi not in local:
                        add.add(fi)
            if not add:
                break
            local |= add
            frontier = {v for fi in add for v in pv[fi]}
        # open any pinch, strictly inside the same window
        for _ in range(10):
            doom = local | zip_faces | collar
            bnd = set()
            for e, fs in edge_faces.items():
                if len(fs) == 2 and sum(1 for f in fs if f in doom) == 1:
                    bnd.add(e)
            cnt, vb2 = {}, {}
            for e in bnd:
                for f in edge_faces[e]:
                    if f not in doom:
                        cnt[f] = cnt.get(f, 0) + 1
                for v in e:
                    vb2[v] = vb2.get(v, 0) + 1
            add = {f for f, c in cnt.items()
                   if c >= 2 and f in window}
            for v in (x for x, c in vb2.items() if c > 2):
                for f in vert_faces.get(v, ()):
                    if f in window and f not in doom:
                        add.add(f)
            if not add:
                break
            local |= add
        collar |= local
    collar_src = sorted(int(src0[fi]) for fi in collar)
    rep["masks"]["SKIN_BLEND_COLLAR"] = {
        "rule": ("the minimum adjacent intact-skin rings the blend "
                 "needs, bound by foundation-B source-face id. Nothing "
                 "beyond it is touched."),
        "intact_rings_taken": n_intact,
        "faces": len(collar),
        "foundation_b_source_face_ids": collar_src,
        "digest_sha256": face_digest(collar_src),
        "previous_zipper_faces_replaced": len(zip_faces)}

    # ---- delete the zipper and the collar ------------------------------
    me.vertices.foreach_set("co", pre_keys[0].reshape(-1))
    me.update()
    bm = bmesh.new()
    bm.from_mesh(me)
    for seq in (bm.verts, bm.edges, bm.faces):
        seq.ensure_lookup_table()
        seq.index_update()
    oi = bm.verts.layers.int["af_orig_index"]
    sfl = bm.faces.layers.int["af_source_face"]
    coll = (bm.verts.layers.int.get("af_collar")
            or bm.verts.layers.int.new("af_collar"))
    doomed = sorted(zip_faces | collar)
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
            if ENV_S_MM[0] <= s[0] <= ENV_S_MM[1] and r[0] <= ENV_R_MM:
                bedges.append((e.verts[0].index, e.verts[1].index))
        groups = split_loops(bedges)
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
                         "mid": float(np.median(s)),
                         "grid": all(vobj[i][oi] == 0 for i in c)})
        if len(info) != 4:
            rep["refusals"].append(
                "%s: %d boundary loops after deletion, expected 4"
                % (side, len(info)))
            continue
        info.sort(key=lambda d: d["mid"])
        pairs = [("distal", info[0], info[1]), ("proximal", info[3],
                                                info[2])]
        ent = {}
        for name, outer, inner in pairs:
            if outer["grid"] or not inner["grid"]:
                rep["refusals"].append(
                    "%s %s: the loops are not (intact, grid)"
                    % (side, name))
                continue
            th = np.linspace(-np.pi, np.pi, SECTORS, endpoint=False)
            # outward tangent per intact-loop vertex, from the intact
            # neighbours the collar did not take
            in_loop = set(inner["cycle"])
            tang = []
            for i in outer["cycle"]:
                v = vobj[i]
                nb = [e.other_vert(v) for e in v.link_edges]
                nb = [x for x in nb if x.index not in set(outer["cycle"])]
                if not nb:
                    tang.append(np.zeros(3))
                    continue
                pw = np.array(v.co) @ mw[:3, :3].T + mw[:3, 3]
                qw = np.mean([np.array(x.co) for x in nb], axis=0) \
                    @ mw[:3, :3].T + mw[:3, 3]
                tang.append(pw - qw)
            tang = np.array(tang)
            ts, tr, _tt = cyl(np.array([
                np.array(vobj[i].co) @ mw[:3, :3].T + mw[:3, 3] + tang[k]
                for k, i in enumerate(outer["cycle"])]),
                hh, prox, e1, e2)
            out_s = ring_profile(th, outer["t"], outer["s"])
            out_r = ring_profile(th, outer["t"], outer["r"])
            out_ds = ring_profile(th, outer["t"], ts - outer["s"])
            out_dr = ring_profile(th, outer["t"], tr - outer["r"])
            in_s = ring_profile(th, inner["t"], inner["s"])
            in_r = ring_profile(th, inner["t"], inner["r"])
            # the grid's own ring-to-ring direction at the boundary
            gs2, gr2 = [], []
            for i in inner["cycle"]:
                v = vobj[i]
                nb = [e.other_vert(v) for e in v.link_edges
                      if e.other_vert(v).index not in in_loop
                      and e.other_vert(v)[oi] == 0]
                pw = np.array(v.co) @ mw[:3, :3].T + mw[:3, 3]
                if nb:
                    qw = np.mean([np.array(x.co) for x in nb], axis=0) \
                        @ mw[:3, :3].T + mw[:3, 3]
                else:
                    qw = pw
                a, b, _c = cyl(pw - (qw - pw), hh, prox, e1, e2)
                gs2.append(a[0])
                gr2.append(b[0])
            in_ds = ring_profile(th, inner["t"],
                                 np.array(gs2) - inner["s"])
            in_dr = ring_profile(th, inner["t"],
                                 np.array(gr2) - inner["r"])
            # MEASURED: scaling the end tangents by the row count beats
            # scaling them by the collar's span. The span form overshoots
            # and the rim p90 went 39 -> 49 deg.
            scale = float(max(n_rows, 1))
            rows = []
            for k in range(1, n_rows + 1):
                t = k / float(n_rows + 1)
                s_k = hermite(t, in_s, in_ds * scale, out_s,
                              out_ds * scale)
                r_k = hermite(t, in_r, in_dr * scale, out_r,
                              out_dr * scale)
                ids = []
                for j in range(SECTORS):
                    axis_p = hh + prox * (s_k[j] / 1000.0)
                    rad = e1 * np.cos(th[j]) + e2 * np.sin(th[j])
                    rr = r_k[j]
                    if gs_lo <= s_k[j] <= gs_hi:
                        hit = garments[side]["bvh"].ray_cast(
                            Vector(axis_p), Vector(rad), 0.30)
                        if hit[0] is not None:
                            lim = hit[3] * 1000.0 - CLEARANCE_MM
                            if 0.65 * rr < lim < rr:
                                rr = lim
                    p = axis_p + rad * (rr / 1000.0)
                    v = bm.verts.new(
                        Vector((p @ mwi[:3, :3].T + mwi[:3, 3]).tolist()))
                    v[oi] = 0
                    v[coll] = 1
                    ids.append(v)
                rows.append(ids)
            bm.verts.ensure_lookup_table()
            bm.verts.index_update()

            def mk(vs, uvs):
                if len({id(v) for v in vs}) != len(vs):
                    return
                try:
                    f = bm.faces.new(vs)
                except ValueError:
                    return
                f[sfl] = 0
                new_faces.append((f, uvs))

            # The body carries TWO atlases and the forearm spans both:
            # the grid sits in the hands atlas, the proximal intact skin
            # in the body atlas. A uv interpolated between two different
            # images is meaningless -- it put 947 faces on garment
            # texels and blew the density spread past 7000. So the
            # collar stays in the GRID's all-skin square and continues
            # its rows outward. The seam then sits at the collar's outer
            # edge, where the two atlases already part company, and both
            # sides of it are skin at their own correct density.
            uv_out_v = {i: vuv_of(vobj, i, oi, vuv)
                        for i in outer["cycle"]}
            in_uv_v, in_step_v = [], []
            for i in inner["cycle"]:
                v = vobj[i]
                here = vuv_of(vobj, i, oi, vuv)
                nb = [e.other_vert(v) for e in v.link_edges
                      if e.other_vert(v).index not in set(inner["cycle"])
                      and e.other_vert(v)[oi] == 0]
                in_uv_v.append(here)
                if nb:
                    inner_uv = np.mean(
                        [vuv_of(vobj, x.index, oi, vuv) for x in nb],
                        axis=0)
                    in_step_v.append(here - inner_uv)
                else:
                    in_step_v.append(np.zeros(2))
            uv_in = ring_profile(th, inner["t"], np.array(in_uv_v))
            uv_step = ring_profile(th, inner["t"], np.array(in_step_v))
            # The grid's rows already span its all-skin square, so its
            # boundary ring sits ON the square's edge: marching the
            # collar outward from there leaves the square immediately,
            # which is where the garment texels and the zero-area faces
            # came from. The collar marches INWARD at half pitch
            # instead. It reuses a few of the grid's own texels -- on a
            # near-uniform lavender substrate that is invisible -- and
            # it cannot leave the skin.
            uv_rows = []
            for k in range(1, n_rows + 1):
                uv_rows.append(uv_in - uv_step * (float(k) * 0.5))
            slot_here = int(np.bincount(
                np.array([pre_mi[fi] for fi in recon], dtype=np.int32)
            ).argmax())
            collar_slot[(side, name)] = slot_here

            # grid boundary ring -> first collar row
            gridring = [vobj[i] for i in inner["cycle"]]
            gt = np.array(inner["t"])
            o1 = np.argsort(gt)
            gridring = [gridring[k] for k in o1]
            guv = [in_uv_v[k] for k in o1]
            gpar = monotone_angle(gt[o1])
            rpar = np.linspace(0.0, 1.0, SECTORS + 1)
            uvof = {id(v): guv[i] for i, v in enumerate(gridring)}
            uvof.update({id(v): uv_rows[0][j]
                         for j, v in enumerate(rows[0])})
            for tri in zipper(gridring, gpar, rows[0], rpar):
                mk(tri, tuple(uvof[id(v)] for v in tri))
            # collar row to collar row
            for k in range(len(rows) - 1):
                a, b2 = rows[k], rows[k + 1]
                ua, ub = uv_rows[k], uv_rows[k + 1]
                for j in range(SECTORS):
                    j2 = (j + 1) % SECTORS
                    mk((a[j], a[j2], b2[j2], b2[j]),
                       (ua[j], ua[j2], ub[j2], ub[j]))
            # last collar row -> the intact boundary
            oc = list(outer["cycle"])
            ot = np.array(outer["t"])
            step = ((np.roll(ot, -1) - ot + np.pi) % (2 * np.pi)) - np.pi
            if step.sum() < 0:
                oc = oc[::-1]
                ot = ot[::-1]
            k0 = int(np.argmin(np.abs(((ot - th[0] + np.pi)
                                       % (2 * np.pi)) - np.pi)))
            oc = oc[k0:] + oc[:k0]
            ot = np.concatenate([ot[k0:], ot[:k0]])
            rim = [vobj[i] for i in oc]
            opar = monotone_angle(ot)
            # A UV seam runs ALONG an edge, never across a face. If the
            # rim vertices keep their body-atlas uv on these faces, each
            # face is stretched from one island to the other and the
            # density spread reads in the thousands. Every corner of a
            # collar face therefore comes from the collar's own island;
            # the intact faces keep their own uv at the same vertices,
            # which is what a seam is.
            # Snapping each rim vertex to its NEAREST sector gives two
            # vertices the same uv wherever the rim is dense, and the
            # triangle between them has no uv area. Interpolate along
            # the row instead, at the vertex's own parameter.
            row_uv = uv_rows[-1] - uv_step * 0.5
            jj = np.arange(SECTORS + 1, dtype=np.float64)
            ext = np.vstack([row_uv, row_uv[:1]])
            uvof = {}
            for i2, v in enumerate(rim):
                pos = opar[i2] * SECTORS
                uvof[id(v)] = np.array(
                    [np.interp(pos, jj, ext[:, 0]),
                     np.interp(pos, jj, ext[:, 1])])
            uvof.update({id(v): uv_rows[-1][j]
                         for j, v in enumerate(rows[-1])})
            for tri in zipper(rows[-1], rpar, rim, opar):
                mk(tri, tuple(uvof[id(v)] for v in tri))
            ent[name] = {
                "blend_rows": n_rows,
                "intact_loop_vertices": len(outer["cycle"]),
                "grid_ring_vertices": len(inner["cycle"]),
                "station_mm": [round(float(np.median(outer["s"])), 2),
                               round(float(np.median(inner["s"])), 2)]}
        rep["sides"][side] = ent

    bm.normal_update()
    bm.faces.index_update()
    bm.verts.index_update()
    frames = {s2: limb_frame(arm, M, s2) for s2 in ("Left", "Right")}
    flipped = 0
    for f, _uv in new_faces:
        c = np.array(f.calc_center_median()) @ mw[:3, :3].T + mw[:3, 3]
        nrm = np.array(f.normal) @ mw[:3, :3].T
        near = min(("Left", "Right"),
                   key=lambda s2: abs(cyl(c, *frames[s2])[1][0]))
        hh, prox, e1, e2 = frames[near]
        d = c - hh
        radial = d - (d @ prox) * prox
        if np.linalg.norm(radial) > 1e-9 and float(nrm @ radial) < 0:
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

    post_n = len(me.vertices)
    post_f = len(me.polygons)
    post_co = np.empty(post_n * 3, dtype=np.float64)
    me.vertices.foreach_get("co", post_co)
    post_co = post_co.reshape(post_n, 3)
    post_w = post_co @ mw[:3, :3].T + mw[:3, 3]
    created = [vi for vi in new_vert_ids if orig_of[vi] < 0]
    nbrs = {}
    for vi in created:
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
        for vi in created:
            delta = np.zeros(3)
            for oidx, wt in nbrs[vi]:
                delta += (pre_keys[ki][oidx] - pre_keys[0][oidx]) * wt
            a[vi] = basis[vi] + delta
        kb.data.foreach_set("co", a.reshape(-1))
    me.update()
    for vi in created:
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
    cen2 = np.empty(post_f * 3, dtype=np.float64)
    me.polygons.foreach_get("center", cen2)
    cen2 = cen2.reshape(post_f, 3) @ mw[:3, :3].T + mw[:3, 3]
    frames2 = {s2: limb_frame(arm, M, s2) for s2 in ("Left", "Right")}
    for fi in new_face_ids:
        uvs = uv_plan[fi]
        s0, t0 = int(pls[fi]), int(plt[fi])
        for k in range(min(t0, len(uvs))):
            flat[s0 + k] = uvs[k]
        near = min(("Left", "Right"),
                   key=lambda s2: abs(cyl(cen2[fi], *frames2[s2])[1][0]))
        st2 = cyl(cen2[fi], *frames2[near])[0][0]
        best, bd = None, 1e9
        for (sd, nm3), sl in collar_slot.items():
            if sd != near:
                continue
            dd = abs(st2 - rm_med_of[(sd, nm3)])
            if dd < bd:
                best, bd = sl, dd
        post_mi[fi] = best if best is not None else post_mi[fi]
    uvl.data.foreach_set("uv", flat.reshape(-1))
    me.polygons.foreach_set("material_index", post_mi)
    me.update()

    A2 = mesh_arrays(body)
    cls2 = classes_per_material(bpy, body, A2, 2)
    post_src = np.array([int(d.value) - 1
                         for d in me.attributes["af_source_face"].data],
                        dtype=np.int64)
    rec2 = np.where(post_src == -1)[0]
    rep["reconstruction"] = {
        "faces": int(len(rec2)),
        "collar_faces_created": len(new_face_ids),
        "faces_reading_garment_texels": int(
            np.isin(cls2[rec2], list(GARMENT_CLASSES)).sum()),
        "shape_keys": len(me.shape_keys.key_blocks)}

    # the interior grid must come through untouched
    post_orig = np.array([int(d.value) - 1
                          for d in me.attributes["af_orig_index"].data],
                         dtype=np.int64)
    pv2 = [list(p.vertices) for p in me.polygons]
    newv2 = set(int(i) for i in np.where(post_orig < 0)[0])
    basis_w2 = basis @ mw[:3, :3].T + mw[:3, 3]
    kd2 = KDTree(len(basis_w2))
    for i, q in enumerate(basis_w2):
        kd2.insert(Vector(q), i)
    kd2.balance()
    worst = 0.0
    for q in w0[gverts]:
        _c, _i, dd = kd2.find(Vector(q))
        worst = max(worst, float(dd))
    rep["interior_grid"]["max_move_of_a_grid_vertex_mm"] = round(
        worst * 1000.0, 6)
    if worst * 1000.0 > 1e-4:
        rep["refusals"].append(
            "the interior grid moved by %.6f mm" % (worst * 1000.0))
    for o in meshes:
        if o.name.startswith("ForearmGarment_"):
            rep["garment"]["after"][o.name] = object_digest(o)
    for k, v in rep["garment"]["before"].items():
        if rep["garment"]["after"].get(k) != v:
            rep["refusals"].append("%s changed" % k)

    (out_dir / "collar-rebuild.json").write_text(
        json.dumps({k: v for k, v in rep.items()
                    if k != "masks"}, indent=2) + "\n",
        encoding="utf-8", newline="\n")
    (out_dir / "skin-blend-collar-mask.json").write_text(
        json.dumps({"schema": "af-skin-blend-collar/1",
                    "source_candidate": srcb.parent.name,
                    "masks": rep["masks"]}, indent=2) + "\n",
        encoding="utf-8", newline="\n")
    if rep["refusals"]:
        cand.unlink(missing_ok=True)
        print(json.dumps({k: v for k, v in rep.items() if k != "masks"},
                         indent=2))
        print("REFUSED -- the candidate was not written")
        return 1
    bpy.ops.wm.save_as_mainfile(filepath=str(cand))
    rep["stage_report"] = str(write_stage_report(cand, stage="forearm_skin_collar"))
    print(json.dumps({k: v for k, v in rep.items() if k != "masks"},
                     indent=2))
    print("COLLAR_MASK %d faces digest %s"
          % (rep["masks"]["SKIN_BLEND_COLLAR"]["faces"],
             rep["masks"]["SKIN_BLEND_COLLAR"]["digest_sha256"]))
    return 0


def vuv_of(vobj, idx, oi, vuv):
    """The uv a surviving vertex carried before anything was deleted."""
    o = vobj[idx][oi] - 1
    return vuv[o] if 0 <= o < len(vuv) else vuv[min(idx, len(vuv) - 1)]


if __name__ == "__main__":
    raise SystemExit(main())
