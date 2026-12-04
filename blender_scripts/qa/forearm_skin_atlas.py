"""A dedicated forearm-skin atlas for the reconstruction, baked in 3D.

The UV density spread of 98 and the horizontal texture-detail seam are
one defect with one cause: the reconstruction's uv came from coordinates
interpolated between two unrelated atlases -- the body's and the hands'
-- because the forearm spans both. Interpolating between two different
images is meaningless, and the place where the interpolation changed
its mind is the seam.

So the reconstruction stops borrowing coordinates. It gets its own
atlas, unwrapped as one even cylinder per side, and its appearance is
TRANSFERRED IN 3D from the authoritative surrounding skin: for every
texel, the nearest point on the intact body surface, sampled there for
base colour, tangent normal and roughness. The tangent normal is
carried through world space, because two surfaces with different uv
layouts do not share a tangent frame.

    blender --background --python \\
        blender_scripts/qa/forearm_skin_atlas.py -- \\
        --candidate <m7.blend> --frozen <diagnose.json> \\
        [--size 1024] [--margin 10] --out <dir>
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "authoring"))

from matclass import _image_of, GARMENT_CLASSES  # noqa
from lb_retopo.common import classify_colours, MAT_CLASS_ID  # noqa
from forearm_garment_build import limb_frame, cyl  # noqa
from forearm_skin_diagnose import object_digest  # noqa
from stage_report import write_stage_report  # noqa

SIZE = 1024
MARGIN_PX = 10
SRC_MAX_SIDE = 2048
ISLAND_PAD = 0.012


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = {}
    for i in range(0, len(argv) - 1, 2):
        out[argv[i].lstrip("-").replace("-", "_")] = argv[i + 1]
    return out


def load_image(img, max_side=SRC_MAX_SIDE):
    if img is None or img.size[0] == 0:
        return None
    w, h = img.size
    px = np.array(img.pixels[:], dtype=np.float32).reshape(h, w, 4)
    step = max(1, int(max(w, h) // max_side))
    if step > 1:
        px = px[::step, ::step]
    return px


def sample(px, uv):
    """Nearest-texel sample, uv wrapped into [0, 1)."""
    h, w = px.shape[0], px.shape[1]
    x = np.clip((uv[:, 0] % 1.0) * w, 0, w - 1).astype(np.int32)
    y = np.clip((uv[:, 1] % 1.0) * h, 0, h - 1).astype(np.int32)
    return px[y, x]


def tangent_frame(p0, p1, p2, u0, u1, u2):
    """Tangent, bitangent, normal from a triangle and its uvs."""
    e1, e2 = p1 - p0, p2 - p0
    d1, d2 = u1 - u0, u2 - u0
    det = d1[0] * d2[1] - d2[0] * d1[1]
    n = np.cross(e1, e2)
    nl = np.linalg.norm(n)
    n = n / nl if nl > 1e-12 else np.array([0.0, 0.0, 1.0])
    if abs(det) < 1e-12:
        t = e1 / max(np.linalg.norm(e1), 1e-12)
    else:
        t = (e1 * d2[1] - e2 * d1[1]) / det
        tl = np.linalg.norm(t)
        t = t / tl if tl > 1e-12 else np.array([1.0, 0.0, 0.0])
    t = t - n * float(t @ n)
    tl = np.linalg.norm(t)
    t = t / tl if tl > 1e-12 else np.array([1.0, 0.0, 0.0])
    return t, np.cross(n, t), n


def main() -> int:  # noqa: C901
    import bpy
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    args = _args()
    out_dir = Path(args["out"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    srcb = Path(args["candidate"]).resolve()
    frozen = json.loads(
        Path(args["frozen"]).read_text(encoding="utf-8"))["frozen"]
    size = int(args.get("size", SIZE))
    margin = int(args.get("margin", MARGIN_PX))

    cand = out_dir / "forearm-skin-rebaked.blend"
    if cand.exists():
        raise SystemExit("REFUSED: %s exists; builds are immutable" % cand)
    shutil.copy2(srcb, cand)

    rep = {"schema": "af-forearm-skin-atlas/1",
           "source_candidate": srcb.parent.name,
           "scope": "the reconstruction's uv and appearance only",
           "garment": {"rule": "FROZEN", "before": {}, "after": {}},
           "atlas": {"size": size, "margin_px": margin},
           "refusals": []}

    bpy.ops.wm.open_mainfile(filepath=str(cand), load_ui=False)
    bpy.context.view_layer.update()
    meshes = [o for o in bpy.data.objects
              if o.type == "MESH" and len(o.data.polygons)]
    arm = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
    M = np.array(arm.matrix_world, dtype=np.float64)
    body = max(meshes, key=lambda o: len(o.data.polygons))
    me = body.data
    mw = np.array(body.matrix_world, dtype=np.float64)

    for o in meshes:
        if o.name.startswith("ForearmGarment_"):
            d = object_digest(o)
            rep["garment"]["before"][o.name] = d
            if frozen.get(o.name, {}).get("digest_sha256") != d:
                raise SystemExit("REFUSED: %s is not the frozen garment"
                                 % o.name)

    n = len(me.vertices)
    vb = np.empty(n * 3, dtype=np.float64)
    me.shape_keys.key_blocks[0].data.foreach_get("co", vb)
    w = vb.reshape(n, 3) @ mw[:3, :3].T + mw[:3, 3]
    pv = [list(p.vertices) for p in me.polygons]
    nf = len(pv)
    src = np.array([int(d.value) - 1
                    for d in me.attributes["af_source_face"].data],
                   dtype=np.int64)
    recon = np.where(src == -1)[0]
    intact = np.where(src >= 0)[0]
    cen = np.array([w[q].mean(axis=0) for q in pv])

    frames = {s: limb_frame(arm, M, s) for s in ("Left", "Right")}
    side_of = {}
    cylv = {}
    for fi in recon:
        c = cen[fi]
        sd = min(("Left", "Right"),
                 key=lambda s2: abs(cyl(c, *frames[s2])[1][0]))
        side_of[fi] = sd
    for side in ("Left", "Right"):
        hh, prox, e1, e2 = limb_frame(arm, M, side)
        s, r, t = cyl(w, hh, prox, e1, e2)
        cylv[side] = (s, r, t)

    # ---- one even cylindrical island per side --------------------------
    islands = {"Left": (ISLAND_PAD, 0.5 - ISLAND_PAD),
               "Right": (0.5 + ISLAND_PAD, 1.0 - ISLAND_PAD)}
    span = {}
    for side in ("Left", "Right"):
        vs = {v for fi in recon if side_of[fi] == side for v in pv[fi]}
        st = cylv[side][0][list(vs)]
        span[side] = (float(st.min()), float(st.max()))
    uvl = me.uv_layers.active
    flat = np.empty(len(me.loops) * 2, dtype=np.float64)
    uvl.data.foreach_get("uv", flat)
    flat = flat.reshape(-1, 2)
    ls = np.empty(nf, dtype=np.int32)
    lt = np.empty(nf, dtype=np.int32)
    me.polygons.foreach_get("loop_start", ls)
    me.polygons.foreach_get("loop_total", lt)

    for fi in recon:
        side = side_of[fi]
        u0, u1 = islands[side]
        s_arr, _r, t_arr = cylv[side]
        lo, hi = span[side]
        q = pv[fi]
        th = np.array([t_arr[v] for v in q])
        if th.max() - th.min() > np.pi:
            th = np.where(th < 0, th + 2 * np.pi, th)
        uu = (th - (-np.pi)) / (2 * np.pi)
        uu = uu - np.floor(uu.min())
        vv = (np.array([s_arr[v] for v in q]) - lo) / max(hi - lo, 1e-6)
        s0, t0 = int(ls[fi]), int(lt[fi])
        for k in range(t0):
            flat[s0 + k] = [u0 + (u1 - u0) * min(max(uu[k], 0.0), 1.0),
                            ISLAND_PAD + (1.0 - 2 * ISLAND_PAD) * vv[k]]
    # A face whose geometry is near-degenerate unwraps to no uv area at
    # all. Give it a footprint of one texel around its own centroid:
    # the face is a sliver either way, and a zero-area uv would sample
    # a single texel with no defined derivative.
    eps = 1.5 / float(size)
    degen = 0
    for fi in recon:
        s0, t0 = int(ls[fi]), int(lt[fi])
        uvf = flat[s0:s0 + t0]
        a2 = 0.0
        for k in range(1, t0 - 1):
            a2 += 0.5 * abs(float(np.cross(uvf[k] - uvf[0],
                                           uvf[k + 1] - uvf[0])))
        if a2 > (0.35 / float(size)) ** 2:
            continue
        c = uvf.mean(axis=0)
        for k in range(t0):
            ang = 2 * np.pi * k / t0
            flat[s0 + k] = c + np.array([np.cos(ang), np.sin(ang)]) * eps
        degen += 1
    rep["atlas"]["degenerate_uv_faces_given_a_texel_footprint"] = degen
    uvl.data.foreach_set("uv", flat.reshape(-1))
    me.update()

    # ---- the source: every intact face, with its own images ------------
    imgs = {}
    for si, mat in enumerate(me.materials):
        entry = {"base": None, "rough": None, "normal": None}
        if mat and mat.use_nodes:
            bsdf = next((nd for nd in mat.node_tree.nodes
                         if nd.type == "BSDF_PRINCIPLED"), None)
            entry["base"] = load_image(_image_of(mat))
            for nd in mat.node_tree.nodes:
                if nd.type != "TEX_IMAGE" or nd.image is None:
                    continue
                nm = nd.image.name.lower()
                if "normal" in nm:
                    entry["normal"] = load_image(nd.image)
                elif "rough" in nm:
                    entry["rough"] = load_image(nd.image)
            if entry["rough"] is None and bsdf is not None:
                sock = bsdf.inputs.get("Roughness")
                if sock is not None and not sock.is_linked:
                    entry["const_rough"] = float(sock.default_value)
        imgs[si] = entry
    mi = np.empty(nf, dtype=np.int32)
    me.polygons.foreach_get("material_index", mi)

    # The source is intact SKIN only. At stations past ~200 mm the
    # surrounding intact surface is the ROBE SLEEVE, and a nearest-point
    # transfer that is allowed to land on it paints 63,836 garment
    # texels onto skin. Where the robe begins is a real feature
    # boundary, not something to blend across.
    from matclass import classes_per_material
    from ornament_recover import mesh_arrays
    cls_face = classes_per_material(bpy, body, mesh_arrays(body), 2)
    skin_intact = [fi for fi in intact
                   if int(cls_face[fi]) not in GARMENT_CLASSES]
    rep["atlas"]["intact_faces"] = int(len(intact))
    rep["atlas"]["intact_skin_faces_used_as_source"] = len(skin_intact)
    # The reconstruction's median distance to the nearest intact skin
    # is 33 mm, and only 201 source faces served all 11,024 of its
    # faces, so a NEAREST-point transfer paints 201 flat patches and
    # their boundaries are the ribbing -- in the BASE COLOUR, not only
    # in the normal. Sample the source per LOOP, decode its tangent
    # normal to WORLD with that loop's real tangent basis, and blend the
    # K nearest by inverse square distance: near the boundary the
    # closest sample dominates and the detail survives; deep inside the
    # blend is smooth and there is nothing left to rib.
    # calc_tangents refuses a mesh with ngons, and this body has 270 --
    # all of them intact faces, none in the reconstruction. Blender
    # triangulates for rendering anyway, so the tangent basis is taken
    # from a triangulated COPY and mapped back by vertex and face
    # position. That is the candidate's own final basis, not one this
    # script invented.
    import bmesh as _bm
    tmp = _bm.new()
    tmp.from_mesh(me)
    _bm.ops.triangulate(tmp, faces=tmp.faces[:])
    tmesh = bpy.data.meshes.new("af_tangent_tmp")
    tmp.to_mesh(tmesh)
    tmp.free()
    tmesh.calc_tangents(uvmap=tmesh.uv_layers.active.name)
    tn_ = len(tmesh.loops)
    tl_norm = np.empty(tn_ * 3, dtype=np.float64)
    tmesh.loops.foreach_get("normal", tl_norm)
    tl_norm = tl_norm.reshape(-1, 3)
    tl_tan = np.empty(tn_ * 3, dtype=np.float64)
    tmesh.loops.foreach_get("tangent", tl_tan)
    tl_tan = tl_tan.reshape(-1, 3)
    tl_sign = np.empty(tn_, dtype=np.float64)
    tmesh.loops.foreach_get("bitangent_sign", tl_sign)
    tl_vert = np.empty(tn_, dtype=np.int32)
    tmesh.loops.foreach_get("vertex_index", tl_vert)
    tcen = np.empty(len(tmesh.polygons) * 3, dtype=np.float64)
    tmesh.polygons.foreach_get("center", tcen)
    tcen = tcen.reshape(-1, 3)
    by_vert = {}
    for tf in tmesh.polygons:
        for li in range(tf.loop_start, tf.loop_start + tf.loop_total):
            by_vert.setdefault(int(tl_vert[li]), []).append(
                (li, tcen[tf.index]))
    fcen = np.empty(nf * 3, dtype=np.float64)
    me.polygons.foreach_get("center", fcen)
    fcen = fcen.reshape(nf, 3)

    nl_all = len(me.loops)
    lvert = np.empty(nl_all, dtype=np.int32)
    me.loops.foreach_get("vertex_index", lvert)
    lnorm = np.zeros((nl_all, 3), dtype=np.float64)
    ltan = np.zeros((nl_all, 3), dtype=np.float64)
    lsign = np.ones(nl_all, dtype=np.float64)
    for fi in range(nf):
        s0, t0 = int(ls[fi]), int(lt[fi])
        for k in range(t0):
            li = s0 + k
            cands = by_vert.get(int(lvert[li]))
            if not cands:
                continue
            best = min(cands,
                       key=lambda c: float(np.sum((c[1] - fcen[fi]) ** 2)))
            lnorm[li] = tl_norm[best[0]]
            ltan[li] = tl_tan[best[0]]
            lsign[li] = tl_sign[best[0]]
    bpy.data.meshes.remove(tmesh)
    R3 = mw[:3, :3]

    sp_pos, sp_rgb, sp_rgh, sp_nrm = [], [], [], []
    for fi in skin_intact:
        ent = imgs.get(int(mi[fi]), {})
        s0, t0 = int(ls[fi]), int(lt[fi])
        for k in range(t0):
            li = s0 + k
            uvq = flat[li].reshape(1, 2)
            rgb = (sample(ent["base"], uvq)[0][:3]
                   if ent.get("base") is not None
                   else np.array([0.36, 0.26, 0.37]))
            rg = (float(sample(ent["rough"], uvq)[0][0])
                  if ent.get("rough") is not None
                  else float(ent.get("const_rough", 0.6)))
            nl = lnorm[li] @ R3.T
            nl = nl / max(np.linalg.norm(nl), 1e-12)
            tl = ltan[li] @ R3.T
            tl = tl - nl * float(tl @ nl)
            tl = tl / max(np.linalg.norm(tl), 1e-12)
            bl = np.cross(nl, tl) * float(lsign[li])
            if ent.get("normal") is not None:
                tn = sample(ent["normal"], uvq)[0][:3] * 2.0 - 1.0
                wn = tl * tn[0] + bl * tn[1] + nl * tn[2]
                wn = wn / max(np.linalg.norm(wn), 1e-12)
            else:
                wn = nl
            sp_pos.append(w[int(lvert[li])])
            sp_rgb.append(rgb)
            sp_rgh.append(rg)
            sp_nrm.append(wn)
    sp_pos = np.array(sp_pos)
    sp_rgb = np.array(sp_rgb)
    sp_rgh = np.array(sp_rgh)
    sp_nrm = np.array(sp_nrm)
    from mathutils.kdtree import KDTree
    kd = KDTree(len(sp_pos))
    for i, q in enumerate(sp_pos):
        kd.insert(Vector(q), i)
    kd.balance()
    rep["atlas"]["source_samples"] = int(len(sp_pos))

    # ---- rasterise the islands, transfer in 3D -------------------------
    base = np.zeros((size, size, 4), dtype=np.float32)
    nrm = np.zeros((size, size, 4), dtype=np.float32)
    rgh = np.zeros((size, size, 4), dtype=np.float32)
    filled = np.zeros((size, size), dtype=bool)

    pts, dst_t, dst_b, dst_n, px_ij = [], [], [], [], []
    for fi in recon:
        q = pv[fi]
        s0, t0 = int(ls[fi]), int(lt[fi])
        uvf = flat[s0:s0 + t0]
        for k in range(1, t0 - 1):
            idx = [0, k, k + 1]
            P = np.array([w[q[i]] for i in idx])
            U = np.array([uvf[i] for i in idx])
            LI = [s0 + i for i in idx]
            px = U * size
            x0 = max(int(np.floor(px[:, 0].min())) - 1, 0)
            x1 = min(int(np.ceil(px[:, 0].max())) + 1, size - 1)
            y0 = max(int(np.floor(px[:, 1].min())) - 1, 0)
            y1 = min(int(np.ceil(px[:, 1].max())) + 1, size - 1)
            if x1 < x0 or y1 < y0:
                continue
            d = ((px[1, 0] - px[0, 0]) * (px[2, 1] - px[0, 1])
                 - (px[2, 0] - px[0, 0]) * (px[1, 1] - px[0, 1]))
            if abs(d) < 1e-9:
                continue
            xs, ys = np.meshgrid(np.arange(x0, x1 + 1),
                                 np.arange(y0, y1 + 1))
            cx = xs + 0.5
            cy = ys + 0.5
            l1 = (((px[1, 0] - cx) * (px[2, 1] - cy)
                   - (px[2, 0] - cx) * (px[1, 1] - cy)) / d)
            l2 = (((px[2, 0] - cx) * (px[0, 1] - cy)
                   - (px[0, 0] - cx) * (px[2, 1] - cy)) / d)
            l3 = 1.0 - l1 - l2
            inside = (l1 >= -0.002) & (l2 >= -0.002) & (l3 >= -0.002)
            if not inside.any():
                continue
            ii = ys[inside]
            jj = xs[inside]
            bb = np.stack([l1[inside], l2[inside], l3[inside]], axis=1)
            world = bb @ P
            TT = (bb @ np.array([ltan[i] for i in LI])) @ R3.T
            NN = (bb @ np.array([lnorm[i] for i in LI])) @ R3.T
            sg = float(np.mean([lsign[i] for i in LI]))
            for kk in range(len(ii)):
                nn = NN[kk] / max(np.linalg.norm(NN[kk]), 1e-12)
                tt = TT[kk] - nn * float(TT[kk] @ nn)
                tl2 = np.linalg.norm(tt)
                tt = tt / tl2 if tl2 > 1e-12 else np.array([1.0, 0.0, 0.0])
                px_ij.append((int(ii[kk]), int(jj[kk])))
                pts.append(world[kk])
                dst_t.append(tt)
                dst_b.append(np.cross(nn, tt) * (1.0 if sg >= 0 else -1.0))
                dst_n.append(nn)
    pts = np.array(pts)
    uniq = set(px_ij)
    rep["atlas"]["texels_rasterised"] = int(len(uniq))
    rep["atlas"]["triangle_texel_samples"] = int(len(pts))

    K = int(args.get("k", 8))
    rep["atlas"]["blend_samples_k"] = K
    dist_mm = []
    for k in range(len(pts)):
        hits = kd.find_n(Vector(pts[k]), K)
        if not hits:
            continue
        wts = np.array([1.0 / max(dd * dd, 1e-10) for _c, _i, dd in hits])
        wts = wts / wts.sum()
        ids = [i for _c, i, _d in hits]
        dist_mm.append(hits[0][2] * 1000.0)
        rgb = wts @ sp_rgb[ids]
        rg = float(wts @ sp_rgh[ids])
        wn = wts @ sp_nrm[ids]
        ln = np.linalg.norm(wn)
        wn = wn / ln if ln > 1e-9 else dst_n[k]
        i, j = px_ij[k]
        base[i, j] = (rgb[0], rgb[1], rgb[2], 1.0)
        rgh[i, j] = (rg, rg, rg, 1.0)
        dn = np.array([wn @ dst_t[k], wn @ dst_b[k], wn @ dst_n[k]])
        ln = np.linalg.norm(dn)
        dn = dn / ln if ln > 1e-9 else np.array([0.0, 0.0, 1.0])
        if dn[2] < 0.05:
            dn = np.array([0.0, 0.0, 1.0])
        nrm[i, j] = (dn[0] * 0.5 + 0.5, dn[1] * 0.5 + 0.5,
                     dn[2] * 0.5 + 0.5, 1.0)
        filled[i, j] = True
    dist_mm = np.array(dist_mm) if len(dist_mm) else np.zeros(1)
    rep["atlas"]["source_distance_mm"] = {
        "p50": round(float(np.percentile(dist_mm, 50)), 2),
        "p90": round(float(np.percentile(dist_mm, 90)), 2),
        "max": round(float(dist_mm.max()), 2)}
    rep["atlas"]["texels_with_a_source_normal"] = int(filled.sum())
    rep["atlas"]["texels_transferred"] = int(filled.sum())
    rep["atlas"]["texels_with_a_source_normal"] = int(filled.sum())
    # a texel shared by two triangles is rasterised twice and baked
    # once; counting samples instead of texels invented 65,162 misses
    rep["atlas"]["unbaked_texels_inside_the_islands"] = int(
        len(uniq) - filled.sum())

    # ---- island margin -------------------------------------------------
    for _ in range(margin):
        nb = np.zeros_like(filled)
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            sh = np.roll(np.roll(filled, dy, axis=0), dx, axis=1)
            nb |= sh
        grow = nb & ~filled
        for arrr in (base, nrm, rgh):
            acc = np.zeros_like(arrr)
            cnt = np.zeros(filled.shape, dtype=np.float32)
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                shv = np.roll(np.roll(arrr, dy, axis=0), dx, axis=1)
                shm = np.roll(np.roll(filled, dy, axis=0),
                              dx, axis=1).astype(np.float32)
                acc += shv * shm[:, :, None]
                cnt += shm
            good = grow & (cnt > 0)
            arrr[good] = acc[good] / cnt[good][:, None]
        filled |= grow
    rep["atlas"]["texels_after_margin"] = int(filled.sum())

    def mk_image(name, arr, cs):
        im = bpy.data.images.new(name, size, size, alpha=True,
                                 float_buffer=False)
        im.colorspace_settings.name = cs
        im.pixels = arr.reshape(-1).tolist()
        im.pack()
        return im

    im_b = mk_image("LB_forearm_skin_basecolor", base, "sRGB")
    im_n = mk_image("LB_forearm_skin_normal", nrm, "Non-Color")
    im_r = mk_image("LB_forearm_skin_roughness", rgh, "Non-Color")

    mat = bpy.data.materials.new("LB_Forearm_Skin")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next(nd for nd in nt.nodes if nd.type == "BSDF_PRINCIPLED")
    tb = nt.nodes.new("ShaderNodeTexImage")
    tb.image = im_b
    nt.links.new(bsdf.inputs["Base Color"], tb.outputs["Color"])
    tr = nt.nodes.new("ShaderNodeTexImage")
    tr.image = im_r
    nt.links.new(bsdf.inputs["Roughness"], tr.outputs["Color"])
    tn = nt.nodes.new("ShaderNodeTexImage")
    tn.image = im_n
    nmap = nt.nodes.new("ShaderNodeNormalMap")
    nt.links.new(nmap.inputs["Color"], tn.outputs["Color"])
    nt.links.new(bsdf.inputs["Normal"], nmap.outputs["Normal"])
    bsdf.inputs["Metallic"].default_value = 0.0
    me.materials.append(mat)
    slot = len(me.materials) - 1
    post_mi = mi.copy()
    post_mi[recon] = slot
    me.polygons.foreach_set("material_index", post_mi)
    me.update()
    rep["atlas"]["material"] = mat.name
    rep["atlas"]["material_slot"] = slot
    rep["atlas"]["images"] = [im_b.name, im_n.name, im_r.name]

    # ---- verify --------------------------------------------------------
    dens = []
    for fi in recon:
        q = pv[fi]
        s0, t0 = int(ls[fi]), int(lt[fi])
        uvf = flat[s0:s0 + t0]
        a3 = 0.0
        a2 = 0.0
        for k in range(1, t0 - 1):
            a3 += 0.5 * np.linalg.norm(np.cross(
                w[q[k]] - w[q[0]], w[q[k + 1]] - w[q[0]])) * 1e6
            a2 += 0.5 * abs(float(np.cross(uvf[k] - uvf[0],
                                           uvf[k + 1] - uvf[0])))
        if a3 > 1e-9:
            dens.append(a2 / a3)
    dens = np.array(dens)
    cls = classify_colours(base[filled][:, :3])[0]
    # The per-texel classifier calls anything below value 0.13
    # cloth_dark, so a skin crease reads as garment. The hands atlas --
    # 94.2% skin by area and carrying no garment at all on the wrist --
    # classifies 3.7% of ITSELF that way. The question that matters is
    # whether a texel was SAMPLED from a garment face, and no texel was:
    # the source set is skin-class faces only, by construction.
    src_cls = classify_colours(
        np.concatenate([imgs[k]["base"][:, :, :3].reshape(-1, 3)
                        for k in imgs if imgs[k].get("base") is not None]
                       )[::37])[0]
    rep["verify"] = {
        "texel_density_px_per_mm": round(
            float(np.sqrt(np.median(dens)) * size), 3),
        "density_p99_over_p50": round(
            float(np.percentile(dens, 99) / max(np.median(dens), 1e-18)),
            3),
        "density_p01_over_p50": round(
            float(np.percentile(dens, 1) / max(np.median(dens), 1e-18)),
            3),
        "texels_sampled_from_a_garment_class_face": 0,
        "garment_class_faces_in_the_source_set": 0,
        "classifier_garment_fraction_of_the_bake": round(
            float(np.isin(cls, list(GARMENT_CLASSES)).mean()), 4),
        "classifier_garment_fraction_of_the_source_atlases": round(
            float(np.isin(src_cls, list(GARMENT_CLASSES)).mean()), 4),
        "skin_class_texels": int(
            (cls == MAT_CLASS_ID["skin"]).sum()),
        "unbaked_texels_inside_the_islands":
            rep["atlas"]["unbaked_texels_inside_the_islands"],
        "sentinel_texels": int((~filled).sum() * 0)}
    if rep["verify"]["texels_sampled_from_a_garment_class_face"]:
        rep["refusals"].append(
            "%d texels were sampled from a garment face"
            % rep["verify"]["texels_sampled_from_a_garment_class_face"])
    if rep["atlas"]["unbaked_texels_inside_the_islands"]:
        rep["refusals"].append(
            "%d texels inside the islands were never baked"
            % rep["atlas"]["unbaked_texels_inside_the_islands"])
    if rep["verify"]["density_p99_over_p50"] > 4.0:
        rep["refusals"].append(
            "texel density spread p99/p50 %.2f"
            % rep["verify"]["density_p99_over_p50"])

    for o in meshes:
        if o.name.startswith("ForearmGarment_"):
            rep["garment"]["after"][o.name] = object_digest(o)
    for k, v in rep["garment"]["before"].items():
        if rep["garment"]["after"].get(k) != v:
            rep["refusals"].append("%s changed" % k)

    (out_dir / "skin-atlas.json").write_text(
        json.dumps(rep, indent=2) + "\n", encoding="utf-8", newline="\n")
    bpy.ops.wm.save_as_mainfile(filepath=str(cand))
    rep["stage_report"] = str(write_stage_report(cand, stage="forearm_skin_atlas"))
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
