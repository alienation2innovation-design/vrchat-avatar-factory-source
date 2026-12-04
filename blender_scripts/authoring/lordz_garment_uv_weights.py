"""SINGLE BLENDER WRITER (after the neutral rest form passed visual inspection): give each constructed garment its OWN UV layout and bind it to the armature.

    blender -b <blend with the garment solids> --python blender_scripts/authoring/lordz_garment_uv_weights.py -- <spec.json> <out.blend>

spec: {"garments": [{"name": ..., "method": "ANGLE_BASED"|"CONFORMAL", "margin": 0.004}], "swatch": [0.995, 0.995]}

Per garment
  * faces looking at the body (the inner wall, found by body proximity and smoothed over the face graph) are never seen: they all map to one flat swatch corner (declared, excluded from the density statistics);
  * every other face (outer wall + bevelled rim) is unwrapped as ONE conformal / angle-based island (no seams cut through the visible cloth), scaled uniformly into [margin, 0.99]; nothing overlaps because there is one island;
  * weights: nearest approved-body vertices, inverse distance, four influences, the body's own group names; the same Armature modifier and parent as the body.
Geometry, materials of other objects, the body, hands and armature are untouched.  The source blend is never written."""
import json
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree
import sys as _sr_sys
from pathlib import Path as _SRPath
_SR_REPO = _SRPath(__file__).resolve().parents[2]
if str(_SR_REPO) not in _sr_sys.path:
    _sr_sys.path.insert(0, str(_SR_REPO))
from blender_scripts.authoring import stage_report as _sr_stage_report  # noqa: E402

SPEC = json.load(open(sys.argv[sys.argv.index("--") + 1]))
OUT = sys.argv[sys.argv.index("--") + 2]
SW = tuple(SPEC.get("swatch", (0.995, 0.995)))
body = bpy.data.objects["Beeruz_Body"]
arm = bpy.data.objects["Beeruz_Armature"]
bw = [body.matrix_world @ v.co for v in body.data.vertices]
body.data.calc_loop_triangles()
body_bvh = BVHTree.FromPolygons(bw, [tuple(t.vertices) for t in body.data.loop_triangles])
kd = KDTree(len(bw))
for i, v in enumerate(bw):
    kd.insert(v, i)
kd.balance()
report = {}


def select_only(obj):
    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)


for g in SPEC["garments"]:
    name = g["name"]
    obj = bpy.data.objects[name]
    me = obj.data
    me.calc_loop_triangles()
    select_only(obj)
    cen = [Vector(p.center) for p in me.polygons]
    nor = [Vector(p.normal) for p in me.polygons]
    sign = np.zeros(len(cen))
    centre = Vector(g["centre"]) if g.get("centre") else None
    parts = g.get("parts") or []
    part_of = np.full(len(cen), -1, int)
    for i, c in enumerate(cen):                                   # a garment made of several tube/ring parts in one object (the trousers: skirt + two legs): each polygon belongs to the first part whose box holds its centre
        wc = obj.matrix_world @ c
        for k_, pt in enumerate(parts):
            bx = pt["select"]
            if bx.get("zmin", -9) <= wc.z <= bx.get("zmax", 9) and bx.get("xmin", -9) <= wc.x <= bx.get("xmax", 9):
                part_of[i] = k_
                break
    if parts and (part_of < 0).any():
        raise SystemExit(f"REFUSED: {int((part_of < 0).sum())} polygons of {name} belong to none of its declared parts")
    for i, (c, n) in enumerate(zip(cen, nor)):
        if parts:
            pt = parts[part_of[i]]
            cc, a_ = Vector(pt["centre"]), Vector(pt["axis"]).normalized()
            ref = cc + a_ * (c - cc).dot(a_)
            sign[i] = 1.0 if (c - ref).dot(n) >= 0 else -1.0
            continue
        if g.get("axis") and centre is not None:                 # a tube: the outer wall looks away from its AXIS LINE
            a_ = Vector(g["axis"]).normalized()
            ref = centre + a_ * (c - centre).dot(a_)
            sign[i] = 1.0 if (c - ref).dot(n) >= 0 else -1.0
            continue
        if centre is not None:                                   # garments wrapping the torso: the outer wall looks away from the torso axis point, whatever the body's relief does
            sign[i] = 1.0 if (c - centre).dot(n) >= 0 else -1.0
            continue
        loc, bn, idx, dist = body_bvh.find_nearest(c)
        sign[i] = 0.0 if loc is None else (1.0 if (c - loc).dot(n) >= 0 else -1.0)
    # smooth over the face graph (a face keeps the majority of itself and its edge neighbours)
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.faces.ensure_lookup_table()
    for _ in range(3):
        new = sign.copy()
        for f in bm.faces:
            nb = [sign[o.index] for e in f.edges for o in e.link_faces if o.index != f.index]
            new[f.index] = 1.0 if (sum(nb) + 2 * sign[f.index]) >= 0 else -1.0
        sign = new
    inner = sign < 0
    # rim faces (the bevelled edge of the cloth, 2.5 mm wide): any face with an edge creased more than 20 degrees.  They fold over the outer wall when flattened with it, so they map to the flat swatch too (the cloth's edge colour) and the visible outer wall unwraps as one clean disc.
    import math
    rim = np.array([any(len(e.link_faces) == 2 and math.degrees(e.calc_face_angle(0.0)) > g.get("rim_crease_deg", 20.0) for e in f.edges) for f in bm.faces], bool)
    # only the big connected rim components (the outline's bevel ring) are rim; small creased patches inside the cloth stay on the visible wall (they would be holes in the texture)
    comp = -np.ones(len(rim), int)
    ncomp = 0
    bm.faces.ensure_lookup_table()
    for f0 in range(len(rim)):
        if not rim[f0] or comp[f0] >= 0:
            continue
        st = [f0]
        comp[f0] = ncomp
        while st:
            x = st.pop()
            for e in bm.faces[x].edges:
                for o in e.link_faces:
                    if rim[o.index] and comp[o.index] < 0:
                        comp[o.index] = ncomp
                        st.append(o.index)
        ncomp += 1
    sizes = np.bincount(comp[comp >= 0], minlength=ncomp) if ncomp else np.zeros(0, int)
    keep_rim = np.isin(comp, np.nonzero(sizes >= g.get("rim_min_component_faces", 400))[0])
    rim = rim & keep_rim
    inner = inner | rim
    # after that, the visible wall must be ONE connected disc: pieces cut off from it (slivers beside the rim) join the swatch instead of becoming tiny stray islands
    vis = ~inner
    vcomp = -np.ones(len(vis), int)
    nv = 0
    for f0 in range(len(vis)):
        if not vis[f0] or vcomp[f0] >= 0:
            continue
        st = [f0]
        vcomp[f0] = nv
        while st:
            x = st.pop()
            for e in bm.faces[x].edges:
                for o in e.link_faces:
                    if vis[o.index] and vcomp[o.index] < 0:
                        vcomp[o.index] = nv
                        st.append(o.index)
        nv += 1
    if nv > 1:
        if parts:
            stray = np.zeros(len(vis), bool)
            for k_ in range(len(parts)):
                sel = (part_of == k_) & vis
                if sel.any():
                    main_k = int(np.argmax(np.bincount(vcomp[sel])))
                    stray |= sel & (vcomp != main_k)
        else:
            main = int(np.argmax(np.bincount(vcomp[vcomp >= 0])))
            stray = vis & (vcomp != main)
        inner = inner | stray
        rim = rim | stray
    bm.free()
    method, scale = "kept", 1.0
    if g.get("planar_uv") and not g.get("skip_uv"):
        # a hanging PANEL (the stole): unrolled PLANARLY (x across, z down) into one island, one metres-to-UV scale; the back panel faces the other way so its x runs the other way (a mirror image would flip the artwork); faces off the visible wall map to the swatch
        if not me.uv_layers:
            me.uv_layers.new(name="UVMap")
        uvl = me.uv_layers.active.data
        mwv = obj.matrix_world
        sgn_ = 1.0 if g["planar_uv"]["facing"] == "front" else -1.0
        pts = []
        for i, p in enumerate(me.polygons):
            if inner[i]:
                continue
            for li, vi in zip(p.loop_indices, p.vertices):
                w = mwv @ me.vertices[vi].co
                pts.append((li, sgn_ * w.x, w.z))
        xs_ = [q[1] for q in pts]
        zs_ = [q[2] for q in pts]
        mm = g.get("margin", 0.004)
        sc = (0.99 - mm) / max(max(xs_) - min(xs_), max(zs_) - min(zs_))
        for p in me.polygons:
            if inner[p.index]:
                for li in p.loop_indices:
                    uvl[li].uv = SW
        for li, x_, z_ in pts:
            uvl[li].uv = (mm + (x_ - min(xs_)) * sc, mm + (z_ - min(zs_)) * sc)
        method, scale = "PLANAR_ANALYTIC", sc
    elif parts and g.get("parts_uv") and not g.get("skip_uv"):
        # PARTS: every part is unrolled analytically about its own vertical axis (azimuth un-wrapped per face, the seam on a mesh edge column at the back), all with ONE metres-to-UV scale (uniform texel density), then the islands are shelf-packed into the unit square (no overlap); faces off the visible wall map to the swatch.
        import math
        if not me.uv_layers:
            me.uv_layers.new(name="UVMap")
        uvl = me.uv_layers.active.data
        mwv = obj.matrix_world
        isl = []
        for k_, pt in enumerate(parts):
            ax_xy = pt["centre"][:2]
            rows = {}
            for i, p in enumerate(me.polygons):
                if part_of[i] != k_ or inner[i]:
                    continue
                phis, zz, rr = [], [], []
                for vi in p.vertices:
                    w = mwv @ me.vertices[vi].co
                    phis.append(math.degrees(math.atan2(w.x - ax_xy[0], -(w.y - ax_xy[1]))))
                    zz.append(w.z)
                    rr.append(math.hypot(w.x - ax_xy[0], w.y - ax_xy[1]))
                if max(phis) - min(phis) > 180.0:
                    phis = [x + 360.0 if x < 0 else x for x in phis]
                rows[i] = (phis, zz, rr)
            if not rows:
                continue
            # a part is unrolled in vertical BANDS (`band_m`), each its own island with its own radius: a baggy leg is much wider at the thigh than at the ankle, and one radius for the whole leg would stretch the texel density 3x between them.  The appearance is authored from world positions, so the band edges never show.
            zc_all = {i: sum(r_[1]) / len(r_[1]) for i, r_ in rows.items()}
            zlo_p = min(zc_all.values())
            band = pt.get("band_m")
            groups = {}
            for i, z_ in zc_all.items():
                groups.setdefault(int((z_ - zlo_p) // band) if band else 0, {})[i] = rows[i]
            for bk, rws in sorted(groups.items()):
                pmin = min(min(r_[0]) for r_ in rws.values())
                pmax = max(max(r_[0]) for r_ in rws.values())
                zmin = min(min(r_[1]) for r_ in rws.values())
                zmax = max(max(r_[1]) for r_ in rws.values())
                wts = [me.polygons[i].area for i in rws]
                rad = sum(w_ * (sum(r_[2]) / len(r_[2])) for w_, r_ in zip(wts, rws.values())) / max(sum(wts), 1e-12)
                isl.append({"k": k_, "rows": rws, "pmin": pmin, "zmin": zmin, "w": math.radians(pmax - pmin) * rad, "h": zmax - zmin, "rad": rad})
        mm = g.get("margin", 0.004)
        pad = g.get("island_pad", 0.006)

        def pack(sc):
            x = y = rowh = 0.0
            pos = []
            lim = 0.99 - mm
            for it in sorted(isl, key=lambda t: -t["h"]):
                w, h = it["w"] * sc, it["h"] * sc
                if x + w > lim - mm:
                    x, y, rowh = 0.0, y + rowh + pad, 0.0
                pos.append((it, mm + x, mm + y))
                x += w + pad
                rowh = max(rowh, h)
            return pos, (mm + y + rowh) <= lim

        lo_, hi_ = 0.001, 4.0
        for _ in range(40):
            mid_ = 0.5 * (lo_ + hi_)
            if pack(mid_)[1]:
                lo_ = mid_
            else:
                hi_ = mid_
        sc = lo_
        placed, _ok = pack(sc)
        for i, p in enumerate(me.polygons):
            if inner[i]:
                for li in p.loop_indices:
                    uvl[li].uv = SW
        for it, ox, oy in placed:
            for i, (ph, zz, rr) in it["rows"].items():
                for k2, li in enumerate(me.polygons[i].loop_indices):
                    uvl[li].uv = (ox + math.radians(ph[k2] - it["pmin"]) * it["rad"] * sc, oy + (zz[k2] - it["zmin"]) * sc)
        method, scale = "PARTS_CYLINDRICAL_ANALYTIC_PACKED", sc
    elif g.get("cylindrical_uv") and not g.get("skip_uv"):
        # RING garment (belt, collar): a closed tube cannot be flattened as one island without a cut, so the visible outer wall is unrolled ANALYTICALLY about its vertical axis.  The seam lies on a mesh edge column at the back (the faces beside it take the
        # un-wrapped azimuth, so no face straddles it); u and v share ONE scale (metres to UV), so the texel density is uniform.  Faces outside the visible wall map to the flat swatch.
        import math
        ax_xy = g["cylindrical_uv"]["axis_xy"]
        if not me.uv_layers:
            me.uv_layers.new(name="UVMap")
        uvl = me.uv_layers.active.data
        mwv = obj.matrix_world
        rows = {}
        for i, p in enumerate(me.polygons):
            if inner[i]:
                continue
            phis = []
            for vi in p.vertices:
                w = mwv @ me.vertices[vi].co
                phis.append(math.degrees(math.atan2(w.x - ax_xy[0], -(w.y - ax_xy[1]))))
            if max(phis) - min(phis) > 180.0:
                phis = [x + 360.0 if x < 0 else x for x in phis]
            rows[i] = (phis, [(mwv @ me.vertices[vi].co).z for vi in p.vertices])
        pmin = min(min(r[0]) for r in rows.values())
        pmax = max(max(r[0]) for r in rows.values())
        zmin = min(min(r[1]) for r in rows.values())
        rad_m = g["cylindrical_uv"].get("radius_m", 0.13)
        width_m = math.radians(pmax - pmin) * rad_m
        sc = (0.99 - g.get("margin", 0.004)) / max(width_m, 1e-9)
        m = g.get("margin", 0.004)
        for i, p in enumerate(me.polygons):
            for k, li in enumerate(p.loop_indices):
                if inner[i]:
                    uvl[li].uv = SW
                else:
                    ph, zz = rows[i]
                    uvl[li].uv = (m + math.radians(ph[k] - pmin) * rad_m * sc, m + (zz[k] - zmin) * sc)
        method, scale = "CYLINDRICAL_ANALYTIC", sc
    elif not g.get("skip_uv"):
        select_only(obj)
        bpy.ops.object.mode_set(mode="EDIT")
        bm = bmesh.from_edit_mesh(me)
        bm.faces.ensure_lookup_table()
        for f in bm.faces:
            f.select = not inner[f.index]
        bmesh.update_edit_mesh(me)
        if not me.uv_layers:
            me.uv_layers.new(name="UVMap")
        method = g.get("method", "ANGLE_BASED")
        try:
            bpy.ops.uv.unwrap(method=method, margin=g.get("margin", 0.004), fill_holes=True)
        except Exception:
            method = "CONFORMAL"
            bpy.ops.uv.unwrap(method=method, margin=g.get("margin", 0.004), fill_holes=True)
        bpy.ops.object.mode_set(mode="OBJECT")
        uvl = me.uv_layers.active.data
        vis_loops = [li for i, p in enumerate(me.polygons) if not inner[i] for li in p.loop_indices]
        uv = np.array([tuple(uvl[li].uv) for li in vis_loops])
        lo, hi = uv.min(0), uv.max(0)
        m = g.get("margin", 0.004)
        scale = (0.99 - m) / max(hi[0] - lo[0], hi[1] - lo[1])
        for i, p in enumerate(me.polygons):
            for li in p.loop_indices:
                if inner[i]:
                    uvl[li].uv = SW
                else:
                    u, v = uvl[li].uv
                    uvl[li].uv = ((u - lo[0]) * scale + m, (v - lo[1]) * scale + m)
    # weights from the approved body: nearest body vertices (inverse distance), then SMOOTHED over the garment's own edges so neighbouring cloth never follows different bones (a raised arm would tear it), arm bones capped for torso garments
    group_names = [gr.name for gr in body.vertex_groups]
    G = len(group_names)
    nv = len(me.vertices)
    W = np.zeros((nv, G))
    bvs = body.data.vertices
    if g.get("transfer_mode") == "face":
        # each garment vertex takes the BARYCENTRIC blend of the weights of the corners of its nearest body face: the cloth then follows exactly the surface it lies on
        tris_b = [tuple(t.vertices) for t in body.data.loop_triangles]
        tb_bvh = body_bvh
        inc = g.get("transfer_include")
        if inc:
            # the weight source is exactly the body faces the garment is worn on (the pose test anchors to the same set): faces whose mean weight over the named bones is at least `min_mean`
            wl2_ = np.array([sum(gg.weight for gg in v.groups if any(k in body.vertex_groups[gg.group].name for k in inc["contains"])) for v in body.data.vertices])
            keep2_ = [i for i, t in enumerate(tris_b) if float(wl2_[list(t)].mean()) >= inc["min_mean"]]
            tb_bvh = BVHTree.FromPolygons(bw, [tris_b[i] for i in keep2_])
            tris_b = [tris_b[i] for i in keep2_]
            report.setdefault(name, {})["transfer_include_faces"] = int(len(keep2_))
        ex = g.get("transfer_exclude") if not inc else None
        if ex:
            # the body's old clothing volumes carry the weights of the bones they hung from (shoulder bones for flaps and sashes): a belt follows the SKIN under it, so those faces are not a weight source
            wl_ = np.array([sum(gg.weight for gg in v.groups if any(k in body.vertex_groups[gg.group].name for k in ex["contains"])) for v in body.data.vertices])
            keep_ = [i for i, t in enumerate(tris_b) if (float(wl_[list(t)].mean()) <= ex["mean_max"] if "mean_max" in ex else float(wl_[list(t)].max()) <= ex["max"])]
            tb_bvh = BVHTree.FromPolygons(bw, [tris_b[i] for i in keep_])
            tris_b = [tris_b[i] for i in keep_]
            report.setdefault(name, {})["transfer_faces_excluded"] = int(len(body.data.loop_triangles) - len(keep_))
        for vtx in me.vertices:
            co_w = obj.matrix_world @ vtx.co
            loc, nor, fi, dist = tb_bvh.find_nearest(co_w)
            if loc is None:
                continue
            ia, ib, ic = tris_b[fi]
            a_, b_, c_ = bw[ia], bw[ib], bw[ic]
            v0, v1, v2 = b_ - a_, c_ - a_, loc - a_
            d00, d01, d11, d20, d21 = v0.dot(v0), v0.dot(v1), v1.dot(v1), v2.dot(v0), v2.dot(v1)
            den = max(d00 * d11 - d01 * d01, 1e-18)
            wb = (d11 * d20 - d01 * d21) / den
            wc = (d00 * d21 - d01 * d20) / den
            bary = (max(0.0, 1 - wb - wc), max(0.0, wb), max(0.0, wc))
            sm_ = sum(bary) or 1.0
            for k_, vi_ in zip(bary, (ia, ib, ic)):
                for gr in bvs[vi_].groups:
                    W[vtx.index, gr.group] += gr.weight * k_ / sm_
    for vtx in (me.vertices if g.get("transfer_mode") != "face" else []):
        co_w = obj.matrix_world @ vtx.co
        for (pos, bi, dist) in kd.find_n(co_w, g.get("transfer_k", 6)):
            w = 1.0 / (dist + 1e-4)
            for gr in bvs[bi].groups:
                W[vtx.index, gr.group] += gr.weight * w
    W /= np.maximum(W.sum(1, keepdims=True), 1e-12)
    if g.get("bone_distance"):
        # WEIGHTS FROM THE ARMATURE'S OWN BONES: the approved body's cloth-shaped slabs are weighted to the clavicle, so copying THEIR weights leaves the cloth behind while the skin under it moves with the arm.  Each vertex is weighted by its distance to the bone SEGMENTS
        # (head -> tail) of the listed bones, w = 1 / (d + eps)^p, normalised; blended with the transferred weights by `bone_distance_mix`.
        bones = g["bone_distance"]
        segs = []
        for bn in bones:
            pb = arm.pose.bones[bn]
            segs.append((arm.matrix_world @ pb.head.copy(), arm.matrix_world @ pb.tail.copy(), group_names.index(bn)))
        Wd = np.zeros((nv, G))
        pw = g.get("bone_distance_power", 3.0)
        for vtx in me.vertices:
            p = obj.matrix_world @ vtx.co
            for (h, t, gi) in segs:
                ab = t - h
                tt = max(0.0, min(1.0, (p - h).dot(ab) / max(ab.dot(ab), 1e-12)))
                d = (p - (h + ab * tt)).length
                Wd[vtx.index, gi] = 1.0 / (d + 0.01) ** pw
        Wd /= np.maximum(Wd.sum(1, keepdims=True), 1e-12)
        mix = g.get("bone_distance_mix", 1.0)
        W = mix * Wd + (1 - mix) * W
        report.setdefault(name, {})["bone_distance_bones"] = bones
    for key_, cap_ in (g.get("bone_caps") or {}).items():
        # a ring garment worn at the waist stays with the pelvis: the influence of the named bones (the upper legs) is capped and the rest renormalised, so the band does not swing with the thigh while the skin under it folds
        for gi, gn in enumerate(group_names):
            if key_ in gn:
                W[:, gi] = np.minimum(W[:, gi], cap_)
        W /= np.maximum(W.sum(1, keepdims=True), 1e-12)
    cap = g.get("arm_bone_cap")
    if cap is not None:
        for gi, gn in enumerate(group_names):
            if any(k in gn for k in ("UpperArm", "LowerArm", "Hand", "Thumb", "Index", "Middle", "Ring", "Little")):
                W[:, gi] = np.minimum(W[:, gi], cap)
        W /= np.maximum(W.sum(1, keepdims=True), 1e-12)
    if g.get("wall_coherent", True):
        # the two walls of the cloth and its rim must move as ONE sheet: every vertex takes the weights of the nearest vertex of the OUTER wall (otherwise the 2.5 mm thickness stretches wherever the nearest body faces differ)
        outer_verts = sorted({v for i, p_ in enumerate(me.polygons) if not inner[i] for v in p_.vertices})
        kd_o = KDTree(len(outer_verts))
        for j_, vi_ in enumerate(outer_verts):
            kd_o.insert(me.vertices[vi_].co, j_)
        kd_o.balance()
        W0 = W.copy()
        for vtx in me.vertices:
            co_, j_, d_ = kd_o.find(vtx.co)
            W[vtx.index] = W0[outer_verts[j_]]
    floor = g.get("arm_weight_floor")
    if floor:
        # tiny arm weights (a neighbour has 0.02, the next 0.00) tear the cloth when the arm moves: below the floor an arm bone's weight is zero (the chest top and neck carry none)
        for gi, gn in enumerate(group_names):
            if any(k in gn for k in ("UpperArm", "LowerArm", "Hand", "Thumb", "Index", "Middle", "Ring", "Little")):
                W[W[:, gi] < floor, gi] = 0.0
        W /= np.maximum(W.sum(1, keepdims=True), 1e-12)
    E = np.empty(len(me.edges) * 2, np.int64)
    me.edges.foreach_get("vertices", E)
    E = E.reshape(-1, 2)
    deg = np.zeros(nv)
    np.add.at(deg, E[:, 0], 1)
    np.add.at(deg, E[:, 1], 1)
    for _ in range(g.get("weight_smooth_iters", 25)):
        acc = np.zeros_like(W)
        np.add.at(acc, E[:, 0], W[E[:, 1]])
        np.add.at(acc, E[:, 1], W[E[:, 0]])
        W = 0.5 * W + 0.5 * acc / np.maximum(deg, 1)[:, None]
    for key_, cap_ in (g.get("final_bone_caps") or {}).items():
        # applied AFTER the smoothing (which would otherwise spread the capped influence back): the band keeps no more than `cap_` of these bones at any vertex
        for gi, gn in enumerate(group_names):
            if key_ in gn:
                W[:, gi] = np.minimum(W[:, gi], cap_)
    if g.get("final_bone_caps"):
        W /= np.maximum(W.sum(1, keepdims=True), 1e-12)
    ramp = g.get("leg_ramp")
    if ramp:
        # a garment worn from the waist: toward its waist edge the leg influence fades out and the removed weight goes to the hips, so the waistband stays with the pelvis while the hem follows the legs (the approved body's own weights give the old baggy trousers 80 % leg weight right up to the belt)
        hips_i = group_names.index(ramp["to"])
        zs_ = np.array([(obj.matrix_world @ v.co).z for v in me.vertices])
        t_ = np.clip((ramp["z_zero"] - zs_) / max(ramp["z_zero"] - ramp["z_full"], 1e-9), 0.0, 1.0)
        for gi, gn in enumerate(group_names):
            if any(k in gn for k in ramp["bones_contain"]):
                removed = W[:, gi] * (1.0 - t_)
                W[:, gi] -= removed
                W[:, hips_i] += removed
    for _ in range(g.get("final_smooth_iters", 0)):          # smooth once more after the cap so the capped field has no step (a step in the weights is a stretched edge)
        acc = np.zeros_like(W)
        np.add.at(acc, E[:, 0], W[E[:, 1]])
        np.add.at(acc, E[:, 1], W[E[:, 0]])
        W = 0.5 * W + 0.5 * acc / np.maximum(deg, 1)[:, None]
    for gn in group_names:
        if gn not in obj.vertex_groups:
            obj.vertex_groups.new(name=gn)
    for vi in range(nv):
        top = np.argsort(-W[vi])[:4]
        sm = W[vi, top].sum() or 1.0
        for gi in top:
            if W[vi, gi] > 1e-4:
                obj.vertex_groups[group_names[gi]].add([vi], float(W[vi, gi] / sm), "REPLACE")
    if not any(md.type == "ARMATURE" for md in obj.modifiers):
        mod = obj.modifiers.new("Armature", "ARMATURE")
        mod.object = arm
    obj.parent = arm
    obj.matrix_parent_inverse = body.matrix_parent_inverse.copy() if body.parent == arm else arm.matrix_world.inverted()
    report.setdefault(name, {}).update({"uv_method": method, "faces": len(me.polygons), "hidden_or_rim_swatch_faces": int(inner.sum()), "rim_faces": int(rim.sum()), "visible_faces": int((~inner).sum()), "uv_scale": float(scale)})
bpy.ops.wm.save_as_mainfile(filepath=OUT, copy=True, relative_remap=False)
_sr_stage_report.write_stage_report(_SRPath(OUT), stage='lordz_garment_uv_weights')
json.dump(report, open(OUT + ".uv-weights.json", "w"), indent=1)
print("GARMENT UV + WEIGHTS WRITTEN", OUT, json.dumps(report))
