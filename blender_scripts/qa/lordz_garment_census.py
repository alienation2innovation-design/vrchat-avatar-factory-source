"""READ-ONLY garment census: measures what the garment-construction gate (factory.avatar.garment_construction) judges, per named garment object.

    blender -b <candidate.blend> --python blender_scripts/qa/lordz_garment_census.py -- <spec.json> <out.json>

spec: {"garments": {object_name: {"source_blend": path, "source_objects": [...], "source_translation": [dx,dy,dz] | null, "source_faces": npz with face_idx | null, "source_exclude_faces": npz with face_idx | null}}, "digest_objects": [names of modeled owned features]}
`source_faces` restricts the form comparison to the garment's OWN partition of the source (polygon indices of the first source object) and `source_exclude_faces` removes the faces of separately declared proud ornaments from it.  `digest_objects` writes `_objects[name] = {mesh_digest, material_digest}` for every named owned-feature object (a missing object is reported as absent).
Per object: polygon topology (quad / n-gon / triangle shares, non-manifold edges, degenerate faces, boundary loops, irregular-valence share), body-coincident vertex share, thickness (inward ray from every outward-facing vertex to the opposite wall: min / p5 / mean),
rim roundness (max dihedral angle over the rim edges -> estimated bevel segments), closed walls, material and texture facts (names, image paths, sizes, whether the material is shared with another object), attachment (unweighted vertices, penetration of the
INNER wall into the approved body, contact and floating shares), form deviation of the outer surface from its Meshy source, and a digest of the mesh (vertices, topology, UV, weights) and of the material set.
Nothing is saved except the JSON."""
import hashlib
import json
import math
import sys

import os

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import garment_instruments as GI  # noqa: E402

SPEC = json.load(open(sys.argv[sys.argv.index("--") + 1]))
OUT = sys.argv[sys.argv.index("--") + 2]
body = bpy.data.objects["Beeruz_Body"]
body.data.calc_loop_triangles()
bverts = [body.matrix_world @ v.co for v in body.data.vertices]
body_bvh = BVHTree.FromPolygons(bverts, [tuple(t.vertices) for t in body.data.loop_triangles])
res = {}


def f8(vals):
    import array
    return array.array("d", vals).tobytes()


def mesh_digest(o):
    me = o.data
    h = hashlib.sha256()
    for v in me.vertices:
        h.update(f8(tuple(round(c, 7) for c in v.co)))
    for p in me.polygons:
        h.update(repr((tuple(p.vertices), p.material_index)).encode())
    for layer in me.uv_layers:
        h.update(layer.name.encode())
        for lp in layer.data:
            h.update(f8(tuple(round(c, 7) for c in lp.uv)))
    h.update(repr([g.name for g in o.vertex_groups]).encode())
    for v in me.vertices:
        h.update(repr(sorted((g.group, round(g.weight, 6)) for g in v.groups)).encode())
    return h.hexdigest()


def img_sha(im):
    try:
        if im.packed_file:
            return hashlib.sha256(bytes(im.packed_file.data)).hexdigest()
        return hashlib.sha256(open(bpy.path.abspath(im.filepath), "rb").read()).hexdigest()
    except Exception:
        return None


def material_facts(o):
    mats = [m for m in o.data.materials if m]
    out = {"name": mats[0].name if mats else None, "slots": [m.name for m in mats], "textures": {}, "all_images": []}
    if not mats:
        return out, hashlib.sha256(b"").hexdigest()
    m = mats[0]
    users = [x.name for x in bpy.data.objects if x.type == "MESH" and x.name != o.name and any(mm == m for mm in x.data.materials)]
    out["shared_with_other_objects"] = bool(users)
    out["shared_with"] = users
    hmat = hashlib.sha256()
    hmat.update(m.name.encode())
    hmat.update(repr([round(float(c), 5) for c in m.diffuse_color]).encode())
    for n in sorted(m.node_tree.nodes, key=lambda n: n.name) if m.use_nodes else []:
        if n.type == "TEX_IMAGE" and n.image:
            sh = img_sha(n.image)
            lab = (n.label or n.image.name).lower()
            key = next((k for k in ("basecolor", "normal", "metallic", "smoothness", "emission") if k in lab), None)
            e = {"sha256": sh, "size": [int(n.image.size[0]), int(n.image.size[1])], "path": bpy.path.abspath(n.image.filepath), "image": n.image.name}
            out["all_images"].append(e)
            if key:
                out["textures"][key] = e
            hmat.update((str(sh) + str(e["size"])).encode())
        elif n.type == "BSDF_PRINCIPLED":
            for k in ("Base Color", "Metallic", "Roughness", "Emission Color", "Emission Strength"):
                sock = n.inputs.get(k)
                if sock is not None and not sock.is_linked:
                    v = sock.default_value
                    hmat.update(repr([round(float(c), 5) for c in v] if hasattr(v, "__len__") else round(float(v), 5)).encode())
    return out, hmat.hexdigest()


# the candidate's OWN visible objects, taken BEFORE any source object is loaded for measurement
inv_ = []
for o_ in bpy.data.objects:
    if o_.type != "MESH":
        continue
    imgs_ = []
    for m_ in o_.data.materials:
        if m_ and m_.use_nodes:
            for nd_ in m_.node_tree.nodes:
                if nd_.type == "TEX_IMAGE" and nd_.image:
                    fp_ = bpy.path.abspath(nd_.image.filepath)
                    imgs_.append({"path": fp_, "sha256": img_sha(nd_.image)})
    inv_.append({"object": o_.name, "faces": len(o_.data.polygons), "hidden_viewport": bool(o_.hide_viewport or o_.hide_get()), "hidden_render": bool(o_.hide_render), "materials": [m_.name for m_ in o_.data.materials if m_], "images": imgs_})
INVENTORY = inv_
for name, sp in SPEC["garments"].items():
    o = bpy.data.objects.get(name)
    if o is None:
        res[name] = {"present": False}
        continue
    me = o.data
    me.calc_loop_triangles()
    mw = o.matrix_world
    V = np.array([tuple(mw @ v.co) for v in me.vertices])
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.edges.ensure_lookup_table()
    nF = len(bm.faces)
    quads = sum(1 for f in bm.faces if len(f.verts) == 4)
    tris = sum(1 for f in bm.faces if len(f.verts) == 3)
    ngons = nF - quads - tris
    nonman = sum(1 for e in bm.edges if len(e.link_faces) > 2)
    bnd_edges = [e for e in bm.edges if e.is_boundary]
    degenerate = sum(1 for f in bm.faces if f.calc_area() < 1e-11)
    # boundary loops (connected components of boundary edges)
    seen, loops = set(), 0
    for e in bnd_edges:
        if e.index in seen:
            continue
        loops += 1
        stack = [e]
        seen.add(e.index)
        while stack:
            x = stack.pop()
            for v in x.verts:
                for y in v.link_edges:
                    if y.is_boundary and y.index not in seen:
                        seen.add(y.index)
                        stack.append(y)
    interior = [v for v in bm.verts if not any(e.is_boundary for e in v.link_edges)]
    irregular = sum(1 for v in interior if len(v.link_edges) != 4) / max(len(interior), 1)
    bevel_est, max_rim, _bnd = GI.rim_bevel(bm)
    bm.free()
    # outward faces (looking away from the approved body) and thickness by an inward ray
    nrm = np.array([tuple((mw.to_3x3() @ p.normal).normalized()) for p in me.polygons])
    cen = np.array([tuple(mw @ p.center) for p in me.polygons])
    obvh = BVHTree.FromPolygons([Vector(v) for v in V], [tuple(t.vertices) for t in me.loop_triangles])
    outward = np.zeros(len(cen), bool)
    for i, (c, n) in enumerate(zip(cen, nrm)):
        loc, bn, idx, dist = body_bvh.find_nearest(Vector(c))
        outward[i] = loc is None or (Vector(c) - loc).dot(Vector(n)) >= 0
    thk = GI.thickness(me, mw)
    # penetration of every vertex that belongs to an inward-facing polygon into the approved body (signed distance along the body normal) and contact / floating
    att_bvh = body_bvh
    if o.get("af_frame_origin") is not None and not sp.get("body_filter_centre"):          # a reconstructed cuff declares its own frame: penetration is measured against the body faces that look away from ITS axis line
        sp = {**sp, "body_filter_centre": list(o["af_frame_origin"]), "body_filter_axis": list(o["af_frame_axis_distal"])}
    if sp.get("body_filter_centre"):          # same definition as the fit: faces of the body that look away from the garment's centre (thin legacy sheets have inward faces)
        Cc = Vector(sp["body_filter_centre"])
        bm_ = body.data
        arm_idx = {gr.index for gr in body.vertex_groups if any(k in gr.name for k in ("Arm", "Hand", "Thumb", "Index", "Middle", "Ring", "Little"))} if sp.get("body_filter_exclude_limbs") else set()
        vlimb = np.array([sum(gg.weight for gg in v.groups if gg.group in arm_idx) for v in bm_.vertices]) if arm_idx else np.zeros(len(bm_.vertices))
        Ac = Vector(sp["body_filter_axis"]).normalized() if sp.get("body_filter_axis") else None       # a ring garment (belt): faces look away from its vertical AXIS LINE

        axes_ = sp.get("body_filter_axes")            # a garment of several tube parts (the trousers): a face looks away from the vertical axis of the part it belongs to (above `split_z` the waist axis, below it the nearer leg axis)

        def look_away(t):
            c3 = sum((bverts[i] for i in t.vertices), Vector()) / 3
            ref = Cc + Ac * (c3 - Cc).dot(Ac) if Ac is not None else Cc
            if axes_:
                if c3.z > axes_["split_z"]:
                    a_xy = axes_["waist"]
                else:
                    a_xy = min(axes_["legs"], key=lambda q: (q[0] - c3.x) ** 2 + (q[1] - c3.y) ** 2)
                ref = Vector((a_xy[0], a_xy[1], c3.z))
                return (c3 - ref).dot(body.matrix_world.to_3x3() @ t.normal) > 0.0
            return (c3 - ref).dot(body.matrix_world.to_3x3() @ t.normal) > 0.0
        keep_t = [t for t in bm_.loop_triangles if look_away(t) and vlimb[list(t.vertices)].mean() < 0.5]
        att_bvh = BVHTree.FromPolygons(bverts, [tuple(t.vertices) for t in keep_t])
    inner_v = sorted({v for i, p in enumerate(me.polygons) if not outward[i] for v in p.vertices})
    outer_v = sorted({v for i, p in enumerate(me.polygons) if outward[i] for v in p.vertices})
    pen, near3, far15 = [], 0, 0
    inner_v_pen = []
    for vi in inner_v:
        p = Vector(V[vi])
        loc, bn, idx, dist = att_bvh.find_nearest(p)
        if loc is None:
            continue
        s = (p - loc).dot(bn)
        pen.append(max(0.0, -s) * 1000)
        inner_v_pen.append(vi)
        if dist < 0.003:
            near3 += 1
        if dist > 0.015:
            far15 += 1
    worst_pen = [{"world_mm": [round(float(c) * 1000, 1) for c in V[vi]], "pen_mm": round(float(pv), 2)} for pv, vi in sorted(zip(pen, inner_v_pen), reverse=True)[:8]] if pen else []
    unweighted = sum(1 for v in me.vertices if not v.groups)
    # form deviation of the outer surface from the Meshy source (closest distance of outward vertices)
    form = None
    if sp.get("source_blend"):
        with bpy.data.libraries.load(sp["source_blend"], link=False) as (src, dst):
            names = list(src.objects)
            dst.objects = list(names)
        sv, st = [], []
        T = Vector(sp.get("source_translation") or (0, 0, 0))
        keep_f = set(int(i) for i in np.load(sp["source_faces"])["face_idx"]) if sp.get("source_faces") else None
        drop_f = set(int(i) for i in np.load(sp["source_exclude_faces"])["face_idx"]) if sp.get("source_exclude_faces") else set()
        for n_, so in zip(names, dst.objects):
            if so is not None and so.type == "MESH" and n_ in sp["source_objects"]:
                so.data.calc_loop_triangles()
                b = len(sv)
                sv += [so.matrix_world @ v.co + T for v in so.data.vertices]
                st += [tuple(b + i for i in t.vertices) for t in so.data.loop_triangles if (keep_f is None or t.polygon_index in keep_f) and t.polygon_index not in drop_f]
        if sv:
            sbvh = BVHTree.FromPolygons(sv, st)
            box = sp.get("exclude_candidate_box")
            xyz = sp.get("exclude_candidate_xyz")

            def in_box(p_):
                if xyz and xyz["x"][0] <= p_[0] <= xyz["x"][1] and xyz["z"][0] <= p_[2] <= xyz["z"][1]:
                    return True
                if not box:
                    return False
                ph_ = math.atan2(p_[0] - box["axis_xy"][0], -(p_[1] - box["axis_xy"][1]))
                return abs(ph_ * box["radius_m"]) <= box["half_x"] and abs(p_[2] - box["z"]) <= box["half_z"]
            sel = [i for i in outer_v if not in_box(V[i])]
            d = [sbvh.find_nearest(Vector(V[i]))[3] * 1000 for i in sel[:: max(1, len(sel) // 3000)]]
            form = {"p50": float(np.percentile(d, 50)), "p99": float(np.percentile(d, 99)), "max": float(np.max(d)), "n": len(d)}
    mat, mat_digest = material_facts(o)
    # coincidence with the body surface (an extracted shell lies ON it)
    coin = sum(1 for v in V[outer_v] if body_bvh.find_nearest(Vector(v))[3] < 5e-5) / max(len(outer_v), 1)
    res[name] = {"present": True, "faces": nF, "verts": len(V), "topology": {"faces": nF, "quad_fraction": quads / nF, "tri_fraction": tris / nF, "ngon_fraction": ngons / nF, "non_manifold_edges": nonman, "degenerate_faces": degenerate,
                                                                          "boundary_loops": loops, "boundary_edges": len(bnd_edges), "valence_irregular_fraction": irregular, "body_coincident_vertex_fraction": coin},
                 "thickness": {**thk, "rim_bevel_segments_min": bevel_est,
                               "max_rim_dihedral_deg": max_rim, "closed_walls": bool(len(bnd_edges) == 0 and nonman == 0)},
                 "attachment": {"weights_bound": bool(unweighted == 0 and len(o.vertex_groups) > 0), "unweighted_vertices": unweighted, "penetration_mm_p99": float(np.percentile(pen, 99)) if pen else 0.0, "penetration_mm_max": float(np.max(pen)) if pen else 0.0,
                                "worst_penetration": worst_pen, "contact_fraction": near3 / max(len(inner_v), 1), "floating_fraction": far15 / max(len(inner_v), 1), "armature_modifier": any(m.type == "ARMATURE" for m in o.modifiers), "parent": o.parent.name if o.parent else None},
                 "form_deviation_mm": form, "materials": {**mat, "material_digest": mat_digest}, "mesh_digest": mesh_digest(o), "outward_faces": int(outward.sum()), "inner_faces": int((~outward).sum())}
objs = {}
for name in SPEC.get("digest_objects") or []:
    fo = bpy.data.objects.get(name)
    if fo is None or fo.type != "MESH":
        objs[name] = None
        continue
    _m, _d = material_facts(fo)
    objs[name] = {"mesh_digest": mesh_digest(fo), "material_digest": _d, "faces": len(fo.data.polygons)}
res["_objects"] = objs
res["_inventory"] = INVENTORY
json.dump(res, open(OUT, "w"), indent=1)
print("garment census written", OUT)
