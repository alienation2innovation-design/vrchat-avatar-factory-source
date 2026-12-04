"""READ-ONLY measurement for the Lord Z repair-base verifier: per-face region classification of a candidate blend and the distance of every face centroid to each candidate source's surface.

    blender -b <candidate.blend> --python blender_scripts/qa/lordz_repair_base_census.py -- <spec.json> <out.npz> <out.json>

spec.json: {"sources": {source_id: blend path}, "source_objects": {source_id: [object names or "*" for every mesh]}}.
Region classification (per face, from the CANDIDATE only): a body face takes the region of the bone group with the largest summed weight over its vertices (hands: Hand and the digit bones; arms: Shoulder / UpperArm / LowerArm; head: Head, Jaw, Ear, Eye; body: everything else);
the eyes, teeth and tongue are head; the two separate forearm cuffs are garments.  Nothing is written but the two output files; no geometry, material or armature is touched."""
import hashlib
import json
import sys

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

SPEC = json.load(open(sys.argv[sys.argv.index("--") + 1]))
OUT_NPZ = sys.argv[sys.argv.index("--") + 2]
OUT_JSON = sys.argv[sys.argv.index("--") + 3]
DIGITS = ("Thumb", "Index", "Middle", "Ring", "Little")


def group_region(name):
    if any(d in name for d in DIGITS) or name.endswith("Hand"):
        return "hands"
    if any(k in name for k in ("Shoulder", "UpperArm", "LowerArm")):
        return "arms"
    if name in ("Head", "Jaw") or "Ear" in name or name.endswith("Eye"):
        return "head"
    return "body"


REGIONS = ("head", "body", "arms", "hands", "garments")
cand = {}
rows = []     # (object, face index, region, cx, cy, cz)
for o in sorted(bpy.data.objects, key=lambda x: x.name):
    if o.type != "MESH":
        continue
    me = o.data
    mw = o.matrix_world
    n = len(me.polygons)
    reg = np.empty(n, np.int8)
    cen = np.zeros((n, 3))
    names = [g.name for g in o.vertex_groups]
    gr = np.array([REGIONS.index(group_region(nm)) for nm in names], np.int8) if names else np.array([], np.int8)
    for p in me.polygons:
        cen[p.index] = tuple(mw @ p.center)
        if o.name.endswith("ForearmCuff"):
            reg[p.index] = REGIONS.index("garments")
        elif o.name != "Beeruz_Body":
            reg[p.index] = REGIONS.index("head")
        else:
            acc = np.zeros(len(REGIONS))
            for vi in p.vertices:
                for g in me.vertices[vi].groups:
                    acc[gr[g.group]] += g.weight
            reg[p.index] = int(acc.argmax()) if acc.sum() > 0 else REGIONS.index("body")
    cand[o.name] = (reg, cen, [p.material_index for p in me.polygons])


def _f(vals):
    import array
    return array.array("d", vals).tobytes()


def face_set_digest(o, faces):
    """GEOMETRY_AND_WEIGHTS digest of a set of faces of one object: vertex positions, polygon topology + material index, every UV layer, vertex-group names and weights, shape-key coordinates of the touched vertices."""
    me = o.data
    polys = [me.polygons[i] for i in faces]
    vids = sorted({v for p in polys for v in p.vertices})
    h = hashlib.sha256()
    for v in vids:
        h.update(_f(tuple(round(c, 7) for c in me.vertices[v].co)))
    for p in polys:
        h.update(repr((p.index, tuple(p.vertices), p.material_index)).encode())
    for layer in me.uv_layers:
        h.update(layer.name.encode())
        for p in polys:
            for li in p.loop_indices:
                h.update(_f(tuple(round(c, 7) for c in layer.data[li].uv)))
    h.update(repr([g.name for g in o.vertex_groups]).encode())
    for v in vids:
        h.update(repr(sorted((g.group, round(g.weight, 6)) for g in me.vertices[v].groups)).encode())
    if me.shape_keys:
        for kb in me.shape_keys.key_blocks:
            h.update(kb.name.encode())
            for v in vids:
                h.update(_f(tuple(round(c, 7) for c in kb.data[v].co)))
    return h.hexdigest()


def uv_slot_digest(o, slot):
    me = o.data
    polys = [p for p in me.polygons if p.material_index == slot]
    h = hashlib.sha256()
    for layer in me.uv_layers:
        h.update(layer.name.encode())
        for p in polys:
            h.update(repr((p.index, tuple(p.vertices))).encode())
            for li in p.loop_indices:
                h.update(_f(tuple(round(c, 7) for c in layer.data[li].uv)))
    return h.hexdigest(), len(polys)


def load_world(path, names):
    """The source file's mesh objects with a CORRECT world matrix.  Objects appended without their view layer report an identity world matrix (a parented object such as an eye is then compared in the wrong place), so every object of the
    file is appended, linked into a temporary in-memory collection and the view layer is updated so the parent chain evaluates.  Nothing is saved."""
    with bpy.data.libraries.load(path, link=False) as (src, dst):
        orig = list(src.objects)
        dst.objects = list(orig)   # Blender fills the assigned list IN PLACE with the loaded objects: keep the names separate
    objs = [o for o in dst.objects if o is not None]
    coll = bpy.data.collections.new("census_tmp_" + str(abs(hash(path)) % 99999))
    bpy.context.scene.collection.children.link(coll)
    for o in objs:
        coll.objects.link(o)
    bpy.context.view_layer.update()
    return [o for n, o in zip(orig, dst.objects) if o is not None and o.type == "MESH" and (names == "*" or n in names)]


def src_bvh(path, names):
    verts, tris = [], []
    for o in load_world(path, names):
        me = o.data
        me.calc_loop_triangles()
        base = len(verts)
        verts += [tuple(o.matrix_world @ v.co) for v in me.vertices]
        tris += [tuple(base + i for i in t.vertices) for t in me.loop_triangles]
    return BVHTree.FromPolygons(verts, tris), (np.array(verts).min(0).tolist(), np.array(verts).max(0).tolist()) if verts else None


region_digests, region_counts = {}, {}
for ri, rn in enumerate(REGIONS):
    h, n = hashlib.sha256(), 0
    for name in sorted(cand):
        idx = [int(i) for i in np.nonzero(cand[name][0] == ri)[0]]
        if idx:
            h.update(name.encode())
            h.update(face_set_digest(bpy.data.objects[name], idx).encode())
            n += len(idx)
    region_digests[rn], region_counts[rn] = h.hexdigest(), n
domain_digests = {}
body_o = bpy.data.objects.get("Beeruz_Body")
if body_o is not None:
    d, n = uv_slot_digest(body_o, 0)
    domain_digests["Beeruz_Body:slot0"] = {"uv_and_topology_sha256": d, "faces": n, "geometry_sha256": face_set_digest(body_o, [p.index for p in body_o.data.polygons if p.material_index == 0])}
bvhs, boxes, offsets = {}, {}, {}
for sid, path in SPEC["sources"].items():
    bvhs[sid], boxes[sid] = src_bvh(path, SPEC["source_objects"].get(sid, "*"))


def fit_translation(bvh, pts, init, iters=14):
    """Translation-only registration of candidate face centroids onto a source surface (median closest-point residual), reported with its residual: the Meshy master lives in its own frame."""
    off = np.array(init, float)   # bounding-box-centre difference: the frames can be a metre apart, and a zero start lands in a local minimum
    rng = np.random.default_rng(3)
    sub = pts[rng.choice(len(pts), min(4000, len(pts)), replace=False)]
    for _ in range(iters):
        delta = []
        for q in sub:
            loc, nor, idx, dist = bvh.find_nearest(Vector(q + off))
            if loc is not None:
                delta.append(np.array(loc) - (q + off))
        off = off + np.median(np.array(delta), axis=0)
    res = [bvh.find_nearest(Vector(q + off))[3] for q in sub]
    return off, float(np.median(res)), float(np.percentile(res, 99))


for sid in SPEC.get("fit_translation", []):
    body = cand["Beeruz_Body"]
    pts = body[1][(body[0] == REGIONS.index("body"))]
    sb = np.array(boxes[sid])
    cb = np.array([pts.min(0), pts.max(0)])
    offsets[sid] = fit_translation(bvhs[sid], pts, (sb.mean(0) - cb.mean(0)))
arrays, summary = {}, {"region_digests": region_digests, "region_face_counts": region_counts, "domain_digests": domain_digests, "regions": list(REGIONS), "source_boxes": boxes, "fitted_translations": {k: {"offset_m": v[0].tolist(), "median_residual_m": v[1], "p99_residual_m": v[2]} for k, v in offsets.items()}, "objects": {}}
from mathutils.kdtree import KDTree


def vertex_tree(path, names):
    pts = [tuple(o.matrix_world @ v.co) for o in load_world(path, names) for v in o.data.vertices]
    kd = KDTree(len(pts))
    for i, q in enumerate(pts):
        kd.insert(q, i)
    kd.balance()
    return kd


vtrees = {sid: vertex_tree(SPEC["sources"][sid], SPEC["source_objects"].get(sid, "*")) for sid in SPEC.get("vertex_identity", [])}
for name, (reg, cen, mats) in cand.items():
    for sid, kd in vtrees.items():
        o = bpy.data.objects[name]
        mw = o.matrix_world
        vd = np.array([kd.find(tuple(mw @ v.co))[2] for v in o.data.vertices])
        arrays[f"{name}__vdist__{sid}"] = np.array([vd[list(p.vertices)].max() for p in o.data.polygons])
    arrays[name + "__region"] = reg
    arrays[name + "__material"] = np.array(mats, np.int16)
    arrays[name + "__centroid"] = cen
    summary["objects"][name] = {"faces": int(len(reg)), "region_counts": {REGIONS[i]: int((reg == i).sum()) for i in range(len(REGIONS))}}
    for sid, bvh in bvhs.items():
        d = np.empty(len(reg))
        shift = Vector(offsets[sid][0]) if sid in offsets else Vector((0, 0, 0))
        for i in range(len(reg)):
            r = bvh.find_nearest(Vector(cen[i]) + shift)
            d[i] = r[3] if r[0] is not None else 9.0
        arrays[f"{name}__dist__{sid}"] = d
np.savez_compressed(OUT_NPZ, **arrays)
bb = [o for o in bpy.data.objects if o.type == "MESH"]
pts = np.array([tuple(o.matrix_world @ Vector(c)) for o in bb for c in o.bound_box])
summary["candidate_box"] = [pts.min(0).tolist(), pts.max(0).tolist()]
json.dump(summary, open(OUT_JSON, "w"), indent=1)
print("repair-base measure written", OUT_JSON)
