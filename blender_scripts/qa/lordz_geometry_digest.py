"""Read-only GEOMETRY DIGEST of a Lord Z blend, for the regional-authority composition check.

    blender -b <file.blend> --python blender_scripts/qa/lordz_geometry_digest.py -- <out.json>

Per object: vertex coordinates, polygon topology, every UV layer, vertex-group names and weights, shape-key coordinates, modifiers, parent, world matrix and the material-slot NAMES.  Material CONTENT is reported separately under `materials` (image name | sha256 | size per texture node) and is NOT part of the geometry digest.  Region digests: `hands_wrists` (the arm-skin faces, material slots 2 and 5 of Beeruz_Body, with their UVs and their weights), `cuffs` (both separate cuff objects) and `non_body_objects` (everything but the body).  Nothing is saved."""
import hashlib
import json
import sys

import bpy

OUT = sys.argv[sys.argv.index("--") + 1]
HAND_SLOTS = (2, 5)


def H():
    return hashlib.sha256()


def f32(vals):
    import array
    a = array.array("d", vals)
    return a.tobytes()


def mesh_digest(o, only_slots=None):
    me = o.data
    hv, hp, hu, hw, hs = H(), H(), H(), H(), H()
    polys = [p for p in me.polygons if only_slots is None or p.material_index in only_slots]
    vids = sorted({v for p in polys for v in p.vertices})
    for v in vids:
        hv.update(f32(tuple(round(c, 7) for c in me.vertices[v].co)))
    for p in polys:
        hp.update(repr((p.index, tuple(p.vertices), p.material_index)).encode())
    for layer in me.uv_layers:
        hu.update(layer.name.encode())
        for p in polys:
            for li in p.loop_indices:
                hu.update(f32(tuple(round(c, 7) for c in layer.data[li].uv)))
    names = [g.name for g in o.vertex_groups]
    hw.update(repr(names).encode())
    vset = set(vids)
    for v in vids:
        hw.update(repr(sorted((g.group, round(g.weight, 6)) for g in me.vertices[v].groups)).encode())
    if me.shape_keys:
        for kb in me.shape_keys.key_blocks:
            hs.update(kb.name.encode())
            hs.update(repr((round(kb.slider_min, 4), round(kb.slider_max, 4), kb.relative_key.name, kb.vertex_group)).encode())
            for v in vids:
                hs.update(f32(tuple(round(c, 7) for c in kb.data[v].co)))
    return {"faces": len(polys), "verts": len(vids), "vertices": hv.hexdigest(), "topology": hp.hexdigest(), "uv": hu.hexdigest(), "weights": hw.hexdigest(), "shape_keys": hs.hexdigest(), "vertex_groups": len(names)}


objs = {}
for o in sorted(bpy.data.objects, key=lambda x: x.name):
    d = {"type": o.type, "parent": o.parent.name if o.parent else None, "matrix_world": [round(c, 6) for r in o.matrix_world for c in r], "modifiers": [m.type for m in o.modifiers]}
    if o.type == "MESH":
        d["material_slot_names"] = [m.name if m else None for m in o.data.materials]
        d["mesh"] = mesh_digest(o)
    if o.type == "ARMATURE":
        d["bones"] = {b.name: [round(c, 6) for c in (*b.head_local, *b.tail_local)] for b in o.data.bones}
    objs[o.name] = d
body = bpy.data.objects.get("Beeruz_Body")
res = {"objects": objs}
if body is not None:
    res["hands_wrists"] = mesh_digest(body, only_slots=HAND_SLOTS)
cuffs = {n: objs[n]["mesh"] for n in ("LeftForearmCuff", "RightForearmCuff") if n in objs}
res["cuffs"] = cuffs
res["non_body_objects"] = {n: d for n, d in objs.items() if n != "Beeruz_Body"}
def img_sha(im):
    try:
        if im.packed_file:
            return "packed:" + hashlib.sha256(bytes(im.packed_file.data)).hexdigest()
        fp = bpy.path.abspath(im.filepath)
        with open(fp, "rb") as fh:
            return "file:" + hashlib.sha256(fh.read()).hexdigest()
    except Exception as exc:
        return "unreadable:" + type(exc).__name__


materials = {}
for m in sorted(bpy.data.materials, key=lambda x: x.name):
    if not m.use_nodes:
        continue
    materials[m.name] = sorted([n.image.name + "|" + img_sha(n.image) + "|" + str(tuple(n.image.size)) for n in m.node_tree.nodes if n.type == "TEX_IMAGE" and n.image])
res["materials"] = materials
try:
    res["digest_script_sha256"] = hashlib.sha256(open(__file__, "rb").read()).hexdigest()
except Exception:
    res["digest_script_sha256"] = None
res["blend_file_sha256"] = hashlib.sha256(open(bpy.data.filepath, "rb").read()).hexdigest()
agg = H()
agg.update(json.dumps(objs, sort_keys=True).encode())
res["whole_geometry_sha256"] = agg.hexdigest()
with open(OUT, "w") as fh:
    json.dump(res, fh, indent=1, sort_keys=True)
print("digest written", OUT)
