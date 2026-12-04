"""READ-ONLY clean-base census of one .blend: material slots, node inputs, per-face albedo/metal samples, UV islands, per-face centres.  Nothing is saved back.

    blender -b <x.blend> --python base_v1_c4_census.py -- <out_dir>

Writes <out_dir>/census.json (materials and images) and <out_dir>/faces.npz (one row per polygon: centre, area, material, UV centroid, UV island id, the sampled albedo RGB and the sampled metallic value of
the legacy atlas when the face's material uses it) and copies of every image the body materials reference (PNG).
"""
import json
import os
import sys
import traceback
from pathlib import Path

import bpy
import numpy as np



def _die(t, v, tb):
    traceback.print_exception(t, v, tb)
    sys.stdout.flush()
    os._exit(1)                                  # blender -b exits 0 after an uncaught exception; a census that failed must not look green


sys.excepthook = _die
OUT = Path(sys.argv[sys.argv.index("--") + 1])
OUT.mkdir(parents=True, exist_ok=True)
body = bpy.data.objects["Beeruz_Body"]
me = body.data
C = {"file": bpy.data.filepath, "materials": [], "images": {}, "vertices": len(me.vertices), "faces": len(me.polygons)}


def img_arr(img):
    w, h = img.size
    a = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(a)
    return a.reshape(h, w, 4)


imgs = {}
SLOT_IMG = {}
FLAT = {}
BARE = {}                                       # slot -> (keep image, flat template colour): effective = flat*(1-keep) + legacy*keep


def linked_image(m, socket):
    """The TEX_IMAGE feeding `socket` of the Principled BSDF (following one intermediate node), or None."""
    bs = next((nd for nd in m.node_tree.nodes if nd.type == "BSDF_PRINCIPLED"), None)
    if bs is None or not bs.inputs[socket].is_linked:
        return None
    st, seen = [bs.inputs[socket].links[0].from_node], set()
    while st:
        nd = st.pop()
        if nd in seen:
            continue
        seen.add(nd)
        if nd.type == "TEX_IMAGE" and nd.image:
            return nd.image
        for i in nd.inputs:
            for l in i.links:
                st.append(l.from_node)
    return None


for slot, m in enumerate(me.materials):
    rec = {"slot": slot, "name": m.name if m else None, "nodes": []}
    if m and m.use_nodes:
        for nd in m.node_tree.nodes:
            r = {"type": nd.type, "name": nd.name}
            if nd.type == "TEX_IMAGE" and nd.image:
                r["image"] = nd.image.name
                r["size"] = list(nd.image.size)
                imgs[nd.image.name] = nd.image
            if nd.type == "BSDF_PRINCIPLED":
                r["base_color"] = [round(x, 4) for x in nd.inputs["Base Color"].default_value[:3]]
                r["base_linked"] = nd.inputs["Base Color"].is_linked
                r["metallic"] = round(nd.inputs["Metallic"].default_value, 3)
                r["metallic_linked"] = nd.inputs["Metallic"].is_linked
            rec["nodes"].append(r)
    if m and m.get("bare_variant"):
        info = json.loads(m["bare_variant"])
        srcm = bpy.data.materials[info["source_material"]]
        a_, m_ = linked_image(srcm, "Base Color"), linked_image(srcm, "Metallic")
        SLOT_IMG[slot] = (a_, m_)
        BARE[slot] = (bpy.data.images[info["keep_image"]], info["flat_rgb_linear"])
        rec["bare_variant"] = info
        rec["albedo_image"], rec["metal_image"] = (a_.name if a_ else None), (m_.name if m_ else None)
    elif m and m.use_nodes:
        a_, m_ = linked_image(m, "Base Color"), linked_image(m, "Metallic")
        SLOT_IMG[slot] = (a_, m_)
        rec["albedo_image"], rec["metal_image"] = (a_.name if a_ else None), (m_.name if m_ else None)
    if m and m.use_nodes and SLOT_IMG.get(slot, (None, None)) == (None, None) and slot not in BARE:
        bsd = next((nd for nd in m.node_tree.nodes if nd.type == "BSDF_PRINCIPLED"), None)
        if bsd is not None and not bsd.inputs["Base Color"].is_linked:
            FLAT[slot] = list(bsd.inputs["Base Color"].default_value[:3])           # an image-less material: its constant IS its albedo
            rec["flat_base_color_linear"] = FLAT[slot]
    C["materials"].append(rec)
for name, im in imgs.items():
    try:
        p = OUT / (name.replace("/", "_") + ".png")
        im2 = im.copy()
        im2.filepath_raw = str(p)
        im2.file_format = "PNG"
        im2.save()
        C["images"][name] = {"size": list(im.size), "saved": str(p)}
    except Exception as e:  # noqa
        C["images"][name] = {"size": list(im.size), "error": str(e)}

cache = {}


def arr(im, ch):
    k = (im.name, ch)
    if k not in cache:
        a_ = img_arr(im)
        cache[k] = a_[..., :3] if ch == "rgb" else a_[..., 0]
    return cache[k]


uvl = me.uv_layers.active
n = len(me.polygons)
cen = np.empty((n, 3), np.float32)
area = np.empty(n, np.float32)
mat = np.empty(n, np.int32)
uvc = np.zeros((n, 2), np.float32)
rgb = np.zeros((n, 3), np.float32)
mv = np.zeros(n, np.float32)
me.polygons.foreach_get("area", area)
me.polygons.foreach_get("material_index", mat)
for p in me.polygons:
    cen[p.index] = p.center
    if p.material_index in FLAT:
        rgb[p.index] = FLAT[p.material_index]
    if uvl:
        uv = np.array([uvl.data[l].uv for l in p.loop_indices])
        uvc[p.index] = uv.mean(0)
        a_, m_ = SLOT_IMG.get(p.material_index, (None, None))
        for im, ch, dst in ((a_, "rgb", rgb), (m_, "m", mv)):
            if im is None:
                continue
            ar = arr(im, ch)
            H, W = ar.shape[:2]
            px = [(int(min(W - 1, max(0, u * W))), int(min(H - 1, max(0, v * H)))) for u, v in uv]
            dst[p.index] = np.mean([ar[y, x] for x, y in px], axis=0)
        if p.material_index in BARE:
            kim, flat = BARE[p.material_index]
            kar = arr(kim, "m")
            kh, kw = kar.shape[:2]
            kv = float(np.mean([kar[int(min(kh - 1, max(0, v * kh))), int(min(kw - 1, max(0, u * kw)))] for u, v in uv]))
            rgb[p.index] = np.array(flat) * (1 - kv) + rgb[p.index] * kv
            mv[p.index] = mv[p.index] * kv
# UV islands: faces sharing a vertex AND the same UV (rounded) are connected
parent = np.arange(n)


def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


key = {}
if uvl:
    for p in me.polygons:
        for l in p.loop_indices:
            k = (me.loops[l].vertex_index, round(uvl.data[l].uv[0], 5), round(uvl.data[l].uv[1], 5))
            if k in key:
                a, b = find(key[k]), find(p.index)
                if a != b:
                    parent[a] = b
            else:
                key[k] = p.index
isl = np.array([find(i) for i in range(n)])
_, isl = np.unique(isl, return_inverse=True)
np.savez(OUT / "faces.npz", cen=cen, area=area, mat=mat, uv=uvc, island=isl.astype(np.int32), rgb=rgb, metal=mv)
C["uv_islands"] = int(isl.max() + 1) if n else 0
import hashlib


def _img_sha(im):
    try:
        if im.packed_file:
            return hashlib.sha256(bytes(im.packed_file.data)).hexdigest()
        return hashlib.sha256(open(bpy.path.abspath(im.filepath), "rb").read()).hexdigest()
    except Exception:  # noqa
        return None


objs = []
for o in bpy.data.objects:                       # EVERY visible mesh object, not only the body: the eyes once carried the legacy clothing atlas
    if o.type != "MESH" or o.name.startswith("JOIN_"):
        continue
    imgs = []
    for m in o.data.materials:
        if m and m.use_nodes:
            for nd in m.node_tree.nodes:
                if nd.type == "TEX_IMAGE" and nd.image:
                    imgs.append({"name": nd.image.name, "sha256": _img_sha(nd.image)})
    objs.append({"object": o.name, "materials": [m.name for m in o.data.materials if m], "images": imgs})
C["scene_objects"] = objs
json.dump(C, open(OUT / "census.json", "w"), indent=1)
print("C4_CENSUS_DONE", OUT, "slots", len(me.materials), "islands", C["uv_islands"])
