"""S1: bake the generation's textured OUTPUT (vault model.glb + base_color) onto the candidate's UVs at 4096.  Runs inside Blender (headless, through the capacity-one lock):

    blender -b --factory-startup --python-exit-code 1 --python tools/phase/s1_albedo_bake.py -- spec.json

spec = {blend, glb, glb_sha256, out_dir, resolution, cage_extrusion_m, max_ray_distance_m, margin_px, hit_resolution, master_offset}
Opens the candidate .blend READ-ONLY (nothing is saved back to it), imports the hash-bound vault glb, moves it into the master frame (+ master_offset), rewires each source material to an emission of its base-colour
texture (a DIFFUSE bake returns albedo x (1 - metallic), memory a-diffuse-bake-returns-albedo-times-one-minus-metallic), and bakes EMIT selected-to-active into <out_dir>/albedo-raw.png plus a hit mask.  Same cage and ray
tuning as the normal bake (clothing_ready_package.py).  Writes <out_dir>/bake.json with the texel coverage.
"""
import hashlib
import json
import os
import sys

import bpy
import numpy as np

spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
OUT = spec["out_dir"]
os.makedirs(OUT, exist_ok=True)
res, hres = int(spec["resolution"]), int(spec["hit_resolution"])


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


if sha(spec["glb"]) != spec["glb_sha256"]:
    raise SystemExit("REFUSED: the glb is not the hash-bound vault model")
bpy.ops.wm.open_mainfile(filepath=spec["blend"])
body = bpy.data.objects["Lord_Z_Base_Body"]
before = set(bpy.data.objects.keys())
bpy.ops.import_scene.gltf(filepath=spec["glb"])
src = [o for o in bpy.data.objects if o.name not in before]
roots = [o for o in src if o.parent is None]
off = spec["master_offset"]
for o in roots:
    o.location = (o.location[0] + off[0], o.location[1] + off[1], o.location[2] + off[2])
bpy.context.view_layer.update()
meshes = [o for o in src if o.type == "MESH"]
print("PROGRESS imported", [(m.name, len(m.data.polygons)) for m in meshes], flush=True)
# each source material -> emission of its base-colour texture
for ob in meshes:
    for slot in ob.material_slots:
        m = slot.material
        if not m or not m.use_nodes:
            continue
        nt = m.node_tree
        pb = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        out = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None)
        if pb is None or out is None:
            continue
        em = nt.nodes.new("ShaderNodeEmission")
        link = pb.inputs["Base Color"].links[0] if pb.inputs["Base Color"].links else None
        if link:
            nt.links.new(link.from_socket, em.inputs["Color"])
        else:
            em.inputs["Color"].default_value = pb.inputs["Base Color"].default_value
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
sc = bpy.context.scene
sc.render.engine = "CYCLES"
sc.cycles.device = "CPU"
sc.cycles.samples = 1
sc.cycles.use_denoising = False
sc.view_settings.view_transform = "Standard"
# target: the body, one new material with an image node that receives the bake
body.data.materials.clear()
tm = bpy.data.materials.new("S1_albedo_target")
tm.use_nodes = True
tn = tm.node_tree
tex = tn.nodes.new("ShaderNodeTexImage")
body.data.materials.append(tm)


def bake(img, to_srgb):
    img.colorspace_settings.name = "sRGB" if to_srgb else "Non-Color"
    tex.image = img
    tn.nodes.active = tex
    for x in bpy.context.selected_objects:
        x.select_set(False)
    for m in meshes:
        m.select_set(True)
    body.select_set(True)
    bpy.context.view_layer.objects.active = body
    bpy.ops.object.bake(type="EMIT", use_selected_to_active=True, cage_extrusion=spec["cage_extrusion_m"], max_ray_distance=spec["max_ray_distance_m"], margin=spec["margin_px"], margin_type="EXTEND", use_clear=True)


# hit mask: the same rays against a white emission
saved = {}
for ob in meshes:
    saved[ob.name] = [s.material for s in ob.material_slots]
white = bpy.data.materials.new("S1_white")
white.use_nodes = True
wn = white.node_tree
for n in list(wn.nodes):
    wn.nodes.remove(n)
we = wn.nodes.new("ShaderNodeEmission")
we.inputs["Color"].default_value = (1, 1, 1, 1)
wo = wn.nodes.new("ShaderNodeOutputMaterial")
wn.links.new(we.outputs["Emission"], wo.inputs["Surface"])
for ob in meshes:
    for i in range(len(ob.material_slots)):
        ob.material_slots[i].material = white
hit = bpy.data.images.new("hit", hres, hres, alpha=False)
hit.generated_color = (0, 0, 0, 1)
bake(hit, False)
for ob in meshes:
    for i, m in enumerate(saved[ob.name]):
        ob.material_slots[i].material = m
print("PROGRESS hit", flush=True)
alb = bpy.data.images.new("albedo", res, res, alpha=False)
alb.generated_color = (0.5, 0.5, 0.5, 1)
bake(alb, True)
alb.filepath_raw, alb.file_format = os.path.join(OUT, "albedo-raw.png"), "PNG"
alb.save()
hit.filepath_raw, hit.file_format = os.path.join(OUT, "albedo-hitmask.png"), "PNG"
hit.save()
hp = np.empty(hres * hres * 4, np.float32)
hit.pixels.foreach_get(hp)
hm = hp.reshape(hres, hres, 4)[..., 0] > 0.5
json.dump({"reached_texels_at_hit_resolution": int(hm.sum()), "hit_resolution": hres, "resolution": res, "glb_sha256": spec["glb_sha256"], "blend": spec["blend"], "blend_sha256": sha(spec["blend"]),
           "cage_extrusion_m": spec["cage_extrusion_m"], "max_ray_distance_m": spec["max_ray_distance_m"], "margin_px": spec["margin_px"]}, open(os.path.join(OUT, "bake.json"), "w"), indent=1)
print("BAKED", flush=True)
