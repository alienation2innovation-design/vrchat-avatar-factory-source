"""SINGLE BLENDER WRITER (stage 4): give every rebuilt garment object its OWN dedicated PBR material (base colour, normal, metallic, smoothness -> roughness, emission) from the baked textures, and put the neutral body underlayer on the approved body's
slot-0 material.  Geometry, UVs, weights and every other object are untouched.

    blender -b <garments-geometry.blend> --python blender_scripts/authoring/lordz_garment_materials.py -- <spec.json> <out.blend>

spec: {"garments": {name: {"textures": {basecolor,normal,metallic,smoothness,emission: absolute path}}}, "body_underlayer": {"material": name, "images": {key: path}}}.
Material names are unique per garment (`MAT_<object>`), image names unique per file: the Unity bridge matches materials by name and textures by basename."""
import json
import sys
from pathlib import Path

import bpy
import sys as _sr_sys
from pathlib import Path as _SRPath
_SR_REPO = _SRPath(__file__).resolve().parents[2]
if str(_SR_REPO) not in _sr_sys.path:
    _sr_sys.path.insert(0, str(_SR_REPO))
from blender_scripts.authoring import stage_report as _sr_stage_report  # noqa: E402

SPEC = json.load(open(sys.argv[sys.argv.index("--") + 1]))
OUT = sys.argv[sys.argv.index("--") + 2]
report = {}


def img(path, colorspace):
    im = bpy.data.images.load(path, check_existing=False)
    im.colorspace_settings.name = colorspace
    return im


for name, g in SPEC["garments"].items():
    o = bpy.data.objects[name]
    mat = bpy.data.materials.new(f"MAT_{name}")
    mat.use_nodes = True
    nt = mat.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    def tex(key, cs):
        n = nt.nodes.new("ShaderNodeTexImage")
        n.image = img(g["textures"][key], cs)
        n.label = key
        return n
    nt.links.new(tex("basecolor", "sRGB").outputs["Color"], bsdf.inputs["Base Color"])
    nm = nt.nodes.new("ShaderNodeNormalMap")
    nt.links.new(tex("normal", "Non-Color").outputs["Color"], nm.inputs["Color"])
    nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(tex("metallic", "Non-Color").outputs["Color"], bsdf.inputs["Metallic"])
    inv = nt.nodes.new("ShaderNodeMath")
    inv.operation = "SUBTRACT"
    inv.inputs[0].default_value = 1.0
    nt.links.new(tex("smoothness", "Non-Color").outputs["Color"], inv.inputs[1])
    nt.links.new(inv.outputs[0], bsdf.inputs["Roughness"])
    nt.links.new(tex("emission", "sRGB").outputs["Color"], bsdf.inputs["Emission Color"])
    bsdf.inputs["Emission Strength"].default_value = 1.0
    o.data.materials.clear()
    o.data.materials.append(mat)
    report[name] = {"material": mat.name, "images": [n.image.name for n in nt.nodes if n.type == "TEX_IMAGE"]}
for n_ in SPEC.get("remove_objects", []):                      # the rejected legacy objects never travel with a new candidate
    o_ = bpy.data.objects.get(n_)
    if o_ is not None:
        bpy.data.objects.remove(o_, do_unlink=True)
        report.setdefault("removed_objects", []).append(n_)
nb = SPEC.get("neutralize_body")
if nb:
    # REJECTED CLOTHING PAINTED INTO THE BODY ATLAS is neutralized (audit P0.5): every material slot of the approved body (the c04-on-b328 replay and the Meshy master material both carry the legacy clothing atlas) is replaced by ONE image-free skin material whose colour is the median of the body's own skin faces (head, neck, hands) read from the reference image.  Geometry, UVs, weights, shape keys are untouched; this is a diagnostic neutral skin, not the approved body appearance.
    import numpy as np
    body_ = bpy.data.objects[nb["object"]]
    ref = bpy.data.images.load(nb["skin_reference_image"], check_existing=False)
    W_, H_ = ref.size
    px = np.array(ref.pixels[:], dtype=np.float32).reshape(H_, W_, 4)[:, :, :3]
    gnames = {g.index: g.name for g in body_.vertex_groups}
    skin_idx = {i for i, nm_ in gnames.items() if any(k in nm_ for k in nb["skin_groups"])}
    wv = np.array([sum(gr.weight for gr in v.groups if gr.group in skin_idx) for v in body_.data.vertices])
    uvl = body_.data.uv_layers.active.data
    samples = []
    for p_ in body_.data.polygons:
        if float(np.mean(wv[list(p_.vertices)])) >= nb["min_weight"]:
            u_, v_ = np.mean([tuple(uvl[l].uv) for l in p_.loop_indices], axis=0)
            samples.append(px[min(max(int(v_ * H_), 0), H_ - 1), min(max(int(u_ * W_), 0), W_ - 1)])
    srgb = np.median(np.array(samples), axis=0) if samples else np.array([0.45, 0.30, 0.50])
    lin = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    bpy.data.images.remove(ref)
    sk = bpy.data.materials.new("MAT_Body_SkinNeutral")
    sk.use_nodes = True
    bs = next(n_ for n_ in sk.node_tree.nodes if n_.type == "BSDF_PRINCIPLED")
    bs.inputs["Base Color"].default_value = (float(lin[0]), float(lin[1]), float(lin[2]), 1.0)
    bs.inputs["Roughness"].default_value = 0.55
    bs.inputs["Metallic"].default_value = 0.0
    n_slots = len(body_.data.materials)
    body_.data.materials.clear()
    body_.data.materials.append(sk)
    for p_ in body_.data.polygons:
        p_.material_index = 0
    report["body_neutralized"] = {"object": nb["object"], "slots_replaced": n_slots, "skin_srgb": [round(float(x), 4) for x in srgb], "skin_faces_sampled": len(samples)}
ub = SPEC.get("body_underlayer")
if ub:
    mat = bpy.data.materials[ub["material"]]
    swapped = []
    for n in mat.node_tree.nodes:
        if n.type != "TEX_IMAGE" or n.image is None:
            continue
        nm_ = n.image.name.lower()
        for key, path in ub["images"].items():
            if key != "emission" and key in nm_:
                old = n.image.name
                n.image = img(path, "sRGB" if key == "basecolor" else "Non-Color")
                swapped.append([old, Path(path).name])
                break
    bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    en = mat.node_tree.nodes.new("ShaderNodeTexImage")
    en.image = img(ub["images"]["emission"], "sRGB")
    mat.node_tree.links.new(en.outputs["Color"], bsdf.inputs["Emission Color"])
    bsdf.inputs["Emission Strength"].default_value = 1.0
    report["body_underlayer"] = swapped
for m_ in [m for m in bpy.data.materials if m.users == 0]:   # orphans (e.g. appended source materials) never travel with the candidate
    bpy.data.materials.remove(m_)
for i_ in [i for i in bpy.data.images if i.users == 0]:
    bpy.data.images.remove(i_)
bpy.ops.wm.save_as_mainfile(filepath=OUT, copy=True, relative_remap=False)
_sr_stage_report.write_stage_report(_SRPath(OUT), stage='lordz_garment_materials')
json.dump(report, open(OUT + ".materials.json", "w"), indent=1)
print("GARMENT MATERIALS WRITTEN", OUT)
