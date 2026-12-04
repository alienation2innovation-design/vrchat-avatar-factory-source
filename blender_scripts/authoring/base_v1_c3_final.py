"""SINGLE BLENDER WRITER: BASE-v1 candidate 3 final assembly: one unified skin material for the whole body.

    blender -b <c3_uv.blend (read only)> --python base_v1_c3_final.py -- <spec.json>
spec: {"out": <new blend>, "atlas_dir": <dir with basecolor.png, normal.png, roughness.png>}
Replaces every legacy material and image (clothing atlas, jewelry masks, garment textures) with ONE material built from the unified clean atlas; Beeruz_Body and both eyes use it.  UVs, vertex groups, shape keys,
armature and weights are untouched.  Refuses an existing output.
"""
import json
import os
import sys

import bpy
import sys as _sr_sys
from pathlib import Path as _SRPath
_SR_REPO = _SRPath(__file__).resolve().parents[2]
if str(_SR_REPO) not in _sr_sys.path:
    _sr_sys.path.insert(0, str(_SR_REPO))
from blender_scripts.authoring import stage_report as _sr_stage_report  # noqa: E402

SPEC = json.load(open(sys.argv[sys.argv.index("--") + 1]))
if os.path.exists(SPEC["out"]):
    raise SystemExit("REFUSED: output exists; builds are immutable")
body = bpy.data.objects["Beeruz_Body"]
me = body.data
old_mats = [m.name for m in bpy.data.materials]
old_imgs = [i.name for i in bpy.data.images]
d = SPEC["atlas_dir"]
mat = bpy.data.materials.new("BASE_skin_unified")
mat.use_nodes = True
nt = mat.node_tree
nt.nodes.clear()
out = nt.nodes.new("ShaderNodeOutputMaterial")
bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])


def tex(name, path, cs):
    n = nt.nodes.new("ShaderNodeTexImage")
    im = bpy.data.images.load(path)
    im.name = name
    im.colorspace_settings.name = cs
    n.image = im
    return n


tb = tex("BASE_skin_basecolor", os.path.join(d, "basecolor.png"), "sRGB")
tn = tex("BASE_skin_normal", os.path.join(d, "normal.png"), "Non-Color")
tr = tex("BASE_skin_roughness", os.path.join(d, "roughness.png"), "Non-Color")
nm = nt.nodes.new("ShaderNodeNormalMap")
nm.inputs["Strength"].default_value = 1.0
nt.links.new(tb.outputs["Color"], bsdf.inputs["Base Color"])
nt.links.new(tn.outputs["Color"], nm.inputs["Color"])
nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
nt.links.new(tr.outputs["Color"], bsdf.inputs["Roughness"])
bsdf.inputs["Metallic"].default_value = 0.0
mat.diffuse_color = (0.33, 0.2, 0.4, 1.0)
me.materials.clear()
me.materials.append(mat)
for p in me.polygons:
    p.material_index = 0
for nme in ("LeftEye", "RightEye"):
    e = bpy.data.objects[nme]
    e.data.materials.clear()
    e.data.materials.append(mat)
keep = {mat.name, "LB_Beeruz_Teeth", "LB_Beeruz_Tongue"}
for m in list(bpy.data.materials):
    if m.name not in keep:
        bpy.data.materials.remove(m)
for im in list(bpy.data.images):
    if not im.name.startswith("BASE_skin_"):
        bpy.data.images.remove(im)
body["af_role"] = "BASE-v1 candidate 3 (PENDING_GARY_VISUAL_REVIEW): approved Lord Z head/arms/hands/feet/tail + clean template torso/legs wrapped onto the verified Meshy body-authority surface; NOT approved"
bpy.ops.wm.save_as_mainfile(filepath=SPEC["out"], compress=True)
_sr_stage_report.write_stage_report(_SRPath(SPEC["out"]), stage='base_v1_c3_final')
json.dump({"materials_before": old_mats, "images_before": old_imgs, "material": mat.name, "images_after": [i.name for i in bpy.data.images], "uv_layers": [u.name for u in me.uv_layers]}, open(SPEC["out"] + ".report.json", "w"), indent=1)
print("C3_FINAL_DONE")
