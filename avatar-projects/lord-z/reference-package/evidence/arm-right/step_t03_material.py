"""Give the candidate body its OWN material and images: a copy of the body material whose albedo and normal nodes read the candidate-owned texture copies written by
a10_textures.py, from THIS VERSION'S OWN folder candidate/deps/<version>/ (no other version reads those files).  The shared material Lord_Z_Body, its images and the
original objects are not changed.  ARGS: version=<label, e.g. v007>"""
import hashlib
tag = str(ARGS["version"])
OUT = D / "candidate"
ob = bpy.data.objects["ARM_A_Body"]
src = bpy.data.materials["Lord_Z_Body"]
before = {n.name: (n.image.name, n.image.filepath) for n in src.node_tree.nodes if n.type == "TEX_IMAGE" and n.image}
old = bpy.data.materials.get("ARM_A_Body_material")
m = src.copy(); m.name = "ARM_A_Body_material_" + tag
rep = {"schema": "lead-arm-candidate-material/1", "material": m.name, "copied_from": src.name, "images": {}}
for node_name, stem, cs in (("Albedo", "albedo", "sRGB"), ("Normal", "normal", "Non-Color")):
    p = OUT / "deps" / tag / ("arm_a_%s_%s.png" % (stem, tag))
    img = bpy.data.images.load(str(p), check_existing=False)
    img.name = "ARM_A_%s_%s" % (stem, tag)
    img.colorspace_settings.name = cs
    m.node_tree.nodes[node_name].image = img
    rep["images"][node_name] = {"image": img.name, "file": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "size": list(img.size), "colorspace": cs}
ob.data.materials[0] = m
after = {n.name: (n.image.name, n.image.filepath) for n in src.node_tree.nodes if n.type == "TEX_IMAGE" and n.image}
rep["shared_material_unchanged"] = before == after
rep["original_body_material"] = [x.name for x in bpy.data.objects["Lord_Z_Base_Body"].data.materials]
_mp = OUT / "deps" / tag / "material.json"
REAPPLY = _mp.exists()                                                 # re-applying a saved version's material in the session (e.g. after showing another version): the record is not rewritten
(_mp.write_text if not REAPPLY else (lambda *_a, **_k: None))(json.dumps(rep, indent=1))
