"""Blender job of the controlled Meshy intake (factory/generation/intake.py): import ONE vaulted GLB into a new, empty, metric scene and save it as a new working blend.

    blender -b --factory-startup --python-exit-code 1 --python tools/phase/meshy_intake_import.py -- job.json
job = {glb, glb_sha256, out_blend, report, collection, gltf_flags}

It touches no candidate and no existing blend: the scene starts empty, the model is imported with the pinned glTF flags (the same ones blender_scripts/authoring/relay_source_import.py uses), everything that
arrived is linked into ONE collection, and NOTHING is rescaled, recentred, remeshed, rigged, joined or repainted -- the upstream integration's auto-sizing is not used.  The report states what arrived
(objects with their vertex / triangle counts, transforms and bounds; materials with the images they reference, packed, with size and sha256; the unit settings; the importer's version) so the host can compare it
with the vault's own validation of the file.  The GLB is hashed before it is read and again after the blend is saved."""
import hashlib
import json
import os
import sys

import bpy


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


job = json.load(open(sys.argv[sys.argv.index("--") + 1], encoding="utf-8"))
if os.path.exists(job["out_blend"]):
    raise SystemExit("REFUSED: out_blend exists: %s" % job["out_blend"])
before = _sha(job["glb"])
if before != job["glb_sha256"]:
    raise SystemExit("REFUSED: the file is not the vaulted model (sha256 %s, expected %s)" % (before[:12], job["glb_sha256"][:12]))
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.unit_settings.system = "METRIC"
scene.unit_settings.scale_length = 1.0
if bpy.app.debug_value == 100:
    raise SystemExit("REFUSED: debug mode disables the importer's axis conversion")
flags = dict(job.get("gltf_flags") or {})
bpy.ops.import_scene.gltf(filepath=job["glb"], **flags)
objs = list(bpy.data.objects)
coll = bpy.data.collections.new(job.get("collection") or "INTAKE")
scene.collection.children.link(coll)
for o in objs:
    for c in list(o.users_collection):
        c.objects.unlink(o)
    coll.objects.link(o)
bpy.context.view_layer.update()


def _obj(o):
    rec = {"name": o.name, "type": o.type, "location": [float(x) for x in o.location], "rotation_euler": [float(x) for x in o.rotation_euler], "scale": [float(x) for x in o.scale],
           "parent": o.parent.name if o.parent else None}
    if o.type == "MESH":
        me = o.data
        me.calc_loop_triangles()
        rec.update({"vertices": len(me.vertices), "triangles": len(me.loop_triangles), "material_slots": len(o.material_slots), "uv_layers": [u.name for u in me.uv_layers],
                    "custom_normals": bool(me.has_custom_normals), "materials": [s.material.name if s.material else None for s in o.material_slots]})
    return rec


lo, hi = [float("inf")] * 3, [float("-inf")] * 3
for o in objs:
    if o.type != "MESH":
        continue
    mw = o.matrix_world
    for v in o.data.vertices:
        w = mw @ v.co
        for k in range(3):
            lo[k] = min(lo[k], w[k])
            hi[k] = max(hi[k], w[k])
materials = []
for m in bpy.data.materials:
    images = []
    if m.use_nodes and m.node_tree is not None:
        for n in m.node_tree.nodes:
            img = getattr(n, "image", None)
            if img is not None:
                data = img.packed_file.data if img.packed_file is not None else None
                images.append({"name": img.name, "node": n.name, "size": [int(x) for x in img.size], "packed": data is not None, "sha256": hashlib.sha256(data).hexdigest() if data is not None else None,
                               "colorspace": img.colorspace_settings.name})
    materials.append({"name": m.name, "images": images, "blend_method": getattr(m, "blend_method", None), "use_backface_culling": bool(m.use_backface_culling)})
version = None
try:
    import addon_utils
    for mod in addon_utils.modules():
        if mod.__name__ == "io_scene_gltf2":
            version = ".".join(str(x) for x in mod.bl_info.get("version", ()))
except Exception:  # noqa: BLE001
    version = None
bpy.ops.wm.save_as_mainfile(filepath=job["out_blend"])
after = _sha(job["glb"])
report = {"schema": "af-meshy-intake-import/1", "glb": job["glb"], "glb_sha256": before, "glb_sha256_after": after, "out_blend": job["out_blend"], "blender_version": bpy.app.version_string,
          "gltf_importer_version": version, "flags": flags, "unit_system": scene.unit_settings.system, "unit_scale": float(scene.unit_settings.scale_length), "collection": coll.name,
          "collection_objects": len(coll.objects), "objects": [_obj(o) for o in objs], "bounds": ([lo, hi] if lo[0] != float("inf") else None), "materials": materials}
json.dump(report, open(job["report"], "w", encoding="utf-8"), indent=1)
if after != before:
    raise SystemExit("REFUSED: the vaulted file changed while it was being imported")
print("MESHY INTAKE IMPORT OK", json.dumps({"objects": len(objs), "vertices": sum(r.get("vertices", 0) for r in report["objects"]), "triangles": sum(r.get("triangles", 0) for r in report["objects"]),
                                            "materials": len(materials), "images": sum(len(m["images"]) for m in materials)}))
