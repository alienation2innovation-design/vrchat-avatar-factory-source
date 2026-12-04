"""H6: write the accessory anchors as empties under `Body_Anchor` (local frame: Z = normal, X = tangent) with a 10 mm clearance ring each; .blend + stage report.
    blender -b --factory-startup --python blender_scripts/authoring/anchors_export.py -- spec.json   spec = {anchors: anchors-v1.json, out: .blend}"""
import json
import sys

import bpy
import mathutils
import sys as _sr_sys
from pathlib import Path as _SRPath
_SR_REPO = _SRPath(__file__).resolve().parents[2]
if str(_SR_REPO) not in _sr_sys.path:
    _sr_sys.path.insert(0, str(_SR_REPO))
from blender_scripts.authoring import stage_report as _sr_stage_report  # noqa: E402

SPEC = json.load(open(sys.argv[sys.argv.index("--") + 1]))
data = json.load(open(SPEC["anchors"]))
bpy.ops.wm.read_factory_settings(use_empty=True)
root = bpy.data.objects.new("Body_Anchor", None)
bpy.context.scene.collection.objects.link(root)
for a in data["anchors"]:
    e = bpy.data.objects.new("anchor_" + a["name"], None)
    e.empty_display_type = "ARROWS"
    e.empty_display_size = 0.02
    z = mathutils.Vector(a["normal"]).normalized()
    x = mathutils.Vector(a["tangent"]).normalized()
    y = z.cross(x).normalized()
    m = mathutils.Matrix([[x[0], y[0], z[0], a["origin_m"][0]], [x[1], y[1], z[1], a["origin_m"][1]], [x[2], y[2], z[2], a["origin_m"][2]], [0, 0, 0, 1]])
    e.matrix_world = m
    e.parent = root
    e.matrix_parent_inverse = root.matrix_world.inverted()
    e["clearance_ring_radius_mm"] = a["clearance_ring_radius_mm"]
    e["surface_radius_mm"] = a["surface_radius_mm"]
    e["kind"] = a["kind"]
    bpy.context.scene.collection.objects.link(e)
    if a["kind"] == "ring":
        bpy.ops.mesh.primitive_circle_add(radius=a["clearance_ring_radius_mm"] / 1000.0, fill_type="NOTHING", vertices=48)
        c = bpy.context.active_object
        c.name = "clearance_" + a["name"]
        c.parent = e
        c.matrix_parent_inverse = mathutils.Matrix.Identity(4)
        c.location = (0, 0, 0)
    else:
        bpy.ops.object.empty_add(type="SPHERE", radius=0.010)
        c = bpy.context.active_object
        c.name = "clearance_" + a["name"]
        c.parent = e
        c.matrix_parent_inverse = mathutils.Matrix.Identity(4)
        c.location = (0, 0, 0)
bpy.ops.wm.save_as_mainfile(filepath=SPEC["out"], compress=True)
_sr_stage_report.write_stage_report(_SRPath(SPEC["out"]), stage="accessory_anchors", extra={"anchors": len(data["anchors"])})
print("ANCHORS_EXPORTED", len(data["anchors"]))
