"""SINGLE BLENDER WRITER (review scene only): add join-boundary markers and review properties to a BASE-v1 candidate copy.

    blender -b <base_v1_candidate.blend> --python base_v1_scene.py -- <spec.json>
spec: {"out": <blend>, "joins": [{name, center, radius, normal}], "defects": [...], "identity": {...}}
Adds JOIN_<name> ring markers (red, thin, emissive) at the six joins (neck, both upper arms, both ankles, tail root) and scene properties the viewer reads.  The body, armature and every other object are untouched.
"""
import json
import math
import sys

import bpy
import numpy as np
from mathutils import Vector
import sys as _sr_sys
from pathlib import Path as _SRPath
_SR_REPO = _SRPath(__file__).resolve().parents[2]
if str(_SR_REPO) not in _sr_sys.path:
    _sr_sys.path.insert(0, str(_SR_REPO))
from blender_scripts.authoring import stage_report as _sr_stage_report  # noqa: E402

SPEC = json.load(open(sys.argv[sys.argv.index("--") + 1]))
m = bpy.data.materials.new("JOIN_marker_m")
m.use_nodes = True
b = m.node_tree.nodes["Principled BSDF"]
b.inputs["Base Color"].default_value = (1, 0.1, 0.1, 1)
b.inputs["Emission Color"].default_value = (1, 0.1, 0.1, 1)
b.inputs["Emission Strength"].default_value = 1.0
m.diffuse_color = (1, 0.1, 0.1, 1)
for j in SPEC["joins"]:
    n = Vector(j["normal"]).normalized()
    u = n.cross(Vector((0, 1, 0)) if abs(n.y) < 0.9 else Vector((1, 0, 0))).normalized()
    v = n.cross(u).normalized()
    c = Vector(j["center"])
    r = float(j["radius"]) + 0.004
    t = 0.0016
    verts, faces = [], []
    K = 64
    for k in range(K):
        a = 2 * math.pi * k / K
        d = u * math.cos(a) + v * math.sin(a)
        for dr, dn in ((-t, -t), (t, -t), (t, t), (-t, t)):
            verts.append(tuple(c + d * (r + dr) + n * dn))
    for k in range(K):
        k2 = (k + 1) % K
        for i in range(4):
            i2 = (i + 1) % 4
            faces.append((k * 4 + i, k2 * 4 + i, k2 * 4 + i2, k * 4 + i2))
    me = bpy.data.meshes.new("JOIN_" + j["name"])
    me.from_pydata(verts, [], faces)
    me.update()
    ob = bpy.data.objects.new("JOIN_" + j["name"], me)
    ob.data.materials.append(m)
    ob.color = (1, 0.1, 0.1, 1)
    bpy.context.scene.collection.objects.link(ob)
sc = bpy.context.scene
sc["bv1"] = json.dumps({"joins": SPEC["joins"], "defects": SPEC["defects"], "identity": SPEC["identity"]})
bpy.ops.wm.save_as_mainfile(filepath=SPEC["out"])
_sr_stage_report.write_stage_report(_SRPath(SPEC["out"]), stage='base_v1_scene')
print("BASE_SCENE_DONE")
