"""SINGLE BLENDER WRITER (diagnostic scene only): the approved hand with wrist-boundary calibration markers and NO cuff.

    blender -b <scene.blend> --python lordz_wrist_boundary_overlay.py -- <spec.json>

spec: {"out": <blend>, "layers": {name: [point_mm|null]*72}, "center_mm": [x,y,z], "palm_normal": [x,y,z], "side": "Left", "summary_lines": [...]}
Removes every cuff/envelope/overlay/bench object of the source scene (nothing is kept that is not the approved body), then adds, all prefixed WB_ so the viewer can show or hide them:
  WB_seed            rig-weight seed (Hand-bone weight 0.25 crossing)                 YELLOW
  WB_profile         radius-profile candidate (neck and curvature agree)              ORANGE
  WB_flare           radial-flare candidate (normal turns off the forearm baseline)   SKY BLUE
  WB_consensus       resolved (profile+weight or flare+weight; never profile+flare)  GREEN (large)
  WB_visible         visible-crease estimate (profile and flare agree)                MAGENTA
  WB_joint_plane     the wrist joint plane (station 0)                                GREY
  WB_palm_edge       proximal edge of the palm-heel class                             TEAL
  WB_thumb_edge      proximal edge of the thumb-root class                            BROWN
  WB_unresolved      sectors with too little evidence: marked at the joint plane      RED (tall); never interpolated
It changes no other object.  Everything is derived from the measurement; nothing is invented.
"""
import json
import math
import sys

import bpy
import numpy as np
import sys as _sr_sys
from pathlib import Path as _SRPath
_SR_REPO = _SRPath(__file__).resolve().parents[2]
if str(_SR_REPO) not in _sr_sys.path:
    _sr_sys.path.insert(0, str(_SR_REPO))
from blender_scripts.authoring import stage_report as _sr_stage_report  # noqa: E402

SPEC = json.load(open(sys.argv[sys.argv.index("--") + 1]))
MM = 0.001
COL = {"seed": (1.0, 0.95, 0.1), "profile": (1.0, 0.55, 0.05), "flare": (0.35, 0.8, 1.0), "consensus": (0.1, 0.9, 0.2), "visible": (1.0, 0.1, 1.0),
       "joint_plane": (0.7, 0.7, 0.75), "palm_heel_edge": (0.0, 0.65, 0.55), "thumb_root_edge": (0.6, 0.35, 0.1), "unresolved": (1.0, 0.1, 0.1)}
SIZE = {"seed": 0.0022, "profile": 0.0020, "flare": 0.0020, "consensus": 0.0034, "visible": 0.0030, "joint_plane": 0.0014, "palm_heel_edge": 0.0020, "thumb_root_edge": 0.0020, "unresolved": 0.0030}
NAME = {"seed": "WB_seed", "profile": "WB_profile", "flare": "WB_flare", "consensus": "WB_consensus", "visible": "WB_visible", "joint_plane": "WB_joint_plane",
        "palm_heel_edge": "WB_palm_edge", "thumb_root_edge": "WB_thumb_edge", "unresolved": "WB_unresolved"}

for o in list(bpy.data.objects):
    if o.name.startswith(("Cuff_", "OVERLAY_", "BENCH_", "LABEL_", "NEGCTRL_", "TARGET_", "Garment_")):
        bpy.data.objects.remove(o, do_unlink=True)


def material(name, color):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Emission Color"].default_value = (*color, 1)
    b.inputs["Emission Strength"].default_value = 1.0
    m.diffuse_color = (*color, 1)
    return m


def obj_from(name, V, F, color):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in V], [], [tuple(f) for f in F])
    me.update()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    ob.data.materials.append(material(name + "_m", color))
    ob.color = (*color, 1)
    for p in me.polygons:
        p.use_smooth = False
    return ob


def markers(name, pts, size, color, tall=False):
    pts = [p for p in pts if p is not None]
    if not pts:
        return None
    V, F = [], []
    h = size / 2.0
    hz = size * (1.6 if tall else 1.0) / 2.0
    for p in pts:
        b = len(V)
        for dx in (-h, h):
            for dy in (-h, h):
                for dz in (-hz, hz):
                    V.append((p[0] + dx, p[1] + dy, p[2] + dz))
        F += [(b, b + 1, b + 3, b + 2), (b + 4, b + 6, b + 7, b + 5), (b, b + 4, b + 5, b + 1), (b + 2, b + 3, b + 7, b + 6), (b, b + 2, b + 6, b + 4), (b + 1, b + 5, b + 7, b + 3)]
    return obj_from(name, V, F, color)


counts = {}
for key, pts in SPEC["layers"].items():
    arr = [None if p is None else np.array(p) * MM for p in pts]
    counts[key] = sum(p is not None for p in arr)
    markers(NAME[key], arr, SIZE[key], COL[key], tall=(key == "unresolved"))
bpy.context.scene["wb_center_m"] = [c * MM for c in SPEC["center_mm"]]
bpy.context.scene["wb_palm_normal"] = SPEC["palm_dir"]
bpy.context.scene["wb_radial"] = SPEC["radial_dir"]
bpy.context.scene["wb_side"] = SPEC["side"]
bpy.context.scene["wb_counts"] = json.dumps(counts)
bpy.context.scene["wb_summary"] = json.dumps(SPEC.get("summary_lines", []))
bpy.ops.wm.save_as_mainfile(filepath=SPEC["out"])
_sr_stage_report.write_stage_report(_SRPath(SPEC["out"]), stage='lordz_wrist_boundary_overlay')
print("WB_OVERLAY_DONE", counts)
