"""SINGLE BLENDER WRITER (diagnostic scene only): add the collision/clearance overlay to a copy of a cuff placement scene.

    blender -b <envelope.blend> --python lordz_cuff_placement_overlay.py -- <spec.json>

spec: {"out": <blend>, "npz": <placement.npz>, "overlay": <overlay-data.json>, "poses": ["wrist_flexion_55", "wrist_ulnar..."], "gap_min_mm": 0.5, "gap_max_mm": 3.5, "bench_dx_m": 0.28}

Adds, all prefixed so the viewer can show or hide them and nothing can be mistaken for the avatar:
  OVERLAY_protected_<class>   the protected hand triangles at rest, one colour per class (palm_heel, dorsal_hand, thumb_root, fingers, wrist_crease)
  OVERLAY_boundary            the protected boundary: the crease sample of each of the 72 sectors (yellow)
  OVERLAY_rim                 the cuff's distal edge in each sector (cyan)
  OVERLAY_gap_red/_orange     sectors whose rest gap is below the minimum (red) or above the maximum (orange)
  OVERLAY_covered_rest        protected samples covered by the cuff at rest (magenta)
  BENCH_<pose>_hand/_cuff/_hits/_covered   posed copies on a bench beside the avatar: the protected hand, the cuff, the cuff faces that intersect it (LIME), covered samples (magenta)
It changes no other object.  Everything is derived from the measurement arrays; nothing is invented.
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
Z = np.load(SPEC["npz"])
OV = json.load(open(SPEC["overlay"]))
CLASSES = ("palm_heel", "dorsal_hand", "thumb_root", "fingers", "wrist_crease")
# one colour per meaning, none shared: protected classes teal / indigo / brown / olive / white; boundary yellow; rim cyan; sector below the minimum RED; above the maximum ORANGE;
# covered samples MAGENTA; exact collision pairs LIME
COL = {"palm_heel": (0.0, 0.65, 0.55), "dorsal_hand": (0.30, 0.15, 0.80), "thumb_root": (0.60, 0.35, 0.10), "fingers": (0.40, 0.45, 0.20), "wrist_crease": (1.0, 1.0, 1.0)}
HIT = (0.6, 1.0, 0.0)
MM = 0.001


def material(name, color, emit=1.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Emission Color"].default_value = (*color, 1)
    b.inputs["Emission Strength"].default_value = emit
    m.diffuse_color = (*color, 1)
    return m


def obj_from(name, V, F, color, offset=(0, 0, 0), emit=1.0):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple((np.array(v) * MM + np.array(offset))) for v in V], [], [tuple(f) for f in F])
    me.update()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    ob.data.materials.append(material(name + "_m", color, emit))
    ob.color = (*color, 1)
    for p in me.polygons:
        p.use_smooth = False
    return ob


def markers(name, pts, size, color, offset=(0, 0, 0)):
    pts = [p for p in pts if p is not None]
    if not pts:
        return None
    V, F = [], []
    h = size / 2.0
    for p in pts:
        b = len(V)
        for dx in (-h, h):
            for dy in (-h, h):
                for dz in (-h, h):
                    V.append((p[0] + dx, p[1] + dy, p[2] + dz))
        F += [(b, b + 1, b + 3, b + 2), (b + 4, b + 6, b + 7, b + 5), (b, b + 4, b + 5, b + 1), (b + 2, b + 3, b + 7, b + 6), (b, b + 2, b + 6, b + 4), (b + 1, b + 5, b + 7, b + 3)]
    return obj_from(name, V, F, color, offset)


def outward_offset(V, F, mm):
    n = np.zeros_like(V)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    fn = np.cross(b - a, c - a)
    for i in range(3):
        np.add.at(n, F[:, i], fn)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    return V + n * mm


def label(name, text, loc, size=0.014, color=(1, 1, 1)):
    cu = bpy.data.curves.new(name, "FONT")
    cu.body = text
    cu.size = size
    cu.align_x = "CENTER"
    ob = bpy.data.objects.new(name, cu)
    ob.location = loc
    ob.rotation_euler = (math.radians(90), 0, 0)
    cu.materials.append(material(name + "_m", color))
    bpy.context.scene.collection.objects.link(ob)


tri, tcls = Z["tri"], Z["tri_class"]
Vrest = Z["V__rest"].astype(float)
prot = tcls > 0
for i, n in enumerate(CLASSES):
    m = tcls == i + 1
    if not m.any():
        continue
    used = np.unique(tri[m])
    remap = -np.ones(len(Vrest), int)
    remap[used] = np.arange(len(used))
    Fm = remap[tri[m]]
    Vm = outward_offset(Vrest[used], Fm, 0.35)
    obj_from(f"OVERLAY_protected_{n}", Vm, Fm, COL[n], emit=0.6)
rest = OV["rest"]
markers("OVERLAY_boundary", [None if p is None else np.array(p) * MM for p in rest["sector_crease_pts"]], 0.0018, (1.0, 0.95, 0.1))
if OV.get("crease_visual_pts"):
    markers("OVERLAY_crease_visual", [None if p is None else np.array(p) * MM for p in OV["crease_visual_pts"]], 0.0022, (0.55, 0.85, 1.0))
markers("OVERLAY_rim", [None if p is None else np.array(p) * MM for p in rest["sector_rim_pts"]], 0.0018, (0.1, 0.95, 0.95))
gmin, gmax = SPEC["gap_min_mm"], SPEC["gap_max_mm"]
gaps = rest["sector_gap_mm"]
red = [np.array(rest["sector_rim_pts"][i]) * MM for i, g in enumerate(gaps) if g is not None and g < gmin and rest["sector_rim_pts"][i]]
orange = [np.array(rest["sector_rim_pts"][i]) * MM for i, g in enumerate(gaps) if g is not None and g > gmax and rest["sector_rim_pts"][i]]
markers("OVERLAY_gap_red", red, 0.0042, (1.0, 0.1, 0.1))
markers("OVERLAY_gap_orange", orange, 0.0042, (1.0, 0.55, 0.05))
markers("OVERLAY_covered_rest", [np.array(p) * MM for p in rest["covered_points"]], 0.0025, (1.0, 0.1, 1.0))
# pose benches
for k, pose in enumerate(SPEC["poses"]):
    off = (SPEC["bench_dx_m"] * (k + 1), 0.0, 0.0)
    Vp = Z[f"V__{pose}"].astype(float)
    Vc, Fc = Z[f"cuffV__{pose}"].astype(float), Z[f"cuffF__{pose}"]
    hand = prot
    used = np.unique(tri[hand])
    remap = -np.ones(len(Vp), int)
    remap[used] = np.arange(len(used))
    obj_from(f"BENCH_{pose}_hand", Vp[used], remap[tri[hand]], (0.72, 0.62, 0.78), off, emit=0.15)
    obj_from(f"BENCH_{pose}_cuff", Vc, Fc, (0.30, 0.52, 0.95), off, emit=0.15)
    pairs = Z[f"pairs__{pose}"]
    hit_faces = np.unique(pairs[:, 0]) if len(pairs) else np.array([], int)
    if len(hit_faces):
        ud = np.unique(Fc[hit_faces])
        rm = -np.ones(len(Vc), int)
        rm[ud] = np.arange(len(ud))
        obj_from(f"BENCH_{pose}_hits", Vc[ud], rm[Fc[hit_faces]], HIT, off)
    markers(f"BENCH_{pose}_covered", [np.array(p) * MM for p in OV[pose]["covered_points"]], 0.0025, (1.0, 0.1, 1.0), off)
    label(f"LABEL_BENCH_{pose}", f"{pose.upper()}: {len(pairs)} BVH pairs, {len(OV[pose]['covered_points'])} covered samples", (0.5 + off[0], -0.1, 1.12))
for i, line in enumerate(SPEC.get("summary_lines", [])):
    label(f"LABEL_BENCH_summary_{i}", line, (0.55, -0.16, 1.20 - 0.022 * i), 0.012, (1.0, 1.0, 0.6))
bpy.ops.wm.save_as_mainfile(filepath=SPEC["out"])
_sr_stage_report.write_stage_report(_SRPath(SPEC["out"]), stage='lordz_cuff_placement_overlay')
print("OVERLAY_DONE")
