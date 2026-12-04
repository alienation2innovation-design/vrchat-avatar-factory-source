"""SYNTHETIC second-avatar fixture: a rigged biped that is NOT Lord Z.

Different stature (1.15 m), proportions (short upper arm, long forearm),
a steeper A-pose, a small bind elbow bend, the OPPOSITE facing (+Y forward,
the avatar's left at -X) and its own mesh name -- so anything the arm
pipeline copied from Lord Z instead of measuring would show. Humanoid bone
names, because the pipeline is humanoid; nothing else is shared.

    blender -b --factory-startup --python tests/blender_fixtures/synthetic_biped_rig.py -- --out <file.blend>

Builds: an armature with the humanoid chain and two digits per hand, and one
mesh `SynthFigure` of capsule tubes along every bone, weighted by distance to
each bone segment with a smooth blend across joints. Not a candidate, never a
product: a test fixture written only where the caller says.
"""
import sys

import bpy
import numpy as np
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
out = argv[argv.index("--out") + 1]

bpy.ops.wm.read_factory_settings(use_empty=True)
arm_data = bpy.data.armatures.new("SynthRig")
arm = bpy.data.objects.new("SynthRig", arm_data)
bpy.context.scene.collection.objects.link(arm)
bpy.context.view_layer.objects.active = arm
bpy.ops.object.mode_set(mode="EDIT")
eb = arm_data.edit_bones

LEFT = -1.0          # the avatar's left is -X (faces +Y)
bones = {}


def bone(name, head, tail, parent=None):
    e = eb.new(name)
    e.head, e.tail = Vector(head), Vector(tail)
    if parent:
        e.parent = eb[parent]
    bones[name] = (np.array(head), np.array(tail))


bone("Hips", (0, 0, 0.60), (0, 0, 0.70))
bone("Spine", (0, 0, 0.70), (0, 0, 0.80), "Hips")
bone("Chest", (0, 0, 0.80), (0, 0, 0.92), "Spine")
bone("Neck", (0, 0, 0.92), (0, 0, 0.98), "Chest")
bone("Head", (0, 0, 0.98), (0, 0, 1.15), "Neck")
drop, bend = np.radians(45), np.radians(12)
for side, s in (("Left", LEFT), ("Right", -LEFT)):
    sh = np.array([s * 0.03, 0.0, 0.90])
    ua = np.array([s * 0.10, 0.0, 0.90])
    el = ua + np.array([s * np.cos(drop), 0.0, -np.sin(drop)]) * 0.17
    fdir = np.array([s * np.cos(drop + bend), np.sin(bend) * 0.5, -np.sin(drop + bend)])
    wr = el + fdir / np.linalg.norm(fdir) * 0.19
    hand_tip = wr + fdir / np.linalg.norm(fdir) * 0.07
    bone(side + "Shoulder", sh, ua, "Chest")
    bone(side + "UpperArm", ua, el, side + "Shoulder")
    bone(side + "LowerArm", el, wr, side + "UpperArm")
    bone(side + "Hand", wr, hand_tip, side + "LowerArm")
    for k, d in enumerate(("Index", "Middle")):
        off = np.array([0.0, 0.012 * (1 - 2 * k), 0.0])
        bone(side + d + "Proximal", hand_tip + off, hand_tip + off + fdir * 0.03, side + "Hand")
    bone(side + "UpperLeg", (s * 0.06, 0, 0.60), (s * 0.06, 0, 0.32), "Hips")
    bone(side + "LowerLeg", (s * 0.06, 0, 0.32), (s * 0.06, 0, 0.05), side + "UpperLeg")
bpy.ops.object.mode_set(mode="OBJECT")

# capsule tubes along each bone, one mesh
verts, faces, owner = [], [], []
RING, RADIUS = 10, {"UpperArm": 0.025, "LowerArm": 0.021, "Hand": 0.017}
for name, (h, t) in bones.items():
    if name.endswith(("Proximal",)):
        continue
    r = next((v for k, v in RADIUS.items() if name.endswith(k)), 0.04)
    ax = (t - h) / np.linalg.norm(t - h)
    a = np.cross(ax, [0, 0, 1.0]) if abs(ax[2]) < 0.9 else np.cross(ax, [1.0, 0, 0])
    a /= np.linalg.norm(a)
    b = np.cross(ax, a)
    n_seg = 8
    base = len(verts)
    for i in range(n_seg + 1):
        c = h + (t - h) * (i / n_seg)
        for j in range(RING):
            th = 2 * np.pi * j / RING
            verts.append(c + r * (np.cos(th) * a + np.sin(th) * b))
            owner.append(name)
    for i in range(n_seg):
        for j in range(RING):
            p = base + i * RING + j
            q = base + i * RING + (j + 1) % RING
            faces.append((p, q, q + RING, p + RING))
me = bpy.data.meshes.new("SynthFigure")
me.from_pydata([tuple(v) for v in verts], [], faces)
ob = bpy.data.objects.new("SynthFigure", me)
bpy.context.scene.collection.objects.link(ob)
ob.parent = arm
mod = ob.modifiers.new("Armature", "ARMATURE")
mod.object = arm

# weights: inverse distance to each bone segment, smooth across joints
P = np.array(verts)
dist = {}
for name, (h, t) in bones.items():
    d = t - h
    s_ = np.clip((P - h) @ d / (d @ d), 0, 1)
    dist[name] = np.linalg.norm(P - (h + np.outer(s_, d)), axis=1)
names = list(bones)
D = np.stack([dist[n] for n in names], axis=1)
W = np.exp(-(D / 0.02) ** 2)
W[D > 0.06] = 0.0
W /= np.maximum(W.sum(axis=1, keepdims=True), 1e-12)
for k, n in enumerate(names):
    vg = ob.vertex_groups.new(name=n)
    for i in np.flatnonzero(W[:, k] > 1e-4):
        vg.add([int(i)], float(W[i, k]), "REPLACE")
bpy.ops.wm.save_as_mainfile(filepath=out)
print("SYNTH_OK", len(verts), len(faces))
