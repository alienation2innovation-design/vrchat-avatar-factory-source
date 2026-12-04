"""Boards for a rig: bones drawn over the mesh, and posed comparisons.

Blender in --background draws neither a wireframe nor an armature, so
both are projected through the same orthographic camera the shaded pass
uses and rasterised with numpy. The retopology milestone learned the
hard way that Blender's image rows run BOTTOM-UP, so screen Y is not
inverted here; inverting it drew a whole second ghost figure upside
down over the first.
"""
from __future__ import annotations

from pathlib import Path

import bpy
import numpy as np

from blender_scripts.authoring.lb_retopo import boards

load_png = boards.load_png
save_png = boards.save_png
grid = boards.grid
append_objects = boards.append_objects
set_visible = boards.set_visible


def project_points(world, cam_matrix, extent, px):
    view = np.array(cam_matrix.inverted(), dtype=np.float64)
    cam = np.asarray(world) @ view[:3, :3].T + view[:3, 3]
    half = extent / 2.0
    sx = (cam[:, 0] / half * 0.5 + 0.5) * px
    sy = (cam[:, 1] / half * 0.5 + 0.5) * px
    return np.stack([sx, sy], axis=1)


def draw_segments(canvas, screen, pairs, colour, alpha=0.9, samples=48,
                  thickness=1):
    px = canvas.shape[0]
    if not len(pairs):
        return canvas
    a = screen[pairs[:, 0]]
    b = screen[pairs[:, 1]]
    t = np.linspace(0.0, 1.0, samples)[None, :, None]
    points = a[:, None, :] * (1 - t) + b[:, None, :] * t
    xs = points[:, :, 0].reshape(-1)
    ys = points[:, :, 1].reshape(-1)
    for dx in range(-thickness, thickness + 1):
        for dy in range(-thickness, thickness + 1):
            ix = np.clip((xs + dx).astype(np.int32), 0, px - 1)
            iy = np.clip((ys + dy).astype(np.int32), 0, px - 1)
            for channel in range(3):
                layer = canvas[:, :, channel]
                layer[iy, ix] = (layer[iy, ix] * (1 - alpha)
                                 + colour[channel] * alpha)
    return canvas


def bone_overlay(shaded, rig, cam, extent, px, *, colour=(1.0, 0.35, 0.1),
                 joint_colour=(0.2, 1.0, 1.0)):
    """Draw the armature's bones and joints over a shaded render."""
    matrix = rig.matrix_world
    heads, tails = [], []
    for bone in rig.data.bones:
        heads.append(matrix @ bone.head_local)
        tails.append(matrix @ bone.tail_local)
    if not heads:
        return shaded
    world = np.array([[v.x, v.y, v.z] for v in heads + tails])
    screen = project_points(world, cam.matrix_world, extent, px)
    count = len(heads)
    pairs = np.stack([np.arange(count), np.arange(count) + count], axis=1)

    out = shaded.copy()
    draw_segments(out, screen, pairs, colour, alpha=0.95, thickness=1)
    joints = np.clip(screen[:count].astype(np.int32), 0, px - 1)
    for dx in (-2, -1, 0, 1, 2):
        for dy in (-2, -1, 0, 1, 2):
            if dx * dx + dy * dy > 5:
                continue
            ix = np.clip(joints[:, 0] + dx, 0, px - 1)
            iy = np.clip(joints[:, 1] + dy, 0, px - 1)
            for channel in range(3):
                out[iy, ix, channel] = joint_colour[channel]
    return out


def weight_colour(shell, bone_names, palette):
    """A vertex colour showing which bone owns each vertex."""
    mesh = shell.data
    lookup = {group.name: group.index for group in shell.vertex_groups}
    colours = np.zeros((len(mesh.vertices), 3), dtype=np.float64)
    for index, vertex in enumerate(mesh.vertices):
        best, best_weight = None, 0.0
        for element in vertex.groups:
            name = shell.vertex_groups[element.group].name
            if element.weight > best_weight:
                best, best_weight = name, element.weight
        if best is not None:
            colours[index] = palette.get(best, (0.5, 0.5, 0.5))
    return colours


def set_colour_attribute(obj, name, rgb):
    from blender_scripts.authoring.lb_retopo import common as retopo
    retopo.set_colour_attribute(obj, name, rgb)


def flat_attribute_material(obj, attribute="lb_weightcolour"):
    material = bpy.data.materials.new(f"lb_flat_{attribute}")
    material.use_nodes = True
    tree = material.node_tree
    tree.nodes.clear()
    node = tree.nodes.new("ShaderNodeAttribute")
    node.attribute_name = attribute
    emission = tree.nodes.new("ShaderNodeEmission")
    output = tree.nodes.new("ShaderNodeOutputMaterial")
    tree.links.new(node.outputs["Color"], emission.inputs["Color"])
    tree.links.new(emission.outputs["Emission"], output.inputs["Surface"])
    obj.data.materials.clear()
    obj.data.materials.append(material)
    return material


#: Deformation checkpoints. Each is (label, {bone: (axis, degrees)}).
#: Angles are deliberately large -- a weight fault that only shows at
#: 90 degrees is still a weight fault, and a rig review that only ever
#: sees gentle poses passes rigs that tear in game.
POSES = (
    ("rest", {}),
    ("tpose", {"LeftUpperArm": ("Y", 47.0), "RightUpperArm": ("Y", -47.0)}),
    ("shoulder_raise", {"LeftUpperArm": ("Y", 90.0),
                        "RightUpperArm": ("Y", -90.0)}),
    ("elbow_bend", {"LeftLowerArm": ("Z", 95.0),
                    "RightLowerArm": ("Z", -95.0)}),
    ("wrist_bend", {"LeftHand": ("Z", 55.0), "RightHand": ("Z", -55.0)}),
    ("fist", {}),
    ("hip_flex", {"LeftUpperLeg": ("X", -85.0),
                  "RightUpperLeg": ("X", -85.0)}),
    ("knee_bend", {"LeftLowerLeg": ("X", 100.0),
                   "RightLowerLeg": ("X", 100.0)}),
    ("ankle_flex", {"LeftFoot": ("X", -35.0), "RightFoot": ("X", -35.0)}),
    ("neck_turn", {"Neck": ("Z", 38.0), "Head": ("Z", 38.0)}),
    ("head_tilt", {"Head": ("X", -30.0)}),
    ("jaw_open", {"Jaw": ("X", 22.0)}),
    ("eyes_look", {"LeftEye": ("Z", 25.0), "RightEye": ("Z", 25.0)}),
    ("tail_sway", {}),
    ("ear_tilt", {"LeftEar1": ("Y", 30.0), "RightEar1": ("Y", -30.0)}),
)

#: Poses that are a chain rather than a single rotation.
CHAIN_POSES = {
    "fist": ([(f"{side}{slot}{segment}", "Z",
               -70.0 if side == "Left" else 70.0)
              for side in ("Left", "Right")
              for slot in ("Index", "Middle", "Little")
              for segment in ("Proximal", "Intermediate", "Distal")]),
    "tail_sway": ([(f"Tail{i}", "X", 16.0) for i in range(1, 7)]),
}
