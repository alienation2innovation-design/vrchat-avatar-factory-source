"""CLOSE-UPS OF NAMED POINTS, at rest, clay and textured, from a declared camera.

    blender --background --python blender_scripts/qa/rim_closeup.py -- \\
        --blend <rigged.blend> --out <dir> --label NAME \\
        --spots "cuff-left-proximal:440,-40,1040;band-left-lower:300,-20,1210" \\
        [--direction 0,-1,0] [--ortho-mm 120] [--res 900] [--passes clay,textured,wire] [--hide Obj,...]

Each spot is a name and a world point in millimetres; the orthographic
camera sits `--direction` away from it (default in front: -Y) with the
declared width. Nothing is posed and nothing is saved back.
"""
from __future__ import annotations

import sys
from pathlib import Path

import bpy
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import arm_deformation_board as board  # noqa: E402


def main():
    a = board._args()
    blend = Path(a["blend"]).resolve()
    out = Path(a["out"]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    label = a.get("label") or blend.stem
    res = int(a.get("res") or 900)
    ortho = float(a.get("ortho-mm") or 120.0) / 1000.0
    direction = Vector([float(x) for x in str(a.get("direction") or "0,-1,0").split(",")]).normalized()
    passes = [p for p in str(a.get("passes") or "clay,textured").split(",") if p]
    spots = []
    for token in str(a["spots"]).split(";"):
        name, xyz = token.split(":")
        spots.append((name, Vector([float(x) / 1000.0 for x in xyz.split(",")])))
    bpy.ops.wm.open_mainfile(filepath=str(blend))
    board._engine(res)
    scene = bpy.context.scene
    for o in list(bpy.data.objects):
        if o.type == "LIGHT":
            o.hide_render = True
    cam_data = bpy.data.cameras.new("af_rim_cam")
    cam_data.type = "ORTHO"
    cam = bpy.data.objects.new("af_rim_cam", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam
    sun_data = bpy.data.lights.new("af_rim_sun", type="SUN")
    sun_data.energy = 3.0
    sun = bpy.data.objects.new("af_rim_sun", sun_data)
    scene.collection.objects.link(sun)
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    for name in [n for n in str(a.get("hide") or "").split(",") if n]:
        if name in bpy.data.objects:
            bpy.data.objects[name].hide_render = True
    clay = board._clay_material()
    originals = {o.name: [s.material for s in o.material_slots] for o in meshes}
    wires = {}

    def set_wire(on):
        for o in meshes:
            if o.hide_render:
                continue
            if on and o.name not in wires:
                o.data.materials.append(board._bone_material())
                mod = o.modifiers.new("af_rim_wire", "WIREFRAME")
                mod.thickness = 0.0006
                mod.use_replace = False
                mod.material_offset = len(o.data.materials) - 1
                wires[o.name] = mod
            elif not on and o.name in wires:
                o.modifiers.remove(wires.pop(o.name))
                o.data.materials.pop(index=len(o.data.materials) - 1)

    def set_clay():
        for o in meshes:
            if not o.data.materials:
                o.data.materials.append(clay)
            for i in range(len(originals[o.name]) or 1):
                o.data.materials[i] = clay

    def restore():
        for o in meshes:
            for i in range(len(originals[o.name])):
                o.data.materials[i] = originals[o.name][i]

    for name, centre in spots:
        location = centre + direction * 1.5
        board._look_at(cam, location, centre)
        cam_data.ortho_scale = ortho
        cam_data.clip_start = 0.01
        cam_data.clip_end = 5.0
        board._look_at(sun, location + Vector((0.0, 0.0, 1.0)), centre)
        for kind in passes:
            set_wire(kind == "wire")
            if kind in ("clay", "wire"):
                set_clay()
            else:
                restore()
            scene.render.filepath = str(out / ("%s__%s__%s.png" % (label, name, kind)))
            bpy.ops.render.render(write_still=True)
        restore()
    print("<<<RIM_CLOSEUP_OK>>>")


if __name__ == "__main__":
    main()
