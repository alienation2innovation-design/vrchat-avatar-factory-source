"""The COMPLETE bracer-wrist-hand assembly, both sides, in the neutral pose:
front, side and oblique, clay and textured, plus full-character context.

Gary asked (2026-09-27) for "matched front, side and oblique views of both
complete bracer-wrist-hand assemblies, clay and textured, with readable
lighting and full-character context". The region boards frame a wrist or a
hand; this frames the whole assembly, from above the bracer to the fingertips,
from cameras that can be written out and re-used, so every candidate and the
reference are shot the same way.

Cameras (orthographic), per side, around the assembly's own box (from 140 mm
above the Hand bone head to 200 mm below it, along LowerArm -> Hand):
front = from the character's front (-Y), side = from outside (+X Left, -X
Right), oblique = between them and 20 deg above. Context: front and 3/4 of the
whole character. Clay: Workbench studio light, one grey. Textured: EEVEE
through the materials the avatar ships, a fixed key/fill/rim rig, +1.5 EV.

    blender -b --factory-startup --python blender_scripts/qa/wrist_assembly_board.py -- \
        --subject <blend> --out <dir> [--cameras <cameras.json>] [--res 1100]

Read-only: it never saves a .blend. It approves nothing.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

REACH = (-0.140, 0.200)


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    return {argv[i].lstrip("-").replace("-", "_"): argv[i + 1] for i in range(0, len(argv) - 1, 2)}


def _unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


def compute_cameras(body, rig):
    me = body.data
    M = np.array(body.matrix_world)
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
    R = np.array(rig.matrix_world)
    head = {b.name: R[:3, :3] @ np.array(b.head_local) + R[:3, 3] for b in rig.data.bones}
    cams = {}
    for side, out_x in (("Left", 1.0), ("Right", -1.0)):
        h, la = head[side + "Hand"], head[side + "LowerArm"]
        ax = _unit(h - la)
        rel = co - h
        st = rel @ ax
        rad = np.linalg.norm(rel - np.outer(st, ax), axis=1)
        seg = co[(st > REACH[0]) & (st < REACH[1]) & (rad < 0.12)]
        centre = (seg.min(0) + seg.max(0)) / 2.0
        span = float(np.linalg.norm(seg.max(0) - seg.min(0)))
        dirs = {"front": _unit([0, -1, 0]), "side": _unit([out_x, 0, 0]),
                "oblique": _unit([out_x * math.sin(math.radians(45)), -math.cos(math.radians(45)),
                                  math.tan(math.radians(20))])}
        for view, d in dirs.items():
            cams["%s_%s" % (side.lower(), view)] = {"target": centre.tolist(), "direction": d.tolist(),
                                                     "ortho_scale": span * 1.08}
    # BOTH HANDS TOGETHER: one front view framing the two assemblies at once,
    # so the two sides are judged side by side under the same light
    boxes = []
    for side in ("Left", "Right"):
        h, la = head[side + "Hand"], head[side + "LowerArm"]
        ax = _unit(h - la)
        rel = co - h
        st = rel @ ax
        rad = np.linalg.norm(rel - np.outer(st, ax), axis=1)
        boxes.append(co[(st > REACH[0]) & (st < REACH[1]) & (rad < 0.12)])
    both = np.vstack(boxes)
    cams["hands_pair_front"] = {"target": ((both.min(0) + both.max(0)) / 2.0).tolist(), "direction": [0, -1, 0],
                                "ortho_scale": float(np.ptp(both[:, 0])) * 1.08}
    allp = co
    c = (allp.min(0) + allp.max(0)) / 2.0
    h_ = float(allp.max(0)[2] - allp.min(0)[2])
    cams["context_front"] = {"target": c.tolist(), "direction": [0, -1, 0], "ortho_scale": h_ * 1.1}
    cams["context_oblique"] = {"target": c.tolist(), "direction": _unit([0.6, -0.8, 0.1]).tolist(),
                               "ortho_scale": h_ * 1.1}
    return cams


def main() -> int:
    import bpy
    from mathutils import Vector
    a = _args()
    subject = Path(a["subject"]).resolve()
    out = Path(a["out"]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    res = int(a.get("res", 1100))
    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)
    for o in bpy.data.objects:
        if o.type == "ARMATURE":
            o.hide_render = True
    if a.get("cameras"):
        # a SOURCE (a Meshy model carried into the body frame) has no rig: it
        # is shot from the cameras another subject defined
        cams = json.loads(Path(a["cameras"]).read_text(encoding="utf-8"))["cameras"]
    else:
        body = bpy.data.objects[a.get("mesh", "Beeruz_Body")]
        rig = next(o for o in bpy.data.objects if o.type == "ARMATURE")
        cams = compute_cameras(body, rig)
    scene = bpy.context.scene
    scene.render.resolution_x = scene.render.resolution_y = res
    cam_data = bpy.data.cameras.new("assembly_cam")
    cam_data.type = "ORTHO"
    cam = bpy.data.objects.new("assembly_cam", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam
    # lights for the textured pass: key, fill, rim, fixed in world space
    lights = []
    for name, loc, energy in (("key", (1.5, -2.5, 2.8), 4.0), ("fill", (-2.5, -1.5, 1.6), 1.6),
                              ("rim", (0.0, 3.0, 2.5), 2.5)):
        ld = bpy.data.lights.new(name, "SUN")
        ld.energy = energy
        lo = bpy.data.objects.new(name, ld)
        lo.location = loc
        lo.rotation_euler = (Vector((0, 0, 1.0)) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        scene.collection.objects.link(lo)
        lights.append(lo)
    world = scene.world or bpy.data.worlds.new("w")
    scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (0.22, 0.22, 0.24, 1.0)
    world.node_tree.nodes["Background"].inputs[1].default_value = 0.6
    written = {}
    for key, c in cams.items():
        t = Vector(c["target"])
        d = Vector(c["direction"])
        cam.location = t + d * 5.0
        cam.rotation_euler = (t - cam.location).to_track_quat("-Z", "Y").to_euler()
        cam_data.ortho_scale = c["ortho_scale"]
        for treatment in ("clay", "textured"):
            if treatment == "clay":
                scene.render.engine = "BLENDER_WORKBENCH"
                scene.display.shading.light = "STUDIO"
                scene.display.shading.color_type = "SINGLE"
                scene.display.shading.single_color = (0.72, 0.72, 0.72)
                scene.view_settings.exposure = 0.0
            else:
                scene.render.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in {
                    e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items} \
                    else "BLENDER_EEVEE"
                scene.view_settings.exposure = 1.5
            path = out / ("%s_%s.png" % (key, treatment))
            scene.render.filepath = str(path)
            bpy.ops.render.render(write_still=True)
            if not path.is_file():
                raise SystemExit("render did not land at %s" % path)
            written["%s_%s" % (key, treatment)] = path.as_posix()
    (out / "cameras.json").write_text(json.dumps({"cameras": cams}, indent=1) + "\n", encoding="utf-8")
    (out / "board.json").write_text(json.dumps({
        "schema": "af-wrist-assembly-board/1", "subject": subject.as_posix(), "images": written,
        "lighting": "clay: Workbench studio, grey 0.72; textured: EEVEE, key/fill/rim suns fixed in world, +1.5 EV",
        "approves": "nothing -- appearance is Gary's"}, indent=1) + "\n", encoding="utf-8")
    print("<<<ASSEMBLY_BOARD_OK>>>")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
