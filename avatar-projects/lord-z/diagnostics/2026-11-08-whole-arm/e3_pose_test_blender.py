"""Blender side of the E3 one posed-target test (DIAGNOSTIC, interactive, visible).  Run by:
    blender.exe --factory-startup --window-geometry 30 40 1860 1000 --python e3_pose_test_blender.py -- <pose-test dir>
Builds two copies of the z4m snapshot at L_lat_e60 (Unity BakeMesh: body + garments): UNCHANGED (left view) and WORKING TARGET (right view, target as a shape key over the unchanged pose), an identity banner in
every 3D view, and a file-command poller (<dir>/cmd/*.json -> *.done) so the Lead can change views, show regions, load a target and take real window screenshots while the window stays open.
Writes only inside <dir>.  No export operator is ever called.
"""
import json
import sys
import traceback
from pathlib import Path

import blf
import bpy
import numpy as np
from mathutils import Vector

D = Path(sys.argv[sys.argv.index("--") + 1])
S = np.load(D / "scene.npz")
IDENT = json.loads((D / "identity.json").read_text(encoding="utf-8"))
OFF = {"UNCHANGED": Vector((0, 0, 0)), "WORKING": Vector((1.8, 0, 0))}
PURPLE, GOLD = (0.62, 0.52, 0.80, 1), (0.85, 0.62, 0.12, 1)
REG = {3: (1.0, 0.45, 0.05, 1), 2: (1.0, 0.9, 0.2, 1), 1: (0.1, 0.8, 0.9, 1), 4: (0.9, 0.1, 0.15, 1), 5: (0.2, 0.75, 0.3, 1)}
STATE = {"target": "none (identical to unchanged)", "regions": False, "view": "back34", "wait": 0}
VIEWS = {  # eye offset direction from the look-at point, look-at ('joint' or 'body'), distance
    "back34": ((0.45, 1.0, 0.15), "joint", 0.62), "back_low": ((0.35, 0.8, -0.75), "joint", 0.62), "under": ((0.55, -0.25, -1.0), "joint", 0.62), "front34": ((0.45, -1.0, 0.15), "joint", 0.62),
    "armband": ((1.0, 0.55, -0.35), "joint", 0.55), "assembled_back": ((0.0, 1.0, 0.1), "body", 2.7), "assembled_front": ((0.0, -1.0, 0.1), "body", 2.7), "assembled_under": ((0.4, -0.5, -1.0), "body", 2.4)}


def mesh_obj(name, co, tri, color, off):
    me = bpy.data.meshes.new(name)
    me.from_pydata(co.tolist(), [], tri.tolist())
    me.update()
    ob = bpy.data.objects.new(name, me)
    ob.location = off
    bpy.context.scene.collection.objects.link(ob)
    a = me.color_attributes.new("plain", "FLOAT_COLOR", "POINT")
    a.data.foreach_set("color", np.tile(np.array(color, dtype=np.float32), len(co)))
    me.color_attributes.active_color = a
    return ob


def build():
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    objs = {}
    for tag, off in OFF.items():
        objs[tag + "_body"] = mesh_obj("%s_body_DIAGNOSTIC" % tag, S["body_co"], S["body_tri"], PURPLE, off)
        objs[tag + "_garm"] = mesh_obj("%s_garments_DIAGNOSTIC" % tag, S["garm_co"], S["garm_tri"], GOLD, off)
    for tag in OFF:
        me = objs[tag + "_body"].data
        col = np.tile(np.array(PURPLE, dtype=np.float32), (len(S["region"]), 1))
        for code, c in REG.items():
            col[S["region"] == code] = c
        me.color_attributes.new("regions", "FLOAT_COLOR", "POINT").data.foreach_set("color", col.ravel())
        me.color_attributes.active_color = me.color_attributes["plain"]
    w = objs["WORKING_body"]
    w.shape_key_add(name="Basis (z4m at L_lat_e60, unchanged)")
    k = w.shape_key_add(name="E3_TARGET_L_lat60")
    k.value = 0.0
    bpy.context.scene["af_identity"] = json.dumps(IDENT)
    bpy.context.scene["af_label"] = "DIAGNOSTIC - not a candidate - no export"
    return objs


def areas():
    win = bpy.context.window_manager.windows[0]
    return win, sorted([a for a in win.screen.areas if a.type == "VIEW_3D"], key=lambda a: a.x)


def setup_ui():
    win, v3 = areas()
    if len(v3) == 1:
        a = v3[0]
        with bpy.context.temp_override(window=win, area=a, region=next(r for r in a.regions if r.type == "WINDOW")):
            bpy.ops.screen.area_split(direction="VERTICAL", factor=0.5)
    win, v3 = areas()
    for a in v3:
        sp = a.spaces.active
        sp.shading.type = "SOLID"; sp.shading.color_type = "VERTEX"; sp.shading.light = "STUDIO"
        sp.shading.show_cavity = True; sp.shading.cavity_type = "BOTH"; sp.shading.show_object_outline = False
        sp.overlay.show_floor = False; sp.overlay.show_axis_x = False; sp.overlay.show_axis_y = False; sp.overlay.show_cursor = False
        sp.show_region_ui = False; sp.show_region_toolbar = False; sp.show_gizmo_navigate = False
        sp.lens = 60
    set_view(STATE["view"])


def set_view(name):
    STATE["view"] = name
    eye, at, dist = VIEWS[name]
    d = -Vector(eye).normalized()
    win, v3 = areas()
    for a, tag in zip(v3, ("UNCHANGED", "WORKING")):
        r3 = a.spaces.active.region_3d
        tgt = (Vector(S["joint"].tolist()) if at == "joint" else Vector((0, 0, 0.95))) + OFF[tag]
        r3.view_perspective = "PERSP"
        r3.view_location = tgt; r3.view_rotation = d.to_track_quat("-Z", "Z"); r3.view_distance = dist
        a.tag_redraw()


def set_regions(on, garments="solid"):
    STATE["regions"] = bool(on)
    for tag in OFF:
        me = bpy.data.objects["%s_body_DIAGNOSTIC" % tag].data
        me.color_attributes.active_color = me.color_attributes["regions" if on else "plain"]
        g = bpy.data.objects["%s_garments_DIAGNOSTIC" % tag]
        g.display_type = "WIRE" if garments == "wire" else "TEXTURED"
        g.hide_set(garments == "hidden")
        me.update()


def load_target(path, label, value=1.0):
    w = bpy.data.objects["WORKING_body_DIAGNOSTIC"]
    co = np.load(path).astype(np.float32)
    assert co.shape == (len(w.data.vertices), 3)
    k = w.data.shape_keys.key_blocks["E3_TARGET_L_lat60"]
    k.data.foreach_set("co", co.ravel())
    k.value = value
    w.data.update()
    STATE["target"] = label


def draw():
    try:
        a = bpy.context.area
        win, v3 = areas()
        if a not in v3:
            return
        tag = "UNCHANGED  (z4m as built: Unity BakeMesh)" if a == v3[0] else "WORKING TARGET: %s" % STATE["target"]
        lines = [("DIAGNOSTIC - Blender pose test - NOT a candidate, NOT Unity/VRChat verification", (1.0, 0.35, 0.2, 1), 17),
                 ("%s   fbx %s   pose %s (capture %s)" % (IDENT["candidate"], IDENT["fbx_sha256"][:16], IDENT["pose"], IDENT["capture"]), (1, 1, 1, 1), 14),
                 (tag + "    view: " + STATE["view"], (1.0, 0.9, 0.3, 1), 16)]
        if STATE["regions"]:
            lines += [("ORANGE editable web core   YELLOW editable falloff (2 rings)   CYAN fixed boundary", (1, 1, 1, 1), 13),
                      ("RED fixed: skin beneath the armband   GREEN fixed: upper-arm skin   PURPLE fixed: everything else", (1, 1, 1, 1), 13)]
        y = a.height - 30
        for text, col, size in lines:
            blf.size(0, size); blf.color(0, *col); blf.position(0, 14, y, 0); blf.draw(0, text); y -= size + 8
    except Exception:
        pass


def shot(path):
    win, _ = areas()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with bpy.context.temp_override(window=win, screen=win.screen):
        bpy.ops.screen.screenshot(filepath=str(path))


def run_cmd(c):
    op = c["op"]
    if op == "view":
        set_view(c["name"])
    elif op == "regions":
        set_regions(c["on"], c.get("garments", "solid"))
    elif op == "target":
        load_target(c["file"], c["label"], c.get("value", 1.0))
    elif op == "value":
        bpy.data.objects["WORKING_body_DIAGNOSTIC"].data.shape_keys.key_blocks["E3_TARGET_L_lat60"].value = c["value"]
    elif op == "shot":
        shot(c["path"])
    elif op == "save":
        bpy.ops.wm.save_as_mainfile(filepath=str(D / "lord-z-ship-z4m_DIAGNOSTIC_L_lat60_pose_test.blend"), check_existing=False)
    else:
        raise ValueError(op)
    for a in areas()[1]:
        a.tag_redraw()


def poll():
    try:
        if STATE["wait"] > 0:
            STATE["wait"] -= 1
            return 0.4
        cd = D / "cmd"
        cd.mkdir(exist_ok=True)
        todo = sorted(p for p in cd.glob("*.json") if not p.with_suffix(".done").exists())
        if todo:
            p = todo[0]
            try:
                run_cmd(json.loads(p.read_text(encoding="utf-8")))
                p.with_suffix(".done").write_text("ok", encoding="utf-8")
            except Exception:
                p.with_suffix(".done").write_text("ERROR\n" + traceback.format_exc(), encoding="utf-8")
            STATE["wait"] = 2  # let the viewport redraw before the next command (a screenshot must see the change)
    except Exception:
        traceback.print_exc()
    return 0.4


def start():
    try:
        build(); setup_ui()
        bpy.types.SpaceView3D.draw_handler_add(draw, (), "WINDOW", "POST_PIXEL")
        (D / "READY").write_text("ready", encoding="utf-8")
        bpy.app.timers.register(poll, first_interval=1.0, persistent=True)
    except Exception:
        (D / "READY").write_text("ERROR\n" + traceback.format_exc(), encoding="utf-8")
    return None


bpy.app.timers.register(start, first_interval=1.5)
