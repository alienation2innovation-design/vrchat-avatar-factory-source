"""Matched views: "Current z4m" (arm-only display crop, unchanged) beside "Proposed target R5 - NOT APPLIED".  Two panes, the same orthographic camera, scale and lighting.
Joint levels and the limits of the changed span are marked at the left edge of each pane.
ARGS: view=front|back|inner|outer   shade=clay|material   dist=0.62   centre=0.75 (fraction of the elbow-to-wrist span the view is centred on)"""
import blf
from bpy_extras.view3d_utils import location_3d_to_region_2d
from mathutils import Vector, Matrix
NS = globals()
cur, tgt, G = NS["K_CUR"], NS["K_TGT"], NS["K_GEO"]
for key in ("h_draw", "k_draw"):
    if key in STATE:
        try:
            bpy.types.SpaceView3D.draw_handler_remove(STATE[key], "WINDOW")
        except Exception:
            pass
        STATE.pop(key)
for o in bpy.context.scene.objects:
    o.hide_viewport = o.name not in (cur.name, tgt.name)
OFF = Vector((1.5, 0, 0)); cur.matrix_world = Matrix.Identity(4); tgt.matrix_world = Matrix.Translation(OFF)   # display offset of the TARGET object only
w_ = win()
v3 = lambda: sorted([a_ for a_ in w_.screen.areas if a_.type == "VIEW_3D"], key=lambda a_: a_.x)
while len(v3()) < 2:
    a_ = max(v3(), key=lambda x_: x_.width)
    with bpy.context.temp_override(window=w_, area=a_, region=next(r for r in a_.regions if r.type == "WINDOW")):
        bpy.ops.screen.area_split(direction="VERTICAL", factor=0.5)
E, W, a = Vector(G["E"]), Vector(G["W"]), Vector(G["a"])
fwd = Vector((0, -1, 0)); front = (-fwd - a * (-fwd).dot(a)).normalized(); side = a.cross(front)
outer = side if side.x > 0 else -side
TOWARD = {"front": front, "back": -front, "outer": outer, "inner": -outer}
view = str(ARGS.get("view", "front")); shade = str(ARGS.get("shade", "clay"))
dist = float(ARGS.get("dist", 0.62)); centre = E.lerp(W, float(ARGS.get("centre", 0.75)))
for n_, ar in enumerate(v3()[:2]):
    s = ar.spaces.active
    if shade == "clay":
        s.shading.type = "SOLID"; s.shading.light = "MATCAP"; s.shading.color_type = "SINGLE"; s.shading.single_color = (0.8, 0.8, 0.8); s.shading.show_cavity = False
    else:
        s.shading.type = "MATERIAL"; s.shading.use_scene_world = False; s.shading.use_scene_lights = False; s.shading.studiolight_intensity = 0.9
    s.overlay.show_overlays = False; s.show_region_ui = False; s.show_region_toolbar = False; s.show_gizmo = False; s.lens = 60; s.show_region_tool_header = False
    r3 = s.region_3d; r3.view_perspective = "ORTHO"; r3.view_location = centre + (OFF if n_ == 1 else Vector((0, 0, 0)))
    eye = -TOWARD[view]
    cu = (-a - eye * (-a).dot(eye)).normalized(); cx = cu.cross(eye).normalized()
    r3.view_rotation = Matrix((cx, cu, eye)).transposed().to_quaternion(); r3.view_distance = dist; ar.tag_redraw()
STATE["k2"] = {"view": view, "shade": shade, "src": str(NS.get("K_SRC", ""))}
MARKS = ((0.0, "elbow joint"), (0.10, "0.10 changed span starts"), (0.80, "0.80 changed span ends"), (1.0, "wrist joint"))


def draw_k():
    try:
        ar = bpy.context.area; v = v3()[:2]
        if ar not in v:
            return
        i = v.index(ar); f = STATE["k2"]
        reg = next(r for r in ar.regions if r.type == "WINDOW"); r3 = ar.spaces.active.region_3d
        if i == 1:
            lines = [("PROPOSED TARGET R5 - NOT APPLIED", (1, .75, .3, 1), 17), ("separate diagnostic mesh; forearm exterior 0.10-0.80 of the span only; elbow, wrist ring, hand, lengths, rig and textures unchanged", (1, 1, 1, 1), 11)]
        else:
            lines = [("CURRENT z4m - unchanged", (.5, 1, .6, 1), 17), ("arm-only display crop of blend 2039ce4a (positions equal z4m)", (1, 1, 1, 1), 11)]
        lines.append(("left arm, elbow up | view: %s | %s | same orthographic camera, scale and lighting" % (f["view"], "ACTUAL MATERIAL (unchanged)" if f["shade"] == "material" else "PLAIN CLAY (no normal map)"), (.7, .75, .8, 1), 11))
        lines.append((f["src"], (.7, .75, .8, 1), 11))
        y = ar.height - 78
        for text, colr, size in lines:
            blf.size(0, size); blf.color(0, *colr); blf.position(0, 12, y, 0); blf.draw(0, text); y -= size + 7
        for frac, text in MARKS:
            p2 = location_3d_to_region_2d(reg, r3, E.lerp(W, frac) + (OFF if i == 1 else Vector((0, 0, 0))))
            if p2 is not None and 0 < p2.y < ar.height - 40:
                blf.size(0, 11); blf.color(0, 1, 1, .4, 1); blf.position(0, ar.width - 175, p2.y - 4, 0); blf.draw(0, "< " + text)
    except Exception as exc:
        STATE["k_err"] = repr(exc)
        blf.size(0, 12); blf.color(0, 1, 0, 0, 1); blf.position(0, 12, 30, 0); blf.draw(0, STATE["k_err"][:160])


STATE["k_draw"] = bpy.types.SpaceView3D.draw_handler_add(draw_k, (), "WINDOW", "POST_PIXEL")
