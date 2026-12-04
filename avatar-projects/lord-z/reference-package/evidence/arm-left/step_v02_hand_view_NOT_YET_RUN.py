"""Matched views in the CHECKED frame (factory/qa/limb_view_frame.py): the unchanged original beside the separate candidate when one exists (two panes, the same orthographic
camera, scale and lighting), otherwise the original alone.  The camera stands where the view name says and the image is never mirrored.
v02 adds hand=palm|back|thumb (with side=): a camera defined by the posed hand itself, each pane centred on its own figure's hand.
ARGS: view=front|back|lateral|medial  side=left|right  frame=whole|arm|forearm|shoulder  shade=clay|material  dist=<metres, optional>  pose=<label shown, optional>"""
import sys
import blf
import numpy as np
from mathutils import Vector, Matrix
if "C:/Projects/vrchat-avatar-factory/worktrees/relay-producer-integration" not in sys.path:
    sys.path.insert(0, "C:/Projects/vrchat-avatar-factory/worktrees/relay-producer-integration")
from factory.qa import limb_view_frame as VF
NS = globals()
view, side = str(ARGS.get("view", "front")), str(ARGS.get("side", "left"))
frame, shade = str(ARGS.get("frame", "whole")), str(ARGS.get("shade", "clay"))
ORIG = [bpy.data.objects[n] for n in ("Lord_Z_Base_Body", "Lord_Z_Garments", "Armature")]
CAND = [o for o in bpy.data.objects if o.name.startswith("ARM_A_")]
OFF = Vector(NS.get("ARM_A_OFFSET", (0.0, 0.0, 0.0)))
show_cand = bool(CAND) and str(ARGS.get("panes", "2")) == "2"
for o in bpy.context.scene.objects:
    o.hide_viewport = not (o in ORIG or (show_cand and o in CAND))
    if str(ARGS.get("garments", "1")) in ("0", "0.0") and "Garments" in o.name:
        o.hide_viewport = True                                       # cuffs, bands and collar hidden in BOTH panes (the skin under them is what is being judged)
    if o.type == "ARMATURE":
        o.hide_viewport = True
arm = bpy.data.objects["Armature"]
S = "Left" if side == "left" else "Right"
hb = lambda n: np.array(arm.data.bones[S + n].head_local)
sh, el, wr = hb("UpperArm"), hb("LowerArm"), hb("Hand")
sg = 1.0 if side == "left" else -1.0
if frame == "whole":
    axis, up, centre, dist = None, VF.UP, np.array([0.0, 0.0, 0.95]), 2.9
elif frame == "arm":
    axis, up, centre, dist = None, VF.UP, np.array([sg * 0.36, 0.02, 1.16]), 1.05
elif frame == "upper":
    axis, up, centre, dist = None, VF.UP, np.array([0.0, 0.0, 1.22]), 1.75
elif frame == "side":
    axis, up, centre, dist = None, VF.UP, np.array([sg * 0.30, -0.12, 1.18]), 1.15
elif frame == "elbow":
    axis, up, centre, dist = None, VF.UP, np.array([sg * 0.37, 0.0, 1.14]), 0.55
elif frame == "wrist":
    axis = wr - el; up = -axis; centre = el + (wr - el) * 1.02; dist = 0.36
elif frame == "chest":
    axis, up, centre, dist = None, VF.UP, np.array([0.0, -0.02, 1.42]), 1.25
elif frame == "shoulder":
    axis, up, centre, dist = None, VF.UP, np.array([sg * 0.26, 0.02, 1.27]), 0.8
else:
    axis = wr - el; up = -axis; centre = el + (wr - el) * 1.05; dist = 0.62
POSED = str(ARGS.get("posed", "0")) in ("1", "1.0")
if POSED:                                                             # frame the forearm where the pose has put it (axis from the original's posed joints)
    _pb = arm.pose.bones
    el, wr = np.array(_pb[S + "LowerArm"].head), np.array(_pb[S + "Hand"].head)
    axis = wr - el; up = -axis; centre = el + (wr - el) * 0.6
dist = float(ARGS.get("dist", dist))
c = VF.to_camera(view, side, axis)
HANDV = str(ARGS.get("hand", ""))
if HANDV:
    # v02: a view defined by the HAND ITSELF (the original's posed hand bones of this side): the camera stands in front of the palm, behind the back of the hand, or
    # on the thumb side, fingers pointing up the screen.  Each pane is centred on its own figure's hand.  The image is never mirrored (checked below as for every view).
    _b, _p = arm.data.bones, arm.pose.bones
    _r = lambda n: np.array(_b[S + n].head_local, float); _q = lambda n: np.array(_p[S + n].head, float)
    _chir = float(np.linalg.det(np.stack([_r("IndexProximal") - _r("LittleProximal"), _r("MiddleProximal") - _r("Hand"), _r("ThumbProximal") - _r("Hand")])))
    _wide = _q("IndexProximal") - _q("LittleProximal"); _fd = _q("MiddleProximal") - _q("Hand")
    _palm = np.cross(_wide, _fd) * (1.0 if _chir > 0 else -1.0); _palm = _palm / np.linalg.norm(_palm)
    c = {"palm": _palm, "back": -_palm, "thumb": _wide / np.linalg.norm(_wide)}[HANDV]
    up = _fd / np.linalg.norm(_fd); dist = float(ARGS.get("dist", 0.34))
OBL = ""
if "yaw" in ARGS or "pitch" in ARGS:                                  # an OBLIQUE view: the named camera position turned about the vertical (yaw, + toward the avatar's left) and raised (pitch, + from above)
    yw, pt = np.radians(float(ARGS.get("yaw", 0.0))), np.radians(float(ARGS.get("pitch", 0.0)))
    cz = np.array([[np.cos(yw), -np.sin(yw), 0.0], [np.sin(yw), np.cos(yw), 0.0], [0.0, 0.0, 1.0]]) @ np.array(c, float)
    hz = cz - VF.UP * (cz @ VF.UP); hz = hz / np.linalg.norm(hz)
    c = hz * np.cos(pt) + VF.UP * np.sin(pt)
    OBL = " turned %g deg about the vertical, raised %g deg (oblique)" % (float(ARGS.get("yaw", 0.0)), float(ARGS.get("pitch", 0.0)))
r, u, c = VF.screen_basis(c, up)
assert VF.check_basis(r, u, c) == [], "mirrored view basis"
if view in ("lateral", "medial", "outer", "inner") and not OBL:
    assert VF.camera_position_problems(view, side, c, np.array([0.0, 0.0, 1.2]), el) == [], "camera on the wrong side of the limb"
w_ = win()
v3 = lambda: sorted([a_ for a_ in w_.screen.areas if a_.type == "VIEW_3D"], key=lambda a_: a_.x)
want = 2 if show_cand else 1
while len(v3()) < want:
    a_ = max(v3(), key=lambda x_: x_.width)
    with bpy.context.temp_override(window=w_, area=a_, region=next(rg for rg in a_.regions if rg.type == "WINDOW")):
        bpy.ops.screen.area_split(direction="VERTICAL", factor=0.5)
rot = Matrix((Vector(r), Vector(u), Vector(c))).transposed().to_quaternion()
for n_, ar in enumerate(v3()[:2]):
    s = ar.spaces.active
    if shade == "clay":
        s.shading.type = "SOLID"; s.shading.light = "MATCAP"; s.shading.color_type = "SINGLE"; s.shading.single_color = (0.8, 0.8, 0.8); s.shading.show_cavity = False
    else:
        s.shading.type = "MATERIAL"; s.shading.use_scene_world = False; s.shading.use_scene_lights = False; s.shading.studiolight_intensity = 0.9
    s.overlay.show_overlays = False; s.show_region_ui = False; s.show_region_toolbar = False; s.show_gizmo = False; s.lens = 60; s.show_region_tool_header = False
    r3 = s.region_3d; r3.view_perspective = "ORTHO"; r3.view_location = Vector(centre) + (OFF if (n_ == 1 and show_cand) else Vector((0, 0, 0)))
    if HANDV:
        ao_ = bpy.data.objects["ARM_A_Armature" if (n_ == 1 and show_cand) else "Armature"]
        ph_, pm_ = ao_.matrix_world @ ao_.pose.bones[S + "Hand"].head, ao_.matrix_world @ ao_.pose.bones[S + "MiddleProximal"].head
        r3.view_location = ph_ + (pm_ - ph_) * 1.1
    if POSED:                                                         # each pane is centred on ITS OWN figure's posed forearm (the two rigs' joints differ); same direction, scale and lighting
        ao_ = bpy.data.objects["ARM_A_Armature" if (n_ == 1 and show_cand) else "Armature"]
        pe_, pw_ = ao_.matrix_world @ ao_.pose.bones[S + "LowerArm"].head, ao_.matrix_world @ ao_.pose.bones[S + "Hand"].head
        r3.view_location = pe_ + (pw_ - pe_) * float(ARGS.get("along", 0.6))
    r3.view_rotation = rot; r3.view_distance = dist; ar.tag_redraw()
for key in ("h_draw", "k_draw", "v_draw"):
    if key in STATE:
        try:
            bpy.types.SpaceView3D.draw_handler_remove(STATE[key], "WINDOW")
        except Exception:
            pass
        STATE.pop(key)
where = {"front": "camera in front of the avatar", "back": "camera behind the avatar", "lateral": "camera OUTSIDE the %s arm" % side, "medial": "camera on the BODY side of the %s arm" % side}[VF.canonical(view)]
where = where + OBL
if HANDV:
    where = {"palm": "camera FACING THE PALM of the %s hand", "back": "camera FACING THE BACK of the %s hand", "thumb": "camera on the THUMB SIDE of the %s hand"}[HANDV] % side.upper() + ", fingers up"
STATE["v1"] = {"line": "%s | %s | %s | %s%s" % (frame, where, ("PLAIN CLAY (no normal map)" if shade == "clay" else "ACTUAL MATERIAL") + (", GARMENTS HIDDEN" if str(ARGS.get("garments", "1")) in ("0", "0.0") else ""), "same orthographic camera, scale and lighting",
                                                 " | pose: " + str(STATE.get("pose_label", "neutral"))), "cand": str(NS.get("ARM_A_LABEL", "")), "two": show_cand}


def draw_v():
    try:
        ar = bpy.context.area; v = v3()[:2]
        if ar not in v:
            return
        i = v.index(ar); f = STATE["v1"]
        if i == 1 and f["two"]:
            lines = [("SEPARATE CANDIDATE arm-a - NOT APPLIED", (1, .75, .3, 1), 17), (f["cand"], (1, 1, 1, 1), 11)]
        else:
            lines = [("ORIGINAL z4m - unchanged", (.5, 1, .6, 1), 17), ("byte copy of blend 2039ce4a, never saved", (1, 1, 1, 1), 11)]
        lines.append((f["line"], (.7, .75, .8, 1), 11))
        y = ar.height - 78
        for text, colr, size in lines:
            blf.size(0, size); blf.color(0, *colr); blf.position(0, 12, y, 0); blf.draw(0, text); y -= size + 7
    except Exception as exc:
        blf.size(0, 12); blf.color(0, 1, 0, 0, 1); blf.position(0, 12, 30, 0); blf.draw(0, repr(exc)[:160])


MARKS = []
if str(ARGS.get("marks", "")) == "elbow":
    from bpy_extras.view3d_utils import location_3d_to_region_2d
    Zd = np.load(D.parent / "diagnosis" / str(ARGS.get("design", "design_b2mc_full.npz")), allow_pickle=True)
    surf = Zd["%s_new_LowerArm" % S]                                  # the surface elbow level on the arm's own axes (this side's landmark)
    for n_, armname in enumerate(("Armature", "ARM_A_Armature")):
        ao = bpy.data.objects.get(armname)
        if ao is None:
            continue
        pbu = ao.pose.bones[S + "UpperArm"]; rest_inv = ao.data.bones[S + "UpperArm"].matrix_local.inverted()
        to_posed = lambda p_: (ao.matrix_world @ pbu.matrix @ rest_inv @ Vector(p_.tolist()))
        MARKS.append((n_, to_posed(surf), (0.3, 1.0, 0.4, 1), "surface elbow"))
        MARKS.append((n_, to_posed(np.array(ao.data.bones[S + "LowerArm"].head_local)), (1.0, 0.3, 0.3, 1), "this rig's elbow joint"))


def draw_m():
    try:
        ar = bpy.context.area; v = v3()[:2]
        if ar not in v or not MARKS:
            return
        i = v.index(ar); reg = next(rg for rg in ar.regions if rg.type == "WINDOW"); r3 = ar.spaces.active.region_3d
        for pane, pos, col, text in MARKS:
            if pane != i:
                continue
            p2 = location_3d_to_region_2d(reg, r3, pos)
            if p2 is None:
                continue
            blf.size(0, 20); blf.color(0, *col); blf.position(0, p2.x - 7, p2.y - 7, 0); blf.draw(0, "+")
            blf.size(0, 11); blf.position(0, p2.x + 12, p2.y - (4 if "surface" in text else 16), 0); blf.draw(0, text)
    except Exception as exc:
        blf.size(0, 12); blf.color(0, 1, 0, 0, 1); blf.position(0, 12, 50, 0); blf.draw(0, repr(exc)[:160])


if "m_draw" in STATE:
    try:
        bpy.types.SpaceView3D.draw_handler_remove(STATE["m_draw"], "WINDOW")
    except Exception:
        pass
    STATE.pop("m_draw")
STATE["m_draw"] = bpy.types.SpaceView3D.draw_handler_add(draw_m, (), "WINDOW", "POST_PIXEL")
STATE["v_draw"] = bpy.types.SpaceView3D.draw_handler_add(draw_v, (), "WINDOW", "POST_PIXEL")
