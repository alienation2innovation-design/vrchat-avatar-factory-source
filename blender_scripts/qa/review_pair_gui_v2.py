"""GUI helper for the baseline-vs-candidate-A elbow review checkpoint (READ-ONLY; never saves).

    blender review.blend --python blender_scripts/qa/review_pair_gui.py -- [--status status.json]

Also embedded in the checkpoint as the text block `AF_review_ui.py` (Text editor > Run Script).
Adds an "AF Review" panel (3D view, N key > AF Review): pose buttons, overlay toggles, camera buttons,
clay / textured. Changes viewport state only; no scene data, keyframe, weight or material is edited.
"""
import json
import os
import sys
import time

import bpy

POSES = None


def _poses():
    try:
        return json.loads(bpy.context.scene["AF_frames"])
    except Exception:
        return []


def _lc(name, lc=None):
    lc = lc or bpy.context.view_layer.layer_collection
    if lc.name == name:
        return lc
    for c in lc.children:
        r = _lc(name, c)
        if r:
            return r
    return None


def _space(context):
    for a in context.window.screen.areas:
        if a.type == "VIEW_3D":
            return a.spaces.active, a
    return None, None


class AF_OT_frame(bpy.types.Operator):
    bl_idname = "af.review_frame"
    bl_label = "Go to pose"
    frame: bpy.props.IntProperty()

    def execute(self, context):
        context.scene.frame_set(self.frame)
        return {"FINISHED"}


class AF_OT_camera(bpy.types.Operator):
    bl_idname = "af.review_camera"
    bl_label = "Camera"
    name: bpy.props.StringProperty()

    def execute(self, context):
        ob = bpy.data.objects.get(self.name)
        if ob is None:
            return {"CANCELLED"}
        context.scene.camera = ob
        sp, _ = _space(context)
        if sp:
            sp.region_3d.view_perspective = "CAMERA"
        return {"FINISHED"}


class AF_OT_shade(bpy.types.Operator):
    bl_idname = "af.review_shade"
    bl_label = "Shading"
    mode: bpy.props.StringProperty()

    def execute(self, context):
        sp, _ = _space(context)
        if not sp:
            return {"CANCELLED"}
        sh = sp.shading
        if self.mode == "clay":
            sh.type = "SOLID"
            sh.light = "STUDIO"
            sh.color_type = "SINGLE"
            sh.single_color = (0.72, 0.72, 0.72)
        elif self.mode == "textured":
            sh.type = "SOLID"
            sh.light = "STUDIO"
            sh.color_type = "TEXTURE"
        else:
            sh.type = "MATERIAL"
        return {"FINISHED"}


class AF_PT_review(bpy.types.Panel):
    bl_label = "AF Review: baseline vs candidate A"
    bl_idname = "AF_PT_review"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "AF Review"

    def draw(self, context):
        lay = self.layout
        lay.label(text="CANDIDATE A: NOT APPROVED / NOT CERTIFIED", icon="ERROR")
        lay.label(text="red=crossings yellow/orange=fold cyan=armpit green=hips")
        lay.label(text="frame %d" % context.scene.frame_current)
        box = lay.box()
        box.label(text="Poses (elbow flexion)")
        rows = {"neutral": [], "L": [], "R": [], "BOTH": [], "UNITY": []}
        for p in _poses():
            n = p["pose"]
            k = "neutral" if n == "neutral" else ("BOTH" if n.startswith("BOTH") else "UNITY" if n.startswith("UNITY") else n[0])
            rows[k].append(p)
        for k, title in (("neutral", "Neutral"), ("L", "Authored Left"), ("R", "Authored Right"), ("BOTH", "Authored both"),
                         ("UNITY", "Unity replay")):
            r = box.row(align=True)
            r.label(text=title)
            for p in rows[k]:
                op = r.operator("af.review_frame", text=("0" if k == "neutral" else "".join(ch for ch in p["pose"] if ch.isdigit())))
                op.frame = p["frame"]
        box = lay.box()
        box.label(text="Remaining defects (per model)")
        for name in [c.name for c in bpy.data.collections if c.name.startswith(("OVERLAY_", "DEFECT_"))]:
            lc = _lc(name)
            if lc:
                box.prop(lc, "hide_viewport", text=name.replace("OVERLAY_", "").replace("DEFECT_", ""), invert_checkbox=True)
        box = lay.box()
        box.label(text="Shading")
        r = box.row(align=True)
        r.operator("af.review_shade", text="Clay").mode = "clay"
        r.operator("af.review_shade", text="Textured").mode = "textured"
        r.operator("af.review_shade", text="Material").mode = "material"
        box = lay.box()
        box.label(text="Cameras")
        for ob in sorted((o for o in bpy.data.objects if o.name.startswith("CAM_")), key=lambda o: o.name):
            box.operator("af.review_camera", text=ob.name[4:]).name = ob.name


CLASSES = (AF_OT_frame, AF_OT_camera, AF_OT_shade, AF_PT_review)


def register():
    for c in CLASSES:
        try:
            bpy.utils.unregister_class(c)
        except Exception:
            pass
        bpy.utils.register_class(c)


def _status_path():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    return argv[argv.index("--status") + 1] if "--status" in argv else None


def _setup():
    register()
    sp = None
    for win in bpy.context.window_manager.windows:
        for area in win.screen.areas:
            if area.type == "VIEW_3D":
                sp = area.spaces.active
                sp.shading.type = "SOLID"
                sp.shading.light = "STUDIO"
                sp.shading.color_type = "TEXTURE"
                sp.shading.show_xray = False
                sp.overlay.show_bones = False
                sp.show_region_ui = True
                sp.region_3d.view_perspective = "CAMERA"
                break
    bpy.context.scene.frame_set(1)
    st = _status_path()
    if st:
        try:
            info = {"pid": os.getpid(), "file": bpy.data.filepath, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "objects": len(bpy.data.objects), "camera": bpy.context.scene.camera.name if bpy.context.scene.camera else None,
                    "frame": bpy.context.scene.frame_current, "shading": sp.shading.type if sp else None,
                    "color_type": sp.shading.color_type if sp else None, "view": sp.region_3d.view_perspective if sp else None,
                    "windows": len(bpy.context.window_manager.windows), "dirty": bpy.data.is_dirty,
                    "panel_registered": hasattr(bpy.types, "AF_PT_review"),
                    "collections": [c.name for c in bpy.data.collections]}
            with open(st, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps(info, indent=1) + "\n")
        except Exception as exc:       # status is a courtesy; never disturb the session
            print("AF status not written:", exc)
    return None


if not bpy.app.background:
    if __name__ == "__main__" and "--python" not in " ".join(sys.argv):
        _setup()                     # run from the Text editor
    else:
        bpy.app.timers.register(_setup, first_interval=1.5)
