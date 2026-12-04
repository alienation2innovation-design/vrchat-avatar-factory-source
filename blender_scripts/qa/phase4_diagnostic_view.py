"""Self-driving, READ-ONLY diagnostic tour for the Phase 4 carrier work (Blender GUI).

Run as: blender <empty carrier .blend> --python phase4_diagnostic_view.py -- <identity.json>

The identity file (written by tools/relay_phase4_preview.py through factory.avatar.livepreview) carries the bound
review copies (Meshy source, FW1 carrier, synthetic N22 and N31 controls), the measured-error overlay data and the
whole tour as DATA.  One avatar is visible at a time; "source vs carrier" is a toggle (key T), never two avatars side
by side.  Every comparison uses the same frozen orthographic camera.  Nothing is saved, nothing is authored; live
visibility is not approval.  Keys: T toggle partner, Right/Left next/previous view.
"""
import hashlib
import json
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
IDENT_FILE = Path(argv[0])
DATA = json.loads(IDENT_FILE.read_text("utf-8"))
IDENT, P4 = DATA["identity"], DATA["identity"]["phase4"]
EVIDENCE = IDENT_FILE.with_name(IDENT_FILE.name.replace(".identity.json", ".evidence"))
GROUPS = {}          # key -> [objects]
STATE = {"steps": [], "label": "", "color": (1, 1, 1), "item": -1, "errors": []}
COLORS = {"source": (0.45, 0.7, 1.0), "carrier": (0.45, 1.0, 0.55), "synthetic": (1.0, 0.35, 0.3), "overlay": (1.0, 0.7, 0.2)}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def b(v):  # glTF Y-up -> Blender Z-up
    return Vector((v[0], -v[2], v[1]))


def view3d():
    for win in bpy.context.window_manager.windows:
        for area in win.screen.areas:
            if area.type == "VIEW_3D":
                return win, area
    return None, None


def import_group(key, entry):
    path = Path(entry["path"])
    if sha(path) != entry["sha256"]:
        raise RuntimeError(f"{key}: review copy does not match its bound sha256")
    before = set(bpy.context.scene.objects)
    bpy.ops.import_scene.gltf(filepath=str(path))
    objs = [o for o in bpy.context.scene.objects if o not in before]
    for o in objs:
        o.color = (0.72, 0.72, 0.72, 1.0)       # clay (object colour mode)
        o.hide_set(True)
    GROUPS[key] = objs
    return {"objects": len(objs), "meshes": sum(o.type == "MESH" for o in objs), "file_sha256_after": sha(path)}


def build_overlay():
    """Red/orange/yellow pixel quads at the measured carrier-floor component, in the measuring camera's own image plane."""
    ov = json.loads(Path(P4["overlay"]["path"]).read_text("utf-8"))
    cam = ov["camera_frame"]
    r, u, f = b(cam["right"]), b(cam["up"]), b(cam["forward"])
    half = ov["pixel_mm"] * 1e-3 * 0.5
    bins = {"yellow": [], "orange": [], "red": []}
    for x, y, z, d in ov["pixels"]:
        bins["red" if d >= 1.0 else "orange" if d >= 0.5 else "yellow"].append((b((x, y, z)) - f * 0.0004, d))
    out = []
    for name, col in (("yellow", (1, 0.95, 0.1)), ("orange", (1, 0.5, 0.05)), ("red", (1, 0.05, 0.05))):
        pts = bins[name]
        if not pts:
            continue
        verts, faces = [], []
        for c, _ in pts:
            i = len(verts)
            verts += [c - r * half - u * half, c + r * half - u * half, c + r * half + u * half, c - r * half + u * half]
            faces.append((i, i + 1, i + 2, i + 3))
        me = bpy.data.meshes.new("AF_ERR_" + name)
        me.from_pydata([tuple(v) for v in verts], [], faces)
        ob = bpy.data.objects.new("AF_ERROR_OVERLAY_" + name, me)
        bpy.context.scene.collection.objects.link(ob)
        ob.color = (*col, 1.0)
        mat = bpy.data.materials.new("AF_ERR_" + name)
        mat.use_nodes = True
        nt = mat.node_tree
        for n in list(nt.nodes):
            nt.nodes.remove(n)
        em = nt.nodes.new("ShaderNodeEmission")
        em.inputs["Color"].default_value = (*col, 1.0)
        em.inputs["Strength"].default_value = 2.0
        outn = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(em.outputs["Emission"], outn.inputs["Surface"])
        me.materials.append(mat)
        ob.hide_set(True)
        out.append(ob)
    GROUPS["overlay"] = out
    return {"overlay_pixels": sum(len(v) for v in bins.values()), "bins": {k: len(v) for k, v in bins.items()}}


def setup_view():
    win, area = view3d()
    sp = area.spaces[0]
    sp.show_region_ui = False
    sp.show_region_toolbar = False
    sp.show_region_tool_header = False
    sp.show_gizmo = False
    sp.lens = 50.0
    sp.clip_start, sp.clip_end = 0.001, 100.0
    ov = sp.overlay
    ov.show_floor = ov.show_axis_x = ov.show_axis_y = ov.show_axis_z = False
    ov.show_cursor = ov.show_extras = ov.show_object_origins = ov.show_outline_selected = ov.show_relationship_lines = False
    ov.show_text = False
    ov.show_stats = False
    ov.show_annotation = False
    for o in bpy.context.scene.objects:
        o.select_set(False)


def set_shading(kind):
    win, area = view3d()
    sp = area.spaces[0]
    sh = sp.shading
    sp.overlay.show_wireframes = False
    if kind == "textured":
        sh.type = "MATERIAL"
    else:
        sh.type = "SOLID"
        sh.light = "STUDIO"
        sh.color_type = "OBJECT"
        sh.show_cavity = False
        sh.show_shadows = False
        if kind == "wire":
            sp.overlay.show_wireframes = True
            sp.overlay.wireframe_threshold = 1.0
            sp.overlay.wireframe_opacity = 1.0


def set_camera(cam):
    """cam = {target:[x,y,z] glTF, direction:[x,y,z] camera-to-target... given as FORWARD, up, ortho (vertical extent, metres)}"""
    win, area = view3d()
    sp, region = area.spaces[0], next(r for r in area.regions if r.type == "WINDOW")
    r3d = sp.region_3d
    f = b(cam["forward"]).normalized()
    up = b(cam["up"])
    right = f.cross(up).normalized()
    true_up = right.cross(f).normalized()
    m = Matrix((right, true_up, -f)).transposed()
    r3d.view_perspective = "ORTHO"
    r3d.view_rotation = m.to_quaternion()
    r3d.view_location = b(cam["target"])
    w, h = region.width, region.height
    ext_large = cam["ortho"] * (w / h if w >= h else 1.0)           # the viewport's sensor fit is on the larger dimension
    r3d.view_distance = ext_large * sp.lens / 36.0 * 0.5          # calibrated: the viewport's orthographic extent is twice this nominal formula (measured against known anatomy)


def show(keys):
    for k, objs in GROUPS.items():
        for o in objs:
            o.hide_set(k not in keys)


def apply_item(i):
    it = P4["tour"][i]
    STATE["item"] = i
    show(set(it["show"]) | ({"overlay"} if it.get("overlay") else set()))
    set_shading(it["shade"])
    set_camera(it["cam"])
    STATE["label"], STATE["color"] = it["label"], COLORS[it["color"]]
    for a in bpy.context.window_manager.windows[0].screen.areas:
        a.tag_redraw()


def shot(i):
    it = P4["tour"][i]
    win, area = view3d()
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    name = f"{i + 1:03d}-{it['id']}.png"
    with bpy.context.temp_override(window=win, area=area):
        bpy.ops.screen.screenshot_area(filepath=str(EVIDENCE / name))
    STATE["steps"].append({"index": i + 1, "id": it["id"], "label": it["label"], "file": name, "camera": it["cam"]["name"], "shade": it["shade"],
                           "shows": it["show"], "overlay": bool(it.get("overlay")), "synthetic": bool(it.get("synthetic"))})


def draw():
    import blf
    import gpu
    from gpu_extras.batch import batch_for_shader
    banner = P4["banner_lines"]
    region = bpy.context.region
    w, h = region.width, region.height
    lines = banner + ([] if not STATE["label"] else [""])
    th, pad, top = 14, 8, 40                     # `top` clears Blender's own header bar, which overlaps the viewport region
    box = top + th * (len(banner) + 1) + 2 * pad
    shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    gpu.state.blend_set("ALPHA")
    for (y0, y1, col) in ((h - box, h, (0, 0, 0, 0.62)), (0, 46, (0, 0, 0, 0.62))):
        batch = batch_for_shader(shader, "TRIS", {"pos": [(0, y0), (w, y0), (w, y1), (0, y0), (w, y1), (0, y1)]})
        shader.bind()
        shader.uniform_float("color", col)
        batch.draw(shader)
    gpu.state.blend_set("NONE")
    y = h - top - pad - th
    for k, line in enumerate(banner):
        blf.size(0, 13)
        blf.color(0, 1.0, 0.35, 0.3, 1.0) if k == 0 else blf.color(0, 0.92, 0.92, 0.92, 1.0)
        blf.position(0, 12, y, 0)
        blf.draw(0, line)
        y -= th
    blf.size(0, 22)
    blf.color(0, *STATE["color"], 1.0)
    blf.position(0, 12, 14, 0)
    blf.draw(0, STATE["label"])


class AF_OT_diag(bpy.types.Operator):
    bl_idname = "af.diag"
    bl_label = "Phase 4 diagnostic navigation"
    action: bpy.props.StringProperty()

    def execute(self, context):
        n = len(P4["tour"])
        i = STATE["item"]
        if self.action == "next":
            apply_item(min(i + 1, n - 1))
        elif self.action == "prev":
            apply_item(max(i - 1, 0))
        elif self.action == "toggle":
            partner = P4["tour"][i].get("partner")
            if partner is not None:
                apply_item(partner)
        return {"FINISHED"}


def tour():
    yield 6.0, lambda: None                      # let the window, viewport and first shader compile settle
    for i in range(P4.get("core_count", len(P4["tour"]))):          # a short core tour is auto-run; the remaining views are on demand (Right/Left, T)
        yield (4.0 if i == 0 else 1.6), (lambda i=i: apply_item(i))
        yield 0.5, (lambda i=i: shot(i))
    yield 0.5, finish


def finish():
    apply_item(P4["final_index"])
    imports = STATE.get("imports", {})
    (EVIDENCE / "evidence.json").write_text(json.dumps({
        "preview_id": DATA.get("preview_id"), "kind": "DIAGNOSTIC", "banner": P4["banner_lines"],
        "phase4_commit": P4["phase4_commit"], "class_status": "NOT FROZEN", "avatar_authoring_occurred": False,
        "source_sha256": P4["source"]["sha256"], "carrier_sha256": P4["carrier"]["sha256"],
        "review_copies": {k: {"path": v["path"], "sha256": v["sha256"], "sha256_after_import": imports.get(k, {}).get("file_sha256_after")} for k, v in P4["objects"].items()},
        "overlay": P4["overlay"], "overlay_import": STATE.get("overlay_import"), "steps": STATE["steps"], "errors": STATE["errors"],
        "capture_sha256": {s["file"]: sha(EVIDENCE / s["file"]) for s in STATE["steps"] if (EVIDENCE / s["file"]).is_file()},
        "note": "Captured by the viewer itself from its own 3D viewport; not desktop capture. Review copies only; originals never opened for write. N22 and N31 are SYNTHETIC test controls. Live visibility is not approval."},
        indent=1), "utf-8")


def setup():
    try:
        setup_view()
        STATE["imports"] = {k: import_group(k, v) for k, v in P4["objects"].items()}
        STATE["overlay_import"] = build_overlay()
    except Exception as exc:
        STATE["errors"].append(f"setup: {exc}")
        STATE["label"], STATE["color"] = f"SETUP FAILED: {exc}"[:140], COLORS["synthetic"]
        raise


_STEPS = None


def _tick():
    global _STEPS
    if _STEPS is None:
        try:
            setup()
        except Exception:
            return None
        _STEPS = tour()
        return 3.0
    try:
        delay, action = next(_STEPS)
    except StopIteration:
        return None
    try:
        action()
    except Exception as exc:
        STATE["errors"].append(str(exc)[:300])
    return delay


bpy.utils.register_class(AF_OT_diag)
kc = bpy.context.window_manager.keyconfigs.addon
if kc:
    km = kc.keymaps.new(name="3D View", space_type="VIEW_3D")
    for key, act in (("T", "toggle"), ("RIGHT_ARROW", "next"), ("LEFT_ARROW", "prev")):
        km.keymap_items.new("af.diag", key, "PRESS").properties.action = act
bpy.types.SpaceView3D.draw_handler_add(draw, (), "WINDOW", "POST_PIXEL")
STATE["label"] = "loading review copies ..."
bpy.app.timers.register(_tick, first_interval=2.0)
