"""Self-driving, read-only live-preview interface for Blender.

Run as: blender <review copy> --python live_preview_view.py -- <identity.json>

On open it, with no clicks needed: shows the sidebar on the default Item tab
(identity banner on top), frames the whole avatar and each declared affected
region, steps neutral and Blink 0/25/50/75/100, loads the bound Meshy source
beside the candidate for comparison, and saves its OWN viewport captures to
`<identity>.evidence/` with an evidence.json. The buttons remain for manual
use. It never saves the .blend and never touches the candidate. Live
visibility is not approval.
"""
import hashlib
import json
import sys
import textwrap
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

_REPO = next((Path(q) for q in (Path(__file__).resolve().parents[2] if "__file__" in globals() else "",) if q), None)
if _REPO and str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
try:
    from factory.avatar import preview_controls as PC
except Exception:  # viewer still works for older modes without the helpers
    PC = None

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
IDENT_FILE = Path(argv[0]).resolve() if argv and argv[0] else None      # absolute: the launcher passes a relative path and Blender resolves a relative render path elsewhere (captures went nowhere)
DATA = json.loads(IDENT_FILE.read_text("utf-8")) if IDENT_FILE else {"banner": "NO IDENTITY BOUND", "identity": {}}
IDENT = DATA["identity"]
REGIONS = IDENT.get("region") or []
if isinstance(REGIONS, str):                 # a region given as plain text is one named region, never a crash
    REGIONS = [{"name": REGIONS}]
REGIONS = [r if isinstance(r, dict) else {"name": str(r)} for r in REGIONS]
EVIDENCE = IDENT_FILE.with_name(IDENT_FILE.name.replace(".identity.json", ".evidence")) if IDENT_FILE else None
STATE = {"source_loaded": False, "steps": [], "compare_on": False, "label": "", "source_error": None,
         "matched_camera": None, "import": {}, "visible_bake": None}
INCOMPLETE = IDENT.get("incomplete_assembly")  # set for a REGION_ONLY packet: FOCUSED DIAGNOSTIC / INCOMPLETE ASSEMBLY
try:
    HASH_OK = {"value": Path(IDENT["candidate_path"]).is_file()
               and hashlib.sha256(Path(IDENT["candidate_path"]).read_bytes()).hexdigest() == IDENT["candidate_sha256"]}
except Exception:
    HASH_OK = {"value": False}
try:
    HASH_OK["at_open"] = hashlib.sha256(Path(IDENT["candidate_path"]).read_bytes()).hexdigest()
except Exception:
    HASH_OK["at_open"] = None


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _view3d():
    for win in bpy.context.window_manager.windows:
        for area in win.screen.areas:
            if area.type == "VIEW_3D":
                return win, area
    return None, None


def _ui_open():
    win, area = _view3d()
    if area:
        area.spaces[0].show_region_ui = True


def _frame(names=None):
    objs = [o for o in bpy.context.scene.objects if o.type == "MESH" and not o.name.startswith("SOURCE_")
            and (names is None or o.name in names)]
    for o in bpy.context.scene.objects:
        o.select_set(o in objs)
    if objs:
        bpy.context.view_layer.objects.active = objs[0]
    win, area = _view3d()
    if area:
        with bpy.context.temp_override(window=win, area=area, region=area.regions[-1]):
            bpy.ops.view3d.view_selected()


def _frame_region(index, view=None):
    """Frame a region; `view` = {"name","dir":[x,y,z]} looks along -dir from that side."""
    if not REGIONS:
        return _frame()
    reg = REGIONS[min(index, len(REGIONS) - 1)]
    if reg.get("objects"):
        return _frame(reg["objects"])
    if "center" not in reg or "radius" not in reg:      # a region named only by its label: frame the whole candidate
        return _frame()
    win, area = _view3d()
    if area:
        r3d = area.spaces[0].region_3d
        r3d.view_location = Vector(reg["center"])
        nm = reg["name"].lower()
        r3d.view_distance = max(float(reg["radius"]) * (2.6 if "eye" in nm else 3.2 if "face" in nm else 4.0), 0.04)
        area.spaces[0].clip_start = 0.001
        if view:
            r3d.view_perspective = "PERSP"
            d = Vector(view["dir"]).normalized()
            up = Vector(view.get("up", [0, 0, 1]))
            r3d.view_rotation = (-d).to_track_quat("-Z", "Y") if abs(d.dot(up)) > 0.99 else \
                d.to_track_quat("Z", "Y")


def _texture_color(on=True):
    win, area = _view3d()
    if area:
        sh = area.spaces[0].shading
        sh.type = "SOLID"
        sh.color_type = "TEXTURE" if on else "MATERIAL"


def _neutral():
    for o in bpy.context.scene.objects:
        k = getattr(o.data, "shape_keys", None)
        if k:
            for b in k.key_blocks:
                if b.name != "Basis":
                    b.value = 0.0


def _blink(value):
    for o in bpy.context.scene.objects:
        k = getattr(o.data, "shape_keys", None)
        if k and "Blink" in k.key_blocks:
            k.key_blocks["Blink"].value = value


FRAME_KEYS = {25: "AF_Blink_025", 50: "AF_Blink_050", 75: "AF_Blink_075", 100: "Blink"}


def _blink_frame(pct):
    """Blink-contract frame: each frame key is an ABSOLUTE pose at value 1.0 (0 = neutral)."""
    for o in bpy.context.scene.objects:
        k = getattr(o.data, "shape_keys", None)
        if not k:
            continue
        for b in k.key_blocks:
            if b.name != "Basis":
                b.value = 0.0
        name = FRAME_KEYS.get(pct)
        if name and name in k.key_blocks:
            k.key_blocks[name].value = 1.0
        elif pct and "Blink" in k.key_blocks:  # no helper keys: linear fallback
            k.key_blocks["Blink"].value = pct / 100.0


def _blink_pct(pct):
    """Drive the authored shape keys for ANY 0..100 Blink percent (neighbouring absolute-pose mix)."""
    for o in bpy.context.scene.objects:
        k = getattr(o.data, "shape_keys", None)
        if not k or o.name.startswith("SOURCE_"):
            continue
        avail = {b.name for b in k.key_blocks if b.name != "Basis"}
        if not (avail & set(PC.FRAME_KEYS.values())):
            continue
        for b in k.key_blocks:
            if b.name != "Basis":
                b.value = 0.0
        for name, v in PC.blink_mix(pct, avail).items():
            k.key_blocks[name].value = v
    STATE["blink"] = pct


def _blink_capability():
    """(objects carrying the Blink keys, key names found) - measured from the loaded scene, not assumed."""
    objs, keys = [], set()
    for o in bpy.context.scene.objects:
        k = getattr(o.data, "shape_keys", None)
        if k and not o.name.startswith("SOURCE_"):
            f = {b.name for b in k.key_blocks} & set(PC.FRAME_KEYS.values())
            if f:
                objs.append(o.name)
                keys |= f
    return objs, sorted(keys)


def _cam_snapshot():
    """The numbers of the current 3D-view camera (None without a viewport)."""
    win, area = _view3d()
    if not area:
        return None
    r3d = area.spaces[0].region_3d
    return {"view_location": [round(float(x), 6) for x in r3d.view_location],
            "view_distance": round(float(r3d.view_distance), 6),
            "view_rotation": [round(float(x), 6) for x in r3d.view_rotation],
            "perspective": r3d.view_perspective}


def _matched_store():
    """Remember the camera just framed; the candidate and source shots of one pair both restore exactly this."""
    STATE["matched_camera"] = _cam_snapshot()


def _matched_apply():
    snap = STATE.get("matched_camera")
    win, area = _view3d()
    if snap and area:
        r3d = area.spaces[0].region_3d
        r3d.view_perspective = snap["perspective"]
        r3d.view_location = Vector(snap["view_location"])
        r3d.view_distance = snap["view_distance"]
        r3d.view_rotation = snap["view_rotation"]


def _set_compare(on):
    """Compare Source: original Meshy source at the registered position/scale, candidate hidden, same camera.

    If the source cannot be loaded the candidate stays visible, compare stays OFF and an error step is recorded:
    a SOURCE capture of an empty scene is never produced.
    """
    if on:
        _load_source_matched()
        if not STATE["source_loaded"]:
            STATE["steps"].append({"label": "compare source unavailable", "file": "",
                                   "error": STATE.get("source_error") or "source not loaded"})
            on = False
    STATE["compare_on"] = bool(on)
    for o in bpy.context.scene.objects:
        if o in OVL:
            continue
        if o.name.startswith("SOURCE_"):
            o.hide_set(not on)
            o.hide_viewport = not on
        elif o.type in ("MESH", "ARMATURE", "EMPTY"):
            o.hide_set(bool(on))
            o.hide_viewport = bool(on)
    cand = [o for o in bpy.context.scene.objects if o.type == "MESH" and not o.name.startswith("SOURCE_")
            and o not in OVL]
    for o in bpy.context.scene.objects:
        o.select_set(False)
    if cand and not on:  # never leave the hidden source as the active/header object
        bpy.context.view_layer.objects.active = cand[0]
    if PC:
        STATE["label"] = PC.label_text(STATE["compare_on"], DATA.get("preview_id") or "?", IDENT.get("candidate_sha256", ""),
                                       IDENT.get("source_sha256", ""), INCOMPLETE)
    for win in bpy.context.window_manager.windows:
        for a in win.screen.areas:
            a.tag_redraw()


def _load_source_matched():
    if STATE["source_loaded"]:
        return
    src = Path(IDENT.get("source_path", ""))
    m = (IDENT.get("compare") or {}).get("matrix_blender")
    if not src.is_file():
        STATE["source_error"] = f"source file missing: {src}"
        return
    if not m:
        STATE["source_error"] = "no registration matrix bound for the source comparison"
        return
    if _sha(src) != IDENT.get("source_sha256"):
        STATE["source_error"] = "source file does not match its bound sha256"
        return
    before = set(bpy.context.scene.objects)
    try:
        bpy.ops.import_scene.gltf(filepath=str(src))
    except Exception as exc:
        STATE["source_error"] = f"source import failed: {str(exc)[:200]}"
        return
    new = set(bpy.context.scene.objects) - before
    if not new:
        STATE["source_error"] = "source import produced no objects"
        return
    M = Matrix(m)
    for o in new:
        o.name = "SOURCE_" + o.name
        if o.parent is None:
            o.matrix_world = M @ o.matrix_world
    STATE["source_loaded"] = True
    STATE["source_error"] = None


def _draw_label():
    import blf
    text = STATE.get("label")
    if not text:
        return
    blf.size(0, 20)
    on = STATE.get("compare_on")
    blf.color(0, 1.0, 0.6, 0.1, 1.0) if on else blf.color(0, 0.4, 1.0, 0.9, 1.0)
    blf.position(0, 20, 20, 0)
    blf.draw(0, text)


def _final_state():
    """Interactive end state: candidate only, Material Preview, Authored right eye framed, neutral."""
    sides = [s for s in ("left", "right") if any(f"{s} eye" in r["name"].lower() for r in REGIONS)]
    st = PC.default_state(IDENT.get("mode"), REGIONS, IDENT.get("final_view"), sides)
    _set_compare(False)
    _wire(False)
    _shading("material")
    _blink_pct(0)
    names = [r["name"] for r in REGIONS]
    if st["frame_region"] in names:
        i = names.index(st["frame_region"])
        _frame_region(i, (REGIONS[i].get("views") or [None])[0])


def _eye_look(yaw_deg, pitch_deg, frames):
    """Rotate each eyeball object about its own origin (= pivot). frames[side] = (up, right) world vectors."""
    import math
    from mathutils import Quaternion
    for o in bpy.context.scene.objects:
        if o.name.startswith("SOURCE_") or o.type != "MESH":
            continue
        side = "left" if "LeftEye" in o.name else "right" if "RightEye" in o.name else None
        if side and side in frames:
            up, right = (Vector(v) for v in frames[side])
            sgn = 1.0 if side == "left" else -1.0
            q = Quaternion(up, math.radians(yaw_deg) * sgn) @ Quaternion(right, math.radians(-pitch_deg))
            o.rotation_mode = "QUATERNION"
            o.rotation_quaternion = q


def _author_tour():
    """Authored functional eye. Candidate-only throughout except the explicit Compare Source steps;
    opens on the full face, ends interactive on the textured right-eye close-up."""
    looks = IDENT.get("look") or {}
    names = [r["name"] for r in REGIONS]
    region_only = bool(INCOMPLETE)  # FOCUSED DIAGNOSTIC / INCOMPLETE ASSEMBLY: no whole-face block, one source comparison
    COMPARED = []
    face_i = next((i for i, n in enumerate(names) if "face" in n.lower()), 0)
    yield 0.3, lambda: (_ui_open(), _set_compare(False), _shading("material"), _wire(False), _blink_pct(0),
                        _frame_region(face_i, (REGIONS[face_i].get("views") or [None])[0]))
    for i, reg in enumerate(REGIONS):
        lname = reg["name"].lower()
        if reg.get("closeup"):  # canthus / iris-pupil close-ups: neutral and fully closed
            for pct in (0, 100):
                yield 0.7, (lambda i=i, v=reg["views"][0], p=pct: (_shading("material"), _wire(False), _blink_pct(p), _frame_region(i, v)))
                yield 1.2, (lambda r=reg, p=pct: _shot(f"{r['name']} blink {p} clean textured"))
            yield 0.3, (lambda: _blink_pct(0))
            continue
        if "face" in lname and not region_only:  # whole face (COMPLETE assembly only): neutral, Blink 50, Blink 100
            for pct in (0, 50, 100):
                yield 0.7, (lambda i=i, v=reg["views"][0], p=pct: (_shading("material"), _wire(False), _blink_pct(p), _frame_region(i, v)))
                yield 1.2, (lambda r=reg, p=pct: _shot(f"{r['name']} blink {p} clean textured"))
            yield 0.3, (lambda: _blink_pct(0))
            # matched source comparison: ONE stored camera, registered scale, permanent labels
            yield 0.7, (lambda i=i, v=reg["views"][0]: (_set_compare(False), _frame_region(i, v), _matched_store()))
            yield 1.2, (lambda r=reg: _shot(f"{r['name']} CANDIDATE (matched camera)"))
            yield 0.7, (lambda: (_set_compare(True), _matched_apply()))
            yield 1.2, (lambda r=reg: _source_shot(f"{r['name']} SOURCE (original Meshy, matched camera)"))
            yield 0.7, (lambda: (_set_compare(False), _matched_apply()))
            continue
        for view in reg.get("views", []):
            nm = f"{reg['name']} {view['name']}"
            for pct in (0, 25, 50, 75, 100):
                yield 0.7, (lambda i=i, v=view, p=pct: (_shading("material"), _wire(False), _blink_pct(p), _frame_region(i, v)))
                yield 1.2, (lambda n=nm, p=pct: _shot(f"{n} blink {p} clean textured"))
            yield 0.6, (lambda i=i, v=view: (_shading("clay"), _frame_region(i, v)))
            yield 1.2, (lambda n=nm: _shot(f"{n} blink 100 clay"))
            yield 0.6, (lambda i=i, v=view: (_shading("material"), _wire(True), _frame_region(i, v)))
            yield 1.2, (lambda n=nm: _shot(f"{n} blink 100 wireframe"))
            yield 0.6, (lambda i=i, v=view: (_blink_pct(0), _frame_region(i, v)))
            yield 1.2, (lambda n=nm: _shot(f"{n} neutral wireframe"))
            yield 0.3, (lambda: _wire(False))
            # matched ORIGINAL source of this eye; a REGION_ONLY packet gets exactly ONE comparison
            if view is reg["views"][0] and not (region_only and COMPARED):
                COMPARED.append(reg["name"])
                yield 0.7, (lambda i=i, v=view: (_shading("material"), _wire(False), _set_compare(False), _frame_region(i, v),
                                                 _matched_store()))
                yield 1.2, (lambda n=nm: _shot(f"{n} CANDIDATE neutral (matched camera)"))
                yield 0.7, (lambda: (_set_compare(True), _matched_apply()))
                yield 1.2, (lambda n=nm: _source_shot(f"{n} SOURCE (original Meshy, matched camera)"))
                yield 0.4, (lambda: (_set_compare(False), _matched_apply()))
        if reg.get("views") and looks.get("frames"):
            for lname, yaw, pitch in (("center", 0, 0), ("up", 0, looks["up"]), ("down", 0, -looks["down"]),
                                      ("in", -looks["in"], 0), ("out", looks["out"], 0)):
                yield 0.6, (lambda i=i, y=yaw, p=pitch: (_blink_pct(0), _eye_look(y, p, looks["frames"]), _frame_region(i, reg["views"][0])))
                yield 1.2, (lambda r=reg, l=lname: _shot(f"{r['name']} eye look {l}"))
            yield 0.3, (lambda: _eye_look(0, 0, looks["frames"]))
    yield 0.5, _final_state
    yield 1.5, lambda: _shot("final state candidate only textured " + str(IDENT.get("final_view") or "region"))
    yield 0.2, _finish


def _load_source():
    """Bound Meshy source shown beside the candidate, labelled SOURCE_*."""
    if STATE["source_loaded"]:
        return
    src = Path(IDENT.get("source_path", ""))
    if not src.is_file() or _sha(src) != IDENT.get("source_sha256"):
        return
    before = set(bpy.context.scene.objects)
    bpy.ops.import_scene.gltf(filepath=str(src))
    new = [o for o in bpy.context.scene.objects if o not in before]
    for o in new:
        o.name = "SOURCE_" + o.name
        o.location.x += 1.5
    STATE["source_loaded"] = True


def _hide_source(hide):
    for o in bpy.context.scene.objects:
        if o.name.startswith("SOURCE_"):
            o.hide_set(hide)
            o.hide_viewport = hide


def _compare():
    _load_source()
    _hide_source(False)
    objs = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    for o in bpy.context.scene.objects:
        o.select_set(o in objs)
    win, area = _view3d()
    if area:
        with bpy.context.temp_override(window=win, area=area, region=area.regions[-1]):
            bpy.ops.view3d.view_selected()


def _capture_view(path, area):
    """Capture the current view. Material Preview must use the viewport renderer: an
    off-screen Workbench render silently discards image textures and normal maps."""
    scene = bpy.context.scene
    sh = area.spaces[0].shading
    if sh.type == "MATERIAL":
        old = (scene.render.resolution_x, scene.render.resolution_y, scene.render.filepath,
               scene.render.image_settings.file_format)
        try:
            scene.render.resolution_x, scene.render.resolution_y = 1280, 800
            scene.render.image_settings.file_format = "PNG"
            scene.render.filepath = str(Path(path).resolve())
            win, _ = _view3d()
            region = next(r for r in area.regions if r.type == "WINDOW")
            with bpy.context.temp_override(window=win, area=area, region=region):
                bpy.ops.render.opengl(write_still=True, view_context=True)
        finally:
            scene.render.resolution_x, scene.render.resolution_y, scene.render.filepath, scene.render.image_settings.file_format = old
        return
    r3d = area.spaces[0].region_3d
    cam_data = bpy.data.cameras.new("_af_capture_cam")
    cam_data.lens = float(area.spaces[0].lens)
    cam_data.clip_start, cam_data.clip_end = max(float(area.spaces[0].clip_start), 0.001), float(area.spaces[0].clip_end)
    cam = bpy.data.objects.new("_af_capture_cam", cam_data)
    scene.collection.objects.link(cam)
    cam.matrix_world = r3d.view_matrix.inverted()
    old = (scene.camera, scene.render.engine, scene.render.resolution_x, scene.render.resolution_y, scene.render.filepath, scene.render.image_settings.file_format)
    try:
        scene.camera, scene.render.engine = cam, "BLENDER_WORKBENCH"
        scene.render.resolution_x, scene.render.resolution_y = 1280, 800
        scene.render.image_settings.file_format = "PNG"
        scene.render.filepath = str(Path(path).resolve())
        scene.display.shading.light, scene.display.shading.color_type = sh.light, sh.color_type
        bpy.ops.render.render(write_still=True)
    finally:
        scene.camera, scene.render.engine, scene.render.resolution_x, scene.render.resolution_y, scene.render.filepath, scene.render.image_settings.file_format = old
        bpy.data.objects.remove(cam)
        bpy.data.cameras.remove(cam_data)


def _record_visible_bake(path, area):
    """Prove the actual material-preview frame loaded the bound normal dependency.

    Blender's missing-image material is bright magenta.  The proof is deliberately
    fail-closed and is written into evidence.json before the host marks CURRENT.
    """
    if not IDENT.get("visible_bake_required") or STATE.get("visible_bake") is not None:
        return
    if area.spaces[0].shading.type != "MATERIAL":
        return
    dep_hashes, failures = {}, []
    deps = DATA.get("review_dependencies") or []
    for dep in deps:
        p = Path(dep.get("copied_path", ""))
        actual = _sha(p) if p.is_file() else None
        dep_hashes[dep.get("role")] = actual
        if actual != dep.get("sha256"):
            failures.append(f"dependency {dep.get('role')} missing or hash-mismatched")
    if "normal_map" not in dep_hashes:
        failures.append("normal_map dependency missing")
    missing_fraction = 1.0
    try:
        import numpy as np
        image = bpy.data.images.load(str(path), check_existing=False)
        px = np.empty(len(image.pixels), dtype=np.float32)
        image.pixels.foreach_get(px)
        rgba = px.reshape((-1, 4))
        missing = (rgba[:, 0] > 0.85) & (rgba[:, 1] < 0.15) & (rgba[:, 2] > 0.85)
        missing_fraction = float(missing.mean())
        bpy.data.images.remove(image)
    except Exception as exc:
        failures.append(f"capture pixels unreadable: {exc}")
    if missing_fraction > 0.001:
        failures.append(f"missing-texture colour occupies {missing_fraction:.6f} of the material-preview frame")
    STATE["visible_bake"] = {
        "status": "FAIL" if failures else "PASS",
        "capture": Path(path).name,
        "capture_sha256": _sha(path),
        "missing_texture_fraction": missing_fraction,
        "dependency_sha256": dep_hashes,
        "failures": failures,
    }


def _shot(label):
    win, area = _view3d()
    if not (area and EVIDENCE):
        return
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    path = EVIDENCE / f"{len(STATE['steps']) + 1:02d}-{label.replace(' ', '_')}.png"
    _capture_view(path, area)
    _record_visible_bake(path, area)
    STATE["steps"].append({"label": label, "file": path.name, "compare_on": STATE["compare_on"],
                           "camera": _cam_snapshot()})


def _source_shot(label):
    """A SOURCE capture only when the source is actually shown; otherwise an error step, never a blank 'SOURCE'."""
    if not STATE["compare_on"]:
        STATE["steps"].append({"label": label, "file": "", "error": "SOURCE shot skipped: "
                               + (STATE.get("source_error") or "source not loaded / compare is off")})
        return
    _shot(label)


class AF_OT_view(bpy.types.Operator):
    bl_idname = "af.live_preview_view"
    bl_label = "AF live preview view"
    index: bpy.props.IntProperty(default=0)
    mode: bpy.props.StringProperty()
    value: bpy.props.FloatProperty(default=0.0)

    def execute(self, context):
        m = self.mode
        author = IDENT.get("mode") == "eye_author"
        if m == "whole":
            _set_compare(False) if author else _hide_source(True)
            _frame()
        elif m == "region":
            reg = REGIONS[min(self.index, len(REGIONS) - 1)] if REGIONS else {}
            _frame_region(self.index, (reg.get("views") or [None])[0] if author else None)
        elif m == "neutral":
            _neutral()
        elif m == "expression":
            _blink(self.value)
        elif m == "blink_pct":
            _blink_pct(self.value)
        elif m == "look":
            looks = IDENT.get("look") or {}
            yaw, pitch = {0: (0, 0), 1: (0, looks.get("up", 0)), 2: (0, -looks.get("down", 0)),
                          3: (-looks.get("in", 0), 0), 4: (looks.get("out", 0), 0)}[self.index]
            _eye_look(yaw, pitch, looks.get("frames", {}))
        elif m == "shade":
            kind = ("material", "clay", "wire")[self.index]
            _wire(kind == "wire")
            _shading("clay" if kind == "clay" else "material")
        elif m == "compare_toggle":
            _set_compare(not STATE["compare_on"])
        elif m == "compare":
            _compare()
        return {"FINISHED"}


CAP = {"value": ([], [])}


class AF_PT_live(bpy.types.Panel):
    bl_label = "Live Preview (read-only review copy)"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Item"
    bl_order = -10

    def _wrap(self, col, text):
        for part in textwrap.wrap(text, 30, break_long_words=True, break_on_hyphens=False,
                                  subsequent_indent="  ") or [""]:
            col.label(text=part)

    def draw(self, context):
        col = self.layout.column(align=True)
        for line in DATA["banner"].splitlines():
            self._wrap(col, line)
        ok = HASH_OK["value"]  # computed once at load, never per redraw
        col.label(text="HASH MATCHES BOUND CANDIDATE" if ok else "STALE: CANDIDATE FILE CHANGED")
        if IDENT.get("mode") == "eye_author":
            objs, keys = CAP["value"]
            if keys:
                self._wrap(col, f"Blink keys driven: {', '.join(keys)} on {len(objs)} object(s)")
            else:
                col.label(text="NO Blink keys found - controls inert")
            col.separator()
            for i, reg in enumerate(REGIONS):
                nm = reg["name"].replace("Authored ", "").title()
                op = col.operator("af.live_preview_view", text=nm)
                op.mode, op.index = "region", i
            row = col.row(align=True)
            for i, lab in enumerate(("Material", "Clay", "Wireframe")):
                op = row.operator("af.live_preview_view", text=lab)
                op.mode, op.index = "shade", i
            col.operator("af.live_preview_view",
                         text="Compare Source: ON" if STATE["compare_on"] else "Compare Source").mode = "compare_toggle"
            col.separator()
            col.prop(context.window_manager, "af_blink_pct", slider=True)
            row = col.row(align=True)
            for pct in (0, 25, 50, 75, 100):
                op = row.operator("af.live_preview_view", text=str(pct))
                op.mode, op.value = "blink_pct", pct
            row = col.row(align=True)
            for i, lab in enumerate(("Ctr", "Up", "Dn", "In", "Out")):
                op = row.operator("af.live_preview_view", text=lab)
                op.mode, op.index = "look", i
            return
        for i, reg in enumerate(REGIONS):
            op = col.operator("af.live_preview_view", text="Region: " + reg["name"])
            op.mode, op.index = "region", i
        for label, mode, val in (("Whole avatar", "whole", 0), ("Neutral", "neutral", 0),
                                 ("Blink 25%", "expression", .25), ("Blink 50%", "expression", .5),
                                 ("Blink 75%", "expression", .75), ("Blink 100%", "expression", 1.0),
                                 ("Source / candidate comparison", "compare", 0)):
            op = col.operator("af.live_preview_view", text=label)
            op.mode, op.value = mode, val


def _b(v):  # glTF Y-up -> Blender Z-up
    return (v[0], -v[2], v[1])


SRC_OFF = 0.6  # the ORIGINAL source is shown beside the budget mesh, shifted +X by this many metres


def _object_inventory():
    """What the importer actually produced: object names/types and mesh, shape-key and material names with counts."""
    objs = []
    for o in bpy.context.scene.objects:
        if o.name.startswith("SOURCE_") or o in OVL:
            continue
        d = o.data
        keys = getattr(d, "shape_keys", None)
        objs.append({"name": o.name, "type": o.type, "mesh": d.name if o.type == "MESH" and d else None,
                     "shape_keys": [b.name for b in keys.key_blocks] if keys else [],
                     "materials": [m.name for m in d.materials if m] if o.type == "MESH" and d else []})
    mats = sorted({m for x in objs for m in x["materials"]})
    keys = sorted({k for x in objs for k in x["shape_keys"]})
    return {"objects": objs, "object_count": len(objs), "mesh_count": sum(1 for x in objs if x["type"] == "MESH"),
            "nodes": [x["name"] for x in objs], "materials": mats, "shape_key_names": keys,
            "shape_keys": {x["name"]: x["shape_keys"] for x in objs if x["shape_keys"]}}


def _prepare_glb():
    """Mapping preview: import the bound Meshy model(s) into an empty scene (read-only).

    mode eye_mapping2 also imports the ORIGINAL source (identity source_path) beside the budget
    mesh, objects named SOURCE_*, so matched original/budget close-ups can be captured.
    """
    for ob in list(bpy.context.scene.objects):
        bpy.data.objects.remove(ob, do_unlink=True)
    # the CANDIDATE .glb is hashed before and after the import; the .blend carrier is a different file and is never compared with it
    STATE["import"]["candidate_file_sha256_at_import"] = _sha(IDENT["candidate_path"])
    bpy.ops.import_scene.gltf(filepath=IDENT["candidate_path"])
    STATE["import"]["candidate_file_sha256_after"] = _sha(IDENT["candidate_path"])
    STATE["import"]["imported_object_inventory"] = _object_inventory()
    if IDENT.get("mode") == "eye_author":
        _set_compare(False)
        return
    if IDENT.get("mode") in ("eye_mapping2", "eye_mapping3") and IDENT.get("source_path") != IDENT["candidate_path"]:
        before = set(bpy.context.scene.objects)
        bpy.ops.import_scene.gltf(filepath=IDENT["source_path"])
        for o in set(bpy.context.scene.objects) - before:
            o.name = "SOURCE_" + o.name
            if o.parent is None:
                o.location.x += SRC_OFF


OVL = []
OVL_GROUP = {}


def _curve(name, pts, color, depth=0.00028, group="new", dx=0.0):
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = depth
    sp = cu.splines.new("POLY")
    sp.points.add(len(pts) - 1)
    for i, p in enumerate(pts):
        q = _b(p)
        sp.points[i].co = (q[0] + dx, q[1], q[2], 1.0)
    OVL_GROUP[name] = group
    ob = bpy.data.objects.new(name, cu)
    ob.color = color
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = color
    cu.materials.append(mat)
    bpy.context.scene.collection.objects.link(ob)
    OVL.append(ob)
    return ob


def _marker(name, p, color, radius=0.0007, label=None, group="new", dx=0.0):
    me = bpy.data.meshes.new(name)
    import bmesh
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=12, v_segments=8, radius=radius)
    bm.to_mesh(me)
    bm.free()
    OVL_GROUP[name] = group
    ob = bpy.data.objects.new(name, me)
    q = _b(p)
    ob.location = Vector((q[0] + dx, q[1], q[2]))
    ob.color = color
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = color
    me.materials.append(mat)
    bpy.context.scene.collection.objects.link(ob)
    OVL.append(ob)
    if label:
        tc = bpy.data.curves.new(name + "_t", "FONT")
        tc.body = label
        tc.size = 0.0018
        t = bpy.data.objects.new(name + "_label", tc)
        OVL_GROUP[name + "_label"] = group
        t.location = ob.location + Vector((0, 0, 0.0016))
        t.color = color
        m2 = bpy.data.materials.new(name + "_t")
        m2.diffuse_color = color
        tc.materials.append(m2)
        bpy.context.scene.collection.objects.link(t)
        OVL.append(t)


def _build_overlay():
    import json as _j
    path = IDENT.get("overlay")
    if not path or not Path(path).is_file():
        return
    eyes = _j.loads(Path(path).read_text("utf-8"))["eyes"]
    for side, e in eyes.items():
        if e.get("old_patch_outline"):
            _curve(f"OVL_{side}_old_patch", list(e["old_patch_outline"]) + [e["old_patch_outline"][0]], (1.0, 0.1, 0.1, 1))
        _curve(f"OVL_{side}_upper", e["upper"], (0.1, 1.0, 0.2, 1))
        _curve(f"OVL_{side}_lower", e["lower"], (0.2, 0.5, 1.0, 1))
        _marker(f"OVL_{side}_inner", e["inner_canthus"], (1.0, 0.9, 0.0, 1), label=f"{side} inner canthus")
        _marker(f"OVL_{side}_outer", e["outer_canthus"], (1.0, 0.6, 0.0, 1), label=f"{side} outer canthus")
        _marker(f"OVL_{side}_center", e["center"], (1.0, 0.1, 1.0, 1), radius=0.0009, label=f"{side} eye centre")


def _build_overlay2():
    """af-relay-eye-overlay/2: curves/landmarks on the BUDGET mesh (group 'budget'), on the ORIGINAL
    source shifted by SRC_OFF (group 'source'), and the rejected old hull (group 'oldhull')."""
    import json as _j
    path = IDENT.get("overlay")
    if not path or not Path(path).is_file():
        return
    doc = _j.loads(Path(path).read_text("utf-8"))
    for grp, key, dx in (("budget", "eyes", 0.0), ("source", "source_eyes", SRC_OFF)):
        for side, e in doc.get(key, {}).items():
            n = f"OVL_{grp}_{side}"
            _curve(n + "_upper", e["upper"], (0.1, 1.0, 0.2, 1), group=grp, dx=dx)
            _curve(n + "_lower", e["lower"], (0.2, 0.5, 1.0, 1), group=grp, dx=dx)
            for i, p in enumerate(e.get("landmarks_upper", [])):
                _marker(f"{n}_lu{i}", p, (0.0, 0.6, 0.1, 1), radius=0.00032, group=grp, dx=dx)
            for i, p in enumerate(e.get("landmarks_lower", [])):
                _marker(f"{n}_ll{i}", p, (0.0, 0.2, 0.7, 1), radius=0.00032, group=grp, dx=dx)
            _marker(n + "_inner", e["inner_canthus"], (1.0, 0.9, 0.0, 1), label=f"{side} inner canthus", group=grp, dx=dx)
            _marker(n + "_outer", e["outer_canthus"], (1.0, 0.6, 0.0, 1), label=f"{side} outer canthus", group=grp, dx=dx)
    for side, h in doc.get("old_hull", {}).items():
        _curve(f"OVL_oldhull_{side}_upper", h["upper"], (1.0, 0.1, 0.1, 1), group="oldhull")
        _curve(f"OVL_oldhull_{side}_lower", h["lower"], (1.0, 0.4, 0.0, 1), group="oldhull")


MASK_COLORS = {"eyebrow": (0.55, 0.25, 0.05, 0.55), "upper_lid": (1.0, 0.0, 0.8, 0.50),
               "sclera": (0.2, 1.0, 0.9, 0.45), "iris": (0.1, 0.4, 1.0, 0.50), "pupil": (1.0, 0.9, 0.0, 0.60)}
CURVE_COLORS = {"aperture": (0.1, 1.0, 0.2, 1), "lid_upper_boundary": (1.0, 0.45, 0.0, 1),
                "lower_lid": (0.2, 0.5, 1.0, 1)}


def _mask(name, polys, color, group, dx, lift):
    """Filled translucent class mask: concave polygons, ear-clip triangulated, lifted off the surface."""
    import bmesh
    bm = bmesh.new()
    for poly in polys:
        pts = [Vector(_b(p)) + Vector((dx, 0, 0)) + lift for p in poly]
        try:
            bm.faces.new([bm.verts.new(p) for p in pts])
        except ValueError:
            continue
    if not bm.faces:
        bm.free()
        return
    bmesh.ops.triangulate(bm, faces=bm.faces[:], quad_method="BEAUTY", ngon_method="EAR_CLIP")
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = color
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = color
        bsdf.inputs["Alpha"].default_value = color[3]
    try:
        mat.surface_render_method = "BLENDED"
    except Exception:
        mat.blend_method = "BLEND"
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    ob.color = color
    OVL_GROUP[name] = group
    bpy.context.scene.collection.objects.link(ob)
    OVL.append(ob)


def _build_overlay3():
    """af-relay-eye-overlay/3: filled class masks + curves + canthi on the budget mesh and the ORIGINAL source."""
    import json as _j
    path = IDENT.get("overlay")
    if not path or not Path(path).is_file():
        return
    doc = _j.loads(Path(path).read_text("utf-8"))
    for grp, key, dx in (("budget", "eyes", 0.0), ("source", "source_eyes", SRC_OFF)):
        for side, e in doc.get(key, {}).items():
            fw = Vector(_b(e["forward"])).normalized() * 0.0003
            for cls, polys in e.get("regions", {}).items():
                _mask(f"OVL_{grp}_{side}_mask_{cls}", polys, MASK_COLORS.get(cls, (1, 1, 1, 0.4)), grp + "_mask", dx, fw)
            for cname, pts in e.get("curves", {}).items():
                if pts:
                    _curve(f"OVL_{grp}_{side}_{cname}", pts, CURVE_COLORS.get(cname, (1, 1, 1, 1)), group=grp, dx=dx)
            _marker(f"OVL_{grp}_{side}_inner", e["inner_canthus"], (1.0, 0.9, 0.0, 1), label=f"{side} inner canthus", group=grp, dx=dx)
            _marker(f"OVL_{grp}_{side}_outer", e["outer_canthus"], (1.0, 0.6, 0.0, 1), label=f"{side} outer canthus", group=grp, dx=dx)


def _wire(on):
    """Wireframe overlay of the mesh topology (so triangle splitting needs are visible)."""
    win, area = _view3d()
    if area:
        ov = area.spaces[0].overlay
        ov.show_wireframes = bool(on)
        ov.wireframe_threshold = 1.0
        ov.wireframe_opacity = 0.8


def _mapping3_tour():
    """Matched original/budget close-ups: no overlay, filled translucent masks, masks + curves + canthi."""
    yield 1.0, lambda: (_ui_open(), _build_overlay3(), _overlay(False), _shading("material"))
    for i, reg in enumerate(REGIONS):
        grp = "source" if reg["name"].lower().startswith("source") else "budget"
        for view in reg.get("views", []):
            # CLEAN views first (overlays off, no wireframe): textured, clay, wireframe. Overlays may
            # support the proof afterwards but never replace these.
            yield 0.8, (lambda i=i, v=view: (_overlay(False), _wire(False), _shading("material"), _frame_region(i, v)))
            yield 1.3, (lambda r=reg, v=view: _shot(f"{r['name']} {v['name']} clean textured"))
            yield 0.6, (lambda i=i, v=view: (_shading("clay"), _frame_region(i, v)))
            yield 1.3, (lambda r=reg, v=view: _shot(f"{r['name']} {v['name']} clay"))
            yield 0.6, (lambda i=i, v=view: (_shading("material"), _wire(True), _frame_region(i, v)))
            yield 1.3, (lambda r=reg, v=view: _shot(f"{r['name']} {v['name']} clean wireframe"))
            yield 0.4, (lambda: _wire(False))
            yield 0.6, (lambda i=i, v=view, g=grp: (_overlay(True, {g + "_mask"}), _frame_region(i, v)))
            yield 1.3, (lambda r=reg, v=view: _shot(f"{r['name']} {v['name']} filled masks"))
            yield 0.6, (lambda i=i, v=view, g=grp: (_overlay(True, {g + "_mask", g}), _frame_region(i, v)))
            yield 1.3, (lambda r=reg, v=view: _shot(f"{r['name']} {v['name']} masks and curves"))
            yield 0.5, (lambda: _wire(True))
            yield 1.3, (lambda r=reg, v=view: _shot(f"{r['name']} {v['name']} masks curves and wireframe"))
            yield 0.3, (lambda: _wire(False))
    yield 0.8, lambda: (_overlay(False), _shading("clay"), _frame())
    yield 1.2, lambda: _shot("both models whole clay")
    yield 0.2, _finish


def _overlay(on, groups=None):
    win, area = _view3d()
    r3d = area.spaces[0].region_3d if area else None
    for ob in OVL:
        show = on and (groups is None or OVL_GROUP.get(ob.name.replace("_label", "") if ob.type == "FONT" else ob.name,
                                                       OVL_GROUP.get(ob.name, "new")) in groups)
        ob.hide_set(not show)
        ob.hide_viewport = not show
        if show and r3d and ob.type == "FONT":
            ob.rotation_euler = r3d.view_rotation.to_euler()


def _mapping2_tour():
    """Matched original-source / budget close-ups with and without overlays; old hull vs corrected."""
    yield 1.0, lambda: (_ui_open(), _build_overlay2(), _overlay(False), _shading("texture"))
    for i, reg in enumerate(REGIONS):
        grp = "source" if reg["name"].lower().startswith("source") else "budget"
        for view in reg.get("views", []):
            yield 0.8, (lambda i=i, v=view: (_overlay(False), _frame_region(i, v)))
            yield 1.2, (lambda r=reg, v=view: _shot(f"{r['name']} {v['name']} no overlay"))
            yield 0.6, (lambda i=i, v=view, g=grp: (_overlay(True, {g}), _frame_region(i, v)))
            yield 1.2, (lambda r=reg, v=view: _shot(f"{r['name']} {v['name']} curves"))
        yield 0.6, (lambda i=i, g=grp: (_overlay(True, {g, "oldhull"}) if g == "budget" else _overlay(True, {g}),
                                       _frame_region(i, reg["views"][0])))
        yield 1.2, (lambda r=reg: _shot(f"{r['name']} old hull vs corrected" if not r["name"].lower().startswith("source") else f"{r['name']} curves again"))
    yield 0.8, lambda: (_overlay(False), _shading("clay"), _frame())
    yield 1.2, lambda: _shot("both models whole clay")
    yield 0.2, _finish


def _shading(kind):
    win, area = _view3d()
    if not area:
        return
    sh = area.spaces[0].shading
    if kind == "material":  # translucent masks need Material Preview
        scene = bpy.context.scene
        if scene.render.engine not in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE", "CYCLES"):
            # a candidate saved with the Workbench engine offers no Material Preview; the viewer works on its own copy, so the engine is switched here
            scene.render.engine = "BLENDER_EEVEE_NEXT"
        sh.type = "MATERIAL"
        return
    sh.type = "SOLID"
    if kind == "clay":
        sh.color_type = "OBJECT"
        for ob in bpy.context.scene.objects:
            if ob not in OVL and ob.type == "MESH":
                ob.color = (0.78, 0.78, 0.78, 1)
    else:
        sh.color_type = "TEXTURE"


def _mapping_tour():
    """Read-only eye-mapping packet: no Blink deformation anywhere."""
    face = next((i for i, r in enumerate(REGIONS) if r["name"].lower().startswith("face")), 0)
    yield 1.0, lambda: (_ui_open(), _build_overlay(), _overlay(False), _shading("texture"), _frame_region(face, REGIONS[face]["views"][0]))
    yield 1.5, lambda: _shot("original painted eyes textured front")
    yield 0.8, lambda: (_overlay(True), _frame_region(face, REGIONS[face]["views"][0]))
    yield 1.2, lambda: _shot("uv contour overlay textured front")
    yield 0.8, lambda: (_shading("clay"), _overlay(False), _frame_region(face, REGIONS[face]["views"][0]))
    yield 1.2, lambda: _shot("clay front")
    yield 0.8, lambda: (_overlay(True), _frame_region(face, REGIONS[face]["views"][0]))
    yield 1.2, lambda: _shot("clay front with overlay")
    yield 0.4, lambda: _shading("texture")
    for i, reg in enumerate(REGIONS):
        if i == face:
            continue
        for view in reg.get("views", []):
            yield 0.8, (lambda i=i, v=view: (_frame_region(i, v), _overlay(True)))
            yield 1.2, (lambda r=reg, v=view: _shot(f"{r['name']} {v['name']}"))
    yield 0.8, lambda: (_overlay(False), _frame())
    yield 1.2, lambda: _shot("final whole")
    yield 0.2, _finish


def _tour():
    """Generator of (delay, action); each action ends with a capture."""
    if IDENT.get("mode") == "eye_mapping":
        yield from _mapping_tour()
        return
    if IDENT.get("mode") == "eye_mapping2":
        yield from _mapping2_tour()
        return
    if IDENT.get("mode") == "eye_mapping3":
        yield from _mapping3_tour()
        return
    if IDENT.get("mode") == "eye_author":
        yield from _author_tour()
        return
    yield 1.0, lambda: (_ui_open(), _frame())
    if IDENT.get("visible_bake_required"):
        # the visible-bake proof is only recorded from a MATERIAL-preview frame, where the baked normal map is actually drawn
        yield 0.8, lambda: _shading("material")
        yield 1.5, lambda: _shot("material preview with the baked normal")
    yield 1.5, lambda: _shot("whole avatar")
    yield 0.3, _texture_color
    for i, reg in enumerate(REGIONS):
        yield 0.8, (lambda i=i: (_neutral(), _frame_region(i)))
        yield 1.2, (lambda r=reg: _shot("region " + r["name"]))
        for view in reg.get("views", []):  # matched wrist views: dorsal / palm / radial / ulnar
            yield 0.8, (lambda i=i, v=view: _frame_region(i, v))
            yield 1.2, (lambda r=reg, v=view: _shot(f"region {r['name']} {v['name']}"))
    face = next((i for i, r in enumerate(REGIONS) if r["name"].lower().startswith(("eye", "face"))), None)
    if face is not None:
        views = REGIONS[face].get("views") or [None]
        for pct in (0, 25, 50, 75, 100):
            for view in views:
                yield 0.8, (lambda v=pct / 100.0, f=face, vw=view: (_frame_region(f, vw), _blink(v)))
                yield 1.2, (lambda p=pct, vw=view: _shot(f"blink {p}pct" + (f" {vw['name']}" if vw else "")))
        yield 0.5, _neutral
    if IDENT.get("source_path"):
        yield 0.8, _compare
        yield 2.5, lambda: _shot("source candidate comparison")
    yield 0.8, lambda: (_hide_source(True), _neutral(), _frame())
    yield 1.2, lambda: _shot("final whole avatar")
    yield 0.2, _finish


def _finish():
    if EVIDENCE:
        EVIDENCE.mkdir(parents=True, exist_ok=True)
        files = {s["file"]: _sha(EVIDENCE / s["file"]) for s in STATE["steps"] if s.get("file") and (EVIDENCE / s["file"]).is_file()}
        bound = IDENT.get("candidate_sha256")
        imp = dict(STATE["import"])
        cand_path = Path(str(IDENT.get("candidate_path", "")))
        if "candidate_file_sha256_at_import" not in imp:  # non-glb candidate: the candidate file was opened, not imported
            imp["candidate_file_sha256_at_import"] = HASH_OK.get("at_open")
            imp["candidate_file_sha256_after"] = _sha(cand_path) if cand_path.is_file() else None
        before, after = imp.get("candidate_file_sha256_at_import"), imp.get("candidate_file_sha256_after")
        inventory = imp.get("imported_object_inventory")
        expected = IDENT.get("expected_inventory")
        inv_match = None
        if expected and inventory and PC:
            inv_match = PC.inventory_matches(expected, {"nodes": inventory.get("nodes"), "materials": inventory.get("materials"),
                                                        "shape_keys": inventory.get("shape_keys")})
        carrier = bpy.data.filepath
        (EVIDENCE / "evidence.json").write_text(json.dumps({
            "preview_id": DATA.get("preview_id"), "identity": IDENT, "steps": STATE["steps"],
            "capture_sha256": files,
            # identity of what was SHOWN: the candidate file hashed before and after the import, against the bound sha256
            "candidate_file_sha256_at_import": before, "candidate_file_sha256_after": after,
            "imported_matches_bound_candidate": bool(before and before == after == bound),
            "imported_object_inventory": inventory,
            "imported_inventory_vs_glb_json": inv_match,
            "incomplete_assembly": INCOMPLETE,
            "source_compare_error": STATE.get("source_error"),
            # the viewer file is only the CARRIER the review ran in (an empty .blend for a .glb candidate); it is NOT the candidate
            "viewer_file_is_carrier": bool(carrier),
            "viewer_carrier_file": carrier,
            "viewer_carrier_file_sha256_on_disk": _sha(carrier) if carrier else None,
            "visible_bake": STATE.get("visible_bake"),
            "note": "Captured by the viewer itself from its own 3D viewport; not desktop capture. Live visibility is not approval."},
            indent=2), "utf-8")


if str(IDENT.get("candidate_path", "")).lower().endswith(".glb"):
    _prepare_glb()
_STEPS = _tour()


def _tick():
    print('[live_preview_view] tick', len(STATE['steps']), flush=True)
    try:
        delay, action = next(_STEPS)
    except StopIteration:
        return None
    except Exception as exc:  # the tour itself failed: still write the evidence of what was captured, with the error, so a board never silently vanishes
        import traceback
        print("[live_preview_view] TOUR ERROR:", traceback.format_exc(), flush=True)
        STATE["steps"].append({"label": "tour error", "error": str(exc)[:300], "file": ""})
        _finish()
        return None
    try:
        action()
    except Exception as exc:  # a failed step is recorded, never fatal
        import traceback
        print("[live_preview_view] STEP ERROR:", traceback.format_exc(), flush=True)
        STATE["steps"].append({"label": "step error", "error": str(exc)[:300], "file": ""})
    return delay


def _blink_slider(self, context):
    _blink_pct(self.af_blink_pct)


for cls in (AF_OT_view, AF_PT_live):
    bpy.utils.register_class(cls)
bpy.types.WindowManager.af_blink_pct = bpy.props.FloatProperty(
    name="Blink %", min=0.0, max=100.0, default=0.0, update=_blink_slider)
if IDENT.get("mode") == "eye_author" and PC:
    CAP["value"] = _blink_capability()
    bpy.types.SpaceView3D.draw_handler_add(_draw_label, (), "WINDOW", "POST_PIXEL")
bpy.app.timers.register(_tick, first_interval=1.5)
