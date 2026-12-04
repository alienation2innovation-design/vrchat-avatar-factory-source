"""Self-driving, READ-ONLY diagnostic tour of a rigged Lord Z candidate (Blender GUI).

Run as: blender <byte-identical view copy of the candidate .blend> --python lordz_diagnostic_view.py -- <identity.json>

Opened by factory.avatar.livepreview.publish (never the immutable candidate).  ONE avatar is visible.  The banner shows the candidate hash, product, lineage and DIAGNOSTIC / NOT APPROVED status.  The tour opens at a readable
whole-avatar distance, then shows both hands (dorsal and palm, all five digits), wrists, cuffs, inner elbows, the mouth interior and fully closed eyelids in neutral and in the states the exact-candidate deformation
verification (arm-v4-runtime/verify.json) names as failing: wrist flex, wrist extend, wrist rotate back, fist, elbow flex 90 and 120, AA viseme and Blink 100.  It ends on the clean whole-avatar front view.

POSES ARE DERIVED FROM THIS RIG FOR VIEWING: palm normal from the finger bones' own resting curl, wrist flexion about palm-normal x hand direction, twist about the hand bone, elbow flexion about cross(upper, lower) tested to close the
elbow.  They are not a re-measurement and not the instrument's own numbers; a pose that cannot be derived is recorded and skipped.  Nothing is saved or authored; captures go to <identity>.evidence/.  Keys: Right/Left next/previous
view, Home = first (whole avatar)."""
import hashlib
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Quaternion, Vector

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
IDENT_FILE = Path(argv[0])
DATA = json.loads(IDENT_FILE.read_text("utf-8"))
IDENT = DATA["identity"]
TOUR_MODE = IDENT.get("tour_mode") or "diagnostic"
LEGACY_HEAD = ["*** LEGACY LEAF CANDIDATE / DIAGNOSTIC / APPEARANCE SUPERSEDED - NOT WHAT LORD Z SHOULD LOOK LIKE ***"]
CANDIDATE04_HEAD = ["*** EXACT REVIEWED ASTRAL DIAMOND candidate04 - read-only DIAGNOSTIC view of the exact source blend with the exact hash-bound material maps - NOT APPROVED ***",
                    "this is the design Gary previously liked: nothing synthesized, masked, tiled or rescaled; placement is not reopened; remaining condition: graininess in the Unity / in-game presentation"]
COMBINED_HEAD = ["*** COMBINED CANDIDATE: approved assembled geometry b328e382 (accepted hands, wrists, separate cuffs) + exact candidate04 appearance replayed on it - read-only DIAGNOSTIC - NOT APPROVED ***",
                 "hands/wrists/cuffs geometry = b328e382 (digest-proved unchanged); clothing appearance = exact candidate04 authoring replay; Blender shading only approximates lilToon"]
GARMENT_HEAD = ["*** GARMENT RECONSTRUCTION CHECKPOINT: newly constructed garments (LEFT) beside their approved Meshy sources (RIGHT) - read-only DIAGNOSTIC - GARMENT_DRAFT, NOT APPROVED ***",
                "source (right) = Meshy master / Meshy cuff, band and arm meshes registered to the body frame; every other statement below is derived from this candidate's measured object inventory"]


def _inherited_visible_objects():
    """Visible mesh objects that are neither approved body parts nor constructed garments (Garment_*): inherited objects with no current geometry/appearance authority.  Enumerated from the OPEN candidate, never asserted."""
    approved = {"Beeruz_Body", "Beeruz_TeethUpper", "Beeruz_TeethLower", "Beeruz_Tongue", "LeftEye", "RightEye"}
    return sorted(o.name for o in bpy.data.objects if o.type == "MESH" and not (o.hide_viewport and o.hide_render) and o.name not in approved and not o.name.startswith(("Garment_", "Trim_", "Ornament_", "SOURCE_", "Meshy")))

PLACEMENT_HEAD = ["*** DIAGNOSTIC - NOT A DESIGN OR PRODUCTION CANDIDATE ***",
                  "exact approved hand and wrist + a clay fit ENVELOPE.  YELLOW = protected boundary (72 sectors) | CYAN = cuff distal edge | RED = gap below 0.5 mm | ORANGE = gap above the allowed maximum | SKY = visible-crease ESTIMATE from the skin shape | MAGENTA = hand covered by the cuff | LIME = intersecting cuff faces (posed benches) | protected hand: teal palm heel / indigo dorsal / brown thumb root / olive fingers / white crease"]
LEGACY_BODY_NOTICE = "LEGACY CLOTHED MESH PAINTED SKIN COLOR — NOT BASE-v1."      # b328e382 and every neutralized-material derivative: never shown as a clean body
_CG = (IDENT.get("clean_gate") or {}).get("verdict") if "IDENT" in globals() and isinstance(IDENT, dict) else None
BASE_HEAD = ["*** BASE-v1 CANDIDATE - PENDING_GARY_VISUAL_REVIEW - NOT APPROVED, NOT FROZEN - " + (("CLEAN-BASE GATE (WHOLE BODY, HEAD INCLUDED): " + str(((IDENT.get("clean_gate") or {}).get("technical_verdict")) or "") + "; READINESS: " + str(((IDENT.get("clean_gate") or {}).get("base_verdict")) or "")) if _CG == "PASS" else ("CLEAN-BASE CENSUS REFUSED: LEGACY CLOTHING CONTENT REMAINS" if _CG else "CLOTHING-FREE STATUS UNVERIFIED")) + " ***",
             "The candidate named below, read-only. RED rings = former join seams. The Gary-approved blueprint is visual direction only; it does not approve this geometry."]
MV_HEAD = ["*** DIAGNOSTIC - THE EXACT MESHY MULTI-VIEW GENERATION (read-only; not a body, not a candidate, not approved) ***",
           "Registered to Lord Z's frame by uniform scale + translation only. BODY-AUTHORITY regions (torso, back, pelvis, legs, neck/hip/ankle transitions) are compared against the approved plates; head, hands, feet, wrists, tail are DIAGNOSTIC EVIDENCE ONLY and are not approved replacements."]
PROTO_HEAD = ["*** CUFF PROTOTYPE (LEFT ONLY) - PENDING_GARY_VISUAL_VERDICT - clean closed constructed cuff, NOT approved ***",
              "BLACK band, GOLD rings/rims/emblem metal, GREEN emerald gems = modeled geometry; BLUE = the raw Meshy source shell shown beside it (shape reference only). Matched views: PROTOTYPE then SOURCE."]
CHOICE_HEAD = ["*** DIAGNOSTIC - CUFF PLACEMENT CHOICE - PENDING_PLACEMENT_DECISION (not a prototype, not a design) ***",
               "BLUE = the exact Meshy cuff, rigid and unmodified (no cut, thickness, ornament or texture), moved only along the forearm axis. Letter = distal-rim station. Pick the one that reads 'directly at the wrist'."]
WB_HEAD = ["*** DIAGNOSTIC - WRIST BOUNDARY CALIBRATION - PENDING_WRIST_BOUNDARY_REVIEW (no cuff, not a design) ***",
           "exact approved hand.  YELLOW = rig-weight seed | ORANGE = radius-profile candidate | SKY = radial-flare candidate | GREEN = RESOLVED (profile+weight or flare+weight agree; profile+flare never did) | MAGENTA = visible-crease estimate (profile+flare agree: none) | GREY = wrist joint plane | TEAL = palm-heel proximal edge | BROWN = thumb-root proximal edge | tall RED = UNRESOLVED sector (too little evidence; never interpolated)"]
FEAS_HEAD = ["*** DIAGNOSTIC_FEASIBILITY (NOT APPROVED, NOT A CANDIDATE): the Meshy cuff GEOMETRY fitted rigidly at the approved wrist, legacy leaf material DISABLED ***",
             "AVATAR: approved hands/wrists base (fixture b328e382 geometry, wrap prototype removed), cuff = neutral clay.  BENCH: RED = NEGATIVE CONTROL (legacy leaf texture, superseded, never used) | GREEN = TARGET (exact reviewed Astral Diamond candidate04 appearance)"]


if TOUR_MODE == "garments":
    _inh = _inherited_visible_objects()
    GARMENT_HEAD = GARMENT_HEAD + list(IDENT.get("banner_derived") or ["(no derived banner was supplied: the publisher is required to supply one)"]) + ([f"PARTIAL - VISUAL APPROVAL REFUSED: inherited visible objects with no current garment authority: {', '.join(_inh)}"] if _inh else ["no inherited visible garment objects were found in the open candidate"])
    STATE_INHERITED = _inh
else:
    STATE_INHERITED = []
BANNER = ((IDENT.get("head_lines") or MV_HEAD) if TOUR_MODE == "mv_review" else (IDENT.get("head_lines") or BASE_HEAD) if TOUR_MODE == "base_v1" else (IDENT.get("head_lines") or PROTO_HEAD) if TOUR_MODE == "cuff_proto" else (IDENT.get("head_lines") or CHOICE_HEAD) if TOUR_MODE == "cuff_choice" else (IDENT.get("head_lines") or WB_HEAD) if TOUR_MODE == "wrist_boundary" else (IDENT.get("head_lines") or PLACEMENT_HEAD) if TOUR_MODE == "cuff_placement" else (IDENT.get("head_lines") or FEAS_HEAD) if TOUR_MODE == "cuff_feasibility" else GARMENT_HEAD if TOUR_MODE == "garments" else COMBINED_HEAD if TOUR_MODE == "combined" else CANDIDATE04_HEAD if TOUR_MODE == "candidate04" else LEGACY_HEAD) + ([] if TOUR_MODE in ("base_v1", "mv_review") else [LEGACY_BODY_NOTICE]) + DATA["banner"].splitlines()
if IDENT.get("wip"):
    BANNER = ["*** DIAGNOSTIC_WIP: work in progress, NOT approval, replaces no gate ***",
              "phase: " + str(IDENT["wip"].get("phase")) + "   |   next visible update: " + str(IDENT["wip"].get("next_visible_update"))] + BANNER
EVIDENCE = IDENT_FILE.with_name(IDENT_FILE.name.replace(".identity.json", ".evidence"))
STATE = {"steps": [], "label": "", "item": -1, "errors": [], "skipped": [], "derived": {}}
ITEMS = []
SIDES = ("Left", "Right")
DIGITS = ("Thumb", "Index", "Middle", "Ring", "Little")


def view3d():
    for win in bpy.context.window_manager.windows:
        for area in win.screen.areas:
            if area.type == "VIEW_3D":
                return win, area
    return None, None


def objs():
    return bpy.data.objects


def arm():
    return next(o for o in bpy.data.objects if o.type == "ARMATURE")


def body():
    return bpy.data.objects["Beeruz_Body"]


def bone_w(name, end="head"):
    a = arm()
    b = a.data.bones[name]
    return a.matrix_world @ (b.head_local if end == "head" else b.tail_local)


def dir_w(name):
    return (bone_w(name, "tail") - bone_w(name, "head")).normalized()


def reset_pose():
    for pb in (next((o for o in bpy.data.objects if o.type == "ARMATURE"), None).pose.bones if any(o.type == "ARMATURE" for o in bpy.data.objects) else []):
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = Quaternion((1, 0, 0, 0))
        pb.location = (0, 0, 0)
        pb.scale = (1, 1, 1)
    for o in bpy.data.objects:
        k = getattr(o.data, "shape_keys", None)
        if k:
            for kb in k.key_blocks:
                if kb.name != "Basis":
                    kb.value = 0.0
    bpy.context.view_layer.update()


def rot_bone(name, axis_world, deg):
    """Rotate pose bone `name` about a WORLD axis through its own head, as a delta in its local space."""
    a = arm()
    pb = a.pose.bones[name]
    bone = a.data.bones[name]
    axis_arm = a.matrix_world.to_3x3().inverted() @ Vector(axis_world)
    local = (bone.matrix_local.to_3x3().inverted() @ axis_arm).normalized()
    pb.rotation_mode = "QUATERNION"
    pb.rotation_quaternion = pb.rotation_quaternion @ Quaternion(local, math.radians(deg))


def derive():
    """Per-side viewing axes from the rig's own geometry.  Returns {} entries with an error string where a derivation is not possible."""
    out = {}
    for s in SIDES:
        try:
            hd = dir_w(f"{s}Hand")
            idx_h = bone_w(f"{s}IndexProximal")
            lit_h = bone_w(f"{s}LittleProximal")
            n = hd.cross(lit_h - idx_h).normalized()
            curl = bone_w(f"{s}IndexDistal", "tail") - idx_h
            curl -= dir_w(f"{s}IndexProximal") * curl.dot(dir_w(f"{s}IndexProximal"))
            if curl.dot(n) > 0:
                n = -n        # checked on the exact candidate's render: the resting-claw side of the finger bones is the DORSAL side here, so the palm normal is the opposite
            out[s] = {"palm_normal": n, "hand_dir": hd, "flex_axis": n.cross(hd).normalized(), "ok": True}
        except Exception as exc:
            out[s] = {"ok": False, "error": str(exc)[:160]}
    if out.get("Left", {}).get("ok") and out.get("Right", {}).get("ok"):
        nl = out["Left"]["palm_normal"]   # the finger-curl rule can pick the dorsal side on the Right; the Right palm normal is the Left's mirrored in X
        nr = Vector((-nl.x, nl.y, nl.z)).normalized()
        out["Right"].update(palm_normal=nr, flex_axis=nr.cross(out["Right"]["hand_dir"]).normalized())
    return out


AX = {}


def curl_sign(side, digit, link):
    """+1/-1 so that a positive rotation about the digit's curl axis moves the link's tip toward the palm normal."""
    a = AX[side]
    name = f"{side}{digit}{link}"
    bdir = dir_w(name)
    ax = a["palm_normal"].cross(bdir).normalized()
    tip0 = bone_w(name, "tail")
    head = bone_w(name, "head")
    v = tip0 - head
    moved = Matrix.Rotation(math.radians(10.0), 3, ax) @ v
    return ax if (moved - v).dot(a["palm_normal"]) > 0 else -ax


def pose_fist(side):
    a = AX[side]
    for d in DIGITS:
        angs = (30.0, 40.0, 35.0) if d == "Thumb" else (80.0, 95.0, 70.0)
        for link, deg in zip(("Proximal", "Intermediate", "Distal"), angs):
            rot_bone(f"{side}{d}{link}", curl_sign(side, d, link), deg)
        bpy.context.view_layer.update()


def pose_wrist(side, flex=0.0, twist=0.0, dev=0.0, radial=None):
    a = AX[side]
    if flex:
        sgn = 1.0
        h = f"{side}Hand"
        tip = bone_w(f"{side}MiddleDistal", "tail")
        head = bone_w(h)
        moved = Matrix.Rotation(math.radians(10.0), 3, a["flex_axis"]) @ (tip - head)
        sgn = 1.0 if (moved - (tip - head)).dot(a["palm_normal"]) > 0 else -1.0       # + flex = palm toward forearm (fingertips toward the palm side)
        rot_bone(h, a["flex_axis"] * sgn, flex)
    if twist:
        rot_bone(f"{side}Hand", a["hand_dir"], twist)
    if dev:                                       # + dev = toward the radial (thumb) side: fingertips swing about the palm normal; the sign is probed against the radial direction
        h = f"{side}Hand"
        tip = bone_w(f"{side}MiddleDistal", "tail")
        head = bone_w(h)
        rd = Vector(radial) if radial is not None else Vector((1.0 if side == "Left" else -1.0, 0, 0))
        moved = Matrix.Rotation(math.radians(10.0), 3, a["palm_normal"]) @ (tip - head)
        sgn = 1.0 if (moved - (tip - head)).dot(rd) > 0 else -1.0
        rot_bone(h, a["palm_normal"] * sgn, dev)
    bpy.context.view_layer.update()


def pose_elbow(side, deg):
    up, lo = f"{side}UpperArm", f"{side}LowerArm"
    ud, ld = dir_w(up), dir_w(lo)
    bend = math.degrees(ud.angle(ld))
    if bend < 1.0:
        raise RuntimeError(f"{side} upper/lower arm are {bend:.2f} deg apart: elbow flexion axis not derivable")
    flex = ud.cross(ld).normalized()
    wrist = bone_w(lo, "tail")
    head = bone_w(lo)
    probe = Matrix.Rotation(math.radians(10.0), 3, flex) @ (wrist - head) + head
    if (probe - bone_w(up)).length > (wrist - bone_w(up)).length:
        flex = -flex
    rot_bone(lo, flex, deg)
    bpy.context.view_layer.update()


def set_key(obj_name, key, v):
    o = bpy.data.objects.get(obj_name)
    k = getattr(o.data, "shape_keys", None) if o else None
    if k and key in k.key_blocks:
        k.key_blocks[key].value = v
        return True
    return False


def facing():
    if TOUR_MODE == "mv_review":
        return Vector((0, -1, 0))                 # the registered Meshy frame faces -Y like Lord Z; the scene has no armature or eyes to derive it from
    eyes = [objs()[n] for n in ("LeftEye", "RightEye", "Eye_left", "Eye_right") if n in objs()]
    mid = sum((o.matrix_world.translation for o in eyes), Vector()) / max(len(eyes), 1)
    head = bone_w("Head") if "Head" in arm().data.bones else mid
    f = Vector((mid.x - head.x, mid.y - head.y, 0.0))
    if f.length < 1e-6:
        f = Vector((0, -1, 0))
    return f.normalized()


def center(names):
    """Centre of the objects' GEOMETRY (bounding box), never their origin (several objects keep their origin at the world origin)."""
    lo, hi = bbox_of(list(names))
    return (lo + hi) * 0.5


def repath_images():
    """The view copy sits in another folder, so blend-relative image paths no longer resolve (magenta = missing texture).  Point each missing image at the same file relative to the ORIGINAL candidate's folder (in memory only)."""
    import os
    base = Path(IDENT.get("origin_dir") or Path(IDENT["candidate_path"]).parent)
    fixed = []
    for im in bpy.data.images:
        fp = im.filepath
        if not fp or im.packed_file or im.source != "FILE":
            continue
        if os.path.exists(bpy.path.abspath(fp)):
            continue
        rel = fp[2:] if fp.startswith("//") else fp
        cand = Path(os.path.normpath(str(base / rel)))
        if cand.is_file():
            im.filepath = str(cand)
            im.reload()
            fixed.append(im.name)
    STATE["repathed_images"] = fixed


def bbox_of(names):
    pts = []
    for n in names:
        o = objs().get(n)
        if o:
            pts += [o.matrix_world @ Vector(c) for c in o.bound_box]
    lo = Vector((min(p[i] for p in pts) for i in range(3)))
    hi = Vector((max(p[i] for p in pts) for i in range(3)))
    return lo, hi


def cam(target, direction, dist):
    win, area = view3d()
    r3d = area.spaces[0].region_3d
    r3d.view_perspective = "PERSP"
    r3d.view_location = Vector(target)
    r3d.view_distance = dist
    r3d.view_rotation = Vector(direction).normalized().to_track_quat("Z", "Y")
    area.spaces[0].clip_start = 0.001


def shading(kind):
    win, area = view3d()
    sh = area.spaces[0].shading
    if kind == "textured":
        sh.type = "MATERIAL"
    else:
        sh.type = "SOLID"
        sh.light = "STUDIO"
        if TOUR_MODE in ("garments", "cuff_feasibility", "cuff_placement", "wrist_boundary", "cuff_choice", "cuff_proto", "base_v1", "mv_review"):
            sh.color_type = "OBJECT"        # garments are coloured per object so each is identifiable against the body and the source
        else:
            sh.color_type = "SINGLE"
            sh.single_color = (0.74, 0.74, 0.74)
        sh.show_cavity = False
    if kind == "weights":
        sh.type = "SOLID"
        sh.color_type = "VERTEX"
    area.spaces[0].overlay.show_wireframes = kind == "wire"


def build_items():
    F = facing()
    Z = Vector((0, 0, 1))
    R = F.cross(Z).normalized()          # the avatar's own left when looking at its front is -R; sides are named from bones
    lo, hi = bbox_of([o.name for o in bpy.data.objects if o.type == "MESH"])
    height = hi.z - lo.z
    mid = (lo + hi) * 0.5
    eyes = center(["LeftEye", "RightEye"])
    mouth = center(["Beeruz_TeethUpper", "Beeruz_TeethLower", "Beeruz_Tongue"])
    items = []

    def add(id_, label, shade, target, direction, dist, setup=None, pose=None):
        items.append({"id": id_, "label": label, "shade": shade, "target": Vector(target), "dir": Vector(direction), "dist": dist, "setup": setup})
    add("whole-front", "WHOLE AVATAR front, neutral", "textured", mid, F, height * 1.35)
    add("whole-back", "WHOLE AVATAR back, neutral", "textured", mid, -F, height * 1.35)
    add("whole-side", "WHOLE AVATAR side, neutral", "textured", mid, R, height * 1.35)
    for s in SIDES:
        a = AX.get(s, {})
        if not a.get("ok"):
            STATE["skipped"].append(f"{s}: axes not derivable: {a.get('error')}")
            continue
        hc = (bone_w(f"{s}Hand") + bone_w(f"{s}MiddleDistal", "tail")) * 0.5
        wr = bone_w(f"{s}Hand")
        n = a["palm_normal"]
        cuff = center([f"{s}ForearmCuff"]) if f"{s}ForearmCuff" in objs() else wr
        el = bone_w(f"{s}LowerArm")
        add(f"{s}-hand-palm", f"{s.upper()} hand PALM, five digits, neutral", "textured", hc, n, 0.34)
        add(f"{s}-hand-dorsal", f"{s.upper()} hand DORSAL, five digits, neutral", "textured", hc, -n, 0.34)
        add(f"{s}-hand-clay", f"{s.upper()} hand dorsal, CLAY, neutral", "clay", hc, -n, 0.42)
        add(f"{s}-hand-wire", f"{s.upper()} hand dorsal, WIREFRAME, neutral", "wire", hc, -n, 0.42)
        add(f"{s}-wrist-cuff", f"{s.upper()} wrist and cuff, neutral", "textured", (wr + cuff) * 0.5, -n, 0.30)
        add(f"{s}-wrist-cuff-side", f"{s.upper()} wrist and cuff from the thumb side, neutral", "textured", (wr + cuff) * 0.5, a["flex_axis"], 0.30)
        add(f"{s}-wrist-flex", f"{s.upper()} wrist FLEX 50 (known failing: cuff/palm clipping)", "textured", wr, a["flex_axis"], 0.34, lambda s=s: pose_wrist(s, flex=50.0))
        add(f"{s}-wrist-extend", f"{s.upper()} wrist EXTEND 50 (known failing: cuff/palm clipping)", "textured", wr, a["flex_axis"], 0.34, lambda s=s: pose_wrist(s, flex=-50.0))
        add(f"{s}-wrist-extend-clay", f"{s.upper()} wrist EXTEND 50, CLAY", "clay", wr, a["flex_axis"], 0.34, lambda s=s: pose_wrist(s, flex=-50.0))
        add(f"{s}-wrist-rotate-back", f"{s.upper()} wrist ROTATE BACK 80 (known failing: seam girth 0.80 Left)", "textured", wr, a["flex_axis"], 0.30, lambda s=s: pose_wrist(s, twist=-80.0))
        add(f"{s}-wrist-rotate-back-palm", f"{s.upper()} wrist ROTATE BACK 80, palm side", "textured", wr, n, 0.30, lambda s=s: pose_wrist(s, twist=-80.0))
        add(f"{s}-fist", f"{s.upper()} FIST, side view (known failing: middle/palm clipping)", "textured", hc, a["flex_axis"], 0.30, lambda s=s: pose_fist(s))
        add(f"{s}-fist-palm", f"{s.upper()} FIST, palm side", "textured", hc, n, 0.30, lambda s=s: pose_fist(s))
        add(f"{s}-fist-clay", f"{s.upper()} FIST side view, CLAY", "clay", hc, a["flex_axis"], 0.30, lambda s=s: pose_fist(s))
        add(f"{s}-elbow-neutral", f"{s.upper()} inner elbow, neutral", "textured", el, F, 0.42)
        add(f"{s}-elbow-90", f"{s.upper()} elbow FLEX 90 (known failing: self-intersection)", "textured", el, R if s == "Left" else -R, 0.5, lambda s=s: pose_elbow(s, 90.0))
        add(f"{s}-elbow-120", f"{s.upper()} elbow FLEX 120 (known failing: self-intersection)", "textured", el, R if s == "Left" else -R, 0.5, lambda s=s: pose_elbow(s, 120.0))
        add(f"{s}-elbow-120-clay", f"{s.upper()} elbow FLEX 120, CLAY", "clay", el, R if s == "Left" else -R, 0.5, lambda s=s: pose_elbow(s, 120.0))
    add("mouth-neutral", "MOUTH, neutral", "textured", mouth, F, 0.22)
    add("mouth-aa", "MOUTH interior, AA viseme (known open: interior fan and colour streaks)", "textured", mouth, F, 0.22, lambda: set_key("Beeruz_Body", "vrc.v_aa", 1.0))
    add("mouth-aa-clay", "MOUTH interior, AA viseme, CLAY", "clay", mouth, F, 0.22, lambda: set_key("Beeruz_Body", "vrc.v_aa", 1.0))
    add("mouth-aa-wire", "MOUTH interior, AA viseme, WIREFRAME", "wire", mouth, F, 0.22, lambda: set_key("Beeruz_Body", "vrc.v_aa", 1.0))
    add("eyes-neutral", "EYES, neutral", "textured", eyes, F, 0.34)
    add("eyes-blink-100", "EYELIDS fully closed, Blink 100 (known open: green iris gaps)", "textured", eyes, F, 0.34, lambda: set_key("Beeruz_Body", "Blink", 1.0))
    add("eyes-blink-100-clay", "EYELIDS fully closed, Blink 100, CLAY", "clay", eyes, F, 0.34, lambda: set_key("Beeruz_Body", "Blink", 1.0))
    add("eyes-blink-100-wire", "EYELIDS fully closed, Blink 100, WIREFRAME", "wire", eyes, F, 0.34, lambda: set_key("Beeruz_Body", "Blink", 1.0))
    add("whole-front-final", "WHOLE AVATAR front, neutral (clean)", "textured", mid, F, height * 1.35)
    return items


def setup_candidate04():
    """The EXACT reviewed Astral Diamond candidate04 material override, applied in memory to the view copy of the exact source blend (receipt: source_material_override_only RemeshPBRLil; geometry, UV, rig and shapes unchanged).
    Every map is the hash-bound file from the vault manifest; nothing is synthesized, masked, tiled or rescaled.  Nothing is saved."""
    files = IDENT["appearance_files"]
    for name, f in files.items():
        if hashlib.sha256(Path(f["path"]).read_bytes()).hexdigest() != f["sha256"]:
            raise RuntimeError(f"{name} does not hash to its bound sha256")
    mat = bpy.data.materials["Remesh_PBR"]
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")

    def load(name, color):
        im = bpy.data.images.load(files[name]["path"], check_existing=False)
        im.colorspace_settings.name = color
        n = nt.nodes.new("ShaderNodeTexImage")
        n.image = im
        return n
    base, norm, emi, met, smo = load("diamond_base", "sRGB"), load("diamond_normal", "Non-Color"), load("diamond_emission", "sRGB"), load("diamond_metal", "Non-Color"), load("diamond_smooth", "Non-Color")
    for sock in ("Base Color", "Metallic", "Roughness", "Normal", "Emission Color"):
        for l in list(bsdf.inputs[sock].links):
            nt.links.remove(l)
    nt.links.new(base.outputs["Color"], bsdf.inputs["Base Color"])
    nm = nt.nodes.new("ShaderNodeNormalMap")
    nt.links.new(norm.outputs["Color"], nm.inputs["Color"])
    nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    sep_m = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(met.outputs["Color"], sep_m.inputs["Color"])
    nt.links.new(sep_m.outputs["Red"], bsdf.inputs["Metallic"])
    sep_s = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(smo.outputs["Color"], sep_s.inputs["Color"])
    inv = nt.nodes.new("ShaderNodeMath")
    inv.operation = "SUBTRACT"
    inv.inputs[0].default_value = 1.0
    nt.links.new(sep_s.outputs["Red"], inv.inputs[1])
    nt.links.new(inv.outputs[0], bsdf.inputs["Roughness"])
    nt.links.new(emi.outputs["Color"], bsdf.inputs["Emission Color"])
    bsdf.inputs["Emission Strength"].default_value = 1.0
    STATE["candidate04"] = {"maps": {k: v["sha256"] for k, v in files.items()}, "material": "Remesh_PBR", "note": "Blender approximation of the Unity RemeshPBRLil override using the exact maps; shading differs from lilToon"}


def build_candidate04_items():
    F = facing()
    Z = Vector((0, 0, 1))
    R = F.cross(Z).normalized()
    lo, hi = bbox_of([o.name for o in bpy.data.objects if o.type == "MESH"])
    height = hi.z - lo.z
    mid = (lo + hi) * 0.5
    chest, uchest, hips = bone_w("Chest"), bone_w("UpperChest"), bone_w("Hips")
    thigh = (bone_w("LeftUpperLeg") + bone_w("RightUpperLeg")) * 0.5
    knee = (bone_w("LeftLowerLeg") + bone_w("RightLowerLeg")) * 0.5
    cams = [("whole-front", "WHOLE front", mid, F, height * 1.35), ("whole-back", "WHOLE back", mid, -F, height * 1.35), ("whole-side", "WHOLE side", mid, R, height * 1.35),
            ("head-front", "HEAD and collar", bone_w("Head"), F, 0.55), ("vest-front", "VEST / chest front, close", chest, F, 0.55), ("vest-back", "BACK, close", uchest, -F, 0.60),
            ("hips-front", "WAIST / hips front, close", hips, F, 0.70), ("trousers-front", "TROUSERS front", thigh, F, 0.95), ("trousers-back", "TROUSERS back", thigh, -F, 0.95),
            ("trousers-side", "TROUSERS side", knee, R, 0.95)]
    for side in ("Left", "Right"):
        cams.append((f"{side}-forearm-front", f"{side.upper()} forearm and wrist, front", (bone_w(f"{side}LowerArm") + bone_w(f"{side}Hand")) * 0.5, F, 0.45))
        cams.append((f"{side}-forearm-back", f"{side.upper()} forearm and wrist, back", (bone_w(f"{side}LowerArm") + bone_w(f"{side}Hand")) * 0.5, -F, 0.45))
    items = [{"id": cid, "label": f"{label} | EXACT candidate04 (hash-bound maps)", "shade": "textured", "target": Vector(t), "dir": Vector(d), "dist": dist, "setup": None} for cid, label, t, d, dist in cams]
    items.append({"id": "final-whole-front", "label": "WHOLE front | EXACT candidate04 (clean)", "shade": "textured", "target": Vector(mid), "dir": Vector(F), "dist": height * 1.35, "setup": None})
    return items


GARMENT_NAMES = ["Garment_Collar", "Garment_Cuff_Left", "Garment_Cuff_Right", "Trim_Cuff_Left_Rings", "Trim_Cuff_Right_Rings", "Ornament_Cuff_Left_Gems", "Ornament_Cuff_Right_Gems", "Garment_Wrap_Left", "Garment_Wrap_Right", "Garment_Armband_Left", "Garment_Armband_Right", "Garment_Trousers", "Garment_Belt", "Garment_Vest", "Garment_Stole_Front", "Garment_Stole_Back",
                 "Ornament_Belt_Mount", "Ornament_Belt_Medallion", "Trim_Belt_Border", "Garment_Trousers_Skirt", "Garment_Trousers_LegL", "Garment_Trousers_LegR"]


def setup_garments():
    """Place the approved Meshy SOURCES beside the candidate (in memory only): the registered master (its own texture) and the Meshy cuff / band / arm meshes, all offset by +X so a matched camera sees candidate and source together."""
    src = IDENT["source_assets"]
    dx = Vector((src["offset_x"], 0, 0))
    with bpy.data.libraries.load(src["master_blend"], link=False) as (a, b):
        names = list(a.objects)
        b.objects = list(names)
    for n, o in zip(names, b.objects):
        if o is not None and n == src["master_object"]:
            o.location = Vector(src["master_translation"]) + dx
            bpy.context.scene.collection.objects.link(o)
            o.name = "SOURCE_Meshy_master"
    with bpy.data.libraries.load(src["arm_source_blend"], link=False) as (a, b):
        names = list(a.objects)
        b.objects = list(names)
    for n, o in zip(names, b.objects):
        if o is not None and n in src["arm_objects"]:
            o.location = dx
            bpy.context.scene.collection.objects.link(o)
            o.name = "SOURCE_" + n
    pal = [(0.85, 0.55, 0.30, 1), (0.40, 0.70, 0.85, 1), (0.60, 0.85, 0.45, 1), (0.85, 0.45, 0.70, 1), (0.90, 0.85, 0.40, 1), (0.55, 0.50, 0.90, 1), (0.45, 0.85, 0.75, 1), (0.85, 0.40, 0.40, 1), (0.70, 0.60, 0.40, 1)]
    for k, n in enumerate(GARMENT_NAMES):
        if n in objs():
            objs()[n].color = pal[k % len(pal)]
    for o in bpy.data.objects:
        if o.type == "MESH" and o.name not in GARMENT_NAMES:
            o.color = (0.66, 0.64, 0.70, 1) if not o.name.startswith("SOURCE_") else (0.55, 0.62, 0.58, 1)
    STATE["garments"] = {"source_offset_x": src["offset_x"], "garments_present": [n for n in GARMENT_NAMES if n in objs()]}


def cuff_regions(F, Z, R, wl, wr):
    """Matched close views of each reconstructed cuff (candidate beside its own Meshy source, same camera): front, back, radial (away from the body), ulnar (body side), oblique, and both rims.  The cuff frame is the one the builder recorded on the object (mid-point, distal axis)."""
    out = []
    for side, sgn, fallback in (("Left", 1.0, wl), ("Right", -1.0, wr)):
        o = objs().get(f"Garment_Cuff_{side}")
        if o is not None and "af_frame_origin" in o:
            c = Vector(o["af_frame_origin"])
            ax = Vector(o["af_frame_axis_distal"]).normalized()
        else:
            c, ax = fallback, dir_w(f"{side}LowerArm")
        X = Vector((sgn, 0, 0))                                         # the avatar's outward side for this arm; the camera sits at target + dir * dist
        key = side.lower()
        out += [(f"cuff-{key}", f"{side.upper()} forearm CUFF front", c, F, 0.30), (f"cuff-{key}-back", f"{side.upper()} forearm CUFF back", c, -F, 0.30), (f"cuff-{key}-radial", f"{side.upper()} forearm CUFF radial (outer) side", c, X, 0.30),
                (f"cuff-{key}-ulnar", f"{side.upper()} forearm CUFF ulnar (body) side", c, -X, 0.26), (f"cuff-{key}-oblique", f"{side.upper()} forearm CUFF oblique", c, (F * 0.7 + X * 0.7), 0.30),
                (f"cuff-{key}-distal-rim", f"{side.upper()} forearm CUFF distal rim (hand side)", c + ax * 0.05, (ax * 0.7 + F * 0.5 + X * 0.2), 0.26), (f"cuff-{key}-proximal-rim", f"{side.upper()} forearm CUFF proximal rim (elbow side)", c - ax * 0.05, (-ax * 0.7 + F * 0.5 + X * 0.2), 0.26)]
    return out


BENCH_PREFIXES = ("NEGCTRL_", "TARGET_", "LABEL_NEGCTRL", "LABEL_TARGET")


def feas_visibility(show_bench, bench_only):
    for o in bpy.data.objects:
        if o.type not in ("MESH", "FONT"):
            continue
        is_bench = o.name.startswith(BENCH_PREFIXES)
        if bench_only:
            o.hide_set(not is_bench)
        else:
            o.hide_set(is_bench and not show_bench)


def build_feas_items():
    """DIAGNOSTIC_FEASIBILITY tour: whole avatar, then per side the fitted Meshy cuff at the wrist (front/back/radial/ulnar x textured/clay/wire),
    the three-up comparison (fit | NEGATIVE CONTROL | TARGET) and the bench close-ups.  Everything is the scene authored by lordz_cuff_feasibility_scene.py."""
    F = facing()
    for o in bpy.data.objects:
        if o.type == "MESH":
            o.color = (0.30, 0.52, 0.95, 1) if o.name.startswith(("Cuff_Meshy_Fit", "Garment_Cuff_")) else (0.9, 0.9, 0.9, 1) if o.name.startswith(BENCH_PREFIXES) else (0.72, 0.64, 0.74, 1)
    lo, hi = bbox_of([n for n in objs().keys() if objs()[n].type == "MESH" and not n.startswith(BENCH_PREFIXES)])
    mid, height = (lo + hi) * 0.5, hi.z - lo.z
    items = []

    def add(id_, label, shade, target, direction, dist, show_bench=False, bench_only=False):
        items.append({"id": id_, "label": label, "shade": shade, "target": Vector(target), "dir": Vector(direction), "dist": dist, "setup": (lambda sb=show_bench, bo=bench_only: feas_visibility(sb, bo))})
    add("whole-front", "WHOLE AVATAR front: Meshy cuffs fitted at the wrists (diagnostic)", "clay", mid, F, height * 1.35)
    add("whole-back", "WHOLE AVATAR back", "clay", mid, -F, height * 1.35)
    for s_ in SIDES:
        sgn = 1.0 if s_ == "Left" else -1.0
        fit = objs().get(f"Cuff_Meshy_Fit_{s_}") or objs().get(f"Garment_Cuff_{s_}")
        if fit is None:
            STATE["skipped"].append(f"{s_}: no on-arm cuff in this scene")
            continue
        if "af_frame_origin" in fit:
            c = Vector(fit["af_frame_origin"]) - Vector(fit["af_frame_axis_distal"]) * 0.05
        else:
            c = center([fit.name])
        X = Vector((sgn, 0, 0))
        add(f"{s_}-whole-context", f"{s_.upper()} arm in whole-avatar context, cuff at the wrist", "clay", mid, F + X * 0.9, height * 1.0)
        add(f"{s_}-threeup", f"{s_.upper()}: FIT (avatar, left) | RED NEGATIVE CONTROL legacy leaf | GREEN TARGET Astral Diamond", "textured", (sgn * 0.95, 0.0, 1.0), F, 1.7, show_bench=True)
        for k, (dname, d) in enumerate((("front", F), ("back", -F), ("radial", X), ("ulnar", -X))):
            for shade, tag in (("clay", "CLAY"), ("wire", "WIREFRAME"), ("textured", "TEXTURED (legacy material disabled: neutral)")):
                add(f"{s_}-cuff-{dname}-{shade}", f"{s_.upper()} cuff at the wrist, {dname.upper()}, {tag}", shade, c, d, 0.30)
        add(f"{s_}-neg-textured", f"{s_.upper()} NEGATIVE CONTROL: legacy Meshy cuff with its LEAF texture (superseded, never used)", "textured", (sgn * 1.0, -0.02, 1.0), F, 0.34, bench_only=True)
        add(f"{s_}-neg-clay", f"{s_.upper()} NEGATIVE CONTROL clay (the geometry is what is kept)", "clay", (sgn * 1.0, -0.02, 1.0), F, 0.34, bench_only=True)
        add(f"{s_}-target-textured", f"{s_.upper()} TARGET: Astral Diamond candidate04 appearance on its own coarse band", "textured", (sgn * 1.35, -0.02, 1.0), F, 0.28, bench_only=True)
        add(f"{s_}-target-wire", f"{s_.upper()} TARGET wireframe: candidate04's coarse geometry", "wire", (sgn * 1.35, -0.02, 1.0), F, 0.28, bench_only=True)
    add("whole-front-final", "WHOLE AVATAR front (clean)", "clay", mid, F, height * 1.35)
    return items


def proto_visibility(mode):
    """mode: "proto" shows the avatar and the constructed cuff only; "source" shows only the raw Meshy source shell on its bench."""
    for o in bpy.data.objects:
        if o.type not in ("MESH", "FONT"):
            continue
        is_bench = o.name.startswith(("BENCH_", "LABEL_BENCH"))
        o.hide_set(is_bench if mode == "proto" else not is_bench)


def build_proto_items():
    """CUFF PROTOTYPE tour: matched palm, dorsal, radial and ulnar views (prototype, then the unmodified Meshy source in the SAME camera frame), clay/textured/wire of the neutral dorsal view and the worst measured pose.
    Everything is read from the scene authored by lordz_cuff_proto_scene.py (scene property proto_view)."""
    F = facing()
    sc = bpy.context.scene
    pv = json.loads(sc["proto_view"])
    c = Vector(pv["center_m"])
    off = Vector(pv["bench_offset_m"])
    X = Vector(sc["wb_radial"]).normalized()
    palm = Vector(sc["wb_palm_normal"]).normalized()
    colours = {"Garment_Cuff_Left": (0.10, 0.10, 0.12, 1), "Trim_Cuff_Left": (0.80, 0.56, 0.12, 1), "Ornament_Cuff_Left": (0.10, 0.75, 0.30, 1), "BENCH_MeshySource": (0.30, 0.52, 0.95, 1)}
    for o in bpy.data.objects:
        if o.type == "MESH":
            o.color = next((v for k, v in colours.items() if o.name.startswith(k)), (0.72, 0.64, 0.74, 1))
    lo, hi = bbox_of([n for n in objs().keys() if objs()[n].type == "MESH" and not n.startswith(("BENCH_",))])
    mid, height = (lo + hi) * 0.5, hi.z - lo.z
    items = []

    def add(id_, label, shade, target, direction, dist, mode, pose=None):
        def setup(m=mode, ps=pose):
            proto_visibility(m)
            if ps:
                pose_wrist("Left", flex=ps.get("flex", 0.0), dev=ps.get("dev", 0.0), radial=X)
        items.append({"id": id_, "label": label, "shade": shade, "target": Vector(target), "dir": Vector(direction), "dist": dist, "setup": setup})
    add("whole-front", "WHOLE AVATAR front: constructed left cuff on the exact approved hand", "textured", mid, F, height * 1.35, "proto")
    views = (("neutral-palm", palm), ("neutral-dorsal", -palm), ("neutral-radial", X), ("neutral-ulnar", -X))
    for name, d in views:
        add(f"proto-{name}", f"PROTOTYPE {name.upper().replace('-', ' ')} (matched camera)", "textured", c, d, 0.26, "proto")
        add(f"source-{name}", f"MESHY SOURCE {name.upper().replace('-', ' ')} (raw shell, same camera frame)", "clay", c + off, d, 0.26, "source")
    for shade, tag in (("clay", "CLAY"), ("wire", "WIREFRAME"), ("textured", "TEXTURED")):
        add(f"proto-dorsal-{shade}", f"PROTOTYPE neutral DORSAL {tag}", shade, c, -palm, 0.26, "proto")
        add(f"source-dorsal-{shade}", f"MESHY SOURCE neutral DORSAL {tag}", shade, c + off, -palm, 0.26, "source")
    w = pv["worst"]
    wdir = -palm if w.get("flex") else X                 # flexion is judged from the dorsal side, deviation from the radial side
    add("proto-worst", f"PROTOTYPE worst measured pose: {w['name']} ({w['detail']})", "textured", c, wdir, 0.26, "proto", {"flex": w.get("flex", 0.0), "dev": w.get("dev", 0.0)})
    add("whole-front-final", "WHOLE AVATAR front (clean)", "textured", mid, F, height * 1.35, "proto")
    STATE["cuff_proto"] = pv
    return items


def swing(bone, axis, deg, toward):
    """Rotate a pose bone about a WORLD axis so that its tail moves toward `toward` (the sign is probed, never assumed)."""
    head, tail = bone_w(bone), bone_w(bone, "tail")
    v0 = tail - head
    moved = Matrix.Rotation(math.radians(10.0), 3, Vector(axis)) @ v0
    sgn = 1.0 if (moved - v0).dot(Vector(toward)) > 0 else -1.0
    rot_bone(bone, Vector(axis) * sgn, deg)
    bpy.context.view_layer.update()


def base_visibility(joins, shorts=True):
    for o in bpy.data.objects:
        if o.name.startswith("JOIN_"):
            o.hide_set(not joins)
        elif o.name == "TEMP_Shorts":
            o.hide_set(not shorts)


def build_base_items():
    """BASE-v1 review tour (candidate 2 and later): the whole body from five directions in clay and textured, wireframe and weights, one set per Gary verdict region (head, arms_hands, torso, legs_feet), every anatomical join,
    neutral pose and bilateral poses.  Read from the scene authored by base_v1_scene.py (scene property bv1).  TEMP_Shorts (if present) is shown in whole-body views and hidden in the torso and legs close-ups."""
    F = facing()
    X = Vector((1, 0, 0))
    bv = json.loads(bpy.context.scene["bv1"])
    for o in bpy.data.objects:
        if o.type == "MESH":
            o.color = (0.74, 0.74, 0.78, 1) if not o.name.startswith("JOIN_") else (1, 0.1, 0.1, 1)
        if o.name == "TEMP_Shorts":
            o.color = (0.2, 0.2, 0.22, 1)
    lo, hi = bbox_of([n for n in objs().keys() if objs()[n].type == "MESH" and not n.startswith("JOIN_") and n != "TEMP_Shorts"])
    mid, height = (lo + hi) * 0.5, hi.z - lo.z
    items = []

    def add(id_, label, shade, target, direction, dist, joins=False, pose=None, shorts=True):
        def setup(j=joins, ps=pose, sh=shorts):
            base_visibility(j, sh)
            if ps:
                ps()
        items.append({"id": id_, "label": label, "shade": shade, "target": Vector(target), "dir": Vector(direction), "dist": dist, "setup": setup})
    if bv.get("repairs_first"):                                    # the repaired throat, both armpits and both ankles come first, each in clay, textured and wireframe
        D4 = lambda s_: (("front", F), ("side", X * s_), ("back", -F), ("threequarter", F * 0.6 + X * 0.8 * s_))
        for nm, tg, sg, dist in (("THROAT", (0, 0.02, 1.46), 1, 0.34), ("LEFT ARMPIT", (0.21, -0.01, 1.26), 1, 0.30), ("RIGHT ARMPIT", (-0.21, -0.01, 1.26), -1, 0.30),
                                 ("LEFT ANKLE", (0.165, 0.03, 0.15), 1, 0.30), ("RIGHT ANKLE", (-0.165, 0.03, 0.15), -1, 0.30)):
            for dn, d in D4(sg):
                for shade in ("clay", "textured", "wire"):
                    add(f"repair-{nm.lower().replace(' ', '-')}-{dn}-{shade}", f"REPAIR: {nm}, {dn} ({shade})", shade, tg, d, dist, shorts=False)
    views = (("front", F), ("back", -F), ("left", X), ("right", -X), ("threequarter-front-left", F * 0.6 + X * 0.8), ("threequarter-back-right", -F * 0.6 - X * 0.8))
    for name, d in views:
        add(f"whole-{name}-clay", f"WHOLE {name.upper()} (clay)", "clay", mid, d, height * 1.4)
        add(f"whole-{name}-textured", f"WHOLE {name.upper()} (textured: " + ("the flat bare-skin material; no authored skin texture exists yet" if IDENT.get("clean_gate") else "the unified skin atlas") + ")", "textured", mid, d, height * 1.4)
    add("whole-front-wire", "TOPOLOGY: whole body wireframe, front", "wire", mid, F, height * 1.4)
    add("whole-left-wire", "TOPOLOGY: whole body wireframe, left", "wire", mid, X, height * 1.4)
    # --- region: HEAD
    hc = (0, 0.0, 1.68)
    for nm, d in (("front", F), ("left", X), ("right", -X), ("back", -F)):
        add(f"head-{nm}-clay", f"[HEAD] {nm} (clay)", "clay", hc, d, 0.62)
    add("head-front-textured", "[HEAD] front (textured)", "textured", hc, F, 0.62)
    add("head-threequarter-textured", "[HEAD] three-quarter (textured)", "textured", hc, F * 0.6 + X * 0.8, 0.62)
    add("head-ears-back", "[HEAD] ears and back of the head (clay)", "clay", (0, 0.05, 1.74), -F, 0.55)
    add("head-wire", "[HEAD] topology: head wireframe", "wire", hc, F, 0.62)
    add("join-neck", "[HEAD/TORSO] NECK join (the former seam), front", "clay", (0, 0.02, 1.49), F, 0.34, joins=True)
    add("join-neck-side", "[HEAD/TORSO] NECK join, side", "clay", (0, 0.02, 1.49), X, 0.34, joins=True)
    # --- region: ARMS_HANDS
    add("arms-front-clay", "[ARMS_HANDS] arms and hands, front (clay)", "clay", (0, 0.02, 1.05), F, 1.5, shorts=False)
    add("arms-front-textured", "[ARMS_HANDS] arms and hands, front (textured)", "textured", (0, 0.02, 1.05), F, 1.5, shorts=False)
    add("arm-left-front", "[ARMS_HANDS] left arm, front", "clay", (0.42, 0.02, 1.08), F, 0.95, shorts=False)
    add("arm-left-back", "[ARMS_HANDS] left arm, back", "clay", (0.42, 0.02, 1.08), -F, 0.95, shorts=False)
    add("arm-right-front", "[ARMS_HANDS] right arm, front", "clay", (-0.42, 0.02, 1.08), F, 0.95, shorts=False)
    add("arm-right-back", "[ARMS_HANDS] right arm, back", "clay", (-0.42, 0.02, 1.08), -F, 0.95, shorts=False)
    add("hand-left", "[ARMS_HANDS] left hand and wrist (the former wrist band zone)", "clay", (0.63, -0.01, 0.84), F, 0.42, shorts=False)
    add("hand-right", "[ARMS_HANDS] right hand and wrist", "clay", (-0.63, -0.01, 0.84), F, 0.42, shorts=False)
    add("hand-left-textured", "[ARMS_HANDS] left hand (textured)", "textured", (0.63, -0.01, 0.84), F, 0.42, shorts=False)
    for j in bv["joins"]:
        if j["name"] in ("armL", "armR"):
            add(f"join-{j['name']}", "[ARMS_HANDS/TORSO] " + (j.get("label") or f"JOIN {j['name'].upper()}"), "clay", Vector(j["center"]), F, 0.36, joins=True, shorts=False)
            add(f"join-{j['name']}-back", "[ARMS_HANDS/TORSO] " + (j.get("label") or f"JOIN {j['name'].upper()}") + ", back", "clay", Vector(j["center"]), -F, 0.36, joins=True, shorts=False)
    # --- region: TORSO
    add("torso-front", "[TORSO] chest and abdomen, front (clay)", "clay", (0, 0.0, 1.22), F, 0.8, shorts=False)
    add("torso-back", "[TORSO] back (clay)", "clay", (0, 0.0, 1.22), -F, 0.8, shorts=False)
    add("torso-left", "[TORSO] side, left (clay)", "clay", (0, 0.0, 1.22), X, 0.8, shorts=False)
    add("torso-front-textured", "[TORSO] front (textured)", "textured", (0, 0.0, 1.22), F, 0.8, shorts=False)
    add("torso-wire", "[TORSO] topology: shoulders and chest wireframe", "wire", (0, 0.0, 1.30), F, 0.8, shorts=False)
    # --- region: LEGS_FEET
    add("hips-legs-front", "[LEGS_FEET] hips, thighs and legs, front (clay)", "clay", (0, 0.0, 0.58), F, 1.25, shorts=False)
    add("hips-legs-back", "[LEGS_FEET] hips, thighs and legs, back (clay)", "clay", (0, 0.0, 0.58), -F, 1.25, shorts=False)
    add("pelvis-authored-front", "[TORSO/LEGS_FEET] PELVIS front (clay): AUTHORED transition geometry, NOT recovered Meshy anatomy (what lies under the shorts is UNPROVEN)", "clay", (0, 0.0, 0.85), F, 0.8, shorts=False)
    add("pelvis-authored-back", "[TORSO/LEGS_FEET] PELVIS / glutes back (clay): AUTHORED transition geometry, NOT recovered Meshy anatomy", "clay", (0, 0.08, 0.85), -F, 0.8, shorts=False)
    add("hips-legs-side", "[LEGS_FEET] hips, thighs and legs, left side (clay)", "clay", (0, 0.05, 0.58), X, 1.25, shorts=False)
    add("hips-legs-right", "[LEGS_FEET] right side (clay)", "clay", (0, 0.05, 0.58), -X, 1.25, shorts=False)
    add("legs-front-textured", "[LEGS_FEET] legs, front (textured)", "textured", (0, 0.0, 0.58), F, 1.25, shorts=False)
    add("feet-front", "[LEGS_FEET] feet, front (clay)", "clay", (0, -0.04, 0.09), F, 0.7)
    add("feet-left", "[LEGS_FEET] left foot, side (clay)", "clay", (0.17, -0.04, 0.09), X, 0.5)
    add("feet-right", "[LEGS_FEET] right foot, side (clay)", "clay", (-0.17, -0.04, 0.09), -X, 0.5)
    for j in bv["joins"]:
        if j["name"] in ("ankleL", "ankleR"):
            add(f"join-{j['name']}", "[LEGS_FEET] " + (j.get("label") or f"JOIN {j['name'].upper()}"), "clay", Vector(j["center"]), F, 0.34, joins=True)
        if j["name"] == "tail":
            add("join-tail", "[LEGS_FEET/TORSO] " + (j.get("label") or "JOIN TAIL"), "clay", Vector(j["center"]), X, 0.36, joins=True, shorts=False)
    add("join-all", "ALL FORMER JOIN SEAMS (red rings)", "clay", mid, F, height * 1.4, joins=True, shorts=False)
    add("weights-front", "WEIGHTS: dominant bone per vertex, front (the template region carries its own mapped weights, smoothed across the joins)", "weights", mid, F, height * 1.4, shorts=False)
    add("weights-side", "WEIGHTS: dominant bone, left", "weights", mid, X, height * 1.4, shorts=False)

    def elbows():
        pose_elbow("Left", 90.0)
        pose_elbow("Right", 90.0)

    def hips():
        for s_ in ("Left", "Right"):
            swing(f"{s_}UpperLeg", (1, 0, 0), 70.0, (0, -1, 0))
            swing(f"{s_}LowerLeg", (1, 0, 0), 80.0, (0, 1, 0))

    def raise_arms():
        for s_, sg in (("Left", 1.0), ("Right", -1.0)):
            swing(f"{s_}UpperArm", (0, 1, 0), 60.0, (0, 0, 1))

    def forward_arms():
        for s_ in ("Left", "Right"):
            swing(f"{s_}UpperArm", (1, 0, 0), 45.0, (0, -1, 0))

    def lean():
        swing("Spine", (1, 0, 0), 25.0, (0, -1, 0))
        swing("Chest", (1, 0, 0), 15.0, (0, -1, 0))

    add("pose-neutral", "NEUTRAL POSE (rest), front", "clay", mid, F, height * 1.4)
    add("pose-elbows", "BILATERAL: both elbows 90 degrees (front)", "clay", mid, F, height * 1.4, pose=elbows)
    add("pose-arms-raised", "BILATERAL: both arms raised 60 degrees (front)", "clay", mid, F, height * 1.4, pose=raise_arms)
    add("pose-arms-raised-close", "BILATERAL: arms raised, shoulder/chest close-up", "clay", (0, 0.0, 1.30), F, 0.95, pose=raise_arms, shorts=False)
    add("pose-arms-forward", "BILATERAL: both arms forward 45 degrees (side)", "clay", mid, X, height * 1.4, pose=forward_arms)
    add("pose-hips-knees", "BILATERAL: hips 70 / knees 80 degrees (side)", "clay", mid, X, height * 1.4, pose=hips)
    add("pose-hips-knees-front", "BILATERAL: hips/knees flexed (front)", "clay", mid, F, height * 1.4, pose=hips)
    add("pose-lean", "BILATERAL-AXIAL: spine/chest lean forward (side)", "clay", mid, X, height * 1.4, pose=lean)
    add("whole-front-final", "BASE-v1 front (clean, rest)", "textured", mid, F, height * 1.4)
    STATE["base_v1"] = {"identity": bv["identity"], "defects": bv["defects"]}
    return items


def build_mv_items():
    """Meshy multi-view review tour: the items are authored into the scene property mvreview (id, label, shade, target, dir key, dist) by mv_scene.py; this only places the cameras."""
    F = facing()
    X = Vector((1, 0, 0))
    spec = json.loads(bpy.context.scene["mvreview"])
    for o in bpy.data.objects:
        if o.type == "MESH":
            o.color = (0.74, 0.74, 0.78, 1)
    dirs = {"front": F, "back": -F, "left": X, "right": -X, "threequarter-front": F * 0.6 + X * 0.8, "threequarter-back": -F * 0.6 - X * 0.8}
    items = []
    for it in spec["items"]:
        items.append({"id": it["id"], "label": it["label"], "shade": it["shade"], "target": Vector(it["target"]), "dir": Vector(dirs[it["dir"]]), "dist": it["dist"], "setup": (lambda: None)})
    STATE["mv_review"] = {"identity": spec["identity"]}
    return items


def choice_visibility(letter):
    for o in bpy.data.objects:
        if o.name.startswith("Cuff_Meshy_Fit_Left_"):
            o.hide_set(not o.name.endswith("_" + letter))


def build_choice_items():
    """PLACEMENT CHOICE tour: for each rim station the same matched views (palm, dorsal, radial, ulnar at rest, then the worst measured pose), one variant visible at a time.
    Everything is read from the scene authored by lordz_cuff_placement_choice.py (scene custom properties wb_* and choice_variants)."""
    F = facing()
    sc = bpy.context.scene
    c = Vector(sc["wb_center_m"])
    X = Vector(sc["wb_radial"]).normalized()
    palm = Vector(sc["wb_palm_normal"]).normalized()
    meta = json.loads(sc["choice_variants"])
    for o in bpy.data.objects:
        if o.type == "MESH":
            o.color = (0.30, 0.52, 0.95, 1) if o.name.startswith("Cuff_Meshy_Fit_") else (0.72, 0.64, 0.74, 1)
    lo, hi = bbox_of([n for n in objs().keys() if objs()[n].type == "MESH" and not n.startswith("Cuff_Meshy_Fit_")])
    mid, height = (lo + hi) * 0.5, hi.z - lo.z
    items = []

    def add(id_, label, shade, target, direction, dist, letter, pose=None):
        def setup(lt=letter, ps=pose):
            choice_visibility(lt)
            if ps:
                pose_wrist("Left", flex=ps.get("flex", 0.0))
        items.append({"id": id_, "label": label, "shade": shade, "target": Vector(target), "dir": Vector(direction), "dist": dist, "setup": setup})
    first = sorted(meta)[0]
    add("whole-front", "WHOLE AVATAR front (variant " + first + " shown)", "clay", mid, F, height * 1.35, first)
    for letter in sorted(meta):
        m = meta[letter]
        for dname, d in (("palm", palm), ("dorsal", -palm), ("radial", X), ("ulnar", -X)):
            add(f"{letter}-{dname}", f"{m['label']}  [{dname.upper()}]", "clay", c, d, 0.22, letter)
        wp = m["worst_pose"]
        flex = 55.0 if "flexion_55" in wp else (30.0 if "flexion_30" in wp else 0.0)
        add(f"{letter}-worst", f"{m['label']}  [worst measured pose: {wp}{'' if flex else ' (shown at rest: not a flexion pose)'}]", "clay", c, -palm if flex else X, 0.22, letter, {"flex": flex} if flex else None)
    STATE["cuff_choice"] = meta
    return items


def wb_visibility(markers):
    for o in bpy.data.objects:
        if o.name.startswith(("WB_", "LABEL_WB")):
            o.hide_set(not markers)


def build_wrist_items():
    """WRIST BOUNDARY CALIBRATION tour: the exact approved hand from front/back/radial/ulnar/palm/dorsal, each textured clean, clay with the calibration markers and textured with the markers.
    Everything is read from the scene authored by lordz_wrist_boundary_overlay.py (scene custom properties wb_*)."""
    F = facing()
    sc = bpy.context.scene
    c = Vector(sc["wb_center_m"])
    sgn = 1.0 if sc.get("wb_side", "Left") == "Left" else -1.0
    X = Vector(sc["wb_radial"]).normalized()                       # the thumb (radial) side, measured from the thumb-root class
    palm = Vector(sc["wb_palm_normal"]).normalized()
    for o in bpy.data.objects:
        if o.type == "MESH" and not o.name.startswith("WB_"):
            o.color = (0.72, 0.64, 0.74, 1)
    lo, hi = bbox_of([n for n in objs().keys() if objs()[n].type == "MESH" and not n.startswith("WB_")])
    mid, height = (lo + hi) * 0.5, hi.z - lo.z
    items = []

    def add(id_, label, shade, target, direction, dist, markers):
        items.append({"id": id_, "label": label, "shade": shade, "target": Vector(target), "dir": Vector(direction), "dist": dist, "setup": (lambda m=markers: wb_visibility(m))})
    add("whole-front", "WHOLE AVATAR front (the exact approved hand; no cuff, no markers)", "clay", mid, F, height * 1.35, False)
    for dname, d in (("palm", palm), ("dorsal", -palm), ("radial", X), ("ulnar", -X), ("front", F), ("back", -F)):
        add(f"{dname}-textured", f"WRIST {dname.upper()} TEXTURED, no markers (what is visibly there)", "textured", c, d, 0.16, False)
        add(f"{dname}-clay-markers", f"WRIST {dname.upper()} CLAY with calibration markers", "clay", c, d, 0.16, True)
        add(f"{dname}-textured-markers", f"WRIST {dname.upper()} TEXTURED with calibration markers", "textured", c, d, 0.16, True)
    add("whole-front-final", "WHOLE AVATAR front (clean)", "clay", mid, F, height * 1.35, False)
    STATE["wrist_boundary"] = {"counts": sc.get("wb_counts"), "summary": sc.get("wb_summary")}
    return items


def placement_visibility(overlay, bench):
    for o in bpy.data.objects:
        if o.type not in ("MESH", "FONT"):
            continue
        if o.name.startswith("OVERLAY_"):
            o.hide_set(not overlay)
        elif o.name.startswith(("BENCH_", "LABEL_BENCH")):
            o.hide_set(not bench)


def build_placement_items():
    """DIAGNOSTIC_FAILED_PLACEMENT tour: the exact hand/wrist with the envelope, clean then with the overlay (front/back/radial/ulnar), then the posed benches (flexion 55, ulnar 20)."""
    F = facing()
    env = objs().get("Cuff_FitEnvelope_Left")
    for o in bpy.data.objects:
        if o.type == "MESH":
            o.color = (0.30, 0.52, 0.95, 1) if o.name.startswith(("Cuff_FitEnvelope_", "BENCH_")) and not o.name.endswith(("_hand", "_hits", "_covered")) else o.color
            if o.name == "Beeruz_Body":
                o.color = (0.72, 0.64, 0.74, 1)
    lo, hi = bbox_of([n for n in objs().keys() if objs()[n].type == "MESH" and not n.startswith(("OVERLAY_", "BENCH_"))])
    mid, height = (lo + hi) * 0.5, hi.z - lo.z
    items = []

    def add(id_, label, shade, target, direction, dist, overlay=False, bench=False):
        items.append({"id": id_, "label": label, "shade": shade, "target": Vector(target), "dir": Vector(direction), "dist": dist, "setup": (lambda ov=overlay, bn=bench: placement_visibility(ov, bn))})
    add("whole-front", "WHOLE AVATAR front (diagnostic: envelope on the exact hand)", "clay", mid, F, height * 1.35)
    if env is not None:
        c = center([env.name])
        X = Vector((1, 0, 0))
        for dname, d in (("front", F), ("back", -F), ("radial", X), ("ulnar", -X)):
            add(f"rest-{dname}-clean", f"REST {dname.upper()}: hand, wrist and envelope (clay)", "clay", c, d, 0.26)
            add(f"rest-{dname}-overlay", f"REST {dname.upper()}: OVERLAY - boundary, rim, red/orange gap sectors, covered samples, protected classes", "clay", c, d, 0.26, overlay=True)
        add("rest-wire", "REST FRONT wireframe", "wire", c, F, 0.26)
        for dname, d in (("front", F), ("radial", X), ("back", -F)):
            add(f"crease-{dname}-clay", f"CREASE REVIEW {dname.upper()} (clay): rig boundary YELLOW vs visible-crease estimate SKY", "clay", c, d, 0.20, overlay=True)
            add(f"crease-{dname}-skin", f"CREASE REVIEW {dname.upper()} (neutral skin material): rig boundary YELLOW vs visible-crease estimate SKY", "textured", c, d, 0.20, overlay=True)
    for pose, lab in (("wrist_flexion_55", "WRIST FLEXION 55"), ("wrist_deviation_ulnar_20", "ULNAR DEVIATION 20")):
        names = [f"BENCH_{pose}_hand", f"BENCH_{pose}_cuff"]
        if all(n in objs() for n in names):
            c = center(names)
            for dname, d in (("front", F), ("radial", Vector((1, 0, 0))), ("back", -F)):
                add(f"{pose}-{dname}", f"{lab} {dname.upper()}: posed hand and the same cuff; RED = intersecting cuff faces, MAGENTA = covered hand", "clay", c, d, 0.26, bench=True)
    add("whole-front-final", "WHOLE AVATAR front (clean)", "clay", mid, F, height * 1.35)
    return items


def build_garment_items():
    """Matched candidate/source views (the source is offset by +X): whole front/back/oblique, then close views of cuffs, bands, belt, vest and trousers/stole, textured then clay then wireframe."""
    dx = IDENT["source_assets"]["offset_x"]
    F = facing()
    Z = Vector((0, 0, 1))
    R = F.cross(Z).normalized()
    lo, hi = bbox_of([o.name for o in bpy.data.objects if o.type == "MESH" and not o.name.startswith("SOURCE_")])
    height = hi.z - lo.z
    mid = (lo + hi) * 0.5
    X = Vector((dx, 0, 0))
    chest, hips, thigh = bone_w("Chest"), bone_w("Hips"), (bone_w("LeftUpperLeg") + bone_w("RightUpperLeg")) * 0.5
    wl, wr = (bone_w("LeftLowerArm") + bone_w("LeftHand")) * 0.5, (bone_w("RightLowerArm") + bone_w("RightHand")) * 0.5
    ual, uar = (bone_w("LeftUpperArm") + bone_w("LeftLowerArm")) * 0.5, (bone_w("RightUpperArm") + bone_w("RightLowerArm")) * 0.5
    items = []

    def add(i, label, shade, tgt, d, dist, both=True):
        t = Vector(tgt) + (X * 0.5 if both else Vector((0, 0, 0)))
        items.append({"id": i, "label": label, "shade": shade, "target": t, "dir": Vector(d), "dist": dist, "setup": None})
    for shade in ("textured", "clay", "wire"):
        sfx = {"textured": "TEXTURED", "clay": "CLAY", "wire": "WIREFRAME"}[shade]
        add(f"whole-front-{shade}", f"WHOLE front {sfx}: CANDIDATE (left) | Meshy SOURCE (right)", shade, mid, F, (height + dx) * 1.05)
        add(f"whole-back-{shade}", f"WHOLE back {sfx}: Meshy SOURCE (left) | CANDIDATE (right)  [seen from behind]", shade, mid, -F, (height + dx) * 1.05)
        add(f"whole-oblique-{shade}", f"WHOLE oblique {sfx}: CANDIDATE (left) | Meshy SOURCE (right)", shade, mid, (F * 0.8 + R * 0.6), (height + dx) * 1.05)

        def both_elbows():
            for sd in ("Left", "Right"):
                pose_elbow(sd, 90.0)
        items.append({"id": f"whole-elbow-bent-{shade}", "label": f"WHOLE front {sfx}, both ELBOWS BENT 90: CANDIDATE (left) | Meshy SOURCE (right, unposed)", "shade": shade, "target": Vector(mid) + X * 0.5, "dir": Vector(F), "dist": (height + dx) * 1.05, "setup": both_elbows})
    apron = Vector((0, 0, 0.72))
    regions = cuff_regions(F, Z, R, wl, wr) + [("armband-left", "LEFT upper-arm BAND", ual, F, 0.6), ("armband-right", "RIGHT upper-arm BAND", uar, F, 0.6),
               ("belt", "BELT and medallion", hips + Vector((0, 0, 0.03)), F, 0.7), ("belt-oblique", "BELT oblique", hips + Vector((0, 0, 0.03)), (F * 0.7 - R * 0.7), 0.7), ("belt-side", "BELT side (avatar-left, away from the offset source)", hips + Vector((0, 0, 0.03)), -R, 0.7), ("belt-back", "BELT back", hips + Vector((0, 0, 0.03)), -F, 0.7), ("belt-backleft", "BELT back-left close-up (vest flap inner edge)", Vector((-0.059, 0.1116, 1.031)), Vector((-0.45, 0.88, 0.1)), 0.2), ("belt-medallion", "BELT medallion close-up", Vector((0.0, -0.13, 1.004)), F, 0.26), ("belt-medallion-oblique", "BELT medallion close-up oblique", Vector((0.0, -0.13, 1.004)), (F * 0.7 - R * 0.7), 0.26), ("vest", "VEST and collar", chest + Vector((0, 0, 0.05)), F, 0.95), ("vest-back", "VEST back", chest + Vector((0, 0, 0.05)), -F, 0.95),
               ("collar", "COLLAR front", bone_w("Neck") + Vector((0, 0, 0.02)), F, 0.45), ("collar-back", "COLLAR back", bone_w("Neck") + Vector((0, 0, 0.02)), -F, 0.45), ("collar-side", "COLLAR side", bone_w("Neck") + Vector((0, 0, 0.02)), R, 0.45), ("collar-oblique", "COLLAR oblique", bone_w("Neck") + Vector((0, 0, 0.02)), (F * 0.7 + R * 0.7), 0.45),
               ("vest-side", "VEST side (left of the avatar)", chest + Vector((0, 0, 0.05)), R, 0.95), ("vest-oblique", "VEST oblique", chest + Vector((0, 0, 0.05)), (F * 0.7 + R * 0.7), 0.95),
               ("trousers", "TROUSERS and STOLE apron", thigh, F, 1.15), ("trousers-back", "TROUSERS and STOLE back", thigh, -F, 1.15), ("trousers-side", "TROUSERS and STOLE side (avatar-left, away from the offset source)", thigh, -R, 1.15), ("trousers-oblique", "TROUSERS and STOLE oblique", thigh, (F * 0.7 - R * 0.7), 1.15)]
    for shade in ("textured", "clay", "wire"):
        sfx = {"textured": "TEXTURED", "clay": "CLAY", "wire": "WIREFRAME"}[shade]
        for rid, rlabel, tgt, d, dist in regions:
            add(f"{rid}-candidate-{shade}", f"{rlabel} {sfx}: CANDIDATE (new construction)", shade, tgt, d, dist, both=False)
            items.append({"id": f"{rid}-source-{shade}", "label": f"{rlabel} {sfx}: Meshy SOURCE (approved form authority), same camera", "shade": shade, "target": Vector(tgt) + X, "dir": Vector(d), "dist": dist, "setup": None})
    # the cuffs on the approved hands and wrists in motion (candidate only: the source sheet cannot be posed): wrist flexion, extension, forearm twist and full fist
    for side, sgn in (("Left", 1.0), ("Right", -1.0)):
        a_ = AX.get(side, {})
        o = objs().get(f"Garment_Cuff_{side}")
        if not a_.get("ok") or o is None or "af_frame_origin" not in o:
            STATE["skipped"].append(f"cuff poses {side}: axes or cuff frame not derivable")
            continue
        c = Vector(o["af_frame_origin"]) + Vector(o["af_frame_axis_distal"]).normalized() * 0.04
        key = side.lower()
        poses = [("neutral", lambda sd=side: None, F * 0.6 + Vector((sgn, 0, 0)) * 0.8), ("wrist-flexion", lambda sd=side: pose_wrist(sd, flex=60.0), a_["flex_axis"]), ("wrist-extension", lambda sd=side: pose_wrist(sd, flex=-60.0), a_["flex_axis"]),
                 ("forearm-twist", lambda sd=side: rot_bone(f"{sd}LowerArm", dir_w(f"{sd}LowerArm"), 50.0), F * 0.6 + Vector((sgn, 0, 0)) * 0.8), ("fist", lambda sd=side: pose_fist(sd), -a_["palm_normal"])]
        for shade in ("textured", "clay", "wire"):
            sfx = {"textured": "TEXTURED", "clay": "CLAY", "wire": "WIREFRAME"}[shade]
            for pn, setup, d in poses:
                items.append({"id": f"cuff-{key}-pose-{pn}-candidate-{shade}", "label": f"{side.upper()} CUFF on the approved hand and wrist, {pn.replace('-', ' ').upper()} {sfx}: CANDIDATE (the Meshy sheet cannot be posed)", "shade": shade, "target": Vector(c), "dir": Vector(d), "dist": 0.42, "setup": setup})
    add("final-whole-front", "WHOLE front TEXTURED (clean): CANDIDATE (left) | Meshy SOURCE (right)", "textured", mid, F, (height + dx) * 1.05)
    only = IDENT.get("tour_only")
    if only:                       # one component at a time: only the items of the component being worked on, plus the mandatory views the publisher recorded (whole back and oblique, cuff close-ups when cuffs matter)
        mand = IDENT.get("mandatory_tour") or []
        items = [it for it in items if any(k in it["id"] for k in list(only) + list(mand))]
    return items


def build_combined_items():
    F = facing()
    Z = Vector((0, 0, 1))
    R = F.cross(Z).normalized()
    lo, hi = bbox_of([o.name for o in bpy.data.objects if o.type == "MESH"])
    height = hi.z - lo.z
    mid = (lo + hi) * 0.5
    chest, uchest, hips = bone_w("Chest"), bone_w("UpperChest"), bone_w("Hips")
    thigh = (bone_w("LeftUpperLeg") + bone_w("RightUpperLeg")) * 0.5
    L = lambda i, label, t, d, dist, shade="textured": {"id": i, "label": label + " | COMBINED b328e382 + candidate04", "shade": shade, "target": Vector(t), "dir": Vector(d), "dist": dist, "setup": None}
    items = [L("whole-front", "WHOLE front", mid, F, height * 1.35), L("whole-back", "WHOLE back", mid, -F, height * 1.35)]
    for s in SIDES:
        a = AX.get(s, {})
        if not a.get("ok"):
            STATE["skipped"].append(f"{s}: axes not derivable")
            continue
        hc = (bone_w(f"{s}Hand") + bone_w(f"{s}MiddleDistal", "tail")) * 0.5
        wr = bone_w(f"{s}Hand")
        cuff = center([f"{s}ForearmCuff"]) if f"{s}ForearmCuff" in objs() else wr
        n = a["palm_normal"]
        items += [L(f"{s}-hand-palm", f"{s.upper()} hand PALM", hc, n, 0.34), L(f"{s}-hand-dorsal", f"{s.upper()} hand DORSAL", hc, -n, 0.34),
                  L(f"{s}-wrist-cuff-dorsal", f"{s.upper()} wrist junction and cuff, dorsal", (wr + cuff) * 0.5, -n, 0.30), L(f"{s}-wrist-cuff-side", f"{s.upper()} wrist junction and cuff, thumb side", (wr + cuff) * 0.5, a["flex_axis"], 0.30)]
    items += [L("head-front", "HEAD and collar", bone_w("Head"), F, 0.55), L("vest-front", "CLOTHING vest / chest front", chest, F, 0.55), L("vest-back", "CLOTHING back", uchest, -F, 0.60),
              L("hips-front", "CLOTHING waist / belt", hips, F, 0.70), L("trousers-front", "CLOTHING trousers front", thigh, F, 0.95), L("trousers-back", "CLOTHING trousers back", thigh, -F, 0.95),
              L("final-whole-front", "WHOLE front (clean)", mid, F, height * 1.35)]
    return items


def apply_item(i):
    it = ITEMS[i]
    STATE["item"] = i
    reset_pose()
    try:
        if it["setup"]:
            it["setup"]()
    except Exception as exc:
        STATE["errors"].append(f"{it['id']}: {str(exc)[:200]}")
        STATE["skipped"].append(f"{it['id']}: {str(exc)[:160]}")
    if STATE.get("garments"):                   # a candidate-only close-up must not have the offset source copy in its line of sight (and the source close-up shows both, as the whole views do)
        for o in bpy.data.objects:
            if o.name.startswith("SOURCE_"):
                o.hide_set("-candidate-" in it["id"])
    shading(it["shade"])
    cam(it["target"], it["dir"], it["dist"])
    STATE["label"] = it["label"]
    for w in bpy.context.window_manager.windows:
        for a in w.screen.areas:
            a.tag_redraw()


def shot(i):
    it = ITEMS[i]
    win, area = view3d()
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    name = f"{i + 1:03d}-{it['id']}.png"
    with bpy.context.temp_override(window=win, area=area):
        bpy.ops.screen.screenshot_area(filepath=str(EVIDENCE / name))
    STATE["steps"].append({"index": i + 1, "id": it["id"], "label": it["label"], "file": name, "shade": it["shade"]})


def finish():
    reset_pose()
    apply_item(len(ITEMS) - 1)
    cand = Path(IDENT["candidate_path"])
    (EVIDENCE / "evidence.json").write_text(json.dumps({
        "preview_id": DATA.get("preview_id"), "kind": "DIAGNOSTIC", "not_approved": True, "candidate_sha256": IDENT["candidate_sha256"],
        "view_copy_sha256": hashlib.sha256(Path(bpy.data.filepath).read_bytes()).hexdigest() if bpy.data.filepath else None, "product": IDENT["product"], "lineage": IDENT["lineage"],
        "steps": STATE["steps"], "skipped": STATE["skipped"], "repathed_images": STATE.get("repathed_images"), "tour_mode": TOUR_MODE, "inherited_visible_objects": STATE_INHERITED, "partial_visual_approval_refused": bool(STATE_INHERITED), "candidate04": STATE.get("candidate04"), "garments": STATE.get("garments"), "errors": STATE["errors"],
        "capture_sha256": {s["file"]: hashlib.sha256((EVIDENCE / s["file"]).read_bytes()).hexdigest() for s in STATE["steps"] if (EVIDENCE / s["file"]).is_file()},
        "note": "Read-only diagnostic of the exact candidate; poses are derived from the rig for viewing and are not the deformation instrument's own numbers; live visibility is not approval."}, indent=1), "utf-8")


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
    ov.show_bones = False
    ov.show_text = False
    for o in bpy.context.scene.objects:
        o.select_set(False)
        if o.type == "ARMATURE":
            o.hide_set(False)
            o.show_in_front = False


def draw():
    import blf
    import gpu
    from gpu_extras.batch import batch_for_shader
    region = bpy.context.region
    w, h = region.width, region.height
    th, pad, top = 14, 8, 40
    box = top + th * (len(BANNER) + 1) + 2 * pad
    shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    gpu.state.blend_set("ALPHA")
    for (y0, y1) in ((h - box, h), (0, 46)):
        batch = batch_for_shader(shader, "TRIS", {"pos": [(0, y0), (w, y0), (w, y1), (0, y0), (w, y1), (0, y1)]})
        shader.bind()
        shader.uniform_float("color", (0, 0, 0, 0.62))
        batch.draw(shader)
    gpu.state.blend_set("NONE")
    y = h - top - pad - th
    for k, line in enumerate(BANNER):
        blf.size(0, 13)
        blf.color(0, 1.0, 0.35, 0.3, 1.0) if k == 0 else blf.color(0, 0.92, 0.92, 0.92, 1.0)
        blf.position(0, 12, y, 0)
        blf.draw(0, line)
        y -= th
    blf.size(0, 22)
    blf.color(0, 0.45, 1.0, 0.55, 1.0)
    blf.position(0, 12, 14, 0)
    blf.draw(0, f"{STATE['item'] + 1}/{len(ITEMS)}  {STATE['label']}")


class AF_OT_lz(bpy.types.Operator):
    bl_idname = "af.lz"
    bl_label = "Lord Z diagnostic navigation"
    action: bpy.props.StringProperty()

    def execute(self, context):
        n, i = len(ITEMS), STATE["item"]
        apply_item({"next": min(i + 1, n - 1), "prev": max(i - 1, 0), "home": 0}[self.action])
        return {"FINISHED"}


def tour():
    yield 6.0, lambda: None
    for i in range(len(ITEMS)):
        yield 0.9, (lambda i=i: apply_item(i))
        yield 1.1, (lambda i=i: shot(i))
    yield 0.4, finish


_STEPS = None


def _tick():
    global _STEPS
    if _STEPS is None:
        try:
            setup_view()
            repath_images()
            AX.update(derive())
            if TOUR_MODE == "garments":
                setup_garments()
                ITEMS.extend(build_garment_items())
            elif TOUR_MODE == "base_v1":
                ITEMS.extend(build_base_items())
            elif TOUR_MODE == "mv_review":
                ITEMS.extend(build_mv_items())
            elif TOUR_MODE == "cuff_proto":
                ITEMS.extend(build_proto_items())
            elif TOUR_MODE == "cuff_choice":
                ITEMS.extend(build_choice_items())
            elif TOUR_MODE == "wrist_boundary":
                ITEMS.extend(build_wrist_items())
            elif TOUR_MODE == "cuff_placement":
                ITEMS.extend(build_placement_items())
            elif TOUR_MODE == "cuff_feasibility":
                ITEMS.extend(build_feas_items())
            elif TOUR_MODE == "combined":
                ITEMS.extend(build_combined_items())
            elif TOUR_MODE == "candidate04":
                setup_candidate04()
                ITEMS.extend(build_candidate04_items())
            else:
                ITEMS.extend(build_items())
            STATE["derived"] = {s: {k: (list(v) if hasattr(v, "__iter__") and not isinstance(v, (str, dict)) else v) for k, v in a.items()} for s, a in AX.items()}
        except Exception as exc:
            STATE["errors"].append(f"setup: {exc}")
            STATE["label"] = f"SETUP FAILED: {exc}"[:140]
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


bpy.utils.register_class(AF_OT_lz)
kc = bpy.context.window_manager.keyconfigs.addon
if kc:
    km = kc.keymaps.new(name="3D View", space_type="VIEW_3D")
    for key, act in (("RIGHT_ARROW", "next"), ("LEFT_ARROW", "prev"), ("HOME", "home")):
        km.keymap_items.new("af.lz", key, "PRESS").properties.action = act
bpy.types.SpaceView3D.draw_handler_add(draw, (), "WINDOW", "POST_PIXEL")
STATE["label"] = "preparing the tour ..."
bpy.app.timers.register(_tick, first_interval=2.0)
