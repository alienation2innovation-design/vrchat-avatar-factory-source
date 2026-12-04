"""Matched review views, v2: every subject from ONE registered review
frame, under ONE review light. READ ONLY, generic.

Two or more subjects (a rigged candidate .blend, an earlier candidate,
a generation .glb) are put in front of the SAME views -- each view is
defined once in the REFERENCE subject's metres (target, direction
scene -> camera, up, orthographic span) and mapped through every other
subject's registration: position, direction AND up go through the
linear part, so roll matches, and a reflected registration is handled
so the columns align (see REFLECTION below). One `review_scene` sets
the light, world, colour management, exposure and resolution for every
subject and treatment. Nothing is posed, moved, saved or approved.

    blender -b --factory-startup --python blender_scripts/qa/matched_source_views.py -- \\
        --subject <label>=<path>[|<mesh>]   (2+; the FIRST is the reference)
        --map <label>=identity
        --map <label>=translation:x,y,z      (mm; subject = reference + t)
        --map <label>=affine:a,b,c,d,e,f,g,h,i,x,y,z
        --map <label>=registration:<af-hand-source-registration/1 json>
        --views <views.json>   |   --hand-views <Side> --anatomy <contract.json>
        --out <dir> [--res 900] [--passes clay,textured] [--reflection mirror-scene|flip]
        [--anatomy <contract.json>] [--forward x,y,z] [--hide-others 0|1]
        [--character-subjects a,b] [--isolate-subjects a,b]

MAP DIRECTION. A map takes REFERENCE METRES to SUBJECT SCENE UNITS:
p_subject = linear @ p_reference + offset. A `registration:` record
stores the opposite (its `linear`/`offset` take the source's units to
the candidate's metres, p_ref = L p_src + o), so it is inverted here:
linear = L^-1, offset = -L^-1 o. The reference's own map is identity.

REFLECTION. When det(linear) < 0 the subject is a mirror image of the
reference, and a camera mapped through the linear part sees a mirrored
picture. `--reflection mirror-scene` (default) mirrors the SUBJECT'S
SCENE about the world YZ plane (every root object's world matrix) and
composes that mirror into the map, which makes the effective map proper:
the camera, its up, and the light rig then map like everything else and
the render needs no flip -- the Workbench studio light, which lives in
camera space, is therefore the same for a mirrored subject as for the
reference. `--reflection flip` maps the camera through the improper
linear part, builds the light rig from the mapped reference basis, and
flips the finished image horizontally. Either way the report records
`reflected: true`, how it was handled, and the filename says
`__mirrored` or `__flipped`.

ISOLATION. A view with `isolate: {"part": "hand", "side": "Left"}`
renders, besides the assembled context, a throwaway copy of the subject
mesh holding only faces whose EVERY vertex's dominant vertex group is in
the part's bone set (the palm bone plus every digit bone from the
anatomy contract, plus every rig bone under the palm bone). The file
carries `__iso`, the report says "diagnostic isolation". A subject
without vertex groups for those bones (a rigless .glb) is rendered
whole and the report says the whole mesh stands as the part.

`--hand-views <Side>` derives the standard set (`reviewsheet.views_for_hand`)
from the reference subject's rig and the anatomy contract, writes it to
`<out>/views.json`, and records the frames it used.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from factory.limbs import anatomy as LA          # noqa: E402
from factory.limbs import frames as LF           # noqa: E402
from factory.limbs import reviewsheet as RS      # noqa: E402

MM = 1000.0
REPEATABLE = ("subject", "map")

#: The review light. Three AREA lights placed in the REFERENCE camera's
#: basis (right, up, toward-camera) as multiples of the view's span, so
#: the rig travels with the view and maps with the subject. `irradiance`
#: is W per scene-unit^2 at the target; the light's power is that times
#: its squared distance, so every view is lit the same whatever its span.
LIGHT_RIG = (("key", (0.9, 0.8, 0.9), 16.0),
             ("fill", (-1.1, 0.3, 0.9), 4.0),
             ("rim", (0.3, 1.0, -0.9), 10.0))
LIGHT_SIZE_PER_SPAN = 0.6
CLAY_GREY = 0.72
WORLD_GREY = 0.18
TEXTURED_EXPOSURE_EV = 1.5
CLAY_EXPOSURE_EV = 0.0


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    a = {}
    i = 0
    while i < len(argv):
        tok = argv[i]
        if not tok.startswith("-"):
            raise SystemExit("unexpected argument %r" % tok)
        key = tok.lstrip("-").replace("-", "_")
        if i + 1 >= len(argv):
            raise SystemExit("--%s needs a value" % key)
        val = argv[i + 1]
        if key in REPEATABLE:
            a.setdefault(key, []).append(val)
        else:
            a[key] = val
        i += 2
    if len(a.get("subject", [])) < 2:
        raise SystemExit("at least two --subject <label>=<path>[|<mesh>] are required")
    if "out" not in a:
        raise SystemExit("--out is required")
    if not a.get("views") and not a.get("hand_views"):
        raise SystemExit("--views <file> or --hand-views <Side> is required")
    if a.get("hand_views") and not a.get("anatomy"):
        raise SystemExit("--hand-views needs --anatomy <contract.json>")
    return a


def _parse_subjects(specs):
    out = []
    for s in specs:
        if "=" not in s:
            raise SystemExit("--subject %r: expected <label>=<path>[|<mesh>]" % s)
        label, rest = s.split("=", 1)
        path, _, mesh = rest.partition("|")
        out.append({"label": label.strip(), "path": path.strip(), "mesh": mesh.strip() or None})
    labels = [o["label"] for o in out]
    if len(set(labels)) != len(labels):
        raise SystemExit("subject labels must be unique: %s" % labels)
    return out


def _parse_map(spec):
    """`<kind>[:<payload>]` -> (A 3x3, b 3, meta). p_subject = A p_ref + b."""
    kind, _, payload = spec.partition(":")
    kind = kind.strip().lower()
    if kind == "identity":
        A, b = np.eye(3), np.zeros(3)
        meta = {"kind": "identity"}
    elif kind == "translation":
        t = np.array([float(x) for x in payload.split(",")])
        if t.shape != (3,):
            raise SystemExit("translation map needs x,y,z in mm")
        A, b = np.eye(3), t / MM
        meta = {"kind": "translation", "offset_mm": t.tolist()}
    elif kind == "affine":
        v = np.array([float(x) for x in payload.split(",")])
        if v.shape != (12,):
            raise SystemExit("affine map needs 9 linear entries (row-major) then 3 offset entries")
        A, b = v[:9].reshape(3, 3), v[9:]
        meta = {"kind": "affine"}
    elif kind == "registration":
        p = Path(payload)
        doc = json.loads(p.read_text(encoding="utf-8"))
        L = np.array(doc["linear"], dtype=np.float64).reshape(3, 3)
        o = np.array(doc["offset"], dtype=np.float64)
        Linv = np.linalg.inv(L)
        A, b = Linv, -(Linv @ o)
        meta = {"kind": "registration inverted", "record": p.as_posix(),
                "record_sha256": _sha(p), "record_schema": doc.get("schema"),
                "record_says": "p_reference_m = linear @ p_subject + offset; inverted here"}
    else:
        raise SystemExit("unknown map kind %r (identity | translation | affine | registration)" % kind)
    det = float(np.linalg.det(A))
    if abs(det) < 1e-18:
        raise SystemExit("map %r is singular" % spec)
    meta.update({"direction": "p_subject = linear @ p_reference_m + offset (subject scene units)",
                 "linear": A.tolist(), "offset": b.tolist(), "det": det,
                 "reflected": det < 0.0, "scale": float(np.cbrt(abs(det)))})
    return A, b, meta


def _axis_vec(s):
    """'-Y' -> (0,-1,0); 'x,y,z' -> that vector."""
    s = str(s).strip()
    if "," in s:
        return np.array([float(x) for x in s.split(",")])
    sign = -1.0 if s.startswith("-") else 1.0
    ax = s.lstrip("+-").upper()
    if ax not in "XYZ" or len(ax) != 1:
        raise SystemExit("cannot read axis %r" % s)
    v = np.zeros(3)
    v["XYZ".index(ax)] = sign
    return v


def _unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


def main() -> int:
    import bmesh
    import bpy
    from mathutils import Matrix, Vector

    a = _args()
    out = Path(a["out"]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    res = int(a.get("res", 900))
    passes = [p.strip() for p in (a.get("passes") or "clay,textured").split(",") if p.strip()]
    for p in passes:
        if p not in ("clay", "textured"):
            raise SystemExit("unknown pass %r" % p)
    reflection = a.get("reflection", "mirror-scene")
    if reflection not in ("mirror-scene", "flip"):
        raise SystemExit("--reflection must be mirror-scene or flip")
    hide_others = a.get("hide_others", "0") == "1"
    subjects = _parse_subjects(a["subject"])
    reference = subjects[0]["label"]
    maps = {}
    for spec in a.get("map", []):
        label, _, m = spec.partition("=")
        if label.strip() not in {s["label"] for s in subjects}:
            raise SystemExit("--map for unknown subject %r" % label)
        maps[label.strip()] = _parse_map(m)
    for s in subjects[1:]:
        if s["label"] not in maps:
            raise SystemExit("subject %r has no --map (use identity explicitly)" % s["label"])
    if reference in maps and maps[reference][2]["kind"] != "identity":
        raise SystemExit("the reference subject's map must be identity")
    maps[reference] = _parse_map("identity")
    contract = None
    if a.get("anatomy"):
        contract = json.loads(Path(a["anatomy"]).read_text(encoding="utf-8"))
    engines = {e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items}
    eevee = next((e for e in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE") if e in engines), None)
    if "textured" in passes and eevee is None:
        raise SystemExit("REFUSED: this Blender offers neither BLENDER_EEVEE_NEXT nor BLENDER_EEVEE")

    report = RS.new_report(reference, [s["label"] for s in subjects])
    report["maps"] = {k: v[2] for k, v in maps.items()}
    report["reflection_handling"] = reflection
    report["resolution"] = res
    report["passes"] = passes
    if contract is not None:
        report["anatomy"] = {"path": Path(a["anatomy"]).as_posix(), "sha256": _sha(a["anatomy"])}

    # ---- scene helpers ---------------------------------------------------------
    def open_subject(s):
        bpy.ops.wm.read_homefile(use_empty=True)
        p = Path(s["path"])
        if not p.is_file():
            raise SystemExit("subject %r: %s is not a file" % (s["label"], p))
        if p.suffix.lower() in (".glb", ".gltf"):
            bpy.ops.import_scene.gltf(filepath=str(p))
        else:
            bpy.ops.wm.open_mainfile(filepath=str(p), load_ui=False)
        meshes = [o for o in bpy.data.objects if o.type == "MESH"]
        if not meshes:
            raise SystemExit("subject %r: no mesh in %s" % (s["label"], p.name))
        if s["mesh"]:
            keep = bpy.data.objects.get(s["mesh"])
            if keep is None or keep.type != "MESH":
                raise SystemExit("subject %r: no mesh object %r in %s (have %s)"
                                 % (s["label"], s["mesh"], p.name, [o.name for o in meshes]))
        elif len(meshes) == 1:
            keep = meshes[0]
        else:
            raise SystemExit("subject %r: several meshes in %s; pass <path>|<mesh>: %s"
                             % (s["label"], p.name, [o.name for o in meshes]))
        others = [o for o in meshes if o is not keep]
        hidden = []
        for o in bpy.data.objects:
            if o.type in ("LIGHT", "CAMERA", "ARMATURE"):
                hidden.append(o.name)
                o.hide_render = True
        for o in others:
            o.hide_render = hide_others
        keep.hide_render = False
        return keep, others, hidden

    def rest_bones_world(arm):
        M = np.array(arm.matrix_world, dtype=np.float64)
        return {b.name: (M[:3, :3] @ np.array(b.head_local) + M[:3, 3],
                         M[:3, :3] @ np.array(b.tail_local) + M[:3, 3]) for b in arm.data.bones}

    def armature_of(body):
        for m in body.modifiers:
            if m.type == "ARMATURE" and m.object is not None:
                return m.object
        return next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)

    def mirror_scene():
        """x -> -x on every ROOT object; children follow their parents."""
        S = Matrix.Diagonal((-1.0, 1.0, 1.0, 1.0))
        for o in bpy.data.objects:
            if o.parent is None:
                o.matrix_world = S @ o.matrix_world
        bpy.context.view_layer.update()
        return np.diag([-1.0, 1.0, 1.0])

    def world_bounds(objs):
        dg = bpy.context.evaluated_depsgraph_get()
        pts = []
        for o in objs:
            ev = o.evaluated_get(dg)
            M = ev.matrix_world
            pts.extend([np.array(M @ Vector(c)) for c in ev.bound_box])
        P = np.array(pts)
        return P.min(axis=0), P.max(axis=0)

    def part_bone_set(part, side, arm):
        if contract is None:
            raise SystemExit("isolation needs --anatomy <contract.json> for the bone names")
        anat = LA.from_contract(contract, side)
        if part == "hand":
            bones = {anat.segments["hand"].axis_bone}
            for chain in anat.digits.values():
                bones.update(chain)
            if arm is not None and anat.segments["hand"].axis_bone in arm.data.bones:
                stack = list(arm.data.bones[anat.segments["hand"].axis_bone].children)
                while stack:
                    b = stack.pop()
                    bones.add(b.name)
                    stack.extend(b.children)
            return bones
        if part == "forearm":
            return {anat.segments["forearm"].axis_bone}
        raise SystemExit("unknown isolate part %r" % part)

    def isolation_copy(body, bones):
        """A throwaway copy holding only the part's faces, or None when the
        mesh has no vertex groups for those bones (then the mesh IS the part)."""
        gname = {g.index: g.name for g in body.vertex_groups}
        if not (set(gname.values()) & bones):
            return None, {"mode": "whole mesh", "why": "no vertex group of the mesh is named "
                          "for a part bone; the subject is rendered whole as the part"}
        dom = []
        for v in body.data.vertices:
            g = max(v.groups, key=lambda x: x.weight) if v.groups else None
            dom.append(gname[g.group] if g is not None else "")
        in_part = np.array([d in bones for d in dom])
        keep_faces = [p.index for p in body.data.polygons if all(in_part[i] for i in p.vertices)]
        if not keep_faces:
            raise SystemExit("isolation of %s: no face has every vertex dominated by the part bones"
                             % sorted(bones))
        cp = body.copy()
        cp.data = body.data.copy()
        cp.name = body.name + "__af_iso"
        cp.hide_render = True                 # a copy inherits the body's flag; set explicitly
        bpy.context.scene.collection.objects.link(cp)
        for m in list(cp.modifiers):
            if m.type != "ARMATURE":
                cp.modifiers.remove(m)
        keep = set(keep_faces)
        bm = bmesh.new()
        bm.from_mesh(cp.data)
        bm.faces.ensure_lookup_table()
        kill = [f for f in bm.faces if f.index not in keep]
        bmesh.ops.delete(bm, geom=kill, context="FACES")
        bm.to_mesh(cp.data)
        bm.free()
        return cp, {"mode": "dominant vertex group in the part's bone set, every vertex of the face",
                    "part_vertices": int(in_part.sum()), "part_faces": len(keep_faces),
                    "faces_total": len(body.data.polygons), "bones": sorted(bones)}

    def review_scene(scene, treatment):
        """ONE light for every subject and treatment. Returns what it set."""
        scene.render.resolution_x = scene.render.resolution_y = res
        scene.render.resolution_percentage = 100
        scene.render.use_border = False
        scene.render.film_transparent = False
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "RGB"
        scene.render.image_settings.color_depth = "8"
        scene.display_settings.display_device = "sRGB"
        scene.view_settings.view_transform = "Standard"
        scene.view_settings.look = "None"
        scene.view_settings.gamma = 1.0
        scene.view_settings.use_curve_mapping = False
        world = bpy.data.worlds.get("af_review_world") or bpy.data.worlds.new("af_review_world")
        world.use_nodes = True
        bg = world.node_tree.nodes.get("Background")
        if bg is not None:
            bg.inputs[0].default_value = (WORLD_GREY, WORLD_GREY, WORLD_GREY, 1.0)
            bg.inputs[1].default_value = 1.0
        world.color = (WORLD_GREY, WORLD_GREY, WORLD_GREY)
        scene.world = world
        bpy.context.view_layer.material_override = None
        common = {"resolution": [res, res], "film_transparent": False, "png": "RGB 8-bit",
                  "display_device": "sRGB", "view_transform": "Standard", "look": "None",
                  "gamma": 1.0, "world_grey": WORLD_GREY, "world_strength": 1.0}
        if treatment == "clay":
            scene.render.engine = "BLENDER_WORKBENCH"
            sh = scene.display.shading
            sh.light = "STUDIO"
            sh.color_type = "SINGLE"
            sh.single_color = (CLAY_GREY, CLAY_GREY, CLAY_GREY)
            sh.show_shadows = False
            sh.show_cavity = False
            sh.show_object_outline = False
            sh.show_specular_highlight = True
            sh.use_world_space_lighting = False
            scene.display.render_aa = "16"
            scene.view_settings.exposure = CLAY_EXPOSURE_EV
            common.update({"engine": "BLENDER_WORKBENCH", "light": "STUDIO",
                           "studio_light": sh.studio_light, "camera_space_studio_light": True,
                           "color_type": "SINGLE", "single_color": [CLAY_GREY] * 3,
                           "shadows": False, "cavity": False, "outline": False,
                           "render_aa": "16", "exposure_ev": CLAY_EXPOSURE_EV})
        else:
            scene.render.engine = eevee
            if hasattr(scene.eevee, "taa_render_samples"):
                scene.eevee.taa_render_samples = 32
            scene.view_settings.exposure = TEXTURED_EXPOSURE_EV
            common.update({"engine": eevee, "exposure_ev": TEXTURED_EXPOSURE_EV,
                           "taa_render_samples": 32,
                           "lights": [{"name": n, "offset_in_reference_camera_basis_x_span": o,
                                       "irradiance_W_per_unit2_at_target": e,
                                       "type": "AREA", "size_per_span": LIGHT_SIZE_PER_SPAN}
                                      for n, o, e in LIGHT_RIG],
                           "lights_travel_with": "the view: placed in the reference camera's "
                                                  "basis and mapped through the subject's map"})
        return common

    def flip_horizontal(path):
        img = bpy.data.images.load(str(path))
        w, h = img.size
        px = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(px)
        px = px.reshape(h, w, 4)[:, ::-1, :].copy()
        img.pixels.foreach_set(px.ravel())
        img.filepath_raw = str(path)
        img.file_format = "PNG"
        img.save()
        bpy.data.images.remove(img)

    # ---- views ---------------------------------------------------------------
    views = None
    if a.get("views"):
        views = RS.load_views(a["views"])
        report["views_source"] = {"path": Path(a["views"]).as_posix(), "sha256": _sha(a["views"])}

    subject_meshes = {}
    for si, s in enumerate(subjects):
        label = s["label"]
        A, b, meta = maps[label]
        keep, others, hidden = open_subject(s)
        arm = armature_of(keep)
        rec = {"path": Path(s["path"]).as_posix(), "sha256": _sha(s["path"]), "mesh": keep.name,
               "materials": [m.name if m else None for m in keep.data.materials],
               "vertex_groups": len(keep.vertex_groups), "armature": arm.name if arm else None,
               "other_meshes": [o.name for o in others], "other_meshes_hidden": hide_others,
               "hidden_from_render": hidden, "shape_keys": (len(keep.data.shape_keys.key_blocks)
                                                            if keep.data.shape_keys else 0)}
        report["subjects"][label] = rec

        if si == 0 and views is None:
            side = a["hand_views"]
            if arm is None:
                raise SystemExit("--hand-views needs a rig on the reference subject")
            bones = rest_bones_world(arm)
            anat = LA.from_contract(contract, side)
            missing = LA.check_rig(anat, bones)
            palm = anat.segments["hand"].axis_bone
            opposable = tuple(d["name"] for d in (contract.get("hands") or {}).get("digits", [])
                              if d.get("opposable"))
            hand_fr = LF.hand_frame_from_rig(bones, side, palm, anat.digits, exclude=opposable,
                                             segment_name="hand")
            fore = anat.segments["forearm"]
            try:
                fore_fr = LF.from_rig(bones, "forearm", side, fore.axis_bone, fore.hinge_bones,
                                      distal_bone=palm)
                fore_doc = fore_fr.to_json()
            except LF.FrameError as e:
                fore_fr, fore_doc = None, {"refused": str(e)}
            cs = contract.get("coordinate_system") or {}
            fwd = _axis_vec(a["forward"] if a.get("forward") else cs.get("forward", "-Y"))
            up = _axis_vec(cs.get("up", "Z"))
            lo, hi = world_bounds([keep] + ([] if hide_others else others))
            char_subjects = ([x.strip() for x in a["character_subjects"].split(",")]
                             if a.get("character_subjects") else None)
            views = RS.views_for_hand(hand_fr, fore_fr, {"min": lo.tolist(), "max": hi.tolist()},
                                      fwd, up, char_subjects)
            vp = RS.write_views(views, out / "views.json",
                                {"derived_from": label, "side": side,
                                 "hand_frame": hand_fr.to_json(), "forearm_frame": fore_doc,
                                 "body_bounds_m": {"min": lo.tolist(), "max": hi.tolist()},
                                 "forward": fwd.tolist(), "world_up": up.tolist(),
                                 "rig_missing_bones": missing})
            report["views_source"] = {"path": vp.as_posix(), "sha256": _sha(vp),
                                      "derived": "views_for_hand on the reference rig"}
            report["frames"] = {"hand": hand_fr.to_json(), "forearm": fore_doc}
        report["views"] = views

        # reflection handling: compose a world mirror into the map, or flip later
        A_eff, b_eff = A, b
        suffix = ""
        if meta["reflected"]:
            if reflection == "mirror-scene":
                S = mirror_scene()
                A_eff, b_eff = S @ A, S @ b
                suffix = "mirrored"
                rec["reflection"] = {"handled_by": "scene mirrored about world YZ (root object "
                                     "matrices); effective map det %.6g" % float(np.linalg.det(A_eff))}
            else:
                suffix = "flipped"
                rec["reflection"] = {"handled_by": "image flipped horizontally after render; "
                                     "light rig mapped from the reference basis"}
        scale = float(np.cbrt(abs(np.linalg.det(A_eff))))
        rec["span_scale"] = scale

        def to_s(p):
            return A_eff @ np.asarray(p, dtype=np.float64) + b_eff

        def dir_s(d):
            return _unit(A_eff @ np.asarray(d, dtype=np.float64))

        scene = bpy.context.scene
        cam_data = bpy.data.cameras.new("af_review_cam")
        cam_data.type = "ORTHO"
        cam = bpy.data.objects.new("af_review_cam", cam_data)
        scene.collection.objects.link(cam)
        scene.camera = cam
        lights = []
        for nm, _, _ in LIGHT_RIG:
            ld = bpy.data.lights.new("af_review_" + nm, type="AREA")
            lo_ = bpy.data.objects.new("af_review_" + nm, ld)
            lo_.hide_render = True
            scene.collection.objects.link(lo_)
            lights.append((nm, lo_, ld))

        iso_cache = {}
        visible_context = [keep] + ([] if hide_others else others)
        lo_all, hi_all = world_bounds(visible_context)
        corners = np.array([[x, y, z] for x in (lo_all[0], hi_all[0]) for y in (lo_all[1], hi_all[1])
                            for z in (lo_all[2], hi_all[2])])

        def place_camera(v):
            t_s = to_s(v["target_m"])
            d_s = dir_s(v["direction"])
            u_s, _ = RS.orthogonal_up(A_eff @ np.asarray(v["up"]), d_s)
            r_s = np.cross(u_s, d_s)
            span_s = float(v["ortho_span_m"]) * scale
            depth = (corners - t_s) @ d_s
            dist = max(span_s, float(depth.max()) + span_s)
            loc = t_s + d_s * dist
            R = Matrix(((r_s[0], u_s[0], d_s[0]), (r_s[1], u_s[1], d_s[1]), (r_s[2], u_s[2], d_s[2])))
            cam.matrix_world = Matrix.Translation(Vector(loc.tolist())) @ R.to_4x4()
            cam_data.ortho_scale = span_s
            margin = 0.05 * span_s
            cam_depth = (loc - corners) @ d_s
            cam_data.clip_start = max(1e-4 * max(scale, 1e-9), float(cam_depth.min()) - margin)
            cam_data.clip_end = float(cam_depth.max()) + margin
            # the light rig, in the reference camera's basis, mapped like the scene
            u_r = np.asarray(v["up"])
            d_r = np.asarray(v["direction"])
            r_r = np.cross(u_r, d_r)
            span_r = float(v["ortho_span_m"])
            placed = []
            for (nm, lo_, ld), (_, off, irr) in zip(lights, LIGHT_RIG):
                p_r = np.asarray(v["target_m"]) + (r_r * off[0] + u_r * off[1] + d_r * off[2]) * span_r
                p_s = to_s(p_r)
                lo_.location = Vector(p_s.tolist())
                lo_.rotation_euler = (Vector(t_s.tolist()) - lo_.location).to_track_quat("-Z", "Y").to_euler()
                dsq = float(np.dot(p_s - t_s, p_s - t_s))
                ld.energy = irr * dsq
                ld.size = LIGHT_SIZE_PER_SPAN * span_s
                placed.append({"name": nm, "reference_m": p_r.tolist(), "subject": p_s.tolist(),
                               "power_W": ld.energy, "size": ld.size})
            return {"reference": {"target_m": list(v["target_m"]), "direction": list(v["direction"]),
                                  "up": list(v["up"]), "ortho_span_m": span_r},
                    "subject": {"target": t_s.tolist(), "direction": d_s.tolist(), "up": u_s.tolist(),
                                "right": r_s.tolist(), "location": loc.tolist(),
                                "ortho_scale": span_s, "clip": [cam_data.clip_start, cam_data.clip_end]},
                    "lights": placed}

        def set_visibility(mode, iso_obj=None):
            """`context`: the assembled subject; `iso_copy`: only the throwaway
            part copy; `iso_whole`: only the subject mesh (it IS the part)."""
            for o in visible_context:
                o.hide_render = mode != "context"
            for cp, _ in iso_cache.values():
                if cp is not None:
                    cp.hide_render = cp is not iso_obj
            if mode == "iso_whole":
                keep.hide_render = False

        for treatment in passes:
            settings = review_scene(scene, treatment)
            report["review_scene"][treatment] = settings
            if treatment == "textured" and not keep.data.materials:
                rec.setdefault("notes", []).append("textured pass rendered with no materials on the mesh")
            for nm, lo_, ld in lights:
                lo_.hide_render = treatment != "textured"
            for v in views:
                if v.get("subjects") and label not in v["subjects"]:
                    continue
                kinds = []
                if v.get("isolate") is None or v.get("context", True):
                    kinds.append(False)
                if v.get("isolate") is not None:
                    kinds.append(True)
                for isolated in kinds:
                    iso_obj, iso_meta = None, None
                    if isolated:
                        key = (v["isolate"]["part"], v["isolate"]["side"])
                        if key not in iso_cache:
                            bones = part_bone_set(key[0], key[1], arm)
                            iso_cache[key] = isolation_copy(keep, bones)
                        iso_obj, iso_meta = iso_cache[key]
                        # a subject without part groups IS the part: it renders alone
                        set_visibility("iso_copy" if iso_obj is not None else "iso_whole", iso_obj)
                    else:
                        set_visibility("context")
                    cam_rec = place_camera(v)
                    fn = RS.render_filename(v["name"], label, treatment, isolated, suffix)
                    scene.render.filepath = str(out / fn)
                    bpy.ops.render.render(write_still=True)
                    if not (out / fn).is_file():
                        raise SystemExit("REFUSED: the render of %s did not land" % fn)
                    if suffix == "flipped":
                        flip_horizontal(out / fn)
                    extra = {"reflected": bool(meta["reflected"]),
                             "image_flipped_horizontally": suffix == "flipped",
                             "scene_mirrored": suffix == "mirrored"}
                    if isolated:
                        extra["isolation_detail"] = iso_meta
                        extra["isolation_bones"] = sorted(part_bone_set(v["isolate"]["part"],
                                                                        v["isolate"]["side"], arm))
                    else:
                        extra["meshes_visible"] = [o.name for o in visible_context if not o.hide_render]
                    RS.record_render(report, v["name"], label, treatment, isolated, fn,
                                     _sha(out / fn), cam_rec, **extra)
            # restore the context visibility between treatments
            set_visibility("context")
        subject_meshes[label] = keep.name

    (out / "matched-views.json").write_text(json.dumps(report, indent=1, default=float) + "\n",
                                            encoding="utf-8")
    print(json.dumps({"renders": len(report["renders"]), "pairs": len(report["pairs"]),
                      "reflected": [k for k, m in report["maps"].items() if m["reflected"]],
                      "out": out.as_posix()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
