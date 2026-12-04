"""The assembled CHARACTER, not the region -- matched clay and textured.

`wrist_attachment_board.py` answers "is the hand connected, and does the
join read". It cannot answer Gary's actual question, because every one
of its framings is `arm`, `hand` or `seam`: a reviewer who has seen ten
views of a wrist has still never seen the avatar. The workflow asks for
BOTH -- "Show individual parts AND the assembled character" -- and this
is the assembled half.

  blender --background --factory-startup --python \
      blender_scripts/qa/character_board.py -- \
      --subject <candidate.blend> --out <dir> [--res 1600]

WHAT IT REFUSES. The same single-shell proof the assembler and the
wrist board take, from the same `factory.connector.mesh` implementation
rather than a second one -- a board of two surfaces near each other is
not evidence of an attachment. And it checks every image landed where
the report says it did, because after `open_mainfile` Blender resolves
a relative render path against the DRIVE ROOT, which once sent fifteen
renders to a path outside the repository behind a green exit code.

MATCHED PAIRS. Every character view is rendered twice from ONE camera,
clay then textured, differing only in `color_type`. Clay reads form and
hides where a material boundary falls; texture reads material and
flatters form. A silhouette judgement taken on one alone is taken on
half the evidence, and a "clay comparison" that renders one subject
clay and the other textured compares two treatments.

AND A WORKBENCH "TEXTURE" IS NOT THE FINAL MATERIAL. `color_type =
TEXTURE` paints the base colour image and nothing else: it never
consults the normal map, never consults roughness, and lights the
surface with a studio matcap that owes nothing to the shader. So a
board rendered that way cannot answer whether the BAKED SOURCE DETAIL
survived, which is the whole point of baking it -- the Meshy creases
live in `normal.png`, and under Workbench they are invisible.

`--engine eevee` adds a THIRD treatment from the same cameras, through
the material node trees the avatar actually ships: base colour, the
normal map and roughness, lit by a fixed three-light rig in world
space so the shading is deterministic and the same across every
candidate. The clay and texture passes are unchanged and still shot,
because the new one flatters form exactly as much as it reveals
material.

THIS BOARD APPROVES NOTHING. It reports what it measured and shows the
geometry the measurement was taken from. Gary judges appearance.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
REPO = HERE.parent.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from factory.connector.mesh import Mesh   # noqa: E402

#: name -> unit direction FROM the subject TOWARD the camera, world.
#: The character stands Z up, -Y forward, so `front` looks along +Y.
CHARACTER_VIEWS = {
    "front": (0.0, -1.0, 0.0),
    "back": (0.0, 1.0, 0.0),
    "side_left": (-1.0, 0.0, 0.0),
    "side_right": (1.0, 0.0, 0.0),
    "three_quarter_left": (-0.70710678, -0.70710678, 0.0),
    "three_quarter_right": (0.70710678, -0.70710678, 0.0),
}


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = {}
    for i in range(0, len(argv) - 1, 2):
        out[argv[i].lstrip("-").replace("-", "_")] = argv[i + 1]
    return out


def _topology(mesh):
    """The SAME proof the assembler takes, not a second implementation."""
    proof = Mesh([tuple(v.co) for v in mesh.vertices],
                 [tuple(p.vertices) for p in mesh.polygons])
    return proof.measure()


def main() -> int:
    import bpy
    from mathutils import Vector

    args = _args()
    subject = Path(args["subject"])
    out_dir = Path(args["out"]).resolve()     # absolute: see the docstring
    res = int(args.get("res", 1600))
    out_dir.mkdir(parents=True, exist_ok=True)

    # A BEFORE/AFTER PAIR SHOT FROM TWO DERIVED CAMERAS IS NOT A PAIR.
    # Every framing here is derived from the subject's own surface, so a
    # correction that moves three millimetres of wrist also moves the
    # camera that photographs it, and the difference between the two
    # images is then partly the correction and partly the lens. Given a
    # prior board's `cameras` block, each view is shot from the EXACT
    # camera that made its counterpart and nothing is re-derived.
    fixed = {}
    if args.get("cameras"):
        fixed = json.loads(
            Path(args["cameras"]).read_text(encoding="utf-8"))["cameras"]

    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)
    body = bpy.data.objects.get(args.get("mesh", "Beeruz_Body"))
    if body is None:
        raise SystemExit("the subject carries no Beeruz_Body mesh")

    topo = _topology(body.data)
    if topo["shells"] != 1:
        raise SystemExit(
            "REFUSED: the body is %d shells, not one. A render of two "
            "surfaces near each other is not proof of an attachment -- "
            "see docs/r14/REGION-ATTACHMENT-CONTRACT.md" % topo["shells"])

    arm = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
    if arm is None:
        raise SystemExit("the subject carries no armature")

    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    inventory = {}
    total_v = total_t = 0
    for o in meshes:
        tris = sum(len(p.vertices) - 2 for p in o.data.polygons)
        inventory[o.name] = {
            "vertices": len(o.data.vertices),
            "polygons": len(o.data.polygons),
            "triangles": tris,
            "shape_keys": (len(o.data.shape_keys.key_blocks)
                           if o.data.shape_keys else 0),
            "materials": [s.material.name for s in o.material_slots
                          if s.material is not None],
        }
        total_v += len(o.data.vertices)
        total_t += tris

    # THE SUBJECT'S OWN EXTENT, from the meshes that will be rendered.
    # Not the armature: a bone can sit inside a surface that overhangs
    # it, and a camera framed on bones clips the silhouette it claims.
    lo = Vector((float("inf"),) * 3)
    hi = Vector((float("-inf"),) * 3)
    for o in meshes:
        for corner in o.bound_box:
            w = o.matrix_world @ Vector(corner)
            for i in range(3):
                lo[i] = min(lo[i], w[i])
                hi[i] = max(hi[i], w[i])
    centre = (lo + hi) * 0.5
    extent = hi - lo

    def bone_world(name):
        b = arm.data.bones.get(name)
        if b is None:
            return None
        return (arm.matrix_world @ b.head_local,
                arm.matrix_world @ b.tail_local)

    centres = {"character": centre}
    spans = {"character": max(extent.x, extent.z) * 1.12}
    # THE SUBJECT'S OWN POINTS, kept per tight framing so the
    # camera can put its near plane in front of the subject rather
    # than in front of the world. Lord Z stands with his palms
    # against his thighs, so the palmar camera looks THROUGH a
    # trouser leg: the first material board's left palmar frame is
    # a close-up of the hip. Nothing is hidden and no geometry is
    # touched -- only the clipping range moves.
    frame_points = {}

    # --- THE HANDS, EACH IN ITS OWN FRAME ------------------------------
    # A fixed world direction gives two matched CAMERA VECTORS and two
    # UNMATCHED VIEWS, because the hands are mirror images resting at
    # different angles: the first run of this board showed the right
    # palm and the left hand edge-on and called the pair matched. So
    # each hand's cameras are recomputed from its OWN rig frame, the way
    # `wrist_attachment_board.py` does it, and framed on the hand's own
    # geometry rather than on a bone that sits inside it.
    #
    # WHICH FACE IS DORSAL IS MEASURED, NOT ASSUMED. `cross(along,
    # thumb)` is a PSEUDO-VECTOR: under the reflection that made the
    # left hand it points at the OPPOSITE anatomical face, so a fixed
    # per-side sign is a convention that can be silently backwards.
    # Instead the thumb tip is projected onto that axis -- at rest the
    # thumb lies PALMAR of the metacarpal plane on either hand -- and
    # the signed offset is recorded beside the image it named.
    # WHICH VERTICES ARE THE HAND. The Hand BONE keeps only the palm
    # once the digit chains exist -- 123 vertices on this candidate --
    # so a framing taken on `LeftHand` alone photographs a palm and
    # loses the fingers it was shot to show. The hand is the Hand bone
    # PLUS its fifteen digit bones, and membership is a MAJORITY of the
    # vertex's weight rather than all of it, because a knuckle shared
    # between two phalanges is no less part of the hand for being
    # shared.
    #
    # This once read `>= 0.999` on the Hand group alone, and it framed
    # the feet: the assembler had given 6,000 foot and tail vertices a
    # full `LeftHand` weight through a half-space test, and the framing
    # faithfully photographed what the weights said. The weights are
    # repaired by `lord_z_weight_region_repair`; this selection is
    # widened because it was also too narrow to survive the repair.
    hand_verts = {"left": [], "right": []}
    group_of = {}
    for side in ("Left", "Right"):
        wanted = [side + "Hand"]
        for digit in ("Thumb", "Index", "Middle", "Ring", "Little"):
            for link in ("Proximal", "Intermediate", "Distal"):
                wanted.append(side + digit + link)
        for name in wanted:
            g = body.vertex_groups.get(name)
            if g is not None:
                group_of[g.index] = side.lower()
    if group_of:
        for v in body.data.vertices:
            share = {"left": 0.0, "right": 0.0}
            total = 0.0
            for ge in v.groups:
                total += float(ge.weight)
                side = group_of.get(ge.group)
                if side is not None:
                    share[side] += float(ge.weight)
            if total <= 0.0:
                continue
            for side in ("left", "right"):
                if share[side] >= 0.5 * total:
                    hand_verts[side].append(body.matrix_world @ v.co)
                    break

    hand_frames = {}
    for side in ("Left", "Right"):
        low = side.lower()
        pts = hand_verts[low]
        hb = bone_world(side + "Hand")
        tp = bone_world(side + "ThumbProximal")
        td = bone_world(side + "ThumbDistal")
        # A HAND IS ABOUT THREE THOUSAND VERTICES HERE. The floor
        # exists so a framing is never derived from a handful of
        # stray rows, not to assert a size, so it sits well below
        # the count and the count itself is reported beside it.
        if hb is None or tp is None or td is None or len(pts) < 200:
            continue
        along = (hb[1] - hb[0]).normalized()
        thumb = (tp[0] - hb[0])
        thumb = (thumb - along * thumb.dot(along)).normalized()
        n = along.cross(thumb).normalized()

        # the metacarpal plane: the proximal third of the hand's own mass.
        # Sorted on the STATION ALONE -- a tuple carrying the point sorts
        # on the point whenever two stations tie, and with 800k of them a
        # tie is ordinary.
        stations = [(p - hb[0]).dot(along) for p in pts]
        s_lo, s_hi = min(stations), max(stations)
        cut = s_lo + (s_hi - s_lo) * 0.35
        meta = [p for p, s in zip(pts, stations) if s <= cut] or pts
        c_m = Vector((0.0, 0.0, 0.0))
        for p in meta:
            c_m += p
        c_m /= len(meta)
        offset = (td[1] - c_m).dot(n)          # thumb tip, signed, along n
        dorsal = n if offset < 0 else -n

        lo_h = Vector((float("inf"),) * 3)
        hi_h = Vector((float("-inf"),) * 3)
        for p in pts:
            for i in range(3):
                lo_h[i] = min(lo_h[i], p[i])
                hi_h[i] = max(hi_h[i], p[i])
        centres["hand_" + low] = (lo_h + hi_h) * 0.5
        spans["hand_" + low] = max(hi_h - lo_h) * 1.15
        frame_points["hand_" + low] = pts

        # THE SEAM AT ITS OWN SCALE. A hand framing puts the join line in
        # the corner of the image at a tenth of the width Gary is being
        # asked to judge it at; this one is centred 30 mm PROXIMAL of the
        # wrist bone, so the preserved forearm and the replacement share
        # the frame and the transition between them is the subject.
        centres["wrist_" + low] = hb[0] - along * 0.030
        spans["wrist_" + low] = 0.150
        # The wrist frame is the JOIN, so its own point set has to carry
        # the preserved forearm as well as the replacement -- clipping to
        # the hand alone would cut away the half of the seam that is the
        # reason for the view.
        wc = centres["wrist_" + low]
        frame_points["wrist_" + low] = [
            body.matrix_world @ v.co for v in body.data.vertices
            if (body.matrix_world @ v.co - wc).length <= 0.150]
        hand_frames[low] = {
            "vertices": len(pts),
            "along": [round(float(c), 9) for c in along],
            "thumb_tangent": [round(float(c), 9) for c in thumb],
            "dorsal": [round(float(c), 9) for c in dorsal],
            "thumb_tip_offset_along_n_mm": round(float(offset) * 1000.0, 6),
            "dorsal_is": ("+cross(along,thumb)" if offset < 0
                          else "-cross(along,thumb)"),
            "extent_m": [round(float(c), 9) for c in (hi_h - lo_h)],
            "span_m": round(float(spans["hand_" + low]), 9),
        }

    hd = bone_world("Head")
    if hd is not None:
        centres["head"] = (hd[0] + hd[1]) * 0.5
        spans["head"] = 0.34

    scene = bpy.context.scene
    scene.render.resolution_x = res
    scene.render.resolution_y = res
    scene.render.image_settings.file_format = "PNG"
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.light = "STUDIO"

    # THE MATERIAL PASS, and what it costs to make it honest.
    #
    # Three things had to be pinned or the images would say more about
    # the renderer than about the avatar. The EEVEE identifier moved in
    # 4.2 and a hard-coded one fails on exactly one side of that line,
    # so it is looked up. The view transform defaults to AgX, which is a
    # filmic tone curve -- pleasant, and it would recolour every skin
    # judgement Gary makes, so it is set to Standard and recorded. And
    # the lights are FIXED IN WORLD SPACE rather than parented to the
    # camera: a light that follows the lens makes every view identically
    # lit and hides the one thing a normal map is for, which is a
    # surface that changes as the light crosses it.
    want_material = str(args.get("engine", "workbench")).lower() == "eevee"
    eevee = None
    if want_material:
        for ident in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
            try:
                scene.render.engine = ident
            except TypeError:
                continue
            eevee = ident
            break
        if eevee is None:
            raise SystemExit(
                "REFUSED: --engine eevee was asked for and this Blender "
                "(%s) offers neither BLENDER_EEVEE_NEXT nor "
                "BLENDER_EEVEE. A material board rendered by Workbench "
                "would show base colour only and would be labelled as "
                "something it is not." % bpy.app.version_string)
        scene.view_settings.view_transform = "Standard"
        scene.view_settings.look = "None"
        world = bpy.data.worlds.new("board_world")
        world.use_nodes = True
        world.node_tree.nodes["Background"].inputs[0].default_value = (
            0.05, 0.05, 0.055, 1.0)
        world.node_tree.nodes["Background"].inputs[1].default_value = 1.0
        scene.world = world
        # THE ENERGY IS CALLER-SUPPLIED, and the default is the one this
        # board has always used. At 400 the lit face of the forearm
        # renders at well over 1.0 and clips to white, which does not
        # show in a whole-character frame -- where the limb is forty
        # pixels wide and the eye reads its average -- and does show in
        # a wrist close-up, where the blown centre IS the picture. The
        # seam Gary asked about is judged in the close-up, so the close
        # framings need an exposure that keeps skin off the ceiling.
        # Changing the default would silently recolour every other
        # campaign's board, so it stays and the value is recorded.
        light_scale = float(args.get("light_scale", 400.0))
        lights = (("key", (2.0, -2.0, 2.4), 3.0),
                  ("fill", (-2.6, -1.6, 0.6), 1.1),
                  ("rim", (0.4, 2.8, 1.8), 2.0))
        for lname, loc, energy in lights:
            ld = bpy.data.lights.new("board_" + lname, type="AREA")
            ld.energy = energy * light_scale
            ld.size = 1.6
            lo_ = bpy.data.objects.new("board_" + lname, ld)
            lo_.location = Vector(loc)
            lo_.rotation_euler = (-Vector(loc)).to_track_quat(
                "-Z", "Y").to_euler()
            bpy.context.collection.objects.link(lo_)
        scene.render.engine = "BLENDER_WORKBENCH"   # the clay pass first

    cam_data = bpy.data.cameras.new("character_cam")
    cam_data.type = "ORTHO"
    cam_data.clip_start = 0.01
    cam_data.clip_end = 100.0
    cam = bpy.data.objects.new("character_cam", cam_data)
    bpy.context.collection.objects.link(cam)
    scene.camera = cam

    camera_record = {}
    made = []

    def shoot(name, direction, framing, clay=True, treatment=None):
        span = spans[framing]
        target = centres[framing]
        pinned = fixed.get(name)
        if pinned is not None:
            cam_data.ortho_scale = pinned["ortho_scale"]
            cam.location = Vector(pinned["location"])
            cam.rotation_euler = pinned["rotation_euler"]
            target = Vector(pinned["target"])
        else:
            cam_data.ortho_scale = span
            cam.location = target + direction * max(1.4, span * 1.5)
            cam.rotation_euler = direction.to_track_quat("Z", "Y").to_euler()
        # THE NEAR PLANE SITS IN FRONT OF THE SUBJECT, NOT IN FRONT OF
        # THE WORLD. An ortho camera 1.4 m back draws everything in that
        # 1.4 m, and for a hand hanging beside a thigh that is the thigh.
        # The range is derived from the framing's own points along the
        # view direction with a 20 mm margin at each end, so the subject
        # is never clipped and anything in front of or behind it is.
        pts_f = frame_points.get(framing)
        if pts_f:
            axis = (cam.location - target).normalized()
            ds = [(cam.location - q).dot(axis) for q in pts_f]
            cam_data.clip_start = max(0.01, min(ds) - 0.020)
            cam_data.clip_end = max(cam_data.clip_start + 0.01,
                                    max(ds) + 0.020)
        else:
            cam_data.clip_start = 0.01
            cam_data.clip_end = 100.0
        treat = treatment or ("clay" if clay else "texture")
        if treat == "material":
            scene.render.engine = eevee
        else:
            scene.render.engine = "BLENDER_WORKBENCH"
            scene.display.shading.color_type = ("SINGLE" if treat == "clay"
                                                else "TEXTURE")
            scene.display.shading.single_color = (0.72, 0.70, 0.68)
        path = out_dir / (name + ".png")
        scene.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)
        if not path.is_file():
            raise SystemExit(
                "REFUSED: the render of %r did not land at %s. Blender "
                "resolved the output path elsewhere, and a board whose "
                "images are not where its report says they are is not "
                "evidence of anything." % (name, path))
        camera_record[name] = {
            "framing": framing,
            "ortho_scale": round(float(cam_data.ortho_scale), 9),
            "clip": [round(float(cam_data.clip_start), 9),
                     round(float(cam_data.clip_end), 9)],
            "location": [round(float(c), 9) for c in cam.location],
            "rotation_euler": [round(float(c), 9) for c in cam.rotation_euler],
            "target": [round(float(c), 9) for c in target],
            "direction": [round(float(c), 9) for c in direction],
            "treatment": treat,
            "shading": ({"clay": "SINGLE", "texture": "TEXTURE"}.get(
                treat, eevee or "")),
            "resolution": [res, res],
            "pinned_from": args.get("cameras") if pinned else None,
        }
        made.append(path.name)
        return path.name

    for name, d in CHARACTER_VIEWS.items():
        v = Vector(d)
        shoot(name, v, "character", clay=True)
        shoot(name + "_textured", v, "character", clay=False)
        if want_material:
            shoot(name + "_material", v, "character", treatment="material")

    # THE HANDS AT READABLE SIZE, each from its OWN derived frame, so
    # "dorsal" is the same anatomical face on both sides and the pair is
    # comparable. Both faces and the thumb edge are rendered: three
    # views is cheap, and a reviewer who is shown one face of a hand has
    # to take the other on trust.
    for side in ("left", "right"):
        framing = "hand_" + side
        if framing not in centres or side not in hand_frames:
            continue
        f = hand_frames[side]
        dorsal = Vector(f["dorsal"])
        radial = Vector(f["thumb_tangent"])
        for view, d in (("dorsal", dorsal),
                        ("palmar", -dorsal),
                        ("radial", radial),
                        ("three_quarter", (dorsal + radial).normalized())):
            shoot("hand_%s_%s" % (side, view), d, framing, clay=True)
            shoot("hand_%s_%s_textured" % (side, view), d, framing, clay=False)
            if want_material:
                shoot("hand_%s_%s_material" % (side, view), d, framing,
                      treatment="material")

    # THE WRIST, from four sides. Both faces and both edges, because a
    # transition that reads as continuous from the back can still carry a
    # step on the thumb edge, and one view cannot say which.
    for side in ("left", "right"):
        framing = "wrist_" + side
        if framing not in centres or side not in hand_frames:
            continue
        f = hand_frames[side]
        dorsal = Vector(f["dorsal"])
        radial = Vector(f["thumb_tangent"])
        for view, d in (("dorsal", dorsal),
                        ("palmar", -dorsal),
                        ("radial", radial),
                        ("ulnar", -radial)):
            shoot("wrist_%s_%s" % (side, view), d, framing, clay=True)
            shoot("wrist_%s_%s_textured" % (side, view), d, framing,
                  clay=False)
            if want_material:
                shoot("wrist_%s_%s_material" % (side, view), d, framing,
                      treatment="material")

    if "head" in centres:
        shoot("head", Vector((0.0, -1.0, 0.0)), "head", clay=True)
        shoot("head_textured", Vector((0.0, -1.0, 0.0)), "head", clay=False)

    # WHAT THE MATERIAL PASS ACTUALLY CONSULTED.
    # An EEVEE render of a material with no normal map looks like a
    # clean render, not like a missing map, so the board states which
    # image feeds which shader input. If `normal` is absent here, the
    # baked Meshy detail is not in these pictures however good they look.
    material_inputs = {}
    for m in bpy.data.materials:
        if not m.use_nodes:
            continue
        wired = {}
        for node in m.node_tree.nodes:
            if node.type != "TEX_IMAGE" or node.image is None:
                continue
            for outp in node.outputs:
                for link in outp.links:
                    wired.setdefault(node.image.name, []).append(
                        "%s.%s" % (link.to_node.name, link.to_socket.name))
        if wired:
            material_inputs[m.name] = {
                k: sorted(set(v)) for k, v in sorted(wired.items())}

    report = {
        "schema": "af-character-board/1",
        "engine": {
            "clay_and_texture": "BLENDER_WORKBENCH",
            "material": eevee,
            "light_scale": (float(args.get("light_scale", 400.0))
                            if want_material else None),
            "view_transform": (scene.view_settings.view_transform
                               if want_material else None),
            "is": ("the material pass reads the shipping node trees; "
                   "the Workbench passes read base colour at most"),
        },
        "material_inputs": material_inputs,
        "subject": subject.as_posix(),
        "blender": bpy.app.version_string,
        "body_topology": topo,
        "inventory": inventory,
        "totals": {"vertices": total_v, "triangles": total_t,
                   "meshes": len(meshes)},
        "bounds": {"min": [round(float(c), 9) for c in lo],
                   "max": [round(float(c), 9) for c in hi],
                   "height_z_m": round(float(extent.z), 9)},
        "bones": len(arm.data.bones),
        "finger_bones": sorted(b.name for b in arm.data.bones
                               if any(k in b.name for k in
                                      ("Thumb", "Index", "Middle",
                                       "Ring", "Little"))),
        "hand_frames": hand_frames,
        "cameras": camera_record,
        "images": made,
        "approves": ("NOTHING. This board reports measurements and shows "
                     "the geometry they were taken from. Gary judges "
                     "appearance."),
    }
    (out_dir / "board.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8", newline="\n")
    print(json.dumps({k: report[k] for k in
                      ("totals", "bounds", "bones", "body_topology")},
                     indent=2, sort_keys=True))
    print("<<<CHARACTER_BOARD_OK>>>")
    return 0


main()
