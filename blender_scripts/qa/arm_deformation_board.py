"""WHAT THE ARM DOES WHEN IT BENDS, as pictures and as numbers from one run.

Gary wore `lord-z:Windows:LOCAL_BUILD_TEST:7f33522a3c39:9f1c0b4652b4` and
reported: *"With arms extended, the avatar's elbows bend around the
biceps. The upper arms look undersized, collapse, stretch, and behave
like rubber."* Every instrument in `z28-arm-divergence` before this one
measures the arm AT REST. A rest measurement cannot see any of that, and
`factory/motion/gates.py` declares 43 library gates of which not one is
visual -- which is how these arms passed everything and still looked
wrong.

    blender --background --python blender_scripts/qa/arm_deformation_board.py -- \\
        --blend <rigged.blend> --out <dir> \\
        [--poses a,b,c] [--sides Left,Right] [--views front,elbow] \\
        [--passes clay,strain,skeleton,weights] [--res 900] [--label NAME] [--no-render]
        [--cameras-from <arm-deformation.json of the BEFORE board>]

THE POSES ARE DERIVED FROM THIS RIG, NOT TYPED IN. The elbow flexion
axis is `cross(upper_arm_direction, lower_arm_direction)` taken from
this armature's own rest matrices, per side, independently -- the axis
the arm is ALREADY bent about at rest, which is the carrying angle, and
therefore the axis a real elbow flexes on. No axis is hard-coded
anywhere in this file. A hard-coded 0.5 is the defect this whole
investigation is about, and importing a second hard-coded constant in
order to photograph the first one would be absurd.

If a side's upper and lower arm are within `MIN_BEND_DEG` of collinear
the cross product is noise, and this board REFUSES that side rather than
picking an axis. `arm_proportion_probe` reports this candidate rests at
UpperArm -23.084 deg and LowerArm -48.788 deg from horizontal, about
25.7 deg apart, so the axis is well conditioned here -- but a future
subject need not be, and a silently chosen axis would produce a
confident picture of the wrong motion.

THE CAMERAS ARE DERIVED FROM THE REST ARM AND HELD for every pose, every
pass and every subject, so a before and an after are comparable. Only
the near/far clipping follows the posed points. Gary's Phase 1 item 6
says "the same cameras and poses must be used before and after", and a
camera re-derived per pose would satisfy the words while destroying the
thing they are for.

AND A CORRECTION MOVES THE REST ARM. The close elbow view is centred on
the LowerArm head and sized by the shorter arm bone, so a board of a
candidate whose elbow joint has been moved 50 mm would re-derive a
different camera and the two boards would not be comparable -- exactly
the comparison the correction exists to be judged by. `--cameras-from`
takes the BEFORE board's own `arm-deformation.json` and renders through
its recorded cameras instead of deriving new ones; the report names
that file by hash under `cameras_from`. The poses are still derived from
the subject's own rig, because the pose is the thing being compared.

THE HEATMAP IS EDGE STRETCH, because that is the reported defect. Each
vertex is coloured by the mean of `posed_length / rest_length` over the
edges touching it: 1.0 is rigid, above 1 is stretch, below 1 is
collapse. It is a RATIO, so it does not care how big the arm is, and it
is taken from the DEPSGRAPH-EVALUATED mesh, so it sees what the skin
actually does rather than what the weights say it should. "Rubber" and
"collapse" are both directly visible in it and neither is visible in a
clay render -- which is why the clay pass alone would have let this ship
again.

FRAMING IS NOT MEASUREMENT. The close elbow and shoulder views are
centred on a bone head and sized by a fraction of a bone length. That
fraction chooses how much of the arm is in the picture and nothing else;
no number in `arm-deformation.json` is derived from it.

THIS BOARD APPROVES NOTHING, WRITES NO BLEND AND MOVES NO BONE
PERMANENTLY. It opens the subject read-only, poses it in memory,
renders, measures, clears the pose, and saves nothing back. Whether the
deformation is acceptable is Gary's judgement, and nothing here may
record one.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Quaternion, Vector

#: Below this the upper and lower arm are collinear and their cross
#: product is noise rather than a flexion axis.
MIN_BEND_DEG = 5.0
MIN_PERP_FRAC = 0.05

#: Poses, as a declared programme. Every entry names a bone role, a
#: derived axis role and a signed magnitude in degrees; nothing here is
#: a coordinate, and `to_horizontal` is solved from the rig.
POSES = {
    "neutral": [],
    "horizontal": [("upper", "elevate", "to_horizontal")],
    "flex45": [("lower", "flex", 45.0)],
    "flex90": [("lower", "flex", 90.0)],
    "flex120": [("lower", "flex", 120.0)],
    "horizontal_flex90": [("upper", "elevate", "to_horizontal"),
                          ("lower", "flex", 90.0)],
    "shoulder_elevation": [("upper", "elevate", 45.0)],
    "roll_in": [("lower", "roll", 75.0)],
    "roll_out": [("lower", "roll", -75.0)],
    # THE HAND TWISTS, THE FOREARM DOES NOT. This is what VRChat's wrist
    # tracking actually hands the rig -- the hand bone rolled about the
    # forearm axis -- and it is the motion a forearm twist helper exists
    # to distribute. `roll_in`/`roll_out` roll the LowerArm bone itself
    # and are kept: on a rig with no helper the two are the same seam,
    # and on a rig with one they measure two different things.
    "hand_roll_in": [("hand", "roll", 75.0)],
    "hand_roll_out": [("hand", "roll", -75.0)],
}
DEFAULT_POSES = ("neutral", "horizontal", "flex45", "flex90", "flex120",
                 "horizontal_flex90", "shoulder_elevation",
                 "roll_in", "roll_out", "hand_roll_in", "hand_roll_out")

#: Helper bones a rig MAY carry, and which segment each one's mass is
#: counted under for the dominance partition. A vertex whose mass sits
#: mostly on a helper is still an arm vertex, and a partition that
#: dropped it would hide exactly the vertices the helper exists to
#: govern -- the elbow ring and the twisting forearm.
HELPER_SEGMENTS = {"ElbowSupport": "lower", "LowerArmTwist": "lower", "LowerArmTwistHalf": "lower"}

#: An edge that reaches three times its rest length under a pose is a
#: tear, whatever the rest of the arm does: no skin stretches by 200%.
TEAR_RATIO = 3.0

DEFAULT_VIEWS = ("front", "back", "profile", "elbow", "shoulder", "full", "quarter")
#: `full` and `quarter` frame the WHOLE character (front, and three-quarter
#: from the posed arm's side) so a local correction cannot hide a bad
#: overall silhouette (Gary, 2026-09-15, item 4)
#: `strain` colours per-vertex mean EDGE STRETCH against rest (blue = shorter,
#: red = longer). It is a strain/stretch map and nothing else: it says nothing
#: about which bone moves a vertex. It was called `heat`, which read as a
#: weight map; `heat` is still accepted and renders as `strain`.
DEFAULT_PASSES = ("clay", "strain", "skeleton")
#: `textured` renders the subject in its OWN materials, with every other
#: object visible, and is opted into rather than default because it
#: shows what the clay hides (seams, the cuff, the forearm island) and
#: hides what the clay shows (the fold), so a board needs both.
#: `weights` renders the ACTUAL bone-weight map, one image per deforming
#: bone of the side's arm (UpperArm, LowerArm, Hand and any helper present),
#: read from the body's vertex groups: black = 0, through blue and green, to
#: red = 1. It is kept separate from `strain` because a weight map and a
#: stretch map answer different questions.
OPTIONAL_PASSES = ("textured", "weights")
PASS_ALIASES = {"heat": "strain"}

#: Stretch ratios mapped to colour, symmetric about 1.0 so that a
#: collapse and a stretch of equal severity are equally loud.
STRETCH_LO = 0.70
STRETCH_HI = 1.30

#: How much of the arm a close view holds, as a fraction of the bone it
#: is centred on. FRAMING ONLY -- see the module docstring.
CLOSE_FRACTION = 0.75

#: Vertices whose dominant arm weight is below this are not counted as
#: belonging to a segment. It is the same dominance floor the rest of
#: this campaign uses, and it is a REPORTING partition, not a weighting.
DOMINANCE = 0.5

#: Width of one along-the-arm bin, in millimetres. Declared in
#: millimetres and never in stations, because a window counted in
#: stations changes meaning the moment two subjects are walked at two
#: step sizes -- the defect that nearly produced "the shipped arm has no
#: visible elbow."
BIN_MM = 10.0

NEWLINE = chr(10)


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out, key = {}, None
    for token in argv:
        if token.startswith("--"):
            key = token[2:]
            out[key] = True
        elif key is not None:
            out[key] = token
            key = None
    return out


def _refuse(message):
    raise SystemExit("REFUSED: %s" % message)


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _scale_to_mm():
    """Millimetres per Blender unit, from the scene's own unit settings.

    The blends here are authored in METRES, so this is 1000. It is read
    rather than assumed, because a subject authored in centimetres would
    otherwise produce a plausible board with every number ten times
    wrong.
    """
    return float(bpy.context.scene.unit_settings.scale_length or 1.0) * 1000.0


def _find_rig():
    arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    if len(arms) != 1:
        _refuse("expected exactly one armature, found %d: %s"
                % (len(arms), [o.name for o in arms]))
    arm = arms[0]
    meshes = [o for o in bpy.data.objects
              if o.type == "MESH" and any(
                  m.type == "ARMATURE" and m.object == arm
                  for m in o.modifiers)]
    if not meshes:
        _refuse("no mesh is bound to %s" % arm.name)
    return arm, meshes


def _bone_names(arm, side):
    names = {"shoulder": "%sShoulder" % side, "upper": "%sUpperArm" % side,
             "lower": "%sLowerArm" % side, "hand": "%sHand" % side}
    missing = [n for n in names.values() if n not in arm.data.bones]
    if missing:
        _refuse("%s arm is incomplete; missing %s" % (side, missing))
    return names


def _derive_axes(arm, side, names):
    """This side's flexion, elevation and roll axes, in ARMATURE space.

    Derived from this armature's own rest matrices and from nothing
    else. Each side is derived separately; the two are compared only
    afterwards, as evidence about the derivation.
    """
    bones = arm.data.bones
    upper, lower = bones[names["upper"]], bones[names["lower"]]
    upper_dir = upper.tail_local - upper.head_local
    lower_dir = lower.tail_local - lower.head_local
    if upper_dir.length < 1e-9 or lower_dir.length < 1e-9:
        _refuse("%s arm has a zero-length bone" % side)
    upper_dir, lower_dir = upper_dir.normalized(), lower_dir.normalized()

    bend = math.degrees(upper_dir.angle(lower_dir))
    if bend < MIN_BEND_DEG:
        _refuse(
            "%s upper and lower arm are %.3f deg apart, below the %.1f deg "
            "needed for cross(upper, lower) to be a flexion axis rather than "
            "noise. This board will not choose an axis for a straight arm."
            % (side, bend, MIN_BEND_DEG))

    flex = upper_dir.cross(lower_dir).normalized()
    # Flexion must CLOSE the elbow: a positive rotation about `flex` has
    # to move the wrist toward the shoulder. The sign is tested, not
    # assumed, because the mirrored side flips the cross product and a
    # board that photographed the Left flexing while the Right extended
    # would read as an asymmetry defect that does not exist.
    wrist = lower.tail_local
    probe = (Matrix.Rotation(math.radians(10.0), 4, flex)
             @ (wrist - lower.head_local)) + lower.head_local
    if (probe - upper.head_local).length > (wrist - upper.head_local).length:
        flex = -flex

    # The forearm roll axis is the forearm itself, so its sign is
    # MIRRORED between sides and a bare +75 deg is anatomically
    # opposite on Left and Right. Unsigned, this board reported Left
    # "pronate" max 1.44389 against Right 1.14301 and would have been
    # read as a chirality defect; the true pair is Left roll +75 with
    # Right roll -75, which agree. So the sign is TESTED, like flexion:
    # a positive roll carries the hand bone's off-axis offset TOWARD the
    # midline (|x| decreasing). That is a declared, derivable,
    # mirror-correct convention. It is NOT a claim about which
    # direction is anatomical pronation: naming that needs a palm
    # normal this board does not measure, so the poses are named
    # roll_in / roll_out for what is actually derived.
    hand = bones[names["hand"]]
    off = hand.tail_local - hand.head_local
    perp = off - lower_dir * off.dot(lower_dir)
    if perp.length < MIN_PERP_FRAC * max(off.length, 1e-9):
        _refuse(
            "%s hand bone is within %.1f%% of collinear with the forearm "
            "(perp %.4f of %.4f), so it cannot orient the roll sign. This "
            "board will not roll a forearm in an untested direction."
            % (side, MIN_PERP_FRAC * 100.0, perp.length, off.length))
    roll = Vector(lower_dir)
    rolled = Matrix.Rotation(math.radians(10.0), 4, roll) @ perp
    if abs(rolled.x) > abs(perp.x):
        roll = -roll

    up = Vector((0.0, 0.0, 1.0))
    elevate = upper_dir.cross(up)
    if elevate.length < 1e-6:
        _refuse("%s upper arm is vertical; the elevation axis is degenerate"
                % side)
    elevate = elevate.normalized()
    raised = (Matrix.Rotation(math.radians(10.0), 4, elevate)
              @ (upper.tail_local - upper.head_local)) + upper.head_local
    if raised.z < upper.tail_local.z:
        elevate = -elevate

    chord = bones[names["hand"]].head_local - upper.head_local
    to_horizontal = -math.degrees(math.asin(
        max(-1.0, min(1.0, chord.z / max(chord.length, 1e-9)))))

    return {"flex_axis": [round(v, 9) for v in flex],
            "elevate_axis": [round(v, 9) for v in elevate],
            "roll_axis": [round(v, 9) for v in roll],
            "roll_perp_fraction": round(perp.length / max(off.length, 1e-9), 6),
            "rest_bend_deg": round(bend, 4),
            "chord_from_horizontal_deg": round(-to_horizontal, 4),
            "to_horizontal_deg": round(to_horizontal, 4)}


# --------------------------------------------------------------------- render

def _engine(res):
    scene = bpy.context.scene
    chosen = None
    for candidate in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
        try:
            scene.render.engine = candidate
            chosen = candidate
            break
        except TypeError:
            continue
    if chosen is None:
        _refuse("neither BLENDER_EEVEE_NEXT nor BLENDER_EEVEE exists in this "
                "build; this board will not silently fall back to another "
                "renderer and call the result a matched pair")
    scene.render.resolution_x = res
    scene.render.resolution_y = res
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.film_transparent = False
    world = bpy.data.worlds.get("af_arm_world") or bpy.data.worlds.new(
        "af_arm_world")
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs[0].default_value = (0.18, 0.18, 0.19, 1.0)
        bg.inputs[1].default_value = 1.0
    scene.world = world
    return chosen


def _clay_material():
    mat = bpy.data.materials.get("af_arm_clay") or bpy.data.materials.new(
        "af_arm_clay")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = (0.62, 0.60, 0.58, 1.0)
        if "Roughness" in bsdf.inputs:
            bsdf.inputs["Roughness"].default_value = 0.62
        if "Metallic" in bsdf.inputs:
            bsdf.inputs["Metallic"].default_value = 0.0
    return mat


def _ghost_material():
    """Clay, but see-through, so the skeleton pass shows the bones."""
    mat = bpy.data.materials.get("af_arm_ghost") or bpy.data.materials.new(
        "af_arm_ghost")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = (0.55, 0.55, 0.58, 1.0)
        if "Alpha" in bsdf.inputs:
            bsdf.inputs["Alpha"].default_value = 0.22
    for attr, value in (("blend_method", "BLEND"),
                        ("surface_render_method", "BLENDED")):
        if hasattr(mat, attr):
            try:
                setattr(mat, attr, value)
            except (TypeError, AttributeError):
                pass
    if hasattr(mat, "show_transparent_back"):
        mat.show_transparent_back = False
    return mat


def _heat_material(attribute):
    mat = bpy.data.materials.get("af_arm_heat") or bpy.data.materials.new(
        "af_arm_heat")
    mat.use_nodes = True
    tree = mat.node_tree
    tree.nodes.clear()
    out = tree.nodes.new("ShaderNodeOutputMaterial")
    emit = tree.nodes.new("ShaderNodeEmission")
    col = tree.nodes.new("ShaderNodeVertexColor")
    col.layer_name = attribute
    emit.inputs["Strength"].default_value = 1.0
    tree.links.new(col.outputs["Color"], emit.inputs["Color"])
    tree.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    return mat


def _bone_material():
    mat = bpy.data.materials.get("af_arm_bone") or bpy.data.materials.new(
        "af_arm_bone")
    mat.use_nodes = True
    tree = mat.node_tree
    tree.nodes.clear()
    out = tree.nodes.new("ShaderNodeOutputMaterial")
    emit = tree.nodes.new("ShaderNodeEmission")
    emit.inputs["Color"].default_value = (1.0, 0.18, 0.10, 1.0)
    emit.inputs["Strength"].default_value = 1.1
    tree.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    return mat


def _heat_colour(ratio):
    """Blue below 1.0, near-white at 1.0, red above it."""
    if ratio >= 1.0:
        t = min(1.0, (ratio - 1.0) / max(STRETCH_HI - 1.0, 1e-9))
        return (0.92, 0.92 - 0.80 * t, 0.90 - 0.84 * t, 1.0)
    t = min(1.0, (1.0 - ratio) / max(1.0 - STRETCH_LO, 1e-9))
    return (0.92 - 0.84 * t, 0.92 - 0.50 * t, 0.90, 1.0)


def _weight_colour(w):
    """Black at 0, blue, green, yellow, red at 1 -- a weight, not a stretch."""
    w = max(0.0, min(1.0, float(w)))
    stops = ((0.0, (0.02, 0.02, 0.04)), (0.25, (0.05, 0.15, 0.85)),
             (0.5, (0.05, 0.80, 0.25)), (0.75, (0.95, 0.85, 0.05)),
             (1.0, (0.95, 0.08, 0.05)))
    for (a, ca), (b, cb) in zip(stops, stops[1:]):
        if w <= b:
            t = (w - a) / (b - a)
            return tuple(ca[i] + (cb[i] - ca[i]) * t for i in range(3)) + (1.0,)
    return stops[-1][1] + (1.0,)


def _tube(a, b, radius, sides=8):
    """Vertices and triangles for one capped tube from `a` to `b`."""
    axis = b - a
    length = axis.length
    if length < 1e-9:
        return [], []
    axis = axis / length
    helper = Vector((0.0, 0.0, 1.0))
    if abs(axis.dot(helper)) > 0.9:
        helper = Vector((1.0, 0.0, 0.0))
    u = axis.cross(helper).normalized()
    v = axis.cross(u).normalized()
    verts, faces = [], []
    for base in (a, b):
        for i in range(sides):
            angle = 2.0 * math.pi * i / sides
            verts.append(base + u * (radius * math.cos(angle))
                         + v * (radius * math.sin(angle)))
    for i in range(sides):
        j = (i + 1) % sides
        faces.append((i, j, sides + j))
        faces.append((i, sides + j, sides + i))
    centre_a, centre_b = len(verts), len(verts) + 1
    verts.extend([a.copy(), b.copy()])
    for i in range(sides):
        j = (i + 1) % sides
        faces.append((centre_a, j, i))
        faces.append((centre_b, sides + i, sides + j))
    return verts, faces


def _rebuild_skeleton(obj, segments, joints, radius):
    verts, faces = [], []

    def add(v, f):
        offset = len(verts)
        verts.extend(v)
        faces.extend([(x + offset, y + offset, z + offset) for x, y, z in f])

    for a, b in segments:
        add(*_tube(a, b, radius))
    for point in joints:
        nub = Vector((0.0, 0.0, radius * 1.6))
        add(*_tube(point - nub, point + nub, radius * 1.8))
    mesh = obj.data
    mesh.clear_geometry()
    mesh.from_pydata([tuple(p) for p in verts], [], faces)
    mesh.update()


def _look_at(obj, location, target):
    obj.location = location
    obj.rotation_euler = (location - target).to_track_quat("Z", "Y").to_euler()


def main():
    args = _args()
    for required in ("blend", "out"):
        if not args.get(required):
            _refuse("--%s is required" % required)

    blend = Path(args["blend"]).resolve()
    out_dir = Path(args["out"]).resolve()
    frames_dir = out_dir / "frames"
    res = int(args.get("res") or 900)
    render = not args.get("no-render")
    sides = [s for s in str(args.get("sides") or "Left,Right").split(",") if s]
    pose_names = [p for p in str(
        args.get("poses") or ",".join(DEFAULT_POSES)).split(",") if p]
    views = [v for v in str(
        args.get("views") or ",".join(DEFAULT_VIEWS)).split(",") if v]
    passes = [PASS_ALIASES.get(p, p) for p in str(
        args.get("passes") or ",".join(DEFAULT_PASSES)).split(",") if p]

    unknown = [p for p in pose_names if p not in POSES]
    if unknown:
        _refuse("unknown poses %s; this board declares %s"
                % (unknown, sorted(POSES)))
    if "neutral" not in pose_names:
        _refuse("'neutral' is the rest reference every stretch ratio is "
                "measured against and cannot be omitted")
    bad = [v for v in views if v not in DEFAULT_VIEWS]
    if bad:
        _refuse("unknown views %s; this board declares %s"
                % (bad, list(DEFAULT_VIEWS)))
    bad = [p for p in passes if p not in DEFAULT_PASSES + OPTIONAL_PASSES]
    if bad:
        _refuse("unknown passes %s; this board declares %s"
                % (bad, list(DEFAULT_PASSES)))

    out_dir.mkdir(parents=True, exist_ok=True)
    if render:
        frames_dir.mkdir(parents=True, exist_ok=True)

    digest = _sha256(blend)
    cameras_from = None
    if args.get("cameras-from"):
        cam_path = Path(args["cameras-from"]).resolve()
        if not cam_path.is_file():
            _refuse("--cameras-from %s is not a file" % cam_path)
        prior = json.loads(cam_path.read_text(encoding="utf-8"))
        if prior.get("schema") != "af-arm-deformation-board/1":
            _refuse("--cameras-from %s is not an arm deformation board"
                    % cam_path)
        if not prior.get("cameras"):
            _refuse("--cameras-from %s recorded no cameras (was it a "
                    "--no-render run?)" % cam_path)
        cameras_from = {"path": str(cam_path), "sha256": _sha256(cam_path),
                        "subject": prior.get("subject"),
                        "cameras": prior["cameras"]}
    bpy.ops.wm.open_mainfile(filepath=str(blend))
    scale_mm = _scale_to_mm()
    arm, meshes = _find_rig()
    body = max(meshes, key=lambda o: len(o.data.vertices))
    label = args.get("label") or blend.stem

    names, axes = {}, {}
    for side in sides:
        names[side] = _bone_names(arm, side)
        axes[side] = _derive_axes(arm, side, names[side])

    # ---- posing --------------------------------------------------------
    def clear_pose():
        for pb in arm.pose.bones:
            pb.rotation_mode = "QUATERNION"
            pb.rotation_quaternion = Quaternion((1.0, 0.0, 0.0, 0.0))
            pb.location = (0.0, 0.0, 0.0)
            pb.scale = (1.0, 1.0, 1.0)
        bpy.context.view_layer.update()

    def rotate(bone_name, axis_armature, degrees):
        if abs(float(degrees)) < 1e-12:
            return
        rest = arm.data.bones[bone_name].matrix_local.to_3x3()
        local = rest.inverted() @ Vector(axis_armature)
        if local.length < 1e-9:
            _refuse("degenerate axis on %s" % bone_name)
        pb = arm.pose.bones[bone_name]
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = pb.rotation_quaternion @ Quaternion(
            local.normalized(), math.radians(float(degrees)))

    def apply(pose_name, side):
        clear_pose()
        applied = {}
        for role, axis_role, magnitude in POSES[pose_name]:
            degrees = (axes[side]["to_horizontal_deg"]
                       if magnitude == "to_horizontal" else float(magnitude))
            rotate(names[side][role], axes[side]["%s_axis" % axis_role],
                   degrees)
            applied["%s.%s" % (role, axis_role)] = round(degrees, 4)
        bpy.context.view_layer.update()
        return applied

    def evaluated_points():
        dg = bpy.context.evaluated_depsgraph_get()
        ev = body.evaluated_get(dg)
        mesh = ev.to_mesh()
        pts = [body.matrix_world @ v.co.copy() for v in mesh.vertices]
        ev.to_mesh_clear()
        return pts

    edges = [(e.vertices[0], e.vertices[1]) for e in body.data.edges]
    clear_pose()
    rest_pts = evaluated_points()
    if len(rest_pts) != len(body.data.vertices):
        _refuse("the evaluated mesh has %d vertices against the base mesh's "
                "%d; a stretch ratio indexed across two different topologies "
                "is not a measurement"
                % (len(rest_pts), len(body.data.vertices)))
    rest_len = [(rest_pts[a] - rest_pts[b]).length for a, b in edges]

    # ---- which vertices belong to which arm segment ---------------------
    groups = {g.index: g.name for g in body.vertex_groups}

    def segment_vertices(side):
        want = {names[side]["upper"]: "upper", names[side]["lower"]: "lower"}
        for suffix, seg in HELPER_SEGMENTS.items():
            want["%s%s" % (side, suffix)] = seg
        out = {"upper": set(), "lower": set()}
        for v in body.data.vertices:
            mass = {"upper": 0.0, "lower": 0.0}
            for g in v.groups:
                name = groups.get(g.group)
                if name in want:
                    mass[want[name]] += g.weight
            best = max(mass, key=mass.get)
            if mass[best] >= DOMINANCE:
                out[best].add(v.index)
        return out

    segments = {side: segment_vertices(side) for side in sides}
    for side in sides:
        for seg, members in segments[side].items():
            if not members:
                _refuse("%s %s arm owns no vertex at dominance >= %.2f; the "
                        "heatmap would be empty and an empty heatmap looks "
                        "exactly like a pass"
                        % (side, seg, DOMINANCE))

    # ---- WHERE along the arm the deformation lives ----------------------
    # The axis is the shoulder-to-wrist chord of THIS rig, which is the
    # same chord `registration-current.json` walks and the same one the
    # visible elbow waist (216.0 mm Left, 212.0 mm Right) and the
    # armature elbow (168.89 mm) are quoted against. Sharing the axis is
    # the whole point: a deformation band and a surface landmark measured
    # on two different rulers cannot be compared, and comparing them
    # anyway is how "0.43 versus 0.55" got into the repository.
    along = {}
    for side in sides:
        bones = arm.data.bones
        origin = arm.matrix_world @ bones[names[side]["upper"]].head_local
        far = arm.matrix_world @ bones[names[side]["hand"]].head_local
        chord = far - origin
        if chord.length < 1e-9:
            _refuse("%s shoulder and wrist coincide; there is no arm axis"
                    % side)
        direction = chord.normalized()
        members = sorted(segments[side]["upper"] | segments[side]["lower"])
        along[side] = {
            "origin": origin, "direction": direction,
            "chord_mm": round(chord.length * scale_mm, 4),
            "members": members,
            "at": {i: (rest_pts[i] - origin).dot(direction) * scale_mm
                   for i in members},
        }

    def rotation_hinge(side, points, pose_name):
        """WHERE THE SKIN BENDS, measured as rotation rather than strain.

        For a pure flexion pose, every arm vertex has turned about the
        flexion axis through the posed elbow by some fraction of the
        applied angle: 0 where the skin follows the upper arm, 1 where it
        follows the forearm. The hinge is where that fraction crosses
        one half, read from the per-bin mean along the arm. The
        deformation centroid beside it is the centre of mass of edge
        STRAIN, which is a different quantity: a helper bone that
        carries half the rotation at the joint spreads the strain
        symmetrically in arc but not in chord, and the centroid then
        drifts proximal of a hinge that has not moved. Both are
        recorded; neither replaces the other's name.
        """
        programme = POSES[pose_name]
        flex = [row for row in programme if row[1] == "flex"]
        if len(programme) != 1 or not flex:
            return None                       # only pure flexion poses
        theta = math.radians(float(flex[0][2]))
        axis = Vector(axes[side]["flex_axis"]).normalized()
        pose = arm.pose.bones
        elbow = arm.matrix_world @ pose[names[side]["lower"]].head
        at = along[side]["at"]
        buckets = {}
        for index in along[side]["members"]:
            a = rest_pts[index] - elbow
            b = points[index] - elbow
            a -= axis * a.dot(axis)
            b -= axis * b.dot(axis)
            if a.length < 1e-6 or b.length < 1e-6:
                continue
            angle = math.atan2(axis.dot(a.cross(b)), a.dot(b))
            buckets.setdefault(int(math.floor(at[index] / BIN_MM)), []).append(
                angle / theta)
        rows = [(round((key + 0.5) * BIN_MM, 3),
                 sum(vals) / len(vals), len(vals))
                for key, vals in sorted(buckets.items())]
        def crossing(level):
            for (a0, f0, _), (a1, f1, _) in zip(rows, rows[1:]):
                if f0 < level <= f1:
                    return a0 + (a1 - a0) * (level - f0) / max(f1 - f0, 1e-12)
            return None

        # THE HINGE IS THE CENTRE OF THE ROTATION TRANSITION, from a
        # quarter turn to three quarters, not the point where the mean
        # first touches one half: a support bone carrying half the
        # rotation makes a PLATEAU at 0.5 around the joint, and "first
        # crossing" then reads the plateau's proximal edge. On the worn
        # candidate and on the joint-only correction the two readings
        # agree to within a bin, which is what validates the estimator.
        lo, hi, half = crossing(0.25), crossing(0.75), crossing(0.5)
        hinge = (0.5 * (lo + hi)) if (lo is not None and hi is not None) else half
        return {"applied_deg": round(math.degrees(theta), 3),
                "fraction_by_bin": [[a, round(f, 4), n] for a, f, n in rows],
                "rotation_quarter_mm": None if lo is None else round(lo, 3),
                "rotation_three_quarter_mm": None if hi is None else round(hi, 3),
                "rotation_half_crossing_mm": None if half is None else round(half, 3),
                "rotation_hinge_mm": None if hinge is None else round(hinge, 3)}

    def profile(side, ratios):
        """Stretch against distance along the arm, in millimetre bins."""
        at = along[side]["at"]
        buckets = {}
        for index in along[side]["members"]:
            buckets.setdefault(
                int(math.floor(at[index] / BIN_MM)), []).append(ratios[index])
        rows, weight_sum, weighted = [], 0.0, 0.0
        for key in sorted(buckets):
            values = buckets[key]
            extreme = max(abs(v - 1.0) for v in values)
            rows.append({"along_mm": round((key + 0.5) * BIN_MM, 3),
                         "n": len(values),
                         "min": round(min(values), 5),
                         "mean": round(sum(values) / len(values), 5),
                         "max": round(max(values), 5),
                         "worst_abs_deviation": round(extreme, 5)})
        for index in along[side]["members"]:
            w = abs(ratios[index] - 1.0)
            weight_sum += w
            weighted += w * at[index]
        return {"bin_mm": BIN_MM, "bins": rows,
                "deformation_centroid_mm": (round(weighted / weight_sum, 3)
                                            if weight_sum > 1e-12 else None)}

    report = {
        "schema": "af-arm-deformation-board/1",
        "producer": "blender_scripts/qa/arm_deformation_board.py",
        "subject": {"path": str(blend), "sha256": digest, "label": label,
                    "armature": arm.name, "mesh": body.name,
                    "vertices": len(body.data.vertices), "edges": len(edges)},
        "units": {"scale_length_mm_per_unit": scale_mm},
        "settings": {"resolution": res, "poses": pose_names, "sides": sides,
                     "views": views if render else [],
                     "passes": passes if render else [],
                     "rendered": bool(render),
                     "min_bend_deg": MIN_BEND_DEG,
                     "dominance_floor": DOMINANCE,
                     "close_framing_fraction": CLOSE_FRACTION,
                     "stretch_colour_range": [STRETCH_LO, STRETCH_HI]},
        "axes": axes,
        "along_axis": {
            side: {"origin_mm": [round(v * scale_mm, 4)
                                 for v in along[side]["origin"]],
                   "direction": [round(v, 6)
                                 for v in along[side]["direction"]],
                   "chord_mm": along[side]["chord_mm"],
                   "members": len(along[side]["members"])}
            for side in sides},
        "segment_vertex_counts": {
            side: {seg: len(members)
                   for seg, members in segments[side].items()}
            for side in sides},
        "helper_bones_present": {
            side: sorted("%s%s" % (side, suffix) for suffix in HELPER_SEGMENTS
                         if "%s%s" % (side, suffix) in arm.data.bones)
            for side in sides},
        "cameras": {},
        "cameras_from": ({k: cameras_from[k] for k in ("path", "sha256", "subject")}
                         if cameras_from else None),
        "poses": {},
        "renders": [],
    }

    # ---- cameras, derived from the REST arm and then held ---------------
    cam = sun = skeleton = heat_attr = originals = None
    clay = ghost = heat = None
    frames = {}
    if render:
        report["settings"]["engine"] = _engine(res)
        cam_data = bpy.data.cameras.new("af_arm_cam")
        cam_data.type = "ORTHO"
        cam = bpy.data.objects.new("af_arm_cam", cam_data)
        bpy.context.scene.collection.objects.link(cam)
        bpy.context.scene.camera = cam

        sun_data = bpy.data.lights.new("af_arm_sun", type="SUN")
        sun_data.energy = 3.0
        sun = bpy.data.objects.new("af_arm_sun", sun_data)
        bpy.context.scene.collection.objects.link(sun)

        skeleton = bpy.data.objects.new(
            "af_arm_skeleton", bpy.data.meshes.new("af_arm_skeleton"))
        skeleton.data.materials.append(_bone_material())
        bpy.context.scene.collection.objects.link(skeleton)
        skeleton.hide_render = True

        heat_attr = "af_stretch"
        if heat_attr not in body.data.color_attributes:
            body.data.color_attributes.new(
                name=heat_attr, type="FLOAT_COLOR", domain="POINT")
        originals = list(body.data.materials)
        clay, ghost = _clay_material(), _ghost_material()
        heat = _heat_material(heat_attr)

        bones = arm.data.bones
        for side in sides:
            shoulder = arm.matrix_world @ bones[names[side]["upper"]].head_local
            elbow = arm.matrix_world @ bones[names[side]["lower"]].head_local
            wrist = arm.matrix_world @ bones[names[side]["hand"]].head_local
            outward = 1.0 if shoulder.x >= 0.0 else -1.0
            members = sorted(segments[side]["upper"] | segments[side]["lower"])
            arm_pts = [rest_pts[i] for i in members]
            upper_len = (elbow - shoulder).length
            lower_len = (wrist - elbow).length
            directions = {"front": Vector((0.0, -1.0, 0.0)),
                          "back": Vector((0.0, 1.0, 0.0)),
                          "profile": Vector((outward, 0.0, 0.0)),
                          "elbow": Vector((0.0, -1.0, 0.0)),
                          "shoulder": Vector((0.0, -1.0, 0.0)),
                          "full": Vector((0.0, -1.0, 0.0)),
                          "quarter": Vector((0.7 * outward, -0.7, 0.0))}
            body_lo = Vector([min(p[i] for p in rest_pts) for i in range(3)])
            body_hi = Vector([max(p[i] for p in rest_pts) for i in range(3)])
            for view in views:
                prior_cam = cameras_from["cameras"].get("%s.%s" % (side, view)) if cameras_from is not None else None
                if cameras_from is not None and prior_cam is None and view not in ("full", "quarter"):
                    _refuse("--cameras-from board has no camera %s.%s" % (side, view))
                if prior_cam is not None:
                    centre = Vector([v / scale_mm for v in prior_cam["centre_mm"]])
                    direction = Vector(prior_cam["direction"]).normalized()
                    reach = float(prior_cam["ortho_scale_mm"]) / scale_mm / 2.3
                else:
                    if cameras_from is not None:
                        # the whole-character views post-date the matched board;
                        # they are framed from the subject's own rest bounds and
                        # recorded, so the NEXT board can match them
                        report.setdefault("cameras_framed_fresh", []).append("%s.%s" % (side, view))
                    direction = directions[view].normalized()
                    if view == "elbow":
                        centre = elbow.copy()
                        reach = CLOSE_FRACTION * min(upper_len, lower_len)
                    elif view == "shoulder":
                        centre = shoulder.copy()
                        reach = CLOSE_FRACTION * upper_len
                    elif view in ("full", "quarter"):
                        centre = (body_lo + body_hi) * 0.5
                        reach = 1.05 * max(body_hi - body_lo) / 2.3
                    else:
                        centre = sum(arm_pts, Vector()) / len(arm_pts)
                        reach = max((p - centre).length for p in arm_pts)
                frames[(side, view)] = {"centre": centre,
                                        "direction": direction,
                                        "ortho": 2.3 * reach,
                                        "distance": 6.0 * max(reach, 1e-4)}
                report["cameras"]["%s.%s" % (side, view)] = {
                    "centre_mm": [round(v * scale_mm, 4) for v in centre],
                    "direction": [round(v, 6) for v in direction],
                    "ortho_scale_mm": round(2.3 * reach * scale_mm, 4)}

    others = [o for o in bpy.data.objects
              if o.type == "MESH" and o is not body and o is not skeleton]
    # the rebuilt arms carry their garments as their own objects: they
    # pose with the arm and render in the clay pass as clay
    # per-avatar: `--garment-prefix a,b` (default keeps the recorded Lord Z name)
    garment_prefixes = tuple(x for x in str(args.get("garment-prefix") or "Beeruz_Arm").split(",") if x)
    garments = [o for o in others if o.name.startswith(garment_prefixes)]
    garment_originals = {o.name: list(o.data.materials) for o in garments}

    def set_materials(material):
        # SLOTS ARE SWAPPED IN PLACE, NEVER CLEARED: `materials.clear()`
        # resets every face's material index to 0, and a body with a
        # hands slot and an arms slot then paints them with the body
        # atlas in the textured pass (found 2026-09-15 on the rest board)
        if not body.data.materials:
            body.data.materials.append(material)
        for i in range(len(body.data.materials)):
            body.data.materials[i] = material
        for o in garments:
            if not o.data.materials:
                o.data.materials.append(material)
            for i in range(len(o.data.materials)):
                o.data.materials[i] = material

    def restore_materials():
        for i in range(len(body.data.materials)):
            body.data.materials[i] = originals[i] if i < len(originals) else None
        for o in garments:
            for i in range(len(o.data.materials)):
                o.data.materials[i] = garment_originals[o.name][i] if i < len(garment_originals[o.name]) else None

    def render_pass(kind, side, pose_name, points):
        if kind == "strain" or kind.startswith("weights-"):
            set_materials(heat)
            for obj in others:
                obj.hide_render = True
            skeleton.hide_render = True
        elif kind == "clay":
            set_materials(clay)
            for obj in others:
                obj.hide_render = obj not in garments
            skeleton.hide_render = True
        elif kind == "textured":
            restore_materials()
            for obj in others:
                obj.hide_render = False
            skeleton.hide_render = True
        else:
            set_materials(ghost)
            for obj in others:
                obj.hide_render = True
            pose = arm.pose.bones
            pairs = [(arm.matrix_world @ pose[names[side][role]].head,
                      arm.matrix_world @ pose[names[side][role]].tail)
                     for role in ("shoulder", "upper", "lower")]
            joints = [p[0] for p in pairs] + [pairs[-1][1]]
            span = max((joints[-1] - joints[0]).length, 1e-4)
            _rebuild_skeleton(skeleton, pairs, joints, 0.010 * span)
            skeleton.hide_render = False

        written = []
        for view in views:
            frame = frames[(side, view)]
            centre, direction = frame["centre"], frame["direction"]
            location = centre + direction * frame["distance"]
            _look_at(cam, location, centre)
            cam.data.ortho_scale = frame["ortho"]
            # Only the CLIPPING follows the posed points; the camera does
            # not, so a before and an after stay comparable.
            far = max((p - location).length for p in points) * 1.25
            cam.data.clip_start = max(1e-4, frame["distance"] * 0.02)
            cam.data.clip_end = max(far, frame["distance"] * 1.5)
            _look_at(sun, location + Vector((0.0, 0.0, frame["distance"])),
                     centre)
            name = "%s__%s__%s__%s__%s.png" % (
                label, side, pose_name, view, kind)
            path = frames_dir / name
            bpy.context.scene.render.filepath = str(path)
            bpy.ops.render.render(write_still=True)
            written.append({"pose": pose_name, "side": side, "view": view,
                            "pass": kind, "file": "frames/" + name,
                            "sha256": _sha256(path)})
        return written

    # ---- actual bone weights, per side, for the `weights` pass ------------
    weight_maps = {}
    if render and "weights" in passes:
        n_body = len(body.data.vertices)
        for side in sides:
            wanted = [names[side][r] for r in ("upper", "lower", "hand")]
            wanted += sorted(g.name for g in body.vertex_groups
                             if g.name.startswith(side) and any(g.name.endswith(h) for h in HELPER_SEGMENTS)
                             or g.name.startswith("zz_" + side))
            maps = {}
            for gname in wanted:
                g = body.vertex_groups.get(gname)
                if g is None:
                    continue
                wl = [0.0] * n_body
                for v in body.data.vertices:
                    for ge in v.groups:
                        if ge.group == g.index:
                            wl[v.index] = ge.weight
                            break
                maps[gname] = wl
            weight_maps[side] = maps
        report["weight_maps"] = {side: sorted(m) for side, m in weight_maps.items()}

    # ---- stretch, per pose, per side, per segment -----------------------
    def stretch_per_vertex(points):
        total = [0.0] * len(points)
        count = [0] * len(points)
        for index, (a, b) in enumerate(edges):
            base = rest_len[index]
            if base < 1e-9:
                continue
            ratio = (points[a] - points[b]).length / base
            total[a] += ratio
            count[a] += 1
            total[b] += ratio
            count[b] += 1
        return [total[i] / count[i] if count[i] else 1.0
                for i in range(len(points))]

    def percentiles(values):
        if not values:
            return None
        ordered = sorted(values)

        def at(fraction):
            return ordered[min(len(ordered) - 1,
                               max(0, int(fraction * len(ordered))))]

        return {"n": len(ordered), "min": round(ordered[0], 5),
                "p01": round(at(0.01), 5), "p50": round(at(0.50), 5),
                "p99": round(at(0.99), 5), "max": round(ordered[-1], 5)}

    # ---- hard-refusal measurements: flips, tears, self-intersection ------
    # Gary's ruling (2026-09-15): the gates carry hard refusals for
    # flipped faces, inversion, tearing and self-intersection, and the
    # single-vertex extremes are diagnostics. These three counts are what
    # those refusals read. All three are taken over the ARM faces only
    # (every vertex in either segment of the side), per pose.
    from mathutils.bvhtree import BVHTree as _BVH
    arm_faces = {}
    for side in sides:
        members = segments[side]["upper"] | segments[side]["lower"]
        arm_faces[side] = [p for p in body.data.polygons if all(i in members for i in p.vertices)]
    # face adjacency inside the arm, for the fold test
    arm_face_adj = {}
    for side in sides:
        edge_faces = {}
        for k, p in enumerate(arm_faces[side]):
            for e in p.edge_keys:
                edge_faces.setdefault(e, []).append(k)
        adj = {}
        for lst in edge_faces.values():
            for a in lst:
                for b in lst:
                    if a != b:
                        adj.setdefault(a, []).append(b)
        arm_face_adj[side] = adj
    rest_edge_len = {}
    for side in sides:
        members = segments[side]["upper"] | segments[side]["lower"]
        rest_edge_len[side] = [(idx, rest_len[idx]) for idx, (a, b) in enumerate(edges)
                               if a in members and b in members and rest_len[idx] > 1e-9]

    def hard_counts(side, points):
        faces = arm_faces[side]
        # A FOLD, NOT A ROTATION. A forearm bent 120 degrees turns every
        # one of its normals by 120 degrees, so "normal opposes rest" is
        # not a flip test. A face is inverted when its posed normal
        # opposes the mean posed normal of the faces around it.
        normals = []
        for p in faces:
            vs = [points[i] for i in p.vertices]
            n1 = (vs[1] - vs[0]).cross(vs[2] - vs[0])
            normals.append(n1.normalized() if n1.length > 1e-12 else Vector((0.0, 0.0, 0.0)))
        flipped, flipped_at, flipped_index = 0, [], []
        for k, n in enumerate(normals):
            nb = arm_face_adj[side].get(k, ())
            if not nb:
                continue
            mean = Vector((0.0, 0.0, 0.0))
            for j in nb:
                mean += normals[j]
            if mean.length > 1e-9 and n.dot(mean) < 0.0:
                flipped += 1
                if len(flipped_at) < 24:
                    c = sum((points[i] for i in faces[k].vertices), Vector()) / len(faces[k].vertices)
                    flipped_at.append([round(v * scale_mm, 1) for v in c])
                    flipped_index.append(int(faces[k].index))
        torn, torn_at = 0, []
        for idx, base in rest_edge_len[side]:
            ratio = (points[edges[idx][0]] - points[edges[idx][1]]).length / base
            if ratio > TEAR_RATIO:
                torn += 1
                if len(torn_at) < 5:
                    c = (points[edges[idx][0]] + points[edges[idx][1]]) / 2.0
                    torn_at.append({"ratio": round(ratio, 3), "at_mm": [round(v * scale_mm, 1) for v in c]})
        # self-intersection: overlapping face pairs that share no vertex
        polys = [tuple(p.vertices) for p in faces]
        tree = _BVH.FromPolygons([tuple(q) for q in points], polys, all_triangles=False)
        pairs = tree.overlap(tree)
        crossing, crossing_at = 0, []
        seen = set()
        for a, b in pairs:
            if a == b or (b, a) in seen:
                continue
            seen.add((a, b))
            if set(polys[a]) & set(polys[b]):
                continue
            crossing += 1
            if len(crossing_at) < 8:
                c = sum((points[i] for i in polys[a]), Vector()) / len(polys[a])
                crossing_at.append([round(v * scale_mm, 1) for v in c])
        return {"flipped_faces": flipped, "flipped_at_mm": flipped_at, "flipped_face_index": flipped_index, "torn_edges": torn,
                "torn_at": torn_at, "self_intersecting_pairs": crossing, "self_intersecting_at_mm": crossing_at,
                "arm_faces": len(faces), "tear_ratio": TEAR_RATIO}

    for pose_name in pose_names:
        entry = {"applied": {}, "sides": {}}
        for side in sides:
            entry["applied"][side] = apply(pose_name, side)
            points = evaluated_points()
            ratios = stretch_per_vertex(points)
            per_side = {seg: percentiles([ratios[i] for i in sorted(members)])
                        for seg, members in segments[side].items()}
            per_side["hard"] = hard_counts(side, points)
            per_side["profile"] = profile(side, ratios)
            hinge = rotation_hinge(side, points, pose_name)
            if hinge is not None:
                for key in ("rotation_hinge_mm", "rotation_quarter_mm",
                            "rotation_three_quarter_mm", "rotation_half_crossing_mm"):
                    per_side["profile"][key] = hinge[key]
                per_side["profile"]["rotation_fraction_by_bin"] = hinge["fraction_by_bin"]
            pose = arm.pose.bones
            per_side["joint_mm"] = {
                role: [round(v * scale_mm, 4) for v in
                       (arm.matrix_world @ pose[names[side][role]].head)]
                for role in ("upper", "lower", "hand")}
            entry["sides"][side] = per_side

            if render:
                data = body.data.color_attributes[heat_attr].data
                for kind in passes:
                    if kind == "weights":
                        continue
                    for index, ratio in enumerate(ratios):
                        data[index].color = _heat_colour(ratio)
                    report["renders"].extend(
                        render_pass(kind, side, pose_name, points))
                if "weights" in passes:
                    for bone_name, wlist in weight_maps[side].items():
                        for index, w in enumerate(wlist):
                            data[index].color = _weight_colour(w)
                        report["renders"].extend(
                            render_pass("weights-" + bone_name, side, pose_name, points))
        report["poses"][pose_name] = entry

    clear_pose()
    if render:
        restore_materials()

    out_path = out_dir / "arm-deformation.json"
    out_path.write_text(json.dumps(report, indent=1, sort_keys=True) + NEWLINE,
                        encoding="utf-8", newline=NEWLINE)
    print(json.dumps({
        "wrote": str(out_path),
        "frames": len(report["renders"]),
        "subject_sha256": digest[:12],
        "axes": {side: {"rest_bend_deg": axes[side]["rest_bend_deg"],
                        "to_horizontal_deg": axes[side]["to_horizontal_deg"]}
                 for side in sides},
        "upper_arm_stretch_p01_p99": {
            pose: {side: [report["poses"][pose]["sides"][side]["upper"]["p01"],
                          report["poses"][pose]["sides"][side]["upper"]["p99"]]
                   for side in sides} for pose in pose_names},
        "deformation_centroid_mm": {
            pose: {side: report["poses"][pose]["sides"][side]["profile"][
                "deformation_centroid_mm"] for side in sides}
            for pose in pose_names},
        "arm_chord_mm": {side: along[side]["chord_mm"] for side in sides},
    }, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
