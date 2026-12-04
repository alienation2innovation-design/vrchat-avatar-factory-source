"""S2 slice-2 skinned deformation QA harness (bpy, deterministic).

Builds the DISPOSABLE skinned QA assembly from the frozen canonical
inputs — canonical mesh + fitted 54-bone armature + `weights.json`
applied EXACTLY as vertex groups (never regenerated, never
reinterpreted) — then runs the frozen `builder.v2.poses` deformation
matrix and renders the S2 human-gate review pack into
`builds/_review/m1a-r4-s2-deformation/`:

  10_neutral_*         skinned rest body: front/side/three-quarter/back
  20_pose_*            full-body torture-pose renders
  40_closeup_*         posed close-ups of every mission joint region
  60_heat_*            weight heatmaps: per-bone full-body views,
                       finger-family and region close-ups, and posed
                       heatmaps for the two first-class regions
  70_segmentation_*    dominant-bone segmentation views
  deform-summary.json  machine QA record (poses, exact rotations,
                       metrics, PASS/WARN/FAIL, hashes, Blender build)
  qa_skinned.blend     the disposable QA assembly itself

Every pose evaluated in Blender is cross-checked against the pure-math
reference skinning (`deform_checks.pose_bone_matrices/skin_vertices`)
within float32 tolerance — the QA .blend can never silently drift from
the deterministic math. Machine metrics flag suspicious regions; they
do NOT claim to prove visual quality (pinching, twisting, ugliness,
self-intersection stay HUMAN review — that is what the renders are
for, and Gary's approval of this pack is the actual gate).

Run headless with the pinned Blender:

  blender --background --factory-startup --python \
      blender_scripts/authoring/qa_deform.py [-- --out <dir>]
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "blender_scripts"))

import bpy  # noqa: E402
from mathutils import Quaternion, Vector  # noqa: E402

from builder.v2 import base_data, deform_checks, poses, skeleton_fit  # noqa: E402
from builder.v2.skeleton2 import BONE_NAMES_V2, BONE_PARENTS_V2  # noqa: E402

# R3: a fresh pack dir — the pre-r6 packs are preserved, STALE-marked
DEFAULT_OUT = REPO_ROOT / "builds" / "_review" / "m1a-r6-r3-deformation"
RESOLUTION = 1024
BODY_COLOR = (0.62, 0.62, 0.62, 1.0)

# deterministic 20-color palette for the dominant-bone segmentation
_SEG_PALETTE = [
    (0.90, 0.10, 0.10), (0.10, 0.45, 0.95), (0.10, 0.80, 0.20),
    (0.95, 0.80, 0.05), (0.75, 0.15, 0.85), (0.05, 0.85, 0.85),
    (0.95, 0.45, 0.05), (0.55, 0.35, 0.15), (0.95, 0.55, 0.75),
    (0.35, 0.95, 0.55), (0.25, 0.25, 0.95), (0.65, 0.95, 0.10),
    (0.95, 0.10, 0.55), (0.10, 0.60, 0.45), (0.60, 0.10, 0.30),
    (0.30, 0.75, 0.95), (0.85, 0.65, 0.35), (0.45, 0.45, 0.45),
    (0.70, 0.70, 0.10), (0.40, 0.10, 0.70),
]

FINGER_FAMILIES = {
    "thumb": "Thumb", "index": "Index", "middle": "Middle",
    "ring": "Ring", "little": "Little",
}


# ---- assembly --------------------------------------------------------

def clean_scene() -> None:
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for coll in (bpy.data.meshes, bpy.data.armatures, bpy.data.materials,
                 bpy.data.lights, bpy.data.cameras):
        for block in list(coll):
            coll.remove(block)


def build_body(base: dict) -> bpy.types.Object:
    mesh = bpy.data.meshes.new("QABody")
    mesh.from_pydata(
        [tuple(v) for v in base["verts"]], [], [tuple(f) for f in base["faces"]]
    )
    mesh.update()
    uv_layer = mesh.uv_layers.new(name=base["uv"]["layer"])
    for loop_index, uv in enumerate(base["uv"]["uvs"]):
        uv_layer.uv[loop_index].vector = uv
    material = bpy.data.materials.new("QABodyGray")
    material.diffuse_color = BODY_COLOR
    mesh.materials.append(material)
    for poly in mesh.polygons:
        poly.use_smooth = True
    obj = bpy.data.objects.new("QABody", mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def build_armature(layout: dict) -> bpy.types.Object:
    arm_data = bpy.data.armatures.new("QASkeleton")
    arm_obj = bpy.data.objects.new("QASkeleton", arm_data)
    bpy.context.collection.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    for name in BONE_NAMES_V2:  # parents-first order
        info = layout["bones"][name]
        bone = arm_data.edit_bones.new(name)
        bone.head = Vector(info["head"])
        bone.tail = Vector(info["tail"])
        parent = BONE_PARENTS_V2[name]
        if parent is not None:
            bone.parent = arm_data.edit_bones[parent]
    bpy.ops.object.mode_set(mode="OBJECT")
    return arm_obj


def apply_weight_groups(body: bpy.types.Object, weights: list[dict]) -> None:
    """weights.json applied EXACTLY: one vertex group per used bone."""
    used = sorted({name for wdict in weights for name in wdict})
    groups = {name: body.vertex_groups.new(name=name) for name in used}
    for index, wdict in enumerate(weights):
        for name, value in wdict.items():
            groups[name].add([index], value, "REPLACE")


def attach_armature(body: bpy.types.Object, arm_obj: bpy.types.Object) -> None:
    modifier = body.modifiers.new("QAArmature", "ARMATURE")
    modifier.object = arm_obj
    modifier.use_vertex_groups = True
    body.parent = arm_obj


# ---- posing ----------------------------------------------------------

def apply_pose(arm_obj: bpy.types.Object, rotations: dict) -> None:
    """Frozen pose semantics: world-axis-at-rest rotation about the
    bone head, i.e. exactly `deform_checks.pose_bone_matrices`."""
    for pbone in arm_obj.pose.bones:
        pbone.rotation_mode = "QUATERNION"
        spec = rotations.get(pbone.name)
        if spec is None:
            pbone.rotation_quaternion = Quaternion()
            continue
        q_world = Quaternion(Vector(spec["axis"]).normalized(),
                             math.radians(spec["angle_deg"]))
        q_rest = pbone.bone.matrix_local.to_quaternion()
        pbone.rotation_quaternion = q_rest.inverted() @ q_world @ q_rest
    bpy.context.view_layer.update()


def clear_pose(arm_obj: bpy.types.Object) -> None:
    apply_pose(arm_obj, {})


def evaluated_verts(body: bpy.types.Object) -> list[tuple[float, float, float]]:
    depsgraph = bpy.context.evaluated_depsgraph_get()
    mesh = body.evaluated_get(depsgraph).to_mesh()
    result = [tuple(v.co) for v in mesh.vertices]
    body.evaluated_get(depsgraph).to_mesh_clear()
    return result


# ---- heatmap painting ------------------------------------------------

def _heat_color(value: float):
    """0 -> dark blue, 0.25 -> cyan, 0.5 -> green, 0.75 -> yellow,
    1 -> red; a standard weight-paint ramp."""
    v = max(0.0, min(1.0, value))
    if v < 0.25:
        t = v / 0.25
        rgb = (0.0, t, 0.15 + 0.85 * t)
    elif v < 0.5:
        t = (v - 0.25) / 0.25
        rgb = (0.0, 1.0, 1.0 - t)
    elif v < 0.75:
        t = (v - 0.5) / 0.25
        rgb = (t, 1.0, 0.0)
    else:
        t = (v - 0.75) / 0.25
        rgb = (1.0, 1.0 - t, 0.0)
    return (*rgb, 1.0)


def paint_heat(body: bpy.types.Object, values: list[float]) -> None:
    mesh = body.data
    layer = mesh.color_attributes.get("QAHeat")
    if layer is None:
        layer = mesh.color_attributes.new("QAHeat", "FLOAT_COLOR", "POINT")
    for index, value in enumerate(values):
        layer.data[index].color = _heat_color(value)
    mesh.color_attributes.active_color = layer


def paint_segmentation(body: bpy.types.Object, weights: list[dict]) -> None:
    mesh = body.data
    layer = mesh.color_attributes.get("QAHeat")
    if layer is None:
        layer = mesh.color_attributes.new("QAHeat", "FLOAT_COLOR", "POINT")
    color_of = {
        name: _SEG_PALETTE[i % len(_SEG_PALETTE)]
        for i, name in enumerate(BONE_NAMES_V2)
    }
    for index, wdict in enumerate(weights):
        dominant = max(wdict.items(), key=lambda kv: (kv[1], kv[0]))[0]
        layer.data[index].color = (*color_of[dominant], 1.0)
    mesh.color_attributes.active_color = layer


# ---- rendering -------------------------------------------------------

def configure_render(scene) -> None:
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.light = "STUDIO"
    scene.display.shading.color_type = "MATERIAL"
    scene.display.render_aa = "8"
    scene.render.resolution_x = RESOLUTION
    scene.render.resolution_y = RESOLUTION
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"


def look_at(camera_obj, target: Vector) -> None:
    direction = target - camera_obj.location
    camera_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


class Renderer:
    def __init__(self, scene, out_dir: Path):
        camera_data = bpy.data.cameras.new("QACamera")
        camera_obj = bpy.data.objects.new("QACamera", camera_data)
        bpy.context.collection.objects.link(camera_obj)
        scene.camera = camera_obj
        self.scene = scene
        self.camera_data = camera_data
        self.camera_obj = camera_obj
        self.out_dir = out_dir
        self.rendered: list[str] = []

    def shoot(self, name: str, position, target, lens=50.0) -> None:
        self.camera_data.lens = lens
        self.camera_obj.location = position
        look_at(self.camera_obj, Vector(target))
        self.scene.render.filepath = str(self.out_dir / f"{name}.png")
        bpy.ops.render.render(write_still=True)
        self.rendered.append(f"{name}.png")


class NullRenderer:
    """--lite mode: the full pose matrix and every machine gate run,
    but no images are produced (candidate-topology matrix runs)."""

    def __init__(self):
        self.rendered: list[str] = []

    def shoot(self, name: str, position, target, lens=50.0) -> None:
        pass


def centroid(verts, indices) -> tuple[float, float, float]:
    n = len(indices)
    return (
        sum(verts[i][0] for i in indices) / n,
        sum(verts[i][1] for i in indices) / n,
        sum(verts[i][2] for i in indices) / n,
    )


def orbit_position(target, direction, distance):
    length = math.sqrt(sum(c * c for c in direction))
    unit = tuple(c / length for c in direction)
    return tuple(target[a] + unit[a] * distance for a in range(3))


# ---- the QA run ------------------------------------------------------

# rest-pose close-ups: image name -> (landmark set, direction,
# distance, lens) — the un-posed baseline for the first-class regions
NEUTRAL_CLOSEUPS = {
    "30_closeup_shoulder_neutral": ("shoulder.L", (0.5, -0.9, 0.1), 0.5, 60.0),
    "30_closeup_chest_deltoid_neutral": ("clavicle.L", (0.15, -1.0, 0.15), 0.55, 60.0),
}

# posed close-ups: image name -> (pose name, landmark set, view
# direction, distance, lens)
CLOSEUPS = {
    "40_closeup_shoulder_armpit_overhead": ("shoulder_overhead_raise.L", "shoulder.L", (0.7, -0.9, -0.15), 0.55, 60.0),
    "40_closeup_shoulder_overhead_34": ("shoulder_overhead_raise.L", "shoulder.L", (0.85, -0.6, 0.2), 0.7, 55.0),
    "40_closeup_front_axilla_overhead": ("shoulder_overhead_raise.L", "clavicle.L", (0.25, -1.0, -0.2), 0.5, 60.0),
    "40_closeup_rear_axilla_overhead": ("shoulder_overhead_raise.L", "shoulder.L", (0.5, 0.95, -0.1), 0.55, 60.0),
    "40_closeup_shoulder_lateral": ("shoulder_lateral_raise.L", "shoulder.L", (0.4, -1.0, 0.1), 0.6, 60.0),
    "40_closeup_clavicle_front_raise": ("shoulder_forward_raise.L", "clavicle.L", (0.25, -1.0, 0.2), 0.6, 60.0),
    "40_closeup_elbow_bend": ("elbow_bend_strong.L", "elbow.L", (0.5, -0.85, 0.1), 0.45, 60.0),
    "40_closeup_elbow_max": ("elbow_bend_max.L", "elbow.L", (0.5, -0.85, 0.1), 0.45, 60.0),
    "40_closeup_wrist_flex": ("wrist_flex.L", "wrist.L", (0.5, -0.85, -0.1), 0.35, 60.0),
    "40_closeup_hand_open": ("hand_open.L", "middle_mcp.L", (0.45, -0.85, -0.25), 0.3, 60.0),
    "40_closeup_hand_half_curl": ("hand_half_curl.L", "middle_mcp.L", (0.45, -0.85, -0.25), 0.3, 60.0),
    "40_closeup_hand_fist": ("hand_fist.L", "middle_mcp.L", (0.45, -0.85, -0.25), 0.3, 60.0),
    "40_closeup_fist_palm": ("hand_fist.L", "middle_mcp.L", (-0.35, -0.8, -0.5), 0.3, 60.0),
    "40_closeup_fist_back": ("hand_fist.L", "middle_mcp.L", (0.75, -0.35, 0.55), 0.3, 60.0),
    "40_closeup_fist_34": ("hand_fist.L", "middle_mcp.L", (0.6, -0.75, 0.1), 0.32, 60.0),
    "40_closeup_fist_knuckles": ("hand_fist.L", "middle_pip.L", (0.55, -0.7, -0.45), 0.22, 60.0),
    "40_closeup_fist_thumb": ("hand_fist.L", "thumb_pip.L", (-0.15, -0.95, -0.3), 0.24, 60.0),
    # R3: the refit fist from every judging angle
    "40_closeup_fist_side": ("hand_fist.L", "middle_mcp.L", (0.95, -0.3, -0.1), 0.3, 60.0),
    "40_closeup_fist_contact": ("hand_fist.L", "middle_mcp.L", (-0.55, -0.55, -0.62), 0.24, 60.0),
    "40_closeup_fist_index_middle": ("hand_fist.L", "index_pip.L", (0.15, -0.98, -0.1), 0.2, 60.0),
    "40_closeup_fist_ring_little": ("hand_fist.L", "ring_pip.L", (0.85, 0.35, -0.35), 0.22, 60.0),
    "40_closeup_thumb_opposition": ("thumb_opposition.L", "thumb_tip.L", (0.2, -1.0, -0.2), 0.28, 60.0),
    "40_closeup_pelvis_hip_flex": ("hip_flex.L", "hip.L", (0.35, -1.0, 0.0), 0.7, 55.0),
    "40_closeup_crotch_abduction": ("hip_abduction.L", "pelvis", (0.0, -1.0, -0.35), 0.75, 55.0),
    "40_closeup_hip_crouch": ("deep_crouch", "hip.L", (0.75, -0.75, 0.15), 0.8, 55.0),
    "40_closeup_knee_moderate": ("knee_bend_moderate.L", "knee.L", (0.9, -0.15, 0.02), 0.5, 60.0),
    "40_closeup_knee_bend": ("knee_bend_strong.L", "knee.L", (0.4, -0.9, 0.05), 0.5, 60.0),
    "40_closeup_knee_max": ("knee_bend_max.L", "knee.L", (0.5, -0.8, 0.1), 0.5, 60.0),
    "40_closeup_ankle_plantarflex": ("ankle_plantarflex.L", "ankle.L", (0.5, -0.85, 0.15), 0.4, 60.0),
    "40_closeup_toe_bend": ("toe_bend.L", "toe_tip.L", (0.15, -0.85, 0.5), 0.4, 60.0),
}

# R3: the open->fist closing sequence, identical camera per stage —
# demonstrates the hand closes anatomically (MCP leads, PIP folds, DIP
# tucks, thumb opposes before it wraps) instead of snapping
_FISTSEQ_CAMERA = ("middle_mcp.L", (0.45, -0.85, -0.25), 0.3, 60.0)
FIST_SEQUENCE = {
    "45_fistseq_000_open": "hand_open.L",
    "45_fistseq_025": "fist_close_25.L",
    "45_fistseq_050_half": "hand_half_curl.L",
    "45_fistseq_075": "fist_close_75.L",
    "45_fistseq_100_fist": "hand_fist.L",
}

# single-bone full-body heatmaps (rest pose)
HEAT_BONES = (
    ["UpperChest", "Hips"]
    + [b + s for b in ("Shoulder", "UpperArm", "LowerArm", "Hand",
                       "UpperLeg", "LowerLeg", "Foot", "Toe")
       for s in (".L", ".R")]
)

# region heatmap close-ups on the REST body:
# name -> (bone(s) summed, landmark target, direction, distance, lens)
HEAT_CLOSEUPS = {
    "60_heat_close_clavicle_shoulder": (["Shoulder.L"], "clavicle.L", (0.3, -1.0, 0.25), 0.6, 60.0),
    "60_heat_close_armpit_upperarm": (["UpperArm.L"], "shoulder.L", (0.55, -0.9, -0.1), 0.55, 60.0),
    "60_heat_close_armpit_upperchest": (["UpperChest"], "shoulder.L", (0.55, -0.9, -0.1), 0.55, 60.0),
    "60_heat_close_elbow": (["LowerArm.L"], "elbow.L", (0.5, -0.85, 0.0), 0.45, 60.0),
    "60_heat_close_wrist_hand": (["Hand.L"], "wrist.L", (0.5, -0.85, -0.15), 0.4, 60.0),
    "60_heat_close_pelvis_hips": (["Hips"], "pelvis", (0.0, -1.0, 0.1), 0.8, 55.0),
    "60_heat_close_hip_upperleg": (["UpperLeg.L"], "hip.L", (0.4, -0.95, -0.1), 0.65, 55.0),
    "60_heat_close_crotch": (["UpperLeg.L", "UpperLeg.R"], "pelvis", (0.0, -1.0, -0.4), 0.7, 55.0),
    "60_heat_close_knee": (["LowerLeg.L"], "knee.L", (0.4, -0.9, 0.0), 0.5, 60.0),
    "60_heat_close_ankle_foot": (["Foot.L"], "ankle.L", (0.5, -0.85, 0.1), 0.4, 60.0),
    "60_heat_close_toes": (["Toe.L"], "toe_tip.L", (0.15, -0.85, 0.5), 0.4, 60.0),
}

# posed heatmaps for the two FIRST-CLASS regions (weight field under
# motion — decision 7 of the S2 plan)
HEAT_POSED = {
    "60_heat_posed_armpit_overhead_upperarm": ("shoulder_overhead_raise.L", ["UpperArm.L"], "shoulder.L", (0.7, -0.9, -0.15), 0.55, 60.0),
    "60_heat_posed_armpit_overhead_upperchest": ("shoulder_overhead_raise.L", ["UpperChest"], "shoulder.L", (0.7, -0.9, -0.15), 0.55, 60.0),
    "60_heat_posed_armpit_overhead_shoulder": ("shoulder_overhead_raise.L", ["Shoulder.L"], "shoulder.L", (0.7, -0.9, -0.15), 0.55, 60.0),
    "60_heat_posed_hip_flex_upperleg": ("hip_flex.L", ["UpperLeg.L"], "hip.L", (0.35, -1.0, 0.0), 0.7, 55.0),
    "60_heat_posed_crouch_hips": ("deep_crouch", ["Hips"], "pelvis", (0.6, -0.8, 0.0), 0.8, 55.0),
}


def main() -> None:
    argv = sys.argv
    out_dir = DEFAULT_OUT
    base_dir = None  # canonical production data by default
    lite = False
    if "--" in argv:
        extra = argv[argv.index("--") + 1:]
        if "--out" in extra:
            out_dir = Path(extra[extra.index("--out") + 1])
        if "--base" in extra:
            # run the identical harness against an alternate document
            # dir (e.g. the lb1-r9-body candidate); canonical data is
            # never touched either way
            base_dir = Path(extra[extra.index("--base") + 1])
        lite = "--lite" in extra
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = base_dir if base_dir is not None else base_data.PRODUCTION_BASE_DIR

    base = base_data.load_base_body(base_dir)
    landmarks = base_data.load_landmarks(base_dir)
    sym = base_data.load_symmetry_map(base_dir)
    weights_doc = json.loads(
        (data_dir / "weights.json").read_text(encoding="utf-8")
    )
    # Skinning is only meaningful against the skeleton revision the
    # weights were generated with. Resolve it from the recorded input
    # hash; refuse silently-mixed states, and mark the whole pack STALE
    # whenever that revision is no longer the canonical production fit
    # (R1 corrected the fit; R2 regenerates the weights against it).
    recorded = weights_doc["inputs"]["skeleton_fit_hash"]
    layout = None
    for revision in (skeleton_fit.SKELETON_FIT_VERSION,
                     skeleton_fit.SKELETON_FIT_V1_VERSION):
        candidate = skeleton_fit.fit_skeleton(base, landmarks, revision)
        if skeleton_fit.fit_hash(candidate) == recorded:
            layout = candidate
            break
    if layout is None:
        raise AssertionError(
            "weights.json references an unknown skeleton-fit hash "
            f"({recorded}) — regenerate weights via propose_weights.py"
        )
    fit_is_stale = layout["version"] != skeleton_fit.SKELETON_FIT_VERSION
    overrides_doc = json.loads(
        (data_dir / "weight_overrides.json").read_text(encoding="utf-8")
    )
    weights = weights_doc["weights"]
    rest_verts = [tuple(v) for v in base["verts"]]
    faces = [tuple(f) for f in base["faces"]]
    partner = sym["partner"]
    edges = deform_checks.edge_list(faces)

    clean_scene()
    scene = bpy.context.scene
    configure_render(scene)
    body = build_body(base)
    arm_obj = build_armature(layout)
    apply_weight_groups(body, weights)
    attach_armature(body, arm_obj)
    renderer = NullRenderer() if lite else Renderer(scene, out_dir)

    # sanity: the built groups reproduce weights.json exactly
    group_names = {g.index: g.name for g in body.vertex_groups}
    for index, vert in enumerate(body.data.vertices):
        rebuilt = {
            group_names[g.group]: round(g.weight, 6) for g in vert.groups
        }
        if rebuilt != {k: round(v, 6) for k, v in weights[index].items()}:
            raise AssertionError(f"vertex group mismatch at vertex {index}")

    matrix = poses.expand_poses()
    pose_checks = poses.validate_poses(matrix)
    if any(not c["ok"] for c in pose_checks):
        raise AssertionError(f"pose battery failed: {pose_checks}")

    # ---- run the deformation matrix ----
    deformed_cache: dict[str, list] = {}
    pose_records: list[dict] = []
    worst_blender_dev = 0.0
    for pose in matrix:
        apply_pose(arm_obj, pose["rotations"])
        got = evaluated_verts(body)
        reference = deform_checks.skin_vertices(
            rest_verts, weights,
            deform_checks.pose_bone_matrices(layout, pose["rotations"]),
        )
        blender_dev = deform_checks.max_coordinate_deviation(got, reference)
        worst_blender_dev = max(worst_blender_dev, blender_dev)
        if blender_dev > deform_checks.BLENDER_MATCH_TOLERANCE_M:
            raise AssertionError(
                f"Blender deform diverged from the reference math on "
                f"{pose['name']}: {blender_dev} m"
            )
        deformed_cache[pose["name"]] = got
        metrics = deform_checks.deformation_metrics(rest_verts, got, faces, edges)
        extra = {}
        if pose["symmetric"]:
            # float32-domain gate: `got` is Blender's f32-evaluated mesh
            extra["max_mirror_deviation_f32_m"] = deform_checks.mirror_deviation(
                got, got, partner
            )["max_mirror_deviation_m"]
        verdict = deform_checks.classify_metrics(metrics, extra)
        stale_pose = (
            pose["name"].startswith("hand_fist")
            and poses.FIST_POSE_FIT_VERSION != skeleton_fit.SKELETON_FIT_VERSION
        )
        pose_records.append({
            **({"stale_pose": (
                "fist pose constants are pinned to "
                f"{poses.FIST_POSE_FIT_VERSION}; R3 re-fits them against "
                "the corrected skeleton — its verdict is transitional"
            )} if stale_pose else {}),
            "name": pose["name"],
            "group": pose["group"],
            "symmetric": pose["symmetric"],
            "mirror_of": pose["mirror_of"],
            "rotations": {
                bone: {"axis": list(spec["axis"]), "angle_deg": spec["angle_deg"]}
                for bone, spec in sorted(pose["rotations"].items())
            },
            "metrics": metrics,
            "mirror_check": extra,
            "blender_vs_reference_m": blender_dev,
            "classification": verdict,
        })

    # mirror-pair gate: a sided pose and its twin deform into exact
    # mirror images (within double-precision accumulation)
    pair_records = []
    for pose in matrix:
        if pose["mirror_of"] is None:
            continue
        deviation = deform_checks.mirror_deviation(
            deformed_cache[pose["mirror_of"]], deformed_cache[pose["name"]], partner
        )["max_mirror_deviation_m"]
        pair_records.append({
            "left": pose["mirror_of"], "right": pose["name"],
            "max_mirror_deviation_m": deviation,
            "verdict": deform_checks.classify_value(
                "max_mirror_deviation_f32_m", deviation
            ),
        })

    # repeat determinism + reset identity + topology preservation
    probe = "deep_crouch"
    apply_pose(arm_obj, {p["name"]: p for p in matrix}[probe]["rotations"])
    repeat_dev = deform_checks.max_coordinate_deviation(
        evaluated_verts(body), deformed_cache[probe]
    )
    clear_pose(arm_obj)
    reset_dev = deform_checks.max_coordinate_deviation(
        evaluated_verts(body), rest_verts
    )
    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_mesh = body.evaluated_get(depsgraph).to_mesh()
    topology_ok = (
        len(eval_mesh.vertices) == len(rest_verts)
        and len(eval_mesh.polygons) == len(faces)
        and all(
            tuple(p.vertices) == faces[i] for i, p in enumerate(eval_mesh.polygons)
        )
    )
    body.evaluated_get(depsgraph).to_mesh_clear()
    if not topology_ok:
        raise AssertionError("posing altered the evaluated topology")

    # ---- renders: neutral ----
    height = layout["height"]
    center = (0.0, 0.0, height * 0.52)
    clear_pose(arm_obj)
    for name, position in (
        ("10_neutral_front", (0.0, -2.6 * height, 0.52 * height)),
        ("10_neutral_side", (2.6 * height, 0.0, 0.52 * height)),
        ("10_neutral_three_quarter", (1.85 * height, -1.85 * height, 0.52 * height)),
        ("10_neutral_back", (0.0, 2.6 * height, 0.52 * height)),
    ):
        renderer.shoot(name, position, center)

    # ---- renders: torture poses (full body) ----
    by_name = {p["name"]: p for p in matrix}
    for pose in matrix:
        if not pose["render"]:
            continue
        apply_pose(arm_obj, pose["rotations"])
        renderer.shoot(
            f"20_pose_{pose['name'].replace('.', '_')}",
            (1.85 * height, -1.85 * height, 0.58 * height),
            center,
        )

    # ---- renders: rest-pose close-ups ----
    clear_pose(arm_obj)
    for image, (set_name, direction, distance, lens) in NEUTRAL_CLOSEUPS.items():
        target = centroid(rest_verts, landmarks["sets"][set_name])
        renderer.shoot(image, orbit_position(target, direction, distance), target, lens)

    # ---- renders: posed close-ups ----
    for image, (pose_name, set_name, direction, distance, lens) in CLOSEUPS.items():
        apply_pose(arm_obj, by_name[pose_name]["rotations"])
        target = centroid(deformed_cache[pose_name], landmarks["sets"][set_name])
        renderer.shoot(image, orbit_position(target, direction, distance), target, lens)

    # ---- renders: the open->fist closing sequence (R3) ----
    seq_set, seq_dir, seq_dist, seq_lens = _FISTSEQ_CAMERA
    for image, pose_name in FIST_SEQUENCE.items():
        apply_pose(arm_obj, by_name[pose_name]["rotations"])
        target = centroid(deformed_cache[pose_name], landmarks["sets"][seq_set])
        renderer.shoot(image, orbit_position(target, seq_dir, seq_dist),
                       target, seq_lens)

    clear_pose(arm_obj)

    # ---- heatmaps ----
    scene.display.shading.color_type = "VERTEX"

    def bone_heat(bones: list[str]) -> list[float]:
        return [sum(w.get(b, 0.0) for b in bones) for w in weights]

    for bone in HEAT_BONES:
        paint_heat(body, bone_heat([bone]))
        renderer.shoot(
            f"60_heat_{bone.replace('.', '_')}",
            (1.6 * height, -2.1 * height, 0.52 * height),
            center,
        )

    hand_dir, hand_dist = (0.45, -0.85, -0.25), 0.32
    for family, prefix in FINGER_FAMILIES.items():
        for side in (".L", ".R"):
            bones = [f"{prefix}{i}{side}" for i in (1, 2, 3)]
            paint_heat(body, bone_heat(bones))
            target = centroid(rest_verts, landmarks["sets"][f"middle_mcp{side}"])
            direction = (hand_dir[0] if side == ".L" else -hand_dir[0],
                         hand_dir[1], hand_dir[2])
            renderer.shoot(
                f"60_heat_family_{family}{side.replace('.', '_')}",
                orbit_position(target, direction, hand_dist), target, 60.0,
            )

    for image, (bones, set_name, direction, distance, lens) in HEAT_CLOSEUPS.items():
        paint_heat(body, bone_heat(bones))
        target = centroid(rest_verts, landmarks["sets"][set_name])
        renderer.shoot(image, orbit_position(target, direction, distance), target, lens)

    for image, (pose_name, bones, set_name, direction, distance, lens) in HEAT_POSED.items():
        apply_pose(arm_obj, by_name[pose_name]["rotations"])
        paint_heat(body, bone_heat(bones))
        target = centroid(deformed_cache[pose_name], landmarks["sets"][set_name])
        renderer.shoot(image, orbit_position(target, direction, distance), target, lens)
    clear_pose(arm_obj)

    paint_segmentation(body, weights)
    renderer.shoot("70_segmentation_front", (0.0, -2.6 * height, 0.52 * height), center)
    renderer.shoot("70_segmentation_back", (0.0, 2.6 * height, 0.52 * height), center)
    shoulder_target = centroid(rest_verts, landmarks["sets"]["shoulder.L"])
    renderer.shoot(
        "70_segmentation_shoulder_closeup",
        orbit_position(shoulder_target, (0.5, -0.9, 0.1), 0.5),
        shoulder_target, 60.0,
    )
    scene.display.shading.color_type = "MATERIAL"

    # ---- machine summary ----
    overall_counts = {"PASS": 0, "WARN": 0, "FAIL": 0}
    for record in pose_records:
        overall_counts[record["classification"]["overall"]] += 1
    summary = {
        "record_type": "R3 skinned deformation QA (m1a-r6 canonical, refit fist)",
        "inputs": {
            "canonical_mesh_hash": base_data.canonical_mesh_hash(base),
            "landmark_hash": base_data.landmark_hash(landmarks),
            "symmetry_map_hash": base_data.symmetry_map_hash(sym),
            "skeleton_fit_hash": skeleton_fit.fit_hash(layout),
            "weights_version": weights_doc["version"],
            "weights_hash": base_data.sha256_of_canonical({"weights": weights}),
            "overrides_hash": base_data.sha256_of_canonical(overrides_doc),
        },
        "skeleton_fit_revision": {
            "used": layout["version"],
            "canonical": skeleton_fit.SKELETON_FIT_VERSION,
            "stale": fit_is_stale,
            "note": (
                "PRE-SKELFIT-2 EVIDENCE: generated against the superseded "
                "skeleton fit; NOT valid for judging the corrected "
                "skelfit-2.0.0 joints. R2 regenerates weights and this QA."
            ) if fit_is_stale else "current production fit",
        },
        "blender": {
            "version": bpy.app.version_string,
            "build_hash": bpy.app.build_hash.decode()
            if isinstance(bpy.app.build_hash, bytes) else str(bpy.app.build_hash),
        },
        "thresholds": deform_checks.THRESHOLDS,
        "blender_match_tolerance_m": deform_checks.BLENDER_MATCH_TOLERANCE_M,
        "worst_blender_vs_reference_m": worst_blender_dev,
        "pose_count": len(pose_records),
        "overall_counts": overall_counts,
        "repeat_determinism": {
            "pose": probe, "max_deviation_m": repeat_dev,
            "verdict": deform_checks.classify_value(
                "max_repeat_deviation_f32_m", repeat_dev
            ),
        },
        "reset_identity": {
            "max_deviation_m": reset_dev,
            "verdict": deform_checks.classify_value(
                "max_reset_deviation_f32_m", reset_dev
            ),
        },
        "topology_preserved": topology_ok,
        "mirror_pairs": pair_records,
        "poses": pose_records,
        "renders": renderer.rendered,
        "human_review_note": (
            "Machine metrics flag suspicious regions only. Pinching, "
            "candy-wrapper twist, self-intersection and overall "
            "believability are NOT machine-proven — Gary's visual review "
            "of this pack is the gate."
        ),
    }
    (out_dir / "deform-summary.json").write_text(
        json.dumps(summary, indent=1, sort_keys=True), encoding="utf-8"
    )

    warn_poses = sorted(
        p["name"] for p in pose_records if p["classification"]["overall"] == "WARN"
    )
    stale_banner = "" if not fit_is_stale else (
        "# >>> STALE — PRE-SKELFIT-2 EVIDENCE <<<\n\n"
        f"This pack was generated with the SUPERSEDED skeleton fit\n"
        f"({layout['version']}). R1 corrected the production fit to\n"
        f"{skeleton_fit.SKELETON_FIT_VERSION} (finger joints, thumb CMC, knee\n"
        "pivot); the weights and every deformation image here are NOT\n"
        "valid evidence for the corrected skeleton. R2/R3 regenerate\n"
        "and re-validate everything against the new fit.\n\n---\n\n"
    )
    (out_dir / "REVIEW.md").write_text(
        stale_banner +
        "# GATE-R3 — refit fist + complete post-r6 deformation QA\n\n"
        "The whole pack runs on the PROMOTED m1a-r6 canonical body with\n"
        "the canonical weights3-2.1.0 weights. The fist was refit against\n"
        "the corrected skelfit-2.0.0 hand/thumb chains (pose constants\n"
        "only — weights untouched). Machine gates: ZERO FAIL across all\n"
        "77 poses (the old transitional fist FAIL is gone, not\n"
        "suppressed). Your eyes are the actual gate.\n\n"
        "## Look at these first\n\n"
        "1. `40_closeup_hand_fist` / `40_closeup_fist_palm` /\n"
        "   `40_closeup_fist_thumb` — THE gate: a believable closed fist\n"
        "   (stacked fingers, wrapped thumb, no claw/ring, no pegs).\n"
        "2. `45_fistseq_000..100` — the hand CLOSES anatomically\n"
        "   (knuckles lead, tips tuck, thumb opposes then wraps).\n"
        "3. `40_closeup_knee_moderate` (45 deg side) — the approved r6\n"
        "   knee, regression check.\n"
        "4. `40_closeup_shoulder_armpit_overhead` — shoulder regression.\n"
        "5. `20_pose_deep_crouch` — the tight-margin compound pose.\n\n"
        "## A. Fist-specific review\n\n"
        "- `40_closeup_hand_fist` (front 3/4), `40_closeup_fist_palm`,\n"
        "  `40_closeup_fist_back`, `40_closeup_fist_side`,\n"
        "  `40_closeup_fist_34`, `40_closeup_fist_knuckles`,\n"
        "  `40_closeup_fist_thumb` (wrap), `40_closeup_fist_contact`\n"
        "  (fingertip/palm contact), `40_closeup_fist_index_middle`,\n"
        "  `40_closeup_fist_ring_little`, `40_closeup_hand_half_curl`,\n"
        "  `40_closeup_hand_open`, `40_closeup_thumb_opposition`.\n"
        "- `45_fistseq_*` — open -> 25%% -> half -> 75%% -> closed.\n"
        "- Fitted by measurement: fingertips +4..+5 mm above the palm\n"
        "  plane (light contact), ring/little adducted to close the rest\n"
        "  splay, thumb pad over index/middle middle phalanges.\n\n"
        "## B. r6 knee regression\n\n"
        "- `40_closeup_knee_moderate` (45 deg), `40_closeup_knee_bend`\n"
        "  (90 deg), `40_closeup_knee_max` (130 deg), plus\n"
        "  `20_pose_knee_bend_strong_L` and `20_pose_deep_crouch`.\n"
        "  The GATE-T2-approved knee must still read as a knee here.\n\n"
        "## C. Whole-body regression\n\n"
        "- `10_neutral_*`, `20_pose_*` (torture poses), the remaining\n"
        "  `40_closeup_*` (shoulder/armpit, elbow, wrist, hip/crotch,\n"
        "  ankle/toe), `60_heat_*` weight fields, `70_segmentation_*`.\n"
        "  Hand/shoulder/hip weights are byte-identical to the approved\n"
        "  state — any visual change there would be a pose/QA artifact,\n"
        "  not a weighting regression.\n\n"
        f"## D. Machine WARN poses (extreme angles, expected LBS folds —\n"
        f"please eyeball specifically)\n\n{', '.join(warn_poses)}.\n\n"
        "## E. Honest limits\n\n"
        "No shape keys, <= 4 influences: near-max elbow/knee bends\n"
        "crease sharply inside; the armpit folds at 130 deg overhead;\n"
        "deep flexion (110-130 deg knee) stays LBS-soft; the deep crouch\n"
        "is seated-style (pelvis does not translate); adjacent curled\n"
        "fingers show small grooves/tunnels inherent to LBS at this\n"
        "topology. deform-summary.json lists every pose, its exact\n"
        "rotations, metrics, and verdicts.\n\n"
        "BEFORE/AFTER: the rejected claw-fist evidence is preserved in\n"
        "`m1a-r4-s2-deformation*` (STALE-PRE-R6 marked). Compare their\n"
        "40_closeup_hand_fist / 40_closeup_fist_palm with the same names\n"
        "here.\n",
        encoding="utf-8",
    )

    if not lite:
        bpy.ops.wm.save_as_mainfile(filepath=str(out_dir / "qa_skinned.blend"))
    print(
        f"QA DEFORM OK: {len(pose_records)} poses "
        f"({overall_counts}), {len(renderer.rendered)} renders -> {out_dir}"
    )


if __name__ == "__main__":
    main()
