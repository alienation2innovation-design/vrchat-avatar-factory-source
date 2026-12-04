"""M1A-R4-S1 canonical review pack renderer (authoring, deterministic).

Builds the canonical production body + fitted 54-bone skeleton from the
committed data and renders the S1 human-gate review pack into
`builds/_review/m1a-r4-s1-canonical/`:

  static views (9): front, side, back, three-quarter front/back,
      close head, close torso, close hand, close foot
  skeleton overlays (6): the same key views with the fitted bones drawn
      as orange sticks through a half-transparent body
  landmark overlays (15): color-coded close-ups - head/eyes, neck,
      clavicle/shoulder, elbow, wrist, thumb, index, middle, ring,
      little, pelvis/hip, knee, ankle, ball, toe
  landmark-diagnostics.json + review-summary.json (machine diagnostics)

Workbench renders, fixed rig — deterministic under the Blender pin.
Run headless with the pinned Blender:

  blender --background --factory-startup --python \
      blender_scripts/authoring/qa_render_canonical.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "blender_scripts"))
sys.path.insert(0, str(REPO_ROOT / "blender_scripts" / "authoring"))

import bpy  # noqa: E402
from mathutils import Vector  # noqa: E402

import propose_landmarks  # noqa: E402  (diagnostics reuse)
from builder.v2 import base_data, skeleton_fit  # noqa: E402

OUT_DIR = REPO_ROOT / "builds" / "_review" / "m1a-r4-s1-canonical"
RESOLUTION = 1024

BODY_COLOR = (0.62, 0.62, 0.62, 1.0)
BONE_COLOR = (1.0, 0.45, 0.05, 1.0)
EYE_BONE_COLOR = (1.0, 0.1, 0.9, 1.0)
# distinct per-set marker palette, cycled inside each overlay group
PALETTE = [
    (0.95, 0.1, 0.1, 1.0),
    (0.1, 0.5, 1.0, 1.0),
    (0.1, 0.9, 0.2, 1.0),
    (1.0, 0.85, 0.05, 1.0),
    (0.8, 0.2, 0.9, 1.0),
    (0.05, 0.9, 0.9, 1.0),
]

# landmark overlay groups: name -> (sets, view direction, distance, marker mm)
LANDMARK_VIEWS = {
    "head_eyes": (["eye_socket.L", "eye_socket.R", "head_base", "head_top"], (0.0, -1.0, 0.12), 0.55, 2.2),
    "neck": (["neck_base"], (0.55, -0.8, 0.15), 0.45, 2.2),
    "clavicle_shoulder": (["clavicle.L", "clavicle.R", "shoulder.L", "shoulder.R"], (0.0, -1.0, 0.25), 0.75, 2.6),
    "elbow": (["elbow.L"], (0.4, -0.9, 0.0), 0.4, 2.2),
    "wrist": (["wrist.L"], (0.5, -0.85, -0.1), 0.35, 2.0),
    "thumb": (["thumb_mcp.L", "thumb_pip.L", "thumb_dip.L", "thumb_tip.L"], (0.2, -1.0, -0.25), 0.28, 1.5),
    "index": (["index_mcp.L", "index_pip.L", "index_dip.L", "index_tip.L"], (0.55, -0.8, -0.2), 0.26, 1.5),
    "middle": (["middle_mcp.L", "middle_pip.L", "middle_dip.L", "middle_tip.L"], (0.75, -0.6, -0.2), 0.26, 1.5),
    "ring": (["ring_mcp.L", "ring_pip.L", "ring_dip.L", "ring_tip.L"], (0.9, -0.35, -0.2), 0.26, 1.5),
    "little": (["little_mcp.L", "little_pip.L", "little_dip.L", "little_tip.L"], (1.0, 0.1, -0.2), 0.26, 1.5),
    # pelvis slab overlaps the hip rings on the same vertices — smaller
    # pelvis markers keep the hip rings visible (per-set sizes)
    "pelvis_hip": (["pelvis", "hip.L", "hip.R"], (0.0, -1.0, 0.1), 0.8, [1.4, 3.0, 3.0]),
    "knee": (["knee.L"], (0.35, -0.95, 0.0), 0.45, 2.2),
    "ankle": (["ankle.L"], (0.5, -0.85, 0.1), 0.35, 2.0),
    "ball": (["ball.L"], (0.35, -0.9, 0.35), 0.35, 2.0),
    "toe": (["toe_tip.L", "ball.L"], (0.1, -0.85, 0.55), 0.4, 2.0),
}


def clean_scene() -> None:
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for coll in (bpy.data.meshes, bpy.data.armatures, bpy.data.materials,
                 bpy.data.lights, bpy.data.cameras):
        for block in list(coll):
            coll.remove(block)


def make_material(name: str, color) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = color
    return mat


def build_body(base: dict) -> bpy.types.Object:
    mesh = bpy.data.meshes.new("CanonicalBody")
    mesh.from_pydata([tuple(v) for v in base["verts"]], [], [tuple(f) for f in base["faces"]])
    mesh.update()
    uv_layer = mesh.uv_layers.new(name=base["uv"]["layer"])
    flat = base["uv"]["uvs"]
    for loop_index, uv in enumerate(flat):
        uv_layer.uv[loop_index].vector = uv
    mesh.materials.append(make_material("BodyGray", BODY_COLOR))
    for poly in mesh.polygons:
        poly.use_smooth = True
    obj = bpy.data.objects.new("CanonicalBody", mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def _basis(axis: Vector):
    helper = Vector((0.0, 0.0, 1.0)) if abs(axis.z) < 0.9 else Vector((1.0, 0.0, 0.0))
    u = axis.cross(helper).normalized()
    v = axis.cross(u).normalized()
    return u, v


def build_bone_sticks(layout: dict) -> list[bpy.types.Object]:
    """Octahedral stick per bone (orange; eye bones magenta)."""
    objs = []
    for palette_name, names in (
        ("BoneStick", [n for n in layout["bones"] if not n.startswith("Eye")]),
        ("EyeBoneStick", [n for n in layout["bones"] if n.startswith("Eye")]),
    ):
        verts: list[tuple] = []
        faces: list[tuple] = []
        for name in names:
            info = layout["bones"][name]
            head = Vector(info["head"])
            tail = Vector(info["tail"])
            axis = tail - head
            length = axis.length
            if length == 0.0:
                continue
            direction = axis / length
            u, v = _basis(direction)
            radius = min(0.006, length * 0.15)
            mid = head + axis * 0.2
            base_index = len(verts)
            ring = [mid + u * radius, mid + v * radius, mid - u * radius, mid - v * radius]
            verts.extend([tuple(head), *[tuple(p) for p in ring], tuple(tail)])
            h, a, b, c, d, t = range(base_index, base_index + 6)
            faces.extend([(h, a, b), (h, b, c), (h, c, d), (h, d, a),
                          (t, b, a), (t, c, b), (t, d, c), (t, a, d)])
        mesh = bpy.data.meshes.new(palette_name)
        mesh.from_pydata(verts, [], faces)
        mesh.update()
        color = BONE_COLOR if palette_name == "BoneStick" else EYE_BONE_COLOR
        mesh.materials.append(make_material(palette_name, color))
        obj = bpy.data.objects.new(palette_name, mesh)
        bpy.context.collection.objects.link(obj)
        objs.append(obj)
    return objs


def build_markers(name: str, positions: list, radius: float, color) -> bpy.types.Object:
    """One mesh of small octahedra at each landmark vertex position."""
    verts: list[tuple] = []
    faces: list[tuple] = []
    offsets = [(radius, 0, 0), (-radius, 0, 0), (0, radius, 0),
               (0, -radius, 0), (0, 0, radius), (0, 0, -radius)]
    tris = [(0, 2, 4), (2, 1, 4), (1, 3, 4), (3, 0, 4),
            (2, 0, 5), (1, 2, 5), (3, 1, 5), (0, 3, 5)]
    for px, py, pz in positions:
        base_index = len(verts)
        verts.extend([(px + ox, py + oy, pz + oz) for ox, oy, oz in offsets])
        faces.extend([(base_index + a, base_index + b, base_index + c) for a, b, c in tris])
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    mesh.materials.append(make_material(name, color))
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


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


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    base = base_data.load_base_body()
    sym = base_data.load_symmetry_map()
    landmarks = base_data.load_landmarks()
    provenance = base_data.load_provenance()
    layout = skeleton_fit.fit_skeleton(base, landmarks)
    verts = [tuple(v) for v in base["verts"]]
    height = layout["height"]

    clean_scene()
    scene = bpy.context.scene
    configure_render(scene)
    body = build_body(base)

    camera_data = bpy.data.cameras.new("QACamera")
    camera_obj = bpy.data.objects.new("QACamera", camera_data)
    bpy.context.collection.objects.link(camera_obj)
    scene.camera = camera_obj

    rendered: list[str] = []

    def shoot(name: str, position, target, lens=50.0) -> None:
        camera_data.lens = lens
        camera_obj.location = position
        look_at(camera_obj, Vector(target))
        scene.render.filepath = str(OUT_DIR / f"{name}.png")
        bpy.ops.render.render(write_still=True)
        rendered.append(f"{name}.png")

    center = (0.0, 0.0, height * 0.52)
    hand = base_data.landmark_centroid(base, landmarks, "wrist.L")
    knuckle = base_data.landmark_centroid(base, landmarks, "middle_mcp.L")
    foot = base_data.landmark_centroid(base, landmarks, "ankle.L")

    static_views = {
        "canonical_front": ((0.0, -2.6 * height, 0.52 * height), center, 50.0),
        "canonical_side": ((2.6 * height, 0.0, 0.52 * height), center, 50.0),
        "canonical_back": ((0.0, 2.6 * height, 0.52 * height), center, 50.0),
        "canonical_three_quarter_front": ((1.85 * height, -1.85 * height, 0.52 * height), center, 50.0),
        "canonical_three_quarter_back": ((1.85 * height, 1.85 * height, 0.52 * height), center, 50.0),
        "canonical_close_head": ((0.0, -0.62 * height, 0.94 * height), (0.0, -0.05, 0.93 * height), 85.0),
        "canonical_close_torso": ((0.0, -1.0 * height, 0.66 * height), (0.0, 0.0, 0.66 * height), 70.0),
        "canonical_close_hand": (
            (knuckle[0] + 0.28, knuckle[1] - 0.30, knuckle[2] - 0.12),
            (knuckle[0], knuckle[1], knuckle[2] - 0.02),
            70.0,
        ),
        "canonical_close_foot": (
            (foot[0] + 0.22, foot[1] - 0.34, foot[2] + 0.10),
            (foot[0], foot[1] - 0.04, 0.05),
            70.0,
        ),
    }
    for name, (pos, target, lens) in static_views.items():
        shoot(name, pos, target, lens)

    # ---- skeleton overlays: bones + half-transparent body (x-ray) ----
    sticks = build_bone_sticks(layout)
    scene.display.shading.show_xray = True
    scene.display.shading.xray_alpha = 0.5
    skeleton_views = {
        "skeleton_front": ((0.0, -2.6 * height, 0.52 * height), center, 50.0),
        "skeleton_side": ((2.6 * height, 0.0, 0.52 * height), center, 50.0),
        "skeleton_three_quarter": ((1.85 * height, -1.85 * height, 0.52 * height), center, 50.0),
        "skeleton_close_head": ((0.0, -0.62 * height, 0.94 * height), (0.0, -0.05, 0.93 * height), 85.0),
        "skeleton_close_hand": (
            (knuckle[0] + 0.28, knuckle[1] - 0.30, knuckle[2] - 0.12),
            (knuckle[0], knuckle[1], knuckle[2] - 0.02),
            70.0,
        ),
        "skeleton_close_foot": (
            (foot[0] + 0.22, foot[1] - 0.34, foot[2] + 0.10),
            (foot[0], foot[1] - 0.04, 0.05),
            70.0,
        ),
    }
    for name, (pos, target, lens) in skeleton_views.items():
        shoot(name, pos, target, lens)
    scene.display.shading.show_xray = False
    for obj in sticks:
        bpy.data.objects.remove(obj, do_unlink=True)

    # ---- landmark overlays: color-coded markers, opaque body ----
    for view_name, (set_names, direction, distance, marker_mm) in LANDMARK_VIEWS.items():
        markers = []
        group_positions: list[tuple] = []
        sizes = marker_mm if isinstance(marker_mm, list) else [marker_mm] * len(set_names)
        for color_index, set_name in enumerate(set_names):
            positions = [verts[i] for i in landmarks["sets"][set_name]]
            group_positions.extend(positions)
            markers.append(
                build_markers(
                    f"lm_{view_name}_{set_name}",
                    positions,
                    sizes[color_index] / 1000.0,
                    PALETTE[color_index % len(PALETTE)],
                )
            )
        n = len(group_positions)
        target = (
            sum(p[0] for p in group_positions) / n,
            sum(p[1] for p in group_positions) / n,
            sum(p[2] for p in group_positions) / n,
        )
        length = math.sqrt(sum(c * c for c in direction))
        unit = tuple(c / length for c in direction)
        position = tuple(target[a] + unit[a] * distance for a in range(3))
        shoot(f"landmarks_{view_name}", position, target, 70.0)
        for obj in markers:
            bpy.data.objects.remove(obj, do_unlink=True)

    # ---- machine diagnostics ----
    diagnostics = propose_landmarks.diagnostics(base, landmarks, sym)
    (OUT_DIR / "landmark-diagnostics.json").write_text(
        json.dumps(diagnostics, indent=1, sort_keys=True), encoding="utf-8"
    )
    summary = {
        "record_type": "M1A-R4-S1 canonical body + skeleton/landmark review pack",
        "canonical": provenance["canonical"],
        "skeleton_fit": provenance["skeleton_fit"],
        "body_checks": base_data.validate_base_body(base, sym),
        "landmark_checks": base_data.validate_landmarks(base, landmarks, sym),
        "skeleton_fit_checks": skeleton_fit.validate_fit(base, layout),
        "renders": rendered,
    }
    (OUT_DIR / "review-summary.json").write_text(
        json.dumps(summary, indent=1, sort_keys=True), encoding="utf-8"
    )
    print(f"review pack: {len(rendered)} renders + diagnostics -> {OUT_DIR}")


if __name__ == "__main__":
    main()
