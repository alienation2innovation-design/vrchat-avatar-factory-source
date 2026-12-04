"""R1 skeleton-fit v2 diagnostic overlay pack (bpy, deterministic).

Renders the human-gate evidence for the skelfit-2.0.0 joint
corrections into `builds/_review/m1a-r4-r1-skeleton-fit-v2/`: the
canonical mesh drawn half-transparent with BOTH skeleton revisions
overlaid —

  GREEN sticks + YELLOW joint markers  = skelfit-2.0.0 (the new fit)
  RED sticks + MAGENTA joint markers   = skelfit-1.0.0 (the old fit)

so every image is its own old-vs-new comparison. Hand views (full,
palm, back, side, 3/4, per-digit close-ups, thumb-CMC close-up) and
knee views (side/front/rear/3-4, pivot-depth close-ups) match the R1
mission list. `fit-diagnostics.json` records the measured per-digit
segment ratios, thumb-base metrics and knee pivot depths for both
revisions, plus the frozen-contract hashes.

No weights are involved: this pack proves JOINT PLACEMENT before any
weight is regenerated against it (R2).

Run headless with the pinned Blender:

  blender --background --factory-startup --python \
      blender_scripts/authoring/qa_skeleton_fit.py [-- --out <dir>]
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "blender_scripts"))

import bpy  # noqa: E402
from mathutils import Vector  # noqa: E402

from builder.v2 import base_data, mesh_checks, skeleton_fit  # noqa: E402

OUT_DIR = REPO_ROOT / "builds" / "_review" / "m1a-r4-r1-skeleton-fit-v2"
RESOLUTION = 1280

BODY_COLOR = (0.62, 0.62, 0.62, 1.0)
NEW_BONE_COLOR = (0.10, 0.85, 0.15, 1.0)
NEW_JOINT_COLOR = (1.00, 0.85, 0.05, 1.0)
OLD_BONE_COLOR = (0.90, 0.12, 0.10, 1.0)
OLD_JOINT_COLOR = (0.85, 0.15, 0.90, 1.0)

HAND_BONES = [
    "Hand.L",
    *[f"{f}{i}.L" for f in ("Thumb", "Index", "Middle", "Ring", "Little")
      for i in (1, 2, 3)],
]
KNEE_BONES = ["UpperLeg.L", "LowerLeg.L", "Foot.L"]


def clean_scene() -> None:
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for coll in (bpy.data.meshes, bpy.data.armatures, bpy.data.materials,
                 bpy.data.lights, bpy.data.cameras):
        for block in list(coll):
            coll.remove(block)


def make_material(name, color):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = color
    return mat


def build_body(base: dict):
    mesh = bpy.data.meshes.new("CanonicalBody")
    mesh.from_pydata([tuple(v) for v in base["verts"]], [],
                     [tuple(f) for f in base["faces"]])
    mesh.update()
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


def build_sticks(name, layout, bone_names, color, radius_cap):
    """Octahedral stick per bone (qa_render_canonical pattern)."""
    verts, faces = [], []
    for bone in bone_names:
        info = layout["bones"][bone]
        head, tail = Vector(info["head"]), Vector(info["tail"])
        axis = tail - head
        length = axis.length
        if length == 0.0:
            continue
        u, v = _basis(axis / length)
        radius = min(radius_cap, length * 0.18)
        mid = head + axis * 0.25
        b = len(verts)
        ring = [mid + u * radius, mid + v * radius, mid - u * radius, mid - v * radius]
        verts.extend([tuple(head), *[tuple(p) for p in ring], tuple(tail)])
        h, a, c, d, e, t = range(b, b + 6)
        faces.extend([(h, a, c), (h, c, d), (h, d, e), (h, e, a),
                      (t, c, a), (t, d, c), (t, e, d), (t, a, e)])
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    mesh.materials.append(make_material(name, color))
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def build_joint_markers(name, layout, bone_names, color, radius):
    """Octahedron at every joint (head + final tails)."""
    points = []
    for bone in bone_names:
        info = layout["bones"][bone]
        points.append(tuple(info["head"]))
        points.append(tuple(info["tail"]))
    verts, faces = [], []
    offsets = [(radius, 0, 0), (-radius, 0, 0), (0, radius, 0),
               (0, -radius, 0), (0, 0, radius), (0, 0, -radius)]
    tris = [(0, 2, 4), (2, 1, 4), (1, 3, 4), (3, 0, 4),
            (2, 0, 5), (1, 2, 5), (3, 1, 5), (0, 3, 5)]
    for px, py, pz in points:
        b = len(verts)
        verts.extend([(px + ox, py + oy, pz + oz) for ox, oy, oz in offsets])
        faces.extend([(b + i, b + j, b + k) for i, j, k in tris])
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
    scene.display.shading.show_xray = True
    scene.display.shading.xray_alpha = 0.45
    scene.display.render_aa = "8"
    scene.render.resolution_x = RESOLUTION
    scene.render.resolution_y = RESOLUTION
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"


def look_at(camera_obj, target: Vector) -> None:
    direction = target - camera_obj.location
    camera_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def _dist(a, b):
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(3)))


def digit_diagnostics(layout):
    out = {}
    for f in ("Thumb", "Index", "Middle", "Ring", "Little"):
        segs = [
            _dist(layout["bones"][f"{f}{i}.L"]["head"],
                  layout["bones"][f"{f}{i}.L"]["tail"])
            for i in (1, 2, 3)
        ]
        out[f] = {
            "segments_mm": [round(s * 1000, 1) for s in segs],
            "ratios": [1.0, round(segs[1] / segs[0], 3), round(segs[2] / segs[0], 3)],
        }
    return out


def main() -> None:
    argv = sys.argv
    out_dir = OUT_DIR
    if "--" in argv:
        extra = argv[argv.index("--") + 1:]
        if "--out" in extra:
            out_dir = Path(extra[extra.index("--out") + 1])
    out_dir.mkdir(parents=True, exist_ok=True)

    base = base_data.load_base_body()
    landmarks = base_data.load_landmarks()
    sym = base_data.load_symmetry_map()
    provenance = base_data.load_provenance()
    verts = [tuple(v) for v in base["verts"]]
    sets = landmarks["sets"]

    new = skeleton_fit.fit_skeleton(base, landmarks)
    old = skeleton_fit.fit_skeleton(
        base, landmarks, skeleton_fit.SKELETON_FIT_V1_VERSION
    )

    clean_scene()
    scene = bpy.context.scene
    configure_render(scene)
    build_body(base)

    camera_data = bpy.data.cameras.new("QACamera")
    camera_obj = bpy.data.objects.new("QACamera", camera_data)
    bpy.context.collection.objects.link(camera_obj)
    scene.camera = camera_obj
    rendered: list[str] = []

    def shoot(name, position, target, lens=60.0):
        camera_data.lens = lens
        camera_obj.location = position
        look_at(camera_obj, Vector(target))
        scene.render.filepath = str(out_dir / f"{name}.png")
        bpy.ops.render.render(write_still=True)
        rendered.append(f"{name}.png")

    def centroid(name):
        idx = sets[name]
        return tuple(sum(verts[i][a] for i in idx) / len(idx) for a in range(3))

    def orbit(target, direction, distance):
        n = math.sqrt(sum(c * c for c in direction))
        return tuple(target[a] + direction[a] / n * distance for a in range(3))

    # ---- HAND overlay set ----
    hand_objs = [
        build_sticks("NewHandSticks", new, HAND_BONES, NEW_BONE_COLOR, 0.0035),
        build_joint_markers("NewHandJoints", new, HAND_BONES, NEW_JOINT_COLOR, 0.0028),
        build_sticks("OldHandSticks", old, HAND_BONES, OLD_BONE_COLOR, 0.0022),
        build_joint_markers("OldHandJoints", old, HAND_BONES, OLD_JOINT_COLOR, 0.0018),
    ]
    knuckle = centroid("middle_mcp.L")
    wrist = tuple(new["bones"]["Hand.L"]["head"])
    hand_center = tuple((knuckle[a] + wrist[a]) / 2 for a in range(3))

    shoot("10_hand_full_overlay", orbit(hand_center, (0.55, -0.75, -0.30), 0.42), hand_center)
    shoot("11_hand_palm_view", orbit(hand_center, (-0.85, -0.35, -0.30), 0.36), hand_center)
    shoot("12_hand_back_view", orbit(hand_center, (0.90, 0.25, 0.30), 0.36), hand_center)
    shoot("13_hand_side_view", orbit(hand_center, (0.10, -0.98, 0.05), 0.36), hand_center)
    shoot("14_hand_three_quarter", orbit(hand_center, (0.65, -0.60, 0.40), 0.40), hand_center)
    for tag, digit in (("index", "Index"), ("middle", "Middle"),
                       ("ring", "Ring"), ("little", "Little"), ("thumb", "Thumb")):
        target = tuple(new["bones"][f"{digit}2.L"]["head"])
        shoot(f"20_finger_{tag}_chain", orbit(target, (0.75, -0.45, 0.45), 0.17), target, 70.0)
    cmc = tuple(new["bones"]["Thumb1.L"]["head"])
    shoot("21_thumb_cmc_base", orbit(cmc, (-0.55, -0.75, -0.25), 0.20), cmc, 70.0)
    for obj in hand_objs:
        bpy.data.objects.remove(obj, do_unlink=True)

    # ---- KNEE overlay set ----
    knee_objs = [
        build_sticks("NewKneeSticks", new, KNEE_BONES, NEW_BONE_COLOR, 0.009),
        build_joint_markers("NewKneeJoints", new, KNEE_BONES, NEW_JOINT_COLOR, 0.007),
        build_sticks("OldKneeSticks", old, KNEE_BONES, OLD_BONE_COLOR, 0.006),
        build_joint_markers("OldKneeJoints", old, KNEE_BONES, OLD_JOINT_COLOR, 0.005),
    ]
    pivot = tuple(new["bones"]["LowerLeg.L"]["head"])
    shoot("30_knee_side_overlay", orbit(pivot, (1.0, 0.0, 0.02), 0.55), pivot)
    shoot("31_knee_front", orbit(pivot, (0.15, -1.0, 0.05), 0.55), pivot)
    shoot("32_knee_rear", orbit(pivot, (0.15, 1.0, 0.05), 0.55), pivot)
    shoot("33_knee_three_quarter", orbit(pivot, (0.8, -0.6, 0.15), 0.6), pivot)
    shoot("34_knee_pivot_close_side", orbit(pivot, (1.0, 0.0, 0.0), 0.30), pivot, 70.0)
    front_target = (pivot[0], pivot[1] - 0.06, pivot[2])
    shoot("35_knee_patella_vs_pivot", orbit(front_target, (0.75, -0.66, 0.05), 0.32), front_target, 70.0)
    for obj in knee_objs:
        bpy.data.objects.remove(obj, do_unlink=True)

    # ---- machine diagnostics ----
    knee_ys = [verts[i][1] for i in sets["knee.L"]]
    depth = max(knee_ys) - min(knee_ys)
    diagnostics = {
        "record_type": "R1 skeleton-fit v2 diagnostic pack",
        "fit_versions": {
            "new": {"version": new["version"], "fit_hash": skeleton_fit.fit_hash(new)},
            "old": {"version": old["version"], "fit_hash": skeleton_fit.fit_hash(old)},
        },
        "constants": {
            "finger_pip_fraction": skeleton_fit.FINGER_PIP_FRACTION,
            "finger_dip_fraction": skeleton_fit.FINGER_DIP_FRACTION,
            "thumb_cmc_fraction": skeleton_fit.THUMB_CMC_FRACTION,
            "thumb_ip_fraction": skeleton_fit.THUMB_IP_FRACTION,
            "knee_pivot_depth_fraction": skeleton_fit.KNEE_PIVOT_DEPTH_FRACTION,
        },
        "digits": {"new": digit_diagnostics(new), "old": digit_diagnostics(old)},
        "thumb_base_mm": {
            "new_cmc_to_wrist": round(_dist(new["bones"]["Thumb1.L"]["head"], wrist) * 1000, 1),
            "old_thumb1_to_wrist": round(_dist(old["bones"]["Thumb1.L"]["head"], wrist) * 1000, 1),
            "anatomical_window": [27.7, 38.7],
        },
        "knee_pivot": {
            "depth_mm": round(depth * 1000, 1),
            "new_fraction_from_front": round(
                (new["bones"]["LowerLeg.L"]["head"][1] - min(knee_ys)) / depth, 3),
            "old_fraction_from_front": round(
                (old["bones"]["LowerLeg.L"]["head"][1] - min(knee_ys)) / depth, 3),
        },
        "frozen_contracts_unchanged": {
            "canonical_mesh_hash": base_data.canonical_mesh_hash(base),
            "topology_hash": mesh_checks.topology_hash([tuple(f) for f in base["faces"]]),
            "uv_hash": base_data.uv_hash(base),
            "symmetry_map_hash": base_data.symmetry_map_hash(sym),
            "landmark_hash": base_data.landmark_hash(landmarks),
            "matches_provenance": all([
                base_data.canonical_mesh_hash(base) == provenance["canonical"]["canonical_mesh_hash"],
                base_data.uv_hash(base) == provenance["canonical"]["uv_hash"],
                base_data.symmetry_map_hash(sym) == provenance["canonical"]["symmetry_map_hash"],
                base_data.landmark_hash(landmarks) == provenance["canonical"]["landmark_hash"],
            ]),
        },
        "renders": rendered,
    }
    (out_dir / "fit-diagnostics.json").write_text(
        json.dumps(diagnostics, indent=1, sort_keys=True), encoding="utf-8"
    )

    (out_dir / "REVIEW.md").write_text(
        "# R1 skeleton-fit v2 — joint placement review\n\n"
        "Every image overlays BOTH skeleton revisions on the half-\n"
        "transparent canonical mesh:\n\n"
        "- GREEN bones / YELLOW joints = skelfit-2.0.0 (NEW)\n"
        "- RED bones / MAGENTA joints = skelfit-1.0.0 (OLD, rejected)\n\n"
        "What to check:\n\n"
        "- `10_..14_` hand views: the GREEN finger joints should sit at\n"
        "  believable knuckle locations, with each finger's distal\n"
        "  segment clearly the shortest (the RED chains show the old\n"
        "  wrong proportions for comparison).\n"
        "- `20_finger_*`: per-digit chains — GREEN PIP/DIP at the\n"
        "  visible knuckle stations of each finger.\n"
        "- `21_thumb_cmc_base`: the GREEN thumb chain now STARTS near\n"
        "  the wrist (the CMC, inside the thenar mass) — the RED chain\n"
        "  starts half-way up the thumb, which is why opposition was\n"
        "  impossible.\n"
        "- `30_..35_` knee views: the GREEN knee pivot sits clearly\n"
        "  BEHIND the mid-plane of the knee (65% of depth, 74 mm behind\n"
        "  the patellar surface); the RED pivot is the old centered one\n"
        "  that produced the balloon knee.\n\n"
        "No weights changed in R1: deformation is NOT being judged here,\n"
        "only joint placement. R2 regenerates the weights against this\n"
        "skeleton and R3 re-runs the full deformation QA.\n"
        "`fit-diagnostics.json` records the measured numbers.\n",
        encoding="utf-8",
    )
    print(f"R1 FIT PACK OK: {len(rendered)} renders -> {out_dir}")


if __name__ == "__main__":
    main()
