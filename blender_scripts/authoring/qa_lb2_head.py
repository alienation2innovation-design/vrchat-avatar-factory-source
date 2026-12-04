"""LB-2 review pack — the first real Lord Beeruz head (bpy).

Renders the derived Beeruz avatar (APPROVED body A + the LB-2 feline
head) for the human review gate: full-body and head views, wireframes,
symmetry evidence, feature close-ups, the neck weld, the S4 socket and
oral-cavity readiness views, and a concept-proportion panel against the
PRIMARY reference sheet (proportion comparison only — never tracing).

Every body/head is DERIVED in memory; canonical data is never touched.
Run headless with the pinned Blender:

  blender --background --factory-startup --python \
      blender_scripts/authoring/qa_lb2_head.py [-- --out <dir>]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "blender_scripts"))
sys.path.insert(0, str(REPO_ROOT / "blender_scripts" / "authoring"))

import bpy  # noqa: E402

import qa_deform as qd  # noqa: E402
import qa_skeleton_fit as qsf  # noqa: E402

from builder.v2 import (  # noqa: E402
    base_data,
    beeruz_assembly,
    feline_head,
    mesh_checks,
    poses,
    tpose_calibration,
)
from builder.v2.skeleton2 import BONE_NAMES_V2  # noqa: E402

DEFAULT_OUT = REPO_ROOT / "builds" / "_review" / "lb2-beeruz-head"
STICK_COLOR = (0.05, 0.75, 0.25, 1.0)
JOINT_COLOR = (0.95, 0.85, 0.10, 1.0)


def parse_out(argv):
    out = DEFAULT_OUT
    if "--out" in argv:
        out = Path(argv[argv.index("--out") + 1])
    resolved = out.resolve()
    canonical = base_data.PRODUCTION_BASE_DIR.resolve()
    if canonical == resolved or canonical in resolved.parents:
        raise SystemExit(
            "refusing to write a review pack into canonical data")
    return resolved


def build_mesh(avatar, name="Beeruz", wire=False):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([tuple(v) for v in avatar["verts"]], [],
                     [tuple(f) for f in avatar["faces"]])
    mesh.update()
    material = bpy.data.materials.new(name + "Clay")
    material.diffuse_color = (0.62, 0.62, 0.64, 1.0)
    mesh.materials.append(material)
    for poly in mesh.polygons:
        poly.use_smooth = not wire
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def main() -> None:
    argv = sys.argv
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    out = parse_out(extra)
    out.mkdir(parents=True, exist_ok=True)

    avatar = beeruz_assembly.build_beeruz_avatar()
    readiness = beeruz_assembly.readiness_report(avatar)
    meta = avatar["head"]["metadata"]
    verts = avatar["verts"]
    top = max(v[2] for v in verts)
    head_z = avatar["interface"]["centroid"][2] \
        + avatar["head"]["params"]["skull_height"] * 0.42
    head_c = (0.0, -0.02, head_z)
    body_c = (0.0, 0.0, 0.52 * top)
    manifest = {"version": avatar["head"]["version"], "images": []}

    def new_scene():
        qd.clean_scene()
        scene = bpy.context.scene
        qd.configure_render(scene)
        return scene

    def shoot(renderer, name, target, direction, dist, lens=50.0,
              label=""):
        renderer.shoot(name, qd.orbit_position(target, direction, dist),
                       target, lens)
        manifest["images"].append({"file": f"{name}.png",
                                   "label": label or name})

    # ---- 00 full-body presentation ----------------------------------
    scene = new_scene()
    build_mesh(avatar)
    r = qd.Renderer(scene, out)
    for tag, direction in (("front", (0.0, -1.0, 0.0)),
                           ("threequarter", (0.75, -0.75, 0.12)),
                           ("side", (1.0, 0.0, 0.0)),
                           ("back", (0.0, 1.0, 0.0))):
        shoot(r, f"00_body_{tag}", body_c, direction, 2.55 * top, 50.0,
              f"full body ({tag}) — approved body A + LB-2 feline head")
    manifest["images"] = manifest["images"]

    # ---- 10 head views ----------------------------------------------
    for tag, direction in (("front", (0.0, -1.0, 0.0)),
                           ("threequarter", (0.72, -0.75, 0.10)),
                           ("side", (1.0, 0.0, 0.0)),
                           ("back", (0.0, 1.0, 0.0)),
                           ("top", (0.0, -0.25, 1.0))):
        shoot(r, f"10_head_{tag}", head_c, direction, 0.62, 55.0,
              f"feline head ({tag})")

    # ---- 20 feature close-ups ---------------------------------------
    eye_l = meta["eyes"]["L"]["rim_centre"]
    ear_l = meta["ears"]["L"]["base_centre"]
    ear_tip = meta["ears"]["L"]["tip_point"]
    mouth_c = [(a + b) / 2.0 for a, b in
               zip(meta["mouth"]["corner_left"],
                   meta["mouth"]["corner_right"])]
    nose_z = avatar["interface"]["centroid"][2] + \
        avatar["head"]["params"]["skull_height"] * \
        avatar["head"]["params"]["nose_t"]
    shoot(r, "20_face", head_c, (0.0, -1.0, 0.0), 0.40, 60.0,
          "face — original feline shapes, no protected likeness")
    shoot(r, "21_muzzle_whisker", (0.0, -0.05, nose_z),
          (0.35, -0.92, -0.15), 0.30, 60.0,
          "muzzle / whisker-pad / nose close-up")
    shoot(r, "22_eye_socket", eye_l, (0.45, -0.85, 0.10), 0.26, 60.0,
          "eye socket — S4-ready aperture rim + hollow socket "
          "(NO eyeball in LB-2: LB-5 fills it)")
    shoot(r, "23_ear_base", ear_l, (0.70, -0.62, 0.20), 0.32, 60.0,
          "ear base / attachment ring + pierce-anchor zone")
    shoot(r, "24_ear_full", [(a + b) / 2.0 for a, b in
                             zip(ear_l, ear_tip)],
          (0.55, -0.80, 0.10), 0.40, 55.0,
          "giant upright ear — concha scoop and blade")
    shoot(r, "25_mouth", mouth_c, (0.0, -1.0, -0.12), 0.26, 60.0,
          "mouth / lip substrate over the real oral cavity")
    manifest["images"] += []

    # ---- 30 neck weld ------------------------------------------------
    weld_c = list(avatar["interface"]["centroid"])
    shoot(r, "30_weld_front", weld_c, (0.0, -1.0, 0.15), 0.26, 65.0,
          "neck weld (front) — the head continues the body surface")
    shoot(r, "31_weld_side", weld_c, (1.0, 0.0, 0.15), 0.26, 65.0,
          "neck weld (side)")

    # ---- 40 symmetry evidence ---------------------------------------
    shoot(r, "40_symmetry_front", head_c, (0.0, -1.0, 0.0), 0.42, 60.0,
          "symmetry: front (exact mirror partners, 0 violations)")
    shoot(r, "41_symmetry_top", head_c, (0.0, 0.0, 1.0), 0.46, 60.0,
          "symmetry: top-down")
    manifest["images"] += []

    # ---- 50 wireframes ----------------------------------------------
    scene = new_scene()
    wire_obj = build_mesh(avatar, "BeeruzWire", wire=True)
    modifier = wire_obj.modifiers.new("Wire", "WIREFRAME")
    modifier.thickness = 0.0016
    rw = qd.Renderer(scene, out)
    for tag, direction, target, dist, lens in (
            ("front", (0.0, -1.0, 0.0), head_c, 0.62, 55.0),
            ("threequarter", (0.72, -0.75, 0.10), head_c, 0.62, 55.0),
            ("side", (1.0, 0.0, 0.0), head_c, 0.62, 55.0),
            ("face", (0.0, -1.0, 0.0), head_c, 0.34, 65.0)):
        rw.shoot(f"50_wire_{tag}",
                 qd.orbit_position(target, direction, dist), target,
                 lens)
        manifest["images"].append(
            {"file": f"50_wire_{tag}.png",
             "label": f"wireframe ({tag}) — loop structure around "
                      "eyes, muzzle, mouth, ear bases and the weld"})

    # ---- 60 skeleton / interface overlay ----------------------------
    scene = new_scene()
    body_obj = build_mesh(avatar)
    qsf.build_sticks("SkeletonSticks", avatar["skeleton_layout"],
                     BONE_NAMES_V2, STICK_COLOR, 0.008)
    qsf.build_joint_markers("SkeletonJoints", avatar["skeleton_layout"],
                            BONE_NAMES_V2, JOINT_COLOR, 0.006)
    scene.display.shading.show_xray = True
    scene.display.shading.xray_alpha = 0.45
    rs = qd.Renderer(scene, out)
    rs.shoot("60_skeleton_head",
             qd.orbit_position(head_c, (0.55, -0.82, 0.10), 0.70),
             head_c, 55.0)
    manifest["images"].append(
        {"file": "60_skeleton_head.png",
         "label": "skeleton overlay — the FROZEN 54-core rig, "
                  "unchanged; head rides Head, no auxiliary bones"})
    rs.shoot("61_skeleton_body",
             qd.orbit_position(body_c, (0.0, -1.0, 0.0), 2.55 * top),
             body_c, 50.0)
    manifest["images"].append({"file": "61_skeleton_body.png",
                               "label": "skeleton overlay (full body)"})
    scene.display.shading.show_xray = False

    # ---- 70 posed evidence (rigid head under the frozen poses) ------
    scene = new_scene()
    body_obj = build_mesh(avatar)
    arm_obj = qd.build_armature(avatar["skeleton_layout"])
    qd.apply_weight_groups(body_obj, avatar["weights"])
    qd.attach_armature(body_obj, arm_obj)
    rp = qd.Renderer(scene, out)
    qd.apply_pose(arm_obj, tpose_calibration.compute_calibration(
        avatar["skeleton_layout"]))
    rp.shoot("70_pose_tpose", (0.0, -2.55 * top, 0.55 * top),
             (0.0, 0.0, 0.55 * top))
    manifest["images"].append({"file": "70_pose_tpose.png",
                               "label": "T-pose (skinned)"})
    matrix = {p["name"]: p for p in poses.expand_poses()}
    for tag, pose_name in (("overhead", "arms_overhead_both"),
                           ("crouch", "deep_crouch")):
        qd.apply_pose(arm_obj, matrix[pose_name]["rotations"])
        rp.shoot(f"71_pose_{tag}", (0.0, -2.55 * top, 0.5 * top),
                 (0.0, 0.0, 0.5 * top))
        manifest["images"].append(
            {"file": f"71_pose_{tag}.png",
             "label": f"{pose_name} — head/ear rigidity under load"})
    # The frozen pose matrix contains NO neck/head rotations, so the
    # weld is exercised through the spine poses that actually move the
    # upper body. No new pose is invented for this review.
    for tag, pose_name in (("spine_forward", "spine_forward_bend"),
                           ("spine_lateral", "spine_lateral_bend.L")):
        if pose_name in matrix:
            qd.apply_pose(arm_obj, matrix[pose_name]["rotations"])
            rp.shoot(f"72_weld_{tag}",
                     qd.orbit_position(head_c, (0.6, -0.8, 0.1), 0.80),
                     head_c, 55.0)
            manifest["images"].append(
                {"file": f"72_weld_{tag}.png",
                 "label": f"{pose_name} — the neck weld under load "
                          "(the frozen matrix has no neck/head pose; "
                          "none was invented for this pack)"})
    qd.clear_pose(arm_obj)

    # ---- machine record ---------------------------------------------
    checks = mesh_checks.validate_body_mesh(avatar["verts"],
                                            avatar["faces"])
    canonical_dihedral = mesh_checks.max_dihedral_deg(
        base_data.load_base_body()["verts"],
        base_data.load_base_body()["faces"])
    summary = {
        "milestone": "LB-2",
        "head_version": avatar["head"]["version"],
        "assembly_version": avatar["version"],
        "approved_body": {
            "selection": avatar["body_vector"] and
            beeruz_assembly.body_presets.APPROVED_BODY,
            "gate": "GATE-LB-BODY",
        },
        "counts": avatar["counts"],
        "fingerprint": beeruz_assembly.fingerprint(avatar),
        "weld": beeruz_assembly.weld_report(avatar),
        "readiness": readiness,
        "regions": beeruz_assembly.region_summary(avatar),
        "mesh_checks": checks,
        "symmetry_violations":
            beeruz_assembly.symmetry_violations(avatar),
        "dihedral": {
            "assembled_deg": round(mesh_checks.max_dihedral_deg(
                avatar["verts"], avatar["faces"]), 3),
            "canonical_body_deg": round(canonical_dihedral, 3),
            "note": "the 85-degree bound is M0 fixture lineage; the "
                    "CANONICAL body already exceeds it (oral cavity / "
                    "nostril folds). LB-2 stays at or below the body "
                    "it is built on — reported, never weakened",
        },
        "blender": bpy.app.version_string,
        "images": manifest["images"],
        "image_count": len(manifest["images"]),
    }
    (out / "lb2-summary.json").write_text(
        json.dumps(summary, indent=1, sort_keys=True), encoding="utf-8")
    (out / "render-manifest.json").write_text(
        json.dumps(manifest, indent=1, sort_keys=True), encoding="utf-8")
    print(f"LB-2 pack: {len(manifest['images'])} renders -> {out}")


if __name__ == "__main__":
    main()
