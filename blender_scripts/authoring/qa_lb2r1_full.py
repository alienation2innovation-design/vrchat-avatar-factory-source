"""LB-2R1 STAGE-2 full QA + review evidence for ONE candidate (bpy).

Runs only for candidates that survived the Stage-1 fast visual gate.
Produces the candidate's own evidence: the complete mesh battery, the
weld/symmetry proofs, weights and skeleton contract, deformation under
the frozen pose battery, socket / oral / ear-root readiness, an
independent replay, and the candidate's review renders (including the
wireframes and feature close-ups the comparison pack consumes).

  blender --background --factory-startup --python \
      blender_scripts/authoring/qa_lb2r1_full.py \
      -- --candidate <preset> --out <dir>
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
    head_presets,
    mesh_checks,
    poses,
    tpose_calibration,
)
from builder.v2.skeleton2 import BONE_NAMES_V2  # noqa: E402

STICK_COLOR = (0.05, 0.75, 0.25, 1.0)
JOINT_COLOR = (0.95, 0.85, 0.10, 1.0)


def parse_args():
    argv = sys.argv
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    out = Path(extra[extra.index("--out") + 1]).resolve()
    candidate = extra[extra.index("--candidate") + 1]
    canonical = base_data.PRODUCTION_BASE_DIR.resolve()
    if canonical == out or canonical in out.parents:
        raise SystemExit("refusing to write into canonical data")
    return candidate, out


def build_mesh(avatar, name, wire=False):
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
    candidate, out = parse_args()
    out.mkdir(parents=True, exist_ok=True)
    params = head_presets.resolve(candidate)
    meta_c = head_presets.CANDIDATES[candidate]

    avatar = beeruz_assembly.build_beeruz_avatar(head_params=params)
    replay = beeruz_assembly.build_beeruz_avatar(head_params=params)
    fingerprint = beeruz_assembly.fingerprint(avatar)
    deterministic = fingerprint == beeruz_assembly.fingerprint(replay)

    checks = mesh_checks.validate_body_mesh(avatar["verts"],
                                            avatar["faces"])
    structural_ok = all(c["ok"] for c in checks
                        if c["name"] != "max_dihedral_within_bound")
    weld = beeruz_assembly.weld_report(avatar)
    symmetry = beeruz_assembly.symmetry_violations(avatar)
    readiness = beeruz_assembly.readiness_report(avatar)
    weights = avatar["weights"]
    max_influences = max(len(w) for w in weights)
    worst_norm = max(abs(sum(w.values()) - 1.0) for w in weights)
    layout = avatar["skeleton_layout"]
    skeleton_ok = sorted(layout["bones"]) == sorted(BONE_NAMES_V2)
    used_bones = {n for w in weights for n in w}

    # ---- deformation under the frozen pose battery ------------------
    scene = qd.clean_scene() or bpy.context.scene
    qd.configure_render(scene)
    body_obj = build_mesh(avatar, "Beeruz")
    arm_obj = qd.build_armature(layout)
    qd.apply_weight_groups(body_obj, weights)
    qd.attach_armature(body_obj, arm_obj)

    rest = [tuple(v) for v in avatar["verts"]]
    edges = mesh_checks.edge_incidence(avatar["faces"])[0].keys()
    matrix = {p["name"]: p for p in poses.expand_poses()}
    pose_results = []
    for pose_name in ("arms_overhead_both", "deep_crouch",
                      "spine_forward_bend", "spine_lateral_bend.L",
                      "knee_bend_strong.L", "hand_fist.L"):
        if pose_name not in matrix:
            continue
        qd.apply_pose(arm_obj, matrix[pose_name]["rotations"])
        posed = qd.evaluated_verts(body_obj)
        worst = 0.0
        for a, b in edges:
            r0 = sum((rest[a][i] - rest[b][i]) ** 2
                     for i in range(3)) ** 0.5
            if r0 > 1e-9:
                r1 = sum((posed[a][i] - posed[b][i]) ** 2
                         for i in range(3)) ** 0.5
                worst = max(worst, r1 / r0)
        pose_results.append({"pose": pose_name,
                             "max_edge_stretch": round(worst, 4),
                             "ceiling": 2.8, "ok": worst <= 2.8})
    qd.clear_pose(arm_obj)
    poses_ok = all(p["ok"] for p in pose_results)

    # ---- renders ----------------------------------------------------
    head_z = avatar["interface"]["centroid"][2] \
        + params["skull_height"] * 0.42
    target = (0.0, -0.02, head_z)
    renderer = qd.Renderer(scene, out)
    images = []

    def shoot(name, direction, dist, lens=55.0, tgt=None):
        renderer.shoot(name, qd.orbit_position(tgt or target, direction,
                                               dist),
                       tgt or target, lens)
        images.append(f"{name}.png")

    for name, direction in (("profile", (1.0, 0.0, 0.0)),
                            ("threequarter", (0.72, -0.75, 0.10)),
                            ("front", (0.0, -1.0, 0.0)),
                            ("rear_threequarter", (0.72, 0.75, 0.10)),
                            ("back", (0.0, 1.0, 0.0)),
                            ("top", (0.0, -0.25, 1.0))):
        shoot(name, direction, 0.62)
    ear = avatar["head"]["metadata"]["ears"]["L"]
    ear_mid = [(a + b) / 2.0 for a, b in zip(ear["base_centre"],
                                             ear["tip_point"])]
    shoot("ears", (0.55, -0.80, 0.10), 0.42, 55.0, tuple(ear_mid))
    mouth = avatar["head"]["metadata"]["mouth"]
    mouth_c = tuple((a + b) / 2.0 for a, b in
                    zip(mouth["corner_left"], mouth["corner_right"]))
    shoot("muzzle", (0.20, -0.95, -0.10), 0.28, 60.0, mouth_c)
    eye_c = tuple(avatar["head"]["metadata"]["eyes"]["L"]["rim_centre"])
    shoot("eye_region", (0.42, -0.88, 0.10), 0.26, 60.0, eye_c)
    weld_c = tuple(avatar["interface"]["centroid"])
    shoot("neck_transition", (0.72, -0.55, 0.10), 0.30, 60.0, weld_c)

    # skeleton overlay
    qsf.build_sticks("SkeletonSticks", layout, BONE_NAMES_V2,
                     STICK_COLOR, 0.008)
    qsf.build_joint_markers("SkeletonJoints", layout, BONE_NAMES_V2,
                            JOINT_COLOR, 0.006)
    scene.display.shading.show_xray = True
    scene.display.shading.xray_alpha = 0.45
    shoot("skeleton_overlay", (0.55, -0.82, 0.10), 0.72)
    scene.display.shading.show_xray = False

    # silhouettes
    shading = scene.display.shading
    shading.light = "FLAT"
    shading.color_type = "SINGLE"
    shading.single_color = (0.0, 0.0, 0.0)
    world = scene.world or bpy.data.worlds.new("QAWorld")
    scene.world = world
    world.color = (1.0, 1.0, 1.0)
    shoot("profile_silhouette", (1.0, 0.0, 0.0), 0.62)
    shoot("threequarter_silhouette", (0.72, -0.75, 0.10), 0.62)
    shoot("front_silhouette", (0.0, -1.0, 0.0), 0.62)

    # wireframes
    scene = qd.clean_scene() or bpy.context.scene
    qd.configure_render(scene)
    wire_obj = build_mesh(avatar, "BeeruzWire", wire=True)
    modifier = wire_obj.modifiers.new("Wire", "WIREFRAME")
    modifier.thickness = 0.0016
    wrenderer = qd.Renderer(scene, out)
    for name, direction in (("wire_profile", (1.0, 0.0, 0.0)),
                            ("wire_threequarter", (0.72, -0.75, 0.10)),
                            ("wire_front", (0.0, -1.0, 0.0))):
        wrenderer.shoot(name, qd.orbit_position(target, direction, 0.62),
                        target, 55.0)
        images.append(f"{name}.png")
    wrenderer.shoot("wire_eye_region",
                    qd.orbit_position(eye_c, (0.42, -0.88, 0.10), 0.26),
                    eye_c, 60.0)
    images.append("wire_eye_region.png")

    hard = {
        "deterministic": deterministic,
        "weld_exact": weld["worst_ring_delta_m"] == 0.0
        and weld["duplicated_vertices"] == 0,
        "symmetry_exact": not symmetry,
        "manifold": structural_ok,
        "skeleton_54_core_intact": skeleton_ok
        and used_bones <= set(BONE_NAMES_V2),
        "weight_contract": max_influences <= 4 and worst_norm <= 1e-9,
        "deformation_within_frozen_ceiling": poses_ok,
        "oral_cavity_present":
            readiness["visemes"]["cavity_depth_m"] > 0.0,
        "s4_sockets_ready": all(
            e["socket_depth_m"] > 0.0
            and e["reserved_eye_radius_m"] > 0.0
            for e in readiness["s4_eyes"].values()),
        "ear_pierce_anchors": all(
            len(e["pierce_anchor_vertices"]) == 3
            for e in readiness["ears"].values()),
        "no_auxiliary_bones":
            readiness["skeleton"]["auxiliary_bones"].startswith("NONE"),
    }
    verdict = "STAGE2_QA_PASS" if all(hard.values()) else "STAGE2_QA_FAIL"

    result = {
        "stage": "LB-2R1 STAGE-2 full QA",
        "candidate": candidate,
        "candidate_id": meta_c["candidate_id"],
        "display_name": meta_c["display_name"],
        "intent": meta_c["intent"],
        "presets_version": head_presets.HEAD_PRESETS_VERSION,
        "engine": feline_head.FELINE_HEAD_VERSION,
        "vector_digest": head_presets.vector_digest(candidate),
        "overrides": head_presets.overrides(candidate),
        "counts": avatar["counts"],
        "fingerprint": fingerprint,
        "weld": weld,
        "symmetry_violations": symmetry,
        "mesh_checks": checks,
        "dihedral_vs_canonical": {
            "assembled": round(mesh_checks.max_dihedral_deg(
                avatar["verts"], avatar["faces"]), 3),
            "canonical_body": round(mesh_checks.max_dihedral_deg(
                base_data.load_base_body()["verts"],
                base_data.load_base_body()["faces"]), 3),
        },
        "weights": {"max_influences": max_influences,
                    "worst_normalization_error": worst_norm,
                    "bones_used": sorted(used_bones)},
        "deformation": pose_results,
        "readiness": readiness,
        "regions": beeruz_assembly.region_summary(avatar),
        "hard_contracts": hard,
        "images": images,
        "blender": bpy.app.version_string,
        "verdict": verdict,
    }
    (out / "result.json").write_text(
        json.dumps(result, indent=1, sort_keys=True), encoding="utf-8")
    print(f"{candidate}: {verdict} ({len(images)} renders) -> {out}")
    if verdict != "STAGE2_QA_PASS":
        print("failed:", [k for k, v in hard.items() if not v])
        raise SystemExit(1)


if __name__ == "__main__":
    main()
