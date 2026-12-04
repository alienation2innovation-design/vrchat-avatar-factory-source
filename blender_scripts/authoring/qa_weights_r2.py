"""R2 weight-regeneration review pack (bpy, deterministic).

Renders the human-gate evidence for the weights3-2.0.0 regeneration
against the approved skelfit-2.0.0 into
`builds/_review/m1a-r4-r2-weights-v2/`:

  10_hand_*   neutral hand weight overlays: each finger family, the
              thumb CMC/metacarpal heatmap, the Hand bone, and a hand
              dominant-bone segmentation
  20_knee_*   knee weight views: UpperLeg/LowerLeg heatmaps from
              side/front/rear, the explicit patellar/front-knee view,
              and the posterior-knee view
  30_pose_*   45 deg and 90 deg knee deformation previews (side +
              three-quarter) with the new hinge weights
  weights-r2-diagnostics.json + REVIEW.md

Reuses the deterministic scene/heat machinery of qa_deform.py. The
old, rejected knee evidence lives in the STALE pre-skelfit-2 packs
(`m1a-r4-s2-deformation*` + STALE-PRE-SKELFIT2.md) for before/after
comparison; this pack is the AFTER.

Run headless with the pinned Blender:

  blender --background --factory-startup --python \
      blender_scripts/authoring/qa_weights_r2.py [-- --out <dir>]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "blender_scripts"))
sys.path.insert(0, str(REPO_ROOT / "blender_scripts" / "authoring"))

import bpy  # noqa: E402

import qa_deform as qd  # noqa: E402  (deterministic scene machinery)
from builder.v2 import base_data, deform_checks, skeleton_fit, weights3  # noqa: E402

OUT_DIR = REPO_ROOT / "builds" / "_review" / "m1a-r4-r2-weights-v2"

KNEE_POSES = {
    "knee45": {"UpperLeg.L": {"axis": (-1.0, 0.0, 0.0), "angle_deg": 25.0},
               "LowerLeg.L": {"axis": (1.0, 0.0, 0.0), "angle_deg": 45.0}},
    "knee90": {"UpperLeg.L": {"axis": (-1.0, 0.0, 0.0), "angle_deg": 40.0},
               "LowerLeg.L": {"axis": (1.0, 0.0, 0.0), "angle_deg": 90.0}},
}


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
    weights_doc = json.loads(
        (base_data.PRODUCTION_BASE_DIR / "weights.json").read_text(encoding="utf-8")
    )
    weights = weights_doc["weights"]
    layout = skeleton_fit.fit_skeleton(base, landmarks)
    if skeleton_fit.fit_hash(layout) != weights_doc["inputs"]["skeleton_fit_hash"]:
        raise AssertionError("weights.json is not generated against skelfit-2.0.0")
    verts = [tuple(v) for v in base["verts"]]
    sets = landmarks["sets"]

    qd.clean_scene()
    scene = bpy.context.scene
    qd.configure_render(scene)
    body = qd.build_body(base)
    arm_obj = qd.build_armature(layout)
    qd.apply_weight_groups(body, weights)
    qd.attach_armature(body, arm_obj)
    renderer = qd.Renderer(scene, out_dir)

    def bone_heat(bones):
        return [sum(w.get(b, 0.0) for b in bones) for w in weights]

    def centroid(name):
        idx = sets[name]
        return tuple(sum(verts[i][a] for i in idx) / len(idx) for a in range(3))

    # ---- hand weight overlays (rest pose) ----
    scene.display.shading.color_type = "VERTEX"
    knuckle = centroid("middle_mcp.L")
    wrist = tuple(layout["bones"]["Hand.L"]["head"])
    hand_center = tuple((knuckle[a] + wrist[a]) / 2 for a in range(3))
    hand_dir, hand_dist = (0.55, -0.75, -0.30), 0.40
    for family, prefix in qd.FINGER_FAMILIES.items():
        qd.paint_heat(body, bone_heat([f"{prefix}{i}.L" for i in (1, 2, 3)]))
        renderer.shoot(f"10_hand_family_{family}",
                       qd.orbit_position(hand_center, hand_dir, hand_dist),
                       hand_center, 60.0)
    cmc = tuple(layout["bones"]["Thumb1.L"]["head"])
    qd.paint_heat(body, bone_heat(["Thumb1.L"]))
    renderer.shoot("11_thumb_metacarpal_heat",
                   qd.orbit_position(cmc, (-0.55, -0.75, -0.25), 0.24), cmc, 65.0)
    renderer.shoot("11_thumb_metacarpal_heat_back",
                   qd.orbit_position(cmc, (0.85, 0.25, 0.35), 0.26), cmc, 65.0)
    qd.paint_heat(body, bone_heat(["Hand.L"]))
    renderer.shoot("12_hand_bone_heat",
                   qd.orbit_position(hand_center, hand_dir, hand_dist),
                   hand_center, 60.0)
    qd.paint_segmentation(body, weights)
    renderer.shoot("13_hand_segmentation",
                   qd.orbit_position(hand_center, hand_dir, hand_dist),
                   hand_center, 60.0)

    # ---- knee weight views (rest pose) ----
    pivot = tuple(layout["bones"]["LowerLeg.L"]["head"])
    for bone, tag in (("UpperLeg.L", "upperleg"), ("LowerLeg.L", "lowerleg")):
        qd.paint_heat(body, bone_heat([bone]))
        renderer.shoot(f"20_knee_{tag}_side",
                       qd.orbit_position(pivot, (1.0, 0.0, 0.02), 0.5), pivot, 60.0)
        renderer.shoot(f"20_knee_{tag}_front",
                       qd.orbit_position(pivot, (0.15, -1.0, 0.05), 0.5), pivot, 60.0)
        renderer.shoot(f"20_knee_{tag}_rear",
                       qd.orbit_position(pivot, (0.15, 1.0, 0.05), 0.5), pivot, 60.0)
    qd.paint_heat(body, bone_heat(["UpperLeg.L"]))
    front_target = (pivot[0], pivot[1] - 0.055, pivot[2])
    renderer.shoot("21_patella_front_knee_heat",
                   qd.orbit_position(front_target, (0.55, -0.8, 0.1), 0.28),
                   front_target, 70.0)
    rear_target = (pivot[0], pivot[1] + 0.045, pivot[2])
    renderer.shoot("22_posterior_knee_heat",
                   qd.orbit_position(rear_target, (0.55, 0.8, 0.05), 0.28),
                   rear_target, 70.0)
    qd.paint_segmentation(body, weights)
    renderer.shoot("23_knee_segmentation_side",
                   qd.orbit_position(pivot, (1.0, 0.0, 0.02), 0.45), pivot, 60.0)
    scene.display.shading.color_type = "MATERIAL"

    # ---- knee deformation previews (45 / 90 deg) ----
    deformed = {}
    for tag, rotations in KNEE_POSES.items():
        qd.apply_pose(arm_obj, rotations)
        got = qd.evaluated_verts(body)
        reference = deform_checks.skin_vertices(
            verts, weights,
            deform_checks.pose_bone_matrices(layout, rotations),
        )
        deviation = deform_checks.max_coordinate_deviation(got, reference)
        if deviation > deform_checks.BLENDER_MATCH_TOLERANCE_M:
            raise AssertionError(f"{tag}: Blender diverged from reference math")
        deformed[tag] = {
            "metrics": deform_checks.deformation_metrics(
                verts, got, [tuple(f) for f in base["faces"]]
            ),
            "blender_vs_reference_m": deviation,
        }
        knee_target = tuple(
            sum(got[i][a] for i in sets["knee.L"]) / len(sets["knee.L"])
            for a in range(3)
        )
        renderer.shoot(f"30_pose_{tag}_side",
                       qd.orbit_position(knee_target, (1.0, 0.0, 0.02), 0.5),
                       knee_target, 60.0)
        renderer.shoot(f"30_pose_{tag}_three_quarter",
                       qd.orbit_position(knee_target, (0.8, -0.6, 0.15), 0.55),
                       knee_target, 60.0)
    qd.clear_pose(arm_obj)

    # ---- machine diagnostics ----
    prov_doc = json.loads(
        (base_data.PRODUCTION_BASE_DIR / "weight_provenance.json").read_text(
            encoding="utf-8"
        )
    )
    diagnostics = {
        "record_type": "R2 weights-v2 review pack",
        "weights_version": weights_doc["version"],
        "weights_fit": {
            "version": layout["version"],
            "fit_hash": skeleton_fit.fit_hash(layout),
        },
        "weights_hash": prov_doc["outputs"]["weights_hash"],
        "hinge_constants": {
            "halfwidth_m": weights3.KNEE_HINGE_HALFWIDTH_M,
            "patellar_drop_m": weights3.KNEE_PATELLAR_DROP_M,
            "anterior_ramp_m": weights3.KNEE_ANTERIOR_RAMP_M,
            "thenar_radius_m": weights3.THENAR_RADIUS_M,
        },
        "knee_pose_previews": deformed,
        "before_packs": [
            "builds/_review/m1a-r4-s2-deformation (STALE-PRE-SKELFIT2)",
            "builds/_review/m1a-r4-s2-deformation-BEFORE-shoulder-fix",
            "builds/_review/m1a-r4-s2-deformation-BEFORE-fist-refine",
        ],
        "renders": renderer.rendered,
    }
    (out_dir / "weights-r2-diagnostics.json").write_text(
        json.dumps(diagnostics, indent=1, sort_keys=True), encoding="utf-8"
    )
    (out_dir / "REVIEW.md").write_text(
        "# R2 weights-v2 review — what to look at\n\n"
        "Weights regenerated against the approved skelfit-2.0.0.\n"
        "Heatmaps: blue 0 -> red 1.\n\n"
        "- `10_hand_family_*`: each finger family's weights follow the\n"
        "  corrected joint stations; no bleed between digits.\n"
        "- `11_thumb_metacarpal_heat*`: the NEW evidence — the Thumb1\n"
        "  (CMC->MCP metacarpal) weight field covers the thenar mass, so\n"
        "  CMC opposition moves the thumb base, not just the free thumb.\n"
        "- `20_knee_*`: the UpperLeg/LowerLeg transition is now a tight\n"
        "  hinge band around the posterior pivot (was a 114 mm smear;\n"
        "  now ~51 mm at 0.8->0.2).\n"
        "- `21_patella_front_knee_heat`: the front-knee/patellar band\n"
        "  stays UpperLeg-dominant (red/warm) BELOW the pivot height —\n"
        "  the kneecap contour rides the femur.\n"
        "- `22_posterior_knee_heat`: the posterior band hands over to\n"
        "  LowerLeg at the pivot — compression space behind the knee.\n"
        "- `30_pose_knee45/knee90_*`: deformation previews with the new\n"
        "  hinge — judge the front-knee shape and rear fold. (The FULL\n"
        "  deformation matrix + fist re-fit is R3.)\n\n"
        "BEFORE/AFTER: the rejected balloon-knee evidence is preserved\n"
        "in the STALE pre-skelfit-2 packs listed in\n"
        "weights-r2-diagnostics.json (see 40_closeup_knee_bend/knee_max\n"
        "there for the old behavior).\n",
        encoding="utf-8",
    )
    print(f"R2 WEIGHTS PACK OK: {len(renderer.rendered)} renders -> {out_dir}")


if __name__ == "__main__":
    main()
