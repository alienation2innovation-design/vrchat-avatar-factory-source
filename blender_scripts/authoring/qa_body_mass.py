"""LB-1C review pack — the mass/definition engine.

GENERALIZED ENGINEERING QA — curated presentation vectors, NOT
commercial presets and NOT biological classifiers. NO BEERUZ BODY.
Run headless with the pinned Blender:

  blender --background --factory-startup --python \
      blender_scripts/authoring/qa_body_mass.py [-- --out <dir>]

Output: builds/_review/lb1c-mass/ —

  00..01  masculine-athletic / soft-round QA bodies,
          front + side + three-quarter
  02_*    muscularity META-macro strip (-1 / 0 / +1, front)
  10_*    pec_mass strip on the RESORBED chest (flat wall vs plate,
          front + profile)
  11_*    deltoid_mass strip (shoulder close-up)
  12_*    glute_mass strip (back close-up)
  13_*    abdomen_definition strip (front + lean profile)
  14_*    arm-mass, 15_* leg-mass close-ups
  20..24  the SKINNED masculine-athletic body: re-derived T-pose,
          overhead raise, deep crouch, knee flex, fist
  render-manifest.json

Every body is DERIVED in memory through body_morphology.morph with
regenerated weights + a re-derived T-pose calibration; canonical
data is never touched.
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

from builder.v2 import (  # noqa: E402
    base_data,
    body_landmarks,
    body_morphology as bm,
    poses,
    skeleton_fit,
    tpose_calibration,
    weights3,
)

DEFAULT_OUT = REPO_ROOT / "builds" / "_review" / "lb1c-mass"

BODY_VIEWS = {
    "front": (0.0, -1.0, 0.0),
    "side": (1.0, 0.0, 0.0),
    "threequarter": (0.8, -0.8, 0.15),
}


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


def new_scene():
    qd.clean_scene()
    scene = bpy.context.scene
    qd.configure_render(scene)
    return scene


def main() -> None:
    argv = sys.argv
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    out = parse_out(extra)
    out.mkdir(parents=True, exist_ok=True)

    base = base_data.load_base_body()
    landmarks = base_data.load_landmarks()
    sym = base_data.load_symmetry_map()
    body_doc = body_landmarks.load_body_landmarks()
    ctx = bm.build_context(base, landmarks, body_doc, sym)

    def derive(params):
        body, report = bm.morph(base, landmarks, body_doc, sym,
                                params, ctx=ctx)
        return body, report

    manifest = {"version": bm.BODY_MORPHOLOGY_VERSION, "images": []}

    def shoot_views(prefix, params, views=BODY_VIEWS):
        body, _ = derive(params)
        scene = new_scene()
        qd.build_body(body)
        r = qd.Renderer(scene, out)
        height = max(v[2] for v in body["verts"])
        target = (0.0, 0.0, 0.52 * height)
        for view, direction in views.items():
            r.shoot(f"{prefix}_{view}",
                    qd.orbit_position(target, direction, 2.6 * height),
                    target, 50.0)
        manifest["images"] += r.rendered

    def strip(prefix, param_sets, target, direction, dist, lens=60.0):
        for tag, params in param_sets:
            body, _ = derive(params)
            scene = new_scene()
            qd.build_body(body)
            r = qd.Renderer(scene, out)
            r.shoot(f"{prefix}_{tag}",
                    qd.orbit_position(target, direction, dist),
                    target, lens)
            manifest["images"] += r.rendered

    # ---- 00..02 QA bodies + muscularity macro ------------------------
    shoot_views("00_masculine_athletic",
                bm.QA_VECTORS["qa_masculine_athletic"])
    shoot_views("01_soft_round", bm.QA_VECTORS["qa_soft_round"])
    for tag, level in (("m100", -1.0), ("neutral", 0.0),
                       ("p100", 1.0)):
        params = (bm.resolve_muscularity(level)["params"]
                  if level != 0.0 else {})
        shoot_views(f"02_muscularity_{tag}", params,
                    views={"front": (0.0, -1.0, 0.0)})

    # ---- field strips -------------------------------------------------
    apex = ctx["apex"]
    chest_t = (0.0, apex[1], apex[2])
    strip("10_pec_on_flat_chest",
          [("flat", {"breast_volume": -1.0}),
           ("pec_p100", {"breast_volume": -1.0, "pec_mass": 1.0}),
           ("pec_m100", {"breast_volume": -1.0, "pec_mass": -1.0})],
          chest_t, (0.35, -0.9, 0.10), 0.62)
    strip("10b_pec_profile",
          [("flat", {"breast_volume": -1.0}),
           ("pec_p100", {"breast_volume": -1.0, "pec_mass": 1.0})],
          chest_t, (1.0, 0.0, 0.0), 0.62)
    strip("11_deltoid",
          [("m100", {"deltoid_mass": -1.0}), ("neutral", {}),
           ("p100", {"deltoid_mass": 1.0})],
          (0.20, 0.02, 1.25), (0.6, -0.8, 0.25), 0.5)
    strip("12_glute",
          [("m100", {"glute_mass": -1.0}), ("neutral", {}),
           ("p100", {"glute_mass": 1.0})],
          (0.0, 0.10, 0.82), (0.0, 1.0, 0.1), 0.8)
    strip("13_abdomen",
          [("m100", {"abdomen_definition": -1.0}), ("neutral", {}),
           ("p100", {"abdomen_definition": 1.0})],
          (0.0, -0.13, 0.98), (0.0, -1.0, 0.0), 0.7)
    strip("13b_abdomen_profile",
          [("m100", {"abdomen_definition": -1.0}),
           ("p100", {"abdomen_definition": 1.0})],
          (0.0, -0.10, 0.98), (1.0, 0.0, 0.0), 0.7)
    strip("14_arm_mass",
          [("neutral", {}),
           ("p100", {"upperarm_mass": 1.0, "forearm_mass": 1.0}),
           ("m100", {"upperarm_mass": -1.0, "forearm_mass": -1.0})],
          (0.23, 0.0, 1.08), (0.5, -0.85, 0.05), 0.6)
    strip("15_leg_mass",
          [("neutral", {}),
           ("p100", {"thigh_mass": 1.0, "calf_mass": 1.0}),
           ("m100", {"thigh_mass": -1.0, "calf_mass": -1.0})],
          (0.11, 0.0, 0.50), (0.7, -0.75, 0.0), 0.85)

    # ---- 20..24 the skinned masculine-athletic body ------------------
    athletic, _ = derive(bm.QA_VECTORS["qa_masculine_athletic"])
    layout = skeleton_fit.fit_skeleton(athletic, landmarks)
    overrides = weights3.load_overrides()
    gen = weights3.generate(athletic, landmarks, sym, overrides)
    height = max(v[2] for v in athletic["verts"])

    scene = new_scene()
    body_obj = qd.build_body(athletic)
    arm_obj = qd.build_armature(layout)
    qd.apply_weight_groups(body_obj, gen["weights_doc"]["weights"])
    qd.attach_armature(body_obj, arm_obj)
    r = qd.Renderer(scene, out)

    qd.apply_pose(arm_obj,
                  tpose_calibration.compute_calibration(layout))
    r.shoot("20_athletic_tpose",
            (0.0, -2.6 * height, 0.55 * height),
            (0.0, 0.0, 0.55 * height))

    matrix = {p["name"]: p for p in poses.expand_poses()}
    qd.apply_pose(arm_obj, matrix["arms_overhead_both"]["rotations"])
    r.shoot("21_athletic_overhead",
            (0.0, -2.6 * height, 0.60 * height),
            (0.0, 0.0, 0.60 * height))

    qd.apply_pose(arm_obj, matrix["deep_crouch"]["rotations"])
    r.shoot("22_athletic_crouch",
            (0.9 * height, -1.3 * height, 0.30 * height),
            (0.0, 0.0, 0.30 * height))

    qd.apply_pose(arm_obj,
                  matrix["knee_bend_strong.L"]["rotations"])
    got = qd.evaluated_verts(body_obj)
    knee_t = qd.centroid(got, landmarks["sets"]["knee.L"])
    r.shoot("23_athletic_kneeflex",
            qd.orbit_position(knee_t, (0.7, -0.9, 0.0), 0.42),
            knee_t, 55.0)

    qd.apply_pose(arm_obj, matrix["hand_fist.L"]["rotations"])
    got = qd.evaluated_verts(body_obj)
    hand_t = qd.centroid(got, landmarks["sets"]["middle_mcp.L"])
    r.shoot("24_athletic_fist",
            qd.orbit_position(hand_t, (0.45, -0.85, -0.25), 0.32),
            hand_t, 60.0)
    qd.clear_pose(arm_obj)
    manifest["images"] += r.rendered

    manifest["blender"] = bpy.app.version_string
    manifest["image_count"] = len(manifest["images"])
    (out / "render-manifest.json").write_text(
        json.dumps(manifest, indent=1, sort_keys=True),
        encoding="utf-8")
    print(f"LB-1C pack: {len(manifest['images'])} renders -> {out}")


if __name__ == "__main__":
    main()
