"""LB-1B1 review pack — the body-proportion morphology engine.

GENERALIZED ENGINEERING QA BODIES — curated presentation QA vectors,
NOT commercial presets and NOT biological classifiers. NO BEERUZ
BODY. Run headless with the pinned Blender:

  blender --background --factory-startup --python \
      blender_scripts/authoring/qa_body_morphology.py [-- --out <dir>]

Output: builds/_review/lb1b1-proportions/ —

  00..03  source / masculine / feminine / androgynous QA bodies,
          front + side + three-quarter
  10..13  broad-frame / narrow-frame / tall-long-limbed /
          short-compact QA bodies (front)
  20_*    breast_volume strip (-1.0 / -0.5 / 0 / +0.5 / +1.0)
  21_*    chest_projection strip (-1 / 0 / +1)
  22_*    ribcage width/depth strip
  23_*    waist strip, 24_* hip strip
  25_*    stature strip (min / canonical / resolved 1.70 m / max)
  30..34  the SKINNED masculine QA body: re-derived calibrated
          T-pose, overhead raise, deep crouch, knee flex, fist
  40..41  skeleton overlays (source / masculine refit)
  45..47  neck-interface ring overlays (source / masculine /
          stature-max — the LB-2 weld contract riding rigidly)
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
import qa_knee_geometry as qk  # noqa: E402

from builder.v2 import (  # noqa: E402
    base_data,
    body_landmarks,
    body_morphology as bm,
    poses,
    skeleton_fit,
    tpose_calibration,
    weights3,
)

DEFAULT_OUT = REPO_ROOT / "builds" / "_review" / "lb1b1-proportions"
IFACE_COLOR = (0.10, 0.45, 0.95, 1.0)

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


def shoot_body(r, prefix, body, views=BODY_VIEWS, distance=2.6):
    height = max(v[2] for v in body["verts"])
    target = (0.0, 0.0, 0.52 * height)
    for view, direction in views.items():
        r.shoot(f"{prefix}_{view}",
                qd.orbit_position(target, direction,
                                  distance * height),
                target, 50.0)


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

    # ---- 00..03 the four presentation QA bodies ----------------------
    qa_bodies = {
        "00_source": {},
        "01_masculine": bm.QA_VECTORS["qa_masculine_frame"],
        "02_feminine": bm.QA_VECTORS["qa_feminine_frame"],
        "03_androgynous": bm.QA_VECTORS["qa_androgynous_frame"],
    }
    for prefix, params in qa_bodies.items():
        body, _ = derive(params)
        scene = new_scene()
        qd.build_body(body)
        r = qd.Renderer(scene, out)
        shoot_body(r, prefix, body)
        manifest["images"] += r.rendered

    # ---- 10..13 frame / limb comparison bodies -----------------------
    frames = {
        "10_broad_frame": bm.QA_VECTORS["qa_broad_frame"],
        "11_narrow_frame": bm.QA_VECTORS["qa_narrow_frame"],
        "12_tall_long_limbed": bm.QA_VECTORS["qa_tall_long_limbed"],
        "13_short_compact": bm.QA_VECTORS["qa_short_compact"],
    }
    for prefix, params in frames.items():
        body, _ = derive(params)
        scene = new_scene()
        qd.build_body(body)
        r = qd.Renderer(scene, out)
        shoot_body(r, prefix, body, views={"front": (0.0, -1.0, 0.0)})
        manifest["images"] += r.rendered

    # ---- 20..24 field strips (chest / torso close-ups) ---------------
    apex = ctx["apex"]
    chest_t = (0.0, apex[1], apex[2])
    pelvis_t = (0.0, 0.0, 0.82)

    def strip(prefix, param_sets, target, direction, dist):
        for tag, params in param_sets:
            body, _ = derive(params)
            scene = new_scene()
            qd.build_body(body)
            r = qd.Renderer(scene, out)
            r.shoot(f"{prefix}_{tag}",
                    qd.orbit_position(target, direction, dist),
                    target, 60.0)
            manifest["images"] += r.rendered

    strip("20_breast_volume",
          [("m100", {"breast_volume": -1.0}),
           ("m050", {"breast_volume": -0.5}),
           ("neutral", {}),
           ("p050", {"breast_volume": 0.5}),
           ("p100", {"breast_volume": 1.0})],
          chest_t, (0.55, -0.85, 0.10), 0.62)
    strip("20b_breast_volume_profile",
          [("m100", {"breast_volume": -1.0}),
           ("neutral", {}),
           ("p100", {"breast_volume": 1.0})],
          chest_t, (1.0, 0.0, 0.0), 0.62)
    strip("21_chest_projection",
          [("m100", {"chest_projection": -1.0}),
           ("neutral", {}),
           ("p100", {"chest_projection": 1.0})],
          chest_t, (1.0, 0.0, 0.0), 0.62)
    strip("22_ribcage",
          [("width_m100", {"ribcage_width": -1.0}),
           ("width_p100", {"ribcage_width": 1.0}),
           ("depth_p100", {"ribcage_depth": 1.0})],
          (0.0, -0.04, 1.10), (0.7, -0.75, 0.1), 0.75)
    strip("23_waist",
          [("m100", {"waist_width": -1.0}),
           ("p100", {"waist_width": 1.0})],
          (0.0, -0.04, 1.02), (0.0, -1.0, 0.0), 0.8)
    strip("24_hip",
          [("m100", {"hip_width": -1.0}),
           ("p100", {"hip_width": 1.0})],
          pelvis_t, (0.0, -1.0, 0.05), 0.85)

    stature_170 = bm.resolve_stature(1.70)["params"]
    strip("25_stature",
          [("min", {f: -1.0 for f in bm.STATURE_FIELDS}),
           ("canonical", {}),
           ("t170", stature_170),
           ("max", {f: 1.0 for f in bm.STATURE_FIELDS})],
          (0.0, 0.0, 0.86), (0.0, -1.0, 0.0), 2.15)

    # ---- 30..34 the skinned masculine QA body ------------------------
    masc, _ = derive(bm.QA_VECTORS["qa_masculine_frame"])
    layout = skeleton_fit.fit_skeleton(masc, landmarks)
    overrides = weights3.load_overrides()
    gen = weights3.generate(masc, landmarks, sym, overrides)
    height = max(v[2] for v in masc["verts"])

    scene = new_scene()
    body_obj = qd.build_body(masc)
    arm_obj = qd.build_armature(layout)
    qd.apply_weight_groups(body_obj, gen["weights_doc"]["weights"])
    qd.attach_armature(body_obj, arm_obj)
    r = qd.Renderer(scene, out)

    # compute_calibration returns the per-bone rotations directly
    # (pose_rotations() unwraps the SERIALIZED calibration doc)
    qd.apply_pose(arm_obj, tpose_calibration.compute_calibration(layout))
    r.shoot("30_masc_tpose",
            (0.0, -2.6 * height, 0.55 * height),
            (0.0, 0.0, 0.55 * height))

    matrix = {p["name"]: p for p in poses.expand_poses()}
    qd.apply_pose(arm_obj, matrix["arms_overhead_both"]["rotations"])
    r.shoot("31_masc_overhead",
            (0.0, -2.6 * height, 0.60 * height),
            (0.0, 0.0, 0.60 * height))

    qd.apply_pose(arm_obj, matrix["deep_crouch"]["rotations"])
    r.shoot("32_masc_crouch",
            (0.9 * height, -1.3 * height, 0.35 * height),
            (0.0, 0.0, 0.35 * height))

    qd.apply_pose(arm_obj,
                  matrix["knee_bend_strong.L"]["rotations"])
    got = qd.evaluated_verts(body_obj)
    knee_t = qd.centroid(got, landmarks["sets"]["knee.L"])
    r.shoot("33_masc_kneeflex",
            qd.orbit_position(knee_t, (0.7, -0.9, 0.0), 0.42),
            knee_t, 55.0)

    qd.apply_pose(arm_obj, matrix["hand_fist.L"]["rotations"])
    got = qd.evaluated_verts(body_obj)
    hand_t = qd.centroid(got, landmarks["sets"]["middle_mcp.L"])
    r.shoot("34_masc_fist",
            qd.orbit_position(hand_t, (0.45, -0.85, -0.25), 0.32),
            hand_t, 60.0)
    qd.clear_pose(arm_obj)
    manifest["images"] += r.rendered

    # ---- 40..41 skeleton overlays ------------------------------------
    for prefix, body in (("40_skeleton_source", base),
                         ("41_skeleton_masculine", masc)):
        scene = new_scene()
        wire = qd.build_body(body)
        mod = wire.modifiers.new("QAWireMod", "WIREFRAME")
        mod.thickness = 0.0006
        mod.use_replace = True
        lay = skeleton_fit.fit_skeleton(body, landmarks)
        qd.build_armature(lay)
        r = qd.Renderer(scene, out)
        h = max(v[2] for v in body["verts"])
        r.shoot(f"{prefix}_front",
                (0.0, -2.6 * h, 0.52 * h), (0.0, 0.0, 0.52 * h))
        manifest["images"] += r.rendered

    # ---- 45..47 neck-interface overlays ------------------------------
    tall, _ = derive({f: 1.0 for f in bm.STATURE_FIELDS})
    for prefix, body in (("45_neck_interface_source", base),
                         ("46_neck_interface_masculine", masc),
                         ("47_neck_interface_stature_max", tall)):
        scene = new_scene()
        qd.build_body(body)
        verts = [tuple(v) for v in body["verts"]]
        ordered = body_doc["derived_frames"]["neck_interface"][
            "ring_ordered"]
        ring_edges = [
            tuple(sorted((ordered[i], ordered[(i + 1) % len(ordered)])))
            for i in range(len(ordered))]
        qk.build_edge_tubes("OV_iface", verts, ring_edges,
                            IFACE_COLOR, radius=0.002)
        iface_c = qd.centroid(verts, ordered)
        r = qd.Renderer(scene, out)
        r.shoot(prefix,
                qd.orbit_position(iface_c, (0.6, -0.8, 0.25), 0.30),
                iface_c, 60.0)
        manifest["images"] += r.rendered

    manifest["blender"] = bpy.app.version_string
    manifest["image_count"] = len(manifest["images"])
    (out / "render-manifest.json").write_text(
        json.dumps(manifest, indent=1, sort_keys=True),
        encoding="utf-8")
    print(f"LB-1B1 pack: {len(manifest['images'])} renders -> {out}")


if __name__ == "__main__":
    main()
