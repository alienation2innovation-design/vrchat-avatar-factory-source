"""S2 slice-3 T-pose calibration QA pack (bpy, deterministic).

Applies the canonical `calibration.json` to the approved weighted rig
in the REAL pinned Blender and produces the GATE pack into
`builds/_review/m1a-r6-s2-tpose/`:

  10_*  the T-pose (front/back/side/three-quarter)
  20_*  A-pose vs T-pose comparisons (same camera) + the A->T sequence
  30_*  arm-chain close-ups (shoulder/elbow/wrist/palm/fingers, L+R)
  40_*  pelvis/thigh, knees, feet close-ups (untouched-legs proof)
  50_*  posed-skeleton overlays + horizontal/vertical reference axes
  tpose-summary.json + REVIEW.md

Hard in-Blender gates (assert, never report-only): Blender-evaluated
T-pose matches the pure-math reference within f32 tolerance; applying
the pose twice is byte-deterministic; resetting restores the canonical
A-pose within f32 storage noise; topology untouched. Canonical data is
read-only throughout.

Run headless:
  blender --background --factory-startup --python \
      blender_scripts/authoring/qa_tpose.py [-- --out <dir>]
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
import qa_knee_geometry as qk  # noqa: E402  (tube/overlay helpers)
from builder.v2 import (  # noqa: E402
    base_data,
    deform_checks,
    skeleton_fit,
    tpose_calibration,
)

DEFAULT_OUT = REPO_ROOT / "builds" / "_review" / "m1a-r6-s2-tpose"
BONE_COLOR = (0.1, 0.75, 0.95, 1.0)
AXIS_COLOR = (0.95, 0.75, 0.1, 1.0)

# The SUPERSEDED tpose-calibration-1.0.0 rotations, frozen here as
# historical reference data for the same-camera BEFORE/AFTER renders
# only (Gary rejected 1.0.0: warped hands + armpit bulge). Never used
# for anything but the 25_before_* comparison images.
_V100_ROTATIONS = {
    "Hand.L": {"axis": (0.990727, 0.130143, -0.039032), "angle_deg": 20.89586},
    "Hand.R": {"axis": (0.990727, -0.130143, 0.039032), "angle_deg": 20.89586},
    "Index1.L": {"axis": (0.071089, -0.813508, 0.577193), "angle_deg": 18.108558},
    "Index1.R": {"axis": (0.071089, 0.813508, -0.577193), "angle_deg": 18.108558},
    "Little1.L": {"axis": (-0.851688, -0.450805, -0.267214), "angle_deg": 39.352395},
    "Little1.R": {"axis": (-0.851688, 0.450805, 0.267214), "angle_deg": 39.352395},
    "LowerArm.L": {"axis": (0.835559, 0.445142, 0.322009), "angle_deg": 19.247643},
    "LowerArm.R": {"axis": (0.835559, -0.445142, -0.322009), "angle_deg": 19.247643},
    "Middle1.L": {"axis": (-0.583132, -0.80061, 0.137769), "angle_deg": 17.092592},
    "Middle1.R": {"axis": (-0.583132, 0.80061, -0.137769), "angle_deg": 17.092592},
    "Ring1.L": {"axis": (-0.596249, -0.793126, 0.124248), "angle_deg": 20.150033},
    "Ring1.R": {"axis": (-0.596249, 0.793126, -0.124248), "angle_deg": 20.150033},
    "Thumb1.L": {"axis": (-0.731313, -0.34644, 0.587504), "angle_deg": 28.716514},
    "Thumb1.R": {"axis": (-0.731313, 0.34644, -0.587504), "angle_deg": 28.716514},
    "Thumb2.L": {"axis": (-0.318087, 0.475737, -0.820058), "angle_deg": 5.736632},
    "Thumb2.R": {"axis": (-0.318087, -0.475737, 0.820058), "angle_deg": 5.736632},
    "UpperArm.L": {"axis": (0.0, -0.993466, -0.114126), "angle_deg": 72.148155},
    "UpperArm.R": {"axis": (0.0, 0.993466, 0.114126), "angle_deg": 72.148155},
}


def main() -> None:
    argv = sys.argv
    out_dir = DEFAULT_OUT
    if "--" in argv:
        extra = argv[argv.index("--") + 1:]
        if "--out" in extra:
            out_dir = Path(extra[extra.index("--out") + 1])
    out_dir.mkdir(parents=True, exist_ok=True)

    base = base_data.load_base_body()
    sym = base_data.load_symmetry_map()
    landmarks = base_data.load_landmarks()
    weights_doc = json.loads(
        (base_data.PRODUCTION_BASE_DIR / "weights.json").read_text(encoding="utf-8")
    )
    calibration = tpose_calibration.load_calibration()
    weights = weights_doc["weights"]
    layout = skeleton_fit.fit_skeleton(base, landmarks)
    assert calibration["inputs"]["skeleton_fit_hash"] == skeleton_fit.fit_hash(layout)
    assert calibration["inputs"]["canonical_mesh_hash"] \
        == base_data.canonical_mesh_hash(base)
    rest_verts = [tuple(v) for v in base["verts"]]
    faces = [tuple(f) for f in base["faces"]]
    rotations = tpose_calibration.pose_rotations(calibration)
    mats = deform_checks.pose_bone_matrices(layout, rotations)
    reference = deform_checks.skin_vertices(rest_verts, weights, mats)

    qd.clean_scene()
    scene = bpy.context.scene
    qd.configure_render(scene)
    body = qd.build_body(base)
    arm_obj = qd.build_armature(layout)
    qd.apply_weight_groups(body, weights)
    qd.attach_armature(body, arm_obj)
    renderer = qd.Renderer(scene, out_dir)

    # ---- hard machine gates (P/Q/R + Blender-vs-reference) ----------
    qd.apply_pose(arm_obj, rotations)
    got = qd.evaluated_verts(body)
    blender_dev = deform_checks.max_coordinate_deviation(got, reference)
    assert blender_dev <= deform_checks.BLENDER_MATCH_TOLERANCE_M, blender_dev
    qd.clear_pose(arm_obj)
    qd.apply_pose(arm_obj, rotations)
    repeat_dev = deform_checks.max_coordinate_deviation(qd.evaluated_verts(body), got)
    assert repeat_dev == 0.0, repeat_dev
    qd.clear_pose(arm_obj)
    reset_dev = deform_checks.max_coordinate_deviation(
        qd.evaluated_verts(body), rest_verts)
    assert reset_dev <= 1e-6, reset_dev  # f32 storage quantization only
    # A -> T -> A -> T round trip lands on the identical T-pose
    qd.apply_pose(arm_obj, rotations)
    round_trip_dev = deform_checks.max_coordinate_deviation(
        qd.evaluated_verts(body), got)
    assert round_trip_dev == 0.0, round_trip_dev
    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_mesh = body.evaluated_get(depsgraph).to_mesh()
    topology_ok = (len(eval_mesh.vertices) == len(rest_verts)
                   and len(eval_mesh.polygons) == len(faces))
    body.evaluated_get(depsgraph).to_mesh_clear()
    assert topology_ok

    height = layout["height"]
    center = (0.0, 0.0, height * 0.52)

    # ---- 10: the T-pose ---------------------------------------------
    for name, position in (
        ("10_tpose_front", (0.0, -2.9 * height, 0.52 * height)),
        ("10_tpose_back", (0.0, 2.9 * height, 0.52 * height)),
        ("10_tpose_side", (2.9 * height, 0.0, 0.52 * height)),
        ("10_tpose_three_quarter", (2.05 * height, -2.05 * height, 0.55 * height)),
    ):
        renderer.shoot(name, position, center)

    # ---- 20: A-pose vs T-pose (same cameras) + A->T sequence --------
    seq_specs = (("20_compare_apose_tpose_front", (0.0, -2.9 * height, 0.52 * height)),
                 ("20_compare_apose_tpose_back", (0.0, 2.9 * height, 0.52 * height)),
                 ("20_compare_apose_tpose_side", (2.9 * height, 0.0, 0.52 * height)))
    qd.clear_pose(arm_obj)
    for name, position in seq_specs:
        renderer.shoot(name + "_A", position, center)
    qd.apply_pose(arm_obj, rotations)
    for name, position in seq_specs:
        renderer.shoot(name + "_T", position, center)
    for stage, t in (("00", 0.0), ("33", 1.0 / 3.0), ("67", 2.0 / 3.0), ("99", 1.0)):
        qd.clear_pose(arm_obj)
        staged = tpose_calibration.calibration_rotations_at(calibration, t)
        if staged:
            qd.apply_pose(arm_obj, staged)
        renderer.shoot(f"20_sequence_{stage}",
                       (0.0, -2.9 * height, 0.52 * height), center)

    # ---- 30/40: close-ups on the posed body -------------------------
    qd.clear_pose(arm_obj)
    qd.apply_pose(arm_obj, rotations)
    posed = qd.evaluated_verts(body)

    def target_of(set_name):
        return qd.centroid(posed, landmarks["sets"][set_name])

    closeups = {
        "30_close_shoulder_arm_L": ("shoulder.L", (0.35, -1.0, 0.25), 0.6, 55.0),
        "30_close_shoulder_arm_R": ("shoulder.R", (-0.35, -1.0, 0.25), 0.6, 55.0),
        # 1.1.0 reopened-gate views: the defects Gary rejected
        "30_close_hand_top_L": ("middle_mcp.L", (0.0, -0.15, 1.0), 0.4, 55.0),
        "30_close_hand_top_R": ("middle_mcp.R", (0.0, -0.15, 1.0), 0.4, 55.0),
        "30_close_armpit_front_L": ("shoulder.L", (0.35, -1.0, -0.15), 0.55, 55.0),
        "30_close_armpit_front_R": ("shoulder.R", (-0.35, -1.0, -0.15), 0.55, 55.0),
        "30_close_armpit_34_L": ("shoulder.L", (0.8, -0.7, -0.1), 0.55, 55.0),
        "30_close_elbow_wrist_L": ("elbow.L", (0.15, -1.0, 0.35), 0.55, 55.0),
        "30_close_elbow_wrist_R": ("elbow.R", (-0.15, -1.0, 0.35), 0.55, 55.0),
        "30_close_hand_palm_L": ("wrist.L", (0.25, -0.4, -1.0), 0.45, 55.0),
        "30_close_hand_palm_R": ("wrist.R", (-0.25, -0.4, -1.0), 0.45, 55.0),
        "30_close_fingers_L": ("middle_mcp.L", (0.35, -1.0, 0.45), 0.35, 60.0),
        "30_close_fingers_R": ("middle_mcp.R", (-0.35, -1.0, 0.45), 0.35, 60.0),
        "40_close_pelvis_thigh_front": ("pelvis", (0.0, -1.0, 0.05), 0.8, 55.0),
        "40_close_pelvis_thigh_side": ("hip.L", (1.0, -0.1, 0.05), 0.8, 55.0),
        "40_close_knees_front": ("knee.L", (-0.12, -1.0, 0.0), 0.7, 55.0),
        "40_close_feet_toes": ("ankle.L", (-0.15, -1.0, 0.35), 0.7, 55.0),
    }
    for image, (set_name, direction, distance, lens) in closeups.items():
        target = target_of(set_name)
        renderer.shoot(image, qd.orbit_position(target, direction, distance),
                       target, lens)

    # ---- 25: same-camera BEFORE (superseded 1.0.0) / AFTER (current)
    # for the two rejected defects — cameras framed on the CURRENT pose
    ba_cams = {
        "hand_top": (target_of("middle_mcp.L"), (0.0, -0.15, 1.0), 0.4, 55.0),
        "armpit_front": (target_of("shoulder.L"), (0.35, -1.0, -0.15), 0.55, 55.0),
    }
    for tag, (target, direction, distance, lens) in ba_cams.items():
        renderer.shoot(f"25_after_{tag}",
                       qd.orbit_position(target, direction, distance),
                       target, lens)
    qd.clear_pose(arm_obj)
    qd.apply_pose(arm_obj, {b: {"axis": s["axis"], "angle_deg": s["angle_deg"]}
                            for b, s in _V100_ROTATIONS.items()})
    for tag, (target, direction, distance, lens) in ba_cams.items():
        renderer.shoot(f"25_before_{tag}",
                       qd.orbit_position(target, direction, distance),
                       target, lens)
    qd.clear_pose(arm_obj)
    qd.apply_pose(arm_obj, rotations)

    # ---- 50: posed skeleton + reference-axis overlays ---------------
    bone_segments = []
    seg_verts = []
    for name in sorted(layout["bones"]):
        head = deform_checks._mat_apply(mats[name], layout["bones"][name]["head"])
        tail = deform_checks._mat_apply(mats[name], layout["bones"][name]["tail"])
        seg_verts.extend([head, tail])
        bone_segments.append((len(seg_verts) - 2, len(seg_verts) - 1))
    qk.build_edge_tubes("TPoseSkeleton", seg_verts, bone_segments,
                        BONE_COLOR, radius=0.01)
    # horizontal reference bar exactly through the posed shoulder line
    # and a vertical centerline: the arms must lie ON the bar
    shoulder_z = deform_checks._mat_apply(
        mats["UpperArm.L"], layout["bones"]["UpperArm.L"]["head"])[2]
    span = 1.1 * height
    axis_verts = [(-span, 0.0, shoulder_z), (span, 0.0, shoulder_z),
                  (0.0, 0.0, 0.0), (0.0, 0.0, 1.15 * height)]
    qk.build_edge_tubes("TPoseAxes", axis_verts, [(0, 1), (2, 3)],
                        AXIS_COLOR, radius=0.0025)
    # the bones sit INSIDE the body — render the skeleton overlays with
    # the body hidden so the posed 54-bone layout is actually visible
    body.hide_render = True
    renderer.shoot("50_skeleton_tpose_front",
                   (0.0, -2.9 * height, 0.52 * height), center)
    renderer.shoot("50_skeleton_tpose_three_quarter",
                   (2.05 * height, -2.05 * height, 0.55 * height), center)
    body.hide_render = False
    renderer.shoot("50_axis_overlay_arms",
                   (0.0, -1.6 * height, shoulder_z),
                   (0.0, 0.0, shoulder_z), 45.0)

    # ---- summary + review guide -------------------------------------
    summary = {
        "record_type": "S2 slice-3 T-pose calibration QA",
        "calibration_version": calibration["version"],
        "inputs": calibration["inputs"],
        "tolerances": calibration["tolerances"],
        "validation": calibration["validation"],
        "blender": {
            "version": bpy.app.version_string,
            "build_hash": bpy.app.build_hash.decode()
            if isinstance(bpy.app.build_hash, bytes) else str(bpy.app.build_hash),
        },
        "blender_vs_reference_m": blender_dev,
        "repeat_determinism_m": repeat_dev,
        "reset_to_apose_m": reset_dev,
        "round_trip_retpose_m": round_trip_dev,
        "topology_preserved": topology_ok,
        "renders": renderer.rendered,
    }
    (out_dir / "tpose-summary.json").write_text(
        json.dumps(summary, indent=1, sort_keys=True), encoding="utf-8")
    (out_dir / "REVIEW.md").write_text(
        "# GATE-S2-TPOSE (re-review) — repaired T-pose calibration 1.1.0\n\n"
        "You rejected 1.0.0 for warped hands and armpit bulging. 1.1.0\n"
        "is a CALIBRATION-ONLY repair: the clavicle now carries 12 deg\n"
        "of the arm lift (like every approved raise pose), the palm-down\n"
        "pronation rides the FOREARM instead of snapping at the wrist,\n"
        "the fingers keep their natural fan (only the little finger is\n"
        "nudged 9.4 deg; nothing is forced parallel any more), and the\n"
        "thumb rides the hand to its natural forward-down direction.\n"
        "Canonical body/weights/skeleton are untouched; arms are still\n"
        "EXACTLY horizontal.\n\n"
        "## Look at these first\n\n"
        "1. `25_before_hand_top` vs `25_after_hand_top` — same camera:\n"
        "   the rejected forced-parallel hand vs the natural hand.\n"
        "2. `25_before_armpit_front` vs `25_after_armpit_front` — same\n"
        "   camera: the bunched armpit vs the distributed lift.\n"
        "3. `30_close_hand_top_L` and `30_close_hand_palm_L` — the\n"
        "   repaired hand from above and below.\n"
        "4. `30_close_armpit_front_L` / `30_close_armpit_34_L` — the\n"
        "   repaired shoulder mass.\n"
        "5. `10_tpose_front` + `50_axis_overlay_arms` — the T still\n"
        "   holds: both arms exactly ON the gold shoulder bar.\n\n"
        "## The rest\n\n"
        "- `10_*` T-pose from all sides; `20_sequence_*` the A->T\n"
        "  transition; `20_compare_*_A/_T` same-camera A-vs-T.\n"
        "- `30_*` arm-chain close-ups L+R (mirror-exact calibration).\n"
        "- `40_*` untouched-legs proof (pelvis->thigh 176.5 deg, our\n"
        "  floor >= 172; VRChat's 'close to 180' FBT note is guidance\n"
        "  on an out-of-date page).\n"
        "- `50_skeleton_*` the posed 54-bone skeleton overlay.\n"
        "- tpose-summary.json: every validation value (arms horizontal\n"
        "  within 1.7e-5 deg, elbow 4e-6, palm 2.2e-5, mirror exact,\n"
        "  frozen-threshold deformation, and the NEW regression gates:\n"
        "  hand stretch 1.258 <= 1.30, thenar area 0.833 >= 0.80,\n"
        "  armpit area 0.641 >= 0.62 — 1.0.0 measured 1.596 / 0.596 /\n"
        "  0.575 on those).\n\n"
        "Honest residual: at 72 deg of sustained lift some axilla\n"
        "crease remains (LBS, <= 4 influences, no correctives) — judge\n"
        "whether the distributed version reads acceptably.\n\n"
        "Unity Humanoid import, bone mapping, Enforce-T-Pose behavior\n"
        "and bind-pose decisions remain U1 authority — this gate only\n"
        "approves the deterministic calibration itself.\n",
        encoding="utf-8")
    print(f"QA TPOSE OK: {len(renderer.rendered)} renders -> {out_dir}")


if __name__ == "__main__":
    main()
