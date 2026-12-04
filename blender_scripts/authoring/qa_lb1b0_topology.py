"""LB-1B0 review pack — the lb1-r9-body reinforcement.

GATE-LB-TOPO APPROVED (2026-08-26; reviewed commit 01b4111) — the
pack now replays the reviewed derivation from the ARCHIVED m1b-r8
stage and byte-verifies it against the promoted canonical.
NO BEERUZ BODY. Run headless with the pinned Blender:

  blender --background --factory-startup --python \
      blender_scripts/authoring/qa_lb1b0_topology.py [-- --out <dir>]

Output: builds/_review/lb1b0-topology/ —

  10..13  full-body wireframe front/side, r8 vs candidate
  14..15  the 14 inserted rings highlighted (front / back)
  20..29  region wireframe close-ups, r8 vs candidate (upper arm =
          the disclosed NO-INSERT region, thigh, shin, waist/abdomen,
          hip/glute)
  30..33  zero-diff proofs (r6 knee, r7 axilla, face/head) + the
          neck-interface ring overlay
  40..43  the SKINNED candidate: calibrated T-pose, knee flex,
          overhead raise, fist close-up
  lb1b0-summary.json  density tables (r8 vs candidate), insertion
          record, hashes, weight-drift confinement, zero-diff proof
  REVIEW.md

The candidate is derived in memory from the committed canonical data;
NOTHING here modifies canonical geometry or weights.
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
    body_audit,
    body_topology,
    face_audit,
    poses,
    tpose_calibration,
)

DEFAULT_OUT = REPO_ROOT / "builds" / "_review" / "lb1b0-topology"
RING_COLOR = (0.95, 0.10, 0.10, 1.0)
IFACE_COLOR = (0.10, 0.45, 0.95, 1.0)


def parse_out(argv):
    out = DEFAULT_OUT
    if "--out" in argv:
        out = Path(argv[argv.index("--out") + 1])
    resolved = out.resolve()
    canonical = base_data.PRODUCTION_BASE_DIR.resolve()
    if canonical == resolved or canonical in resolved.parents:
        raise SystemExit("refusing to write a review pack into canonical data")
    return resolved


def add_wire(body_dict, thickness=0.0006):
    wire = qd.build_body(body_dict)
    wire.name = "QAWire"
    mod = wire.modifiers.new("QAWireMod", "WIREFRAME")
    mod.thickness = thickness
    mod.use_replace = True
    mat = bpy.data.materials.new("QAWireMat")
    mat.diffuse_color = (0.05, 0.05, 0.06, 1.0)
    wire.data.materials.clear()
    wire.data.materials.append(mat)
    return wire


def inserted_ring_edges(body9, n8):
    edges = set()
    for face in body9["faces"]:
        n = len(face)
        for c in range(n):
            a, b = face[c], face[(c + 1) % n]
            if a >= n8 and b >= n8:
                edges.add((a, b) if a < b else (b, a))
    return sorted(edges)


def main() -> None:
    argv = sys.argv
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    out = parse_out(extra)
    out.mkdir(parents=True, exist_ok=True)

    # "before" = the ARCHIVED m1b-r8 stage (the reinforcement input);
    # "after" = the replayed lb1-r9-body (byte-identical to the
    # promoted canonical — verified below)
    base = base_data.load_base_body(base_data.R8_STAGE_DIR)
    landmarks = base_data.load_landmarks()
    n8 = len(base["verts"])
    docs = body_topology.candidate_documents()
    canonical_now = base_data.load_base_body()
    if (base_data.canonical_json_bytes(docs["base_body"])
            != base_data.canonical_json_bytes(canonical_now)):
        raise AssertionError(
            "replayed r9 body differs from the promoted canonical — STOP")
    body9 = docs["base_body"]
    verts8 = [tuple(v) for v in base["verts"]]
    verts9 = [tuple(v) for v in body9["verts"]]
    layout = docs["layout"]
    height = layout["height"]
    center = (0.0, 0.0, height * 0.52)

    c8 = lambda n: face_audit.centroid_fsum(  # noqa: E731
        verts8, landmarks["sets"][n])

    # ---- zero-diff proof (host math, serialized) ---------------------
    max_diff = max(
        max(abs(verts9[i][k] - verts8[i][k]) for k in range(3))
        for i in range(n8))
    if max_diff != 0.0:
        raise AssertionError(
            f"original vertices moved by up to {max_diff} — STOP")

    # ---- density tables ---------------------------------------------
    density_before = body_topology.station_report(base, landmarks, "r8")
    density_after = body_topology.station_report(body9, landmarks,
                                                 "candidate")

    # ---- cameras -----------------------------------------------------
    sh = c8("shoulder.L")
    el = c8("elbow.L")
    hip = c8("hip.L")
    knee = c8("knee.L")
    ankle = c8("ankle.L")
    waist = c8("waist")
    upperarm_t = tuple(sh[k] + 0.55 * (el[k] - sh[k]) for k in range(3))
    thigh_t = tuple(hip[k] + 0.58 * (knee[k] - hip[k]) for k in range(3))
    shin_t = tuple(knee[k] + 0.38 * (ankle[k] - knee[k]) for k in range(3))
    glute_t = (0.09, waist[1] + 0.10, 0.845)
    iface = body_audit.neck_interface_spec(base, landmarks)
    iface_c = tuple(iface["centroid"])
    head_c = (0.0, -0.03, 1.55)

    def new_scene():
        qd.clean_scene()
        scene = bpy.context.scene
        qd.configure_render(scene)
        return scene

    # ---- wireframe pairs --------------------------------------------
    for tag, mesh in (("r8", base), ("r9", body9)):
        scene = new_scene()
        qd.build_body(mesh)
        add_wire(mesh)
        r = qd.Renderer(scene, out)
        idx = 0 if tag == "r8" else 1
        r.shoot(f"1{idx}_full_wire_front_{tag}",
                (0.0, -2.4 * height, 0.52 * height), center)
        r.shoot(f"1{idx + 2}_full_wire_side_{tag}",
                (2.4 * height, 0.0, 0.52 * height), center)
        r.shoot(f"2{idx}_upperarm_wire_{tag}",
                qd.orbit_position(upperarm_t, (0.8, -0.7, 0.1), 0.30),
                upperarm_t, 60.0)
        r.shoot(f"2{idx + 2}_thigh_wire_{tag}",
                qd.orbit_position(thigh_t, (0.8, -0.8, 0.05), 0.42),
                thigh_t, 55.0)
        r.shoot(f"2{idx + 4}_shin_wire_{tag}",
                qd.orbit_position(shin_t, (0.7, -0.9, 0.0), 0.38),
                shin_t, 55.0)
        r.shoot(f"2{idx + 6}_waist_wire_{tag}",
                qd.orbit_position((0.0, waist[1] - 0.06, waist[2]),
                                  (0.45, -0.9, 0.05), 0.48),
                (0.0, waist[1] - 0.02, waist[2]), 55.0)
        r.shoot(f"2{idx + 8}_glute_wire_{tag}",
                qd.orbit_position(glute_t, (0.5, 0.9, 0.05), 0.48),
                glute_t, 55.0)

    # ---- inserted-ring highlight ------------------------------------
    scene = new_scene()
    qd.build_body(body9)
    qk.build_edge_tubes("OV_rings", verts9,
                        inserted_ring_edges(body9, n8), RING_COLOR,
                        radius=0.0025)
    r = qd.Renderer(scene, out)
    r.shoot("14_inserted_rings_front",
            (0.0, -2.4 * height, 0.50 * height), center)
    r.shoot("15_inserted_rings_back",
            (0.0, 2.4 * height, 0.50 * height), center)

    # ---- zero-diff close-ups (displacement heat: all exactly 0) -----
    diff_heat = [0.0] * n8 + [1.0] * (len(verts9) - n8)
    knee_t = tuple(hip[k] + 0.95 * (knee[k] - hip[k]) for k in range(3))
    axilla_t = tuple(sh[k] + 0.10 * (el[k] - sh[k]) for k in range(3))
    scene = new_scene()
    body_obj = qd.build_body(body9)
    scene.display.shading.color_type = "VERTEX"
    qd.paint_heat(body_obj, diff_heat)
    r = qd.Renderer(scene, out)
    r.shoot("30_knee_zero_diff",
            qd.orbit_position(knee_t, (0.7, -0.9, 0.0), 0.34), knee_t,
            60.0)
    r.shoot("31_axilla_zero_diff",
            qd.orbit_position(axilla_t, (0.7, -0.9, -0.2), 0.34),
            axilla_t, 60.0)
    r.shoot("32_face_zero_diff",
            qd.orbit_position(head_c, (0.0, -1.0, 0.02), 0.45), head_c,
            60.0)
    scene.display.shading.color_type = "MATERIAL"

    # ---- neck-interface overlay -------------------------------------
    scene = new_scene()
    qd.build_body(body9)
    ordered = iface["ring_ordered"]
    ring_edges = [tuple(sorted((ordered[i], ordered[(i + 1) % len(ordered)])))
                  for i in range(len(ordered))]
    qk.build_edge_tubes("OV_iface", verts9, ring_edges, IFACE_COLOR,
                        radius=0.002)
    r = qd.Renderer(scene, out)
    r.shoot("33_neck_interface",
            qd.orbit_position(iface_c, (0.6, -0.8, 0.25), 0.30),
            iface_c, 60.0)

    # ---- skinned candidate ------------------------------------------
    scene = new_scene()
    body_obj = qd.build_body(body9)
    arm_obj = qd.build_armature(layout)
    qd.apply_weight_groups(body_obj, docs["weights"]["weights"])
    qd.attach_armature(body_obj, arm_obj)
    r = qd.Renderer(scene, out)

    cal = tpose_calibration.load_calibration()
    qd.apply_pose(arm_obj, tpose_calibration.pose_rotations(cal))
    r.shoot("40_tpose_candidate",
            (0.0, -2.6 * height, 0.55 * height),
            (0.0, 0.0, 0.55 * height))

    matrix = {p["name"]: p for p in poses.expand_poses()}
    qd.apply_pose(arm_obj, matrix["knee_bend_strong.L"]["rotations"])
    got = qd.evaluated_verts(body_obj)
    knee_pose_t = qd.centroid(got, landmarks["sets"]["knee.L"])
    r.shoot("41_kneeflex_candidate",
            qd.orbit_position(knee_pose_t, (0.7, -0.9, 0.0), 0.42),
            knee_pose_t, 55.0)

    qd.apply_pose(arm_obj, matrix["arms_overhead_both"]["rotations"])
    r.shoot("42_overhead_candidate",
            (0.0, -2.6 * height, 0.60 * height),
            (0.0, 0.0, 0.60 * height))

    qd.apply_pose(arm_obj, matrix["hand_fist.L"]["rotations"])
    got = qd.evaluated_verts(body_obj)
    hand_t = qd.centroid(got, landmarks["sets"]["middle_mcp.L"])
    r.shoot("43_fist_candidate",
            qd.orbit_position(hand_t, (0.45, -0.85, -0.25), 0.32),
            hand_t, 60.0)
    qd.clear_pose(arm_obj)

    # ---- summary + review guide -------------------------------------
    committed_w = json.loads(
        (base_data.R8_STAGE_DIR / "weights.json")
        .read_text(encoding="utf-8"))["weights"]
    new_w = docs["weights"]["weights"]
    drift = []
    for i in range(n8):
        if committed_w[i] != new_w[i]:
            bones = set(committed_w[i]) | set(new_w[i])
            drift.append(max(abs(committed_w[i].get(b, 0.0)
                                 - new_w[i].get(b, 0.0)) for b in bones))
    summary = {
        "record_type": "LB-1B0 body-topology reinforcement "
                       "(GATE-LB-TOPO approved; replay of the "
                       "reviewed derivation)",
        "gate": {"name": body_topology.GATE, "status": "APPROVED"},
        "engine_version": body_topology.BODY_TOPOLOGY_VERSION,
        "candidate_revision": body_topology.CANDIDATE_REVISION,
        "candidate": docs["provenance"]["candidate"],
        "previous": docs["provenance"]["previous"],
        "insertion_record": docs["record"],
        "zero_diff_proof": {
            "original_vertex_count": n8,
            "max_original_displacement_m": max_diff,
        },
        "weight_drift": {
            "original_verts_drifted": len(drift),
            "max_per_bone_delta": max(drift) if drift else 0.0,
            "note": "hands/feet/head/interface/arms byte-identical "
                    "(unit-test-proven); halo confined to torso/leg "
                    "smoothing neighbourhoods of the inserted rings",
        },
        "density_before": density_before,
        "density_after": density_after,
        "spacing_target_m_under_evaluation":
            body_topology.SPACING_TARGET_M,
        "blender": {"version": bpy.app.version_string},
    }
    summary["renders"] = sorted(p.name for p in out.glob("*.png"))
    (out / "lb1b0-summary.json").write_text(
        json.dumps(summary, indent=1, sort_keys=True), encoding="utf-8")

    def fmt_rows(report, region):
        rows = report["regions"][region]
        return " ".join(
            f"{row['mm']:.0f}" + (f"–[{row['gap_mm']:.1f}]→"
                                  if "gap_mm" in row else "")
            for row in rows)

    (out / "REVIEW.md").write_text(
        "# GATE-LB-TOPO — the lb1-r9-body reinforcement (APPROVED)\n\n"
        "**GATE-LB-TOPO APPROVED 2026-08-26 (reviewed commit "
        "01b4111) — promoted to canonical. NO BEERUZ BODY YET.**\n\n"
        "This pack replays the reviewed derivation from the archived\n"
        "m1b-r8 stage (byte-identical to the promoted canonical —\n"
        "machine-asserted). The deterministic LB-1B0 loop insertion\n"
        "(+344 verts / +344 faces / +688 triangles): thigh +4 rings\n"
        "per side, shin +2 per side, waist/abdomen +3, hip/glute +1\n"
        "— insertion regions: thigh, shin, waist/abdomen, hip/glute.\n\n"
        "## Measured deviations from the plan (disclosed)\n\n"
        "- UPPER ARM: NO rings added (plan said +4/side). Real loop\n"
        "  pitch is already 17.6–19.2 mm — LB-1A's '69 mm belly' was\n"
        "  a projection-clustering instrument artifact (tilted rings\n"
        "  chain-merged). `20/21_upperarm_wire_*` are identical by\n"
        "  design; the density table below is the evidence.\n"
        "- THIGH: +4/side, not +6 (four real 33–35 mm bands; the next\n"
        "  band is the protected r6 knee approach).\n"
        "- SHIN: +2/side moved to the two real largest belly bands\n"
        "  (the planned 81 mm band did not exist — same artifact).\n\n"
        "## Look at these first\n\n"
        "1. `14_inserted_rings_front` / `15_inserted_rings_back` —\n"
        "   every inserted ring in red; NOTHING else changed.\n"
        "2. `22/23_thigh_wire_*`, `26/27_waist_wire_*`,\n"
        "   `28/29_glute_wire_*` — before/after loop density.\n"
        "3. `30_knee_zero_diff` / `31_axilla_zero_diff` /\n"
        "   `32_face_zero_diff` — COLOR KEY: BLUE = original\n"
        "   vertices, displacement vs r8 exactly 0.0 m (machine\n"
        "   -asserted); RED = the inserted rings themselves (new\n"
        "   vertices, no r8 counterpart). The r6 knee, r7 axilla and\n"
        "   the whole face/head are solid blue = byte-untouched, and\n"
        "   the red thigh rings visibly STOP above the knee complex.\n"
        "4. `33_neck_interface` — the LB-2 weld ring, byte-identical.\n"
        "5. `40_tpose_candidate` / `41_kneeflex_candidate` /\n"
        "   `42_overhead_candidate` / `43_fist_candidate` — the\n"
        "   candidate SKINNED with regenerated weights (full 77-pose\n"
        "   matrix machine-gated in the integration suite).\n\n"
        "## Station spacing (mm, mean per aligned loop; gaps in [ ])\n\n"
        f"- thigh before: {fmt_rows(density_before, 'thigh')}\n"
        f"- thigh after:  {fmt_rows(density_after, 'thigh')}\n"
        f"- shin before:  {fmt_rows(density_before, 'shin')}\n"
        f"- shin after:   {fmt_rows(density_after, 'shin')}\n"
        f"- abdomen before: {fmt_rows(density_before, 'torso_abdomen')}\n"
        f"- abdomen after:  {fmt_rows(density_after, 'torso_abdomen')}\n"
        f"- glute before: {fmt_rows(density_before, 'torso_glute')}\n"
        f"- glute after:  {fmt_rows(density_after, 'torso_glute')}\n"
        f"- upper arm (unchanged, target already met): "
        f"{fmt_rows(density_before, 'upperarm')}\n"
        f"- forearm (unchanged): {fmt_rows(density_before, 'forearm')}\n\n"
        "The <= 20 mm morphology-active spacing is a DESIGN TARGET\n"
        "under evaluation, not a ratified Factory standard and not a\n"
        "VRChat requirement.\n\n"
        "lb1b0-summary.json carries the full insertion record, hashes,\n"
        "density tables and the weight-drift confinement evidence.\n",
        encoding="utf-8",
    )
    print(f"QA LB1B0 OK: {len(summary['renders'])} renders -> {out}")


if __name__ == "__main__":
    main()
