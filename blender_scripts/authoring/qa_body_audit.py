"""LB-1A review pack — the canonical body audit.

Two stages in one file (the established qa pattern):

  1. HOST:   python blender_scripts/authoring/qa_body_audit.py prepare
  2. RENDER: blender --background --factory-startup --python \
                 blender_scripts/authoring/qa_body_audit.py -- render

Output: builds/_review/lb1a-body-audit/ — measurement overlays
(front/side/back band markers), the fitted 54-core skeleton overlay,
the body-landmark overlay, arm/leg segment-contract zone heats, the
r6-knee and r7-axilla protection overlays, the torso mass-region
heat, the neck-interface overlay, plus `lb1a-summary.json` (the
complete audit report incl. the stature-vs-scale evidence and the
concept-reference proportion table) and REVIEW.md. NOTHING here
modifies canonical geometry; the only new canonical artifact is the
additive body_landmarks.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "blender_scripts"))
sys.path.insert(0, str(REPO_ROOT / "blender_scripts" / "authoring"))

try:
    import bpy  # noqa: F401
except ImportError:
    bpy = None

from builder.v2 import (  # noqa: E402
    base_data,
    body_audit,
    body_landmarks,
    face_audit,
    skeleton_fit,
)

DEFAULT_OUT = REPO_ROOT / "builds" / "_review" / "lb1a-body-audit"

GROUP_COLORS = {
    "torso": (0.10, 0.80, 0.20, 1.0),
    "arms": (0.95, 0.55, 0.05, 1.0),
    "legs": (0.15, 0.35, 0.95, 1.0),
    "rings": (0.95, 0.10, 0.10, 1.0),
    "center": (0.95, 0.90, 0.05, 1.0),
}
LM_GROUP = {
    "shoulder_outer": "torso", "pec": "torso", "sternum": "center",
    "chest_upper": "center", "chest_lower": "center",
    "ribcage_side": "torso", "waist_side": "torso",
    "hip_outer": "torso", "glute": "torso",
    "abdomen_midline": "center", "neck_side": "torso",
    "deltoid": "arms", "biceps_belly": "arms",
    "forearm_belly": "arms", "arm_boundary": "rings",
    "thigh_belly": "legs", "calf_belly": "legs",
    "leg_boundary": "rings", "heel": "legs",
}


def parse_out(argv):
    out = DEFAULT_OUT
    if "--out" in argv:
        out = Path(argv[argv.index("--out") + 1])
    resolved = out.resolve()
    canonical = base_data.PRODUCTION_BASE_DIR.resolve()
    if canonical == resolved or canonical in resolved.parents:
        raise SystemExit("refusing to write a review pack into canonical data")
    return resolved


def prepare(out: Path) -> None:
    # LB-1A is FROZEN r8-era evidence: since the GATE-LB-TOPO
    # promotion the pack replays the archived m1b-r8 stage with its
    # archived body-landmarks-1.0.0 artifact (the lb1-r9 re-baseline
    # with the corrected loop-walk instrument is LB-1B1 work).
    base = base_data.load_base_body(base_data.R8_STAGE_DIR)
    landmarks_v1 = base_data.load_landmarks()
    sym = base_data.load_symmetry_map(base_data.R8_STAGE_DIR)
    doc = body_landmarks.load_body_landmarks(base_data.R8_STAGE_DIR)
    checks = body_landmarks.validate_body_landmarks(
        doc, base, landmarks_v1, sym,
        expected_version="body-landmarks-1.0.0")
    failures = [c for c in checks if not c["ok"]]
    if failures:
        raise SystemExit(f"STOP: body-landmark battery failed: "
                         f"{[c['name'] for c in failures]}")
    report = body_audit.audit(base, landmarks_v1,
                              revision="m1b-r8-face",
                              topology_hash=base_data.R8_TOPOLOGY_HASH)
    out.mkdir(parents=True, exist_ok=True)
    (out / "lb1a-summary.json").write_text(
        json.dumps(report, indent=1, sort_keys=True) + "\n",
        encoding="utf-8")

    canon = report["stature_evidence"]["canonical_ratios"]
    ref = report["stature_evidence"]["reference_ratios"]
    deltas = report["stature_evidence"][
        "ratio_deltas_reference_minus_canonical"]
    rows = "\n".join(
        f"| {k} | {canon[k]} | {ref[k]} | {deltas[k]:+} |"
        for k in sorted(canon))
    musc = report["muscularity"]
    musc_rows = "\n".join(
        f"| {n} | {r['mean_edge_m']} | "
        f"{'yes' if r['smooth_ok'] else 'NO'} | "
        f"{'yes' if r['crisp_ok'] else 'NO'} |"
        for n, r in sorted(musc["regions"].items()))
    (out / "REVIEW.md").write_text(
        "# LB-1A — canonical body audit (ENGINEERING review)\n\n"
        "Measurement replaces guesswork before any body-morphology "
        "envelope exists. Canonical geometry untouched; the only new "
        "canonical artifact is the additive body_landmarks.json "
        "(34 sets; the frozen v1 landmarks are byte-untouched and "
        "skelfit provably ignores the new vocabulary).\n\n"
        "## Proportion evidence (canonical vs PRIMARY concept sheet)\n\n"
        "Reference ratios are APPROXIMATE art-direction readings of "
        "the hash-cited concept sheet — evidence, not canonical "
        "truth, never traced.\n\n"
        "| ratio | canonical | reference | delta |\n|---|---|---|---|\n"
        + rows + "\n\n"
        "STATURE VERDICT: a uniform +28% scale preserves every "
        "canonical ratio — it reproduces the reference mannequin "
        "enlarged and cannot hit the concept silhouette (notably "
        "leg/height " + str(deltas["leg/height"]) + " and "
        "torso/height " + str(deltas["torso/height"]) + "). "
        "Recommended architecture: OVERALL_SCALE (uniform, "
        "world-fitting) and STATURE (meta over coordinated vertical "
        "length fields) as SEPARATE controls.\n\n"
        "## Muscularity readiness (rule: smooth needs mean edge <= "
        f"{body_audit.SMOOTH_PITCH_M} m, crisp <= "
        f"{body_audit.CRISP_PITCH_M} m)\n\n"
        "| region | mean edge (m) | smooth ok | crisp ok |\n"
        "|---|---|---|---|\n" + musc_rows + "\n\n"
        "VERDICT: " + musc["verdict"] + "\n\n"
        "## Look at these first\n\n"
        "1. `10_measure_front` / `11_measure_side` — the measured "
        "dimension bands on the real body.\n"
        "2. `30_arm_segments` / `31_leg_segments` — the segment "
        "contracts (protected joints, absorption bellies, rigid "
        "distal blocks).\n"
        "3. `32_knee_protection` / `33_axilla_protection` — the r6/r7 "
        "regions body morphs must never stretch.\n"
        "4. `40_torso_mass_regions` — where mass fields would act "
        "(and the sparse regions behind the verdict above).\n"
        "5. `21_body_landmarks` — the new 34-set vocabulary.\n",
        encoding="utf-8")
    print("LB1A PREPARE OK ->", out)


def render(out: Path) -> None:
    import qa_deform as qd
    import qa_knee_geometry as qk

    base = base_data.load_base_body(base_data.R8_STAGE_DIR)
    landmarks_v1 = base_data.load_landmarks()
    doc = body_landmarks.load_body_landmarks(base_data.R8_STAGE_DIR)
    verts = [tuple(v) for v in base["verts"]]
    regions = body_audit.body_regions(base, landmarks_v1)
    meas = body_audit.measure(base, landmarks_v1, regions)
    height = meas["global"]["standing_height_m"]
    center = (0.0, 0.0, height * 0.52)

    def c(n):
        return face_audit.centroid_fsum(verts, landmarks_v1["sets"][n])

    def new_scene():
        qd.clean_scene()
        scene = bpy.context.scene
        qd.configure_render(scene)
        return scene

    def band_markers(members, z, color, tag, half=0.015):
        picked = [v for v in members if abs(verts[v][2] - z) < half]
        for v in picked:
            qk.build_marker(f"{tag}_{v}", verts[v], color, 0.004)

    torso = regions["components"]["torso"]
    arm = regions["components"]["arm.L"]
    arm_r = regions["components"]["arm.R"]
    leg = regions["components"]["leg.L"]
    both = sorted(set(torso) | set(arm) | set(arm_r))
    chest_z = c("chest")[2]
    waist_z = c("waist")[2]
    hip_z = c("hip.L")[2]
    sh_z = c("shoulder.L")[2]
    rib_z = (chest_z + waist_z) / 2.0

    # 10-12: measurement band overlays front/side/back
    for tag, direction in (("10_measure_front", (0.0, -1.0, 0.0)),
                           ("11_measure_side", (1.0, -0.05, 0.0)),
                           ("12_measure_back", (0.0, 1.0, 0.0))):
        scene = new_scene()
        qd.build_body(base)
        band_markers(both, sh_z, (0.95, 0.55, 0.05, 1.0), "sh")
        band_markers(torso, chest_z, (0.10, 0.80, 0.20, 1.0), "ch")
        band_markers(torso, rib_z, (0.05, 0.85, 0.90, 1.0), "rb")
        band_markers(torso, waist_z, (0.95, 0.90, 0.05, 1.0), "wa")
        band_markers(torso, hip_z, (0.60, 0.20, 0.90, 1.0), "hi")
        r = qd.Renderer(scene, out)
        r.shoot(tag, qd.orbit_position(center, direction, 2.4),
                center, 50.0)

    # 20: fitted 54-core skeleton overlay
    fit = skeleton_fit.fit_skeleton(base, landmarks_v1)
    scene = new_scene()
    body_obj = qd.build_body(base)
    body_obj.hide_render = True
    wire = qd.build_body(base)
    wire.name = "QAWire"
    mod = wire.modifiers.new("QAWireMod", "WIREFRAME")
    mod.thickness = 0.0004
    mod.use_replace = True
    for name, info in fit["bones"].items():
        qk.build_edge_tubes(f"BN_{name}",
                            [tuple(info["head"]), tuple(info["tail"])],
                            [(0, 1)], (1.0, 0.8, 0.1, 1.0),
                            radius=0.004)
    r = qd.Renderer(scene, out)
    r.shoot("20_skeleton_joints",
            qd.orbit_position(center, (0.25, -1.0, 0.0), 2.4),
            center, 50.0)

    # 21: body-landmark overlay
    scene = new_scene()
    qd.build_body(base)
    for name in sorted(doc["sets"]):
        stem = name[:-2] if name.endswith((".L", ".R")) else name
        color = GROUP_COLORS[LM_GROUP[stem]]
        for v in doc["sets"][name]:
            qk.build_marker(f"LM_{name}_{v}", verts[v], color, 0.005)
    r = qd.Renderer(scene, out)
    r.shoot("21_body_landmarks",
            qd.orbit_position(center, (0.35, -0.95, 0.0), 2.4),
            center, 50.0)

    # 30/31: segment-contract zone heats (arm.L, leg.L)
    def zone_heat(tag, members, a, b, view, dist, target):
        axis = tuple(b[k] - a[k] for k in range(3))
        ln2 = sum(x * x for x in axis)
        vals = [0.03] * len(verts)
        for v in members:
            t = sum((verts[v][k] - a[k]) * axis[k]
                    for k in range(3)) / ln2
            if t < body_audit.SEG_PROXIMAL:
                vals[v] = 0.35            # proximal protected
            elif t < body_audit.SEG_DISTAL:
                vals[v] = 0.75            # absorption belly
            elif t <= 1.05:
                vals[v] = 0.35            # distal protected
            else:
                vals[v] = 0.15            # rigid distal block
        scene = new_scene()
        body2 = qd.build_body(base)
        qd.paint_heat(body2, vals)
        scene.display.shading.color_type = "VERTEX"
        r2 = qd.Renderer(scene, out)
        r2.shoot(tag, qd.orbit_position(target, view, dist), target,
                 55.0)

    zone_heat("30_arm_segments", arm, c("shoulder.L"), c("elbow.L"),
              (0.6, -0.85, 0.0), 1.1,
              (0.25, 0.0, (c("shoulder.L")[2] + c("wrist.L")[2]) / 2))
    zone_heat("31_leg_segments", leg, c("hip.L"), c("knee.L"),
              (0.6, -0.85, 0.0), 1.5,
              (0.12, 0.0, (c("hip.L")[2] + c("ankle.L")[2]) / 2))

    # 32: r6 knee protection (knee band heat)
    knee = c("knee.L")
    vals = [0.03] * len(verts)
    for v in leg:
        if abs(verts[v][2] - knee[2]) < 0.045:
            vals[v] = 0.95
    scene = new_scene()
    body2 = qd.build_body(base)
    qd.paint_heat(body2, vals)
    scene.display.shading.color_type = "VERTEX"
    r = qd.Renderer(scene, out)
    knee_t = (0.12, 0.0, knee[2])
    r.shoot("32_knee_protection",
            qd.orbit_position(knee_t, (0.6, -0.85, 0.1), 0.55),
            knee_t, 55.0)

    # 33: r7 axilla protection (arm boundary rings + surroundings)
    scene = new_scene()
    qd.build_body(base)
    for side in ("arm.L", "arm.R", "leg.L", "leg.R"):
        for v in regions["rings"][side]:
            qk.build_marker(f"RG_{side}_{v}", verts[v],
                            GROUP_COLORS["rings"], 0.005)
    r = qd.Renderer(scene, out)
    sh = c("shoulder.L")
    ax_t = (0.0, 0.0, sh[2] - 0.10)
    r.shoot("33_axilla_protection",
            qd.orbit_position(ax_t, (0.35, -0.95, 0.1), 1.6), ax_t,
            50.0)

    # 40: torso mass regions
    musc = body_audit.muscularity_readiness(base, landmarks_v1,
                                            regions)
    vals = [0.03] * len(verts)
    shade = {"pec": 0.9, "abdomen": 0.75, "glute": 0.6,
             "waistline": 0.45, "deltoid": 0.9, "upperarm": 0.75,
             "forearm": 0.6, "thigh": 0.9, "calf": 0.75}
    # re-derive the region membership exactly as the audit does
    # (muscularity_readiness reports counts; recompute members here)
    # -> reuse internal helper by rebuilding the same spheres:
    verts_t = verts
    chest_c = c("chest")
    waist_c = c("waist")
    hip_c = c("hip.L")
    sh_c, el_c, wr_c = c("shoulder.L"), c("elbow.L"), c("wrist.L")
    knee_c, ankle_c = c("knee.L"), c("ankle.L")

    def sphere(members, cen, rr):
        return [v for v in members
                if face_audit._dist(verts_t[v], cen) < rr]

    def seg(members, a, b, t, rr):
        p = tuple(a[k] + t * (b[k] - a[k]) for k in range(3))
        return sphere(members, p, rr)

    regmap = {
        "pec": sphere(torso, (0.06, chest_c[1] - 0.04, chest_c[2]),
                      0.06),
        "abdomen": sphere(torso, (0.0, waist_c[1] - 0.05, waist_c[2]),
                          0.07),
        "deltoid": seg(arm, sh_c, el_c, 0.12, 0.06),
        "upperarm": seg(arm, sh_c, el_c, 0.5, 0.06),
        "forearm": seg(arm, el_c, wr_c, 0.4, 0.05),
        "thigh": seg(leg, hip_c, knee_c, 0.5, 0.09),
        "calf": seg(leg, knee_c, ankle_c, 0.35, 0.07),
        "glute": sphere(torso, (0.09, hip_c[1] + 0.06, hip_c[2]),
                        0.08),
        "waistline": sphere(torso, (0.12, waist_c[1], waist_c[2]),
                            0.06),
    }
    for name, members in regmap.items():
        for v in members:
            vals[v] = max(vals[v], shade[name])
    scene = new_scene()
    body2 = qd.build_body(base)
    qd.paint_heat(body2, vals)
    scene.display.shading.color_type = "VERTEX"
    r = qd.Renderer(scene, out)
    r.shoot("40_torso_mass_regions",
            qd.orbit_position(center, (0.45, -0.9, 0.0), 2.2),
            center, 50.0)

    # 41: neck-interface overlay
    scene = new_scene()
    qd.build_body(base)
    for v in regions["neck_interface"]["ring"]:
        qk.build_marker(f"NK_{v}", verts[v], (0.95, 0.15, 0.15, 1.0),
                        0.0022)
    r = qd.Renderer(scene, out)
    neck_t = (0.0, -0.02, regions["neck_interface"]["z"] + 0.01)
    r.shoot("41_neck_interface",
            qd.orbit_position(neck_t, (0.7, -0.75, 0.15), 0.32),
            neck_t, 60.0)
    print(f"QA BODY AUDIT OK: {out}")


def main() -> None:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = argv[1:]
    if not argv or argv[0] not in ("prepare", "render"):
        raise SystemExit(
            "usage: qa_body_audit.py prepare|render [--out DIR]")
    out = parse_out(argv)
    if argv[0] == "prepare":
        if bpy is not None:
            raise SystemExit("prepare must run on the HOST interpreter")
        prepare(out)
    else:
        if bpy is None:
            raise SystemExit("render must run inside the pinned Blender")
        out.mkdir(parents=True, exist_ok=True)
        render(out)


if __name__ == "__main__":
    main()
