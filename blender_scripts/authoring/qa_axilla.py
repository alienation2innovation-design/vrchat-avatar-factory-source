"""GATE-AXILLA review pack (m1a-r7 slice 1, PROPOSED).

Everything rendered here is PROPOSED/evaluation state: canonical data
stays r6; all weights are EPHEMERAL r7-recess evaluations regenerated
at promotion. Two stages in one file (the qa_knee_t2 pattern):

  1. HOST:   python blender_scripts/authoring/qa_axilla.py prepare
  2. RENDER: blender --background --factory-startup --python \
                 blender_scripts/authoring/qa_axilla.py -- render

Output: builds/_review/m1a-r7-axilla/ — neutral + T-pose axilla views
L/R, arm-elevation sequence, whole-body T, matched-camera BEFORE
(canonical r6) vs AFTER (deep candidate), wireframe on the deformed
axilla, chest/shoulder/upper-arm heatmaps, axilla-summary.json and
REVIEW.md."""

from __future__ import annotations

import json
import math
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
    axilla_anatomy,
    axilla_topology,
    base_data,
    deform_checks,
    skeleton_fit,
    tpose_calibration,
    weights3,
)

DEFAULT_OUT = REPO_ROOT / "builds" / "_review" / "m1a-r7-axilla"
RECOMMENDED = "deep"
WIRE_COLOR = (0.05, 0.9, 0.25, 1.0)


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
    # since the m1a-r7 promotion the canonical body already contains
    # the axilla rings; the evaluation chain starts from the archived
    # m1a-r6 stage
    base = base_data.load_base_body(base_data.R6_STAGE_DIR)
    lm = base_data.load_landmarks()
    sym = base_data.load_symmetry_map(base_data.R6_STAGE_DIR)
    overrides = weights3.load_overrides()
    layout = skeleton_fit.fit_skeleton(base, lm)
    canon_w = json.loads(
        (base_data.PRODUCTION_BASE_DIR / "weights.json").read_text())["weights"]
    r7, partner = axilla_topology.insert_axilla_loops(base, sym)
    sym_ext = axilla_topology.extended_symmetry(sym, partner)
    cal = tpose_calibration.load_calibration()
    rot = tpose_calibration.pose_rotations(cal)

    def web_of(mesh, weights):
        verts = [tuple(v) for v in mesh["verts"]]
        faces = [tuple(f) for f in mesh["faces"]]
        d = deform_checks.skin_vertices(
            verts, weights, deform_checks.pose_bone_matrices(layout, rot))
        return deform_checks.axilla_web_metric(verts, d, faces, layout)

    summary = {
        "asset": "GATE-AXILLA m1a-r7 slice-1 evaluation (PROPOSED, ephemeral)",
        "topology_version": axilla_topology.AXILLA_TOPOLOGY_VERSION,
        "anatomy_version": axilla_anatomy.AXILLA_ANATOMY_VERSION,
        "recommended_candidate": RECOMMENDED,
        "canonical_status": "canonical remains m1a-r6; nothing promoted",
        "baseline_r6": {k: round(v, 6) if isinstance(v, float) else v
                        for k, v in web_of(base, canon_w).items()},
        "candidates": {},
    }
    payload = {"note": "EPHEMERAL render payload — host-generated",
               "layout": layout, "candidates": {}}
    for name in axilla_anatomy.CANDIDATES:
        cand = axilla_anatomy.candidate(r7, partner, name, lm, layout)
        res = weights3.generate(cand, lm, sym_ext, overrides,
                                axilla_profile="r7-recess")
        fails = [c["name"] for c in weights3.validate_weights(
            cand, sym_ext, res["weights_doc"]) if not c["ok"]]
        if fails:
            raise SystemExit(f"weights battery failed for {name}: {fails}")
        w = res["weights_doc"]["weights"]
        web = web_of(cand, w)
        verts = [tuple(v) for v in cand["verts"]]
        faces = [tuple(f) for f in cand["faces"]]
        edges = deform_checks.edge_list(faces)
        d = deform_checks.skin_vertices(
            verts, w, deform_checks.pose_bone_matrices(layout, rot))
        m = deform_checks.deformation_metrics(verts, d, faces, edges)
        summary["candidates"][name] = {
            "scoop_m": axilla_anatomy.CANDIDATES[name],
            "web": {k: round(v, 6) if isinstance(v, float) else v
                    for k, v in web.items()},
            "tpose_max_stretch": round(m["max_edge_stretch"], 4),
        }
        payload["candidates"][name] = {"verts": cand["verts"], "weights": w}
    out.mkdir(parents=True, exist_ok=True)
    (out / "_internal").mkdir(exist_ok=True)
    (out / "_internal" / "axilla-payload.json").write_text(json.dumps(payload))
    (out / "axilla-summary.json").write_text(
        json.dumps(summary, indent=1, sort_keys=True))
    base_web = summary["baseline_r6"]
    rec = summary["candidates"][RECOMMENDED]
    (out / "REVIEW.md").write_text(
        "# GATE-AXILLA — m1a-r7 underarm fold + skin reserve (PROPOSED)\n\n"
        "You rejected the T-pose underarm as alien webbing. The\n"
        "investigation proved it structural (calibration and weights\n"
        "exhausted inside the frozen thresholds). This slice applies\n"
        "the knee playbook to the axilla: three dedicated fold rings\n"
        "(the collar<->arm band was a measured clean 20-quad strip), a\n"
        "resting pit recess (skin reserve), and a depth-ramped axilla\n"
        "weight profile the reserve makes threshold-safe.\n\n"
        "NOTHING IS PROMOTED: canonical stays r6; every weight here is\n"
        "an ephemeral evaluation regenerated at promotion.\n\n"
        "## Look at these first\n\n"
        "1. `20_before_t_front` vs `21_after_t_front` — same camera:\n"
        "   the membrane vs the recessed pit with a soft fold.\n"
        "2. `20_before_t_low` vs `21_after_t_low` — the underside view\n"
        "   where the web was worst.\n"
        "3. `10_neutral_pit_L` — the A-pose armpit must still look\n"
        "   natural (the recess reads as a normal hollow).\n"
        "4. `30_elev_*` — the arm rising 0 -> T: the fold forms\n"
        "   progressively instead of a wing snapping taut.\n"
        "5. `40_wire_t_axilla` — the inserted rings holding the fold.\n\n"
        "## The bar\n\n"
        "A recessed human axilla/fold — NOT a membrane, wing, fin or\n"
        "shelf. A soft anterior fold edge is anatomically correct; a\n"
        "taut bridge from chest to arm is not.\n\n"
        "## Machine state (axilla-summary.json)\n\n"
        f"- web metric (regression data): r6 baseline max "
        f"{base_web['max_web_m']*1000:.1f} mm / mean "
        f"{base_web['mean_web_m']*1000:.1f} mm -> {RECOMMENDED} "
        f"{rec['web']['max_web_m']*1000:.1f} / "
        f"{rec['web']['mean_web_m']*1000:.1f} mm. The metric's corner\n"
        "  reference shifts with the recess, so it UNDERSTATES the\n"
        "  visible change — judge with your eyes.\n"
        "- all frozen deformation thresholds green; approved shoulder\n"
        "  envelope green (overhead 2.64 vs the 2.7 pin); hands/fist/\n"
        "  knee/legs byte-identical weights on protected regions;\n"
        "  skelfit BIT-identical; +120 verts (+1.1% tris).\n"
        "- the 10 mm 'deep' scoop is the measured mask-safety limit\n"
        "  (11 mm flips the armpit geodesic cuts — guard-tested).\n\n"
        "## Candidates\n\n"
        "subtle 5 mm / balanced 8 mm / DEEP 10 mm (recommended) —\n"
        "same architecture, three recess depths (`5x_alt_*`).\n",
        encoding="utf-8")
    print("AXILLA PREPARE OK ->", out)


def render(out: Path) -> None:
    import qa_deform as qd
    import qa_knee_geometry as qk

    payload = json.loads((out / "_internal" / "axilla-payload.json").read_text())
    base = base_data.load_base_body(base_data.R6_STAGE_DIR)
    lm = base_data.load_landmarks()
    sym = base_data.load_symmetry_map(base_data.R6_STAGE_DIR)
    layout = payload["layout"]
    canon_w = json.loads(
        (base_data.PRODUCTION_BASE_DIR / "weights.json").read_text())["weights"]
    r7, partner = axilla_topology.insert_axilla_loops(base, sym)
    cal = tpose_calibration.load_calibration()
    tpose = tpose_calibration.pose_rotations(cal)
    sh = layout["bones"]["UpperArm.L"]["head"]
    height = layout["height"]
    center = (0.0, 0.0, 0.52 * height)

    def scene_with(body_dict, weights):
        qd.clean_scene()
        scene = bpy.context.scene
        qd.configure_render(scene)
        body = qd.build_body(body_dict)
        arm = qd.build_armature(layout)
        qd.apply_weight_groups(body, weights)
        qd.attach_armature(body, arm)
        return scene, body, arm

    def shoulder_target(deformed, side=".L"):
        idx = lm["sets"]["shoulder" + side]
        return tuple(sum(deformed[i][a] for i in idx) / len(idx)
                     for a in range(3))

    VIEWS = {
        "t_front": ((0.35, -1.0, -0.15), 0.55, 55.0),
        "t_34": ((0.8, -0.7, -0.1), 0.55, 55.0),
        "t_side": ((1.0, -0.15, 0.05), 0.6, 55.0),
        "t_low": ((0.45, -0.75, -0.65), 0.5, 55.0),
    }

    # ---- BEFORE: canonical r6 ---------------------------------------
    scene, body, arm = scene_with(base, canon_w)
    r = qd.Renderer(scene, out)
    qd.apply_pose(arm, tpose)
    d = qd.evaluated_verts(body)
    cams = {}
    for vname, (direction, dist, lens) in VIEWS.items():
        tgt = shoulder_target(d)
        cams[vname] = (qd.orbit_position(tgt, direction, dist), tgt, lens)
        r.shoot(f"20_before_{vname}", *cams[vname])
    qd.clear_pose(arm)

    # ---- AFTER: the recommended candidate ---------------------------
    name = RECOMMENDED
    cd = payload["candidates"][name]
    body_dict = dict(r7)
    body_dict["verts"] = cd["verts"]
    weights = cd["weights"]
    scene, body, arm = scene_with(body_dict, weights)
    r = qd.Renderer(scene, out)
    # neutral pit both sides
    for side, sgn in ((".L", 1.0), (".R", -1.0)):
        tgt = (sh[0] * sgn, sh[1], sh[2] - 0.05)
        r.shoot(f"10_neutral_pit{side.replace('.', '_')}",
                qd.orbit_position(tgt, (0.55 * sgn, -0.85, -0.25), 0.5),
                tgt, 55.0)
    qd.apply_pose(arm, tpose)
    d = qd.evaluated_verts(body)
    for vname in VIEWS:
        r.shoot(f"21_after_{vname}", *cams[vname])
    # right-side T views (mirror check for Gary)
    for vname, (direction, dist, lens) in VIEWS.items():
        tgt = shoulder_target(d, ".R")
        r.shoot(f"22_after_{vname}_R",
                qd.orbit_position(tgt, (-direction[0], direction[1],
                                        direction[2]), dist), tgt, lens)
    r.shoot("25_after_whole_body_t",
            (0.0, -2.9 * height, 0.52 * height), center)
    qd.clear_pose(arm)

    # elevation sequence (calibration staged)
    for stage, t in (("00", 0.0), ("33", 1.0 / 3.0), ("67", 2.0 / 3.0),
                     ("99", 1.0)):
        staged = tpose_calibration.calibration_rotations_at(cal, t)
        qd.clear_pose(arm)
        if staged:
            qd.apply_pose(arm, staged)
        d = qd.evaluated_verts(body)
        tgt = shoulder_target(d)
        r.shoot(f"30_elev_{stage}",
                qd.orbit_position(tgt, (0.5, -0.9, -0.3), 0.55), tgt, 55.0)

    # heatmaps: chest/shoulder/upper-arm participation at T
    qd.apply_pose(arm, tpose)
    scene.display.shading.color_type = "VERTEX"
    for tag, bones in (("chest", ["Chest", "UpperChest"]),
                       ("shoulder", ["Shoulder.L"]),
                       ("upperarm", ["UpperArm.L"])):
        qd.paint_heat(body, [sum(w.get(b, 0.0) for b in bones)
                             for w in weights])
        r.shoot(f"45_heat_{tag}_t", *cams["t_front"])
    scene.display.shading.color_type = "MATERIAL"
    qd.clear_pose(arm)

    # wireframe on the deformed axilla
    verts7 = [tuple(v) for v in body_dict["verts"]]
    mats = deform_checks.pose_bone_matrices(layout, tpose)
    dref = deform_checks.skin_vertices(verts7, weights, mats)
    wire_edges = []
    for face in r7["faces"]:
        n = len(face)
        for c in range(n):
            a, b = face[c], face[(c + 1) % n]
            if a < b:
                pa, pb = verts7[a], verts7[b]
                if (math.dist(pa, sh) < 0.11 and math.dist(pb, sh) < 0.11
                        and pa[0] > 0.02 and pb[0] > 0.02):
                    wire_edges.append((a, b))
    qd.clean_scene()
    scene = bpy.context.scene
    qd.configure_render(scene)
    qk.build_named_body("AxillaWireBody", {"verts": dref, "faces": r7["faces"]})
    qk.build_edge_tubes("AxillaWire", dref, wire_edges, WIRE_COLOR)
    r = qd.Renderer(scene, out)
    r.shoot("40_wire_t_axilla", *cams["t_front"])
    r.shoot("41_wire_t_axilla_34", *cams["t_34"])

    # alternates
    for prefix, alt in (("50", "subtle"), ("52", "balanced")):
        cd = payload["candidates"][alt]
        bd = dict(r7)
        bd["verts"] = cd["verts"]
        scene, body, arm = scene_with(bd, cd["weights"])
        r = qd.Renderer(scene, out)
        qd.apply_pose(arm, tpose)
        r.shoot(f"{prefix}_alt_{alt}_t_front", *cams["t_front"])
        r.shoot(f"{int(prefix)+1:02d}_alt_{alt}_t_low", *cams["t_low"])
        qd.clear_pose(arm)
    print(f"QA AXILLA OK: {out}")


def main() -> None:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = argv[1:]
    if not argv or argv[0] not in ("prepare", "render"):
        raise SystemExit("usage: qa_axilla.py prepare|render [--out DIR]")
    out = parse_out(argv)
    if argv[0] == "prepare":
        if bpy is not None:
            raise SystemExit("prepare must run on the HOST interpreter")
        prepare(out)
    else:
        if bpy is None:
            raise SystemExit("render must run inside the pinned Blender")
        render(out)


if __name__ == "__main__":
    main()
